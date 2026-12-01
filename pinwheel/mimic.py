"""Mimicking initialization (stage 7m, after the LEGO paper's): a randomly initialized model is trained on random
token sequences so that in every layer one head attends to the earlier copies of its own token (association) and
another to the token just before it, then saved as a checkpoint to fine-tune from (pinwheel.sft --base). Nothing
else is trained for: no text, no boards. The loss is the cross-entropy of each head's attention against its target
pattern (uniform over the earlier copies; all on the previous token); rows with no earlier copy are left out.

--params qk trains only what feeds the queries and keys (embedding, attention norms, wq, wk, q/k norms): every
other weight keeps its initialization, so the zero-initialized outputs of attention and MLP stay zero. --layers
mimics in the lowest layers only; --until A,P stops once the association heads put A of their attention on their
target and the previous-token heads P.

    uv run python -m pinwheel.mimic --base ckpt/4b-anneal-m2-10b.pt --out ckpt/7m-mimic-init.pt --params all
    uv run python -m pinwheel.mimic --base ckpt/4b-anneal-m2-10b.pt --out ckpt/7m-gentle-init.pt --layers 5 --until 0.6,0.9
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pinwheel.model import GPT, GPTConfig, apply_rope
from pinwheel.tokenizer import load_tokenizer

HEADS = (0, 2)  # association, previous token: two query heads that do not share a key head (GQA pairs 0-1, 2-3, ...)


def head_logprobs(model, x, heads=HEADS):
    """Per layer, the log attention probabilities (B, len(heads), T, T) of the given heads, with gradients."""
    out = []

    def hook(attn, args):
        h, cos, sin = args[0], args[1], args[2]
        B, T, _ = h.shape
        group = attn.n_head // attn.n_kv_head
        q = attn.wq(h).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)[:, list(heads)]
        k = attn.wk(h).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)[:, [hd // group for hd in heads]]
        if attn.q_norm is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        s = (q @ k.transpose(-1, -2)).float() / attn.head_dim**0.5
        s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
        out.append(s.log_softmax(-1))

    handles = [b.attn.register_forward_pre_hook(hook) for b in model.blocks]
    try:
        model.hidden(x)
    finally:
        for h in handles:
            h.remove()
    return out


def random_target(x):
    """A control: each row's target is one earlier position drawn at random (B, T, T), and the rows that have one."""
    B, T = x.shape
    pick = (torch.rand(B, T, device=x.device) * torch.arange(T, device=x.device)).long()  # 0 .. t-1 for row t
    t = torch.zeros(B, T, T, device=x.device)
    t.scatter_(2, pick[..., None], 1.0)
    t[:, 0] = 0.0  # the first token has nothing earlier
    has = torch.ones(B, T, dtype=torch.bool, device=x.device)
    has[:, 0] = False
    return t, has


def targets(x):
    """(association target, its row mask, previous-token target, its row mask), each target (B, T, T)."""
    B, T = x.shape
    earlier = torch.ones(T, T, dtype=torch.bool, device=x.device).tril(-1)
    same = (x[:, :, None] == x[:, None, :]) & earlier
    has = same.any(-1)
    assoc = same.float() / same.sum(-1, keepdim=True).clamp(min=1)
    prev = torch.zeros(B, T, T, device=x.device)
    prev[:, torch.arange(1, T), torch.arange(T - 1)] = 1.0
    has_prev = torch.ones(B, T, dtype=torch.bool, device=x.device)
    has_prev[:, 0] = False
    return assoc, has, prev, has_prev


QK = ("tok_emb.", "attn_norm.", "attn.wq.", "attn.wk.", "attn.q_norm.", "attn.k_norm.")


def mimic_loss(model, x, layers=None, kinds=("assoc", "prev")):
    """Mean cross-entropy over the (lowest `layers`) layers, the kinds of head asked for and their kept rows, and the
    attention mass each kind of head puts on its target (association, previous token)."""
    assoc, has, prev, has_prev = targets(x)
    if "random" in kinds:  # the second head chases a random earlier position instead of the previous one
        prev, has_prev = random_target(x)
        kinds = (*kinds, "prev")
    losses, masses = [], []
    for logp in head_logprobs(model, x)[:layers]:
        for j, (kind, t, m) in enumerate((("assoc", assoc, has), ("prev", prev, has_prev))):
            lp = logp[:, j].clamp(min=-1e4)  # -inf above the diagonal, where the target is 0
            if kind in kinds:
                losses.append(-(t * lp).sum(-1)[m].mean())
            masses.append((t * lp.exp()).sum(-1)[m].mean())
    return torch.stack(losses).mean(), torch.stack(masses).view(-1, 2).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="a checkpoint for the architecture and tokenizer only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--length", type=int, default=32)
    ap.add_argument("--pool", type=int, default=64, help="tokens to draw from: the 16 board letters and others")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="qk", choices=("qk", "all"))
    ap.add_argument("--layers", type=int, default=None, help="mimic in this many of the lowest layers (default all)")
    ap.add_argument("--kinds", default="assoc,prev",
                    help="which heads to mimic: assoc, prev, or random (a control: random earlier positions)")
    ap.add_argument("--keep", default="", help="start from the base's weights of these parts (pinwheel.sft.KEEP)")
    ap.add_argument("--until", default="", help="A,P: stop once the association mass reaches A and the previous-token mass P")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**base["model_config"])).cuda()
    if args.keep:
        from pinwheel.sft import init_weights
        init_weights(model, {k: w.cuda() for k, w in base["model"].items()}, f"keep:{args.keep}", args.seed)
    tok = load_tokenizer(Path(base["train_config"]["data_dir"]).parent / "tokenizer.json")
    letters = [tok.encode(" " + chr(97 + i)).ids[0] for i in range(16)]
    others = [i for i in torch.randperm(1000).tolist() if i not in letters and i >= 16][: args.pool - 16]
    pool = torch.tensor(letters + others, device="cuda")
    bos = tok.token_to_id("<|bos|>")
    params = [p for k, p in model.named_parameters() if args.params == "all" or any(q in k for q in QK)]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    start = time.time()
    for step in range(args.steps + 1):
        x = pool[torch.randint(len(pool), (args.batch, args.length), device="cuda")]
        x[:, 0] = bos
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, mass = mimic_loss(model, x, args.layers, args.kinds.split(","))
        until = [float(v) for v in args.until.split(",")] if args.until else None
        done = step == args.steps or (until and mass[0].item() >= until[0] and mass[1].item() >= until[1])
        if step % 100 == 0 or done:
            print(f"step {step}  loss {loss.item():.4f}  association {mass[0].item():.3f}  previous token "
                  f"{mass[1].item():.3f}  ({time.time() - start:.0f} s)", flush=True)
        if done:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": base["model_config"], "train_config": base["train_config"],
                "mimic": vars(args)}, args.out)
    print(f"saved {args.out}: {json.dumps(vars(args))}")


if __name__ == "__main__":
    main()
