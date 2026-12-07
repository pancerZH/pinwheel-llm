"""Supervised fine-tuning on question-answer items, the loss on the answer tokens only: reading QA (stage 5a, SQuAD
passages) or worked solutions of generated reasoning problems (stage 6, pinwheel.tasks).

    uv run python -m pinwheel.sft --base ckpt/4b-anneal-m2-10b.pt --run 5a-m2-lr3e-4 --lr 3e-4 --muon_lr 3e-4

Starts from a pretrained checkpoint's weights (with --init random only from its architecture) with fresh optimizers (Muon for the blocks' matrices, AdamW for the
rest, as in pretraining), warms up, then decays linearly to 0 over `epochs` passes of the training set. Examples of
similar length share a batch, padded with <|pad|>; the same seed gives every base the same batches. At the end it
answers the held-out dev set greedily, saves ckpt/<run>.pt (it loads like any checkpoint) and appends a row to
runs/sft.tsv. The test sets are for pinwheel.qa, after the recipe is fixed on dev.

With --adapter the model is frozen and only a LoRA or a side network is trained (pinwheel.adapters); a LoRA is merged
into the saved weights. With --replay_seqs, every step also trains on that many windows of pretraining text.
"""

import argparse
import itertools
import json
import math
import time
from array import array
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids_batch, evaluate, iter_set, load_set, prompt_ids_batch, summarize
from pinwheel.tokenizer import chat_template, load_tokenizer
from pinwheel.train import git_sha, make_optimizers


@dataclass
class SFTConfig:
    base: str = ""  # pretrained checkpoint
    init: str = "base"  # base: its weights; random: only its architecture and tokenizer (training from scratch);
    # shuffle, permute, keep:<parts>: what part of pretraining helps (init_weights)
    run: str = ""
    note: str = ""
    seed: int = 0  # batch order
    train_set: str = "squad-train"
    dev_set: str = "squad-dev"
    epochs: float = 1.0
    batch_size: int = 64  # examples per optimizer step
    micro_batch: int = 16  # examples per forward pass (32 nearly fills 16 GB on 1k-token passages, uncompiled)
    optimizer: str = "muon"
    lr: float = 3e-4  # AdamW's peak: embedding and norm gains
    muon_lr: float = 3e-4
    weight_decay: float = 0.0
    warmup_steps: int = 50
    grad_clip: float = 1.0
    eval_every: int = 250  # steps between dev answer losses
    dev_by_subset: bool = False  # also log each dev subset's answer loss (stage 12c: when each question type is learned)
    max_new_tokens: int = 32  # greedy answer budget of the final dev score (64 for summaries)
    final_weight: float = 1.0  # loss weight of the answer's last token before <|end|> (stage 7d: the move)
    decision_only: bool = False  # loss on that token and <|end|> only, not on a worked answer before them
    adapter: str = ""  # lora:<r> or side:<width>: freeze the model and train only that (pinwheel.adapters, stage 7l);
    # only:<names>: train only the parameters whose names start with one of these prefixes (stage 14e)
    replay_data: str = ""  # pretraining text to keep training on (a tokenized data dir), against forgetting
    replay_seqs: int = 0  # windows of it per step: their mean next-token loss, times replay_weight, joins the step's
    replay_len: int = 1024  # loss (itself the mean over the answer tokens), so token counts do not set the balance
    replay_weight: float = 1.0
    aux_set: str = ""  # optional comma-separated auxiliary SFT task(s), each with its own mean-answer-token loss
    aux_dev_set: str = ""  # optional comma-separated held-out dev set(s) for auxiliary tasks
    aux_batch_size: str = ""  # comma-separated batch size(s) per aux task (defaults to batch_size)
    aux_weight: str = "1.0"  # comma-separated loss weight(s) per aux task
    gradnorm: float = 0.0  # > 0 enables dynamic GradNorm (Chen et al. 2018) over SFT tasks with asymmetry alpha
    gradnorm_lr: float = 0.02  # multiplicative step size for GradNorm task weights
    gradnorm_min_ratio: float = 0.05  # floor on each task's L(t)/L(0): a task whose loss nears 0 (cube) would
    # otherwise get a target gradient of ~0 and its weight driven to the floor
    gradnorm_min_w: float = 0.1  # floor on each GradNorm task weight (0.05 on cube already collapsed it, stage 8b)
    project: str = ""  # comma-separated q,k,v,o,ffn or all: per weight matrix, remove from the SFT tasks' summed
    # gradient its component against the replay (language) gradient when they conflict (PCGrad); needs replay
    project_apply: bool = True  # false: only measure and log the conflict (cosine), leave the gradients as they are
    bidir_prefix: int = 0  # > 0: the model becomes a prefix LM over the first this many positions, which must be
    # exactly every prompt (pinwheel.model.GPTConfig.bidir_prefix; stage 11c)
    bidir_prompt: bool = False  # a prefix LM over each example's own prompt, through <|assistant|> (GPTConfig.bidir_until);
    # replay text stays causal
    move_choice: bool = False  # 2048 moves: the loss is a 4-way softmax over the move tokens' logits (what play compares),
    # with no pull on the rest of the vocabulary and none on <|end|>


def parse_args():
    p = argparse.ArgumentParser()
    for f in fields(SFTConfig):
        kind = (lambda v: v.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        p.add_argument(f"--{f.name}", type=kind, default=f.default)
    return SFTConfig(**vars(p.parse_args()))


class Examples:
    """Encoded examples packed into one int16 array (2 bytes a token; a list of Python ints takes 6 to 16 times that),
    indexed like a list of (token ids, index of the first answer token)."""

    def __init__(self, tokens, lengths, starts):
        self.tokens, self.lengths, self.starts = tokens, lengths, starts
        self.offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        return self.tokens[self.offsets[i] : self.offsets[i + 1]], int(self.starts[i])

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def encode(tok, items, chunk=4096):
    """(token ids of prompt + answer + <|end|>, index of the first answer token) per item, as Examples. The answer is
    the item's target (a worked solution) if it has one, else its first gold answer. Items may be any iterable."""
    small = tok.get_vocab_size() <= np.iinfo(np.int16).max  # Qwen3's 151,936 ids need int32 (stage 13)
    tokens, lengths, starts = array("h" if small else "i"), array("i"), array("i")
    for batch in itertools.batched(items, chunk):
        prompts = prompt_ids_batch(tok, [(it["context"], it["question"]) for it in batch])
        answers = answer_ids_batch(tok, [it.get("target", it["answers"][0]) for it in batch])
        for prompt, answer in zip(prompts, answers):
            tokens.extend(prompt)
            tokens.extend(answer)
            lengths.append(len(prompt) + len(answer))
            starts.append(len(prompt))
    as_np = lambda a, dtype: np.frombuffer(a, dtype) if len(a) else np.zeros(0, dtype)
    return Examples(as_np(tokens, np.int16 if small else np.int32), as_np(lengths, np.int32), as_np(starts, np.int32))


def epoch_batches(examples, batch_size, rng, window=50):
    """One pass in batches: shuffled, then sorted by length within runs of `window` batches, so little is padded."""
    order = rng.permutation(len(examples))
    span = batch_size * window
    out = []
    for k in range(0, len(order), span):
        chunk = sorted(order[k : k + span].tolist(), key=lambda i: len(examples[i][0]))
        out += [chunk[j : j + batch_size] for j in range(0, len(chunk), batch_size)]
    rng.shuffle(out)
    return out


def collate(examples, rows, pad, device, decision_only=False):
    """Inputs and targets (B, T); every target is -100 (ignored) except the answer tokens and <|end|> (with
    decision_only, only the answer's last token and <|end|>)."""
    T = max(len(examples[i][0]) for i in rows) - 1
    x = torch.full((len(rows), T), pad, dtype=torch.long)
    y = torch.full((len(rows), T), -100, dtype=torch.long)
    for r, i in enumerate(rows):
        ids, start = examples[i]
        ids = torch.as_tensor(ids, dtype=torch.long)
        x[r, : len(ids) - 1] = ids[:-1]
        first = len(ids) - 3 if decision_only else start - 1
        y[r, first : len(ids) - 1] = ids[first + 1 :]  # position j predicts token j + 1
    return x.to(device), y.to(device)


def target_weights(examples, rows, y, final_weight):
    """1 on every kept target, final_weight on the answer's last token before <|end|>."""
    w = (y != -100).float()
    for r, i in enumerate(rows):
        w[r, len(examples[i][0]) - 3] = final_weight
    return w


def answer_nll(model, x, y, w=None, choices=None):
    """Summed (weighted) cross-entropy over the answer tokens; the output head runs only where a target is kept.
    With choices (token ids), only targets among them count, each a softmax over those tokens' logits alone."""
    keep = y != -100 if choices is None else torch.isin(y, choices)
    head = model.tok_emb.weight if choices is None else model.tok_emb.weight[choices]
    logits = F.linear(model.hidden(x)[keep], head)
    target = y[keep] if choices is None else (y[keep][:, None] == choices).float().argmax(-1)
    ce = F.cross_entropy(logits.float(), target, reduction="none")
    return (ce if w is None else ce * w[keep]).sum()


def answer_loss(model, examples, rows, micro_batch, pad, device, decision_only=False, choices=None):
    """Summed cross-entropy over the answer tokens of `rows` (unweighted), and how many tokens that is."""
    total, n = torch.zeros((), device=device), 0
    for k in range(0, len(rows), micro_batch):
        x, y = collate(examples, rows[k : k + micro_batch], pad, device, decision_only or choices is not None)
        total = total + answer_nll(model, x, y, choices=choices)
        n += int((y != -100).sum() if choices is None else torch.isin(y, choices).sum())
    return total, n


KEEP = {"attn": lambda k: ".attn." in k or ".attn_norm." in k, "mlp": lambda k: ".mlp." in k or ".mlp_norm." in k,
        "emb": lambda k: k in ("tok_emb.weight", "norm.weight")}


def init_weights(model, state, how, seed):
    """The model's starting weights from a pretrained state dict (stage 7p):
    base     the pretrained weights;
    random   none of them (the model's own random init);
    shuffle  each tensor's entries in a random order: only their distribution is kept;
    permute  each matrix's rows and columns in random orders (vectors shuffled): each matrix keeps its singular
             values, but no layer lines up with the next any more;
    keep:<parts>  random init, then the pretrained weights of some parts, comma-separated: attn (the attention
             layers and their norms), mlp (the MLPs and their norms), emb (the embedding and the final norm);
    ablate:<layer.head,...>  the pretrained weights, but those heads' query rows re-drawn at random and their output
             columns zeroed (a head's keys and values are shared with its GQA pair, so they stay)."""
    g = torch.Generator().manual_seed(seed)
    perm = lambda n: torch.randperm(n, generator=g).to(next(iter(state.values())).device)
    if how == "base":
        model.load_state_dict(state)
    elif how in ("shuffle", "permute"):
        new = {}
        for k, w in state.items():
            if how == "shuffle" or w.dim() == 1:
                new[k] = w.flatten()[perm(w.numel())].view_as(w)
            else:
                new[k] = w[perm(w.shape[0])][:, perm(w.shape[1])]
        model.load_state_dict(new)
    elif how.startswith("keep:"):
        parts = how.removeprefix("keep:").split(",")
        assert all(p in KEEP for p in parts), how
        own = model.state_dict()
        own.update({k: w for k, w in state.items() if any(KEEP[p](k) for p in parts)})
        model.load_state_dict(own)
    elif how.startswith("ablate:"):
        model.load_state_dict(state)
        with torch.no_grad():
            for spec in how.removeprefix("ablate:").split(","):
                layer, head = map(int, spec.split("."))
                attn = model.blocks[layer].attn
                rows = slice(head * attn.head_dim, (head + 1) * attn.head_dim)
                attn.wq.weight[rows] = torch.randn_like(attn.wq.weight[rows]) * attn.wq.weight.std()
                attn.wo.weight[:, rows] = 0.0
    else:
        assert how == "random", how


def lr_frac(step, cfg, max_steps):
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    return (max_steps - step) / max(1, max_steps - cfg.warmup_steps)


def gradnorm_step(weights: list[float], norms: list[float], ratios: list[float],
                  gn_sum: float, alpha: float, lr: float, min_w: float) -> list[float]:
    """One damped GradNorm weight update with normalized targets and sum-preserving floor projection."""
    n = len(weights)
    shares = [r ** alpha for r in ratios]
    share_sum, g_sum = sum(shares), sum(norms)
    if share_sum <= 0 or g_sum <= 0:
        return list(weights)
    updated = []
    for wi, gi, sh in zip(weights, norms, shares):
        target_g = g_sum * sh / share_sum
        delta = math.log((target_g + 1e-12) / (gi + 1e-12))
        updated.append(wi * math.exp(lr * math.tanh(delta)))
    # Project onto {w_i >= floor, sum(w_i) == gn_sum} by iteratively pinning floored entries.
    floor = min(min_w, gn_sum / n)
    pinned = [False] * n
    w = list(updated)
    while True:
        n_pin = sum(pinned)
        rem_sum = gn_sum - n_pin * floor
        free_sum = sum(wi for wi, p in zip(updated, pinned) if not p)
        if free_sum <= 0:
            return [floor if p else rem_sum / max(n - n_pin, 1) for p in pinned]
        scale = rem_sum / free_sum
        newly_pinned = False
        for i in range(n):
            if pinned[i]:
                w[i] = floor
            else:
                wi = updated[i] * scale
                if wi < floor:
                    pinned[i], w[i], newly_pinned = True, floor, True
                else:
                    w[i] = wi
        if not newly_pinned:
            return w


PROJECT_KEYS = {"q": "attn.wq.", "k": "attn.wk.", "v": "attn.wv.", "o": "attn.wo.", "ffn": "mlp.w_", "all": "blocks."}


@torch.no_grad()
def project_conflict(params, task_grads, apply):
    """params' .grad holds the replay gradient, task_grads the SFT tasks' summed gradient of the same params. Per
    matrix, when the two point apart, drop the task gradient's component along the replay gradient (PCGrad); then
    put their sum back in .grad. Returns the cosine of the two gradients over all these params, before projecting,
    and the fraction of matrices projected."""
    dots, sq = [], []
    for p, g in zip(params, task_grads):
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        r = p.grad.float()
        dots.append((g.float() * r).sum())
        sq.append((r * r).sum())
    dots, sq = torch.stack(dots), torch.stack(sq)
    tn = torch.stack([(g.float() ** 2).sum() for g in task_grads])
    dot, norm_t, norm_r = dots.sum().item(), tn.sum().item(), sq.sum().item()
    conflict = (dots < 0).tolist()
    for p, g, d, r2, c in zip(params, task_grads, dots.tolist(), sq.tolist(), conflict):
        if apply and c and r2 > 0:
            g = g - (d / r2) * p.grad.to(g.dtype)
        p.grad.add_(g)
    return dot / max(1e-30, (norm_t * norm_r) ** 0.5), sum(conflict) / len(conflict)


def main():
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_float32_matmul_precision("high")
    device = "cuda"

    base = torch.load(cfg.base, map_location=device, weights_only=True)
    mcfg = GPTConfig(**base["model_config"])
    if cfg.bidir_prefix:
        mcfg = replace(mcfg, bidir_prefix=cfg.bidir_prefix)
    tok = load_tokenizer(Path(base["train_config"]["data_dir"]).parent / "tokenizer.json")
    chat = chat_template(tok)
    pad = chat.pad
    if cfg.bidir_prompt:
        mcfg = replace(mcfg, bidir_until=chat.boundary)
    model = GPT(mcfg).to(device)
    init_weights(model, base["model"], cfg.init, cfg.seed)
    del base["model"]  # the copy on the GPU (7 GB for a 1.7B in fp32) would otherwise stay for the whole run
    torch.cuda.empty_cache()
    if cfg.adapter:
        from pinwheel.adapters import attach

        attach(model, cfg.adapter)
    replay = None
    if cfg.replay_seqs:
        from pinwheel.data import TokenData

        replay = TokenData(cfg.replay_data)
        np.random.seed(cfg.seed)  # its windows
    choices = None
    if cfg.move_choice:
        from pinwheel import tiles

        choices = torch.tensor([tok.encode(" " + m).ids[0] for m in tiles.MOVES], device=device)
    train = encode(tok, iter_set(cfg.train_set))
    dev_items = load_set(cfg.dev_set)
    dev = encode(tok, dev_items)
    if cfg.bidir_prefix:
        assert (train.starts == cfg.bidir_prefix).all() and (dev.starts == cfg.bidir_prefix).all(), \
            "a bidirectional prefix must be exactly every prompt"
    max_steps = round(cfg.epochs * math.ceil(len(train) / cfg.batch_size))
    plan = []
    while len(plan) < max_steps:
        plan += epoch_batches(train, cfg.batch_size, rng)

    aux_streams = []
    if cfg.aux_set:
        names = [s.strip() for s in cfg.aux_set.split(",") if s.strip()]
        dev_names = [s.strip() for s in cfg.aux_dev_set.split(",")] if cfg.aux_dev_set else [""] * len(names)
        if len(dev_names) == 1 and len(names) > 1:
            dev_names = dev_names * len(names)
        bs_vals = [int(s) for s in str(cfg.aux_batch_size).split(",") if s.strip()] if str(cfg.aux_batch_size).strip() else [cfg.batch_size] * len(names)
        if len(bs_vals) == 1 and len(names) > 1:
            bs_vals = bs_vals * len(names)
        w_vals = [float(s) for s in str(cfg.aux_weight).split(",") if s.strip()] if str(cfg.aux_weight).strip() else [1.0] * len(names)
        if len(w_vals) == 1 and len(names) > 1:
            w_vals = w_vals * len(names)
        assert len(dev_names) == len(names) and len(bs_vals) == len(names) and len(w_vals) == len(names)
        for idx, (aname, dname, abs_, aw) in enumerate(zip(names, dev_names, bs_vals, w_vals)):
            atrain = encode(tok, iter_set(aname))
            arng = np.random.default_rng(cfg.seed + 1000 + idx)
            aplan = []
            while len(aplan) < max_steps:
                aplan += epoch_batches(atrain, abs_, arng)
            adev = encode(tok, load_set(dname)) if dname else None
            tag = "aux" if len(names) == 1 else f"aux{idx}"
            aux_streams.append({"name": aname, "tag": tag, "train": atrain, "dev": adev, "plan": aplan, "bs": abs_, "w": aw})
    params = [p for p in model.parameters() if p.requires_grad]
    proj_params = []
    if cfg.project:
        assert replay is not None, "--project needs replay data: the language gradient to project against"
        keys = [PROJECT_KEYS[k.strip()] for k in cfg.project.split(",") if k.strip()]
        proj_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and any(k in n for k in keys)]
    optimizers = make_optimizers(model, cfg)

    run = cfg.run or time.strftime("sft-%Y%m%d-%H%M%S")
    out = Path("runs") / run
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(
        {"sft": asdict(cfg), "model": asdict(mcfg), "base_train": base["train_config"], "git": git_sha()}, indent=2))
    log = open(out / "log.jsonl", "a")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    aux_info = "".join(f" + {s['tag']} {s['name']} ({len(s['train'])} ex, bs {s['bs']}, w {s['w']})" for s in aux_streams)
    print(f"run {run}: {len(train)} examples, {max_steps} steps of {cfg.batch_size} ({cfg.epochs} epochs){aux_info}, "
          f"{sum(p.numel() for p in params):,} trainable parameters")

    def record(**r):
        log.write(json.dumps(r) + "\n")
        log.flush()
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)

    def dev_loss(dataset=dev, is_aux=False):
        with torch.no_grad(), autocast:
            total, n = answer_loss(model, dataset, list(range(len(dataset))), cfg.micro_batch, pad, device,
                                   False if is_aux else cfg.decision_only, None if is_aux else choices)
        return total.item() / n

    by_subset = {}
    if cfg.dev_by_subset:
        for i, it in enumerate(dev_items):
            by_subset.setdefault(it["subset"], []).append(i)

    def dev_losses():
        """{"dev_loss": the dev answer loss}, with dev_by_subset also each subset's as "dev_loss:<subset>"."""
        if not by_subset:
            return {"dev_loss": dev_loss()}
        with torch.no_grad(), autocast:
            parts = {k: answer_loss(model, dev, rows, cfg.micro_batch, pad, device, cfg.decision_only, choices)
                     for k, rows in by_subset.items()}
        rec = {"dev_loss": sum(t for t, _ in parts.values()).item() / sum(n for _, n in parts.values())}
        return rec | {f"dev_loss:{k}": t.item() / n for k, (t, n) in sorted(parts.items())}

    t_start = time.time()
    init_rec = dev_losses()
    last_dev_loss = init_rec["dev_loss"]
    for s in aux_streams:
        if s["dev"] is not None:
            init_rec[f"{s['tag']}_dev_loss"] = dev_loss(s["dev"], is_aux=True)
    record(step=0, **init_rec)

    # Optional GradNorm over the SFT task streams (main + aux); replay stays anchored at replay_weight.
    # G_i is each task's weighted gradient norm over all transformer block weights. L(0) is the mean raw loss of the
    # gn_win steps right after warmup (not an EMA seeded at step 0, whose untrained losses would leak into it); the
    # weights start moving after that window.
    use_gn = cfg.gradnorm > 0 and len(aux_streams) > 0
    gn_n = 1 + len(aux_streams)
    gn_sum = 1.0 + sum(s["w"] for s in aux_streams)
    gn_w = [gn_sum / gn_n] * gn_n if use_gn else [1.0] + [s["w"] for s in aux_streams]
    gn_win = 20
    gn_start = cfg.warmup_steps + gn_win
    gn_ema = [0.0] * gn_n
    gn_l0 = [0.0] * gn_n
    gn_params = [p for n, p in model.named_parameters() if n.startswith("blocks.") and p.requires_grad]

    def _block_grad_norm(prev=None):
        norms = []  # one GPU sync per call, not one per parameter
        for i, p in enumerate(gn_params):
            if p.grad is not None:
                g = p.grad.detach() if prev is None else p.grad.detach() - prev[i]
                norms.append(torch.linalg.vector_norm(g.float()))
        return torch.linalg.vector_norm(torch.stack(norms)).item() if norms else 0.0

    for step in range(max_steps):
        frac = lr_frac(step, cfg, max_steps)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * frac
        t0 = time.time()
        rows = plan[step]
        answer_len = lambda i: 2 if cfg.decision_only else len(train[i][0]) - train[i][1]
        n_answer = len(rows) if choices is not None else sum(answer_len(i) - 1 + cfg.final_weight for i in rows)
        loss_sum, n_tokens = torch.zeros((), device=device), 0
        for k in range(0, len(rows), cfg.micro_batch):
            chunk = rows[k : k + cfg.micro_batch]
            x, y = collate(train, chunk, pad, device, cfg.decision_only or choices is not None)
            w = None if choices is not None else target_weights(train, chunk, y, cfg.final_weight)
            with autocast:
                loss = answer_nll(model, x, y, w, choices)
            (gn_w[0] * loss / n_answer).backward()  # the weighted mean over the whole batch's answer tokens
            loss_sum += loss.detach()
            n_tokens += x.numel()
        main_loss_val = loss_sum.item() / n_answer
        gn_norms = [_block_grad_norm()] if use_gn else []
        aux_loss_vals = {}
        task_losses = [main_loss_val]
        for ti, s in enumerate(aux_streams, start=1):
            atrain = s["train"]
            aux_rows = s["plan"][step]
            n_aux = sum(len(atrain[i][0]) - atrain[i][1] for i in aux_rows)
            aux_sum = torch.zeros((), device=device)
            prev_g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in gn_params] if use_gn else None
            for k in range(0, len(aux_rows), cfg.micro_batch):
                chunk = aux_rows[k : k + cfg.micro_batch]
                x, y = collate(atrain, chunk, pad, device)
                with autocast:
                    aloss = answer_nll(model, x, y)
                (gn_w[ti] * aloss / n_aux).backward()
                aux_sum += aloss.detach()
                n_tokens += x.numel()
            if use_gn:
                gn_norms.append(_block_grad_norm(prev_g))
            al_val = aux_sum.item() / n_aux
            aux_loss_vals[f"{s['tag']}_loss"] = al_val
            task_losses.append(al_val)
        if use_gn and step >= cfg.warmup_steps:
            if step < gn_start:
                gn_l0 = [l0 + lv / gn_win for l0, lv in zip(gn_l0, task_losses)]
                gn_ema = list(gn_l0)
            else:
                gn_ema = [0.9 * e + 0.1 * lv for e, lv in zip(gn_ema, task_losses)]
                ratios = [max(e / max(l0, 1e-6), cfg.gradnorm_min_ratio) for e, l0 in zip(gn_ema, gn_l0)]
                gn_w = gradnorm_step(gn_w, gn_norms, ratios, gn_sum, cfg.gradnorm, cfg.gradnorm_lr, cfg.gradnorm_min_w)
        replay_loss = None
        task_grads = None
        if proj_params:  # set the SFT gradient of those params aside, so the replay gradient lands alone in .grad
            task_grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in proj_params]
            for p in proj_params:
                p.grad = None
        if replay:
            x, y = replay.random_batch(cfg.replay_seqs, cfg.replay_len, device)
            with autocast:
                replay_loss = model(x, y)
            (cfg.replay_weight * replay_loss).backward()
            n_tokens += x.numel()
        proj = None
        if task_grads is not None:
            proj = project_conflict(proj_params, task_grads, cfg.project_apply)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            extra = dict(aux_loss_vals)
            if use_gn:
                for i, (wi, gi) in enumerate(zip(gn_w, gn_norms)):
                    extra[f"w{i}"], extra[f"g{i}"] = wi, gi
            if replay_loss is not None:
                extra["replay_loss"] = replay_loss.item()
            if proj is not None:
                extra["conflict_cos"], extra["proj_frac"] = proj
            record(step=step, loss=main_loss_val, **extra, lr_frac=frac, grad_norm=grad_norm.item(),
                   tok_per_s=round(n_tokens / (time.time() - t0)))
        if (step + 1) % cfg.eval_every == 0 or step + 1 == max_steps:
            eval_rec = dev_losses()
            last_dev_loss = eval_rec["dev_loss"]
            for s in aux_streams:
                if s["dev"] is not None:
                    eval_rec[f"{s['tag']}_dev_loss"] = dev_loss(s["dev"], is_aux=True)
            record(step=step + 1, **eval_rec)

    opt = optimizers = None  # their state (twice the weights in fp32 for AdamW) would leave no room for the generation cache
    torch.cuda.empty_cache()
    with autocast:
        rows = evaluate(model, tok, dev_items, max_new_tokens=cfg.max_new_tokens)
    s = summarize(rows)
    hours = (time.time() - t_start) / 3600
    record(step=max_steps, dev_em=s["em"], dev_f1=s["f1"], hours=hours)
    with open(out / f"{cfg.dev_set}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    Path("ckpt").mkdir(exist_ok=True)
    extra = {}
    if cfg.adapter.startswith("lora:"):
        from pinwheel.adapters import merge_lora

        merge_lora(model)
    elif cfg.adapter.startswith("side:"):
        extra["side"] = model.side.width
    torch.save({"model": model.state_dict(), "model_config": asdict(mcfg), "train_config": base["train_config"],
                "sft_config": asdict(cfg), "step": max_steps, **extra}, Path("ckpt") / f"{run}.pt")
    table = Path("runs/sft.tsv")
    if not table.exists():
        table.write_text("run\tdate\tgit\tbase\tepochs\tlr\tmuon_lr\tsteps\thours\tdev_loss\tdev_em\tdev_f1\tnote\n")
    with open(table, "a") as f:
        f.write("\t".join(map(str, [run, time.strftime("%Y-%m-%d"), git_sha(), Path(cfg.base).stem, cfg.epochs,
                                    cfg.lr, cfg.muon_lr, max_steps, f"{hours:.2f}", f"{last_dev_loss:.4f}",
                                    f"{s['em']:.2f}", f"{s['f1']:.2f}", cfg.note])) + "\n")
    print(f"done in {hours:.2f} h: {cfg.dev_set} EM {s['em']:.2f} F1 {s['f1']:.2f}")


if __name__ == "__main__":
    main()
