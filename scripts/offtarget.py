"""Stage 14o: what an edited checkpoint changes away from its target. The base and the edited model read the same
tokens, and at every scored position the change is measured on the next-token distribution: KL(base || edited) in
nats, and whether the top token changes. Scored: the first --text_tokens of the val split, and the teacher-forced
answers of the first --items of each other game's dev set and of normal Othello (othello-canon-dev, which a rule
edit is meant to change), with each model's loss and the items each answers exactly (and how many of those differ).

    uv run python scripts/offtarget.py ckpt/11d-quint-bidir-canon-120k.pt ckpt/14n-C-two.pt --out runs/interp/offtarget-14n-C-two.json
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from pinwheel.data import TokenData
from pinwheel.interp.common import load_ckpt
from pinwheel.qa import load_set
from pinwheel.sft import encode
from pinwheel.tokenizer import token_byte_lengths

SETS = ("mines-dev", "tiles-dev-after", "cube8-dev", "othello-canon-dev")


BF16 = True  # --fp32: no autocast, so a tiny change in the residual is not amplified by bfloat16 rounding


@torch.no_grad()
def log_probs(model, x, **kw):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
        return torch.log_softmax(model(x, **kw).float(), -1)


def change(a, b):
    """Per position: KL(a || b) and whether the top token differs; a, b (n, V) log-probs."""
    return (a.exp() * (a - b)).sum(-1), a.argmax(-1) != b.argmax(-1)


def summary(kl, flip):
    kl = torch.cat(kl).double().cpu()
    q = kl.sort().values
    at = lambda p: q[min(int(p * len(q)), len(q) - 1)].item()
    return {"n": len(kl), "kl_mean": kl.mean().item(), "kl_p99": at(0.99), "kl_p999": at(0.999),
            "kl_max": q[-1].item(), "top_changed": torch.cat(flip).float().mean().item()}


def text(base, edit, data, token_bytes, n_tokens, B=8, T=1024):
    kl, flip, nats, nbytes = [], [], [0.0, 0.0], 0
    for x, y, _ in data.val_batches(B, T, n_tokens, "cuda"):
        prefix = torch.zeros(len(x), dtype=torch.long, device="cuda")
        a, b = (log_probs(m, x, prefix=prefix).flatten(0, 1) for m in (base, edit))
        k, f = change(a, b)
        kl.append(k)
        flip.append(f)
        bts = token_bytes[y.reshape(-1)]
        for i, lp in enumerate((a, b)):
            nats[i] -= (lp.gather(1, y.reshape(-1, 1))[:, 0] * (bts > 0)).sum().item()
        nbytes += bts.sum().item()
    bpb = [n / (torch.log(torch.tensor(2.0)).item() * nbytes) for n in nats]
    return {**summary(kl, flip), "bpb_base": bpb[0], "bpb_edit": bpb[1]}


def answers(base, edit, tok, items, batch_size=64):
    """Right-padded like skill.answer_scores: the prompt's bidirectional part ends before the answer."""
    ex = encode(tok, items)
    kl, flip, nll, exact, n_tok = [], [], [0.0, 0.0], [[], []], 0
    for i in range(0, len(ex), batch_size):
        rows = [ex[j] for j in range(i, min(i + batch_size, len(ex)))]
        x = torch.zeros(len(rows), max(len(s) for s, _ in rows), dtype=torch.long)
        for j, (s, _) in enumerate(rows):
            x[j, : len(s)] = torch.as_tensor(s.astype("int64"))
        x = x.cuda()
        lps = [log_probs(m, x) for m in (base, edit)]
        for j, (s, start) in enumerate(rows):
            pos = torch.arange(start - 1, len(s) - 1, device="cuda")
            tgt = x[j, start : len(s)]
            k, f = change(lps[0][j, pos], lps[1][j, pos])
            kl.append(k)
            flip.append(f)
            n_tok += len(tgt)
            for m, lp in enumerate(lps):
                nll[m] -= lp[j, pos, tgt].sum().item()
                exact[m].append(bool((lp[j, pos].argmax(-1) == tgt).all()))
    e0, e1 = torch.tensor(exact[0]), torch.tensor(exact[1])
    return {**summary(kl, flip), "nll_base": nll[0] / n_tok, "nll_edit": nll[1] / n_tok,
            "tf_em_base": e0.float().mean().item(), "tf_em_edit": e1.float().mean().item(),
            "lost": int((e0 & ~e1).sum()), "gained": int((~e0 & e1).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("edit")
    ap.add_argument("--text_tokens", type=int, default=2_097_152)
    ap.add_argument("--items", type=int, default=4000)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global BF16
    BF16 = not args.fp32
    torch.set_float32_matmul_precision("high")
    base, _, tok = load_ckpt(args.base, "cuda")
    edit, _, _ = load_ckpt(args.edit, "cuda")
    out = {"base": args.base, "edit": args.edit, "fp32": args.fp32}
    out["text"] = text(base, edit, TokenData(args.data_dir), token_byte_lengths(tok).cuda(), args.text_tokens)
    if args.items > 0:
        for name in SETS:
            out[name] = answers(base, edit, tok, load_set(name, args.items))
    for k, r in out.items():
        if isinstance(r, dict):
            extra = (f"bpb {r['bpb_base']:.4f} -> {r['bpb_edit']:.4f}" if k == "text" else
                     f"tf_em {r['tf_em_base']:.4f} -> {r['tf_em_edit']:.4f} (lost {r['lost']}, gained {r['gained']}), "
                     f"nll {r['nll_base']:.4f} -> {r['nll_edit']:.4f}")
            print(f"{k:18s} n {r['n']:8d}  KL mean {r['kl_mean']:.2e}  p99 {r['kl_p99']:.2e}  p99.9 {r['kl_p999']:.2e}  "
                  f"max {r['kl_max']:.2e}  top changed {r['top_changed']:.5f}  {extra}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
