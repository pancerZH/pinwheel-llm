"""Causal tests for the 2048 readout: which heads and which tokens the answer depends on.

tiles_interp.py: inside each move's block, "this move is the teacher's" grows row by row, and at the answer position
some heads (L9.9, L7.8, L7.0, L8.7, ...) look at the teacher's block about twice as much as at the others. On held-out
positions with four legal moves:

1. Heads: the heads of layers 5-9 that look most at the teacher's block (ranked on these positions), mean-ablated at
   the answer position, against random groups of as many heads from the same layers.
2. Tokens: the answer position, in every head of layers 1-9, reads another position's keys and values at some tokens
   of the teacher's block (the whole block, one of its rows with its newline, its 16 cells alone, its row ends alone)
   or of another block; or at the 3 tokens just after the block (the next block's label, or the question), which
   the block's last row precedes. Where does the answer read a move's worth?

Reported: change in log P(teacher's move) and the share of positions where the model's choice stays the teacher's.

    uv run python scripts/tiles_causal.py ckpt/10e-quint-canon-120k.pt --out runs/interp/tiles-causal-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_relay_attention import attention
from othello_seal_paths import Paths
from pinwheel import tiles
from pinwheel.qa import iter_set
from tiles_interp import layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="tiles-dev-after")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--n_random", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L, d = len(model.blocks), cfg.d_model // cfg.n_head
    move_ids = [tok.token_to_id("Ġ" + m) for m in tiles.MOVES]
    pool = [it for it in iter_set(args.set) if ": -" not in it["context"]]
    items = random.Random(18).sample(pool, min(args.n, len(pool)))
    x_all, blocks = layout(tok, items)
    y = torch.tensor([tiles.MOVES.index(it["answers"][0]) for it in items])
    N, T = x_all.shape
    P = Paths(model)
    batches = [slice(i, i + args.batch_size) for i in range(0, N, args.batch_size)]

    def score(logits, yb):
        lp = torch.log_softmax(logits.float(), -1).cpu()
        return lp[torch.arange(len(yb)), torch.tensor(move_ids)[yb]], lp[:, move_ids].argmax(-1) == yb

    # base, attention to the teacher's block, and mean head outputs at the answer position
    base_lp, base_ok, means = [], [], {}
    att = torch.zeros(L - 5, cfg.n_head)
    hooks = [model.blocks[l].attn.wo.register_forward_pre_hook(
        lambda m, a, l=l: means.__setitem__(l, means.get(l, 0) + a[0][:, -1].float().sum(0))) for l in range(5, L)]
    try:
        with torch.no_grad():
            for sl in batches:
                lg, cache = P.run(x_all[sl].to(args.device), save=True)
                a, b = score(lg, y[sl])
                base_lp.append(a)
                base_ok.append(b)
                yb = y[sl]
                for l in range(5, L):
                    at = attention(cache, l, P.group)[:, :, -1].cpu()
                    pb = torch.stack([at[:, :, blocks[k]["cells"]].sum(-1) for k in range(4)], -1)
                    t = pb[torch.arange(len(yb)), :, yb]
                    att[l - 5] += (t - (pb.sum(-1) - t) / 3).sum(0)
    finally:
        for h in hooks:
            h.remove()
    base_lp, base_ok = torch.cat(base_lp), torch.cat(base_ok)
    means = {l: v / N for l, v in means.items()}
    order = sorted(((att[l - 5, h].item(), l, h) for l in range(5, L) for h in range(cfg.n_head)), reverse=True)
    top = [(l, h) for _, l, h in order[:args.n_heads]]
    report = {"ckpt": args.ckpt, "n": N, "base": {"logp": base_lp.mean().item(), "agree": base_ok.float().mean().item()},
              "heads": {}, "tokens": {}}
    print(f"--- {N} positions with four legal moves; base log P(teacher) {base_lp.mean():+.3f}, agreement"
          f" {base_ok.float().mean():.3f} ---")

    def ablate(heads):
        lps, oks, hs = [], [], []
        for l in sorted({l for l, _ in heads}):
            hh = [h for ll, h in heads if ll == l]

            def pre(m, a, l=l, hh=hh):
                z = a[0].clone()
                for h in hh:
                    z[:, -1, h * d:(h + 1) * d] = means[l][h * d:(h + 1) * d]
                return (z,)
            hs.append(model.blocks[l].attn.wo.register_forward_pre_hook(pre))
        try:
            with torch.no_grad():
                for sl in batches:
                    a, b = score(model(x_all[sl].to(args.device))[:, -1], y[sl])
                    lps.append(a)
                    oks.append(b)
        finally:
            for hk in hs:
                hk.remove()
        return (torch.cat(lps) - base_lp).mean().item(), torch.cat(oks).float().mean().item()

    groups = {"top readers": top}
    rng = random.Random(0)
    rest = [(l, h) for l in range(5, L) for h in range(cfg.n_head) if (l, h) not in top]
    for r in range(args.n_random):
        groups[f"random {r}"] = rng.sample(rest, len(top))
    print("--- Mean-ablating heads at the answer position: d log P(teacher), agreement ---")
    for name, heads in groups.items():
        dl, ok = ablate(heads)
        report["heads"][name] = {"heads": [f"L{l}.{h}" for l, h in heads], "dlogp": dl, "agree": ok}
        print(f"  {name:12s} {', '.join(f'L{l}.{h}' for l, h in heads):40s} {dl:+.3f}  {ok:.3f}", flush=True)

    # token sets, per position: of the teacher's block, or of the next block in text order (cyclically)
    def span(k, part):
        b = blocks[k]
        nl = [r + 1 for r in b["rows"]]
        if part == "block":
            return list(range(b["label"], nl[3] + 1))
        if part in ("row 1", "row 2", "row 3", "row 4"):
            r = int(part[-1]) - 1
            return b["cells"][4 * r:4 * r + 4] + [nl[r]]
        if part == "cells":
            return b["cells"]
        if part == "row ends":
            return nl
        if part == "label":
            return list(range(b["label"], b["cells"][0]))
        if part == "after":  # the 3 tokens after the block: the next block's label, or the question
            return list(range(nl[3] + 1, nl[3] + 4))
    parts = ["block", "label", "row 1", "row 2", "row 3", "row 4", "cells", "row ends", "after"]
    heads = [(l, h) for l in range(1, L) for h in range(cfg.n_head)]
    print("--- The answer position reads another position's keys and values (all heads of layers 1-9) at: d log P(teacher),"
          " agreement; in the teacher's block | in another block ---")
    for part in parts:
        res = {}
        for whose in ("teacher", "other"):
            lps, oks = [], []
            with torch.no_grad():
                for sl in batches:
                    yb = y[sl]
                    xb = x_all[sl].to(args.device)
                    k = yb if whose == "teacher" else (yb + 1 + torch.randint(0, 3, yb.shape, generator=torch.Generator().manual_seed(sl.start))) % 4
                    m = torch.zeros(len(yb), T, dtype=torch.bool)
                    for j, kk in enumerate(k.tolist()):
                        m[j, span(kk, part)] = True
                    _, cache = P.run(xb, save=True)
                    source = {l: tuple(t.roll(1, 0) for t in c) for l, c in cache.items()}
                    lg, _ = P.run(xb, patch=heads, source=source, mask=m.to(args.device))
                    a, b = score(lg, yb)
                    lps.append(a - base_lp[sl])
                    oks.append(b)
            res[whose] = {"dlogp": torch.cat(lps).mean().item(), "agree": torch.cat(oks).float().mean().item(),
                          "tokens": len(span(0, part))}
        report["tokens"][part] = res
        print(f"  {part:8s} ({res['teacher']['tokens']:2d} tokens) {res['teacher']['dlogp']:+.3f} {res['teacher']['agree']:.3f}"
              f"  |  {res['other']['dlogp']:+.3f} {res['other']['agree']:.3f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
