"""Is legality computed at each empty cell's own token, and by which neurons, line direction by line direction?

The seal patching (othello_seal_patch.py) found "T is legal" sitting on T's own cell token from layer 2 to 8. Here,
over whole boards rather than seal pairs:

1. Probes at the cell tokens: in the residual stream entering each layer, at every empty cell's token, a linear
   probe for "this cell is a legal move" (one probe shared by all 64 cells), and for each of the 8 line directions
   d a probe for "legal through the line in direction d" on the cells where d is the only candidate: the next cell
   in d is an opponent disc and no other line makes the cell legal (so the label is whether that run of opponent
   discs ends in an own disc: the seal contrast, on every board). Layer 0 (the embeddings) cannot tell legal from
   illegal empty cells, which is the floor. The model is causal: at a cell's token, lines running up or left (to
   tokens before it) can be read; lines running down or right end in tokens after it and cannot, so their probes
   should stay at chance whatever the model knows.
2. Neurons: each MLP neuron's (SwiGLU hidden, the input of w_down) standardized mean difference (Cohen's d) at the
   cell token between those legal and illegal cells, per direction, selected on the training boards and reported on
   held-out boards; and the same for legal against illegal empty cells overall.

    uv run python scripts/othello_cell_legality.py ckpt/10e-quint-canon-120k.pt --out runs/interp/cell-legality-10e.json
"""

import argparse
import json
import random
from pathlib import Path

import torch


from pinwheel.probe import train_probe
from pinwheel.qa import iter_set
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.common import auroc, cohen
from pinwheel.interp.othello import NAMES, VISIBLE, collect_cells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--zero_rope", action="store_true",
                    help="zero the q_norm and k_norm gains of rotary dims 0 and 32 in layers 0 and 1 first")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    if args.zero_rope:  # the highest-frequency rotary pair, which the layer 0-1 neighbour heads need
        with torch.no_grad():
            for l in (0, 1):
                for qk in ("q_norm", "k_norm"):
                    getattr(model.blocks[l].attn, qk).weight[[0, 32]] = 0.0
    rng = random.Random(0)
    train = rng.sample(list(iter_set(args.train_set)), args.n_train)
    test = rng.sample(list(iter_set(args.test_set)), args.n_test)
    tr, te = collect_cells(model, tok, train, args.device), collect_cells(model, tok, test, args.device)
    L = len(model.blocks)
    print(f"{len(tr[0])} empty cells on {args.n_train} training boards, {len(te[0])} on {args.n_test} held-out boards;"
          f" legal {te[5].float().mean():.3f} of the held-out cells", flush=True)

    # Contrasts: (name, mask, label) on a split. "legal": all empty cells. Per direction d: cells whose next cell in
    # d is an opponent disc and that no other line makes legal.
    def contrasts(sp):
        _, _, _, adj, leg, legal = sp
        out = {"legal": (torch.ones_like(legal), legal)}
        for k, n in enumerate(NAMES):
            other = leg[:, [j for j in range(8) if j != k]].any(1)
            out[n] = (adj[:, k] & ~other, leg[:, k])
        return out

    ctr, cte = contrasts(tr), contrasts(te)
    report = {"ckpt": args.ckpt, "n_cells": [len(tr[0]), len(te[0])], "probe": {}, "neurons": {}}
    print("\n--- Probe AUROC on held-out boards at the cell token, by layer (resid entering the layer; L10 = after the"
          " last); per direction: legal through that line or not, on cells where it is the only candidate"
          " (n held-out, share legal) ---")
    print("  contrast          " + "".join(f"{'L' + str(l):>6s}" for l in range(L + 1)))
    for name in ctr:
        m_tr, y_tr = ctr[name]
        m_te, y_te = cte[name]
        g = torch.Generator().manual_seed(0)
        idx = m_tr.nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=g)]
        cut = len(idx) // 10
        va, fi = idx[:cut], idx[cut:]
        row = []
        for l in range(L + 1):
            x = tr[0][:, l].to(args.device)
            p = train_probe(x[fi], y_tr[fi, None].long().to(args.device), 2, x[va], y_tr[va, None].long().to(args.device),
                            max_steps=20_000)
            xt = te[0][m_te, l].to(args.device)
            logit = p.logits(xt)[:, 0]
            row.append(auroc((logit[:, 1] - logit[:, 0]).cpu(), y_te[m_te]))
        vis = "" if name == "legal" else (" (visible)" if VISIBLE[NAMES.index(name)] else " (later tokens)")
        report["probe"][name] = {"auroc": row, "n_test": int(m_te.sum()), "pos": y_te[m_te].float().mean().item()}
        print(f"  {name + vis:24s}" + "".join(f"{a:6.3f}" for a in row)
              + f"   n {int(m_te.sum())}, {100 * y_te[m_te].float().mean():.0f}% legal", flush=True)

    print("\n--- Neurons at the cell token: Cohen's d (legal - illegal) selected on the training boards, held-out d in"
          " brackets; top by |d| per contrast ---")
    dmat = {}
    for name in ctr:
        m_tr, y_tr = ctr[name]
        m_te, y_te = cte[name]
        d_tr = cohen(tr[1], m_tr, y_tr)  # (L, F)
        d_te = cohen(te[1], m_te, y_te)
        dmat[name] = (d_tr, d_te)
        flat = d_tr.abs().flatten()
        top = flat.topk(args.top).indices
        per_layer = [(d_tr[l].abs() > 1).sum().item() for l in range(L)]
        report["neurons"][name] = {"top": [{"layer": int(i // cfg.d_ff), "neuron": int(i % cfg.d_ff),
                                            "d_train": d_tr.flatten()[i].item(), "d_test": d_te.flatten()[i].item()}
                                           for i in top],
                                   "n_abs_d_gt1_per_layer": per_layer,
                                   "split_half_corr": torch.corrcoef(torch.stack([d_tr.flatten(), d_te.flatten()]))[0, 1].item()}
        r = report["neurons"][name]
        print(f"  {name:11s} |d|>1 per layer {per_layer}; train/test corr of d {r['split_half_corr']:.2f}; top: "
              + ", ".join(f"L{t['layer']}.{t['neuron']} {t['d_train']:+.1f} ({t['d_test']:+.1f})" for t in r["top"]),
              flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        torch.save({k: v[0] for k, v in dmat.items()} | {k + " test": v[1] for k, v in dmat.items()},
                   Path(args.out).with_suffix(".pt"))


if __name__ == "__main__":
    main()
