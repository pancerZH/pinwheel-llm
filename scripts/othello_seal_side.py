"""Where is legality through a line that runs to later tokens computed? At the sealing disc's own token?

othello_cell_legality.py: at an empty cell's token, legality through lines running up or left (earlier tokens) is
read near perfectly from layer 2, but through lines running down or right it stays at the level the earlier context
predicts (AUROC about 0.8, flat over layers): the cell's token cannot see the rest of the line. The disc that seals
such a line comes after the empty cell, and it can see the whole line. Here, at each own disc's token, for each
direction e in which the next cell is an opponent disc, a probe for "the run of opponent discs in e ends at an empty
cell" (this disc seals a legal move there) against "it ends at an own disc or the edge", and each MLP neuron's
Cohen's d for the same. For e up or left (the empty cell earlier in the prompt: a move legal through a line running
down or right from it) the disc can see the whole line; for e down or right it cannot.

    uv run python scripts/othello_seal_side.py ckpt/10e-quint-canon-120k.pt --out runs/interp/seal-side-10e.json
"""

import argparse
import json
import random
from pathlib import Path

import torch


from pinwheel.probe import train_probe
from pinwheel.qa import iter_set
from pinwheel.interp.common import auroc, cohen, load_ckpt
from pinwheel.interp.othello import NAMES, VISIBLE
from pinwheel.interp.othello import collect_discs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    rng = random.Random(0)
    tr = collect_discs(model, tok, rng.sample(list(iter_set(args.train_set)), args.n_train), args.device)
    te = collect_discs(model, tok, rng.sample(list(iter_set(args.test_set)), args.n_test), args.device)
    print(f"{len(tr[0])} own discs on {args.n_train} training boards, {len(te[0])} on {args.n_test} held-out boards",
          flush=True)
    report = {"ckpt": args.ckpt, "probe": {}, "neurons": {}}
    print("\n--- Probe AUROC at the own disc's token by layer: the run of opponent discs in direction e ends at an empty"
          " cell (a legal move this disc seals) or not ---")
    print("  direction e from the disc  " + "".join(f"{'L' + str(l):>6s}" for l in range(L + 1)))
    for k, name in enumerate(NAMES):
        m_tr, y_tr = tr[2][:, k], tr[3][:, k]
        m_te, y_te = te[2][:, k], te[3][:, k]
        idx = m_tr.nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))]
        va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
        row = []
        for l in range(L + 1):
            x = tr[0][:, l].to(args.device)
            p = train_probe(x[fi], y_tr[fi, None].long().to(args.device), 2, x[va], y_tr[va, None].long().to(args.device),
                            max_steps=20_000)
            logit = p.logits(te[0][m_te, l].to(args.device))[:, 0]
            row.append(auroc((logit[:, 1] - logit[:, 0]).cpu(), y_te[m_te]))
        # the empty end lies earlier in the prompt when e points up or left: VISIBLE[k] from the disc's side
        vis = "(empty end earlier)" if VISIBLE[k] else "(empty end later)"
        report["probe"][name] = {"auroc": row, "n_test": int(m_te.sum()), "pos": y_te[m_te].float().mean().item()}
        print(f"  {name:10s} {vis:19s}" + "".join(f"{a:6.3f}" for a in row)
              + f"   n {int(m_te.sum())}, {100 * y_te[m_te].float().mean():.0f}% seal", flush=True)

    print("\n--- Neurons at the own disc's token: Cohen's d (seals - does not), train (held-out) ---")
    dmat = {}
    for k, name in enumerate(NAMES):
        d_tr = cohen(tr[1], tr[2][:, k], tr[3][:, k])
        d_te = cohen(te[1], te[2][:, k], te[3][:, k])
        dmat[name], dmat[name + " test"] = d_tr, d_te
        top = d_tr.abs().flatten().topk(args.top).indices
        per_layer = [(d_tr[l].abs() > 1).sum().item() for l in range(L)]
        report["neurons"][name] = {"n_abs_d_gt1_per_layer": per_layer,
                                   "top": [{"layer": int(i // cfg.d_ff), "neuron": int(i % cfg.d_ff),
                                            "d_train": d_tr.flatten()[i].item(), "d_test": d_te.flatten()[i].item()}
                                           for i in top]}
        print(f"  {name:11s} |d|>1 per layer {per_layer}; top: "
              + ", ".join(f"L{t['layer']}.{t['neuron']} {t['d_train']:+.1f} ({t['d_test']:+.1f})"
                          for t in report["neurons"][name]["top"]), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        torch.save(dmat, Path(args.out).with_suffix(".pt"))


if __name__ == "__main__":
    main()
