"""Does T's own token register the seal's removal, direction by direction? Cell-legality probes applied to seal pairs.

othello_cell_legality.py reads "legal through d" at an empty cell's token across boards, where other features of the
board can stand in for the line itself. On the seal pairs (A: T legal only through the line T, opp.., own seal; B:
the seal removed) only the seal differs, so a probe that follows the line must score T lower on B than on A. Per
seal direction with the seal before T (up, up-left, up-right, left) and per layer: the probe for that direction
(trained on training boards as in othello_cell_legality.py) and the overall legality probe, scored at T's token on A
and B; reported as the share of pairs scored lower on B and the mean drop in logit, next to the model's own drop in
log P(T).

    uv run python scripts/othello_pair_probe.py ckpt/10e-quint-canon-120k.pt --out runs/interp/pair-probe-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import NAMES, collect
from othello_direction_ablation import square_lp
from othello_probe import COLS, ROWS, prompts
from othello_seal_patch import cell_pos, find_pairs, tokens
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set

STEPS = ("up-left", "up", "up-right", "left")


@torch.no_grad()
def resid_at(model, x, pos, device):
    """Residual stream entering each layer and after the last at one position per row: (B, L + 1, D)."""
    L = len(model.blocks)
    rs, hooks = {}, []
    for l, b in enumerate(model.blocks):
        hooks.append(b.register_forward_pre_hook(lambda m, a, l=l: rs.__setitem__(l, a[0])))
    hooks.append(model.blocks[-1].register_forward_hook(lambda m, a, o: rs.__setitem__(L, o)))
    try:
        model(x.to(device))
    finally:
        for h in hooks:
            h.remove()
    i = torch.arange(len(x), device=device)
    return torch.stack([rs[l][i, pos.to(device)] for l in range(L + 1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    res, _, sq, adj, leg, legal = collect(model, tok, random.Random(0).sample(list(iter_set(args.train_set)),
                                                                              args.n_train), args.device)
    probes = {}
    for name in ("legal",) + STEPS:
        if name == "legal":
            m, y = torch.ones_like(legal), legal
        else:
            k = NAMES.index(name)
            other = leg[:, [j for j in range(8) if j != k]].any(1)
            m, y = adj[:, k] & ~other, leg[:, k]
        idx = m.nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))]
        va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
        probes[name] = []
        for l in range(L + 1):
            x = res[:, l].to(args.device)
            probes[name].append(train_probe(x[fi], y[fi, None].long().to(args.device), 2, x[va],
                                            y[va, None].long().to(args.device), max_steps=20_000))
    del res

    pairs = [q for n in (1, 2, 3) for q in find_pairs(iter_set(args.set), 400, n_opp=n) if q["step"] in STEPS]
    t = torch.tensor([q["t"] for q in pairs])
    pos = torch.tensor([cell_pos(q["t"]) for q in pairs])
    score, lp = {}, {}
    for k in "AB":
        x = tokens(tok, [q[k] for q in pairs], col_ids, t)[:, :-1]
        r, l_ = [], []
        for i in range(0, len(x), 100):
            r.append(resid_at(model, x[i:i + 100], pos[i:i + 100], args.device))
            l_.append(square_lp(model, x[i:i + 100].to(args.device), col_ids, row_ids).cpu())
        r = torch.cat(r)
        lp[k] = torch.cat(l_)[torch.arange(len(t)), t]
        score[k] = {name: torch.stack([(lambda z: z[:, 0, 1] - z[:, 0, 0])(p.logits(r[:, l]).cpu())
                                       for l, p in enumerate(ps)], 1) for name, ps in probes.items()}
    report = {"ckpt": args.ckpt, "steps": {}}
    print("--- At T's token, A vs B: share of pairs the probe scores lower on B, and the mean logit drop, by layer;"
          " the model's dlogP(T) A->B ---")
    for st in STEPS:
        sel = torch.tensor([q["step"] == st for q in pairs])
        rep = report["steps"][st] = {"n": int(sel.sum()), "dlogP": (lp["B"] - lp["A"])[sel].mean().item()}
        print(f"  {st} (n {rep['n']}, model dlogP(T) {rep['dlogP']:+.2f})")
        for name in (st, "legal"):
            d = (score["B"][name] - score["A"][name])[sel]
            rep[name] = {"lower_on_B": (d < 0).float().mean(0).tolist(), "drop": d.mean(0).tolist()}
            print(f"    probe {name:9s} lower on B " + " ".join(f"{v:.2f}" for v in rep[name]["lower_on_B"])
                  + " | mean drop " + " ".join(f"{v:+.1f}" for v in rep[name]["drop"]), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
