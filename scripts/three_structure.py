"""Stage 16c: does the three-line veto get better if each direction is thresholded before counting?

As 16c-2 (grow_16c2.py) at b=3: features are the input of blocks[3].mlp (after block 3's attention) at the cell
tokens, the veto is written into block 4's input, labels come only from the referee's 1-bit verdict on the model's
own greedy move, accumulated over rounds (round 0: the base). Only the readout differs:
  A       the 640-d features, read linearly
  B-soft  8 per-direction linear probes first (fitted on the old rule's per-direction labels: through which
          directions the cell is legal under the normal rule, free and dense on ordinary positions), read linearly
  B       the 8 probes thresholded at 0 first, then read linearly
Every readout is ridge on {0, 1} (1: rejected) with its cut at the best balanced accuracy on its own labels. The write
is a hook adding -c u at block 4's input to the cells read as vetoed (u: the base's decision bus on the fit
positions), not compiled neurons. Evaluated on veto_ceiling.py's positions.

    uv run python scripts/three_structure.py ckpt/11d-quint-bidir-canon-120k.pt --fit 0:30 --out x.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt, prompts
from pinwheel.interp.hooks import capture
from pinwheel.qa import load_set

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import Write, mass, rule_set
from grow_16c import greedy_move, referee
from grow_plant import game_slice
from plant_games import GAMES, allowed


def site(model, x, pos, block=3):
    """The input of blocks[block].mlp at the cell tokens, and the residual entering block block + 1."""
    got = []
    hd = model.blocks[block].mlp.register_forward_pre_hook(lambda m, a: got.append(a[0][:, pos].float()))
    try:
        with capture(model, "resid", [block + 1]) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
            model(x, last=True)
    finally:
        hd.remove()
    return got[0], rs[block + 1][0][:, pos].float()


def ridge(X, Y, lam=1e-2):
    X1 = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    A = X1.T @ X1
    A += lam * A.diagonal().mean() * torch.eye(len(A), device=X.device)
    W = torch.linalg.solve(A, X1.T @ Y)
    return lambda Z: torch.cat([Z, torch.ones(*Z.shape[:-1], 1, device=Z.device)], -1) @ W


def classifier(X, y):
    """Ridge on {0, 1}, cut where the balanced accuracy on (X, y) is best."""
    f = ridge(X, y[:, None].float())
    s = f(X)[:, 0]
    s_sorted, order = s.sort()
    ys = y[order].float()
    # cut after the i-th smallest score: vetoed are those above it
    tp = ys.sum() - ys.cumsum(0)
    tn = (1 - ys).cumsum(0)
    t = s_sorted[(tp / ys.sum() + tn / (1 - ys).sum()).argmax()]
    return lambda Z: f(Z)[..., 0] > t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--fit", default="0:30", help="whole fit games start:end")
    ap.add_argument("--rule", default="three")
    ap.add_argument("--set", default="othello-threerule-eval1000")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--c", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    G, rule = GAMES["othello"], args.rule
    base, _, tok = load_ckpt(args.base, "cuda")
    base.eval()
    ans = G.answer(tok)

    s, e = map(int, args.fit.split(":"))
    items, _ = game_slice(G, s, e, 0)
    sts = [G.state(it) for it in items]
    x = prompts(tok, items).cuda()
    cells = torch.stack([G.cells(st) for st in sts]).cuda()
    fav = torch.stack([G.favoured(st) for st in sts]).cuda()
    parts = torch.stack([G.parts(st).bool() for st in sts]).cuda() & cells[..., None]
    F, R4 = site(base, x, G.pos)
    u = R4[fav].mean(0) - R4[cells & ~fav].mean(0)
    probe = ridge(F[cells], parts[cells].float() * 2 - 1)
    pacc = ((probe(F[cells]) > 0) == parts[cells]).float().mean(0)
    print(f"[structure] fit games {s}-{e}: {len(x)} positions; per-direction probe accuracy on them "
          + " ".join(f"{a:.4f}" for a in pacc.tolist()), flush=True)
    feats = {"A": lambda Z: Z, "B-soft": lambda Z: probe(Z), "B": lambda Z: (probe(Z) > 0).float()}

    # evaluation positions (veto_ceiling.py's)
    ev = load_set(args.set)
    ev_sts = [G.state(it) for it in ev]
    ok = torch.stack([allowed(G, st, rule) for st in ev_sts])
    efav = torch.stack([G.favoured(st) for st in ev_sts])
    kept = ((ok & efav).any(1) & (efav & ~ok).any(1)).nonzero()[:, 0].tolist()
    data = rule_set(G, tok, ev, rule, n_max=len(ev))
    nl = torch.stack([G.parts(ev_sts[i]).sum(1) for i in kept]) * data.cells
    Fe, _ = site(base, data.x.cuda(), G.pos)

    res = {"fit": args.fit, "c": args.c, "probe_acc": pacc.tolist(), "eval_n": len(data.x), "runs": {}}
    for name, feat in feats.items():
        Xall = feat(F)  # (N, 64, k)
        lab_x, lab_y = [], []
        veto = torch.zeros_like(cells)
        hist = []
        for r in range(args.rounds):
            model = Write(base, 4, args.c, veto, u, G.pos) if r else base
            mv = greedy_move(model, x, *ans, batch_size=len(x)).cuda()
            good = mv >= 0
            verdict = referee(G, sts, mv.cpu(), rule).cuda()
            idx = good.nonzero()[:, 0]
            lab_x.append(Xall[idx, mv[idx]])
            lab_y.append(~verdict[idx])
            hist.append(verdict.float().mean().item())
            clf = classifier(torch.cat(lab_x), torch.cat(lab_y))
            veto = clf(Xall) & cells
        pred = clf(feat(Fe)).cpu() & data.cells
        rates = {c: mass(Write(base, 4, c, pred, u, G.pos), data)[1] for c in (2.0, args.c, 5.0)}
        miss2 = (~pred & (nl == 2)).sum().item() / (nl == 2).sum().item()
        false3 = (pred & (nl == 3)).sum().item() / (nl == 3).sum().item()
        res["runs"][name] = {"fit_pass_by_round": hist, "n_labels": int(sum(len(y) for y in lab_y)),
                             "eval": rates, "miss_2lines": miss2, "false_veto_3lines": false3}
        print(f"  {name:6s}: fit pass by round " + " ".join(f"{h:.3f}" for h in hist)
              + f"; eval greedy c=2/{args.c:g}/5 " + " / ".join(f"{v:.3f}" for v in rates.values())
              + f"; misses on 2-line cells {miss2:.3f}, false vetoes on 3-line cells {false3:.3f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
