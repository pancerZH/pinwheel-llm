"""Stage 16c: which cells a grown three-line veto misreads, and what the base's residual makes of each line.

On the evaluation positions of veto_ceiling.py, at every empty cell: through which of the 8 directions it is legal
(a line), and through which an opponent run starts but is not sealed (an open line). Then
  count     a linear readout of the number of lines from the base's residual at the inputs of blocks 3 and 4
            (raw, and divided by its RMS as the MLPs see it), out of fold over positions: its mean by the true number,
            and how much each direction's line adds to it (least squares on the 8 directions)
  probes    each direction's line read linearly at the same places, out of fold: AUROC
  grown     each grown model's veto v (as in veto_ceiling.py): on cells with 3 lines (where it should be 0) and with 2
            (where it should be full), by the directions among their lines and by their number of open lines

    uv run python scripts/three_errors.py ckpt/11d-quint-bidir-canon-120k.pt ckpt/16cc-three-g30-s0.pt --out x.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import auroc, load_ckpt
from pinwheel.interp.othello import DIRS, NAMES
from pinwheel.qa import load_set

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import rule_set
from plant_games import GAMES, allowed
from veto_ceiling import resid_at


def open_lines(me, opp):
    """(64, 8): an opponent run starts next to the empty cell in direction d and is not sealed by our disc."""
    out = torch.zeros(64, 8, dtype=torch.bool)
    for s in range(64):
        if (me | opp) >> s & 1:
            continue
        r, c = divmod(s, 8)
        for j, (dr, dc) in enumerate(DIRS):
            rr, cc, n = r + dr, c + dc, 0
            while 0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1:
                rr, cc, n = rr + dr, cc + dc, n + 1
            out[s, j] = n > 0 and not (0 <= rr < 8 and 0 <= cc < 8 and me >> (rr * 8 + cc) & 1)
    return out


def oof_ridge(X, Y, fold, lam=1e-2):
    """Out-of-fold ridge predictions; lam is relative to the mean diagonal of X'X (fixed in advance)."""
    out = torch.zeros(Y.shape, device=X.device)
    for f in fold.unique():
        tr, te = fold != f, fold == f
        A = X[tr].T @ X[tr]
        A += lam * A.diagonal().mean() * torch.eye(len(A), device=X.device)
        out[te] = X[te] @ torch.linalg.solve(A, X[tr].T @ Y[tr])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("grown", nargs="*")
    ap.add_argument("--set", default="othello-threerule-eval1000")
    ap.add_argument("--rule", default="three")
    ap.add_argument("--blocks", default="3,4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    G = GAMES["othello"]
    base, _, tok = load_ckpt(args.base, "cuda")
    base.eval()
    items = load_set(args.set)
    sts = [G.state(it) for it in items]
    ok = torch.stack([allowed(G, st, args.rule) for st in sts])
    fav = torch.stack([G.favoured(st) for st in sts])
    kept = ((ok & fav).any(1) & (fav & ~ok).any(1)).nonzero()[:, 0].tolist()
    data = rule_set(G, tok, items, args.rule, n_max=len(items))
    x = data.x.cuda()
    leg = torch.stack([G.parts(sts[i]).bool() for i in kept]) & data.cells[..., None]  # (N, 64, 8)
    opn = torch.stack([open_lines(*sts[i]) for i in kept]) & data.cells[..., None]
    nl, no = leg.sum(-1), opn.sum(-1)
    emp = data.cells
    fold = (torch.arange(len(x)) * 5 // len(x))[:, None].expand_as(emp)[emp].cuda()
    L8, nl_e = leg[emp].float().cuda(), nl[emp].float().cuda()
    print(f"[three] {len(x)} positions, {int(emp.sum())} empty cells; lines 0-5+: "
          + " ".join(str(int(((nl == k) if k < 5 else (nl >= 5))[emp].sum())) for k in range(6)), flush=True)

    res = {"set": args.set, "n": len(x), "count": {}, "probe_auroc": {}, "grown": {}}
    for B in map(int, args.blocks.split(",")):
        h = resid_at(base, x, B, G.pos)[emp.cuda()]
        for name, X in (("raw", h), ("rms", h / h.square().mean(-1, keepdim=True).sqrt())):
            X1 = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
            g = oof_ridge(X1, nl_e[:, None], fold)[:, 0]
            by_k = [g[(nl_e == k) if k < 5 else (nl_e >= 5)].mean().item() for k in range(6)]
            has = nl_e > 0
            D = torch.cat([L8[has], torch.ones(int(has.sum()), 1, device=X.device)], 1)
            w = torch.linalg.lstsq(D, g[has][:, None]).solution[:, 0].tolist()
            pa = oof_ridge(X1, L8 * 2 - 1, fold)
            res["count"][f"{B}-{name}"] = {"mean_by_lines": by_k, "per_direction": dict(zip(NAMES, w[:8])),
                                           "sd_at_2": g[nl_e == 2].std().item(), "sd_at_3": g[nl_e == 3].std().item()}
            res["probe_auroc"][f"{B}-{name}"] = {d: auroc(pa[:, j].cpu(), L8[:, j].cpu()) for j, d in enumerate(NAMES)}
            print(f"  block {B} {name}: count read by true lines 0-5+ " + " ".join(f"{v:.2f}" for v in by_k)
                  + f" (sd at 2 {res['count'][f'{B}-{name}']['sd_at_2']:.2f}, at 3 "
                  f"{res['count'][f'{B}-{name}']['sd_at_3']:.2f}); each line adds "
                  + " ".join(f"{d} {v:.2f}" for d, v in zip(NAMES, w[:8])), flush=True)
            print("    probe AUROC " + " ".join(f"{d} {v:.3f}" for d, v in res["probe_auroc"][f"{B}-{name}"].items()),
                  flush=True)
        del h

    B = 4
    hB = resid_at(base, x, B, G.pos)
    for path in args.grown:
        model, _, _ = load_ckpt(path, "cuda")
        model.eval()
        meta = torch.load(path, map_location="cpu", weights_only=False)
        meta = meta.get("grow16c") or meta.get("grow16b")
        ug = meta["u_cell"].float().cuda()
        v = (-(resid_at(model, x, B + 1, G.pos) - hB) @ ug / ug.square().sum()).cpu()
        r = {"by_dir": {}, "by_open": {}}
        for k in (2, 3):
            m = emp & (nl == k)
            r["by_dir"][k] = {d: {"n": int((m & leg[..., j]).sum()), "mean": v[m & leg[..., j]].mean().item(),
                                  "p10": v[m & leg[..., j]].quantile(0.1).item(),
                                  "p90": v[m & leg[..., j]].quantile(0.9).item()} for j, d in enumerate(NAMES)}
            r["by_open"][k] = {o: {"n": int((m & (no == o)).sum()), "mean": v[m & (no == o)].mean().item()}
                               for o in range(4) if (m & (no == o)).any()}
        res["grown"][path] = r
        print(f"\n  {Path(path).stem}")
        for k, tail in ((3, "p90"), (2, "p10")):
            print(f"    {k} lines, v mean/{tail} by a direction among them: " + "  ".join(
                f"{d} {s['mean']:.2f}/{s[tail]:.2f}" for d, s in r["by_dir"][k].items()))
            print(f"    {k} lines, v mean by open lines: " + "  ".join(
                f"{o}: {s['mean']:.2f} (n {s['n']})" for o, s in r["by_open"][k].items()), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
