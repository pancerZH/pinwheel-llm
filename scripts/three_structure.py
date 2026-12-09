"""Stage 16c: does the three-line veto get better if each direction is thresholded before counting?

As 16c-2 (grow_16c2.py) at b=3: features are the input of blocks[3].mlp (after block 3's attention) at the cell
tokens, the veto is written into block 4's input, labels come only from the referee's 1-bit verdict on the model's
own greedy move, accumulated over rounds (round 0: the base). Only the readout differs:
  A       the 640-d features, read linearly
  B-soft  8 per-direction linear probes first (fitted on the old rule's per-direction labels: through which
          directions the cell is legal under the normal rule, free and dense on ordinary positions), read linearly
  B       the 8 probes thresholded at 0 first, then read linearly
  BN      as B, the probes one SiLU hidden layer each (shared) instead of linear, thresholded at logit 0
  B-count, BN-count (a diagnostic: it uses the rule) the thresholded probes counted against the rule's own threshold
Every readout is ridge on {0, 1} (1: rejected) or class-balanced logistic regression, with its cut at the best balanced
accuracy on its own labels. --sites moves the read (blocks[r].mlp's input) and the write (block w's input) apart. The
write is a hook adding -c u at block w's input to the cells read as vetoed (u: the base's decision bus there on the
fit positions), not compiled neurons; --writes soft weighs it by sigmoid(slope (z - cut)) instead. Evaluated on
veto_ceiling.py's positions; --diag reports the per-direction probes' errors by the cell's true line count.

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


def site(model, x, pos, rb, wb):
    """The input of blocks[rb].mlp at the cell tokens, and the residual entering block wb there."""
    got = []
    hd = model.blocks[rb].mlp.register_forward_pre_hook(lambda m, a: got.append(a[0][:, pos].float()))
    try:
        with capture(model, "resid", [wb]) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
            model(x, last=True)
    finally:
        hd.remove()
    return got[0], rs[wb][0][:, pos].float()


def ridge(X, Y, lam=1e-2):
    X1 = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    A = X1.T @ X1
    A += lam * A.diagonal().mean() * torch.eye(len(A), device=X.device)
    W = torch.linalg.solve(A, X1.T @ Y)
    return lambda Z: torch.cat([Z, torch.ones(*Z.shape[:-1], 1, device=Z.device)], -1) @ W


def logistic(X, y, lam=1e-2, iters=30):
    """Class-balanced L2 logistic regression by Newton steps (the L2 on the scale of ridge's, Hessian weight <= 1/4)."""
    X1 = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    yf = y.float()
    wc = torch.where(y, 0.5 / yf.mean(), 0.5 / (1 - yf.mean()))
    R = lam * 0.25 * (X1.T @ X1).diagonal().mean() * torch.eye(X1.size(1), device=X.device)
    beta = torch.zeros(X1.size(1), device=X.device)
    for _ in range(iters):
        p = torch.sigmoid(X1 @ beta)
        H = X1.T @ (X1 * (wc * p * (1 - p))[:, None]) + R
        beta -= torch.linalg.solve(H, X1.T @ (wc * (p - yf)) + R @ beta)
    return lambda Z: (torch.cat([Z, torch.ones(*Z.shape[:-1], 1, device=Z.device)], -1) @ beta)[..., None]


def mlp_probe(X, Y, hidden=64, steps=3000, lr=1e-3, wd=1e-2, seed=0):
    """Per-direction logits from one SiLU hidden layer: unweighted BCE on Y, full-batch AdamW, X standardized."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.size(1), hidden), torch.nn.SiLU(),
                              torch.nn.Linear(hidden, Y.size(1))).to(X.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net((X - mu) / sd), Y.float()).backward()
            opt.step()
    net.requires_grad_(False)
    return lambda Z: net((Z - mu) / sd)


def balanced_cut(s, y):
    """The cut on scores s (above it: positive) with the best balanced accuracy for labels y."""
    s_sorted, order = s.sort()
    ys = y[order].float()
    tp = ys.sum() - ys.cumsum(0)  # cut after the i-th smallest score
    tn = (1 - ys).cumsum(0)
    return s_sorted[(tp / ys.sum() + tn / (1 - ys).sum()).argmax()]


def classifier(X, y, kind="ridge", slope=None):
    """Ridge on {0, 1} or logistic regression, cut where the balanced accuracy on (X, y) is best: the veto's weight is
    1 above the cut (hard), or sigmoid(slope (z - cut)) (soft)."""
    f = ridge(X, y[:, None].float()) if kind == "ridge" else logistic(X, y)
    t = balanced_cut(f(X)[:, 0], y)
    if slope is None:
        return lambda Z: (f(Z)[..., 0] > t).float()
    return lambda Z: torch.sigmoid(slope * (f(Z)[..., 0] - t))


def errors_by_lines(P, cut, parts, nl):
    """Per cell group of the true line count (1, 2, 3, >= 4): the rate of lines read on the empty directions, of lines
    missed, and of cells with all eight directions right."""
    pred = P > cut
    out = {}
    for g, m in (("1", nl == 1), ("2", nl == 2), ("3", nl == 3), (">=4", nl >= 4)):
        pr, pa = pred[m], parts[m]
        out[g] = {"n": int(m.sum()), "false_line": (pr & ~pa).float().sum().item() / max((~pa).sum().item(), 1),
                  "missed_line": (~pr & pa).float().sum().item() / max(pa.sum().item(), 1),
                  "all8": (pr == pa).all(-1).float().mean().item()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--fit", default="0:30", help="whole fit games start:end")
    ap.add_argument("--rule", default="three")
    ap.add_argument("--set", default="othello-threerule-eval1000")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--c", type=float, default=3.0)
    ap.add_argument("--sites", default="3:4", help="read block:write block, comma separated")
    ap.add_argument("--kinds", default="A-ridge,B-soft-ridge,B-ridge", help="structure-classifier, or B-count")
    ap.add_argument("--probe_cut", choices=("zero", "balanced"), default="zero",
                    help="each direction's step at 0, or at its best balanced accuracy on the fit positions")
    ap.add_argument("--writes", default="hard", help="hard and/or soft, comma separated")
    ap.add_argument("--slope", type=float, default=2.0, help="the soft write's sigmoid slope on the readout's logit")
    ap.add_argument("--diag", action="store_true", help="per-direction probe errors by the cell's line count")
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
    lines = G.rules[rule][1]  # used by the B-count diagnostic only

    # evaluation positions (veto_ceiling.py's)
    ev = load_set(args.set)
    ev_sts = [G.state(it) for it in ev]
    ok = torch.stack([allowed(G, st, rule) for st in ev_sts])
    efav = torch.stack([G.favoured(st) for st in ev_sts])
    kept = ((ok & efav).any(1) & (efav & ~ok).any(1)).nonzero()[:, 0].tolist()
    data = rule_set(G, tok, ev, rule, n_max=len(ev))
    nl = torch.stack([G.parts(ev_sts[i]).sum(1) for i in kept]) * data.cells
    eparts = torch.stack([G.parts(ev_sts[i]).bool() for i in kept]) & data.cells[..., None]
    print(f"[structure] fit games {s}-{e}: {len(x)} positions; eval {len(data.x)} positions", flush=True)

    res = {"fit": args.fit, "c": args.c, "probe_cut": args.probe_cut, "slope": args.slope, "eval_n": len(data.x), "sites": {}}
    for sw in args.sites.split(","):
        rb, wb = map(int, sw.split(":"))
        F, Rw = site(base, x, G.pos, rb, wb)
        Fe, _ = site(base, data.x.cuda(), G.pos, rb, wb)
        u = Rw[fav].mean(0) - Rw[cells & ~fav].mean(0)
        probe = ridge(F[cells], parts[cells].float() * 2 - 1)
        P = probe(F[cells])
        cut = (torch.stack([balanced_cut(P[:, j], parts[cells][:, j]) for j in range(P.size(1))])
               if args.probe_cut == "balanced" else torch.zeros(P.size(1), device=P.device))
        pacc = ((P > cut) == parts[cells]).float().mean(0)
        rec = ((P > cut) & parts[cells]).float().sum(0) / parts[cells].float().sum(0)
        nlp = mlp_probe(F[cells], parts[cells]) if any(k.startswith("BN") for k in args.kinds.split(",")) else None
        feats = {"A": lambda Z: Z, "B-soft": lambda Z, p=probe: p(Z),
                 "B": lambda Z, p=probe, t=cut: (p(Z) > t).float(),
                 "BN": lambda Z, p=nlp: (p(Z) > 0).float()}
        out = res["sites"][sw] = {"probe_acc": pacc.tolist(), "probe_recall": rec.tolist(), "runs": {}}
        print(f" read {rb} write {wb}: per-direction probe accuracy " + " ".join(f"{a:.4f}" for a in pacc.tolist())
              + "; recall on the lines " + " ".join(f"{a:.3f}" for a in rec.tolist()), flush=True)
        if args.diag:
            fnl = parts[cells].sum(-1)
            ec = data.cells.cuda()
            Pe = probe(Fe[ec])
            for cname, c0 in (("zero", torch.zeros_like(cut)),
                              ("balanced", torch.stack([balanced_cut(P[:, j], parts[cells][:, j])
                                                        for j in range(P.size(1))]))):
                d = out.setdefault("diag", {})[cname] = {
                    "fit": errors_by_lines(P, c0, parts[cells], fnl),
                    "eval": errors_by_lines(Pe, c0, eparts.cuda()[ec], nl.cuda()[ec])}
            if nlp is not None:
                z = torch.zeros(P.size(1), device=P.device)
                out["diag"]["nonlinear"] = {"fit": errors_by_lines(nlp(F[cells]), z, parts[cells], fnl),
                                            "eval": errors_by_lines(nlp(Fe[ec]), z, eparts.cuda()[ec], nl.cuda()[ec])}
            for cname, d in out["diag"].items():
                for where in ("fit", "eval"):
                    print(f"  diag {cname:8s} {where:4s}: " + "; ".join(
                        f"{g} lines (n {v['n']}) false {v['false_line']:.4f} missed {v['missed_line']:.4f} "
                        f"all8 {v['all8']:.3f}" for g, v in d[where].items()), flush=True)
        for kind, wr in ((k, w) for k in args.kinds.split(",") for w in args.writes.split(",")):
            slope = args.slope if wr == "soft" else None
            hist = []
            if kind.endswith("-count"):  # the rule's own count on the thresholded probes (a diagnostic)
                if wr == "soft":
                    continue
                steps = feats[kind[:-len("-count")]](Fe)
                pred = ((steps.sum(-1) <= lines).cpu() & data.cells).float()
            else:
                struct, how = kind.rsplit("-", 1)
                Xall = feats[struct](F)
                lab_x, lab_y = [], []
                veto = torch.zeros_like(cells, dtype=torch.float)
                for r in range(args.rounds):
                    model = Write(base, wb, args.c, veto, u, G.pos) if r else base
                    mv = greedy_move(model, x, *ans, batch_size=len(x)).cuda()
                    verdict = referee(G, sts, mv.cpu(), rule).cuda()
                    idx = (mv >= 0).nonzero()[:, 0]
                    lab_x.append(Xall[idx, mv[idx]])
                    lab_y.append(~verdict[idx])
                    hist.append(verdict.float().mean().item())
                    clf = classifier(torch.cat(lab_x), torch.cat(lab_y), how, slope)
                    veto = clf(Xall) * cells
                pred = clf(feats[struct](Fe)).cpu() * data.cells
            rate = mass(Write(base, wb, args.c, pred, u, G.pos), data)[1]
            # the veto's mean weight missing on 2-line cells and given to 3-line cells
            miss2 = (1 - pred)[nl == 2].mean().item()
            false3 = pred[nl == 3].mean().item()
            name = kind if wr == "hard" else f"{kind}+soft"
            out["runs"][name] = {"fit_pass_by_round": hist, "eval": rate, "miss_2lines": miss2,
                                 "false_veto_3lines": false3}
            print(f"  {name:18s}: eval {rate:.3f}; misses on 2-line cells {miss2:.3f}, false vetoes on 3-line cells "
                  f"{false3:.3f}; fit pass by round " + " ".join(f"{h:.3f}" for h in hist), flush=True)
        del F, Fe, Rw
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
