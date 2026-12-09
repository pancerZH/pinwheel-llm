"""Stage 17b: a Game of Life model whose world switches rule grows SwiGLU neurons until it stops being surprised.

No rule and no labels go in: only boards of the new world and what followed them (observations), and boards of the
old world (the model's own decisions there give the write direction u). Every round:

  1. the model as it is now (with the neurons grown so far) answers the observed boards; the cells it gets wrong are
     its surprise: wrongly dead (the new world made them alive) or wrongly alive;
  2. for each kind with something to gain, a ridge readout g of block B's MLP input at the answer positions (the
     positions that predict a cell) is fitted to those cells (both classes weighted equally, strength by 5-fold
     cross-validation over boards), with the interval of its scores of the best net gain (cells fixed minus cells
     broken, out of fold);
  3. g is compiled into four neurons appended to block B's MLP: a window of g, scaled by e, written along +-c u, and
     kept if fewer held-out observed boards are answered wrong.

With --split state (the default) the surprises are fitted apart by the cell's own state in the observed board (dead
cells that came alive, live cells that survived, ...): that state is part of the observation, not a label, and one
readout cannot cover two regions (Day & Night: dead cells with 6+ neighbours and live ones with 4 or 6+ both came
alive where the model said dead; fitted as one class the growth never converged). A readout's write covers the
interval of its scores with the best out-of-fold net gain, a window of four neurons (a step up and one down), so a
band of a count fits one readout; an open end is closed a span of the targets' scores past them (open steps fire on
text). The readouts have no intercept, so what is fitted to 0 on text is what the neurons compare. When a readout
recalls under 90% of its targets, or its interval holds over 5% as many non-targets, they are also split in two by
k-means on their features and fitted apart, if that gains more. A unit is kept only if its out-of-fold net gain is at
least --min_gain cells and 5% of its targets. The units of a round are tried in order of their gain, each kept only if
the count of observed boards answered wrong fell by at least 1% among those held out from the fitting (--holdout, the
last fifth by default: every readout and threshold comes from the others; whole boards, so a broken answer format
counts too); it stops when a round keeps none (early stopping on observations alone). e is a ridge readout (no
intercept: the projections have none) of "an answer position that predicts a cell", fitted to 1 there and 0 on every
other token of Life sequences and of text (the cells weigh half, the other Life tokens and text a quarter each), so
the step is near 0 away from the cells. Every readout is also fitted on --text_neg text tokens and as many other
tokens of the Life sequences (fitted to 0), with the loosest of --tries text constraints (its weight in the fit, and
what the text is fitted to: below 0 leaves a margin under the windows) whose units fire on held-out text under
--text_budget: a narrow window high above 0 needs none and loses readout precision to one (HighLife 99.0% boards with
the loosest, 98.0% with the strictest), a wide low one leaks on text without it (B3/S2 bpb +0.04). With --neutral (the
default) a readout is fitted and scored without the cells the model already answers right in its write's direction
(alive for a write toward alive): pushing them further breaks nothing, and leaving them out lets a band of a count be
a step (live cells with 2 neighbours die in Day & Night: a step below 3, the cells with 0 or 1 already answered dead).
u is the mean residual leaving block B at cells the model answers alive minus dead, on old-world boards. The step is
compile_plant's rise: (silu(k (z - lo c)) - silu(k (z - hi c))) / (k (hi - lo)), times e, for z = x w, with c = x w_c
a direction near 1 everywhere and steadiest at the cells (sd about 1% there, where e varies 5%: a narrow window
compared with t e missed a third of its cells).

A world can switch again (stage 17c): a model grown before keeps its units (the neurons each kept readout became) and
its u (computed again, u would also carry their writes). With --prune (the default) each of its units is first
switched off for good unless more held-out observed boards or cells are then answered wrong (cells too: right after
a switch nearly every board is wrong, and Day & Night lost the unit HighLife grew for it with boards alone), and the
rounds grow what the new world still needs; with --prune 0 the new units are only added to the old.

    uv run python scripts/life_grow.py ckpt/17a-life-bidir-1m-replay.pt --rule B36/S23 --out ckpt/17b-highlife.pt
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # its solves are 640 x 640: 16 threads made them 50-100 times slower

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from life_rule_write import (  # noqa: E402
    EVAL_SEED_START, FIT_SEED_START, OLD_SEED_START, Boards, entry_masks, ridge_cv, run, table,
)

from pinwheel import life  # noqa: E402
from pinwheel.model import GPT, GPTConfig  # noqa: E402
from pinwheel.tokenizer import load_tokenizer  # noqa: E402


@torch.no_grad()
def mlp_inputs(model, ids, block, batch=100):
    """Block `block`'s MLP input (after mlp_norm) at every position: (N, T, d) on the CPU."""
    got = []
    h = model.blocks[block].mlp.register_forward_pre_hook(lambda m, a: got.append(a[0].float().cpu()))
    try:
        for k in range(0, len(ids), batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(ids[k : k + batch].cuda())
    finally:
        h.remove()
    return torch.cat(got)


def text_ids(n, T, data="data/tok8192/fineweb-edu/val.bin", seed=0):
    tokens = np.memmap(data, dtype=np.uint16, mode="r")
    starts = np.random.default_rng(seed).integers(0, len(tokens) - T, n)
    return torch.tensor(np.stack([tokens[s : s + T] for s in starts]).astype(np.int64))


def solve(X, y, wt, alpha, chunk=50_000):
    """Weighted ridge without intercept (the projections have no bias), float64 on the GPU, X^T W X built in chunks."""
    wt = wt / wt.sum()
    d = X.size(1)
    A = torch.zeros(d, d, dtype=torch.float64, device="cuda")
    B = torch.zeros(d, dtype=torch.float64, device="cuda")
    for k in range(0, len(X), chunk):
        x = X[k : k + chunk].cuda().double()
        w = wt[k : k + chunk].cuda().double()
        A += x.T @ (x * w[:, None])
        B += x.T @ (w * y[k : k + chunk].cuda().double())
    return torch.linalg.solve(A + alpha * torch.eye(d, dtype=torch.float64, device="cuda"), B)


class Grower:
    def __init__(self, ckpt, block, c, k_sharp):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.ck, self.block, self.c, self.k_sharp = ck, block, c, k_sharp
        self.cfg, self.sd = dict(ck["model_config"]), dict(ck["model"])
        self.units, self.u = [], None  # each unit a list of neuron pairs (gate (2, d), up (2, d), down (d, 2))
        if "grown" in ck:  # grown before: its units come off the base weights, and its u is kept
            gr, d_ff = ck["grown"], self.cfg["d_ff"] - ck["grown"]["neurons"]
            assert gr["block"] == block and "units" in gr, "a model grown elsewhere, or before units were recorded"
            for b in range(self.cfg["n_layer"]):
                p = f"blocks.{b}.mlp."
                g, up, dn = (self.sd[p + k] for k in ("w_gate.weight", "w_up.weight", "w_down.weight"))
                if b == block:
                    pairs = iter([(g[i : i + 2], up[i : i + 2], dn[:, i : i + 2]) for i in range(d_ff, len(g), 2)])
                self.sd[p + "w_gate.weight"], self.sd[p + "w_up.weight"] = g[:d_ff], up[:d_ff]
                self.sd[p + "w_down.weight"] = dn[:, :d_ff]
            self.cfg["d_ff"], self.u = d_ff, gr["u"]
            self.units = [[next(pairs) for _ in range(k)] for k in gr["units"]]
        self.tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
        self.model = self.build()

    @property
    def neurons(self):
        return [pair for un in self.units for pair in un]

    def build(self, scale=1.0):
        """The model with the units, their writes `scale` times as strong (another c for units compiled at this one)."""
        n, d_ff = 2 * len(self.neurons), self.cfg["d_ff"]
        sd = dict(self.sd)
        for b in range(self.cfg["n_layer"]):
            p = f"blocks.{b}.mlp."
            g, u, dn = sd[p + "w_gate.weight"], sd[p + "w_up.weight"], sd[p + "w_down.weight"]
            extra_g, extra_u = torch.zeros(n, g.size(1)), torch.zeros(n, u.size(1))
            extra_d = torch.zeros(dn.size(0), n)
            if b == self.block and n:
                extra_g = torch.cat([x[0] for x in self.neurons])
                extra_u = torch.cat([x[1] for x in self.neurons])
                extra_d = scale * torch.cat([x[2] for x in self.neurons], 1)
            sd[p + "w_gate.weight"] = torch.cat([g, extra_g.to(g.dtype)])
            sd[p + "w_up.weight"] = torch.cat([u, extra_u.to(u.dtype)])
            sd[p + "w_down.weight"] = torch.cat([dn, extra_d.to(dn.dtype)], 1)
        m = GPT(GPTConfig(**{**self.cfg, "d_ff": d_ff + n})).cuda()
        m.load_state_dict(sd)
        self.state = sd
        return m.eval()

    def pair(self, w_z, w_c, w_e, lo, hi, sign, u):
        """Two neurons: e rise(z / c, lo, hi, k), written along sign c u (c = x w_c, a constant at the cells)."""
        k = self.k_sharp / (hi - lo)
        gate = torch.stack([k * (w_z - lo * w_c), k * (w_z - hi * w_c)])
        up = torch.stack([w_e, -w_e]) / (k * (hi - lo))
        down = (sign * self.c * u)[:, None].repeat(1, 2)
        return gate.float().cpu(), up.float().cpu(), down.float().cpu()

    def save(self, path, note):
        n = 2 * len(self.neurons)
        torch.save({**self.ck, "model": self.state, "model_config": {**self.cfg, "d_ff": self.cfg["d_ff"] + n},
                    "grown": {"block": self.block, "neurons": n, "units": [len(un) for un in self.units], "u": self.u,
                              "note": note}}, path)


def best_interval(s, y):
    """The score interval (t1, t2] holding the most targets minus non-targets (maximum subarray over the sorted
    scores): (t1, t2, net), t1 = -inf / t2 = inf for an open end. y: +1 target, -1 non-target, 0 neutral."""
    order = np.argsort(s)
    v, ss = y[order], s[order]
    best, cur, i0, bi, bj = 0, 0, 0, 0, -1
    for i, x in enumerate(v):
        if cur <= 0:
            cur, i0 = 0, i
        cur += x
        if cur > best:
            best, bi, bj = cur, i0, i
    if bj < 0:
        return -np.inf, np.inf, 0
    t1 = -np.inf if bi == 0 else (ss[bi - 1] + ss[bi]) / 2
    t2 = np.inf if bj == len(ss) - 1 else (ss[bj] + ss[bj + 1]) / 2
    return t1, t2, int(best)


def kmeans2(Z, iters=30):
    """Two clusters of the rows of Z (standardized), from the two rows farthest apart along the top direction."""
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    top = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]
    proj = Z @ top
    cent = np.stack([Z[np.argmin(proj)], Z[np.argmax(proj)]])
    for _ in range(iters):
        lab = np.argmin(((Z[:, None] - cent[None]) ** 2).sum(-1), 1)
        cent = np.stack([Z[lab == k].mean(0) if (lab == k).any() else cent[k] for k in (0, 1)])
    return lab


def unit(X, y_fit, y_net, groups, neg=(None, 0.2, 0.0), cmp=None):
    """A readout fitted to y_fit and its best interval by net gain on y_net (+1/-1/0), out of fold, on the score the
    neurons compile: x w over the comparator cmp (c at each row of X)."""
    # no intercept: the neurons compare x w with t c, so the score fitted on text must be x w itself (an intercept b
    # compiled as b e is not b where e is not 1; one on c, unpenalized, changed nothing)
    w, b, oof, alpha = ridge_cv(X, y_fit.astype(float), groups, Xn=neg[0], neg_share=neg[1], neg_y=neg[2],
                                intercept=False)
    if cmp is not None:  # c is 0.985 at the dead cells with 6 neighbours: the targets sat 1.5% higher than scored
        oof = oof / cmp
    t1, t2, net = best_interval(oof, y_net)
    inside = (oof > t1) & (oof <= t2)
    tgt = oof[inside & y_fit] if (inside & y_fit).any() else oof[y_fit]
    # an open end is closed a span of the targets' scores past the last of them: on tokens far from any cell (text)
    # the score over e is a ratio of two small numbers, and a step open to infinity fires on many of them
    span = tgt.max() - tgt.min() + 1e-6
    t1 = t1 if np.isfinite(t1) else tgt.min() - span
    t2 = t2 if np.isfinite(t2) else tgt.max() + span
    sd = max(oof[y_fit].std(), 1e-6)
    h1 = max(0.5 * (np.quantile(tgt, 0.05) - t1), 1e-3 * sd)
    h2 = max(0.5 * (t2 - np.quantile(tgt, 0.95)), 1e-3 * sd)
    shape = "window"
    info = {"targets": int(y_fit.sum()), "alpha": alpha, "interval": [float(t1), float(t2)], "net": net,
            "shape": shape, "neurons": 4 if shape == "window" else 2,
            "oof_recall": float(np.mean(inside[y_fit])), "oof_false": int(np.sum(inside & (y_net < 0)))}
    return w, b, (t1, h1), (t2, h2), net, info


def fit_units(X, y, groups, min_gain, neg=(None, 0.2, 0.0), cmp=None):
    """One unit for the surprises y, or, when it recalls under 90% of them or its interval also holds over 5% as many
    non-targets, one for each of two clusters of them if that gains more out of fold. A unit is kept if its net gain
    is at least min_gain and 5% of its targets."""
    yn = np.where(y, 1, -1)
    one = unit(X, y, yn, groups, neg, cmp)
    best = [one] if one[4] >= max(min_gain, 0.05 * y.sum()) else []
    if (one[5]["oof_recall"] < 0.9 or one[5]["oof_false"] > 0.05 * y.sum()) and y.sum() >= 20:
        lab = kmeans2(X[y])
        parts = []
        for k in (0, 1):
            yk = np.zeros_like(y)
            yk[np.flatnonzero(y)[lab == k]] = True
            if yk.sum() >= 3:
                parts.append(unit(X, yk, np.where(yk, 1, np.where(y, 0, -1)), groups, neg, cmp))
        parts = [p for p in parts if p[4] >= max(min_gain, 0.05 * p[5]["targets"])]
        if sum(p[4] for p in parts) > sum(p[4] for p in best) + min_gain:
            best = parts
    return best


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--rule", default="B36/S23")
    p.add_argument("--old", default=life.CONWAY)
    p.add_argument("--block", type=int, default=8)
    # where the readouts read and the units write: the answer position that predicts a cell, or the cell's own token
    # in the prompt
    p.add_argument("--site", choices=("answer", "input"), default="answer")
    p.add_argument("--c", type=float, default=4.0)
    p.add_argument("--k", type=float, default=20.0)  # steepness: k (hi - lo)
    p.add_argument("--fit", type=int, default=2000)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--split", choices=("state", "none"), default="state")
    p.add_argument("--min_gain", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)  # which observations (and text samples): a repeat with other data
    p.add_argument("--holdout", type=float, default=0.2)  # share of the observed boards kept for the stopping test
    p.add_argument("--text", type=int, default=1000)  # text windows of 256 tokens: e's zeros, and the readouts'
    p.add_argument("--text_neg", type=int, default=20000)  # text tokens, and as many other Life tokens, that every
    # readout is also fitted to 0 on (a write at the answer's other positions broke its format)
    # the text constraints tried per readout, loosest first: the weight of those tokens in its fit, what text is fitted
    # to (below 0: a margin under the windows); the first whose units fire on held-out text under --text_budget (full
    # writes per token) is kept, else the last
    p.add_argument("--tries", default="0.05:0,0.1:-1")
    p.add_argument("--text_budget", type=float, default=5e-5)
    p.add_argument("--neg_y_life", type=float, default=0.0)  # what the other Life tokens are fitted to
    p.add_argument("--neutral", type=int, default=1)  # leave out the cells a write could only push further the right way
    p.add_argument("--prune", type=int, default=1)  # first switch off the units grown before that the new world needs not
    p.add_argument("--out")
    return p


def subset(B, idx):
    """The boards idx of B (a shallow copy)."""
    S = copy.copy(B)
    idx = np.asarray(idx)
    S.boards = [B.boards[i] for i in idx]
    S.next, S.count, S.state = B.next[idx], B.count[idx], B.state[idx]
    S.ids = B.ids[torch.as_tensor(idx)]
    return S


def bus(model, D, block, site):
    """u: the residual leaving block B at the site of the cells the model answers alive, minus dead (old world)."""
    (_, _, alive_d), hd = run(model, D, block + 1, site, grab=True)
    hd, alive_d = hd.reshape(-1, hd.size(-1)), torch.as_tensor(alive_d.reshape(-1))
    return hd[alive_d].mean(0) - hd[~alive_d].mean(0)


def context(G, F, site, a, n_other):
    """What the readouts need at block B and the site, none of it from what the new world did: e, c, the text and
    other Life tokens every readout is also fitted to, held-out text, and the features at the site of every observed
    board. n_other: the leading boards whose other tokens are fitted to 0."""
    base, pos = G.model, F.positions(site)
    # e: 1 at the site's positions, 0 at every other token of Life sequences and of text
    XF = mlp_inputs(base, F.ids, G.block)  # (N, T, d)
    XT = mlp_inputs(base, text_ids(a.text, 256), G.block)
    is_t = torch.zeros(XF.shape[:2], dtype=torch.bool)
    is_t[:, pos] = True
    ne = min(len(F.boards), 1000)  # e needs no more boards (and all of 5000 would not fit on the GPU)
    Xl = XF[:ne].reshape(-1, XF.size(-1))
    yl = is_t[:ne].reshape(-1).float()
    Xe = torch.cat([Xl, XT.reshape(-1, XT.size(-1))])
    ye = torch.cat([yl, torch.zeros(XT.shape[0] * XT.shape[1])])
    nt = XT.shape[0] * XT.shape[1]  # cells half the weight, the rest of the Life tokens a quarter, text a quarter
    wt = torch.cat([torch.where(yl > 0, 0.5 / yl.sum(), 0.25 / (1 - yl).sum()), torch.full((nt,), 0.25 / nt)])
    w_e = solve(Xe, ye, wt, 1e-3)
    e_at = lambda X: torch.cat([(x.cuda().double() @ w_e).float().cpu() for x in X.split(100_000)])  # noqa: E731
    eF, eT = e_at(XF.reshape(-1, XF.size(-1))).reshape(XF.shape[:2]), e_at(XT.reshape(-1, XT.size(-1)))
    print(f"e: at the cells mean {eF[is_t].mean():.3f} (1% {eF[is_t].quantile(0.01):.3f}), other Life tokens "
          f"99.9% {eF[~is_t].abs().quantile(0.999):.3f}, text 99.9% {eT.abs().quantile(0.999):.3f}", flush=True)

    # c: a direction near 1 everywhere, steadiest at the site's positions (weight 0.95 there, the rest split between
    # the other Life tokens and text); the neurons compare a readout with t c. e varies 5% at the cells (it must also
    # be 0 elsewhere) and a narrow window compared with t e missed a third of its cells; a c fitted at the cells alone
    # is near 0 on some text, where it put the thresholds near 0
    gen = torch.Generator().manual_seed(a.seed)
    XTf = XT.reshape(-1, XT.size(-1))
    XO = XF[:n_other][~is_t[:n_other]]  # the other tokens of the Life sequences fitted on
    perm = torch.randperm(len(XTf), generator=gen)
    XTn = XTf[perm[: a.text_neg]]
    XTh = XTf[perm[a.text_neg : a.text_neg + 50_000]].numpy().astype(np.float64)  # held-out text: what a unit fires on
    XOn = XO[torch.randperm(len(XO), generator=gen)[: a.text_neg]]
    Xcell = XF[:ne, pos].reshape(-1, XF.size(-1))
    wt_c = torch.cat([torch.full((len(Xcell),), 0.95 / len(Xcell)), torch.full((len(XOn),), 0.025 / len(XOn)),
                      torch.full((len(XTn),), 0.025 / len(XTn))])
    w_c = solve(torch.cat([Xcell, XOn, XTn]), torch.ones(len(wt_c)), wt_c, 1e-4).float().cpu()
    cF, cT = XF[:, pos].reshape(-1, XF.size(-1)) @ w_c, XTf @ w_c
    print(f"c: at the cells sd {cF.std():.4f} (0.1% {cF.quantile(0.001):.3f}, 99.9% {cF.quantile(0.999):.3f}), text "
          f"0.1% {cT.quantile(0.001):.3f}", flush=True)
    X = XF[:, pos].numpy().astype(np.float64)  # (N, cells, d): the targets' features, fixed across rounds
    del XF, XT
    w_c64 = w_c.numpy().astype(np.float64)
    return {
        "w_e": w_e, "w_c": w_c, "X": X, "cX": X @ w_c64,  # the comparator at each cell
        "Xn": torch.cat([XTn, XOn]).numpy().astype(np.float64), "n_text": len(XTn), "n_other": len(XOn),
        "XTh": XTh, "cTh": XTh @ w_c64, "eTh": np.abs(XTh @ w_e.cpu().numpy()),
        "tries": [tuple(map(float, t.split(":"))) for t in a.tries.split(",")],
    }


def text_fire(ctx, w, t1, t2):
    """A unit's write on held-out text, in full writes per token."""
    r = (ctx["XTh"] @ w) / ctx["cTh"]
    return float(np.mean(ctx["eTh"] * ((r > t1) & (r <= t2))))


def candidates(ctx, X, cX, groups, truth, pa, state, a):
    """Readouts of the surprises (where the answers pa differ from truth) at the fitted boards' cells X, best gain
    first: (name, count, sign, unit), with the loosest text constraint whose units stay quiet on text."""
    wd, wa = truth & ~pa, ~truth & pa
    groups_y = [("plus", wd, 1.0), ("minus", wa, -1.0)]
    if a.split == "state":
        groups_y = [(f"{n}-{'alive' if v else 'dead'}", y & (state == v), sg) for n, y, sg in groups_y for v in (0, 1)]
    cands = []
    for name, y, sign in groups_y:
        if y.sum() < 3:
            continue
        keep = slice(None)
        if a.neutral:  # cells the model already answers right in the write's direction: a push there breaks nothing
            keep = ~((pa & truth) if sign > 0 else (~pa & ~truth))
        for share, ny in ctx["tries"]:
            y_n = np.concatenate([np.full(ctx["n_text"], ny), np.full(ctx["n_other"], a.neg_y_life)])  # text, other Life
            units = fit_units(X[keep], y[keep], groups[keep], a.min_gain, (ctx["Xn"], share, y_n), cX[keep])
            for u_ in units:
                u_[5]["text_fire"], u_[5]["text_constraint"] = text_fire(ctx, u_[0], u_[2][0], u_[3][0]), [share, ny]
            if all(u_[5]["text_fire"] <= a.text_budget for u_ in units):
                break
        for k, unit_ in enumerate(units):
            cands.append((f"{name}-{k}", int(y.sum()), sign, unit_))
    return sorted(cands, key=lambda c: -c[3][4])


def add_unit(G, ctx, cand):
    """Compile a readout's window (or step) into neurons of block B, written along sign c u."""
    _, _, sign, (w, b, t1, t2, _, _) = cand
    new = []
    w_z = torch.tensor(w, dtype=torch.float32) + b * ctx["w_c"]  # b is 0: the readouts have no intercept
    w_c, w_e = ctx["w_c"], ctx["w_e"].float().cpu()
    if np.isfinite(t1[0]):
        new.append(G.pair(w_z, w_c, w_e, t1[0] - t1[1], t1[0] + t1[1], sign, G.u))
    if np.isfinite(t2[0]):  # the upper edge of a window, or the only edge of a falling step
        if np.isfinite(t1[0]):
            new.append(G.pair(w_z, w_c, w_e, t2[0] - t2[1], t2[0] + t2[1], -sign, G.u))
        else:
            new.append(G.pair(-w_z, -w_c, w_e, -t2[0] - t2[1], -t2[0] + t2[1], sign, G.u))
    G.units.append(new)


def surprise_inputs(ctx, F, fit):
    d = ctx["X"].shape[-1]
    return (ctx["X"][fit].reshape(-1, d), ctx["cX"][fit].reshape(-1), np.repeat(np.arange(len(fit)), life.SIZE**2),
            F.next[fit].reshape(-1), F.state[fit].reshape(-1))


def grow(G, ctx, F, fit, hold, a, rounds, after_round=None):
    """17b's rounds: each round's readouts and thresholds come from the surprises on the boards fit, and each unit is
    kept only if the count of boards hold answered wrong then falls by 1% (every unit is kept when hold is empty);
    it stops when a round keeps none. Appends each round's record to `rounds`."""
    Ff, V = subset(F, fit), subset(F, hold) if len(hold) else None
    X, cX, groups, truth, state = surprise_inputs(ctx, F, fit)

    def held_out_wrong():
        return int((~run(G.model, V)[0]).sum()) if V is not None else 0

    for rnd in range(a.rounds):
        _, _, alive = run(G.model, Ff)
        pa = alive.reshape(-1)
        wd, wa = truth & ~pa, ~truth & pa
        val = held_out_wrong()
        entry = {"round": rnd, "wrongly_dead": int(wd.sum()), "wrongly_alive": int(wa.sum()), "held_out": val}
        print(f"round {rnd}: surprises on the {len(fit)} observed boards fitted: {wd.sum()} wrongly dead, {wa.sum()} "
              f"wrongly alive; held-out boards wrong: {val} of {len(hold)}", flush=True)
        grew = 0
        for cand in candidates(ctx, X, cX, groups, truth, pa, state, a):
            name, n_y, _, (_, _, t1, t2, net, info) = cand
            add_unit(G, ctx, cand)
            G.model = G.build()
            v = held_out_wrong()
            info["held_out_after"] = v
            info["kept"] = V is None or v <= val - max(1, 0.01 * val)
            what = (f"{info['neurons']} neurons for {info['targets']} of the {n_y} {name.rsplit('-', 1)[0]} surprises "
                    f"({info['shape']} {t1[0]:.3f}..{t2[0]:.3f}, out-of-fold recall {info['oof_recall']:.3f}, false "
                    f"{info['oof_false']}, net {net}; text {info['text_fire']:.1e} at {info['text_constraint']}; held-out boards wrong "
                    f"{val} -> {v})")
            if info["kept"]:
                val, grew = v, grew + 1
                print(f"  grew {what}", flush=True)
            else:
                G.units.pop()
                G.model = G.build()
                print(f"  tried and dropped {what}", flush=True)
            entry[name] = info
        rounds.append(entry)
        if not grew:
            print("  nothing gained on the held-out boards: stop", flush=True)
            break
        if after_round is not None:
            entry["score"] = after_round(f"after round {rnd}")


def scorer(G, E, S, old, rule):
    """Scores the model as it is now on the new world's boards E and the old world's S."""
    diff = entry_masks(E, old, rule).reshape(len(E.boards), -1) != 0

    def score(tag):
        right, cells, _ = run(G.model, E)
        sr, scells, _ = run(G.model, S)
        r = {"tag": tag, "neurons": 2 * len(G.neurons), "board": float(right.mean()),
             "changed_right": float(cells[diff].mean()), "other_right": float(cells[~diff].mean()),
             "old_world_board": float(sr.mean()), "table": table(E, cells)}
        print(f"  {tag}: {r['neurons']} neurons, new world board {100 * r['board']:.2f}% (changed cells "
              f"{100 * r['changed_right']:.1f}%, others {100 * r['other_right']:.4f}%), old world board "
              f"{100 * r['old_world_board']:.2f}%", flush=True)
        return r
    return score


def main():
    a = parser().parse_args()
    G = Grower(a.ckpt, a.block, a.c, a.k)
    tok = G.tok
    F = Boards(tok, FIT_SEED_START + 100_000 * a.seed, a.fit, a.rule)  # the observations
    D = Boards(tok, OLD_SEED_START, 300, a.old)
    E = Boards(tok, EVAL_SEED_START, a.n, a.rule)
    S = Boards(tok, OLD_SEED_START + 100_000, a.n, a.old)  # the old world, to see what the growth changed there

    u = bus(G.model, D, a.block, a.site)
    if G.u is None:
        G.u = u
    else:  # fixed at the first growth: the units grown since write along it too, and would feed back into it
        print(f"u: kept from the first growth (here it would be {u.norm() / G.u.norm():.4f} times as long, cosine "
              f"{torch.cosine_similarity(u, G.u, 0):.5f})", flush=True)

    nf = a.fit - int(round(a.holdout * a.fit))  # boards the readouts are fitted on; the rest decide when to stop
    ctx = context(G, F, a.site, a, nf)
    res = {"ckpt": a.ckpt, "rule": a.rule, "block": a.block, "site": a.site, "c": a.c, "fit": a.fit, "rounds": []}
    score = scorer(G, E, S, a.old, a.rule)
    res["base"] = score("base")
    V = subset(F, range(nf, a.fit))  # the observed boards held out from the fitting

    def held_out_wrong_cells():  # boards and cells: right after a switch nearly every held-out board is wrong
        right, cells, _ = run(G.model, V)
        return int((~right).sum()), int((~cells).sum())

    if a.prune and G.units:  # each unit grown before is switched off for good unless the held-out boards then get worse
        val, i, res["pruned"] = held_out_wrong_cells(), 0, []
        for j in range(len(G.units)):
            un = G.units.pop(i)
            G.model = G.build()
            v = held_out_wrong_cells()
            if v[0] <= val[0] and v[1] <= val[1]:
                print(f"  pruned unit {j} ({2 * len(un)} neurons): held-out boards, cells wrong {val} -> {v}", flush=True)
                val = v
                res["pruned"].append(j)
            else:
                print(f"  kept unit {j} ({2 * len(un)} neurons): held-out boards, cells wrong {val} -> {v} without it")
                G.units.insert(i, un)
                G.model = G.build()
                i += 1
        res["after_pruning"] = score("after pruning")

    grow(G, ctx, F, np.arange(nf), np.arange(nf, a.fit), a, res["rounds"], after_round=score)
    res["final"] = score("final")
    if a.out:
        G.save(a.out, f"grown for {a.rule} from {a.fit} boards of it, block {a.block}, site {a.site}, c {a.c}")
        Path(a.out).with_suffix(".json").write_text(json.dumps(res))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
