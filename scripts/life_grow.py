"""Stage 17b: a Game of Life model whose world switches rule grows SwiGLU neurons until it stops being surprised.

No rule and no labels go in: only boards of the new world and what followed them (observations), and boards of the
old world (the model's own decisions there give the write direction u). Every round:

  1. the model as it is now (with the neurons grown so far) answers the observed boards; the cells it gets wrong are
     its surprise: wrongly dead (the new world made them alive) or wrongly alive;
  2. for each kind with something to gain, a ridge readout g of block B's MLP input at the answer positions (the
     positions that predict a cell) is fitted to those cells (both classes weighted equally, strength by 5-fold
     cross-validation over boards), with the threshold t of the best net gain (cells fixed minus cells broken);
  3. g is compiled into two neurons appended to block B's MLP: a step of g at t, scaled by e, written along +-c u.

With --split state (the default) the surprises are fitted apart by the cell's own state in the observed board (dead
cells that came alive, live cells that survived, ...): that state is part of the observation, not a label, and one
readout cannot cover two regions (Day & Night: dead cells with 6+ neighbours and live ones with 4 or 6+ both came
alive where the model said dead; fitted as one class the growth never converged). A readout's write covers the interval of its
scores with the best out-of-fold net gain: a step (two neurons) or a window (four: a step up and one down), so a band
of a count fits one readout. When a readout recalls under 90% of its targets, they are also split in two by k-means
on their residuals and fitted apart, if that gains more. A unit is kept only if its out-of-fold net gain is at least
--min_gain cells and 5% of its targets. It stops when a round keeps none, and undoes a round after which the
surprises did not fall on the observed boards held out from the fitting (--holdout, the last fifth by default:
every readout and threshold comes from the others), by at least 1% (early stopping on observations alone). e is a ridge readout (no intercept: the projections have none) of
"an answer position that predicts a cell", fitted to 1 there and 0 on every other token of Life sequences and of
text, so the step is near 0 away from the cells; it also stands in for the constant (the neurons compare g with t e).
u is the mean residual leaving block B at cells the model answers alive minus dead, on old-world boards. The step is
compile_plant's rise: (silu(k (z - lo e)) - silu(k (z - hi e))) / (k (hi - lo)), times e, for z = x (w + b w_e).

    uv run python scripts/life_grow.py ckpt/17a-life-bidir-1m.pt --rule B36/S23 --fit 200 --out ckpt/17b-highlife.pt
"""

import argparse
import json
import sys
from pathlib import Path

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


def solve(X, y, wt, alpha, intercept=True):
    """Weighted ridge (float64 on the GPU)."""
    X, y, wt = (torch.as_tensor(v, dtype=torch.float64, device="cuda") for v in (X, y, wt))
    wt = wt / wt.sum()
    mu = wt @ X if intercept else torch.zeros(X.size(1), dtype=X.dtype, device=X.device)
    ym = wt @ y if intercept else torch.zeros((), dtype=X.dtype, device=X.device)
    Xc = X - mu
    A = Xc.T @ (Xc * wt[:, None]) + alpha * torch.eye(X.size(1), dtype=X.dtype, device=X.device)
    w = torch.linalg.solve(A, Xc.T @ (wt * (y - ym)))
    return w, (ym - mu @ w).item()


class Grower:
    def __init__(self, ckpt, block, c, k_sharp):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.ck, self.block, self.c, self.k_sharp = ck, block, c, k_sharp
        self.cfg, self.sd = ck["model_config"], ck["model"]
        self.neurons = []  # (gate (2, d), up (2, d), down (d, 2))
        self.tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
        self.model = self.build()

    def build(self):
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
                extra_d = torch.cat([x[2] for x in self.neurons], 1)
            sd[p + "w_gate.weight"] = torch.cat([g, extra_g.to(g.dtype)])
            sd[p + "w_up.weight"] = torch.cat([u, extra_u.to(u.dtype)])
            sd[p + "w_down.weight"] = torch.cat([dn, extra_d.to(dn.dtype)], 1)
        m = GPT(GPTConfig(**{**self.cfg, "d_ff": d_ff + n})).cuda()
        m.load_state_dict(sd)
        self.state = sd
        return m.eval()

    def add(self, w_z, w_e, lo, hi, sign, u):
        """Two neurons: e rise(e, z, lo, hi, k), written along sign c u."""
        k = self.k_sharp / (hi - lo)
        gate = torch.stack([k * (w_z - lo * w_e), k * (w_z - hi * w_e)])
        up = torch.stack([w_e, -w_e]) / (k * (hi - lo))
        down = (sign * self.c * u)[:, None].repeat(1, 2)
        self.neurons.append((gate.float().cpu(), up.float().cpu(), down.float().cpu()))
        self.model = self.build()

    def save(self, path, note):
        n = 2 * len(self.neurons)
        torch.save({**self.ck, "model": self.state, "model_config": {**self.cfg, "d_ff": self.cfg["d_ff"] + n},
                    "grown": {"block": self.block, "neurons": n, "note": note}}, path)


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


def unit(X, y_fit, y_net, groups):
    """A readout fitted to y_fit and its best interval by net gain on y_net (+1/-1/0), out of fold."""
    w, b, oof, alpha = ridge_cv(X, y_fit.astype(float), groups)
    t1, t2, net = best_interval(oof, y_net)
    inside = (oof > t1) & (oof <= t2)
    tgt = oof[inside & y_fit] if (inside & y_fit).any() else oof[y_fit]
    sd = max(oof[y_fit].std(), 1e-6)
    h1 = max(0.5 * (np.quantile(tgt, 0.05) - t1), 1e-3 * sd) if np.isfinite(t1) else 0.0
    h2 = max(0.5 * (t2 - np.quantile(tgt, 0.95)), 1e-3 * sd) if np.isfinite(t2) else 0.0
    shape = "window" if np.isfinite(t1) and np.isfinite(t2) else "step"
    info = {"targets": int(y_fit.sum()), "alpha": alpha, "interval": [float(t1), float(t2)], "net": net,
            "shape": shape, "neurons": 4 if shape == "window" else 2,
            "oof_recall": float(np.mean(inside[y_fit])), "oof_false": int(np.sum(inside & (y_net < 0)))}
    return w, b, (t1, h1), (t2, h2), net, info


def fit_units(X, y, groups, min_gain):
    """One unit for the surprises y, or one for each of two clusters of them when that gains more out of fold. A unit
    is kept if its net gain is at least min_gain and 5% of its targets."""
    yn = np.where(y, 1, -1)
    one = unit(X, y, yn, groups)
    best = [one] if one[4] >= max(min_gain, 0.05 * y.sum()) else []
    if one[5]["oof_recall"] < 0.9 and y.sum() >= 20:
        lab = kmeans2(X[y])
        parts = []
        for k in (0, 1):
            yk = np.zeros_like(y)
            yk[np.flatnonzero(y)[lab == k]] = True
            if yk.sum() >= 3:
                parts.append(unit(X, yk, np.where(yk, 1, np.where(y, 0, -1)), groups))
        parts = [p for p in parts if p[4] >= max(min_gain, 0.05 * p[5]["targets"])]
        if sum(p[4] for p in parts) > sum(p[4] for p in best) + min_gain:
            best = parts
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--rule", default="B36/S23")
    p.add_argument("--old", default=life.CONWAY)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--c", type=float, default=4.0)
    p.add_argument("--k", type=float, default=20.0)  # steepness: k (hi - lo)
    p.add_argument("--fit", type=int, default=200)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--split", choices=("state", "none"), default="state")
    p.add_argument("--min_gain", type=int, default=3)
    p.add_argument("--holdout", type=float, default=0.2)  # share of the observed boards kept for the stopping test
    p.add_argument("--text", type=int, default=200)  # text windows of 256 tokens for e's zeros
    p.add_argument("--out")
    a = p.parse_args()
    G = Grower(a.ckpt, a.block, a.c, a.k)
    tok, base = G.tok, G.model
    F = Boards(tok, FIT_SEED_START, a.fit, a.rule)
    D = Boards(tok, OLD_SEED_START, 300, a.old)
    E = Boards(tok, EVAL_SEED_START, a.n, a.rule)
    S = Boards(tok, OLD_SEED_START + 100_000, a.n, a.old)  # the old world, to see what the growth changed there
    pos = F.out

    # u: leaving block B at the cells the model answers alive minus dead, old world
    (_, _, alive_d), hd = run(base, D, a.block + 1, "answer", grab=True)
    hd, alive_d = hd.reshape(-1, hd.size(-1)), torch.as_tensor(alive_d.reshape(-1))
    u = hd[alive_d].mean(0) - hd[~alive_d].mean(0)

    # e: 1 at the answer positions that predict a cell, 0 at every other token of Life sequences and of text
    XF = mlp_inputs(base, F.ids, a.block)  # (N, T, d)
    XT = mlp_inputs(base, text_ids(a.text, 256), a.block)
    is_t = torch.zeros(XF.shape[:2], dtype=torch.bool)
    is_t[:, pos] = True
    ne = min(a.fit, 1000)  # e needs no more boards (and all of 5000 would not fit on the GPU)
    Xe = torch.cat([XF[:ne].reshape(-1, XF.size(-1)), XT.reshape(-1, XT.size(-1))])
    ye = torch.cat([is_t[:ne].reshape(-1).float(), torch.zeros(XT.shape[0] * XT.shape[1])])
    wt = torch.where(ye > 0, 0.5 / ye.sum(), 0.5 / (1 - ye).sum())
    w_e, _ = solve(Xe, ye, wt, 1e-3, intercept=False)
    e_at = lambda X: (X.cuda().double() @ w_e).float().cpu()  # noqa: E731
    eF, eT = e_at(XF.reshape(-1, XF.size(-1))).reshape(XF.shape[:2]), e_at(XT.reshape(-1, XT.size(-1)))
    print(f"e: at the cells mean {eF[is_t].mean():.3f} (1% {eF[is_t].quantile(0.01):.3f}), other Life tokens "
          f"99.9% {eF[~is_t].abs().quantile(0.999):.3f}, text 99.9% {eT.abs().quantile(0.999):.3f}", flush=True)
    res = {"ckpt": a.ckpt, "rule": a.rule, "block": a.block, "c": a.c, "fit": a.fit, "rounds": []}

    nf = a.fit - int(round(a.holdout * a.fit))  # boards the readouts are fitted on; the rest decide when to stop
    X = XF[:nf, pos].reshape(-1, XF.size(-1)).numpy().astype(np.float64)  # the targets' features, fixed across rounds
    groups = np.repeat(np.arange(nf), life.SIZE**2)
    truth_all = F.next.reshape(a.fit, -1)
    truth, truth_v = truth_all[:nf].reshape(-1), truth_all[nf:].reshape(-1)
    diff = entry_masks(E, a.old, a.rule).reshape(len(E.boards), -1) != 0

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

    res["base"] = score("base")
    n_val = None
    for rnd in range(a.rounds):
        _, _, alive = run(G.model, F)
        pa, pv = alive[:nf].reshape(-1), alive[nf:].reshape(-1)
        wd, wa = truth & ~pa, ~truth & pa
        val = int((truth_v != pv).sum())
        if n_val is not None and nf < a.fit and val > n_val - max(1, 0.01 * n_val):
            print(f"  surprises on the held-out observed boards {n_val} -> {val}: the last round is undone; stop",
                  flush=True)
            G.neurons = G.neurons[:kept]
            G.model = G.build()
            res["rounds"][-1]["undone"] = True
            break
        n_val, kept = val, len(G.neurons)
        entry = {"round": rnd, "wrongly_dead": int(wd.sum()), "wrongly_alive": int(wa.sum()), "held_out": val}
        print(f"round {rnd}: surprises on the {nf} observed boards fitted: {wd.sum()} wrongly dead, {wa.sum()} wrongly "
              f"alive; on the {a.fit - nf} held out: {val}", flush=True)
        state = F.state[:nf].reshape(-1)
        groups_y = [("plus", wd, 1.0), ("minus", wa, -1.0)]
        if a.split == "state":
            groups_y = [(f"{n}-{'alive' if v else 'dead'}", y & (state == v), sg) for n, y, sg in groups_y for v in (0, 1)]
        grew = 0
        for name, y, sign in groups_y:
            if y.sum() < 3:
                continue
            units = fit_units(X, y, groups, a.min_gain)
            for k, (w, b, t1, t2, net, info) in enumerate(units):
                w_z = torch.tensor(w, dtype=torch.float32) + b * w_e.float().cpu()
                w_e_c = w_e.float().cpu()
                if np.isfinite(t1[0]):
                    G.add(w_z, w_e_c, t1[0] - t1[1], t1[0] + t1[1], sign, u)
                if np.isfinite(t2[0]):  # the upper edge of a window, or the only edge of a falling step
                    if np.isfinite(t1[0]):
                        G.add(w_z, w_e_c, t2[0] - t2[1], t2[0] + t2[1], -sign, u)
                    else:
                        G.add(-w_z, w_e_c, -t2[0] - t2[1], -t2[0] + t2[1], sign, u)
                entry[f"{name}-{k}"] = info
                print(f"  grew {info['neurons']} neurons for {info['targets']} of the {int(y.sum())} {name} surprises "
                      f"({info['shape']} {t1[0]:.3f}..{t2[0]:.3f}, out-of-fold recall {info['oof_recall']:.3f}, "
                      f"false {info['oof_false']}, net {net})", flush=True)
                grew += 1
        res["rounds"].append(entry)
        if not grew:
            print("  nothing left to gain: stop", flush=True)
            break
        entry["score"] = score(f"after round {rnd}")
    res["final"] = score("final")
    if a.out:
        G.save(a.out, f"grown for {a.rule} from {a.fit} boards of it, block {a.block}, c {a.c}")
        Path(a.out).with_suffix(".json").write_text(json.dumps(res))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
