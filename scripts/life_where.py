"""Stage 18a: where a Game of Life model grows its neurons, chosen the way stage 16c chooses it on Othello.

17b grew at a place picked by hand: block 8, at the answer positions (the hook study and the probes said the rule is
computed there). 16c picks the place from the referee's verdicts alone: units are sprouted at every candidate place,
each scored by its out-of-fold pass rate (5 folds of the observed games), the best kept (pure argmax, the smallest c
on ties), and the top two refined over rounds before the winner is chosen. Here the same, over every block and both
sites a cell has (its own token in the prompt, the answer position that predicts it), with the referee a Life world:
a board passes when the whole next generation is answered right.

  R0         at each (site, block): 17b's round-0 units fitted on 4 folds of the observed boards (every unit with an
             out-of-fold gain is kept), compiled at c = 1, scored on the fifth for every c of --c_grid; a place's
             score is its best c's out-of-fold board pass rate (then the cells wrong, then the smaller c)
  finalists  the --top_k best places: 17b's whole growth (rounds, units kept by a fifth of the fitted boards held out)
             on 4 folds at the place's c, scored on the fifth
  winner     the best finalist by out-of-fold board pass rate (then cells wrong, then fewer neurons)

The output is the selection (JSON): grow the model with life_grow.py at the winner's --site, --block and --c.

    uv run python scripts/life_where.py ckpt/17a-life-bidir-1m-replay.pt --rule B36/S23 --out runs/life18/where-b36s23.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from life_grow import (  # noqa: E402
    Grower, add_unit, bus, candidates, context, grow, parser, subset, surprise_inputs,
)
from life_rule_write import FIT_SEED_START, OLD_SEED_START, Boards, run  # noqa: E402


def key(r):
    """Better first: more boards right, fewer cells wrong."""
    return (r["board"], -r["cells_wrong"])


def main():
    p = parser()
    p.add_argument("--sites", default="answer,input")
    p.add_argument("--blocks", default="all")  # every block, or a list
    p.add_argument("--c_grid", default="1,1.5,2,3,4,6,8")  # 16c's grid and 1, where 14r's enabling write was best
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args()
    t0 = time.time()
    c_grid = [float(c) for c in a.c_grid.split(",")]
    G0 = Grower(a.ckpt, 0, 1.0, a.k)
    n_layer = G0.cfg["n_layer"]
    blocks = list(range(n_layer)) if a.blocks == "all" else [int(b) for b in a.blocks.split(",")]
    sites = a.sites.split(",")
    F = Boards(G0.tok, FIT_SEED_START + 100_000 * a.seed, a.fit, a.rule)  # the observations
    D = Boards(G0.tok, OLD_SEED_START, 300, a.old)  # the old world: u
    del G0
    N = a.fit
    fold = np.arange(N) * a.folds // N
    res = {"ckpt": a.ckpt, "rule": a.rule, "fit": N, "c_grid": c_grid, "r0": {}, "finalists": {}}

    def place(site, block, c):
        G = Grower(a.ckpt, block, c, a.k)
        G.u = bus(G.model, D, block, site)
        return G, context(G, F, site, a, N)

    base_right, base_cells, _ = run(Grower(a.ckpt, 0, 1.0, a.k).model, F)
    res["base"] = {"board": float(base_right.mean()), "cells_wrong": int((~base_cells).sum())}
    print(f"[18a] {a.rule}: base passes {100 * res['base']['board']:.2f}% of the {N} observed boards", flush=True)

    # R0: every place, round-0 units, every c, out of fold
    for site in sites:
        for block in blocks:
            G, ctx = place(site, block, 1.0)
            base = G.model
            tally = {c: [0, 0] for c in c_grid}
            neurons = []
            for f in range(a.folds):
                fit, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                X, cX, groups, truth, state = surprise_inputs(ctx, F, fit)
                pa = run(base, subset(F, fit))[2].reshape(-1)
                G.units = []
                for cand in candidates(ctx, X, cX, groups, truth, pa, state, a):
                    add_unit(G, ctx, cand)
                neurons.append(2 * len(G.neurons))
                T = subset(F, test)
                for c in c_grid:
                    m = G.build(c) if G.units else base
                    right, cells, _ = run(m, T)
                    tally[c][0] += int(right.sum())
                    tally[c][1] += int((~cells).sum())
                    del m
                torch.cuda.empty_cache()
            by_c = {c: {"board": tally[c][0] / N, "cells_wrong": tally[c][1]} for c in c_grid}
            best_c = max(c_grid, key=lambda c: (*key(by_c[c]), -c))
            r = {**by_c[best_c], "c": best_c, "neurons": neurons, "by_c": by_c}
            res["r0"][f"{site}-{block}"] = r
            by_c_s = ", ".join(f"{c:g}:{100 * by_c[c]['board']:.1f}" for c in c_grid)
            print(f"[18a] R0 {site:6s} block {block}: best c {best_c:g}: out-of-fold boards {100 * r['board']:.2f}%, "
                  f"cells wrong {r['cells_wrong']}, neurons per fold {neurons}  "
                  f"(by c: {by_c_s})  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
            del G, ctx, base

    ranked = sorted(res["r0"], key=lambda k: key(res["r0"][k]), reverse=True)
    finalists = [k for k in ranked[: a.top_k] if key(res["r0"][k]) > key(res["base"])]
    print("[18a] R0 ranking: " + ", ".join(f"{k} {100 * res['r0'][k]['board']:.2f}%" for k in ranked[:6]), flush=True)

    # finalists: the whole growth, out of fold
    nh = lambda n: int(round(a.holdout * n))  # noqa: E731
    for k in finalists:
        site, block = k.rsplit("-", 1)
        block, c = int(block), res["r0"][k]["c"]
        G, ctx = place(site, block, c)
        base_sd_model = G.model
        right_n, cells_n, neurons = 0, 0, []
        for f in range(a.folds):
            fit, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            G.units, G.model = [], base_sd_model
            grow(G, ctx, F, fit[: len(fit) - nh(len(fit))], fit[len(fit) - nh(len(fit)):], a, [])
            right, cells, _ = run(G.model, subset(F, test))
            right_n, cells_n = right_n + int(right.sum()), cells_n + int((~cells).sum())
            neurons.append(2 * len(G.neurons))
            torch.cuda.empty_cache()
        r = {"board": right_n / N, "cells_wrong": cells_n, "c": c, "neurons": neurons}
        res["finalists"][k] = r
        print(f"[18a] finalist {k} (c {c:g}): out-of-fold boards {100 * r['board']:.2f}%, cells wrong {cells_n}, "
              f"neurons per fold {neurons}  [{time.time() - t0:.0f}s]", flush=True)
        del G, ctx, base_sd_model

    if finalists:
        win = max(finalists, key=lambda k: (*key(res["finalists"][k]), -np.mean(res["finalists"][k]["neurons"])))
        site, block = win.rsplit("-", 1)
        res["winner"] = {"site": site, "block": int(block), "c": res["finalists"][win]["c"]}
    else:
        res["winner"] = None
    res["elapsed_s"] = round(time.time() - t0)
    print(f"[18a] winner: {res['winner']}  [{res['elapsed_s']}s]", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
