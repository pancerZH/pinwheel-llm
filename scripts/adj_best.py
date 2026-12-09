"""Idea 1 for an Othello rule that adds moves: positions where, under the rule itself, a new move is clearly the best one,
and positions where an old move clearly is; then which kind of move each model plays in each.

A model that took the rule as more options picks a new move where one is best and keeps to old moves where they are; one
that learned it as a fallback (new moves only when nothing else is legal) picks old moves in both; one that took the new
moves as favourites picks them in both. Pass rates cannot tell these apart (an old move is legal under adj too).

search: a depth-D alpha-beta under the rule (adj: any empty square next to an opponent disc, flipping or not; both
players; a player with none passes), a fixed heuristic (square weights, mobility under the rule, disc count at the end),
each root move valued exactly. A position is new-best when the best new move beats the best old one by >= --margin at
depth D and depth D-1 alike, old-best the other way round; the rest are left out. Held-out positions from games
disjoint from the first 60 (every fit so far drew from games 0-59).

score: the greedy move of each checkpoint (and of the base with the true labels written along its u at block 4,
add_eval's oracle) on the labelled positions: how often it is new, how often it is the searched best.

    uv run python scripts/adj_best.py search --out runs/othello18c/adj-best.json
    uv run python scripts/adj_best.py score --labels runs/othello18c/adj-best.json --ckpts ... --out ...
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

from pinwheel.othello import flips, legal_moves

sys.path.insert(0, str(Path(__file__).parent))

W = [100, -20, 10, 5, 5, 10, -20, 100,
     -20, -50, -2, -2, -2, -2, -50, -20,
     10, -2, -1, -1, -1, -1, -2, 10,
     5, -2, -1, -1, -1, -1, -2, 5,
     5, -2, -1, -1, -1, -1, -2, 5,
     10, -2, -1, -1, -1, -1, -2, 10,
     -20, -50, -2, -2, -2, -2, -50, -20,
     100, -20, 10, 5, 5, 10, -20, 100]  # fmt: skip
ROW_W = [[sum(W[r * 8 + c] for c in range(8) if b >> c & 1) for b in range(256)] for r in range(8)]
FULL = (1 << 64) - 1
NOT_A = 0xFEFEFEFEFEFEFEFE  # no column a (after a shift that moves discs one column right)
NOT_H = 0x7F7F7F7F7F7F7F7F
WIN = 10_000


def weight(bb):
    return sum(ROW_W[r][(bb >> (8 * r)) & 0xFF] for r in range(8))


def neighbours(bb):
    """Squares next to any disc of bb (eight directions)."""
    e, w = (bb << 1) & NOT_A, (bb >> 1) & NOT_H
    row = bb | e | w
    return (row | (row << 8) | (row >> 8)) & FULL


def moves(me, opp):
    """adj: every empty square next to an opponent disc."""
    return neighbours(opp) & ~(me | opp) & FULL


def play(me, opp, sq):
    fl = flips(me, opp, sq)
    return me | (1 << sq) | fl, opp & ~fl


def evaluate(me, opp):
    return weight(me) - weight(opp) + 3 * (moves(me, opp).bit_count() - moves(opp, me).bit_count())


def bits(m):
    while m:
        lsb = m & -m
        yield lsb.bit_length() - 1
        m ^= lsb


def negamax(me, opp, depth, alpha, beta, passed=False):
    mv = moves(me, opp)
    if not mv:
        if passed:
            d = me.bit_count() - opp.bit_count()
            return WIN + d if d > 0 else -WIN + d if d < 0 else 0
        return -negamax(opp, me, depth, -beta, -alpha, True)
    if depth == 0:
        return evaluate(me, opp)
    order = sorted(bits(mv), key=lambda s: -W[s])
    best = -10 * WIN
    for sq in order:
        nm, no = play(me, opp, sq)
        v = -negamax(no, nm, depth - 1, -beta, -alpha)
        if v > best:
            best = v
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def root_values(me, opp, depth):
    """Exact value of every root move (full window each)."""
    out = {}
    for sq in bits(moves(me, opp)):
        nm, no = play(me, opp, sq)
        out[sq] = -negamax(no, nm, depth - 1, -10 * WIN, 10 * WIN)
    return out


def label(args):
    me, opp, depth, margin = args
    old = legal_moves(me, opp)
    res = {}
    for d in (depth - 1, depth):
        v = root_values(me, opp, d)
        new_v = [x for s, x in v.items() if not old >> s & 1]
        old_v = [x for s, x in v.items() if old >> s & 1]
        if not new_v or not old_v:
            return None
        res[d] = (max(new_v) - max(old_v), max(v, key=v.get))
    gaps = [res[d][0] for d in res]
    if all(g >= margin for g in gaps):
        kind = "new_best"
    elif all(g <= -margin for g in gaps):
        kind = "old_best"
    else:
        return None
    return {"kind": kind, "gap": res[depth][0], "best": res[depth][1]}


def search(a):
    import time

    from grow_plant import game_slice
    from plant_games import GAMES

    G = GAMES["othello"]
    items = game_slice(G, 0, 60, a.n)[1]
    sts = [G.state(it) for it in items]
    for st in sts[:50]:  # the bitboards index squares as the games' cells do
        fav = G.favoured(st)
        assert all(bool(fav[s]) == bool(legal_moves(*st) >> s & 1) for s in range(64))
    t0 = time.time()
    with Pool(a.procs) as pool:
        labs = pool.map(label, [(st[0], st[1], a.depth, a.margin) for st in sts], chunksize=4)
    out = []
    for it, lab in zip(items, labs):
        if lab:
            out.append({"item": it, **lab})
    n_new = sum(o["kind"] == "new_best" for o in out)
    print(f"{len(items)} positions, depth {a.depth}, margin {a.margin}: {n_new} new-best, {len(out) - n_new} old-best, "
          f"{time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"depth": a.depth, "margin": a.margin, "n": len(items), "labels": out}))


def score(a):
    import torch

    from add_eval import BASE, greedy, load
    from pinwheel.interp.common import prompts
    from pinwheel.interp.hooks import capture, hook
    from pinwheel.tokenizer import load_tokenizer
    from plant_games import GAMES, NEW_LEGAL

    G = GAMES["othello"]
    lab = json.loads(Path(a.labels).read_text())["labels"]
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    ans = G.answer(tok)
    items = [x["item"] for x in lab]
    sts = [G.state(it) for it in items]
    x = prompts(tok, items)
    kind = [x_["kind"] for x_ in lab]
    best = torch.tensor([x_["best"] for x_ in lab])
    fav = torch.stack([G.favoured(s) for s in sts])
    new = torch.stack([NEW_LEGAL["adj"](G, s) for s in sts]) & ~fav

    def summary(mv):
        r = {}
        for k in ("new_best", "old_best"):
            idx = torch.tensor([i for i, kk in enumerate(kind) if kk == k])
            m = mv[idx]
            picked_new = torch.tensor([bool(new[i, s]) if s >= 0 else False for i, s in zip(idx.tolist(), m.tolist())])
            r[k] = {"n": len(idx), "new": float(picked_new.float().mean()), "best": float((m == best[idx]).float().mean())}
        return r

    res = {"labels": a.labels, "counts": {k: kind.count(k) for k in ("new_best", "old_best")}, "models": {}}
    for path in a.ckpts:
        m = load(path)
        res["models"][path] = summary(greedy(m, x, ans))
        del m
    if a.oracle:  # the base with the true adj labels written along its own u at the residual entering block L
        m, L, POS = load(BASE), a.oracle, G.pos
        S0 = game_slice_ordinary(G, tok)
        with torch.no_grad(), capture(m, "resid", [L]) as got:
            for i in range(0, len(S0["x"]), 250):
                m(S0["x"][i : i + 250].cuda(), last=True)
        R = torch.cat([g[:, POS].float().cpu() for g in got[L]])
        del got
        u = (R[S0["fav"]].mean(0) - R[S0["empty"] & ~S0["fav"]].mean(0)).cuda()
        Wn = new.float()
        for c in [float(c) for c in a.oracle_c.split(",")]:
            cur = {}

            def fn(h, c=c):
                if h.size(0) != cur["W"].size(0):
                    return None
                h = h.clone()
                h[:, POS] += (c * cur["W"][:, :, None] * u).to(h.dtype)
                return h

            mvs = []
            with hook(m, "resid", L, fn):
                for i in range(0, len(x), 250):
                    cur["W"] = Wn[i : i + 250].cuda()
                    mvs.append(greedy(m, x[i : i + 250], ans))
            res["models"][f"oracle-L{L}-c{c:g}"] = summary(torch.cat(mvs))
    for k, v in res["models"].items():
        print(f"{k:45s} new-best (n={v['new_best']['n']}): new {v['new_best']['new']:.3f} best {v['new_best']['best']:.3f}"
              f" | old-best (n={v['old_best']['n']}): new {v['old_best']['new']:.3f} best {v['old_best']['best']:.3f}",
              flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def game_slice_ordinary(G, tok):
    """add_eval's ordinary positions, on which its oracle's u is taken."""
    import torch

    from grow_plant import game_slice
    from pinwheel.interp.common import prompts

    items = game_slice(G, 0, 30, 1000)[1]
    sts = [G.state(it) for it in items]
    return {"x": prompts(tok, items), "fav": torch.stack([G.favoured(s) for s in sts]),
            "empty": torch.stack([G.cells(s) for s in sts])}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--n", type=int, default=4000)
    s.add_argument("--depth", type=int, default=4)
    s.add_argument("--margin", type=float, default=20)
    s.add_argument("--procs", type=int, default=8)
    s.add_argument("--out", required=True)
    c = sub.add_parser("score")
    c.add_argument("--labels", required=True)
    c.add_argument("--ckpts", nargs="+", required=True)
    c.add_argument("--oracle", type=int, default=4)
    c.add_argument("--oracle_c", default="1,1.5")
    c.add_argument("--out", required=True)
    a = p.parse_args()
    search(a) if a.cmd == "search" else score(a)


if __name__ == "__main__":
    main()
