"""Play games of the tile game (pinwheel/tiles.py) with baseline players, report how far they get, and for recorded
players describe their decisions and save every one of them as training data (stage 7a).

Players: random, greedy, corner, x<d> (expectimax to depth d). Game i is played with seed i: training data comes from
these seeds, so a student is evaluated on others.

    uv run python scripts/tiles_play.py random:1000 greedy:1000 corner:1000 x1:200 x2:200 x3:100 --record x3
"""

import argparse
import json
import statistics
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pinwheel import tiles

PLAYERS = {"random": tiles.random_player, "greedy": tiles.greedy_player, "corner": tiles.corner_player}
TILES = (256, 512, 1024, 2048, 4096, 8192, 16384)
EMPTY_CELL = 540  # what one more empty cell adds to the heuristic: 270 in its row and 270 in its column


def player(name):
    return PLAYERS[name] if name in PLAYERS else tiles.expectimax_player(int(name[1:]))


def game(job):
    name, seed, record = job
    start = time.time()
    g = tiles.play(player(name), seed, record=record)
    return {**g, "seconds": time.time() - start, "seed": seed}


def summary(games):
    moves = sum(g["moves"] for g in games)
    return {
        "games": len(games),
        "mean_score": statistics.mean(g["score"] for g in games),
        "median_score": statistics.median(g["score"] for g in games),
        "mean_moves": moves / len(games),
        "ms_per_move": 1000 * sum(g["seconds"] for g in games) / moves,
        "reached": {t: sum(g["max_tile"] >= t for g in games) / len(games) for t in TILES},
        "max_tile": dict(sorted(Counter(g["max_tile"] for g in games).items())),
    }


def decisions(games):
    """What a recorded player's choices look like: forced moves, empty cells, the gap between its best two moves."""
    states = [s for g in games for s in g["states"]]
    empty = Counter(len(tiles.empty_cells(b)) for b, *_ in states)
    gaps = []
    for _, legal, _, values in states:
        if len(legal) > 1:
            top = sorted(values.values(), reverse=True)
            gaps.append((top[0] - top[1]) / EMPTY_CELL)
    q = np.quantile(gaps, [0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()
    return {
        "states": len(states),
        "forced": sum(len(legal) == 1 for _, legal, *_ in states) / len(states),
        "empty": {k: round(v / len(states), 4) for k, v in sorted(empty.items())},
        "gap_quantiles_in_empty_cells": dict(zip(("10%", "25%", "50%", "75%", "90%"), q)),
        "gap_below_half_an_empty_cell": sum(g < 0.5 for g in gaps) / len(gaps),
    }


def save(games, path):
    """Every decision: board, legal moves as a mask over tiles.MOVES, the move made, each move's value (nan when
    illegal), and the game and move number."""
    rows = [(b, legal, m, values, i, n) for i, g in enumerate(games) for n, (b, legal, m, values) in enumerate(g["states"])]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        board=np.array([r[0] for r in rows], dtype=np.uint64),
        legal=np.array([[m in r[1] for m in tiles.MOVES] for r in rows]),
        move=np.array([tiles.MOVES.index(r[2]) for r in rows], dtype=np.int8),
        value=np.array([[r[3].get(m, np.nan) for m in tiles.MOVES] for r in rows], dtype=np.float64),
        game=np.array([games[r[4]]["seed"] for r in rows], dtype=np.int32),
        step=np.array([r[5] for r in rows], dtype=np.int32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plays", nargs="+", help="player:games, e.g. random:1000 x3:100")
    ap.add_argument("--record", nargs="*", default=[], help="players whose every decision is kept")
    ap.add_argument("--out", default="runs/tiles/7a.json")
    ap.add_argument("--data_dir", default="data/tiles")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    report = {}
    with Pool(args.workers) as pool:
        for play in args.plays:
            name, n = play.split(":")
            start = time.time()
            games = pool.map(game, [(name, seed, name in args.record) for seed in range(int(n))], chunksize=1)
            report[name] = summary(games)
            if name in args.record:
                report[name]["decisions"] = decisions(games)
                save(games, Path(args.data_dir) / f"{name}.npz")
            r = report[name]
            print(f"{name:7} games {r['games']:5}  mean {r['mean_score']:8.0f}  median {r['median_score']:8.0f}  "
                  f"moves {r['mean_moves']:6.0f}  {r['ms_per_move']:6.2f} ms/move  ({time.time() - start:.0f} s)  reached "
                  + "  ".join(f"{t} {100 * v:.0f}%" for t, v in r["reached"].items()), flush=True)
            if "decisions" in r:
                print(f"        {json.dumps(r['decisions'])}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
