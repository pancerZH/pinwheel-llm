"""Training and dev sets for the tile game (stage 7b): the expectimax teacher's decisions (data/tiles/x3-*.npz, from
scripts/tiles_play.py) as QA items whose answer is one word, the move. Games with seeds 290-299 are held out; moves
with only one legal choice are left out.

Sets, in the QA directory:
  tiles-train        every decision of the training games, shuffled
  tiles-train-num    the same, the board written with tile values instead of letters
  tiles-train-empty  as many draws, each decision weighted 1 / (1 + its empty cells): boards with at most 2 empty
                     cells go from about half the set to about 70% (endgames up)
  tiles-train-gap    as many draws, each weighted by what a wrong move costs: the gap between the teacher's best two
                     moves, in empty cells, clipped to 0.1-10 (near ties count little)
  tiles-dev, tiles-dev-num  4000 decisions of the held-out games, with the board and every move's value
  tiles-train-shuffled, tiles-dev-shuffled  the plain sets in tiles.SHUFFLED letters (alphabetical order no longer
                     follows tile size)

--add takes more decision files into training, such as the teacher's verdicts on boards a student reached
(scripts/tiles_label.py, DAgger); --sets and --suffix write only some sets, under other names; --lookahead writes
each board with what every move makes of it (tiles.lookahead_text); --think keeps the board alone in the prompt and
makes the answer a worked one that writes those boards out first (tiles.think_text).

    uv run python scripts/tiles_data.py
    uv run python scripts/tiles_data.py --add "data/tiles/dagger-r1-labeled.npz" --sets gap --suffix=-d1
    uv run python scripts/tiles_data.py --data "data/tiles/fresh/x3-*.npz" --sets plain --suffix=-fresh
"""

import argparse
import glob
import json

import numpy as np

from pinwheel import tiles
from pinwheel.qa import QA_DIR

DEV_SEEDS = range(290, 300)
EMPTY_CELL = 540  # what one more empty cell adds to the teacher's heuristic


KEYS = ("board", "legal", "move", "value", "game", "step")


def load(*patterns):
    parts = [np.load(f) for pattern in patterns for f in sorted(glob.glob(pattern))]
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}


def items(d, rows, numbers=False, values=False, alphabet=tiles.ALPHABET, lookahead=False, think=False):
    for i in rows:
        b = int(d["board"][i])
        context = tiles.lookahead_text(b) if lookahead else tiles.board_text(b, numbers, alphabet)
        it = {"id": f"g{d['game'][i]}-{d['step'][i]}", "subset": f"empty-{min(len(tiles.empty_cells(b)), 5)}",
              "context": context, "question": tiles.QUESTION,
              "answers": [tiles.MOVES[d["move"][i]]]}
        if think:
            it["target"] = tiles.think_text(b, it["answers"][0])
        if values:
            it |= {"board": str(b), "values": [None if np.isnan(v) else float(v) for v in d["value"][i]]}
        yield it


def write(name, its):
    n = 0
    with open(QA_DIR / f"{name}.jsonl", "w") as f:
        for it in its:
            f.write(json.dumps(it) + "\n")
            n += 1
    print(f"{name}: {n} items")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tiles/x3-*.npz", help="the teacher's games (a glob)")
    ap.add_argument("--add", nargs="*", default=[], help="more decision files (globs) for training")
    ap.add_argument("--sets", nargs="*", default=["plain", "num", "empty", "gap", "dev"],
                    help="any of plain num empty gap dev shuffled")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--lookahead", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="keep only this many training decisions (after shuffling)")
    args = ap.parse_args()
    d = load(args.data, *args.add)
    rng = np.random.default_rng(0)
    held_out = np.isin(d["game"], DEV_SEEDS)
    choice = d["legal"].sum(1) > 1
    train = rng.permutation(np.flatnonzero(~held_out & choice))
    if args.limit:
        train = train[: args.limit]
    empty = np.array([len(tiles.empty_cells(int(b))) for b in d["board"]])
    top2 = np.sort(np.nan_to_num(d["value"], nan=-np.inf), axis=1)[:, -2:]
    gap = (top2[:, 1] - top2[:, 0]) / EMPTY_CELL

    def draws(weight):
        p = weight[train] / weight[train].sum()
        return rng.choice(train, size=len(train), p=p)

    by_empty, by_gap = draws(1 / (1 + empty)), draws(np.clip(gap, 0.1, 10))
    x = args.suffix
    for name, rows in ((f"tiles-train{x}", train), (f"tiles-train-empty{x}", by_empty), (f"tiles-train-gap{x}", by_gap)):
        print(f"{name}: at most 2 empty cells {100 * (empty[rows] <= 2).mean():.1f}%, "
              f"gap under half an empty cell {100 * (gap[rows] < 0.5).mean():.1f}%")
    la, th = args.lookahead, args.think
    sets = {"plain": lambda: write(f"tiles-train{x}", items(d, train, lookahead=la, think=th)),
            "num": lambda: write(f"tiles-train-num{x}", items(d, train, numbers=True)),
            "empty": lambda: write(f"tiles-train-empty{x}", items(d, by_empty)),
            "gap": lambda: write(f"tiles-train-gap{x}", items(d, by_gap, lookahead=la)),
            "shuffled": lambda: write(f"tiles-train-shuffled{x}", items(d, train, alphabet=tiles.SHUFFLED))}
    for name in args.sets:
        if name in sets:
            sets[name]()
    if "dev" in args.sets or "shuffled" in args.sets:
        dev = rng.choice(np.flatnonzero(held_out & choice), 4000, replace=False)
    if "dev" in args.sets:
        write(f"tiles-dev{x}", items(d, dev, values=True, lookahead=la, think=th))
        write(f"tiles-dev-num{x}", items(d, dev, numbers=True, values=True))
    if "shuffled" in args.sets:
        write(f"tiles-dev-shuffled{x}", items(d, dev, values=True, alphabet=tiles.SHUFFLED))


if __name__ == "__main__":
    main()
