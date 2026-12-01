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

    uv run python scripts/tiles_data.py
"""

import glob
import json

import numpy as np

from pinwheel import tiles
from pinwheel.qa import QA_DIR

DEV_SEEDS = range(290, 300)
EMPTY_CELL = 540  # what one more empty cell adds to the teacher's heuristic


def load(pattern="data/tiles/x3-*.npz"):
    parts = [np.load(f) for f in sorted(glob.glob(pattern))]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def items(d, rows, numbers=False, values=False):
    for i in rows:
        b = int(d["board"][i])
        it = {"id": f"g{d['game'][i]}-{d['step'][i]}", "subset": f"empty-{min(len(tiles.empty_cells(b)), 5)}",
              "context": tiles.board_text(b, numbers), "question": tiles.QUESTION, "answers": [tiles.MOVES[d["move"][i]]]}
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
    d = load()
    rng = np.random.default_rng(0)
    held_out = np.isin(d["game"], DEV_SEEDS)
    choice = d["legal"].sum(1) > 1
    train = rng.permutation(np.flatnonzero(~held_out & choice))
    empty = np.array([len(tiles.empty_cells(int(b))) for b in d["board"]])
    top2 = np.sort(np.nan_to_num(d["value"], nan=-np.inf), axis=1)[:, -2:]
    gap = (top2[:, 1] - top2[:, 0]) / EMPTY_CELL

    def draws(weight):
        p = weight[train] / weight[train].sum()
        return rng.choice(train, size=len(train), p=p)

    by_empty, by_gap = draws(1 / (1 + empty)), draws(np.clip(gap, 0.1, 10))
    for name, rows in (("tiles-train", train), ("tiles-train-empty", by_empty), ("tiles-train-gap", by_gap)):
        print(f"{name}: at most 2 empty cells {100 * (empty[rows] <= 2).mean():.1f}%, "
              f"gap under half an empty cell {100 * (gap[rows] < 0.5).mean():.1f}%")
    write("tiles-train", items(d, train))
    write("tiles-train-num", items(d, train, numbers=True))
    write("tiles-train-empty", items(d, by_empty))
    write("tiles-train-gap", items(d, by_gap))
    dev = rng.choice(np.flatnonzero(held_out & choice), 4000, replace=False)
    write("tiles-dev", items(d, dev, values=True))
    write("tiles-dev-num", items(d, dev, numbers=True, values=True))


if __name__ == "__main__":
    main()
