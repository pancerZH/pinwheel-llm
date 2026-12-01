"""The teacher's verdict on boards a student reached (DAgger, stage 7b): reads a game record of pinwheel.play --record,
values every legal move by expectimax to depth 3, and writes the fields of a teacher's game file (the move is the
teacher's choice), plus the student's own move. Prints how often the student agreed and what its moves cost.

    uv run python scripts/tiles_label.py data/tiles/dagger-r1.npz data/tiles/dagger-r1-labeled.npz
"""

import argparse
from multiprocessing import Pool

import numpy as np

from pinwheel import tiles

EMPTY_CELL = 540


def label(b):
    values = tiles.move_values(int(b), 3)
    return [values.get(m, np.nan) for m in tiles.MOVES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    d = dict(np.load(args.src))
    with Pool(args.workers) as pool:
        value = np.array(pool.map(label, d["board"], chunksize=64))
    best = np.nanargmax(value, axis=1)
    regret = (np.nanmax(value, axis=1) - value[np.arange(len(value)), d["move"]]) / EMPTY_CELL
    print(f"{args.src}: {len(value)} boards; the student agrees with the teacher {100 * (best == d['move']).mean():.1f}%, "
          f"regret {regret.mean():.2f} empty cells, costly (> 5) {100 * (regret > 5).mean():.1f}%")
    np.savez_compressed(args.dst, board=d["board"], legal=d["legal"], move=best.astype(np.int8), value=value,
                        game=d["game"], step=d["step"], student_move=d["move"])


if __name__ == "__main__":
    main()
