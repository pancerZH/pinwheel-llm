"""Othello with the horizontal rule only (stage 14d): a move is legal if it outflanks along its own row (left or
right); the vertical and diagonal lines no longer count. Only positions where this changes something are kept: at
least one square legal by the horizontal rule, and at least one square legal by the normal rule only through a
vertical or diagonal line. The answer is the best horizontally legal square by the engine's search scores.

Training sets of N positions are nested (the smaller a prefix of the larger), drawn from the first 100k lines of
othello-canon-train-120k (seed 0). From othello-canon-dev, the kept positions in order are split: 1000 to score,
1000 to fit the edits on, and 200 as the fine-tuning dev set.

    uv run python scripts/hrule_data.py
"""

import json
import random
from multiprocessing import Pool

from pinwheel.interp.othello import NAMES, boards, cell_labels
from pinwheel.othello import OthelloEngine, sq_name
from pinwheel.qa import QA_DIR

SIZES = (16, 64, 256, 1024, 4096, 16384)
H = [NAMES.index("left"), NAMES.index("right")]
DEPTH, EXACT = 4, 10


def hlegal(me, opp):
    """The horizontally legal squares, and the squares legal only through vertical or diagonal lines."""
    h, other = set(), set()
    for s, _adj, leg in cell_labels(me, opp):
        if any(leg[d] for d in H):
            h.add(s)
        elif any(leg):
            other.add(s)
    return h, other


def keep(item):
    h, other = hlegal(*boards([item])[0])
    return bool(h) and bool(other)


def relabel(item):
    me, opp = boards([item])[0]
    h, _ = hlegal(me, opp)
    scores = OthelloEngine().best_move(me, opp, depth=DEPTH, exact_empties=EXACT, all_scores=True)[3]
    best = max(sorted(h), key=lambda s: scores[s])
    return {**item, "id": item["id"] + "-h", "answers": [sq_name(best)]}


def write(name, items):
    with open(QA_DIR / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    print(f"{name}: {len(items)}")


def main():
    with open(QA_DIR / "othello-canon-train-120k.jsonl") as f:
        pool = [json.loads(next(f)) for _ in range(100_000)]
    random.Random(0).shuffle(pool)
    with open(QA_DIR / "othello-canon-dev.jsonl") as f:
        dev = [json.loads(line) for line in f]
    with Pool(14) as p:
        train = [it for it, k in zip(pool[:40_000], p.map(keep, pool[:40_000], chunksize=256)) if k][: max(SIZES)]
        dev = [it for it, k in zip(dev, p.map(keep, dev, chunksize=256)) if k][:2200]
        train = p.map(relabel, train, chunksize=64)
        dev = p.map(relabel, dev, chunksize=64)
    for n in SIZES:
        write(f"othello-hrule-train-{n}", train[:n])
    write("othello-hrule-eval1000", dev[:1000])
    write("othello-hrule-fit1000", dev[1000:2000])
    write("othello-hrule-dev200", dev[2000:2200])


if __name__ == "__main__":
    main()
