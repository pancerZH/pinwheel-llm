"""Othello under a changed legality rule (stage 14d, 14f). Only positions where the rule changes something are kept: at
least one square legal by the new rule, and at least one square legal by the normal rule but not by the new one. The
answer is the best square legal by the new rule, by the engine's search scores.

    h    (14d, othello-hrule-*) a move is legal if it outflanks along its own row (left or right); the vertical and
         diagonal lines no longer count
    two  (14f, othello-tworule-*) a move is legal if it outflanks along at least two of the eight lines; a move that
         outflanks along one line only is no longer legal
    v    (14i, othello-vrule-*) a move is legal if it outflanks along its own column (up or down)
    three  (14i, othello-threerule-*) a move is legal if it outflanks along at least three lines

With --eval_only only the held-out sets are written (stage 14i scores hand-written circuits, nothing is trained).

Training sets of N positions are nested (the smaller a prefix of the larger), drawn from the first 100k lines of
othello-canon-train-120k (seed 0); -alt1 and -alt2 sets of 16 and 64 positions come from the kept positions right
after the largest set, to see how much a small set's draw matters. From othello-canon-dev, the kept positions in order
are split: 1000 to score, 1000 to fit the edits on, and 200 as the fine-tuning dev set.

    uv run python scripts/hrule_data.py --rule two
"""

import argparse
import json
import random
from functools import partial
from multiprocessing import Pool

from pinwheel.interp.othello import NAMES, boards, cell_labels
from pinwheel.othello import OthelloEngine, sq_name
from pinwheel.qa import QA_DIR

SIZES = (16, 64, 256, 1024, 4096, 16384)
ALT = (16, 64)  # alt k: the n kept positions from max(SIZES) + 64 (k - 1) on
H = [NAMES.index("left"), NAMES.index("right")]
V = [NAMES.index("up"), NAMES.index("down")]
DEPTH, EXACT = 4, 10
PREFIX = {"h": "othello-hrule", "two": "othello-tworule", "v": "othello-vrule", "three": "othello-threerule"}


def rule_sets(me, opp, rule):
    """The squares legal by the rule, and the squares legal by the normal rule only."""
    new, other = set(), set()
    for s, _adj, leg in cell_labels(me, opp):
        ok = {"h": lambda: any(leg[d] for d in H), "v": lambda: any(leg[d] for d in V),
              "two": lambda: sum(leg) >= 2, "three": lambda: sum(leg) >= 3}[rule]()
        if ok:
            new.add(s)
        elif any(leg):
            other.add(s)
    return new, other


def hlegal(me, opp):
    """The horizontally legal squares, and the squares legal only through vertical or diagonal lines."""
    return rule_sets(me, opp, "h")


def keep(item, rule):
    new, other = rule_sets(*boards([item])[0], rule)
    return bool(new) and bool(other)


def relabel(item, rule):
    me, opp = boards([item])[0]
    new, _ = rule_sets(me, opp, rule)
    scores = OthelloEngine().best_move(me, opp, depth=DEPTH, exact_empties=EXACT, all_scores=True)[3]
    best = max(sorted(new), key=lambda s: scores[s])
    return {**item, "id": item["id"] + ("-h" if rule == "h" else "-" + rule), "answers": [sq_name(best)]}


def write(name, items):
    with open(QA_DIR / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    print(f"{name}: {len(items)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=sorted(PREFIX), default="h")
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()
    rule = args.rule
    with open(QA_DIR / "othello-canon-train-120k.jsonl") as f:
        pool = [json.loads(next(f)) for _ in range(100_000)]
    random.Random(0).shuffle(pool)
    with open(QA_DIR / "othello-canon-dev.jsonl") as f:
        dev = [json.loads(line) for line in f]
    n_train = max(SIZES) + 64 * (len(ALT) - 1) + max(ALT)
    pre = PREFIX[rule]
    with Pool(14) as p:
        k = partial(keep, rule=rule)
        r = partial(relabel, rule=rule)
        dev = [it for it, ok in zip(dev, p.map(k, dev, chunksize=256)) if ok][:2200]
        if args.eval_only:
            write(f"{pre}-eval1000", p.map(r, dev[:1000], chunksize=64))
            return
        train = [it for it, ok in zip(pool, p.map(k, pool, chunksize=256)) if ok][:n_train]
        train = p.map(r, train, chunksize=64)
        dev = p.map(r, dev, chunksize=64)
    assert len(train) == n_train and len(dev) == 2200, (len(train), len(dev))
    for n in SIZES:
        write(f"{pre}-train-{n}", train[:n])
    for n in ALT:
        for k in (1, 2):
            start = max(SIZES) + 64 * (k - 1)
            write(f"{pre}-train-{n}-alt{k}", train[start : start + n])
    write(f"{pre}-eval1000", dev[:1000])
    write(f"{pre}-fit1000", dev[1000:2000])
    write(f"{pre}-dev200", dev[2000:2200])


if __name__ == "__main__":
    main()
