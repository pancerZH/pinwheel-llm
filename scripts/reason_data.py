"""Generated reasoning problems for stage 6 (pinwheel.tasks): a training set, a dev set and three test sets.

    uv run python scripts/reason_data.py

reason-train   200,000 problems of each task at the training levels (track d 1-6, mult n and m 1-4, count k 3-4),
               shuffled; problems that are also in a dev or test set are left out, unless a level has so few distinct
               problems that this would take away more than 5% of it (those levels are listed: they are memorized)
reason-dev     the training levels: track 250 per d, mult 100 per n x m, count 750 per k
reason-track   test: d 1-12, 200 each
reason-mult    test: n, m 1-6, 100 each
reason-count   test: k 3-6, 500 each
reason-hard-dev    above the training levels, for choosing RL settings (stage 6b): track d 7-12 and count k 5-6,
                   100 each; mult 25 per n x m with max(n, m) 5-6
reason-hard-train  the same levels, 1,400 problems per track level, 430 per mult n x m, 4,300 per count k (stage 6b's
                   SFT with labels on harder problems)
reason-demo-N      stage 6d: a short SFT's 12,800 problems, 10% of them demonstrations one level above training (N each of
                   mult n x 5, n 1-5, and count k 5, repeated to fill the 10%), the rest problems from reason-train;
                   the N demonstrations of a smaller N are the first of a larger one's
reason-train-state, reason-dev-state   reason-train and reason-dev with solutions in the state format (tasks.with_state)
reason-mult7       test: multiplication with 7 digits, n or m = 7, 50 per n x m
reason-multall-{train,dev}-{state,rev}  stage 6e: multiplication only, n and m 1-6 (200,000 problems; 20 per n x m for
                   dev), in the state format with numbers in the usual order or computed numbers reversed
"""

import json
import random
from collections import Counter
from itertools import product

from pinwheel.qa import QA_DIR
from pinwheel.tasks import make, with_state

TRAIN_LEVELS = {"track": range(1, 7), "mult": list(product(range(1, 5), repeat=2)), "count": (3, 4)}
TRAIN_PER_TASK = 200_000
DEMOS, DEMO_SFT = (0, 30, 100, 300), 12_800
HARD_LEVELS = {"track": range(7, 13), "mult": [(n, m) for n, m in product(range(1, 7), repeat=2) if max(n, m) >= 5],
               "count": (5, 6)}


def items(task, levels, per_level, rng, prefix):
    out = []
    for level in levels:
        for _ in range(per_level):
            it = make(task, level, rng)
            out.append({"id": f"{prefix}-{it['subset']}-{len(out)}", **it})
    return out


def key(it):
    return it["context"], it["question"]


def main():
    sets = {
        "reason-track": items("track", range(1, 13), 200, random.Random(1), "test"),
        "reason-mult": items("mult", product(range(1, 7), repeat=2), 100, random.Random(2), "test"),
        "reason-count": items("count", (3, 4, 5, 6), 500, random.Random(3), "test"),
        "reason-dev": (items("track", TRAIN_LEVELS["track"], 250, random.Random(4), "dev")
                       + items("mult", TRAIN_LEVELS["mult"], 100, random.Random(5), "dev")
                       + items("count", TRAIN_LEVELS["count"], 750, random.Random(6), "dev")),
    }
    held = {key(it) for s in sets.values() for it in s}
    rng = random.Random(0)
    train = []
    for task, levels in TRAIN_LEVELS.items():
        levels = list(levels)
        drawn = items(task, [levels[i % len(levels)] for i in range(TRAIN_PER_TASK)], 1, rng, "train")
        total, seen = Counter(it["subset"] for it in drawn), Counter(it["subset"] for it in drawn if key(it) in held)
        memorized = {s for s in total if seen[s] > 0.05 * total[s]}
        for s in sorted(memorized):
            print(f"  {s}: {seen[s]} of {total[s]} training problems are also held out; kept (a memorized level)")
        train += [it for it in drawn if it["subset"] in memorized or key(it) not in held]
        print(f"{task}: {sum(it['task'] == task for it in train)} training problems, "
              f"{sum(seen[s] for s in total if s not in memorized)} held-out duplicates left out")
    rng.shuffle(train)
    sets["reason-train"] = train
    for name, per, seed in (("reason-hard-dev", {"track": 100, "mult": 25, "count": 100}, 7),
                            ("reason-hard-train", {"track": 1400, "mult": 430, "count": 4300}, 8)):
        rng = random.Random(seed)
        sets[name] = [it for task, levels in HARD_LEVELS.items() for it in items(task, levels, per[task], rng, name)]
        rng.shuffle(sets[name])
    held |= {key(it) for it in sets["reason-hard-dev"]}
    rng = random.Random(9)
    pool = {"mult": items("mult", [(1 + i % 5, 5) for i in range(2 * DEMOS[-1])], 1, rng, "demo"),
            "count": items("count", [5] * 2 * DEMOS[-1], 1, rng, "demo")}
    pool = {t: [it for it in p if key(it) not in held][: DEMOS[-1]] for t, p in pool.items()}
    for n in DEMOS:
        slots = DEMO_SFT // 20 if n else 0  # per task
        rows = [p[i % n] for p in pool.values() for i in range(slots)] + sets["reason-train"][: DEMO_SFT - 2 * slots]
        rng.shuffle(rows)
        sets[f"reason-demo-{n}"] = rows
    for name in ("reason-train", "reason-dev"):
        sets[f"{name}-state"] = [with_state(it) for it in sets[name]]
    sets["reason-mult7"] = items("mult", [(n, m) for n, m in product(range(1, 8), repeat=2) if max(n, m) == 7], 50,
                                 random.Random(10), "test")
    held |= {key(it) for it in sets["reason-mult7"]}
    cells = list(product(range(1, 7), repeat=2))
    dev = items("mult", cells, 20, random.Random(12), "dev")
    held |= {key(it) for it in dev}
    drawn = items("mult", [cells[i % len(cells)] for i in range(TRAIN_PER_TASK)], 1, random.Random(11), "train")
    total, seen = Counter(it["subset"] for it in drawn), Counter(it["subset"] for it in drawn if key(it) in held)
    train = [it for it in drawn if seen[it["subset"]] > 0.05 * total[it["subset"]] or key(it) not in held]
    random.Random(13).shuffle(train)
    for fmt, reverse in (("state", False), ("rev", True)):
        sets[f"reason-multall-train-{fmt}"] = [with_state(it, reverse) for it in train]
        sets[f"reason-multall-dev-{fmt}"] = [with_state(it, reverse) for it in dev]
    for name, rows in sets.items():
        with open(QA_DIR / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in rows)
        print(f"{name}: {len(rows)} items")


if __name__ == "__main__":
    main()
