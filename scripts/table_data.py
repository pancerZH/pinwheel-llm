"""Synthetic markdown-table QA (stage 12a): does the causal-mask account found on game boards carry over to tables?

A table has 8 rows (a name column, then 5 number columns, 0-99, distinct within a column, so every lookup has one
answer). Questions:
  lookup1        What is the <B> of <name>?                        (the name column comes before every number column)
  lookup2-near   In the row where <A> is <v>, what is the <B>?     A left of B: the condition is read before the target
  lookup2-far    the same with A right of B                        the condition comes after the target (the "far" case)
  count1..3      How many rows have <A> above <t> (and <B> below <u> ...)?   1-3 conditions
  argmax         Which name has the largest/smallest <A>?          the answer (a name) comes before the values it needs
  argmax2-near   In the row with the largest/smallest <A>, what is the <B>?   A left of B (below the lookup ceiling)
  argmax2-far    the same with A right of B
  colcmp         How many rows have <A> greater than <B>?          a comparison across columns in every row, then a count
  rank-early     How many rows have a larger <A> than <name>?      every row against a reference row among the first 4
  rank-late      the same with the reference row among the last 4  rows read before the reference cannot compare yet
  famax          Among rows with <C> above <t>, which name has the largest/smallest <A>?   filter, then a max across rows
Single-row lookups (lookup1, lookup2) are controls; the training mix weights the kinds that need several rows and columns.
The same table and question are written in two orders, question after the table or before it; every set exists in
both, with the same ids and the same text apart from the order:
  table-{after,before}-train-{20k,250k,1m}   one random question per table, seeds 0.. (the smaller sets are prefixes)
  table-{after,before}-dev                   2000 tables, seeds from 10_000_000
  table-{after,before}-eval                  4000 tables x all 7 question kinds, seeds from 20_000_000

    uv run python scripts/table_data.py
    uv run python scripts/table_data.py --fixed --train 250000   # table-fixed-*: every row the same number of tokens
    uv run python scripts/table_data.py --labeled --train 250000  # table-labeled-*: every cell says its column
    uv run python scripts/table_data.py --labeled --train 250000 --start 250000   # only table-labeled-*-train-250k-from250k

--fixed writes fixed-width tables: numbers as two digits (07) and only names that are one token, so a cell's column is
its offset from the row start instead of a count of the '|' before it (stage 12a: the prefix-LM runs on variable-width
tables did not learn).
--labeled writes every cell as <column>=<value> (score=47), so no cell's column has to be matched to the header: the
stalled runs of stage 12a found the row but not the column.

--rows R writes tables of R rows instead of 8 (stage 13: more rows to judge, to see whether the causal model's loss
with the question after grows with them at every scale); the sets are named <prefix>-r<R>-*, and rank-early/late put
the reference row in the first or the second half.

    uv run python scripts/table_data.py --labeled --rows 16 --train 250000   # table-labeled-r16-*

--orders picks the orders to write (default after,before). Two more write the table twice (stage 13e, the read-twice
baselines next to Just Read Twice): reread is table, question, table again, so the second copy is read knowing the
question; double is table, table, question, the input read twice with the question still last. Only the orders asked
for are written, so the existing sets are left as they are:

    uv run python scripts/table_data.py --labeled --train 20000 --orders reread,double   # table-labeled-{reread,double}-*
"""

import argparse
import json
import random
from pathlib import Path

QA_DIR = Path("data/tok8192/qa")
NAMES = ("Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Ivy", "Jack", "Kate", "Leo", "Mia",
         "Noah", "Olivia", "Paul", "Rose", "Sam", "Tom", "Uma", "Victor", "Wendy", "Zoe", "Anna", "Ben", "Chloe",
         "Dan", "Eva", "Fred", "Hugo", "Iris", "James", "Lily", "Max", "Nina", "Oscar", "Peter", "Ruby", "Sara", "Tim")
COLUMNS = ("age", "score", "height", "weight", "price", "rank", "speed", "cost", "level", "power", "size", "points",
           "wins", "votes", "hours", "miles")
FIXED_NAMES = ("Carol", "David", "Frank", "Henry", "Paul", "Sam", "Tom", "Victor", "Ben", "Dan", "James", "Peter", "Tim")
NUM = str  # how a table value is written; --fixed: two digits
LABELED = False  # --labeled: cells as <column>=<value>
ROWS, NUMS = 8, 5
KINDS = ("lookup1", "lookup2-near", "lookup2-far", "count1", "count2", "count3", "argmax", "argmax2-near", "argmax2-far",
         "colcmp", "rank-early", "rank-late", "famax")
TRAIN_MIX = (("lookup1", 0.05), ("lookup2", 0.1), ("count1", 0.08), ("count2", 0.08), ("count3", 0.08), ("argmax", 0.08),
             ("argmax2", 0.12), ("colcmp", 0.12), ("rank", 0.15), ("famax", 0.14))
SEEDS = {"train": 0, "dev": 10_000_000, "eval": 20_000_000}


def make_table(rng):
    """(names, columns, values[col][row])."""
    names = rng.sample(NAMES, ROWS)
    cols = rng.sample(COLUMNS, NUMS)
    return names, cols, [rng.sample(range(100), ROWS) for _ in cols]


def render(table):
    names, cols, vals = table
    lines = ["| name | " + " | ".join(cols) + " |", "|" + "---|" * (NUMS + 1)]
    lines += [f"| {n} | " + " | ".join((f"{c}=" if LABELED else "") + NUM(v[r]) for c, v in zip(cols, vals)) + " |" for r, n in enumerate(names)]
    return "\n".join(lines)


def question(rng, table, kind):
    """(kind, question, answer); 'lookup2', 'argmax2' and 'rank' pick a variant at random, the returned kind says which."""
    names, cols, vals = table
    if kind == "lookup1":
        r, b = rng.randrange(ROWS), rng.randrange(NUMS)
        return kind, f"What is the {cols[b]} of {names[r]}?", NUM(vals[b][r])
    if kind.startswith(("lookup2", "argmax2")):
        base = kind.split("-")[0]
        a, b = rng.sample(range(NUMS), 2)
        if kind != base and (a < b) != kind.endswith("-near"):
            a, b = b, a
        kind = f"{base}-{'near' if a < b else 'far'}"
        if base == "lookup2":
            r = rng.randrange(ROWS)
            return kind, f"In the row where {cols[a]} is {NUM(vals[a][r])}, what is the {cols[b]}?", NUM(vals[b][r])
        big = rng.random() < 0.5
        r = (max if big else min)(range(ROWS), key=lambda i: vals[a][i])
        return kind, f"In the row with the {'largest' if big else 'smallest'} {cols[a]}, what is the {cols[b]}?", \
            NUM(vals[b][r])
    if kind.startswith("count"):
        k = int(kind[-1])
        conds = []
        for c in rng.sample(range(NUMS), k):
            above = rng.random() < 0.5
            conds.append((c, above, rng.randrange(10, 90)))
        text = " and ".join(f"{cols[c]} {'above' if up else 'below'} {NUM(t)}" for c, up, t in conds)
        n = sum(all((vals[c][r] > t) if up else (vals[c][r] < t) for c, up, t in conds) for r in range(ROWS))
        return kind, f"How many rows have {text}?", str(n)
    if kind == "argmax":
        a, big = rng.randrange(NUMS), rng.random() < 0.5
        r = (max if big else min)(range(ROWS), key=lambda i: vals[a][i])
        return kind, f"Which name has the {'largest' if big else 'smallest'} {cols[a]}?", names[r]
    if kind == "colcmp":
        a, b = rng.sample(range(NUMS), 2)
        return kind, f"How many rows have {cols[a]} greater than {cols[b]}?", \
            str(sum(vals[a][r] > vals[b][r] for r in range(ROWS)))
    if kind.startswith("rank"):
        a, half = rng.randrange(NUMS), ROWS // 2
        r = rng.randrange(*{"rank": (0, ROWS), "rank-early": (0, half), "rank-late": (half, ROWS)}[kind])
        kind = "rank-early" if r < half else "rank-late"
        return kind, f"How many rows have a larger {cols[a]} than {names[r]}?", \
            str(sum(vals[a][i] > vals[a][r] for i in range(ROWS)))
    if kind == "famax":
        c, a = rng.sample(range(NUMS), 2)
        m, srt, big = rng.randint(2, ROWS - 2), sorted(vals[c]), rng.random() < 0.5
        t = rng.randrange(srt[ROWS - m - 1], srt[ROWS - m])  # exactly m rows have C above t
        rows = [r for r in range(ROWS) if vals[c][r] > t]
        r = (max if big else min)(rows, key=lambda i: vals[a][i])
        return kind, (f"Among rows with {cols[c]} above {NUM(t)}, which name has the "
                      f"{'largest' if big else 'smallest'} {cols[a]}?"), names[r]
    raise ValueError(kind)


ORDERS = {"after": "{t}\n\nQuestion: {q}", "before": "Question: {q}\n\n{t}", "reread": "{t}\n\nQuestion: {q}\n\n{t}",
          "double": "{t}\n\n{t}\n\nQuestion: {q}"}


def item(tid, kind, table, q, answer, order):
    text = ORDERS[order].format(t=render(table), q=q)
    return {"id": tid, "subset": kind, "context": "", "question": text, "answers": [answer]}


def items(split, n, start=0):
    """(id, kind, table, question, answer) for n tables of a split, from its start-th table."""
    out = []
    for i in range(start, start + n):
        seed = SEEDS[split] + i
        rng = random.Random(seed)
        table = make_table(rng)
        if split == "eval":
            for kind in KINDS:
                kind, q, a = question(rng, table, kind)
                out.append((f"t{seed}-{kind}", kind, table, q, a))
        else:
            kind = rng.choices([k for k, _ in TRAIN_MIX], [w for _, w in TRAIN_MIX])[0]
            kind, q, a = question(rng, table, kind)
            out.append((f"t{seed}", kind, table, q, a))
    return out


def write(name, rows, order):
    with open(QA_DIR / f"{name}.jsonl", "w") as f:
        for tid, kind, table, q, a in rows:
            f.write(json.dumps(item(tid, kind, table, q, a, order)) + "\n")


def main():
    global NAMES, NUM, LABELED, ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1_000_000)
    ap.add_argument("--fixed", action="store_true")
    ap.add_argument("--labeled", action="store_true")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--start", type=int, default=0,
                    help="> 0: only train sets, from this table on (fresh tables to train on after the first ones)")
    ap.add_argument("--orders", default="after,before", help=f"comma-separated, of {', '.join(ORDERS)}")
    args = ap.parse_args()
    orders = args.orders.split(",")
    assert set(orders) <= set(ORDERS), f"unknown order in {orders}"
    prefix = "table"
    if args.fixed:
        NAMES, NUM, prefix = FIXED_NAMES, (lambda v: f"{v:02d}"), "table-fixed"
    if args.labeled:
        LABELED, prefix = True, "table-labeled"
    if args.rows != 8:
        assert 6 <= args.rows <= len(NAMES), "famax needs at least 6 rows; names are drawn without repeats"
        ROWS, prefix = args.rows, f"{prefix}-r{args.rows}"
    if args.start:
        train, at = items("train", args.train, args.start), f"-from{args.start // 1000}k"
        for order in orders:
            for size, n in (("20k", 20_000), ("100k", 100_000), ("250k", 250_000), ("1m", 1_000_000)):
                if n <= args.train:
                    write(f"{prefix}-{order}-train-{size}{at}", train[:n], order)
        return
    splits = {"dev": items("dev", 2000), "eval": items("eval", 4000), "train": items("train", args.train)}
    for order in orders:
        write(f"{prefix}-{order}-dev", splits["dev"], order)
        write(f"{prefix}-{order}-eval", splits["eval"], order)
        for size, n in (("20k", 20_000), ("100k", 100_000), ("250k", 250_000), ("1m", 1_000_000)):
            if n <= args.train:
                write(f"{prefix}-{order}-train-{size}", splits["train"][:n], order)
    mix = {}
    for _, kind, *_ in splits["train"]:
        mix[kind] = mix.get(kind, 0) + 1
    print("train mix:", {k: f"{100 * v / len(splits['train']):.1f}%" for k, v in sorted(mix.items())})


if __name__ == "__main__":
    main()
