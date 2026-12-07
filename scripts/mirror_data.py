"""Training and dev sets of the mirrored Othello variants (stage 14b): the same canonical positions and teacher, the
answer's row mirrored (1<->8, ...) or its column mirrored (a<->h, ...). Nested training sets of N positions drawn
from the first 100k lines of othello-canon-train-120k (seed 0; the smaller sets are prefixes of the larger), and a
200-item dev set from othello-canon-dev lines 2000-2199 (the scripts score lines 0-1999).

    uv run python scripts/mirror_data.py
"""

import json
import random

from pinwheel.qa import QA_DIR

COLS = "abcdefgh"
SIZES = (16, 64, 256, 1024, 4096, 16384)


def mirrored(item, kind):
    c, r = item["answers"][0]
    ans = f"{c}{9 - int(r)}" if kind == "row" else f"{COLS[7 - COLS.index(c)]}{r}"
    return {**item, "id": f"{item['id']}-{kind}m", "answers": [ans]}


def main():
    with open(QA_DIR / "othello-canon-train-120k.jsonl") as f:
        pool = [json.loads(next(f)) for _ in range(100_000)]
    random.Random(0).shuffle(pool)
    with open(QA_DIR / "othello-canon-dev.jsonl") as f:
        dev = [json.loads(line) for line in f][2000:2200]
    for kind in ("row", "col"):
        for n in SIZES:
            with open(QA_DIR / f"othello-{kind}mirror-train-{n}.jsonl", "w") as f:
                f.writelines(json.dumps(mirrored(it, kind)) + "\n" for it in pool[:n])
        with open(QA_DIR / f"othello-{kind}mirror-dev200.jsonl", "w") as f:
            f.writelines(json.dumps(mirrored(it, kind)) + "\n" for it in dev)
        print(kind, "written:", [f"othello-{kind}mirror-train-{n}" for n in SIZES], f"othello-{kind}mirror-dev200")


if __name__ == "__main__":
    main()
