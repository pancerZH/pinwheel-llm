"""Generate Game of Life SFT sets (stage 17): a 10x10 board in, the next generation out, exact by simulation.

Each board is a random soup (over the whole board or a part of it) or 1-3 known patterns, evolved 0-60 generations
(pinwheel.life.random_board). The subset says which: soup-fresh, soup-aged, pattern-fresh, pattern-aged.

Seed ranges (strictly disjoint): train from --start (default 0, below 10_000_000), dev 10_000_000.., eval
20_000_000.. (scripts/life_eval.py).

    uv run python scripts/life_data.py --n 1000000 --suffix=-1m --workers 16
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pinwheel import life
from pinwheel.qa import QA_DIR

DEV_SEED_START = 10_000_000
CHUNK = 5000


def item(seed: int, rule: str) -> dict:
    kind, age, board = life.random_board(np.random.default_rng(seed), rule)
    return {
        "id": f"l{seed}",
        "subset": f"{kind}-{'fresh' if age == 0 else 'aged'}",
        "context": life.prompt_context(board),
        "question": life.QUESTION,
        "answers": [life.answer_text(life.step(board, rule))],
    }


def chunk(args: tuple[int, int, str]) -> list[str]:
    start, count, rule = args
    return [json.dumps(item(s, rule)) for s in range(start, start + count)]


def write(path, start: int, n: int, rule: str, workers: int) -> None:
    jobs = [(s, min(CHUNK, start + n - s), rule) for s in range(start, start + n, CHUNK)]
    with open(path, "w") as f, ProcessPoolExecutor(workers) as pool:
        for lines in pool.map(chunk, jobs):
            f.write("\n".join(lines) + "\n")
    print(f"wrote {n} items to {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--start", type=int, default=0)  # first training seed: a second set from 1_000_000 shares no board seed
    p.add_argument("--dev", type=int, default=2000)
    p.add_argument("--suffix", default="")
    p.add_argument("--rule", default=life.CONWAY)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    name = "life" if a.rule == life.CONWAY else "life-" + a.rule.replace("/", "").lower()
    QA_DIR.mkdir(parents=True, exist_ok=True)
    assert a.start + a.n <= DEV_SEED_START
    write(QA_DIR / f"{name}-train{a.suffix}.jsonl", a.start, a.n, a.rule, a.workers)
    if a.dev:
        write(QA_DIR / f"{name}-dev.jsonl", DEV_SEED_START, a.dev, a.rule, a.workers)


if __name__ == "__main__":
    main()
