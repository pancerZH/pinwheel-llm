"""Generate 《进化》 (Evolution) Epoch-0 paramecium SFT datasets (stage 19a).

Seed ranges (strictly disjoint):
  - train: --start .. < 10_000_000 (default 0..500_000)
  - dev:   10_000_000..
  - eval:  20_000_000.. (one-step) / 21_000_000.. (rollout)

Usage:
    .venv/bin/python scripts/evolution_data.py --n 500000 --suffix=-500k --workers 16
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pinwheel import evolution as evo
from pinwheel.qa import QA_DIR

DEV_SEED_START = 10_000_000
CHUNK = 2500


def make_item(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    subset, view, heading, act, opts = evo.sample_example(rng)
    return {
        "id": f"e{seed}",
        "subset": subset,
        "context": evo.prompt_context(view),
        "question": evo.prompt_question(heading),
        "answers": [act],
        "optimal": opts,
        "heading": heading,
    }


def _chunk(args: tuple[int, int]) -> tuple[list[str], Counter, Counter]:
    start, count = args
    lines = []
    subs = Counter()
    acts = Counter()
    for s in range(start, start + count):
        it = make_item(s)
        subs[it["subset"]] += 1
        acts[it["answers"][0]] += 1
        lines.append(json.dumps(it))
    return lines, subs, acts


def write_split(path: Path, start: int, n: int, workers: int) -> None:
    jobs = [(s, min(CHUNK, start + n - s)) for s in range(start, start + n, CHUNK)]
    total_subs: Counter = Counter()
    total_acts: Counter = Counter()
    with open(path, "w", encoding="utf-8") as f, ProcessPoolExecutor(workers) as pool:
        for lines, subs, acts in pool.map(_chunk, jobs):
            f.write("\n".join(lines) + "\n")
            total_subs += subs
            total_acts += acts
    print(f"wrote {n} items to {path}")
    print("  subsets:", dict(sorted(total_subs.items())))
    print("  actions:", dict(sorted(total_acts.items())))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=500_000)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--dev", type=int, default=2000)
    p.add_argument("--suffix", default="-500k")
    p.add_argument("--dev_suffix", default="")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()

    QA_DIR.mkdir(parents=True, exist_ok=True)
    assert a.start + a.n <= DEV_SEED_START
    write_split(QA_DIR / f"evo-train{a.suffix}.jsonl", a.start, a.n, a.workers)
    if a.dev:
        write_split(QA_DIR / f"evo-dev{a.dev_suffix}.jsonl", DEV_SEED_START, a.dev, a.workers)


if __name__ == "__main__":
    main()
