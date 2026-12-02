"""Generate 9x9 Beginner Minesweeper SFT training and dev sets from the exact teacher (stage 9).

Each game has its own seed (train starts at 0, dev starts at 10_000_000, eval starts at 20_000_000).

    uv run python scripts/mines_data.py --games 100000 --suffix=-100k
    uv run python scripts/mines_data.py --games 200000 --suffix=-200k --no_dev
"""

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor

from pinwheel import mines
from pinwheel.qa import QA_DIR

DEV_SEED_START = 10_000_000


def _gen_chunk(args: tuple[int, int, int]) -> list[str]:
    start, count, shuffle_seed = args
    lines: list[str] = []
    for seed in range(start, start + count):
        _, trace = mines.play_teacher_game(random.Random(seed))
        for step_i, (vis, move_idx, tier, _) in enumerate(trace):
            it = {
                "id": f"m{seed}-{step_i}",
                "subset": tier,
                "context": mines.board_text(vis),
                "question": mines.QUESTION,
                "answers": [mines.cell_name(move_idx)],
            }
            lines.append(json.dumps(it))
    if shuffle_seed >= 0:
        random.Random(shuffle_seed).shuffle(lines)
    return lines


def write_dataset(name: str, seed_start: int, n_games: int, workers: int, shuffle: bool = True) -> int:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = QA_DIR / f"{name}.jsonl"
    chunk_size = max(1000, min(10_000, (n_games + workers - 1) // workers))
    tasks = []
    cur = seed_start
    ci = 0
    while cur < seed_start + n_games:
        cnt = min(chunk_size, seed_start + n_games - cur)
        tasks.append((cur, cnt, ci if shuffle else -1))
        cur += cnt
        ci += 1
    if shuffle:
        random.Random(0).shuffle(tasks)

    t0 = time.time()
    total = 0
    with open(out_path, "w") as f:
        if workers <= 1 or len(tasks) == 1:
            for task in tasks:
                for line in _gen_chunk(task):
                    f.write(line + "\n")
                    total += 1
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for chunk_lines in ex.map(_gen_chunk, tasks):
                    for line in chunk_lines:
                        f.write(line + "\n")
                        total += 1
    dt = time.time() - t0
    print(f"{name}: {n_games} games -> {total} decisions in {dt:.1f}s ({out_path})")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100_000, help="number of training games")
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--dev_games", type=int, default=300)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--no_dev", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    write_dataset(f"mines-train{args.suffix}", args.seed_start, args.games, args.workers, shuffle=True)
    if not args.no_dev:
        write_dataset("mines-dev", DEV_SEED_START, args.dev_games, min(args.workers, 4), shuffle=False)


if __name__ == "__main__":
    main()
