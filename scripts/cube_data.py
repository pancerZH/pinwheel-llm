"""Generate CFOP stage-by-stage training and dev sets for 3x3x3 cube SFT (stage 8).

Each cube is sampled uniformly from all 4.325e19 legal states using its own seed (so train and dev/eval seeds never
overlap) and solved by the deterministic CFOP teacher (pinwheel.cube.solve_cfop). Every unsolved stage becomes one QA
item whose context is the 54 stickers (6 lines, 1 sticker = 1 token in tok8192), question is "Next stage?", and answer
is "<Stage>: <Singmaster moves>".

    uv run python scripts/cube_data.py --cubes 200000 --suffix=-200k
    uv run python scripts/cube_data.py --cubes 500000 --suffix=-500k --no_dev
"""

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor

from pinwheel import cube
from pinwheel.qa import QA_DIR

DEV_SEED_START = 10_000_000


def _gen_chunk(args: tuple[int, int, int]) -> list[str]:
    """Generate serialized JSONL lines for cube seeds [start, start + count), shuffled within chunk."""
    start, count, shuffle_seed = args
    lines: list[str] = []
    # Warm tables once per worker
    cube._get_cross1_table()
    cube._get_cross2_table()
    cube._get_f2l_tables()
    cube._get_oll_table()
    cube._get_pll_table()

    for seed in range(start, start + count):
        st = cube.random_state(random.Random(seed))
        for sb, stage_name, moves in cube.solve_cfop(st):
            it = {
                "id": f"c{seed}-{stage_name}",
                "subset": stage_name,
                "context": cube.state_text(sb),
                "question": cube.QUESTION,
                "answers": [cube.answer_text(stage_name, moves)],
            }
            lines.append(json.dumps(it))
    if shuffle_seed >= 0:
        random.Random(shuffle_seed).shuffle(lines)
    return lines


def write_dataset(name: str, seed_start: int, n_cubes: int, workers: int, shuffle: bool = True) -> int:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = QA_DIR / f"{name}.jsonl"
    chunk_size = max(1000, min(10_000, (n_cubes + workers - 1) // workers))
    tasks = []
    cur = seed_start
    ci = 0
    while cur < seed_start + n_cubes:
        cnt = min(chunk_size, seed_start + n_cubes - cur)
        tasks.append((cur, cnt, ci if shuffle else -1))
        cur += cnt
        ci += 1

    # Shuffle chunk order too so training passes mix seeds across the full range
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
    print(f"{name}: {n_cubes} cubes -> {total} stage items in {dt:.1f}s ({out_path})")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", type=int, default=200_000, help="number of training cubes")
    ap.add_argument("--seed_start", type=int, default=0, help="first training cube seed")
    ap.add_argument("--dev_cubes", type=int, default=500, help="number of held-out dev cubes")
    ap.add_argument("--prefix", default="cube8", help="dataset name prefix")
    ap.add_argument("--suffix", default="", help="suffix for <prefix>-train<suffix>.jsonl")
    ap.add_argument("--no_dev", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    write_dataset(f"{args.prefix}-train{args.suffix}", args.seed_start, args.cubes, args.workers, shuffle=True)
    if not args.no_dev:
        write_dataset(f"{args.prefix}-dev", DEV_SEED_START, args.dev_cubes, min(args.workers, 4), shuffle=False)


if __name__ == "__main__":
    main()
