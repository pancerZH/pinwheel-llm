"""Generate 8x8 Othello SFT training and dev sets from the C alpha-beta + exact endgame teacher (stage 10).

Emits paired `othello-marked-*` (legal moves marked with '*'), `othello-raw-*` (plain board without '*') and
`othello-canon-*` (raw board turned to its canonical orientation, see othello.canonical, and labelled there) from
the exact same games, positions and shuffle order, so comparisons between them have zero data variance.

Seed ranges (strictly disjoint):
  - train: 0 .. games - 1
  - dev:   10_000_000 .. 10_000_000 + dev_games - 1
  - eval:  20_000_000 .. (in scripts/othello_eval.py)

Examples:
    uv run python scripts/othello_data.py --games 50000 --suffix=-50k --workers 16
    uv run python scripts/othello_data.py --games 50000 --suffix=-50k --variants canon --workers 16
"""

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack

from pinwheel import othello
from pinwheel.qa import QA_DIR

DEV_SEED_START = 10_000_000

_WORKER_ENG: othello.OthelloEngine | None = None


def _get_eng() -> othello.OthelloEngine:
    global _WORKER_ENG
    if _WORKER_ENG is None:
        _WORKER_ENG = othello.OthelloEngine()
    return _WORKER_ENG


def _gen_chunk(args: tuple[int, int, int, int, int, str, tuple[str, ...]]) -> tuple[dict[str, list[str]], dict[str, int]]:
    start, count, shuffle_seed, depth, exact_empties, mode, variants = args
    eng = _get_eng()
    records: list[tuple[str, str, int, int, str]] = []
    phase_counts: Counter[str] = Counter()

    for seed in range(start, start + count):
        trace = othello.play_teacher_game(
            eng,
            random.Random(seed),
            depth=depth,
            exact_empties=exact_empties,
            mode=mode,
        )
        for step_i, (me, opp, best_sq, phase) in enumerate(trace):
            records.append((f"o{seed}-{step_i}", phase, me, opp, best_sq))
            phase_counts[phase] += 1

    if shuffle_seed >= 0:
        random.Random(shuffle_seed).shuffle(records)

    lines: dict[str, list[str]] = {v: [] for v in variants}
    for rec_id, phase, me, opp, best_sq in records:
        for v in variants:
            if v == "canon":
                # Label the canonical board itself, so tied best moves break the same way for every orientation.
                b_me, b_opp, _ = othello.canonical(me, opp)
                sq = eng.best_move(b_me, b_opp, depth=depth, exact_empties=exact_empties)[0]
            else:
                b_me, b_opp, sq = me, opp, best_sq
            item = {
                "id": rec_id,
                "subset": phase,
                "context": othello.board_text(b_me, b_opp, show_legal=v == "marked"),
                "question": othello.QUESTION,
                "answers": [othello.sq_name(sq)],
            }
            lines[v].append(json.dumps(item))

    return lines, dict(phase_counts)


def write_datasets(
    split_tag: str,
    seed_start: int,
    n_games: int,
    workers: int,
    depth: int,
    exact_empties: int,
    mode: str,
    variants: tuple[str, ...],
    shuffle: bool = True,
) -> tuple[int, Counter[str]]:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    # Pre-build shared library in main process before spawning workers
    othello.legal_moves(othello.INIT_BLACK, othello.INIT_WHITE)

    chunk_size = max(50, min(500, (n_games + workers * 4 - 1) // (workers * 4)))
    tasks = []
    cur = seed_start
    ci = 0
    while cur < seed_start + n_games:
        cnt = min(chunk_size, seed_start + n_games - cur)
        tasks.append((cur, cnt, ci if shuffle else -1, depth, exact_empties, mode, variants))
        cur += cnt
        ci += 1
    if shuffle:
        random.Random(0).shuffle(tasks)

    paths = {v: QA_DIR / f"othello-{v}-{split_tag}.jsonl" for v in variants}
    t0 = time.time()
    total = 0
    phases: Counter[str] = Counter()

    parallel = workers > 1 and len(tasks) > 1
    with ExitStack() as stack:
        files = {v: stack.enter_context(open(p, "w")) for v, p in paths.items()}
        if parallel:
            results = stack.enter_context(ProcessPoolExecutor(max_workers=workers)).map(_gen_chunk, tasks)
        else:
            results = map(_gen_chunk, tasks)
        for lines, p_cnt in results:
            for v, f in files.items():
                f.writelines(line + "\n" for line in lines[v])
            total += len(lines[variants[0]])
            phases.update(p_cnt)

    dt = time.time() - t0
    phase_str = ", ".join(f"{k}={phases[k]}" for k in ("opening", "midgame", "endgame") if phases[k])
    print(
        f"othello-{split_tag}: {n_games} games -> {total} decisions ({total / max(1, n_games):.1f}/game; {phase_str}) "
        f"in {dt:.1f}s -> {', '.join(map(str, paths.values()))}"
    )
    return total, phases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50_000, help="number of training games")
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--dev_games", type=int, default=400)
    ap.add_argument("--suffix", default="-50k")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--exact_empties", type=int, default=12)
    ap.add_argument("--mode", choices=("mixed", "self"), default="mixed")
    ap.add_argument("--variants", default="marked,raw",
                    help="comma-separated: marked (legal moves '*'), raw, canon (raw board in canonical orientation)")
    ap.add_argument("--no_dev", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    unknown = set(variants) - {"marked", "raw", "canon"}
    if unknown or not variants:
        ap.error(f"unknown variants: {sorted(unknown)}")
    common = (args.depth, args.exact_empties, args.mode, variants)
    write_datasets(f"train{args.suffix}", args.seed_start, args.games, args.workers, *common, shuffle=True)
    if not args.no_dev:
        write_datasets("dev", DEV_SEED_START, args.dev_games, min(args.workers, 8), *common, shuffle=False)


if __name__ == "__main__":
    main()
