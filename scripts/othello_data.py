"""Generate 8x8 Othello SFT training and dev sets from the C alpha-beta + exact endgame teacher (stage 10).

Emits paired `othello-marked-*` (legal moves marked with '*') and `othello-raw-*` (plain board without '*')
from the exact same games, positions, teacher labels, and shuffle order so 10a comparison has zero data variance.

Seed ranges (strictly disjoint):
  - train: 0 .. games - 1
  - dev:   10_000_000 .. 10_000_000 + dev_games - 1
  - eval:  20_000_000 .. (in scripts/othello_eval.py)

Examples:
    uv run python scripts/othello_data.py --games 50000 --suffix=-50k --workers 16
    uv run python scripts/othello_data.py --games 50000 --suffix=-50k --variant marked --workers 16
"""

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from pinwheel import othello
from pinwheel.qa import QA_DIR

DEV_SEED_START = 10_000_000

_WORKER_ENG: othello.OthelloEngine | None = None


def _get_eng() -> othello.OthelloEngine:
    global _WORKER_ENG
    if _WORKER_ENG is None:
        _WORKER_ENG = othello.OthelloEngine()
    return _WORKER_ENG


def _gen_chunk(args: tuple[int, int, int, int, int, str, bool, bool]) -> tuple[list[str], list[str], dict[str, int]]:
    start, count, shuffle_seed, depth, exact_empties, mode, emit_marked, emit_raw = args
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
            records.append((f"o{seed}-{step_i}", phase, me, opp, othello.sq_name(best_sq)))
            phase_counts[phase] += 1

    if shuffle_seed >= 0:
        random.Random(shuffle_seed).shuffle(records)

    marked_lines: list[str] = []
    raw_lines: list[str] = []
    for rec_id, phase, me, opp, ans in records:
        if emit_marked:
            marked_lines.append(
                json.dumps(
                    {
                        "id": rec_id,
                        "subset": phase,
                        "context": othello.board_text(me, opp, show_legal=True),
                        "question": othello.QUESTION,
                        "answers": [ans],
                    }
                )
            )
        if emit_raw:
            raw_lines.append(
                json.dumps(
                    {
                        "id": rec_id,
                        "subset": phase,
                        "context": othello.board_text(me, opp, show_legal=False),
                        "question": othello.QUESTION,
                        "answers": [ans],
                    }
                )
            )

    return marked_lines, raw_lines, dict(phase_counts)


def write_datasets(
    split_tag: str,
    seed_start: int,
    n_games: int,
    workers: int,
    depth: int,
    exact_empties: int,
    mode: str,
    emit_marked: bool,
    emit_raw: bool,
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
        tasks.append((cur, cnt, ci if shuffle else -1, depth, exact_empties, mode, emit_marked, emit_raw))
        cur += cnt
        ci += 1
    if shuffle:
        random.Random(0).shuffle(tasks)

    marked_path = QA_DIR / f"othello-marked-{split_tag}.jsonl"
    raw_path = QA_DIR / f"othello-raw-{split_tag}.jsonl"

    t0 = time.time()
    total = 0
    phases: Counter[str] = Counter()

    fm = open(marked_path, "w") if emit_marked else None
    fr = open(raw_path, "w") if emit_raw else None
    try:
        if workers <= 1 or len(tasks) == 1:
            it = (_gen_chunk(task) for task in tasks)
            for m_lines, r_lines, p_cnt in it:
                if fm is not None:
                    for line in m_lines:
                        fm.write(line + "\n")
                if fr is not None:
                    for line in r_lines:
                        fr.write(line + "\n")
                total += len(m_lines) if emit_marked else len(r_lines)
                phases.update(p_cnt)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for m_lines, r_lines, p_cnt in ex.map(_gen_chunk, tasks):
                    if fm is not None:
                        for line in m_lines:
                            fm.write(line + "\n")
                    if fr is not None:
                        for line in r_lines:
                            fr.write(line + "\n")
                    total += len(m_lines) if emit_marked else len(r_lines)
                    phases.update(p_cnt)
    finally:
        if fm is not None:
            fm.close()
        if fr is not None:
            fr.close()

    dt = time.time() - t0
    paths = []
    if emit_marked:
        paths.append(str(marked_path))
    if emit_raw:
        paths.append(str(raw_path))
    phase_str = ", ".join(f"{k}={phases[k]}" for k in ("opening", "midgame", "endgame") if phases[k])
    print(
        f"othello-{split_tag}: {n_games} games -> {total} decisions ({total / max(1, n_games):.1f}/game; {phase_str}) "
        f"in {dt:.1f}s -> {', '.join(paths)}"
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
    ap.add_argument("--variant", choices=("both", "marked", "raw"), default="both")
    ap.add_argument("--no_dev", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    emit_marked = args.variant in ("both", "marked")
    emit_raw = args.variant in ("both", "raw")

    write_datasets(
        f"train{args.suffix}",
        args.seed_start,
        args.games,
        args.workers,
        args.depth,
        args.exact_empties,
        args.mode,
        emit_marked,
        emit_raw,
        shuffle=True,
    )
    if not args.no_dev:
        write_datasets(
            "dev",
            DEV_SEED_START,
            args.dev_games,
            min(args.workers, 8),
            args.depth,
            args.exact_empties,
            args.mode,
            emit_marked,
            emit_raw,
            shuffle=False,
        )


if __name__ == "__main__":
    main()
