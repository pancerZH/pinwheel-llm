"""Closed-loop and per-stage evaluation of a stage-by-stage CFOP cube model (stage 8).

Evaluates a checkpoint on N held-out uniformly sampled cubes (default: 1000 cubes, seeds 20_000_000..20_000_999,
disjoint from both train and dev):
  1. Strict 1-shot-per-stage solve rate (primary metric): each unsolved stage gets one call; must output the right
     stage tag and legal moves that complete that stage without disturbing any earlier solved stage.
  2. Retry-allowed solve rate (analysis metric): continues feeding the updated cube state up to --max_calls total calls
     (default 15) to measure whether the model can recover from stage errors and still solve the cube.
  3. Isolated per-stage accuracy: tests each of the 8 CFOP stages directly on teacher-reached states so later stages
     (F2L / OLL / PLL) are measured without conditioning on earlier stages succeeding.

    uv run python scripts/cube_eval.py ckpt/8a-cube-200k.pt
    uv run python scripts/cube_eval.py ckpt/8a-cube-200k.pt --cubes 1000 --out runs/cube/8a-cube-200k.json
    uv run python scripts/cube_eval.py --compare runs/cube/8a.json runs/cube/8b.json
"""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

from pinwheel import cube
from pinwheel.bench import paired_diff_test
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import greedy_answers, prompt_ids
from pinwheel.tokenizer import load_tokenizer

EVAL_SEED_START = 20_000_000
MAX_NEW_TOKENS = 48


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, tok


def stage_rank(stage: str | None) -> int:
    return len(cube.STAGES) if stage is None else cube.STAGES.index(stage)


def evaluate_closed_loop(
    model,
    tok,
    seeds: list[int],
    max_calls: int = 15,
    batch_size: int = 64,
):
    """Run batched closed-loop evaluation collecting both strict (1-shot/stage) and retry-allowed metrics."""
    n = len(seeds)
    states = [cube.random_state(random.Random(s)) for s in seeds]
    teacher_htm = [sum(len(m) for _, _, m in cube.solve_cfop(st)) for st in states]

    # Per-cube tracking
    strict_alive = [True] * n
    strict_fail_stage: list[str | None] = [None] * n
    strict_fail_reason: list[str | None] = [None] * n
    strict_calls = [0] * n
    strict_htm = [0] * n

    retry_alive = [True] * n
    retry_solved = [st == cube.SOLVED for st in states]
    retry_calls = [0] * n
    retry_htm = [0] * n
    retry_stop_reason: list[str | None] = [None] * n

    for i in range(n):
        if retry_solved[i]:
            retry_alive[i] = False

    for step in range(max_calls):
        active = [i for i in range(n) if retry_alive[i]]
        if not active:
            break
        prompts = [prompt_ids(tok, cube.state_text(states[i]), cube.QUESTION) for i in active]
        preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)

        for i, pred in zip(active, preds):
            cur = states[i]
            expected = cube.current_stage(cur)
            assert expected is not None
            exp_rank = stage_rank(expected)
            p_stage, p_moves = cube.parse_answer(pred)

            retry_calls[i] += 1
            if strict_alive[i]:
                strict_calls[i] += 1

            if p_moves is None:
                reason = "bad_format" if p_stage is None else "bad_moves"
                if strict_alive[i]:
                    strict_alive[i] = False
                    strict_fail_stage[i] = expected
                    strict_fail_reason[i] = reason
                retry_alive[i] = False
                retry_stop_reason[i] = reason
                continue

            nxt = cube.apply_moves(cur, p_moves)
            nxt_stage = cube.current_stage(nxt)
            nxt_rank = stage_rank(nxt_stage)
            states[i] = nxt
            retry_htm[i] += len(p_moves)

            if strict_alive[i]:
                strict_htm[i] += len(p_moves)
                if p_stage != expected:
                    strict_alive[i] = False
                    strict_fail_stage[i] = expected
                    strict_fail_reason[i] = f"wrong_tag:{p_stage}"
                elif nxt_rank < exp_rank:
                    strict_alive[i] = False
                    strict_fail_stage[i] = expected
                    strict_fail_reason[i] = "regressed"
                elif nxt_rank == exp_rank:
                    strict_alive[i] = False
                    strict_fail_stage[i] = expected
                    strict_fail_reason[i] = "incomplete"

            if nxt == cube.SOLVED:
                retry_solved[i] = True
                retry_alive[i] = False

    for i in range(n):
        if retry_alive[i]:
            retry_stop_reason[i] = "budget_exhausted"

    strict_solved = [strict_alive[i] and retry_solved[i] for i in range(n)]
    per_cube = [
        {
            "seed": seeds[i],
            "strict_solved": strict_solved[i],
            "strict_fail_stage": strict_fail_stage[i],
            "strict_fail_reason": strict_fail_reason[i],
            "strict_calls": strict_calls[i],
            "strict_htm": strict_htm[i],
            "retry_solved": retry_solved[i],
            "retry_calls": retry_calls[i],
            "retry_htm": retry_htm[i],
            "retry_stop_reason": retry_stop_reason[i],
            "teacher_htm": teacher_htm[i],
        }
        for i in range(n)
    ]
    return per_cube


def evaluate_isolated_stages(model, tok, seeds: list[int], batch_size: int = 64):
    """Evaluate 1-shot accuracy on each stage independently using teacher-reached states."""
    items = []
    for s in seeds:
        st = cube.random_state(random.Random(s))
        for sb, stage_name, moves in cube.solve_cfop(st):
            items.append((sb, stage_name, moves))

    prompts = [prompt_ids(tok, cube.state_text(sb), cube.QUESTION) for sb, _, _ in items]
    preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)

    stats = {
        st: {"n": 0, "stage_ok": 0, "exact_teacher": 0, "tag_ok": 0, "bad_fmt": 0, "regressed": 0}
        for st in cube.STAGES
    }
    for (sb, expected, gold_moves), pred in zip(items, preds):
        rec = stats[expected]
        rec["n"] += 1
        p_stage, p_moves = cube.parse_answer(pred)
        if p_stage == expected:
            rec["tag_ok"] += 1
        if p_moves is None:
            rec["bad_fmt"] += 1
            continue
        if p_stage == expected and p_moves == gold_moves:
            rec["exact_teacher"] += 1
        nxt = cube.apply_moves(sb, p_moves)
        exp_rank = stage_rank(expected)
        nxt_rank = stage_rank(cube.current_stage(nxt))
        if p_stage == expected and nxt_rank > exp_rank:
            rec["stage_ok"] += 1
        elif nxt_rank < exp_rank:
            rec["regressed"] += 1

    return stats


def summarize(per_cube: list[dict], isolated: dict) -> dict:
    n = len(per_cube)
    strict_n = sum(r["strict_solved"] for r in per_cube)
    retry_n = sum(r["retry_solved"] for r in per_cube)
    recovered_n = sum((not r["strict_solved"]) and r["retry_solved"] for r in per_cube)

    strict_htms = [r["strict_htm"] for r in per_cube if r["strict_solved"]]
    retry_htms = [r["retry_htm"] for r in per_cube if r["retry_solved"]]
    retry_calls = [r["retry_calls"] for r in per_cube if r["retry_solved"]]
    teacher_htms = [r["teacher_htm"] for r in per_cube]

    fail_stages = Counter(r["strict_fail_stage"] for r in per_cube if not r["strict_solved"])
    fail_reasons = Counter(r["strict_fail_reason"] for r in per_cube if not r["strict_solved"])

    return {
        "n": n,
        "strict_solve": strict_n / n,
        "strict_n": strict_n,
        "retry_solve": retry_n / n,
        "retry_n": retry_n,
        "recovered_n": recovered_n,
        "strict_htm_mean": sum(strict_htms) / len(strict_htms) if strict_htms else None,
        "retry_htm_mean": sum(retry_htms) / len(retry_htms) if retry_htms else None,
        "retry_calls_mean": sum(retry_calls) / len(retry_calls) if retry_calls else None,
        "teacher_htm_mean": sum(teacher_htms) / n,
        "strict_fail_stages": dict(fail_stages),
        "strict_fail_reasons": dict(fail_reasons),
        "isolated": isolated,
    }


def print_report(label: str, summary: dict, dt: float):
    n = summary["n"]
    s_pct = 100 * summary["strict_solve"]
    r_pct = 100 * summary["retry_solve"]
    s_se = 100 * math.sqrt(summary["strict_solve"] * (1 - summary["strict_solve"]) / n)
    r_se = 100 * math.sqrt(summary["retry_solve"] * (1 - summary["retry_solve"]) / n)
    print(f"=== {label} ({n} cubes, {dt:.1f}s) ===")
    print(
        f"Closed-loop STRICT (1-shot/stage): {s_pct:5.1f}% +/- {1.96 * s_se:.1f}pp "
        f"({summary['strict_n']}/{n})"
        + (f" | mean HTM {summary['strict_htm_mean']:.2f}" if summary["strict_htm_mean"] else "")
    )
    print(
        f"Closed-loop RETRY  (<= budget)   : {r_pct:5.1f}% +/- {1.96 * r_se:.1f}pp "
        f"({summary['retry_n']}/{n}, +{summary['recovered_n']} recovered)"
        + (
            f" | mean HTM {summary['retry_htm_mean']:.2f}, calls {summary['retry_calls_mean']:.2f}"
            if summary["retry_htm_mean"]
            else ""
        )
    )
    print(f"Teacher mean HTM: {summary['teacher_htm_mean']:.2f}")
    if summary["strict_fail_stages"]:
        print("Strict fail by stage :", summary["strict_fail_stages"])
        print("Strict fail by reason:", summary["strict_fail_reasons"])
    print("Isolated per-stage 1-shot accuracy (on teacher-reached states):")
    for st in cube.STAGES:
        rec = summary["isolated"][st]
        m = rec["n"]
        if not m:
            continue
        ok = 100 * rec["stage_ok"] / m
        ex = 100 * rec["exact_teacher"] / m
        tag = 100 * rec["tag_ok"] / m
        fmt = 100 * rec["bad_fmt"] / m
        print(f"  {st:6s}: pass {ok:5.1f}% | exact_teacher {ex:5.1f}% | tag {tag:5.1f}% | bad_fmt {fmt:4.1f}% (n={m})")


def compare_files(path_a: str, path_b: str):
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())
    ca, cb = a["per_cube"], b["per_cube"]
    assert [r["seed"] for r in ca] == [r["seed"] for r in cb], "seed mismatch between runs"
    for metric in ("strict_solved", "retry_solved"):
        va = [float(r[metric]) for r in ca]
        vb = [float(r[metric]) for r in cb]
        diff, se, p = paired_diff_test(va, vb)  # mean(b - a)
        print(
            f"{metric:14s}: A={100*sum(va)/len(va):5.1f}% -> B={100*sum(vb)/len(vb):5.1f}% | "
            f"B-A {100*diff:+.2f}pp +/- {196*se:.2f}pp (95% CI, p={p:.4g})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="checkpoint path")
    ap.add_argument("--cubes", type=int, default=1000)
    ap.add_argument("--seed_start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--max_calls", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="", help="write JSON report here")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="paired comparison of two JSON reports")
    args = ap.parse_args()

    if args.compare:
        compare_files(args.compare[0], args.compare[1])
        return

    assert args.ckpt, "provide checkpoint path or --compare"
    t0 = time.time()
    model, tok = load_model(args.ckpt, args.device)
    seeds = list(range(args.seed_start, args.seed_start + args.cubes))
    per_cube = evaluate_closed_loop(model, tok, seeds, max_calls=args.max_calls, batch_size=args.batch_size)
    isolated = evaluate_isolated_stages(model, tok, seeds, batch_size=args.batch_size)
    summary = summarize(per_cube, isolated)
    dt = time.time() - t0
    print_report(Path(args.ckpt).stem, summary, dt)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"ckpt": args.ckpt, "summary": summary, "per_cube": per_cube}, indent=2))
        print(f"wrote {out_p}")


if __name__ == "__main__":
    main()
