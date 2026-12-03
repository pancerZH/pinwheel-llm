"""Closed-loop and per-tier logical evaluation of a 9x9 Minesweeper model (stage 9).

Evaluates a checkpoint on N held-out games (default 1000, seeds 20_000_000..20_000_999, disjoint from train/dev):
  1. Closed-loop win rate (compared against the exact teacher's win rate on the exact same seeds), plus failure
     breakdown (boom on single-rule board, boom on coupled-CSP board, boom on true guess board, invalid/repeat move).
  2. Isolated per-tier accuracy on teacher-reached boards (single / coupled / guess):
     - For single & coupled: % picking ANY 100%-safe cell, % matching teacher's exact cell, % invalid/repeat.
     - For guess: % matching teacher's min-probability cell, % choosing any equally low-risk cell, and mean risks on valid guesses.

    uv run python scripts/mines_eval.py ckpt/9a-mines-100k.pt
    uv run python scripts/mines_eval.py ckpt/9a-mines-100k.pt --games 1000 --out runs/mines/9a-mines-100k-1000.json
    uv run python scripts/mines_eval.py --compare runs/mines/a.json runs/mines/b.json
"""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

from pinwheel import mines
from pinwheel.bench import paired_rate_report
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import greedy_answers, prompt_ids
from pinwheel.tokenizer import load_tokenizer

EVAL_SEED_START = 20_000_000
MAX_NEW_TOKENS = 6


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, tok


def evaluate_closed_loop(model, tok, seeds: list[int], batch_size: int = 128, max_steps: int = 80):
    n = len(seeds)
    games = [mines.MinesGame.new(random.Random(s)) for s in seeds]
    teacher_wins = [mines.play_teacher_game(random.Random(s))[0] for s in seeds]

    alive = [not g.done for g in games]
    steps = [0] * n
    fail_reason: list[str | None] = [None] * n

    for _ in range(max_steps):
        active = [i for i in range(n) if alive[i]]
        if not active:
            break
        prompts = [prompt_ids(tok, mines.board_text(games[i].visible), mines.QUESTION) for i in active]
        preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)
        for i, pred in zip(active, preds):
            g = games[i]
            idx = mines.parse_move(pred)
            steps[i] += 1
            if idx is None:
                alive[i] = False
                fail_reason[i] = "bad_format"
                continue
            if g.visible[idx] != -1:
                alive[i] = False
                fail_reason[i] = "already_open"
                continue
            vis_before = list(g.visible)
            res = g.open(idx)
            if res == "win":
                alive[i] = False
            elif res == "boom":
                alive[i] = False
                _, tier, _, _ = mines.solve_step(vis_before, mines.N_MINES, full_safe=False)
                fail_reason[i] = f"boom_on_{tier}"

    for i in range(n):
        if alive[i]:
            fail_reason[i] = "max_steps"

    return [
        {
            "seed": seeds[i],
            "won": games[i].won,
            "teacher_won": teacher_wins[i],
            "steps": steps[i],
            "revealed": games[i].revealed,
            "fail_reason": fail_reason[i],
        }
        for i in range(n)
    ]


def evaluate_isolated_tiers(model, tok, seeds: list[int], batch_size: int = 128, max_games: int = 400):
    """Evaluate 1-shot accuracy on teacher-reached boards broken down by single / coupled / guess."""
    items = []
    for s in seeds[:max_games]:
        _, trace = mines.play_teacher_game(random.Random(s))
        for vis, move_idx, tier, _ in trace:
            risks = {}
            _, _, safe_set, _ = mines.solve_step(vis, mines.N_MINES, full_safe=True, guess_risks=risks)
            items.append((vis, move_idx, tier, safe_set, risks))

    prompts = [prompt_ids(tok, mines.board_text(vis), mines.QUESTION) for vis, _, _, _, _ in items]
    preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)

    stats = {
        t: {"n": 0, "safe_ok": 0, "exact_teacher": 0, "invalid": 0, "repeat": 0}
        for t in ("single", "coupled", "guess")
    }
    guess = stats["guess"]
    guess.update(min_risk_ok=0, chosen_risk_sum=0.0, min_risk_sum=0.0)
    for (vis, gold, tier, safe_set, risks), pred in zip(items, preds):
        rec = stats[tier]
        rec["n"] += 1
        idx = mines.parse_move(pred)
        if idx is None:
            rec["invalid"] += 1
            continue
        if vis[idx] != -1:
            rec["repeat"] += 1
            continue
        if idx == gold:
            rec["exact_teacher"] += 1
        if tier == "guess":
            minimum = min(risks.values())
            guess["min_risk_ok"] += int(risks[idx] <= minimum + 1e-12)
            guess["chosen_risk_sum"] += risks[idx]
            guess["min_risk_sum"] += minimum
        elif idx in safe_set:
            rec["safe_ok"] += 1
    return stats


def summarize(per_game: list[dict], isolated: dict) -> dict:
    n = len(per_game)
    wins = sum(r["won"] for r in per_game)
    t_wins = sum(r["teacher_won"] for r in per_game)
    fails = Counter(r["fail_reason"] for r in per_game if not r["won"])
    win_steps = [r["steps"] for r in per_game if r["won"]]
    return {
        "n": n,
        "win_rate": wins / n,
        "wins": wins,
        "teacher_win_rate": t_wins / n,
        "teacher_wins": t_wins,
        "mean_win_steps": sum(win_steps) / len(win_steps) if win_steps else None,
        "mean_revealed": sum(r["revealed"] for r in per_game) / n,
        "fail_reasons": dict(fails),
        "isolated": isolated,
    }


def print_report(label: str, summary: dict, dt: float):
    n = summary["n"]
    w_pct = 100 * summary["win_rate"]
    t_pct = 100 * summary["teacher_win_rate"]
    se = 100 * math.sqrt(summary["win_rate"] * (1 - summary["win_rate"]) / n)
    print(f"=== {label} ({n} games, {dt:.1f}s) ===")
    print(
        f"Closed-loop WIN RATE : {w_pct:5.1f}% +/- {1.96 * se:.1f}pp ({summary['wins']}/{n}) "
        f"| exact teacher: {t_pct:5.1f}% ({summary['teacher_wins']}/{n})"
    )
    print(
        f"Mean revealed cells  : {summary['mean_revealed']:.1f} / 71"
        + (f" | mean win steps: {summary['mean_win_steps']:.2f}" if summary["mean_win_steps"] else "")
    )
    if summary["fail_reasons"]:
        print("Fail breakdown       :", summary["fail_reasons"])
    print("Isolated per-tier accuracy (on teacher-reached boards):")
    for t in ("single", "coupled", "guess"):
        rec = summary["isolated"][t]
        m = rec["n"]
        if not m:
            continue
        ex = 100 * rec["exact_teacher"] / m
        inv = 100 * (rec["invalid"] + rec["repeat"]) / m
        if t != "guess":
            sf = 100 * rec["safe_ok"] / m
            print(f"  {t:8s}: safe_ok {sf:5.1f}% | exact_teacher {ex:5.1f}% | invalid/rep {inv:4.1f}% (n={m})")
        else:
            valid = m - rec["invalid"] - rec["repeat"]
            print(f"  {t:8s}: min_risk {100*rec['min_risk_ok']/m:5.1f}% | exact_teacher {ex:5.1f}% | "
                  f"invalid/rep {inv:4.1f}% (n={m})")
            if valid:
                print(f"    Mean P(mine), {valid} valid guesses: chosen {rec['chosen_risk_sum']/valid:.4f}, "
                      f"minimum {rec['min_risk_sum']/valid:.4f}")


def compare_files(path_a: str, path_b: str):
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())
    ga, gb = a["per_game"], b["per_game"]
    assert [r["seed"] for r in ga] == [r["seed"] for r in gb], "seed mismatch"
    va = [float(r["won"]) for r in ga]
    vb = [float(r["won"]) for r in gb]
    print(paired_rate_report("win_rate", va, vb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="checkpoint path")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed_start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--isolated_games", type=int, default=400)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        compare_files(args.compare[0], args.compare[1])
        return

    assert args.ckpt, "provide checkpoint path or --compare"
    t0 = time.time()
    model, tok = load_model(args.ckpt, args.device)
    seeds = list(range(args.seed_start, args.seed_start + args.games))
    per_game = evaluate_closed_loop(model, tok, seeds, batch_size=args.batch_size)
    isolated = evaluate_isolated_tiers(model, tok, seeds, batch_size=args.batch_size, max_games=args.isolated_games)
    summary = summarize(per_game, isolated)
    dt = time.time() - t0
    print_report(Path(args.ckpt).stem, summary, dt)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"ckpt": args.ckpt, "summary": summary, "per_game": per_game}, indent=2))
        print(f"wrote {out_p}")


if __name__ == "__main__":
    main()
