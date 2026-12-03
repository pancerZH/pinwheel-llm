"""Closed-loop ladder matches and isolated per-phase evaluation of an 8x8 Othello model (stage 10).

Evaluates a checkpoint on held-out seeds (20_000_000+, disjoint from train/dev):
  1. Closed-loop matches against a ladder of opponents (default: random, greedy, positional, ab2, ab4, teacher).
     Each opponent plays N games (half as Black, half as White, using paired 4-ply random openings so color bias cancels).
     Illegal or malformed moves terminate the game as an immediate loss and are tracked separately.
  2. Isolated 1-shot accuracy on held-out teacher positions split by phase (opening / midgame / endgame):
     legal rate, exact teacher match, optimal-tie match (score == best_score), and exact disc-diff regret in endgame.

Examples:
    uv run python scripts/othello_eval.py ckpt/10a-othello-marked.pt --out runs/othello/10a-marked.json
    uv run python scripts/othello_eval.py ckpt/10a-othello-raw.pt --raw --out runs/othello/10a-raw.json
    uv run python scripts/othello_eval.py --compare runs/othello/10a-marked.json runs/othello/10a-raw.json
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from pinwheel import othello
from pinwheel.bench import paired_diff_test, paired_rate_report
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import greedy_answers, prompt_ids
from pinwheel.tokenizer import load_tokenizer

EVAL_SEED_START = 20_000_000
MAX_NEW_TOKENS = 6
DEFAULT_OPPONENTS = ("random", "greedy", "positional", "ab2", "ab4", "teacher")


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, tok


def _wilson_ci(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_vs_opponent(
    model,
    tok,
    eng: othello.OthelloEngine,
    opponent: str,
    n_games: int,
    show_legal: bool = True,
    open_plies: int = 4,
    batch_size: int = 128,
) -> dict:
    """Play n_games against `opponent` (paired openings: each opening played once as Black, once as White)."""
    n_pairs = (n_games + 1) // 2
    games: list[othello.OthelloGame] = []
    model_sides: list[int] = []
    opp_rngs: list[random.Random] = []
    seeds: list[int] = []

    for p_i in range(n_pairs):
        seed = EVAL_SEED_START + p_i
        for side in (0, 1):
            if len(games) >= n_games:
                break
            open_rng = random.Random(seed)
            g = othello.OthelloGame()
            for _ in range(open_plies):
                if g.done:
                    break
                me, opp = g.current_boards()
                g.step(othello.random_move(me, opp, open_rng))
            games.append(g)
            model_sides.append(side)
            opp_rngs.append(random.Random(seed * 2 + side + 1))
            seeds.append(seed)

    n = len(games)
    alive = [not g.done for g in games]
    fail_reason: list[str | None] = [None] * n
    model_moves = [0] * n

    while True:
        # Advance opponent turns until all alive games are either done or waiting for model
        for i in range(n):
            while alive[i] and not games[i].done and games[i].turn != model_sides[i]:
                me, opp = games[i].current_boards()
                sq = othello.choose_opponent_move(opponent, eng, me, opp, opp_rngs[i])
                games[i].step(sq)
            if games[i].done:
                alive[i] = False

        active = [i for i in range(n) if alive[i]]
        if not active:
            break

        prompts = [
            prompt_ids(tok, othello.board_text(*games[i].current_boards(), show_legal=show_legal), othello.QUESTION)
            for i in active
        ]
        preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)

        for i, pred in zip(active, preds):
            g = games[i]
            model_moves[i] += 1
            sq = othello.parse_move(pred)
            if sq is None:
                alive[i] = False
                fail_reason[i] = "bad_format"
                continue
            if not (g.legal_mask() & (1 << sq)):
                alive[i] = False
                fail_reason[i] = "illegal_move"
                continue
            g.step(sq)
            if g.done:
                alive[i] = False

    results = []
    wins = draws = losses = bad_fmt = illegal = 0
    disc_diff_sum = 0
    valid_finished = 0
    total_moves = sum(model_moves)

    for i in range(n):
        b, w = games[i].score()
        diff = (b - w) if model_sides[i] == 0 else (w - b)
        if fail_reason[i] is not None:
            outcome = -1
            losses += 1
            if fail_reason[i] == "bad_format":
                bad_fmt += 1
            else:
                illegal += 1
        else:
            valid_finished += 1
            disc_diff_sum += diff
            if diff > 0:
                outcome = 1
                wins += 1
            elif diff < 0:
                outcome = -1
                losses += 1
            else:
                outcome = 0
                draws += 1
        results.append(
            {
                "seed": seeds[i],
                "model_side": model_sides[i],
                "outcome": outcome,
                "won": outcome == 1,
                "score": 1.0 if outcome == 1 else (0.5 if outcome == 0 else 0.0),
                "disc_diff": diff,
                "moves": model_moves[i],
                "fail_reason": fail_reason[i],
            }
        )

    score_pts = wins + 0.5 * draws
    score_rate = score_pts / n
    lo, hi = _wilson_ci(score_pts, n)
    legal_moves_ok = total_moves - bad_fmt - illegal
    return {
        "opponent": opponent,
        "n_games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": score_rate,
        "ci95": [lo, hi],
        "bad_format_games": bad_fmt,
        "illegal_games": illegal,
        "legal_move_rate": legal_moves_ok / max(1, total_moves),
        "total_model_moves": total_moves,
        "mean_disc_diff_finished": disc_diff_sum / max(1, valid_finished),
        "games": results,
    }


def evaluate_isolated_phases(
    model,
    tok,
    eng: othello.OthelloEngine,
    n_games: int = 80,
    show_legal: bool = True,
    depth: int = 6,
    exact_empties: int = 12,
    batch_size: int = 128,
) -> dict:
    """Evaluate 1-shot accuracy on held-out teacher positions split by opening / midgame / endgame."""
    items = []
    for i in range(n_games):
        seed = EVAL_SEED_START + 500_000 + i
        trace = othello.play_teacher_game(eng, random.Random(seed), depth=depth, exact_empties=exact_empties)
        for me, opp, gold_sq, phase in trace:
            _, best_sc, is_exact, scores_map = eng.best_move(
                me, opp, depth=depth, exact_empties=exact_empties, all_scores=True
            )
            items.append((me, opp, gold_sq, phase, best_sc, is_exact, scores_map))

    prompts = [
        prompt_ids(tok, othello.board_text(me, opp, show_legal=show_legal), othello.QUESTION)
        for me, opp, _, _, _, _, _ in items
    ]
    preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)

    stats = {
        p: {
            "n": 0,
            "legal": 0,
            "exact_teacher": 0,
            "optimal_tie": 0,
            "bad_format": 0,
            "illegal": 0,
            "regret_sum": 0.0,
            "regret_n": 0,
        }
        for p in ("opening", "midgame", "endgame")
    }

    for (me, opp, gold_sq, phase, best_sc, is_exact, scores_map), pred in zip(items, preds):
        rec = stats[phase]
        rec["n"] += 1
        sq = othello.parse_move(pred)
        if sq is None:
            rec["bad_format"] += 1
            continue
        if sq not in scores_map:
            rec["illegal"] += 1
            continue
        rec["legal"] += 1
        if sq == gold_sq:
            rec["exact_teacher"] += 1
        if scores_map[sq] == best_sc:
            rec["optimal_tie"] += 1
        if is_exact:
            rec["regret_sum"] += float(best_sc - scores_map[sq])
            rec["regret_n"] += 1

    for rec in stats.values():
        n = max(1, rec["n"])
        rec["legal_rate"] = rec["legal"] / n
        rec["exact_teacher_rate"] = rec["exact_teacher"] / n
        rec["optimal_tie_rate"] = rec["optimal_tie"] / n
        rec["mean_exact_regret"] = rec["regret_sum"] / max(1, rec["regret_n"]) if rec["regret_n"] else None
    return stats


def compare_reports(path_a: str, path_b: str):
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())
    print(f"Compare A={path_a} -> B={path_b} (B - A):")
    for opp in a["ladder"]:
        if opp not in b["ladder"]:
            continue
        ga = a["ladder"][opp]["games"]
        gb = b["ladder"][opp]["games"]
        n = min(len(ga), len(gb))
        wa = np.array([1.0 if g["won"] else 0.0 for g in ga[:n]])
        wb = np.array([1.0 if g["won"] else 0.0 for g in gb[:n]])
        print("  " + paired_rate_report(f"win vs {opp}", wa, wb))
        sa = np.array([float(g["score"]) for g in ga[:n]])
        sb = np.array([float(g["score"]) for g in gb[:n]])
        diff, se, p = paired_diff_test(sa, sb)
        print(
            f"  {'score vs ' + opp:14s}: A={100*np.mean(sa):6.2f}% -> B={100*np.mean(sb):6.2f}% | "
            f"B-A {100*diff:+6.2f}pp +/- {196*se:.2f}pp (95% CI, p={p:.4g})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="checkpoint path")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two eval json files")
    ap.add_argument("--raw", action="store_true", help="omit legal-move '*' markers from board prompt")
    ap.add_argument("--games", type=int, default=200, help="games per ladder opponent (even number)")
    ap.add_argument("--isolated_games", type=int, default=80, help="held-out teacher games for phase breakdown")
    ap.add_argument("--opponents", default=",".join(DEFAULT_OPPONENTS))
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="", help="optional json output path")
    args = ap.parse_args()

    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
        return
    if not args.ckpt:
        ap.error("provide a checkpoint path or --compare A B")

    t0 = time.time()
    show_legal = not args.raw
    model, tok = load_model(args.ckpt, args.device)
    eng = othello.OthelloEngine()
    opponents = [x.strip() for x in args.opponents.split(",") if x.strip()]

    ladder = {}
    print(f"Evaluating {args.ckpt} ({'marked *' if show_legal else 'raw'}, {args.games} games/opponent):")
    for opp in opponents:
        t1 = time.time()
        res = evaluate_vs_opponent(model, tok, eng, opp, args.games, show_legal=show_legal, batch_size=args.batch_size)
        ladder[opp] = res
        lo, hi = res["ci95"]
        print(
            f"  vs {opp:10s}: {res['wins']:3d}W/{res['draws']:2d}D/{res['losses']:3d}L  "
            f"score={100*res['score_rate']:5.1f}% [{100*lo:4.1f},{100*hi:4.1f}]  "
            f"legal={100*res['legal_move_rate']:6.2f}%  "
            f"diff={res['mean_disc_diff_finished']:+5.1f}  ({time.time()-t1:.1f}s)"
        )

    phases = evaluate_isolated_phases(
        model, tok, eng, n_games=args.isolated_games, show_legal=show_legal, batch_size=args.batch_size
    )
    print("Isolated teacher-board accuracy:")
    for p in ("opening", "midgame", "endgame"):
        r = phases[p]
        reg = f"  exact_regret={r['mean_exact_regret']:.2f} discs" if r["mean_exact_regret"] is not None else ""
        print(
            f"  {p:8s} (n={r['n']:4d}): legal={100*r['legal_rate']:6.2f}%  "
            f"exact={100*r['exact_teacher_rate']:5.1f}%  opt_tie={100*r['optimal_tie_rate']:5.1f}%{reg}"
        )

    report = {
        "ckpt": args.ckpt,
        "show_legal": show_legal,
        "games_per_opponent": args.games,
        "isolated_games": args.isolated_games,
        "elapsed_s": time.time() - t0,
        "ladder": ladder,
        "phases": phases,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))
        print(f"Saved report -> {out_p}")


if __name__ == "__main__":
    main()
