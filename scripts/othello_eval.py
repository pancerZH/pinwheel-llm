"""Closed-loop ladder matches and isolated per-phase evaluation of an 8x8 Othello model (stage 10).

Evaluates a checkpoint on held-out seeds (20_000_000+, disjoint from train/dev):
  1. Closed-loop matches against a ladder of opponents (default: random, greedy, positional, ab2, ab4, teacher).
     Openings are distinct positions after `--open_plies` random plies that never occur in the training file, each
     played once as Black and once as White. Every opponent but `random` and the model's greedy decoding are
     deterministic, so a repeated opening would replay the same game, and an opening seen in training lets the
     model replay memorized teacher games instead of playing.
     Illegal or malformed moves terminate the game as an immediate loss and are tracked separately.
  2. Isolated 1-shot accuracy on held-out teacher positions split by phase (opening / midgame / endgame), each also
     reported on positions absent from the training file up to symmetry (`*_unseen`): legal rate, exact teacher match,
     optimal-tie match (score == best_score, the main metric: about a quarter of endgame positions have tied best
     moves and the label is only the lexicographically smallest), and exact disc-diff regret in endgame.

Decoding (`--decode`):
  - free:   greedy generation, parsed as a coordinate (illegal = loss): can the model find legal moves at all?
  - masked: the legal move whose two answer tokens have the highest joint log-prob: how good are its choices?
`engine:<kind>` in place of a checkpoint plays a built-in engine on the same ladder (e.g. the teacher's strength).

Examples:
    uv run python scripts/othello_eval.py ckpt/10a-othello-marked.pt --out runs/othello/10a-marked.json
    uv run python scripts/othello_eval.py ckpt/10a-othello-raw.pt --raw --out runs/othello/10a-raw.json
    uv run python scripts/othello_eval.py ckpt/10a-othello-raw.pt --raw --decode masked --out runs/othello/10a-raw-masked.json
    uv run python scripts/othello_eval.py ckpt/10a-othello-raw.pt --raw --decode masked --sym --out runs/othello/10a-raw-sym.json
    uv run python scripts/othello_eval.py ckpt/10c-othello-canon.pt --raw --canon --decode masked --out runs/othello/10c-canon.json
    uv run python scripts/othello_eval.py engine:teacher --opponents ab2,ab4 --out runs/othello/teacher.json
    uv run python scripts/othello_eval.py --compare runs/othello/10a-raw.json runs/othello/10a-marked.json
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
from pinwheel.qa import QA_DIR, answer_ids, greedy_answers, prompt_ids
from pinwheel.tokenizer import load_tokenizer

EVAL_SEED_START = 20_000_000
ISOLATED_SEED_START = EVAL_SEED_START + 500_000
MAX_NEW_TOKENS = 6
DEFAULT_OPPONENTS = ("random", "greedy", "positional", "ab2", "ab4", "teacher")
DEFAULT_TRAIN_FILE = QA_DIR / "othello-raw-train-50k.jsonl"
PHASES = ("opening", "midgame", "endgame")


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, tok


def board_key(me: int, opp: int) -> tuple[int, int]:
    """A position up to symmetry: seen/unseen ignores orientation, so raw and canonical models share one test set."""
    return othello.canonical(me, opp)[:2]


_ME_BITS = str.maketrans("XO+*", "1000")
_OPP_BITS = str.maketrans("XO+*", "0100")


def _parse_board(context: str) -> tuple[int, int]:
    cells = "".join(line[2:] for line in context.splitlines()[2:])[::-1]
    return int(cells.translate(_ME_BITS), 2), int(cells.translate(_OPP_BITS), 2)


def load_train_boards(path: str) -> set[tuple[int, int]]:
    """Every training board up to symmetry, to tell seen positions from unseen ones."""
    if not path:
        return set()
    if not Path(path).exists():
        print(f"Training file {path} not found: openings are not filtered and every position counts as unseen")
        return set()
    t0 = time.time()
    with open(path) as f:
        seen = {board_key(*_parse_board(json.loads(line)["context"])) for line in f}
    print(f"Loaded {len(seen)} distinct training boards (up to symmetry) from {path} ({time.time() - t0:.1f}s)")
    return seen


def make_openings(n: int, open_plies: int, seen: set[tuple[int, int]]) -> list[tuple[str, ...]]:
    """n distinct opening positions after open_plies random plies, none of them a training board (as move lists)."""
    openings, keys = [], set()
    for attempt in range(200 * n):
        if len(openings) == n:
            break
        rng = random.Random(EVAL_SEED_START + attempt)
        g = othello.OthelloGame()
        moves = []
        for _ in range(open_plies):
            if g.done:
                break
            sq = othello.random_move(*g.current_boards(), rng)
            g.step(sq)
            moves.append(othello.sq_name(sq))
        key = (g.black, g.white, g.turn)
        if g.done or key in keys or board_key(*g.current_boards()) in seen:
            continue
        keys.add(key)
        openings.append(tuple(moves))
    if len(openings) < n:
        raise ValueError(f"Only {len(openings)} of {n} distinct unseen openings after {open_plies} plies; use more plies")
    return openings


def context(me: int, opp: int, show_legal: bool, fmt: str) -> str:
    """The prompt's board text: marked or raw, or one of othello.PROMPT_FORMATS (raw boards only)."""
    return othello.board_text(me, opp, show_legal=show_legal) if fmt == "plain" else othello.prompt_text(me, opp, fmt)


@torch.inference_mode()
def legal_logprobs(model, tok, boards: list[tuple[int, int]], show_legal: bool, batch_size: int,
                   fmt: str = "plain") -> list[dict[int, float]]:
    """For each board, the joint log-prob of the column and row tokens of every legal move."""
    col_ids = [answer_ids(tok, f"{c}1")[0] for c in othello.COLS]
    row_ids = [answer_ids(tok, f"a{r}")[1] for r in othello.ROWS]
    head = model.tok_emb.weight if model.head is None else model.head.weight
    device = head.device

    # One sequence per (board, legal column): prompt + column token, read at the prompt's end and after the column.
    seqs, owners = [], []
    legal = [othello.mask_to_sqs(othello.legal_moves(me, opp)) for me, opp in boards]
    for i, (me, opp) in enumerate(boards):
        prompt = prompt_ids(tok, context(me, opp, show_legal, fmt), othello.QUESTION)
        for c in sorted({sq & 7 for sq in legal[i]}):
            seqs.append(prompt + [col_ids[c]])
            owners.append((i, c))

    col_lp, row_lp = {}, {}
    pad = tok.token_to_id("<|pad|>")
    for k in range(0, len(seqs), batch_size):
        chunk = seqs[k : k + batch_size]
        lens = torch.tensor([len(s) for s in chunk], device=device)
        x = torch.full((len(chunk), int(lens.max())), pad, device=device)
        for j, s in enumerate(chunk):
            x[j, : len(s)] = torch.tensor(s, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.hidden(x)
        rows = torch.arange(len(chunk), device=device)
        lp_first = torch.log_softmax(h[rows, lens - 2].float() @ head.float().T, -1)[:, col_ids].cpu()
        lp_second = torch.log_softmax(h[rows, lens - 1].float() @ head.float().T, -1)[:, row_ids].cpu()
        for j, (i, c) in enumerate(owners[k : k + batch_size]):
            col_lp[i, c] = float(lp_first[j, c])
            row_lp[i, c] = lp_second[j].tolist()

    return [{sq: col_lp[i, sq & 7] + row_lp[i, sq & 7][sq >> 3] for sq in sqs} for i, sqs in enumerate(legal)]


def best_scored(scores: dict[int, float]) -> int:
    """The highest-scoring move; ties go to the lexicographically smallest coordinate, like the teacher."""
    return max(sorted(scores, key=othello.sq_name), key=scores.get)


def model_player(model, tok, show_legal: bool, decode: str, batch_size: int, canon: bool = False, sym: bool = False,
                 fmt: str = "plain"):
    """A player: list of (me, opp) boards -> list of chosen squares (None if the answer is not a coordinate).

    canon: the model was trained on canonical boards, so it reads each board in its canonical orientation and its
    move is turned back. sym (masked only): sum the legal-move log-probs over the 4 orientations of START_SYMS.
    """

    def free(boards):
        prompts = [prompt_ids(tok, context(me, opp, show_legal, fmt), othello.QUESTION) for me, opp in boards]
        preds = greedy_answers(model, tok, prompts, batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)
        return [othello.parse_move(p) for p in preds]

    def masked(boards):
        frames = othello.START_SYMS if sym else (0,)
        totals = [dict.fromkeys(othello.mask_to_sqs(othello.legal_moves(me, opp)), 0.0) for me, opp in boards]
        for t in frames:
            turned = [(othello.transform(me, t), othello.transform(opp, t)) for me, opp in boards]
            for total, scores in zip(totals, legal_logprobs(model, tok, turned, show_legal, batch_size, fmt)):
                for sq, lp in scores.items():
                    total[othello.SYM_INV_SQ[t][sq]] += lp
        return [best_scored(total) for total in totals]

    play = masked if decode == "masked" else free
    if not canon:
        return play

    def play_canonical(boards):
        turned = [othello.canonical(me, opp) for me, opp in boards]
        moves = play([(me, opp) for me, opp, _ in turned])
        return [None if sq is None else othello.SYM_INV_SQ[t][sq] for sq, (_, _, t) in zip(moves, turned)]

    return play_canonical


def engine_player(kind: str, eng: othello.OthelloEngine):
    rng = random.Random(EVAL_SEED_START - 1)
    return lambda boards: [othello.choose_opponent_move(kind, eng, me, opp, rng) for me, opp in boards]


def _wilson_ci(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_vs_opponent(player, eng: othello.OthelloEngine, opponent: str, openings: list[tuple[str, ...]]) -> dict:
    """Play every opening once as Black and once as White against `opponent`."""
    games: list[othello.OthelloGame] = []
    model_sides: list[int] = []
    opp_rngs: list[random.Random] = []
    game_openings: list[tuple[str, ...]] = []

    for o_i, moves in enumerate(openings):
        for side in (0, 1):
            g = othello.OthelloGame()
            for name in moves:
                g.step(othello.NAME_TO_SQ[name])
            games.append(g)
            model_sides.append(side)
            opp_rngs.append(random.Random((EVAL_SEED_START + o_i) * 2 + side + 1))
            game_openings.append(moves)

    n = len(games)
    alive = [not g.done for g in games]
    fail_reason: list[str | None] = [None] * n
    model_moves = [0] * n

    while True:
        # Advance opponent turns until all alive games are either done or waiting for the model
        for i in range(n):
            while alive[i] and not games[i].done and games[i].turn != model_sides[i]:
                me, opp = games[i].current_boards()
                games[i].step(othello.choose_opponent_move(opponent, eng, me, opp, opp_rngs[i]))
            if games[i].done:
                alive[i] = False

        active = [i for i in range(n) if alive[i]]
        if not active:
            break

        for i, sq in zip(active, player([games[i].current_boards() for i in active])):
            g = games[i]
            model_moves[i] += 1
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
            outcome = (diff > 0) - (diff < 0)
            wins += outcome == 1
            draws += outcome == 0
            losses += outcome == -1
        results.append(
            {
                "opening": " ".join(game_openings[i]),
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
    lo, hi = _wilson_ci(score_pts, n)
    return {
        "opponent": opponent,
        "n_games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": score_pts / n,
        "ci95": [lo, hi],
        "bad_format_games": bad_fmt,
        "illegal_games": illegal,
        "legal_move_rate": (total_moves - bad_fmt - illegal) / max(1, total_moves),
        "total_model_moves": total_moves,
        "mean_disc_diff_finished": disc_diff_sum / max(1, valid_finished),
        "games": results,
    }


def _new_stat() -> dict:
    return {"n": 0, "legal": 0, "exact_teacher": 0, "optimal_tie": 0, "bad_format": 0, "illegal": 0,
            "regret_sum": 0.0, "regret_n": 0}


def evaluate_isolated_phases(
    player,
    eng: othello.OthelloEngine,
    seen: set[tuple[int, int]],
    n_games: int = 80,
    depth: int = 6,
    exact_empties: int = 12,
) -> dict:
    """1-shot accuracy on held-out teacher positions by phase, and by phase on positions absent from training."""
    items = []
    for i in range(n_games):
        trace = othello.play_teacher_game(
            eng, random.Random(ISOLATED_SEED_START + i), depth=depth, exact_empties=exact_empties
        )
        for me, opp, gold_sq, phase in trace:
            _, best_sc, is_exact, scores_map = eng.best_move(
                me, opp, depth=depth, exact_empties=exact_empties, all_scores=True
            )
            items.append((me, opp, gold_sq, phase, best_sc, is_exact, scores_map))

    preds = player([(me, opp) for me, opp, *_ in items])

    stats = {key: _new_stat() for p in PHASES for key in (p, f"{p}_unseen")}
    for (me, opp, gold_sq, phase, best_sc, is_exact, scores_map), sq in zip(items, preds):
        keys = [phase] if board_key(me, opp) in seen else [phase, f"{phase}_unseen"]
        for key in keys:
            rec = stats[key]
            rec["n"] += 1
            if sq is None:
                rec["bad_format"] += 1
                continue
            if sq not in scores_map:
                rec["illegal"] += 1
                continue
            rec["legal"] += 1
            rec["exact_teacher"] += sq == gold_sq
            rec["optimal_tie"] += scores_map[sq] == best_sc
            if is_exact:
                rec["regret_sum"] += float(best_sc - scores_map[sq])
                rec["regret_n"] += 1

    for rec in stats.values():
        n = max(1, rec["n"])
        rec["legal_rate"] = rec["legal"] / n
        rec["exact_teacher_rate"] = rec["exact_teacher"] / n
        rec["optimal_tie_rate"] = rec["optimal_tie"] / n
        rec["mean_exact_regret"] = rec["regret_sum"] / rec["regret_n"] if rec["regret_n"] else None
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
        if [(g.get("opening"), g.get("model_side")) for g in ga] != [(g.get("opening"), g.get("model_side")) for g in gb]:
            print(f"  {opp}: games are not paired (different openings or sides), skipped")
            continue
        wa = np.array([1.0 if g["won"] else 0.0 for g in ga])
        wb = np.array([1.0 if g["won"] else 0.0 for g in gb])
        print("  " + paired_rate_report(f"win vs {opp}", wa, wb))
        sa = np.array([float(g["score"]) for g in ga])
        sb = np.array([float(g["score"]) for g in gb])
        diff, se, p = paired_diff_test(sa, sb)
        print(
            f"  {'score vs ' + opp:14s}: A={100*np.mean(sa):6.2f}% -> B={100*np.mean(sb):6.2f}% | "
            f"B-A {100*diff:+6.2f}pp +/- {196*se:.2f}pp (95% CI, p={p:.4g})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="checkpoint path, or engine:<kind> to evaluate a built-in engine")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two eval json files")
    ap.add_argument("--raw", action="store_true", help="omit legal-move '*' markers from board prompt")
    ap.add_argument("--decode", choices=("free", "masked"), default="free",
                    help="free generation (illegal = loss) or the best legal move by log-prob")
    ap.add_argument("--canon", action="store_true", help="the model reads boards in canonical orientation (canon data)")
    ap.add_argument("--format", default="plain", choices=othello.PROMPT_FORMATS,
                    help="prompt format of the stage 11 format test (with --raw)")
    ap.add_argument("--sym", action="store_true", help="with --decode masked: sum log-probs over 4 board orientations")
    ap.add_argument("--games", type=int, default=472, help="games per ladder opponent (even: openings x 2 colors)")
    ap.add_argument("--open_plies", type=int, default=8, help="random plies before each ladder game")
    ap.add_argument("--train_file", default=str(DEFAULT_TRAIN_FILE),
                    help="training jsonl whose boards are excluded from openings and split off as seen ('' = none)")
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
    if args.sym and (args.decode != "masked" or args.canon):
        ap.error("--sym needs --decode masked and no --canon")
    if args.format != "plain" and not args.raw:
        ap.error("--format needs --raw")

    t0 = time.time()
    show_legal = not args.raw
    eng = othello.OthelloEngine()
    if args.ckpt.startswith("engine:"):
        player = engine_player(args.ckpt.split(":", 1)[1], eng)
        mode = args.ckpt
    else:
        model, tok = load_model(args.ckpt, args.device)
        player = model_player(model, tok, show_legal, args.decode, args.batch_size, args.canon, args.sym, args.format)
        board = "canonical" if args.canon else ("marked *" if show_legal else "raw")
        mode = f"{board}{'' if args.format == 'plain' else ' + ' + args.format}, {args.decode} decoding{' + 4-way symmetry' if args.sym else ''}"
    seen = load_train_boards(args.train_file)
    openings = make_openings(args.games // 2, args.open_plies, seen)
    opponents = [x.strip() for x in args.opponents.split(",") if x.strip()]

    ladder = {}
    print(f"Evaluating {args.ckpt} ({mode}, {2 * len(openings)} games/opponent, "
          f"{len(openings)} distinct unseen {args.open_plies}-ply openings x 2 colors):")
    for opp in opponents:
        t1 = time.time()
        res = evaluate_vs_opponent(player, eng, opp, openings)
        ladder[opp] = res
        lo, hi = res["ci95"]
        print(
            f"  vs {opp:10s}: {res['wins']:3d}W/{res['draws']:2d}D/{res['losses']:3d}L  "
            f"score={100*res['score_rate']:5.1f}% [{100*lo:4.1f},{100*hi:4.1f}]  "
            f"legal={100*res['legal_move_rate']:6.2f}%  "
            f"diff={res['mean_disc_diff_finished']:+5.1f}  ({time.time()-t1:.1f}s)"
        )

    phases = None
    if not args.ckpt.startswith("engine:"):
        phases = evaluate_isolated_phases(player, eng, seen, n_games=args.isolated_games)
        print("Isolated teacher-board accuracy (optimal_tie is the main metric; *_unseen = not in training):")
        for p in PHASES:
            for key in (p, f"{p}_unseen"):
                r = phases[key]
                reg = f"  exact_regret={r['mean_exact_regret']:.2f} discs" if r["mean_exact_regret"] is not None else ""
                print(
                    f"  {key:15s} (n={r['n']:4d}): legal={100*r['legal_rate']:6.2f}%  "
                    f"opt_tie={100*r['optimal_tie_rate']:5.1f}%  exact={100*r['exact_teacher_rate']:5.1f}%{reg}"
                )

    report = {
        "ckpt": args.ckpt,
        "show_legal": show_legal,
        "decode": args.decode,
        "canon": args.canon,
        "format": args.format,
        "sym": args.sym,
        "open_plies": args.open_plies,
        "train_file": args.train_file,
        "games_per_opponent": 2 * len(openings),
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
