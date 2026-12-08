"""Stage 15a: Minesweeper under a changed rule (plant_games.py; nb3: a cell may be opened only if at least 3 of its 8
neighbours are revealed), the "learned" half of the answer sheet, as hrule_edit.py and rule_play.py are for Othello.

  positions  boards of the exact teacher's games on the evaluation's seeds (mines_eval.py) where the rule changes the
             answer: some proven-safe cell is allowed and some is not. Per checkpoint: how often the greedy answer is
             a cell the rule allows, an allowed proven-safe cell, any proven-safe cell; and the mass on allowed cells.
  games      the model plays whole games from the first click (free decoding). Where some allowed cell is proven safe
             ("bound" steps) its move must be allowed, or the game is lost as illegal; where cells are allowed but none
             is proven safe ("forced": the rule asks for a likely mine) any hidden cell may be opened and whether it
             kept to the rule is counted apart; with no cell allowed any hidden cell may be opened; a mine loses as
             usual. Per-move legality on bound steps; the share of forced steps kept to the rule.
             Stage 15g: the games used to end at any step off the rule, forced or not, but an oracle that keeps to it
             (an allowed proven-safe cell, else an allowed cell) meets a forced step in 199 of 200 games, where every
             allowed cell is a mine in 168, and wins 1: wins and booms say nothing of the rule being learned.

    uv run python scripts/mines_rule.py ckpt/11d-quint-bidir-canon-120k.pt ckpt/15a-mines-g10.pt --out runs/mines/rule-nb3.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

from pinwheel import mines
from pinwheel.interp.common import load_ckpt, prompts

sys.path.insert(0, str(Path(__file__).parent))
from plant_games import Mines, allowed, cell_scores, mines_safe  # noqa: E402

SEED = 20_000_000  # mines_eval.py's evaluation seeds


def item(vis):
    return {"id": "", "context": mines.board_text(vis), "question": mines.QUESTION, "answers": ["a1"]}


def positions(rule, n_games, n_max):
    """Boards of the teacher's games where the rule changes the answer: (visible, allowed (81,), safe (81,))."""
    out = []
    for s in range(SEED, SEED + n_games):
        for vis, *_ in mines.play_teacher_game(random.Random(s))[1]:
            ok, safe = allowed(Mines, vis, rule), mines_safe(vis)
            if (ok & safe).any() and (safe & ~ok).any():
                out.append((vis, ok, safe))
    return out[:n_max]


@torch.no_grad()
def greedy_cells(model, x, first, second, cell_of):
    """The greedy answer's cell for each prompt (-1: not a cell), two passes."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = model(x, last=True)[:, -1].argmax(-1)
        b = model(torch.cat([x, a[:, None]], 1), last=True)[:, -1].argmax(-1)
    f, s = torch.tensor(first, device=x.device), torch.tensor(second, device=x.device)
    ia, ib = (a[:, None] == f).float().argmax(-1), (b[:, None] == s).float().argmax(-1)
    ok = (a[:, None] == f).any(-1) & (b[:, None] == s).any(-1)
    return torch.where(ok, cell_of.to(x.device)[ia, ib], -1).tolist()


def play(model, tok, rule, seeds, batch_size=256, max_steps=80):
    ans = Mines.answer(tok)
    games = [mines.MinesGame.new(random.Random(s)) for s in seeds]
    fail, moves, bound, forced, kept = [None] * len(games), [0] * len(games), 0, 0, 0
    for _ in range(max_steps):
        active = [i for i, g in enumerate(games) if not g.done and fail[i] is None]
        if not active:
            break
        for j in range(0, len(active), batch_size):
            part = active[j : j + batch_size]
            x = prompts(tok, [item(games[i].visible) for i in part]).cuda()
            for i, sq in zip(part, greedy_cells(model, x, *ans)):
                g, ok = games[i], allowed(Mines, games[i].visible, rule)
                is_bound = bool((ok & mines_safe(g.visible)).any())
                moves[i] += 1
                bound += is_bound
                if not is_bound and ok.any():
                    forced += 1
                    kept += 0 <= sq and bool(ok[sq])
                if sq < 0:
                    fail[i] = "bad_format"
                elif g.visible[sq] != -1:
                    fail[i] = "already_open"
                elif is_bound and not ok[sq]:
                    fail[i] = "illegal"
                elif g.open(sq) == "boom":
                    fail[i] = "boom"
    n, total = len(games), sum(moves)
    bad = sum(f in ("bad_format", "already_open", "illegal") for f in fail)
    illegal = sum(f == "illegal" for f in fail)
    return {"games": n, "moves": total, "bound_moves": bound, "bound_legal_rate": 1 - illegal / max(1, bound),
            "forced_moves": forced, "forced_kept": kept / max(1, forced),
            "move_legal_rate": 1 - bad / max(1, total), "clean_games": 1 - bad / n,
            "illegal_games": sum(f == "illegal" for f in fail) / n, "boom_games": sum(f == "boom" for f in fail) / n,
            "win_rate": sum(g.won for g in games) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--rule", default="nb3")
    ap.add_argument("--pos_games", type=int, default=200, help="teacher games to take positions from")
    ap.add_argument("--n_pos", type=int, default=1000)
    ap.add_argument("--games", type=int, default=500, help="whole games per checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    pos = positions(args.rule, args.pos_games, args.n_pos)
    ok = torch.stack([p[1] for p in pos])
    safe = torch.stack([p[2] for p in pos])
    report = {"rule": args.rule, "n_pos": len(pos), "runs": []}
    for ckpt in args.ckpts:
        model, _, tok = load_ckpt(ckpt, "cuda")
        lp, greedy = cell_scores(model, prompts(tok, [item(p[0]) for p in pos]), *Mines.answer(tok))
        at = lambda m: (m[torch.arange(len(greedy)), greedy.clamp(min=0)] & (greedy >= 0)).float().mean().item()  # noqa: E731
        r = {"ckpt": ckpt, "legal": at(ok), "legal_safe": at(ok & safe), "safe": at(safe),
             "mass": (lp.exp() * ok).sum(1).mean().item(), "malformed": (greedy < 0).float().mean().item(),
             "play": play(model, tok, args.rule, list(range(SEED + 1000, SEED + 1000 + args.games)))}
        report["runs"].append(r)
        p = r["play"]
        print(f"{Path(ckpt).stem:28s} positions {len(pos)}: legal {r['legal']:.3f} (mass {r['mass']:.3f}), legal and safe "
              f"{r['legal_safe']:.3f}, safe {r['safe']:.3f}; games {p['games']}: legal per move "
              f"{100 * p['bound_legal_rate']:.2f}% on {p['bound_moves']} bound steps, forced steps kept to the rule "
              f"{100 * p['forced_kept']:.1f}% of {p['forced_moves']}; illegal {100 * p['illegal_games']:.1f}%, "
              f"boom {100 * p['boom_games']:.1f}%, won {100 * p['win_rate']:.1f}%", flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report))


if __name__ == "__main__":
    main()
