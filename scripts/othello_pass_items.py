"""Stage 18b: Othello positions where the player to move has no legal move (it must pass under the normal rule) but
the opponent has one: positions the five-skill model never saw (its training games pass automatically), where a rule
that adds moves (plant_games.NEW_LEGAL["adj"]: every empty square next to an opponent disc) is the only way to move.

Random games (both sides play a uniformly random legal move); each such position with at least --min_empty empty
squares, at least one the new rule allows and one it still forbids (else any empty square passes), is kept, canonical
(the smallest of the 8 symmetries, as the training set), as an item of the QA format, its id p<game>-<ply> (the
whole-game folds of the growth scripts group by game). Fit and evaluation sets come from disjoint game seeds.

    uv run python scripts/othello_pass_items.py --n 300 --seed 0 --out runs/othello18/pass-fit.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

from pinwheel.othello import QUESTION, apply_move, board_text, canonical, legal_moves, mask_to_sqs, sq_name

sys.path.insert(0, str(Path(__file__).parent))
from plant_games import adjacent  # noqa: E402


def pass_positions(game, rng, min_empty):
    """The pass positions of one random game: (me, opp, ply)."""
    me, opp, ply, out = 0x0000000810000000, 0x0000001008000000, 0, []  # black e4 d5, white d4 e5; black to move
    while True:
        lm = legal_moves(me, opp)
        if not lm:
            if not legal_moves(opp, me):
                return out
            if 64 - (me | opp).bit_count() >= min_empty:
                out.append((me, opp, ply))
            me, opp = opp, me  # pass
            continue
        me, opp = apply_move(me, opp, rng.choice(mask_to_sqs(lm)))
        me, opp, ply = opp, me, ply + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)  # game seeds seed * 10^6 ..
    p.add_argument("--min_empty", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    items, game = [], a.seed * 1_000_000
    while len(items) < a.n:
        for me, opp, ply in pass_positions(game, random.Random(game), a.min_empty):
            me, opp, _ = canonical(me, opp)
            adj = adjacent(me, opp)
            empty = [s for s in range(64) if not (me | opp) >> s & 1]
            if all(adj[s] for s in empty) or not any(adj[s] for s in empty):
                continue
            items.append({"id": f"p{game}-{ply}", "subset": "pass", "context": board_text(me, opp, show_legal=False),
                          "question": QUESTION, "answers": [sq_name(s) for s in empty if adj[s]]})
        game += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(items[: a.n]))
    print(f"{a.n} pass positions from {game - a.seed * 1_000_000} games -> {a.out}")


if __name__ == "__main__":
    main()
