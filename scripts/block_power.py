"""Stage 16c, mechanisms two and three: how many held-out games it takes to tell two grown models apart by the
referee alone, and how many referee queries an active learner would need for the same.

Every model plays its greedy move on every position of whole games none of them was fitted on, and the referee of
the rule marks each move. Per game: the positions each model passes, and the positions where two models' moves
differ (the only ones whose answers can tell them apart, so an active learner would ask about just those).
Resampling n games with replacement, the report gives how often the model that passes more over all the games also
passes more on the n (a tie counts half).

    uv run python scripts/block_power.py --rule v --games 100:400 b3=a.pt b4=b.pt b5=c.pt --out runs/mech1/v.json
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt, prompts

sys.path.insert(0, str(Path(__file__).parent))
from grow_16c import game_id_of, greedy_move, referee
from grow_plant import game_slice
from plant_games import GAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="label=checkpoint")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", required=True)
    ap.add_argument("--games", default="100:400", help="whole games start:end, fitted on by none of the models")
    ap.add_argument("--ns", default="1,2,6,12,30,60,120", help="held-out game counts to resample")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    G = GAMES[args.game]
    start, end = map(int, args.games.split(":"))
    items, _ = game_slice(G, start, end, 0)
    sts = [G.state(it) for it in items]
    gids = [game_id_of(G, it) for it in items]
    order = list(dict.fromkeys(gids))
    game = torch.tensor([order.index(g) for g in gids])
    n_games = len(order)
    print(f"[power] {args.game} rule={args.rule}: {len(items)} positions in {n_games} games", flush=True)

    moves, ok = {}, {}
    for spec in args.models:
        label, path = spec.split("=", 1)
        model, _, tok = load_ckpt(path, "cuda")
        model.eval()
        x = prompts(tok, items)
        moves[label] = greedy_move(model, x, *G.answer(tok))
        ok[label] = referee(G, sts, moves[label], args.rule)
        print(f"  {label}: pass {ok[label].float().mean():.4f} ({path})", flush=True)
        del model
        torch.cuda.empty_cache()

    def per_game(v):
        return torch.zeros(n_games).index_add_(0, game, v.float())

    ns = [int(n) for n in args.ns.split(",")]
    gen = torch.Generator().manual_seed(0)
    res = {"game": args.game, "rule": args.rule, "games": args.games, "n_games": n_games, "n_pos": len(items),
           "pass": {k: v.float().mean().item() for k, v in ok.items()}, "pairs": {}}
    for a, b in itertools.combinations(ok, 2):
        pa, pb = per_game(ok[a]), per_game(ok[b])
        differ = moves[a] != moves[b]
        disc = ok[a] != ok[b]
        full = (pa - pb).sum().item()
        right = {}
        for n in ns:
            idx = torch.randint(n_games, (args.boot, n), generator=gen)
            d = (pa[idx] - pb[idx]).sum(1)
            right[n] = ((torch.sign(d) == (1 if full > 0 else -1)).float() + 0.5 * (d == 0).float()).mean().item()
        res["pairs"][f"{a}-{b}"] = {
            "pass_diff": full / len(items), "moves_differ": differ.float().mean().item(),
            "discordant": disc.float().mean().item(), "discordant_per_game": disc.sum().item() / n_games,
            "a_wins": (ok[a] & ~ok[b]).sum().item(), "b_wins": (ok[b] & ~ok[a]).sum().item(), "p_right": right,
        }
        r = res["pairs"][f"{a}-{b}"]
        print(f"\n{a} vs {b}: pass diff {r['pass_diff']:+.4f}; moves differ {r['moves_differ']:.3f} of positions, "
              f"discordant {r['discordant']:.3f} ({r['discordant_per_game']:.2f} a game; {a} only {r['a_wins']}, "
              f"{b} only {r['b_wins']})")
        print("  P(the better one wins on n held-out games): " + "  ".join(f"n={n} {p:.3f}" for n, p in right.items()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
