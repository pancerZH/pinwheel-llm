"""Stage 14s: whole games of Othello under a changed rule (scripts/hrule_data.py), against simple opponents that play
by the same rule. The held-out sets score one move at a time on positions from normal games; here the model plays every
move of its side, from positions the new rule itself leads to, and one illegal move loses the game.

The rules: h (a move must outflank along its row; only those lines flip), v (along its column), two and three (at
least two or three of the eight lines; all of them flip), and normal. The model reads every board in its canonical
orientation, as it was trained, and h and v are read on that board, the one the model sees (as in the held-out sets);
two and three look the same in every orientation. A side with no legal move passes (the program passes for it, as in
othello_eval.py); the game ends when neither side can move.

Opponents, by the same rule: random, greedy (the move that flips the most discs), ab2 (two plies of search on a
positional table). Decoding as in othello_eval.py: free (the model's own answer; an illegal or malformed one loses)
or masked (the legal move the model scores highest, so how good its choices are once legality is given). Every
checkpoint plays the same openings (distinct positions after --open_plies random plies by the rule), each once as
Black and once as White. The openings are played by the normal rule (--open_plies random plies; from the start
position no move outflanks along two lines, nor along a row of the canonical board), as the held-out sets take their
positions from normal games; the changed rule holds from there on.

Stage 14v: --dump writes every position a model was to move at as QA items (compile_plant.py --add_items fits on them
too: the edited model's own games under the new rule, to refine it with), and --seed draws other openings than the
evaluation's.

    uv run python scripts/rule_play.py ckpt/11d-quint-bidir-canon-120k.pt ckpt/14s-two.pt --rule two --out runs/othello/rule-two.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

from pinwheel import othello

sys.path.insert(0, str(Path(__file__).parent))
import othello_eval as oe  # noqa: E402

DIRS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
AXIS = {"h": {(0, -1), (0, 1)}, "v": {(-1, 0), (1, 0)}}
THETA = {"normal": 1, "h": 1, "v": 1, "two": 2, "three": 3}
TABLE = [100, -20, 10, 5, 5, 10, -20, 100,
         -20, -50, -2, -2, -2, -2, -50, -20,
         10, -2, -1, -1, -1, -1, -2, 10,
         5, -2, -1, -1, -1, -1, -2, 5,
         5, -2, -1, -1, -1, -1, -2, 5,
         10, -2, -1, -1, -1, -1, -2, 10,
         -20, -50, -2, -2, -2, -2, -50, -20,
         100, -20, 10, 5, 5, 10, -20, 100]


def raw_moves(me, opp, rule):
    """{square: the discs it flips} for every move legal by rule, on the board as given."""
    out, full = {}, me | opp
    for sq in range(64):
        if full >> sq & 1:
            continue
        r, c = divmod(sq, 8)
        lines = []
        for dr, dc in DIRS:
            if rule in AXIS and (dr, dc) not in AXIS[rule]:
                continue
            rr, cc, m = r + dr, c + dc, 0
            while 0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1:
                m |= 1 << (rr * 8 + cc)
                rr, cc = rr + dr, cc + dc
            if m and 0 <= rr < 8 and 0 <= cc < 8 and me >> (rr * 8 + cc) & 1:
                lines.append(m)
        if len(lines) >= THETA[rule]:
            f = 0
            for m in lines:
                f |= m
            out[sq] = f
    return out


def moves(me, opp, rule):
    """raw_moves, with h and v read on the board in the orientation the model sees."""
    if rule not in AXIS:
        return raw_moves(me, opp, rule)
    cme, copp, t = othello.canonical(me, opp)
    inv = othello.SYM_INV_SQ[t]
    back = lambda bb: sum(1 << inv[s] for s in othello.mask_to_sqs(bb))
    return {inv[sq]: back(f) for sq, f in raw_moves(cme, copp, rule).items()}


class Game:
    def __init__(self, rule, black=othello.INIT_BLACK, white=othello.INIT_WHITE, turn=0):
        self.rule, self.black, self.white, self.turn, self.done = rule, black, white, turn, False
        self.sync()

    def boards(self):
        return (self.black, self.white) if self.turn == 0 else (self.white, self.black)

    def legal(self):
        return moves(*self.boards(), self.rule)

    def sync(self):
        if not self.legal():
            self.turn ^= 1
            self.done = not self.legal()

    def step(self, sq):
        me, opp = self.boards()
        f = self.legal()[sq]
        me, opp = me | 1 << sq | f, opp ^ f
        self.black, self.white = (me, opp) if self.turn == 0 else (opp, me)
        self.turn ^= 1
        self.sync()


def value(me, opp):
    return sum(TABLE[s] for s in othello.mask_to_sqs(me)) - sum(TABLE[s] for s in othello.mask_to_sqs(opp))


def opponent_move(kind, me, opp, rule, rng):
    mv = moves(me, opp, rule)
    sqs = sorted(mv, key=othello.sq_name)
    if kind == "random":
        return rng.choice(sqs)
    if kind == "greedy":
        return max(sqs, key=lambda s: mv[s].bit_count())

    def after(s):  # ab2: the worst the reply can make it, by the table
        me2, opp2 = me | 1 << s | mv[s], opp ^ mv[s]
        replies = moves(opp2, me2, rule)
        if not replies:
            return value(me2, opp2)
        return min(value(me2 ^ f, opp2 | 1 << r | f) for r, f in replies.items())
    return max(sqs, key=after)


def openings(n, plies, rule, seed=oe.EVAL_SEED_START):
    """n distinct positions after plies random moves by the normal rule, where the changed rule still has a move."""
    out = []
    for attempt in range(200 * n):
        if len(out) == n:
            return out
        rng, g = random.Random(seed + attempt), Game("normal")
        for _ in range(plies):
            if g.done:
                break
            g.step(rng.choice(sorted(g.legal())))
        start = (g.black, g.white, g.turn)
        if not g.done and not Game(rule, *start).done and start not in out:
            out.append(start)
    raise ValueError(f"only {len(out)} distinct openings")


def as_item(me, opp, name):
    """A position the model was to move at, as a QA item of the training sets: the board as the model sees it
    (canonical), the first square legal by the rule for an answer (the compiler reads only the board)."""
    me, opp, _ = othello.canonical(me, opp)
    lm = othello.legal_moves(me, opp)
    return {"id": name, "context": othello.board_text(me, opp, show_legal=False), "question": othello.QUESTION,
            "answers": [othello.SQ_NAMES[(lm & -lm).bit_length() - 1]]}


def match(player, kind, rule, lines, dump=None):
    games, sides, rngs = [], [], []
    for i, start in enumerate(lines):
        for side in (0, 1):
            g = Game(rule, *start)
            games.append(g)
            sides.append(side)
            rngs.append(random.Random((oe.EVAL_SEED_START + i) * 2 + side + 1))
    n = len(games)
    fail, model_moves = [None] * n, [0] * n
    while True:
        for i, g in enumerate(games):
            while fail[i] is None and not g.done and g.turn != sides[i]:
                g.step(opponent_move(kind, *g.boards(), rule, rngs[i]))
        active = [i for i, g in enumerate(games) if fail[i] is None and not g.done]
        if not active:
            break
        for i, sq in zip(active, player([games[i].boards() for i in active])):
            if dump is not None:
                dump.append(as_item(*games[i].boards(), f"p{kind}{i}-{model_moves[i]}"))
            model_moves[i] += 1
            if sq is None:
                fail[i] = "bad_format"
            elif sq not in games[i].legal():
                fail[i] = "illegal"
            else:
                games[i].step(sq)
    rows, points = [], 0.0
    for g, side, f, m in zip(games, sides, fail, model_moves):
        mine, theirs = (g.black, g.white) if side == 0 else (g.white, g.black)
        diff = mine.bit_count() - theirs.bit_count()
        outcome = -1 if f else (diff > 0) - (diff < 0)
        points += (outcome + 1) / 2
        rows.append({"side": side, "outcome": outcome, "diff": diff, "moves": m, "fail": f})
    total = sum(model_moves)
    lo, hi = oe._wilson_ci(points, n)
    finished = [r for r in rows if not r["fail"]]
    return {"opponent": kind, "n": n, "score": points / n, "ci95": [lo, hi],
            "clean_games": len(finished) / n, "illegal_games": sum(r["fail"] == "illegal" for r in rows),
            "bad_format_games": sum(r["fail"] == "bad_format" for r in rows),
            "move_legal_rate": 1 - sum(bool(r["fail"]) for r in rows) / max(1, total), "model_moves": total,
            "diff_finished": sum(r["diff"] for r in finished) / max(1, len(finished)), "games": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--rule", choices=sorted(THETA), required=True)
    ap.add_argument("--decode", default="free,masked")
    ap.add_argument("--opponents", default="random,greedy,ab2")
    ap.add_argument("--games", type=int, default=472, help="per opponent (openings x 2 colours)")
    ap.add_argument("--open_plies", type=int, default=20, help="random moves by the normal rule before the changed one")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0, help="added to the openings' seeds (0: the evaluation's own)")
    ap.add_argument("--dump", default="", help="jsonl: every position a model was to move at, as QA items")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lines = openings(args.games // 2, args.open_plies, args.rule, oe.EVAL_SEED_START + args.seed)
    dump = [] if args.dump else None
    legal_by_rule = lambda me, opp: sum(1 << s for s in moves(me, opp, args.rule))
    othello.legal_moves = legal_by_rule  # what masked decoding chooses among (othello_eval reads it from the module)
    report = {"rule": args.rule, "games": args.games, "open_plies": args.open_plies, "runs": []}
    for ckpt in args.ckpts:
        model, tok = oe.load_model(ckpt, "cuda")
        for decode in args.decode.split(","):
            player = oe.model_player(model, tok, False, decode, args.batch_size, canon=True)
            for kind in args.opponents.split(","):
                t0 = time.time()
                r = match(player, kind, args.rule, lines, dump)
                report["runs"].append({"ckpt": ckpt, "decode": decode, **r})
                print(f"{Path(ckpt).stem:28s} {decode:6s} vs {kind:6s}  score {100 * r['score']:5.1f}% "
                      f"[{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}]  clean games {100 * r['clean_games']:5.1f}%  "
                      f"legal per move {100 * r['move_legal_rate']:6.2f}%  disc diff {r['diff_finished']:+5.1f}  "
                      f"({r['model_moves']} moves, {time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report))
    if args.dump:
        Path(args.dump).write_text("".join(json.dumps(it) + "\n" for it in dump))
        print(f"{len(dump)} positions written to {args.dump}")


if __name__ == "__main__":
    main()
