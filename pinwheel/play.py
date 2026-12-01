"""The model as a player of the tile game (stage 7): it reads the board (pinwheel.tiles.board_text) and its next
token is the move. Each turn one batch holds the board of every game still going, and each game moves in the legal
direction whose token the model rates highest.

It also scores the model's choices on the teacher's held-out decisions (scripts/tiles_data.py): how often it picks
the teacher's move, and its regret, what its move gives up against the best one by the teacher's values, in empty
cells. Students play from seed 1,000,000 on; the teacher's games used lower seeds.

    uv run python -m pinwheel.play ckpt/7b-base.pt --dev tiles-dev
"""

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch

from pinwheel import tiles
from pinwheel.qa import load_set, prompt_ids
from pinwheel.sample import load_checkpoint

EMPTY_CELL = 540


@torch.inference_mode()
def move_scores(model, tok, boards, text=tiles.board_text):
    """(len(boards), 4) logits of the move tokens, in the order of tiles.MOVES, after each board's prompt; text writes
    a board as the model was trained to read it."""
    prompts = [prompt_ids(tok, text(b), tiles.QUESTION) for b in boards]
    lens = torch.tensor([len(p) for p in prompts])
    x = torch.full((len(prompts), int(lens.max())), tok.token_to_id("<|pad|>"))
    for i, p in enumerate(prompts):
        x[i, : len(p)] = torch.tensor(p)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.hidden(x.cuda())[torch.arange(len(prompts)), lens.cuda() - 1]
    ids = [tok.encode(" " + m).ids[0] for m in tiles.MOVES]
    out = model.tok_emb.weight if model.head is None else model.head.weight  # the output head, tied or not
    return (h.float() @ out[ids].float().T).cpu()


def pick(scores, legal):
    mask = torch.tensor([m in legal for m in tiles.MOVES])
    return tiles.MOVES[int(scores.masked_fill(~mask, float("-inf")).argmax())]


def play_games(model, tok, seeds, text=tiles.board_text, record=False, batch=512):
    """One game per seed, all at once; with record, every (board, legal moves, move) on the way."""
    games = []
    for seed in seeds:
        rng = random.Random(seed)
        games.append({"seed": seed, "rng": rng, "board": tiles.spawn(tiles.spawn(0, rng), rng), "score": 0,
                      "moves": 0, "states": [], "done": False})
    start = time.time()
    while active := [g for g in games if not g["done"]]:
        live = []
        for g in active:
            legal = tiles.legal_moves(g["board"])
            g["done"] = not legal
            if legal:
                live.append((g, legal))
        for k in range(0, len(live), batch):
            chunk = live[k : k + batch]
            for (g, legal), s in zip(chunk, move_scores(model, tok, [g["board"] for g, _ in chunk], text)):
                m = pick(s, legal)
                if record:
                    g["states"].append((g["board"], legal, m))
                b, score = tiles.move(g["board"], m)
                g["board"], g["score"], g["moves"] = tiles.spawn(b, g["rng"]), g["score"] + score, g["moves"] + 1
    seconds, total = time.time() - start, sum(g["moves"] for g in games)
    return [{"seed": g["seed"], "score": g["score"], "max_tile": tiles.max_tile(g["board"]), "moves": g["moves"],
             "states": g["states"], "seconds": seconds * g["moves"] / total} for g in games]


def judge(model, tok, items, text=tiles.board_text, batch=1024):
    """Agreement with the teacher and regret on its decisions, overall and by subset (empty cells)."""
    rows = []
    for k in range(0, len(items), batch):
        chunk = items[k : k + batch]
        for it, s in zip(chunk, move_scores(model, tok, [int(it["board"]) for it in chunk], text)):
            values = dict(zip(tiles.MOVES, it["values"]))
            legal = [m for m, v in values.items() if v is not None]
            m = pick(s, legal)
            rows.append((it["subset"], m == it["answers"][0], (max(values[x] for x in legal) - values[m]) / EMPTY_CELL))
    out = {"agree": statistics.mean(r[1] for r in rows), "regret": statistics.mean(r[2] for r in rows),
           "costly": statistics.mean(r[2] > 5 for r in rows), "by_subset": {}}
    groups = defaultdict(list)
    for r in rows:
        groups[r[0]].append(r)
    for sub in sorted(groups):
        g = groups[sub]
        out["by_subset"][sub] = {"n": len(g), "agree": statistics.mean(r[1] for r in g),
                                 "regret": statistics.mean(r[2] for r in g)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--first_seed", type=int, default=1_000_000)
    ap.add_argument("--numbers", action="store_true", help="the board as tile values (a model trained that way)")
    ap.add_argument("--shuffled", action="store_true", help="the board in tiles.SHUFFLED letters (a model trained that way)")
    ap.add_argument("--lookahead", action="store_true", help="the board and what each move makes of it (tiles.lookahead_text)")
    ap.add_argument("--dev", default="", help="a set of teacher decisions to score the choices on")
    ap.add_argument("--record", default="", help="save every decision of the games here (.npz), for DAgger")
    ap.add_argument("--out", default="", help="report path; default runs/tiles/<checkpoint name>.json")
    args = ap.parse_args()
    name = Path(args.ckpt).stem
    model, tok = load_checkpoint(args.ckpt)
    if args.lookahead:
        text = tiles.lookahead_text
    else:
        text = partial(tiles.board_text, numbers=args.numbers, alphabet=tiles.SHUFFLED if args.shuffled else tiles.ALPHABET)
    report = {}
    if args.dev:
        r = report["dev"] = judge(model, tok, load_set(args.dev), text)
        print(f"{name}: agrees with the teacher {100 * r['agree']:.1f}%, regret {r['regret']:.2f} empty cells, "
              f"costly (> 5) {100 * r['costly']:.1f}%; by empty cells "
              + "  ".join(f"{s[6:]}: {100 * v['agree']:.0f}% / {v['regret']:.2f}" for s, v in r["by_subset"].items()),
              flush=True)
    games = play_games(model, tok, range(args.first_seed, args.first_seed + args.games), text, bool(args.record))
    report["play"] = tiles.summary(games)
    print(tiles.summary_line(name, report["play"]), flush=True)
    if args.record:
        states = [(g["seed"], n, s) for g in games for n, s in enumerate(g["states"])]
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.record, board=np.array([s[0] for _, _, s in states], dtype=np.uint64),
                            legal=np.array([[m in s[1] for m in tiles.MOVES] for _, _, s in states]),
                            move=np.array([tiles.MOVES.index(s[2]) for _, _, s in states], dtype=np.int8),
                            game=np.array([g for g, _, _ in states], dtype=np.int32),
                            step=np.array([n for _, n, _ in states], dtype=np.int32))
    out = Path(args.out or f"runs/tiles/{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
