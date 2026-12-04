"""Does the 2048 player err more on up/down than on left/right, because a column runs across the text?

In the board-only prompt a row is 4 consecutive cells, a column 4 cells a whole line apart; a model that must work
out each move itself slides and merges a row within neighbouring tokens but a column across lines, as an Othello
line runs across lines (whose vertical lines are the weakest). The one-move lookahead prompt (stage 7d "after")
writes every move's result out, so it should not care. The same positions are turned by the 8 symmetries of the
square, which keep the game and permute the teacher's values with the moves; within each position, orientations
where the teacher's move is vertical are compared with those where it is horizontal (a transpose swaps the two).
The identity is the training orientation and is reported apart; the paired comparison uses the 7 others.

Masked to the legal moves: agreement with the teacher, and log P(teacher's move) renormalized over them.

    uv run python scripts/tiles_axis_errors.py ckpt/7b-base.pt ckpt/7d-after.pt --out runs/interp/tiles-axis.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from pinwheel import tiles
from pinwheel.qa import iter_set, prompt_ids
from tiles_interp import SYMS, turn_board, turn_move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--set", default="tiles-dev")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pos = []
    for it in iter_set(args.set):
        vals = {m: v for m, v in zip(tiles.MOVES, it["values"]) if v is not None}
        top = sorted(vals.values(), reverse=True)
        if len(top) < 2 or top[0] - top[1] <= 1e-6 * abs(top[0]):
            continue  # a tie: turning the board could change the teacher's pick
        b = int(it["board"])
        assert tiles.board_text(b) == it["context"]
        pos.append((b, vals))
    pos = pos[:args.n]
    report = {"set": args.set, "n": len(pos), "models": {}}
    print(f"--- {len(pos)} positions without ties x 8 orientations; masked to legal moves ---")
    for path in args.ckpts:
        model, cfg, tok = load_ckpt(path, args.device)
        after = "after" in torch.load(path, map_location="cpu", weights_only=True)["sft_config"]["train_set"]
        move_ids = []
        for m in tiles.MOVES:
            ids = tok.encode(" " + m).ids
            assert len(ids) == 1, m
            move_ids.append(ids[0])
        rows = []  # (position, symmetry, teacher move axis, agree, log P teacher)
        items = []
        for i, (b, vals) in enumerate(pos):
            for s, sym in enumerate(SYMS):
                tb = turn_board(b, sym)
                tv = {turn_move(m, sym): v for m, v in vals.items()}
                assert set(tv) == set(tiles.legal_moves(tb)), "a symmetry keeps the legal moves"
                text = tiles.lookahead_text(tb) if after else tiles.board_text(tb)
                items.append((i, s, tv, prompt_ids(tok, text, tiles.QUESTION)))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            for k in range(0, len(items), args.batch_size):
                chunk = items[k:k + args.batch_size]
                L = max(len(x) for *_, x in chunk)
                pad = tok.token_to_id("<|pad|>")
                x = torch.full((len(chunk), L), pad)
                for j, (*_, ids) in enumerate(chunk):
                    x[j, :len(ids)] = torch.tensor(ids)
                lens = torch.tensor([len(ids) for *_, ids in chunk])
                h = model(x.to(args.device))
                lg = h[torch.arange(len(chunk)), (lens - 1).to(args.device)][:, move_ids].float().cpu()
                for j, (i, s, tv, _) in enumerate(chunk):
                    legal = torch.tensor([m in tv for m in tiles.MOVES])
                    lp = torch.log_softmax(lg[j].masked_fill(~legal, -math.inf), -1)
                    best = max(tv, key=tv.get)
                    pick = tiles.MOVES[int(lp.argmax())]
                    rows.append((i, s, "vertical" if best in ("up", "down") else "horizontal", pick == best,
                                 lp[tiles.MOVES.index(best)].item()))
        name = Path(path).stem
        r = {"lookahead": after}
        ident = [z for z in rows if z[1] == 0]
        for axis in ("vertical", "horizontal"):
            g = [z for z in ident if z[2] == axis]
            r[f"identity {axis}"] = {"n": len(g), "agree": sum(z[3] for z in g) / len(g), "logp": sum(z[4] for z in g) / len(g)}
        # paired within position over the 7 turned orientations
        diffs_a, diffs_l, by_pos = [], [], {}
        for z in rows:
            if z[1] != 0:
                by_pos.setdefault(z[0], []).append(z)
        for zs in by_pos.values():
            v = [z for z in zs if z[2] == "vertical"]
            hz = [z for z in zs if z[2] == "horizontal"]
            if v and hz:
                diffs_a.append(sum(z[3] for z in v) / len(v) - sum(z[3] for z in hz) / len(hz))
                diffs_l.append(sum(z[4] for z in v) / len(v) - sum(z[4] for z in hz) / len(hz))
        for key, d in (("agree", diffs_a), ("logp", diffs_l)):
            t = torch.tensor(d)
            r[f"turned vertical - horizontal {key}"] = {"mean": t.mean().item(), "ci95": 1.96 * t.std().item() / math.sqrt(len(t)),
                                                         "share_worse": (t < 0).float().mean().item(), "n": len(t)}
        turned = [z for z in rows if z[1] != 0]
        for axis in ("vertical", "horizontal"):
            g = [z for z in turned if z[2] == axis]
            r[f"turned {axis}"] = {"n": len(g), "agree": sum(z[3] for z in g) / len(g), "logp": sum(z[4] for z in g) / len(g)}
        report["models"][name] = r
        print(f"  {name} ({'lookahead' if after else 'board only'}): identity agree vertical {r['identity vertical']['agree']:.3f}"
              f" (n {r['identity vertical']['n']}) | horizontal {r['identity horizontal']['agree']:.3f}"
              f" (n {r['identity horizontal']['n']});  turned agree {r['turned vertical']['agree']:.3f} | "
              f"{r['turned horizontal']['agree']:.3f};  paired vertical - horizontal: agree"
              f" {r['turned vertical - horizontal agree']['mean']:+.3f} +/- {r['turned vertical - horizontal agree']['ci95']:.3f},"
              f" log P {r['turned vertical - horizontal logp']['mean']:+.3f} +/- {r['turned vertical - horizontal logp']['ci95']:.3f}",
              flush=True)
        del model
        torch.cuda.empty_cache()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
