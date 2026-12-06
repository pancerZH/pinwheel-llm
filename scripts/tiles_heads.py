"""Which attention heads look where on a tile board (stage 7p): for every head, the attention a cell's token pays
to earlier cells with the same tile (association, after the LEGO paper's "association heads"), to the cell on its
left (offset 1) and to the cell above (offset 5: four cells and a newline back). Compares checkpoints, e.g. M2
before fine-tuning against the pretrained and the from-scratch students.

"Same tile" counts an empty cell looking at earlier empty cells too (the same token); "same number" counts only a
tile looking at earlier copies of its number, so empty cells alone cannot make a head score there.

    uv run python scripts/tiles_heads.py ckpt/4b-anneal-m2-10b.pt ckpt/7b-base.pt ckpt/7b-scratch.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pinwheel import tiles
from pinwheel.interp.hooks import Paths, attention
from pinwheel.qa import load_set, prompt_ids
from pinwheel.sample import load_checkpoint

FIRST_CELL = 2  # after <|bos|><|user|>; cell (r, c) is token FIRST_CELL + 5r + c
MEASURES = ("same tile", "same number", "left cell", "cell above")


def queries(boards):
    """For each of MEASURES: (board, query token, key tokens) to read off."""
    same_q, num_q, left_q, up_q = [], [], [], []
    for i, b in enumerate(boards):
        flat = [v for row in tiles.to_rows(b) for v in row]  # 0: an empty cell
        for n in range(16):
            r, c, t = n // 4, n % 4, FIRST_CELL + 5 * (n // 4) + n % 4
            same = [FIRST_CELL + 5 * (m // 4) + m % 4 for m in range(n) if flat[m] == flat[n]]
            if same:
                same_q.append((i, t, same))
                if flat[n]:
                    num_q.append((i, t, same))
            if c > 0:
                left_q.append((i, t, [t - 1]))
            if r > 0:
                up_q.append((i, t, [t - 5]))
    return same_q, num_q, left_q, up_q


def uniform(boards):
    """The measures for a head that spreads its attention evenly over the tokens it can see."""
    return [np.mean([len(keys) / (t + 1) for _, t, keys in q]) for q in queries(boards)]


def head_scores(model, tok, boards, device, batch_size=128):
    """(layers, heads, len(MEASURES)): mean attention to each measure's key tokens."""
    x = torch.tensor([prompt_ids(tok, tiles.board_text(b), tiles.QUESTION) for b in boards])
    P, qs = Paths(model), queries(boards)
    L, H = len(model.blocks), model.cfg.n_head
    sums, counts = np.zeros((L, H, len(MEASURES))), [len(q) for q in qs]
    for s in range(0, len(boards), batch_size):
        _, cache = P.run(x[s:s + batch_size].to(device), save=True)
        for layer in range(L):
            a = attention(cache, layer, P.group)  # (B, H, T, T), causal or prefix-LM as the model is
            for j, q in enumerate(qs):
                rows = [a[i - s, :, t, keys].sum(-1).numpy() for i, t, keys in q if s <= i < s + batch_size]
                if rows:
                    sums[layer, :, j] += np.sum(rows, axis=0)
    return sums / np.array(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--boards", type=int, default=512)
    ap.add_argument("--set", default="tiles-dev", help="boards from this set's items")
    ap.add_argument("--out", default="runs/tiles/heads.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    boards = [int(it["board"]) for it in load_set(args.set)[: args.boards]]
    report = {"measures": MEASURES, "uniform": [float(u) for u in uniform(boards)], "ckpts": {}}
    print("a head attending evenly: " + ", ".join(f"{m} {u:.2f}" for m, u in zip(MEASURES, report["uniform"])))
    for path in args.ckpts:
        model, tok = load_checkpoint(path, args.device)
        s = head_scores(model, tok, boards, args.device)
        name = Path(path).stem
        report["ckpts"][name] = s.round(4).tolist()
        print(f"{name}: strongest heads (layer.head score); heads above 0.5")
        for j, what in enumerate(MEASURES):
            top = np.argsort(s[:, :, j], axis=None)[::-1][:4]
            print(f"  {what:11}  " + "  ".join(f"{l}.{h} {s[l, h, j]:.2f}" for l, h in zip(*np.unravel_index(top, s.shape[:2])))
                  + f"   above 0.5: {int((s[:, :, j] > 0.5).sum())}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report))


if __name__ == "__main__":
    main()
