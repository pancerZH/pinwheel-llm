"""Which attention heads look where on a tile board (stage 7p): for every head, the attention a cell's token pays
to earlier cells with the same tile (association, after the LEGO paper's "association heads"), to the cell on its
left (offset 1) and to the cell above (offset 5: four cells and a newline back). Compares checkpoints, e.g. M2
before fine-tuning against the pretrained and the from-scratch students.

    uv run python scripts/tiles_heads.py ckpt/4b-anneal-m2-10b.pt ckpt/7b-base.pt ckpt/7b-scratch.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pinwheel import tiles
from pinwheel.model import apply_rope
from pinwheel.qa import load_set, prompt_ids
from pinwheel.sample import load_checkpoint

FIRST_CELL = 2  # after <|bos|><|user|>; cell (r, c) is token FIRST_CELL + 5r + c


def attention_maps(model, x):
    """Per layer, the attention probabilities (B, heads, T, T) of a batch of prompts of one length."""
    maps = []

    def hook(attn, args):
        h, cos, sin = args[0], args[1], args[2]
        B, T, _ = h.shape
        q = attn.wq(h).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.wk(h).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        if attn.q_norm is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(attn.n_head // attn.n_kv_head, dim=1)
        s = (q @ k.transpose(-1, -2)).float() / attn.head_dim**0.5
        s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
        maps.append(s.softmax(-1).cpu())

    handles = [b.attn.register_forward_pre_hook(hook) for b in model.blocks]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.hidden(x)
    for h in handles:
        h.remove()
    return maps


def queries(boards):
    """For each measure (same tile, left cell, cell above): (board, query token, key tokens) to read off."""
    same_q, left_q, up_q = [], [], []
    for i, b in enumerate(boards):
        flat = [v for row in tiles.to_rows(b) for v in row]
        for n in range(16):
            r, c, t = n // 4, n % 4, FIRST_CELL + 5 * (n // 4) + n % 4
            same = [FIRST_CELL + 5 * (m // 4) + m % 4 for m in range(n) if flat[m] == flat[n]]
            if same:
                same_q.append((i, t, same))
            if c > 0:
                left_q.append((i, t, [t - 1]))
            if r > 0:
                up_q.append((i, t, [t - 5]))
    return same_q, left_q, up_q


def uniform(boards):
    """The three measures for a head that spreads its attention evenly over the tokens it can see."""
    return [np.mean([len(keys) / (t + 1) for _, t, keys in q]) for q in queries(boards)]


def head_scores(model, tok, boards):
    """(layers, heads, 3): mean attention to earlier same-tile cells, the left cell and the cell above."""
    x = torch.tensor([prompt_ids(tok, tiles.board_text(b), tiles.QUESTION) for b in boards]).cuda()
    maps = attention_maps(model, x)
    out = np.zeros((len(maps), maps[0].shape[1], 3))
    for layer, a in enumerate(maps):
        for j, q in enumerate(queries(boards)):
            out[layer, :, j] = np.mean([a[i, :, t, keys].sum(-1).numpy() for i, t, keys in q], axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--boards", type=int, default=512)
    ap.add_argument("--set", default="tiles-dev", help="boards from this set's items")
    ap.add_argument("--out", default="runs/tiles/heads.json")
    args = ap.parse_args()
    boards = [int(it["board"]) for it in load_set(args.set)[: args.boards]]
    report = {}
    print("a head attending evenly: same tile {:.2f}, left cell {:.2f}, cell above {:.2f}".format(*uniform(boards)))
    for path in args.ckpts:
        model, tok = load_checkpoint(path)
        s = head_scores(model, tok, boards)
        name = Path(path).stem
        report[name] = s.round(4).tolist()
        print(f"{name}: strongest heads (layer.head score); heads above 0.5")
        for j, what in enumerate(("same tile", "left cell", "cell above")):
            top = np.argsort(s[:, :, j], axis=None)[::-1][:4]
            print(f"  {what:10}  " + "  ".join(f"{l}.{h} {s[l, h, j]:.2f}" for l, h in zip(*np.unravel_index(top, s.shape[:2])))
                  + f"   above 0.5: {int((s[:, :, j] > 0.5).sum())}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report))


if __name__ == "__main__":
    main()
