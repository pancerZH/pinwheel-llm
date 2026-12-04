"""Do the late heads look for legal cells? Attention by cell class at the two answer steps.

The legality of each move sits on the cell token at the later end of its line (othello_cell_legality.py,
othello_seal_side.py) and layer 9's gates turn it into the row or column (othello_row_gates.py). In between, heads
of layers 6-9 move it to the answer positions. If they find it by content, their attention should go to legal cells
(and to sealing discs, for lines running down or right) over the other empty cells.

At the answer position (column step) and at the column token (row step, over the asked column's cells): each
head's mean attention per cell of each class (legal; trap, an empty cell next to an opponent disc that is not legal;
other empty; own disc that seals a legal move; other own; opponent), and its ratio legal / trap.

    uv run python scripts/othello_legal_attention.py ckpt/10e-quint-canon-120k.pt --out runs/interp/legal-attn-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import cell_labels
from othello_probe import COLS, boards, prompts
from othello_seal_paths import Paths, head_at_last
from othello_seal_patch import cell_pos
from othello_seal_side import seal_labels
from pinwheel.othello import legal_moves
from pinwheel.qa import iter_set

CLASSES = ("legal", "trap", "other empty", "sealing own", "other own", "opponent")


def classes(me, opp):
    """Class index per square."""
    lm = legal_moves(me, opp)
    cls = [0] * 64
    for s, adj, _ in cell_labels(me, opp):
        cls[s] = 0 if lm >> s & 1 else 1 if any(adj) else 2
    for s, _, seal in seal_labels(me, opp):
        cls[s] = 3 if any(seal) else 4
    for s in range(64):
        if opp >> s & 1:
            cls[s] = 5
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n_boards", type=int, default=600)
    ap.add_argument("--layers", default="5,6,7,8,9")
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    P = Paths(model)
    layers = [int(l) for l in args.layers.split(",")]
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    items = random.Random(6).sample(list(iter_set(args.set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    pos = torch.tensor([cell_pos(s) for s in range(64)])
    cls = torch.tensor([classes(me, opp) for me, opp in bb])  # (N, 64)
    # sums[step][(l, h)][class] = (attention summed per cell, cell count)
    sums = {st: torch.zeros(len(layers), cfg.n_head, len(CLASSES), 2) for st in ("column step", "row step")}
    for i in range(0, len(items), args.batch_size):
        x = x_all[i:i + args.batch_size].to(args.device)
        c = cls[i:i + args.batch_size]
        B = len(x)
        _, cache = P.run(x, save=True)
        for j, l in enumerate(layers):
            for h in range(cfg.n_head):
                w = head_at_last(*cache[l], h, P.group)[1][:, pos].float().cpu()  # (B, 64)
                for k in range(len(CLASSES)):
                    m = c == k
                    sums["column step"][j, h, k] += torch.tensor([(w * m).sum(), m.sum()])
        # row step: every column token appended; cells of that column only
        xc = torch.cat([x.repeat_interleave(8, 0), torch.tensor(col_ids, device=args.device).repeat(B)[:, None]], 1)
        _, cache = P.run(xc, save=True)
        colmask = torch.zeros(8 * B, 64, dtype=torch.bool)
        for b in range(B):
            for col in range(8):
                colmask[b * 8 + col, [r * 8 + col for r in range(8)]] = True
        cc = c.repeat_interleave(8, 0)
        for j, l in enumerate(layers):
            for h in range(cfg.n_head):
                w = head_at_last(*cache[l], h, P.group)[1][:, pos].float().cpu()
                for k in range(len(CLASSES)):
                    m = (cc == k) & colmask
                    sums["row step"][j, h, k] += torch.tensor([(w * m).sum(), m.sum()])
    report = {"ckpt": args.ckpt, "classes": CLASSES}
    for st, s in sums.items():
        mean = s[..., 0] / s[..., 1].clamp(min=1)  # (L, H, C): attention per cell of the class
        report[st] = {f"L{l}.{h}": dict(zip(CLASSES, mean[j, h].tolist())) for j, l in enumerate(layers)
                      for h in range(cfg.n_head)}
        ratio = mean[..., 0] / mean[..., 1].clamp(min=1e-6)
        order = (mean[..., 0] * ratio.clamp(max=100)).flatten().argsort(descending=True)[:12]
        print(f"\n--- {st}: mean attention per cell by class ({' | '.join(CLASSES)}), heads ranked by attention per"
              f" legal cell times its ratio to a trap ---")
        for i in order.tolist():
            j, h = divmod(i, cfg.n_head)
            print(f"  L{layers[j]}.{h}  " + " | ".join(f"{v:.4f}" for v in mean[j, h].tolist())
                  + f"   legal/trap {ratio[j, h]:.1f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
