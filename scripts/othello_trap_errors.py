"""Where does the model's illegal mass go? Probability on traps by the direction of their opponent-adjacent line.

A trap is an empty cell next to an opponent disc that is not a legal move. Its one line can only be ruled out where
that line's later end is: on the trap's own token for a line running up or left, on the disc that would end the run
for a line running down or right (where nothing is sealed, so nothing is written). The direction neurons
(othello_cell_legality.py) are strong for up-left, left and up-right and weak for up. If the model's mistakes come
from these detectors, traps should draw mass by direction in the same order.

Per held-out board, 9 forward passes: P(square) for traps with exactly one opponent-adjacent direction, by that
direction, and likewise P for legal squares legal through exactly one direction.

    uv run python scripts/othello_trap_errors.py ckpt/10e-quint-canon-120k.pt --out runs/interp/trap-errors-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import NAMES, cell_labels
from othello_direction_ablation import square_lp
from othello_probe import COLS, ROWS, boards, prompts
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n_boards", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    items = random.Random(10).sample(list(iter_set(args.set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    with torch.no_grad():
        p = torch.cat([square_lp(model, x_all[i:i + args.batch_size].to(args.device), col_ids, row_ids).cpu()
                       for i in range(0, len(items), args.batch_size)]).exp()  # (N, 64)
    trap = {k: [] for k in range(8)}
    legal = {k: [] for k in range(8)}
    for i, (me, opp) in enumerate(bb):
        for s, adj, leg in cell_labels(me, opp):
            if sum(adj) == 1 and not any(leg):
                trap[adj.index(True)].append(p[i, s].item())
            if sum(leg) == 1:
                legal[leg.index(True)].append(p[i, s].item())
    report = {"ckpt": args.ckpt, "trap": {}, "legal": {}}
    print("--- Mean P(square) for traps with one opponent-adjacent direction | legal squares with one legal direction ---")
    for k in range(8):
        t, l = torch.tensor(trap[k]), torch.tensor(legal[k])
        report["trap"][NAMES[k]] = {"n": len(t), "mean_p": t.mean().item(), "frac_over_1pct": (t > 0.01).float().mean().item()}
        report["legal"][NAMES[k]] = {"n": len(l), "mean_p": l.mean().item()}
        print(f"  {NAMES[k]:10s} trap n={len(t):5d} P {t.mean():.4f} (P>1% {(t > 0.01).float().mean():.3f}) |"
              f" legal n={len(l):5d} P {l.mean():.3f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
