"""Do the board games share their layer 0-1 neighbour heads? Attention by token offset on Othello and Minesweeper.

Othello's board lines are 11 tokens apart and Minesweeper's 12, so the cell above is 11 tokens back in Othello and 12
in Minesweeper, and 11 tokens back is the cell above-right in Minesweeper. othello_relay_attention.py: Othello's
layer 0-1 heads attend at fixed offsets (1, 10, 11, 12) through rotary dims 0 and 32. If a head looks a fixed
distance back, it keeps its offset across the games and changes which neighbour it reads; if it looks for a
neighbour, its offset moves by one with the stride.

Per head of --layers: mean attention from a board cell to the cell d tokens back, on each game's held-out boards,
against a uniform head.

    uv run python scripts/mines_neighbour_heads.py ckpt/10e-quint-canon-120k.pt --out runs/interp/neighbour-heads-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import cell_pos as mines_pos
from othello_probe import prompts
from othello_relay_attention import attention
from othello_seal_patch import cell_pos as othello_pos
from othello_seal_paths import Paths
from pinwheel.qa import iter_set

OFFSETS = (1, 2, 10, 11, 12, 13, 14)
NEIGHBOUR = {"othello": {"left": 1, "up-right": 10, "up": 11, "up-left": 12},
             "mines": {"left": 1, "up-right": 11, "up": 12, "up-left": 13}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    P = Paths(model)
    layers = [int(l) for l in args.layers.split(",")]
    games = {"othello": ("othello-canon-dev", torch.tensor([othello_pos(s) for s in range(64)])),
             "mines": ("mines-dev", torch.tensor([mines_pos(s) for s in range(81)]))}
    report = {}
    for game, (name, cells) in games.items():
        items = random.Random(13).sample(list(iter_set(name)), args.n)
        x_all = prompts(tok, items)
        prof = {f"L{l}.{h}": {d: [] for d in OFFSETS} for l in layers for h in range(cfg.n_head)}
        for i in range(0, len(items), 100):
            _, cache = P.run(x_all[i:i + 100].to(args.device), save=True)
            for l in layers:
                a = attention(cache, l, P.group)
                for h in range(cfg.n_head):
                    for d in OFFSETS:
                        src = cells[torch.isin(cells - d, cells)]
                        prof[f"L{l}.{h}"][d].append(a[:, h, src, src - d].flatten())
        uni = {d: (1 / (cells[torch.isin(cells - d, cells)].float() + 1)).mean().item() for d in OFFSETS}
        report[game] = {"uniform": uni, "profile": {hd: {d: torch.cat(v).mean().item() for d, v in m.items()}
                                                    for hd, m in prof.items()}}
    print("--- Mean attention from a board cell to the cell d tokens back, Othello | Minesweeper. Othello's neighbours:"
          " left 1, up-right 10, up 11, up-left 12; Minesweeper's: left 1, up-right 11, up 12, up-left 13 ---")
    print("  head  " + "".join(f"{d:>13d}" for d in OFFSETS))
    print("  unif  " + "".join(f"  {report['othello']['uniform'][d]:.3f}|{report['mines']['uniform'][d]:.3f}" for d in OFFSETS))
    for hd in report["othello"]["profile"]:
        o, m = report["othello"]["profile"][hd], report["mines"]["profile"][hd]
        if max(max(o.values()), max(m.values())) < 0.1:
            continue
        print(f"  {hd:5s} " + "".join(f"  {o[d]:.3f}|{m[d]:.3f}" for d in OFFSETS))
    print("\n--- Heads by the neighbour they read (attention >= 0.2 on that neighbour's offset), per game ---")
    for game in games:
        for nb, d in NEIGHBOUR[game].items():
            hs = sorted(((p[d], hd) for hd, p in report[game]["profile"].items() if p[d] >= 0.2), reverse=True)
            print(f"  {game:7s} {nb:8s} (d={d:2d}): " + ", ".join(f"{hd} {v:.2f}" for v, hd in hs))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
