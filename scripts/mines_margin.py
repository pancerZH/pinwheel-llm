"""Minesweeper below the win-rate ceiling: how much probability the model puts on cells it should not open.

The closed-loop win rate is near the teacher's (93% vs 95.3%) and greedy picks on single-rule boards are 99.9% safe,
so they hardly tell two good models apart. Here the model's whole distribution over the 81 cells is read off
(log P(row letter) + log P(column digit | letter)) on the boards the exact teacher reaches in held-out games:
  - single / coupled boards (a safe cell exists): the mass on cells not proven safe (hidden or already open), and
    whether the top cell is safe;
  - guess boards: the expected mine risk under the model's distribution over hidden cells, and that of its top cell,
    each above the least risky cell's.
The first checkpoint is the baseline; each other one is compared with it on the same boards, the difference's 95%
interval from a bootstrap over games (boards of a game are not independent).

    uv run python scripts/mines_margin.py ckpt/9a-mines-100k.pt ckpt/9a-mines-100k-s1.pt ckpt/11c-mines-bidir.pt
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_eval import EVAL_SEED_START
from mines_interp import answer_ids, cell_logp
from pinwheel import mines
from pinwheel.qa import prompt_ids


def boards(n_games, max_single, seed_start):
    """(game, tier, visible, safe cells, mine risks) of the teacher's states; single boards subsampled."""
    out = []
    for g in range(n_games):
        _, trace = mines.play_teacher_game(random.Random(seed_start + g))
        for vis, _, tier, _ in trace:
            risks = {}
            _, _, safe, _ = mines.solve_step(vis, mines.N_MINES, full_safe=True, guess_risks=risks)
            out.append((g, tier, vis, safe, risks))
    single = [b for b in out if b[1] == "single"]
    keep = set(map(id, random.Random(0).sample(single, min(max_single, len(single)))))
    return [b for b in out if b[1] != "single" or id(b) in keep]


@torch.no_grad()
def measures(model, tok, items, batch_size, device):
    """Per board: (badness, top-cell error), on the boards' own scale (mass/risk)."""
    row_ids, col_ids = answer_ids(tok)
    x_all = torch.tensor([prompt_ids(tok, mines.board_text(vis), mines.QUESTION) for _, _, vis, _, _ in items])
    out = []
    for i in range(0, len(items), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            p = cell_logp(model, x_all[i:i + batch_size].to(device), row_ids, col_ids).float().exp().cpu()
        for j, (_, tier, vis, safe, risks) in enumerate(items[i:i + batch_size]):
            top = int(p[j].argmax())
            if tier == "guess":
                cells = list(risks)
                q = p[j, cells] / p[j, cells].sum()
                r = torch.tensor([risks[c] for c in cells])
                least = float(r.min())
                out.append((float(q @ r) - least, risks.get(top, 1.0) - least))
            else:
                bad = [s for s in range(81) if s not in safe]
                out.append((float(p[j, bad].sum()), float(top not in safe)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--max_single", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    items = boards(args.games, args.max_single, EVAL_SEED_START)
    tiers = ("single", "coupled", "guess")
    print(f"--- {args.games} held-out games (seeds from {EVAL_SEED_START}); boards: "
          + ", ".join(f"{t} {sum(b[1] == t for b in items)}" for t in tiers) + " ---")
    print("  single/coupled: mass on unsafe cells | top cell unsafe;  guess: expected risk above the least | top's")
    res = {}
    for ck in args.ckpts:
        model, _, tok = load_ckpt(ck, args.device)
        res[ck] = torch.tensor(measures(model, tok, items, args.batch_size, args.device))
        del model
        line = []
        for t in tiers:
            m = torch.tensor([b[1] == t for b in items])
            a, b = res[ck][m].mean(0).tolist()
            line.append(f"{t} {a:.5f} | {b:.5f}")
        print(f"  {Path(ck).stem:28s} " + "   ".join(line))

    game = torch.tensor([b[0] for b in items])
    report = {"games": args.games, "n": {t: sum(b[1] == t for b in items) for t in tiers}, "mean": {}, "vs_base": {}}
    for ck, r in res.items():
        report["mean"][ck] = {t: r[torch.tensor([b[1] == t for b in items])].mean(0).tolist() for t in tiers}
    base = args.ckpts[0]
    gen = torch.Generator().manual_seed(0)
    for ck in args.ckpts[1:]:
        print(f"--- {Path(ck).stem} minus {Path(base).stem} (95% interval, bootstrap over games) ---")
        report["vs_base"][ck] = {}
        for t in tiers:
            m = torch.tensor([b[1] == t for b in items])
            d, g = res[ck][m] - res[base][m], game[m]
            gs = g.unique()
            per = torch.stack([d[g == k].sum(0) for k in gs])  # per game sums, and board counts
            cnt = torch.tensor([float((g == k).sum()) for k in gs])
            boot = []
            for _ in range(1000):
                ix = torch.randint(len(gs), (len(gs),), generator=gen)
                boot.append(per[ix].sum(0) / cnt[ix].sum())
            boot = torch.stack(boot)
            mean = d.mean(0)
            lo, hi = boot.quantile(0.025, 0), boot.quantile(0.975, 0)
            rel = mean[0] / res[base][m][:, 0].mean()
            report["vs_base"][ck][t] = {"diff": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "rel": float(rel)}
            print(f"  {t:8s} mass/risk {mean[0]:+.5f} [{lo[0]:+.5f}, {hi[0]:+.5f}] ({100 * rel:+.0f}%)   "
                  f"top {mean[1]:+.5f} [{lo[1]:+.5f}, {hi[1]:+.5f}]")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
