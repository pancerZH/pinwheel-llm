"""Do Minesweeper mistakes follow where the answer's proof is complete in the text? The same boards in 8 orientations.

mines_cell_safety.py: when the teacher's cell is "far" (its single-rule proof is only complete at a later token),
the model puts more mass on unsafe cells than when it is "near". Far cells may simply be harder boards. The rules,
the first click (the centre) and the mine layout are symmetric under the 8 symmetries of the square, and the
training games were not turned; but the teacher opens cells in reading order, so the original boards lie on its path
and turned ones do not. The teacher's cell (the first safe cell in reading order) and whether its proof is complete at
its own token change with the orientation. Within each board, the orientations whose teacher cell is far are compared
with those whose teacher cell is near, also with the original orientation left out.

Per held-out single-tier board and orientation: the mass on hidden cells not proven safe, and whether the top cell is
the teacher's; averaged over orientations by the teacher cell's kind, on the boards that have both kinds.

    uv run python scripts/mines_symmetry_errors.py ckpt/10e-quint-canon-120k.pt --out runs/interp/mines-sym-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import answer_ids, cell_logp, labels, prompts, ready_times
from pinwheel import mines
from pinwheel.qa import iter_set


def turn(s, t):
    r, c = divmod(s, 9)
    if t & 4:
        r, c = c, r
    if t & 1:
        c = 8 - c
    if t & 2:
        r = 8 - r
    return 9 * r + c


def turned_item(vis, t):
    v = [0] * 81
    for s in range(81):
        v[turn(s, t)] = vis[s]
    move, tier, _, _ = mines.solve_step(v, mines.N_MINES)
    return {"context": mines.board_text(v), "question": mines.QUESTION, "answers": [mines.cell_name(move)],
            "subset": tier, "id": "turned"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="mines-dev")
    ap.add_argument("--n_boards", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    row_ids, col_ids = answer_ids(tok)
    pool = [it for it in iter_set(args.set) if it["subset"] == "single"]
    base = random.Random(14).sample(pool, args.n_boards)
    items, meta = [], []  # meta: (board, orientation, kind of teacher cell)
    for b, it in enumerate(base):
        vis = labels(it)["vis"]
        for t in range(8):
            ti = turned_item(vis, t)
            lab = labels(ti)
            tgt = lab["target"]
            items.append(ti)
            meta.append((b, t, "near" if ready_times(lab)[tgt] <= tgt else "far", lab))
    x_all = prompts(tok, items)
    unsafe, top = [], []
    for i in range(0, len(items), args.batch_size):
        p = cell_logp(model, x_all[i:i + args.batch_size].to(args.device), row_ids, col_ids).exp().cpu()
        for j, (_, _, _, lab) in enumerate(meta[i:i + args.batch_size]):
            bad = [s for s in range(81) if lab["vis"][s] == -1 and s not in lab["safe"]]
            unsafe.append(p[j, bad].sum().item())
            top.append(float(p[j].argmax().item() == lab["target"]))
    mean = lambda rows, j: sum(r[j] for r in rows) / len(rows)
    allk = {k: [(u, h) for (_, _, kk, _), u, h in zip(meta, unsafe, top) if kk == k] for k in ("near", "far")}
    report = {"ckpt": args.ckpt, "n_boards": len(base),
              "all": {k: {"n": len(v), "unsafe_mass": mean(v, 0), "top_teacher": mean(v, 1)} for k, v in allk.items()}}
    print(f"--- {len(base)} single-tier boards x 8 orientations. All orientations by the teacher cell's kind: mass on"
          " unsafe cells | top cell = teacher's ---")
    for k, r in report["all"].items():
        print(f"  {k:5s} n={r['n']:6d}  {r['unsafe_mass']:.5f} | {r['top_teacher']:.4f}")
    # The games were played in the original orientation by a teacher that opens cells in reading order, so the
    # original boards are on its path and turned ones are not: compare within boards, also leaving the original out.
    for name, keep in (("all 8 orientations", range(8)), ("turned only (7)", range(1, 8))):
        per = {}
        for (b, t, k, _), u, h in zip(meta, unsafe, top):
            if t in keep:
                per.setdefault(b, {"near": [], "far": []})[k].append((u, h))
        both = [v for v in per.values() if v["near"] and v["far"]]
        nu, fu = (torch.tensor([mean(v[k], 0) for v in both]) for k in ("near", "far"))
        nh, fh = (torch.tensor([mean(v[k], 1) for v in both]) for k in ("near", "far"))
        diff = fu - nu
        boot = torch.stack([diff[torch.randint(len(diff), (len(diff),), generator=torch.Generator().manual_seed(s))].mean()
                            for s in range(1000)])
        r = {"n_both": len(both), "near_unsafe": nu.mean().item(), "far_unsafe": fu.mean().item(),
             "near_top": nh.mean().item(), "far_top": fh.mean().item(),
             "diff_ci95": [boot.quantile(0.025).item(), boot.quantile(0.975).item()],
             "boards_far_worse": (diff > 0).float().mean().item(), "boards_far_better": (diff < 0).float().mean().item()}
        report[name] = r
        print(f"--- Paired, {name}, {len(both)} boards with both kinds: near {r['near_unsafe']:.5f} | {r['near_top']:.4f},"
              f" far {r['far_unsafe']:.5f} | {r['far_top']:.4f}; far - near unsafe mass 95% CI [{r['diff_ci95'][0]:.5f},"
              f" {r['diff_ci95'][1]:.5f}]; boards where far is worse {r['boards_far_worse']:.3f}, better"
              f" {r['boards_far_better']:.3f} ---", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
