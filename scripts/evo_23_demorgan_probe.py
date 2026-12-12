"""Probe whether the sleep-consolidated zero-gene 50M student learned the De Morgan rule
(`count('+', ortho) >= 4 -> eat, else avoid`) or the human rule (`count('B', ortho) >= 1 -> avoid`).

Tests 3 controlled synthetic buckets where a beetle 'B' sits at (4, 5) immediately right of '@' (4, 4):
  1. open_lone      : all 4 ortho neighbors of B are '+' (except '@' at (4,4) -> wait: '@' sees terrain
                      underneath itself at (4,4) which is '+'!). Both De Morgan & Human say EAT ('R').
  2. obstacle_lone  : B has NO adjacent 'B', but 1 ortho neighbor is '#' / '&' / '~'.
                      De Morgan teacher says AVOID (P('R') ~ 0); Human rule says EAT (P('R') ~ 1).
  3. ortho_swarm    : B has 1 ortho neighbor 'B'. Both say AVOID (P('R') ~ 0).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pinwheel import evolution as evo  # noqa: E402
import evo_23_genome as g23  # noqa: E402


def make_buckets(n_per_bucket: int = 128, seed: int = 42) -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[np.ndarray]] = {
        "open_lone": [],
        "wall_adj_lone": [],
        "mush_adj_lone": [],
        "bush_adj_lone": [],
        "ortho_swarm": [],
        "diag_pair_open": [],
    }
    bg_choices = [evo.EMPTY] * 12 + [evo.WALL, evo.MUSHROOM, evo.NARROW]
    for name in buckets:
        for _ in range(n_per_bucket):
            v = rng.choice(bg_choices, size=(evo.VIEW_SIZE, evo.VIEW_SIZE))
            # Keep center (4,4) and immediate surroundings clean '+' so '@' only responds to B at (4,5)
            v[3:6, 3:7] = evo.EMPTY
            v[4, 5] = evo.BEETLE
            if name == "wall_adj_lone":
                v[4, 6] = evo.WALL
            elif name == "mush_adj_lone":
                v[4, 6] = evo.MUSHROOM
            elif name == "bush_adj_lone":
                v[4, 6] = evo.NARROW
            elif name == "ortho_swarm":
                v[4, 6] = evo.BEETLE
            elif name == "diag_pair_open":
                v[3, 6] = evo.BEETLE  # diagonal partner: all 4 ortho neighbors of (4,5) are still '+'!
            buckets[name].append(v)
    return buckets


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--student_ckpt", required=True)
    ap.add_argument("--bake_json", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bk = json.loads(Path(args.bake_json).read_text(encoding="utf-8"))
    teacher_genome = g23.Genome.from_list(bk["teacher_genome"], serial=True)

    base_model, _, _, tok, act_ids, _ = g23.load_base_model(args.base_ckpt, device=args.device)
    student_model, _, _, _, _, _ = g23.load_base_model(args.student_ckpt, device=args.device)
    enc = g23.FastViewEncoder(tok)
    act_t = torch.tensor(act_ids, device=args.device)
    r_idx = evo.ACTIONS.index("R")

    buckets = make_buckets(128, seed=77)
    headings = ["R"] * 128
    report: dict[str, dict] = {}
    for bname, views in buckets.items():
        lo_t = g23.forward_genome_logits(
            base_model, enc, act_t, views, headings, [teacher_genome] * len(views), device=args.device
        )
        lo_s = g23.forward_genome_logits(
            student_model, enc, act_t, views, headings, [g23.Genome()] * len(views), device=args.device
        )
        pt = F.softmax(lo_t, dim=-1)
        ps = F.softmax(lo_s, dim=-1)
        tv = float((0.5 * (pt - ps).abs().sum(-1)).mean())
        agree = float((pt.argmax(-1) == ps.argmax(-1)).float().mean())
        report[bname] = {
            "teacher_pR": round(float(pt[:, r_idx].mean()), 4),
            "student_pR": round(float(ps[:, r_idx].mean()), 4),
            "argmax_agree": round(agree, 4),
            "tv": round(tv, 4),
        }
        print(
            f"  {bname:16s} | teacher P(R)={report[bname]['teacher_pR']:.3f} | "
            f"student P(R)={report[bname]['student_pR']:.3f} | agree={agree:.3f} tv={tv:.3f}",
            flush=True,
        )

    out = {"teacher_genome": bk["teacher_genome"], "buckets": report}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
