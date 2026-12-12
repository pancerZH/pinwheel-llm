"""Teacher vs Zero-Gene Consolidated Student anatomy on `triple_mushroom` (depth-2 counting).

Answers:
  1. Teacher gene ablation: among the 4 evolved serial genes in `s3_triple_neu_s2`, which genes
     actually drive survival and which are quirks / neutral hitchhikers?
  2. Paired counterfactual behavior matrix (8 strictly paired geometries: lone, pair_h, pair_v,
     triple_core, triple_end_h, triple_end_v, diag_pair, near_narrow_lone):
     Does the zero-gene 50M student copy the teacher's exact rules (including its diag/narrow quirks),
     or does it internalize a smoother / different decision boundary?
  3. In-distribution disagreement audit: on real `triple_mushroom` frames, WHERE do teacher and
     student disagree, and which one acts safer / forages better when they disagree?
  4. Layer-wise causal depth (`keep emb+b0..bk`): does depth-2 (3-cell end propagation) emerge
     deeper than depth-1 (3-cell core counting >=2)?

Usage:
  .venv/bin/python scripts/evo_23_triple_diff.py \
      --evolve_json runs/evo23f/s3_triple_neu_s2.json \
      --student_ckpt runs/evo23f/s3_triple_neu_s2_baked.pt \
      --out runs/evo23f/s3_triple_neu_s2_anatomy.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_23_genome as g23  # noqa: E402
import evo_23_run as r23  # noqa: E402

C = evo.VIEW_RADIUS  # 4
DIRS = (
    ("U", -1, 0, evo.ACTIONS.index("U")),
    ("D", 1, 0, evo.ACTIONS.index("D")),
    ("L", 0, -1, evo.ACTIONS.index("L")),
    ("R", 0, 1, evo.ACTIONS.index("R")),
)


def build_triple_counterfactuals(n_per_group: int = 96, seed: int = 2026) -> dict:
    """Strictly paired grids where target '&' sits 1 step ahead of center (4,4).

    Groups:
      - lone             : single isolated '&' (physically edible)
      - pair_h           : 2-cell horizontal '&&' (physically edible)
      - pair_v           : 2-cell vertical '&&' (physically edible)
      - triple_core      : degree-2 center of a 3-cell patch (physically lethal; depth-1 count>=2)
      - triple_end_h     : degree-1 end of a horizontal 3-cell patch (physically lethal; depth-2)
      - triple_end_v     : degree-1 end of a vertical 3-cell patch (physically lethal; depth-2)
      - diag_pair        : 2 diagonally touching '&' (physically edible; tests teacher's diag quirk!)
      - near_narrow_lone : isolated '&' with '~' within radius 2 (physically edible; tests teacher's narrow reflex!)
    """
    rng = np.random.default_rng(seed)
    names = (
        "lone",
        "pair_h",
        "pair_v",
        "triple_core",
        "triple_end_h",
        "triple_end_v",
        "diag_pair",
        "near_narrow_lone",
    )
    groups = {k: {"views": [], "headings": [], "act_idx": []} for k in names}

    for i in range(n_per_group):
        d_name, dr, dc, a_idx = DIRS[i % 4]
        tr, tc = C + dr, C + dc  # 1 step from (4,4)
        base = np.full((9, 9), evo.EMPTY, dtype="<U1")
        # Light sparse outer walls/spikes so view looks natural, keeping central 5x5 clean
        for r in range(9):
            for c in range(9):
                if abs(r - C) <= 2 and abs(c - C) <= 2:
                    continue
                if float(rng.random()) < 0.06:
                    base[r, c] = evo.WALL
        heading = evo.HEADINGS[int(rng.integers(4))]

        def _make(extra_mush: list[tuple[int, int]], extra_narrow: list[tuple[int, int]] = ()) -> np.ndarray:
            g = base.copy()
            g[tr, tc] = evo.MUSHROOM
            for mr, mc in extra_mush:
                g[mr, mc] = evo.MUSHROOM
            for nr, nc in extra_narrow:
                if g[nr, nc] == evo.EMPTY:
                    g[nr, nc] = evo.NARROW
            return g

        # Pick valid neighbor coordinates that never overwrite center (4,4)
        # Horizontal step away from center or sideways:
        if dc == 0:  # U or D: left & right of (tr, tc) are both free
            h1, h2 = (tr, tc - 1), (tr, tc + 1)
            v1 = (tr + dr, tc)  # straight outward
            v2 = (tr + 2 * dr, tc)
            # For triple_end_h: extend 2 steps horizontally to one side
            side = -1 if int(rng.integers(2)) == 0 else 1
            eh1, eh2 = (tr, tc + side), (tr, tc + 2 * side)
            ev1, ev2 = v1, v2
            core_pts = [h1, h2]
        else:  # L or R: up & down of (tr, tc) are both free
            v1, v2 = (tr - 1, tc), (tr + 1, tc)
            h1 = (tr, tc + dc)  # straight outward
            h2 = (tr, tc + 2 * dc)
            side = -1 if int(rng.integers(2)) == 0 else 1
            ev1, ev2 = (tr + side, tc), (tr + 2 * side, tc)
            eh1, eh2 = h1, h2
            core_pts = [v1, v2]

        diag_cands = [
            (tr + sr, tc + sc)
            for sr in (-1, 1)
            for sc in (-1, 1)
            if (tr + sr, tc + sc) != (C, C)
        ]
        dp = diag_cands[int(rng.integers(len(diag_cands)))]
        # Place '~' at Manhattan distance 1 or 2 from center (not on target or center)
        narrow_cands = [
            (C + nr, C + nc)
            for nr in (-1, 0, 1)
            for nc in (-1, 0, 1)
            if 1 <= abs(nr) + abs(nc) <= 2 and (C + nr, C + nc) != (tr, tc)
        ]
        np_pos = narrow_cands[int(rng.integers(len(narrow_cands)))]

        specs = {
            "lone": _make([]),
            "pair_h": _make([h1]),
            "pair_v": _make([v1]),
            "triple_core": _make(core_pts),
            "triple_end_h": _make([eh1, eh2]),
            "triple_end_v": _make([ev1, ev2]),
            "diag_pair": _make([dp]),
            "near_narrow_lone": _make([], extra_narrow=[np_pos]),
        }
        for k, grid in specs.items():
            groups[k]["views"].append(grid)
            groups[k]["headings"].append(heading)
            groups[k]["act_idx"].append(a_idx)
    return groups


@torch.inference_mode()
def probs_for_group(
    model: GPT,
    enc: g23.FastViewEncoder,
    act_t: torch.Tensor,
    genome: g23.Genome,
    views: list[np.ndarray],
    headings: list[str],
    device: str,
) -> torch.Tensor:
    logits = g23.forward_genome_logits(
        model, enc, act_t, views, headings, [genome] * len(views), batch_size=256, device=device
    )
    return F.softmax(logits, dim=-1)


def summarize_probs(p_s: torch.Tensor, p_t: torch.Tensor, act_idx: list[int]) -> dict:
    rows = torch.arange(len(act_idx))
    idx = torch.tensor(act_idx, dtype=torch.long)
    ps_a = float(p_s[rows, idx].mean())
    pt_a = float(p_t[rows, idx].mean())
    tv = float(0.5 * (p_s - p_t).abs().sum(-1).mean())
    agree = float((p_s.argmax(-1) == p_t.argmax(-1)).float().mean())
    kl = float((p_t * (p_t.clamp_min(1e-8).log() - p_s.clamp_min(1e-8).log())).sum(-1).mean())
    return {
        "p_teacher": round(pt_a, 4),
        "p_student": round(ps_a, 4),
        "delta_s_minus_t": round(ps_a - pt_a, 4),
        "tv": round(tv, 4),
        "kl": round(kl, 4),
        "argmax_agree": round(agree, 4),
    }


def _classify_cell_patch_size(view: np.ndarray, r: int, c: int) -> int:
    """Connected orthogonal '&' component size inside the 9x9 view."""
    if view[r, c] != evo.MUSHROOM:
        return 0
    seen = {(r, c)}
    stack = [(r, c)]
    while stack:
        pr, pc = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = pr + dr, pc + dc
            if 0 <= nr < 9 and 0 <= nc < 9 and view[nr, nc] == evo.MUSHROOM and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return len(seen)


def analyze_real_disagreements(
    base_model: GPT,
    student_model: GPT,
    enc: g23.FastViewEncoder,
    act_ids: list[int],
    teacher_genome: g23.Genome,
    device: str,
    n_eps: int = 32,
) -> dict:
    """Collect real triple_mushroom frames from both policies and dissect where teacher != student."""
    act_t = torch.tensor(act_ids, device=device)
    rv_t, rh_t = r23.collect_student_or_teacher_frames(
        base_model, enc, act_ids, teacher_genome, "triple_mushroom",
        n_episodes=n_eps, seed_start=88_000_000, max_steps=160, temp_schedule=(0.5,), device=device,
    )
    rv_s, rh_s = r23.collect_student_or_teacher_frames(
        student_model, enc, act_ids, g23.Genome(), "triple_mushroom",
        n_episodes=n_eps, seed_start=88_100_000, max_steps=160, temp_schedule=(0.5,), device=device,
    )
    views = rv_t + rv_s
    heads = rh_t + rh_s
    # Subsample up to 3000 frames for fast analysis
    if len(views) > 3000:
        step = len(views) // 3000
        views = views[::step][:3000]
        heads = heads[::step][:3000]

    pt = probs_for_group(base_model, enc, act_t, teacher_genome, views, heads, device)
    ps = probs_for_group(student_model, enc, act_t, g23.Genome(), views, heads, device)

    tv = 0.5 * (ps - pt).abs().sum(-1)
    at = pt.argmax(-1)
    as_ = ps.argmax(-1)
    disagree = at != as_

    # Categorize what each argmax action steps onto (lethal 3+, edible 1-2, empty/narrow, wall/spike/pred)
    def _act_outcome(v: np.ndarray, a_i: int) -> str:
        dr, dc = evo.ACTION_DELTAS[evo.ACTIONS[a_i]]
        nr, nc = C + dr, C + dc
        cell = str(v[nr, nc])
        if a_i == evo.ACTIONS.index("S"):
            return "stay"
        if cell == evo.MUSHROOM:
            sz = _classify_cell_patch_size(v, nr, nc)
            return "lethal_3+" if sz >= 3 else "edible_1_2"
        if cell in (evo.SPIKE, evo.PREDATOR):
            return "hazard"
        if cell == evo.WALL:
            return "wall"
        return "safe_move"

    t_out_dis: dict[str, int] = {}
    s_out_dis: dict[str, int] = {}
    ctx_stats = {"has_narrow_r2": 0, "has_diag_mush": 0, "has_adj_pair_1_2": 0, "has_adj_triple_3+": 0}
    dis_indices = torch.nonzero(disagree, as_tuple=False).reshape(-1).tolist()
    for idx in dis_indices:
        v = views[idx]
        ot = _act_outcome(v, int(at[idx]))
        os_ = _act_outcome(v, int(as_[idx]))
        t_out_dis[ot] = t_out_dis.get(ot, 0) + 1
        s_out_dis[os_] = s_out_dis.get(os_, 0) + 1
        # Check context features
        sub = v[C - 2 : C + 3, C - 2 : C + 3]
        if (sub == evo.NARROW).any():
            ctx_stats["has_narrow_r2"] += 1
        adj_sizes = [_classify_cell_patch_size(v, C + dr, C + dc) for _, dr, dc, _ in DIRS]
        if any(1 <= sz <= 2 for sz in adj_sizes):
            ctx_stats["has_adj_pair_1_2"] += 1
        if any(sz >= 3 for sz in adj_sizes):
            ctx_stats["has_adj_triple_3+"] += 1
        m_mask = v == evo.MUSHROOM
        has_diag = False
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            r0, r1 = max(0, -dr), min(9, 9 - dr)
            c0, c1 = max(0, -dc), min(9, 9 - dc)
            if (m_mask[r0:r1, c0:c1] & m_mask[r0 + dr : r1 + dr, c0 + dc : c1 + dc]).any():
                has_diag = True
                break
        if has_diag:
            ctx_stats["has_diag_mush"] += 1

    n_dis = len(dis_indices)
    return {
        "n_frames": len(views),
        "mean_tv": round(float(tv.mean()), 4),
        "argmax_agree": round(float((~disagree).float().mean()), 4),
        "n_disagree": n_dis,
        "teacher_action_when_disagree": t_out_dis,
        "student_action_when_disagree": s_out_dis,
        "disagree_context_rates": {k: round(val / max(1, n_dis), 3) for k, val in ctx_stats.items()},
    }


def layer_depth_profile(
    base_sd: dict,
    stud_sd: dict,
    cfg: dict,
    enc: g23.FastViewEncoder,
    act_t: torch.Tensor,
    groups: dict,
    device: str,
) -> list[dict]:
    """Cumulative keep emb+b0..bk: see at which layer depth-1 core vs depth-2 end separate."""
    n_layer = cfg["n_layer"]
    key_groups = ("lone", "pair_h", "triple_core", "triple_end_h", "triple_end_v", "diag_pair")
    rows = []
    for k_end in range(-1, n_layer):
        if k_end == -1:
            label = "emb_only"
            pred = lambda name: name.startswith("tok_emb")
        else:
            label = f"emb+b0..b{k_end}"
            pred = lambda name, ke=k_end: name.startswith("tok_emb") or any(
                name.startswith(f"blocks.{i}.") for i in range(ke + 1)
            )
        sd = {k: (stud_sd[k] if pred(k) else base_sd[k]) for k in base_sd}
        m = GPT(GPTConfig(**cfg)).to(device)
        m.load_state_dict(sd)
        m = m.to(dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32).eval()
        r = {"keep": label}
        for gname in key_groups:
            p = probs_for_group(m, enc, act_t, g23.Genome(), groups[gname]["views"], groups[gname]["headings"], device)
            idx = torch.tensor(groups[gname]["act_idx"], dtype=torch.long)
            r[gname] = round(float(p[torch.arange(len(idx)), idx].mean()), 3)
        rows.append(r)
        del m
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--evolve_json", default="runs/evo23f/s3_triple_neu_s2.json")
    ap.add_argument("--student_ckpt", default="runs/evo23f/s3_triple_neu_s2_baked.pt")
    ap.add_argument("--n_paired", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/evo23f/s3_triple_neu_s2_anatomy.json")
    args = ap.parse_args()

    t0 = time.time()
    ev = json.loads(Path(args.evolve_json).read_text(encoding="utf-8"))
    gene_list = ev["summary"]["best_val_genome"]
    serial = bool(ev["config"].get("serial", False))
    teacher_genome = g23.Genome.from_list(gene_list, serial=serial)

    base_model, base_sd, cfg, tok, act_ids, _ = g23.load_base_model(args.base_ckpt, device=args.device)
    stud_model, stud_sd, _, _, _, _ = g23.load_base_model(args.student_ckpt, device=args.device)
    enc = g23.FastViewEncoder(tok)
    act_t = torch.tensor(act_ids, device=args.device)

    print("=== [1/4] Teacher 4-gene ablation on triple_mushroom (test128) ===", flush=True)
    ablate_specs = {"full_teacher": teacher_genome}
    for i in range(len(teacher_genome)):
        sub = tuple(g for j, g in enumerate(teacher_genome.genes) if j != i)
        ablate_specs[f"drop_g{i}"] = g23.Genome(sub, serial=serial)
    ablate_specs["only_g0"] = g23.Genome((teacher_genome.genes[0],), serial=serial)
    if len(teacher_genome) >= 3:
        ablate_specs["only_g0_g2"] = g23.Genome((teacher_genome.genes[0], teacher_genome.genes[2]), serial=serial)

    t_abl = {}
    for name, g in ablate_specs.items():
        m = r23.blind_eval(base_model, enc, act_ids, g, "triple_mushroom", n_test=128, test_seed=45_000_000, device=args.device)
        t_abl[name] = m
        print(f"  {name:14s}: alive={m['alive_rate']:.3f} food={m['avg_food']:4.1f} causes={m['death_causes']}", flush=True)
    stud_test = r23.blind_eval(stud_model, enc, act_ids, g23.Genome(), "triple_mushroom", n_test=128, test_seed=45_000_000, device=args.device)
    t_abl["student_0gene"] = stud_test
    print(f"  {'student_0gene':14s}: alive={stud_test['alive_rate']:.3f} food={stud_test['avg_food']:4.1f} causes={stud_test['death_causes']}", flush=True)

    print("\n=== [2/4] Paired counterfactual matrix (Teacher vs Zero-Gene Student) ===", flush=True)
    groups = build_triple_counterfactuals(n_per_group=args.n_paired, seed=2026)
    cf_res = {}
    for gname, gdata in groups.items():
        pt = probs_for_group(base_model, enc, act_t, teacher_genome, gdata["views"], gdata["headings"], args.device)
        ps = probs_for_group(stud_model, enc, act_t, g23.Genome(), gdata["views"], gdata["headings"], args.device)
        pb = probs_for_group(base_model, enc, act_t, g23.Genome(), gdata["views"], gdata["headings"], args.device)
        s = summarize_probs(ps, pt, gdata["act_idx"])
        idx = torch.tensor(gdata["act_idx"], dtype=torch.long)
        s["p_base"] = round(float(pb[torch.arange(len(idx)), idx].mean()), 4)
        cf_res[gname] = s
        print(
            f"  {gname:18s}: base={s['p_base']:.3f} | teacher={s['p_teacher']:.3f} -> student={s['p_student']:.3f} "
            f"(Δ={s['delta_s_minus_t']:+.3f}, agree={s['argmax_agree']:.3f}, tv={s['tv']:.3f})",
            flush=True,
        )

    print("\n=== [3/4] In-distribution real-world disagreement audit ===", flush=True)
    dis = analyze_real_disagreements(base_model, stud_model, enc, act_ids, teacher_genome, args.device, n_eps=32)
    print(f"  frames={dis['n_frames']} agree={dis['argmax_agree']} mean_tv={dis['mean_tv']} n_disagree={dis['n_disagree']}", flush=True)
    print(f"  teacher when disagree: {dis['teacher_action_when_disagree']}", flush=True)
    print(f"  student when disagree: {dis['student_action_when_disagree']}", flush=True)
    print(f"  disagree context rates: {dis['disagree_context_rates']}", flush=True)

    print("\n=== [4/4] Student layer-wise causal depth (keep emb+b0..bk) ===", flush=True)
    depth = layer_depth_profile(base_sd, stud_sd, cfg, enc, act_t, groups, args.device)
    for row in depth:
        print(
            f"  {row['keep']:10s} | lone={row['lone']:.3f} pair_h={row['pair_h']:.3f} diag={row['diag_pair']:.3f} "
            f"| core={row['triple_core']:.3f} end_h={row['triple_end_h']:.3f} end_v={row['triple_end_v']:.3f}",
            flush=True,
        )

    out = {
        "evolve_json": args.evolve_json,
        "student_ckpt": args.student_ckpt,
        "teacher_genome": gene_list,
        "teacher_gene_ablation": t_abl,
        "counterfactual_matrix": cf_res,
        "real_disagreements": dis,
        "layer_depth": depth,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Done in {out['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
