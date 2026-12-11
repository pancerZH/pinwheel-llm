"""Stage 23 mechanistic anatomy (pure CPU): where does the newly born 2D "swarm" concept live?

Compares the Epoch-0 paramecium base (`ckpt/19a-evo-v3-bidir-500k-replay.pt`) against the
zero-gene sleep-consolidated Epoch-1 base (`runs/evo23/consolidated_swarm_clean.pt`):
  1. Weight-space ΔW scan (embedding tokens, blocks, attn vs MLP, per-head norms, effective ranks).
  2. Paired counterfactual single-step probes (lone B vs horiz ±1 BB vs vert ±10 BB vs diag ±9/±11 BB),
     plus in-distribution real sandbox frames from swarm_forage.
  3. Block-level and sub-module (emb / attn / mlp) leave-one-out & cumulative causal ablations.
  4. Per-head causal ablations and attention-pattern Δ measurements on ±1, ±10, ±9/±11 neighbors.
  5. Residual-stream concept geometry: does the consolidated circuit dynamically rewrite lone B -> '*'
     and orthogonal-swarm B -> '^' along the innate food-vs-spike axis?

Run strictly on CPU so GPU workloads are completely untouched:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/evo_23_anatomy.py \
      --out runs/evo23/anatomy_swarm_clean.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig, apply_rope

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_23_genome as g23  # noqa: E402
import evo_23_run as r23  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Counterfactual & Real-World Probe Datasets
# ---------------------------------------------------------------------------

DIRS = (
    ("U", -1, 0, evo.ACTIONS.index("U")),
    ("D", 1, 0, evo.ACTIONS.index("D")),
    ("L", 0, -1, evo.ACTIONS.index("L")),
    ("R", 0, 1, evo.ACTIONS.index("R")),
)
C = evo.VIEW_RADIUS  # 4


def _ortho_neighbors(r: int, c: int) -> list[tuple[int, int]]:
    return [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < 9 and 0 <= c + dc < 9]


def _diag_neighbors(r: int, c: int) -> list[tuple[int, int]]:
    return [(r + dr, c + dc) for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)) if 0 <= r + dr < 9 and 0 <= c + dc < 9]


def build_paired_counterfactuals(n_per_group: int = 128, seed: int = 2026) -> dict:
    """Build strictly paired views where a target 'B' sits 1 step ahead of center (4,4).

    Groups:
      - lone  : target B has NO adjacent B anywhere in its 8-neighborhood
      - horiz : exact same grid + one partner B at (tr, tc ± 1) [row offset ±1]
      - vert  : exact same grid + one partner B at (tr ± 1, tc) [col offset ±10]
      - diag  : exact same grid + one partner B at (tr ± 1, tc ± 1) [diagonal; NOT a swarm under ortho rules]
      - star  : exact same grid with target B replaced by '*' (innate food reference)
      - spike : exact same grid with target B replaced by '^' (innate spike reference)
    """
    rng = np.random.default_rng(seed)
    groups = {k: {"views": [], "headings": [], "act_idx": [], "target_rc": [], "partner_rc": []}
              for k in ("lone", "horiz", "vert", "diag", "star", "spike")}

    for i in range(n_per_group):
        d_name, dr, dc, a_idx = DIRS[i % 4]
        tr, tc = C + dr, C + dc  # 1 step from center (4,4)
        # Keep center and target 3x3 clear of accidental B; scatter light realistic walls/spikes on outer ring
        base_grid = np.full((9, 9), evo.EMPTY, dtype="<U1")
        for r in range(9):
            for c in range(9):
                if abs(r - C) <= 1 and abs(c - C) <= 1:
                    continue
                if abs(r - tr) <= 1 and abs(c - tc) <= 1:
                    continue
                u = float(rng.random())
                if u < 0.06:
                    base_grid[r, c] = evo.WALL
                elif u < 0.08:
                    base_grid[r, c] = evo.SPIKE
                elif u < 0.10:
                    base_grid[r, c] = evo.NARROW
        # Choose valid horizontal, vertical, diagonal partner slots (never on center (4,4))
        h_cands = [(tr, tc - 1), (tr, tc + 1)]
        h_cands = [p for p in h_cands if p != (C, C) and 0 <= p[0] < 9 and 0 <= p[1] < 9]
        v_cands = [(tr - 1, tc), (tr + 1, tc)]
        v_cands = [p for p in v_cands if p != (C, C) and 0 <= p[0] < 9 and 0 <= p[1] < 9]
        d_cands = [p for p in _diag_neighbors(tr, tc) if p != (C, C)]
        hp = h_cands[int(rng.integers(len(h_cands)))]
        vp = v_cands[int(rng.integers(len(v_cands)))]
        dp = d_cands[int(rng.integers(len(d_cands)))]
        heading = evo.HEADINGS[int(rng.integers(4))]

        g_lone = base_grid.copy()
        g_lone[tr, tc] = evo.BEETLE
        g_horiz = g_lone.copy()
        g_horiz[hp] = evo.BEETLE
        g_vert = g_lone.copy()
        g_vert[vp] = evo.BEETLE
        g_diag = g_lone.copy()
        g_diag[dp] = evo.BEETLE
        g_star = base_grid.copy()
        g_star[tr, tc] = evo.FOOD
        g_spike = base_grid.copy()
        g_spike[tr, tc] = evo.SPIKE

        for k, g, prc in (
            ("lone", g_lone, None),
            ("horiz", g_horiz, hp),
            ("vert", g_vert, vp),
            ("diag", g_diag, dp),
            ("star", g_star, None),
            ("spike", g_spike, None),
        ):
            groups[k]["views"].append(g)
            groups[k]["headings"].append(heading)
            groups[k]["act_idx"].append(a_idx)
            groups[k]["target_rc"].append((tr, tc))
            groups[k]["partner_rc"].append(prc)
    return groups


def collect_real_swarm_frames(n_per_cat: int = 80, seed: int = 777) -> dict:
    """Collect real in-distribution swarm_forage frames with an adjacent B (lone / horiz-only / vert-only)."""
    rules = r23.NICHES["swarm_forage"]
    rng = np.random.default_rng(seed)
    cats = {k: {"views": [], "headings": [], "act_idx": []} for k in ("real_lone", "real_horiz_only", "real_vert_only")}
    w_idx = 0
    while any(len(v["views"]) < n_per_cat for v in cats.values()) and w_idx < 400:
        w = evo.random_world(np.random.default_rng(seed + w_idx * 31), rules)
        w_idx += 1
        for _ in range(50):
            if not w.alive:
                break
            v = w.observe()
            # Check each 4-adjacent neighbor for a beetle
            for _, dr, dc, a_idx in DIRS:
                tr, tc = C + dr, C + dc
                if v[tr, tc] != evo.BEETLE:
                    continue
                has_h = (tc > 0 and v[tr, tc - 1] == evo.BEETLE) or (tc < 8 and v[tr, tc + 1] == evo.BEETLE)
                has_v = (tr > 0 and v[tr - 1, tc] == evo.BEETLE) or (tr < 8 and v[tr + 1, tc] == evo.BEETLE)
                if not has_h and not has_v:
                    cat = "real_lone"
                elif has_h and not has_v:
                    cat = "real_horiz_only"
                elif has_v and not has_h:
                    cat = "real_vert_only"
                else:
                    continue
                if len(cats[cat]["views"]) < n_per_cat:
                    cats[cat]["views"].append(v.copy())
                    cats[cat]["headings"].append(w.heading)
                    cats[cat]["act_idx"].append(a_idx)
                    break
            # Random non-wall step to explore natural states
            valid = [a for a, (dr2, dc2) in evo.ACTION_DELTAS.items()
                     if a != "S" and v[C + dr2, C + dc2] not in (evo.WALL, evo.SPIKE)]
            act = valid[int(rng.integers(len(valid)))] if valid else "S"
            w.step(act)
    return cats


# ---------------------------------------------------------------------------
# 2. Fast CPU Forward & Metrics
# ---------------------------------------------------------------------------


@torch.inference_mode()
def step_metrics(model: GPT, x: torch.Tensor, act_t: torch.Tensor, target_act_idx: list[int], bs: int = 64) -> dict:
    """Mean P(step onto target), mean logit margin, and argmax-choose rate."""
    ps, margins, chosen = [], [], []
    t_idx = torch.tensor(target_act_idx, dtype=torch.long)
    for k in range(0, len(x), bs):
        xb = x[k : k + bs]
        lo = model(xb, last=True)[:, 0, :][:, act_t].float()
        prob = F.softmax(lo, dim=-1)
        sub_i = t_idx[k : k + bs]
        rows = torch.arange(len(xb))
        p_t = prob[rows, sub_i]
        lo_t = lo[rows, sub_i]
        mask = torch.ones_like(lo, dtype=torch.bool)
        mask[rows, sub_i] = False
        best_other = lo.masked_fill(~mask, -1e9).max(dim=-1).values
        ps.append(p_t)
        margins.append(lo_t - best_other)
        chosen.append((lo.argmax(dim=-1) == sub_i).float())
    return {
        "p_target": round(float(torch.cat(ps).mean()), 4),
        "logit_margin": round(float(torch.cat(margins).mean()), 3),
        "argmax_rate": round(float(torch.cat(chosen).mean()), 4),
    }


def eval_all_groups(model: GPT, encoded: dict[str, tuple[torch.Tensor, list[int]]], act_t: torch.Tensor) -> dict:
    out = {}
    for k, (x, a_idx) in encoded.items():
        if len(x) > 0:
            out[k] = step_metrics(model, x, act_t, a_idx)
    if "lone" in out and "horiz" in out and "vert" in out:
        out["gap_horiz"] = round(out["lone"]["p_target"] - out["horiz"]["p_target"], 4)
        out["gap_vert"] = round(out["lone"]["p_target"] - out["vert"]["p_target"], 4)
        out["gap_diag"] = round(out["lone"]["p_target"] - out["diag"]["p_target"], 4)
        out["gap_min_hv"] = round(min(out["gap_horiz"], out["gap_vert"]), 4)
    if "real_lone" in out and "real_horiz_only" in out and "real_vert_only" in out:
        out["real_gap_horiz"] = round(out["real_lone"]["p_target"] - out["real_horiz_only"]["p_target"], 4)
        out["real_gap_vert"] = round(out["real_lone"]["p_target"] - out["real_vert_only"]["p_target"], 4)
    return out


# ---------------------------------------------------------------------------
# 3. Weight-Space ΔW Scan
# ---------------------------------------------------------------------------


def weight_space_scan(base_sd: dict, cons_sd: dict, cfg: dict, enc: g23.FastViewEncoder) -> dict:
    n_layer = cfg["n_layer"]
    n_head = cfg["n_head"]
    n_kv = cfg["n_kv_head"]
    hd = cfg.get("head_dim") or cfg["d_model"] // n_head

    # 1. Token embedding changes for every alphabet symbol
    e_base = base_sd["tok_emb.weight"].float()
    e_cons = cons_sd["tok_emb.weight"].float()
    de = e_cons - e_base
    emb_rel_total = float(de.norm() / e_base.norm().clamp_min(1e-12))
    sym_emb = {}
    t_star = enc.sym_to_tid[evo.FOOD]
    t_spike = enc.sym_to_tid[evo.SPIKE]
    for s in evo.ALPHABET:
        tid = enc.sym_to_tid[s]
        vb, vc = e_base[tid], e_cons[tid]
        sym_emb[s] = {
            "rel_delta": round(float((vc - vb).norm() / vb.norm().clamp_min(1e-12)), 4),
            "cos_star_base": round(float(F.cosine_similarity(vb[None], e_base[t_star][None])), 4),
            "cos_star_cons": round(float(F.cosine_similarity(vc[None], e_cons[t_star][None])), 4),
            "cos_spike_base": round(float(F.cosine_similarity(vb[None], e_base[t_spike][None])), 4),
            "cos_spike_cons": round(float(F.cosine_similarity(vc[None], e_cons[t_spike][None])), 4),
        }

    # 2. Per-block attn vs mlp norms and per-head norms
    blocks = []
    head_norms = []
    for b in range(n_layer):
        attn_d2 = attn_b2 = mlp_d2 = mlp_b2 = 0.0
        for name, wb in base_sd.items():
            if not name.startswith(f"blocks.{b}."):
                continue
            wc = cons_sd[name].float()
            wb_f = wb.float()
            d2 = float((wc - wb_f).pow(2).sum())
            b2 = float(wb_f.pow(2).sum())
            if ".attn." in name:
                attn_d2 += d2
                attn_b2 += b2
            elif ".mlp." in name:
                mlp_d2 += d2
                mlp_b2 += b2
        blocks.append({
            "block": b,
            "attn_rel": round(math.sqrt(attn_d2 / max(attn_b2, 1e-12)), 4),
            "mlp_rel": round(math.sqrt(mlp_d2 / max(mlp_b2, 1e-12)), 4),
            "attn_norm": round(math.sqrt(attn_d2), 3),
            "mlp_norm": round(math.sqrt(mlp_d2), 3),
        })

        dwq = (cons_sd[f"blocks.{b}.attn.wq.weight"].float() - base_sd[f"blocks.{b}.attn.wq.weight"].float()).view(n_head, hd, -1)
        bwq = base_sd[f"blocks.{b}.attn.wq.weight"].float().view(n_head, hd, -1)
        dwo = (cons_sd[f"blocks.{b}.attn.wo.weight"].float() - base_sd[f"blocks.{b}.attn.wo.weight"].float()).view(-1, n_head, hd)
        bwo = base_sd[f"blocks.{b}.attn.wo.weight"].float().view(-1, n_head, hd)
        dwk = (cons_sd[f"blocks.{b}.attn.wk.weight"].float() - base_sd[f"blocks.{b}.attn.wk.weight"].float()).view(n_kv, hd, -1)
        bwk = base_sd[f"blocks.{b}.attn.wk.weight"].float().view(n_kv, hd, -1)
        dwv = (cons_sd[f"blocks.{b}.attn.wv.weight"].float() - base_sd[f"blocks.{b}.attn.wv.weight"].float()).view(n_kv, hd, -1)
        bwv = base_sd[f"blocks.{b}.attn.wv.weight"].float().view(n_kv, hd, -1)
        for h in range(n_head):
            kv = h // (n_head // n_kv)
            head_norms.append({
                "block": b,
                "head": h,
                "kv": kv,
                "wq_rel": round(float(dwq[h].norm() / bwq[h].norm().clamp_min(1e-12)), 4),
                "wo_rel": round(float(dwo[:, h, :].norm() / bwo[:, h, :].norm().clamp_min(1e-12)), 4),
                "wk_rel": round(float(dwk[kv].norm() / bwk[kv].norm().clamp_min(1e-12)), 4),
                "wv_rel": round(float(dwv[kv].norm() / bwv[kv].norm().clamp_min(1e-12)), 4),
            })

    return {
        "emb_rel_total": round(emb_rel_total, 5),
        "symbol_embeddings": sym_emb,
        "blocks": blocks,
        "top_heads_by_wo_rel": sorted(head_norms, key=lambda x: x["wo_rel"], reverse=True)[:15],
        "top_heads_by_wq_rel": sorted(head_norms, key=lambda x: x["wq_rel"], reverse=True)[:15],
    }


# ---------------------------------------------------------------------------
# 4. Attention Pattern & Residual Stream Extractor (Pure CPU)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def trace_attention_and_resid(model: GPT, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run forward pass through GPT returning:
      - attn_weights[b]: (B, n_head, T, T) attention weights for each block b
      - resid_after[b]:  (B, T, d_model) residual stream leaving block b (index 0 = after tok_emb, 1..L = after b0..b_{L-1})
    """
    B, T = x.shape
    prefix = model.prefix_lengths(x)
    cos = model.cos[:T] if model.cos is not None else None
    sin = model.sin[:T] if model.sin is not None else None
    h = model.tok_emb(x)
    if model.pos_emb is not None:
        h = h + model.pos_emb(torch.arange(T, device=x.device))

    resid_after = [h.clone()]
    attn_weights = []

    qp = torch.arange(T, device=x.device)[:, None]
    kp = torch.arange(T, device=x.device)
    if prefix is not None:
        inside = prefix[:, None, None, None]
        mask = (kp <= qp) | ((kp < inside) & (qp < inside))  # (B, 1, T, T)
    else:
        mask = (kp <= qp)[None, None, :, :]

    for blk in model.blocks:
        att = blk.attn
        xn = blk.attn_norm(h)
        q = att.wq(xn).view(B, T, att.n_head, att.head_dim).transpose(1, 2)
        k = att.wk(xn).view(B, T, att.n_kv_head, att.head_dim).transpose(1, 2)
        v = att.wv(xn).view(B, T, att.n_kv_head, att.head_dim).transpose(1, 2)
        if att.q_norm is not None:
            q, k = att.q_norm(q), att.k_norm(k)
        if cos is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = att.n_head // att.n_kv_head
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(att.head_dim)
        scores = scores.masked_fill(~mask, -1e9)
        aw = F.softmax(scores, dim=-1)  # (B, H, T, T)
        attn_weights.append(aw.cpu())
        y = torch.matmul(aw, v_rep)
        h = h + att.wo(y.transpose(1, 2).reshape(B, T, -1))
        h = h + blk.mlp(blk.mlp_norm(h))
        resid_after.append(h.clone())
    return attn_weights, resid_after


def analyze_attention_deltas(
    base_model: GPT,
    cons_model: GPT,
    enc: g23.FastViewEncoder,
    paired: dict,
    n_sample: int = 64,
) -> dict:
    """Measure how much every (block, head) attends from target B to its horiz(±1), vert(±10), and diag partner."""
    gpos = enc.grid_positions  # (81,)

    def _att_to_partner(model: GPT, group_key: str) -> np.ndarray:
        views = paired[group_key]["views"][:n_sample]
        heads = paired[group_key]["headings"][:n_sample]
        x = enc.encode_batch(views, heads)
        aws, _ = trace_attention_and_resid(model, x)
        n_layer = len(aws)
        n_head = aws[0].shape[1]
        vals = np.zeros((n_layer, n_head), dtype=np.float64)
        for i in range(n_sample):
            tr, tc = paired[group_key]["target_rc"][i]
            pr, pc = paired[group_key]["partner_rc"][i]
            q_pos = int(gpos[tr * 9 + tc])
            k_pos = int(gpos[pr * 9 + pc])
            for b in range(n_layer):
                vals[b] += aws[b][i, :, q_pos, k_pos].numpy()
        return vals / n_sample

    def _att_to_empty_slot(model: GPT, ref_group_key: str) -> np.ndarray:
        """Baseline attention on `lone` views from target B to the SAME relative slot when it is EMPTY '+'."""
        views = paired["lone"]["views"][:n_sample]
        heads = paired["lone"]["headings"][:n_sample]
        x = enc.encode_batch(views, heads)
        aws, _ = trace_attention_and_resid(model, x)
        n_layer = len(aws)
        n_head = aws[0].shape[1]
        vals = np.zeros((n_layer, n_head), dtype=np.float64)
        for i in range(n_sample):
            tr, tc = paired["lone"]["target_rc"][i]
            pr, pc = paired[ref_group_key]["partner_rc"][i]
            q_pos = int(gpos[tr * 9 + tc])
            k_pos = int(gpos[pr * 9 + pc])
            for b in range(n_layer):
                vals[b] += aws[b][i, :, q_pos, k_pos].numpy()
        return vals / n_sample

    # Attention from target B to partner B (horiz ±1, vert ±10, diag ±9/11) and to empty at same slot
    ah_base, ah_cons = _att_to_partner(base_model, "horiz"), _att_to_partner(cons_model, "horiz")
    av_base, av_cons = _att_to_partner(base_model, "vert"), _att_to_partner(cons_model, "vert")
    ad_base, ad_cons = _att_to_partner(base_model, "diag"), _att_to_partner(cons_model, "diag")
    eh_cons = _att_to_empty_slot(cons_model, "horiz")
    ev_cons = _att_to_empty_slot(cons_model, "vert")

    rows = []
    for b in range(ah_cons.shape[0]):
        for h in range(ah_cons.shape[1]):
            rows.append({
                "block": b,
                "head": h,
                "horiz_base": round(float(ah_base[b, h]), 4),
                "horiz_cons": round(float(ah_cons[b, h]), 4),
                "horiz_delta": round(float(ah_cons[b, h] - ah_base[b, h]), 4),
                "horiz_selectivity": round(float(ah_cons[b, h] - eh_cons[b, h]), 4),
                "vert_base": round(float(av_base[b, h]), 4),
                "vert_cons": round(float(av_cons[b, h]), 4),
                "vert_delta": round(float(av_cons[b, h] - av_base[b, h]), 4),
                "vert_selectivity": round(float(av_cons[b, h] - ev_cons[b, h]), 4),
                "diag_cons": round(float(ad_cons[b, h]), 4),
                "diag_delta": round(float(ad_cons[b, h] - ad_base[b, h]), 4),
            })

    return {
        "top_vert_delta_heads": sorted(rows, key=lambda r: r["vert_delta"], reverse=True)[:12],
        "top_horiz_delta_heads": sorted(rows, key=lambda r: r["horiz_delta"], reverse=True)[:12],
        "top_ortho_selective_heads": sorted(
            rows, key=lambda r: min(r["horiz_selectivity"], r["vert_selectivity"]), reverse=True
        )[:12],
    }


def analyze_residual_geometry(
    base_model: GPT,
    cons_model: GPT,
    enc: g23.FastViewEncoder,
    paired: dict,
    n_sample: int = 64,
) -> list[dict]:
    """Project target-cell residual vectors onto the innate food('*') - spike('^') concept axis at every layer."""
    gpos = enc.grid_positions

    def _collect_target_resids(model: GPT, group_key: str) -> list[torch.Tensor]:
        x = enc.encode_batch(paired[group_key]["views"][:n_sample], paired[group_key]["headings"][:n_sample])
        _, resids = trace_attention_and_resid(model, x)
        # Extract residual at target cell (tr, tc) for each sample
        pos_list = [int(gpos[r * 9 + c]) for r, c in paired[group_key]["target_rc"][:n_sample]]
        idx = torch.tensor(pos_list, dtype=torch.long)
        rows = torch.arange(n_sample)
        return [r[rows, idx, :] for r in resids]  # list of (n_sample, d_model), len = n_layer + 1

    r_star_base = _collect_target_resids(base_model, "star")
    r_spike_base = _collect_target_resids(base_model, "spike")
    r_lone_base = _collect_target_resids(base_model, "lone")

    r_lone_cons = _collect_target_resids(cons_model, "lone")
    r_horiz_cons = _collect_target_resids(cons_model, "horiz")
    r_vert_cons = _collect_target_resids(cons_model, "vert")
    r_diag_cons = _collect_target_resids(cons_model, "diag")

    layers = []
    for li in range(len(r_star_base)):
        mu_star = r_star_base[li].mean(0)
        mu_spike = r_spike_base[li].mean(0)
        axis = mu_star - mu_spike
        axis_norm = float(axis.norm().clamp_min(1e-8))
        u = axis / axis_norm
        mid = 0.5 * (mu_star + mu_spike)

        def _proj(vec_batch: torch.Tensor) -> float:
            # Normalized score: +1.0 = innate '*' mean, -1.0 = innate '^' mean
            return round(float(((vec_batch - mid) @ u).mean() / (0.5 * axis_norm)), 3)

        layers.append({
            "layer": "emb" if li == 0 else f"b{li - 1}",
            "base_lone_B": _proj(r_lone_base[li]),
            "cons_lone_B": _proj(r_lone_cons[li]),
            "cons_diag_B": _proj(r_diag_cons[li]),
            "cons_horiz_B": _proj(r_horiz_cons[li]),
            "cons_vert_B": _proj(r_vert_cons[li]),
        })
    return layers


# ---------------------------------------------------------------------------
# 5. Causal Ablations (Blocks, Attn vs MLP, Cumulative, Per-Head)
# ---------------------------------------------------------------------------


def make_hybrid_model(base_sd: dict, cons_sd: dict, cfg: dict, predicate) -> GPT:
    """Build a GPT taking cons_sd where predicate(param_name) is True, else base_sd."""
    sd = {k: (cons_sd[k] if predicate(k) else base_sd[k]) for k in base_sd}
    m = GPT(GPTConfig(**cfg))
    m.load_state_dict(sd)
    return m.float().eval()


def ablate_single_head(
    base_sd: dict,
    cons_sd: dict,
    cfg: dict,
    block: int,
    head: int,
    revert_kv: bool = True,
) -> GPT:
    """Start from full cons_sd, revert ONLY (block, head) back to base_sd."""
    n_head = cfg["n_head"]
    n_kv = cfg["n_kv_head"]
    hd = cfg.get("head_dim") or cfg["d_model"] // n_head
    kv = head // (n_head // n_kv)

    sd = {k: v.clone() for k, v in cons_sd.items()}
    # Revert Q rows [head*hd : (head+1)*hd] and O cols [head*hd : (head+1)*hd]
    k_q = f"blocks.{block}.attn.wq.weight"
    k_o = f"blocks.{block}.attn.wo.weight"
    sd[k_q][head * hd : (head + 1) * hd] = base_sd[k_q][head * hd : (head + 1) * hd]
    sd[k_o][:, head * hd : (head + 1) * hd] = base_sd[k_o][:, head * hd : (head + 1) * hd]
    if revert_kv:
        k_k = f"blocks.{block}.attn.wk.weight"
        k_v = f"blocks.{block}.attn.wv.weight"
        sd[k_k][kv * hd : (kv + 1) * hd] = base_sd[k_k][kv * hd : (kv + 1) * hd]
        sd[k_v][kv * hd : (kv + 1) * hd] = base_sd[k_v][kv * hd : (kv + 1) * hd]
    m = GPT(GPTConfig(**cfg))
    m.load_state_dict(sd)
    return m.float().eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--cons_ckpt", default="runs/evo23/consolidated_swarm_clean.pt")
    ap.add_argument("--n_paired", type=int, default=128)
    ap.add_argument("--n_real", type=int, default=64)
    ap.add_argument("--out", default="runs/evo23/anatomy_swarm_clean.json")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(16, torch.get_num_threads()))
    print(f"=== Stage 23 Pure-CPU Anatomy | threads={torch.get_num_threads()} ===", flush=True)

    base_model, base_sd, cfg, tok, act_ids, _ = g23.load_base_model(args.base_ckpt, device="cpu", dtype=torch.float32)
    cons_model, cons_sd, _, _, _, _ = g23.load_base_model(args.cons_ckpt, device="cpu", dtype=torch.float32)
    enc = g23.FastViewEncoder(tok)
    act_t = torch.tensor(act_ids, dtype=torch.long)

    # 1. Weight scan
    print("[1/5] Weight-space ΔW scan...", flush=True)
    w_scan = weight_space_scan(base_sd, cons_sd, cfg, enc)
    print(f"  tok_emb rel ΔW = {w_scan['emb_rel_total']} | B emb: {w_scan['symbol_embeddings'][evo.BEETLE]}", flush=True)
    for row in w_scan["blocks"]:
        print(f"  b{row['block']}: attn_rel={row['attn_rel']:.4f} (||{row['attn_norm']:.2f}||) | mlp_rel={row['mlp_rel']:.4f} (||{row['mlp_norm']:.2f}||)", flush=True)

    # 2. Build counterfactual + real frames and encode once
    print("[2/5] Evaluating base vs consolidated on paired counterfactuals & real swarm_forage frames...", flush=True)
    paired = build_paired_counterfactuals(n_per_group=args.n_paired, seed=2026)
    real_cats = collect_real_swarm_frames(n_per_cat=args.n_real, seed=777)
    encoded: dict[str, tuple[torch.Tensor, list[int]]] = {}
    for k in ("lone", "horiz", "vert", "diag", "star", "spike"):
        encoded[k] = (enc.encode_batch(paired[k]["views"], paired[k]["headings"]), paired[k]["act_idx"])
    for k in ("real_lone", "real_horiz_only", "real_vert_only"):
        if real_cats[k]["views"]:
            encoded[k] = (enc.encode_batch(real_cats[k]["views"], real_cats[k]["headings"]), real_cats[k]["act_idx"])

    base_eval = eval_all_groups(base_model, encoded, act_t)
    cons_eval = eval_all_groups(cons_model, encoded, act_t)
    print(f"  BASE: lone={base_eval['lone']['p_target']} horiz={base_eval['horiz']['p_target']} vert={base_eval['vert']['p_target']} diag={base_eval['diag']['p_target']} | real lone/h/v={base_eval['real_lone']['p_target']}/{base_eval['real_horiz_only']['p_target']}/{base_eval['real_vert_only']['p_target']}", flush=True)
    print(f"  CONS: lone={cons_eval['lone']['p_target']} horiz={cons_eval['horiz']['p_target']} vert={cons_eval['vert']['p_target']} diag={cons_eval['diag']['p_target']} (gap_h={cons_eval['gap_horiz']}, gap_v={cons_eval['gap_vert']}, gap_diag={cons_eval['gap_diag']}) | real lone/h/v={cons_eval['real_lone']['p_target']}/{cons_eval['real_horiz_only']['p_target']}/{cons_eval['real_vert_only']['p_target']}", flush=True)

    # Fast subset for ablations (lone, horiz, vert, diag)
    abl_enc = {k: encoded[k] for k in ("lone", "horiz", "vert", "diag")}

    # 3. Block & sub-module causal ablations
    print("[3/5] Block & sub-module (emb / attn / mlp) causal ablations...", flush=True)
    n_layer = cfg["n_layer"]
    drop_block = []
    # Drop embedding only
    m_no_emb = make_hybrid_model(base_sd, cons_sd, cfg, lambda k: not k.startswith("tok_emb"))
    drop_emb = eval_all_groups(m_no_emb, abl_enc, act_t)
    print(f"  drop tok_emb  : lone={drop_emb['lone']['p_target']} h={drop_emb['horiz']['p_target']} v={drop_emb['vert']['p_target']} diag={drop_emb['diag']['p_target']} | gap_h={drop_emb['gap_horiz']} gap_v={drop_emb['gap_vert']}", flush=True)

    for b in range(n_layer):
        m_blk = make_hybrid_model(base_sd, cons_sd, cfg, lambda k, b=b: not k.startswith(f"blocks.{b}."))
        r_blk = eval_all_groups(m_blk, abl_enc, act_t)
        m_att = make_hybrid_model(base_sd, cons_sd, cfg, lambda k, b=b: not k.startswith(f"blocks.{b}.attn"))
        r_att = eval_all_groups(m_att, abl_enc, act_t)
        m_mlp = make_hybrid_model(base_sd, cons_sd, cfg, lambda k, b=b: not k.startswith(f"blocks.{b}.mlp"))
        r_mlp = eval_all_groups(m_mlp, abl_enc, act_t)
        drop_block.append({"block": b, "drop_block": r_blk, "drop_attn": r_att, "drop_mlp": r_mlp})
        print(
            f"  drop b{b}: FULL gap_h={r_blk['gap_horiz']:+.3f} gap_v={r_blk['gap_vert']:+.3f} (lone={r_blk['lone']['p_target']:.3f}, h={r_blk['horiz']['p_target']:.3f}, v={r_blk['vert']['p_target']:.3f}) "
            f"| -attn ({r_att['gap_horiz']:+.3f}/{r_att['gap_vert']:+.3f}) | -mlp ({r_mlp['gap_horiz']:+.3f}/{r_mlp['gap_vert']:+.3f})",
            flush=True,
        )

    # Cumulative keep: emb + b0..bk
    cum_keep = []
    for k_end in range(-1, n_layer):
        if k_end == -1:
            pred = lambda name: name.startswith("tok_emb")
            label = "emb_only"
        else:
            pred = lambda name, ke=k_end: name.startswith("tok_emb") or any(name.startswith(f"blocks.{i}.") for i in range(ke + 1))
            label = f"emb+b0..b{k_end}"
        m_cum = make_hybrid_model(base_sd, cons_sd, cfg, pred)
        rc = eval_all_groups(m_cum, abl_enc, act_t)
        cum_keep.append({"keep": label, **rc})
        print(f"  keep {label:10s}: lone={rc['lone']['p_target']:.3f} h={rc['horiz']['p_target']:.3f} v={rc['vert']['p_target']:.3f} diag={rc['diag']['p_target']:.3f} | gap_h={rc['gap_horiz']:+.3f} gap_v={rc['gap_vert']:+.3f}", flush=True)

    # 4. Per-head causal ablations on top-impact blocks + attention pattern Δ across all 100 heads
    print("[4/5] Per-head causal ablations & 100-head attention pattern Δ...", flush=True)
    # Pick top 4 blocks where dropping attn hurts gap_min_hv the most
    base_gap_min = cons_eval["gap_min_hv"]
    ranked_attn_blocks = sorted(
        range(n_layer),
        key=lambda b: base_gap_min - drop_block[b]["drop_attn"]["gap_min_hv"],
        reverse=True,
    )[:4]
    print(f"  Top-4 causal attention blocks: {ranked_attn_blocks}", flush=True)

    head_ablations = []
    for b in ranked_attn_blocks:
        for h in range(cfg["n_head"]):
            m_qh = ablate_single_head(base_sd, cons_sd, cfg, b, h, revert_kv=False)
            r_qh = eval_all_groups(m_qh, abl_enc, act_t)
            m_qkv = ablate_single_head(base_sd, cons_sd, cfg, b, h, revert_kv=True)
            r_qkv = eval_all_groups(m_qkv, abl_enc, act_t)
            head_ablations.append({
                "block": b,
                "head": h,
                "kv": h // (cfg["n_head"] // cfg["n_kv_head"]),
                "drop_qo_gap_h": r_qh["gap_horiz"],
                "drop_qo_gap_v": r_qh["gap_vert"],
                "drop_qo_lone": r_qh["lone"]["p_target"],
                "drop_qkv_gap_h": r_qkv["gap_horiz"],
                "drop_qkv_gap_v": r_qkv["gap_vert"],
                "drop_qkv_lone": r_qkv["lone"]["p_target"],
                "hurt_qo": round(base_gap_min - r_qh["gap_min_hv"], 4),
                "hurt_qkv": round(base_gap_min - r_qkv["gap_min_hv"], 4),
            })
    head_ablations.sort(key=lambda r: max(r["hurt_qo"], r["hurt_qkv"]), reverse=True)
    for row in head_ablations[:10]:
        print(
            f"  ablate b{row['block']}.h{row['head']} (kv{row['kv']}): "
            f"-QO gap_h/v={row['drop_qo_gap_h']:.3f}/{row['drop_qo_gap_v']:.3f} (hurt={row['hurt_qo']:+.3f}) | "
            f"-QKV gap_h/v={row['drop_qkv_gap_h']:.3f}/{row['drop_qkv_gap_v']:.3f} (hurt={row['hurt_qkv']:+.3f})",
            flush=True,
        )

    attn_deltas = analyze_attention_deltas(base_model, cons_model, enc, paired, n_sample=64)
    print("  Top vertical (±10) attention Δ heads:", flush=True)
    for row in attn_deltas["top_vert_delta_heads"][:6]:
        print(
            f"    b{row['block']}.h{row['head']}: vert {row['vert_base']:.3f}->{row['vert_cons']:.3f} (Δ={row['vert_delta']:+.3f}, sel={row['vert_selectivity']:+.3f}) | "
            f"horiz {row['horiz_base']:.3f}->{row['horiz_cons']:.3f} (Δ={row['horiz_delta']:+.3f}) | diag={row['diag_cons']:.3f}",
            flush=True,
        )
    print("  Top horizontal (±1) attention Δ heads:", flush=True)
    for row in attn_deltas["top_horiz_delta_heads"][:6]:
        print(
            f"    b{row['block']}.h{row['head']}: horiz {row['horiz_base']:.3f}->{row['horiz_cons']:.3f} (Δ={row['horiz_delta']:+.3f}, sel={row['horiz_selectivity']:+.3f}) | "
            f"vert {row['vert_base']:.3f}->{row['vert_cons']:.3f} (Δ={row['vert_delta']:+.3f}) | diag={row['diag_cons']:.3f}",
            flush=True,
        )

    # 5. Residual stream concept geometry along innate '*' vs '^' axis
    print("[5/5] Residual-stream concept geometry along innate '*' (+1) vs '^' (-1) axis...", flush=True)
    geom = analyze_residual_geometry(base_model, cons_model, enc, paired, n_sample=64)
    for row in geom:
        print(
            f"  {row['layer']:3s} | base_lone={row['base_lone_B']:+.3f} | "
            f"cons_lone={row['cons_lone_B']:+.3f} cons_diag={row['cons_diag_B']:+.3f} | "
            f"cons_horiz={row['cons_horiz_B']:+.3f} cons_vert={row['cons_vert_B']:+.3f}",
            flush=True,
        )

    report = {
        "base_ckpt": args.base_ckpt,
        "cons_ckpt": args.cons_ckpt,
        "weight_scan": w_scan,
        "probe_eval": {"base": base_eval, "consolidated": cons_eval},
        "ablations": {
            "drop_emb": drop_emb,
            "drop_block": drop_block,
            "cumulative_keep": cum_keep,
            "top_causal_attn_blocks": ranked_attn_blocks,
            "per_head_ablation": head_ablations,
        },
        "attention_deltas": attn_deltas,
        "residual_geometry": geom,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"=== Done in {report['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
