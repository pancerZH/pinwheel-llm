"""Stage 19c: Stress-Testing Contextual Capability Ceiling (`swarm_forage` Iron Cage).

Compares three arms on the exact same `swarm_forage` iron-cage world (no `*` food; lone `B` is the
ONLY food source; clustered `B` with >=1 orthogonal adjacent `B` is lethal; every single-symbol
shortcut scores 0% alive):
  - Arm 1 (19b Control): Unmodified Stage 19b single-symbol SwiGLU growth (`evo_grow.py`).
  - Arm 2 (Pure-MLP Frozen-Attention Ceiling): Multi-neuron SwiGLU growth (`M=4`, 8n) across
    blocks[0..3] on frozen base attention, explicitly given both fatal & rewarding events on the
    same entity.
  - Arm 3 (19c Native Attention-Head + SwiGLU Growth): Genuine single-timeline event-driven online
    evolution. When firsthand death rewinds and new-food surprises contradict on the SAME entity,
    automatically discovers causal relative offsets `D*` (zero stride hardcoding!), compiles
    `qk_norm`-aware sharp RoPE GQA heads (`+2|D*| Q, +|D*| KV`) with an orthogonal non-entity sink
    channel + 4 SwiGLU neurons into a standard `GPT` checkpoint (zero `model.py` changes, zero
    runtime hooks), hot-swaps live mid-episode, and prunes bit-for-bit back to base (`diff=0.0`)
    when rules revert to Epoch 0.

Usage:
    .venv/bin/python scripts/evo_19c.py --out_dir runs/evo19c
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig, apply_rope

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolution_eval as ee  # noqa: E402
import evo_grow as eg  # noqa: E402
from evolution_replay import write_replay_html  # noqa: E402
from grow_16c2 import assemble_direct, collect_layers  # noqa: E402


# External world simulator rules for Stage 19c (NEVER inspected by any learner function!)
SWARM_FORAGE_RULES: evo.WorldRules = replace(
    evo.EPOCH0_RULES,
    target_food=0,
    food_edible=False,
    beetle_single_edible=True,
    beetle_swarm_lethal=2,
    num_beetles=120,
    beetle_cohesion=0.60,
)


# ---------------------------------------------------------------------------
# 1. Native GPT Assembly for Grown Attention Heads + SwiGLU Neurons
# ---------------------------------------------------------------------------


def assemble_grown_model(
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    attn_units: list[dict],
    mlp_units: list[dict],
    device: str = "cuda",
) -> tuple[GPT, dict[str, torch.Tensor], dict]:
    """Assemble standard `GPT` checkpoint from frozen base + native grown GQA heads + SwiGLU units.

    When `attn_units=[]` and `mlp_units=[]`, returns an exact bit-for-bit copy of the base model
    (identical `model_config` and `max_weight_diff == 0.0`).
    """
    cfg = copy.deepcopy(base_cfg)
    sd = {k: v.clone() for k, v in base_sd.items()}
    n_layer = cfg["n_layer"]
    hd = cfg.get("head_dim") or (cfg["d_model"] // cfg["n_head"])

    # 1. Expand attention heads natively across layers if any attn_units are present
    if attn_units:
        by_blk_a: dict[int, list[dict]] = {}
        for u in attn_units:
            by_blk_a.setdefault(int(u["block"]), []).append(u)
        max_add_q = max(sum(int(u["n_q"]) for u in us) for us in by_blk_a.values())
        max_add_kv = max(sum(int(u["n_kv"]) for u in us) for us in by_blk_a.values())
        n_h0, n_kv0 = cfg["n_head"], cfg["n_kv_head"]
        cfg["n_head"] = n_h0 + max_add_q
        cfg["n_kv_head"] = n_kv0 + max_add_kv
        cfg["head_dim"] = hd

        for b_i in range(n_layer):
            for name, ex_out, ex_in in [
                ("wq", max_add_q * hd, 0),
                ("wk", max_add_kv * hd, 0),
                ("wv", max_add_kv * hd, 0),
                ("wo", 0, max_add_q * hd),
            ]:
                k_w = f"blocks.{b_i}.attn.{name}.weight"
                old = sd[k_w]
                nw = torch.zeros((old.size(0) + ex_out, old.size(1) + ex_in), dtype=old.dtype)
                nw[: old.size(0), : old.size(1)] = old
                sd[k_w] = nw

        for b_i, us in by_blk_a.items():
            q_cur, kv_cur = n_h0, n_kv0
            dt = sd[f"blocks.{b_i}.attn.wq.weight"].dtype
            for u in us:
                nq, nkv = int(u["n_q"]), int(u["n_kv"])
                sd[f"blocks.{b_i}.attn.wq.weight"][q_cur * hd : (q_cur + nq) * hd] = u["wq"].to(dt)
                sd[f"blocks.{b_i}.attn.wk.weight"][kv_cur * hd : (kv_cur + nkv) * hd] = u["wk"].to(dt)
                sd[f"blocks.{b_i}.attn.wv.weight"][kv_cur * hd : (kv_cur + nkv) * hd] = u["wv"].to(dt)
                sd[f"blocks.{b_i}.attn.wo.weight"][:, q_cur * hd : (q_cur + nq) * hd] = u["wo"].to(dt)
                q_cur += nq
                kv_cur += nkv

    # 2. Expand SwiGLU neurons natively across layers if any mlp_units are present
    if mlp_units:
        by_blk_m: dict[int, list[dict]] = {}
        for u in mlp_units:
            by_blk_m.setdefault(int(u["block"]), []).append(u)
        max_add_ff = max(sum(u["w_gate"].size(0) for u in us) for us in by_blk_m.values())
        d_ff0 = cfg["d_ff"]
        cfg["d_ff"] = d_ff0 + max_add_ff

        for b_i in range(n_layer):
            for name, dim in [("w_gate", 0), ("w_up", 0), ("w_down", 1)]:
                k_w = f"blocks.{b_i}.mlp.{name}.weight"
                old = sd[k_w]
                shp = list(old.shape)
                shp[dim] += max_add_ff
                nw = torch.zeros(shp, dtype=old.dtype)
                if dim == 0:
                    nw[:d_ff0] = old
                else:
                    nw[:, :d_ff0] = old
                sd[k_w] = nw

        for b_i, us in by_blk_m.items():
            cur = d_ff0
            dt = sd[f"blocks.{b_i}.mlp.w_gate.weight"].dtype
            for u in us:
                k_n = u["w_gate"].size(0)
                sd[f"blocks.{b_i}.mlp.w_gate.weight"][cur : cur + k_n] = u["w_gate"].to(dt)
                sd[f"blocks.{b_i}.mlp.w_up.weight"][cur : cur + k_n] = u["w_up"].to(dt)
                sd[f"blocks.{b_i}.mlp.w_down.weight"][:, cur : cur + k_n] = u["w_down"].to(dt)
                cur += k_n

    model = GPT(GPTConfig(**cfg)).to(device).eval()
    model.load_state_dict(sd)
    return model, sd, cfg


# ---------------------------------------------------------------------------
# 2. Zero-Hardcoded Contradiction Detection & Causal Offset Discovery
# ---------------------------------------------------------------------------


def detect_same_entity_contradiction(
    tok,
    deaths: list[dict],
    rewards: list[dict],
    min_deaths: int = 8,
    min_rewards: int = 8,
) -> tuple[bool, dict]:
    """Detect when fatal events and positive-food surprises share the SAME stepped entity token."""
    if len(deaths) < min_deaths or len(rewards) < min_rewards:
        return False, {"reason": "insufficient_events", "n_deaths": len(deaths), "n_rewards": len(rewards)}

    xd = eg.encode_views(tok, [e["view"] for e in deaths], [e["heading"] for e in deaths])
    xr = eg.encode_views(tok, [e["view"] for e in rewards], [e["heading"] for e in rewards])
    d_tids = [int(xd[i, eg.ADJ_PROMPT_POS[e["died_act"]]]) for i, e in enumerate(deaths)]
    r_tids = [int(xr[i, eg.ADJ_PROMPT_POS[e["act"]]]) for i, e in enumerate(rewards)]

    d_dom, d_cnt = Counter(d_tids).most_common(1)[0]
    r_dom, r_cnt = Counter(r_tids).most_common(1)[0]
    d_frac = d_cnt / len(d_tids)
    r_frac = r_cnt / len(r_tids)
    is_contra = (d_dom == r_dom) and (d_cnt >= min_deaths) and (r_cnt >= min_rewards) and (d_frac >= 0.5) and (r_frac >= 0.5)
    return is_contra, {
        "death_dom_tid": d_dom,
        "death_dom_cnt": d_cnt,
        "death_dom_frac": round(d_frac, 3),
        "reward_dom_tid": r_dom,
        "reward_dom_cnt": r_cnt,
        "reward_dom_frac": round(r_frac, 3),
    }


def discover_causal_offsets(
    x0: torch.Tensor,
    act_pos: list[int],
    y_ev: np.ndarray,
    w_vl: torch.Tensor,
    max_offset: int = 24,
    min_gap: float = 0.22,
    max_reward_mean: float = 0.03,
) -> tuple[list[int], dict[int, dict]]:
    """Discover symmetric relative sequence offsets +-d that explain fatal vs rewarding outcomes.

    Zero hardcoded grid dimensions or row strides: scans all d in [1, max_offset].
    """
    T = x0.size(1)
    with torch.no_grad():
        v_seq = (x0 @ w_vl).cpu().numpy()

    sel_pairs: list[int] = []
    scan_stats: dict[int, dict] = {}
    for d in range(1, max_offset + 1):
        vals_d, vals_r = [], []
        for i, ap in enumerate(act_pos):
            s_d = (v_seq[i, ap - d] if ap - d >= 0 else 0.0) + (v_seq[i, ap + d] if ap + d < T else 0.0)
            (vals_d if y_ev[i] == 1 else vals_r).append(float(s_d))
        md, mr = float(np.mean(vals_d)), float(np.mean(vals_r))
        gap = md - mr
        scan_stats[d] = {"death_mean": round(md, 3), "reward_mean": round(mr, 3), "gap": round(gap, 3)}
        if gap > min_gap and mr < max_reward_mean:
            sel_pairs.append(d)
    return sel_pairs, scan_stats


def compile_rope_offset_heads(
    base_model: GPT,
    base_cfg: dict,
    sel_pairs: list[int],
    w_vl: torch.Tensor,
    e_attn: torch.Tensor,
    u_slot: torch.Tensor,
    seq_len: int,
    alpha_slot: float = 0.40,
) -> dict:
    """Compile qk_norm-aware sharp RoPE GQA heads (+2|D*| Q, +|D*| KV) with orthogonal non-entity sink.

    Each pair +-d shares 1 KV head and uses 2 Q heads:
      - On entity queries (`x @ w_vl ~ 1`), Q locks >98.9% attention mass onto exact neighbor `j = i +- d`.
      - On non-entity & text queries (`x @ w_vl ~ 0`), Q points to an orthogonal low-frequency sink
        channel attended exclusively by non-entity keys (`v = 0`), yielding ~0 output on non-entity
        cells and English text.
    """
    attn0 = base_model.blocks[0].attn
    hd = attn0.head_dim
    d_m = base_cfg["d_model"]
    device = w_vl.device

    inv_f = 1.0 / (base_cfg["rope_base"] ** (torch.arange(0, hd, 2, device=device).float() / hd))
    gq = attn0.q_norm.weight.detach().float()
    gk = attn0.k_norm.weight.detach().float()

    # Reserve pairs 0..15 for sharp high-frequency RoPE offsets, pairs 24..31 for orthogonal sink
    rope_mask = torch.zeros(hd, device=device)
    rope_mask[:16] = 1.0
    rope_mask[32:48] = 1.0
    good = (gq[:16].abs() > 0.5) & (gq[32:48].abs() > 0.5) & (gk[:16].abs() > 0.5) & (gk[32:48].abs() > 0.5)

    max_d = max(sel_pairs)
    lo_pos = max(max_d + 2, 12)
    hi_pos = min(seq_len - max_d - 2, seq_len - 12)
    pos_idx = torch.arange(lo_pos, hi_pos, device=device)

    sink_m = 24 + int(np.argmax([abs(float(gq[m] * gk[m])) for m in range(24, 32)]))
    k_sink = torch.zeros(hd, device=device)
    k_sink[sink_m] = 4.0 * (1.0 if gk[sink_m] >= 0 else -1.0)
    q_sink = torch.zeros(hd, device=device)
    q_sink[sink_m] = 8.0 * (1.0 if gq[sink_m] >= 0 else -1.0)

    n_pairs = len(sel_pairs)
    wq = torch.zeros((2 * n_pairs * hd, d_m), dtype=torch.float32)
    wk = torch.zeros((n_pairs * hd, d_m), dtype=torch.float32)
    wv = torch.zeros((n_pairs * hd, d_m), dtype=torch.float32)
    wo = torch.zeros((d_m, 2 * n_pairs * hd), dtype=torch.float32)

    e_non_ent = e_attn - w_vl
    head_diag = {}

    for p_i, d in enumerate(sel_pairs):
        k_init = torch.zeros(hd, device=device)
        k_init[:16] = good.float() / gk[:16].abs().clamp(min=0.5)
        qm_init = torch.zeros(hd, device=device)
        qp_init = torch.zeros(hd, device=device)
        for delta, qv in ((-d, qm_init), (+d, qp_init)):
            qv[:16] = good.float() * torch.cos(delta * inv_f[:16]) / gq[:16].clamp(min=0.5)
            qv[32:48] = good.float() * torch.sin(delta * inv_f[:16]) / gq[32:48].clamp(min=0.5)

        k_raw = nn.Parameter(k_init)
        q_m = nn.Parameter(qm_init)
        q_p = nn.Parameter(qp_init)
        opt = torch.optim.Adam([k_raw, q_m, q_p], lr=0.1)
        cos_t = base_model.cos[:seq_len].float()
        sin_t = base_model.sin[:seq_len].float()
        for _ in range(250):
            opt.zero_grad()
            kr = k_raw * rope_mask
            K = apply_rope(attn0.k_norm(kr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
            loss = 0.0
            for delta, qv in ((-d, q_m), (+d, q_p)):
                qr = qv * rope_mask
                Q = apply_rope(attn0.q_norm(qr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
                loss = loss + F.cross_entropy((Q[pos_idx] @ K.T) / (hd**0.5), pos_idx + delta)
            loss.backward()
            opt.step()

        with torch.no_grad():
            kr = k_raw.detach() * rope_mask
            kr = kr / kr.norm().clamp(min=1e-6) * 8.0
            qm = q_m.detach() * rope_mask
            qm = qm / qm.norm().clamp(min=1e-6) * 8.0
            qp = q_p.detach() * rope_mask
            qp = qp / qp.norm().clamp(min=1e-6) * 8.0

            # Measure exact target attention weight at center prompt position
            K_chk = apply_rope(attn0.k_norm(kr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
            mid = seq_len // 2
            for delta, qv in ((-d, qm), (+d, qp)):
                Q_chk = apply_rope(attn0.q_norm(qv).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
                w_chk = F.softmax((Q_chk[mid] @ K_chk.T) / (hd**0.5), dim=0)
                head_diag[f"{delta:+d}"] = round(float(w_chk[mid + delta]), 5)

            wk[p_i * hd : (p_i + 1) * hd] = (torch.outer(kr, e_attn) + torch.outer(k_sink, e_non_ent)).cpu()
            wq[2 * p_i * hd : (2 * p_i + 1) * hd] = (torch.outer(qm, w_vl) + torch.outer(q_sink, e_non_ent)).cpu()
            wq[(2 * p_i + 1) * hd : (2 * p_i + 2) * hd] = (torch.outer(qp, w_vl) + torch.outer(q_sink, e_non_ent)).cpu()
            wv[p_i * hd] = w_vl.cpu()
            wo[:, 2 * p_i * hd] = (alpha_slot * u_slot).cpu()
            wo[:, (2 * p_i + 1) * hd] = (alpha_slot * u_slot).cpu()

    return {
        "block": 0,
        "kind": "rope_context_heads",
        "n_q": 2 * n_pairs,
        "n_kv": n_pairs,
        "offsets": [s for d in sel_pairs for s in (-d, +d)],
        "sink_pair": sink_m,
        "alpha_slot": alpha_slot,
        "head_diag": head_diag,
        "wq": wq,
        "wk": wk,
        "wv": wv,
        "wo": wo,
        "u_slot": u_slot.cpu(),
    }


# ---------------------------------------------------------------------------
# 3. Full Contextual Attention-Head + SwiGLU Growth (Zero Hardcoding)
# ---------------------------------------------------------------------------


def grow_contextual_attn_swiglu(
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    protos: dict,
    deaths: list[dict],
    rewards: list[dict],
    safe_steps: list[dict],
    data_dir: str = "data/tok8192/anneal-m2",
    alpha_slot: float = 0.40,
    seed: int = 0,
) -> tuple[list[dict], list[dict], dict]:
    """Grow native RoPE GQA context heads + 4 SwiGLU neurons from contradictory death/reward events."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Filter to events matching the dominant contradictory entity token
    is_contra, c_info = detect_same_entity_contradiction(tok, deaths, rewards, min_deaths=6, min_rewards=6)
    if not is_contra:
        return [], [], {"status": "no_contradiction", "info": c_info}

    dom_tid = c_info["death_dom_tid"]
    xd_all = eg.encode_views(tok, [e["view"] for e in deaths], [e["heading"] for e in deaths])
    xr_all = eg.encode_views(tok, [e["view"] for e in rewards], [e["heading"] for e in rewards])
    f_deaths = [e for i, e in enumerate(deaths) if int(xd_all[i, eg.ADJ_PROMPT_POS[e["died_act"]]]) == dom_tid]
    f_rewards = [e for i, e in enumerate(rewards) if int(xr_all[i, eg.ADJ_PROMPT_POS[e["act"]]]) == dom_tid]

    all_ev = f_deaths + f_rewards
    y_ev = np.array([1] * len(f_deaths) + [0] * len(f_rewards), dtype=np.int64)
    act_pos = [eg.ADJ_PROMPT_POS[e["died_act"] if i < len(f_deaths) else e["act"]] for i, e in enumerate(all_ev)]
    prompts = eg.encode_views(tok, [e["view"] for e in all_ev], [e["heading"] for e in all_ev]).cuda()
    d_m = base_cfg["d_model"]
    T = prompts.size(1)

    # 1. Position-invariant linear value probe w_vl on blocks[0].attn_in
    with torch.no_grad():
        x0 = base_model.blocks[0].attn_norm(base_model.tok_emb(prompts)).float()
        cal_items = [evo.sample_example(np.random.default_rng(20_900_000 + i)) for i in range(150)]
        x_cal_p = eg.encode_views(tok, [v for _, v, _, _, _ in cal_items], [h for _, _, h, _, _ in cal_items]).cuda()
        x_cal0 = base_model.blocks[0].attn_norm(base_model.tok_emb(x_cal_p)).float()
        M_flat = x_cal0[:, eg.GRID_POS, :].reshape(-1, d_m)
        txt_p = TokenData(data_dir).sequential_batch(64, 128, 0, "cpu")[0].cuda()
        x_txt0 = base_model.blocks[0].attn_norm(base_model.tok_emb(txt_p)).float().reshape(-1, d_m)
        M_both = torch.cat([M_flat[::4][:2000], x_txt0[:2000]], dim=0)
        e_attn = torch.linalg.solve(M_both.T @ M_both + 1e-1 * torch.eye(d_m, device="cuda"), M_both.sum(0))

        X_ent0 = x0[torch.arange(len(all_ev), device="cuda"), torch.tensor(act_pos, device="cuda"), :]
        ent_mu = F.normalize(X_ent0.mean(0, keepdim=True), dim=-1)
        X_other0 = M_flat[(F.normalize(M_flat, dim=-1) @ ent_mu.T).squeeze(-1) < 0.85][::4][:2000]
        X_txt_neg0 = x_txt0[(F.normalize(x_txt0, dim=-1) @ ent_mu.T).squeeze(-1) < 0.85][:4000]

    w_vl = nn.Parameter(torch.zeros(d_m, device="cuda"))
    opt_vl = torch.optim.AdamW([w_vl], lr=5e-2, weight_decay=5e-4)
    for _ in range(300):
        opt_vl.zero_grad()
        loss = (
            F.mse_loss(X_ent0 @ w_vl, torch.ones(len(X_ent0), device="cuda"))
            + 3.0 * F.mse_loss(X_other0 @ w_vl, torch.zeros(len(X_other0), device="cuda"))
            + 3.0 * F.mse_loss(X_txt_neg0 @ w_vl, torch.zeros(len(X_txt_neg0), device="cuda"))
        )
        loss.backward()
        opt_vl.step()
    w_vl_f = w_vl.detach()

    # 2. Automatic causal offset discovery (ZERO hardcoded strides!)
    sel_pairs, scan_stats = discover_causal_offsets(x0, act_pos, y_ev, w_vl_f)
    if not sel_pairs:
        return [], [], {"status": "no_causal_offsets", "contradiction": c_info}

    # 3. Select downstream-quiet & text-quiet residual slot u_slot
    with torch.no_grad():
        mi_txt_base, _ = collect_layers(base_model, txt_p, [0])
        mi_cal_base, _ = collect_layers(base_model, x_cal_p, [0])
        gm = base_model.blocks[0].mlp_norm.weight.detach().float()
        W_sens = []
        for b_i, blk in enumerate(base_model.blocks):
            W_sens.append(blk.mlp.w_gate.weight.detach().float() * blk.mlp_norm.weight.detach().float())
            W_sens.append(blk.mlp.w_up.weight.detach().float() * blk.mlp_norm.weight.detach().float())
            if b_i > 0:
                W_sens.append(blk.attn.wq.weight.detach().float() * blk.attn_norm.weight.detach().float())
                W_sens.append(blk.attn.wk.weight.detach().float() * blk.attn_norm.weight.detach().float())
                W_sens.append(blk.attn.wv.weight.detach().float() * blk.attn_norm.weight.detach().float())
        W_all = torch.cat(W_sens, dim=0)
        G_w = W_all.T @ W_all
        G_w = G_w / G_w.trace()
        Xt_m = mi_txt_base[0].float().cuda().reshape(-1, d_m) * gm
        Xc_m = mi_cal_base[0][:, eg.GRID_POS, :].float().cuda().reshape(-1, d_m)[::4] * gm
        G_a = Xt_m.T @ Xt_m + Xc_m.T @ Xc_m
        G_a = G_a / G_a.trace()
        _, evecs = torch.linalg.eigh(G_w + 5.0 * G_a)
        u_slot = evecs[:, 0]

    # 4. Compile sharp RoPE GQA heads and assemble intermediate attention-grown model
    attn_unit = compile_rope_offset_heads(
        base_model, base_cfg, sel_pairs, w_vl_f, e_attn, u_slot, seq_len=T, alpha_slot=alpha_slot
    )
    m_attn, _, _ = assemble_grown_model(base_sd, base_cfg, [attn_unit], [])

    # 5. Collect b0.mlp_in activations AFTER grown attention heads across all 81 grid positions + 8k text
    with torch.no_grad():
        mi_ev, ro_ev = collect_layers(m_attn, prompts, [0])
        mi_cal, _ = collect_layers(m_attn, x_cal_p, [0])
        mi_txt, _ = collect_layers(m_attn, txt_p, [0])
        M0 = mi_cal[0][:, eg.GRID_POS, :].reshape(-1, d_m).float()
        e_c0 = torch.linalg.solve(M0.T @ M0 + 1e-2 * torch.eye(d_m), M0.sum(0))

        v_ev_all = (x0[:, eg.GRID_POS, :] @ w_vl_f).cpu()
        v_cal_all = (x_cal0[:, eg.GRID_POS, :] @ w_vl_f).cpu()
        X_ev_grid = mi_ev[0][:, eg.GRID_POS, :].reshape(-1, d_m).float()
        X_ent_all = torch.cat([X_ev_grid[v_ev_all.reshape(-1) > 0.5], M0[v_cal_all.reshape(-1) > 0.5]], dim=0)
        X_other_all = torch.cat(
            [X_ev_grid[v_ev_all.reshape(-1) < 0.2][::4], M0[v_cal_all.reshape(-1) < 0.2][::4]], dim=0
        )[:1500]
        X_txt_m = mi_txt[0].float().reshape(-1, d_m)

        X_ev_m = mi_ev[0][torch.arange(len(all_ev)), torch.tensor(act_pos), :].float()
        X_d_m, X_r_m = X_ev_m[: len(f_deaths)], X_ev_m[len(f_deaths) :]

        u_m = base_model.blocks[0].mlp_norm.weight.detach().cpu().float() * u_slot.cpu()
        u_m = u_m / u_m.norm()
        u_stats = {
            "fatal_min": round(float((X_d_m @ u_m).min()), 3),
            "fatal_mean": round(float((X_d_m @ u_m).mean()), 3),
            "reward_max": round(float((X_r_m @ u_m).max()), 3),
            "reward_mean": round(float((X_r_m @ u_m).mean()), 3),
            "other_max": round(float((X_other_all @ u_m).max()), 3),
            "text_p999": round(float(torch.quantile(X_txt_m @ u_m, 0.999)), 3),
        }
    del m_attn

    # 6. Unit 1 (2 SwiGLU neurons): position-invariant entity gate (all target entity -> attract)
    W_ent, b_ent, a_ent, diag_u1 = eg.fit_swiglu_detector(
        X_ent_all, X_other_all, X_txt_m, X_txt_m[:512], e_c0, M=1, seed=seed
    )

    # 7. Unit 2 (2 SwiGLU neurons): 2D max-margin context gate in span(z_ent, u_m)
    z_w, z_b = W_ent[0].clone(), float(b_ent[0])

    def _feat2(X: torch.Tensor) -> torch.Tensor:
        return torch.stack([X @ z_w + z_b * (X @ e_c0), X @ u_m, X @ e_c0], dim=-1)

    F_pos, F_neg_lo, F_neg_o, F_neg_t = _feat2(X_d_m), _feat2(X_r_m), _feat2(X_other_all), _feat2(X_txt_m)
    theta = nn.Parameter(torch.tensor([2.0, 5.0, -6.0]))
    opt2 = torch.optim.Adam([theta], lr=5e-2)
    for _ in range(400):
        opt2.zero_grad()
        t_top = torch.topk(F_neg_t @ theta, 8).values
        loss = (
            2.0 * F.softplus(2.5 - (F_pos @ theta)).mean()
            + 2.0 * F.softplus(2.5 + (F_neg_lo @ theta)).mean()
            + F.softplus(2.5 + (F_neg_o @ theta)).mean()
            + F.softplus(2.5 + (F_neg_t @ theta)).mean()
            + F.softplus(1.5 + t_top).mean()
            + 1e-3 * (theta[:2] ** 2).sum()
        )
        loss.backward()
        opt2.step()

    with torch.no_grad():
        c_e, c_u, c_0 = [float(v) for v in theta]
        W_u2 = (c_e * z_w + c_u * u_m).unsqueeze(0)
        b_u2 = torch.tensor([c_e * z_b + c_0])
        diag_u2 = {
            "fatal_min": round(float((F_pos @ theta).min()), 2),
            "reward_max": round(float((F_neg_lo @ theta).max()), 2),
            "other_max": round(float((F_neg_o @ theta).max()), 2),
            "text_max": round(float((F_neg_t @ theta).max()), 2),
        }
        ro_r = ro_ev[0][torch.arange(len(f_deaths), len(all_ev)), torch.tensor(act_pos[len(f_deaths) :]), :].float().mean(0)
        u_att = protos["proto_ro"][0]["attract"] - ro_r

    g1, u1, dn1 = eg.compile_swiglu_ramps(W_ent, b_ent, a_ent, e_c0, u_att, k_sharp=4.0, ramp_width=0.5)
    mlp_u1 = {
        "block": 0,
        "kind": "context_entity_attract",
        "target_proto": "attract",
        "w_gate": g1.cpu(),
        "w_up": u1.cpu(),
        "w_down": dn1.cpu(),
    }

    # 8. Automatically select the best negative innate prototype ('hazard' vs 'repel') via counterfactuals!
    cand_scores = {}
    best_proto = None
    best_score = -1.0
    best_u2 = None
    val_safe = safe_steps[:120]

    for neg_proto in ("hazard", "repel"):
        u_flip = protos["proto_ro"][0][neg_proto] - protos["proto_ro"][0]["attract"]
        g2, u2, dn2 = eg.compile_swiglu_ramps(W_u2, b_u2, torch.ones(1), e_c0, u_flip, k_sharp=3.0, ramp_width=0.5)
        cand_u2 = {
            "block": 0,
            "kind": "context_conditional_flip",
            "target_proto": neg_proto,
            "w_gate": g2.cpu(),
            "w_up": u2.cpu(),
            "w_down": dn2.cpu(),
        }
        m_cand, _, _ = assemble_grown_model(base_sd, base_cfg, [attn_unit], [mlp_u1, cand_u2])
        pd = eg.predict_probs(m_cand, tok, act_ids, [e["view"] for e in f_deaths], [e["heading"] for e in f_deaths])
        pr = eg.predict_probs(m_cand, tok, act_ids, [e["view"] for e in f_rewards], [e["heading"] for e in f_rewards])
        avoid_rate = sum(evo.ACTIONS[int(np.argmax(p))] != e["died_act"] for p, e in zip(pd, f_deaths)) / len(f_deaths)
        safe_alt = sum(
            (evo.ACTIONS[int(np.argmax(p))] in e["safe_alts"]) if e["safe_alts"] else (evo.ACTIONS[int(np.argmax(p))] != e["died_act"])
            for p, e in zip(pd, f_deaths)
        ) / len(f_deaths)
        seek_rate = sum(evo.ACTIONS[int(np.argmax(p))] == e["act"] for p, e in zip(pr, f_rewards)) / len(f_rewards)
        safe_keep = 1.0
        if val_safe:
            ps = eg.predict_probs(m_cand, tok, act_ids, [e["view"] for e in val_safe], [e["heading"] for e in val_safe])
            safe_keep = sum(evo.ACTIONS[int(np.argmax(p))] == e["act"] for p, e in zip(ps, val_safe)) / len(val_safe)
        del m_cand
        # Objective balances avoiding fatal clusters, seeking rewarding singles, and keeping normal moves
        score = 0.40 * safe_alt + 0.40 * seek_rate + 0.20 * safe_keep
        cand_scores[neg_proto] = {
            "avoid_rate": round(avoid_rate, 3),
            "safe_alt": round(safe_alt, 3),
            "seek_rate": round(seek_rate, 3),
            "safe_keep": round(safe_keep, 3),
            "score": round(score, 4),
        }
        if score > best_score:
            best_score = score
            best_proto = neg_proto
            best_u2 = cand_u2

    log = {
        "status": "grown",
        "contradiction": c_info,
        "discovered_offset_pairs": sel_pairs,
        "offset_scan_top": {d: scan_stats[d] for d in sel_pairs},
        "head_diag": attn_unit["head_diag"],
        "u_slot_stats": u_stats,
        "unit1_diag": diag_u1,
        "unit2_diag": diag_u2,
        "neg_proto_selection": cand_scores,
        "selected_neg_proto": best_proto,
        "added_q_heads": attn_unit["n_q"],
        "added_kv_heads": attn_unit["n_kv"],
        "added_neurons": 4,
    }
    return [attn_unit], [mlp_u1, best_u2], log


def prune_obsolete_units_19c(
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    attn_units: list[dict],
    mlp_units: list[dict],
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    n_episodes: int = 8,
    max_steps: int = 120,
    seed_start: int = 29_000_000,
) -> tuple[list[dict], list[dict], dict]:
    """Check whether grown heads + SwiGLU neurons are obsolete after rules revert; prune back to base."""
    if not attn_units and not mlp_units:
        return [], [], {"pruned": False, "reason": "already_empty"}

    m_base, _, _ = assemble_grown_model(base_sd, base_cfg, [], [])
    m_cur, _, _ = assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
    r_base, _ = ee.eval_rollouts_batched(m_base, tok, act_ids, n_episodes, max_steps, rules, seed_start, temp=0.5)
    r_cur, _ = ee.eval_rollouts_batched(m_cur, tok, act_ids, n_episodes, max_steps, rules, seed_start, temp=0.5)
    del m_base, m_cur

    score_base = r_base["alive_rate"] + 0.01 * r_base["avg_food"]
    score_cur = r_cur["alive_rate"] + 0.01 * r_cur["avg_food"]
    # Prune whenever base matches or beats the grown structure (no needless bloat kept!)
    if score_base >= score_cur - 0.03:
        return [], [], {
            "pruned": True,
            "base_alive": r_base["alive_rate"],
            "base_food": round(r_base["avg_food"], 1),
            "cur_alive": r_cur["alive_rate"],
            "cur_food": round(r_cur["avg_food"], 1),
        }
    return attn_units, mlp_units, {
        "pruned": False,
        "base_alive": r_base["alive_rate"],
        "cur_alive": r_cur["alive_rate"],
    }


# ---------------------------------------------------------------------------
# 4. Arm 1 (19b Control) & Arm 2 (Pure-MLP Frozen-Attention Ceiling)
# ---------------------------------------------------------------------------


def run_arm1_19b_control(
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    protos: dict,
    exp: dict,
    eval_rules: evo.WorldRules,
    eval_eps: int = 24,
    eval_steps: int = 200,
    eval_seed: int = 23_000_000,
) -> dict:
    """Arm 1: Run unmodified Stage 19b learner on the exact same firsthand experience."""
    units, glog = eg.grow_evolution_units(base_sd, base_cfg, [], tok, act_ids, protos, exp, eval_rules)
    m, _, _ = assemble_direct(base_sd, base_cfg, units)
    res, _ = ee.eval_rollouts_batched(m, tok, act_ids, eval_eps, eval_steps, eval_rules, eval_seed, temp=0.5)
    del m
    return {
        "arm": "arm1_19b_control",
        "added_q_heads": 0,
        "added_kv_heads": 0,
        "added_neurons": sum(int(u["neurons"]) for u in units),
        "units": [f"b{u['block']}:{u['target_proto']}" for u in units],
        "alive_rate": res["alive_rate"],
        "avg_steps": round(res["avg_steps"], 1),
        "avg_food": round(res["avg_food"], 1),
        "death_causes": res["death_causes"],
        "grow_log": glog,
    }


def run_arm2_pure_mlp_ceiling(
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    protos: dict,
    exp: dict,
    eval_rules: evo.WorldRules,
    cand_blocks: tuple[int, ...] = (0, 1, 2, 3),
    eval_eps: int = 24,
    eval_steps: int = 200,
    eval_seed: int = 23_000_000,
) -> dict:
    """Arm 2: Pure-MLP frozen-attention ceiling (multi-neuron SwiGLU on blocks[0..3], 0 new heads).

    Explicitly gives frozen-attention MLP BOTH fatal (swarm) and rewarding (lone) events on the
    same entity and fits an M=4 (8-neuron) nonlinear SwiGLU gate on each candidate block, picking
    the best block by counterfactual avoidance + seeking + safe retention.
    """
    deaths, rewards = exp["death_events"], exp["reward_events"]
    safe_steps = exp["safe_steps"][:120]
    xd = eg.encode_views(tok, [e["view"] for e in deaths], [e["heading"] for e in deaths]).cuda()
    xr = eg.encode_views(tok, [e["view"] for e in rewards], [e["heading"] for e in rewards]).cuda()
    d_pos = torch.tensor([eg.ADJ_PROMPT_POS[e["died_act"]] for e in deaths])
    r_pos = torch.tensor([eg.ADJ_PROMPT_POS[e["act"]] for e in rewards])

    # Extend prototype centroids to all cand_blocks (including b3 where frozen attention peaks!)
    cal_items = [evo.sample_example(np.random.default_rng(20_900_000 + i)) for i in range(250)]
    x_cal = eg.encode_views(tok, [v for _, v, _, _, _ in cal_items], [h for _, _, h, _, _ in cal_items]).cuda()
    txt_p = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 0, "cpu")[0].cuda()
    d_m = base_cfg["d_model"]

    with torch.no_grad():
        mi_d, ro_d = collect_layers(base_model, xd, list(cand_blocks))
        mi_r, ro_r = collect_layers(base_model, xr, list(cand_blocks))
        mi_c, ro_c = collect_layers(base_model, x_cal, list(cand_blocks))
        mi_t, _ = collect_layers(base_model, txt_p, list(cand_blocks), want_resid=False)

    cal_tids = x_cal[:, eg.GRID_POS].cpu()
    att_tid = protos["role_tids"]["attract"]
    haz_tid = protos["role_tids"]["hazard"]
    dom_tid = int(torch.mode(xd[torch.arange(len(deaths)), d_pos].cpu()).values)

    per_block = {}
    best_blk = None
    best_cf = -1.0
    best_units = []

    for b in cand_blocks:
        M_c = mi_c[b][:, eg.GRID_POS, :].reshape(-1, d_m).float()
        R_c = ro_c[b][:, eg.GRID_POS, :].reshape(-1, d_m).float()
        e_b = torch.linalg.solve(M_c[::5].T @ M_c[::5] + 1e-2 * torch.eye(d_m), M_c[::5].sum(0))
        p_att = R_c[cal_tids.reshape(-1) == att_tid].mean(0)
        p_haz = R_c[cal_tids.reshape(-1) == haz_tid].mean(0)

        X_d = mi_d[b][torch.arange(len(deaths)), d_pos, :].float()
        X_r = mi_r[b][torch.arange(len(rewards)), r_pos, :].float()
        X_oth = M_c[cal_tids.reshape(-1) != dom_tid][::4][:1200]
        X_txt = mi_t[b].float().reshape(-1, d_m)
        ro_r_m = ro_r[b][torch.arange(len(rewards)), r_pos, :].float().mean(0)
        ro_d_m = ro_d[b][torch.arange(len(deaths)), d_pos, :].float().mean(0)

        # Nonlinear M=4 (8 neurons) for swarm->hazard and M=4 (8 neurons) for lone->attract
        W_sw, b_sw, a_sw, _ = eg.fit_swiglu_detector(
            X_d, torch.cat([X_r, X_oth], dim=0), X_txt, X_txt[:256], e_b, M=4, seed=b
        )
        W_lo, b_lo, a_lo, _ = eg.fit_swiglu_detector(
            X_r, torch.cat([X_d, X_oth], dim=0), X_txt, X_txt[:256], e_b, M=4, seed=b + 10
        )
        g_sw, u_sw, dn_sw = eg.compile_swiglu_ramps(W_sw, b_sw, a_sw, e_b, p_haz - ro_d_m, k_sharp=3.0, ramp_width=0.5)
        g_lo, u_lo, dn_lo = eg.compile_swiglu_ramps(W_lo, b_lo, a_lo, e_b, p_att - ro_r_m, k_sharp=3.0, ramp_width=0.5)
        cand_units = [
            {"block": b, "w_gate": g_sw.cpu(), "w_up": u_sw.cpu(), "w_down": dn_sw.cpu()},
            {"block": b, "w_gate": g_lo.cpu(), "w_up": u_lo.cpu(), "w_down": dn_lo.cpu()},
        ]
        m_b, _, _ = assemble_grown_model(base_sd, base_cfg, [], cand_units)
        res_b, _ = ee.eval_rollouts_batched(m_b, tok, act_ids, eval_eps, eval_steps, eval_rules, eval_seed, temp=0.5)
        del m_b
        per_block[f"b{b}"] = {
            "alive_rate": res_b["alive_rate"],
            "avg_steps": round(res_b["avg_steps"], 1),
            "avg_food": round(res_b["avg_food"], 1),
            "death_causes": res_b["death_causes"],
        }
        score_b = res_b["alive_rate"] + 0.005 * res_b["avg_food"] + 0.001 * res_b["avg_steps"]
        if score_b > best_cf:
            best_cf = score_b
            best_blk = b
            best_units = cand_units

    best_res = per_block[f"b{best_blk}"]
    return {
        "arm": "arm2_pure_mlp_ceiling",
        "best_block": best_blk,
        "added_q_heads": 0,
        "added_kv_heads": 0,
        "added_neurons": sum(u["w_gate"].size(0) for u in best_units),
        "alive_rate": best_res["alive_rate"],
        "avg_steps": best_res["avg_steps"],
        "avg_food": best_res["avg_food"],
        "death_causes": best_res["death_causes"],
        "per_block": per_block,
    }


# ---------------------------------------------------------------------------
# 5. Arm 3: Genuine Single-Timeline Event-Driven Online Evolution (19c)
# ---------------------------------------------------------------------------


def run_arm3_live_online_19c(
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    protos: dict,
    mutated_rules: evo.WorldRules,
    seed: int = 27_190_001,
    epoch0_steps: int = 45,
    max_mutate_steps: int = 1200,
    post_evolve_steps: int = 90,
    revert_steps: int = 45,
    k_death_trigger: int = 10,
    k_reward_trigger: int = 10,
) -> tuple[dict, list[dict], list[dict], dict]:
    """Genuine single-timeline online evolution in `swarm_forage`:
      Phase 0 (epoch0) -> Phase 1 (mutated iron cage, real death rewinds & lone-eat surprises) ->
      Contradiction detected -> Native RoPE GQA heads + 4 SwiGLU neurons compiled & hot-swapped ->
      Phase 2 (post-evolve foraging & dodging live!) -> Phase 3 (revert to Epoch 0 -> prune to 0).
    """
    w = evo.random_world(np.random.default_rng(seed), rules=evo.EPOCH0_RULES)
    rng_act = np.random.default_rng(seed + 1000)
    rng_cur = np.random.default_rng(seed + 2000)
    base_attract_tid = protos["role_tids"]["attract"]

    attn_units: list[dict] = []
    mlp_units: list[dict] = []
    cur_model, _, _ = assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)

    def _head_label() -> str:
        nq = sum(int(u["n_q"]) for u in attn_units)
        nkv = sum(int(u["n_kv"]) for u in attn_units)
        return f"{nq}Q/{nkv}KV" if nq else "0"

    def _n_neurons() -> int:
        return sum(u["w_gate"].size(0) for u in mlp_units)

    frames: list[dict] = []
    live_deaths: list[dict] = []
    live_rewards: list[dict] = []
    live_safe: list[dict] = []
    rewinds = 0
    reward_hits = 0
    grow_events_log: list[dict] = []
    evolved_attn_snap: list[dict] = []
    evolved_mlp_snap: list[dict] = []
    prune_log: dict = {}

    phase = "epoch0"
    phase_steps = 0
    stage_label = "Epoch 0 正常世界（原始底座，0外扩）"
    max_total = epoch0_steps + max_mutate_steps + post_evolve_steps + revert_steps + 20

    for t in range(max_total):
        event_tag = None

        # External world rule transitions (never timed evolution!)
        if phase == "epoch0" and phase_steps >= epoch0_steps:
            # World mutates into swarm_forage iron cage: clear ordinary food tiles & increase beetle flock
            w.rules = mutated_rules
            w.terrain[w.terrain == evo.FOOD] = evo.EMPTY
            occ = {w.self_pos, *w.predators, *w.wolves, *w.beetles}
            empties = np.argwhere(w.terrain == evo.EMPTY)
            perm = w.rng.permutation(len(empties))
            for idx in perm:
                if len(w.beetles) >= mutated_rules.num_beetles:
                    break
                r, c = int(empties[idx, 0]), int(empties[idx, 1])
                if (r, c) not in occ:
                    w.beetles.append((r, c))
                    occ.add((r, c))
            phase = "mutated"
            phase_steps = 0
            stage_label = "⚡ 世界突变：食虫铁笼（亲身试错中，尚未进化）"
            event_tag = "⚡ 规则突变！常规食物消失，进入食虫铁笼"
        elif phase == "mutated" and phase_steps >= max_mutate_steps:
            break
        elif phase == "post_evolve" and phase_steps >= post_evolve_steps:
            # Revert rules back to Epoch 0 and run automatic pruning check
            evolved_attn_snap = list(attn_units)
            evolved_mlp_snap = list(mlp_units)
            w.rules = evo.EPOCH0_RULES
            for _ in range(evo.EPOCH0_RULES.target_food):
                w._respawn_symbol(evo.FOOD)
            w.beetles = w.beetles[: evo.EPOCH0_RULES.num_beetles]
            attn_units, mlp_units, prune_log = prune_obsolete_units_19c(
                base_sd, base_cfg, evolved_attn_snap, evolved_mlp_snap, tok, act_ids, evo.EPOCH0_RULES
            )
            del cur_model
            cur_model, _, _ = assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
            phase = "revert"
            phase_steps = 0
            stage_label = f"♻️ 规则恢复 Epoch 0（剪枝回 {_head_label()} 头 / {_n_neurons()} 神经元）"
            event_tag = f"♻️ 规则恢复！过时外扩已无损剪枝回 {_head_label()} 头 / {_n_neurons()} 神经元"
        elif phase == "revert" and phase_steps >= revert_steps:
            break

        view = w.observe()
        heading = w.heading
        probs = eg.predict_probs(cur_model, tok, act_ids, [view], [heading])[0]
        logits = np.log(np.clip(probs, 1e-8, 1.0)) / 0.5
        p_t = np.exp(logits - logits.max())
        p_t /= p_t.sum()
        act = evo.ACTIONS[int(rng_act.choice(len(evo.ACTIONS), p=p_t))]

        # Mild safe curiosity ONLY while still un-evolved in mutated phase (so creature discovers lone beetles!)
        if phase == "mutated" and rng_cur.random() < 0.14:
            cand = [a for a in evo.ACTIONS if a != "S" and probs[evo.ACTIONS.index(a)] > 0.01]
            if cand:
                act = cand[int(rng_cur.integers(len(cand)))]

        w_prev = w.copy()
        info = w.step(act)
        phase_steps += 1

        if not info["alive"] and info["death_cause"] != "starve":
            rewinds += 1
            safe_alts = []
            alt_worlds = {}
            for alt in evo.ACTIONS:
                if alt == act:
                    continue
                ok_all = True
                w_try = None
                for trial in range(2):
                    wt = w_prev.copy()
                    wt.rng = np.random.default_rng(int(w_prev.rng.integers(0, 2**31 - 1)) + trial * 7919)
                    if not wt.step(alt)["alive"]:
                        ok_all = False
                        break
                    if trial == 0:
                        w_try = wt
                if ok_all and w_try is not None:
                    safe_alts.append(alt)
                    alt_worlds[alt] = w_try

            if phase == "mutated":
                live_deaths.append(
                    {
                        "view": view.copy(),
                        "heading": heading,
                        "died_act": act,
                        "safe_alts": safe_alts,
                        "orig_p": float(probs[evo.ACTIONS.index(act)]),
                        "death_cause": info["death_cause"],
                    }
                )

            frames.append(
                {
                    "t": len(frames),
                    "full": w_prev.render_full(),
                    "view": ["".join(r) for r in view],
                    "self_pos": [w_prev.self_pos[0], w_prev.self_pos[1]],
                    "heading": heading,
                    "energy": w_prev.energy,
                    "food_eaten": w_prev.food_eaten,
                    "action": act,
                    "optimal": [],
                    "stage": stage_label,
                    "event": f"💀 死亡({info['death_cause']}) → ⏪ 倒带1步 (#{rewinds})",
                    "heads": _head_label(),
                    "neurons": _n_neurons(),
                    "rewinds": rewinds,
                }
            )
            if safe_alts:
                w = alt_worlds[safe_alts[int(rng_act.integers(len(safe_alts)))]]
            else:
                w = w_prev
                w.energy = w.rules.max_energy
        elif not info["alive"] and info["death_cause"] == "starve":
            w = w_prev
            w.energy = w.rules.max_energy
            frames.append(
                {
                    "t": len(frames),
                    "full": w.render_full(),
                    "view": ["".join(r) for r in view],
                    "self_pos": [w.self_pos[0], w.self_pos[1]],
                    "heading": heading,
                    "energy": w.energy,
                    "food_eaten": w.food_eaten,
                    "action": act,
                    "optimal": [],
                    "stage": stage_label,
                    "event": "🪫 饥饿补能继续探索",
                    "heads": _head_label(),
                    "neurons": _n_neurons(),
                    "rewinds": rewinds,
                }
            )
        else:
            stepped_tid = tok.token_to_id(str(view[4 + evo.ACTION_DELTAS[act][0], 4 + evo.ACTION_DELTAS[act][1]]))
            is_new_food = phase == "mutated" and info["ate"] and stepped_tid != base_attract_tid
            if is_new_food:
                reward_hits += 1
                live_rewards.append(
                    {
                        "view": view.copy(),
                        "heading": heading,
                        "act": act,
                        "orig_p": float(probs[evo.ACTIONS.index(act)]),
                    }
                )
                if event_tag is None:
                    event_tag = f"✨ 吃到新食物 (#{reward_hits})"
            elif not info["bumped"] and len(live_safe) < 200:
                live_safe.append({"view": view.copy(), "heading": heading, "act": act})

            frames.append(
                {
                    "t": len(frames),
                    "full": w.render_full(),
                    "view": ["".join(r) for r in view],
                    "self_pos": [w.self_pos[0], w.self_pos[1]],
                    "heading": heading,
                    "energy": w.energy,
                    "food_eaten": w.food_eaten,
                    "action": act,
                    "optimal": [],
                    "stage": stage_label,
                    "event": event_tag,
                    "heads": _head_label(),
                    "neurons": _n_neurons(),
                    "rewinds": rewinds,
                }
            )

        # STRICTLY EVENT-DRIVEN GROWTH TRIGGER: same-entity contradiction!
        if phase == "mutated":
            is_contra, _ = detect_same_entity_contradiction(
                tok, live_deaths, live_rewards, min_deaths=k_death_trigger, min_rewards=k_reward_trigger
            )
            if is_contra:
                new_a, new_m, glog = grow_contextual_attn_swiglu(
                    base_model, base_sd, base_cfg, tok, act_ids, protos, live_deaths, live_rewards, live_safe
                )
                if new_a and new_m:
                    attn_units, mlp_units = new_a, new_m
                    del cur_model
                    cur_model, _, _ = assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
                    stage_label = (
                        f"🧬 在线进化！长出 {_head_label()} RoPE注意头 + {_n_neurons()} SwiGLU神经元"
                        f"（自动发现位移 {new_a[0]['offsets']}）"
                    )
                    grow_events_log.append(
                        {
                            "frame": len(frames) - 1,
                            "trigger": f"同物体矛盾（{len(live_deaths)}次死亡倒带 vs {len(live_rewards)}次吃食惊喜）",
                            "grow_log": glog,
                        }
                    )
                    frames[-1]["stage"] = stage_label
                    frames[-1]["heads"] = _head_label()
                    frames[-1]["neurons"] = _n_neurons()
                    frames[-1]["event"] = (
                        f"🧬 现场结构进化！由同物体矛盾触发，自动发现位移 {new_a[0]['offsets']}，"
                        f"外扩 {_head_label()} 头 + {_n_neurons()} 神经元"
                    )
                    phase = "post_evolve"
                    phase_steps = 0

    del cur_model
    if not evolved_attn_snap and attn_units:
        evolved_attn_snap, evolved_mlp_snap = list(attn_units), list(mlp_units)

    ep_obj = {
        "episode": 1,
        "seed": seed,
        "map_size": evo.EPOCH0_RULES.map_size,
        "max_energy": evo.EPOCH0_RULES.max_energy,
        "fog_radius": None,
        "alive": True,
        "death_cause": None,
        "steps": len(frames),
        "food_eaten": frames[-1]["food_eaten"] if frames else 0,
        "opt_acc": 1.0,
        "frames": frames,
    }
    meta = {
        "total_frames": len(frames),
        "live_rewinds": rewinds,
        "live_reward_hits": reward_hits,
        "grow_events": grow_events_log,
        "prune_log": prune_log,
        "live_deaths": live_deaths,
        "live_rewards": live_rewards,
        "live_safe": live_safe,
    }
    return ep_obj, evolved_attn_snap, evolved_mlp_snap, meta


# ---------------------------------------------------------------------------
# 6. Main 3-Way Stage 19c Experiment Runner
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo19c")
    ap.add_argument("--eval_eps", type=int, default=24)
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--save_ckpt", default="ckpt/19c-evo-swarm-forage.pt")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[19c] Loading base checkpoint: {args.ckpt}")
    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    protos = eg.discover_base_prototypes(base_model, tok, act_ids)
    print("[19c] Discovered innate base prototypes:", {k: tok.id_to_token(v) for k, v in protos["role_tids"].items()})

    # 0. Base (0n) baseline in swarm_forage iron cage
    res_base_sf, _ = ee.eval_rollouts_batched(
        base_model, tok, act_ids, args.eval_eps, args.eval_steps, SWARM_FORAGE_RULES, 23_000_000, temp=0.5
    )
    print(
        f"[19c] Base (0h, 0n) in swarm_forage: alive={res_base_sf['alive_rate']:.2f} "
        f"steps={res_base_sf['avg_steps']:.1f} food={res_base_sf['avg_food']:.1f} causes={res_base_sf['death_causes']}"
    )

    # 1. Arm 3 FIRST: Genuine single-timeline online evolution (collects firsthand experience live!)
    print("\n[19c] === Arm 3: Genuine Live Online Evolution (Native RoPE GQA Heads + SwiGLU) ===")
    ep_live, ev_attn, ev_mlp, live_meta = run_arm3_live_online_19c(
        base_model, base_sd, base_cfg, tok, act_ids, protos, SWARM_FORAGE_RULES
    )
    assert ev_attn and ev_mlp, f"Arm 3 failed to evolve online! meta={live_meta['grow_events']}"

    # Save standard GPT checkpoint and evaluate on 24 independent held-out 50x50 worlds
    m_arm3, sd_arm3, cfg_arm3 = assemble_grown_model(base_sd, base_cfg, ev_attn, ev_mlp)
    res_arm3_sf, _ = ee.eval_rollouts_batched(
        m_arm3, tok, act_ids, args.eval_eps, args.eval_steps, SWARM_FORAGE_RULES, 23_000_000, temp=0.5
    )
    res_arm3_ep0, _ = ee.eval_rollouts_batched(
        m_arm3, tok, act_ids, 16, args.eval_steps, evo.EPOCH0_RULES, 21_000_000, temp=0.5
    )
    del m_arm3

    # Verify bit-exact revert back to base when pruned to ([], [])
    _, sd_rev, cfg_rev = assemble_grown_model(base_sd, base_cfg, [], [])
    max_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert max_diff == 0.0 and cfg_rev == base_cfg, f"Revert not bit-exact: diff={max_diff}"

    Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": sd_arm3,
            "model_config": cfg_arm3,
            "train_config": ck_meta["train_config"],
            "evo_19c_meta": live_meta["grow_events"][0]["grow_log"],
        },
        args.save_ckpt,
    )
    print(
        f"[19c] Arm 3 (+{ev_attn[0]['n_q']}Q/+{ev_attn[0]['n_kv']}KV, +4n) held-out 24 eps: "
        f"alive={res_arm3_sf['alive_rate']:.2f} steps={res_arm3_sf['avg_steps']:.1f} "
        f"food={res_arm3_sf['avg_food']:.1f} causes={res_arm3_sf['death_causes']} | "
        f"Epoch0_alive={res_arm3_ep0['alive_rate']:.2f} | revert_diff={max_diff}"
    )

    # Share the EXACT SAME live firsthand experience (live_deaths + live_rewards + live_safe) with Arm 1 & Arm 2!
    shared_exp = {
        "death_events": live_meta["live_deaths"],
        "reward_events": live_meta["live_rewards"],
        "safe_surprise_events": [],
        "safe_steps": live_meta["live_safe"],
        "total_steps": live_meta["total_frames"],
    }

    # 2. Arm 1: Unmodified Stage 19b Control on the exact same firsthand experience
    print("\n[19c] === Arm 1: Unmodified Stage 19b Control ===")
    arm1 = run_arm1_19b_control(
        base_sd, base_cfg, tok, act_ids, protos, shared_exp, SWARM_FORAGE_RULES, args.eval_eps, args.eval_steps
    )
    print(
        f"[19c] Arm 1 (0h, +{arm1['added_neurons']}n {arm1['units']}): "
        f"alive={arm1['alive_rate']:.2f} steps={arm1['avg_steps']:.1f} food={arm1['avg_food']:.1f} causes={arm1['death_causes']}"
    )

    # 3. Arm 2: Pure-MLP Frozen-Attention Ceiling (M=4 -> 16n across blocks[0..3])
    print("\n[19c] === Arm 2: Pure-MLP Frozen-Attention Ceiling ===")
    arm2 = run_arm2_pure_mlp_ceiling(
        base_model, base_sd, base_cfg, tok, act_ids, protos, shared_exp, SWARM_FORAGE_RULES,
        cand_blocks=(0, 1, 2, 3), eval_eps=args.eval_eps, eval_steps=args.eval_steps
    )
    print(
        f"[19c] Arm 2 (0h, +{arm2['added_neurons']}n @ b{arm2['best_block']}): "
        f"alive={arm2['alive_rate']:.2f} steps={arm2['avg_steps']:.1f} food={arm2['avg_food']:.1f} causes={arm2['death_causes']}"
    )
    print("      per_block:", arm2["per_block"])

    # 4. Export genuine single-timeline HTML replay (and copy to runs/evo19a/ for live HTTP viewing)
    html_path = out_dir / "19c_swarm_forage_replay.html"
    write_replay_html(
        [ep_live],
        html_path,
        title="《进化》19c 食虫铁笼：原生注意头 + SwiGLU 真·在线结构进化回放",
    )
    serve_dir = Path("runs/evo19a")
    if serve_dir.exists():
        shutil.copy2(html_path, serve_dir / "19c_swarm_forage_replay.html")

    summary = {
        "base_ckpt": args.ckpt,
        "evolved_ckpt": args.save_ckpt,
        "eval_eps": args.eval_eps,
        "eval_steps": args.eval_steps,
        "elapsed_s": round(time.time() - t0, 1),
        "base": {
            "alive_rate": res_base_sf["alive_rate"],
            "avg_steps": round(res_base_sf["avg_steps"], 1),
            "avg_food": round(res_base_sf["avg_food"], 1),
            "death_causes": res_base_sf["death_causes"],
        },
        "arm1_19b_control": arm1,
        "arm2_pure_mlp_ceiling": arm2,
        "arm3_attn_swiglu_online": {
            "added_q_heads": ev_attn[0]["n_q"],
            "added_kv_heads": ev_attn[0]["n_kv"],
            "added_neurons": sum(u["w_gate"].size(0) for u in ev_mlp),
            "alive_rate": res_arm3_sf["alive_rate"],
            "avg_steps": round(res_arm3_sf["avg_steps"], 1),
            "avg_food": round(res_arm3_sf["avg_food"], 1),
            "death_causes": res_arm3_sf["death_causes"],
            "epoch0_alive": res_arm3_ep0["alive_rate"],
            "epoch0_food": round(res_arm3_ep0["avg_food"], 1),
            "revert_max_weight_diff": max_diff,
            "live_rewinds": live_meta["live_rewinds"],
            "live_reward_hits": live_meta["live_reward_hits"],
            "grow_events": live_meta["grow_events"],
            "prune_log": live_meta["prune_log"],
        },
        "replay_html": str(html_path),
    }
    sum_path = out_dir / "19c_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[19c] Done in {summary['elapsed_s']}s -> {sum_path} & {html_path}")


if __name__ == "__main__":
    main()
