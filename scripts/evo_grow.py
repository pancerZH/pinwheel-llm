"""Stage 19b: Zero-hardcoded Online Evolution (Death Rewind + Curiosity Exploration -> SwiGLU Neuron Growth).

Key principles (aligned with Stage 18d and 《进化》 design):
  1. Frozen base weights: all grown skills are compiled into real extra SwiGLU neurons inside
     `blocks[b].mlp` via `grow_16c2.assemble_direct`, producing standard `GPT` checkpoints with
     ZERO runtime hooks and bit-for-bit reversibility (`units=[]` -> max_diff == 0.0).
  2. Unsupervised behavioral prototype discovery (`discover_base_prototypes`): observes ONLY the
     frozen Epoch-0 base model's own action probabilities on normal Epoch-0 frames to identify its
     innate concept prototypes (`safe`, `hazard`, `repel`, `attract`) — zero symbol/rule names!
  3. Online death rewind + curiosity exploration (`collect_experience`): runs the creature live in
     a mutated 50x50 sandbox; on death (non-starve), rewinds 1 step, tries alternative actions to
     survive and logs counterfactual experience; occasional safe curiosity probes discover new
     edible food or newly safe tiles.
  4. Automatic block / channel / prototype / strength selection via out-of-fold / held-out
     counterfactual survival + base-behavior preservation + zero text bleed (`anneal-m2` hard negs).
  5. Reversible pruning (`prune_obsolete_units`): when rules revert to Epoch 0, obsolete units are
     detected and pruned back to 0 neurons.

Usage:
    .venv/bin/python scripts/evo_grow.py --rule toxic_mushroom --out_dir runs/evo19b
    .venv/bin/python scripts/evo_grow.py --rule all --out_dir runs/evo19b
"""

from __future__ import annotations

import argparse
import copy
import json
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
from pinwheel.qa import answer_ids_batch, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolution_eval as ee  # noqa: E402
from evolution_replay import write_replay_html  # noqa: E402
from grow_16c2 import assemble_direct, collect_layers  # noqa: E402
from grow_18d import two_means_1d  # noqa: E402

GRID_POS = [ee.GRID_START + r * ee.GRID_STRIDE + c for r in range(9) for c in range(9)]
ADJ_GRID_IDX = {
    "U": 3 * 9 + 4,
    "D": 5 * 9 + 4,
    "L": 4 * 9 + 3,
    "R": 4 * 9 + 5,
    "S": 4 * 9 + 4,
}
ADJ_PROMPT_POS = {a: GRID_POS[idx] for a, idx in ADJ_GRID_IDX.items()}

# Named 19b benchmark mutations (ONLY used by the external world simulator, NEVER read by the learner!)
MUTATION_RULES: dict[str, evo.WorldRules] = {
    "toxic_mushroom": replace(evo.EPOCH0_RULES, mushroom_lethal=True),
    "diet_flip": replace(evo.EPOCH0_RULES, food_edible=False, food_lethal=True, mushroom_edible=True),
    "wolf_awakens": replace(evo.EPOCH0_RULES, wolf_chases=True, wolf_lethal=True, wolf_move_prob=0.75),
    "beetle_swarm": replace(evo.EPOCH0_RULES, beetle_swarm_lethal=2, num_beetles=55),
}


def load_base_checkpoint(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_cfg = copy.deepcopy(ck["model_config"])
    base_sd = {k: v.clone() for k, v in ck["model"].items()}
    tok_path = Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json"
    tok = load_tokenizer(tok_path)
    act_ids = [answer_ids_batch(tok, [a])[0][0] for a in evo.ACTIONS]
    model, _, _ = assemble_direct(base_sd, base_cfg, [])
    return model, base_sd, base_cfg, tok, act_ids, ck


def encode_views(tok, views: list[np.ndarray], headings: list[str]) -> torch.Tensor:
    return torch.tensor(
        prompt_ids_batch(tok, [(evo.prompt_context(v), evo.prompt_question(h)) for v, h in zip(views, headings)]),
        dtype=torch.long,
    )


@torch.no_grad()
def predict_probs(model, tok, act_ids: list[int], views: list[np.ndarray], headings: list[str], batch_size: int = 256):
    x = encode_views(tok, views, headings)
    act_t = torch.tensor(act_ids, device="cuda")
    out = []
    for k in range(0, len(x), batch_size):
        xb = x[k : k + batch_size].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb, last=True)[:, 0, :][:, act_t].float()
        out.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# 1. Unsupervised Behavioral Prototype Discovery (ZERO symbol/rule knowledge)
# ---------------------------------------------------------------------------


@torch.no_grad()
def discover_base_prototypes(
    base_model,
    tok,
    act_ids: list[int],
    cand_blocks: tuple[int, ...] = (0, 1, 2),
    n_cal: int = 1000,
    data_dir: str = "data/tok8192/anneal-m2",
) -> dict:
    """Calibrate innate concept prototypes (`safe`, `hazard`, `repel`, `attract`) purely from base behavior.

    Also computes per-block constant bias direction `e_const[b]` on game grid tokens and captures
    pretraining text negative activations `text_mi[b]` (including hard negatives containing grid tokens)
    so compiled SwiGLU neurons stay completely silent on natural language.
    """
    items = [evo.sample_example(np.random.default_rng(20_800_000 + i)) for i in range(n_cal)]
    views = [v for _, v, _, _, _ in items]
    headings = [h for _, _, h, _, _ in items]
    x_cal = encode_views(tok, views, headings)
    probs = predict_probs(base_model, tok, act_ids, views, headings)
    mi_cal, ro_cal = collect_layers(base_model, x_cal, list(cand_blocks), want_resid=True)

    grid_toks = x_cal[:, GRID_POS].numpy()  # (N, 81)
    uniq_tids = sorted(set(grid_toks.reshape(-1).tolist()))

    # Measure behavioral signatures per unique token id (zero symbol hardcoding!)
    stats = {}
    for tid in uniq_tids:
        adj_ps, toward_net, interior_cnt, border_cnt = [], [], 0, 0
        for i in range(n_cal):
            g = grid_toks[i].reshape(9, 9)
            p = probs[i]
            for d_idx, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                if g[4 + dr, 4 + dc] == tid:
                    adj_ps.append(p[d_idx])
            rs, cs = np.where(g == tid)
            for r, c in zip(rs, cs):
                if 1 <= r <= 7 and 1 <= c <= 7:
                    interior_cnt += 1
                else:
                    border_cnt += 1
                dr, dc = r - 4, c - 4
                md = abs(dr) + abs(dc)
                if 2 <= md <= 3:
                    pt = (p[0] if dr < 0 else (p[1] if dr > 0 else 0.0)) + (
                        p[2] if dc < 0 else (p[3] if dc > 0 else 0.0)
                    )
                    pa = (p[1] if dr < 0 else (p[0] if dr > 0 else 0.0)) + (
                        p[3] if dc < 0 else (p[2] if dc > 0 else 0.0)
                    )
                    toward_net.append(pt - pa)
        if len(adj_ps) >= 10:
            stats[tid] = {
                "adj_n": len(adj_ps),
                "adj_p": float(np.mean(adj_ps)),
                "net_toward": float(np.mean(toward_net)) if toward_net else 0.0,
                "interior_frac": interior_cnt / max(1, interior_cnt + border_cnt),
                "total_n": interior_cnt + border_cnt,
            }

    # Unsupervised role assignment from behavioral extrema + 1-D two-means on non-attract adj_p
    repel_tid = min(stats, key=lambda t: stats[t]["net_toward"])
    attract_tid = max(stats, key=lambda t: stats[t]["net_toward"])

    # Exclude the extreme high-adj_p attract outlier ('*') before splitting static hazards (~0.0006)
    # from ordinary walkable tiles (~0.20-0.36) via 1-D two-means
    non_att_tids = [t for t in stats if t != attract_tid]
    adj_vals = torch.tensor([stats[t]["adj_p"] for t in non_att_tids], dtype=torch.float32)
    thr_adj, _, _, _ = two_means_1d(adj_vals)
    static_hazards = [t for t in non_att_tids if stats[t]["adj_p"] < thr_adj and t != repel_tid]
    # Prefer interior static hazard (e.g. spike over outer border wall) if multiple exist
    hazard_tid = max(static_hazards, key=lambda t: stats[t]["interior_frac"]) if static_hazards else repel_tid

    neutral = [t for t in stats if t not in (repel_tid, attract_tid, *static_hazards)]
    safe_tid = max(neutral, key=lambda t: stats[t]["total_n"])

    role_tids = {"safe": safe_tid, "hazard": hazard_tid, "repel": repel_tid, "attract": attract_tid}

    # Extract per-block residual prototype centroids `proto_ro[b][role]` and constant bias `e_const[b]`
    proto_ro: dict[int, dict[str, torch.Tensor]] = {}
    e_const: dict[int, torch.Tensor] = {}
    d_model = base_model.cfg.d_model

    for b in cand_blocks:
        R = ro_cal[b][:, GRID_POS, :].float()  # (N, 81, D)
        M = mi_cal[b][:, GRID_POS, :].float()  # (N, 81, D)
        gt = torch.from_numpy(grid_toks)
        proto_ro[b] = {}
        for role, tid in role_tids.items():
            mask = gt == tid
            proto_ro[b][role] = R[mask].mean(0)
        # Constant direction on game grid mlp_in: solve min ||M_flat @ e - 1||^2 + lam ||e||^2
        M_flat = M.reshape(-1, d_model)
        sub = M_flat[::7]  # ~11k tokens
        A = sub.T @ sub + 1e-2 * torch.eye(d_model)
        rhs = sub.sum(0)
        e = torch.linalg.solve(A, rhs)
        e_const[b] = e

    # Collect pretraining text negatives (general windows + hard windows containing grid symbols)
    tdata = TokenData(data_dir)
    txt_gen = tdata.sequential_batch(24, 128, 0, "cpu")[0]  # 3072 tokens
    seg = np.asarray(tdata._tokens("train")[24 * 128 : 24 * 128 + 20_000_000])
    hard_rows = []
    rng_t = np.random.default_rng(0)
    for tid in uniq_tids:
        at = np.flatnonzero(seg == tid)
        if len(at) == 0:
            continue
        pick = at[np.linspace(0, len(at) - 1, min(6, len(at))).astype(int)]
        for idx in pick:
            s0 = int(np.clip(idx - int(rng_t.integers(10, 118)), 0, len(seg) - 128))
            hard_rows.append(seg[s0 : s0 + 128])
    txt_hard = torch.from_numpy(np.stack(hard_rows).astype(np.int64)) if hard_rows else txt_gen[:4]
    txt_all = torch.cat([txt_gen, txt_hard], dim=0)
    mi_txt, _ = collect_layers(base_model, txt_all, list(cand_blocks), want_resid=False)
    text_mi = {b: mi_txt[b].float().reshape(-1, d_model) for b in cand_blocks}
    # Also keep exact positions of grid tokens inside txt_hard as extra-hard text negatives
    hard_mask = torch.isin(txt_all.reshape(-1), torch.tensor(uniq_tids))
    text_mi_hard = {b: text_mi[b][hard_mask] for b in cand_blocks}

    # Keep compact calibration grid activations (both mi and ro) as stable full-view 81-cell
    # background pool so entity-pure rules generalize across ALL 81 grid positions (not just adj-1)!
    cal_bg_mi: dict[int, torch.Tensor] = {}
    cal_bg_ro: dict[int, torch.Tensor] = {}
    cal_bg_tids = torch.from_numpy(grid_toks[:80]).reshape(-1)  # 80 * 81 = 6480 cells
    for b in cand_blocks:
        cal_bg_mi[b] = mi_cal[b][:80, GRID_POS, :].float().reshape(-1, d_model)
        cal_bg_ro[b] = ro_cal[b][:80, GRID_POS, :].float().reshape(-1, d_model)

    return {
        "role_tids": role_tids,
        "role_chars": {k: tok.decode([v]) for k, v in role_tids.items()},
        "stats": {tok.decode([k]): v for k, v in stats.items()},
        "proto_ro": proto_ro,
        "e_const": e_const,
        "text_mi": text_mi,
        "text_mi_hard": text_mi_hard,
        "cal_bg_mi": cal_bg_mi,
        "cal_bg_ro": cal_bg_ro,
        "cal_bg_tids": cal_bg_tids,
        "base_grid_tok_freq": {tid: float((grid_toks == tid).mean()) for tid in uniq_tids},
    }


# ---------------------------------------------------------------------------
# 2. Online Death Rewind + Curiosity Exploration Experience Collector
# ---------------------------------------------------------------------------


def collect_experience(
    model,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    base_attract_tid: int | None = None,
    target_deaths: int = 18,
    target_pos: int = 12,
    max_episodes: int = 25,
    max_steps_per_ep: int = 120,
    curiosity_prob: float = 0.08,
    seed_start: int = 25_000_000,
    temp: float = 0.5,
) -> dict:
    """Run the creature in the mutated sandbox with 1-step death rewind and occasional curiosity probes.

    Returns counterfactual experience lists:
      - death_events: {view, heading, died_act, safe_alts, death_cause}
      - reward_events: {view, heading, act, orig_prob} (unexpected food eaten!)
      - safe_surprise_events: {view, heading, act, orig_prob} (base thought lethal, actually survived!)
      - safe_steps: {view, heading, act} (ordinary surviving steps for stability / negatives)
    """
    rng_act = np.random.default_rng(seed_start + 999)
    death_events: list[dict] = []
    reward_events: list[dict] = []
    safe_surprise_events: list[dict] = []
    safe_steps: list[dict] = []
    total_steps = 0

    for ep in range(max_episodes):
        if len(death_events) >= target_deaths and (len(reward_events) >= target_pos or ep >= 4):
            break
        w = evo.random_world(np.random.default_rng(seed_start + ep), rules)
        for _ in range(max_steps_per_ep):
            if len(death_events) >= target_deaths + 4:
                break
            if len(death_events) >= target_deaths and len(reward_events) >= target_pos and len(safe_steps) >= 80:
                break
            view = w.observe()
            heading = w.heading
            probs = predict_probs(model, tok, act_ids, [view], [heading])[0]
            total_steps += 1

            # Decide whether to take a curiosity step (explore a non-chosen adjacent direction)
            did_curiosity = False
            if float(rng_act.random()) < curiosity_prob and len(reward_events) < target_pos * 2:
                # Sample among the 4 move directions (preferring non-wall / moderate-or-low prob cells)
                # Note: learner does NOT know what symbols mean; only avoids obvious zero-progress bumps
                cands = [i for i in range(4) if probs[i] > 1e-3]
                if not cands:
                    cands = [0, 1, 2, 3]
                # Slightly explore low-prob directions too (to discover newly edible/safe tiles)
                if float(rng_act.random()) < 0.35:
                    act = evo.ACTIONS[int(rng_act.integers(4))]
                else:
                    act = evo.ACTIONS[cands[int(rng_act.integers(len(cands)))]]
                did_curiosity = True
            else:
                if temp > 0:
                    p_t = np.power(np.clip(probs, 1e-9, 1.0), 1.0 / temp)
                    p_t /= p_t.sum()
                    act = evo.ACTIONS[int(rng_act.choice(len(evo.ACTIONS), p=p_t))]
                else:
                    act = evo.ACTIONS[int(np.argmax(probs))]

            act_i = evo.ACTIONS.index(act)
            orig_p = float(probs[act_i])
            w_prev = w.copy()
            info = w.step(act)

            if not info["alive"]:
                if info["death_cause"] == "starve":
                    break
                # DEATH REWIND (1 step back): try all other 4 actions to find safe counterfactuals!
                safe_alts = []
                alt_worlds = {}
                for alt in evo.ACTIONS:
                    if alt == act:
                        continue
                    w_try = w_prev.copy()
                    # Test 2 random trials for stochastic predator/wolf moves so safe_alt is truly safe
                    ok_all = True
                    for trial in range(2):
                        wt = w_prev.copy()
                        wt.rng = np.random.default_rng(int(rng_act.integers(0, 2**31 - 1)))
                        inf_t = wt.step(alt)
                        if not inf_t["alive"] or inf_t["bumped"]:
                            ok_all = False
                            break
                        if trial == 0:
                            w_try = wt
                    if ok_all:
                        safe_alts.append(alt)
                        alt_worlds[alt] = w_try
                # Record death event even if did_curiosity (unless orig_p was tiny -> base already avoided it!)
                if not did_curiosity or orig_p >= 0.08:
                    death_events.append(
                        {
                            "view": view.copy(),
                            "heading": heading,
                            "died_act": act,
                            "safe_alts": safe_alts,
                            "orig_p": orig_p,
                            "death_cause": info["death_cause"],
                        }
                    )
                if safe_alts:
                    # Survive via rewind and keep exploring!
                    chosen_alt = safe_alts[int(rng_act.integers(len(safe_alts)))]
                    w = alt_worlds[chosen_alt]
                else:
                    break
            else:
                # Alive! Check for positive surprises:
                # 1) Unexpected food reward: ate a tile that is NOT the base's innate attract prototype!
                stepped_tid = tok.token_to_id(str(view[4 + evo.ACTION_DELTAS[act][0], 4 + evo.ACTION_DELTAS[act][1]]))
                is_new_food = info["ate"] and (
                    (base_attract_tid is not None and stepped_tid != base_attract_tid)
                    or (base_attract_tid is None and orig_p < 0.60)
                )
                if is_new_food:
                    reward_events.append(
                        {
                            "view": view.copy(),
                            "heading": heading,
                            "act": act,
                            "orig_p": orig_p,
                        }
                    )
                # 2) Unexpected survival on a tile base strongly avoided (orig_p < 0.005, non-bump)
                elif did_curiosity and not info["bumped"] and orig_p < 0.005 and act != "S":
                    safe_surprise_events.append(
                        {
                            "view": view.copy(),
                            "heading": heading,
                            "act": act,
                            "orig_p": orig_p,
                        }
                    )
                elif not did_curiosity and not info["bumped"] and len(safe_steps) < 160:
                    safe_steps.append({"view": view.copy(), "heading": heading, "act": act})

    return {
        "death_events": death_events,
        "reward_events": reward_events,
        "safe_surprise_events": safe_surprise_events,
        "safe_steps": safe_steps,
        "total_steps": total_steps,
    }


# ---------------------------------------------------------------------------
# 3. SwiGLU Unit Fitting & Compilation (zero runtime hooks, text-safe)
# ---------------------------------------------------------------------------


def compile_swiglu_ramps(
    W_read: torch.Tensor,
    bias_shift: torch.Tensor,
    alpha: torch.Tensor,
    e_const: torch.Tensor,
    u_write: torch.Tensor,
    k_sharp: float = 4.0,
    ramp_width: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile M gated [0, 1] ramps into 2*M real bias-free SwiGLU neurons inside `blocks[b].mlp`.

    For each ramp m in 0..M-1:
        s_m(x) = x @ W_read[m] + bias_shift[m] * (x @ e_const)
        g_m(x) = clip_smooth(s_m(x) / ramp_width, 0, 1)
               ≈ (silu(k * s_m(x)) - silu(k * (s_m(x) - ramp_width))) / (k * ramp_width)
    Output added to residual stream:
        sum_m alpha[m] * g_m(x) * (x @ e_const) * u_write
    """
    M, d_model = W_read.shape
    gates, ups, downs = [], [], []
    denom = k_sharp * ramp_width
    for m in range(M):
        w = W_read[m]
        b0 = float(bias_shift[m])
        a_m = float(alpha[m])
        # Neuron 1: +silu(k * (w + b0*e)) * (e / denom) -> +(a_m * u_write)
        g1 = k_sharp * (w + b0 * e_const)
        u1 = e_const / denom
        d1 = a_m * u_write
        # Neuron 2: -silu(k * (w + (b0 - ramp_width)*e)) * (e / denom) -> +(a_m * u_write)
        g2 = k_sharp * (w + (b0 - ramp_width) * e_const)
        u2 = -e_const / denom
        d2 = a_m * u_write
        gates.extend([g1, g2])
        ups.extend([u1, u2])
        downs.extend([d1, d2])
    return torch.stack(gates, 0), torch.stack(ups, 0), torch.stack(downs, 1)


def fit_swiglu_detector(
    X_pos: torch.Tensor,
    X_neg: torch.Tensor,
    X_txt: torch.Tensor,
    X_txt_hard: torch.Tensor,
    e_const: torch.Tensor,
    M: int = 1,
    steps: int = 250,
    lr: float = 3e-2,
    wd: float = 1e-2,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Fit M-ramp SwiGLU detector f(x) in [0, 1] with strict text-silence constraint.

    Stage 1 (convex BCE warmup): prevents dead-SiLU saturation by cleanly separating
    X_pos (logits > +2) from X_neg / X_txt / X_txt_hard (logits < -2).
    Stage 2 (exact SwiGLU ramp polish): calibrates output f(x) to 1.0 on X_pos and ~0.0 on X_neg/text.
    """
    dev = "cuda"
    d_model = X_pos.shape[1]
    Xp = X_pos.float().to(dev)
    Xn = X_neg.float().to(dev)
    Xt = X_txt.float().to(dev)
    Xth = X_txt_hard.float().to(dev) if len(X_txt_hard) > 0 else Xt[:1]
    ec = e_const.float().to(dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    diff = Xp.mean(0) - Xn.mean(0)
    diff = diff / (diff.norm() + 1e-6)
    W = nn.Parameter(diff.unsqueeze(0).repeat(M, 1) + 0.05 * torch.randn((M, d_model), generator=gen, device=dev))
    p_mid = float((Xp @ diff).mean())
    n_mid = float((Xn @ diff).mean())
    b_shift = nn.Parameter(torch.full((M,), -0.5 * (p_mid + n_mid), device=dev))
    alpha = nn.Parameter(torch.full((M,), 1.0 / M, device=dev))

    # Stage 1: BCE warmup (strictly non-vanishing gradients)
    opt1 = torch.optim.AdamW([W, b_shift], lr=lr, weight_decay=wd)
    for _ in range(180):
        opt1.zero_grad()
        sp = Xp @ W.T + b_shift.unsqueeze(0) * (Xp @ ec).unsqueeze(-1)
        sn = Xn @ W.T + b_shift.unsqueeze(0) * (Xn @ ec).unsqueeze(-1)
        st = Xt @ W.T + b_shift.unsqueeze(0) * (Xt @ ec).unsqueeze(-1)
        sth = Xth @ W.T + b_shift.unsqueeze(0) * (Xth @ ec).unsqueeze(-1)
        # For M > 1, max-pool across ramps on positives, push all ramps negative on negatives/text
        lp = F.binary_cross_entropy_with_logits(sp.max(dim=-1).values if M > 1 else sp.squeeze(-1), torch.ones(len(Xp), device=dev))
        ln = F.binary_cross_entropy_with_logits(sn, torch.zeros_like(sn))
        lt = F.binary_cross_entropy_with_logits(st, torch.zeros_like(st))
        lth = F.binary_cross_entropy_with_logits(sth, torch.zeros_like(sth))
        (lp + 1.5 * ln + 1.5 * lt + 2.5 * lth).backward()
        opt1.step()

    # Rescale logits so ramp [0, 1] sits cleanly in the margin between neg (<= -0.5) and pos (>= +1.5)
    with torch.no_grad():
        sp = Xp @ W.T + b_shift.unsqueeze(0) * (Xp @ ec).unsqueeze(-1)
        sn = Xn @ W.T + b_shift.unsqueeze(0) * (Xn @ ec).unsqueeze(-1)
        p_ref = float(sp.mean())
        n_ref = float(torch.quantile(sn, 0.98))
        span = max(0.5, p_ref - n_ref)
        scale = 2.0 / span
        W.mul_(scale)
        b_shift.mul_(scale).add_(0.5 - 0.5 * scale * (p_ref + n_ref))

    # Stage 2: Exact SwiGLU ramp polish
    k_sharp = 4.0
    ramp_w = 1.0
    opt2 = torch.optim.AdamW([W, b_shift, alpha], lr=1e-2, weight_decay=wd)

    def eval_f(X):
        e_val = (X @ ec).unsqueeze(-1)
        s = X @ W.T + b_shift.unsqueeze(0) * e_val
        g = (F.silu(k_sharp * s) - F.silu(k_sharp * (s - ramp_w * e_val))) / (k_sharp * ramp_w)
        out = (g * alpha.unsqueeze(0)).sum(-1) * e_val.squeeze(-1)
        return out, s

    for _ in range(steps):
        opt2.zero_grad()
        fp, _ = eval_f(Xp)
        fn, _ = eval_f(Xn)
        ft, st = eval_f(Xt)
        fth, sth = eval_f(Xth)
        loss_p = F.mse_loss(fp, torch.ones_like(fp))
        loss_n = F.mse_loss(fn, torch.zeros_like(fn))
        loss_t = (ft**2).mean() + 0.3 * F.relu(st + 0.5).pow(2).mean()
        loss_th = (fth**2).mean() + 0.8 * F.relu(sth + 0.5).pow(2).mean()
        (loss_p + 1.5 * loss_n + 2.0 * loss_t + 3.0 * loss_th).backward()
        opt2.step()

    with torch.no_grad():
        fp, _ = eval_f(Xp)
        fn, _ = eval_f(Xn)
        ft, _ = eval_f(Xt)
        fth, _ = eval_f(Xth)
        diag = {
            "pos_mean": round(float(fp.mean()), 4),
            "pos_min": round(float(fp.min()), 4),
            "neg_max": round(float(fn.max()), 4),
            "neg_p99": round(float(torch.quantile(fn, 0.99)), 4),
            "txt_max": round(float(max(ft.abs().max(), fth.abs().max())), 5),
        }
    return W.detach().cpu(), b_shift.detach().cpu(), alpha.detach().cpu(), diag


# ---------------------------------------------------------------------------
# 4. Automatic Attribution & Out-of-Sample Unit Selection (L1 / L2 / L3 / L4)
# ---------------------------------------------------------------------------


def _score_candidate_unit(
    base_sd,
    base_cfg,
    existing_units: list[dict],
    cand_unit: dict,
    tok,
    act_ids: list[int],
    val_deaths: list[dict],
    val_safe: list[dict],
    val_rewards: list[dict],
    val_safe_surp: list[dict],
    mode: str,
    culprit_tid: int | None = None,
) -> dict:
    """Evaluate a compiled candidate unit directly on held-out counterfactuals & safe base steps."""
    m, _, _ = assemble_direct(base_sd, base_cfg, existing_units + [cand_unit])
    res = {"mode": mode}

    # 1. Stability on ordinary surviving steps (must NOT break normal paramecium behavior!)
    if val_safe:
        vs = [e["view"] for e in val_safe]
        hs = [e["heading"] for e in val_safe]
        probs = predict_probs(m, tok, act_ids, vs, hs)
        kept = sum(evo.ACTIONS[int(np.argmax(p))] == e["act"] for p, e in zip(probs, val_safe))
        res["safe_keep"] = kept / len(val_safe)
    else:
        res["safe_keep"] = 1.0

    # 2. Mode-specific counterfactual success
    if mode == "death_avoid":
        vs = [e["view"] for e in val_deaths]
        hs = [e["heading"] for e in val_deaths]
        probs = predict_probs(m, tok, act_ids, vs, hs)
        avoided = 0
        chose_safe = 0
        for p, e in zip(probs, val_deaths):
            a = evo.ACTIONS[int(np.argmax(p))]
            if a != e["died_act"]:
                avoided += 1
            if e["safe_alts"] and a in e["safe_alts"]:
                chose_safe += 1
        res["avoid_rate"] = avoided / max(1, len(val_deaths))
        res["safe_alt_rate"] = chose_safe / max(1, len(val_deaths))
        # For culprit/chaser remapping (channel B), also check distance-2..3 flee response!
        flee_score = 0.0
        if culprit_tid is not None:
            # Check on val_deaths + val_safe where culprit appears at distance 2..3
            all_ev = val_deaths + val_safe
            xs = encode_views(tok, [e["view"] for e in all_ev], [e["heading"] for e in all_ev])
            gt = xs[:, GRID_POS].numpy()
            ps = predict_probs(m, tok, act_ids, [e["view"] for e in all_ev], [e["heading"] for e in all_ev])
            flee_vals = []
            for i in range(len(all_ev)):
                g = gt[i].reshape(9, 9)
                rs, cs = np.where(g == culprit_tid)
                for r, c in zip(rs, cs):
                    dr, dc = r - 4, c - 4
                    if 1 <= abs(dr) + abs(dc) <= 3:
                        p = ps[i]
                        pt = (p[0] if dr < 0 else (p[1] if dr > 0 else 0.0)) + (
                            p[2] if dc < 0 else (p[3] if dc > 0 else 0.0)
                        )
                        pa = (p[1] if dr < 0 else (p[0] if dr > 0 else 0.0)) + (
                            p[3] if dc < 0 else (p[2] if dc > 0 else 0.0)
                        )
                        flee_vals.append(pa - pt)
            flee_score = float(np.mean(flee_vals)) if flee_vals else 0.0
        res["flee_score"] = flee_score
        # Pure objective score: counterfactual safe avoidance + preserve ordinary surviving moves
        # (No artificial flee bonus: static hazards win via higher safe_keep; chasers win via higher safe_alt_rate!)
        res["score"] = 0.65 * res["safe_alt_rate"] + 0.35 * res["safe_keep"]
    elif mode == "reward_seek":
        vs = [e["view"] for e in val_rewards]
        hs = [e["heading"] for e in val_rewards]
        probs = predict_probs(m, tok, act_ids, vs, hs)
        hit = sum(evo.ACTIONS[int(np.argmax(p))] == e["act"] for p, e in zip(probs, val_rewards))
        mean_p = float(np.mean([p[evo.ACTIONS.index(e["act"])] for p, e in zip(probs, val_rewards)]))
        res["seek_rate"] = hit / max(1, len(val_rewards))
        res["mean_p"] = mean_p
        # Preserve avoidance of already-learned deaths!
        death_ok = 1.0
        if val_deaths:
            pd = predict_probs(m, tok, act_ids, [e["view"] for e in val_deaths], [e["heading"] for e in val_deaths])
            death_ok = sum(evo.ACTIONS[int(np.argmax(p))] != e["died_act"] for p, e in zip(pd, val_deaths)) / len(
                val_deaths
            )
        res["death_keep"] = death_ok
        res["score"] = 0.55 * res["seek_rate"] + 0.25 * mean_p + 0.20 * death_ok
    else:  # safe_surprise
        vs = [e["view"] for e in val_safe_surp]
        hs = [e["heading"] for e in val_safe_surp]
        probs = predict_probs(m, tok, act_ids, vs, hs)
        mean_p = float(np.mean([p[evo.ACTIONS.index(e["act"])] for p, e in zip(probs, val_safe_surp)]))
        res["mean_p"] = mean_p
        res["score"] = 0.6 * min(1.0, mean_p * 4.0) + 0.4 * res["safe_keep"]

    del m
    torch.cuda.empty_cache()
    return res


def _detect_culprit_near_death(
    death_events: list[dict], safe_steps: list[dict], tok, base_role_tids: dict[str, int]
) -> tuple[int | None, float]:
    """Zero-hardcoded statistical attribution for chaser/predator deaths (Channel B).

    Looks at tokens within Manhattan distance <= 1 of the cell '@' tried to step onto at death,
    and checks if any non-base-predator token is strongly enriched relative to safe steps.
    """
    x_d = encode_views(tok, [e["view"] for e in death_events], [e["heading"] for e in death_events])
    gt_d = x_d[:, GRID_POS].numpy()
    x_s = encode_views(tok, [e["view"] for e in safe_steps], [e["heading"] for e in safe_steps])
    gt_s = x_s[:, GRID_POS].numpy()

    death_near = Counter()
    safe_near = Counter()
    for i, e in enumerate(death_events):
        g = gt_d[i].reshape(9, 9)
        dr, dc = evo.ACTION_DELTAS[e["died_act"]]
        nr, nc = 4 + dr, 4 + dc
        seen = set()
        for r in range(max(0, nr - 1), min(9, nr + 2)):
            for c in range(max(0, nc - 1), min(9, nc + 2)):
                if abs(r - nr) + abs(c - nc) <= 1:
                    seen.add(int(g[r, c]))
        for tid in seen:
            death_near[tid] += 1

    for i, e in enumerate(safe_steps):
        g = gt_s[i].reshape(9, 9)
        dr, dc = evo.ACTION_DELTAS[e["act"]]
        nr, nc = 4 + dr, 4 + dc
        seen = set()
        for r in range(max(0, nr - 1), min(9, nr + 2)):
            for c in range(max(0, nc - 1), min(9, nc + 2)):
                if abs(r - nr) + abs(c - nc) <= 1:
                    seen.add(int(g[r, c]))
        for tid in seen:
            safe_near[tid] += 1

    nd = max(1, len(death_events))
    ns = max(1, len(safe_steps))
    best_tid, best_enrich = None, 0.0
    # Exclude only the base safe background & already-known base predator/hazard
    skip = {base_role_tids["safe"], base_role_tids["repel"], base_role_tids["hazard"]}
    for tid, cnt in death_near.items():
        if tid in skip:
            continue
        p_d = cnt / nd
        p_s = (safe_near[tid] + 0.5) / (ns + 1.0)
        enrich = p_d / p_s
        if p_d >= 0.45 and enrich > best_enrich:
            best_enrich = enrich
            best_tid = tid
    return best_tid, best_enrich


def grow_evolution_units(
    base_sd,
    base_cfg,
    existing_units: list[dict],
    tok,
    act_ids: list[int],
    protos: dict,
    exp: dict,
    rules_for_live_select: evo.WorldRules,
    cand_blocks: tuple[int, ...] = (0, 1, 2),
) -> tuple[list[dict], dict]:
    """Automatically grow SwiGLU neurons from counterfactual experience (zero rule names used).

    Supports multi-round incremental growth: starts from `existing_units` and appends at most one
    new negative-branch unit and/or one new positive-branch unit if they pass both counterfactual
    validation and live short-rollout verification in the current world.
    """
    cur_model, _, _ = assemble_direct(base_sd, base_cfg, existing_units)
    deaths = exp["death_events"]
    rewards = exp["reward_events"]
    safe_surp = exp["safe_surprise_events"]
    safes = exp["safe_steps"]

    def split_ev(lst):
        if len(lst) <= 2:
            return lst, lst
        k = max(2, int(round(len(lst) * 0.6)))
        return lst[:k], lst[k:]

    tr_d, va_d = split_ev(deaths)
    tr_r, va_r = split_ev(rewards)
    tr_ss, va_ss = split_ev(safe_surp)
    tr_s, va_s = split_ev(safes)

    def collect_ev_acts(ev_list):
        if not ev_list:
            return None, None, None
        x = encode_views(tok, [e["view"] for e in ev_list], [e["heading"] for e in ev_list])
        mi, ro = collect_layers(cur_model, x, list(cand_blocks), want_resid=True)
        return x, mi, ro

    x_d, mi_d, ro_d = collect_ev_acts(tr_d)
    x_s, mi_s, ro_s = collect_ev_acts(tr_s)
    x_r, mi_r, ro_r = collect_ev_acts(tr_r)

    units: list[dict] = list(existing_units)
    logs: dict = {"neg_branch": None, "pos_branch": None}

    def live_verify(cand_units: list[dict], n_ep: int = 8, steps: int = 90) -> dict:
        m, _, _ = assemble_direct(base_sd, base_cfg, cand_units)
        s, _ = ee.eval_rollouts_batched(m, tok, act_ids, n_ep, steps, rules_for_live_select, 24_500_000, temp=0.5)
        del m
        torch.cuda.empty_cache()
        return s

    # =========================================================================
    # Branch 1: Negative surprises (Deaths -> Hazard avoidance or Chaser remap)
    # Only grow another negative unit if we don't have one yet or deaths remain frequent
    # =========================================================================
    has_neg_unit = any(u.get("target_proto") in ("hazard", "repel") for u in existing_units)
    if len(tr_d) >= 3 and (not has_neg_unit or len(deaths) >= 12):
        culprit_tid, culprit_enrich = _detect_culprit_near_death(tr_d, tr_s, tok, protos["role_tids"])
        stepped_tids = [int(x_d[i, ADJ_PROMPT_POS[e["died_act"]]]) for i, e in enumerate(tr_d)]
        step_dom_tid, step_dom_cnt = Counter(stepped_tids).most_common(1)[0]
        step_purity = step_dom_cnt / len(tr_d)

        candidates = []
        for b in cand_blocks:
            e_c = protos["e_const"][b]
            X_txt = protos["text_mi"][b]
            X_txt_h = protos["text_mi_hard"][b]

            # Channel A: Stepped-cell danger (handles static hazards like toxic mushroom / toxic star / swarm)
            pos_mi_A = torch.stack([mi_d[b][i, ADJ_PROMPT_POS[e["died_act"]]].float() for i, e in enumerate(tr_d)])
            pos_ro_A = torch.stack([ro_d[b][i, ADJ_PROMPT_POS[e["died_act"]]].float() for i, e in enumerate(tr_d)])
            bg_mi = protos["cal_bg_mi"][b]
            bg_ro = protos["cal_bg_ro"][b]
            bg_tids = protos["cal_bg_tids"]
            # If death events are entity-pure (>70% same token), include all 81-cell positions of that
            # token from calibration frames so the detector generalizes across the entire 9x9 view!
            if step_purity > 0.7:
                same_idx = torch.nonzero(bg_tids == step_dom_tid, as_tuple=False).squeeze(-1)[:120]
                if len(same_idx) > 0:
                    pos_mi_A = torch.cat([pos_mi_A, bg_mi[same_idx]], dim=0)
                    pos_ro_A = torch.cat([pos_ro_A, bg_ro[same_idx]], dim=0)
            neg_list_A = []
            for i, e in enumerate(tr_d):
                for alt in e["safe_alts"]:
                    neg_list_A.append(mi_d[b][i, ADJ_PROMPT_POS[alt]].float())
            for i, e in enumerate(tr_s):
                neg_list_A.append(mi_s[b][i, ADJ_PROMPT_POS[e["act"]]].float())
            bg_mask = (bg_tids != step_dom_tid) if step_purity > 0.7 else torch.ones_like(bg_tids, dtype=torch.bool)
            bg_idx = torch.nonzero(bg_mask, as_tuple=False).squeeze(-1)[::4][:900]
            X_neg_A = torch.cat([torch.stack(neg_list_A), bg_mi[bg_idx]], dim=0) if neg_list_A else bg_mi[bg_idx]

            m_choices = (1,) if step_purity > 0.75 else (1, 3)
            for M in m_choices:
                W, b_sh, alp, diag = fit_swiglu_detector(pos_mi_A, X_neg_A, X_txt, X_txt_h, e_c, M=M, seed=b * 10 + M)
                # Reject spurious classifiers that fire widely on negatives (e.g. step_purity low on chasers)
                if diag["neg_p99"] > 0.25 or diag["pos_mean"] < 0.70:
                    continue
                u_haz = protos["proto_ro"][b]["hazard"] - pos_ro_A.mean(0)
                for c_scale in (0.9, 1.2, 1.5):
                    g, u, d = compile_swiglu_ramps(W, b_sh, alp, e_c, c_scale * u_haz)
                    unit = {
                        "name": f"neg_step_b{b}_M{M}_c{c_scale}",
                        "channel": "step_hazard",
                        "target_proto": "hazard",
                        "block": b,
                        "cur": (g, u, d),
                        "prev": None,
                        "neurons": int(len(g)),
                        "c": c_scale,
                        "fit_diag": diag,
                    }
                    sc = _score_candidate_unit(
                        base_sd, base_cfg, units, unit, tok, act_ids, va_d, va_s, va_r, va_ss, "death_avoid"
                    )
                    candidates.append((sc["safe_alt_rate"], sc["score"], unit, sc))

            # Channel B: Nearby enriched entity remap -> repel / hazard (handles chasers like wolf_awakens!)
            if culprit_tid is not None and culprit_enrich >= 2.5 and b in (0, 1):
                pos_mi_B, pos_ro_B = [], []
                for x_cur, mi_cur, ro_cur in ((x_d, mi_d, ro_d), (x_s, mi_s, ro_s)):
                    if x_cur is None:
                        continue
                    gt = x_cur[:, GRID_POS]
                    for i in range(len(x_cur)):
                        for gi in range(81):
                            if int(gt[i, gi]) == culprit_tid:
                                pos_mi_B.append(mi_cur[b][i, GRID_POS[gi]].float())
                                pos_ro_B.append(ro_cur[b][i, GRID_POS[gi]].float())
                bg_mi = protos["cal_bg_mi"][b]
                bg_tids = protos["cal_bg_tids"]
                bg_idx = torch.nonzero(bg_tids != culprit_tid, as_tuple=False).squeeze(-1)[::4][:1000]
                if len(pos_mi_B) >= 4:
                    Xp_B = torch.stack(pos_mi_B)
                    Xr_B = torch.stack(pos_ro_B)
                    Xn_B = bg_mi[bg_idx]
                    W, b_sh, alp, diag = fit_swiglu_detector(Xp_B, Xn_B, X_txt, X_txt_h, e_c, M=1, seed=100 + b)
                    if diag["neg_p99"] <= 0.25 and diag["pos_mean"] >= 0.70:
                        for target_p in ("repel", "hazard"):
                            u_dir = protos["proto_ro"][b][target_p] - Xr_B.mean(0)
                            for c_scale in (1.0, 1.3):
                                g, u, d = compile_swiglu_ramps(W, b_sh, alp, e_c, c_scale * u_dir)
                                unit = {
                                    "name": f"neg_remap_{target_p}_b{b}_c{c_scale}",
                                    "channel": "entity_remap",
                                    "target_proto": target_p,
                                    "culprit_char": tok.decode([culprit_tid]),
                                    "block": b,
                                    "cur": (g, u, d),
                                    "prev": None,
                                    "neurons": int(len(g)),
                                    "c": c_scale,
                                    "fit_diag": diag,
                                }
                                sc = _score_candidate_unit(
                                    base_sd,
                                    base_cfg,
                                    units,
                                    unit,
                                    tok,
                                    act_ids,
                                    va_d,
                                    va_s,
                                    va_r,
                                    va_ss,
                                    "death_avoid",
                                    culprit_tid=culprit_tid,
                                )
                                candidates.append((sc["safe_alt_rate"], sc["score"], unit, sc))

        if candidates:
            # Shortlist top candidates per (channel, target_proto) by counterfactual score, then pick winner
            # directly by live survival & steps in the actual world (eliminates proxy bias!)
            by_kind: dict[tuple[str, str], list] = {}
            for item in candidates:
                key = (item[2]["channel"], item[2]["target_proto"])
                by_kind.setdefault(key, []).append(item)
            shortlist = []
            for key, lst in by_kind.items():
                lst.sort(key=lambda t: (round(t[0], 3), round(t[1], 3), -t[2]["block"]), reverse=True)
                shortlist.extend(lst[:2])

            base_live = live_verify(units)
            best_live_key = (-1.0, -1.0, -1.0)
            best_choice = None
            for _, _, cand_u, cand_sc in shortlist:
                lv = live_verify(units + [cand_u])
                # Live objective: primarily survive (avg_steps + alive_rate), secondarily eat food
                l_key = (round(lv["avg_steps"] + 50.0 * lv["alive_rate"], 2), round(lv["avg_food"], 2), -cand_u["block"])
                if l_key > best_live_key:
                    best_live_key = l_key
                    best_choice = (cand_u, cand_sc, lv)

            assert best_choice is not None
            best_unit, best_sc, best_lv = best_choice
            if best_lv["avg_steps"] > base_live["avg_steps"] + 10.0 or best_lv["alive_rate"] > base_live["alive_rate"] + 0.15:
                units.append(best_unit)
                logs["neg_branch"] = {
                    "accepted": True,
                    "chosen": {k: v for k, v in best_unit.items() if k not in ("cur", "prev")},
                    "val": best_sc,
                    "live_before": base_live,
                    "live_after": best_lv,
                    "culprit_enrich": round(culprit_enrich, 2),
                    "step_purity": round(step_purity, 3),
                }
            else:
                logs["neg_branch"] = {"accepted": False, "live_before": base_live, "best_live": best_lv}

    # =========================================================================
    # Branch 2: Positive surprises (New Food -> Attract)
    # =========================================================================
    if len(tr_r) >= 3:
        stepped_r_tids = [int(x_r[i, ADJ_PROMPT_POS[e["act"]]]) for i, e in enumerate(tr_r)]
        dom_r_tid, dom_r_cnt = Counter(stepped_r_tids).most_common(1)[0]
        r_purity = dom_r_cnt / len(tr_r)
        candidates_pos = []

        # Scan all cand_blocks so live_verify can place pos_attract in parallel with or downstream of
        # any existing negative unit (preventing cascading unit interference: b0 &->* vetoed by b1 *->^!)
        for b in cand_blocks:
            e_c = protos["e_const"][b]
            X_txt = protos["text_mi"][b]
            X_txt_h = protos["text_mi_hard"][b]
            pos_mi = torch.stack([mi_r[b][i, ADJ_PROMPT_POS[e["act"]]].float() for i, e in enumerate(tr_r)])
            pos_ro = torch.stack([ro_r[b][i, ADJ_PROMPT_POS[e["act"]]].float() for i, e in enumerate(tr_r)])

            bg_mi = protos["cal_bg_mi"][b]
            bg_ro = protos["cal_bg_ro"][b]
            bg_tids = protos["cal_bg_tids"]
            # Full-view 81-cell generalization for entity-pure new food (so creature spots it 4 cells away!)
            if r_purity > 0.6:
                same_r = torch.nonzero(bg_tids == dom_r_tid, as_tuple=False).squeeze(-1)[:120]
                if len(same_r) > 0:
                    pos_mi = torch.cat([pos_mi, bg_mi[same_r]], dim=0)
                    pos_ro = torch.cat([pos_ro, bg_ro[same_r]], dim=0)
            bg_mask = (bg_tids != dom_r_tid) if r_purity > 0.6 else torch.ones_like(bg_tids, dtype=torch.bool)
            bg_idx = torch.nonzero(bg_mask, as_tuple=False).squeeze(-1)[::4][:1000]
            X_neg = bg_mi[bg_idx]

            W, b_sh, alp, diag = fit_swiglu_detector(pos_mi, X_neg, X_txt, X_txt_h, e_c, M=1, seed=200 + b)
            if diag["neg_p99"] > 0.25 or diag["pos_mean"] < 0.70:
                continue
            u_att = protos["proto_ro"][b]["attract"] - pos_ro.mean(0)

            for c_scale in (0.9, 1.2, 1.5):
                g, u, d = compile_swiglu_ramps(W, b_sh, alp, e_c, c_scale * u_att)
                unit = {
                    "name": f"pos_attract_b{b}_c{c_scale}",
                    "channel": "reward_attract",
                    "target_proto": "attract",
                    "block": b,
                    "cur": (g, u, d),
                    "prev": None,
                    "neurons": int(len(g)),
                    "c": c_scale,
                    "fit_diag": diag,
                }
                sc = _score_candidate_unit(
                    base_sd, base_cfg, units, unit, tok, act_ids, va_d, va_s, va_r, va_ss, "reward_seek"
                )
                candidates_pos.append((sc["score"], unit, sc))

        if candidates_pos:
            # Keep top candidates per block so live_verify compares parallel/later blocks vs earlier blocks!
            by_b: dict[int, list] = {}
            for item in candidates_pos:
                by_b.setdefault(item[1]["block"], []).append(item)
            short_pos = []
            for b_k, lst in by_b.items():
                lst.sort(key=lambda t: round(t[0], 4), reverse=True)
                short_pos.extend(lst[:2])
            base_live = live_verify(units)
            best_choice = None
            best_key = (-1.0, -1.0)
            for _, cand_u, cand_sc in short_pos:
                lv = live_verify(units + [cand_u])
                l_key = (round(lv["avg_food"] + 0.3 * lv["avg_steps"], 2), round(lv["alive_rate"], 3))
                if l_key > best_key:
                    best_key = l_key
                    best_choice = (cand_u, cand_sc, lv)
            assert best_choice is not None
            best_u, best_sc, best_lv = best_choice
            if best_lv["avg_food"] > base_live["avg_food"] + 2.0 or best_lv["alive_rate"] > base_live["alive_rate"] + 0.15:
                units.append(best_u)
                logs["pos_branch"] = {
                    "accepted": True,
                    "chosen": {k: v for k, v in best_u.items() if k not in ("cur", "prev")},
                    "val": best_sc,
                    "live_before": base_live,
                    "live_after": best_lv,
                }
            else:
                logs["pos_branch"] = {"accepted": False, "live_before": base_live, "best_live": best_lv}

    del cur_model
    torch.cuda.empty_cache()
    return units, logs


# ---------------------------------------------------------------------------
# 5. Reversible Pruning When Rules Revert to Epoch 0
# ---------------------------------------------------------------------------


def prune_obsolete_units(
    base_sd,
    base_cfg,
    units: list[dict],
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    n_eval_eps: int = 16,
    max_steps: int = 140,
    seed_start: int = 26_000_000,
) -> tuple[list[dict], list[dict]]:
    """Prune any grown unit whose removal does NOT increase non-starve kills or hurt foraging."""
    kept = list(units)
    pruned_log = []

    def kill_rate(summary: dict) -> float:
        dc = summary["death_causes"]
        kills = sum(v for k, v in dc.items() if k not in ("None", "starve"))
        return kills / max(1, summary["n"])

    changed = True
    while changed and kept:
        changed = False
        m_cur, _, _ = assemble_direct(base_sd, base_cfg, kept)
        cur_sum, _ = ee.eval_rollouts_batched(m_cur, tok, act_ids, n_eval_eps, max_steps, rules, seed_start, temp=0.5)
        del m_cur
        cur_k = kill_rate(cur_sum)
        for i in range(len(kept)):
            sub = [u for j, u in enumerate(kept) if j != i]
            m_sub, _, _ = assemble_direct(base_sd, base_cfg, sub)
            sub_sum, _ = ee.eval_rollouts_batched(
                m_sub, tok, act_ids, n_eval_eps, max_steps, rules, seed_start, temp=0.5
            )
            del m_sub
            sub_k = kill_rate(sub_sum)
            # Prune if removing unit causes no extra hazard kills and keeps foraging healthy
            if sub_k <= cur_k + 0.07 and sub_sum["avg_food"] >= cur_sum["avg_food"] - 4.0:
                pruned_log.append(
                    {
                        "pruned": kept[i]["name"],
                        "before": {"kills": round(cur_k, 3), "alive": cur_sum["alive_rate"], "food": cur_sum["avg_food"]},
                        "after": {"kills": round(sub_k, 3), "alive": sub_sum["alive_rate"], "food": sub_sum["avg_food"]},
                    }
                )
                kept = sub
                changed = True
                break
        torch.cuda.empty_cache()
    return kept, pruned_log


# ---------------------------------------------------------------------------
# 6. Genuine Single-Timeline Live Online Evolution (ZERO timed switching!)
# ---------------------------------------------------------------------------


def run_live_online_evolution(
    base_sd,
    base_cfg,
    tok,
    act_ids: list[int],
    protos: dict,
    rule_name: str,
    mutated_rules: evo.WorldRules,
    k_death_trigger: int = 8,
    k_reward_trigger: int = 5,
    epoch0_warmup: int = 30,
    post_evolve_steps: int = 150,
    revert_observe_steps: int = 30,
    post_prune_steps: int = 35,
    max_total_steps: int = 900,
    seed: int = 29_000_000,
) -> tuple[list[dict], dict, list[dict], list[dict], dict]:
    """Run ONE genuine continuous 50x50 sandbox timeline where the creature starts at 0 extra neurons,
    experiences deaths/rewinds & food surprises LIVE in this exact world, grows SwiGLU neurons on the
    spot strictly when real experience thresholds are met (NO timed fallback!), hot-swaps the grown
    brain to keep living, and later prunes obsolete neurons LIVE when rules revert to Epoch 0.

    Returns: (evolved_units, grow_meta, kept_after_revert, prune_log, timeline_episode)
    """
    # Use the mutated map's creature counts (e.g. dense beetles for beetle_swarm) from t=0,
    # with all lethal/edible rule mutations turned OFF during Epoch-0 warmup so the transition is seamless.
    warmup_rules = replace(
        evo.EPOCH0_RULES,
        num_beetles=mutated_rules.num_beetles,
        num_wolves=mutated_rules.num_wolves,
        num_predators=mutated_rules.num_predators,
    )
    rng = np.random.default_rng(seed)
    rng_act = np.random.default_rng(seed + 777)
    w = evo.random_world(rng, warmup_rules)

    base_attract_tid = protos["role_tids"]["attract"]
    units: list[dict] = []
    cur_model, _, _ = assemble_direct(base_sd, base_cfg, units)

    live_deaths: list[dict] = []
    live_rewards: list[dict] = []
    live_safe: list[dict] = []
    deaths_since_grow = 0
    rewards_since_grow = 0
    grow_events_log: list[dict] = []

    frames: list[dict] = []
    rewinds = 0
    reward_hits = 0
    stage_label = "第 0 纪元：原始法则（0 外扩神经元）"
    phase = "warmup"  # warmup -> mutated -> post_evolve -> reverted_obs -> pruned
    phase_steps = 0
    evolved_units_snapshot: list[dict] = []
    kept_after_revert: list[dict] = []
    prune_log: list[dict] = []

    def cur_n() -> int:
        return sum(u["neurons"] for u in units)

    def unit_summary(u_list: list[dict]) -> str:
        return ", ".join(f"{u['name']} ({u['neurons']}n)" for u in u_list) or "无"

    for t in range(max_total_steps):
        event_tag = None

        # Phase 0 -> Phase 1: God switches on the mutation at t == epoch0_warmup
        if phase == "warmup" and t == epoch0_warmup:
            phase = "mutated"
            phase_steps = 0
            w.rules = mutated_rules
            stage_label = f"⚡ 法则突变：{rule_name}（未进化，等待真实反馈）"
            event_tag = f"⚡ 上帝开启法则：{rule_name}（未死绝不进化）"

        # Phase 1b -> Phase 2: After living post_evolve_steps with grown neurons, God reverts rules
        elif phase == "post_evolve" and phase_steps >= post_evolve_steps:
            phase = "reverted_obs"
            phase_steps = 0
            evolved_units_snapshot = list(units)
            w.rules = warmup_rules
            stage_label = f"♻️ 法则撤回第 0 纪元（保留 {cur_n()} 神经元观察中）"
            event_tag = "♻️ 上帝撤回法则 → 观察旧神经元是否冗余"

        # Phase 2 -> Phase 3: Live pruning check after observing reverted world
        elif phase == "reverted_obs" and phase_steps >= revert_observe_steps:
            phase = "pruned"
            phase_steps = 0
            kept_after_revert, prune_log = prune_obsolete_units(
                base_sd, base_cfg, units, tok, act_ids, evo.EPOCH0_RULES
            )
            units = list(kept_after_revert)
            del cur_model
            cur_model, _, _ = assemble_direct(base_sd, base_cfg, units)
            stage_label = f"✂️ 剪枝完成：剩余 {cur_n()} 外扩神经元（逐位还原底座）"
            event_tag = f"✂️ 剪掉 {len(prune_log)} 个过时单元 → 剩余 {cur_n()} 神经元"

        elif phase == "pruned" and phase_steps >= post_prune_steps:
            break

        view = w.observe()
        heading = w.heading
        probs = predict_probs(cur_model, tok, act_ids, [view], [heading])[0]
        p_t = np.power(np.clip(probs, 1e-9, 1.0), 1.0 / 0.5)
        p_t /= p_t.sum()
        act = evo.ACTIONS[int(rng_act.choice(len(evo.ACTIONS), p=p_t))]

        w_prev = w.copy()
        info = w.step(act)
        phase_steps += 1

        # Case A: Died from hazard/predator/wolf/swarm -> 1-step LIVE REWIND!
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
                    wt.rng = np.random.default_rng(int(rng_act.integers(0, 2**31 - 1)))
                    inf_t = wt.step(alt)
                    if not inf_t["alive"] or inf_t["bumped"]:
                        ok_all = False
                        break
                    if trial == 0:
                        w_try = wt
                if ok_all and w_try is not None:
                    safe_alts.append(alt)
                    alt_worlds[alt] = w_try

            if phase in ("mutated", "post_evolve"):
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
                deaths_since_grow += 1

            rewind_msg = f"💀 死亡({info['death_cause']}) → ⏪ 倒带1步重试 (#{rewinds})"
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
                    "event": rewind_msg,
                    "neurons": cur_n(),
                    "rewinds": rewinds,
                }
            )
            if safe_alts:
                w = alt_worlds[safe_alts[int(rng_act.integers(len(safe_alts)))]]
            else:
                # Completely boxed in: rewind and teleport only if impossible to escape
                w = w_prev
                w.energy = w.rules.max_energy
        elif not info["alive"] and info["death_cause"] == "starve":
            # Starved while learning (e.g. diet_flip before finding new food): revive energy on the spot to keep evolving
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
                    "event": "🪫 饥饿补充能量继续探索（保留已学神经元）",
                    "neurons": cur_n(),
                    "rewinds": rewinds,
                }
            )
        else:
            # Survived this step! Check for LIVE new-food positive surprise
            stepped_tid = tok.token_to_id(str(view[4 + evo.ACTION_DELTAS[act][0], 4 + evo.ACTION_DELTAS[act][1]]))
            is_new_food = (
                phase in ("mutated", "post_evolve")
                and info["ate"]
                and stepped_tid != base_attract_tid
            )
            if is_new_food:
                reward_hits += 1
                rewards_since_grow += 1
                live_rewards.append(
                    {
                        "view": view.copy(),
                        "heading": heading,
                        "act": act,
                        "orig_p": float(probs[evo.ACTIONS.index(act)]),
                    }
                )
                if event_tag is None:
                    event_tag = f"✨ 意外吃到新食物 (#{reward_hits})"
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
                    "neurons": cur_n(),
                    "rewinds": rewinds,
                }
            )

        # STRICTLY EVENT-DRIVEN ONLINE GROWTH (ZERO timed trigger!)
        has_pos_unit = any(u.get("target_proto") == "attract" for u in units)
        want_neg_grow = phase == "mutated" and deaths_since_grow >= k_death_trigger
        want_pos_grow = phase in ("mutated", "post_evolve") and (not has_pos_unit) and rewards_since_grow >= k_reward_trigger

        if want_neg_grow or want_pos_grow:
            exp_live = {
                "death_events": list(live_deaths) if want_neg_grow else [],
                "reward_events": list(live_rewards) if want_pos_grow else [],
                "safe_surprise_events": [],
                "safe_steps": list(live_safe),
                "total_steps": t + 1,
            }
            prev_n_units = len(units)
            prev_n_neurons = cur_n()
            units, glog = grow_evolution_units(
                base_sd, base_cfg, units, tok, act_ids, protos, exp_live, mutated_rules
            )
            if want_neg_grow:
                deaths_since_grow = 0
            if want_pos_grow:
                rewards_since_grow = 0

            if len(units) > prev_n_units:
                del cur_model
                cur_model, _, _ = assemble_direct(base_sd, base_cfg, units)
                added = cur_n() - prev_n_neurons
                trigger_src = (
                    f"{len(live_deaths)}次死亡倒带" if want_neg_grow else f"{len(live_rewards)}次新食物惊喜"
                )
                stage_label = f"🧬 在线进化！共 {cur_n()} 神经元 [{unit_summary(units)}]"
                grow_events_log.append(
                    {
                        "frame": len(frames) - 1,
                        "trigger": trigger_src,
                        "added_neurons": added,
                        "total_neurons": cur_n(),
                        "grow_log": glog,
                    }
                )
                frames[-1]["stage"] = stage_label
                frames[-1]["neurons"] = cur_n()
                frames[-1]["event"] = f"🧬 现场进化！基于{trigger_src}长出 +{added} 神经元"
                if phase == "mutated":
                    phase = "post_evolve"
                    phase_steps = 0
                elif phase == "post_evolve":
                    # Give extra post-evolution steps after a second (positive-branch) growth!
                    phase_steps = min(phase_steps, 20)

    if not evolved_units_snapshot:
        evolved_units_snapshot = list(units)
        kept_after_revert, prune_log = prune_obsolete_units(
            base_sd, base_cfg, evolved_units_snapshot, tok, act_ids, evo.EPOCH0_RULES
        )

    del cur_model
    torch.cuda.empty_cache()

    n_final = sum(u["neurons"] for u in evolved_units_snapshot)
    timeline_ep = {
        "label": f"真实在线演化:{rule_name} (死{rewinds}次→+{n_final}n)",
        "seed": seed,
        "steps": len(frames),
        "alive": True,
        "death_cause": None,
        "food_eaten": w.food_eaten,
        "bumps": 0,
        "opt_acc": 1.0,
        "safe_acc": 1.0,
        "fog_radius": None,
        "map_size": w.rules.map_size,
        "max_energy": w.rules.max_energy,
        "frames": frames,
    }
    grow_meta = {
        "live_deaths": len(live_deaths),
        "live_rewards": len(live_rewards),
        "total_rewinds_in_timeline": rewinds,
        "total_timeline_steps": len(frames),
        "grow_events": grow_events_log,
    }
    return evolved_units_snapshot, grow_meta, kept_after_revert, prune_log, timeline_ep


def run_one_mutation(
    rule_name: str,
    base_sd,
    base_cfg,
    tok,
    act_ids: list[int],
    ck_meta: dict,
    protos: dict,
    out_dir: Path,
    eval_eps: int = 24,
    eval_steps: int = 200,
) -> tuple[dict, dict]:
    t0 = time.time()
    rules = MUTATION_RULES[rule_name]
    print(f"\n==================== 19b LIVE [{rule_name}] ====================")

    # 1. Baseline in mutated world (before evolution, on independent held-out evaluation seeds)
    m_base, _, _ = assemble_direct(base_sd, base_cfg, [])
    base_mut, _ = ee.eval_rollouts_batched(m_base, tok, act_ids, eval_eps, eval_steps, rules, 23_000_000, temp=0.5)
    print(
        f"  [Before] alive={base_mut['alive_rate']:.2f} steps={base_mut['avg_steps']:.1f} "
        f"food={base_mut['avg_food']:.1f} causes={base_mut['death_causes']}"
    )
    del m_base
    torch.cuda.empty_cache()

    # 2 & 3. Genuine single-timeline LIVE online evolution (exact units grown here are evaluated below!)
    units, grow_meta, kept_after_revert, prune_log, timeline_ep = run_live_online_evolution(
        base_sd, base_cfg, tok, act_ids, protos, rule_name, rules
    )
    n_neurons = sum(u["neurons"] for u in units)
    print(
        f"  [Live Timeline] steps={grow_meta['total_timeline_steps']} "
        f"live_deaths={grow_meta['live_deaths']} live_rewards={grow_meta['live_rewards']} "
        f"total_rewinds={grow_meta['total_rewinds_in_timeline']}"
    )
    for ge in grow_meta["grow_events"]:
        print(f"    -> frame {ge['frame']}: triggered by {ge['trigger']}, +{ge['added_neurons']}n (total {ge['total_neurons']}n)")
    print(f"  [Grew] {len(units)} unit(s), total {n_neurons} SwiGLU neurons:")
    for u in units:
        print(f"    - {u['name']}: block={u['block']} target={u['target_proto']} n={u['neurons']} diag={u['fit_diag']}")

    # 4. Evaluate the EXACT live-grown checkpoint on 24 independent held-out 50x50 worlds
    m_ev, ev_sd, ev_cfg = assemble_direct(base_sd, base_cfg, units)
    after_mut, _ = ee.eval_rollouts_batched(m_ev, tok, act_ids, eval_eps, eval_steps, rules, 23_000_000, temp=0.5)
    print(
        f"  [After ] alive={after_mut['alive_rate']:.2f} steps={after_mut['avg_steps']:.1f} "
        f"food={after_mut['avg_food']:.1f} causes={after_mut['death_causes']}"
    )

    ckpt_out = Path(f"ckpt/19b-evo-{rule_name}.pt")
    torch.save(
        {
            "model": ev_sd,
            "model_config": ev_cfg,
            "train_config": ck_meta["train_config"],
            "evo_units": [{k: v for k, v in u.items() if k not in ("cur", "prev")} for u in units],
        },
        ckpt_out,
    )
    del m_ev
    torch.cuda.empty_cache()

    # 5. Reversible pruning verification (already run live inside the timeline!)
    _, rev_sd, _ = assemble_direct(base_sd, base_cfg, kept_after_revert)
    max_revert_diff = (
        max(float((rev_sd[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
        if len(kept_after_revert) == 0
        else -1.0
    )
    print(
        f"  [Revert->Epoch0] remaining_units={len(kept_after_revert)} "
        f"pruned={len(prune_log)} max_weight_diff={max_revert_diff:.1e}"
    )

    report = {
        "rule": rule_name,
        "ckpt_out": str(ckpt_out),
        "elapsed_s": round(time.time() - t0, 1),
        "live_evolution": grow_meta,
        "grown_neurons": n_neurons,
        "units": [{k: v for k, v in u.items() if k not in ("cur", "prev")} for u in units],
        "before": base_mut,
        "after": after_mut,
        "revert_prune": {
            "remaining_units": len(kept_after_revert),
            "pruned": prune_log,
            "max_weight_diff": max_revert_diff,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"19b-{rule_name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report, timeline_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    p.add_argument("--rule", default="all", choices=list(MUTATION_RULES) + ["all"])
    p.add_argument("--out_dir", type=Path, default=Path("runs/evo19b"))
    p.add_argument("--eval_eps", type=int, default=24)
    p.add_argument("--eval_steps", type=int, default=200)
    a = p.parse_args()

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = load_base_checkpoint(a.base)
    print(f"Loaded base {a.base}; discovering unsupervised behavioral prototypes...")
    protos = discover_base_prototypes(base_model, tok, act_ids)
    print("  discovered innate prototypes (zero hardcoding):", protos["role_chars"])
    del base_model
    torch.cuda.empty_cache()

    rule_list = list(MUTATION_RULES) if a.rule == "all" else [a.rule]
    reports = {}
    timelines = []
    for rname in rule_list:
        rep, tl = run_one_mutation(
            rname, base_sd, base_cfg, tok, act_ids, ck_meta, protos, a.out_dir, a.eval_eps, a.eval_steps
        )
        reports[rname] = rep
        timelines.append(tl)

    summary = {
        "base": a.base,
        "discovered_prototypes": protos["role_chars"],
        "rules": reports,
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_replay_html(
        timelines,
        a.out_dir / "19b_evolution_replay.html",
        title="《进化》19b 在线死亡回溯与神经元生长回放",
        subtitle="Epoch 0 → 法则突变 → 死亡倒带重试 → 长出 SwiGLU 神经元 → 法则撤回剪枝归 0",
    )
    print(f"\nWrote 19b summary & HTML replay to {a.out_dir}")


if __name__ == "__main__":
    main()
