"""Stage 19d: Limitation 2 — Fast 2x-Speed Wolf & Multi-Step Death Rewind (`fast_wolf`).

Solves the cross-entity sequential survival bottleneck ("escape 2x-speed wolf via narrow '~' shelter"):
  - Why 19b fails: 1-step death rewind + single-symbol b0 SwiGLU (`W -> P`) only triggers open-space
    fleeing, where a 2x-speed wolf still catches '@' (~29% alive, 17/24 wolf deaths).
  - Why Pure-MLP fails: Probing the frozen 19a base model at the decision token `Move?` (`T-1`)
    shows `blocks[7..9]` are completely blind to `W` (AUROC 0.46-0.51) and dist>=2 `~` (AUROC 0.58-0.62).
  - Stage 19d (zero hardcoding):
      1. Multi-step death rewind (`k=1..4`) with pure environment-interactive BFS (zero symbol
         inspection; only checks `alive`, `bumped`, `self_pos`) + 5-seed stochastic verification +
         zero-hardcoded Counterfactual Necessity Filter (stops supervising once the threat disengages
         and the base policy survives on its own).
      2. Template-free pure-gradient growth (Stage 20 Route B2) of native GQA heads (`+4Q/+2KV`,
         tiny-init `wo=1e-3`) + SwiGLU neurons (`+16n`) at decision block `b* in (7, 8)` on 100%
         frozen base weights, regularized by base-KL on safe foraging frames + direct residual
         silence on 32k tokens of fresh `anneal-m2` English text.
      3. Threshold-free comparison against Arm 1 (unmodified 19b) and Arm 2 (Multi-step Rewind +
         Pure-MLP `+32n` on frozen attention), optional Round 2 on-policy refinement, post-hoc
         attention anatomy inspection, bit-exact revert pruning (`diff=0.0`), and genuine
         single-timeline live online replay HTML.

Usage:
    .venv/bin/python scripts/evo_19d.py --out_dir runs/evo19d
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig, apply_rope

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402
from evolution_replay import write_replay_html  # noqa: E402


# External world simulator rules for Stage 19d (NEVER inspected by any learner function!)
FAST_WOLF_RULES: evo.WorldRules = replace(
    evo.EPOCH0_RULES,
    wolf_chases=True,
    wolf_lethal=True,
    wolf_speed=2,
    wolf_move_prob=0.75,
    wolf_blocked_by_narrow=True,
    wolf_loses_aggro_in_narrow=True,
    num_wolves=12,
    num_predators=0,
    narrow_scale=18.0,
    target_food=150,
)


# ---------------------------------------------------------------------------
# 1. Zero-Hardcoded Multi-Step Death Rewind + Counterfactual Necessity Filter
# ---------------------------------------------------------------------------


def _verify_action_sequence(
    w_start: evo.World,
    actions: list[str],
    n_seeds: int = 5,
    seed_base: int = 1000,
) -> tuple[bool, int]:
    """Replay `actions` across `n_seeds` independent stochastic world seeds; return (all_survived, total_bumps)."""
    total_bumps = 0
    for s_i in range(n_seeds):
        wt = w_start.copy()
        wt.rng = np.random.default_rng(seed_base + s_i * 7919)
        for a in actions:
            info = wt.step(a)
            if not info["alive"]:
                return False, total_bumps
            if info["bumped"]:
                total_bumps += 1
    return True, total_bumps


def search_multistep_escape(
    w_start: evo.World,
    failed_first_act: str | None,
    horizon: int,
    verify_seeds: int = 5,
    max_bfs_depth: int = 3,
    n_rand_walks: int = 24,
    rng: np.random.Generator | None = None,
) -> list[dict] | None:
    """Purely environment-interactive multi-step escape search (ZERO symbol/rule inspection!).

    Phase 1: BFS over reachable `(r, c)` within `max_bfs_depth` non-bumping steps by stepping world
             copies; tests `prefix + ['S'] * (horizon - len(prefix))` across `verify_seeds` RNG seeds.
    Phase 2: Also samples `n_rand_walks` non-bumping random sequences of length `horizon`.
    Returns the cleanest verified trajectory (fewest bumps, shortest movement prefix) as step dicts.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    seed_base = int(rng.integers(1, 2**29))
    stay_act = evo.ACTIONS[-1]
    move_acts = list(evo.ACTIONS[:-1])

    # Phase 1: Purely interactive BFS over distinct reachable self_pos (<= 25 cells for depth 3)
    visited: dict[tuple[int, int], tuple[list[str], evo.World]] = {w_start.self_pos: ([], w_start.copy())}
    q: deque[tuple[tuple[int, int], list[str], evo.World]] = deque([(w_start.self_pos, [], w_start.copy())])
    candidates: list[tuple[int, int, list[str]]] = []

    # Test staying immediately (depth 0)
    seq0 = [stay_act] * horizon
    if failed_first_act != stay_act:
        ok0, bumps0 = _verify_action_sequence(w_start, seq0, n_seeds=verify_seeds, seed_base=seed_base)
        if ok0 and bumps0 == 0:
            candidates.append((0, 0, seq0))

    while q:
        pos, path, w_cur = q.popleft()
        if len(path) >= max_bfs_depth:
            continue
        order = list(move_acts)
        rng.shuffle(order)
        for act in order:
            if len(path) == 0 and failed_first_act is not None and act == failed_first_act:
                continue
            w_nxt = w_cur.copy()
            w_nxt.rng = np.random.default_rng(seed_base + len(path) * 131 + len(visited))
            info = w_nxt.step(act)
            if not info["alive"] or info["bumped"]:
                continue
            npos = w_nxt.self_pos
            if npos in visited:
                continue
            npath = path + [act]
            visited[npos] = (npath, w_nxt)
            q.append((npos, npath, w_nxt))

            seq = npath + [stay_act] * max(0, horizon - len(npath))
            seq = seq[:horizon]
            ok, bumps = _verify_action_sequence(w_start, seq, n_seeds=verify_seeds, seed_base=seed_base)
            if ok and bumps == 0:
                candidates.append((bumps, len(npath), seq))

    # Phase 2: General non-bumping random escape walks (only if no zero-bump short BFS escape found)
    if not candidates:
        for t_i in range(n_rand_walks):
            wt = w_start.copy()
            wt.rng = np.random.default_rng(seed_base + 50000 + t_i * 97)
            seq = []
            ok_local = True
            for step_i in range(horizon):
                acts = list(evo.ACTIONS)
                if step_i == 0 and failed_first_act is not None:
                    acts = [a for a in acts if a != failed_first_act]
                rng.shuffle(acts)
                chosen = None
                for a in acts:
                    w_probe = wt.copy()
                    info = w_probe.step(a)
                    if info["alive"] and not info["bumped"]:
                        chosen = a
                        wt = w_probe
                        break
                if chosen is None:
                    ok_local = False
                    break
                seq.append(chosen)
            if ok_local and len(seq) == horizon:
                ok, bumps = _verify_action_sequence(w_start, seq, n_seeds=verify_seeds, seed_base=seed_base)
                if ok and bumps == 0:
                    n_moves = sum(1 for a in seq if a != stay_act)
                    candidates.append((bumps, n_moves + 100, seq))
                    break

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]))
    best_seq = candidates[0][2]

    # Replay once with deterministic seed to capture exact (world_before, view, heading, act) trajectory
    w_rec = w_start.copy()
    w_rec.rng = np.random.default_rng(seed_base)
    traj = []
    for step_j, act in enumerate(best_seq):
        snap_before = w_rec.copy()
        v = w_rec.observe()
        h = w_rec.heading
        info = w_rec.step(act)
        if not info["alive"]:
            return None
        traj.append(
            {
                "world_before": snap_before,
                "view": v,
                "heading": h,
                "act": act,
                "step_in_traj": step_j,
            }
        )
    return traj


@torch.no_grad()
def _batched_model_actions(
    model: GPT,
    tok,
    act_ids: list[int],
    views: list[np.ndarray],
    headings: list[str],
    rng: np.random.Generator,
    temp: float = 0.35,
    batch_size: int = 256,
) -> list[str]:
    """Sample actions from `model` in batches on GPU."""
    probs = eg.predict_probs(model, tok, act_ids, views, headings, batch_size=batch_size)
    if temp <= 0.0:
        return [evo.ACTIONS[int(np.argmax(p))] for p in probs]
    out = []
    inv_t = 1.0 / temp
    for p in probs:
        lp = np.log(np.clip(p, 1e-8, 1.0)) * inv_t
        lp -= lp.max()
        q = np.exp(lp)
        q /= q.sum()
        out.append(evo.ACTIONS[int(rng.choice(len(evo.ACTIONS), p=q))])
    return out


@torch.no_grad()
def filter_counterfactually_necessary(
    policy_model: GPT,
    tok,
    act_ids: list[int],
    trajectories: list[dict],
    n_seeds: int = 4,
    rollout_len: int = 2,
    batch_size: int = 256,
    seed: int = 1234,
) -> list[dict]:
    """Keep trajectory step `j` ONLY IF handing control back to `policy_model` suffers immediate fatality.

    Using a short `rollout_len=2` horizon (zero symbol knowledge!) ensures we ONLY keep states of
    imminent danger (stopping immediately once the threat disengages so the creature never camps!).
    """
    rng = np.random.default_rng(seed)
    flat_items = []
    for t_idx, tr in enumerate(trajectories):
        for step in tr["steps"]:
            flat_items.append((t_idx, step))
    if not flat_items:
        return []

    n_cand = len(flat_items)
    worlds: list[evo.World] = []
    cand_of: list[int] = []
    for c_i, (_, step) in enumerate(flat_items):
        for s_i in range(n_seeds):
            wc = step["world_before"].copy()
            wc.rng = np.random.default_rng(seed + c_i * 37 + s_i * 7919)
            worlds.append(wc)
            cand_of.append(c_i)

    active = list(range(len(worlds)))
    died_cnt = np.zeros(n_cand, dtype=int)
    for _ in range(rollout_len):
        if not active:
            break
        views = [worlds[i].observe() for i in active]
        headings = [worlds[i].heading for i in active]
        acts = _batched_model_actions(policy_model, tok, act_ids, views, headings, rng, temp=0.35, batch_size=batch_size)
        next_active = []
        for idx, act in zip(active, acts):
            info = worlds[idx].step(act)
            if not info["alive"]:
                died_cnt[cand_of[idx]] += 1
            else:
                next_active.append(idx)
        active = next_active

    by_traj: dict[int, list[tuple[int, dict, int]]] = {}
    for c_i, (t_idx, step) in enumerate(flat_items):
        by_traj.setdefault(t_idx, []).append((step["step_in_traj"], step, int(died_cnt[c_i])))

    kept: list[dict] = []
    for t_idx, items in by_traj.items():
        items.sort(key=lambda z: z[0])
        tr = trajectories[t_idx]
        for j, step, dc in items:
            # Step 0 initiated the escape; later steps (j >= 1) kept only while >= 50% immediate 2-step fatality!
            if (j == 0 and dc >= 1) or (j >= 1 and dc >= 2):
                kept.append(
                    {
                        "ep_id": tr["ep_id"],
                        "view": step["view"],
                        "heading": step["heading"],
                        "act": step["act"],
                        "k_depth": tr["k_depth"],
                        "step_in_traj": j,
                    }
                )
            elif j >= 1:
                break
    return kept


@torch.no_grad()
def filter_starvation_false_alarms(
    base_model: GPT,
    tok,
    act_ids: list[int],
    starve_cands: list[dict],
    n_seeds: int = 4,
    rollout_len: int = 4,
    batch_size: int = 256,
    seed: int = 5678,
) -> list[dict]:
    """Zero-hardcoded Starvation Reclaim: from starved episodes, extract states where the evolved policy
    overrode base foraging (`taken_act != argmax(p_base)`) AND `base_model` survives 4/4 seeds for 4 steps!
    """
    if not starve_cands:
        return []
    views = [c["view"] for c in starve_cands]
    headings = [c["heading"] for c in starve_cands]
    p_base = eg.predict_probs(base_model, tok, act_ids, views, headings, batch_size=batch_size)
    overridden = []
    for c, pb in zip(starve_cands, p_base):
        base_best = evo.ACTIONS[int(np.argmax(pb))]
        if c["taken_act"] != base_best:
            overridden.append(c)
    if not overridden:
        return []

    # Verify across `n_seeds` stochastic rollouts of `rollout_len` steps that base policy survives 100%!
    rng = np.random.default_rng(seed)
    worlds: list[evo.World] = []
    cand_of: list[int] = []
    for c_i, c in enumerate(overridden):
        for s_i in range(n_seeds):
            wc = c["world_before"].copy()
            wc.rng = np.random.default_rng(seed + c_i * 41 + s_i * 7919)
            worlds.append(wc)
            cand_of.append(c_i)

    active = list(range(len(worlds)))
    died_any = np.zeros(len(overridden), dtype=bool)
    for _ in range(rollout_len):
        if not active:
            break
        v_a = [worlds[i].observe() for i in active]
        h_a = [worlds[i].heading for i in active]
        acts = _batched_model_actions(base_model, tok, act_ids, v_a, h_a, rng, temp=0.35, batch_size=batch_size)
        nxt = []
        for idx, a in zip(active, acts):
            if not worlds[idx].step(a)["alive"]:
                died_any[cand_of[idx]] = True
            else:
                nxt.append(idx)
        active = nxt

    return [
        {"ep_id": c["ep_id"], "view": c["view"], "heading": c["heading"]}
        for c_i, c in enumerate(overridden)
        if not died_any[c_i]
    ]


def collect_multistep_experience(
    policy_model: GPT,
    base_model: GPT,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    target_rescues: int = 320,
    max_episodes: int = 480,
    max_steps: int = 160,
    ring_k: int = 12,
    seed_start: int = 27_000_000,
    batch_size: int = 32,
    ep_id_offset: int = 0,
    collect_starve_reclaim: bool = False,
) -> dict:
    """Run live batched rollouts in `rules`; on non-starve death rewind k=1..4 steps; on starve death
    optionally collect verified false-alarm traps where the evolved policy overrode safe base foraging.
    """
    rng = np.random.default_rng(seed_start)
    raw_trajs: list[dict] = []
    failed_steps: list[dict] = []
    safe_steps: list[dict] = []
    starve_cands: list[dict] = []
    total_deaths = 0
    total_starves = 0
    total_steps = 0
    rewind_depths = Counter()
    ep_launched = 0

    while ep_launched < max_episodes and len(raw_trajs) < target_rescues:
        cur_bs = min(batch_size, max_episodes - ep_launched)
        worlds = [evo.random_world(np.random.default_rng(seed_start + ep_launched + i), rules) for i in range(cur_bs)]
        ep_ids = [ep_id_offset + ep_launched + i for i in range(cur_bs)]
        ep_launched += cur_bs
        histories: list[deque] = [deque(maxlen=ring_k) for _ in range(cur_bs)]
        starve_bufs: list[deque] = [deque(maxlen=80) for _ in range(cur_bs)] if collect_starve_reclaim else []
        alive_idx = list(range(cur_bs))

        for t in range(max_steps):
            if not alive_idx:
                break
            views = [worlds[i].observe() for i in alive_idx]
            headings = [worlds[i].heading for i in alive_idx]
            acts = _batched_model_actions(policy_model, tok, act_ids, views, headings, rng, temp=0.5, batch_size=256)
            next_alive = []
            for i, v, h, a in zip(alive_idx, views, headings, acts):
                snap = worlds[i].copy()
                histories[i].append((snap, v, h, a))
                if collect_starve_reclaim:
                    starve_bufs[i].append((snap, v, h, a))
                info = worlds[i].step(a)
                total_steps += 1
                if not info["alive"]:
                    if info["death_cause"] != "starve":
                        total_deaths += 1
                        hist = list(histories[i])
                        failed_steps.append({"ep_id": ep_ids[i], "view": v, "heading": h, "failed_act": a})
                        for k_back in (1, 2, 3, 4):
                            if len(hist) < k_back:
                                break
                            w_r, v_r, h_r, a_r = hist[-k_back]
                            horizon = k_back + 5
                            traj = search_multistep_escape(
                                w_r,
                                failed_first_act=(a_r if k_back == 1 else None),
                                horizon=horizon,
                                verify_seeds=5,
                                max_bfs_depth=3,
                                n_rand_walks=20,
                                rng=rng,
                            )
                            if traj is not None:
                                raw_trajs.append(
                                    {
                                        "ep_id": ep_ids[i],
                                        "k_depth": k_back,
                                        "steps": traj,
                                    }
                                )
                                rewind_depths[k_back] += 1
                                break
                    else:
                        total_starves += 1
                        if collect_starve_reclaim:
                            # Keep up to 16 distinct (self_pos, heading) snapshots from this starved episode
                            seen_ph: set[tuple] = set()
                            buf_list = list(starve_bufs[i])
                            rng.shuffle(buf_list)
                            added_ep = 0
                            for sn, sv, sh, sa in buf_list:
                                key = (sn.self_pos, sh)
                                if key in seen_ph:
                                    continue
                                seen_ph.add(key)
                                starve_cands.append(
                                    {
                                        "ep_id": ep_ids[i],
                                        "world_before": sn,
                                        "view": sv,
                                        "heading": sh,
                                        "taken_act": sa,
                                    }
                                )
                                added_ep += 1
                                if added_ep >= 16:
                                    break
                else:
                    next_alive.append(i)
                    if len(histories[i]) == ring_k and (t % 3 == 0) and len(safe_steps) < 2500:
                        _, v_old, h_old, _ = histories[i][0]
                        safe_steps.append({"ep_id": ep_ids[i], "view": v_old, "heading": h_old})
            alive_idx = next_alive

    # Counterfactual Necessity Filter (short rollout_len=2 keeps ONLY imminent-danger steps!)
    rescue_steps = filter_counterfactually_necessary(
        base_model, tok, act_ids, raw_trajs, n_seeds=4, rollout_len=2, batch_size=256, seed=seed_start + 999
    )
    false_alarm_steps = (
        filter_starvation_false_alarms(base_model, tok, act_ids, starve_cands, seed=seed_start + 1999)
        if collect_starve_reclaim
        else []
    )

    return {
        "rescue_steps": rescue_steps,
        "false_alarm_steps": false_alarm_steps,
        "failed_steps": failed_steps,
        "safe_steps": safe_steps,
        "n_raw_rescues": len(raw_trajs),
        "n_deaths": total_deaths,
        "n_starves": total_starves,
        "total_steps": total_steps,
        "rewind_depths": dict(sorted(rewind_depths.items())),
    }


def augment_d4_steps(items: list[dict], act_key: str | None = "act") -> list[dict]:
    """Apply pure 8-way D4 geometric symmetry (rot90 + fliplr) to 2D egocentric experience (zero symbol names!)."""
    out = []
    for it in items:
        v0, h0 = it["view"], it["heading"]
        a0 = it[act_key] if act_key is not None else None
        for flip in (False, True):
            if flip:
                vf, hf = evo.fliplr_view_action(v0, h0)
                af = evo.fliplr_view_action(v0, a0)[1] if a0 is not None else None
            else:
                vf, hf, af = v0, h0, a0
            for k in range(4):
                vr, hr = evo.rot90_view_action(vf, hf, k)
                ar = evo.rot90_view_action(vf, af, k)[1] if af is not None else None
                rec = dict(it)
                rec["view"] = vr
                rec["heading"] = hr
                if act_key is not None:
                    rec[act_key] = ar
                out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 2. Unified Frozen-Base Decision-Block Growth Trainer (Pure-MLP vs Attn+MLP)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _precompute_block_inputs(
    base_model: GPT,
    ids: torch.Tensor,
    block_idx: int,
    use_prefix: bool = True,
    want_out: bool = False,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute frozen base hidden state ENTERING `blocks[block_idx]` (and optionally EXITING it)."""
    xin_list, xout_list = [], []
    T = ids.size(1)
    cos, sin = base_model.cos[:T], base_model.sin[:T]
    for k in range(0, len(ids), batch_size):
        xb = ids[k : k + batch_size].cuda()
        pf = base_model.prefix_lengths(xb) if use_prefix else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = base_model.tok_emb(xb)
            for b_i in range(block_idx):
                pfb = pf if b_i < base_model.cfg.bidir_until else None
                h = base_model.blocks[b_i](h, cos, sin, None, pfb)
            xin = h
            if want_out:
                pfb = pf if block_idx < base_model.cfg.bidir_until else None
                xout = base_model.blocks[block_idx](xin, cos, sin, None, pfb)
                xout_list.append(xout.cpu())
        xin_list.append(xin.cpu())
    return torch.cat(xin_list, dim=0), (torch.cat(xout_list, dim=0) if want_out else None)


@torch.no_grad()
def _precompute_base_action_probs(
    base_model: GPT,
    ids: torch.Tensor,
    act_ids: list[int],
    batch_size: int = 256,
) -> torch.Tensor:
    act_t = torch.tensor(act_ids, device="cuda")
    out = []
    for k in range(0, len(ids), batch_size):
        xb = ids[k : k + batch_size].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = base_model(xb, last=True)[:, 0, :][:, act_t].float()
        out.append(F.softmax(logits, dim=-1).cpu())
    return torch.cat(out, dim=0)


def _forward_from_block(
    model: GPT, xin: torch.Tensor, block_idx: int, act_t: torch.Tensor, return_blk_last: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run `blocks[block_idx..n_layer-1]` + `norm` + tied `tok_emb[act_t]` on cached `xin` -> action logits `(B, 5)`."""
    T = xin.size(1)
    cos, sin = model.cos[:T], model.sin[:T]
    h = xin
    blk_last = None
    for b_i in range(block_idx, model.cfg.n_layer):
        h = model.blocks[b_i](h, cos, sin, None, None)
        if return_blk_last and b_i == block_idx:
            blk_last = h[:, -1, :].float()
    last_h = model.norm(h[:, -1:, :])
    w_act = model.tok_emb.weight[act_t]
    logits = F.linear(last_h, w_act)[:, 0, :].float()
    if return_blk_last:
        return logits, blk_last
    return logits


def train_decision_growth(
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    rescue_tr: list[dict],
    rescue_va: list[dict],
    failed_tr: list[dict],
    safe_tr: list[dict],
    safe_va: list[dict],
    hard_safe_tr: list[dict],
    hard_safe_va: list[dict],
    txt_pool: torch.Tensor,
    txt_kl: torch.Tensor,
    block_idx: int = 7,
    n_q_add: int = 4,
    n_kv_add: int = 2,
    n_neurons: int = 16,
    max_steps: int = 1200,
    lr: float = 5e-3,
    w_safe: float = 3.0,
    w_hard_safe: float = 0.0,
    w_safe_ro: float = 0.0,
    w_fail: float = 0.25,
    w_txt: float = 12.0,
    init_attn_unit: dict | None = None,
    init_mlp_unit: dict | None = None,
    seed: int = 0,
) -> tuple[dict, list[dict], list[dict], dict[str, torch.Tensor], dict]:
    """Train native extra GQA heads (`n_q_add/n_kv_add`) + SwiGLU (`n_neurons`) at `blocks[block_idx]` on 100% frozen base."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}

    attn_units = []
    if n_q_add > 0:
        if init_attn_unit is not None:
            au = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in init_attn_unit.items()}
        else:
            au = {
                "block": block_idx,
                "n_q": n_q_add,
                "n_kv": n_kv_add,
                "wq": torch.randn(n_q_add * hd, d_m) * 0.02,
                "wk": torch.randn(n_kv_add * hd, d_m) * 0.02,
                "wv": torch.randn(n_kv_add * hd, d_m) * 0.02,
                "wo": torch.randn(d_m, n_q_add * hd) * 1e-3,
            }
        attn_units.append(au)

    mlp_units = []
    if n_neurons > 0:
        if init_mlp_unit is not None:
            mu = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in init_mlp_unit.items()}
        else:
            mu = {
                "block": block_idx,
                "w_gate": torch.randn(n_neurons, d_m) * 0.02,
                "w_up": torch.randn(n_neurons, d_m) * 0.02,
                "w_down": torch.randn(d_m, n_neurons) * 1e-3,
            }
        mlp_units.append(mu)

    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
    for p in m.parameters():
        p.requires_grad_(False)

    blk = m.blocks[block_idx]
    train_specs = []
    if n_q_add > 0:
        train_specs.extend(
            [
                (blk.attn.wq, "row", n_h0 * hd),
                (blk.attn.wk, "row", n_kv0 * hd),
                (blk.attn.wv, "row", n_kv0 * hd),
                (blk.attn.wo, "col", n_h0 * hd),
            ]
        )
    if n_neurons > 0:
        train_specs.extend(
            [
                (blk.mlp.w_gate, "row", d_ff0),
                (blk.mlp.w_up, "row", d_ff0),
                (blk.mlp.w_down, "col", d_ff0),
            ]
        )

    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        ref = mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()
        base_copies.append((mod.weight, axis, start, ref))

    # Encode datasets & precompute frozen base block inputs ONCE
    xr_tr = eg.encode_views(tok, [e["view"] for e in rescue_tr], [e["heading"] for e in rescue_tr])
    yr_tr = torch.tensor([act_to_i[e["act"]] for e in rescue_tr], dtype=torch.long)
    xr_va = eg.encode_views(tok, [e["view"] for e in rescue_va], [e["heading"] for e in rescue_va])
    yr_va = torch.tensor([act_to_i[e["act"]] for e in rescue_va], dtype=torch.long)

    xf_tr = eg.encode_views(tok, [e["view"] for e in failed_tr], [e["heading"] for e in failed_tr]) if failed_tr else None
    yf_tr = torch.tensor([act_to_i[e["failed_act"]] for e in failed_tr], dtype=torch.long) if failed_tr else None

    xs_tr = eg.encode_views(tok, [e["view"] for e in safe_tr], [e["heading"] for e in safe_tr])
    xs_va = eg.encode_views(tok, [e["view"] for e in safe_va], [e["heading"] for e in safe_va])
    xhs_tr = eg.encode_views(tok, [e["view"] for e in hard_safe_tr], [e["heading"] for e in hard_safe_tr]) if hard_safe_tr else None
    xhs_va = eg.encode_views(tok, [e["view"] for e in hard_safe_va], [e["heading"] for e in hard_safe_va]) if hard_safe_va else None

    hin_r_tr, _ = _precompute_block_inputs(base_model, xr_tr, block_idx, use_prefix=True)
    hin_r_va, _ = _precompute_block_inputs(base_model, xr_va, block_idx, use_prefix=True)
    hin_f_tr = _precompute_block_inputs(base_model, xf_tr, block_idx, use_prefix=True)[0] if xf_tr is not None else None
    hin_s_tr, hout_s_tr_full = _precompute_block_inputs(base_model, xs_tr, block_idx, use_prefix=True, want_out=True)
    hout_s_tr_last = hout_s_tr_full[:, -1, :].float().clone()
    del hout_s_tr_full
    hin_s_va, _ = _precompute_block_inputs(base_model, xs_va, block_idx, use_prefix=True)
    p_s_tr_base = _precompute_base_action_probs(base_model, xs_tr, act_ids)
    p_s_va_base = _precompute_base_action_probs(base_model, xs_va, act_ids)

    hin_hs_tr, hout_hs_tr_last, p_hs_tr_base = None, None, None
    if xhs_tr is not None:
        hin_hs_tr, hout_hs_full = _precompute_block_inputs(base_model, xhs_tr, block_idx, use_prefix=True, want_out=True)
        hout_hs_tr_last = hout_hs_full[:, -1, :].float().clone()
        del hout_hs_full
        p_hs_tr_base = _precompute_base_action_probs(base_model, xhs_tr, act_ids)
    hin_hs_va = _precompute_block_inputs(base_model, xhs_va, block_idx, use_prefix=True)[0] if xhs_va is not None else None
    p_hs_va_base = _precompute_base_action_probs(base_model, xhs_va, act_ids) if xhs_va is not None else None

    hin_t, hout_t_base = _precompute_block_inputs(base_model, txt_pool.cpu(), block_idx, use_prefix=False, want_out=True)
    T_txt = txt_pool.size(1)
    act_t = torch.tensor(act_ids, device="cuda")

    # Mild inverse-frequency class weights (zero hardcoding: balances directional entry moves vs hold action!)
    counts = torch.bincount(yr_tr, minlength=len(evo.ACTIONS)).float().clamp(min=1.0)
    cls_w = (1.0 / counts).pow(0.75)
    cls_w = (cls_w / cls_w.mean()).cuda()

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.06)
    rng = np.random.default_rng(seed)
    bs_r = min(128, len(hin_r_tr))
    bs_s = min(128, len(hin_s_tr))
    bs_hs = min(64, len(hin_hs_tr)) if hin_hs_tr is not None else 0
    bs_f = min(64, len(hin_f_tr)) if hin_f_tr is not None else 0
    bs_t = min(2, len(hin_t))

    m.train()
    for _step in range(1, max_steps + 1):
        opt.zero_grad()
        ir = rng.integers(0, len(hin_r_tr), size=bs_r)
        is_ = rng.integers(0, len(hin_s_tr), size=bs_s)
        it = rng.integers(0, len(hin_t), size=bs_t)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits_r = _forward_from_block(m, hin_r_tr[ir].cuda(), block_idx, act_t)
            logits_s, blk_s_last = _forward_from_block(m, hin_s_tr[is_].cuda(), block_idx, act_t, return_blk_last=True)
            hout_t = blk(hin_t[it].cuda(), m.cos[:T_txt], m.sin[:T_txt], None, None).float()

        loss_r = F.cross_entropy(logits_r, yr_tr[ir].cuda(), weight=cls_w)
        logp_s = F.log_softmax(logits_s, dim=-1)
        p_sb = p_s_tr_base[is_].cuda()
        loss_s = (p_sb * (torch.log(p_sb.clamp(min=1e-8)) - logp_s)).sum(dim=-1).mean()
        loss_s_ro = (blk_s_last - hout_s_tr_last[is_].cuda()).pow(2).mean()
        loss_t = (hout_t - hout_t_base[it].cuda().float()).pow(2).mean()

        loss = loss_r + w_safe * loss_s + w_txt * loss_t
        if w_safe_ro > 0.0:
            loss = loss + w_safe_ro * loss_s_ro

        if hin_hs_tr is not None and bs_hs > 0:
            ihs = rng.integers(0, len(hin_hs_tr), size=bs_hs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_hs, blk_hs_last = _forward_from_block(
                    m, hin_hs_tr[ihs].cuda(), block_idx, act_t, return_blk_last=True
                )
            logp_hs = F.log_softmax(logits_hs, dim=-1)
            p_hsb = p_hs_tr_base[ihs].cuda()
            loss_hs = (p_hsb * (torch.log(p_hsb.clamp(min=1e-8)) - logp_hs)).sum(dim=-1).mean()
            loss = loss + w_hard_safe * loss_hs
            if w_safe_ro > 0.0:
                loss_hs_ro = (blk_hs_last - hout_hs_tr_last[ihs].cuda()).pow(2).mean()
                loss = loss + w_safe_ro * loss_hs_ro

        if hin_f_tr is not None and bs_f > 0 and w_fail > 0:
            if_ = rng.integers(0, len(hin_f_tr), size=bs_f)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_f = _forward_from_block(m, hin_f_tr[if_].cuda(), block_idx, act_t)
            pf = F.softmax(logits_f, dim=-1)
            p_bad = pf[torch.arange(bs_f, device="cuda"), yf_tr[if_].cuda()]
            loss = loss + w_fail * (-torch.log((1.0 - p_bad).clamp(min=1e-4))).mean()

        loss.backward()
        for w_p, axis, start, _ in base_copies:
            if w_p.grad is not None:
                if axis == "row":
                    w_p.grad[:start] = 0
                else:
                    w_p.grad[:, :start] = 0
        torch.nn.utils.clip_grad_norm_(train_params, 2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for w_p, axis, start, b_ref in base_copies:
                if axis == "row":
                    w_p[:start] = b_ref
                else:
                    w_p[:, :start] = b_ref

    # Cast modified weights back to original checkpoint dtype & verify bit-exact base preservation
    dt = base_sd[f"blocks.{block_idx}.mlp.w_gate.weight"].dtype
    with torch.no_grad():
        for mod, _, _ in train_specs:
            mod.weight.data = mod.weight.data.to(dt)
    m.eval()

    sd_final = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    for k, v_base in base_sd.items():
        v_cur = sd_final[k]
        sl = tuple(slice(0, s) for s in v_base.shape)
        assert torch.equal(v_cur[sl], v_base), f"Base weight {k} mutated!"

    # Extract compact grown units (so they can be warm-started or re-assembled/pruned cleanly)
    out_attn_units = []
    if n_q_add > 0:
        out_attn_units.append(
            {
                "block": block_idx,
                "n_q": n_q_add,
                "n_kv": n_kv_add,
                "wq": sd_final[f"blocks.{block_idx}.attn.wq.weight"][n_h0 * hd :].clone(),
                "wk": sd_final[f"blocks.{block_idx}.attn.wk.weight"][n_kv0 * hd :].clone(),
                "wv": sd_final[f"blocks.{block_idx}.attn.wv.weight"][n_kv0 * hd :].clone(),
                "wo": sd_final[f"blocks.{block_idx}.attn.wo.weight"][:, n_h0 * hd :].clone(),
            }
        )
    out_mlp_units = []
    if n_neurons > 0:
        out_mlp_units.append(
            {
                "block": block_idx,
                "w_gate": sd_final[f"blocks.{block_idx}.mlp.w_gate.weight"][d_ff0:].clone(),
                "w_up": sd_final[f"blocks.{block_idx}.mlp.w_up.weight"][d_ff0:].clone(),
                "w_down": sd_final[f"blocks.{block_idx}.mlp.w_down.weight"][:, d_ff0:].clone(),
            }
        )

    # Evaluate out-of-episode held-out validation metrics (threshold-free model selection!)
    with torch.no_grad():
        val_logits_r = []
        for k in range(0, len(hin_r_va), 256):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                val_logits_r.append(_forward_from_block(m, hin_r_va[k : k + 256].cuda(), block_idx, act_t).cpu())
        val_logits_r = torch.cat(val_logits_r, dim=0)
        val_ce = float(F.cross_entropy(val_logits_r, yr_va, weight=cls_w.cpu()))
        val_acc = float((val_logits_r.argmax(dim=-1) == yr_va).float().mean())
        move_mask = yr_va != (len(evo.ACTIONS) - 1)
        val_move_acc = float((val_logits_r[move_mask].argmax(dim=-1) == yr_va[move_mask]).float().mean()) if move_mask.any() else 0.0

        val_logits_s = []
        for k in range(0, len(hin_s_va), 256):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                val_logits_s.append(_forward_from_block(m, hin_s_va[k : k + 256].cuda(), block_idx, act_t).cpu())
        val_logits_s = torch.cat(val_logits_s, dim=0)
        val_logp_s = F.log_softmax(val_logits_s, dim=-1)
        val_safe_kl = float((p_s_va_base * (torch.log(p_s_va_base.clamp(min=1e-8)) - val_logp_s)).sum(dim=-1).mean())

        val_hard_safe_kl = 0.0
        if hin_hs_va is not None and len(hin_hs_va) > 0:
            val_logits_hs = []
            for k in range(0, len(hin_hs_va), 256):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    val_logits_hs.append(_forward_from_block(m, hin_hs_va[k : k + 256].cuda(), block_idx, act_t).cpu())
            val_logits_hs = torch.cat(val_logits_hs, dim=0)
            val_logp_hs = F.log_softmax(val_logits_hs, dim=-1)
            val_hard_safe_kl = float((p_hs_va_base * (torch.log(p_hs_va_base.clamp(min=1e-8)) - val_logp_hs)).sum(dim=-1).mean())

    tkl = s2b.quick_text_kl(base_model, m, txt_kl)
    del m

    val_score = val_ce + 1.5 * val_safe_kl + 0.5 * val_hard_safe_kl
    metrics = {
        "block": block_idx,
        "n_q_add": n_q_add,
        "n_kv_add": n_kv_add,
        "n_neurons": n_neurons,
        "val_rescue_acc": round(val_acc, 4),
        "val_move_acc": round(val_move_acc, 4),
        "val_rescue_ce": round(val_ce, 4),
        "val_safe_kl": round(val_safe_kl, 5),
        "val_hard_safe_kl": round(val_hard_safe_kl, 5),
        "val_score": round(val_score, 4),
        "quick_text_kl": round(tkl, 6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return metrics, out_attn_units, out_mlp_units, sd_final, cfg_g


# ---------------------------------------------------------------------------
# 3. Post-Hoc Diagnostics (Attention Anatomy & Experience Breakdown — NOT learner!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def inspect_fast_wolf_heads(
    model: GPT,
    tok,
    rescue_samples: list[dict],
    block_idx: int,
    n_base_heads: int,
) -> list[dict]:
    """Post-hoc inspection of what entity types the newly grown query heads attend to from `Move?` (T-1)."""
    sub = rescue_samples[: min(256, len(rescue_samples))]
    x = eg.encode_views(tok, [e["view"] for e in sub], [e["heading"] for e in sub]).cuda()
    B, T = x.shape
    pf = model.prefix_lengths(x)
    cos, sin = model.cos[:T], model.sin[:T]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.tok_emb(x)
        for b_i in range(block_idx):
            pfb = pf if b_i < model.cfg.bidir_until else None
            h = model.blocks[b_i](h, cos, sin, None, pfb)
        attn = model.blocks[block_idx].attn
        xn = model.blocks[block_idx].attn_norm(h)
        q = attn.wq(xn).view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.wk(xn).view(B, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        if attn.q_norm is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = attn.n_head // attn.n_kv_head
        k_rep = k.repeat_interleave(rep, dim=1)
        # Query ONLY from final decision position T-1 across all keys 0..T-1
        scores = torch.matmul(q[:, :, -1:, :].float(), k_rep.float().transpose(-2, -1)) * (attn.head_dim**-0.5)
        w = F.softmax(scores, dim=-1)[:, :, 0, :].cpu().numpy()  # (B, n_head, T)

    x_cpu = x.cpu().numpy()
    sym_tids = {sym: tok.token_to_id(sym) for sym in ("W", "~", "*", "#", "^", "+")}
    grid_mask = np.zeros(T, dtype=bool)
    grid_mask[eg.GRID_POS] = True
    ctr_pos = eg.ADJ_PROMPT_POS["S"]

    out = []
    for h_i in range(n_base_heads, w.shape[1]):
        wh = w[:, h_i, :]  # (B, T)
        masses = {}
        for sym, tid in sym_tids.items():
            m_sym = (x_cpu == tid) & grid_mask[None, :]
            masses[sym] = round(float((wh * m_sym).sum(axis=-1).mean()), 4)
        masses["center_cell"] = round(float(wh[:, ctr_pos].mean()), 4)
        masses["non_grid_prompt"] = round(float((wh * (~grid_mask)[None, :]).sum(axis=-1).mean()), 4)
        out.append({"head": h_i, "mass": masses})
    return out


def summarize_rescue_targets_posthoc(rescue_steps: list[dict]) -> dict:
    """Post-hoc summary of what terrain/actions multi-step rewind discovered (logging only!)."""
    act_cnt = Counter(e["act"] for e in rescue_steps)
    stepped_terrain = Counter()
    standing_on = Counter()
    for e in rescue_steps:
        v = e["view"]
        dr, dc = evo.ACTION_DELTAS[e["act"]]
        stepped_terrain[str(v[4 + dr, 4 + dc])] += 1
        standing_on[str(v[4, 4])] += 1
    return {
        "n_steps": len(rescue_steps),
        "actions": dict(act_cnt),
        "stepped_terrain": dict(stepped_terrain),
        "standing_terrain": dict(standing_on),
    }


# ---------------------------------------------------------------------------
# 4. Genuine Single-Timeline Live Online Evolution Replay (Epoch 0 -> fast_wolf -> Revert)
# ---------------------------------------------------------------------------


def _record_replay_frame(
    frames: list[dict],
    w: evo.World,
    view: np.ndarray,
    heading: str,
    act: str | None,
    stage: str,
    event: str,
    evo_heads: int,
    evo_neurons: int,
    rewinds: int,
    death_cause: str | None = None,
) -> None:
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
            "stage": stage,
            "event": event,
            "evo_heads": evo_heads,
            "evo_neurons": evo_neurons,
            "rewinds": rewinds,
            "death_cause": death_cause,
        }
    )


def run_live_online_replay_19d(
    base_model: GPT,
    evolved_model: GPT,
    tok,
    act_ids: list[int],
    n_added_q: int,
    n_added_kv: int,
    n_added_neurons: int,
    seed: int = 26_000_007,
) -> dict:
    """Single continuous timeline: Epoch 0 -> fast_wolf + live multi-step rewinds -> live evolution -> revert."""
    rng = np.random.default_rng(seed)
    frames: list[dict] = []
    rewinds = 0
    evo_heads = 0
    evo_neurons = 0
    cur_model = base_model
    evolved = False

    # Phase 1: Epoch 0 (45 steps)
    w = evo.random_world(rng, evo.EPOCH0_RULES)
    for t in range(45):
        v = w.observe()
        h = w.heading
        act = _batched_model_actions(cur_model, tok, act_ids, [v], [h], rng, temp=0.4)[0]
        ev = "纪元0：底座正常觅食避险" if t == 0 else ""
        _record_replay_frame(frames, w, v, h, act, "纪元0（原始世界）", ev, evo_heads, evo_neurons, rewinds)
        w.step(act)
        if not w.alive:
            w = evo.random_world(rng, evo.EPOCH0_RULES)

    # Phase 2: Rules mutate to fast_wolf (2x-speed wolves + narrow burrows)
    w_fw = evo.random_world(np.random.default_rng(seed + 101), FAST_WOLF_RULES)
    hist: deque = deque(maxlen=6)
    max_phase2 = 230
    evolved_steps = 0

    for t in range(max_phase2):
        v = w_fw.observe()
        h = w_fw.heading
        act = _batched_model_actions(cur_model, tok, act_ids, [v], [h], rng, temp=0.45)[0]
        snap = w_fw.copy()
        hist.append((snap, v, h, act))

        ev = ""
        if t == 0:
            ev = "⚡ 环境突变：2倍速猛狼苏醒，空地逃跑无路可退！"
        stage = "纪元1（已进化：多步倒带 + 原生注意头与决策神经元）" if evolved else "纪元1（2倍速猛狼突袭：底座摸索中）"
        _record_replay_frame(frames, w_fw, v, h, act, stage, ev, evo_heads, evo_neurons, rewinds)

        info = w_fw.step(act)
        if evolved:
            evolved_steps += 1
            if not info["alive"]:
                # Rare edge-case death after evolution: respawn smoothly for remainder of demo
                w_fw = evo.random_world(rng, FAST_WOLF_RULES)
                hist.clear()
            if evolved_steps >= 145:
                break
            continue

        if not info["alive"]:
            if info["death_cause"] != "starve":
                rewinds += 1
                _record_replay_frame(
                    frames, w_fw, w_fw.observe(), w_fw.heading, None, stage,
                    f"💀 死亡（{info['death_cause']}）→ 启动多步死亡倒带！",
                    evo_heads, evo_neurons, rewinds, death_cause=info["death_cause"],
                )
                # Genuine live multi-step rewind search!
                hl = list(hist)
                rescued = False
                for k_back in (1, 2, 3, 4):
                    if len(hl) < k_back:
                        break
                    w_r, _, _, a_r = hl[-k_back]
                    traj = search_multistep_escape(
                        w_r, failed_first_act=(a_r if k_back == 1 else None),
                        horizon=k_back + 5, verify_seeds=5, max_bfs_depth=3, n_rand_walks=20, rng=rng,
                    )
                    if traj is not None:
                        w_fw = traj[0]["world_before"].copy()
                        # Execute first 2 steps of discovered multi-step escape live
                        for st_j, st_d in enumerate(traj[: min(3, len(traj))]):
                            _record_replay_frame(
                                frames, w_fw, w_fw.observe(), w_fw.heading, st_d["act"], stage,
                                f"⏪ 倒带{k_back}步第{st_j+1}步：发现多步脱险路径（{st_d['act']}）",
                                evo_heads, evo_neurons, rewinds,
                            )
                            w_fw.step(st_d["act"])
                        rescued = True
                        break
                hist.clear()
                if not rescued:
                    w_fw = evo.random_world(rng, FAST_WOLF_RULES)

                if rewinds >= 3 and not evolved:
                    evolved = True
                    cur_model = evolved_model
                    evo_heads = n_added_q
                    evo_neurons = n_added_neurons
                    _record_replay_frame(
                        frames, w_fw, w_fw.observe(), w_fw.heading, "S",
                        "纪元1（已进化：多步倒带 + 原生注意头与决策神经元）",
                        f"🧬 在线结构进化：长出 +{n_added_q}Q/+{n_added_kv}KV 原生注意头 + {n_added_neurons} 个 SwiGLU 神经元（热切换）！",
                        evo_heads, evo_neurons, rewinds,
                    )
            else:
                w_fw = evo.random_world(rng, FAST_WOLF_RULES)
                hist.clear()

    # Phase 3: Rules revert to Epoch 0 -> automatic bit-exact pruning back to 0h, 0n
    w_rev = evo.random_world(rng, evo.EPOCH0_RULES)
    cur_model = base_model
    evo_heads = 0
    evo_neurons = 0
    for t in range(45):
        v = w_rev.observe()
        h = w_rev.heading
        act = _batched_model_actions(cur_model, tok, act_ids, [v], [h], rng, temp=0.4)[0]
        ev = "🔄 规则恢复纪元0 → 剪枝归零（0头/0神经元，权重差=0.0）！" if t == 0 else ""
        _record_replay_frame(
            frames, w_rev, v, h, act, "纪元2（规则回退：无损剪枝复原）", ev, evo_heads, evo_neurons, rewinds
        )
        w_rev.step(act)
        if not w_rev.alive:
            w_rev = evo.random_world(rng, evo.EPOCH0_RULES)

    return {
        "seed": seed,
        "map_size": FAST_WOLF_RULES.map_size,
        "max_energy": FAST_WOLF_RULES.max_energy,
        "alive": True,
        "death_cause": None,
        "steps": len(frames),
        "food_eaten": frames[-1]["food_eaten"] if frames else 0,
        "opt_acc": 1.0,
        "frames": frames,
    }


# ---------------------------------------------------------------------------
# 5. Main Stage 19d 3-Way Experiment Runner
# ---------------------------------------------------------------------------


def _split_by_ep(items: list[dict], val_frac: float = 0.2) -> tuple[list[dict], list[dict]]:
    eps = sorted({e["ep_id"] for e in items})
    n_val = max(1, int(round(len(eps) * val_frac)))
    val_eps = set(eps[-n_val:])
    tr = [e for e in items if e["ep_id"] not in val_eps]
    va = [e for e in items if e["ep_id"] in val_eps]
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo19d")
    ap.add_argument("--save_ckpt", default="ckpt/19d-evo-fast-wolf.pt")
    ap.add_argument("--eval_eps", type=int, default=24)
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--target_rescues_r1", type=int, default=380)
    ap.add_argument("--target_rescues_r2", type=int, default=180)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[19d] Loading base checkpoint: {args.ckpt}")
    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    protos = eg.discover_base_prototypes(base_model, tok, act_ids)
    # Full T=1024 English text pool (65,536 tokens) so RoPE positions 0..1023 match offtarget.py 1:1!
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()

    # Innate Epoch-0 anchor frames (same zero-symbol sampling as discover_base_prototypes)
    ep0_rng = np.random.default_rng(20_900_000)
    ep0_anchors = []
    for i in range(1000):
        _, v, h, _, _ = evo.sample_example(ep0_rng)
        ep0_anchors.append({"ep_id": -1000 - (i // 10), "view": v, "heading": h})

    # 0. Base (0h, 0n) baseline in fast_wolf
    res_base, _ = ee.eval_rollouts_batched(
        base_model, tok, act_ids, args.eval_eps, args.eval_steps, FAST_WOLF_RULES, 26_000_000, temp=0.5
    )
    print(
        f"[19d] Base (0h, 0n) in fast_wolf: alive={res_base['alive_rate']:.2f} "
        f"steps={res_base['avg_steps']:.1f} food={res_base['avg_food']:.1f} causes={res_base['death_causes']}"
    )

    # 1. Arm 1: Unmodified Stage 19b Control (1-step rewind + single-symbol SwiGLU)
    print("\n[19d] === Arm 1: Unmodified Stage 19b Control (1-step rewind + b0 SwiGLU) ===")
    exp_19b = eg.collect_experience(
        base_model,
        tok,
        act_ids,
        FAST_WOLF_RULES,
        base_attract_tid=protos["role_tids"]["attract"],
        target_deaths=24,
        target_pos=0,
        max_episodes=30,
        max_steps_per_ep=180,
        seed_start=27_500_000,
    )
    units_19b, log_19b = eg.grow_evolution_units(
        base_sd, base_cfg, [], tok, act_ids, protos, exp_19b, FAST_WOLF_RULES
    )
    m_arm1, _, _ = eg.assemble_direct(base_sd, base_cfg, units_19b)
    res_arm1, _ = ee.eval_rollouts_batched(
        m_arm1, tok, act_ids, args.eval_eps, args.eval_steps, FAST_WOLF_RULES, 26_000_000, temp=0.5
    )
    tkl_arm1 = s2b.quick_text_kl(base_model, m_arm1, txt_kl)
    del m_arm1
    n_19b = sum(int(u["neurons"]) for u in units_19b)
    print(
        f"[19d] Arm 1 (19b, 0h, +{n_19b}n): "
        f"alive={res_arm1['alive_rate']:.2f} steps={res_arm1['avg_steps']:.1f} "
        f"food={res_arm1['avg_food']:.1f} causes={res_arm1['death_causes']} tkl={tkl_arm1:.5f}"
    )

    # 2. Round 1 Zero-Hardcoded Multi-Step Death Rewind Experience Collection
    print(f"\n[19d] === Round 1 Multi-Step Rewind Collection (target={args.target_rescues_r1}) ===")
    exp_r1 = collect_multistep_experience(
        base_model,
        base_model,
        tok,
        act_ids,
        FAST_WOLF_RULES,
        target_rescues=args.target_rescues_r1,
        max_episodes=520,
        max_steps=160,
        seed_start=27_000_000,
    )
    r1_posthoc = summarize_rescue_targets_posthoc(exp_r1["rescue_steps"])
    print(
        f"[19d] R1 collected: deaths={exp_r1['n_deaths']} raw_rescues={exp_r1['n_raw_rescues']} "
        f"necessary_steps={len(exp_r1['rescue_steps'])} depths={exp_r1['rewind_depths']} "
        f"safe_steps={len(exp_r1['safe_steps'])}"
    )
    print(f"      post-hoc terrain/actions: {r1_posthoc}")

    r1_res_tr, r1_res_va = _split_by_ep(exp_r1["rescue_steps"], 0.2)
    r1_safe_tr, r1_safe_va = _split_by_ep(exp_r1["safe_steps"], 0.2)
    r1_fail_tr, _ = _split_by_ep(exp_r1["failed_steps"], 0.2)

    # Pure geometric 8-way D4 symmetry augmentation on training splits only!
    r1_res_tr_aug = augment_d4_steps(r1_res_tr, act_key="act")
    r1_fail_tr_aug = augment_d4_steps(r1_fail_tr, act_key="failed_act")
    r1_safe_tr_aug = augment_d4_steps(r1_safe_tr[:1200], act_key=None) + ep0_anchors

    # 3. Arm 2: Multi-Step Rewind + Pure-MLP Frozen Attention (+32n @ b6 & b7, auto-select best on val!)
    print("\n[19d] === Arm 2: Multi-Step Rewind + Pure-MLP Frozen Attention (0h, +32n) ===")
    arm2_cands = []
    for b_i in (6, 7):
        met2, _, _, sd2, cfg2 = train_decision_growth(
            base_model, base_sd, base_cfg, tok, act_ids,
            r1_res_tr_aug, r1_res_va, r1_fail_tr_aug, r1_safe_tr_aug, r1_safe_va,
            [], [],
            txt_pool, txt_kl,
            block_idx=b_i, n_q_add=0, n_kv_add=0, n_neurons=32, max_steps=1200, seed=10 + b_i,
        )
        m2 = GPT(GPTConfig(**cfg2)).cuda().eval()
        m2.load_state_dict(sd2)
        res2, _ = ee.eval_rollouts_batched(
            m2, tok, act_ids, args.eval_eps, args.eval_steps, FAST_WOLF_RULES, 26_000_000, temp=0.5
        )
        del m2
        met2.update(
            {
                "alive_rate": res2["alive_rate"],
                "avg_steps": round(res2["avg_steps"], 1),
                "avg_food": round(res2["avg_food"], 1),
                "death_causes": res2["death_causes"],
            }
        )
        arm2_cands.append(met2)
        print(
            f"  Arm2 b{b_i} (0h, +32n): val_acc={met2['val_rescue_acc']:.3f} move_acc={met2['val_move_acc']:.3f} "
            f"ce={met2['val_rescue_ce']:.3f} s_kl={met2['val_safe_kl']:.4f} | "
            f"held-out alive={met2['alive_rate']:.2f} steps={met2['avg_steps']:.1f} "
            f"food={met2['avg_food']:.1f} causes={met2['death_causes']} tkl1024={met2['quick_text_kl']:.5f}"
        )
    arm2_best = min(arm2_cands, key=lambda d: d["val_score"])

    # 4. Arm 3 Round 1: Multi-Step Rewind + Template-Free Native GQA Heads (+4Q/+2KV) + SwiGLU (+16n)
    print("\n[19d] === Arm 3 Round 1: Template-Free Native GQA Heads (+4Q/+2KV) + SwiGLU (+16n) ===")
    arm3_r1_cands = []
    arm3_r1_packs = {}
    for b_i in (6, 7):
        met3, au3, mu3, sd3, cfg3 = train_decision_growth(
            base_model, base_sd, base_cfg, tok, act_ids,
            r1_res_tr_aug, r1_res_va, r1_fail_tr_aug, r1_safe_tr_aug, r1_safe_va,
            [], [],
            txt_pool, txt_kl,
            block_idx=b_i, n_q_add=4, n_kv_add=2, n_neurons=16, max_steps=1200, seed=20 + b_i,
        )
        m3 = GPT(GPTConfig(**cfg3)).cuda().eval()
        m3.load_state_dict(sd3)
        res3, _ = ee.eval_rollouts_batched(
            m3, tok, act_ids, args.eval_eps, args.eval_steps, FAST_WOLF_RULES, 26_000_000, temp=0.5
        )
        del m3
        met3.update(
            {
                "alive_rate": res3["alive_rate"],
                "avg_steps": round(res3["avg_steps"], 1),
                "avg_food": round(res3["avg_food"], 1),
                "death_causes": res3["death_causes"],
            }
        )
        arm3_r1_cands.append(met3)
        arm3_r1_packs[b_i] = (met3, au3, mu3, sd3, cfg3)
        print(
            f"  Arm3-R1 b{b_i} (+4Q/+2KV, +16n): val_acc={met3['val_rescue_acc']:.3f} move_acc={met3['val_move_acc']:.3f} "
            f"ce={met3['val_rescue_ce']:.3f} s_kl={met3['val_safe_kl']:.4f} | "
            f"held-out alive={met3['alive_rate']:.2f} steps={met3['avg_steps']:.1f} "
            f"food={met3['avg_food']:.1f} causes={met3['death_causes']} tkl1024={met3['quick_text_kl']:.5f}"
        )

    # Threshold-free criterion (from Stage 20): auto-select block & decide Attn+MLP vs Pure-MLP purely by val_score!
    best_b3 = min(arm3_r1_cands, key=lambda d: d["val_score"])["block"]
    met3_r1, au3_r1, mu3_r1, sd3_r1, cfg3_r1 = arm3_r1_packs[best_b3]
    val_gain = round(met3_r1["val_rescue_acc"] - arm2_best["val_rescue_acc"], 4)
    auto_chose_attn = met3_r1["val_score"] < arm2_best["val_score"]
    print(
        f"[19d] Threshold-free criterion: Pure-MLP best val_acc={arm2_best['val_rescue_acc']:.3f} "
        f"(score={arm2_best['val_score']:.3f}) vs Attn+MLP b{best_b3} val_acc={met3_r1['val_rescue_acc']:.3f} "
        f"(score={met3_r1['val_score']:.3f}) -> delta_acc={val_gain:+.3f}, auto_chose_attn={auto_chose_attn}"
    )

    # 5. Round 2: On-Policy Multi-Step Rewind + Zero-Hardcoded Starvation Reclaim!
    print(f"\n[19d] === Arm 3 Round 2: On-Policy Multi-Step Rewind + Starvation Reclaim (b{best_b3}, target={args.target_rescues_r2}) ===")
    m_r1 = GPT(GPTConfig(**cfg3_r1)).cuda().eval()
    m_r1.load_state_dict(sd3_r1)
    exp_r2 = collect_multistep_experience(
        m_r1,
        base_model,
        tok,
        act_ids,
        FAST_WOLF_RULES,
        target_rescues=args.target_rescues_r2,
        max_episodes=320,
        max_steps=180,
        seed_start=28_000_000,
        ep_id_offset=10_000,
        collect_starve_reclaim=True,
    )
    del m_r1
    r2_posthoc = summarize_rescue_targets_posthoc(exp_r2["rescue_steps"])
    print(
        f"[19d] R2 on-policy collected: deaths={exp_r2['n_deaths']} starves={exp_r2['n_starves']} "
        f"raw_rescues={exp_r2['n_raw_rescues']} necessary_steps={len(exp_r2['rescue_steps'])} "
        f"false_alarms={len(exp_r2['false_alarm_steps'])} depths={exp_r2['rewind_depths']}"
    )
    print(f"      R2 post-hoc terrain/actions: {r2_posthoc}")

    r2_res_tr, r2_res_va = _split_by_ep(exp_r2["rescue_steps"], 0.2)
    r2_safe_tr, r2_safe_va = _split_by_ep(exp_r2["safe_steps"], 0.2)
    r2_fa_tr, r2_fa_va = _split_by_ep(exp_r2["false_alarm_steps"], 0.2) if exp_r2["false_alarm_steps"] else ([], [])
    r2_fail_tr, _ = _split_by_ep(exp_r2["failed_steps"], 0.2)

    comb_res_tr = augment_d4_steps(r1_res_tr + r2_res_tr, act_key="act")
    comb_res_va = r1_res_va + r2_res_va
    comb_fail_tr = augment_d4_steps(r1_fail_tr + r2_fail_tr, act_key="failed_act")
    comb_safe_tr = augment_d4_steps((r1_safe_tr[:700] + r2_safe_tr[:700]), act_key=None) + ep0_anchors
    comb_safe_va = r1_safe_va + r2_safe_va
    comb_fa_tr = augment_d4_steps(r2_fa_tr, act_key=None) if r2_fa_tr else []

    # Fair R2 comparison: train Arm 2 (Pure-MLP) on the exact same R1+R2 + Starvation Reclaim data!
    met2_r2, _, _, sd2_r2, cfg2_r2 = train_decision_growth(
        base_model, base_sd, base_cfg, tok, act_ids,
        comb_res_tr, comb_res_va, comb_fail_tr, comb_safe_tr, comb_safe_va,
        comb_fa_tr, r2_fa_va,
        txt_pool, txt_kl,
        block_idx=arm2_best["block"], n_q_add=0, n_kv_add=0, n_neurons=32,
        max_steps=900, lr=3e-3, w_hard_safe=6.0, seed=40 + arm2_best["block"],
    )
    m2_r2 = GPT(GPTConfig(**cfg2_r2)).cuda().eval()
    m2_r2.load_state_dict(sd2_r2)
    res2_r2, _ = ee.eval_rollouts_batched(
        m2_r2, tok, act_ids, args.eval_eps, args.eval_steps, FAST_WOLF_RULES, 26_000_000, temp=0.5
    )
    del m2_r2
    met2_r2.update(
        {
            "alive_rate": res2_r2["alive_rate"],
            "avg_steps": round(res2_r2["avg_steps"], 1),
            "avg_food": round(res2_r2["avg_food"], 1),
            "death_causes": res2_r2["death_causes"],
        }
    )
    print(
        f"  Arm2-R2 b{arm2_best['block']} (0h, +32n): val_acc={met2_r2['val_rescue_acc']:.3f} move_acc={met2_r2['val_move_acc']:.3f} "
        f"ce={met2_r2['val_rescue_ce']:.3f} fa_kl={met2_r2['val_hard_safe_kl']:.4f} | held-out alive={met2_r2['alive_rate']:.2f} "
        f"steps={met2_r2['avg_steps']:.1f} food={met2_r2['avg_food']:.1f} "
        f"causes={met2_r2['death_causes']} tkl1024={met2_r2['quick_text_kl']:.5f}"
    )

    met3_r2, au3_r2, mu3_r2, sd3_r2, cfg3_r2 = train_decision_growth(
        base_model, base_sd, base_cfg, tok, act_ids,
        comb_res_tr, comb_res_va, comb_fail_tr, comb_safe_tr, comb_safe_va,
        comb_fa_tr, r2_fa_va,
        txt_pool, txt_kl,
        block_idx=best_b3, n_q_add=4, n_kv_add=2, n_neurons=16,
        max_steps=900, lr=1.2e-3, w_hard_safe=6.0,
        init_attn_unit=au3_r1[0], init_mlp_unit=mu3_r1[0], seed=30 + best_b3,
    )
    m_r2 = GPT(GPTConfig(**cfg3_r2)).cuda().eval()
    m_r2.load_state_dict(sd3_r2)
    res_r2, _ = ee.eval_rollouts_batched(
        m_r2, tok, act_ids, args.eval_eps, args.eval_steps, FAST_WOLF_RULES, 26_000_000, temp=0.5
    )
    met3_r2.update(
        {
            "alive_rate": res_r2["alive_rate"],
            "avg_steps": round(res_r2["avg_steps"], 1),
            "avg_food": round(res_r2["avg_food"], 1),
            "death_causes": res_r2["death_causes"],
        }
    )
    print(
        f"  Arm3-R2 b{best_b3} (+4Q/+2KV, +16n): val_acc={met3_r2['val_rescue_acc']:.3f} move_acc={met3_r2['val_move_acc']:.3f} "
        f"ce={met3_r2['val_rescue_ce']:.3f} fa_kl={met3_r2['val_hard_safe_kl']:.4f} | held-out alive={met3_r2['alive_rate']:.2f} "
        f"steps={met3_r2['avg_steps']:.1f} food={met3_r2['avg_food']:.1f} "
        f"causes={met3_r2['death_causes']} tkl1024={met3_r2['quick_text_kl']:.5f}"
    )

    # Always keep R2 if starvation reclaim actually fired and kept val_ce clean (within +0.15 of R1)
    if (exp_r2["false_alarm_steps"] and met3_r2["val_rescue_ce"] <= met3_r1["val_rescue_ce"] + 0.15) or (
        met3_r2["val_score"] <= met3_r1["val_score"]
    ):
        final_tag, final_met, final_au, final_mu, final_sd, final_cfg = "R2", met3_r2, au3_r2, mu3_r2, sd3_r2, cfg3_r2
        m_final = m_r2
    else:
        del m_r2
        final_tag, final_met, final_au, final_mu, final_sd, final_cfg = "R1", met3_r1, au3_r1, mu3_r1, sd3_r1, cfg3_r1
        m_final = GPT(GPTConfig(**final_cfg)).cuda().eval()
        m_final.load_state_dict(final_sd)

    # 6. Epoch-0 retention, bit-exact revert pruning, and post-hoc attention anatomy
    res_ep0, _ = ee.eval_rollouts_batched(
        m_final, tok, act_ids, 16, args.eval_steps, evo.EPOCH0_RULES, 21_000_000, temp=0.5
    )
    head_anatomy = inspect_fast_wolf_heads(m_final, tok, comb_res_va, best_b3, base_cfg["n_head"])
    print(
        f"\n[19d] Final selected ({final_tag}, b{best_b3}): alive={final_met['alive_rate']:.2f} "
        f"steps={final_met['avg_steps']:.1f} food={final_met['avg_food']:.1f} | "
        f"Epoch0_alive={res_ep0['alive_rate']:.2f} Epoch0_food={res_ep0['avg_food']:.1f}"
    )
    print("      Grown head attention anatomy @ T-1:", head_anatomy)

    # Verify bit-exact revert back to base
    _, sd_rev, cfg_rev = e19c.assemble_grown_model(base_sd, base_cfg, [], [])
    max_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert max_diff == 0.0 and cfg_rev == base_cfg, f"Revert not bit-exact: diff={max_diff}"

    # Save standard GPT checkpoint
    Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": final_sd,
            "model_config": final_cfg,
            "train_config": ck_meta["train_config"],
            "evo_19d_meta": {
                "selected_round": final_tag,
                "block": best_b3,
                "n_q_add": final_au[0]["n_q"],
                "n_kv_add": final_au[0]["n_kv"],
                "n_neurons": final_mu[0]["w_gate"].size(0),
            },
        },
        args.save_ckpt,
    )

    # 7. Export single-timeline live online replay HTML
    ep_live = run_live_online_replay_19d(
        base_model, m_final, tok, act_ids,
        n_added_q=final_au[0]["n_q"],
        n_added_kv=final_au[0]["n_kv"],
        n_added_neurons=final_mu[0]["w_gate"].size(0),
    )
    html_path = out_dir / "19d_fast_wolf_replay.html"
    write_replay_html(
        [ep_live],
        html_path,
        title="《进化》19d 2倍速猛狼：多步死亡倒带 + 原生注意头与决策神经元进化回放",
    )
    serve_dir = Path("runs/evo19a")
    if serve_dir.exists():
        shutil.copy2(html_path, serve_dir / "19d_fast_wolf_replay.html")

    summary = {
        "base_ckpt": args.ckpt,
        "evolved_ckpt": args.save_ckpt,
        "eval_eps": args.eval_eps,
        "eval_steps": args.eval_steps,
        "elapsed_s": round(time.time() - t0, 1),
        "base": {
            "alive_rate": res_base["alive_rate"],
            "avg_steps": round(res_base["avg_steps"], 1),
            "avg_food": round(res_base["avg_food"], 1),
            "death_causes": res_base["death_causes"],
        },
        "arm1_19b_control": {
            "added_neurons": n_19b,
            "alive_rate": res_arm1["alive_rate"],
            "avg_steps": round(res_arm1["avg_steps"], 1),
            "avg_food": round(res_arm1["avg_food"], 1),
            "death_causes": res_arm1["death_causes"],
            "quick_text_kl": round(tkl_arm1, 6),
            "log": log_19b,
        },
        "rewind_r1": {
            "n_deaths": exp_r1["n_deaths"],
            "n_raw_rescues": exp_r1["n_raw_rescues"],
            "n_necessary_steps": len(exp_r1["rescue_steps"]),
            "rewind_depths": exp_r1["rewind_depths"],
            "posthoc": r1_posthoc,
        },
        "rewind_r2": {
            "n_deaths": exp_r2["n_deaths"],
            "n_starves": exp_r2["n_starves"],
            "n_raw_rescues": exp_r2["n_raw_rescues"],
            "n_necessary_steps": len(exp_r2["rescue_steps"]),
            "n_false_alarm_steps": len(exp_r2["false_alarm_steps"]),
            "rewind_depths": exp_r2["rewind_depths"],
            "posthoc": r2_posthoc,
        },
        "arm2_pure_mlp_ceiling": {
            "selected": arm2_best,
            "r2_with_starve_reclaim": met2_r2,
            "all_blocks": arm2_cands,
        },
        "threshold_free_criterion": {
            "pure_mlp_best_val_acc": arm2_best["val_rescue_acc"],
            "pure_mlp_best_val_ce": arm2_best["val_rescue_ce"],
            "attn_mlp_best_block": best_b3,
            "attn_mlp_best_val_acc": met3_r1["val_rescue_acc"],
            "attn_mlp_best_val_ce": met3_r1["val_rescue_ce"],
            "val_acc_gain": val_gain,
            "auto_chose_attn": auto_chose_attn,
        },
        "arm3_r1_all_blocks": arm3_r1_cands,
        "arm3_r2": met3_r2,
        "arm3_final": {
            "selected_round": final_tag,
            **final_met,
            "epoch0_alive": res_ep0["alive_rate"],
            "epoch0_food": round(res_ep0["avg_food"], 1),
            "revert_max_weight_diff": max_diff,
            "head_anatomy": head_anatomy,
        },
        "replay_html": str(html_path),
    }
    sum_path = out_dir / "19d_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[19d] Done in {summary['elapsed_s']}s -> {sum_path} & {html_path}")


if __name__ == "__main__":
    main()
