"""Stage 19d Rigorous Multi-Seed Benchmark: `19b + Decision-MLP (0h)` vs `19b + Decision-Attn+MLP (+4Q/+2KV)`.

Implements all three methodological upgrades requested for a decisive, statistically solid verdict on
whether `fast_wolf` truly needs new attention heads once Stage 19b (`0h, +2n @ b0`) runs first:
  1. Statistically solid evaluation (ZERO test leakage):
       - Layer selection (`b6` vs `b7`) strictly on `N_val = 48` validation worlds (`seed 35_000_000`).
       - `3` independent training seeds (`seed = 0, 1, 2`) at each arm's validation-selected layer.
       - Held-out `N_test = 128` Standard `fast_wolf` worlds (`narrow_scale=18.0`, `seed 40_000_000`)
         AND `N_test = 128` Sparse Far-Shelter `fast_wolf_sparse` worlds (`narrow_scale=6.0`,
         `seed 45_000_000`), evaluated at BOTH `T=0.5` and `T=0.0` (384 paired episodes per arm!),
         plus `N_ep0 = 64` Epoch-0 retention worlds (`seed 50_000_000`).
       - Paired McNemar significance test (`p-value`) + 3-seed mean ± std.
  2. Margin-gap counterfactual rewind labels (ZERO symbol hardcoding):
       - Tests each verified rescue trajectory step with 6 stochastic rollouts of `m_19b` for 6 steps:
           * High danger (`d3 >= 4/6`, or move-prefix `d3 >= 2/6`) -> `rescue_steps` ("keep hiding / enter")
           * Verified clear (`d6 == 0/6` for `clear_streak >= 2`)  -> `exit_safe_steps` ("wolf left, go forage!")
           * Ambiguous boundary zone                               -> dropped (zero label contradiction!)
  3. Explicit Far-Shelter (`dist(~) = 0, 1, 2, 3`) stratified behavioral evaluation + Sparse Far-Shelter
     rollout comparison to decide objectively whether attention heads provide a real, significant gain.

Usage:
    .venv/bin/python scripts/evo_19d_rigorous.py --out_dir runs/evo19d_rigorous
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19d as e19d  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402


# External simulator rules (NEVER inspected by any learner function!)
FAST_WOLF_STD: evo.WorldRules = e19d.FAST_WOLF_RULES
FAST_WOLF_SPARSE: evo.WorldRules = replace(e19d.FAST_WOLF_RULES, narrow_scale=6.0)


# ---------------------------------------------------------------------------
# 1. Zero-Hardcoded Margin-Gap Counterfactual Rewind Collector
# ---------------------------------------------------------------------------


@torch.no_grad()
def filter_margin_gap_counterfactual(
    policy_model: GPT,
    tok,
    act_ids: list[int],
    trajectories: list[dict],
    n_seeds: int = 6,
    danger_horizon: int = 3,
    clear_horizon: int = 6,
    batch_size: int = 256,
    seed: int = 1234,
) -> tuple[list[dict], list[dict]]:
    """Split each verified rescue trajectory into two clean, non-overlapping label sets (ZERO symbol names!):
      - `rescue_steps`: immediate danger (`d3 >= 4/6` for stay, `d3 >= 2/6` for move-prefix / step 0)
      - `exit_safe_steps`: verified threat-cleared (`d6 == 0/6` for `clear_streak >= 2` -> resume foraging!)
      - Ambiguous boundary states are dropped so there is zero label contradiction.
    """
    rng = np.random.default_rng(seed)
    flat_items = [(t_idx, step) for t_idx, tr in enumerate(trajectories) for step in tr["steps"]]
    if not flat_items:
        return [], []

    n_cand = len(flat_items)
    worlds: list[evo.World] = []
    cand_of: list[int] = []
    for c_i, (_, step) in enumerate(flat_items):
        for s_i in range(n_seeds):
            wc = step["world_before"].copy()
            wc.rng = np.random.default_rng(seed + c_i * 41 + s_i * 7919)
            worlds.append(wc)
            cand_of.append(c_i)

    active = list(range(len(worlds)))
    d_short = np.zeros(n_cand, dtype=int)
    d_long = np.zeros(n_cand, dtype=int)
    for step_i in range(clear_horizon):
        if not active:
            break
        views = [worlds[i].observe() for i in active]
        headings = [worlds[i].heading for i in active]
        acts = e19d._batched_model_actions(policy_model, tok, act_ids, views, headings, rng, temp=0.35, batch_size=batch_size)
        nxt = []
        for idx, act in zip(active, acts):
            if not worlds[idx].step(act)["alive"]:
                d_long[cand_of[idx]] += 1
                if step_i < danger_horizon:
                    d_short[cand_of[idx]] += 1
            else:
                nxt.append(idx)
        active = nxt

    stay_act = evo.ACTIONS[-1]
    by_traj: dict[int, list[tuple[int, dict, int, int]]] = {}
    for c_i, (t_idx, step) in enumerate(flat_items):
        by_traj.setdefault(t_idx, []).append((step["step_in_traj"], step, int(d_short[c_i]), int(d_long[c_i])))

    rescue_steps: list[dict] = []
    exit_safe_steps: list[dict] = []
    for t_idx, items in by_traj.items():
        items.sort(key=lambda z: z[0])
        tr = trajectories[t_idx]
        disengaged = False
        clear_streak = 0
        for j, step, c3, c6 in items:
            is_move = step["act"] != stay_act
            if not disengaged and ((j == 0 and c3 >= 2) or (is_move and c3 >= 2) or (j >= 1 and c3 >= 4)):
                clear_streak = 0
                rescue_steps.append(
                    {
                        "ep_id": tr["ep_id"],
                        "view": step["view"],
                        "heading": step["heading"],
                        "act": step["act"],
                        "k_depth": tr["k_depth"],
                        "step_in_traj": j,
                    }
                )
            elif j >= 1 and c6 == 0:
                disengaged = True
                clear_streak += 1
                # Require 2 consecutive 0/6-death steps so the threat has genuinely moved away!
                if clear_streak >= 2:
                    exit_safe_steps.append(
                        {
                            "ep_id": tr["ep_id"],
                            "view": step["view"],
                            "heading": step["heading"],
                        }
                    )
            elif j >= 1:
                disengaged = True
                clear_streak = 0

    return rescue_steps, exit_safe_steps


def collect_margin_gap_experience(
    policy_model: GPT,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    target_rescues: int = 600,
    max_episodes: int = 900,
    max_steps: int = 180,
    ring_k: int = 12,
    seed_start: int = 29_000_000,
    batch_size: int = 32,
) -> dict:
    """Batched on-policy multi-step death rewind with margin-gap stay-vs-exit counterfactual labels."""
    rng = np.random.default_rng(seed_start)
    raw_trajs: list[dict] = []
    failed_steps: list[dict] = []
    safe_steps: list[dict] = []
    total_deaths = 0
    rewind_depths = Counter()
    ep_launched = 0

    while ep_launched < max_episodes and len(raw_trajs) < target_rescues:
        cur_bs = min(batch_size, max_episodes - ep_launched)
        worlds = [evo.random_world(np.random.default_rng(seed_start + ep_launched + i), rules) for i in range(cur_bs)]
        ep_ids = [ep_launched + i for i in range(cur_bs)]
        ep_launched += cur_bs
        histories: list[deque] = [deque(maxlen=ring_k) for _ in range(cur_bs)]
        alive_idx = list(range(cur_bs))

        for t in range(max_steps):
            if not alive_idx:
                break
            views = [worlds[i].observe() for i in alive_idx]
            headings = [worlds[i].heading for i in alive_idx]
            acts = e19d._batched_model_actions(policy_model, tok, act_ids, views, headings, rng, temp=0.5, batch_size=256)
            next_alive = []
            for i, v, h, a in zip(alive_idx, views, headings, acts):
                snap = worlds[i].copy()
                histories[i].append((snap, v, h, a))
                info = worlds[i].step(a)
                if not info["alive"]:
                    if info["death_cause"] != "starve":
                        total_deaths += 1
                        hist = list(histories[i])
                        failed_steps.append({"ep_id": ep_ids[i], "view": v, "heading": h, "failed_act": a})
                        for k_back in (1, 2, 3, 4):
                            if len(hist) < k_back:
                                break
                            w_r, _, _, a_r = hist[-k_back]
                            traj = e19d.search_multistep_escape(
                                w_r,
                                failed_first_act=(a_r if k_back == 1 else None),
                                horizon=k_back + 8,
                                verify_seeds=5,
                                max_bfs_depth=3,
                                n_rand_walks=16,
                                rng=rng,
                            )
                            if traj is not None:
                                raw_trajs.append({"ep_id": ep_ids[i], "k_depth": k_back, "steps": traj})
                                rewind_depths[k_back] += 1
                                break
                else:
                    next_alive.append(i)
                    if len(histories[i]) == ring_k and (t % 3 == 0) and len(safe_steps) < 3000:
                        _, v_old, h_old, _ = histories[i][0]
                        safe_steps.append({"ep_id": ep_ids[i], "view": v_old, "heading": h_old})
            alive_idx = next_alive

    rescue_steps, exit_safe_steps = filter_margin_gap_counterfactual(
        policy_model, tok, act_ids, raw_trajs, n_seeds=6, danger_horizon=3, clear_horizon=6, seed=seed_start + 999
    )
    return {
        "rescue_steps": rescue_steps,
        "exit_safe_steps": exit_safe_steps,
        "failed_steps": failed_steps,
        "safe_steps": safe_steps,
        "n_deaths": total_deaths,
        "n_raw_rescues": len(raw_trajs),
        "rewind_depths": dict(sorted(rewind_depths.items())),
    }


# ---------------------------------------------------------------------------
# 2. Post-Hoc Label Audit, Stratified Far-Shelter Probe & Paired Statistics
# ---------------------------------------------------------------------------


def audit_label_purity_posthoc(rescue_steps: list[dict], exit_safe_steps: list[dict]) -> dict:
    def _stat(items):
        if not items:
            return {"n": 0}
        ds, on_n = [], []
        for e in items:
            v = e["view"]
            ws = np.argwhere(v == "W")
            ds.append(min((abs(r - 4) + abs(c - 4) for r, c in ws), default=99))
            on_n.append(v[4, 4] == "~")
        return {
            "n": len(items),
            "on_narrow": round(float(np.mean(on_n)), 3),
            "W_in_view": round(float(np.mean([d < 99 for d in ds])), 3),
            "W_le_3": round(float(np.mean([d <= 3 for d in ds])), 3),
            "W_le_4": round(float(np.mean([d <= 4 for d in ds])), 3),
            "W_ge_5_or_none": round(float(np.mean([d >= 5 for d in ds])), 3),
        }

    return {
        "rescue_S": _stat([e for e in rescue_steps if e["act"] == "S"]),
        "rescue_move": _stat([e for e in rescue_steps if e["act"] != "S"]),
        "exit_safe": _stat(exit_safe_steps),
    }


def build_stratified_far_shelter_suite(n_per_bucket: int = 300, seed: int = 55_000_000) -> dict:
    """Build clean held-out synthetic probe buckets isolating dist(~) = 0, 1, 2, 3 with W@d=2 vs W gone."""
    rng = np.random.default_rng(seed)
    buckets = {
        "on_narrow_W_near": [],     # target = 'S'
        "on_narrow_W_gone": [],     # target != 'S' (exit shelter & forage!)
        "shelter_d1_W_near": [],    # target = dir of d=1 '~'
        "shelter_d2_W_near": [],    # target = dir of d=2 '~' (far shelter!)
        "shelter_d3_W_near": [],    # target = dir of d=3 '~' (far shelter!)
    }
    dirs = [("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1)]
    for i in range(n_per_bucket):
        _, v, h, _, _ = evo.sample_example(rng)
        v0 = v.copy()
        # Clear any existing W, P, ~, #, ^ along cross axes so shortest path to target '~' is unambiguous
        v0[(v0 == "W") | (v0 == "P") | (v0 == "~")] = "+"
        for d_step in range(-3, 4):
            v0[4 + d_step, 4] = "+"
            v0[4, 4 + d_step] = "+"
        act_name, dr, dc = dirs[i % 4]
        # Place wolf at distance 2 perpendicular or opposite to the shelter direction
        w_dr, w_dc = -2 * dr, -2 * dc

        # Bucket 1: on '~' with W at dist 2 -> stay 'S'
        b1 = v0.copy()
        b1[4, 4] = "~"
        b1[4 + w_dr, 4 + w_dc] = "W"
        buckets["on_narrow_W_near"].append((b1, h, "S"))

        # Bucket 2: on '~' with NO W in view -> leave '~' (not 'S')
        b2 = v0.copy()
        b2[4, 4] = "~"
        buckets["on_narrow_W_gone"].append((b2, h, "NOT_S"))

        # Bucket 3/4/5: ONLY one '~' at exact dist 1 / 2 / 3 along (dr, dc), W at dist 2 opposite
        for dist_k, key in [(1, "shelter_d1_W_near"), (2, "shelter_d2_W_near"), (3, "shelter_d3_W_near")]:
            bk = v0.copy()
            bk[4 + dist_k * dr, 4 + dist_k * dc] = "~"
            bk[4 + w_dr, 4 + w_dc] = "W"
            buckets[key].append((bk, h, act_name))
    return buckets


@torch.no_grad()
def eval_stratified_far_shelter(model: GPT, tok, act_ids: list[int], suite: dict) -> dict:
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}
    out = {}
    for k, items in suite.items():
        vs = [x[0] for x in items]
        hs = [x[1] for x in items]
        probs = eg.predict_probs(model, tok, act_ids, vs, hs)
        preds = probs.argmax(axis=1)
        if k == "on_narrow_W_gone":
            # Success = does NOT choose 'S' (exits shelter to forage!)
            hits = (preds != act_to_i["S"]).astype(int)
            out[k] = {"acc": round(float(hits.mean()), 4), "p_stay": round(float(probs[:, act_to_i["S"]].mean()), 4), "hits": hits.tolist()}
        else:
            tgts = np.array([act_to_i[x[2]] for x in items])
            hits = (preds == tgts).astype(int)
            p_tgt = probs[np.arange(len(tgts)), tgts]
            out[k] = {"acc": round(float(hits.mean()), 4), "p_tgt": round(float(p_tgt.mean()), 4), "hits": hits.tolist()}
    return out


def mcnemar_pvalue(hits_a: list[int], hits_b: list[int]) -> dict:
    """Two-sided McNemar test with continuity correction (positive b10 means B beats A)."""
    a = np.asarray(hits_a, dtype=int)
    b = np.asarray(hits_b, dtype=int)
    n01 = int(((a == 0) & (b == 1)).sum())  # B wins, A loses
    n10 = int(((a == 1) & (b == 0)).sum())  # A wins, B loses
    n_disc = n01 + n10
    if n_disc == 0:
        return {"b_wins": 0, "a_wins": 0, "diff": 0.0, "p_value": 1.0}
    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / n_disc if abs(n01 - n10) > 0 else 0.0
    # Survival function of chi2(df=1) = erfc(sqrt(chi2 / 2))
    pval = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "b_wins": n01,
        "a_wins": n10,
        "diff": round(float(b.mean() - a.mean()), 4),
        "p_value": round(pval, 6),
    }


def eval_world_suite(
    model: GPT,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    n_eps: int,
    seed_start: int,
    temp: float,
    max_steps: int = 200,
) -> dict:
    res, _ = ee.eval_rollouts_batched(
        model, tok, act_ids, n_eps, max_steps, rules, seed_start, temp=temp, include_per_ep=True
    )
    alive_vec = res["per_ep_alive"]
    assert len(alive_vec) == n_eps, f"Expected {n_eps} per-episode outcomes, got {len(alive_vec)}"
    return {
        "alive_rate": round(float(res["alive_rate"]), 4),
        "avg_steps": round(float(res["avg_steps"]), 1),
        "avg_food": round(float(res["avg_food"]), 1),
        "death_causes": res["death_causes"],
        "alive_vec": alive_vec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo19d_rigorous")
    ap.add_argument("--n_val", type=int, default=48)
    ap.add_argument("--n_test", type=int, default=128)
    ap.add_argument("--n_ep0", type=int, default=64)
    ap.add_argument("--target_rescues", type=int, default=550)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    protos = eg.discover_base_prototypes(base_model, tok, act_ids)
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()
    far_suite = build_stratified_far_shelter_suite(n_per_bucket=300)

    ep0_rng = np.random.default_rng(20_900_000)
    ep0_anchors = []
    for i in range(1000):
        _, v, h, _, _ = evo.sample_example(ep0_rng)
        ep0_anchors.append({"ep_id": -1000 - (i // 10), "view": v, "heading": h})

    # 1. Step 1: Grow unmodified 19b (0h, +2n @ b0: W -> P)
    print("[Rig19d] === Step 1: Unmodified 19b (0h, +2n @ b0) ===")
    exp_19b = eg.collect_experience(
        base_model, tok, act_ids, FAST_WOLF_STD,
        base_attract_tid=protos["role_tids"]["attract"],
        target_deaths=24, target_pos=0, max_episodes=30, max_steps_per_ep=180, seed_start=27_500_000,
    )
    units_19b, _ = eg.grow_evolution_units(base_sd, base_cfg, [], tok, act_ids, protos, exp_19b, FAST_WOLF_STD)
    m_19b, sd_19b, cfg_19b = eg.assemble_direct(base_sd, base_cfg, units_19b)

    ref_19b = {
        "std_t05": eval_world_suite(m_19b, tok, act_ids, FAST_WOLF_STD, args.n_test, 40_000_000, 0.5),
        "std_t00": eval_world_suite(m_19b, tok, act_ids, FAST_WOLF_STD, args.n_test, 40_000_000, 0.0),
        "sparse_t05": eval_world_suite(m_19b, tok, act_ids, FAST_WOLF_SPARSE, args.n_test, 45_000_000, 0.5),
        "sparse_t00": eval_world_suite(m_19b, tok, act_ids, FAST_WOLF_SPARSE, args.n_test, 45_000_000, 0.0),
        "ep0_t05": eval_world_suite(m_19b, tok, act_ids, evo.EPOCH0_RULES, args.n_ep0, 50_000_000, 0.5),
        "far_probe": eval_stratified_far_shelter(m_19b, tok, act_ids, far_suite),
    }
    print(
        f"[Rig19d] 19b (N={args.n_test}): std T0.5={ref_19b['std_t05']['alive_rate']:.3f} T0.0={ref_19b['std_t00']['alive_rate']:.3f} | "
        f"sparse T0.5={ref_19b['sparse_t05']['alive_rate']:.3f} T0.0={ref_19b['sparse_t00']['alive_rate']:.3f} | "
        f"ep0={ref_19b['ep0_t05']['alive_rate']:.3f}"
    )

    # 2. Collect On-Policy Multi-Step Rewind with Margin-Gap Stay-vs-Exit Labels!
    print(f"\n[Rig19d] === Step 2: On-Policy Margin-Gap Rewind Collection (target={args.target_rescues}) ===")
    exp = collect_margin_gap_experience(
        m_19b, tok, act_ids, FAST_WOLF_STD,
        target_rescues=args.target_rescues, max_episodes=850, max_steps=180, seed_start=29_000_000,
    )
    purity = audit_label_purity_posthoc(exp["rescue_steps"], exp["exit_safe_steps"])
    print(
        f"[Rig19d] Collected: deaths={exp['n_deaths']} raw_rescues={exp['n_raw_rescues']} "
        f"rescue_steps={len(exp['rescue_steps'])} exit_safe={len(exp['exit_safe_steps'])} depths={exp['rewind_depths']}"
    )
    print(f"         Post-hoc label purity: {purity}")

    res_tr, res_va = e19d._split_by_ep(exp["rescue_steps"], 0.2)
    exit_tr, exit_va = e19d._split_by_ep(exp["exit_safe_steps"], 0.2)
    safe_tr, safe_va = e19d._split_by_ep(exp["safe_steps"], 0.2)
    fail_tr, _ = e19d._split_by_ep(exp["failed_steps"], 0.2)

    res_tr_aug = e19d.augment_d4_steps(res_tr, act_key="act")
    exit_tr_aug = e19d.augment_d4_steps(exit_tr, act_key=None)
    fail_tr_aug = e19d.augment_d4_steps(fail_tr, act_key="failed_act")
    safe_tr_aug = e19d.augment_d4_steps(safe_tr[:1200], act_key=None) + ep0_anchors

    # Helper to train & evaluate one arm on val worlds ONLY (no test leakage!)
    def _train_and_val(block_idx: int, n_q: int, n_kv: int, n_ff: int, seed: int):
        met, _, _, sd_f, cfg_f = e19d.train_decision_growth(
            m_19b, sd_19b, cfg_19b, tok, act_ids,
            res_tr_aug, res_va, fail_tr_aug, safe_tr_aug, safe_va,
            exit_tr_aug, exit_va,
            txt_pool, txt_kl,
            block_idx=block_idx, n_q_add=n_q, n_kv_add=n_kv, n_neurons=n_ff,
            max_steps=1200, lr=5e-3, w_safe=3.0, w_hard_safe=4.0, w_txt=12.0, seed=seed,
        )
        m_ev = GPT(GPTConfig(**cfg_f)).cuda().eval()
        m_ev.load_state_dict(sd_f)
        val_t05 = eval_world_suite(m_ev, tok, act_ids, FAST_WOLF_STD, args.n_val, 35_000_000, 0.5)
        val_t00 = eval_world_suite(m_ev, tok, act_ids, FAST_WOLF_STD, args.n_val, 35_000_000, 0.0)
        tkl_base = s2b.quick_text_kl(base_model, m_ev, txt_kl)
        del m_ev
        met["val_world_t05_alive"] = val_t05["alive_rate"]
        met["val_world_t05_causes"] = val_t05["death_causes"]
        met["val_world_t00_alive"] = val_t00["alive_rate"]
        met["val_world_t00_causes"] = val_t00["death_causes"]
        met["val_world_mean_alive"] = round(0.5 * (val_t05["alive_rate"] + val_t00["alive_rate"]), 4)
        met["quick_text_kl_vs_base"] = round(tkl_base, 6)
        return met, sd_f, cfg_f

    # 3. Validation-Only Layer Selection (`b6` vs `b7` on seed 0, strictly on `N_val=48` val worlds!)
    print(f"\n[Rig19d] === Step 3: Layer Selection Strictly on N_val={args.n_val} Validation Worlds (seed=0) ===")
    val_sel = {"mlp": {}, "attn": {}}
    seed0_cache = {"mlp": {}, "attn": {}}
    for b_i in (6, 7):
        met_m, sd_m, cfg_m = _train_and_val(b_i, 0, 0, 32, seed=100 + b_i)
        val_sel["mlp"][b_i] = met_m
        seed0_cache["mlp"][b_i] = (met_m, sd_m, cfg_m)
        print(
            f"  VAL 19b+MLP  b{b_i} (0h, +32n): val_acc={met_m['val_rescue_acc']:.3f} ce={met_m['val_rescue_ce']:.3f} "
            f"exit_kl={met_m['val_hard_safe_kl']:.4f} | val48 T0.5={met_m['val_world_t05_alive']:.3f} "
            f"T0.0={met_m['val_world_t00_alive']:.3f} ({met_m['val_world_t05_causes']})"
        )

        met_a, sd_a, cfg_a = _train_and_val(b_i, 4, 2, 16, seed=200 + b_i)
        val_sel["attn"][b_i] = met_a
        seed0_cache["attn"][b_i] = (met_a, sd_a, cfg_a)
        print(
            f"  VAL 19b+Attn b{b_i} (+4Q/+2KV,+16n): val_acc={met_a['val_rescue_acc']:.3f} ce={met_a['val_rescue_ce']:.3f} "
            f"exit_kl={met_a['val_hard_safe_kl']:.4f} | val48 T0.5={met_a['val_world_t05_alive']:.3f} "
            f"T0.0={met_a['val_world_t00_alive']:.3f} ({met_a['val_world_t05_causes']})"
        )

    b_mlp = max((6, 7), key=lambda b: (val_sel["mlp"][b]["val_world_mean_alive"], -val_sel["mlp"][b]["val_rescue_ce"]))
    b_attn = max((6, 7), key=lambda b: (val_sel["attn"][b]["val_world_mean_alive"], -val_sel["attn"][b]["val_rescue_ce"]))
    print(f"[Rig19d] Selected strictly on val48 -> b_mlp* = b{b_mlp}, b_attn* = b{b_attn}")

    # 4. Multi-Seed Training & Held-Out N_test=128 Evaluation (Standard + Sparse Far-Shelter + Stratified Probe + Ep0)
    print(f"\n[Rig19d] === Step 4: {len(seeds)}-Seed Evaluation on N_test={args.n_test} Held-Out Worlds ===")
    arm_runs = {"mlp": [], "attn": []}
    for arm, b_star, n_q, n_kv, n_ff, s_off in [
        ("mlp", b_mlp, 0, 0, 32, 100),
        ("attn", b_attn, 4, 2, 16, 200),
    ]:
        for s_idx, s_val in enumerate(seeds):
            if s_idx == 0:
                met, sd_f, cfg_f = seed0_cache[arm][b_star]
            else:
                met, sd_f, cfg_f = _train_and_val(b_star, n_q, n_kv, n_ff, seed=s_off + b_star + s_val * 1000)

            # Verify bit-exact base preservation
            for k, v_base in base_sd.items():
                sl = tuple(slice(0, s) for s in v_base.shape)
                assert torch.equal(sd_f[k][sl], v_base), f"Base mutated in {arm} s{s_val}!"

            m_ev = GPT(GPTConfig(**cfg_f)).cuda().eval()
            m_ev.load_state_dict(sd_f)
            ev_std05 = eval_world_suite(m_ev, tok, act_ids, FAST_WOLF_STD, args.n_test, 40_000_000, 0.5)
            ev_std00 = eval_world_suite(m_ev, tok, act_ids, FAST_WOLF_STD, args.n_test, 40_000_000, 0.0)
            ev_sp05 = eval_world_suite(m_ev, tok, act_ids, FAST_WOLF_SPARSE, args.n_test, 45_000_000, 0.5)
            ev_sp00 = eval_world_suite(m_ev, tok, act_ids, FAST_WOLF_SPARSE, args.n_test, 45_000_000, 0.0)
            ev_ep0 = eval_world_suite(m_ev, tok, act_ids, evo.EPOCH0_RULES, args.n_ep0, 50_000_000, 0.5)
            ev_far = eval_stratified_far_shelter(m_ev, tok, act_ids, far_suite)
            anatomy = e19d.inspect_fast_wolf_heads(m_ev, tok, res_va, b_star, cfg_19b["n_head"]) if n_q > 0 else None
            del m_ev

            if s_idx == 0:
                torch.save(
                    {"model": sd_f, "model_config": cfg_f, "train_config": ck_meta["train_config"], "meta": met},
                    Path(f"ckpt/19d-rigorous-{arm}-s0.pt"),
                )

            rec = {
                "seed": s_val,
                "block": b_star,
                "train_val": met,
                "std_t05": ev_std05,
                "std_t00": ev_std00,
                "sparse_t05": ev_sp05,
                "sparse_t00": ev_sp00,
                "ep0_t05": ev_ep0,
                "far_probe": {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in ev_far.items()},
                "_far_hits": {k: v["hits"] for k, v in ev_far.items()},
                "head_anatomy": anatomy,
            }
            arm_runs[arm].append(rec)
            print(
                f"  TEST {arm:4s} b{b_star} s{s_val} | std128 T0.5={ev_std05['alive_rate']:.3f} ({ev_std05['death_causes']}) "
                f"T0.0={ev_std00['alive_rate']:.3f} | sparse128 T0.5={ev_sp05['alive_rate']:.3f} T0.0={ev_sp00['alive_rate']:.3f} | "
                f"ep0_64={ev_ep0['alive_rate']:.3f} | far[exit={ev_far['on_narrow_W_gone']['acc']:.3f}, "
                f"d0={ev_far['on_narrow_W_near']['acc']:.3f}, d1={ev_far['shelter_d1_W_near']['acc']:.3f}, "
                f"d2={ev_far['shelter_d2_W_near']['acc']:.3f}, d3={ev_far['shelter_d3_W_near']['acc']:.3f}]"
            )

    # 5. Aggregate 3-seed mean ± std + Paired McNemar Tests (Attn vs MLP across all 3 * 128 = 384 test episodes!)
    def _agg(arm: str, key: str):
        vals = [r[key]["alive_rate"] for r in arm_runs[arm]]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "per_seed": vals}

    def _agg_far(arm: str, bkey: str):
        vals = [r["far_probe"][bkey]["acc"] for r in arm_runs[arm]]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "per_seed": vals}

    paired_tests = {}
    for key in ("std_t05", "std_t00", "sparse_t05", "sparse_t00", "ep0_t05"):
        ha = [h for r in arm_runs["mlp"] for h in r[key]["alive_vec"]]
        hb = [h for r in arm_runs["attn"] for h in r[key]["alive_vec"]]
        paired_tests[key] = mcnemar_pvalue(ha, hb)

    for bkey in ("on_narrow_W_near", "on_narrow_W_gone", "shelter_d1_W_near", "shelter_d2_W_near", "shelter_d3_W_near"):
        ha = [h for r in arm_runs["mlp"] for h in r["_far_hits"][bkey]]
        hb = [h for r in arm_runs["attn"] for h in r["_far_hits"][bkey]]
        paired_tests[f"far_{bkey}"] = mcnemar_pvalue(ha, hb)

    # Strip verbose per-item hit arrays before writing JSON
    for arm in ("mlp", "attn"):
        for r in arm_runs[arm]:
            r.pop("_far_hits", None)
            for k in ("std_t05", "std_t00", "sparse_t05", "sparse_t00", "ep0_t05"):
                r[k].pop("alive_vec", None)
    for k in ("std_t05", "std_t00", "sparse_t05", "sparse_t00", "ep0_t05"):
        ref_19b[k].pop("alive_vec", None)
    ref_19b["far_probe"] = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in ref_19b["far_probe"].items()}

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_val": args.n_val,
        "n_test": args.n_test,
        "n_ep0": args.n_ep0,
        "seeds": seeds,
        "selected_blocks_on_val": {"mlp": b_mlp, "attn": b_attn},
        "ref_19b": ref_19b,
        "label_purity_posthoc": purity,
        "rewind_stats": {
            "n_deaths": exp["n_deaths"],
            "n_raw_rescues": exp["n_raw_rescues"],
            "n_rescue_steps": len(exp["rescue_steps"]),
            "n_exit_safe_steps": len(exp["exit_safe_steps"]),
            "depths": exp["rewind_depths"],
        },
        "aggregate_3seed": {
            arm: {
                **{k: _agg(arm, k) for k in ("std_t05", "std_t00", "sparse_t05", "sparse_t00", "ep0_t05")},
                "far_probe": {
                    bk: _agg_far(arm, bk)
                    for bk in ("on_narrow_W_near", "on_narrow_W_gone", "shelter_d1_W_near", "shelter_d2_W_near", "shelter_d3_W_near")
                },
            }
            for arm in ("mlp", "attn")
        },
        "paired_mcnemar_attn_minus_mlp": paired_tests,
        "val_selection_seed0": val_sel,
        "runs": arm_runs,
    }

    out_path = out_dir / "rigorous_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[Rig19d] === FINAL 3-SEED SUMMARY (N_test=128 x 3 = 384 paired eps/arm) ===")
    for k in ("std_t05", "std_t00", "sparse_t05", "sparse_t00", "ep0_t05"):
        m_a = summary["aggregate_3seed"]["mlp"][k]
        m_b = summary["aggregate_3seed"]["attn"][k]
        pt = paired_tests[k]
        print(
            f"  {k:12s} | MLP(b{b_mlp}): {m_a['mean']:.3f}±{m_a['std']:.3f} | "
            f"Attn(b{b_attn}): {m_b['mean']:.3f}±{m_b['std']:.3f} | diff={pt['diff']:+.4f} p={pt['p_value']:.5f}"
        )
    for bk in ("on_narrow_W_near", "on_narrow_W_gone", "shelter_d1_W_near", "shelter_d2_W_near", "shelter_d3_W_near"):
        m_a = summary["aggregate_3seed"]["mlp"]["far_probe"][bk]
        m_b = summary["aggregate_3seed"]["attn"]["far_probe"][bk]
        pt = paired_tests[f"far_{bk}"]
        print(
            f"  {bk:18s} | MLP: {m_a['mean']:.3f}±{m_a['std']:.3f} | "
            f"Attn: {m_b['mean']:.3f}±{m_b['std']:.3f} | diff={pt['diff']:+.4f} p={pt['p_value']:.5f}"
        )
    print(f"[Rig19d] Done in {summary['elapsed_s']}s -> {out_path}")


if __name__ == "__main__":
    main()
