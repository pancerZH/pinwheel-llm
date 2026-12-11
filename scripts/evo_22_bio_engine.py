"""Stage 22: Unified Pure-Biological Evolution Engine (ZERO Time-Machine, ZERO BFS, ZERO Rewind Teacher).

Replaces Stage 21's hand-crafted rewind teacher (world copying, BFS, 5-seed lookahead, margin-gap filter,
pinned-stay filter, heading augmentation) with reward/pain-modulated plasticity applied identically across
all blind ecological niches:
  1. Pure Reward/Pain-Modulated Plasticity (visible-horizon `gamma = 0.72`):
       - External trauma (`death_cause != 'starve'`) -> `-5.0` acute pain -> exact log-space unlikelihood
         `logsumexp(z) - logsumexp(z_{!=a})` (zero underflow even when `1 - p_base < 1e-6`).
       - Eating (`info["ate"]`) -> `+1.0` pleasure (and `+1.5` full-lifespan survival) -> LTP `log pi(a)`.
       - Neutral safe states (`|G_t| < 0.05`) -> Dual Anchoring: strong trust-region KL to `pi_old`
         (`w_kl_parent = 0.20`) + weak restoring spring to frozen `pi_base` (`w_kl_base = 0.03`).
       - Hunger-modulated exploration temperature (`T = 0.70 + 0.65 * hunger`) + 5% spontaneous motor jitter.
  2. Proprioception & English Preservation on `blocks[0]` / `blocks[6]`:
       - Silence on English framing/proprioception (`:5`, `-12:`, `w_tail = 3.0`) + `T=1024` English silence
         (`w_txt = 3.0`).
  3. Organ Comparison (`L1_neurons (0h, +32n)` vs `L2_eye_plus_neurons (+4Q/+2KV@b0, +32n)`):
       - Evaluated strictly on `val48` (paired validation tests across >=3 seeds recommended for final choice).
  4. Revert-Pruning & Active-Niche Non-Pruning Verification:
       - Uses Stage 21's trigger + live-ablation check (`e21.run_blind_atrophy_prune_check`) on BOTH
         reverted `EPOCH0_RULES` (want 100% prune back to `diff == 0.0`) AND active mutated `rules`
         (want 0% false pruning).

Usage:
    .venv/bin/python scripts/evo_22_bio_engine.py --out_dir runs/evo22_bio
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_19d_rigorous as rig  # noqa: E402
import evo_21_unified as e21  # noqa: E402
import evo_grow as eg  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402


# External benchmark niches (NEVER inspected by any learner function!)
BLIND_NICHES: dict[str, evo.WorldRules] = dict(e21.BLIND_NICHES)


@torch.no_grad()
def collect_bio_rollouts(
    model: GPT,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    n_episodes: int = 39,
    max_steps: int = 160,
    gamma: float = 0.72,
    base_temp: float = 0.70,
    hunger_temp_boost: float = 0.65,
    motor_eps: float = 0.0,
    seed_start: int = 51_000_000,
) -> tuple[dict, dict]:
    """Pure online biological rollouts (ZERO world copying, ZERO BFS, ZERO lookahead)."""
    model.eval()
    act_t = torch.tensor(act_ids, device="cuda")
    rng = np.random.default_rng(seed_start)
    worlds = [evo.random_world(np.random.default_rng(seed_start + i), rules) for i in range(n_episodes)]
    ep_trajs: list[list[tuple]] = [[] for _ in range(n_episodes)]
    alive_idx = list(range(n_episodes))
    n_act = len(evo.ACTIONS)

    for step_t in range(max_steps):
        if not alive_idx:
            break
        views = [worlds[i].observe() for i in alive_idx]
        headings = [worlds[i].heading for i in alive_idx]
        temps = np.array(
            [
                base_temp + hunger_temp_boost * max(0.0, 1.0 - worlds[i].energy / max(1.0, float(rules.max_energy)))
                for i in alive_idx
            ],
            dtype=np.float32,
        )
        x = eg.encode_views(tok, views, headings).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = e21._forward_action_logits(model, x, act_t)
        t_ten = torch.tensor(temps, device="cuda").unsqueeze(-1)
        probs = F.softmax(logits / t_ten, dim=-1).cpu().numpy()
        x_cpu = x.cpu()

        next_alive = []
        for bi, wi in enumerate(alive_idx):
            p = (1.0 - motor_eps) * probs[bi] + (motor_eps / n_act)
            p = p / p.sum()
            a_i = int(rng.choice(n_act, p=p))
            info = worlds[wi].step(evo.ACTIONS[a_i])
            if not info["alive"]:
                # External trauma -> acute pain; internal starvation -> 0.0 (hunger drives temperature, not toxic floor)
                rew = 0.0 if info["death_cause"] == "starve" else -5.0
            else:
                rew = 1.0 if info["ate"] else 0.0
                next_alive.append(wi)
            ep_trajs[wi].append((x_cpu[bi], a_i, rew))
        alive_idx = next_alive

    xs, acts, rets = [], [], []
    alive_cnt = 0
    total_food = 0
    causes: dict[str, int] = {}
    for wi, traj in enumerate(ep_trajs):
        w = worlds[wi]
        alive_cnt += int(w.alive)
        total_food += w.food_eaten
        c = "None" if w.alive else (w.death_cause or "unknown")
        causes[c] = causes.get(c, 0) + 1
        g_val = 0.0
        ep_rets = [0.0] * len(traj)
        for ti in range(len(traj) - 1, -1, -1):
            g_val = traj[ti][2] + gamma * g_val
            ep_rets[ti] = g_val
        for (xi, ai, _), ret in zip(traj, ep_rets):
            xs.append(xi)
            acts.append(ai)
            rets.append(ret)

    batch = {
        "x": torch.stack(xs, dim=0),
        "act": torch.tensor(acts, dtype=torch.long),
        "ret": torch.tensor(rets, dtype=torch.float32),
    }
    stats = {
        "n_episodes": n_episodes,
        "n_steps": len(xs),
        "pop_alive": round(alive_cnt / max(1, n_episodes), 4),
        "pop_food": round(total_food / max(1, n_episodes), 2),
        "causes": causes,
    }
    return batch, stats


@torch.no_grad()
def probe_empty_cruising(model: GPT, tok, act_ids: list[int]) -> float:
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}
    g_empty = np.full((9, 9), evo.EMPTY, dtype="<U1")
    probs = eg.predict_probs(model, tok, act_ids, [g_empty] * 4, list(evo.HEADINGS), batch_size=4)
    return round(float(np.mean([probs[i, act_to_i[h]] for i, h in enumerate(evo.HEADINGS)])), 4)


def evolve_bio_lineage(
    niche_name: str,
    lineage_name: str,
    rules: evo.WorldRules,
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    txt_ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
    txt_kl: torch.Tensor,
    n_q_b0: int = 0,
    n_kv_b0: int = 0,
    n_ff_b0: int = 16,
    n_ff_b6: int = 16,
    total_episodes: int = 1560,
    eps_per_iter: int = 39,
    eval_every_iters: int = 8,
    lr: float = 2.5e-3,
    updates_per_iter: int = 20,
    minibatch_size: int = 64,
    w_kl_parent: float = 0.12,
    w_kl_base: float = 0.015,
    w_metab: float = 0.0,
    w_tail: float = 3.0,
    w_txt: float = 3.0,
    gamma: float = 0.72,
    seed: int = 0,
) -> tuple[dict, list[dict], list[dict], dict[str, torch.Tensor], dict]:
    """Evolve one biological lineage (L1 pure neurons OR L2 +4Q/+2KV eye) with ZERO time-machine."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    T_txt = txt_ref[0][0].size(1)
    n_txt = len(txt_ref[0][0])
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]

    attn_units = []
    if n_q_b0 > 0:
        attn_units.append(
            {
                "block": 0,
                "n_q": n_q_b0,
                "n_kv": n_kv_b0,
                "wq": torch.randn(n_q_b0 * hd, d_m) * 0.02,
                "wk": torch.randn(n_kv_b0 * hd, d_m) * 0.02,
                "wv": torch.randn(n_kv_b0 * hd, d_m) * 0.02,
                "wo": torch.randn(d_m, n_q_b0 * hd) * 1e-3,
            }
        )
    mlp_units = [
        {
            "block": 0,
            "w_gate": torch.randn(n_ff_b0, d_m) * 0.02,
            "w_up": torch.randn(n_ff_b0, d_m) * 0.02,
            "w_down": torch.randn(d_m, n_ff_b0) * 1e-3,
        },
        {
            "block": 6,
            "w_gate": torch.randn(n_ff_b6, d_m) * 0.02,
            "w_up": torch.randn(n_ff_b6, d_m) * 0.02,
            "w_down": torch.randn(d_m, n_ff_b6) * 1e-3,
        },
    ]

    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
    for p in m.parameters():
        p.requires_grad_(False)

    train_specs = [
        (m.blocks[0].mlp.w_gate, "row", d_ff0),
        (m.blocks[0].mlp.w_up, "row", d_ff0),
        (m.blocks[0].mlp.w_down, "col", d_ff0),
        (m.blocks[6].mlp.w_gate, "row", d_ff0),
        (m.blocks[6].mlp.w_up, "row", d_ff0),
        (m.blocks[6].mlp.w_down, "col", d_ff0),
    ]
    if n_q_b0 > 0:
        train_specs.extend(
            [
                (m.blocks[0].attn.wq, "row", n_h0 * hd),
                (m.blocks[0].attn.wk, "row", n_kv0 * hd),
                (m.blocks[0].attn.wv, "row", n_kv0 * hd),
                (m.blocks[0].attn.wo, "col", n_h0 * hd),
            ]
        )

    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        ref = mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()
        base_copies.append((mod.weight, axis, start, ref))

    n_iters = total_episodes // eps_per_iter
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters * updates_per_iter, eta_min=2e-4)
    act_t = torch.tensor(act_ids, device="cuda")
    rng = np.random.default_rng(seed + 100)

    pain_buf: deque = deque(maxlen=2500)
    pleasure_buf: deque = deque(maxlen=2500)
    neutral_buf: deque = deque(maxlen=2500)

    ep_seen = 0
    val_curve = []
    best_val = None  # (val_score, val_alive, val_food, ep_seen, sd_cpu)

    for it in range(1, n_iters + 1):
        batch, stats = collect_bio_rollouts(
            m, tok, act_ids, rules,
            n_episodes=eps_per_iter, max_steps=160, gamma=gamma,
            seed_start=51_000_000 + seed * 100_000 + it * 1000,
        )
        ep_seen += eps_per_iter

        x_all = batch["x"]
        act_all = batch["act"]
        ret_all = batch["ret"]

        # Dual anchoring references: strong parent trust-region `pi_old` + weak frozen `pi_base` spring!
        m.eval()
        old_lp_chunks, base_lp_chunks = [], []
        with torch.no_grad():
            for k in range(0, len(x_all), 256):
                xb_k = x_all[k : k + 256].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo_o = e21._forward_action_logits(m, xb_k, act_t)
                    lo_b = e21._forward_action_logits(base_model, xb_k, act_t)
                old_lp_chunks.append(F.log_softmax(lo_o, dim=-1).cpu())
                base_lp_chunks.append(F.log_softmax(lo_b, dim=-1).cpu())
        old_lp_all = torch.cat(old_lp_chunks, dim=0)
        base_lp_all = torch.cat(base_lp_chunks, dim=0)

        for i in range(len(x_all)):
            gv = float(ret_all[i])
            item = (x_all[i], int(act_all[i]), gv, old_lp_all[i], base_lp_all[i])
            if gv <= -1.5:
                pain_buf.append(item)
            elif gv >= 0.34:
                pleasure_buf.append(item)
            elif abs(gv) < 0.05:
                neutral_buf.append(item)

        pain_list = list(pain_buf)
        pleas_list = list(pleasure_buf)
        neut_list = list(neutral_buf)

        def _sample_buf(buf_list, k):
            if not buf_list:
                return None
            idx = rng.integers(0, len(buf_list), size=min(k, len(buf_list)))
            xb = torch.stack([buf_list[i][0] for i in idx], dim=0).cuda()
            ab = torch.tensor([buf_list[i][1] for i in idx], dtype=torch.long, device="cuda")
            gb = torch.tensor([buf_list[i][2] for i in idx], dtype=torch.float32, device="cuda")
            olp = torch.stack([buf_list[i][3] for i in idx], dim=0).cuda()
            blp = torch.stack([buf_list[i][4] for i in idx], dim=0).cuda()
            return xb, ab, gb, olp, blp

        m.train()
        for _u in range(updates_per_iter):
            opt.zero_grad()
            loss = torch.tensor(0.0, device="cuda")
            metab_x = None

            # 1. Acute pain channel: exact log-space `-log(1 - pi(a)) = logsumexp(lo) - logsumexp(lo_{!=a})`
            pb = _sample_buf(pain_list, minibatch_size)
            if pb is not None:
                xb, ab, gb, _, _ = pb
                metab_x = xb
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = e21._forward_action_logits(m, xb, act_t)
                lse_all = torch.logsumexp(lo, dim=-1)
                mask_a = F.one_hot(ab, num_classes=lo.size(-1)).bool()
                lse_other = torch.logsumexp(lo.masked_fill(mask_a, -1e4), dim=-1)
                neg_log_1mp = (lse_all - lse_other).clamp(min=0.0, max=12.0)
                w_pain = (-gb).clamp(max=5.0) / 5.0
                loss = loss + (w_pain * neg_log_1mp).mean()

            # 2. Pleasure channel: LTP `log pi(a)` + gentle parent trust-region
            plb = _sample_buf(pleas_list, minibatch_size // 2)
            if plb is not None:
                xb, ab, gb, olp, _ = plb
                if metab_x is None:
                    metab_x = xb
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = e21._forward_action_logits(m, xb, act_t)
                logp = F.log_softmax(lo, dim=-1)
                p = logp.exp()
                log_pa = logp[torch.arange(len(ab), device="cuda"), ab]
                w_pl = gb.clamp(max=2.0) / 2.0
                kl_pl = (p * (logp - olp)).sum(dim=-1).mean()
                loss = loss - 1.0 * (w_pl * log_pa).mean() + (0.10 * w_kl_parent) * kl_pl

            # 3. Neutral homeostasis channel: Dual Anchoring (strong parent `pi_old` + weak base `pi_base` spring!)
            nb = _sample_buf(neut_list, minibatch_size // 2)
            if nb is not None:
                xb, _, _, olp, blp = nb
                metab_x = xb if metab_x is None else torch.cat([metab_x[:16], xb[:16]], dim=0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = e21._forward_action_logits(m, xb, act_t)
                logp = F.log_softmax(lo, dim=-1)
                p = logp.exp()
                kl_old = (p * (logp - olp)).sum(dim=-1).mean()
                kl_base = (p * (logp - blp)).sum(dim=-1).mean()
                loss = loss + w_kl_parent * kl_old + w_kl_base * kl_base

            # 4. Cortical metabolic sparsity on b0 visual grid + strong silence on English/proprioception framing
            if metab_x is not None and (w_metab > 0 or w_tail > 0):
                xm = metab_x[:32]
                pf_m = m.prefix_lengths(xm)
                Tm = xm.size(1)
                cos_m, sin_m = m.cos[:Tm], m.sin[:Tm]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    h_in_m = m.tok_emb(xm)
                    h_ref_m = base_model.blocks[0](h_in_m, cos_m, sin_m, None, pf_m).float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h_cur_m = m.blocks[0](h_in_m, cos_m, sin_m, None, pf_m).float()
                diff_m = h_cur_m - h_ref_m
                if w_metab > 0:
                    loss = loss + w_metab * diff_m[:, 5:-12].pow(2).mean()
                if w_tail > 0:
                    loss = loss + w_tail * (diff_m[:, :5].pow(2).mean() + diff_m[:, -12:].pow(2).mean())

            # 5. Direct T=1024 English residual silence at b0 & b6
            itxt = rng.integers(0, n_txt, size=2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ro0 = m.blocks[0](txt_ref[0][0][itxt].cuda(), m.cos[:T_txt], m.sin[:T_txt], None, None).float()
                ro6 = m.blocks[6](txt_ref[6][0][itxt].cuda(), m.cos[:T_txt], m.sin[:T_txt], None, None).float()
            loss_txt = (ro0 - txt_ref[0][1][itxt].cuda().float()).pow(2).mean() + (
                ro6 - txt_ref[6][1][itxt].cuda().float()
            ).pow(2).mean()
            loss = loss + w_txt * loss_txt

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

        # Periodic validation check strictly on `val48` (seed=36_000_000, NEVER test!)
        if it % eval_every_iters == 0 or it == n_iters:
            m.eval()
            val_ev = rig.eval_world_suite(m, tok, act_ids, rules, 48, 36_000_000, 0.5)
            val_ev.pop("alive_vec", None)
            cr = probe_empty_cruising(m, tok, act_ids)
            tkl = round(s2b.quick_text_kl(base_model, m, txt_kl), 6)
            v_score = round(val_ev["alive_rate"] + 0.005 * val_ev["avg_food"], 6)
            val_curve.append(
                {
                    "episodes": ep_seen,
                    "pop_alive": stats["pop_alive"],
                    "val48_alive": val_ev["alive_rate"],
                    "val48_food": val_ev["avg_food"],
                    "val48_causes": val_ev["death_causes"],
                    "cruise": cr,
                    "tkl1024": tkl,
                }
            )
            print(
                f"  [{niche_name} | {lineage_name}] ep={ep_seen:4d} | pop={stats['pop_alive']:.3f} "
                f"buf(P={len(pain_buf)},F={len(pleasure_buf)},N={len(neutral_buf)}) | "
                f"val48: alive={val_ev['alive_rate']:.3f} food={val_ev['avg_food']:.1f} causes={val_ev['death_causes']} | "
                f"cruise={cr:.3f} tkl={tkl:.5f} ({time.time()-t0:.0f}s)"
            )
            if best_val is None or v_score >= best_val[0]:
                sd_snap = {k: v.detach().cpu().to(base_sd[k].dtype).clone() for k, v in m.state_dict().items()}
                best_val = (v_score, val_ev["alive_rate"], val_ev["avg_food"], ep_seen, cr, tkl, sd_snap)

    del m
    v_score, v_alive, v_food, best_ep, best_cr, best_tkl, sd_best = best_val
    for k, v_base in base_sd.items():
        sl = tuple(slice(0, s) for s in v_base.shape)
        assert torch.equal(sd_best[k][sl], v_base), f"Base weight {k} mutated!"

    out_attn = []
    if n_q_b0 > 0:
        out_attn.append(
            {
                "block": 0,
                "n_q": n_q_b0,
                "n_kv": n_kv_b0,
                "wq": sd_best["blocks.0.attn.wq.weight"][n_h0 * hd :].clone(),
                "wk": sd_best["blocks.0.attn.wk.weight"][n_kv0 * hd :].clone(),
                "wv": sd_best["blocks.0.attn.wv.weight"][n_kv0 * hd :].clone(),
                "wo": sd_best["blocks.0.attn.wo.weight"][:, n_h0 * hd :].clone(),
            }
        )
    out_mlp = [
        {
            "block": b_i,
            "w_gate": sd_best[f"blocks.{b_i}.mlp.w_gate.weight"][d_ff0:].clone(),
            "w_up": sd_best[f"blocks.{b_i}.mlp.w_up.weight"][d_ff0:].clone(),
            "w_down": sd_best[f"blocks.{b_i}.mlp.w_down.weight"][:, d_ff0:].clone(),
        }
        for b_i in (0, 6)
    ]

    rep = {
        "lineage": lineage_name,
        "n_q_b0": n_q_b0,
        "n_kv_b0": n_kv_b0,
        "n_ff_b0": n_ff_b0,
        "n_ff_b6": n_ff_b6,
        "best_val_ep": best_ep,
        "best_val_alive": v_alive,
        "best_val_food": v_food,
        "best_val_score": v_score,
        "best_cruise": best_cr,
        "best_tkl1024": best_tkl,
        "elapsed_s": round(time.time() - t0, 1),
        "val_curve": val_curve,
    }
    return rep, out_attn, out_mlp, sd_best, cfg_g


def evolve_blind_niche_bio(
    niche_name: str,
    rules: evo.WorldRules,
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    txt_ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
    txt_kl: torch.Tensor,
    total_episodes: int = 1560,
    eval_every_iters: int = 8,
    eye_metabolic_cost: float = 0.04,
    lineages: tuple[str, ...] = ("L1", "L2"),
    w_kl_parent: float = 0.12,
    w_kl_base: float = 0.015,
    n_test: int = 64,
    test_seed: int = 42_000_000,
    seed_offset: int = 0,
) -> tuple[dict, dict[str, torch.Tensor], dict]:
    """Evolve requested lineages (`L1` / `L2`) and select winner strictly on `val48`."""
    t0 = time.time()
    print(f"\n[Stage22-Bio] ================= BLIND NICHE: {niche_name} =================")
    base_test = rig.eval_world_suite(base_model, tok, act_ids, rules, n_test, test_seed, 0.5)
    base_test.pop("alive_vec", None)
    print(
        f"  [Base] test{n_test}: alive={base_test['alive_rate']:.3f} "
        f"food={base_test['avg_food']:.1f} causes={base_test['death_causes']}"
    )

    packs: dict[str, tuple] = {}
    if "L1" in lineages:
        packs["L1"] = evolve_bio_lineage(
            niche_name, "L1_neurons(0h)", rules, base_model, base_sd, base_cfg, tok, act_ids, txt_ref, txt_kl,
            n_q_b0=0, n_kv_b0=0, total_episodes=total_episodes, eval_every_iters=eval_every_iters,
            w_kl_parent=w_kl_parent, w_kl_base=w_kl_base, seed=seed_offset + 1,
        )
    if "L2" in lineages:
        packs["L2"] = evolve_bio_lineage(
            niche_name, "L2_eye(+4Q)", rules, base_model, base_sd, base_cfg, tok, act_ids, txt_ref, txt_kl,
            n_q_b0=4, n_kv_b0=2, total_episodes=total_episodes, eval_every_iters=eval_every_iters,
            w_kl_parent=w_kl_parent, w_kl_base=w_kl_base, seed=seed_offset + 2,
        )

    fit1 = round(packs["L1"][0]["best_val_score"], 6) if "L1" in packs else -999.0
    fit2 = round(packs["L2"][0]["best_val_score"] - eye_metabolic_cost, 6) if "L2" in packs else -999.0
    if "L2" in packs and fit2 > fit1:
        winner = "L2_eye_plus_neurons"
        w_rep, w_au, w_mu, w_sd, w_cfg = packs["L2"]
    else:
        winner = "L1_pure_neurons"
        w_rep, w_au, w_mu, w_sd, w_cfg = packs["L1"]

    if "L1" in packs and "L2" in packs:
        print(
            f"  [Selection {niche_name}] L1(0h) val={packs['L1'][0]['best_val_alive']:.3f} (fit={fit1:.3f}) vs "
            f"L2(+4Q) val={packs['L2'][0]['best_val_alive']:.3f} (fit={fit2:.3f}, cost={eye_metabolic_cost}) => WINNER: {winner}"
        )

    m_win = GPT(GPTConfig(**w_cfg)).cuda().eval()
    m_win.load_state_dict(w_sd)
    final_test = rig.eval_world_suite(m_win, tok, act_ids, rules, n_test, test_seed, 0.5)
    final_test.pop("alive_vec", None)
    ep0_test = rig.eval_world_suite(m_win, tok, act_ids, evo.EPOCH0_RULES, n_test, test_seed, 0.5)
    ep0_test.pop("alive_vec", None)
    del m_win

    other_test = None
    if "L1" in packs and "L2" in packs:
        o_pack = packs["L1"] if winner == "L2_eye_plus_neurons" else packs["L2"]
        m_other = GPT(GPTConfig(**o_pack[4])).cuda().eval()
        m_other.load_state_dict(o_pack[3])
        other_test = rig.eval_world_suite(m_other, tok, act_ids, rules, n_test, test_seed, 0.5)
        other_test.pop("alive_vec", None)
        del m_other

    prune_ep0 = e21.run_blind_atrophy_prune_check(
        base_model, base_sd, base_cfg, w_au, w_mu, tok, act_ids, evo.EPOCH0_RULES,
        n_trials=8, seed_base=95_000 + seed_offset * 100,
    )
    prune_active = e21.run_blind_atrophy_prune_check(
        base_model, base_sd, base_cfg, w_au, w_mu, tok, act_ids, rules,
        n_trials=8, seed_base=97_000 + seed_offset * 100,
    )

    print(
        f"  [FINAL {niche_name}] winner={winner} ({w_rep['n_q_b0']}h, +{w_rep['n_ff_b0']+w_rep['n_ff_b6']}n, ep={w_rep['best_val_ep']}) | "
        f"test{n_test}: base={base_test['alive_rate']:.3f} -> win={final_test['alive_rate']:.3f} "
        f"(food={final_test['avg_food']:.1f}, causes={final_test['death_causes']}) | "
        f"cruise={w_rep['best_cruise']:.3f} | ep0_before_prune={ep0_test['alive_rate']:.3f} | "
        f"ep0_prune={prune_ep0['pruned_to_zero_rate']:.1%} active_false_prune={prune_active['pruned_to_zero_rate']:.1%} (diff={prune_ep0['revert_max_weight_diff']})"
    )

    out = {
        "niche": niche_name,
        "elapsed_s": round(time.time() - t0, 1),
        "winner": winner,
        "added_q_heads": w_rep["n_q_b0"],
        "added_kv_heads": w_rep["n_kv_b0"],
        "added_neurons": w_rep["n_ff_b0"] + w_rep["n_ff_b6"],
        "base_test": base_test,
        "final_test": final_test,
        "runner_up_test": other_test,
        "winner_cruise": w_rep["best_cruise"],
        "winner_tkl1024": w_rep["best_tkl1024"],
        "ep0_before_prune": ep0_test,
        "blind_revert_prune_ep0": prune_ep0,
        "active_niche_false_prune": prune_active,
        "fitness": {"l1": fit1, "l2": fit2, "eye_metabolic_cost": eye_metabolic_cost},
        "lineages": {k: packs[k][0] for k in packs},
    }
    return out, w_sd, w_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo22_bio")
    ap.add_argument("--niches", default="toxic_mushroom,diet_flip,fast_wolf,swarm_forage")
    ap.add_argument("--lineages", default="L1,L2")
    ap.add_argument("--total_episodes", type=int, default=1560)
    ap.add_argument("--eval_every_iters", type=int, default=8)
    ap.add_argument("--w_kl_parent", type=float, default=0.12)
    ap.add_argument("--w_kl_base", type=float, default=0.015)
    ap.add_argument("--eye_cost", type=float, default=0.04)
    ap.add_argument("--n_test", type=int, default=64)
    ap.add_argument("--test_seed", type=int, default=42_000_000)
    ap.add_argument("--seed_offset", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()
    txt_ref = e21._precompute_txt_block_ref(base_model, txt_pool, blocks=(0, 6))

    lin_tup = tuple(x.strip() for x in args.lineages.split(",") if x.strip())
    all_reports = {}
    for idx, niche in enumerate([n.strip() for n in args.niches.split(",") if n.strip()]):
        rep, sd_w, cfg_w = evolve_blind_niche_bio(
            niche,
            BLIND_NICHES[niche],
            base_model,
            base_sd,
            base_cfg,
            tok,
            act_ids,
            txt_ref,
            txt_kl,
            total_episodes=args.total_episodes,
            eval_every_iters=args.eval_every_iters,
            eye_metabolic_cost=args.eye_cost,
            lineages=lin_tup,
            w_kl_parent=args.w_kl_parent,
            w_kl_base=args.w_kl_base,
            n_test=args.n_test,
            test_seed=args.test_seed,
            seed_offset=args.seed_offset + idx * 100,
        )
        all_reports[niche] = rep
        torch.save(
            {"model": sd_w, "model_config": cfg_w, "train_config": ck_meta["train_config"], "meta": rep},
            out_dir / f"22-bio-{niche}.pt",
        )

    out_path = out_dir / "stage22_bio_summary.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "niches": all_reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Stage22-Bio] ALL NICHES DONE in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
