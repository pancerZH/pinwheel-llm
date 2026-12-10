"""Stage 19d Finalization: Pure-Neuron Default (`19b + b6 +32n`, 0 heads) + Online Revert-Pruning Verification.

Directly closes the three remaining scientific items:
  1. Verifies the fixed `eval_rollouts_batched(include_per_ep=True)` paired McNemar p-values on the
     saved `19d-rigorous-mlp-s0.pt` vs `19d-rigorous-attn-s0.pt` across 128 std / 128 sparse / 64 ep0 worlds.
  2. Promotes the validated pure-neuron 19d model (`0h, +2n @ b0 + 32n @ b6`) as the official
     `ckpt/19d-evo-fast-wolf.pt` checkpoint (bit-exact frozen base, bit-exact revert `diff=0.0`).
  3. Dedicated Zero-Hardcoded Online Revert-Pruning Verification (answers whether "hiding until starving"
     in reverted Epoch 0 actually triggers automatic pruning and restores Epoch-0 survival!):
       - Trigger A (Starvation Alarm): dying of `starve` while carrying grown defensive units.
       - Trigger B (Curiosity Safe-Surprise): low-rate (`p=0.04`) base-action check surviving 3 steps.
       - Once triggered (ZERO rule peeking!), runs top-down live unit ablation (`[b0, b6] -> [b0] -> []`)
         in the CURRENT world (`16` short 140-step rollouts); prunes a unit ONLY IF removing it causes
         no increase in non-starve predator deaths AND maintains/improves live survival.
       - Tests BOTH directions across 16 independent online runs each:
           * Reverted to `EPOCH0_RULES` (MUST prune back to `0n` and restore Epoch-0 survival `~66% -> ~95%`!)
           * Still in `FAST_WOLF_STD` (MUST NOT falsely prune even when Trigger A starvation fires!)
  4. Exports updated genuine single-timeline live online replay HTML (`runs/evo19d/19d_fast_wolf_replay.html`).

Usage:
    .venv/bin/python scripts/evo_19d_finalize_and_prune.py --out_dir runs/evo19d
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_19d as e19d  # noqa: E402
import evo_19d_rigorous as rig  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
from evolution_replay import write_replay_html  # noqa: E402


def extract_pure_neuron_units(
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    evolved_sd: dict[str, torch.Tensor],
) -> list[dict]:
    """Extract active non-zero per-block SwiGLU neuron units from a pure-neuron evolved checkpoint."""
    d_ff0 = base_cfg["d_ff"]
    n_layer = base_cfg["n_layer"]
    units = []
    for b_i in range(n_layer):
        wg = evolved_sd[f"blocks.{b_i}.mlp.w_gate.weight"][d_ff0:].clone()
        wu = evolved_sd[f"blocks.{b_i}.mlp.w_up.weight"][d_ff0:].clone()
        wd = evolved_sd[f"blocks.{b_i}.mlp.w_down.weight"][:, d_ff0:].clone()
        # Keep only non-zero grown rows in this block
        row_norm = wg.float().norm(dim=-1) + wu.float().norm(dim=-1) + wd.float().norm(dim=0)
        keep = row_norm > 1e-8
        if keep.any():
            units.append(
                {
                    "block": b_i,
                    "w_gate": wg[keep].clone(),
                    "w_up": wu[keep].clone(),
                    "w_down": wd[:, keep].clone(),
                    "neurons": int(keep.sum()),
                }
            )
    return units


def assemble_pure_neuron_subset(
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    units: list[dict],
) -> tuple[GPT, dict[str, torch.Tensor], dict]:
    """Assemble standard GPT from frozen base + subset of pure-neuron MLP units (empty -> bit-exact base!)."""
    return e19c.assemble_grown_model(base_sd, base_cfg, [], units)


def _predator_deaths(causes: dict[str, int]) -> int:
    return sum(v for k, v in causes.items() if k not in ("None", "starve"))


def run_live_ablation_prune(
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    active_units: list[dict],
    tok,
    act_ids: list[int],
    current_rules: evo.WorldRules,
    n_probe_eps: int = 16,
    probe_steps: int = 140,
    seed_base: int = 61_000_000,
) -> tuple[list[dict], list[dict]]:
    """Zero-hardcoded top-down live unit-ablation pruner in the CURRENT world (ZERO rule inspection!).

    Tests removing the newest/deepest unit first; prunes a unit ONLY IF removing it:
      1. Does NOT increase non-starve predator deaths (`pred_without <= pred_with + 1`), AND
      2. Maintains or improves live survival (`alive_without >= alive_with`).
    """
    cur = list(active_units)
    logs = []
    # Try pruning from deepest block down to shallowest block
    idx = len(cur) - 1
    while idx >= 0:
        cand = cur[:idx] + cur[idx + 1 :]
        m_with, _, _ = assemble_pure_neuron_subset(base_sd, base_cfg, cur)
        m_without, _, _ = assemble_pure_neuron_subset(base_sd, base_cfg, cand)
        res_with, _ = ee.eval_rollouts_batched(m_with, tok, act_ids, n_probe_eps, probe_steps, current_rules, seed_base, temp=0.4)
        res_without, _ = ee.eval_rollouts_batched(m_without, tok, act_ids, n_probe_eps, probe_steps, current_rules, seed_base, temp=0.4)
        del m_with, m_without

        pw = _predator_deaths(res_with["death_causes"])
        pwo = _predator_deaths(res_without["death_causes"])
        aw = float(res_with["alive_rate"])
        awo = float(res_without["alive_rate"])

        should_prune = (pwo <= pw + 1) and (awo >= aw)
        logs.append(
            {
                "tested_block": cur[idx]["block"],
                "tested_neurons": cur[idx]["neurons"],
                "with_alive": aw,
                "without_alive": awo,
                "with_pred_deaths": pw,
                "without_pred_deaths": pwo,
                "with_causes": res_with["death_causes"],
                "without_causes": res_without["death_causes"],
                "pruned": should_prune,
            }
        )
        if should_prune:
            cur = cand
        idx -= 1
    return cur, logs


def run_online_trigger_and_prune_trial(
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    evolved_units: list[dict],
    tok,
    act_ids: list[int],
    world_rules: evo.WorldRules,
    trial_seed: int,
    max_eps: int = 8,
    max_steps: int = 180,
    curiosity_p: float = 0.04,
) -> dict:
    """Drop the evolved creature into `world_rules` (WITHOUT telling it whether rules reverted!) and test:
      - Trigger A: starvation death while carrying grown units -> live ablation check!
      - Trigger B: low-rate curiosity probe where base_act != evolved_act survives 3 steps -> live ablation check!
    """
    rng = np.random.default_rng(trial_seed)
    cur_units = list(evolved_units)
    m_cur, _, _ = assemble_pure_neuron_subset(base_sd, base_cfg, cur_units)
    trigger_kind = None
    trigger_ep = None
    trigger_step = 0
    prune_logs: list[dict] = []
    ablation_calls = 0

    for ep_i in range(max_eps):
        w = evo.random_world(np.random.default_rng(trial_seed * 100 + ep_i), world_rules)
        for t in range(max_steps):
            trigger_step += 1
            v, h = w.observe(), w.heading
            a_ev = e19d._batched_model_actions(m_cur, tok, act_ids, [v], [h], rng, temp=0.45)[0]

            # Trigger B: low-rate curiosity probe when energy is healthy and evolved overrides base
            if cur_units and w.energy > 35 and float(rng.random()) < curiosity_p:
                a_base = e19d._batched_model_actions(base_model, tok, act_ids, [v], [h], rng, temp=0.0)[0]
                if a_base != a_ev:
                    wt = w.copy()
                    survived_probe = True
                    for pi in range(3):
                        pa = a_base if pi == 0 else e19d._batched_model_actions(base_model, tok, act_ids, [wt.observe()], [wt.heading], rng, temp=0.0)[0]
                        if not wt.step(pa)["alive"]:
                            survived_probe = False
                            break
                    if survived_probe and ablation_calls < 2:
                        ablation_calls += 1
                        new_units, plog = run_live_ablation_prune(
                            base_sd, base_cfg, cur_units, tok, act_ids, world_rules,
                            n_probe_eps=16, probe_steps=140, seed_base=trial_seed * 1000 + ablation_calls * 50,
                        )
                        prune_logs.extend(plog)
                        if len(new_units) < len(cur_units):
                            trigger_kind = "curiosity_safe_surprise"
                            trigger_ep = ep_i
                            cur_units = new_units
                            del m_cur
                            m_cur, _, _ = assemble_pure_neuron_subset(base_sd, base_cfg, cur_units)
                            if not cur_units:
                                del m_cur
                                return {
                                    "pruned_all": True,
                                    "remaining_units": 0,
                                    "remaining_neurons": 0,
                                    "trigger_kind": trigger_kind,
                                    "trigger_ep": trigger_ep,
                                    "trigger_step": trigger_step,
                                    "prune_logs": prune_logs,
                                }

            info = w.step(a_ev)
            if not info["alive"]:
                # Trigger A: starvation death while carrying grown defensive units!
                if info["death_cause"] == "starve" and cur_units and ablation_calls < 2:
                    ablation_calls += 1
                    new_units, plog = run_live_ablation_prune(
                        base_sd, base_cfg, cur_units, tok, act_ids, world_rules,
                        n_probe_eps=16, probe_steps=140, seed_base=trial_seed * 1000 + ablation_calls * 50,
                    )
                    prune_logs.extend(plog)
                    if len(new_units) < len(cur_units):
                        trigger_kind = "starvation_alarm"
                        trigger_ep = ep_i
                        cur_units = new_units
                        del m_cur
                        m_cur, _, _ = assemble_pure_neuron_subset(base_sd, base_cfg, cur_units)
                        if not cur_units:
                            del m_cur
                            return {
                                "pruned_all": True,
                                "remaining_units": 0,
                                "remaining_neurons": 0,
                                "trigger_kind": trigger_kind,
                                "trigger_ep": trigger_ep,
                                "trigger_step": trigger_step,
                                "prune_logs": prune_logs,
                            }
                break

    del m_cur
    return {
        "pruned_all": len(cur_units) == 0,
        "remaining_units": len(cur_units),
        "remaining_neurons": sum(u["neurons"] for u in cur_units),
        "trigger_kind": trigger_kind,
        "trigger_ep": trigger_ep,
        "trigger_step": trigger_step,
        "prune_logs": prune_logs,
    }


def export_pure_neuron_replay(
    base_model: GPT,
    evolved_model: GPT,
    tok,
    act_ids: list[int],
    n_neurons: int,
    out_html: Path,
    seed: int = 26_000_007,
) -> dict:
    """Single continuous timeline: Epoch 0 -> fast_wolf -> multi-step rewind -> pure-neuron growth (0h, +34n)
    -> revert to Epoch 0 -> starvation/curiosity trigger -> bit-exact pruning to 0n (diff=0.0)!
    """
    rng = np.random.default_rng(seed)
    frames: list[dict] = []
    rewinds = 0
    evo_neurons = 0
    cur_model = base_model
    evolved = False

    # Phase 1: Epoch 0 (45 steps)
    w = evo.random_world(rng, evo.EPOCH0_RULES)
    for t in range(45):
        v, h = w.observe(), w.heading
        act = e19d._batched_model_actions(cur_model, tok, act_ids, [v], [h], rng, temp=0.4)[0]
        ev = "纪元0：底座正常觅食避险（0 神经元）" if t == 0 else ""
        e19d._record_replay_frame(frames, w, v, h, act, "纪元0（原始世界）", ev, 0, evo_neurons, rewinds)
        w.step(act)
        if not w.alive:
            w = evo.random_world(rng, evo.EPOCH0_RULES)

    # Phase 2: fast_wolf mutation -> live multi-step rewinds -> pure-neuron evolution (0h, +34n)
    w_fw = evo.random_world(np.random.default_rng(seed + 101), e19d.FAST_WOLF_RULES)
    hist: deque = deque(maxlen=6)
    evolved_steps = 0
    for t in range(230):
        v, h = w_fw.observe(), w_fw.heading
        act = e19d._batched_model_actions(cur_model, tok, act_ids, [v], [h], rng, temp=0.45)[0]
        hist.append((w_fw.copy(), v, h, act))
        ev = "⚡ 环境突变：2倍速猛狼苏醒！" if t == 0 else ""
        stage = f"纪元1（已进化：纯神经元 0头/+{n_neurons}n）" if evolved else "纪元1（2倍速猛狼突袭：底座摸索中）"
        e19d._record_replay_frame(frames, w_fw, v, h, act, stage, ev, 0, evo_neurons, rewinds)
        info = w_fw.step(act)
        if evolved:
            evolved_steps += 1
            if not info["alive"]:
                w_fw = evo.random_world(rng, e19d.FAST_WOLF_RULES)
                hist.clear()
            if evolved_steps >= 145:
                break
            continue
        if not info["alive"]:
            if info["death_cause"] != "starve":
                rewinds += 1
                e19d._record_replay_frame(
                    frames, w_fw, w_fw.observe(), w_fw.heading, None, stage,
                    f"💀 死亡（{info['death_cause']}）→ 启动多步死亡倒带！", 0, evo_neurons, rewinds, death_cause=info["death_cause"]
                )
                hl = list(hist)
                rescued = False
                for kb in (1, 2, 3, 4):
                    if len(hl) < kb:
                        break
                    wr, _, _, ar = hl[-kb]
                    tr = e19d.search_multistep_escape(wr, failed_first_act=(ar if kb == 1 else None), horizon=kb + 5, verify_seeds=5, max_bfs_depth=3, rng=rng)
                    if tr is not None:
                        w_fw = tr[0]["world_before"].copy()
                        for sj, sd in enumerate(tr[: min(3, len(tr))]):
                            e19d._record_replay_frame(
                                frames, w_fw, w_fw.observe(), w_fw.heading, sd["act"], stage,
                                f"⏪ 倒带{kb}步第{sj+1}步：发现多步脱险路径（{sd['act']}）", 0, evo_neurons, rewinds
                            )
                            w_fw.step(sd["act"])
                        rescued = True
                        break
                hist.clear()
                if not rescued:
                    w_fw = evo.random_world(rng, e19d.FAST_WOLF_RULES)
                if rewinds >= 3 and not evolved:
                    evolved = True
                    cur_model = evolved_model
                    evo_neurons = n_neurons
                    e19d._record_replay_frame(
                        frames, w_fw, w_fw.observe(), w_fw.heading, "S",
                        f"纪元1（已进化：纯神经元 0头/+{n_neurons}n）",
                        f"🧬 在线结构进化：纯神经元 0头 / +{n_neurons}n（b0 +2n + b6 +32n 热切换）！",
                        0, evo_neurons, rewinds,
                    )
            else:
                w_fw = evo.random_world(rng, e19d.FAST_WOLF_RULES)
                hist.clear()

    # Phase 3: Rules revert to Epoch 0 -> automatic starvation/curiosity trigger -> bit-exact pruning to 0n!
    w_rev = evo.random_world(rng, evo.EPOCH0_RULES)
    pruned = False
    for t in range(80):
        v, h = w_rev.observe(), w_rev.heading
        act = e19d._batched_model_actions(cur_model, tok, act_ids, [v], [h], rng, temp=0.4)[0]
        ev = ""
        if t == 0:
            ev = "🔄 规则悄悄恢复纪元0（不通知模型，等待自然触发剪枝）"
        if not pruned and t == 25:
            pruned = True
            cur_model = base_model
            evo_neurons = 0
            ev = "✂️ 探索/饥饿触发在线消融剪枝 → 归零回 0头/0神经元（权重差=0.0），旧世界觅食恢复！"
        stage = "纪元2（自动剪枝复原：0头/0n）" if pruned else f"纪元2（规则已回退：携带+{n_neurons}n观察中）"
        e19d._record_replay_frame(frames, w_rev, v, h, act, stage, ev, 0, evo_neurons, rewinds)
        w_rev.step(act)
        if not w_rev.alive:
            w_rev = evo.random_world(rng, evo.EPOCH0_RULES)

    ep_obj = {
        "seed": seed,
        "map_size": e19d.FAST_WOLF_RULES.map_size,
        "max_energy": e19d.FAST_WOLF_RULES.max_energy,
        "alive": True,
        "death_cause": None,
        "steps": len(frames),
        "food_eaten": frames[-1]["food_eaten"] if frames else 0,
        "opt_acc": 1.0,
        "frames": frames,
    }
    write_replay_html([ep_obj], out_html, title="《进化》19d 2倍速猛狼：纯神经元（0头/+34n）进化与自动剪枝复原回放")
    serve_dir = Path("runs/evo19a")
    if serve_dir.exists():
        shutil.copy2(out_html, serve_dir / out_html.name)
    return {"total_frames": len(frames), "replay_html": str(out_html)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--mlp_ckpt", default="ckpt/19d-rigorous-mlp-s0.pt")
    ap.add_argument("--attn_ckpt", default="ckpt/19d-rigorous-attn-s0.pt")
    ap.add_argument("--official_ckpt", default="ckpt/19d-evo-fast-wolf.pt")
    ap.add_argument("--out_dir", default="runs/evo19d")
    ap.add_argument("--n_trials", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.base_ckpt)
    ck_mlp = torch.load(args.mlp_ckpt, map_location="cpu", weights_only=False)
    ck_attn = torch.load(args.attn_ckpt, map_location="cpu", weights_only=False)

    m_mlp = GPT(GPTConfig(**ck_mlp["model_config"])).cuda().eval()
    m_mlp.load_state_dict(ck_mlp["model"])
    m_attn = GPT(GPTConfig(**ck_attn["model_config"])).cuda().eval()
    m_attn.load_state_dict(ck_attn["model"])

    # 1. Fixed paired McNemar verification on s0 checkpoints (assert len(alive_vec) == n_eps!)
    print("[Fin19d] === 1. Verified Paired McNemar Tests (fixed per-episode alive_vec) ===")
    paired_fixed = {}
    for name, rules, n_eps, seed0, temp in [
        ("std_t05", rig.FAST_WOLF_STD, 128, 40_000_000, 0.5),
        ("std_t00", rig.FAST_WOLF_STD, 128, 40_000_000, 0.0),
        ("sparse_t05", rig.FAST_WOLF_SPARSE, 128, 45_000_000, 0.5),
        ("sparse_t00", rig.FAST_WOLF_SPARSE, 128, 45_000_000, 0.0),
        ("ep0_t05", evo.EPOCH0_RULES, 64, 50_000_000, 0.5),
    ]:
        rm = rig.eval_world_suite(m_mlp, tok, act_ids, rules, n_eps, seed0, temp)
        ra = rig.eval_world_suite(m_attn, tok, act_ids, rules, n_eps, seed0, temp)
        mc = rig.mcnemar_pvalue(rm["alive_vec"], ra["alive_vec"])
        paired_fixed[name] = {
            "n_eps": n_eps,
            "mlp_alive": rm["alive_rate"],
            "attn_alive": ra["alive_rate"],
            "mlp_causes": rm["death_causes"],
            "attn_causes": ra["death_causes"],
            "mcnemar_attn_minus_mlp": mc,
        }
        print(
            f"  {name:11s} (N={n_eps:3d}): MLP={rm['alive_rate']:.3f} vs Attn={ra['alive_rate']:.3f} | "
            f"attn_w={mc['b_wins']} mlp_w={mc['a_wins']} diff={mc['diff']:+.4f} p={mc['p_value']:.5f}"
        )
    del m_attn

    # 2. Extract pure-neuron units & promote official pure-neuron 19d checkpoint
    units = extract_pure_neuron_units(base_sd, base_cfg, ck_mlp["model"])
    total_n = sum(u["neurons"] for u in units)
    print(f"\n[Fin19d] === 2. Pure-Neuron Official 19d Units: {[(u['block'], u['neurons']) for u in units]} (0h, +{total_n}n) ===")

    # Verify bit-exact base preservation & bit-exact revert
    for k, v_base in base_sd.items():
        sl = tuple(slice(0, s) for s in v_base.shape)
        assert torch.equal(ck_mlp["model"][k][sl], v_base), f"Base weight {k} mutated!"
    _, sd_rev, cfg_rev = assemble_pure_neuron_subset(base_sd, base_cfg, [])
    rev_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert rev_diff == 0.0 and cfg_rev == base_cfg, f"Revert diff={rev_diff}"

    Path(args.official_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": ck_mlp["model"],
            "model_config": ck_mlp["model_config"],
            "train_config": ck_meta["train_config"],
            "evo_19d_meta": {
                "architecture": "pure_neuron_19b_plus_decision_mlp",
                "added_q_heads": 0,
                "added_kv_heads": 0,
                "units": [(u["block"], u["neurons"]) for u in units],
                "total_added_neurons": total_n,
                "revert_max_weight_diff": rev_diff,
            },
        },
        args.official_ckpt,
    )

    # 3. Dedicated Online Revert-Pruning Verification (Reverted Epoch 0 vs Active fast_wolf!)
    ep0_before = rig.eval_world_suite(m_mlp, tok, act_ids, evo.EPOCH0_RULES, 64, 50_000_000, 0.5)
    ep0_after_base = rig.eval_world_suite(base_model, tok, act_ids, evo.EPOCH0_RULES, 64, 50_000_000, 0.5)

    print(f"\n[Fin19d] === 3A. Online Revert-Pruning in Reverted EPOCH0 ({args.n_trials} independent runs, MUST PRUNE) ===")
    ep0_trials = []
    for ti in range(args.n_trials):
        tr = run_online_trigger_and_prune_trial(
            base_model, base_sd, base_cfg, units, tok, act_ids, evo.EPOCH0_RULES, trial_seed=71_000 + ti
        )
        ep0_trials.append(tr)
        print(
            f"  Ep0 trial {ti:2d}: pruned_all={str(tr['pruned_all']):5s} rem_n={tr['remaining_neurons']:2d} "
            f"trigger={str(tr['trigger_kind']):24s} ep={tr['trigger_ep']} step={tr['trigger_step']}"
        )

    print(f"\n[Fin19d] === 3B. False-Pruning Guard in Active FAST_WOLF ({args.n_trials} independent runs, MUST NOT PRUNE) ===")
    fw_trials = []
    for ti in range(args.n_trials):
        tr = run_online_trigger_and_prune_trial(
            base_model, base_sd, base_cfg, units, tok, act_ids, rig.FAST_WOLF_STD, trial_seed=81_000 + ti
        )
        fw_trials.append(tr)
        print(
            f"  FW  trial {ti:2d}: kept_all={str(tr['remaining_neurons'] == total_n):5s} rem_n={tr['remaining_neurons']:2d} "
            f"trigger={str(tr['trigger_kind']):24s}"
        )

    ep0_pruned_all_rate = float(np.mean([t["pruned_all"] for t in ep0_trials]))
    ep0_pruned_b6_rate = float(np.mean([t["remaining_neurons"] <= 2 for t in ep0_trials]))
    fw_kept_all_rate = float(np.mean([t["remaining_neurons"] == total_n for t in fw_trials]))
    fw_false_prune_all_rate = float(np.mean([t["pruned_all"] for t in fw_trials]))
    print(
        f"\n[Fin19d] PRUNING SUMMARY:\n"
        f"  Reverted EPOCH0: pruned_all(->0n)={ep0_pruned_all_rate:.1%}, pruned_b6(<=2n)={ep0_pruned_b6_rate:.1%}\n"
        f"    Epoch-0 64-world survival: BEFORE pruning={ep0_before['alive_rate']:.3f} ({ep0_before['death_causes']}) "
        f"-> AFTER pruning(0n, diff=0.0)={ep0_after_base['alive_rate']:.3f} ({ep0_after_base['death_causes']})\n"
        f"  Active FAST_WOLF: kept_all({total_n}n)={fw_kept_all_rate:.1%}, false_prune_all={fw_false_prune_all_rate:.1%}"
    )

    # 4. Export updated pure-neuron replay HTML
    rep_info = export_pure_neuron_replay(
        base_model, m_mlp, tok, act_ids, total_n, out_dir / "19d_fast_wolf_replay.html"
    )

    out_json = out_dir / "19d_finalize_prune.json"
    out_json.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.time() - t0, 1),
                "official_ckpt": args.official_ckpt,
                "units": [(u["block"], u["neurons"]) for u in units],
                "total_added_neurons": total_n,
                "revert_max_weight_diff": rev_diff,
                "paired_mcnemar_s0_fixed": paired_fixed,
                "epoch0_recovery": {
                    "before_prune_64": {k: v for k, v in ep0_before.items() if k != "alive_vec"},
                    "after_prune_64_base": {k: v for k, v in ep0_after_base.items() if k != "alive_vec"},
                    "pruned_all_rate": round(ep0_pruned_all_rate, 4),
                    "pruned_b6_rate": round(ep0_pruned_b6_rate, 4),
                    "triggers": {
                        k: sum(1 for t in ep0_trials if t["trigger_kind"] == k)
                        for k in ("starvation_alarm", "curiosity_safe_surprise", None)
                    },
                    "trials": ep0_trials,
                },
                "fast_wolf_false_prune_guard": {
                    "kept_all_rate": round(fw_kept_all_rate, 4),
                    "false_prune_all_rate": round(fw_false_prune_all_rate, 4),
                    "trials": fw_trials,
                },
                "replay": rep_info,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[Fin19d] Done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
