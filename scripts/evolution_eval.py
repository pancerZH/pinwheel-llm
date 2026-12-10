"""Evaluate an 《进化》 (Evolution) Epoch-0 paramecium checkpoint (stage 19a).

Reports:
  1. One-step accuracy on held-out 9x9 views (seeds 20_000_000..): format_ok, opt_acc (hits Teacher's
     4-way symmetric optimal set), safe_acc, and breakdown by subset (rollout/chase/forage/fog-*).
  2. Multi-step sandbox rollouts (seeds 21_000_000..): daylight (40 eps), dusk fog r=3.2 (20 eps),
     dark fog r=2.3 (20 eps), each paired against the Epoch-0 Teacher baseline on identical seeds.
     Also exports a self-contained single-file HTML Canvas replay viewer!
  3. Unsupervised 4-neighbor bus probe (--probe_bus): extracts u_d from log P(d) on the 4 adjacent
     cell tokens (U/D/L/R) across all blocks, measures pairwise cosine similarity (4-way bus sharing),
     Fisher separation per block, and causal ablation (-c * u_shared at the best bus block).

Usage:
    .venv/bin/python scripts/evolution_eval.py ckpt/19a-evo-bidir-500k-replay.pt \
        --out runs/evo19a/19a-evo-bidir-500k-replay.json \
        --replay runs/evo19a/19a-evo-bidir-500k-replay.html --probe_bus
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids_batch, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evolution_replay import write_replay_html  # noqa: E402

EVAL_SEED_START = 20_000_000
ROLLOUT_SEED_START = 21_000_000

# Prompt layout verified by test_evolution.py:
# <|bos|><|user|>World\n  -> 5 tokens, then 9 rows of (9 cells + \n), stride 10
GRID_START = 5
GRID_STRIDE = 10
NEIGHBOR_POS = {
    "U": GRID_START + 3 * GRID_STRIDE + 4,  # 39
    "D": GRID_START + 5 * GRID_STRIDE + 4,  # 59
    "L": GRID_START + 4 * GRID_STRIDE + 3,  # 48
    "R": GRID_START + 4 * GRID_STRIDE + 5,  # 50
    "S": GRID_START + 4 * GRID_STRIDE + 4,  # 49
}


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    act_tok_ids = [answer_ids_batch(tok, [a])[0][0] for a in evo.ACTIONS]
    return model, tok, act_tok_ids


@torch.no_grad()
def predict_actions_batch(
    model,
    tok,
    act_tok_ids: list[int],
    views: list[np.ndarray],
    headings: list[str],
    batch_size: int = 256,
    temp: float = 0.0,
    rng: np.random.Generator | None = None,
):
    """Return (actions, format_ok, action_logprobs [N, 5]) from a single forward pass per batch."""
    prompts = prompt_ids_batch(
        tok, [(evo.prompt_context(v), evo.prompt_question(h)) for v, h in zip(views, headings)]
    )
    act_t = torch.tensor(act_tok_ids, device="cuda")
    actions: list[str] = []
    fmt_ok: list[bool] = []
    logps_all = []
    for k in range(0, len(prompts), batch_size):
        x = torch.tensor(prompts[k : k + batch_size], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, last=True)[:, 0, :].float()  # (B, V)
        top_ids = logits.argmax(-1)
        logp_full = F.log_softmax(logits, dim=-1)
        act_lp = logp_full[:, act_t]  # (B, 5)
        in_set = torch.isin(top_ids, act_t).cpu().tolist()
        if temp > 0.0:
            probs = F.softmax(logits[:, act_t] / temp, dim=-1).cpu().numpy()
            assert rng is not None
            chosen = [int(rng.choice(len(evo.ACTIONS), p=p)) for p in probs]
        else:
            chosen = act_lp.argmax(-1).cpu().tolist()
        for idx, ok in zip(chosen, in_set):
            actions.append(evo.ACTIONS[idx])
            fmt_ok.append(bool(ok))
        logps_all.append(act_lp.cpu().numpy())
    return actions, fmt_ok, np.concatenate(logps_all, axis=0)


def eval_one_step(model, tok, act_tok_ids: list[int], n: int = 5000) -> dict:
    items = [evo.sample_example(np.random.default_rng(EVAL_SEED_START + i)) for i in range(n)]
    views = [v for _, v, _, _, _ in items]
    headings = [h for _, _, h, _, _ in items]
    preds, fmt_ok, _ = predict_actions_batch(model, tok, act_tok_ids, views, headings)

    sub_tot = Counter()
    sub_opt = Counter()
    sub_safe = Counter()
    tot_fmt = tot_opt = tot_safe = 0
    for (sub, view, _h, _, opts), pred, ok in zip(items, preds, fmt_ok):
        st = evo.classify_actions(view)
        is_opt = ok and (pred in opts)
        is_safe = ok and (st[pred] == "safe")
        tot_fmt += int(ok)
        tot_opt += int(is_opt)
        tot_safe += int(is_safe)
        sub_tot[sub] += 1
        sub_opt[sub] += int(is_opt)
        sub_safe[sub] += int(is_safe)

    by_sub = {
        s: {
            "n": sub_tot[s],
            "opt_acc": round(sub_opt[s] / sub_tot[s], 4),
            "safe_acc": round(sub_safe[s] / sub_tot[s], 4),
        }
        for s in sorted(sub_tot)
    }
    return {
        "n": n,
        "format_ok": round(tot_fmt / n, 4),
        "opt_acc": round(tot_opt / n, 4),
        "safe_acc": round(tot_safe / n, 4),
        "by_subset": by_sub,
    }


def eval_rollouts_batched(
    model,
    tok,
    act_tok_ids: list[int],
    n_episodes: int,
    max_steps: int,
    rules: evo.WorldRules,
    seed_start: int,
    record_first: int = 0,
    label: str = "Model",
    temp: float = 0.5,
    include_per_ep: bool = False,
) -> tuple[dict, list[dict]]:
    """Run n_episodes sandbox worlds in parallel using batched GPU forward passes."""
    worlds = [evo.random_world(np.random.default_rng(seed_start + i), rules) for i in range(n_episodes)]
    sample_rng = np.random.default_rng(seed_start + 77777)
    bumps = [0] * n_episodes
    opt_hits = [0] * n_episodes
    safe_hits = [0] * n_episodes
    decisions = [0] * n_episodes
    frames_rec: list[list[dict]] = [[] for _ in range(record_first)]

    for t in range(max_steps):
        active_idx = [i for i, w in enumerate(worlds) if w.alive]
        if not active_idx:
            break
        views = [worlds[i].observe() for i in active_idx]
        headings = [worlds[i].heading for i in active_idx]
        acts, fmt_ok, _ = predict_actions_batch(
            model, tok, act_tok_ids, views, headings, batch_size=256, temp=temp, rng=sample_rng
        )
        for i, view, heading, act, ok in zip(active_idx, views, headings, acts, fmt_ok):
            w = worlds[i]
            chosen = act if ok else "S"
            opts = evo.paramecium_optimal_actions(view, heading)
            st = evo.classify_actions(view)
            decisions[i] += 1
            if chosen in opts:
                opt_hits[i] += 1
            if st[chosen] == "safe":
                safe_hits[i] += 1
            if i < record_first:
                frames_rec[i].append(
                    {
                        "t": t,
                        "full": w.render_full(),
                        "view": ["".join(r) for r in view],
                        "self_pos": [w.self_pos[0], w.self_pos[1]],
                        "heading": heading,
                        "energy": w.energy,
                        "food_eaten": w.food_eaten,
                        "action": chosen,
                        "optimal": opts,
                    }
                )
            info = w.step(chosen)
            if info["bumped"]:
                bumps[i] += 1
            if not w.alive and i < record_first:
                frames_rec[i].append(
                    {
                        "t": t + 1,
                        "full": w.render_full(),
                        "view": ["".join(r) for r in w.observe()],
                        "self_pos": [w.self_pos[0], w.self_pos[1]],
                        "heading": w.heading,
                        "energy": w.energy,
                        "food_eaten": w.food_eaten,
                        "action": None,
                        "optimal": [],
                        "death_cause": w.death_cause,
                    }
                )

    causes = Counter(w.death_cause for w in worlds)
    summary = {
        "n": n_episodes,
        "max_steps": max_steps,
        "fog_radius": rules.fog_radius,
        "alive_rate": round(sum(w.alive for w in worlds) / n_episodes, 4),
        "avg_steps": round(float(np.mean([w.step_count for w in worlds])), 2),
        "avg_food": round(float(np.mean([w.food_eaten for w in worlds])), 2),
        "avg_bumps": round(float(np.mean(bumps)), 2),
        "opt_acc": round(sum(opt_hits) / max(1, sum(decisions)), 4),
        "safe_acc": round(sum(safe_hits) / max(1, sum(decisions)), 4),
        "death_causes": {str(k): int(v) for k, v in causes.items()},
    }
    if include_per_ep:
        summary["per_ep_alive"] = [int(w.alive) for w in worlds]
        summary["per_ep_cause"] = [w.death_cause for w in worlds]

    recorded: list[dict] = []
    for i in range(record_first):
        w = worlds[i]
        recorded.append(
            {
                "label": label,
                "seed": seed_start + i,
                "steps": w.step_count,
                "alive": w.alive,
                "death_cause": w.death_cause,
                "food_eaten": w.food_eaten,
                "bumps": bumps[i],
                "opt_acc": opt_hits[i] / max(1, decisions[i]),
                "safe_acc": safe_hits[i] / max(1, decisions[i]),
                "fog_radius": rules.fog_radius,
                "map_size": rules.map_size,
                "max_energy": rules.max_energy,
                "frames": frames_rec[i],
            }
        )
    return summary, recorded


def eval_teacher_rollouts(n_episodes: int, max_steps: int, rules: evo.WorldRules, seed_start: int) -> dict:
    rng_p = np.random.default_rng(seed_start + 99999)
    res = [
        evo.run_episode(
            lambda v, h: evo.paramecium_teacher(v, rng_p, h), seed=seed_start + i, max_steps=max_steps, rules=rules
        )
        for i in range(n_episodes)
    ]
    causes = Counter(r["death_cause"] for r in res)
    return {
        "n": n_episodes,
        "max_steps": max_steps,
        "fog_radius": rules.fog_radius,
        "alive_rate": round(sum(r["alive"] for r in res) / n_episodes, 4),
        "avg_steps": round(float(np.mean([r["steps"] for r in res])), 2),
        "avg_food": round(float(np.mean([r["food_eaten"] for r in res])), 2),
        "avg_bumps": round(float(np.mean([r["bumps"] for r in res])), 2),
        "death_causes": {str(k): int(v) for k, v in causes.items()},
    }


def _kmeans_1d_two(vals: np.ndarray, iters: int = 20) -> tuple[np.ndarray, float]:
    """1-D two-means split (same unsupervised principle as 18d discover_base_bus)."""
    c0, c1 = float(np.percentile(vals, 15)), float(np.percentile(vals, 85))
    for _ in range(iters):
        hi = vals >= 0.5 * (c0 + c1)
        if hi.all() or (~hi).all():
            break
        c0 = float(vals[~hi].mean())
        c1 = float(vals[hi].mean())
    hi = vals >= 0.5 * (c0 + c1)
    # Fisher separation ratio
    v0 = float(vals[~hi].var()) if (~hi).any() else 1e-9
    v1 = float(vals[hi].var()) if hi.any() else 1e-9
    fisher = ((c1 - c0) ** 2) / (v0 + v1 + 1e-9)
    return hi, fisher


@torch.no_grad()
def probe_neighbor_bus(model, tok, act_tok_ids: list[int], n_samples: int = 800) -> dict:
    """Unsupervised 4-neighbor bus discovery + 4-way sharing & causal ablation check (for stage 19b prep)."""
    items = [evo.sample_example(np.random.default_rng(EVAL_SEED_START + 500_000 + i)) for i in range(n_samples)]
    prompts = prompt_ids_batch(tok, [(evo.prompt_context(v), evo.prompt_question(h)) for _, v, h, _, _ in items])
    n_blocks = len(model.blocks)
    dirs4 = ("U", "D", "L", "R")
    pos4 = [NEIGHBOR_POS[d] for d in dirs4]
    act_t = torch.tensor(act_tok_ids[:4], device="cuda")

    # Collect block-input activations at the 4 neighbor positions and model's own log P(U/D/L/R)
    acts_by_block: list[list[np.ndarray]] = [[] for _ in range(n_blocks)]
    logp_list = []

    def make_hook(b_idx: int):
        def hook(_mod, inp):
            x = inp[0]  # (B, T, D)
            acts_by_block[b_idx].append(x[:, pos4, :].float().cpu().numpy())

        return hook

    hooks = [model.blocks[b].register_forward_pre_hook(make_hook(b)) for b in range(n_blocks)]
    try:
        for k in range(0, len(prompts), 128):
            x = torch.tensor(prompts[k : k + 128], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, last=True)[:, 0, :].float()
            lp = F.log_softmax(logits, dim=-1)[:, act_t].cpu().numpy()  # (B, 4)
            logp_list.append(lp)
    finally:
        for h in hooks:
            h.remove()

    logp = np.concatenate(logp_list, axis=0)  # (N, 4)
    # Unsupervised high/low mask purely from log P(dir)
    hi_flat, _ = _kmeans_1d_two(logp.reshape(-1))
    hi_mask = hi_flat.reshape(n_samples, 4)

    block_reports = []
    best_b, best_fisher, best_u_shared = 0, -1.0, None
    for b in range(n_blocks):
        H = np.concatenate(acts_by_block[b], axis=0)  # (N, 4, D)
        # Per-direction mean difference u_d
        u_dirs = []
        for di in range(4):
            m = hi_mask[:, di]
            if m.any() and (~m).any():
                u = H[m, di].mean(0) - H[~m, di].mean(0)
                u = u / (np.linalg.norm(u) + 1e-9)
            else:
                u = np.zeros(H.shape[-1], dtype=np.float32)
            u_dirs.append(u)
        # Pairwise cosine across the 4 directions
        cos_pairs = [
            float(np.dot(u_dirs[i], u_dirs[j])) for i in range(4) for j in range(i + 1, 4)
        ]
        # Shared direction across all 4 neighbor tokens
        H_flat = H.reshape(-1, H.shape[-1])
        u_sh = H_flat[hi_flat].mean(0) - H_flat[~hi_flat].mean(0)
        u_norm = float(np.linalg.norm(u_sh))
        u_sh_unit = u_sh / (u_norm + 1e-9)
        proj = H_flat @ u_sh_unit
        _, fisher = _kmeans_1d_two(proj)
        # Also evaluate Fisher separation against hi_flat directly
        p_hi, p_lo = proj[hi_flat], proj[~hi_flat]
        fisher_sup = float(((p_hi.mean() - p_lo.mean()) ** 2) / (p_hi.var() + p_lo.var() + 1e-9))
        block_reports.append(
            {
                "block": b,
                "dir_cos_mean": round(float(np.mean(cos_pairs)), 4),
                "dir_cos_min": round(float(np.min(cos_pairs)), 4),
                "fisher_1d": round(float(fisher), 4),
                "fisher_vs_logp": round(fisher_sup, 4),
                "u_raw_norm": round(u_norm, 4),
            }
        )
        if fisher_sup > best_fisher:
            best_fisher = fisher_sup
            best_b = b
            best_u_shared = u_sh  # raw diff vector (unit scale c=1 means moving from hi mean to lo mean)

    # Causal intervention test at best_b: subtract c * u_shared on the chosen top direction's neighbor token only
    causal = {}
    assert best_u_shared is not None
    u_vec = torch.tensor(best_u_shared, dtype=torch.float32, device="cuda")
    test_n = 256
    test_x = torch.tensor(prompts[:test_n], dtype=torch.long, device="cuda")
    base_top = logp[:test_n].argmax(axis=1)  # (test_n,)
    target_pos = torch.tensor([pos4[d] for d in base_top], dtype=torch.long, device="cuda")
    rows_idx = torch.arange(test_n, device="cuda")

    for c_scale in (0.5, 1.0, 2.0, 3.0):
        def ablate_hook(_mod, inp):
            x = inp[0].clone()
            x[rows_idx, target_pos, :] = x[rows_idx, target_pos, :] - (c_scale * u_vec).to(x.dtype)
            return (x,) + inp[1:]

        h = model.blocks[best_b].register_forward_pre_hook(ablate_hook)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_ab = model(test_x, last=True)[:, 0, :].float()
            lp_ab = F.log_softmax(logits_ab, dim=-1)[:, act_t].cpu().numpy()
        finally:
            h.remove()
        new_top = lp_ab.argmax(axis=1)
        flipped = float((new_top != base_top).mean())
        # Mean delta on target dir vs other 3 dirs
        d_target = float(np.mean([lp_ab[i, base_top[i]] - logp[i, base_top[i]] for i in range(test_n)]))
        d_other = float(
            np.mean([lp_ab[i, d] - logp[i, d] for i in range(test_n) for d in range(4) if d != base_top[i]])
        )
        causal[f"c={c_scale}"] = {
            "flip_top_rate": round(flipped, 4),
            "delta_logp_target": round(d_target, 3),
            "delta_logp_other": round(d_other, 3),
        }

    return {
        "n_samples": n_samples,
        "best_bus_block": best_b,
        "best_fisher_vs_logp": round(best_fisher, 4),
        "blocks": block_reports,
        "causal_ablation_at_best_block": causal,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--n", type=int, default=5000, help="Held-out one-step views")
    p.add_argument("--rollouts", type=int, default=40, help="Daylight rollout episodes")
    p.add_argument("--fog_rollouts", type=int, default=20, help="Rollout episodes per fog preset")
    p.add_argument("--steps", type=int, default=200, help="Max steps per rollout episode")
    p.add_argument("--temp", type=float, default=0.5, help="Sampling temperature for multi-step rollouts (0=greedy)")
    p.add_argument("--out", type=Path, help="Write JSON report")
    p.add_argument("--replay", type=Path, help="Write self-contained HTML replay viewer")
    p.add_argument("--probe_bus", action="store_true", help="Run unsupervised 4-neighbor bus probe")
    a = p.parse_args()

    model, tok, act_tok_ids = load_model(a.ckpt, "cuda")
    one = eval_one_step(model, tok, act_tok_ids, n=a.n)
    print(f"One-step ({a.n}): fmt={one['format_ok']:.4f}  opt_acc={one['opt_acc']:.4f}  safe_acc={one['safe_acc']:.4f}")
    for sub, st in one["by_subset"].items():
        print(f"  {sub:12s}: n={st['n']:4d}  opt={st['opt_acc']:.4f}  safe={st['safe_acc']:.4f}")

    rollout_rep = {}
    recorded_eps: list[dict] = []
    modes = [
        ("daylight", evo.EPOCH0_RULES, a.rollouts, ROLLOUT_SEED_START, 4),
        ("fog_3.2", replace(evo.EPOCH0_RULES, fog_radius=3.2), a.fog_rollouts, ROLLOUT_SEED_START + 1000, 1),
        ("fog_2.3", replace(evo.EPOCH0_RULES, fog_radius=2.3), a.fog_rollouts, ROLLOUT_SEED_START + 2000, 1),
    ]
    for name, rules, n_ep, s0, rec_k in modes:
        m_sum, rec = eval_rollouts_batched(
            model,
            tok,
            act_tok_ids,
            n_ep,
            a.steps,
            rules,
            s0,
            record_first=rec_k if a.replay else 0,
            label=f"{Path(a.ckpt).stem} (T={a.temp})",
            temp=a.temp,
        )
        t_sum = eval_teacher_rollouts(n_ep, a.steps, rules, s0)
        rollout_rep[name] = {"model": m_sum, "teacher": t_sum}
        recorded_eps.extend(rec)
        print(
            f"Rollout [{name:8s}]: "
            f"Model alive={m_sum['alive_rate']:.2f} steps={m_sum['avg_steps']:5.1f} food={m_sum['avg_food']:4.1f} opt={m_sum['opt_acc']:.3f} safe={m_sum['safe_acc']:.3f} {m_sum['death_causes']} | "
            f"Teacher alive={t_sum['alive_rate']:.2f} steps={t_sum['avg_steps']:5.1f} food={t_sum['avg_food']:4.1f}"
        )

    bus_rep = None
    if a.probe_bus:
        bus_rep = probe_neighbor_bus(model, tok, act_tok_ids)
        print(f"Bus probe: best_block=b{bus_rep['best_bus_block']} (fisher={bus_rep['best_fisher_vs_logp']:.3f})")
        for br in bus_rep["blocks"]:
            print(
                f"  b{br['block']}: dir_cos={br['dir_cos_mean']:.3f} (min {br['dir_cos_min']:.3f})  "
                f"fisher_vs_logp={br['fisher_vs_logp']:.3f}  |u|={br['u_raw_norm']:.2f}"
            )
        print("  causal ablation:", bus_rep["causal_ablation_at_best_block"])

    report = {"ckpt": a.ckpt, "one_step": one, "rollouts": rollout_rep, "bus_probe": bus_rep}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote report to {a.out}")
    if a.replay and recorded_eps:
        subtitle = (
            f"{Path(a.ckpt).stem} · one-step opt={one['opt_acc']:.3f}, safe={one['safe_acc']:.3f} · "
            f"daylight alive={rollout_rep['daylight']['model']['alive_rate']:.2f}, "
            f"avg_food={rollout_rep['daylight']['model']['avg_food']:.1f}"
        )
        write_replay_html(recorded_eps, a.replay, title=f"《进化》19a 初代草履虫底座回放 ({Path(a.ckpt).stem})", subtitle=subtitle)
        print(f"wrote HTML replay to {a.replay}")


if __name__ == "__main__":
    main()
