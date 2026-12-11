"""Stage 22 Pilot (v3): Stable Pure Reward/Pain-Modulated Plasticity (ZERO Time-Machine / ZERO BFS).

Head-to-head test against Stage 21 Rewind Teacher across ecological niches (`toxic_mushroom`, `diet_flip`, ...):
  - ZERO world copying, ZERO BFS, ZERO 5-seed lookahead, ZERO rewind labels, ZERO heading augmentation,
    ZERO symbol literals, ZERO task `if`s.
  - Identical frozen base (`ckpt/19a-evo-v3-bidir-500k-replay.pt`) & identical grown units
    (`0h, +16n @ b0 + 16n @ b6`, strictly frozen base verified by `assert torch.equal`).
  - v3 stability fixes over v2 (`82.8%` peak @ ep=273 -> drift @ ep=1560):
      1. Visible-horizon credit assignment (`gamma = 0.70`, pain `G <= -1.5`, pleasure `G >= +0.34`):
         blames ONLY the 1..4 steps inside the 9x9 field of view, eliminating off-screen noise.
      2. Biological physiology separation: external trauma (`death_cause != 'starve'`) -> `-5.0` pain;
         internal energy depletion (`starve`) -> `0.0` (does NOT falsely mark empty floor as toxic;
         hunger instead drives exploration via higher sampling temperature `T = 0.75 + 0.65 * hunger`).
      3. Cosine LR schedule (`2.5e-3 -> 2e-4`), `updates_per_iter = 24`, and strict validation-world
         selection (`val48`, `seed=36_000_000`, NEVER selecting on `test64`!).

Usage:
    .venv/bin/python scripts/evo_22_rl_pilot.py --niches toxic_mushroom,diet_flip --out_dir runs/evo22_rl_v3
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


@torch.no_grad()
def collect_rl_rollouts(
    model: GPT,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    n_episodes: int = 39,
    max_steps: int = 160,
    gamma: float = 0.70,
    base_temp: float = 0.75,
    hunger_temp_boost: float = 0.65,
    seed_start: int = 51_000_000,
) -> tuple[dict, dict]:
    """Run pure online rollouts (ZERO world copying, ZERO lookahead, ZERO BFS)."""
    model.eval()
    act_t = torch.tensor(act_ids, device="cuda")
    rng = np.random.default_rng(seed_start)
    worlds = [evo.random_world(np.random.default_rng(seed_start + i), rules) for i in range(n_episodes)]
    ep_trajs: list[list[tuple]] = [[] for _ in range(n_episodes)]
    alive_idx = list(range(n_episodes))

    for _t in range(max_steps):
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
            p = probs[bi]
            p = p / p.sum()
            a_i = int(rng.choice(len(evo.ACTIONS), p=p))
            act = evo.ACTIONS[a_i]
            info = worlds[wi].step(act)
            if not info["alive"]:
                # External trauma -> acute pain (-5.0); internal starvation -> 0.0 (don't mark empty floor toxic!)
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
        "mean_return": round(float(np.mean(rets)), 3) if rets else 0.0,
        "causes": causes,
    }
    return batch, stats


@torch.no_grad()
def probe_empty_cruising(model: GPT, tok, act_ids: list[int]) -> float:
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}
    g_empty = np.full((9, 9), evo.EMPTY, dtype="<U1")
    probs = eg.predict_probs(model, tok, act_ids, [g_empty] * 4, list(evo.HEADINGS), batch_size=4)
    return round(float(np.mean([probs[i, act_to_i[h]] for i, h in enumerate(evo.HEADINGS)])), 4)


def run_rl_pilot(
    niche_name: str,
    rules: evo.WorldRules,
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    ck_meta: dict,
    tok,
    act_ids: list[int],
    txt_ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
    txt_kl: torch.Tensor,
    out_dir: Path,
    total_episodes: int = 1560,
    eps_per_iter: int = 39,
    n_ff_b0: int = 16,
    n_ff_b6: int = 16,
    lr: float = 2.5e-3,
    updates_per_iter: int = 24,
    minibatch_size: int = 64,
    beta_kl: float = 0.08,
    w_txt: float = 3.0,
    gamma: float = 0.70,
    seed: int = 0,
) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    T_txt = txt_ref[0][0].size(1)
    n_txt = len(txt_ref[0][0])
    d_m = base_cfg["d_model"]
    d_ff0 = base_cfg["d_ff"]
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
    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, [], mlp_units)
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
    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        ref = mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()
        base_copies.append((mod.weight, axis, start, ref))

    n_iters = total_episodes // eps_per_iter
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters * updates_per_iter, eta_min=2e-4)
    act_t = torch.tensor(act_ids, device="cuda")
    rng = np.random.default_rng(seed + 100)

    pain_buf: deque = deque(maxlen=2500)
    pleasure_buf: deque = deque(maxlen=2500)
    neutral_buf: deque = deque(maxlen=2500)

    base_eval = rig.eval_world_suite(base_model, tok, act_ids, rules, 64, 42_000_000, 0.5)
    base_eval.pop("alive_vec", None)
    print(
        f"\n[Stage22-RLv3 {niche_name}] ep=0 (Base) | test64: alive={base_eval['alive_rate']:.3f} "
        f"food={base_eval['avg_food']:.1f} causes={base_eval['death_causes']}"
    )

    eval_milestones = {156, 273, 390, 780, 1170, 1560}
    eval_logs = [{"episodes": 0, "test64": base_eval, "empty_cruise": 1.0, "quick_text_kl_1024": 0.0}]
    iter_logs = []
    ep_seen = 0
    best_390_sd = None
    best_val = (-1.0, 0, None)  # (val_score, ep, sd) strictly on val48, NEVER test64!

    for it in range(1, n_iters + 1):
        batch, stats = collect_rl_rollouts(
            m, tok, act_ids, rules,
            n_episodes=eps_per_iter, max_steps=160, gamma=gamma,
            seed_start=51_000_000 + it * 1000,
        )
        ep_seen += eps_per_iter

        x_all = batch["x"]
        act_all = batch["act"]
        ret_all = batch["ret"]

        # Trust-region KL reference = current policy `m` (`pi_old`, biological parent heredity) — NOT dead Gen-0 base!
        # Prevents `neutral_buf` from dragging a newly-adapted creature back into fatal Gen-0 habits (e.g. diet_flip `*`).
        m.eval()
        base_lp_chunks = []
        with torch.no_grad():
            for k in range(0, len(x_all), 256):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo_b = e21._forward_action_logits(m, x_all[k : k + 256].cuda(), act_t)
                base_lp_chunks.append(F.log_softmax(lo_b, dim=-1).cpu())
        base_lp_all = torch.cat(base_lp_chunks, dim=0)

        # Visible-horizon biological filing: pain <= -1.5 (1..4 steps before trauma), pleasure >= +0.34 (1..4 steps before meal)
        for i in range(len(x_all)):
            gv = float(ret_all[i])
            item = (x_all[i], int(act_all[i]), gv, base_lp_all[i])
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
            blp = torch.stack([buf_list[i][3] for i in idx], dim=0).cuda()
            return xb, ab, gb, blp

        m.train()
        kl_vals = []
        for _u in range(updates_per_iter):
            opt.zero_grad()
            loss = torch.tensor(0.0, device="cuda")

            # 1. Pain channel (visible 1..4 steps before trauma): exact log-space `-log(1 - pi(a))`
            #    = `logsumexp(lo) - logsumexp(lo_{!=a})`, zero underflow even when `1 - p_base < 1e-6`!
            pb = _sample_buf(pain_list, minibatch_size)
            if pb is not None:
                xb, ab, gb, _ = pb
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = e21._forward_action_logits(m, xb, act_t)
                lse_all = torch.logsumexp(lo, dim=-1)
                mask_a = F.one_hot(ab, num_classes=lo.size(-1)).bool()
                lse_other = torch.logsumexp(lo.masked_fill(mask_a, -1e4), dim=-1)
                neg_log_1mp = (lse_all - lse_other).clamp(min=0.0)
                w_pain = (-gb).clamp(max=5.0) / 5.0
                loss_pain = (w_pain * neg_log_1mp).mean()
                loss = loss + loss_pain
                kl_vals.append(float(neg_log_1mp.mean().detach()))

            # 2. Pleasure channel (visible 1..4 steps before eating): LTP `log pi(a)`
            plb = _sample_buf(pleas_list, minibatch_size // 2)
            if plb is not None:
                xb, ab, gb, blp = plb
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = e21._forward_action_logits(m, xb, act_t)
                logp = F.log_softmax(lo, dim=-1)
                p = logp.exp()
                log_pa = logp[torch.arange(len(ab), device="cuda"), ab]
                w_pl = gb.clamp(max=2.0) / 2.0
                loss_pl = -(w_pl * log_pa).mean()
                kl_pl = (p * (logp - blp)).sum(dim=-1).mean()
                loss = loss + 0.8 * loss_pl + (0.25 * beta_kl) * kl_pl

            # 3. Neutral homeostasis channel: reverse-KL tether preserves base cruising
            nb = _sample_buf(neut_list, minibatch_size // 2)
            if nb is not None:
                xb, _, _, blp = nb
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = e21._forward_action_logits(m, xb, act_t)
                logp = F.log_softmax(lo, dim=-1)
                p = logp.exp()
                kl_n = (p * (logp - blp)).sum(dim=-1).mean()
                loss = loss + (3.0 * beta_kl) * kl_n

            # 4. Direct T=1024 English residual silence at b0 & b6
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

        iter_logs.append(
            {
                "iter": it,
                "episodes": ep_seen,
                "pop_alive": stats["pop_alive"],
                "pop_food": stats["pop_food"],
                "buf_sizes": {"pain": len(pain_buf), "pleasure": len(pleasure_buf), "neutral": len(neutral_buf)},
            }
        )

        # Validation checkpoint every 5 iters (strictly val48, NEVER test64!)
        if it % 5 == 0 or it == n_iters:
            m.eval()
            val_ev = rig.eval_world_suite(m, tok, act_ids, rules, 48, 36_000_000, 0.5)
            v_score = round(val_ev["alive_rate"] + 0.01 * val_ev["avg_food"], 6)
            if v_score >= best_val[0]:
                best_val = (
                    v_score,
                    ep_seen,
                    {k: v.detach().cpu().to(base_sd[k].dtype).clone() for k, v in m.state_dict().items()},
                )

        hit_ms = [ms for ms in sorted(eval_milestones) if ep_seen - eps_per_iter < ms <= ep_seen]
        if hit_ms or it == n_iters:
            m.eval()
            ev = rig.eval_world_suite(m, tok, act_ids, rules, 64, 42_000_000, 0.5)
            ev.pop("alive_vec", None)
            cr = probe_empty_cruising(m, tok, act_ids)
            tkl = round(s2b.quick_text_kl(base_model, m, txt_kl), 6)
            print(
                f"[Stage22-RLv3 {niche_name}] ep={ep_seen:4d} (it {it:2d}) | pop={stats['pop_alive']:.3f} "
                f"buf(P={len(pain_buf)},F={len(pleasure_buf)},N={len(neutral_buf)}) | "
                f"test64: alive={ev['alive_rate']:.3f} food={ev['avg_food']:.1f} causes={ev['death_causes']} | "
                f"cruise={cr:.3f} tkl={tkl:.5f} ({time.time()-t0:.0f}s)"
            )
            eval_logs.append(
                {
                    "episodes": ep_seen,
                    "test64": ev,
                    "empty_cruise": cr,
                    "quick_text_kl_1024": tkl,
                }
            )
            if ep_seen == 390:
                best_390_sd = {k: v.detach().cpu().to(base_sd[k].dtype).clone() for k, v in m.state_dict().items()}

    # Evaluate validation-selected best checkpoint on held-out test64 & Epoch-0!
    m_best = GPT(GPTConfig(**cfg_g)).cuda().eval()
    m_best.load_state_dict(best_val[2])
    for k, v_base in base_sd.items():
        sl = tuple(slice(0, s) for s in v_base.shape)
        assert torch.equal(best_val[2][k][sl], v_base), f"Base weight {k} mutated!"

    best_test = rig.eval_world_suite(m_best, tok, act_ids, rules, 64, 42_000_000, 0.5)
    best_test.pop("alive_vec", None)
    best_cr = probe_empty_cruising(m_best, tok, act_ids)
    ep0_ev = rig.eval_world_suite(m_best, tok, act_ids, evo.EPOCH0_RULES, 64, 42_000_000, 0.5)
    ep0_ev.pop("alive_vec", None)
    print(
        f"[Stage22-RLv3 {niche_name}] VAL-SELECTED (ep={best_val[1]}) | test64: alive={best_test['alive_rate']:.3f} "
        f"food={best_test['avg_food']:.1f} causes={best_test['death_causes']} | cruise={best_cr:.3f} | "
        f"ep0_before_prune={ep0_ev['alive_rate']:.3f}"
    )

    if best_390_sd is not None:
        torch.save(
            {"model": best_390_sd, "model_config": cfg_g, "train_config": ck_meta["train_config"]},
            out_dir / f"rl-{niche_name}-ep390.pt",
        )
    torch.save(
        {"model": best_val[2], "model_config": cfg_g, "train_config": ck_meta["train_config"]},
        out_dir / f"rl-{niche_name}-best.pt",
    )
    del m, m_best

    rep = {
        "niche": niche_name,
        "elapsed_s": round(time.time() - t0, 1),
        "val_selected_ep": best_val[1],
        "val_selected_test64": best_test,
        "val_selected_cruise": best_cr,
        "val_selected_epoch0": ep0_ev,
        "eval_curve": eval_logs,
        "iter_logs": iter_logs,
    }
    (out_dir / f"rl_pilot_{niche_name}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niches", default="toxic_mushroom,diet_flip")
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo22_rl_v3")
    ap.add_argument("--total_episodes", type=int, default=1560)
    ap.add_argument("--eps_per_iter", type=int, default=39)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--beta_kl", type=float, default=0.08)
    ap.add_argument("--gamma", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()
    txt_ref = e21._precompute_txt_block_ref(base_model, txt_pool, blocks=(0, 6))

    all_rep = {}
    for idx, niche in enumerate([n.strip() for n in args.niches.split(",") if n.strip()]):
        all_rep[niche] = run_rl_pilot(
            niche_name=niche,
            rules=e21.BLIND_NICHES[niche],
            base_model=base_model,
            base_sd=base_sd,
            base_cfg=base_cfg,
            ck_meta=ck_meta,
            tok=tok,
            act_ids=act_ids,
            txt_ref=txt_ref,
            txt_kl=txt_kl,
            out_dir=out_dir,
            total_episodes=args.total_episodes,
            eps_per_iter=args.eps_per_iter,
            lr=args.lr,
            beta_kl=args.beta_kl,
            gamma=args.gamma,
            seed=args.seed + idx * 17,
        )
    (out_dir / "summary.json").write_text(json.dumps(all_rep, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
