"""Stage 19d Fair Control: `19b (b0 +2n) + Decision-MLP (0 heads)` vs `19b + Decision-Attn+MLP (+4Q/+2KV)`.

Directly answers whether `fast_wolf` actually needs new attention heads once Stage 19b's 2 neurons at `b0`
(`W -> P`) already deliver `W` information to `T-1` through frozen `blocks[1..7]`:
  1. Probes `m_19b` (`0h, +2n @ b0`) at `T-1` across `b0..b9` (`w_near`, `w_up`, `n_ctr`, `n_d1_u`, `n_d2_u`).
  2. Collects on-policy multi-step death rewind experience directly from `m_19b`'s remaining deaths.
  3. Compares strictly apples-to-apples on frozen `m_19b`:
       - Arm A: `19b` alone (`0h, +2n @ b0`)
       - Arm B: `19b + Decision-MLP` (`0h`, `+16n` and `+32n` @ `b6`/`b7` — ZERO new heads!)
       - Arm C: `19b + Decision-Attn+MLP` (`+4Q/+2KV, +16n` @ `b6`/`b7`)
     on held-out validation, 24 held-out 50x50 `fast_wolf` worlds (`T=0.5` and `T=0.0`), 16 Epoch-0 worlds,
     and full `T=1024` English text KL.

Usage:
    .venv/bin/python scripts/evo_19d_fair_control.py --out_dir runs/evo19d
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_19d as e19d  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402
from grow_16c2 import collect_layers  # noqa: E402


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def _ridge_auc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, lam: float = 100.0) -> float:
    D = X_tr.shape[1]
    w = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(D), X_tr.T @ (y_tr - y_tr.mean()))
    return _auroc(y_te, X_te @ w)


@torch.no_grad()
def probe_t1_info(model: GPT, tok) -> dict:
    """Balanced 50/50 linear probe at T-1 across b0..b9 for W and ~ (dist 1 & dist 2)."""
    rng = np.random.default_rng(1234)
    views, headings = [], []
    y_w_near, y_w_up, y_n_c, y_n_d1_u, y_n_d2_u = [], [], [], [], []
    for i in range(1200):
        _, v, h, _, _ = evo.sample_example(rng)
        v = v.copy()
        if i % 2 == 0:
            dr, dc = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
            if dr == 0 and dc == 0:
                dr = -2
            v[4 + dr, 4 + dc] = "W"
        for _ in range(4):
            r, c = int(rng.integers(1, 8)), int(rng.integers(1, 8))
            if v[r, c] == "+":
                v[r, c] = "~"
        views.append(v)
        headings.append(h)
        ws = np.argwhere(v == "W")
        min_w = min((abs(r - 4) + abs(c - 4) for r, c in ws), default=99)
        y_w_near.append(int(min_w <= 4))
        y_w_up.append(int(any(r < 4 and abs(r - 4) + abs(c - 4) <= 3 for r, c in ws)))
        y_n_c.append(int(v[4, 4] == "~"))
        y_n_d1_u.append(int(v[3, 4] == "~"))
        y_n_d2_u.append(int(v[2, 4] == "~"))

    x = eg.encode_views(tok, views, headings)
    _, ro = collect_layers(model, x, list(range(10)), want_resid=True)
    n_tr = 800
    out = {}
    for b in range(10):
        H = ro[b][:, -1, :].float().numpy()
        mu, sd = H[:n_tr].mean(0), H[:n_tr].std(0) + 1e-6
        H = (H - mu) / sd
        row = {}
        for name, arr in [
            ("w_near", y_w_near),
            ("w_up", y_w_up),
            ("n_ctr", y_n_c),
            ("n_d1_u", y_n_d1_u),
            ("n_d2_u", y_n_d2_u),
        ]:
            y = np.array(arr)
            row[name] = round(_ridge_auc(H[:n_tr], y[:n_tr], H[n_tr:], y[n_tr:]), 3)
        out[f"b{b}"] = row
    return out


def eval_both_temps(model: GPT, tok, act_ids: list[int], eval_eps: int = 24, eval_steps: int = 200) -> dict:
    r05, _ = ee.eval_rollouts_batched(model, tok, act_ids, eval_eps, eval_steps, e19d.FAST_WOLF_RULES, 26_000_000, temp=0.5)
    r00, _ = ee.eval_rollouts_batched(model, tok, act_ids, eval_eps, eval_steps, e19d.FAST_WOLF_RULES, 26_000_000, temp=0.0)
    ep0, _ = ee.eval_rollouts_batched(model, tok, act_ids, 16, eval_steps, evo.EPOCH0_RULES, 21_000_000, temp=0.5)
    return {
        "t05_alive": r05["alive_rate"],
        "t05_steps": round(r05["avg_steps"], 1),
        "t05_food": round(r05["avg_food"], 1),
        "t05_causes": r05["death_causes"],
        "t00_alive": r00["alive_rate"],
        "t00_steps": round(r00["avg_steps"], 1),
        "t00_food": round(r00["avg_food"], 1),
        "t00_causes": r00["death_causes"],
        "ep0_alive": ep0["alive_rate"],
        "ep0_food": round(ep0["avg_food"], 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo19d")
    ap.add_argument("--target_rescues", type=int, default=360)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    protos = eg.discover_base_prototypes(base_model, tok, act_ids)
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()

    ep0_rng = np.random.default_rng(20_900_000)
    ep0_anchors = []
    for i in range(1000):
        _, v, h, _, _ = evo.sample_example(ep0_rng)
        ep0_anchors.append({"ep_id": -1000 - (i // 10), "view": v, "heading": h})

    # 1. Build Step-1 19b model (0h, +2n @ b0: W -> P)
    print("[Fair19d] === Step 1: Grow unmodified 19b (0h, +2n @ b0) ===")
    exp_19b = eg.collect_experience(
        base_model, tok, act_ids, e19d.FAST_WOLF_RULES,
        base_attract_tid=protos["role_tids"]["attract"],
        target_deaths=24, target_pos=0, max_episodes=30, max_steps_per_ep=180, seed_start=27_500_000,
    )
    units_19b, log_19b = eg.grow_evolution_units(
        base_sd, base_cfg, [], tok, act_ids, protos, exp_19b, e19d.FAST_WOLF_RULES
    )
    m_19b, sd_19b, cfg_19b = eg.assemble_direct(base_sd, base_cfg, units_19b)
    n_19b = sum(int(u["neurons"]) for u in units_19b)
    eval_19b = eval_both_temps(m_19b, tok, act_ids)
    tkl_19b = s2b.quick_text_kl(base_model, m_19b, txt_kl)
    print(
        f"[Fair19d] 19b (0h, +{n_19b}n @ b0): T=0.5 alive={eval_19b['t05_alive']:.3f} ({eval_19b['t05_causes']}) | "
        f"T=0.0 alive={eval_19b['t00_alive']:.3f} ({eval_19b['t00_causes']}) | ep0={eval_19b['ep0_alive']:.2f} tkl={tkl_19b:.5f}"
    )

    # 2. Mechanistic probe of m_19b at T-1 (does 19b already deliver W to b7?!)
    print("\n[Fair19d] === Probe T-1 Representations AFTER 19b (b0 +2n) ===")
    probe_19b = probe_t1_info(m_19b, tok)
    for b in (0, 5, 6, 7, 8, 9):
        print(f"  m_19b b{b} @ T-1: {probe_19b[f'b{b}']}")

    # 3. Collect on-policy multi-step death rewind from m_19b's remaining deaths!
    print(f"\n[Fair19d] === On-Policy Multi-Step Death Rewind from m_19b (target={args.target_rescues}) ===")
    exp_ms = e19d.collect_multistep_experience(
        m_19b, m_19b, tok, act_ids, e19d.FAST_WOLF_RULES,
        target_rescues=args.target_rescues, max_episodes=520, max_steps=180, seed_start=29_000_000,
    )
    posthoc = e19d.summarize_rescue_targets_posthoc(exp_ms["rescue_steps"])
    print(
        f"[Fair19d] Collected from m_19b: deaths={exp_ms['n_deaths']} raw_rescues={exp_ms['n_raw_rescues']} "
        f"necessary_steps={len(exp_ms['rescue_steps'])} depths={exp_ms['rewind_depths']} safe_steps={len(exp_ms['safe_steps'])}"
    )
    print(f"          post-hoc: {posthoc}")

    res_tr, res_va = e19d._split_by_ep(exp_ms["rescue_steps"], 0.2)
    safe_tr, safe_va = e19d._split_by_ep(exp_ms["safe_steps"], 0.2)
    fail_tr, _ = e19d._split_by_ep(exp_ms["failed_steps"], 0.2)

    res_tr_aug = e19d.augment_d4_steps(res_tr, act_key="act")
    fail_tr_aug = e19d.augment_d4_steps(fail_tr, act_key="failed_act")
    safe_tr_aug = e19d.augment_d4_steps(safe_tr[:1200], act_key=None) + ep0_anchors

    # 4. Fair Control B: 19b + Decision-MLP (0 new heads!) @ b6 and b7 (+16n & +32n)
    print("\n[Fair19d] === Arm B: 19b + Decision-MLP (ZERO new heads!) ===")
    arm_b_runs = []
    best_b_pack = None
    for b_i, n_ff in [(7, 16), (7, 32), (6, 32)]:
        met, _, _, sd_f, cfg_f = e19d.train_decision_growth(
            m_19b, sd_19b, cfg_19b, tok, act_ids,
            res_tr_aug, res_va, fail_tr_aug, safe_tr_aug, safe_va,
            [], [], txt_pool, txt_kl,
            block_idx=b_i, n_q_add=0, n_kv_add=0, n_neurons=n_ff, max_steps=1200, seed=100 + b_i * 10 + n_ff,
        )
        m_ev = GPT(GPTConfig(**cfg_f)).cuda().eval()
        m_ev.load_state_dict(sd_f)
        ev = eval_both_temps(m_ev, tok, act_ids)
        tkl_vs_base = s2b.quick_text_kl(base_model, m_ev, txt_kl)
        del m_ev
        met.update(ev)
        met["quick_text_kl_vs_base"] = round(tkl_vs_base, 6)
        arm_b_runs.append(met)
        print(
            f"  19b+MLP b{b_i} (0h, +{n_ff}n): val_acc={met['val_rescue_acc']:.3f} move={met['val_move_acc']:.3f} "
            f"ce={met['val_rescue_ce']:.3f} s_kl={met['val_safe_kl']:.4f} | "
            f"T=0.5 alive={met['t05_alive']:.3f} ({met['t05_causes']}) | "
            f"T=0.0 alive={met['t00_alive']:.3f} ({met['t00_causes']}) | ep0={met['ep0_alive']:.2f} tkl={tkl_vs_base:.5f}"
        )
        if best_b_pack is None or met["val_score"] < best_b_pack[0]["val_score"]:
            best_b_pack = (met, sd_f, cfg_f)

    # 5. Fair Treatment C: 19b + Decision-Attn+MLP (+4Q/+2KV, +16n @ b6 and b7)
    print("\n[Fair19d] === Arm C: 19b + Decision-Attn+MLP (+4Q/+2KV, +16n) ===")
    arm_c_runs = []
    best_c_pack = None
    for b_i in (6, 7):
        met, _, _, sd_f, cfg_f = e19d.train_decision_growth(
            m_19b, sd_19b, cfg_19b, tok, act_ids,
            res_tr_aug, res_va, fail_tr_aug, safe_tr_aug, safe_va,
            [], [], txt_pool, txt_kl,
            block_idx=b_i, n_q_add=4, n_kv_add=2, n_neurons=16, max_steps=1200, seed=200 + b_i,
        )
        m_ev = GPT(GPTConfig(**cfg_f)).cuda().eval()
        m_ev.load_state_dict(sd_f)
        ev = eval_both_temps(m_ev, tok, act_ids)
        tkl_vs_base = s2b.quick_text_kl(base_model, m_ev, txt_kl)
        anatomy = e19d.inspect_fast_wolf_heads(m_ev, tok, res_va, b_i, cfg_19b["n_head"])
        del m_ev
        met.update(ev)
        met["quick_text_kl_vs_base"] = round(tkl_vs_base, 6)
        met["head_anatomy"] = anatomy
        arm_c_runs.append(met)
        print(
            f"  19b+Attn b{b_i} (+4Q/+2KV, +16n): val_acc={met['val_rescue_acc']:.3f} move={met['val_move_acc']:.3f} "
            f"ce={met['val_rescue_ce']:.3f} s_kl={met['val_safe_kl']:.4f} | "
            f"T=0.5 alive={met['t05_alive']:.3f} ({met['t05_causes']}) | "
            f"T=0.0 alive={met['t00_alive']:.3f} ({met['t00_causes']}) | ep0={met['ep0_alive']:.2f} tkl={tkl_vs_base:.5f}"
        )
        print(f"    anatomy: {anatomy}")
        if best_c_pack is None or met["val_score"] < best_c_pack[0]["val_score"]:
            best_c_pack = (met, sd_f, cfg_f)

    # Save BOTH best checkpoints (0-head 19b+MLP and +4Q 19b+Attn) so offtarget.py can verify whichever wins!
    for tag, pack in [("mlp", best_b_pack), ("attn", best_c_pack)]:
        met, sd_f, cfg_f = pack
        # Verify base weights inside sd_f match base_sd bit-for-bit!
        for k, v_base in base_sd.items():
            sl = tuple(slice(0, s) for s in v_base.shape)
            assert torch.equal(sd_f[k][sl], v_base), f"Base weight {k} mutated in {tag}!"
        torch.save(
            {"model": sd_f, "model_config": cfg_f, "train_config": ck_meta["train_config"], "meta": met},
            Path(f"ckpt/19d-fair-19b-{tag}.pt"),
        )

    out_json = out_dir / "19d_fair_control.json"
    out_json.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.time() - t0, 1),
                "arm_a_19b": {"added_neurons": n_19b, **eval_19b, "quick_text_kl": round(tkl_19b, 6)},
                "probe_19b_t1": probe_19b,
                "rewind_from_19b": {
                    "n_deaths": exp_ms["n_deaths"],
                    "n_raw_rescues": exp_ms["n_raw_rescues"],
                    "n_necessary_steps": len(exp_ms["rescue_steps"]),
                    "depths": exp_ms["rewind_depths"],
                    "posthoc": posthoc,
                },
                "arm_b_19b_plus_mlp": arm_b_runs,
                "arm_c_19b_plus_attn_mlp": arm_c_runs,
                "best_mlp_val_score": best_b_pack[0]["val_score"],
                "best_attn_val_score": best_c_pack[0]["val_score"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[Fair19d] Done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
