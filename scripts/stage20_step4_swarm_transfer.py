"""Stage 20 Step 4: Transfer Template-Free Pure-Gradient Grown Heads (Route B2) Back to `swarm_forage`.

Takes the EXACT Route B2 method discovered in Step 3 on Game of Life:
  - 100% frozen base model (`ckpt/19a-evo-v3-bidir-500k-replay.pt`)
  - Native GPT expansion: `+4Q/+2KV` randomly initialized GQA heads (`wo` tiny-init 1e-3) + `+8` randomly
    initialized SwiGLU neurons (`w_down` tiny-init 1e-3) — ZERO RoPE formula, ZERO offset discovery,
    ZERO hardcoded symbols/strides, ZERO hand-crafted sink channel!
  - Trained ONLY on firsthand counterfactual experience from `swarm_forage` (1-step death rewinds,
    new-food eats, ordinary surviving steps) + lightweight `anneal-m2` English text KL regularizer!

Tests across experience budgets (`50 / 200 / 500 / 1000` firsthand events) and two placements
(`b0.attn + b0.mlp` vs `b2.attn + b3.mlp`), evaluates on the EXACT same 24 held-out 50x50 `swarm_forage`
iron-cage worlds (`seed 23_000_000`, 200 steps, `T=0.5`), inspects whether the random heads spontaneously
learned `±1 / ±10` neighbor attention on beetles, saves the best checkpoint for 2M-token `offtarget.py`,
and verifies bit-exact revert (`diff == 0.0`).

Usage:
    .venv/bin/python scripts/stage20_step4_swarm_transfer.py --out_dir runs/stage20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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


def collect_firsthand_pool(
    base_model: GPT,
    tok,
    act_ids: list[int],
    protos: dict,
    rules: evo.WorldRules,
    target_per_kind: int = 500,
    max_episodes: int = 240,
    seed_start: int = 27_500_000,
) -> dict:
    """Collect firsthand death rewinds, lone-beetle new-food eats, and ordinary safe steps."""
    exp = eg.collect_experience(
        base_model,
        tok,
        act_ids,
        rules,
        base_attract_tid=protos["role_tids"]["attract"],
        target_deaths=target_per_kind,
        target_pos=target_per_kind,
        max_episodes=max_episodes,
        max_steps_per_ep=120,
        curiosity_prob=0.14,
        seed_start=seed_start,
    )
    return exp


@torch.no_grad()
def inspect_swarm_head_offsets(model: GPT, tok, deaths: list[dict], attn_block: int, base_n_head: int) -> list[dict]:
    """Inspect whether randomly initialized grown heads spontaneously learned +-1 / +-10 attention on beetles."""
    sub = deaths[:32]
    x = eg.encode_views(tok, [e["view"] for e in sub], [e["heading"] for e in sub]).cuda()
    ap = torch.tensor([eg.ADJ_PROMPT_POS[e["died_act"]] for e in sub], device="cuda")
    T = x.size(1)
    pf = model.prefix_lengths(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.tok_emb(x)
        for bi in range(attn_block):
            h = model.blocks[bi](h, model.cos[:T], model.sin[:T], None, pf)
        xn = model.blocks[attn_block].attn_norm(h)
        attn = model.blocks[attn_block].attn
        q = apply_rope(attn.q_norm(attn.wq(xn).view(len(sub), T, attn.n_head, 64).transpose(1, 2)), model.cos[:T], model.sin[:T])
        k = apply_rope(attn.k_norm(attn.wk(xn).view(len(sub), T, attn.n_kv_head, 64).transpose(1, 2)), model.cos[:T], model.sin[:T])
        k = k.repeat_interleave(attn.n_head // attn.n_kv_head, 1)
        # Prefix-LM bidirectional mask inside prefix
        qn = q[torch.arange(len(sub), device="cuda"), base_n_head:, ap, :].float()  # (B, H_new, 64)
        # Wait: indexing B and T together with slice on dim 1 moves dim 1 to dim 1 -> shape (B, H_new, 64)
        kn = k[:, base_n_head:, : int(pf[0]), :].float()  # (B, H_new, L_pf, 64)
        sc = torch.einsum("bhd,bhkd->bhk", qn, kn) / 8.0
        w = F.softmax(sc, dim=-1).cpu().numpy()  # (B, H_new, L_pf)

    ap_np = ap.cpu().numpy()
    out = []
    for hi in range(w.shape[1]):
        rel = {}
        for bi in range(len(sub)):
            p = int(ap_np[bi])
            for j in range(w.shape[2]):
                d = j - p
                rel[d] = rel.get(d, 0.0) + float(w[bi, hi, j]) / len(sub)
        top5 = sorted(rel.items(), key=lambda kv: kv[1], reverse=True)[:5]
        orth_mass = sum(rel.get(d, 0.0) for d in (-10, -1, 1, 10))
        out.append({"head": hi, "orth_mass_1_10": round(orth_mass, 4), "top5": [(d, round(v, 4)) for d, v in top5]})
    return out


def train_route_b2_swarm(
    base_model: GPT,
    base_sd: dict,
    base_cfg: dict,
    tok,
    act_ids: list[int],
    deaths: list[dict],
    rewards: list[dict],
    safe_steps: list[dict],
    txt_train: torch.Tensor,
    txt_kl: torch.Tensor,
    n_q_add: int = 4,
    n_kv_add: int = 2,
    n_neurons: int = 8,
    attn_block: int = 0,
    mlp_block: int = 0,
    kl_weight: float = 2.0,
    max_steps: int = 500,
    seed: int = 0,
) -> tuple[dict, dict, dict]:
    """Train randomly initialized native GQA heads + SwiGLU neurons on 100% frozen base from firsthand swarm experience."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]

    au = {
        "block": attn_block,
        "n_q": n_q_add,
        "n_kv": n_kv_add,
        "wq": torch.randn(n_q_add * hd, d_m) * 0.02,
        "wk": torch.randn(n_kv_add * hd, d_m) * 0.02,
        "wv": torch.randn(n_kv_add * hd, d_m) * 0.02,
        "wo": torch.randn(d_m, n_q_add * hd) * 1e-3,
    }
    mu = {
        "block": mlp_block,
        "w_gate": torch.randn(n_neurons, d_m) * 0.02,
        "w_up": torch.randn(n_neurons, d_m) * 0.02,
        "w_down": torch.randn(d_m, n_neurons) * 1e-3,
    }
    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, [au], [mu])
    for p in m.parameters():
        p.requires_grad_(False)

    attn_mod = m.blocks[attn_block].attn
    mlp_mod = m.blocks[mlp_block].mlp
    train_specs = [
        (attn_mod.wq, "row", n_h0 * hd),
        (attn_mod.wk, "row", n_kv0 * hd),
        (attn_mod.wv, "row", n_kv0 * hd),
        (attn_mod.wo, "col", n_h0 * hd),
        (mlp_mod.w_gate, "row", d_ff0),
        (mlp_mod.w_up, "row", d_ff0),
        (mlp_mod.w_down, "col", d_ff0),
    ]
    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        base_copies.append((mod.weight, axis, start, mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()))

    # Encode firsthand experience tensors
    act_t = torch.tensor(act_ids, device="cuda")
    xd = eg.encode_views(tok, [e["view"] for e in deaths], [e["heading"] for e in deaths]).cuda()
    yd_safe = torch.zeros((len(deaths), len(evo.ACTIONS)), dtype=torch.float32, device="cuda")
    for i, e in enumerate(deaths):
        alts = e["safe_alts"] if e["safe_alts"] else [a for a in evo.ACTIONS if a != e["died_act"]]
        for a in alts:
            yd_safe[i, evo.ACTIONS.index(a)] = 1.0 / len(alts)
    yd_bad = torch.tensor([evo.ACTIONS.index(e["died_act"]) for e in deaths], device="cuda")

    xr = eg.encode_views(tok, [e["view"] for e in rewards], [e["heading"] for e in rewards]).cuda()
    yr_act = torch.tensor([evo.ACTIONS.index(e["act"]) for e in rewards], device="cuda")

    xs = eg.encode_views(tok, [e["view"] for e in safe_steps], [e["heading"] for e in safe_steps]).cuda()

    # Precompute base action distributions on safe_steps & base log-probs on English text
    with torch.no_grad():
        base_safe_lp = []
        for k in range(0, len(xs), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg_s = base_model(xs[k : k + 128], last=True)[:, 0, :][:, act_t].float()
            base_safe_lp.append(F.log_softmax(lg_s, dim=-1))
        base_safe_lp = torch.cat(base_safe_lp, dim=0)

        base_txt_lp = []
        for k in range(0, len(txt_train), 8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base_txt_lp.append(F.log_softmax(base_model(txt_train[k : k + 8]).float(), dim=-1).cpu())
        base_txt_lp = torch.cat(base_txt_lp, dim=0)

    opt = torch.optim.AdamW(train_params, lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=3e-4)
    rng = np.random.default_rng(seed)
    m.train()

    bs_d = min(32, len(xd))
    bs_r = min(32, len(xr))
    bs_s = min(32, len(xs))

    for step in range(1, max_steps + 1):
        opt.zero_grad()
        id_d = rng.integers(0, len(xd), size=bs_d)
        id_r = rng.integers(0, len(xr), size=bs_r)
        id_s = rng.integers(0, len(xs), size=bs_s)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg_d = m(xd[id_d], last=True)[:, 0, :][:, act_t].float()
            lg_r = m(xr[id_r], last=True)[:, 0, :][:, act_t].float()
            lg_s = m(xs[id_s], last=True)[:, 0, :][:, act_t].float()

        # 1. Death rewind loss: maximize total probability on safe_alts & suppress died_act
        p_d = F.softmax(lg_d, dim=-1)
        safe_mask = (yd_safe[id_d] > 0).float()
        loss_d = -torch.log((p_d * safe_mask).sum(-1).clamp(min=1e-6)).mean()

        # 2. New-food reward loss: seek the rewarding action
        loss_r = F.cross_entropy(lg_r, yr_act[id_r])

        # 3. Preserve base behavior on ordinary surviving moves
        lp_sb = base_safe_lp[id_s]
        lp_se = F.log_softmax(lg_s, dim=-1)
        loss_s = (lp_sb.exp() * (lp_sb - lp_se)).sum(-1).mean()

        loss = loss_d + loss_r + 0.5 * loss_s

        # 4. Exact Step-3 B2 text KL regularizer
        if kl_weight > 0.0:
            ti = rng.integers(0, len(txt_train), size=4)
            lp_tb = base_txt_lp[ti].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp_te = F.log_softmax(m(txt_train[ti]).float(), dim=-1)
            loss = loss + kl_weight * (lp_tb.exp() * (lp_tb - lp_te)).sum(-1).mean()

        loss.backward()
        for w_p, axis, start, _ in base_copies:
            if w_p.grad is not None:
                if axis == "row":
                    w_p.grad[:start] = 0
                else:
                    w_p.grad[:, :start] = 0
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for w_p, axis, start, b_ref in base_copies:
                if axis == "row":
                    w_p[:start] = b_ref
                else:
                    w_p[:, :start] = b_ref

    # Cast back to bf16 & verify 100% bit-exact base preservation
    dt = base_sd["blocks.0.attn.wq.weight"].dtype
    with torch.no_grad():
        for mod, _, _ in train_specs:
            mod.weight.data = mod.weight.data.to(dt)
    m.eval()

    sd_final = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    for k, v_base in base_sd.items():
        v_cur = sd_final[k]
        sl = tuple(slice(0, s) for s in v_base.shape)
        assert torch.equal(v_cur[sl], v_base), f"Base weight {k} mutated!"

    # Evaluate on the EXACT same 24 held-out 50x50 swarm_forage iron cage worlds!
    res_sf, _ = ee.eval_rollouts_batched(m, tok, act_ids, 24, 200, e19c.SWARM_FORAGE_RULES, 23_000_000, temp=0.5)
    tkl = s2b.quick_text_kl(base_model, m, txt_kl)
    head_diag = inspect_swarm_head_offsets(m, tok, deaths, attn_block, n_h0)
    del m

    metrics = {
        "attn_block": attn_block,
        "mlp_block": mlp_block,
        "n_deaths": len(deaths),
        "n_rewards": len(rewards),
        "total_events": len(deaths) + len(rewards),
        "kl_weight": kl_weight,
        "alive_rate": res_sf["alive_rate"],
        "avg_steps": round(res_sf["avg_steps"], 1),
        "avg_food": round(res_sf["avg_food"], 1),
        "death_causes": res_sf["death_causes"],
        "quick_text_kl": round(tkl, 6),
        "head_diag": head_diag,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return metrics, sd_final, cfg_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/stage20")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    protos = eg.discover_base_prototypes(base_model, tok, act_ids)
    txt_train = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 8192, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(16, 256, 16384, "cpu")[0].cuda()

    print("[Step 4] Collecting firsthand swarm_forage experience pool (up to 500 deaths + 500 lone eats, ZERO ground truth)...")
    exp = collect_firsthand_pool(base_model, tok, act_ids, protos, e19c.SWARM_FORAGE_RULES, target_per_kind=500, max_episodes=300)
    all_d, all_r, all_s = exp["death_events"], exp["reward_events"], exp["safe_steps"]
    print(f"[Step 4] Collected {len(all_d)} deaths, {len(all_r)} rewards, {len(all_s)} safe steps!")

    runs = []
    best_alive = -1.0
    best_ckpt = None
    best_name = ""

    # Sweep sample budgets (25+25=50, 100+100=200, 250+250=500, full~1000) across two placements (b0+b0 and b2+b3)!
    for a_blk, m_blk in [(0, 0), (2, 3)]:
        print(f"\n[Step 4] === Template-Free Route B2 on swarm_forage: attn=b{a_blk}, mlp=b{m_blk} (+4Q/+2KV, +8n) ===")
        for n_each in (25, 100, 250, min(len(all_d), len(all_r))):
            if n_each < 25:
                continue
            met, sd_f, cfg_f = train_route_b2_swarm(
                base_model, base_sd, base_cfg, tok, act_ids,
                all_d[:n_each], all_r[:n_each], all_s[: max(200, 2 * n_each)],
                txt_train, txt_kl,
                n_q_add=4, n_kv_add=2, n_neurons=8,
                attn_block=a_blk, mlp_block=m_blk, kl_weight=2.0, max_steps=600,
            )
            runs.append(met)
            max_orth = max(h["orth_mass_1_10"] for h in met["head_diag"])
            print(
                f"  ev={met['total_events']:4d} ({n_each}+{n_each}) | alive={met['alive_rate']:.2f} "
                f"steps={met['avg_steps']:5.1f} food={met['avg_food']:4.1f} kl={met['quick_text_kl']:.2e} "
                f"max_orth_mass={max_orth:.3f} causes={met['death_causes']}"
            )
            score = met["alive_rate"] + 0.005 * met["avg_food"]
            if score > best_alive:
                best_alive = score
                best_ckpt = (sd_f, cfg_f, met)
                best_name = f"20-swarm-gradB2-b{a_blk}m{m_blk}-ev{met['total_events']}"

    # Save best Route B2 swarm checkpoint for full 2M-token offtarget.py + verify bit-exact revert!
    ckpt_path = "ckpt/20-swarm-gradB2-best.pt"
    if best_ckpt is not None:
        torch.save(
            {"model": best_ckpt[0], "model_config": best_ckpt[1], "train_config": ck_meta["train_config"], "meta": best_ckpt[2]},
            ckpt_path,
        )
    _, sd_rev, cfg_rev = e19c.assemble_grown_model(base_sd, base_cfg, [], [])
    revert_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert revert_diff == 0.0 and cfg_rev == base_cfg

    out_obj = {
        "base_ckpt": args.ckpt,
        "best_name": best_name,
        "best_ckpt": ckpt_path,
        "pool_counts": {"deaths": len(all_d), "rewards": len(all_r), "safe": len(all_s)},
        "runs": runs,
        "revert_max_weight_diff": revert_diff,
        "elapsed_s": round(time.time() - t0, 1),
    }
    sum_path = out_dir / "step4_swarm_transfer.json"
    sum_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[Step 4] Done in {out_obj['elapsed_s']}s -> {sum_path} (best={best_name}, revert_diff={revert_diff})")


if __name__ == "__main__":
    main()
