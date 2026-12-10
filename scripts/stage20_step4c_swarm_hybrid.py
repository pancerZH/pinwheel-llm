"""Stage 20 Step 4c: Hybrid (19c Compiled-Init -> B2-Proto Gradient + Text Silence) on `swarm_forage`.

Tests whether initializing `blocks[0]` native GQA heads + SwiGLU from 19c's zero-hardcoded compiled
heads and fine-tuning jointly with `B2-Proto` (innate prototype targets + non-entity & full T=1024
English residual silence) wins BOTH regimes simultaneously:
  - Low-sample online survival (`25+25=50` events, where random `B2-Proto` scored 0.0%!)
  - Ultra-low off-target bleed on 2M English text AND `cube8-dev` (where pure 19c compiled leaked 1.54!).

Usage:
    .venv/bin/python scripts/stage20_step4c_swarm_hybrid.py --out_dir runs/stage20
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

from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402
import stage20_step4_swarm_transfer as s4  # noqa: E402


def train_hybrid_proto_swarm(
    base_model: GPT,
    base_sd: dict,
    base_cfg: dict,
    tok,
    act_ids: list[int],
    protos: dict,
    deaths: list[dict],
    rewards: list[dict],
    txt_pool: torch.Tensor,
    txt_kl: torch.Tensor,
    n_extra_neurons: int = 4,
    max_steps: int = 450,
    lr: float = 1.5e-3,
    seed: int = 0,
) -> tuple[dict, dict, dict, dict]:
    """19c compiled-head init -> B2-Proto joint gradient + T=1024 text residual silence."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]

    # 1. Zero-hardcoded 19c compiled initialization on ONLY these firsthand events!
    au_c, mu_c, log_c = e19c.grow_contextual_attn_swiglu(
        base_model, base_sd, base_cfg, tok, act_ids, protos, deaths, rewards, [], seed=seed
    )
    assert au_c and mu_c, f"Compiled init failed: {log_c}"

    # Evaluate pure compiled baseline on the exact same `n_each + n_each` slice
    m_c, sd_c, cfg_c = e19c.assemble_grown_model(base_sd, base_cfg, au_c, mu_c)
    res_c, _ = ee.eval_rollouts_batched(m_c, tok, act_ids, 24, 200, e19c.SWARM_FORAGE_RULES, 23_000_000, temp=0.5)
    tkl_c = s2b.quick_text_kl(base_model, m_c, txt_kl)
    del m_c
    compiled_met = {
        "route": "compiled_19c",
        "n_deaths": len(deaths),
        "n_rewards": len(rewards),
        "total_events": len(deaths) + len(rewards),
        "discovered_offsets": log_c["discovered_offset_pairs"],
        "alive_rate": res_c["alive_rate"],
        "avg_steps": round(res_c["avg_steps"], 1),
        "avg_food": round(res_c["avg_food"], 1),
        "death_causes": res_c["death_causes"],
        "quick_text_kl_1024": round(tkl_c, 6),
    }

    # 2. Assemble Hybrid starting directly from compiled heads + 4 compiled SwiGLU + 4 tiny-init SwiGLU (= 8n)
    au_init = [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in u.items()} for u in au_c]
    mu_init = [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in u.items()} for u in mu_c]
    if n_extra_neurons > 0:
        mu_init.append(
            {
                "block": 0,
                "w_gate": torch.randn(n_extra_neurons, d_m) * 0.02,
                "w_up": torch.randn(n_extra_neurons, d_m) * 0.02,
                "w_down": torch.randn(d_m, n_extra_neurons) * 1e-3,
            }
        )

    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, au_init, mu_init)
    for p in m.parameters():
        p.requires_grad_(False)

    blk0 = m.blocks[0]
    train_specs = [
        (blk0.attn.wq, "row", n_h0 * hd),
        (blk0.attn.wk, "row", n_kv0 * hd),
        (blk0.attn.wv, "row", n_kv0 * hd),
        (blk0.attn.wo, "col", n_h0 * hd),
        (blk0.mlp.w_gate, "row", d_ff0),
        (blk0.mlp.w_up, "row", d_ff0),
        (blk0.mlp.w_down, "col", d_ff0),
    ]
    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        ref = mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()
        base_copies.append((mod.weight, axis, start, ref))

    xd = eg.encode_views(tok, [e["view"] for e in deaths], [e["heading"] for e in deaths]).cuda()
    ap_d = torch.tensor([eg.ADJ_PROMPT_POS[e["died_act"]] for e in deaths], device="cuda")
    xr = eg.encode_views(tok, [e["view"] for e in rewards], [e["heading"] for e in rewards]).cuda()
    ap_r = torch.tensor([eg.ADJ_PROMPT_POS[e["act"]] for e in rewards], device="cuda")

    dom_tid = int(torch.mode(xd[torch.arange(len(deaths), device="cuda"), ap_d]).values)
    non_ent_d = xd != dom_tid
    non_ent_r = xr != dom_tid

    T = xd.size(1)
    T_txt = txt_pool.size(1)
    pf_d, pf_r = base_model.prefix_lengths(xd), base_model.prefix_lengths(xr)
    with torch.no_grad():
        def _b0_base(ids_in, pf_in):
            out_l = []
            for k in range(0, len(ids_in), 32):
                xb = ids_in[k : k + 32]
                pfb = pf_in[k : k + 32] if pf_in is not None else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = base_model.tok_emb(xb)
                    h = base_model.blocks[0](h, base_model.cos[: xb.size(1)], base_model.sin[: xb.size(1)], None, pfb)
                out_l.append(h.float().cpu())
            return torch.cat(out_l, dim=0)

        ro0_d_base = _b0_base(xd, pf_d)
        ro0_r_base = _b0_base(xr, pf_r)
        ro0_t_base = _b0_base(txt_pool, None)

    proto_haz = protos["proto_ro"][0]["hazard"].float().cuda()
    proto_att = protos["proto_ro"][0]["attract"].float().cuda()

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)
    bs_d, bs_r = min(64, len(xd)), min(64, len(xr))
    m.train()

    for _step in range(1, max_steps + 1):
        opt.zero_grad()
        id_d = rng.integers(0, len(xd), size=bs_d)
        id_r = rng.integers(0, len(xr), size=bs_r)
        id_t = rng.integers(0, len(txt_pool), size=2)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            ro_d = m.blocks[0](m.tok_emb(xd[id_d]), m.cos[:T], m.sin[:T], None, pf_d[id_d]).float()
            ro_r = m.blocks[0](m.tok_emb(xr[id_r]), m.cos[:T], m.sin[:T], None, pf_r[id_r]).float()
            ro_t = m.blocks[0](m.tok_emb(txt_pool[id_t]), m.cos[:T_txt], m.sin[:T_txt], None, None).float()

        ro_d_act = ro_d[torch.arange(bs_d, device="cuda"), ap_d[id_d]]
        loss_haz = F.mse_loss(ro_d_act, proto_haz.unsqueeze(0).expand_as(ro_d_act))

        ro_r_act = ro_r[torch.arange(bs_r, device="cuda"), ap_r[id_r]]
        loss_att = F.mse_loss(ro_r_act, proto_att.unsqueeze(0).expand_as(ro_r_act))

        diff_d = (ro_d - ro0_d_base[id_d].cuda())[non_ent_d[id_d]]
        diff_r = (ro_r - ro0_r_base[id_r].cuda())[non_ent_r[id_r]]
        loss_bg = (diff_d.pow(2).mean() + diff_r.pow(2).mean()) * 5.0

        diff_t = ro_t - ro0_t_base[id_t].cuda()
        loss_txt = diff_t.pow(2).mean() * 25.0

        loss = loss_haz + loss_att + loss_bg + loss_txt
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

    res_sf, _ = ee.eval_rollouts_batched(m, tok, act_ids, 24, 200, e19c.SWARM_FORAGE_RULES, 23_000_000, temp=0.5)
    tkl = s2b.quick_text_kl(base_model, m, txt_kl)
    head_diag = s4.inspect_swarm_head_offsets(m, tok, deaths, 0, n_h0)
    del m

    hybrid_met = {
        "route": "hybrid_compiled_to_B2_proto_b0",
        "n_deaths": len(deaths),
        "n_rewards": len(rewards),
        "total_events": len(deaths) + len(rewards),
        "discovered_offsets": log_c["discovered_offset_pairs"],
        "alive_rate": res_sf["alive_rate"],
        "avg_steps": round(res_sf["avg_steps"], 1),
        "avg_food": round(res_sf["avg_food"], 1),
        "death_causes": res_sf["death_causes"],
        "quick_text_kl_1024": round(tkl, 6),
        "head_diag": head_diag,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return compiled_met, hybrid_met, sd_final, cfg_g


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
    # Full T=1024 English text pool (32,768 tokens) matching offtarget.py 1:1!
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()

    print("[Step 4c] Collecting firsthand swarm_forage pool (up to 250+250)...")
    exp = s4.collect_firsthand_pool(
        base_model, tok, act_ids, protos, e19c.SWARM_FORAGE_RULES, target_per_kind=250, max_episodes=160
    )
    all_d, all_r = exp["death_events"], exp["reward_events"]
    print(f"[Step 4c] Collected {len(all_d)} deaths, {len(all_r)} rewards!")

    results = []
    for n_each in (25, 100, min(250, len(all_d), len(all_r))):
        c_met, h_met, sd_f, cfg_f = train_hybrid_proto_swarm(
            base_model, base_sd, base_cfg, tok, act_ids, protos,
            all_d[:n_each], all_r[:n_each], txt_pool, txt_kl,
            n_extra_neurons=4, max_steps=450, lr=1.5e-3, seed=0,
        )
        results.append({"n_total": 2 * n_each, "compiled": c_met, "hybrid": h_met})
        max_orth = max(h["orth_mass_1_10"] for h in h_met["head_diag"])
        print(
            f"[Step 4c] n={2*n_each:3d} | Compiled: alive={c_met['alive_rate']:.3f} food={c_met['avg_food']:.1f} "
            f"causes={c_met['death_causes']} tkl={c_met['quick_text_kl_1024']:.5f} | "
            f"Hybrid: alive={h_met['alive_rate']:.3f} food={h_met['avg_food']:.1f} "
            f"causes={h_met['death_causes']} tkl={h_met['quick_text_kl_1024']:.5f} max_orth={max_orth:.3f}"
        )
        if n_each in (25, 250):
            ckpt_p = Path(f"ckpt/20-swarm-hybrid-n{2*n_each}.pt")
            torch.save(
                {"model": sd_f, "model_config": cfg_f, "train_config": ck_meta["train_config"], "meta": h_met},
                ckpt_p,
            )

    # Verify bit-exact revert
    _, sd_rev, cfg_rev = e19c.assemble_grown_model(base_sd, base_cfg, [], [])
    rev_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert rev_diff == 0.0 and cfg_rev == base_cfg

    out_json = out_dir / "step4c_swarm_hybrid.json"
    out_json.write_text(
        json.dumps({"results": results, "revert_diff": rev_diff, "elapsed_s": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"[Step 4c] Done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
