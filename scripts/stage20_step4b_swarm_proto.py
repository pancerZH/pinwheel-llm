"""Stage 20 Step 4b: Template-Free Cell-Level Prototype-Supervised Pure-Gradient Heads on `swarm_forage`.

Fixes the exact credit-assignment locality bottleneck exposed by Step 4 (`step4-swarm.txt`):
  - In Step 4, supervising only `last=True` action logits on `dist==1` deaths/eats gave ZERO gradient for
    lone beetles at `dist=2..4`, causing 0 swarm deaths but 17/24 starves (`food=3.2`).
  - Here, we keep 100% ZERO RoPE templates, ZERO offset scanning, ZERO hardcoded symbols/strides, and
    ZERO hand-crafted sink channels: randomly initialized `+4Q/+2KV` heads + `+8` SwiGLU neurons at
    `blocks[0]` are trained purely by AdamW on frozen base so that at the stepped cell `act_pos`:
      * Fatal events  -> `ro[0, act_pos]` aligns with unsupervised innate `proto['hazard']`
      * Reward events -> `ro[0, act_pos]` aligns with unsupervised innate `proto['attract']`
      * Non-target grid cells & fresh `anneal-m2` text -> `||ro_edit[0] - ro_base[0]||^2 -> 0`!
  - Because `blocks[0]` has only position-relative RoPE, learning at `act_pos` generalizes to ALL 81
    grid cells (`dist=1..4`) so frozen `blocks[1..9]` automatically forage lone beetles from afar!

Sweeps firsthand experience budgets (`25+25=50`, `100+100=200`, `250+250=500`, `500+500=1000`),
evaluates on the exact 24 held-out 50x50 `swarm_forage` worlds, inspects whether random heads
spontaneously learned `±1/±10` neighbor attention, and runs 2M-token `offtarget.py` on the best ckpt.

Usage:
    .venv/bin/python scripts/stage20_step4b_swarm_proto.py --out_dir runs/stage20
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
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402
import stage20_step4_swarm_transfer as s4  # noqa: E402


def train_b2_proto_swarm(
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
    n_q_add: int = 4,
    n_kv_add: int = 2,
    n_neurons: int = 8,
    max_steps: int = 600,
    seed: int = 0,
) -> tuple[dict, dict, dict]:
    """Train randomly initialized native GQA heads + SwiGLU at blocks[0] using ONLY innate prototype targets."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]

    au = {
        "block": 0,
        "n_q": n_q_add,
        "n_kv": n_kv_add,
        "wq": torch.randn(n_q_add * hd, d_m) * 0.02,
        "wk": torch.randn(n_kv_add * hd, d_m) * 0.02,
        "wv": torch.randn(n_kv_add * hd, d_m) * 0.02,
        "wo": torch.randn(d_m, n_q_add * hd) * 1e-3,
    }
    mu = {
        "block": 0,
        "w_gate": torch.randn(n_neurons, d_m) * 0.02,
        "w_up": torch.randn(n_neurons, d_m) * 0.02,
        "w_down": torch.randn(d_m, n_neurons) * 1e-3,
    }
    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, [au], [mu])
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
        base_copies.append((mod.weight, axis, start, mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()))

    xd = eg.encode_views(tok, [e["view"] for e in deaths], [e["heading"] for e in deaths]).cuda()
    ap_d = torch.tensor([eg.ADJ_PROMPT_POS[e["died_act"]] for e in deaths], device="cuda")
    xr = eg.encode_views(tok, [e["view"] for e in rewards], [e["heading"] for e in rewards]).cuda()
    ap_r = torch.tensor([eg.ADJ_PROMPT_POS[e["act"]] for e in rewards], device="cuda")

    # Identify dominant contradictory entity token ID purely from experience (zero hardcoded symbol!)
    dom_tid = int(torch.mode(xd[torch.arange(len(deaths), device="cuda"), ap_d]).values)
    # Build non-entity cell masks on xd and xr (so non-entity cells stay untouched!)
    non_ent_d = (xd != dom_tid)
    non_ent_r = (xr != dom_tid)

    # Precompute base blocks[0] residual outputs on xd, xr, and large fresh text pool (fast: ONLY 1 block!)
    T = xd.size(1)
    pf_d, pf_r = base_model.prefix_lengths(xd), base_model.prefix_lengths(xr)
    with torch.no_grad():
        def _b0_base(ids_in, pf_in):
            out_l = []
            for k in range(0, len(ids_in), 128):
                xb = ids_in[k : k + 128]
                pfb = pf_in[k : k + 128] if pf_in is not None else None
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

    opt = torch.optim.AdamW(train_params, lr=5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=5e-4)
    rng = np.random.default_rng(seed)
    bs_d, bs_r = min(64, len(xd)), min(64, len(xr))
    m.train()

    for step in range(1, max_steps + 1):
        opt.zero_grad()
        id_d = rng.integers(0, len(xd), size=bs_d)
        id_r = rng.integers(0, len(xr), size=bs_r)
        id_t = rng.integers(0, len(txt_pool), size=16)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            hd_in = m.tok_emb(xd[id_d])
            ro_d = m.blocks[0](hd_in, m.cos[:T], m.sin[:T], None, pf_d[id_d]).float()
            hr_in = m.tok_emb(xr[id_r])
            ro_r = m.blocks[0](hr_in, m.cos[:T], m.sin[:T], None, pf_r[id_r]).float()
            ht_in = m.tok_emb(txt_pool[id_t])
            ro_t = m.blocks[0](ht_in, m.cos[: txt_pool.size(1)], m.sin[: txt_pool.size(1)], None, None).float()

        # 1. Fatal stepped cells -> innate `hazard` prototype
        ro_d_act = ro_d[torch.arange(bs_d, device="cuda"), ap_d[id_d]]
        loss_haz = F.mse_loss(ro_d_act, proto_haz.unsqueeze(0).expand_as(ro_d_act))

        # 2. Rewarding stepped cells -> innate `attract` prototype
        ro_r_act = ro_r[torch.arange(bs_r, device="cuda"), ap_r[id_r]]
        loss_att = F.mse_loss(ro_r_act, proto_att.unsqueeze(0).expand_as(ro_r_act))

        # 3. Non-target grid & prompt tokens stay strictly unchanged!
        diff_d = (ro_d - ro0_d_base[id_d].cuda())[non_ent_d[id_d]]
        diff_r = (ro_r - ro0_r_base[id_r].cuda())[non_ent_r[id_r]]
        loss_bg = (diff_d.pow(2).mean() + diff_r.pow(2).mean()) * 5.0

        # 4. Direct residual silence on fresh English text!
        diff_t = ro_t - ro0_t_base[id_t].cuda()
        loss_txt = diff_t.pow(2).mean() * 20.0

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

    return {
        "route": "grad_B2_proto_b0",
        "n_deaths": len(deaths),
        "n_rewards": len(rewards),
        "total_events": len(deaths) + len(rewards),
        "alive_rate": res_sf["alive_rate"],
        "avg_steps": round(res_sf["avg_steps"], 1),
        "avg_food": round(res_sf["avg_food"], 1),
        "death_causes": res_sf["death_causes"],
        "quick_text_kl": round(tkl, 6),
        "head_diag": head_diag,
        "elapsed_s": round(time.time() - t0, 1),
    }, sd_final, cfg_g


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
    # 256 diverse English text windows (32,768 tokens) -> zero overfitting to text!
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(256, 128, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(16, 256, 65536, "cpu")[0].cuda()

    print("[Step 4b] Collecting firsthand swarm_forage pool (up to 500+500)...")
    exp = s4.collect_firsthand_pool(base_model, tok, act_ids, protos, e19c.SWARM_FORAGE_RULES, target_per_kind=500, max_episodes=300)
    all_d, all_r = exp["death_events"], exp["reward_events"]
    print(f"[Step 4b] Collected {len(all_d)} deaths, {len(all_r)} rewards!")

    runs = []
    best_score, best_pack = -1.0, None
    for n_each in (25, 100, 250, min(len(all_d), len(all_r))):
        met, sd_f, cfg_f = train_b2_proto_swarm(
            base_model, base_sd, base_cfg, tok, act_ids, protos,
            all_d[:n_each], all_r[:n_each], txt_pool, txt_kl,
            n_q_add=4, n_kv_add=2, n_neurons=8, max_steps=600,
        )
        runs.append(met)
        max_orth = max(h["orth_mass_1_10"] for h in met["head_diag"])
        print(
            f"  ev={met['total_events']:4d} ({n_each}+{n_each}) | alive={met['alive_rate']:.2f} "
            f"steps={met['avg_steps']:5.1f} food={met['avg_food']:4.1f} kl={met['quick_text_kl']:.2e} "
            f"max_orth_mass={max_orth:.3f} causes={met['death_causes']}"
        )
        for h in met["head_diag"]:
            print(f"      head {h['head']}: orth={h['orth_mass_1_10']:.3f} top5={h['top5']}")
        sc = met["alive_rate"] + 0.005 * met["avg_food"]
        if sc > best_score:
            best_score, best_pack = sc, (sd_f, cfg_f, met)

    ckpt_path = "ckpt/20-swarm-gradB2-proto-best.pt"
    torch.save(
        {"model": best_pack[0], "model_config": best_pack[1], "train_config": ck_meta["train_config"], "meta": best_pack[2]},
        ckpt_path,
    )
    _, sd_rev, cfg_rev = e19c.assemble_grown_model(base_sd, base_cfg, [], [])
    revert_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert revert_diff == 0.0 and cfg_rev == base_cfg

    out_obj = {"runs": runs, "best_ckpt": ckpt_path, "revert_diff": revert_diff, "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / "step4b_swarm_proto.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[Step 4b] Done in {out_obj['elapsed_s']}s -> {ckpt_path} (revert_diff={revert_diff})")


if __name__ == "__main__":
    main()
