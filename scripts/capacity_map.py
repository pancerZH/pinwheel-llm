"""Quantify how a multi-task 50M checkpoint shares capacity across language, 2048, and CFOP cube (stage 8).

Implements two complementary, zero-retraining measurements:
  1. First-order Taylor / Fisher sensitivity Venn diagram (I = E[(g * w)^2]) across:
     - All transformer block parameters (45.5M) and full model (50.7M)
     - Structural units: 100 attention heads + 17,280 SwiGLU MLP neurons (plus per-layer breakdown)
     - Live pruning verification: actually zeroes the "unused" region (and task-exclusive regions) and re-measures
       all three dev losses and the SFT tasks' teacher-forced exact match, on held-out games and text, alongside three same-size random controls.
     With the default --fisher_batch 1 the squares are of per-example gradients (empirical Fisher). Caveat: a task at
     near-zero loss (cube ~3e-5) has near-zero first-order gradients, so its map is the least reliable; the pruning
     control and exact match are what check it.
  2. Scaling-law equivalent capacity cost (opportunity cost on language): an UPPER BOUND that counts every bit of
     language val_bpb rise against M2 (1.014) as lost parameters, though most of the 2-task rise is a one-off SFT
     optimisation tax (8b 2x2 factorial); only differences between rows are meaningful. Uses pinwheel-llm's own 5M-50M FineWeb-Edu scaling law (stage 1: BPB ~ N^-0.1024 joint, ~ N^-0.061
     pure-param after subtracting stage 2's data slope).

    uv run python scripts/capacity_map.py ckpt/8b-tri-small-w1.pt --val_bpb 1.12
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from pinwheel.qa import load_set
from pinwheel.sft import encode
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.fisher import (cosine_sim, evaluate_random_controls, extract_unit_scores, lang_sensitivity,
                                    pruning_language_batches, sft_eval, sft_sensitivity, split_game_examples,
                                    top_energy_mask)


@torch.no_grad()
def eval_three_losses(model, lang_batches, tiles_ex, cube_ex, pad: int, micro_batch: int, device: str):
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    # Language
    ll = 0.0
    for x, y in lang_batches:
        with autocast:
            ll += model(x, y).item()
    ll /= len(lang_batches)

    out = {"lang": ll}
    for name, ex in (("tiles", tiles_ex), ("cube", cube_ex)):
        out[name], out[f"{name}_em"] = sft_eval(model, ex, pad, micro_batch, device)
    return out


def venn_stats(m_l: torch.Tensor, m_t: torch.Tensor, m_c: torch.Tensor) -> dict:
    n = m_l.numel()
    pct = lambda m: 100.0 * m.sum().item() / n
    return {
        "total_units": n,
        "marginal": {"lang": pct(m_l), "tiles": pct(m_t), "cube": pct(m_c)},
        "regions": {
            "lang_only": pct(m_l & ~m_t & ~m_c),
            "tiles_only": pct(~m_l & m_t & ~m_c),
            "cube_only": pct(~m_l & ~m_t & m_c),
            "lang_tiles": pct(m_l & m_t & ~m_c),
            "lang_cube": pct(m_l & ~m_t & m_c),
            "tiles_cube": pct(~m_l & m_t & m_c),
            "all_three": pct(m_l & m_t & m_c),
            "unused": pct(~m_l & ~m_t & ~m_c),
        },
        "jaccard": {
            "lang_tiles": (m_l & m_t).sum().item() / max(1, (m_l | m_t).sum().item()),
            "lang_cube": (m_l & m_c).sum().item() / max(1, (m_l | m_c).sum().item()),
            "tiles_cube": (m_t & m_c).sum().item() / max(1, (m_t | m_c).sum().item()),
        },
    }


def scaling_law_cost(bpb_base: float, bpb_two: float | None, bpb_tri: float):
    """Translate language BPB increase into equivalent parameter fraction via stage 1-2 scaling slopes."""
    # Stage 1 (5M-50M, D ~ N): BPB ~ N^-0.1024; Stage 2 data slope (1B-4B): alpha_D ~ 0.041 -> pure-param alpha_N ~ 0.061
    out = {}
    for label, alpha in (("upper_bound_joint_ND_alpha_0.1024", 0.1024), ("upper_bound_pure_N_alpha_0.061", 0.061)):
        rec = {}
        if bpb_two is not None:
            keep2 = (bpb_two / bpb_base) ** (-1.0 / alpha)
            rec["two_task_lang_equiv_pct"] = 100.0 * keep2
            rec["two_task_cost_pct"] = 100.0 * (1.0 - keep2)
        keep3 = (bpb_tri / bpb_base) ** (-1.0 / alpha)
        rec["tri_task_lang_equiv_pct"] = 100.0 * keep3
        rec["tri_task_cost_pct"] = 100.0 * (1.0 - keep3)
        if bpb_two is not None:
            rec["extra_cube_cost_pct"] = rec["tri_task_cost_pct"] - rec["two_task_cost_pct"]
        out[label] = rec
    return out


def print_venn(title: str, stats: dict):
    m = stats["marginal"]
    r = stats["regions"]
    j = stats["jaccard"]
    print(f"\n--- {title} (N={stats['total_units']:,}) ---")
    print(f"  Marginal active : Lang {m['lang']:5.1f}% | 2048 {m['tiles']:5.1f}% | Cube {m['cube']:5.1f}%")
    print(
        f"  Exclusive       : Lang-only {r['lang_only']:5.1f}% | 2048-only {r['tiles_only']:5.1f}% | Cube-only {r['cube_only']:5.1f}%"
    )
    print(
        f"  Shared          : L∩T {r['lang_tiles']:5.1f}% | L∩C {r['lang_cube']:5.1f}% | T∩C {r['tiles_cube']:5.1f}% | All-3 {r['all_three']:5.1f}%"
    )
    print(f"  Unused (outside): {r['unused']:5.1f}%  (sum = {sum(r.values()):.1f}%)")
    print(f"  Jaccard overlap : L-T {j['lang_tiles']:.3f} | L-C {j['lang_cube']:.3f} | T-C {j['tiles_cube']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="multi-task checkpoint path")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--tiles_dev", default="tiles-dev-after")
    ap.add_argument("--cube_dev", default="cube8-dev")
    ap.add_argument("--n_sft", type=int, default=512)
    ap.add_argument("--n_lang_seqs", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--fisher_batch", type=int, default=1, help="examples per gradient in the sensitivity pass")
    ap.add_argument("--energy", type=float, default=0.90, help="cumulative Fisher energy threshold for core mask")
    ap.add_argument("--val_bpb", type=float, default=0.0, help="measured language val_bpb of this ckpt")
    ap.add_argument("--base_bpb", type=float, default=1.014, help="M2 base language val_bpb")
    ap.add_argument("--two_bpb", type=float, default=1.100, help="two-task (lang+2048) baseline val_bpb")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="", help="optional JSON output path")
    args = ap.parse_args()

    model, mcfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    tiles_fit, tiles_holdout = split_game_examples(load_set(args.tiles_dev), args.n_sft)
    tiles_ex, tiles_eval = encode(tok, tiles_fit), encode(tok, tiles_holdout)
    cube_fit, cube_holdout = split_game_examples(load_set(args.cube_dev), args.n_sft)
    cube_ex, cube_eval = encode(tok, cube_fit), encode(tok, cube_holdout)

    print(f"Computing Taylor/Fisher importance on {args.ckpt} ...")
    s_lang, l_lang = lang_sensitivity(model, args.lang_dir, args.n_lang_seqs, args.seq_len, args.fisher_batch, args.device)
    s_tiles, l_tiles = sft_sensitivity(model, tiles_ex, args.n_sft, args.fisher_batch, pad, args.device)
    s_cube, l_cube = sft_sensitivity(model, cube_ex, args.n_sft, args.fisher_batch, pad, args.device)
    print(f"Baseline dev losses: lang={l_lang:.4f} | tiles={l_tiles:.4f} | cube={l_cube:.5f}")

    # 1. Block-parameter level Venn (all blocks.* weights)
    block_names = [n for n, _ in model.named_parameters() if n.startswith("blocks.")]
    flat = lambda d: torch.cat([d[n].flatten() for n in block_names])
    fl, ft, fc = flat(s_lang), flat(s_tiles), flat(s_cube)
    ml_p = top_energy_mask(fl, args.energy)
    mt_p = top_energy_mask(ft, args.energy)
    mc_p = top_energy_mask(fc, args.energy)
    param_venn = venn_stats(ml_p, mt_p, mc_p)
    print_venn(f"Block parameters @ {int(100*args.energy)}% Fisher energy", param_venn)

    # 2. Structural unit level (Heads + MLP neurons)
    hl, ml_u, lay_l = extract_unit_scores(s_lang, mcfg)
    ht, mt_u, lay_t = extract_unit_scores(s_tiles, mcfg)
    hc, mc_u, lay_c = extract_unit_scores(s_cube, mcfg)

    head_venn = venn_stats(top_energy_mask(hl, args.energy), top_energy_mask(ht, args.energy), top_energy_mask(hc, args.energy))
    mlp_venn = venn_stats(top_energy_mask(ml_u, args.energy), top_energy_mask(mt_u, args.energy), top_energy_mask(mc_u, args.energy))
    print_venn(f"Attention heads @ {int(100*args.energy)}% Fisher energy", head_venn)
    print_venn(f"MLP neurons @ {int(100*args.energy)}% Fisher energy", mlp_venn)

    print("\n--- Cosine similarity of Fisher profiles ---")
    print(f"  Heads  : L-T {cosine_sim(hl, ht):.3f} | L-C {cosine_sim(hl, hc):.3f} | T-C {cosine_sim(ht, hc):.3f}")
    print(f"  MLP    : L-T {cosine_sim(ml_u, mt_u):.3f} | L-C {cosine_sim(ml_u, mc_u):.3f} | T-C {cosine_sim(mt_u, mc_u):.3f}")

    print("\n--- Per-layer Fisher energy share (%) ---")
    sl, st, sc = sum(lay_l), sum(lay_t), sum(lay_c)
    for i in range(mcfg.n_layer):
        print(f"  L{i:02d}: Lang {100*lay_l[i]/sl:5.1f}% | 2048 {100*lay_t[i]/st:5.1f}% | Cube {100*lay_c[i]/sc:5.1f}%")

    # 3. Live pruning verification (zero out unused / task-exclusive block params and re-eval)
    lang_batches = pruning_language_batches(args.lang_dir, args.n_lang_seqs, args.seq_len, args.device)
    orig_state = copy.deepcopy({n: model.state_dict()[n] for n in block_names})
    base_eval = eval_three_losses(model, lang_batches, tiles_eval, cube_eval, pad, args.micro_batch, args.device)

    def zero_and_eval(zero_mask: torch.Tensor):
        offset = 0
        with torch.no_grad():
            for n in block_names:
                p = model.get_parameter(n)
                sz = p.numel()
                p.copy_(orig_state[n])
                p[zero_mask[offset : offset + sz].view_as(p)] = 0.0
                offset += sz
        return eval_three_losses(model, lang_batches, tiles_eval, cube_eval, pad, args.micro_batch, args.device)

    def test_prune(label: str, zero_mask: torch.Tensor):
        res = zero_and_eval(zero_mask)
        controls, mean_control = evaluate_random_controls(zero_mask, zero_and_eval)
        frac = 100.0 * zero_mask.sum().item() / zero_mask.numel()
        d = lambda r, k: r[k] - base_eval[k]
        for tag, r in ((label, res), ("random mean", mean_control)):
            print(
                f"  Zero {tag:12s} ({frac:5.1f}%): dloss lang {d(r, 'lang'):+.3f} | 2048 {d(r, 'tiles'):+.3f} | "
                f"cube {d(r, 'cube'):+.4f} || EM 2048 {100*r['tiles_em']:5.1f}% | cube {100*r['cube_em']:5.1f}%"
            )
        return {"masked": res, "random_control": controls[0], "random_controls": controls, "random_mean": mean_control}

    print(f"\n--- Live pruning verification (base EM 2048 {100*base_eval['tiles_em']:.1f}% | "
          f"cube {100*base_eval['cube_em']:.1f}%) ---")
    prune_results = {
        "base": base_eval,
        "unused": test_prune("unused", ~ml_p & ~mt_p & ~mc_p),
        "cube_only": test_prune("cube_only", ~ml_p & ~mt_p & mc_p),
        "tiles_only": test_prune("tiles_only", ~ml_p & mt_p & ~mc_p),
        "lang_only": test_prune("lang_only", ml_p & ~mt_p & ~mc_p),
    }

    # 4. Scaling-law equivalent parameter cost
    sc_out = None
    if args.val_bpb > 0:
        sc_out = scaling_law_cost(args.base_bpb, args.two_bpb if args.two_bpb > 0 else None, args.val_bpb)
        print(f"\n--- Scaling-law language opportunity cost, UPPER BOUND (base {args.base_bpb} -> two {args.two_bpb} -> "
              f"tri {args.val_bpb}; the 2-task rise is mostly a one-off SFT tax, compare rows only) ---")
        for k, v in sc_out.items():
            print(
                f"  {k}: 2-task cost {v.get('two_task_cost_pct', 0):.1f}% | "
                f"3-task cost {v['tri_task_cost_pct']:.1f}% (extra from cube: {v.get('extra_cube_cost_pct', 0):+.1f}%)"
            )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "ckpt": args.ckpt,
                    "energy": args.energy,
                    "param_venn": param_venn,
                    "head_venn": head_venn,
                    "mlp_venn": mlp_venn,
                    "prune_results": prune_results,
                    "scaling_law": sc_out,
                },
                indent=2,
            )
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
