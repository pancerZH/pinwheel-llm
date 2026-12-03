"""Quantify how a 4-task 50M checkpoint shares capacity across language, 2048, CFOP cube, and Minesweeper (stage 9).

Generalizes capacity_map.py to 4 tasks:
  1. First-order Taylor / Fisher sensitivity I = E[(g * w)^2] across block params (45.5M), 100 attention heads,
     17,280 SwiGLU MLP neurons, and 10 layers (exclusive %, shared %, unused %, 4x4 cosine matrix).
  2. Live surgical pruning verification: zeroes unused / each task's exclusive block parameters and re-measures
     all 4 dev losses and the SFT tasks' teacher-forced exact match, on held-out games and text, alongside three same-size random controls.
  3. Scaling-law language opportunity cost across 1 -> 2 -> 3 -> 4 tasks: an UPPER BOUND (it counts the one-off SFT
     optimisation tax as lost capacity too); only the differences between task counts are meaningful.
See capacity_map.py for the caveats (per-example Fisher with --fisher_batch 1; near-zero-loss tasks).

    uv run python scripts/capacity_map4.py ckpt/9c-quad-fresh.pt --val_bpb 1.13
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from pinwheel.qa import load_set
from pinwheel.sft import encode
from capacity_map import (
    _lang_sensitivity,
    _sft_sensitivity,
    cosine_sim,
    extract_unit_scores,
    load_ckpt,
    evaluate_random_controls,
    pruning_language_batches,
    split_game_examples,
    sft_eval,
    top_energy_mask,
)

TASKS = ("lang", "tiles", "cube", "mines")


def venn4(masks: dict[str, torch.Tensor]) -> dict:
    n = next(iter(masks.values())).numel()
    pct = lambda m: 100.0 * m.sum().item() / n
    cnt = sum(masks[t].int() for t in TASKS)
    exclusive = {}
    for t in TASKS:
        others = torch.zeros_like(masks[t])
        for o in TASKS:
            if o != t:
                others |= masks[o]
        exclusive[t] = pct(masks[t] & ~others)
    jaccard = {}
    for i, a in enumerate(TASKS):
        for b in TASKS[i + 1 :]:
            jaccard[f"{a}_{b}"] = (masks[a] & masks[b]).sum().item() / max(1, (masks[a] | masks[b]).sum().item())
    return {
        "total_units": n,
        "marginal": {t: pct(masks[t]) for t in TASKS},
        "exclusive": exclusive,
        "shared_2": pct(cnt == 2),
        "shared_3": pct(cnt == 3),
        "shared_all4": pct(cnt == 4),
        "unused": pct(cnt == 0),
        "jaccard": jaccard,
    }


def print_venn4(title: str, st: dict):
    m, ex = st["marginal"], st["exclusive"]
    print(f"\n--- {title} (N={st['total_units']:,}) ---")
    print(f"  Marginal active : Lang {m['lang']:5.1f}% | 2048 {m['tiles']:5.1f}% | Cube {m['cube']:5.1f}% | Mines {m['mines']:5.1f}%")
    print(f"  Exclusive       : Lang {ex['lang']:5.1f}% | 2048 {ex['tiles']:5.1f}% | Cube {ex['cube']:5.1f}% | Mines {ex['mines']:5.1f}%")
    print(f"  Shared          : 2-way {st['shared_2']:5.1f}% | 3-way {st['shared_3']:5.1f}% | All-4 {st['shared_all4']:5.1f}% | Unused {st['unused']:5.1f}%")
    print("  Jaccard         : " + " | ".join(f"{k} {v:.3f}" for k, v in st["jaccard"].items()))


@torch.no_grad()
def eval_four_losses(model, lang_batches, sft_map: dict[str, list], pad: int, micro_batch: int, device: str):
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    ll = 0.0
    for x, y in lang_batches:
        with autocast:
            ll += model(x, y).item()
    out = {"lang": ll / len(lang_batches)}
    for name, ex in sft_map.items():
        out[name], out[f"{name}_em"] = sft_eval(model, ex, pad, micro_batch, device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--tiles_dev", default="tiles-dev-after")
    ap.add_argument("--cube_dev", default="cube8-dev")
    ap.add_argument("--mines_dev", default="mines-dev")
    ap.add_argument("--n_sft", type=int, default=512)
    ap.add_argument("--n_lang_seqs", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--fisher_batch", type=int, default=1, help="examples per gradient in the sensitivity pass")
    ap.add_argument("--energy", type=float, default=0.90)
    ap.add_argument("--val_bpb", type=float, default=0.0)
    ap.add_argument("--base_bpb", type=float, default=1.014)
    ap.add_argument("--two_bpb", type=float, default=1.117)
    ap.add_argument("--tri_bpb", type=float, default=1.122)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, mcfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    tiles_fit, tiles_holdout = split_game_examples(load_set(args.tiles_dev), args.n_sft)
    tiles_ex, tiles_eval = encode(tok, tiles_fit), encode(tok, tiles_holdout)
    cube_fit, cube_holdout = split_game_examples(load_set(args.cube_dev), args.n_sft)
    cube_ex, cube_eval = encode(tok, cube_fit), encode(tok, cube_holdout)
    mines_fit, mines_holdout = split_game_examples(load_set(args.mines_dev), args.n_sft)
    mines_ex, mines_eval = encode(tok, mines_fit), encode(tok, mines_holdout)

    print(f"Computing 4-task Taylor/Fisher importance on {args.ckpt} ...")
    s_map = {}
    l_map = {}
    fb = args.fisher_batch
    s_map["lang"], l_map["lang"] = _lang_sensitivity(model, args.lang_dir, args.n_lang_seqs, args.seq_len, fb, args.device)
    for t, ex in (("tiles", tiles_ex), ("cube", cube_ex), ("mines", mines_ex)):
        s_map[t], l_map[t] = _sft_sensitivity(model, ex, args.n_sft, fb, pad, args.device)
    print(f"Baseline dev losses: lang={l_map['lang']:.4f} | tiles={l_map['tiles']:.4f} | cube={l_map['cube']:.5f} | mines={l_map['mines']:.5f}")

    block_names = [n for n, _ in model.named_parameters() if n.startswith("blocks.")]
    p_masks = {t: top_energy_mask(torch.cat([s_map[t][n].flatten() for n in block_names]), args.energy) for t in TASKS}
    param_venn = venn4(p_masks)
    print_venn4(f"Block parameters @ {int(100*args.energy)}% Fisher energy", param_venn)

    heads, mlps, layers = {}, {}, {}
    for t in TASKS:
        heads[t], mlps[t], layers[t] = extract_unit_scores(s_map[t], mcfg)

    head_venn = venn4({t: top_energy_mask(heads[t], args.energy) for t in TASKS})
    mlp_venn = venn4({t: top_energy_mask(mlps[t], args.energy) for t in TASKS})
    print_venn4(f"Attention heads @ {int(100*args.energy)}% Fisher energy", head_venn)
    print_venn4(f"MLP neurons @ {int(100*args.energy)}% Fisher energy", mlp_venn)

    print("\n--- 4x4 Cosine similarity of Fisher profiles (Heads / MLP) ---")
    cos_h, cos_m = {}, {}
    for i, a in enumerate(TASKS):
        for b in TASKS[i + 1 :]:
            ch, cm = cosine_sim(heads[a], heads[b]), cosine_sim(mlps[a], mlps[b])
            cos_h[f"{a}_{b}"], cos_m[f"{a}_{b}"] = ch, cm
            print(f"  {a:5s} vs {b:5s}: Heads {ch:.3f} | MLP {cm:.3f}")

    print("\n--- Per-layer Fisher energy share (%) ---")
    totals = {t: sum(layers[t]) for t in TASKS}
    per_layer = []
    for i in range(mcfg.n_layer):
        row = {t: 100.0 * layers[t][i] / totals[t] for t in TASKS}
        per_layer.append(row)
        print(f"  L{i:02d}: Lang {row['lang']:5.1f}% | 2048 {row['tiles']:5.1f}% | Cube {row['cube']:5.1f}% | Mines {row['mines']:5.1f}%")

    # Live surgical pruning
    lang_batches = pruning_language_batches(args.lang_dir, args.n_lang_seqs, args.seq_len, args.device)
    sft_eval_map = {"tiles": tiles_eval, "cube": cube_eval, "mines": mines_eval}
    orig_state = copy.deepcopy({n: model.state_dict()[n] for n in block_names})
    base_eval = eval_four_losses(model, lang_batches, sft_eval_map, pad, args.micro_batch, args.device)

    def zero_and_eval(zero_mask: torch.Tensor):
        offset = 0
        with torch.no_grad():
            for n in block_names:
                p = model.get_parameter(n)
                sz = p.numel()
                p.copy_(orig_state[n])
                p[zero_mask[offset : offset + sz].view_as(p)] = 0.0
                offset += sz
        return eval_four_losses(model, lang_batches, sft_eval_map, pad, args.micro_batch, args.device)

    def test_prune(label: str, zero_mask: torch.Tensor):
        res = zero_and_eval(zero_mask)
        controls, mean_control = evaluate_random_controls(zero_mask, zero_and_eval)
        frac = 100.0 * zero_mask.sum().item() / zero_mask.numel()
        for tag, r in ((label, res), ("random mean", mean_control)):
            d = {t: r[t] - base_eval[t] for t in TASKS}
            print(
                f"  Zero {tag:12s} ({frac:5.1f}%): dloss lang {d['lang']:+.3f} | 2048 {d['tiles']:+.3f} | "
                f"cube {d['cube']:+.4f} | mines {d['mines']:+.4f} || EM 2048 {100*r['tiles_em']:5.1f}% | "
                f"cube {100*r['cube_em']:5.1f}% | mines {100*r['mines_em']:5.1f}%"
            )
        return {"masked": res, "random_control": controls[0], "random_controls": controls, "random_mean": mean_control}

    print("\n--- Live surgical pruning verification (delta dev loss, teacher-forced EM; base EM "
          + " | ".join(f"{t} {100*base_eval[t + '_em']:.1f}%" for t in TASKS[1:]) + ") ---")
    prune_results = {"base": base_eval}
    any_active = p_masks["lang"] | p_masks["tiles"] | p_masks["cube"] | p_masks["mines"]
    prune_results["unused"] = test_prune("unused", ~any_active)
    for t in TASKS:
        others = torch.zeros_like(p_masks[t])
        for o in TASKS:
            if o != t:
                others |= p_masks[o]
        prune_results[f"{t}_only"] = test_prune(f"{t}_only", p_masks[t] & ~others)

    sc_out = None
    if args.val_bpb > 0:
        sc_out = {}
        print(f"\n--- Scaling-law language opportunity cost, UPPER BOUND ({args.base_bpb} -> {args.two_bpb} -> "
              f"{args.tri_bpb} -> {args.val_bpb}; compare steps only) ---")
        for label, alpha in (("upper_joint_0.1024", 0.1024), ("upper_pure_N_0.061", 0.061)):
            c2 = 100.0 * (1.0 - (args.two_bpb / args.base_bpb) ** (-1.0 / alpha))
            c3 = 100.0 * (1.0 - (args.tri_bpb / args.base_bpb) ** (-1.0 / alpha))
            c4 = 100.0 * (1.0 - (args.val_bpb / args.base_bpb) ** (-1.0 / alpha))
            sc_out[label] = {"2task": c2, "3task": c3, "4task": c4, "delta_cube": c3 - c2, "delta_mines": c4 - c3}
            print(f"  {label:16s}: 2-task {c2:5.1f}% -> 3-task {c3:5.1f}% ({c3-c2:+.1f}%) -> 4-task {c4:5.1f}% ({c4-c3:+.1f}%)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "ckpt": args.ckpt,
                    "param_venn": param_venn,
                    "head_venn": head_venn,
                    "mlp_venn": mlp_venn,
                    "cos_heads": cos_h,
                    "cos_mlp": cos_m,
                    "per_layer": per_layer,
                    "prune_results": prune_results,
                    "scaling_law": sc_out,
                },
                indent=2,
            )
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
