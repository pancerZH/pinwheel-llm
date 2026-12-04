"""Quantify how a multi-task 50M checkpoint shares capacity across language and its games (stages 9-10).

Generalizes capacity_map.py to language + 2048, CFOP cube, Minesweeper and, with --othello_dev, Othello:
  1. First-order Taylor / Fisher sensitivity I = E[(g * w)^2] across block params (45.5M), 100 attention heads,
     17,280 SwiGLU MLP neurons, and 10 layers (exclusive %, shared %, unused %, pairwise cosine matrix).
  2. Live surgical pruning verification: zeroes unused / each task's exclusive block parameters and re-measures
     every dev loss and the SFT tasks' teacher-forced exact match, on held-out games and text, alongside three same-size random controls.
  3. Module composition: where each task's Fisher energy and masks sit, attention vs FFN and, within attention,
     Q+K (where to look) vs V+O (what to read out).
  4. Gradient conflict: cosine between the tasks' mean training-set gradients (negative = they pull the shared
     weights apart), overall, per module and per layer, with each task's split-half reliability (even vs odd batches).
     At the end of joint training the weighted task gradients nearly cancel, so what is left is the tug of war.
  5. Scaling-law language opportunity cost as tasks are added (--bpb_curve: val_bpb of the base and of each
     checkpoint with one more task, ending with this one): an UPPER BOUND (it counts the one-off SFT optimisation
     tax as lost capacity too); only the differences between task counts are meaningful.
See capacity_map.py for the caveats (per-example Fisher with --fisher_batch 1; near-zero-loss tasks).

    uv run python scripts/capacity_map4.py ckpt/9c-quad-fresh.pt --bpb_curve 1.014,1.117,1.122,1.1277
    uv run python scripts/capacity_map4.py ckpt/10b-quint-canon.pt --othello_dev othello-canon-dev \
        --bpb_curve 1.014,1.117,1.122,1.1277,1.138
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import itertools

import torch

from pinwheel.qa import iter_set, load_set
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

GAMES = {"tiles": "2048", "cube": "Cube", "mines": "Mines", "othello": "Othello"}
DEV_SETS = {"tiles": "tiles-dev-after", "cube": "cube8-dev", "mines": "mines-dev", "othello": "othello-canon-dev"}
TRAIN_SETS = {"tiles": "tiles-train-fresh-after", "cube": "cube8-train-300k", "mines": "mines-train-160k",
              "othello": "othello-canon-train-60k"}
LABELS = {"lang": "Lang", **GAMES}
TASKS: tuple[str, ...] = ()  # "lang" then the games in use, set in main()


def venn(masks: dict[str, torch.Tensor]) -> dict:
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
        "shared": {k: pct(cnt == k) for k in range(2, len(TASKS) + 1)},
        "unused": pct(cnt == 0),
        "jaccard": jaccard,
    }


MODULES = {"Q": "attn.wq.", "K": "attn.wk.", "V": "attn.wv.", "O": "attn.wo.", "FFN": "mlp.w_"}


def module_of(name: str) -> str:
    return next((m for m, key in MODULES.items() if key in name), "norm")


def split_shares(by_module: dict[str, float]) -> dict:
    """Attention % of attention + FFN, and Q+K % of attention."""
    attn = sum(by_module[m] for m in "QKVO")
    return {"attn": 100.0 * attn / max(1e-30, attn + by_module["FFN"]),
            "qk": 100.0 * (by_module["Q"] + by_module["K"]) / max(1e-30, attn)}


def fmt_shares(sh: dict) -> str:
    return f"attn {sh['attn']:5.1f}% (QK {sh['qk']:5.1f}%)"


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def per_task(values: dict, fmt: str = "5.1f", suffix: str = "%") -> str:
    return " | ".join(f"{LABELS[t]} {values[t]:{fmt}}{suffix}" for t in TASKS)


def print_venn(title: str, st: dict):
    print(f"\n--- {title} (N={st['total_units']:,}) ---")
    print(f"  Marginal active : {per_task(st['marginal'])}")
    print(f"  Exclusive       : {per_task(st['exclusive'])}")
    shared = " | ".join(f"{'All' if k == len(TASKS) else k}-way {v:5.1f}%" for k, v in st["shared"].items())
    print(f"  Shared          : {shared} | Unused {st['unused']:5.1f}%")
    print("  Jaccard         : " + " | ".join(f"{k} {v:.3f}" for k, v in st["jaccard"].items()))


@torch.no_grad()
def eval_losses(model, lang_batches, sft_map: dict[str, list], pad: int, micro_batch: int, device: str):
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
    global TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--tiles_dev", default="tiles-dev-after")
    ap.add_argument("--cube_dev", default="cube8-dev")
    ap.add_argument("--mines_dev", default="mines-dev")
    ap.add_argument("--othello_dev", default="", help="also map Othello, e.g. othello-canon-dev")
    ap.add_argument("--n_sft", type=int, default=512)
    ap.add_argument("--n_lang_seqs", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--fisher_batch", type=int, default=1, help="examples per gradient in the sensitivity pass")
    ap.add_argument("--energy", type=float, default=0.90)
    ap.add_argument("--grad_n", type=int, default=32768, help="training examples per game for the mean gradients")
    ap.add_argument("--grad_lang_seqs", type=int, default=1024, help="language windows for the mean gradient")
    ap.add_argument("--bpb_curve", default="",
                    help="comma-separated val_bpb of the base, then of the 1-task, 2-task, ... checkpoints, ending with this one")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev_sets = {"tiles": args.tiles_dev, "cube": args.cube_dev, "mines": args.mines_dev, "othello": args.othello_dev}
    games = [g for g in GAMES if dev_sets[g]]
    TASKS = ("lang", *games)
    n_tasks = len(TASKS)

    model, mcfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    fit_ex, eval_ex = {}, {}
    for g in games:
        fit, holdout = split_game_examples(load_set(dev_sets[g]), args.n_sft)
        fit_ex[g], eval_ex[g] = encode(tok, fit), encode(tok, holdout)

    print(f"Computing {n_tasks}-task Taylor/Fisher importance on {args.ckpt} ...")
    s_map = {}
    l_map = {}
    fb = args.fisher_batch
    s_map["lang"], l_map["lang"] = _lang_sensitivity(model, args.lang_dir, args.n_lang_seqs, args.seq_len, fb, args.device)
    for g in games:
        s_map[g], l_map[g] = _sft_sensitivity(model, fit_ex[g], args.n_sft, fb, pad, args.device)
    print("Baseline dev losses: " + " | ".join(f"{t}={l_map[t]:.5f}" for t in TASKS))

    block_names = [n for n, _ in model.named_parameters() if n.startswith("blocks.")]
    p_masks = {t: top_energy_mask(torch.cat([s_map[t][n].flatten() for n in block_names]), args.energy) for t in TASKS}
    param_venn = venn(p_masks)
    print_venn(f"Block parameters @ {int(100*args.energy)}% Fisher energy", param_venn)

    heads, mlps, layers = {}, {}, {}
    for t in TASKS:
        heads[t], mlps[t], layers[t] = extract_unit_scores(s_map[t], mcfg)

    head_venn = venn({t: top_energy_mask(heads[t], args.energy) for t in TASKS})
    mlp_venn = venn({t: top_energy_mask(mlps[t], args.energy) for t in TASKS})
    print_venn(f"Attention heads @ {int(100*args.energy)}% Fisher energy", head_venn)
    print_venn(f"MLP neurons @ {int(100*args.energy)}% Fisher energy", mlp_venn)

    print(f"\n--- {n_tasks}x{n_tasks} Cosine similarity of Fisher profiles (Heads / MLP) ---")
    cos_h, cos_m = {}, {}
    for i, a in enumerate(TASKS):
        for b in TASKS[i + 1 :]:
            ch, cm = cosine_sim(heads[a], heads[b]), cosine_sim(mlps[a], mlps[b])
            cos_h[f"{a}_{b}"], cos_m[f"{a}_{b}"] = ch, cm
            print(f"  {a:7s} vs {b:7s}: Heads {ch:.3f} | MLP {cm:.3f}")

    print("\n--- Per-layer Fisher energy share (%) ---")
    totals = {t: sum(layers[t]) for t in TASKS}
    per_layer = []
    for i in range(mcfg.n_layer):
        row = {t: 100.0 * layers[t][i] / totals[t] for t in TASKS}
        per_layer.append(row)
        print(f"  L{i:02d}: {per_task(row)}")

    # Module composition: Fisher energy, and parameter counts inside the masks
    modules = [module_of(n) for n in block_names]
    sizes = [model.get_parameter(n).numel() for n in block_names]
    mod_names = [*MODULES, "norm"]
    gid = torch.cat([torch.full((sz,), mod_names.index(m), device=args.device) for m, sz in zip(modules, sizes)])

    def mask_shares(mask: torch.Tensor) -> dict:
        counts = torch.bincount(gid[mask], minlength=len(mod_names)).tolist()
        return split_shares(dict(zip(mod_names, counts)))

    every = split_shares({m: float(sum(sz for mm, sz in zip(modules, sizes) if mm == m)) for m in mod_names})
    energy_sh = {t: split_shares({m: sum(s_map[t][n].sum().item() for n, mm in zip(block_names, modules) if mm == m)
                                  for m in mod_names}) for t in TASKS}
    exclusive_masks = {}
    for t in TASKS:
        others = torch.zeros_like(p_masks[t])
        for o in TASKS:
            if o != t:
                others |= p_masks[o]
        exclusive_masks[t] = p_masks[t] & ~others
    all_way = torch.ones_like(p_masks["lang"])
    for t in TASKS:
        all_way &= p_masks[t]
    composition = {
        "all_params": every,
        "energy": energy_sh,
        "marginal": {t: mask_shares(p_masks[t]) for t in TASKS},
        "exclusive": {t: mask_shares(exclusive_masks[t]) for t in TASKS},
        "all_way": mask_shares(all_way),
    }
    print(f"\n--- Module composition: attention % of attention+FFN, (Q+K % of attention) ---")
    print(f"  All block params : {fmt_shares(every)}")
    print(f"  All-way shared   : {fmt_shares(composition['all_way'])}")
    for t in TASKS:
        print(f"  {LABELS[t]:8s} energy {fmt_shares(energy_sh[t])} | marginal mask {fmt_shares(composition['marginal'][t])}"
              f" | exclusive mask {fmt_shares(composition['exclusive'][t])}")

    # Gradient conflict between the tasks' mean gradients
    def flat(d: dict, names) -> torch.Tensor:
        return torch.cat([d[n].flatten() for n in names])

    print(f"\nMean gradients: {args.grad_n} training examples per game, {args.grad_lang_seqs} language windows ...")
    halves = {t: ({}, {}) for t in TASKS}
    _lang_sensitivity(model, args.lang_dir, args.grad_lang_seqs, args.seq_len, 16, args.device, halves["lang"])
    for g in games:
        ex = encode(tok, itertools.islice(iter_set(TRAIN_SETS[g]), args.grad_n))
        _sft_sensitivity(model, ex, len(ex), args.micro_batch, pad, args.device, halves[g])
    grad = {t: {n: halves[t][0][n] + halves[t][1][n] for n in block_names} for t in TASKS}
    reliability = {t: cos(flat(halves[t][0], block_names), flat(halves[t][1], block_names)) for t in TASKS}
    print("\n--- Gradient conflict: cosine of mean gradients over block params (negative = conflict) ---")
    print("  split-half reliability (even vs odd batches): " + " | ".join(f"{LABELS[t]} {r:+.3f}" for t, r in reliability.items()))
    groups = {"all": block_names, **{m: [n for n, mm in zip(block_names, modules) if mm == m] for m in MODULES}}
    groups.update({f"L{i:02d}": [n for n in block_names if n.startswith(f"blocks.{i}.")] for i in range(mcfg.n_layer)})
    grad_cos = {}
    for i, a in enumerate(TASKS):
        for b in TASKS[i + 1 :]:
            grad_cos[f"{a}_{b}"] = {k: cos(flat(grad[a], names), flat(grad[b], names)) for k, names in groups.items()}
    for key, row in grad_cos.items():
        layers_s = " ".join(f"{row[f'L{i:02d}']:+.2f}" for i in range(mcfg.n_layer))
        print(f"  {key:15s}: all {row['all']:+.3f} | " + " ".join(f"{m} {row[m]:+.3f}" for m in MODULES)
              + f" | layers {layers_s}")

    # Live surgical pruning
    lang_batches = pruning_language_batches(args.lang_dir, args.n_lang_seqs, args.seq_len, args.device)
    orig_state = copy.deepcopy({n: model.state_dict()[n] for n in block_names})
    base_eval = eval_losses(model, lang_batches, eval_ex, pad, args.micro_batch, args.device)

    def zero_and_eval(zero_mask: torch.Tensor):
        offset = 0
        with torch.no_grad():
            for n in block_names:
                p = model.get_parameter(n)
                sz = p.numel()
                p.copy_(orig_state[n])
                p[zero_mask[offset : offset + sz].view_as(p)] = 0.0
                offset += sz
        return eval_losses(model, lang_batches, eval_ex, pad, args.micro_batch, args.device)

    def test_prune(label: str, zero_mask: torch.Tensor):
        res = zero_and_eval(zero_mask)
        controls, mean_control = evaluate_random_controls(zero_mask, zero_and_eval)
        frac = 100.0 * zero_mask.sum().item() / zero_mask.numel()
        for tag, r in ((label, res), ("random mean", mean_control)):
            dloss = " | ".join(f"{LABELS[t]} {r[t] - base_eval[t]:+.4f}" for t in TASKS)
            em = " | ".join(f"{LABELS[g]} {100*r[g + '_em']:5.1f}%" for g in games)
            print(f"  Zero {tag:12s} ({frac:5.1f}%): dloss {dloss} || EM {em}")
        return {"masked": res, "random_control": controls[0], "random_controls": controls, "random_mean": mean_control}

    print("\n--- Live surgical pruning verification (delta dev loss, teacher-forced EM; base EM "
          + " | ".join(f"{g} {100*base_eval[g + '_em']:.1f}%" for g in games) + ") ---")
    prune_results = {"base": base_eval}
    any_active = torch.zeros_like(p_masks["lang"])
    for t in TASKS:
        any_active |= p_masks[t]
    prune_results["unused"] = test_prune("unused", ~any_active)
    for t in TASKS:
        prune_results[f"{t}_only"] = test_prune(f"{t}_only", exclusive_masks[t])

    sc_out = None
    if args.bpb_curve:
        curve = [float(x) for x in args.bpb_curve.split(",")]
        base = curve[0]
        sc_out = {}
        print(f"\n--- Scaling-law language opportunity cost, UPPER BOUND ({' -> '.join(map(str, curve))}; "
              "compare steps only) ---")
        for label, alpha in (("upper_joint_0.1024", 0.1024), ("upper_pure_N_0.061", 0.061)):
            costs = [100.0 * (1.0 - (bpb / base) ** (-1.0 / alpha)) for bpb in curve[1:]]
            sc_out[label] = {f"{k + 2}task": c for k, c in enumerate(costs)}
            steps = [f"{k + 2}-task {c:5.1f}%" + (f" ({c - costs[k - 1]:+.1f}%)" if k else "") for k, c in enumerate(costs)]
            print(f"  {label:16s}: " + " -> ".join(steps))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "ckpt": args.ckpt,
                    "tasks": TASKS,
                    "param_venn": param_venn,
                    "head_venn": head_venn,
                    "mlp_venn": mlp_venn,
                    "cos_heads": cos_h,
                    "cos_mlp": cos_m,
                    "per_layer": per_layer,
                    "composition": composition,
                    "grad_reliability": reliability,
                    "grad_cos": grad_cos,
                    "prune_results": prune_results,
                    "scaling_law": sc_out,
                },
                indent=2,
            )
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
