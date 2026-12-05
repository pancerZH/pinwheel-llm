"""How much a capacity map's Fisher footprints can be trusted (follow-up to capacity_map4.py).

1. Split-half reliability: each task's Fisher I = E[(g * w)^2] on two disjoint halves of its examples (games: even
   and odd rows of the same dev-set sample capacity_map4 uses; language: two runs of validation windows), and the
   overlap (Jaccard) of the two halves' 90%-energy masks, next to the overlap two random masks of those sizes have by
   chance. Also the overlap of the halves' exclusive masks (against the other tasks' whole-sample masks). A task whose
   halves disagree has a footprint made mostly of noise, whatever its size.
   Reported over all block parameters (as capacity_map4 counts them) and over the weight matrices alone: the
   RMSNorm gains are a tiny share of the parameters but hold most of the Fisher energy.
2. Pruning curve: zero the top x% of the weight matrices ranked by each task's Fisher (norm gains are never zeroed:
   one zeroed gain silences a channel and breaks every task, which says nothing about capacity) and measure every
   task's dev loss and teacher-forced exact match, next to random masks of the same size drawn from the matrices. A
   single 90%-energy mask is one point; the curve shows how fast each task's capability falls with what its own
   Fisher calls important, which can be compared between checkpoints.

    uv run python scripts/fisher_reliability.py ckpt/10e-quint-canon-120k.pt --out runs/capacity/10e-fisher-rel.json
"""

import argparse
import copy
import json
from pathlib import Path

import torch

from pinwheel.qa import load_set
from pinwheel.sft import encode
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.fisher import (DEV_SETS, LABELS, eval_losses, lang_sensitivity, pruning_language_batches,
                                    sft_sensitivity, split_game_examples, top_energy_mask)

TASKS = ("lang", "tiles", "cube", "mines", "othello")


def jaccard(a, b):
    return (a & b).sum().item() / max(1, (a | b).sum().item())


def chance_jaccard(p, q):
    """Expected Jaccard of independent random masks covering fractions p and q."""
    return p * q / (p + q - p * q)


def reliability(whole, half, sel, energy, what):
    """Split-half reliability of each task's energy mask over the parameters `sel` selects; prints a table."""
    w = {t: v[sel] for t, v in whole.items()}
    masks = {t: top_energy_mask(v, energy) for t, v in w.items()}
    n = sel.sum().item()
    pct = lambda m: 100 * m.sum().item() / n
    print(f"--- Split-half reliability of the {int(100 * energy)}%-energy masks ({n:,} {what}) ---")
    rel = {}
    for t in TASKS:
        h = [v[sel] for v in half[t]]
        h0, h1 = (top_energy_mask(v, energy) for v in h)
        others = torch.zeros_like(masks[t])
        for o in TASKS:
            if o != t:
                others |= masks[o]
        e0, e1 = h0 & ~others, h1 & ~others
        p0, p1 = h0.float().mean().item(), h1.float().mean().item()
        q0, q1 = e0.float().mean().item(), e1.float().mean().item()
        rel[t] = r = {"whole_pct": pct(masks[t]), "half_pct": [pct(h0), pct(h1)], "jaccard": jaccard(h0, h1),
                      "chance": chance_jaccard(p0, p1), "exclusive_pct": [pct(e0), pct(e1)],
                      "exclusive_jaccard": jaccard(e0, e1),
                      "exclusive_chance": chance_jaccard(q0, q1) if q0 and q1 else 0,
                      "fisher_cos": torch.nn.functional.cosine_similarity(h[0], h[1], dim=0).item()}
        print(f"  {LABELS[t]:8s} whole {r['whole_pct']:5.1f}% | halves {r['half_pct'][0]:5.1f}% {r['half_pct'][1]:5.1f}%"
              f" Jaccard {r['jaccard']:.3f} (chance {r['chance']:.3f}) | exclusive halves "
              f"{r['exclusive_pct'][0]:4.2f}% {r['exclusive_pct'][1]:4.2f}% Jaccard {r['exclusive_jaccard']:.3f} "
              f"(chance {r['exclusive_chance']:.3f}) | cosine of the halves' Fisher {r['fisher_cos']:.3f}", flush=True)
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--n_sft", type=int, default=512)
    ap.add_argument("--n_lang_seqs", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--energy", type=float, default=0.90)
    ap.add_argument("--fractions", default="0.01,0.03,0.1,0.3,1", help="percent of block parameters zeroed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    names = [n for n, _ in model.named_parameters() if n.startswith("blocks.")]
    flat = lambda s: torch.cat([s[n].flatten() for n in names])

    fit, held = {}, {}
    for g in TASKS[1:]:
        a, b = split_game_examples(load_set(DEV_SETS[g]), args.n_sft)  # the same split as capacity_map4
        fit[g], held[g] = [encode(tok, a[h::2]) for h in (0, 1)], encode(tok, b)
    half = {}
    n_half = args.n_lang_seqs // 2
    half["lang"] = [flat(lang_sensitivity(model, args.lang_dir, n_half, args.seq_len, 1, args.device,
                                          start_token=h * n_half * args.seq_len)[0]) for h in (0, 1)]
    for g in TASKS[1:]:
        half[g] = [flat(sft_sensitivity(model, ex, len(ex), 1, pad, args.device)[0]) for ex in fit[g]]
    whole = {t: (half[t][0] + half[t][1]) / 2 for t in TASKS}
    n = whole["lang"].numel()
    # Weight matrices; the rest are the RMSNorm gains (about 0.03% of the parameters), which hold half or more of
    # each task's Fisher energy: zeroing one silences a whole channel, whatever the task.
    matrix = torch.cat([torch.full((model.get_parameter(k).numel(),), model.get_parameter(k).ndim >= 2)
                        for k in names]).to(args.device)
    rel = {"all": reliability(whole, half, torch.ones_like(matrix), args.energy, "block parameters"),
           "matrices": reliability(whole, half, matrix, args.energy, "weight matrices, norm gains left out")}
    del half

    lang_batches = pruning_language_batches(args.lang_dir, args.n_lang_seqs, args.seq_len, args.device)
    orig = copy.deepcopy({k: model.state_dict()[k] for k in names})

    def zero_and_eval(mask):
        off = 0
        with torch.no_grad():
            for k in names:
                p = model.get_parameter(k)
                p.copy_(orig[k])
                p[mask[off:off + p.numel()].view_as(p)] = 0.0
                off += p.numel()
        return eval_losses(model, lang_batches, held, pad, args.micro_batch, args.device)

    base = zero_and_eval(torch.zeros(n, dtype=torch.bool, device=args.device))
    games = TASKS[1:]
    fmt = lambda r: (" | ".join(f"{LABELS[t]} {r[t] - base[t]:+7.3f}" for t in TASKS) + " || EM "
                     + " ".join(f"{LABELS[g]} {100 * r[g + '_em']:5.1f}%" for g in games))
    print("\n--- Pruning curve: zero the top x% of the weight matrices by one task's Fisher, norm gains kept (dloss ||"
          " teacher-forced EM;"
          " base EM " + " ".join(f"{LABELS[g]} {100 * base[g + '_em']:.1f}%" for g in games) + ") ---")
    curve = {"base": base}
    cand = matrix.nonzero().squeeze(1)
    for x in map(float, args.fractions.split(",")):
        k = int(len(cand) * x / 100)
        curve[x] = {}
        for t in TASKS:
            mask = torch.zeros(n, dtype=torch.bool, device=args.device)
            mask[cand[whole[t][cand].topk(k).indices]] = True
            curve[x][t] = zero_and_eval(mask)
            print(f"  {x:5g}% by {LABELS[t]:8s}: {fmt(curve[x][t])}", flush=True)
        controls = []
        for seed in range(3):
            g = torch.Generator().manual_seed(seed)
            mask = torch.zeros(n, dtype=torch.bool, device=args.device)
            mask[cand[torch.randperm(len(cand), generator=g)[:k].to(cand.device)]] = True
            controls.append(zero_and_eval(mask))
        curve[x]["random"] = {key: sum(c[key] for c in controls) / 3 for key in controls[0]}
        print(f"  {x:5g}% random     : {fmt(curve[x]['random'])}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "energy": args.energy, "reliability": rel,
                                              "curve": {str(k): v for k, v in curve.items()}}, indent=1))


if __name__ == "__main__":
    main()
