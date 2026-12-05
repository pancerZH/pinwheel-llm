"""Task-specific FFN neurons of a multi-task checkpoint (Leng & Xiong 2024, on pinwheel's language + games).

For each task: every SwiGLU neuron's relevance |ΔL|, the change of the task's mean loss over its answer tokens when
that neuron alone is zeroed (their Eq. 2), measured exactly on training examples; its top k% (10%, the paper's value)
as the task's neurons, and the neurons only that task has. Validation, as in their Table 1: deactivate (zero) each
task's neurons and measure every task on held-out data, next to as many random neurons (3 draws). Also the Jaccard
overlap between tasks' neurons (their Eq. 13) and where in depth each task's neurons sit.

The paper ranks by its first-order (Taylor) estimate (Eq. 3) instead. That estimate misses the neurons that matter most
when the loss is flat near the neuron's value and steep near 0 (pinwheel.neurons), so it is computed on the same
examples only to report how far it agrees: correlation with the exact ΔL over all neurons and the overlap of the two
top-k% sets. And the checks the paper lacks: the overlap of one task's neurons from two halves of its examples (the
most two tasks could overlap if they were one task; the relevance is measured on each half anyway) and the overlap
two random k% sets have by chance.

    uv run python scripts/task_neurons.py ckpt/10e-quint-canon-120k.pt --out runs/interp/neurons-10e.json
"""

import argparse
import itertools
import json
from pathlib import Path

import torch

from pinwheel.data import TokenData
from pinwheel.neurons import attribution, deactivate, exact_relevance, jaccard, random_like, top_fraction
from pinwheel.qa import iter_set, load_set
from pinwheel.sft import collate, encode
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.fisher import DEV_SETS, TRAIN_SETS, pruning_language_batches, sft_eval, split_game_examples

@torch.no_grad()
def evaluate(model, lang, held, pad, micro_batch, device):
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    with autocast:
        out = {"lang": sum(model(x, y).item() for x, y in lang) / len(lang)}
    for g, ex in held.items():
        out[g], out[f"{g}_em"] = sft_eval(model, ex, pad, micro_batch, device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--games", default="tiles,cube,mines,othello")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--n_fit", type=int, default=256, help="training examples per game for the relevance")
    ap.add_argument("--n_lang", type=int, default=16, help="512-token language windows for the relevance")
    ap.add_argument("--n_eval", type=int, default=512, help="held-out dev examples per game")
    ap.add_argument("--k", type=float, default=0.10)
    ap.add_argument("--controls", type=int, default=3)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    games = args.games.split(",")
    tasks = ["lang", *games]

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if args.device == "cuda"
                else torch.autocast("cpu", enabled=False))

    fit = {"lang": [(x, y) for x, y, _ in TokenData(args.lang_dir).val_batches(8, 512, args.n_lang * 512,
                                                                                args.device)]}
    lang_held = pruning_language_batches(args.lang_dir, args.n_lang, 512, args.device)
    held = {}
    for g in games:
        ex = encode(tok, itertools.islice(iter_set(TRAIN_SETS[g]), args.n_fit))
        fit[g] = [collate(ex, list(range(i, min(i + args.micro_batch, len(ex)))), pad, args.device)
                  for i in range(0, len(ex), args.micro_batch)]
        held[g] = encode(tok, split_game_examples(load_set(DEV_SETS[g]), 0, args.n_eval)[1])
    # Exact relevance on each half of the examples (fp32: one neuron moves the loss by about 1e-4, under bf16
    # rounding); the whole is their token-weighted mean.
    rel, halves, taylor = {}, {}, {}
    for t in tasks:
        parts = [fit[t][h::2] for h in (0, 1)]
        counts = [sum(int((y != -100).sum()) for _, y in part) for part in parts]
        if min(counts) == 0:
            raise SystemExit(f"{t}: too little data for two halves (language windows come 8 to a batch)")
        exact = [exact_relevance(model, part) for part in parts]
        rel[t] = (exact[0] * counts[0] + exact[1] * counts[1]) / sum(counts)
        halves[t] = [top_fraction(e.abs(), args.k) for e in exact]
        est = -attribution(model, fit[t])  # first-order ΔL of zeroing, on the same examples
        e, x = est.flatten(), rel[t].flatten().float()
        rank = lambda v: v.argsort().argsort().float()
        taylor[t] = {"pearson": torch.corrcoef(torch.stack([e, x]))[0, 1].item(),
                     "spearman_abs": torch.corrcoef(torch.stack([rank(e.abs()), rank(x.abs())]))[0, 1].item(),
                     "top_overlap": jaccard(top_fraction(e.abs(), args.k), top_fraction(x.abs(), args.k))}
        top = x.abs().argsort(descending=True)[:5]
        print(f"relevance {t}: {sum(counts):,} answer tokens; Taylor vs exact over all neurons: Pearson "
              f"{taylor[t]['pearson']:.3f}, Spearman of |.| {taylor[t]['spearman_abs']:.3f}, Jaccard of the top "
              f"{100 * args.k:.0f}% sets {taylor[t]['top_overlap']:.3f}; largest exact ΔL "
              + ", ".join(f"L{int(i) // cfg.d_ff}.{int(i) % cfg.d_ff} {x[i]:+.4f} (Taylor {e[i]:+.4f})" for i in top),
              flush=True)

    masks = {t: top_fraction(rel[t].abs(), args.k) for t in tasks}
    exclusive = {t: masks[t] & ~torch.stack([masks[o] for o in tasks if o != t]).any(0) for t in tasks}

    print(f"\n{cfg.n_layer * cfg.d_ff:,} neurons; each task's top {100 * args.k:.0f}% = {int(masks['lang'].sum()):,}")
    print("Jaccard overlap of task neurons:")
    overlap = {f"{a}_{b}": jaccard(masks[a], masks[b]) for a, b in itertools.combinations(tasks, 2)}
    for a in tasks:
        print(f"  {a:8s}" + "".join(f"{(1.0 if a == b else overlap.get(f'{a}_{b}', overlap.get(f'{b}_{a}'))):8.3f}"
                                   for b in tasks))
    split_half = {t: jaccard(*halves[t]) for t in tasks}
    chance = args.k / (2 - args.k)
    print(f"Read against: two random {100 * args.k:.0f}% sets overlap {chance:.3f} by chance; one task's neurons from "
          "two halves of its examples (the ceiling) " + " ".join(f"{t} {v:.3f}" for t, v in split_half.items()))
    print("Share of each task's neurons per layer (%):")
    depth = {t: (100 * masks[t].sum(1).float() / masks[t].sum()).tolist() for t in tasks}
    for layer in range(cfg.n_layer):
        print(f"  L{layer:02d} " + " ".join(f"{t} {depth[t][layer]:5.1f}" for t in tasks))
    print("Exclusive neurons: " + " | ".join(f"{t} {int(exclusive[t].sum()):,}" for t in tasks))

    base = evaluate(model, lang_held, held, pad, args.micro_batch, args.device)
    metrics = ["lang", *[m for g in games for m in (g, f"{g}_em")]]
    header = "".join(f"{m:>12s}" for m in metrics)
    print(f"\nHeld-out loss (and exact match) after zeroing neurons:\n{'':24s}{header}")
    fmt = lambda r: "".join(f"{r[m]:12.4f}" for m in metrics)
    print(f"{'none':24s}{fmt(base)}", flush=True)
    rows = {"none": base}
    for t in tasks:
        for label, mask in ((f"{t} top{100 * args.k:.0f}%", masks[t]), (f"{t} exclusive", exclusive[t])):
            with deactivate(model, mask.to(args.device)):
                rows[label] = evaluate(model, lang_held, held, pad, args.micro_batch, args.device)
            print(f"{label:24s}{fmt(rows[label])}")
            for control in ("random", "layer-matched random"):
                ctrl = []
                for seed in range(args.controls):
                    rnd = random_like(mask, seed, per_layer=control == "layer-matched random")
                    with deactivate(model, rnd.to(args.device)):
                        ctrl.append(evaluate(model, lang_held, held, pad, args.micro_batch, args.device))
                avg = {m: sum(c[m] for c in ctrl) / len(ctrl) for m in metrics}
                rows[f"{label} {control}"] = avg
                print(f"{control + ' x' + str(args.controls):24s}{fmt(avg)}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "ckpt": args.ckpt, "k": args.k, "overlap": overlap, "split_half": split_half, "chance": chance, "taylor": taylor,
            "depth": depth,
            "exclusive": {t: int(exclusive[t].sum()) for t in tasks}, "eval": rows,
            "relevance": {t: rel[t].tolist() for t in tasks}}, indent=1))


if __name__ == "__main__":
    main()
