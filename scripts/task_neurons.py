"""Task-specific FFN neurons of a multi-task checkpoint (Leng & Xiong 2024, on pinwheel's language + games).

For each task: attribution of every SwiGLU neuron (sum of dL/dω·ω over the task's answer tokens, mean loss) on
training examples, its top k% (10%, the paper's value) by |attribution| as the task's neurons, and the neurons only
that task has. Validation, as in their Table 1: deactivate (zero) each task's neurons and measure every task on
held-out data, next to as many random neurons (3 draws). Also the Jaccard overlap between tasks' neurons (their
Eq. 13) and where in depth each task's neurons sit.

    uv run python scripts/task_neurons.py ckpt/10b-quint-canon.pt --out runs/interp/neurons-10b.json
"""

import argparse
import itertools
import json
from pathlib import Path

import torch

from capacity_map import load_ckpt, pruning_language_batches, sft_eval, split_game_examples
from capacity_map4 import GAMES, TRAIN_SETS
from pinwheel.data import TokenData
from pinwheel.neurons import attribution, deactivate, jaccard, random_like, top_fraction
from pinwheel.qa import iter_set, load_set
from pinwheel.sft import collate, encode

DEV_SETS = {"tiles": "tiles-dev-after", "cube": "cube8-dev", "mines": "mines-dev", "othello": "othello-canon-dev"}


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
    ap.add_argument("--n_fit", type=int, default=2048, help="training examples per game for the attribution")
    ap.add_argument("--n_lang", type=int, default=64, help="512-token language windows for the attribution")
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

    attr = {}
    batches = [(x, y) for x, y, _ in TokenData(args.lang_dir).val_batches(8, 512, args.n_lang * 512, args.device)]
    attr["lang"] = attribution(model, batches, autocast)
    lang_held = pruning_language_batches(args.lang_dir, args.n_lang, 512, args.device)
    held = {}
    for g in games:
        ex = encode(tok, itertools.islice(iter_set(TRAIN_SETS[g]), args.n_fit))
        batches = (collate(ex, list(range(i, min(i + args.micro_batch, len(ex)))), pad, args.device)
                   for i in range(0, len(ex), args.micro_batch))
        attr[g] = attribution(model, batches, autocast)
        held[g] = encode(tok, split_game_examples(load_set(DEV_SETS[g]), 0, args.n_eval)[1])
        print(f"attribution {g}: {len(ex)} examples", flush=True)

    masks = {t: top_fraction(attr[t].abs(), args.k) for t in tasks}
    exclusive = {t: masks[t] & ~torch.stack([masks[o] for o in tasks if o != t]).any(0) for t in tasks}

    print(f"\n{cfg.n_layer * cfg.d_ff:,} neurons; each task's top {100 * args.k:.0f}% = {int(masks['lang'].sum()):,}")
    print("Jaccard overlap of task neurons:")
    overlap = {f"{a}_{b}": jaccard(masks[a], masks[b]) for a, b in itertools.combinations(tasks, 2)}
    for a in tasks:
        print(f"  {a:8s}" + "".join(f"{(1.0 if a == b else overlap.get(f'{a}_{b}', overlap.get(f'{b}_{a}'))):8.3f}"
                                   for b in tasks))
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
            ctrl = []
            for seed in range(args.controls):
                with deactivate(model, random_like(mask, seed).to(args.device)):
                    ctrl.append(evaluate(model, lang_held, held, pad, args.micro_batch, args.device))
            rows[f"{label} random"] = {m: sum(c[m] for c in ctrl) / len(ctrl) for m in metrics}
            print(f"{label:24s}{fmt(rows[label])}\n{'  random x' + str(args.controls):24s}"
                  f"{fmt(rows[f'{label} random'])}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "ckpt": args.ckpt, "k": args.k, "overlap": overlap, "depth": depth,
            "exclusive": {t: int(exclusive[t].sum()) for t in tasks}, "eval": rows,
            "attribution": {t: attr[t].tolist() for t in tasks}}, indent=1))


if __name__ == "__main__":
    main()
