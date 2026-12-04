"""Single parameters that break the model? Follow-up to fisher_reliability.py, where the top-Fisher parameters were
almost all RMSNorm gains and zeroing 0.01% of the block parameters broke every task.

1. Massive activations (Sun et al. 2024): per layer, the largest |activation| in the residual stream after the block,
   its channel and token, against the median |activation|; and the largest input to the layer's w_down (the SwiGLU
   hidden), which with the massive output channel names a super-weight candidate W_down[channel, neuron] (Yu et al.
   2024). On language windows and on Othello prompts.
2. Exact single-parameter ablation: zero one parameter at a time and measure every task's dev loss change and
   teacher-forced exact match. Candidates: the top weight-matrix entries by each task's Fisher, the top norm gains,
   the super-weight candidates, and random matrix entries as the null.
3. The highest-frequency rotary pair: zero the q_norm and k_norm gains of dims 0 and 32 (one gain per dim, shared by
   a layer's heads) in layers 0 and 1, against other dim pairs as controls.

    uv run python scripts/super_weights.py ckpt/10e-quint-canon-120k.pt --out runs/capacity/10e-super-weights.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import (_lang_sensitivity, _sft_sensitivity, load_ckpt, pruning_language_batches,
                          split_game_examples)
from capacity_map4 import DEV_SETS, LABELS, eval_losses
from othello_probe import prompts
from pinwheel.qa import load_set
from pinwheel.sft import encode

GAMES = ("tiles", "cube", "mines", "othello")
TASKS = ("lang", *GAMES)
ROPE_PAIRS = ((0, 32), (8, 40), (16, 48), (31, 63))


@torch.no_grad()
def massive(model, x):
    """Per layer: (max |resid| after the block, its channel, its token position, median |resid|, the w_down input
    neuron with the largest |input| at that position)."""
    outs, hid, hooks = {}, {}, []
    for l, b in enumerate(model.blocks):
        hooks.append(b.register_forward_hook(lambda m, a, o, l=l: outs.__setitem__(l, o.float())))
        hooks.append(b.mlp.w_down.register_forward_pre_hook(lambda m, a, l=l: hid.__setitem__(l, a[0].float())))
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
    rows = []
    for l in range(len(model.blocks)):
        a = outs[l].abs()
        v, i = a.flatten().max(0)
        b, p, ch = torch.unravel_index(i, a.shape)
        neuron = hid[l][b, p].abs().argmax().item()
        rows.append({"layer": l, "max": v.item(), "channel": ch.item(), "pos": p.item(),
                     "median": a.median().item(), "neuron": neuron, "neuron_act": hid[l][b, p, neuron].item()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--n_sft", type=int, default=256, help="examples per game: half for Fisher, half for evaluation")
    ap.add_argument("--n_lang_seqs", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--top", type=int, default=10, help="candidates per task, and norm gains")
    ap.add_argument("--n_random", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    names = [n for n, _ in model.named_parameters() if n.startswith("blocks.")]
    params = {n: model.get_parameter(n) for n in names}
    lang_batches = pruning_language_batches(args.lang_dir, args.n_lang_seqs, args.seq_len, args.device)

    # 1. Massive activations.
    report = {"ckpt": args.ckpt, "massive": {}}
    oth = load_set(DEV_SETS["othello"])[:32]
    for src, x in (("language", lang_batches[0][0]), ("othello", prompts(tok, oth).to(args.device))):
        rows = massive(model, x)
        report["massive"][src] = rows
        print(f"--- Largest residual activation after each block, {src} ({tuple(x.shape)}) ---")
        for r in rows:
            print(f"  L{r['layer']}: |x| {r['max']:8.1f} at channel {r['channel']:3d}, token {r['pos']:3d}"
                  f" ({r['max'] / r['median']:7.0f}x the median {r['median']:.3f}); largest w_down input there:"
                  f" neuron {r['neuron']} ({r['neuron_act']:+.1f})", flush=True)

    # Fisher per task, on half of each dev sample; the other half is held out for evaluation.
    fisher, held = {}, {}
    for g in GAMES:
        a, b = split_game_examples(load_set(DEV_SETS[g]), args.n_sft)
        held[g] = encode(tok, b)
        s = _sft_sensitivity(model, encode(tok, a), len(a), 1, pad, args.device)[0]
        fisher[g] = torch.cat([s[n].flatten() for n in names])
    s = _lang_sensitivity(model, args.lang_dir, args.n_lang_seqs, args.seq_len, 1, args.device)[0]
    fisher["lang"] = torch.cat([s[n].flatten() for n in names])
    sizes = [params[n].numel() for n in names]
    starts = torch.tensor([0, *sizes]).cumsum(0)
    matrix = torch.cat([torch.full((params[n].numel(),), params[n].ndim >= 2) for n in names]).to(args.device)

    def locate(i):
        k = int(torch.searchsorted(starts, torch.tensor(i), right=True)) - 1
        return names[k], i - int(starts[k])

    cands = {}  # label -> list of (name, flat index)
    for t in TASKS:
        f = fisher[t].masked_fill(~matrix, -1)
        for i in f.topk(args.top).indices.tolist():
            cands.setdefault(f"top {LABELS[t]}", []).append(locate(i))
    share = sum(f / f.sum() for f in fisher.values())  # each task's Fisher as a share of its total, summed
    for i in share.masked_fill(matrix, -1).topk(args.top).indices.tolist():
        cands.setdefault("top norm gain", []).append(locate(i))
    seen = set()
    for src in report["massive"].values():
        for r in src:
            key = (f"blocks.{r['layer']}.mlp.w_down.weight", r["channel"] * cfg.d_ff + r["neuron"])
            if key not in seen:
                seen.add(key)
                cands.setdefault("super-weight candidate", []).append(key)
    g = torch.Generator().manual_seed(0)
    mat_idx = matrix.nonzero().squeeze(1)
    for i in mat_idx[torch.randperm(len(mat_idx), generator=g)[:args.n_random].to(mat_idx.device)].tolist():
        cands.setdefault("random", []).append(locate(i))

    def evaluate(edits):
        """Losses and EM with the given (name, flat index) entries zeroed; restores them afterwards."""
        saved = []
        with torch.no_grad():
            for n, i in edits:
                saved.append((n, i, params[n].view(-1)[i].item()))
                params[n].view(-1)[i] = 0.0
        try:
            return eval_losses(model, lang_batches, held, pad, args.micro_batch, args.device)
        finally:
            with torch.no_grad():
                for n, i, v in saved:
                    params[n].view(-1)[i] = v

    base = evaluate([])
    fmt = lambda r: (" ".join(f"{LABELS[t]} {r[t] - base[t]:+7.3f}" for t in TASKS) + " | EM "
                     + " ".join(f"{100 * (r[g + '_em'] - base[g + '_em']):+6.1f}" for g in GAMES))
    print("\n--- Zeroing one parameter: dloss per task | dEM in points (base EM "
          + " ".join(f"{LABELS[g]} {100 * base[g + '_em']:.1f}%" for g in GAMES) + ") ---")
    report["base"], report["single"] = base, []
    for label, items in cands.items():
        print(f" {label}:")
        for n, i in items:
            r = evaluate([(n, i)])
            value = params[n].view(-1)[i].item()
            report["single"].append({"group": label, "param": n, "index": i, "value": value, **r})
            where = f"{n.removeprefix('blocks.').removesuffix('.weight')}[{i}]"
            print(f"  {where:28s} w {value:+8.4f}: {fmt(r)}", flush=True)
    rnd = [s for s in report["single"] if s["group"] == "random"]
    worst = max(max(s[t] - base[t] for t in TASKS) for s in rnd)
    print(f"  (largest dloss among the {len(rnd)} random entries: {worst:+.4f})")

    # 3. Rotary pairs of the q/k norm gains.
    print("\n--- Zeroing the q_norm and k_norm gains of one rotary dim pair (dloss per task | dEM in points) ---")
    report["rope"] = {}
    for d in ROPE_PAIRS:
        for layers in ((0,), (1,), (0, 1)):
            edits = [(f"blocks.{l}.attn.{qk}_norm.weight", i) for l in layers for qk in "qk" for i in d]
            r = evaluate(edits)
            key = f"dims {d[0]}/{d[1]} layers {','.join(map(str, layers))}"
            report["rope"][key] = r
            print(f"  {key:22s}: {fmt(r)}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
