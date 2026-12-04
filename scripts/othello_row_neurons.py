"""Which late MLP neurons at the column token turn "T is no longer legal" into the row step's drop, and what do they
write?

othello_seal_patch.py: the row step's change A -> B reaches the column token through the heads of layers 7-9 and is
turned into the answer by layer 9's MLP there (noising 0.52, denoising 0.79). Here, on the seal pairs (all
directions, 1-3 opponent discs):

1. Attribution patching of every neuron of layers 7-9 at the column token: (h_B - h_A) * d log P(row of T) / dh on
   A, mean over pairs; then exact patching (A's run with the top neurons set to B's values) for the top k jointly
   and for the top few alone, as a share of the drop.
2. What the top neurons write: each one's direct effect on the 8 row tokens (its w_down column through the final
   norm's gain and the unembedding, as a log-softmax over rows, centred), and its mean activation on A by T's row.
   A neuron that pushes one row and fires when T sits in that row is a row-specific "this row is legal" output.

    uv run python scripts/othello_row_neurons.py ckpt/10e-quint-canon-120k.pt --out runs/interp/row-neurons-10e.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_probe import COLS, ROWS
from othello_seal_patch import find_pairs, tokens
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--layers", default="7,8,9")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    for p in model.parameters():
        p.requires_grad_(False)
    layers = [int(l) for l in args.layers.split(",")]
    F = cfg.d_ff
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS], device=args.device)
    pairs = [q for n in (1, 2, 3) for q in find_pairs(iter_set(args.set), 400, n_opp=n)]
    t = torch.tensor([q["t"] for q in pairs])
    N = len(pairs)

    def run(x, rows, override=None, grad=False):
        """log P(row of T) (B,), the hidden of each layer at the last position (B, L, F), and its gradient.
        override: {layer: (neuron index tensor, values (B, k))} set at the last position."""
        hs, hooks = {}, []
        if grad:  # make the graph reach every layer's hidden: the embeddings require grad
            hooks.append(model.tok_emb.register_forward_hook(lambda m, a, o: o.requires_grad_()))
        for l in layers:
            def pre(m, a, l=l):
                h = a[0]
                if override and l in override:
                    idx, val = override[l]
                    h = h.clone()
                    h[:, -1, idx] = val
                if grad:
                    h.retain_grad()
                hs[l] = h
                return (h,)
            hooks.append(model.blocks[l].mlp.w_down.register_forward_pre_hook(pre))
        try:
            with torch.set_grad_enabled(grad):
                logits = model(x)[:, -1].float()
                lp = torch.log_softmax(logits, -1)[torch.arange(len(x)), row_ids[rows]]
                if grad:
                    lp.sum().backward()
        finally:
            for h in hooks:
                h.remove()
        h = torch.stack([hs[l][:, -1].detach() for l in layers], 1)
        g = torch.stack([hs[l].grad[:, -1] for l in layers], 1) if grad else None
        return lp.detach(), h, g, logits.detach()

    lpA, lpB, hA, hB, attr = [], [], [], [], []
    for i in range(0, N, args.batch_size):
        tt = t[i:i + args.batch_size]
        xa = tokens(tok, [q["A"] for q in pairs[i:i + args.batch_size]], col_ids, tt).to(args.device)
        xb = tokens(tok, [q["B"] for q in pairs[i:i + args.batch_size]], col_ids, tt).to(args.device)
        rows = (tt // 8).to(args.device)
        a, ha, ga, _ = run(xa, rows, grad=True)
        b, hb, _, _ = run(xb, rows)
        lpA.append(a.cpu()), lpB.append(b.cpu()), hA.append(ha.cpu()), hB.append(hb.cpu())
        attr.append(((hb - ha) * ga).cpu())
    lpA, lpB, hA, hB, attr = map(torch.cat, (lpA, lpB, hA, hB, attr))
    gap = (lpB - lpA).mean().item()
    mean_attr = attr.mean(0)  # (L, F)
    top = mean_attr.flatten().argsort()[:args.top]  # most negative: neurons whose change lowers log P(row of T)
    names = [f"L{layers[i // F]}.{i % F}" for i in top.tolist()]
    report = {"ckpt": args.ckpt, "pairs": N, "gap": gap, "attr_total": mean_attr.sum().item(), "top": []}
    print(f"{N} pairs; row step dlogP(row of T) A -> B {gap:+.2f}; attribution summed over all neurons of layers"
          f" {args.layers} {mean_attr.sum():+.2f}, per layer " + " ".join(f"L{l} {mean_attr[j].sum():+.2f}"
                                                                       for j, l in enumerate(layers)), flush=True)

    def exact(sel):
        out = []
        for i in range(0, N, args.batch_size):
            tt = t[i:i + args.batch_size]
            xa = tokens(tok, [q["A"] for q in pairs[i:i + args.batch_size]], col_ids, tt).to(args.device)
            ov = {}
            for j, l in enumerate(layers):
                idx = torch.tensor([k % F for k in sel if k // F == j], dtype=torch.long)
                if len(idx):
                    ov[l] = (idx.to(args.device), hB[i:i + args.batch_size, j][:, idx].to(args.device))
            out.append(run(xa, (tt // 8).to(args.device), override=ov)[0].cpu())
        return ((torch.cat(out) - lpA).mean() / (lpB - lpA).mean()).item()

    for k in (5, 10, 30):
        if k <= args.top:
            share = exact(top[:k].tolist())
            report[f"exact_top{k}"] = share
            print(f"  top {k:2d} neurons patched together (A <- B at the column token): {share:.2f} of the drop",
                  flush=True)
    # What each top neuron writes onto the row tokens, and how it fires by T's row.
    g = model.norm.weight.detach().float()
    E = model.tok_emb.weight.detach().float()[row_ids]  # (8, D)
    rowsA = t // 8
    print("\n--- Top neurons: mean attribution, exact share alone, direct effect on the row tokens (log-softmax over"
          " rows, centred; rows 1..8) and mean activation on A by T's row (1..8) ---")
    for rank, (i, name) in enumerate(zip(top.tolist(), names)):
        j, n = divmod(i, F)
        w = model.blocks[layers[j]].mlp.w_down.weight.detach().float()[:, n]  # (D,)
        dla = (E @ (g * w))
        dla = dla - dla.mean()
        act = [hA[rowsA == r, j, n].mean().item() if (rowsA == r).any() else float("nan") for r in range(8)]
        alone = exact([i]) if rank < 8 else None
        report["top"].append({"neuron": name, "attr": mean_attr.flatten()[i].item(), "alone": alone,
                              "row_dla": dla.tolist(), "act_by_T_row": act})
        print(f"  {name:8s} attr {mean_attr.flatten()[i]:+.3f}" + (f" alone {alone:.2f}" if alone is not None else "")
              + " | DLA " + " ".join(f"{v:+.1f}" for v in dla.tolist())
              + " | act " + " ".join(f"{v:+.1f}" for v in act), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
