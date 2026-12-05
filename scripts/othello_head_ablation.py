"""Which late heads does legal play depend on? Mean-ablating one head at the answer positions.

For each head of --layers, its output at the last position (the answer position on the column step, the column
token on the row step) is replaced by its mean there over the boards; measured on held-out boards: the probability
mass on legal squares, and on legal squares by where their legality is computed (only through lines running up or
left, i.e. on the cell's own token; only through lines running down or right, i.e. on the sealing disc), from 9
forward passes per board. Each head's mean is taken per step (the answer position, the column token); --step column
or row ablates at one step only. With --groups, each group of heads (e.g. "L9.6,L7.2;L9.5,L8.1") is ablated jointly instead.

    uv run python scripts/othello_head_ablation.py ckpt/10e-quint-canon-120k.pt --out runs/interp/head-ablation-10e.json
"""

import argparse
import json
import random
from pathlib import Path

import torch


from pinwheel.othello import legal_moves
from pinwheel.qa import iter_set
from pinwheel.interp.common import load_ckpt, prompts
from pinwheel.interp.hooks import mean_last, set_heads
from pinwheel.interp.othello import COLS, ROWS, VISIBLE, boards, cell_labels, square_lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n_boards", type=int, default=500)
    ap.add_argument("--layers", default="5,6,7,8,9")
    ap.add_argument("--groups", default="", help="semicolon-separated groups of heads to ablate together")
    ap.add_argument("--step", default="both", choices=("both", "column", "row"))
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    groups = [[tuple(map(int, hd[1:].split("."))) for hd in g.split(",")] for g in args.groups.split(";") if g]
    layers = sorted({l for g in groups for l, _ in g}) if groups else [int(l) for l in args.layers.split(",")]
    items = random.Random(7).sample(list(iter_set(args.set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    legal = torch.zeros(len(bb), 64, dtype=torch.bool)
    near = torch.zeros(len(bb), 64, dtype=torch.bool)  # legal only through lines to earlier tokens
    far = torch.zeros(len(bb), 64, dtype=torch.bool)  # legal only through lines to later tokens
    for i, (me, opp) in enumerate(bb):
        lm = legal_moves(me, opp)
        for s, _, leg in cell_labels(me, opp):
            if lm >> s & 1:
                legal[i, s] = True
                ks = [k for k in range(8) if leg[k]]
                near[i, s] = all(VISIBLE[k] for k in ks)
                far[i, s] = not any(VISIBLE[k] for k in ks)

    # Each head's mean output (the input of wo) at the last position, per step: the answer position (the prompt
    # alone, T0 tokens) and the column token (the prompt and one more token).
    T0 = x_all.size(1)
    with torch.no_grad(), mean_last(model, "z", layers) as means:
        for i in range(0, len(items), args.batch_size):
            square_lp(model, x_all[i:i + args.batch_size].to(args.device), col_ids, row_ids)
    steps = {"both": (0, 1), "column": (0,), "row": (1,)}[args.step]

    def measure(heads=()):
        with torch.no_grad(), set_heads(model, heads, lambda l, z: means[l, z.size(1)] if z.size(1) - T0 in steps
                                        else None):
            p = torch.cat([square_lp(model, x_all[i:i + args.batch_size].to(args.device), col_ids, row_ids).cpu()
                           for i in range(0, len(items), args.batch_size)]).exp()
        return {"legal": (p * legal).sum(1).mean().item(), "near": (p * near).sum(1).mean().item(),
                "far": (p * far).sum(1).mean().item()}

    base = measure()
    report = {"ckpt": args.ckpt, "base": base, "heads": {}}
    if groups:
        for g, spec in zip(groups, args.groups.split(";")):
            report["heads"][spec] = measure(g)
    else:
        for l in layers:
            for h in range(cfg.n_head):
                report["heads"][f"L{l}.{h}"] = measure([(l, h)])
    print(f"--- Probability mass on legal squares (all | legal only through lines to earlier tokens | only through"
          f" lines to later tokens); base {base['legal']:.3f} | {base['near']:.3f} | {base['far']:.3f}."
          f" Heads mean-ablated at the last position, largest drops ---")
    ranked = sorted(report["heads"].items(), key=lambda kv: kv[1]["legal"])
    for name, r in ranked[:15]:
        print(f"  {name:12s} {r['legal'] - base['legal']:+.3f} | {r['near'] - base['near']:+.3f} |"
              f" {r['far'] - base['far']:+.3f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
