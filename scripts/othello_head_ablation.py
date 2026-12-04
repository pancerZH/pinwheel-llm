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
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import VISIBLE, cell_labels
from othello_direction_ablation import square_lp
from othello_probe import COLS, ROWS, boards, prompts
from pinwheel.othello import legal_moves
from pinwheel.qa import iter_set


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
    d = cfg.d_model // cfg.n_head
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

    # Each head's mean output (the input of wo) at the last position, per step: index 0 the answer position (the
    # prompt alone), 1 the column token (the prompt and one more token).
    T0 = x_all.size(1)
    means, hooks = {l: torch.zeros(2, cfg.d_model, device=args.device) for l in layers}, []
    cnt = torch.zeros(2)
    for l in layers:
        hooks.append(model.blocks[l].attn.wo.register_forward_pre_hook(
            lambda m, a, l=l: (means[l][a[0].size(1) - T0].add_(a[0][:, -1].float().sum(0)), None)[1]))
    with torch.no_grad():
        for i in range(0, len(items), args.batch_size):
            x = x_all[i:i + args.batch_size].to(args.device)
            square_lp(model, x, col_ids, row_ids)
            cnt += torch.tensor([len(x), 8 * len(x)])
    for h in hooks:
        h.remove()
    means = {l: v / cnt[:, None].to(v.device) for l, v in means.items()}
    steps = {"both": (0, 1), "column": (0,), "row": (1,)}[args.step]

    def measure(heads=()):
        hks = []
        for l in sorted({l for l, _ in heads}):
            hs = [h for ll, h in heads if ll == l]

            def pre(m, a, l=l, hs=hs):
                st = a[0].size(1) - T0
                if st not in steps:
                    return None
                y = a[0].clone()
                for h in hs:
                    y[:, -1, h * d:(h + 1) * d] = means[l][st, h * d:(h + 1) * d].to(y.dtype)
                return (y,)
            hks.append(model.blocks[l].attn.wo.register_forward_pre_hook(pre))
        try:
            with torch.no_grad():
                p = torch.cat([square_lp(model, x_all[i:i + args.batch_size].to(args.device), col_ids, row_ids).cpu()
                               for i in range(0, len(items), args.batch_size)]).exp()
        finally:
            for hk in hks:
                hk.remove()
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
