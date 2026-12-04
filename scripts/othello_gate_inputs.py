"""Which heads open layer 9's row gates? Mean-ablating one head at the column token and watching the gates.

othello_row_gates.py: row r's gate neurons at the column token suppress row r unless that cell of the asked column
is legal. Here, on held-out boards and every column, at the row step: for each head of --layers, its output at the
column token is replaced by its mean there, and each gate's contribution to its row (activation times its direct
effect on the row token) is recomputed. Reported per head: the mean change of the gates' contribution where the cell
is legal (gate open: a head that opens it closes it when removed, a negative change) and where it is illegal, and
the change in log P of legal rows. With --groups (e.g. "L9.6,L7.2;L9.5,L8.1"), each group of heads is ablated jointly
instead, and the change where the cell is legal is also split by where its legality is computed: only through lines
to earlier tokens (on the cell's own token, "near") or only through lines to later tokens (on the sealing disc, "far").

    uv run python scripts/othello_gate_inputs.py ckpt/10e-quint-canon-120k.pt --gates runs/interp/row-gates-10e.json \
        --out runs/interp/gate-inputs-10e.json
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
from othello_probe import COLS, ROWS, boards, prompts
from pinwheel.othello import legal_moves
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--gates", required=True)
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n_boards", type=int, default=400)
    ap.add_argument("--layers", default="6,7,8,9")
    ap.add_argument("--groups", default="", help="semicolon-separated groups of heads to ablate together")
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    d = cfg.d_model // cfg.n_head
    groups = [[tuple(map(int, hd[1:].split("."))) for hd in g.split(",")] for g in args.groups.split(";") if g]
    layers = sorted({l for g in groups for l, _ in g}) if groups else [int(l) for l in args.layers.split(",")]
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS], device=args.device)
    g = json.load(open(args.gates))
    gates = [(z["neuron"], z["row"] - 1) for z in g["neurons"] if z["auroc_legal"] >= 0.9]
    gidx = torch.tensor([n for n, _ in gates])
    grow = torch.tensor([r for _, r in gates])
    W = model.blocks[9].mlp.w_down.weight.detach().float()
    E = model.tok_emb.weight.detach().float()[row_ids]
    dla = E @ (model.norm.weight.detach().float()[:, None] * W)
    dla = (dla - dla.mean(0)).cpu()[grow, gidx]  # (G,): each gate's direct effect on its row per unit activation

    items = random.Random(8).sample(list(iter_set(args.set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    legal, near, far = [], [], []
    for me, opp in bb:
        lm = legal_moves(me, opp)
        nr, fr = torch.zeros(64, dtype=torch.bool), torch.zeros(64, dtype=torch.bool)
        for s, _, leg in cell_labels(me, opp):
            ks = [k for k in range(8) if leg[k]]
            nr[s] = bool(ks) and all(VISIBLE[k] for k in ks)
            fr[s] = bool(ks) and not any(VISIBLE[k] for k in ks)
        for c in range(8):
            legal.append([bool(lm >> (r * 8 + c) & 1) for r in range(8)])
            near.append(nr[c::8])
            far.append(fr[c::8])
    legal, near, far = torch.tensor(legal), torch.stack(near), torch.stack(far)  # (N, 8)
    open_ = legal[:, grow]  # (N, G): the gate's cell is legal
    near_, far_ = near[:, grow], far[:, grow]

    def run(heads=()):
        hs, lps, hooks = [], [], [model.blocks[9].mlp.w_down.register_forward_pre_hook(
            lambda m, a: hs.append(a[0][:, -1, gidx.to(args.device)].float().cpu()))]
        for l in sorted({l for l, _ in heads}):
            def pre(m, a, l=l, hh=[h for ll, h in heads if ll == l]):
                y = a[0].clone()
                for h in hh:
                    y[:, -1, h * d:(h + 1) * d] = means[l][h * d:(h + 1) * d]
                return (y,)
            hooks.append(model.blocks[l].attn.wo.register_forward_pre_hook(pre))
        try:
            with torch.no_grad():
                for i in range(0, len(items), args.batch_size):
                    x = x_all[i:i + args.batch_size].to(args.device)
                    B = len(x)
                    xc = torch.cat([x.repeat_interleave(8, 0),
                                    torch.tensor(col_ids, device=args.device).repeat(B)[:, None]], 1)
                    lps.append(torch.log_softmax(model(xc)[:, -1].float(), -1)[:, row_ids].cpu())
        finally:
            for hk in hooks:
                hk.remove()
        return torch.cat(hs) * dla, torch.cat(lps)

    # head means at the column token
    means = {l: torch.zeros(cfg.d_model, device=args.device) for l in layers}
    hooks = [model.blocks[l].attn.wo.register_forward_pre_hook(lambda m, a, l=l: (means[l].add_(a[0][:, -1].float().sum(0)), None)[1])
             for l in layers]
    base_c, base_lp = run()
    for hk in hooks:
        hk.remove()
    means = {l: v / len(base_c) for l, v in means.items()}
    report = {"ckpt": args.ckpt, "gates": gates, "heads": {}}
    todo = ({spec: g for g, spec in zip(groups, args.groups.split(";"))} if groups else
            {f"L{l}.{h}": [(l, h)] for l in layers for h in range(cfg.n_head)})
    for name, heads in todo.items():
        c, lp = run(heads)
        dc = c - base_c
        report["heads"][name] = {"gate_open": dc[open_].mean().item(), "gate_closed": dc[~open_].mean().item(),
                                 "gate_open_near": dc[near_].mean().item(), "gate_open_far": dc[far_].mean().item(),
                                 "dlogp_legal_rows": (lp - base_lp)[legal].mean().item(),
                                 "dlogp_illegal_rows": (lp - base_lp)[~legal].mean().item(),
                                 "dlogp_near_rows": (lp - base_lp)[near].mean().item(),
                                 "dlogp_far_rows": (lp - base_lp)[far].mean().item()}
    span = (base_c[open_].mean() - base_c[~open_].mean()).item()
    print(f"--- {len(gates)} gates; their contribution averages {base_c[open_].mean():+.1f} where the cell is legal and"
          f" {base_c[~open_].mean():+.1f} where not. Mean-ablating one head at the column token: change where legal"
          f" (as a share of that gap) | where illegal | where legal near / far | dlogP of legal rows | of illegal rows |"
          f" of near / far rows ---")
    for name, r in sorted(report["heads"].items(), key=lambda kv: kv[1]["gate_open"])[:15]:
        print(f"  {name:12s} {r['gate_open']:+7.1f} ({r['gate_open'] / span:+.2f}) | {r['gate_closed']:+7.1f} |"
              f" {r['gate_open_near']:+7.1f} / {r['gate_open_far']:+7.1f} | {r['dlogp_legal_rows']:+.2f} |"
              f" {r['dlogp_illegal_rows']:+.2f} | {r['dlogp_near_rows']:+.2f} / {r['dlogp_far_rows']:+.2f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
