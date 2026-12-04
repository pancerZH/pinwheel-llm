"""Are layer 9's row neurons gates, one row each, closed exactly when that cell of the asked column is legal?

othello_row_neurons.py: on the seal pairs, the neurons that carry the row step's drop at the column token write
almost only onto one row token (e.g. L9.503 pushes row 5 down) and are near silent on A when T sits in that row.
Here, on held-out boards and every column, at the column token: each layer 9 neuron's contribution to its main row
(activation times its direct effect on that row token, through the final norm's gain and the unembedding, centred
over the rows) against whether that cell is legal (AUROC), and how many neurons behave as such gates per row.
Then, per row, the summed contribution of that row's gates against legality, and how much of the model's row
log-probability it accounts for.

    uv run python scripts/othello_row_gates.py ckpt/10e-quint-canon-120k.pt --out runs/interp/row-gates-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import auroc
from othello_probe import COLS, ROWS, boards, prompts
from pinwheel.othello import legal_moves
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n_boards", type=int, default=1000)
    ap.add_argument("--layer", type=int, default=9)
    ap.add_argument("--min_dla", type=float, default=1.0, help="main-row direct effect that makes a neuron a row writer")
    ap.add_argument("--step", default="row", choices=("row", "column"),
                    help="column: the answer position, the 8 column tokens, a column holding any legal cell")
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS], device=args.device)
    if args.step == "column":  # the same analysis one step earlier: "rows" are now the 8 columns
        row_ids = torch.tensor(col_ids, device=args.device)

    def inputs(x):
        if args.step == "column":
            return x
        B = len(x)
        return torch.cat([x.repeat_interleave(8, 0), torch.tensor(col_ids, device=args.device).repeat(B)[:, None]], 1)
    items = random.Random(4).sample(list(iter_set(args.set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    hs, lps, legal = [], [], []
    hook = model.blocks[args.layer].mlp.w_down.register_forward_pre_hook(
        lambda m, a: hs.append(a[0][:, -1].float().cpu()))
    with torch.no_grad():
        for i in range(0, len(items), args.batch_size):
            x = x_all[i:i + args.batch_size].to(args.device)
            B = len(x)
            xc = inputs(x)
            lps.append(torch.log_softmax(model(xc)[:, -1].float(), -1)[:, row_ids].cpu())
            for me, opp in bb[i:i + args.batch_size]:
                lm = legal_moves(me, opp)
                if args.step == "column":
                    legal.append([any(lm >> (r * 8 + c) & 1 for r in range(8)) for c in range(8)])
                else:
                    for c in range(8):
                        legal.append([bool(lm >> (r * 8 + c) & 1) for r in range(8)])
    hook.remove()
    h, lp, legal = torch.cat(hs), torch.cat(lps), torch.tensor(legal)  # (N, F), (N, 8), (N, 8)
    g = model.norm.weight.detach().float()
    E = model.tok_emb.weight.detach().float()[row_ids]
    W = model.blocks[args.layer].mlp.w_down.weight.detach().float()  # (D, F)
    dla = (E @ (g[:, None] * W)).cpu()  # (8, F): direct effect of a unit activation on each row token's logit
    dla = dla - dla.mean(0)
    main_row = dla.abs().argmax(0)  # (F,)
    strength = dla.abs().max(0).values
    contrib = h * dla[main_row, torch.arange(h.size(1))]  # (N, F): what the neuron adds to its main row's logit
    has_legal = legal.any(1)
    writers = (strength * h.abs().mean(0) >= args.min_dla).nonzero().squeeze(1)
    report = {"ckpt": args.ckpt, "n": len(h), "neurons": []}
    print(f"{len(h)} (board, column) prompts, {has_legal.float().mean():.2f} with a legal cell; "
          f"{len(writers)} layer {args.layer} neurons whose mean |contribution| to one row token is >= {args.min_dla}")
    rows_out = {r: [] for r in range(8)}
    for n in writers.tolist():
        r = main_row[n].item()
        au = auroc(contrib[:, n], legal[:, r])
        rows_out[r].append((n, au, contrib[:, n].abs().mean().item()))
        report["neurons"].append({"neuron": n, "row": r + 1, "auroc_legal": au,
                                  "mean_abs_contrib": contrib[:, n].abs().mean().item()})
    print("--- Per row: the row writers, their contribution's AUROC for that cell being legal (all prompts) ---")
    for r in range(8):
        v = sorted(rows_out[r], key=lambda z: -z[2])
        gates = [z for z in v if z[1] >= 0.8]
        tot = contrib[:, [z[0] for z in v]].sum(1) if v else torch.zeros(len(h))
        au_tot = auroc(tot, legal[:, r]) if v else float("nan")
        corr = torch.corrcoef(torch.stack([tot, lp[:, r]]))[0, 1].item() if v else float("nan")
        report[f"row{r + 1}"] = {"writers": len(v), "gates_auroc_ge_0.8": len(gates), "summed_auroc": au_tot,
                                 "corr_with_row_logp": corr}
        print(f"  {args.step} {r + 1}: {len(v):3d} writers, {len(gates):3d} with AUROC >= 0.8; summed contribution AUROC "
              f"{au_tot:.3f}, correlation with log P(row) {corr:.2f}; largest: "
              + ", ".join(f"L{args.layer}.{n} {au:.2f} ({m:.1f})" for n, au, m in v[:6]), flush=True)
    # Causal: per row, the gates (writers with AUROC >= 0.9) set at the column token to their mean over prompts where
    # that cell is legal (gate open) or illegal (gate closed); P(row) on prompts where the cell is illegal and legal.
    print("\n--- Forcing a row's gates (AUROC >= 0.9) open (their mean when the cell is legal) or closed (mean when"
          " illegal): mean P(row) where the cell is illegal | legal ---")

    def row_probs(over):
        out = []
        hk = model.blocks[args.layer].mlp.w_down.register_forward_pre_hook(over) if over else None
        try:
            with torch.no_grad():
                for i in range(0, len(items), args.batch_size):
                    x = x_all[i:i + args.batch_size].to(args.device)
                    B = len(x)
                    xc = inputs(x)
                    out.append(torch.softmax(model(xc)[:, -1].float(), -1)[:, row_ids].cpu())
        finally:
            if hk:
                hk.remove()
        return torch.cat(out)

    base_p = row_probs(None)
    report["causal"] = {}
    for r in range(8):
        gates = [n for n, au, _ in rows_out[r] if au >= 0.9]
        if not gates:
            continue
        idx = torch.tensor(gates)
        res = {"gates": gates}
        for mode, cond in (("open", legal[:, r]), ("closed", ~legal[:, r])):
            val = h[cond][:, idx].mean(0).to(args.device)

            def over(m, a, idx=idx.to(args.device), val=val):
                x = a[0].clone()
                x[:, -1, idx] = val
                return (x,)
            p = row_probs(over)
            res[mode] = {"illegal": p[~legal[:, r], r].mean().item(), "legal": p[legal[:, r], r].mean().item()}
        res["base"] = {"illegal": base_p[~legal[:, r], r].mean().item(), "legal": base_p[legal[:, r], r].mean().item()}
        report["causal"][f"row{r + 1}"] = res
        print(f"  {args.step} {r + 1} ({', '.join(f'L{args.layer}.{n}' for n in gates)}): base {res['base']['illegal']:.3f} |"
              f" {res['base']['legal']:.3f}   open {res['open']['illegal']:.3f} | {res['open']['legal']:.3f}"
              f"   closed {res['closed']['illegal']:.3f} | {res['closed']['legal']:.3f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
