"""Does Minesweeper reuse Othello's layer 9 gates? Behaviour and the letter and digit gates on Minesweeper boards.

Othello (othello_row_gates.py, othello_gate_origin.py): at the answer position one layer 9 neuron per column letter,
and at the column token one or two per row digit, push their token down unless that column (cell) holds a legal
move; they were the base model's top writers of those tokens. Minesweeper answers with the same tokens in the same
order, a letter then a digit, but the letter is the row and the digit the column. Here, on held-out boards:

1. Behaviour by tier: where the model's probability goes (cells proven safe, hidden cells not proven safe, revealed
   cells) and whether its top cell is safe and the teacher's.
2. Gates: each layer 9 neuron's contribution to its main answer token (activation times its direct effect, centred
   over the 9 letters or digits), at the letter step against "this row holds the teacher's cell" and "this row holds
   a proven-safe cell", and at the digit step (the teacher's row given) against "this cell is proven safe"; the
   Othello gates' AUROC there, their rank among all writers of the same token, and the best Minesweeper gates.

    uv run python scripts/mines_gates.py ckpt/10e-quint-canon-120k.pt --out runs/interp/mines-gates-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import DIGITS, ROWS, answer_ids, cell_logp, labels, prompts
from othello_cell_legality import auroc
from othello_gate_origin import COL_GATES, ROW_GATES
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="mines-dev")
    ap.add_argument("--n_boards", type=int, default=3000)
    ap.add_argument("--min_dla", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    row_ids, col_ids = answer_ids(tok)
    items = random.Random(11).sample(list(iter_set(args.set)), args.n_boards)
    labs = [labels(it) for it in items]
    x_all = prompts(tok, items)
    lps, h1s, h2s = [], [], []
    for i in range(0, len(items), args.batch_size):
        lp, h1, h2 = cell_logp(model, x_all[i:i + args.batch_size].to(args.device), row_ids, col_ids, hooks_layer=9)
        t_rows = torch.tensor([lab["target"] // 9 for lab in labs[i:i + args.batch_size]], device=args.device)
        lps.append(lp.cpu())
        h1s.append(h1.cpu())
        h2s.append(h2[torch.arange(len(h2)), t_rows].cpu())  # the digit step after the teacher's row
    p, h1, h2 = torch.cat(lps).exp(), torch.cat(h1s), torch.cat(h2s)
    N = len(items)

    safe = torch.zeros(N, 81, dtype=torch.bool)
    hidden = torch.zeros(N, 81, dtype=torch.bool)
    target = torch.zeros(N, dtype=torch.long)
    for i, lab in enumerate(labs):
        safe[i, list(lab["safe"])] = True
        hidden[i] = torch.tensor([v == -1 for v in lab["vis"]])
        target[i] = lab["target"]
    tiers = [lab["tier"] for lab in labs]
    report = {"ckpt": args.ckpt, "n": N, "behaviour": {}, "letter": {}, "digit": {}}
    print(f"--- {N} boards. Behaviour by tier: mass on proven-safe | hidden not proven safe | revealed cells; top cell"
          " safe | top cell = teacher's ---")
    top = p.argmax(1)
    for tier in ("single", "coupled", "guess", "all"):
        m = torch.tensor([tier in ("all", t) for t in tiers])
        r = {"n": int(m.sum()), "mass_safe": (p * safe).sum(1)[m].mean().item(),
             "mass_unsafe_hidden": (p * (hidden & ~safe)).sum(1)[m].mean().item(),
             "mass_revealed": (p * ~hidden).sum(1)[m].mean().item(),
             "top_safe": safe[torch.arange(N), top][m].float().mean().item(),
             "top_teacher": (top == target)[m].float().mean().item()}
        report["behaviour"][tier] = r
        print(f"  {tier:8s} n={r['n']:5d}  {r['mass_safe']:.3f} | {r['mass_unsafe_hidden']:.3f} | {r['mass_revealed']:.3f}"
              f"   top safe {r['top_safe']:.3f}, teacher {r['top_teacher']:.3f}", flush=True)

    g = model.norm.weight.detach().float()
    W = model.blocks[9].mlp.w_down.weight.detach().float()
    E = model.tok_emb.weight.detach().float()
    trow = target // 9
    for step, ids, h, lab_sets, othello in (
            ("letter", row_ids, h1, {"teacher row": torch.nn.functional.one_hot(trow, 9).bool(),
                                     "row has safe": safe.view(N, 9, 9).any(2)}, COL_GATES),
            ("digit", col_ids, h2, {"cell safe": safe.view(N, 9, 9)[torch.arange(N), trow],
                                    "teacher cell": torch.nn.functional.one_hot(target % 9, 9).bool()}, ROW_GATES)):
        dla = (E[torch.tensor(ids, device=args.device)] @ (g[:, None] * W)).cpu()
        dla = dla - dla.mean(0)  # (9, F)
        main = dla.abs().argmax(0)  # each neuron's main token
        writers = (dla.abs().max(0).values >= args.min_dla).nonzero().squeeze(1)
        names = ROWS if step == "letter" else DIGITS
        out = {}
        for lname, y in lab_sets.items():
            au = {}
            for n in writers.tolist():
                k = main[n].item()
                au[n] = auroc(h[:, n] * dla[k, n], y[:, k])
            vals = torch.tensor(list(au.values()))
            print(f"\n--- {step} step, label '{lname}': {len(writers)} layer 9 neurons with |direct effect| >="
                  f" {args.min_dla}; their AUROC median {vals.nanmedian():.3f}, 90th pct {vals.nan_to_num(0.5).quantile(0.9):.3f}."
                  " Othello gates (token: neuron AUROC, rank among writers of that token) | best Minesweeper gates ---")
            og = []
            for tokname, ns in othello.items():
                k = names.index(tokname)
                rivals = sorted((a for n2, a in au.items() if main[n2].item() == k and a == a), reverse=True)
                for n in ns:
                    a = au.get(n, auroc(h[:, n] * dla[k, n], y[:, k]))
                    rank = 1 + sum(r > a for r in rivals)
                    og.append({"token": tokname, "neuron": n, "auroc": a, "rank": rank, "n_rivals": len(rivals),
                               "dla": dla[k, n].item(), "main_here": names[main[n].item()]})
            print("  Othello: " + ", ".join(f"{z['token']} L9.{z['neuron']} {z['auroc']:.3f} (#{z['rank']}/{z['n_rivals']}"
                                            f"{'' if z['main_here'] == z['token'] else ', writes ' + z['main_here']})"
                                            for z in og))
            best = []
            for k, tname in enumerate(names):
                cand = sorted(((a, n) for n, a in au.items() if main[n].item() == k and a == a), reverse=True)[:2]
                best.append({"token": tname, "top": [{"neuron": n, "auroc": a, "dla": dla[k, n].item()} for a, n in cand]})
            print("  best:    " + ", ".join(f"{b['token']} " + "/".join(f"L9.{z['neuron']} {z['auroc']:.3f}" for z in b["top"])
                                            for b in best), flush=True)
            out[lname] = {"median_auroc": vals.nanmedian().item(), "othello_gates": og, "best": best,
                          "pos_rate": y.float().mean().item()}
        report[step] = out
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
