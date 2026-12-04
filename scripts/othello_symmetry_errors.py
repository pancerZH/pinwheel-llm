"""Do the model's mistakes follow the board or the text order? The same positions turned by a symmetry.

othello_trap_errors.py: traps draw mass mostly when their one line runs down or down-left, the lines whose legality
is computed on the later disc (othello_cell_legality.py). Turning the board 180 degrees makes every such line run up
or left, so if the errors come from where in the text a line is read, a trap's error should move with the turn: fall
when its line goes from a later end to an earlier one, rise the other way. A transpose keeps six of the eight
directions on the same side and is the control. Both turns leave the rules and the start position unchanged, but the
training boards are all in canonical orientation (othello.canonical), so a turned board is off the training
distribution; the identity row shows the baseline and each turn's overall legal mass shows the cost of that shift.

Per held-out board and symmetry, 9 forward passes on the turned board, P mapped back to the original squares. Traps
(one opponent-adjacent direction, not legal) and squares legal through exactly one direction are grouped by whether
that line ends earlier ("near") or later ("far") in the text, on the original board and on the turned one.

--format writes the turned board in another prompt format (othello.prompt_text; one whose prompts all have the
same length): does a model trained on it still err more on far lines (stage 11c)?

    uv run python scripts/othello_symmetry_errors.py ckpt/10e-quint-canon-120k.pt --out runs/interp/sym-errors-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import NAMES, VISIBLE, cell_labels
from othello_direction_ablation import square_lp
from othello_probe import COLS, ROWS, boards, prompts
from pinwheel.othello import SYM_SQ, legal_moves, prompt_text, transform
from pinwheel.qa import iter_set

SYMS = {0: "identity", 3: "180-degree turn", 4: "transpose", 7: "anti-transpose"}


def side(leg_or_adj):
    k = leg_or_adj.index(True)
    return "near" if VISIBLE[k] else "far", k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n_boards", type=int, default=2000)
    ap.add_argument("--syms", default="0,3,4,7")
    ap.add_argument("--format", default="plain", choices=("plain", "double", "blank"))
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    items = random.Random(10).sample(list(iter_set(args.set)), args.n_boards)
    bb = boards(items)
    syms = [int(t) for t in args.syms.split(",")]

    probs = {}
    for t in syms:
        turned = [dict(it, context=prompt_text(transform(me, t), transform(opp, t), args.format))
                  for it, (me, opp) in zip(items, bb)]
        x_all = prompts(tok, turned)
        with torch.no_grad():
            p = torch.cat([square_lp(model, x_all[i:i + args.batch_size].to(args.device), col_ids, row_ids).cpu()
                           for i in range(0, len(items), args.batch_size)]).exp()
        probs[t] = p[:, list(SYM_SQ[t])]  # back to the original squares

    report = {"ckpt": args.ckpt, "format": args.format, "syms": {}}
    print("--- Mean P on the original squares; lines grouped by side on the original board -> side on the turned board."
          " Traps: P of an illegal square (lower is better); legal: P of a legal square ---")
    for t in syms:
        p0, pt = probs[0] if 0 in probs else None, probs[t]
        legal_mass = torch.tensor([pt[i, [s for s in range(64) if legal_moves(me, opp) >> s & 1]].sum().item()
                                   for i, (me, opp) in enumerate(bb)]).mean().item()
        groups = {}
        for i, (me, opp) in enumerate(bb):
            tme, topp = transform(me, t), transform(opp, t)
            turned = {s: (adj, leg) for s, adj, leg in cell_labels(tme, topp)}
            for s, adj, leg in cell_labels(me, opp):
                kind = "trap" if sum(adj) == 1 and not any(leg) else "legal" if sum(leg) == 1 else None
                if kind is None:
                    continue
                a, k = side(adj if kind == "trap" else leg)
                b, _ = side(turned[SYM_SQ[t][s]][0 if kind == "trap" else 1])
                g = groups.setdefault(f"{kind} {a}->{b}", {"orig": [], "turned": [], "dirs": {}})
                g["orig"].append(p0[i, s].item() if p0 is not None else float("nan"))
                g["turned"].append(pt[i, s].item())
                g["dirs"][NAMES[k]] = g["dirs"].get(NAMES[k], 0) + 1
        out = {"legal_mass": legal_mass}
        print(f"  {SYMS[t]}: legal mass {legal_mass:.3f}")
        for name in sorted(groups):
            g = groups[name]
            o, u = torch.tensor(g["orig"]), torch.tensor(g["turned"])
            out[name] = {"n": len(u), "p_orig": o.mean().item(), "p_turned": u.mean().item(),
                         "frac_over_1pct_orig": (o > 0.01).float().mean().item(),
                         "frac_over_1pct_turned": (u > 0.01).float().mean().item(), "orig_dirs": g["dirs"]}
            r = out[name]
            print(f"    {name:16s} n={r['n']:5d}  P {r['p_orig']:.4f} -> {r['p_turned']:.4f}   P>1%"
                  f" {r['frac_over_1pct_orig']:.3f} -> {r['frac_over_1pct_turned']:.3f}   from {g['dirs']}", flush=True)
        report["syms"][SYMS[t]] = out
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
