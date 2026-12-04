"""When the late heads read a seal that comes after T, which row do they push: T's or the seal's own?

othello_seal_paths.py --steps: for seals after T in the prompt (down, down-left, down-right, right), the row step's
change A -> B reaches the column token through the late heads' keys and values at the seal (L9.5, L9.7), not at T.
The column token answers T's row given T's column. If what the heads take from the seal token pushes the seal's own
row, it lands on T's row only when the seal shares T's row (right), which would make the seal-after-T directions
other than right weak (they are: dlogP(T) about -2 to -4 against -6 to -9 for right).

Per seal direction, on the row step (log P over the 8 row tokens at the column token): the change from A to B, and
the change in A's run when the late heads (L7-L9, all) take B's keys and values at the seal position only
(noising), at T's row, at the seal's row and averaged over the other rows.

    uv run python scripts/othello_seal_readout_rows.py ckpt/10e-quint-canon-120k.pt --out runs/interp/seal-rows-10e.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_probe import COLS, ROWS
from othello_seal_patch import cell_pos, find_pairs, tokens
from othello_seal_paths import Paths
from pinwheel.othello import legal_moves
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--layers", default="7,8,9")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    P = Paths(model)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS])
    heads = [(l, h) for l in map(int, args.layers.split(",")) for h in range(cfg.n_head)]
    pairs = [q for n in (1, 2, 3) for q in find_pairs(iter_set(args.set), 400, n_opp=n)]
    report = {"ckpt": args.ckpt, "steps": {}}
    print("--- Column step: change in log P(T's column) A -> B, and how often the vacated seal cell is legal in B. Row step at the column token: change in log P(row) at T's row | the seal's row | other rows (mean);"
          " A -> B, and A with the late heads' keys and values at the seal from B ---")
    for st in ("right", "down", "down-left", "down-right", "up", "up-left", "up-right", "left"):
        qs = [q for q in pairs if q["step"] == st]
        t = torch.tensor([q["t"] for q in qs])
        rt, rs = t // 8, torch.tensor([q["seal"] // 8 for q in qs])
        lp = {}
        for i in range(0, len(qs), 100):
            b = qs[i:i + 100]
            tt = t[i:i + 100]
            xa = tokens(tok, [q["A"] for q in b], col_ids, tt).to(args.device)
            xb = tokens(tok, [q["B"] for q in b], col_ids, tt).to(args.device)
            la, _ = P.run(xa, save=True)
            lb, cb = P.run(xb, save=True)
            mask = torch.zeros(len(b), xa.size(1), dtype=torch.bool, device=args.device)
            mask[torch.arange(len(b)), torch.tensor([cell_pos(q["seal"]) for q in b])] = True
            lpat, _ = P.run(xa, patch=heads, source=cb, mask=mask)
            for k, xx in (("colA", xa), ("colB", xb)):  # the column step, at the answer position
                lc, _ = P.run(xx[:, :-1])
                lp.setdefault(k, []).append(torch.log_softmax(lc.float(), -1).cpu()[torch.arange(len(b)),
                                                                                 torch.tensor(col_ids)[tt % 8]])
            for k, v in (("A", la), ("B", lb), ("patched", lpat)):
                lp.setdefault(k, []).append(torch.log_softmax(v.float(), -1).cpu()[:, row_ids])
        lp = {k: torch.cat(v) for k, v in lp.items()}
        idx = torch.arange(len(qs))
        idx = torch.arange(len(qs))
        keep = torch.ones(len(qs), 8, dtype=torch.bool)
        keep[idx, rs] = rs == rt  # the seal's row left out unless it is T's row
        renorm = {k: lp[k][idx, rt] - lp[k].masked_fill(~keep, float("-inf")).logsumexp(1) for k in ("A", "B")}
        drow_excl = (renorm["B"] - renorm["A"]).mean().item()
        vac = sum(legal_moves(*q["B"]) >> q["seal"] & 1 for q in qs) / max(1, len(qs))
        dcol = (lp["colB"] - lp["colA"]).mean().item()
        rep = report["steps"][st] = {"n": len(qs), "seal_cell_legal_in_B": vac, "dlogP_column": dcol,
                                     "dlogP_T_row_without_seal_row": drow_excl}
        line = []
        for k in ("B", "patched"):
            d = lp[k] - lp["A"]
            other = torch.ones_like(d, dtype=torch.bool)
            other[idx, rt] = False
            other[idx, rs] = False
            r = {"T row": d[idx, rt].mean().item(), "seal row": d[idx, rs].mean().item(),
                 "other rows": (d * other).sum().item() / other.sum().item()}
            rep[k] = r
            line.append(f"{'A->B' if k == 'B' else 'seal k/v from B'}: {r['T row']:+5.2f} | {r['seal row']:+5.2f} |"
                        f" {r['other rows']:+5.2f}")
        print(f"  {st:10s} (n {len(qs):3d})  column step {dcol:+5.2f}, T row without the seal row {drow_excl:+5.2f}, vacated seal cell legal in B {vac:.2f}  "
              + "    ".join(line), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
