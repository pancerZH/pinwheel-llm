"""Is the legality read off each empty cell's token what the model's move comes from? Steering at one cell's token.

othello_cell_legality.py reads "this cell is a legal move" linearly at the empty cell's own token from layer 2, and
the late heads read T's token on the row step (othello_seal_paths.py). If that representation is what the move is
made from, moving one cell's residual stream along the probe's direction should move that square's probability,
and not the other squares' (beyond renormalization).

Per board (held-out): one random legal square and one random trap (an empty square next to an opponent disc that is
not legal). At the square's token only, in the residual stream entering layer l, add -alpha (legal square) or
+alpha (trap) times the unit legality-probe direction trained at that layer, alpha in units of the typical norm of a cell
token's residual vector there; and the same with random unit directions. Measured: dlogP(square) and the mean dlogP of the other
legal squares, from 9 forward passes per board.

    uv run python scripts/othello_cell_steer.py ckpt/10e-quint-canon-120k.pt --out runs/interp/cell-steer-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import cell_labels, collect
from othello_direction_ablation import square_lp
from othello_probe import COLS, ROWS, boards, prompts
from othello_seal_patch import cell_pos
from pinwheel.othello import legal_moves
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set


class Steer:
    """Add vec (D,) times sign (B,) at position pos (B,) of the residual stream entering layer l."""

    def __init__(self, model, l):
        self.block, self.vec, self.pos, self.sign = model.blocks[l], None, None, None

    def __enter__(self):
        def pre(m, a):
            if self.vec is None:
                return None
            x = a[0].clone()
            i = torch.arange(len(x), device=x.device)
            x[i, self.pos] += self.sign[:, None] * self.vec
            return (x, *a[1:])
        self.hook = self.block.register_forward_pre_hook(pre)
        return self

    def __exit__(self, *exc):
        self.hook.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_boards", type=int, default=500)
    ap.add_argument("--layers", default="2,4,6,8")
    ap.add_argument("--alphas", default="0.5,1,2")
    ap.add_argument("--n_random", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    layers = [int(l) for l in args.layers.split(",")]
    res, _, _, _, _, legal = collect(model, tok, random.Random(0).sample(list(iter_set(args.train_set)),
                                                                          args.n_train), args.device)
    idx = torch.randperm(len(legal), generator=torch.Generator().manual_seed(0))
    va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
    dirs, norms = {}, {}
    for l in layers:
        x = res[:, l].to(args.device)
        p = train_probe(x[fi], legal[fi, None].long().to(args.device), 2, x[va], legal[va, None].long().to(args.device),
                        max_steps=20_000)
        dirs[l] = p.direction(0, 1)
        norms[l] = x.float().pow(2).mean().sqrt().item() * cfg.d_model ** 0.5  # RMS token norm
    del res

    rng = random.Random(3)
    items = rng.sample(list(iter_set(args.test_set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    tgt = {"legal": [], "trap": []}
    for me, opp in bb:
        lm = legal_moves(me, opp)
        lab = cell_labels(me, opp)
        legal_sq = [s for s, _, _ in lab if lm >> s & 1]
        traps = [s for s, adj, leg in lab if any(adj) and not any(leg)]
        tgt["legal"].append(rng.choice(legal_sq) if legal_sq else -1)
        tgt["trap"].append(rng.choice(traps) if traps else -1)
    legal_mask = torch.tensor([[bool(legal_moves(me, opp) >> s & 1) for s in range(64)] for me, opp in bb])

    def run(st, vec, kind, sign):
        sq = torch.tensor(tgt[kind])
        keep = sq >= 0
        lp = []
        for i in range(0, len(items), args.batch_size):
            s = sq[i:i + args.batch_size].clamp(min=0)
            st.pos = torch.tensor([cell_pos(v) for v in s.tolist()], device=args.device)
            st.sign = torch.full((len(s),), float(sign), device=args.device)
            st.vec = vec
            lp.append(square_lp(model, x_all[i:i + args.batch_size].to(args.device), col_ids, row_ids).cpu())
        st.vec = None
        return torch.cat(lp), sq, keep

    report = {"ckpt": args.ckpt, "runs": {}}
    print("--- Steering one cell's token along the legality probe direction (- on a legal square, + on a trap):"
          " dlogP(that square) | mean dlogP(the other legal squares); random unit directions alongside ---")
    for l in layers:
        with Steer(model, l) as st:
            base = {}
            for kind in tgt:
                base[kind] = run(st, None, kind, 0)[0]
            for a in map(float, args.alphas.split(",")):
                for kind, sign in (("legal", -1), ("trap", 1)):
                    out = {}
                    for name, vecs in (("probe", [dirs[l]]),
                                       ("random", [torch.nn.functional.normalize(torch.randn(cfg.d_model,
                                                   generator=torch.Generator().manual_seed(s)), dim=0).to(args.device)
                                                   for s in range(args.n_random)])):
                        dself, dother = [], []
                        for v in vecs:
                            lp, sq, keep = run(st, a * norms[l] * v, kind, sign)
                            d = lp - base[kind]
                            rows = torch.arange(len(sq))[keep]
                            dself.append(d[rows, sq[keep]].mean().item())
                            other = legal_mask.clone()
                            other[rows, sq[keep]] = False
                            other[~keep] = False
                            dother.append((d * other).sum().item() / other.sum().item())
                        out[name] = {"self": sum(dself) / len(dself), "other_legal": sum(dother) / len(dother)}
                    report["runs"][f"L{l} a{a} {kind}"] = out
                    print(f"  L{l} alpha {a:3g} {kind:5s}: probe {out['probe']['self']:+6.2f} | "
                          f"{out['probe']['other_legal']:+5.2f}    random {out['random']['self']:+6.2f} | "
                          f"{out['random']['other_legal']:+5.2f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
