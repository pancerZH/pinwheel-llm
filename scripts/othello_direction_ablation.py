"""Do the direction-selective neurons that othello_cell_legality.py found carry legality, direction by direction?

For each line direction d whose line runs to earlier tokens (up-left, up, up-right, left), take the k neurons with
the largest |Cohen's d| for "legal through d" (selected on training boards) and mean-ablate them at the empty cells'
tokens (each set to its mean over empty cells). Measures, on held-out data:

1. Probability mass the model puts on legal squares, split by the direction that makes them legal (squares legal
   through one direction only), and on traps (empty squares next to an opponent disc that are not legal):
   log P(square) = log P(column) + log P(row | column), all 64 from 9 forward passes per board.
2. The seal gate by where the seal lies: log P(T) on A and its change when the seal is removed (A -> B).

A neuron set that carries legality through d should take mass away from squares legal through d and shrink the
gate for seals in d, more than for the other directions, and more than layer-matched random neurons.

    uv run python scripts/othello_direction_ablation.py ckpt/10e-quint-canon-120k.pt \
        --neurons runs/interp/cell-legality-10e.pt --out runs/interp/dir-ablation-10e.json

With --side seal, the neurons come from othello_seal_side.py and are ablated at the own discs' tokens instead: a
disc sealing up-left of itself makes a square legal through its down-right line, so the mass is read for the
opposite directions, the lines that end on the disc.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import NAMES, cell_labels
from othello_probe import COLS, ROWS, boards, prompts
from othello_seal_patch import cell_pos, find_pairs, tokens
from pinwheel.qa import iter_set

VISIBLE = ("up-left", "up", "up-right", "left")
OPPOSITE = {"up-left": "down-right", "up": "down", "up-right": "down-left", "left": "right"}


class Ablate:
    """Mean-ablate chosen MLP neurons at chosen positions: neurons {layer: LongTensor}, means (L, F)."""

    def __init__(self, model, means):
        self.model, self.means, self.neurons, self.pos = model, means, {}, None

    def __enter__(self):
        self.hooks = []
        for l, b in enumerate(self.model.blocks):
            def pre(m, a, l=l):
                if l not in self.neurons or self.pos is None:
                    return None
                h = a[0].clone()
                idx = self.neurons[l]
                pos = self.pos
                if pos.size(1) < h.size(1):  # the column token appended for the row step is not a cell
                    pos = torch.nn.functional.pad(pos, (0, h.size(1) - pos.size(1)))
                sel = h[:, :, idx]
                mean = self.means[l, idx].to(h.dtype)
                h[:, :, idx] = torch.where(pos[:, :, None], mean, sel)
                return (h,)
            self.hooks.append(b.mlp.w_down.register_forward_pre_hook(pre))
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()


def empty_mask(bb, T, device, own=False):
    """The empty cells' token positions (own: the own discs')."""
    m = torch.zeros(len(bb), T, dtype=torch.bool)
    for i, (me, opp) in enumerate(bb):
        for s in range(64):
            if (me >> s & 1 if own else not (me | opp) >> s & 1):
                m[i, cell_pos(s)] = True
    return m.to(device)


@torch.no_grad()
def square_lp(model, x, col_ids, row_ids):
    """log P(square) (B, 64) from 9 passes."""
    B = len(x)
    col = torch.log_softmax(model(x)[:, -1].float(), -1)[:, col_ids]
    out = torch.zeros(B, 64, device=x.device)
    for c, cid in enumerate(col_ids):
        xc = torch.cat([x, torch.full((B, 1), cid, device=x.device)], 1)
        row = torch.log_softmax(model(xc)[:, -1].float(), -1)[:, row_ids]
        out[:, [r * 8 + c for r in range(8)]] = col[:, c:c + 1] + row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--neurons", required=True, help="the .pt of othello_cell_legality.py (or othello_seal_side.py)")
    ap.add_argument("--side", default="cell", choices=("cell", "seal"))
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--k", default="10,30,100")
    ap.add_argument("--n_boards", type=int, default=1000)
    ap.add_argument("--n_pairs", type=int, default=400)
    ap.add_argument("--n_random", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L, F = len(model.blocks), cfg.d_ff
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    dmat = torch.load(args.neurons)
    rng = random.Random(1)

    # Neuron means over empty cells, from training boards.
    items = rng.sample(list(iter_set(args.train_set)), 500)
    x = prompts(tok, items).to(args.device)
    own = args.side == "seal"
    em = empty_mask(boards(items), x.size(1), args.device, own)
    sums, hooks = torch.zeros(L, F, device=args.device), []
    for l, b in enumerate(model.blocks):
        hooks.append(b.mlp.w_down.register_forward_pre_hook(
            lambda m, a, l=l: (sums[l].add_(a[0][em].float().sum(0)), None)[1]))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    means = sums / em.sum()

    # Held-out boards: squares legal through one direction only, and traps.
    test = rng.sample(list(iter_set(args.test_set)), args.n_boards)
    bb = boards(test)
    xt = prompts(tok, test).to(args.device)
    emt = empty_mask(bb, xt.size(1), args.device, own)
    only = torch.zeros(len(bb), 64, 8, dtype=torch.bool)
    trap = torch.zeros(len(bb), 64, dtype=torch.bool)
    for i, (me, opp) in enumerate(bb):
        for s, adj, leg in cell_labels(me, opp):
            if sum(leg) == 1:
                only[i, s, leg.index(True)] = True
            trap[i, s] = any(adj) and not any(leg)
    pairs = [q for n in (1, 2, 3) for q in find_pairs(iter_set(args.test_set), args.n_pairs, n_opp=n)]
    steps = sorted({q["step"] for q in pairs})
    t = torch.tensor([q["t"] for q in pairs])
    xa = tokens(tok, [q["A"] for q in pairs], col_ids, t)[:, :-1].to(args.device)
    xb = tokens(tok, [q["B"] for q in pairs], col_ids, t)[:, :-1].to(args.device)
    ema, emb = empty_mask([q["A"] for q in pairs], xa.size(1), args.device, own), \
        empty_mask([q["B"] for q in pairs], xb.size(1), args.device, own)

    def measure(ab):
        lp = []
        for i in range(0, len(xt), args.batch_size):
            ab.pos = emt[i:i + args.batch_size]
            lp.append(square_lp(model, xt[i:i + args.batch_size], col_ids, row_ids).cpu())
        p = torch.cat(lp).exp()
        mass = {n: (p * only[:, :, k]).sum(1).mean().item() for k, n in enumerate(NAMES)}
        mass["trap"] = (p * trap).sum(1).mean().item()
        mass["legal"] = (p * only.any(2)).sum(1).mean().item()
        lpa, lpb = [], []
        for i in range(0, len(xa), args.batch_size):
            for xx, mm, acc in ((xa, ema, lpa), (xb, emb, lpb)):
                ab.pos = mm[i:i + args.batch_size]
                acc.append(square_lp(model, xx[i:i + args.batch_size], col_ids, row_ids).cpu())
        rows = torch.arange(len(t))
        a, b = torch.cat(lpa)[rows, t], torch.cat(lpb)[rows, t]
        gate = {}
        for st in steps:
            sel = torch.tensor([q["step"] == st for q in pairs])
            gate[st] = {"lpA": a[sel].mean().item(), "dB": (b - a)[sel].mean().item(), "n": int(sel.sum())}
        return {"mass": mass, "gate": gate}

    report = {"ckpt": args.ckpt, "runs": {}}
    with Ablate(model, means) as ab:
        base = report["runs"]["none"] = measure(ab)
        cols = (list(VISIBLE) + ["down", "right", "trap"] if not own
                else list(OPPOSITE.values()) + ["up-left", "left", "trap"])
        print("--- Probability mass on squares legal only through each direction, and on traps (per board) |"
              " seal gate dlogP(T) A->B by seal direction ---")
        print(f"  {'ablation':22s}" + "".join(f"{c:>9s}" for c in cols) + " |"
              + "".join(f"{s:>10s}" for s in steps))

        def show(name, r):
            print(f"  {name:22s}" + "".join(f"{r['mass'][c]:9.4f}" for c in cols) + " |"
                  + "".join(f"{r['gate'][s]['dB']:+10.2f}" for s in steps), flush=True)
        show("none", base)
        for k in map(int, args.k.split(",")):
            for d in VISIBLE:
                score = dmat[d].abs()
                score[0] = 0  # layer 0 neurons see one token before attention mixes: left out
                top = score.flatten().topk(k).indices
                neurons = {}
                for i in top.tolist():
                    neurons.setdefault(i // F, []).append(i % F)
                ab.neurons = {l: torch.tensor(v, device=args.device) for l, v in neurons.items()}
                r = report["runs"][f"{d} k{k}"] = measure(ab)
                r["neurons"] = {str(l): v for l, v in neurons.items()}
                show(f"{d} top {k}", r)
                rands = []
                for s in range(args.n_random):
                    g = torch.Generator().manual_seed(s)
                    ab.neurons = {l: torch.randperm(F, generator=g)[:len(v)].to(args.device) for l, v in neurons.items()}
                    rands.append(measure(ab))
                avg = {"mass": {c: sum(z["mass"][c] for z in rands) / len(rands) for c in rands[0]["mass"]},
                       "gate": {s: {"dB": sum(z["gate"][s]["dB"] for z in rands) / len(rands)} for s in steps}}
                report["runs"][f"{d} k{k} random"] = avg
                show(f"  random (same layers)", avg)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
