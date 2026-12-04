"""Is a move's legality read from the later end of its line? Steering the cell's token or its sealing disc's token.

Legality through a line running up or left is computed on the empty cell's own token (the line's later end), through
a line running down or right on the sealing own disc's token (othello_cell_legality.py, othello_seal_side.py). If the
model reads each move from there, then for a square legal only through up/left lines, steering its own token should
move its probability and steering the sealing disc should not; for a square legal only through down/right lines, the
other way round.

Per held-out board: a legal square T legal only through earlier-ending lines ("near") and one legal only through
later-ending lines ("far"), each with a single sealing disc S. Steered at the residual stream entering --layer, down
(-alpha), along the probe for "this empty cell is legal" (at T) or "this own disc seals a legal move" (at S), or a
random direction. Measured: dlog P(T) = dlog P(T's column) + dlog P(T's row | column) and the change in T's row gate
contribution (row-gates JSON, AUROC >= 0.9).

    uv run python scripts/othello_seal_steer.py ckpt/10e-quint-canon-120k.pt --gates runs/interp/row-gates-10e.json \
        --out runs/interp/seal-steer-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import DIRS, VISIBLE, cell_labels
from othello_cell_legality import collect as collect_cells
from othello_cell_steer import Steer
from othello_probe import COLS, ROWS, boards, prompts
from othello_seal_patch import cell_pos
from othello_seal_side import collect as collect_discs
from pinwheel.othello import legal_moves
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set


def seal_squares(me, opp, s, leg):
    """The own discs sealing square s's legal lines."""
    r, c = divmod(s, 8)
    out = set()
    for k, (dr, dc) in enumerate(DIRS):
        if leg[k]:
            rr, cc = r + dr, c + dc
            while opp >> (rr * 8 + cc) & 1:
                rr, cc = rr + dr, cc + dc
            out.add(rr * 8 + cc)
    return out


def probe_dir(x, y, layer, device):
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
    x = x[:, layer].to(device)
    p = train_probe(x[fi], y[fi, None].long().to(device), 2, x[va], y[va, None].long().to(device), max_steps=20_000)
    return p.direction(0, 1), x.float().pow(2).mean().sqrt().item() * x.size(1) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--gates", required=True)
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--alphas", default="1,2")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_boards", type=int, default=1500)
    ap.add_argument("--n_random", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS], device=args.device)
    g = json.load(open(args.gates))
    gates = {r: [z["neuron"] for z in g["neurons"] if z["row"] == r + 1 and z["auroc_legal"] >= 0.9] for r in range(8)}
    W = model.blocks[9].mlp.w_down.weight.detach().float()
    E = model.tok_emb.weight.detach().float()[row_ids]
    dla = E @ (model.norm.weight.detach().float()[:, None] * W)
    dla = (dla - dla.mean(0)).cpu()

    train = random.Random(0).sample(list(iter_set(args.train_set)), args.n_train)
    res, _, _, _, _, legal = collect_cells(model, tok, train, args.device)
    cell_dir, cell_norm = probe_dir(res, legal, args.layer, args.device)
    del res
    res, _, _, seal = collect_discs(model, tok, train, args.device)
    seal_dir, seal_norm = probe_dir(res, seal.any(1), args.layer, args.device)
    del res
    rand = [torch.nn.functional.normalize(torch.randn(cfg.d_model, generator=torch.Generator().manual_seed(s)), dim=0)
            .to(args.device) for s in range(args.n_random)]

    rng = random.Random(9)
    items = rng.sample(list(iter_set(args.test_set)), args.n_boards)
    x_all = prompts(tok, items)
    tgt = {"near": [], "far": []}  # (board, T, S)
    for i, (me, opp) in enumerate(boards(items)):
        lm = legal_moves(me, opp)
        cand = {"near": [], "far": []}
        for s, _, leg in cell_labels(me, opp):
            if not lm >> s & 1:
                continue
            ss = seal_squares(me, opp, s, leg)
            ks = [k for k in range(8) if leg[k]]
            if len(ss) != 1:
                continue
            if all(VISIBLE[k] for k in ks):
                cand["near"].append((i, s, ss.pop()))
            elif not any(VISIBLE[k] for k in ks):
                cand["far"].append((i, s, ss.pop()))
        for k in tgt:
            if cand[k]:
                tgt[k].append(rng.choice(cand[k]))

    def run(st, vec, rows, where):
        """log P(T) and T's row gate contribution, for (board, T, S) rows, steering at T's or S's token."""
        out_lp, out_g = [], []
        for i in range(0, len(rows), args.batch_size):
            b = rows[i:i + args.batch_size]
            bi = torch.tensor([z[0] for z in b])
            t = torch.tensor([z[1] for z in b])
            x = x_all[bi].to(args.device)
            st.pos = torch.tensor([cell_pos(z[1] if where == "T" else z[2]) for z in b], device=args.device)
            st.sign = torch.full((len(b),), -1.0, device=args.device)
            st.vec = vec
            hs = []
            hook = model.blocks[9].mlp.w_down.register_forward_pre_hook(lambda m, a: hs.append(a[0][:, -1].float().cpu()))
            try:
                with torch.no_grad():
                    lc = torch.log_softmax(model(x)[:, -1].float(), -1)[:, col_ids].cpu()[torch.arange(len(b)), t % 8]
                    hs.clear()
                    xc = torch.cat([x, torch.tensor([col_ids[v % 8] for v in t.tolist()], device=args.device)[:, None]], 1)
                    lr = torch.log_softmax(model(xc)[:, -1].float(), -1)[:, row_ids].cpu()[torch.arange(len(b)), t // 8]
            finally:
                hook.remove()
                st.vec = None
            h = hs[0]
            out_lp.append(lc + lr)
            out_g.append(torch.tensor([sum((h[j, n] * dla[r, n]).item() for n in gates[r])
                                       for j, r in enumerate((t // 8).tolist())]))
        return torch.cat(out_lp), torch.cat(out_g)

    report = {"ckpt": args.ckpt, "layer": args.layer, "n": {k: len(v) for k, v in tgt.items()}, "runs": {}}
    print(f"{len(tgt['near'])} squares legal only through lines ending earlier (near), {len(tgt['far'])} only through"
          f" lines ending later (far), one sealing disc each. Steering down at layer {args.layer}: dlog P(T) | d(T's row"
          " gates) ---")
    with Steer(model, args.layer) as st:
        for kind, rows in tgt.items():
            base_lp, base_g = run(st, None, rows, "T")
            print(f"  {kind}: unsteered log P(T) {base_lp.mean():+.2f}, row gates {base_g.mean():+.1f}")
            for a in map(float, args.alphas.split(",")):
                for where, vec, nrm in (("T", cell_dir, cell_norm), ("S", seal_dir, seal_norm)):
                    lp, gg = run(st, a * nrm * vec, rows, where)
                    rl = [run(st, a * nrm * v, rows, where) for v in rand]
                    r_lp = sum((z[0] - base_lp).mean().item() for z in rl) / len(rl)
                    r_g = sum((z[1] - base_g).mean().item() for z in rl) / len(rl)
                    r = {"dlogp": (lp - base_lp).mean().item(), "dgates": (gg - base_g).mean().item(),
                         "random_dlogp": r_lp, "random_dgates": r_g}
                    report["runs"][f"{kind} a{a} at {where}"] = r
                    print(f"    alpha {a:g} at {'the cell' if where == 'T' else 'its seal'}: probe {r['dlogp']:+.2f} |"
                          f" {r['dgates']:+7.1f}    random {r_lp:+.2f} | {r_g:+7.1f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
