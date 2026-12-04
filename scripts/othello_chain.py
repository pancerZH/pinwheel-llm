"""The whole chain on one cell: its token's legality representation -> layer 9's row gate -> the row's probability.

othello_cell_steer.py moves a square's probability by steering its own token along the legality probe direction;
othello_row_gates.py finds layer 9 neurons at the column token that suppress one row unless that cell of the asked
column is legal. If the first acts through the second, steering cell (r, c)'s token should move row r's gates at
column c's row step, the same way legality does, and other rows' gates should not move.

Per held-out board: a random legal square (steered down, -alpha) and a random trap (steered up, +alpha), at the
square's token in the residual stream entering --layer, along the legality probe direction trained there (random
unit directions alongside). At the row step of the square's column: the summed contribution of row r's gates (from
row-gates JSON: AUROC >= 0.9) and of the other rows' gates, as a share of the gap between their mean when the cell
is legal and when it is illegal, and dlogP(row r).

    uv run python scripts/othello_chain.py ckpt/10e-quint-canon-120k.pt --gates runs/interp/row-gates-10e.json \
        --out runs/interp/chain-10e.json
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
from othello_cell_steer import Steer
from othello_probe import COLS, ROWS, boards, prompts
from othello_seal_patch import cell_pos
from pinwheel.othello import legal_moves
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--gates", required=True)
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--alphas", default="1,2")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_boards", type=int, default=800)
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
    gate_layer = 9
    W = model.blocks[gate_layer].mlp.w_down.weight.detach().float()
    E = model.tok_emb.weight.detach().float()[row_ids]
    dla = E @ (model.norm.weight.detach().float()[:, None] * W)
    dla = (dla - dla.mean(0)).cpu()  # (8, F)

    res, _, _, _, _, legal = collect(model, tok, random.Random(0).sample(list(iter_set(args.train_set)),
                                                                          args.n_train), args.device)
    idx = torch.randperm(len(legal), generator=torch.Generator().manual_seed(0))
    va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
    x = res[:, args.layer].to(args.device)
    probe = train_probe(x[fi], legal[fi, None].long().to(args.device), 2, x[va], legal[va, None].long().to(args.device),
                        max_steps=20_000)
    direction = probe.direction(0, 1)
    norm = x.float().pow(2).mean().sqrt().item() * cfg.d_model ** 0.5
    del res, x

    rng = random.Random(5)
    items = rng.sample(list(iter_set(args.test_set)), args.n_boards)
    bb = boards(items)
    x_all = prompts(tok, items)
    tgt = {"legal": [], "trap": []}
    for me, opp in bb:
        lm = legal_moves(me, opp)
        lab = cell_labels(me, opp)
        ls = [s for s, _, _ in lab if lm >> s & 1]
        tr = [s for s, adj, leg in lab if any(adj) and not any(leg)]
        tgt["legal"].append(rng.choice(ls) if ls else -1)
        tgt["trap"].append(rng.choice(tr) if tr else -1)

    def gate_contrib(h, rows):
        """Summed contribution of row r's gates and of the other rows' gates (B,), per row in rows."""
        own, other = [], []
        for i, r in enumerate(rows.tolist()):
            o = sum((h[i, n] * dla[r, n]).item() for n in gates[r])
            ot = sum((h[i, n] * dla[rr, n]).item() for rr in range(8) if rr != r for n in gates[rr])
            own.append(o)
            other.append(ot)
        return torch.tensor(own), torch.tensor(other)

    def run(st, vec, kind, sign):
        sq = torch.tensor(tgt[kind])
        keep = (sq >= 0).nonzero().squeeze(1)
        hs, lps = [], []
        hook = model.blocks[gate_layer].mlp.w_down.register_forward_pre_hook(
            lambda m, a: hs.append(a[0][:, -1].float().cpu()))
        try:
            with torch.no_grad():
                for i in range(0, len(keep), args.batch_size):
                    b = keep[i:i + args.batch_size]
                    s = sq[b]
                    xb = torch.cat([x_all[b], torch.tensor([col_ids[v % 8] for v in s.tolist()])[:, None]], 1)
                    st.pos = torch.tensor([cell_pos(v) for v in s.tolist()], device=args.device)
                    st.sign = torch.full((len(b),), float(sign), device=args.device)
                    st.vec = vec
                    lp = torch.log_softmax(model(xb.to(args.device))[:, -1].float(), -1)[:, row_ids].cpu()
                    lps.append(lp[torch.arange(len(b)), s // 8])
        finally:
            hook.remove()
            st.vec = None
        rows = sq[keep] // 8
        own, other = gate_contrib(torch.cat(hs), rows)
        return own, other, torch.cat(lps)

    report = {"ckpt": args.ckpt, "layer": args.layer, "gates": gates, "runs": {}}
    print(f"--- Steering cell (r, c)'s token at layer {args.layer} (- on a legal square, + on a trap); at column c's row"
          " step: change in row r's gate contribution | the other rows' gates | log P(row r) ---")
    with Steer(model, args.layer) as st:
        base = {k: run(st, None, k, 0) for k in tgt}
        # the scale: row r's gate contribution, legal squares minus traps, unsteered
        span = base["legal"][0].mean() - base["trap"][0].mean()
        print(f"  unsteered: row r's gates add {base['legal'][0].mean():+.1f} on legal squares, "
              f"{base['trap'][0].mean():+.1f} on traps (log P(row r) {base['legal'][2].mean():+.2f} vs "
              f"{base['trap'][2].mean():+.2f})")
        for a in map(float, args.alphas.split(",")):
            for kind, sign in (("legal", -1), ("trap", 1)):
                out = {}
                for name, vecs in (("probe", [direction]),
                                   ("random", [torch.nn.functional.normalize(torch.randn(
                                       cfg.d_model, generator=torch.Generator().manual_seed(s)), dim=0).to(args.device)
                                       for s in range(args.n_random)])):
                    d_own, d_other, d_lp = [], [], []
                    for v in vecs:
                        own, other, lp = run(st, a * norm * v, kind, sign)
                        d_own.append((own - base[kind][0]).mean().item())
                        d_other.append((other - base[kind][1]).mean().item())
                        d_lp.append((lp - base[kind][2]).mean().item())
                    out[name] = {"own_gates": sum(d_own) / len(vecs), "own_share_of_span": sum(d_own) / len(vecs) / span.item(),
                                 "other_gates": sum(d_other) / len(vecs), "dlogp_row": sum(d_lp) / len(vecs)}
                report["runs"][f"a{a} {kind}"] = out
                print(f"  alpha {a:3g} {kind:5s}: probe {out['probe']['own_gates']:+7.1f} ({out['probe']['own_share_of_span']:+.2f}"
                      f" of the legal-trap gap) | {out['probe']['other_gates']:+6.1f} | {out['probe']['dlogp_row']:+5.2f}"
                      f"     random {out['random']['own_gates']:+7.1f} | {out['random']['other_gates']:+6.1f} |"
                      f" {out['random']['dlogp_row']:+5.2f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
