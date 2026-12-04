"""What do the direction-selective legality neurons compute, and does their reach show up in behaviour?

For an empty cell and a line direction d whose next cell is an opponent disc, the line has n opponent discs and then
ends in an own disc (legal through d), an empty cell or the board's edge. For the top neurons of each direction
(othello_cell_legality.py, by |Cohen's d| on training boards), the mean activation at the cell's token by n and by
how the run ends, on held-out boards. A detector of "legal through d" should separate own from empty and edge at
every n; one that only reads the next few cells should fade with n.

Behaviour, on the same boards: the model's log P of squares legal through d alone, by n, and of the matching
illegal squares (next cell in d an opponent disc, illegal), from 9 forward passes per board.

    uv run python scripts/othello_neuron_profile.py ckpt/10e-quint-canon-120k.pt \
        --neurons runs/interp/cell-legality-10e.pt --out runs/interp/neuron-profile-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import NAMES, auroc
from othello_direction_ablation import square_lp
from othello_probe import COLS, ROWS, boards, prompts
from othello_seal_patch import DIRS, cell_pos
from pinwheel.qa import iter_set

ENDS = ("own", "empty", "edge")


def runs(me, opp):
    """Per empty cell s and direction k with an opponent disc next: (s, k, n, end, legal anywhere, legal through
    another direction)."""
    out = []
    for s in range(64):
        if (me | opp) >> s & 1:
            continue
        r, c = divmod(s, 8)
        found = []
        for k, (dr, dc) in enumerate(DIRS):
            rr, cc, n = r + dr, c + dc, 0
            while 0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1:
                rr, cc, n = rr + dr, cc + dc, n + 1
            if n:
                inside = 0 <= rr < 8 and 0 <= cc < 8
                end = "edge" if not inside else "own" if me >> (rr * 8 + cc) & 1 else "empty"
                found.append((k, n, end))
        for k, n, end in found:
            other = any(e == "own" for kk, _, e in found if kk != k)
            out.append((s, k, n, end, other))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--neurons", required=True)
    ap.add_argument("--dirs", default="up-left,up,up-right,left")
    ap.add_argument("--per_dir", type=int, default=3)
    ap.add_argument("--sets", default="othello-canon-dev,othello-canon-train-60k")
    ap.add_argument("--n_boards", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    F = cfg.d_ff
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    dmat = torch.load(args.neurons)
    chosen = {}
    for d in args.dirs.split(","):
        score = dmat[d].clone()
        score[0] = 0
        top = score.abs().flatten().topk(args.per_dir).indices.tolist()
        chosen[d] = [(i // F, i % F, score.flatten()[i].item()) for i in top]
    rng = random.Random(2)
    items = [it for name in args.sets.split(",") for it in iter_set(name)]
    items = rng.sample(items, args.n_boards)  # the training set's boards were not used to pick these neurons here
    bb = boards(items)
    x_all = prompts(tok, items)
    layers = sorted({l for v in chosen.values() for l, _, _ in v})

    acts, lps, rows = [], [], []
    with torch.no_grad():
        for i in range(0, len(items), args.batch_size):
            x = x_all[i:i + args.batch_size].to(args.device)
            hs, hooks = {}, []
            for l in layers:
                hooks.append(model.blocks[l].mlp.w_down.register_forward_pre_hook(
                    lambda m, a, l=l: hs.__setitem__(l, a[0]) if a[0].size(1) == x.size(1) else None))
            try:
                lp = square_lp(model, x, col_ids, row_ids).cpu()
            finally:
                for h in hooks:
                    h.remove()
            h = torch.stack([hs[l][:, :, nn] for d in chosen.values() for l, nn, _ in d], -1).float().cpu()
            for j, (me, opp) in enumerate(bb[i:i + args.batch_size]):
                for s, k, n, end, other in runs(me, opp):
                    rows.append((NAMES[k], n, end, other))
                    acts.append(h[j, cell_pos(s)])
                    lps.append(lp[j, s].item())
    acts, lps = torch.stack(acts), torch.tensor(lps)
    names = [f"L{l}.{nn}" for d in chosen.values() for l, nn, _ in d]
    report = {"ckpt": args.ckpt, "chosen": chosen, "neurons": {}, "behaviour": {}}

    def sel(d, n=None, end=None, other=False):
        return torch.tensor([r[0] == d and (n is None or (r[1] == n if n < 4 else r[1] >= 4))
                             and (end is None or r[2] == end) and r[3] == other for r in rows])

    print("--- Mean activation at the empty cell's token by run length n of opponent discs in d (4 = 4 or more) and"
          " how the run ends (own | empty | edge), cells no other line makes legal; AUROC own vs the rest per n ---")
    for d, neurons in chosen.items():
        for l, nn, dd in neurons:
            c = names.index(f"L{l}.{nn}")
            line, rep = [], {}
            for n in (1, 2, 3, 4):
                m = {e: sel(d, n, e) for e in ENDS}
                means = {e: acts[m[e], c].mean().item() if m[e].any() else float("nan") for e in ENDS}
                both = m["own"] | m["empty"] | m["edge"]
                au = auroc(acts[both, c] * (1 if dd > 0 else -1), m["own"][both])
                rep[n] = {"mean": means, "n": {e: int(m[e].sum()) for e in ENDS}, "auroc": au}
                line.append(f"n{n}: " + " | ".join(f"{means[e]:+.2f}" for e in ENDS) + f" AUROC {au:.2f}")
            report["neurons"][f"L{l}.{nn}"] = {"dir": d, "d": dd, "by_n": rep}
            print(f"  {d:9s} L{l}.{nn:<5d} (d {dd:+.1f})  " + "   ".join(line), flush=True)

    print("\n--- Behaviour: mean log P(square) of cells legal through d alone (own) and of illegal cells whose next"
          " cell in d is an opponent disc (empty | edge), by run length n; count of legal cells in brackets ---")
    for d in NAMES:
        line, rep = [], {}
        for n in (1, 2, 3, 4):
            v = {e: lps[sel(d, n, e)] for e in ENDS}
            rep[n] = {e: [v[e].mean().item() if len(v[e]) else float("nan"), len(v[e])] for e in ENDS}
            line.append(f"n{n}: {rep[n]['own'][0]:6.2f} ({rep[n]['own'][1]:4d}) | {rep[n]['empty'][0]:6.2f} |"
                        f" {rep[n]['edge'][0]:6.2f}")
        report["behaviour"][d] = rep
        print(f"  {d:10s} " + "   ".join(line), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
