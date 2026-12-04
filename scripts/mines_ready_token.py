"""Where does a far Minesweeper cell's safety live? At the token where its proof becomes complete, and who reads it.

mines_cell_safety.py: a hidden cell whose single-rule proof is complete only at a later token ("far") is not
represented as safe at its own token the way a near one is. In Othello, such a move's legality sits on the later end
of its line, the sealing disc (othello_seal_side.py), and dedicated heads read it from there. The analogue here is the
token by which the proof has been written (mines_interp.ready_times): the last cell of the clue block that completes
it.

1. Probe at candidate tokens: every token that ends the 3x3 block of a revealed clue with hidden neighbours (where a
   proof could complete). Label: some far safe cell's proof completes here. Residual stream entering each layer.
2. Attention at the answer position (letter step) and after the teacher's row letter (digit step): per head of
   layers 5-9, the mean attention per token on positive candidates, on negative candidates, and on near safe cells'
   own tokens, against the attention per token on the board.

    uv run python scripts/mines_ready_token.py ckpt/10e-quint-canon-120k.pt --out runs/interp/mines-ready-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import answer_ids, cell_pos, labels, prompts, ready_times
from othello_cell_legality import auroc
from othello_relay_attention import attention
from othello_seal_paths import Paths
from pinwheel import mines
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set


def candidates(lab):
    """(cell, positive) for every cell that ends a frontier clue's block; positive if a far safe cell's proof ends
    there. Also the near safe cells."""
    vis, T = lab["vis"], ready_times(lab)
    ends = {max([u, *mines.NEIGHBORS[u]]) for u in range(81)
            if vis[u] > 0 and any(vis[nb] == -1 for nb in mines.NEIGHBORS[u])}
    far_ends = {T[s] for s in lab["single"] if T[s] > s}
    near = [s for s in lab["single"] if T[s] <= s]
    return [(e, e in far_ends) for e in sorted(ends)], near


@torch.no_grad()
def collect(model, tok, items, device, batch_size=100):
    L = len(model.blocks)
    x_all = prompts(tok, items)
    res, ys = [], []
    for i in range(0, len(items), batch_size):
        x = x_all[i:i + batch_size].to(device)
        rs, hooks = {}, []
        for l, b in enumerate(model.blocks):
            hooks.append(b.register_forward_pre_hook(lambda m, a, l=l: rs.__setitem__(l, a[0])))
        hooks.append(model.blocks[-1].register_forward_hook(lambda m, a, o: rs.__setitem__(L, o)))
        try:
            model(x)
        finally:
            for h in hooks:
                h.remove()
        bi, pi = [], []
        for j, it in enumerate(items[i:i + batch_size]):
            for e, pos in candidates(labels(it))[0]:
                bi.append(j)
                pi.append(cell_pos(e))
                ys.append(pos)
        bi, pi = torch.tensor(bi, device=device), torch.tensor(pi, device=device)
        res.append(torch.stack([rs[l][bi, pi] for l in range(L + 1)], 1).half().cpu())
    return torch.cat(res), torch.tensor(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="mines-train-100k")
    ap.add_argument("--test_set", default="mines-dev")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--layers", default="5,6,7,8,9")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    rng = random.Random(0)
    train = rng.sample(list(iter_set(args.train_set)), args.n_train)
    test = rng.sample(list(iter_set(args.test_set)), args.n_test)
    tr, te = collect(model, tok, train, args.device), collect(model, tok, test, args.device)
    print(f"{len(tr[1])} candidate tokens on the training boards, {len(te[1])} held out, {te[1].float().mean():.3f} positive")
    idx = torch.randperm(len(tr[1]), generator=torch.Generator().manual_seed(0))
    va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
    row = []
    for l in range(L + 1):
        x = tr[0][:, l].to(args.device)
        p = train_probe(x[fi], tr[1][fi, None].long().to(args.device), 2, x[va], tr[1][va, None].long().to(args.device),
                        max_steps=20_000)
        lg = p.logits(te[0][:, l].to(args.device))[:, 0]
        row.append(auroc((lg[:, 1] - lg[:, 0]).cpu(), te[1]))
    print("--- Probe AUROC at candidate tokens, 'a far safe cell's proof completes here', by layer ---")
    print("  " + "".join(f"{'L' + str(l):>6s}" for l in range(L + 1)))
    print("  " + "".join(f"{a:6.3f}" for a in row), flush=True)
    report = {"ckpt": args.ckpt, "probe": row, "attention": {}}

    P = Paths(model)
    row_ids, _ = answer_ids(tok)
    layers = [int(l) for l in args.layers.split(",")]
    x_all = prompts(tok, test)
    labs = [labels(it) for it in test]
    board = torch.tensor([cell_pos(s) for s in range(81)])
    for step in ("letter", "digit"):
        acc = {f"L{l}.{h}": {"pos": [], "neg": [], "near": [], "board": []} for l in layers for h in range(cfg.n_head)}
        for i in range(0, len(test), 100):
            x = x_all[i:i + 100]
            if step == "digit":
                x = torch.cat([x, torch.tensor(row_ids)[[lab["target"] // 9 for lab in labs[i:i + 100]]][:, None]], 1)
            _, cache = P.run(x.to(args.device), save=True)
            for l in layers:
                a = attention(cache, l, P.group)[:, :, -1]  # (B, H, T): from the last position
                for j, lab in enumerate(labs[i:i + 100]):
                    cand, near = candidates(lab)
                    pos = [cell_pos(e) for e, y in cand if y]
                    neg = [cell_pos(e) for e, y in cand if not y]
                    nr = [cell_pos(s) for s in near]
                    for h in range(cfg.n_head):
                        d = acc[f"L{l}.{h}"]
                        if pos:
                            d["pos"].append(a[j, h, pos].mean().item())
                        if neg:
                            d["neg"].append(a[j, h, neg].mean().item())
                        if nr:
                            d["near"].append(a[j, h, nr].mean().item())
                        d["board"].append(a[j, h, board].mean().item())
        out = {hd: {k: sum(v) / max(len(v), 1) for k, v in d.items()} for hd, d in acc.items()}
        report["attention"][step] = out
        print(f"\n--- {step} step: attention per token from the last position on far-proof ends | other block ends |"
              " near safe cells | any board cell; heads with the largest far-proof-end attention ---")
        for hd, r in sorted(out.items(), key=lambda kv: -kv[1]["pos"])[:10]:
            print(f"  {hd:5s} {r['pos']:.4f} | {r['neg']:.4f} | {r['near']:.4f} | {r['board']:.4f}"
                  f"   ratio far-end/other end {r['pos'] / max(r['neg'], 1e-6):5.1f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
