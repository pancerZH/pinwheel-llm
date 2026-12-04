"""Is a Minesweeper cell's safety computed on its own token, and only when its proof is in view there?

Othello (othello_cell_legality.py): a line's legality is computed on whichever end of it comes later in the text. In
Minesweeper a hidden cell proven safe by the single-cell rules has a proof that reads clue blocks and earlier
deductions; mines_interp.ready_times gives the text position by which all of it has been written. "Near" safe cells
have that position at or before their own token, "far" ones after. If safety is computed where the proof is in
view, a probe at the cell's token should tell near safe cells from unsafe ones and fail on far ones.

On hidden cells next to a revealed clue ("frontier"), at the cell's token, the residual stream entering each layer:
a linear probe for "proven safe" trained on all of them, its AUROC against the unsafe cells for near, far and
coupled-only safe cells separately; a probe trained on far cells alone, to give them their best chance; and the
neurons (Cohen's d, near or far safe against unsafe). Behaviour: on single-tier boards, whether the model opens the
teacher's cell when that cell is near or far.

    uv run python scripts/mines_cell_safety.py ckpt/10e-quint-canon-120k.pt --out runs/interp/mines-safety-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import answer_ids, cell_logp, cell_pos, labels, prompts, ready_times
from othello_cell_legality import auroc, cohen
from pinwheel import mines
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set

KINDS = ("unsafe", "near", "far", "coupled")


def kind(lab, T, s):
    if s not in lab["safe"]:
        return "unsafe"
    if s not in lab["single"]:
        return "coupled"
    return "near" if T[s] <= s else "far"


@torch.no_grad()
def collect(model, tok, items, device, batch_size=100):
    L = len(model.blocks)
    x_all = prompts(tok, items)
    res, hid, ks = [], [], []
    for i in range(0, len(items), batch_size):
        x = x_all[i:i + batch_size].to(device)
        rs, hs, hooks = {}, {}, []
        for l, b in enumerate(model.blocks):
            hooks.append(b.register_forward_pre_hook(lambda m, a, l=l: rs.__setitem__(l, a[0])))
            hooks.append(b.mlp.w_down.register_forward_pre_hook(lambda m, a, l=l: hs.__setitem__(l, a[0])))
        hooks.append(model.blocks[-1].register_forward_hook(lambda m, a, o: rs.__setitem__(L, o)))
        try:
            model(x)
        finally:
            for h in hooks:
                h.remove()
        bi, pi = [], []
        for j, it in enumerate(items[i:i + batch_size]):
            lab = labels(it)
            T = ready_times(lab)
            vis = lab["vis"]
            for s in range(81):
                if vis[s] == -1 and any(vis[u] > 0 for u in mines.NEIGHBORS[s]):
                    bi.append(j)
                    pi.append(cell_pos(s))
                    ks.append(KINDS.index(kind(lab, T, s)))
        bi, pi = torch.tensor(bi, device=device), torch.tensor(pi, device=device)
        res.append(torch.stack([rs[l][bi, pi] for l in range(L + 1)], 1).half().cpu())
        hid.append(torch.stack([hs[l][bi, pi] for l in range(L)], 1).half().cpu())
    return torch.cat(res), torch.cat(hid), torch.tensor(ks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="mines-train-100k")
    ap.add_argument("--test_set", default="mines-dev")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    rng = random.Random(0)
    train = rng.sample(list(iter_set(args.train_set)), args.n_train)
    test = rng.sample(list(iter_set(args.test_set)), args.n_test)
    tr, te = collect(model, tok, train, args.device), collect(model, tok, test, args.device)
    counts = {k: int((te[2] == i).sum()) for i, k in enumerate(KINDS)}
    print(f"{len(tr[2])} frontier cells on {args.n_train} training boards, {len(te[2])} on {args.n_test} held-out: {counts}")
    report = {"ckpt": args.ckpt, "counts": counts, "probe_all": {}, "probe_far": [], "neurons": {}, "behaviour": {}}

    def fit(mask_tr, y_tr, l):
        idx = mask_tr.nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))]
        va, fi = idx[:len(idx) // 10], idx[len(idx) // 10:]
        x = tr[0][:, l].to(args.device)
        return train_probe(x[fi], y_tr[fi, None].long().to(args.device), 2, x[va], y_tr[va, None].long().to(args.device),
                           max_steps=20_000)

    def score(p, l):
        lg = p.logits(te[0][:, l].to(args.device))[:, 0]
        return (lg[:, 1] - lg[:, 0]).cpu()

    unsafe_te = te[2] == 0
    rows = {k: [] for k in KINDS[1:]}
    far_rows = []
    for l in range(L + 1):
        sc = score(fit(torch.ones_like(tr[2], dtype=torch.bool), tr[2] > 0, l), l)
        for i, k in enumerate(KINDS[1:], 1):
            m = unsafe_te | (te[2] == i)
            rows[k].append(auroc(sc[m], te[2][m] == i))
        mf = (tr[2] == 0) | (tr[2] == 2)
        scf = score(fit(mf, tr[2] == 2, l), l)
        m = unsafe_te | (te[2] == 2)
        far_rows.append(auroc(scf[m], te[2][m] == 2))
    print("\n--- Probe AUROC at the cell token, each kind of safe cell against the unsafe ones, by layer (resid entering"
          " the layer; last = after the last) ---")
    print("  probe / kind        " + "".join(f"{'L' + str(l):>6s}" for l in range(L + 1)))
    for k, r in rows.items():
        print(f"  any-safe / {k:8s} " + "".join(f"{a:6.3f}" for a in r))
    print(f"  far-only / far      " + "".join(f"{a:6.3f}" for a in far_rows), flush=True)
    report["probe_all"], report["probe_far"] = rows, far_rows

    print("\n--- Neurons at the cell token: number with |Cohen's d| > 1 (safe kind vs unsafe) per layer, held-out ---")
    for i, k in enumerate(KINDS[1:], 1):
        m = unsafe_te | (te[2] == i)
        d = cohen(te[1], m, te[2] == i)
        per = [(d[l].abs() > 1).sum().item() for l in range(L)]
        report["neurons"][k] = per
        print(f"  {k:8s} {per}", flush=True)

    # behaviour on single-tier boards by where the teacher's cell's proof is complete
    x_all = prompts(tok, test)
    row_ids, col_ids = answer_ids(tok)
    hit = {"near": [], "far": []}
    with torch.no_grad():
        for i in range(0, len(test), 100):
            lp = cell_logp(model, x_all[i:i + 100].to(args.device), row_ids, col_ids).cpu()
            for j, it in enumerate(test[i:i + 100]):
                lab = labels(it)
                if lab["tier"] != "single":
                    continue
                t = lab["target"]
                k = "near" if ready_times(lab)[t] <= t else "far"
                hit[k].append((lp[j].argmax().item() == t, lp[j, t].exp().item(),
                               lp[j].exp()[[s for s in range(81) if lab["vis"][s] == -1 and s not in lab["safe"]]].sum().item()))
    print("\n--- Single-tier boards by the teacher's cell: top cell = teacher's | mean P(teacher's) | mass on unsafe ---")
    for k, v in hit.items():
        v = torch.tensor(v, dtype=torch.float)
        report["behaviour"][k] = {"n": len(v), "top": v[:, 0].mean().item(), "p": v[:, 1].mean().item(),
                                  "unsafe_mass": v[:, 2].mean().item()}
        r = report["behaviour"][k]
        print(f"  {k:5s} n={r['n']:5d}  {r['top']:.4f} | {r['p']:.4f} | {r['unsafe_mass']:.5f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
