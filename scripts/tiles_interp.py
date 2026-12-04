"""How does the 2048 player choose among the boards each move leads to? Probes, readout heads and orientation.

The 2048 prompt (stage 7d "after" format, the one 10b/10e train on) is the board, then for each move in the fixed order
up, down, left, right the board it leaves; the model answers the move. Unlike Othello and Minesweeper nothing has to
be worked out from neighbours: every candidate is written out, and choosing means comparing four boards. Under the
causal mask a block can be compared only with the blocks before it, so whatever "this move is the one" is written
inside a block should sharpen block by block, and be complete only at the answer.

On held-out positions where all four moves are legal (one fixed token layout):

1. Probe: at the label token of each move's block and at the end of each of its four rows, the residual stream
   entering each layer; a probe per place (shared by the four blocks) for "this block's move is the teacher's", its
   AUROC per block; and at the answer position.
2. Readout: per head of layers 5-9, attention from the answer position to the teacher's block (its 16 cells) against
   the other blocks.
3. Orientation: the 8 symmetries of the square keep the game and the teacher's values (permuted with the moves) but
   move the teacher's move to another block. Within each position, P(teacher's move) and agreement by which block
   (1st..4th) holds it.

    uv run python scripts/tiles_interp.py ckpt/10e-quint-canon-120k.pt --out runs/interp/tiles-10e.json
"""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import auroc
from othello_relay_attention import attention
from othello_seal_paths import Paths
from pinwheel import tiles
from pinwheel.probe import train_probe
from pinwheel.qa import iter_set, prompt_ids

# a symmetry as (transpose first, mirror columns, mirror rows) and how it maps moves
SYMS = [(t, c, r) for t in (0, 1) for c in (0, 1) for r in (0, 1)]


def turn_board(b, sym):
    t, c, r = sym
    if t:
        b = tiles.transpose(b)
    rows = [(b >> (16 * i)) & 0xFFFF for i in range(4)]
    if c:
        rows = [sum(((x >> (4 * j)) & 0xF) << (4 * (3 - j)) for j in range(4)) for x in rows]
    if r:
        rows = rows[::-1]
    return sum(x << (16 * i) for i, x in enumerate(rows))


def turn_move(m, sym):
    t, c, r = sym
    if t:
        m = {"up": "left", "left": "up", "down": "right", "right": "down"}[m]
    if c:
        m = {"left": "right", "right": "left"}.get(m, m)
    if r:
        m = {"up": "down", "down": "up"}.get(m, m)
    return m


def item_for(b, values):
    """Prompt context and teacher for board b with per-move values (dict move -> value)."""
    best = max(values, key=values.get)
    return {"context": tiles.lookahead_text(b), "question": tiles.QUESTION, "answers": [best]}


def layout(tok, items):
    """Token ids (N, T) of prompts sharing one layout, and per block: its label token and its four row ends."""
    ids = [prompt_ids(tok, it["context"], it["question"]) for it in items]
    assert len({len(x) for x in ids}) == 1
    x = torch.tensor(ids)
    toks = [tok.id_to_token(int(t)) for t in ids[0]]
    nl = [i for i, t in enumerate(toks) if t == "Ċ"]
    blocks = []
    for m in tiles.MOVES:
        lab = toks.index("le" if m == "left" else m)
        lab_end = next(i for i in nl if i > lab)  # the newline after "move:"
        rows = [i for i in nl if i > lab_end][:4]  # the newline ending each of the block's rows
        blocks.append({"label": lab, "rows": [r - 1 for r in rows],
                       "cells": [i for i in range(lab_end + 1, rows[3]) if toks[i] != "Ċ"]})
        assert len(blocks[-1]["cells"]) == 16
    return x, blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="tiles-train-fresh-after")
    ap.add_argument("--set", default="tiles-dev-after")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=1200)
    ap.add_argument("--n_sym", type=int, default=1400)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    move_ids = [tok.token_to_id("Ġ" + m) for m in tiles.MOVES]
    legal4 = lambda it: ": -" not in it["context"]  # every move changes the board
    rng = random.Random(16)
    train = rng.sample([it for it in itertools.islice(iter_set(args.train_set), 200_000) if legal4(it)], args.n_train)
    pool = [it for it in iter_set(args.set) if legal4(it)]  # about 2700 held-out positions
    rng.shuffle(pool)
    test, sym_pool = pool[:args.n_test], pool[args.n_test:args.n_test + args.n_sym]
    x_tr, blocks = layout(tok, train)
    x_te, _ = layout(tok, test)
    y_tr = torch.tensor([tiles.MOVES.index(it["answers"][0]) for it in train])
    y_te = torch.tensor([tiles.MOVES.index(it["answers"][0]) for it in test])
    places = ["label", "row 1", "row 2", "row 3", "row 4"]

    @torch.no_grad()
    def resid(x):
        out = []
        for i in range(0, len(x), args.batch_size):
            rs, hooks = {}, []
            for l, b in enumerate(model.blocks):
                hooks.append(b.register_forward_pre_hook(lambda m, a, l=l: rs.__setitem__(l, a[0])))
            hooks.append(model.blocks[-1].register_forward_hook(lambda m, a, o: rs.__setitem__(L, o)))
            try:
                model(x[i:i + args.batch_size].to(args.device))
            finally:
                for h in hooks:
                    h.remove()
            pos = [b["label"] for b in blocks] + [r for b in blocks for r in b["rows"]] + [x.size(1) - 1]
            out.append(torch.stack([rs[l][:, pos] for l in range(L + 1)], 2).half().cpu())  # (B, P, L+1, D)
        return torch.cat(out)

    R_tr, R_te = resid(x_tr), resid(x_te)

    def pidx(place, k):
        return k if place == "label" else 4 + 4 * k + places.index(place) - 1

    report = {"ckpt": args.ckpt, "probe": {}, "answer_probe": [], "attention": {}, "orientation": {}}
    print(f"--- {len(train)} / {len(test)} positions with all four moves legal; teacher's moves {torch.bincount(y_te, minlength=4).tolist()}"
          " (up, down, left, right). Probe AUROC for 'this block's move is the teacher's', per place (rows: the end of"
          " each of the block's rows) and block, at the best layer (and which) ---")
    for place in places:
        best = {m: (0.0, -1) for m in tiles.MOVES}
        for l in range(1, L + 1):
            xs = torch.cat([R_tr[:, pidx(place, kk), l] for kk in range(4)]).float().to(args.device)
            ys = torch.cat([(y_tr == kk) for kk in range(4)]).long().to(args.device)
            perm = torch.randperm(len(ys), generator=torch.Generator().manual_seed(0)).to(args.device)
            va, fi = perm[:len(perm) // 10], perm[len(perm) // 10:]
            p = train_probe(xs[fi], ys[fi, None], 2, xs[va], ys[va, None], max_steps=5000)
            for k, m in enumerate(tiles.MOVES):
                lg = p.logits(R_te[:, pidx(place, k), l].float().to(args.device))[:, 0]
                a = auroc((lg[:, 1] - lg[:, 0]).cpu(), y_te == k)
                if a > best[m][0]:
                    best[m] = (a, l)
        rowrep = {m: {"auroc": a, "layer": l} for m, (a, l) in best.items()}
        report["probe"][place] = rowrep
        print(f"  {place:6s} " + "  ".join(f"{m} {r['auroc']:.3f} (L{r['layer']})" for m, r in rowrep.items()), flush=True)
    for l in range(L + 1):
        xs = R_tr[:, -1, l].float().to(args.device)
        perm = torch.randperm(len(xs), generator=torch.Generator().manual_seed(0)).to(args.device)
        va, fi = perm[:len(perm) // 10], perm[len(perm) // 10:]
        p = train_probe(xs[fi], y_tr.to(args.device)[fi, None], 4, xs[va], y_tr.to(args.device)[va, None], max_steps=5000)
        acc = (p.logits(R_te[:, -1, l].float().to(args.device))[:, 0].argmax(-1).cpu() == y_te).float().mean().item()
        report["answer_probe"].append(acc)
    print("  answer position, 4-way probe accuracy by layer: " + " ".join(f"{a:.3f}" for a in report["answer_probe"]))

    P = Paths(model)
    acc = {}
    with torch.no_grad():
        for i in range(0, len(test), args.batch_size):
            _, cache = P.run(x_te[i:i + args.batch_size].to(args.device), save=True)
            yb = y_te[i:i + args.batch_size]
            for l in range(5, L):
                a = attention(cache, l, P.group)[:, :, -1]  # (B, H, T)
                per_block = torch.stack([a[:, :, blocks[k]["cells"]].sum(-1) for k in range(4)], -1)  # (B, H, 4)
                t = per_block[torch.arange(len(yb)), :, yb]  # (B, H)
                o = (per_block.sum(-1) - t) / 3
                for h in range(cfg.n_head):
                    s = acc.setdefault(f"L{l}.{h}", [0.0, 0.0, 0])
                    s[0] += t[:, h].sum().item()
                    s[1] += o[:, h].sum().item()
                    s[2] += len(yb)
    att = {hd: {"teacher_block": v[0] / v[2], "other_block": v[1] / v[2]} for hd, v in acc.items()}
    report["attention"] = att
    print("--- Attention from the answer position to a block's 16 cells: the teacher's block | the mean other block;"
          " heads with the largest difference ---")
    for hd, r in sorted(att.items(), key=lambda kv: -(kv[1]["teacher_block"] - kv[1]["other_block"]))[:8]:
        print(f"  {hd:5s} {r['teacher_block']:.3f} | {r['other_block']:.3f}  ratio {r['teacher_block'] / max(r['other_block'], 1e-6):.1f}")

    # orientation: each position in 8 orientations, values permuted with the moves
    sym_items, meta = [], []
    for j, it in enumerate(sym_pool):
        b = int(it["board"])
        vals = dict(zip(tiles.MOVES, it["values"]))
        for s in SYMS:
            bt = turn_board(b, s)
            vt = {turn_move(m, s): v for m, v in vals.items()}
            assert sorted(tiles.legal_moves(bt)) == sorted(tiles.MOVES)
            sym_items.append(item_for(bt, vt))
            meta.append((j, tiles.MOVES.index(max(vt, key=vt.get))))
    x_s, _ = layout(tok, sym_items)
    probs = []
    with torch.no_grad():
        for i in range(0, len(x_s), args.batch_size):
            probs.append(torch.softmax(model(x_s[i:i + args.batch_size].to(args.device))[:, -1].float(), -1)[:, move_ids].cpu())
    pr = torch.cat(probs)
    per = {}
    for (j, k), p in zip(meta, pr):
        per.setdefault(j, {kk: [] for kk in range(4)})[k].append((p[k].item(), float(p.argmax().item() == k)))
    print("--- Orientation: P(teacher's move) | agreement by the block holding the teacher's move, paired within"
          " positions that put it in every block ---")
    full = [v for v in per.values() if all(v[k] for k in range(4))]
    for k, m in enumerate(tiles.MOVES):
        pk = sum(sum(z[0] for z in v[k]) / len(v[k]) for v in full) / len(full)
        hk = sum(sum(z[1] for z in v[k]) / len(v[k]) for v in full) / len(full)
        report["orientation"][f"block {k + 1} ({m})"] = {"p_teacher": pk, "agree": hk, "n_positions": len(full)}
        print(f"  block {k + 1} ({m:5s}) P {pk:.3f}  agree {hk:.3f}   (n {len(full)})", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
