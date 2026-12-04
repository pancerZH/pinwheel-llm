"""Where does the cube player know a corner? Piece identity at every sticker, and which corner stickers the answer reads.

cube_interp.py: an edge's identity ("it contains white") is decodable at its later sticker only (0.985 by L8), but
a corner's only weakly (0.6-0.67) wherever its partners are; and patching a corner's earlier stickers hurts the F2L
answer about as much as its last one. Two questions:

1. Is a corner known at some sticker, just not as "contains white"? A probe of the piece itself (which of the 12
   edges or 8 corners) at every sticker of Cross-1 boards (random cubes). A sticker's own colour leaves 4 pieces
   (each colour is on 4 edges and 4 corners), so chance is 0.25. Split by the sticker's own colour (white/yellow or a
   side colour) and by which of its partners come earlier in the text. A side sticker whose other side partner is
   earlier could tell white from yellow by the order of the two colours around the corner (the corner's chirality),
   without seeing the white or yellow sticker.
2. In the F2L stages, which of the target corner's and edge's stickers does the first move read? The answer
   position reads another board's keys and values (all heads of layers 1-9) at one sticker: the corner's 1st, 2nd or
   3rd in the text (split by whether that sticker is the white one), the edge's 1st or 2nd; control: one other
   sticker.

    uv run python scripts/cube_corners.py ckpt/10e-quint-canon-120k.pt --out runs/interp/cube-corners-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from cube_interp import PIECES, TARGETS, pos, state, where
from othello_seal_paths import Paths
from pinwheel import cube
from pinwheel.probe import train_probe
from pinwheel.qa import answer_ids, iter_set, prompt_ids

IDS = {frozenset(c): i for i, c in enumerate(cube.EDGE_COLORS)} | {frozenset(c): i for i, c in enumerate(cube.CORNER_COLORS)}
UD = set("WY")


def group(st, p, k):
    """The sticker's group: own colour kind, and which partners come earlier."""
    own = "white/yellow" if st[k] in UD else "side"
    early = [o for o in p if o != k and pos(o) < pos(k)]
    if len(p) == 2:
        return f"edge, {own}, partner {'earlier' if early else 'later'}"
    if not early:
        return f"corner, {own}, none earlier"
    if len(early) == 2:
        return f"corner, {own}, both earlier"
    return f"corner, {own}, {'white/yellow' if st[early[0]] in UD else 'side'} partner earlier"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="cube8-train-300k")
    ap.add_argument("--test_set", default="cube8-dev")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--n_stage", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    rng = random.Random(19)
    train = rng.sample([it for it in iter_set(args.train_set) if it["subset"] == "Cross-1"], args.n_train)
    test_pool = list(iter_set(args.test_set))
    test = rng.sample([it for it in test_pool if it["subset"] == "Cross-1"], args.n_test)

    @torch.no_grad()
    def collect(items):
        """Residual streams (S, L+1, D) at every non-centre sticker, its piece kind (2 or 3), piece id and group."""
        x = torch.tensor([prompt_ids(tok, it["context"], it["question"]) for it in items])
        res, kind, ys, gs = [], [], [], []
        for i in range(0, len(items), args.batch_size):
            rs, hooks = {}, []
            for l, b in enumerate(model.blocks):
                hooks.append(b.register_forward_pre_hook(lambda m, a, l=l: rs.__setitem__(l, a[0])))
            hooks.append(model.blocks[-1].register_forward_hook(lambda m, a, o: rs.__setitem__(L, o)))
            try:
                model(x[i:i + args.batch_size].to(args.device))
            finally:
                for h in hooks:
                    h.remove()
            bi, pi = [], []
            for j, it in enumerate(items[i:i + args.batch_size]):
                st = state(it)
                for p in PIECES:
                    for k in p:
                        bi.append(j)
                        pi.append(pos(k))
                        kind.append(len(p))
                        ys.append(IDS[frozenset(st[o] for o in p)])
                        gs.append(group(st, p, k))
            bi, pi = torch.tensor(bi, device=args.device), torch.tensor(pi, device=args.device)
            res.append(torch.stack([rs[l][bi, pi] for l in range(L + 1)], 1).half().cpu())
        return torch.cat(res), torch.tensor(kind), torch.tensor(ys), gs

    tr, tr_kind, tr_y, _ = collect(train)
    te, te_kind, te_y, te_g = collect(test)
    report = {"ckpt": args.ckpt, "probe": {}, "patch": {}}
    names = sorted(set(te_g))
    acc = {g: [] for g in names}
    for l in range(L + 1):
        for n, classes in ((2, 12), (3, 8)):
            mtr, mte = tr_kind == n, te_kind == n
            x, y = tr[mtr, l].float().to(args.device), tr_y[mtr].to(args.device)
            perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0)).to(args.device)
            va, fi = perm[:len(perm) // 10], perm[len(perm) // 10:]
            p = train_probe(x[fi], y[fi, None], classes, x[va], y[va, None], max_steps=10_000)
            pred = p.logits(te[mte, l].float().to(args.device))[:, 0].argmax(-1).cpu()
            ok = pred == te_y[mte]
            gsub = [g for g, m in zip(te_g, mte.tolist()) if m]
            for g in names:
                sel = torch.tensor([z == g for z in gsub])
                if sel.any():
                    acc[g].append(ok[sel].float().mean().item())
    report["probe"] = acc
    print("--- Probe of the piece (12 edges / 8 corners) at each sticker on random cubes, accuracy by layer (chance given"
          " the sticker's own colour 0.25) ---")
    print("  " + " " * 46 + "".join(f"{'L' + str(l):>6s}" for l in range(L + 1)))
    for g in names:
        n = sum(z == g for z in te_g)
        print(f"  {g:46s}" + "".join(f"{a:6.3f}" for a in acc[g]) + f"   n {n}", flush=True)

    P = Paths(model)
    heads = [(l, h) for l in range(1, L) for h in range(cfg.n_head)]
    print("\n--- F2L stages: the first move reads another board's keys and values at one sticker: d log P(teacher's first"
          " move) ---")
    for stage in [s for s in TARGETS if s.startswith("F2L")]:
        items = [it for it in test_pool if it["subset"] == stage][:args.n_stage]
        prefix = tok.encode(" " + stage + ":").ids
        x = torch.tensor([prompt_ids(tok, it["context"], it["question"]) + prefix for it in items])
        first = torch.tensor([answer_ids(tok, it["answers"][0].split(":", 1)[1])[0] for it in items])
        sets, white = {}, []
        for j, it in enumerate(items):
            st = state(it)
            corner = sorted(where(st, TARGETS[stage][0]), key=pos)
            edge = sorted(where(st, TARGETS[stage][1]), key=pos)
            others = [pos(k) for k in range(54) if k % 9 != 4 and k not in corner + edge]
            white.append([st[k] == "W" for k in corner])
            for name, q in (("corner 1st", corner[0]), ("corner 2nd", corner[1]), ("corner 3rd", corner[2]),
                            ("edge 1st", edge[0]), ("edge 2nd", edge[1])):
                sets.setdefault(name, []).append(pos(q))
            sets.setdefault("other", []).append(random.Random(j).choice(others))
        white = torch.tensor(white)
        d = {}
        for name, ps in sets.items():
            out = []
            for i in range(0, len(items), args.batch_size):
                xb = x[i:i + args.batch_size].to(args.device)
                fb = first[i:i + args.batch_size]
                m = torch.zeros(xb.shape, dtype=torch.bool)
                m[torch.arange(len(xb)), torch.tensor(ps[i:i + args.batch_size])] = True
                base, cache = P.run(xb, save=True)
                source = {l: tuple(t.roll(1, 0) for t in c) for l, c in cache.items()}
                lg, _ = P.run(xb, patch=heads, source=source, mask=m.to(args.device))
                lp = lambda z: torch.log_softmax(z.float(), -1).cpu()[torch.arange(len(xb)), fb]
                out.append(lp(lg) - lp(base))
            d[name] = torch.cat(out)
        res = {k: v.mean().item() for k, v in d.items()}
        for o, name in enumerate(("corner 1st", "corner 2nd", "corner 3rd")):
            for w in (True, False):
                sel = white[:, o] == w
                res[f"{name}, {'white' if w else 'side'}"] = d[name][sel].mean().item() if sel.any() else float("nan")
        report["patch"][stage] = res
        print(f"  {stage}: " + ", ".join(f"{k} {res[k]:+.3f}" for k in ("edge 1st", "edge 2nd", "other")))
        print("      corner by place in the text, when that sticker is white | a side colour: " + ", ".join(
            f"{n} {res[n + ', white']:+.3f} | {res[n + ', side']:+.3f}" for n in ("corner 1st", "corner 2nd", "corner 3rd")),
            flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
