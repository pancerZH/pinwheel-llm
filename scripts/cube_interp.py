"""Where does the cube player find its pieces? Piece identity across faces, and who reads it.

The cube prompt lists the 54 stickers face by face (U R F D L B), so a piece's two or three stickers lie on different
lines, often far apart, and a sticker alone shows one colour. A piece is known only once all its stickers are in view:
by the causal mask, at its last sticker in the text. That is the rule found on the Othello and Minesweeper boards,
here with no board geometry to lean on.

1. Probes at sticker tokens: "this sticker's piece contains white" on green, red, blue and orange stickers (whose own
   colour says nothing about it: each is on one white edge out of four, one white corner out of two), split by
   whether the piece's other stickers come before this one in the text or after. On Cross-1 boards only: those are
   random cubes, while at later stages solved pieces sit in their home slots and a sticker's place gives them away.
2. Readout: for the Cross and F2L stages, the teacher's moves depend on where two pieces are (the two cross edges, or
   the slot's corner and edge). Per head of layers 3-9, attention from the position that names the first move to
   those pieces' last stickers, to their earlier stickers, and to other stickers.
3. Causal: the keys and values the last position reads at those stickers, in every head of layers 1-9, replaced by
   another board's (same stage): at the pieces' last stickers, at their earlier stickers, or at as many other
   stickers; the drop in log P(teacher's first move token).

    uv run python scripts/cube_interp.py ckpt/10e-quint-canon-120k.pt --out runs/interp/cube-10e.json
"""

import argparse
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
from pinwheel import cube
from pinwheel.probe import train_probe
from pinwheel.qa import answer_ids, iter_set, prompt_ids

SIDE = set("GRBO")
TARGETS = {"Cross-1": [{"W", "G"}, {"W", "R"}], "Cross-2": [{"W", "B"}, {"W", "O"}],
           "F2L-1": [{"W", "G", "R"}, {"G", "R"}], "F2L-2": [{"W", "G", "O"}, {"G", "O"}],
           "F2L-3": [{"W", "B", "O"}, {"B", "O"}], "F2L-4": [{"W", "B", "R"}, {"B", "R"}]}
PIECES = list(cube.EDGE_SLOTS) + list(cube.CORNER_SLOTS)


def pos(k):
    return 4 + 12 * (k // 9) + k % 9


def state(item):
    return "".join(line.split(":")[1].replace(" ", "") for line in item["context"].splitlines())


def where(st, colours):
    """Sticker indices of the piece with these colours."""
    return next(p for p in PIECES if {st[k] for k in p} == colours)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--train_set", default="cube8-train-300k")
    ap.add_argument("--test_set", default="cube8-dev")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--probe_stage", default="Cross-1",
                    help="boards for part 1: Cross-1 boards are random cubes, so a sticker's place says nothing of its piece")
    ap.add_argument("--n_stage", type=int, default=300, help="boards per Cross/F2L stage for parts 2 and 3")
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    L = len(model.blocks)
    rng = random.Random(17)
    train = rng.sample([it for it in iter_set(args.train_set) if it["subset"] == args.probe_stage], args.n_train)
    test_pool = list(iter_set(args.test_set))
    test = rng.sample([it for it in test_pool if it["subset"] == args.probe_stage], args.n_test)

    @torch.no_grad()
    def collect(items):
        x = torch.tensor([prompt_ids(tok, it["context"], it["question"]) for it in items])
        res, rows = [], []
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
                        if st[k] not in SIDE:
                            continue
                        others = [o for o in p if o != k]
                        n_before = sum(pos(o) < pos(k) for o in others)
                        bi.append(j)
                        pi.append(pos(k))
                        rows.append((len(p), n_before, len(others), any(st[o] == "W" for o in others)))
            bi, pi = torch.tensor(bi, device=args.device), torch.tensor(pi, device=args.device)
            res.append(torch.stack([rs[l][bi, pi] for l in range(L + 1)], 1).half().cpu())
        return torch.cat(res), torch.tensor(rows)

    tr, tr_lab = collect(train)
    te, te_lab = collect(test)
    report = {"ckpt": args.ckpt, "probe": {}, "attention": {}, "causal": {}}
    print(f"--- Probe 'this sticker's piece contains white' at green/red/blue/orange stickers, AUROC by layer; split by"
          f" how many of the piece's other stickers come earlier in the text ({len(te_lab)} held-out stickers) ---")
    groups = {"edge, partner later": (2, 0), "edge, partner earlier": (2, 1),
              "corner, both later": (3, 0), "corner, one earlier": (3, 1), "corner, both earlier": (3, 2)}
    rows = {g: [] for g in groups}
    for l in range(L + 1):
        perm = torch.randperm(len(tr_lab), generator=torch.Generator().manual_seed(0))
        va, fi = perm[:len(perm) // 10], perm[len(perm) // 10:]
        x = tr[:, l].float().to(args.device)
        y = tr_lab[:, 3].long().to(args.device)
        p = train_probe(x[fi], y[fi, None], 2, x[va], y[va, None], max_steps=10_000)
        lg = p.logits(te[:, l].float().to(args.device))[:, 0]
        sc = (lg[:, 1] - lg[:, 0]).cpu()
        for g, (n, b) in groups.items():
            m = (te_lab[:, 0] == n) & (te_lab[:, 1] == b)
            rows[g].append(auroc(sc[m], te_lab[m, 3].bool()))
    print("  group                   " + "".join(f"{'L' + str(l):>6s}" for l in range(L + 1)))
    for g, r in rows.items():
        n, b = groups[g]
        m = (te_lab[:, 0] == n) & (te_lab[:, 1] == b)
        print(f"  {g:22s}  " + "".join(f"{a:6.3f}" for a in r) + f"   n {int(m.sum())}", flush=True)
    report["probe"] = rows

    # parts 2 and 3: the position that names the first move, per stage
    P = Paths(model)
    by_stage = {}
    for it in test_pool:
        if it["subset"] in TARGETS and len(by_stage.setdefault(it["subset"], [])) < args.n_stage:
            by_stage[it["subset"]].append(it)
    att = {}
    for stage, items in by_stage.items():
        prefix = tok.encode(" " + stage + ":").ids
        x = torch.tensor([prompt_ids(tok, it["context"], it["question"]) + prefix for it in items])
        first = torch.tensor([answer_ids(tok, it["answers"][0].split(":", 1)[1])[0] for it in items])
        assert all(answer_ids(tok, it["answers"][0])[:len(prefix)] == prefix for it in items)
        last, early = torch.zeros(x.shape, dtype=torch.bool), torch.zeros(x.shape, dtype=torch.bool)
        other = torch.zeros(x.shape, dtype=torch.bool)
        for j, it in enumerate(items):
            st = state(it)
            for colours in TARGETS[stage]:
                ks = sorted(where(st, colours), key=pos)
                last[j, pos(ks[-1])] = True
                for k in ks[:-1]:
                    early[j, pos(k)] = True
            others = [pos(k) for k in range(54) if k % 9 != 4 and not last[j, pos(k)] and not early[j, pos(k)]]
            n = int(last[j].sum())
            for q in random.Random(j).sample(others, n):
                other[j, q] = True
        stats = {}
        for i in range(0, len(items), args.batch_size):
            xb = x[i:i + args.batch_size].to(args.device)
            sl = slice(i, i + args.batch_size)
            base, cache = P.run(xb, save=True)
            base_lp = torch.log_softmax(base.float(), -1).cpu()[torch.arange(len(xb)), first[sl]]
            for l in range(3, L):
                a = attention(cache, l, P.group)[:, :, -1]
                for name, m in (("last", last[sl]), ("earlier", early[sl]), ("other", other[sl])):
                    v = (a * m[:, None, :]).sum(-1) / m.sum(-1, keepdim=True)
                    s = stats.setdefault(f"L{l}", {}).setdefault(name, torch.zeros(cfg.n_head))
                    s += v.sum(0)
            source = {l: tuple(t.roll(1, 0) for t in c) for l, c in cache.items()}
            heads = [(l, h) for l in range(1, L) for h in range(cfg.n_head)]
            for name, m in (("last", last[sl]), ("earlier", early[sl]), ("other", other[sl])):
                lg, _ = P.run(xb, patch=heads, source=source, mask=m.to(args.device))
                lp = torch.log_softmax(lg.float(), -1).cpu()[torch.arange(len(xb)), first[sl]]
                report["causal"].setdefault(stage, {}).setdefault(name, []).extend((lp - base_lp).tolist())
        att[stage] = {lname: {k: (v / len(items)).tolist() for k, v in d.items()} for lname, d in stats.items()}
    report["attention"] = att
    print("\n--- Per stage, from the position naming the first move: the heads that look most at the two pieces' last"
          " stickers (per token: last | earlier | other stickers); then the change in log P(teacher's first move) when"
          " the last position reads another board's keys and values there (all heads of layers 1-9) ---")
    for stage in by_stage:
        cands = [(att[stage][f"L{l}"]["last"][h], att[stage][f"L{l}"]["earlier"][h], att[stage][f"L{l}"]["other"][h],
                  f"L{l}.{h}") for l in range(3, L) for h in range(cfg.n_head)]
        top = sorted(cands, reverse=True)[:4]
        c = {k: sum(v) / len(v) for k, v in report["causal"][stage].items()}
        report["causal"][stage] = {k: {"mean": c[k], "n": len(report["causal"][stage][k])} for k in c}
        print(f"  {stage:8s} heads: " + ", ".join(f"{t[3]} {t[0]:.3f}|{t[1]:.3f}|{t[2]:.3f}" for t in top))
        print(f"           patched: last stickers {c['last']:+.3f}, earlier stickers {c['earlier']:+.3f},"
              f" other stickers {c['other']:+.3f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
