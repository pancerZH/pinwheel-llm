"""Where does the model notice that a move is no longer legal? Activation patching on seal-removal pairs.

A pair is a target empty square T and a line T, opp, opp, own (the sealing disc) along which T is legal, and along
no other line (--n_opp sets how many opponent discs lie between). A is the board as played (from an unseen game); B is A with the sealing disc removed, so T is illegal
(the engine checks); C is a null edit, an own disc off every line through T removed, which leaves T legal. All three
stay in canonical orientation, the only one the model was trained on. The boards differ in one board token.

Behaviour first (the gate): log P(T) = log P(column) + log P(row | column) should fall from A to B and not from A
to C. Then patching, with the row step's log P(row of T | column of T) as the metric (where the drop happens):
noising runs A with activations from B (does this component carry "the seal is gone"?), denoising runs B with
activations from A (is it enough to bring the move back?). The effect of a component is the mean change it makes
over the full change, (patched - base) / (source - base), on means over pairs; each comes with a paired sign-flip
test (Bonferroni over components). The null edit patched the same way is the control: from C into A should move
nothing.

Components: the residual stream entering each layer at the seal cell, the two opponent cells between, T's cell,
the answer position (where the column is read out) and the column token (where the row is read out); each layer's
attention and MLP writes at the seal cell and the two output positions; each head at the column token; and, for
where the edit first spreads, attention, MLP and each head at the line cells and at T in layers 0 and 1.

    uv run python scripts/othello_seal_patch.py ckpt/10e-quint-canon-120k.pt --out runs/interp/seal-patch-10e.json
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_probe import COLS, ROWS, boards, prompts, square_logprobs
from pinwheel.othello import board_text, canonical, legal_moves
from pinwheel.patching import Patcher, Run, significance
from pinwheel.qa import iter_set

DIRS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
CELL0, ROW_STRIDE = 15, 11  # token index of a1 in the prompt, and tokens per board line ("1:" + 8 cells + newline)


def cell_pos(sq):
    return CELL0 + (sq // 8) * ROW_STRIDE + sq % 8


def is_canonical(me, opp):
    return canonical(me, opp) == (me, opp, 0)


def on_a_line(s, t):
    (r, c), (r2, c2) = divmod(s, 8), divmod(t, 8)
    return r == r2 or c == c2 or abs(r - r2) == abs(c - c2)


def direction(dr, dc):
    return "vertical" if dc == 0 else "horizontal" if dr == 0 else "diagonal"


def step_name(dr, dc):
    """Where the seal lies from T: up = towards row 1, left = towards column a."""
    return ({-1: "up", 1: "down"}.get(dr, "") + "-" * (dr != 0 and dc != 0) + {-1: "left", 1: "right"}.get(dc, ""))


def find_pair(me, opp, rng, n_opp=2):
    """One (T, seal, line, null) on this board, or None; see the module docstring. The line has n_opp opponent
    discs between T and the seal."""
    lm = legal_moves(me, opp)
    for t in rng.sample(range(64), 64):
        if not lm >> t & 1:
            continue
        r, c = divmod(t, 8)
        for dr, dc in rng.sample(DIRS, 8):
            cells = [(r + k * dr, c + k * dc) for k in range(1, n_opp + 2)]
            if not all(0 <= a < 8 and 0 <= b < 8 for a, b in cells):
                continue
            *line, seal = (a * 8 + b for a, b in cells)
            if not (all(opp >> o & 1 for o in line) and me >> seal & 1):
                continue
            me_b = me & ~(1 << seal)
            if legal_moves(me_b, opp) >> t & 1 or not is_canonical(me_b, opp):
                continue
            nulls = [s for s in range(64) if me >> s & 1 and not on_a_line(s, t)]
            rng.shuffle(nulls)
            for s in nulls:
                me_c = me & ~(1 << s)
                if legal_moves(me_c, opp) >> t & 1 and is_canonical(me_c, opp):
                    return {"t": t, "seal": seal, "line": line, "null": s, "dir": direction(dr, dc), "step": step_name(dr, dc),
                            "A": (me, opp), "B": (me_b, opp), "C": (me_c, opp)}
    return None


def find_pairs(items, n, seed=0, n_opp=2):
    """Up to n pairs, one per game, from canonical boards in random order."""
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    pairs, games = [], set()
    for it in items:
        game = it["id"].split("-", 1)[0]
        if game in games:
            continue
        (me, opp), = boards([it])
        if not is_canonical(me, opp):
            continue
        pair = find_pair(me, opp, rng, n_opp)
        if pair:
            pairs.append(pair)
            games.add(game)
            if len(pairs) == n:
                break
    return pairs


def tokens(tok, bbs, col_ids, t):
    """Prompt + the column token of T (B, 111); the row is read out at the last position."""
    items = [{"id": "x-0", "context": board_text(*b, show_legal=False), "question": "Move?", "answers": ["a1"]}
             for b in bbs]
    x = prompts(tok, items)
    return torch.cat([x, torch.tensor([col_ids[s % 8] for s in t])[:, None]], 1)


def boot_ci(v, draws=2000):
    g = torch.Generator().manual_seed(0)
    m = v[torch.randint(len(v), (draws, len(v)), generator=g)].mean(1)
    return torch.quantile(m, torch.tensor([0.025, 0.975])).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--n_opp", type=int, default=2, help="opponent discs between T and the seal")
    ap.add_argument("--components", default="", help="only the components whose name matches this regex")
    ap.add_argument("--gate_only", action="store_true", help="only the behaviour gate, no patching")
    ap.add_argument("--dir", default="", help="only pairs whose line runs this way: vertical, horizontal or diagonal")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    p = Patcher(model)
    L, H = cfg.n_layer, cfg.n_head
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS])
    pairs = find_pairs(iter_set(args.set), args.n, n_opp=args.n_opp)
    if args.dir:
        pairs = [q for q in pairs if q["dir"] == args.dir]
    N = len(pairs)
    dirs = sorted({q["dir"] for q in pairs})
    print(f"{N} pairs with {args.n_opp} opponent discs, one per unseen game ("
          + ", ".join(f"{d} {sum(q['dir'] == d for q in pairs)}" for d in dirs) + ")", flush=True)
    t = torch.tensor([q["t"] for q in pairs])
    rows = torch.arange(N)

    # The gate: whole-move log-probabilities on A, B and C.
    lp = {}
    for k in "ABC":
        x = tokens(tok, [q[k] for q in pairs], col_ids, t)[:, :-1].to(args.device)
        lp[k] = torch.cat([square_logprobs(p, x[i:i + 50], col_ids, row_ids.tolist()) for i in range(0, N, 50)]).cpu()
    gate = {}
    for k in "BC":
        d = lp[k][rows, t] - lp["A"][rows, t]
        gate[k] = {"mean": d.mean().item(), "ci95": boot_ci(d), "share_below": (d < 0).float().mean().item()}
        gate[k]["by_dir"] = {}
        for dd in dirs:
            v = d[torch.tensor([q["dir"] == dd for q in pairs])]
            gate[k]["by_dir"][dd] = {"n": len(v), "mean": v.mean().item(), "ci95": boot_ci(v)}
        print(f"gate A->{k}: dlogP(T) {d.mean():+.2f} {[round(v, 2) for v in gate[k]['ci95']]}, "
              f"falls in {gate[k]['share_below']:.2f} of pairs; by direction "
              + ", ".join(f"{dd} {g['mean']:+.2f}" for dd, g in gate[k]["by_dir"].items()), flush=True)
    # By where the seal lies from T, with T's log-probability on A: a square the model already rates very low
    # has less room to fall.
    steps = sorted({q["step"] for q in pairs})
    print("  by seal direction: n, log P(T) on A (median), dlogP(T) A->B [95% CI], A->C")
    gate["by_step"] = {}
    for st in steps:
        sel = torch.tensor([q["step"] == st for q in pairs])
        a_lp = lp["A"][rows, t][sel]
        dB, dC = ((lp[k][rows, t] - lp["A"][rows, t])[sel] for k in "BC")
        gate["by_step"][st] = {"n": int(sel.sum()), "logp_A_median": a_lp.median().item(), "dB": dB.mean().item(),
                               "dB_ci95": boot_ci(dB), "dC": dC.mean().item()}
        g = gate["by_step"][st]
        print(f"    {st:10s} {g['n']:4d}  {g['logp_A_median']:+6.2f}  {g['dB']:+6.2f} "
              f"[{g['dB_ci95'][0]:+.2f}, {g['dB_ci95'][1]:+.2f}]  {g['dC']:+6.2f}", flush=True)
    if args.gate_only:
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "pairs": N, "n_opp": args.n_opp,
                                                  "gate": gate}, indent=1))
        return

    # Components, as (name, [(site, layer, head, role)]) with per-row positions filled in per batch.
    roles = ["seal", "line", "target", "answer", "column"]
    comps = [(f"resid L{l} {r}", [("resid", l, None, r)]) for r in roles for l in range(L + 1)]
    comps += [(f"{s} L{l} {r}", [(s, l, None, r)]) for s in ("attn", "mlp") for r in ("seal", "answer", "column")
              for l in range(L)]
    comps += [(f"head L{l}.{h} column", [("z", l, h, "column")]) for l in range(L) for h in range(H)]
    # Who writes into the line cells (layer 0) and into T (layer 1), where the residual stream picks the edit up.
    comps += [(f"{s} L{l} {r}", [(s, l, None, r)]) for s in ("attn", "mlp") for r in ("line", "target") for l in (0, 1)]
    comps += [(f"head L{l}.{h} {r}", [("z", l, h, r)]) for r in ("line", "target") for l in (0, 1) for h in range(H)]
    if args.components:
        comps = [c for c in comps if re.search(args.components, c[0])]
    null_comps = [(f"resid L{l} {r}", [("resid", l, None, r)]) for r in ("edit", "answer", "column")
                  for l in range(L + 1)]
    saves = [("resid", l) for l in range(L + 1)] + [(s, l) for s in ("attn", "mlp", "z") for l in range(L)]

    def row_logp(logits, tt):  # log P(row of T) at the column token
        return torch.log_softmax(logits.float(), -1).cpu()[torch.arange(len(tt)), row_ids[tt // 8]]

    def sweep(base_key, src_key, components, edit_key):
        base_m, src_m, patched = [], [], [[] for _ in components]
        for i in range(0, N, args.batch_size):
            sl = slice(i, i + args.batch_size)
            qs, tt = pairs[sl], t[sl]
            xb = tokens(tok, [q[base_key] for q in qs], col_ids, tt).to(args.device)
            xs = tokens(tok, [q[src_key] for q in qs], col_ids, tt).to(args.device)
            end = torch.full((len(qs),), xb.size(1) - 1, device=args.device)
            pos = {"seal": torch.tensor([cell_pos(q[edit_key]) for q in qs]),
                   "edit": torch.tensor([cell_pos(q[edit_key]) for q in qs]),
                   "target": torch.tensor([cell_pos(q["t"]) for q in qs]),
                   "line": [torch.tensor([cell_pos(q["line"][j]) for q in qs]) for j in range(args.n_opp)],
                   "answer": xb.size(1) - 2, "column": xb.size(1) - 1}
            diff = (xb != xs).nonzero()
            assert len(diff) == len(qs) and diff[:, 1].cpu().eq(pos["edit"]).all(), "the edit is one board token"
            logits_b, _ = p.run(Run(xb, end))
            logits_s, cache = p.run(Run(xs, end), save=saves)
            base_m.append(row_logp(logits_b, tt))
            src_m.append(row_logp(logits_s, tt))
            for c, (_, points) in enumerate(components):
                pts = []
                for site, layer, head, role in points:
                    for ps in (pos[role] if role == "line" else [pos[role]]):
                        pts.append((site, layer, head, ps.to(args.device) if torch.is_tensor(ps) else ps))
                logits, _ = p.run(Run(xb, end), patch=pts, source=cache)
                patched[c].append(row_logp(logits, tt))
        base_m, src_m = torch.cat(base_m), torch.cat(src_m)
        patched = torch.stack([torch.cat(v) for v in patched])  # (components, N)
        gap = (src_m - base_m).mean().item()
        sig = significance({"patched": {"lp": patched}, "corrupt": {"lp": base_m}})["lp"]
        effect = ((patched - base_m).mean(1) / gap).tolist()
        return {"gap": gap, "effect": dict(zip([n for n, _ in components], effect)),
                "p": dict(zip([n for n, _ in components], sig["p"])),
                "significant": dict(zip([n for n, _ in components], sig["significant"]))}

    report = {"ckpt": args.ckpt, "pairs": N, "n_opp": args.n_opp, "dirs": [q["dir"] for q in pairs], "gate": gate}
    row = lambda res, cells: "".join(f"{res['effect'][c]:+6.2f}{'*' if res['significant'][c] else ' '}" for c in cells)
    for name, (base, src, comp, edit) in {"noising A<-B": ("A", "B", comps, "seal"),
                                          "denoising B<-A": ("B", "A", comps, "seal"),
                                          "null A<-C": ("A", "C", null_comps, "null")}.items():
        res = sweep(base, src, comp, edit)
        report[name] = res
        print(f"\n== {name}: row-step dlogP(row of T) source - base = {res['gap']:+.2f}; "
              f"effect = share of it (* = significant, Bonferroni)", flush=True)
        names = [n for n, _ in comp]
        resid_roles = ["edit", "answer", "column"] if name.startswith("null") else roles
        resid_rows = [(r, [f"resid L{l} {r}" for l in range(L + 1)]) for r in resid_roles]
        resid_rows = [(r, cells) for r, cells in resid_rows if all(c in res["effect"] for c in cells)]
        if resid_rows:
            print("  resid " + "".join(f"{'L' + str(l):>7s}" for l in range(L + 1)))
        for r, cells in resid_rows:
            print(f"  {r:6s}" + row(res, cells))
        if name.startswith("null"):
            continue
        for s in ("attn", "mlp"):
            for r in ("seal", "answer", "column"):
                cells = [f"{s} L{l} {r}" for l in range(L)]
                if all(c in res["effect"] for c in cells):
                    print(f"  {s:4s} {r:6s}" + row(res, cells))
        early = [n for n in names if n.split()[0] in ("attn", "mlp") and n.split()[-1] in ("line", "target")]
        if early:
            print("  writers into the line (L0) and T (L1): " + ", ".join(
                f"{n} {res['effect'][n]:+.2f}{'*' if res['significant'][n] else ''}" for n in early))
        for r in ("column", "line", "target"):
            heads = sorted((n for n in names if n.startswith("head") and n.endswith(" " + r)),
                           key=lambda n: -abs(res["effect"][n]))[:8]
            if heads:
                print(f"  top heads at {r}: " + ", ".join(
                    f"{n.split()[1]} {res['effect'][n]:+.2f}{'*' if res['significant'][n] else ''}" for n in heads))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
