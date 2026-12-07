"""Stage 14u: watch the base at play and ask who writes legality, and from how many games that can be told.

On 11d the empty cell's own token carries every line's legality by block 4, and what the answer reads there is the
legality "bus" u: the residual entering block 4 at a legal empty cell minus that at an illegal one (mean difference).
The residual is a sum, embedding + every attention head's and every MLP neuron's output in blocks 0-3, so its
component along u splits exactly into each part's share:

  neuron j of block l   act_j (w_down[:, j] . u^)       head h of block l   y_h (w_o[:, h] . u^)       the embedding

and each part's Delta = its mean at the legal cells minus at the illegal empty cells adds up to the whole. Reported,
on --ref_games whole games of the normal rule (count_plant.game_items):

  - how concentrated the writing is: the share of the whole Delta in the top k parts (by Delta), by kind and block
  - the top writers, and what each one tracks at the empty cells: its correlation with "legal" (any line), with the
    number of lines, with each line's own legality, and how much of its variance each explains (R^2 of the eight
    lines, of "legal", of the count); a part that only follows the OR of the lines is a different thing from one
    that follows a line, which is what the compiled rules build on
  - for each line, the part that tracks it best

Then, from the first --curve_games games (disjoint from the reference), the same estimates from G games for G in
--sizes, against the reference: the bus direction's cosine, the rank correlation of the parts' Delta, the overlap of
the top 50, the reference share those top 50 cover, and how many lines get the same best part. Each G is drawn as
many times as the pool allows (at most --draws). The per-game sums are kept, so any subset costs nothing.

    uv run python scripts/observe_bus.py ckpt/11d-quint-bidir-canon-120k.pt --out runs/interp/observe-bus-11d.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.interp.common import load_ckpt, prompts
from pinwheel.interp.othello import NAMES, boards

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, POS, game_items, line_count, part_labels, token_types  # noqa: E402

BLOCK = 4  # the bus is read entering this block


@torch.no_grad()
def parts(model, x):
    """(B, T, P) every part's output along u^ (set later), and (B, T, D) the residual entering BLOCK; P = blocks 0..3
    x (n_head heads + d_ff neurons) + the embedding."""
    got = {}
    hs = []
    for l in range(BLOCK):
        blk = model.blocks[l]
        hs.append(blk.attn.wo.register_forward_pre_hook(lambda m, a, l=l: got.__setitem__(("a", l), a[0])))
        hs.append(blk.mlp.register_forward_pre_hook(lambda m, a, l=l: got.__setitem__(("m", l), a[0])))
    hs.append(model.blocks[BLOCK].register_forward_pre_hook(lambda m, a: got.__setitem__("r", a[0])))
    try:
        model(x, last=True)
    finally:
        for h in hs:
            h.remove()
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--ref_games", type=int, default=300)
    ap.add_argument("--curve_games", type=int, default=100)
    ap.add_argument("--sizes", default="1,2,5,10,20,50,100")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.set_grad_enabled(False)  # the weights' grads would keep every game's activations alive
    model, _, tok = load_ckpt(args.ckpt, "cuda")
    model.eval()
    cfg = model.cfg
    H, hd, d_ff = cfg.n_head, cfg.attn_head_dim(), cfg.d_ff
    names = [f"L{l}.h{h}" for l in range(BLOCK) for h in range(H)] + \
            [f"L{l}.n{j}" for l in range(BLOCK) for j in range(d_ff)] + ["emb"]
    P = len(names)
    games = game_items(args.curve_games + args.ref_games)  # the curve's games first, then the reference
    K = 10  # labels at an empty cell: the eight lines, legal (any line), the count

    # pass 1: u from the reference games, and per game the residual sums that give u from any subset
    def batches(g_items):
        bb = boards(g_items)
        x = prompts(tok, g_items).cuda()
        empty = torch.stack([token_types(me, opp)[:, 0] for me, opp in bb]).cuda()
        Y8 = torch.stack([part_labels(me, opp, "cell8") for me, opp in bb]).cuda().float()
        cnt = torch.stack([line_count(me, opp, LINES["normal"]) for me, opp in bb]).cuda()
        return x, empty, torch.cat([Y8, (cnt > 0).float()[..., None], cnt[..., None]], -1)

    res_sums = []  # per game: (sum of the residual at legal cells, count, at illegal empty cells, count)
    data = []
    for g in games:
        x, empty, Y = batches(g)
        r = parts(model, x)["r"].float()[:, POS]  # (n, 64, D); in float32 throughout, so the parts add up exactly
        leg = empty & (Y[..., 8] > 0)
        ill = empty & (Y[..., 8] == 0)
        res_sums.append((r[leg].double().sum(0), int(leg.sum()), r[ill].double().sum(0), int(ill.sum())))
        data.append((x, empty, Y))

    def bus(idx):
        sl = sum(res_sums[i][0] for i in idx) / sum(res_sums[i][1] for i in idx)
        si = sum(res_sums[i][2] for i in idx) / sum(res_sums[i][3] for i in idx)
        return (sl - si).float()

    ref = list(range(args.curve_games, len(games)))
    u = bus(ref)
    uh = u / u.norm()
    w_head = torch.stack([model.blocks[l].attn.wo.weight.float().T.reshape(H, hd, -1) @ uh for l in range(BLOCK)])
    w_neur = torch.stack([model.blocks[l].mlp.w_down.weight.float().T @ uh for l in range(BLOCK)])  # (BLOCK, d_ff)

    # pass 2: per game, every part's sums at the empty cells: n, S a, S a^2, S a y_k, and the labels' own moments
    stats = []
    check = []
    for x, empty, Y in data:
        got = parts(model, x)
        cols = []
        for l in range(BLOCK):
            a = got[("a", l)].float()[:, POS]  # (n, 64, H hd)
            cols.append((a.reshape(*a.shape[:2], H, hd) * w_head[l]).sum(-1))  # (n, 64, H)
        for l in range(BLOCK):
            m = model.blocks[l].mlp
            xin = got[("m", l)].float()[:, POS]
            act = F.silu(xin @ m.w_gate.weight.float().T) * (xin @ m.w_up.weight.float().T)
            cols.append(act * w_neur[l])
        cols.append((model.tok_emb.weight.float()[x[:, POS]] @ uh)[..., None])
        C = torch.cat(cols, -1)[empty].double()  # (cells, P)
        Ye = Y[empty].double()  # (cells, K)
        check.append(((C.sum(1) - got["r"].float()[:, POS][empty].double() @ uh.double()).abs().max().item()))
        stats.append({"n": len(C), "a": C.sum(0), "aa": (C * C).sum(0), "ay": C.T @ Ye, "y": Ye.sum(0),
                      "yy": Ye.T @ Ye})
    print(f"{len(games)} games, {sum(s['n'] for s in stats)} empty cells; the parts add up to the residual along u "
          f"to within {max(check):.2e}", flush=True)

    def moments(idx):
        s = {k: sum(stats[i][k] for i in idx) for k in stats[0]}
        n = s["n"]
        ma, my = s["a"] / n, s["y"] / n
        va = s["aa"] / n - ma**2
        cay = s["ay"] / n - ma[:, None] * my[None]
        cyy = s["yy"] / n - torch.outer(my, my)
        leg = s["ay"][:, 8] / s["y"][8] - (s["a"] - s["ay"][:, 8]) / (n - s["y"][8])  # Delta: legal minus illegal
        return {"delta": leg, "va": va, "cay": cay, "cyy": cyy}

    def corr(m):
        return m["cay"] / (m["va"].clamp(min=1e-30).sqrt()[:, None] * m["cyy"].diagonal().clamp(min=1e-30).sqrt()[None])

    def r2(m, ks):
        c, S = m["cay"][:, ks], m["cyy"][ks][:, ks]
        return (c @ torch.linalg.pinv(S) * c).sum(1) / m["va"].clamp(min=1e-30)

    R = moments(ref)
    d = R["delta"]
    total = d.sum().item()
    order = d.argsort(descending=True)
    share = lambda idx: d[idx].sum().item() / total  # noqa: E731
    kinds = {"heads": [i for i, nm in enumerate(names) if ".h" in nm], "emb": [P - 1]}
    for l in range(BLOCK):
        kinds[f"L{l} neurons"] = [i for i, nm in enumerate(names) if nm.startswith(f"L{l}.n")]
    print(f"\nreference ({len(ref)} games): Delta along u, legal minus illegal empty cells, {total:.2f} "
          f"(|u| {u.norm():.2f})")
    print("  by kind: " + ", ".join(f"{k} {share(v):+.3f}" for k, v in kinds.items()))
    pos = d.clamp(min=0)
    tops = {k: share(order[:k]) for k in (1, 10, 50, 200, 1000)}
    print("  top k parts' share: " + ", ".join(f"{k}: {v:.3f}" for k, v in tops.items())
          + f"   (the positive parts alone sum to {pos.sum().item() / total:.3f})")
    C_ = corr(R)
    lines_k, legal_k, count_k = list(range(8)), [8], [9]
    r2_lines, r2_legal, r2_count = r2(R, lines_k), r2(R, legal_k), r2(R, count_k)
    top_rows = []
    print(f"\n  {'part':10s} {'Delta':>7s} {'share':>6s}  {'r legal':>7s} {'r count':>7s}  {'R2 lines':>8s} "
          f"{'R2 legal':>8s} {'R2 count':>8s}  best line")
    for i in order[: args.top].tolist():
        b = int(C_[i, :8].abs().argmax())
        row = {"part": names[i], "delta": d[i].item(), "share": d[i].item() / total, "r_legal": C_[i, 8].item(),
               "r_count": C_[i, 9].item(), "r2_lines": r2_lines[i].item(), "r2_legal": r2_legal[i].item(),
               "r2_count": r2_count[i].item(), "best_line": NAMES[b], "r_best_line": C_[i, b].item(),
               "r_lines": C_[i, :8].tolist()}
        top_rows.append(row)
        print(f"  {row['part']:10s} {row['delta']:7.3f} {row['share']:6.3f}  {row['r_legal']:7.3f} {row['r_count']:7.3f}  "
              f"{row['r2_lines']:8.3f} {row['r2_legal']:8.3f} {row['r2_count']:8.3f}  {row['best_line']} "
              f"{row['r_best_line']:+.3f}")
    best_line = {}
    print("\n  the part that tracks each line best (|r| with that line's legality at the empty cells):")
    for k, nm in enumerate(NAMES):
        i = int(C_[:, k].abs().argmax())
        best_line[nm] = {"part": names[i], "r": C_[i, k].item(), "share": d[i].item() / total}
        print(f"    {nm:10s} {names[i]:10s} r {C_[i, k]:+.3f}  (its share of Delta {d[i].item() / total:+.4f})")

    # the curve: the same estimates from G games
    pool = list(range(args.curve_games))
    top_ref = set(order[:50].tolist())
    best_ref = {k: int(C_[:, k].abs().argmax()) for k in range(8)}
    rank_ref = d.argsort().argsort().double()
    curve = []
    print(f"\n  {'games':>5s} {'draws':>5s} {'cos u':>6s} {'rank r':>7s} {'top50 overlap':>13s} "
          f"{'their ref share':>15s} {'lines same best':>15s}")
    for G in [int(s) for s in args.sizes.split(",")]:
        rows = []
        for k in range(min(args.draws, len(pool) // G)):
            idx = pool[k * G : (k + 1) * G]
            M = moments(idx)
            dg = M["delta"]
            rg = dg.argsort().argsort().double()
            rho = torch.corrcoef(torch.stack([rg, rank_ref]))[0, 1].item()
            tg = dg.argsort(descending=True)[:50].tolist()
            Cg = corr(M)
            rows.append({"cos_u": F.cosine_similarity(bus(idx), u, 0).item(), "rank_r": rho,
                         "top50": len(top_ref & set(tg)) / 50, "ref_share": share(tg),
                         "lines_same": sum(int(Cg[:, k2].abs().argmax()) == best_ref[k2] for k2 in range(8))})
        avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        lo = {k: float(np.min([r[k] for r in rows])) for k in rows[0]}
        curve.append({"games": G, "draws": len(rows), "mean": avg, "min": lo})
        print(f"  {G:5d} {len(rows):5d} {avg['cos_u']:6.3f} {avg['rank_r']:7.3f} {avg['top50']:13.2f} "
              f"{avg['ref_share']:15.3f} {avg['lines_same']:15.1f}   (worst draw: cos {lo['cos_u']:.3f}, "
              f"top50 {lo['top50']:.2f}, share {lo['ref_share']:.3f})", flush=True)
    print(f"  (the reference's own top 50 cover {tops[50]:.3f})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "ckpt": args.ckpt, "ref_games": len(ref), "curve_games": args.curve_games, "total_delta": total,
        "u_norm": u.norm().item(), "by_kind": {k: share(v) for k, v in kinds.items()}, "top_share": tops,
        "top": top_rows, "best_line": best_line, "curve": curve, "decomposition_error": max(check)}, indent=1))


if __name__ == "__main__":
    main()
