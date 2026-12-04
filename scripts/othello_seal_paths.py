"""Where do the late heads read the seal's removal from? Attention patterns and path patching at the column token.

Follow-up to othello_seal_patch.py, on the same pairs (A: T legal only through the line T, opp, opp, own seal; B:
the seal removed, T illegal). That run found the edit sitting on T's own token from layer 2 to 8 and reaching the
column token, where the row is read out, through attention in layers 7 to 9 (heads L9.6, L7.2, L7.3 most). Here:

1. Attention: each head's attention weight at the column token on T's cell, the seal, the line cells, the other cells
   of T's column, the other board cells, the text of T's board line (row label, colon, newline), that of the other
   lines, and the rest of the prompt, on A and B.
2. Path patching: in A's run, a head's output at the column token is recomputed with the keys and values of one set
   of source positions taken from B's run; everything else in A is left alone and the later layers run on. The
   effect is the share of the row-step change A -> B it brings, (patched - A) / (B - A), with a paired sign-flip
   test (Bonferroni). If a head reads "T is no longer legal" from T's token, the T set carries its effect. Denoising
   (B's run with keys and values from A) is reported too.

    uv run python scripts/othello_seal_paths.py ckpt/10e-quint-canon-120k.pt --out runs/interp/seal-paths-10e.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_probe import COLS, ROWS
from othello_seal_patch import CELL0, ROW_STRIDE, cell_pos, find_pairs, tokens
from pinwheel.model import apply_rope
from pinwheel.patching import significance
from pinwheel.qa import iter_set

SETS = ("T", "seal", "line", "T column", "other cells", "T row text", "other rows' text", "rest", "all")
LINE_TEXT = (-2, -1, 8)  # a board line's tokens around its cells: the row label, the colon and the newline
DEFAULT_HEADS = "L9.6,L7.2,L7.3,L7.8,L9.5,L9.7,L8.3,L8.4,L8.5"


def qkv(attn, x, cos, sin):
    """q (B, H, T, d), and k, v (B, H_kv, T, d), as Attention.forward computes them."""
    B, T, _ = x.shape
    d = attn.head_dim
    q = attn.wq(x).view(B, T, attn.n_head, d).transpose(1, 2)
    k = attn.wk(x).view(B, T, attn.n_kv_head, d).transpose(1, 2)
    v = attn.wv(x).view(B, T, attn.n_kv_head, d).transpose(1, 2)
    if attn.q_norm is not None:
        q, k = attn.q_norm(q), attn.k_norm(k)
    if cos is not None:
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    return q, k, v


def head_at_last(q, k, v, h, group):
    """Head h's output at the last position (B, d) and its attention weights (B, T); the sequence is causal and the
    last position sees all of it."""
    w = torch.softmax((q[:, h, -1:] @ k[:, h // group].transpose(1, 2)).squeeze(1) / math.sqrt(q.size(-1)), -1)
    return (w[:, None] @ v[:, h // group]).squeeze(1), w


class Paths:
    """Forward passes of the model with hooks: save each layer's q, k, v, or recompute chosen heads' output at the
    last position with keys and values of chosen positions taken from a saved run."""

    def __init__(self, model):
        self.model, self.attns = model, [b.attn for b in model.blocks]
        self.group = model.cfg.n_head // model.cfg.n_kv_head

    @torch.no_grad()
    def run(self, x, save=False, patch=(), source=None, mask=None):
        """Logits at the last position (B, V), and q, k, v of every layer if save. patch: (layer, head) pairs whose
        output at the last position uses source's keys and values where mask (B, T) is True."""
        saved, hooks, by_layer = {}, [], {}
        for l, h in patch:
            by_layer.setdefault(l, []).append(h)
        for l, attn in enumerate(self.attns):
            if not save and l not in by_layer:
                continue

            def pre(mod, args, l=l):
                saved[l] = qkv(mod, *args[:3])
            hooks.append(attn.register_forward_pre_hook(pre))
            if l in by_layer:
                def pre_wo(mod, args, l=l):
                    (y,) = args
                    q, k, v = saved[l]
                    ks, vs = source[l][1], source[l][2]
                    m = mask[:, None, :, None]
                    k, v = torch.where(m, ks, k), torch.where(m, vs, v)
                    y = y.clone()
                    d = q.size(-1)
                    for h in by_layer[l]:
                        y[:, -1, h * d:(h + 1) * d] = head_at_last(q, k, v, h, self.group)[0]
                    return (y,)
                hooks.append(attn.wo.register_forward_pre_hook(pre_wo))
        try:
            logits = self.model(x)[:, -1]
        finally:
            for hk in hooks:
                hk.remove()
        return logits, saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--heads", default=DEFAULT_HEADS, help="heads to path-patch, as L<layer>.<head>")
    ap.add_argument("--attn_layers", default="7,8,9", help="layers whose attention patterns are reported")
    ap.add_argument("--dir", default="", help="only pairs whose line runs this way: vertical, horizontal or diagonal")
    ap.add_argument("--steps", default="", help="only pairs whose seal lies this way from T, comma-separated (up, down-left, ...)")
    ap.add_argument("--n_opp", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    P = Paths(model)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = torch.tensor([tok.token_to_id(r) for r in ROWS])
    pairs = find_pairs(iter_set(args.set), args.n, n_opp=args.n_opp)
    if args.dir:
        pairs = [q for q in pairs if q["dir"] == args.dir]
    if args.steps:
        pairs = [q for q in pairs if q["step"] in args.steps.split(",")]
    N = len(pairs)
    t = torch.tensor([q["t"] for q in pairs])
    heads = [tuple(map(int, s[1:].split("."))) for s in args.heads.split(",")]
    print(f"{N} {args.dir} {args.steps} pairs, one per unseen game; heads {args.heads}".replace("  ", " "), flush=True)

    def row_logp(logits, tt):
        return torch.log_softmax(logits.float(), -1).cpu()[torch.arange(len(tt)), row_ids[tt // 8]]

    def masks(qs, T):
        """Boolean (B, T) position sets, disjoint but for "all"."""
        out = {s: torch.zeros(len(qs), T, dtype=torch.bool) for s in SETS}
        cells, text = torch.zeros(T, dtype=torch.bool), torch.zeros(T, dtype=torch.bool)
        cells[[cell_pos(s) for s in range(64)]] = True
        text[[CELL0 + ROW_STRIDE * r + j for r in range(8) for j in LINE_TEXT]] = True
        for i, q in enumerate(qs):
            r, c = divmod(q["t"], 8)
            out["T"][i, cell_pos(q["t"])] = True
            out["seal"][i, cell_pos(q["seal"])] = True
            out["line"][i, [cell_pos(s) for s in q["line"]]] = True
            out["T column"][i, [cell_pos(8 * rr + c) for rr in range(8)]] = True
            out["T row text"][i, [CELL0 + ROW_STRIDE * r + j for j in LINE_TEXT]] = True
        named = out["T"] | out["seal"] | out["line"]
        out["T column"] &= ~named
        out["other cells"] = cells & ~named & ~out["T column"]
        out["other rows' text"] = text & ~out["T row text"]
        out["rest"] = (~cells & ~text).expand(len(qs), T).clone()
        out["all"][:] = True
        parts = sum(out[s].long() for s in SETS if s != "all")
        assert (parts == 1).all(), "the sets cover each position once"
        return {s: m.to(args.device) for s, m in out.items()}

    attn_layers = [int(l) for l in args.attn_layers.split(",")]
    comps = [(f"L{l}.{h} <- {s}", [(l, h)], s) for l, h in heads for s in SETS]
    comps += [(f"all <- {s}", heads, s) for s in SETS]
    weights = {k: {(l, h): {s: [] for s in SETS if s != "all"} for l in attn_layers for h in range(cfg.n_head)}
               for k in "AB"}
    res = {}
    for name, base_key, src_key in (("noising A<-B", "A", "B"), ("denoising B<-A", "B", "A")):
        base_m, src_m, patched = [], [], [[] for _ in comps]
        for i in range(0, N, args.batch_size):
            qs, tt = pairs[i:i + args.batch_size], t[i:i + args.batch_size]
            xb = tokens(tok, [q[base_key] for q in qs], col_ids, tt).to(args.device)
            xs = tokens(tok, [q[src_key] for q in qs], col_ids, tt).to(args.device)
            lb, cache_b = P.run(xb, save=True)
            ls, cache_s = P.run(xs, save=True)
            ms = masks(qs, xb.size(1))
            if i == 0 and name.startswith("noising"):  # the recomputation matches the model: no source, same logits
                same, _ = P.run(xb, patch=heads, source=cache_b, mask=ms["all"])
                assert torch.allclose(same, lb, atol=1e-3), (same - lb).abs().max()
            if name.startswith("noising"):  # attention patterns, on A and B
                for k, cache in (("A", cache_b), ("B", cache_s)):
                    for l in attn_layers:
                        for h in range(cfg.n_head):
                            w = head_at_last(*cache[l], h, P.group)[1]
                            for s in weights[k][(l, h)]:
                                weights[k][(l, h)][s].append((w * ms[s]).sum(1).cpu())
            base_m.append(row_logp(lb, tt))
            src_m.append(row_logp(ls, tt))
            for c, (_, hs, s) in enumerate(comps):
                logits, _ = P.run(xb, patch=hs, source=cache_s, mask=ms[s])
                patched[c].append(row_logp(logits, tt))
        base_m, src_m = torch.cat(base_m), torch.cat(src_m)
        patched = torch.stack([torch.cat(v) for v in patched])
        gap = (src_m - base_m).mean().item()
        sig = significance({"patched": {"lp": patched}, "corrupt": {"lp": base_m}})["lp"]
        names = [n for n, _, _ in comps]
        res[name] = {"gap": gap, "effect": dict(zip(names, ((patched - base_m).mean(1) / gap).tolist())),
                     "p": dict(zip(names, sig["p"])), "significant": dict(zip(names, sig["significant"]))}

    print("\n--- Attention at the column token, mean weight on A (B) ---")
    print("  head   " + "".join(f"{s:>17s}" for s in SETS if s != "all"))
    attn = {}
    for l in attn_layers:
        for h in range(cfg.n_head):
            m = {k: {s: torch.cat(v).mean().item() for s, v in weights[k][(l, h)].items()} for k in "AB"}
            attn[f"L{l}.{h}"] = m
            print(f"  L{l}.{h:<3d} " + "".join(f"{m['A'][s]:10.3f} ({m['B'][s]:.3f})" for s in m["A"]))
    for name, r in res.items():
        print(f"\n== {name}: row-step dlogP(row of T) source - base = {r['gap']:+.2f}; share carried by the head's"
              f" keys and values at each source set (* = significant, Bonferroni)")
        print("  head   " + "".join(f"{s:>17s}" for s in SETS))
        for label in [f"L{l}.{h}" for l, h in heads] + ["all"]:
            cells = [f"{label} <- {s}" for s in SETS]
            print(f"  {label:7s}" + "".join(f"{r['effect'][c]:+16.2f}{'*' if r['significant'][c] else ' '}"
                                         for c in cells))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, "pairs": N, "dir": args.dir, "steps": args.steps, "n_opp": args.n_opp, "heads": args.heads,
                                              "attention": attn, **res}, indent=1))


if __name__ == "__main__":
    main()
