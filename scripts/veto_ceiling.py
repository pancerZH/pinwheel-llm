"""Stage 16c: where a grown veto falls short of the rule's own veto (Othello's three-line rule by default).

On the positions where the rule changes the base's decision (hrule_edit.py's evaluation set), it compares:
  base      the base model
  oracle c  the rule's exact veto written as -c u at the input of the base's block B (u: the decision bus, as in
            compile_plant.locate)
  grown     models grown at block B (16b, 16c; an inserted block at index B), and the veto each one writes at every
            empty cell: v = -(the change of the residual at the input of the base's block B) . u / |u|^2, with u the
            model's own u_cell; v by the cell's number of the rule's lines
  fixed     each grown model with its veto along u put right at the cells the rule allows only (its false vetoes
            taken back), at the cells the rule vetoes only (raised to the oracle's best c), and at both

    uv run python scripts/veto_ceiling.py ckpt/11d-quint-bidir-canon-120k.pt ckpt/16cc-three-g30-s0.pt --out x.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt
from pinwheel.interp.hooks import capture, hook
from pinwheel.qa import load_set

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import Write, mass, rule_set
from plant_games import GAMES, allowed
from plant_games import count as count_of

KS = ("0", "1", "2", "3", "4", "5+")


class Add(torch.nn.Module):
    """The model with add[..., None] * u added to the cells' tokens at the input of block L."""

    def __init__(self, model, L, add, u, pos):
        super().__init__()
        self.model, self.L, self.pos, self.w = model, L, pos, add.float().cuda()[..., None] * u

    def forward(self, x, last=True):
        def fn(h):
            h = h.clone()
            h[:, self.pos] += self.w.to(h.dtype)
            return h

        with hook(self.model, "resid", self.L, fn):
            return self.model(x, last=True)


def resid_at(model, x, L, pos):
    with capture(model, "resid", [L]) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
        model(x, last=True)
    return rs[L][0][:, pos].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("grown", nargs="*")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="three")
    ap.add_argument("--set", default="othello-threerule-eval1000")
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--cs", default="1,2,3,5,10")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    G, B = GAMES[args.game], args.block
    base, _, tok = load_ckpt(args.base, "cuda")
    base.eval()
    items = load_set(args.set)
    sts = [G.state(it) for it in items]
    ok = torch.stack([allowed(G, st, args.rule) for st in sts])
    fav = torch.stack([G.favoured(st) for st in sts])
    kept = ((ok & fav).any(1) & (fav & ~ok).any(1)).nonzero()[:, 0].tolist()
    data = rule_set(G, tok, items, args.rule, n_max=len(items))
    assert len(data.x) == len(kept)
    lines = torch.stack([count_of(G, sts[i], args.rule) for i in kept]).long()
    cls = {k: data.cells & (lines == int(k)) for k in KS[:-1]}
    cls["5+"] = data.cells & (lines >= 5)
    x = data.x.cuda()
    print(f"[ceiling] {args.game} {args.rule}: {len(x)} positions; empty cells by lines "
          + ", ".join(f"{k}: {int(m.sum())}" for k, m in cls.items()), flush=True)

    res = {"set": args.set, "rule": args.rule, "block": B, "n": len(x), "base": mass(base, data), "oracle": {}, "grown": {}}
    print(f"  base: greedy {res['base'][1]:.3f} (mass {res['base'][0]:.3f})", flush=True)
    hB = resid_at(base, x, B, G.pos)
    u = hB[data.favoured.cuda()].mean(0) - hB[(data.cells & ~data.favoured).cuda()].mean(0)
    for c in map(float, args.cs.split(",")):
        res["oracle"][c] = mass(Write(base, B, c, data.veto, u, G.pos), data)
        print(f"  oracle c={c:g}: greedy {res['oracle'][c][1]:.3f} (mass {res['oracle'][c][0]:.3f})", flush=True)
    c_best = max(res["oracle"], key=lambda c: (res["oracle"][c][1], -c))
    res["c_best"] = c_best

    for path in args.grown:
        model, _, _ = load_ckpt(path, "cuda")
        model.eval()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck.get("grow16c") or ck.get("grow16b")
        assert meta["block"] == B, f"{path} grew at block {meta['block']}"
        ug = meta["u_cell"].float().cuda()
        v = (-(resid_at(model, x, B + 1, G.pos) - hB) @ ug / ug.square().sum()).cpu()  # (N, n_cells)
        r = {"units": [u_["name"] for u_ in meta["units"]], "u_cos": torch.cosine_similarity(ug, u, 0).item(),
             "u_norm_ratio": (ug.norm() / u.norm()).item(), "rate": mass(model, data), "v": {}}
        for k, m in cls.items():
            q = v[m].quantile(torch.tensor([0.1, 0.5, 0.9])).tolist() if m.any() else [float("nan")] * 3
            r["v"][k] = {"mean": v[m].mean().item(), "p10": q[0], "p50": q[1], "p90": q[2]}
        allow, veto = data.cells & data.allowed, data.veto
        for name, add in (("fix_false", torch.where(allow, v, 0.0)), ("fix_miss", torch.where(veto, v - c_best, 0.0)),
                          ("fix_both", torch.where(allow, v, 0.0) + torch.where(veto, v - c_best, 0.0))):
            r[name] = mass(Add(model, B + 1, add, ug, G.pos), data)
        res["grown"][path] = r
        print(f"\n  {Path(path).stem} {r['units']}: greedy {r['rate'][1]:.3f}; fixed: false vetoes taken back "
              f"{r['fix_false'][1]:.3f}, misses raised to c={c_best:g} {r['fix_miss'][1]:.3f}, both "
              f"{r['fix_both'][1]:.3f} (u_cell cos {r['u_cos']:.3f}, norm x{r['u_norm_ratio']:.2f})")
        print("    v by lines (p10 / p50 / p90): " + "  ".join(
            f"{k}: {s['p10']:.2f}/{s['p50']:.2f}/{s['p90']:.2f}" for k, s in r["v"].items()), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
