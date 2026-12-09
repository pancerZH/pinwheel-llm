"""How much a grown unit writes along the base's bus u, by kind of empty cell, on pass and ordinary positions.

A rule that adds moves is a property of the cell (an adj square is legal whether or not the position has other
moves), so a unit that learned the rule writes the same on a new cell of an ordinary position as on one of a pass
position; a unit that learned a fallback (play next to an opponent disc only when nothing else is legal) writes
there only in pass positions. The write is read off the residual leaving the unit's block: (edited - base) . u / |u|^2,
which is c * f for a unit that writes c f(x) u (u: grow16c2's u_cell_by_block of that block). Single-unit
checkpoints only (a second unit's write would mix in).

Kinds (rule = plant_games.NEW_LEGAL[--rule], old = the normal rule): new (the rule allows, the normal rule forbids),
kept (both allow), dropped (the normal rule allows, the rule forbids), illegal (both forbid). The ratio new on ordinary
/ new on pass gets a bootstrap 95% interval over positions.

    uv run python scripts/unit_write.py --rule adj --ckpts runs/othello18c/v3-adj-s0.pt --out runs/othello18c/uw.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import prompts
from pinwheel.interp.hooks import capture
from pinwheel.model import GPT, GPTConfig
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from grow_plant import game_slice  # noqa: E402
from plant_games import GAMES, NEW_LEGAL  # noqa: E402


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GPT(GPTConfig(**ck["model_config"])).cuda().eval()
    m.load_state_dict(ck["model"])
    return m, ck


@torch.no_grad()
def resid_at(model, x, layer, pos, batch_size=200):
    """The residual entering block `layer` at the cell tokens `pos`, float32 (no autocast: a difference is read)."""
    out = []
    for i in range(0, len(x), batch_size):
        with capture(model, "resid", [layer]) as got:
            model(x[i : i + batch_size].cuda(), last=True)
        out.append(got[layer][0][:, pos].float().cpu())
    return torch.cat(out)


def kinds(G, sts, rule):
    fav = torch.stack([G.favoured(s) for s in sts])
    new = torch.stack([NEW_LEGAL[rule](G, s) for s in sts])
    emp = torch.stack([G.cells(s) for s in sts])
    return {"new": new & ~fav & emp, "kept": new & fav, "dropped": fav & ~new, "illegal": emp & ~fav & ~new}


def per_position(w, mask):
    """Mean write over a position's cells of one kind; NaN where it has none."""
    n = mask.sum(1)
    return torch.where(n > 0, (w * mask).sum(1) / n.clamp(min=1), torch.full_like(n, float("nan"), dtype=w.dtype))


def boot_ratio(a, b, n=2000, seed=0):
    a, b = a[~a.isnan()], b[~b.isnan()]
    g = torch.Generator().manual_seed(seed)
    ra = a[torch.randint(len(a), (n, len(a)), generator=g)].mean(1)
    rb = b[torch.randint(len(b), (n, len(b)), generator=g)].mean(1)
    r = (ra / rb).sort().values
    return float(a.mean() / b.mean()), float(r[int(0.025 * n)]), float(r[int(0.975 * n)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rule", default="adj")
    p.add_argument("--base", default="ckpt/11d-quint-bidir-canon-120k.pt")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--pass_items", default="runs/othello18/pass-eval.json")
    p.add_argument("--n_val", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    G = GAMES["othello"]
    base, ck = load(a.base)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    sets = {"pass": json.loads(Path(a.pass_items).read_text()), "ordinary": game_slice(G, 0, 30, a.n_val)[1]}
    data = {}
    for name, items in sets.items():
        sts = [G.state(it) for it in items]
        data[name] = {"x": prompts(tok, items), "k": kinds(G, sts, a.rule)}
    res = {"rule": a.rule, "sets": {k: len(v) for k, v in sets.items()}, "models": {}}
    base_cache = {}
    for path in a.ckpts:
        m, ckg = load(path)
        g = ckg["grow16c2"]
        blocks = sorted({u["block"] for u in g["units"]})
        if len(blocks) != 1:
            print(f"{path}: units at blocks {blocks}; skipped (single-unit checkpoints only)", flush=True)
            continue
        b = blocks[0]
        u = g["u_cell_by_block"][b].float()
        r = {"block": b, "units": [(x["name"], x.get("mode"), x.get("c"), x.get("c_neg"), x.get("c_pos"))
                                    for x in g["units"]]}
        pp = {}
        for name, D in data.items():
            if (name, b) not in base_cache:
                base_cache[(name, b)] = resid_at(base, D["x"], b + 1, G.pos)
            w = (resid_at(m, D["x"], b + 1, G.pos) - base_cache[(name, b)]) @ u / u.dot(u)
            for kind, mask in D["k"].items():
                vals = w[mask]
                if len(vals):
                    r[f"{name}-{kind}"] = {"mean": float(vals.mean()), "sem": float(vals.std() / len(vals) ** 0.5),
                                           "n": len(vals)}
                pp[(name, kind)] = per_position(w, mask)
        ratio = boot_ratio(pp[("ordinary", "new")], pp[("pass", "new")])
        r["new_ratio_ordinary_over_pass"] = {"ratio": ratio[0], "ci95": [ratio[1], ratio[2]]}
        res["models"][path] = r
        line = "  ".join(f"{k} {v['mean']:+.3f}" for k, v in r.items() if isinstance(v, dict) and "mean" in v)
        print(f"{path} (b{b}): {line}  | new ordinary/pass {ratio[0]:.2f} [{ratio[1]:.2f}, {ratio[2]:.2f}]", flush=True)
        del m
        torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
