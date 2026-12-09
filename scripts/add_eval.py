"""Stage 18b: how a model plays under an Othello rule that adds moves (plant_games.NEW_LEGAL), on held-out positions.

Two sets: pass positions (othello_pass_items.py: no normal move; the new rule's moves are the only ones) and ordinary
positions (the 16c held-out positions). For each checkpoint, the greedy move's referee verdict under the new rule
(pass rate), on the ordinary positions also how often the move is legal under the normal rule, the teacher's move
(tf_em, under the normal rule), and differs from the base's.

--oracle L: the ceiling before neurons (stage 14's hook first): at the residual entering block L, on the empty cells'
tokens, the true labels written along the base's own u (legal empty cell minus illegal empty cell, normal rule): +c u
at the cells the new rule allows and the normal one forbids (enable), -c u at the empty cells it forbids (veto), or
both, for every c of --c_grid.

    uv run python scripts/add_eval.py --rule adj --ckpts ckpt/11d-quint-bidir-canon-120k.pt runs/othello18/x.pt \
        --oracle 4 --out runs/othello18/eval-adj.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import prompts
from pinwheel.interp.hooks import capture, hook
from pinwheel.model import GPT, GPTConfig
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from grow_16c2 import assemble_direct, referee  # noqa: E402
from grow_plant import game_slice  # noqa: E402
from plant_games import GAMES, NEW_LEGAL  # noqa: E402

BASE = "ckpt/11d-quint-bidir-canon-120k.pt"


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GPT(GPTConfig(**ck["model_config"])).cuda()
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def greedy(model, x, ans, write=None, batch_size=250):
    """The greedy two-token move (cell, -1 if not a cell); write(rows) -> (B, 64, d) added at the board's cell tokens
    of the hooked layer (both passes)."""
    first, second, cell_of = ans
    f_ids, s_ids, cmap = torch.tensor(first).cuda(), torch.tensor(second).cuda(), cell_of.cuda()
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].cuda()
        rows = slice(i, i + len(xb))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g1 = model(xb, last=True)[:, -1].argmax(-1)
            g2 = model(torch.cat([xb, g1[:, None]], 1), last=True)[:, -1].argmax(-1)
        a, b = g1[:, None] == f_ids, g2[:, None] == s_ids
        ok = a.any(-1) & b.any(-1)
        out.append(torch.where(ok, cmap[a.float().argmax(-1), b.float().argmax(-1)], -1).cpu())
    return torch.cat(out)


def play(model, S, G, ans, rule, write_ctx=None):
    mv = greedy(model, S["x"], ans) if write_ctx is None else write_ctx(model, S)
    ok = referee(G, S["sts"], mv, rule)
    return mv, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rule", default="adj")
    p.add_argument("--ckpts", nargs="+", default=[BASE])
    p.add_argument("--pass_items", default="runs/othello18/pass-eval.json")
    p.add_argument("--n_val", type=int, default=1000)
    p.add_argument("--per_unit", type=int, default=1)  # also each grown unit alone
    p.add_argument("--oracle", type=int, default=0)  # the layer whose input is written; 0: none
    p.add_argument("--c_grid", default="0.5,1,1.5,2,3,4,6,8")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    G = GAMES["othello"]
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    ans = G.answer(tok)
    sets = {}
    for name, items in (("pass", json.loads(Path(a.pass_items).read_text()) if a.pass_items else []),
                        ("ordinary", game_slice(G, 0, 30, a.n_val)[1])):
        if items:
            sts = [G.state(it) for it in items]
            sets[name] = {"items": items, "sts": sts, "x": prompts(tok, items),
                          "fav": torch.stack([G.favoured(st) for st in sts]),
                          "empty": torch.stack([G.cells(st) for st in sts]),
                          "new": torch.stack([NEW_LEGAL[a.rule](G, st) for st in sts])}
    res = {"rule": a.rule, "sets": {k: len(v["items"]) for k, v in sets.items()}, "models": {}}

    def summarize(mv, ok, S, base_mv=None):
        r = {"pass": float(ok.float().mean()), "n": len(ok),
             "empty": float(torch.tensor([m >= 0 and bool(S["empty"][i, m]) for i, m in enumerate(mv.tolist())]).float().mean())}
        legal = torch.tensor([m >= 0 and bool(S["fav"][i, m]) for i, m in enumerate(mv.tolist())])
        r["normal_legal"] = float(legal.float().mean())
        r["tf_em"] = float(torch.tensor([m >= 0 and S["items"][i]["answers"][0] == "abcdefgh"[m % 8] + str(m // 8 + 1)
                                         for i, m in enumerate(mv.tolist())]).float().mean())
        if base_mv is not None:
            r["changed"] = float((mv != base_mv).float().mean())
        return r

    def models():
        """Each checkpoint, and with --per_unit each grown unit of it alone (assembled on the base)."""
        for path in a.ckpts:
            yield path, load(path)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if a.per_unit and len(ck.get("grow16c2", {}).get("units", [])) > 1:
                base = torch.load(ck["grow16c2"]["base_ckpt"], map_location="cpu", weights_only=True)
                for u in ck["grow16c2"]["units"]:
                    yield f"{path}:{u['name']}", assemble_direct(base["model"], base["model_config"], [u])[0]

    base_mv = {}
    for path, m in models():
        res["models"][path] = {}
        for name, S in sets.items():
            mv, ok = play(m, S, G, ans, a.rule)
            if path == a.ckpts[0]:
                base_mv[name] = mv
            res["models"][path][name] = summarize(mv, ok, S, base_mv.get(name))
            print(f"{path} {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in res["models"][path][name].items()
                                                  if k != "n"), flush=True)
        del m

    if a.oracle:
        m, L = load(BASE), a.oracle
        POS = G.pos
        # u: the residual entering block L at legal empty cells minus illegal empty cells, ordinary positions
        S0 = sets["ordinary"]
        with torch.no_grad(), capture(m, "resid", [L]) as got, torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(S0["x"]), 250):
                m(S0["x"][i : i + 250].cuda(), last=True)
        R = torch.cat([g[:, POS].float().cpu() for g in got[L]])
        del got
        u = (R[S0["fav"]].mean(0) - R[S0["empty"] & ~S0["fav"]].mean(0)).cuda()
        res["oracle"] = {"layer": L, "u_norm": float(u.norm())}
        for name, S in sets.items():
            for kind in ("enable", "veto", "both"):
                W = torch.zeros(len(S["x"]), 64)
                if kind in ("enable", "both"):
                    W += (S["new"] & ~S["fav"]).float()
                if kind in ("veto", "both"):
                    W -= (S["empty"] & ~S["new"]).float()
                for c in [float(c) for c in a.c_grid.split(",")]:
                    cur = {}

                    def fn(h, c=c):
                        if h.size(0) != cur["W"].size(0):
                            return None
                        h = h.clone()
                        h[:, POS] += (c * cur["W"][:, :, None] * u).to(h.dtype)
                        return h

                    mvs = []
                    with hook(m, "resid", L, fn):
                        for i in range(0, len(S["x"]), 250):
                            cur["W"] = W[i : i + 250].cuda()
                            mvs.append(greedy(m, S["x"][i : i + 250], ans))
                    mv = torch.cat(mvs)
                    ok = referee(G, S["sts"], mv, a.rule)
                    r = summarize(mv, ok, S, base_mv.get(name))
                    res["oracle"][f"{name}-{kind}-c{c:g}"] = r
                    print(f"oracle L{L} {name} {kind} c={c:g}: pass {r['pass']:.3f}, empty {r['empty']:.3f}, "
                          f"normal_legal {r['normal_legal']:.3f}, changed {r.get('changed', 0):.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
