"""Rewire Othello to a changed rule by hand (scripts/hrule_data.py). Stage 14d, the horizontal rule: turn off what
computes legality along the vertical and diagonal lines, keep the row lines, and see whether the model then plays only
moves that outflank along their row. Stage 14f, the two-line rule (--rule two): weaken the evidence of every line by
the same factor, so that if the readout adds up the lines' evidence, a square sealed along one line falls below the
threshold before one sealed along two.

Legality along a line is computed where the line ends later in the text (stage 11): at the empty cell for the lines
going up (up-left, up, up-right; and left, which stays), at the own disc that seals the line for the lines going
down from the cell (that disc sees the run going up-right, up, up-left; and the line going right, which stays, is
the disc's left). So both sides use the three "up" directions, and the edits act at the empty cells and at the own
discs:

  abl<k>      mean-ablate, per direction and side, the k neurons most selective for "legal (sealed) through d"
              (|Cohen's d| from othello_cell_legality.py and othello_seal_side.py, layers 1-9); against as many
              random neurons in the same layers
  proj        at every block's output, set to its mean the residual's component along the three directions per side
              that separate "legal through d" from "the next disc in d is the opponent's but the line is not sealed"
              (difference of means on the fit positions); against three random directions per side and layer
  abl1000+proj  both
  proj_L<a>-<b> proj at the outputs of blocks a..b only (layers 0-3, 4-6, 7-9)

With --rule two the directions are the four lines per side (the three up directions and left: the cell's left line,
and at the disc the line coming from a cell to its right), so every line of a square is covered, and the edits are:

  scale<g>    at every block's output, shrink the residual's component along those four directions per side (around
              the mean) by the factor g: g = 1 is proj; against four random directions per side and layer at g = 0.5

Scored on 1000 held-out positions where the rule matters: the greedy move is legal by the new rule ("h" in the
output, for either rule), by the normal rule, or legal by the normal rule only ("other": what the edit should
remove); the probability mass on those sets; exact match with the best move by the new rule. Language and the other
games as in mirror_edit.py. With --no_edit the checkpoint is scored as it is (fine-tuned baselines).

    uv run python scripts/hrule_edit.py ckpt/10e-quint-canon-120k.pt --out runs/interp/hrule-10e.json
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

from pinwheel.data import TokenData
from pinwheel.interp.common import load_ckpt, prompts
from pinwheel.interp.othello import NAMES, boards, cell_labels, cell_pos, seal_labels
from pinwheel.interp.skill import OthelloSet, answer_scores, othello_scores, text_scores
from pinwheel.qa import load_set
from pinwheel.tokenizer import token_byte_lengths

sys.path.insert(0, str(Path(__file__).parent))
from hrule_data import PREFIX, rule_sets  # noqa: E402

UP = ["up-left", "up", "up-right"]
DIRS = {"h": UP, "two": UP + ["left"]}
GAMES = ("mines-dev", "tiles-dev-after", "cube8-dev")


def masks(items, T):
    """Token positions of the empty cells and of the own discs, (N, T) each."""
    cell, disc = torch.zeros(len(items), T, dtype=torch.bool), torch.zeros(len(items), T, dtype=torch.bool)
    for i, (me, opp) in enumerate(boards(items)):
        for s in range(64):
            if me >> s & 1:
                disc[i, cell_pos(s)] = True
            elif not opp >> s & 1:
                cell[i, cell_pos(s)] = True
    return cell, disc


class Edit:
    """Hooks: mean-ablate neurons at the cells / discs, and project the residual at the cells / discs."""

    def __init__(self, model, n_mean):
        self.model, self.n_mean = model, n_mean  # n_mean[side]: (L, F) neuron means at that side's tokens
        self.neurons = {}  # (side, layer) -> LongTensor
        self.proj = {}  # (side, layer) -> (Q (d, k), mu (d,))
        self.gamma = 1.0  # the share of the component along Q that is removed
        self.pos = None  # side -> (N, T) bool

    def __enter__(self):
        self.hooks = []
        for l, b in enumerate(self.model.blocks):
            self.hooks.append(b.mlp.w_down.register_forward_pre_hook(lambda m, a, l=l: self._neurons(l, a[0])))
            self.hooks.append(b.register_forward_hook(lambda m, a, out, l=l: self._project(l, out)))
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()

    def _mask(self, side, h):
        p = self.pos[side].to(h.device)
        return torch.nn.functional.pad(p, (0, h.size(1) - p.size(1)))[:, :, None]  # the appended column token: no

    def _neurons(self, l, h):
        todo = [s for s in ("cell", "disc") if (s, l) in self.neurons]
        if not todo:
            return None
        h = h.clone()
        for side in todo:
            idx = self.neurons[side, l]
            h[:, :, idx] = torch.where(self._mask(side, h), self.n_mean[side][l, idx].to(h.dtype), h[:, :, idx])
        return (h,)

    def _project(self, l, out):
        todo = [s for s in ("cell", "disc") if (s, l) in self.proj]
        if not todo:
            return None
        for side in todo:
            Q, mu = (t.to(out.dtype) for t in self.proj[side, l])
            out = torch.where(self._mask(side, out), out - self.gamma * ((out - mu) @ Q) @ Q.T, out)
        return out


@torch.no_grad()
def fit(model, items, dev, dirs=UP):
    """On the fit positions: the neuron means at the cells and discs, and per layer and side the difference-of-means
    directions for `dirs`."""
    x = prompts(model.tok, items).to(dev)
    pos = dict(zip(("cell", "disc"), (m.to(dev) for m in masks(items, x.size(1)))))
    # labels per token: legal (sealed) through d, among tokens whose next disc in d is the opponent's; else -1
    lab = {(side, d): torch.full(x.shape, -1, dtype=torch.int8) for side in pos for d in dirs}
    for i, (me, opp) in enumerate(boards(items)):
        for side, labels in (("cell", cell_labels(me, opp)), ("disc", seal_labels(me, opp))):
            for s, adj, leg in labels:
                for d in dirs:
                    k = NAMES.index(d)
                    if adj[k]:
                        lab[side, d][i, cell_pos(s)] = int(leg[k])
    lab = {k: v.to(dev) for k, v in lab.items()}
    n_sum, r_mean, r_diff = {}, {}, {}

    def on_neurons(l, a):
        for side, m in pos.items():
            n_sum[side, l] = a[m].float().mean(0)

    def on_resid(l, o):
        for side, m in pos.items():
            r_mean[side, l] = o[m].float().mean(0)
            r_diff[side, l] = torch.stack([o[lab[side, d] == 1].float().mean(0) - o[lab[side, d] == 0].float().mean(0)
                                           for d in dirs], 1)

    hooks = [b.mlp.w_down.register_forward_pre_hook(lambda m, a, l=l: on_neurons(l, a[0]))
             for l, b in enumerate(model.blocks)]
    hooks += [b.register_forward_hook(lambda m, a, o, l=l: on_resid(l, o)) for l, b in enumerate(model.blocks)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x)
    for h in hooks:
        h.remove()
    L = len(model.blocks)
    n_mean = {side: torch.stack([n_sum[side, l] for l in range(L)]) for side in pos}
    dirs = {(side, l): (torch.linalg.qr(r_diff[side, l])[0], r_mean[side, l]) for side in pos for l in range(L)}
    return n_mean, dirs, {f"{s}/{d}": (int((v == 1).sum()), int((v == 0).sum())) for (s, d), v in lab.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--rule", choices=sorted(PREFIX), default="h")
    ap.add_argument("--no_edit", action="store_true")
    ap.add_argument("--edits", default="", help="comma-separated: run only these edits (and none)")
    ap.add_argument("--cell_neurons", default="runs/interp/cell-legality-10e.pt")
    ap.add_argument("--disc_neurons", default="runs/interp/seal-side-10e.pt")
    ap.add_argument("--game_items", type=int, default=300)
    ap.add_argument("--question", default="", help="ask the held-out positions this instead (a compiled rule's cue)")
    ap.add_argument("--text_tokens", type=int, default=262144)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    t0 = time.time()

    model, mcfg, tok = load_ckpt(args.ckpt, dev)
    model.tok = tok
    L, F = mcfg.n_layer, mcfg.d_ff
    pre = PREFIX[args.rule]
    items = load_set(f"{pre}-eval1000")
    if args.question:
        items = [{**it, "question": args.question} for it in items]
    data = OthelloSet(tok, items)
    hl, other = zip(*(rule_sets(me, opp, args.rule) for me, opp in boards(items)))
    to_mask = lambda sets: torch.tensor([[s in ss for s in range(64)] for ss in sets])  # noqa: E731
    sets = {"h": to_mask(hl), "other": to_mask(other), "normal": data.legal.clone()}
    cell, disc = masks(items, data.x.size(1))
    games = {g: load_set(g, args.game_items) for g in GAMES}
    text = TokenData(args.data_dir)
    token_bytes = token_byte_lengths(tok).to(dev)

    edits = [("none", {})]
    if not args.no_edit:
        n_mean, dirs, counts = fit(model, load_set(f"{pre}-fit1000"), dev, DIRS[args.rule])
        print("fit labels (sealed, not):", counts)
        gen = torch.Generator().manual_seed(0)
        k_dirs = len(DIRS[args.rule])
        proj = {key: v for key, v in dirs.items()}
        proj_rand = {key: (torch.linalg.qr(torch.randn(mcfg.d_model, k_dirs, generator=gen))[0].to(dev), mu)
                     for key, (_, mu) in dirs.items()}
    if not args.no_edit and args.rule == "two":
        edits += [(f"scale{g}", {"proj": proj, "gamma": g}) for g in (0.25, 0.5, 0.75, 1.0)]
        edits += [("scale0.5_rand", {"proj": proj_rand, "gamma": 0.5})]
    elif not args.no_edit:
        dsel = {"cell": torch.load(args.cell_neurons), "disc": torch.load(args.disc_neurons)}

        def top(k):
            out = {}
            for side in ("cell", "disc"):
                score = torch.stack([dsel[side][d].abs() for d in UP])  # (3, L, F)
                score[:, 0] = 0  # layer 0 neurons see one token before attention mixes: left out
                chosen = set()
                for j in range(3):
                    chosen |= set(score[j].flatten().topk(k).indices.tolist())
                for i in chosen:
                    out.setdefault((side, i // F), []).append(i % F)
            return {key: torch.tensor(sorted(v), device=dev) for key, v in out.items()}

        def rand_like(neurons):
            return {key: torch.randperm(F, generator=gen)[: len(v)].to(dev) for key, v in neurons.items()}

        for k in (100, 300, 1000):
            nk = top(k)
            edits += [(f"abl{k}", {"neurons": nk}), (f"abl{k}_rand", {"neurons": rand_like(nk)})]
        edits += [("proj", {"proj": proj}), ("proj_rand", {"proj": proj_rand}),
                  ("abl1000+proj", {"neurons": top(1000), "proj": proj})]
        for lo, hi in ((0, 3), (4, 6), (7, 9)):  # where the projection must act (stage 14g)
            edits.append((f"proj_L{lo}-{hi}", {"proj": {(s, l): v for (s, l), v in proj.items() if lo <= l <= hi}}))
    if args.edits:
        edits = [e for e in edits if e[0] == "none" or e[0] in args.edits.split(",")]

    rows = {}
    with Edit(model, n_mean if not args.no_edit else None) as ed:
        ed.pos = {"cell": cell, "disc": disc}
        for name, e in edits:
            ed.neurons, ed.proj, ed.gamma = e.get("neurons", {}), e.get("proj", {}), e.get("gamma", 1.0)
            r = {"n_neurons": sum(len(v) for v in ed.neurons.values())}
            for key, legal in sets.items():
                d = copy.copy(data)
                d.legal = legal
                sc = othello_scores(model, d, batch_size=len(items))
                greedy = sc.pop("_greedy")
                s = sc["id"]
                r[f"rate_{key}"], r[f"mass_{key}"] = s["legal"], s["legal_mass"]
                if key == "h":
                    r.update(em=s["em"], logp=s["logp"], malformed=s["malformed"])
            ed.neurons, ed.proj = {}, {}  # language and the other games: the edits only act on Othello boards
            r["text"] = text_scores(model, text, token_bytes, args.text_tokens) if name == "none" else None
            r["games"] = {g: answer_scores(model, tok, it) for g, it in games.items()} if name == "none" else None
            rows[name] = r
            print(f"{name:13s} neurons {r['n_neurons']:5d}  new-rule legal {r['rate_h']:.3f} (mass {r['mass_h']:.3f})  "
                  f"normal-only {r['rate_other']:.3f} (mass {r['mass_other']:.3f})  normal-legal {r['rate_normal']:.3f}  "
                  f"em {r['em']:.3f}  malformed {r['malformed']:.3f}   [{time.time() - t0:.0f}s]", flush=True)
    t = rows["none"]["text"]
    print(f"unedited: bpb {t['bpb']:.4f}  " + "  ".join(f"{g.split('-')[0]} {s['tf_em']:.3f}/{s['nll']:.3f}"
                                                         for g, s in rows["none"]["games"].items()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1))
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
