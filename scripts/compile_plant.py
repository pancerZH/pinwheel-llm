"""Stage 14l: count_plant.py's cell-local rule (--local) written into the weights. On a prefix-LM base (11d) every
line's legality is computed on the empty cell's own token, so the new rule is a function of that token's residual
alone. Two SwiGLU neurons are added to block B's MLP (d_ff grows; every existing weight is kept, and the other blocks
get zero neurons, which add nothing):

  e(x)   a linear readout of "this token is an empty board cell" (1, else 0), fitted on every prompt token
  g(x)   a linear readout of how many of the rule's lines the cell is legal through, fitted on the empty cells
  step   (silu(k (hi e - g)) - silu(k (lo e - g))) / (k (hi - lo)): about 1 where g <= lo, about 0 where g >= hi
         (lo, hi = theta -+ 1/2; k, the steepness)
  write  - c step e u into the residual: u is the mean residual leaving block B at a legal empty cell minus that at an
         illegal one

The neurons are silu(gate) * up with gate = k (hi e - g) and k (lo e - g), up = +-e / (k (hi - lo)), and both write
- c u. The projections have no bias, so the readouts are fitted without an intercept; at an empty cell e stands in for
the constant. x is the MLP's input (after mlp_norm). Everything is fitted on ordinary positions under the normal rule:
no position of the new rule, no answer. The model's own heads carry the write to the answer. The checkpoint loads and
scores like any other (hrule_edit.py --no_edit).

Stage 14n's fixes, still from ordinary positions only:

  --negatives N   e is also fitted to 0 on every prompt token of N training items of each other game (Minesweeper,
                  2048, the cube) and on as many text tokens: fitted on Othello prompts alone (14l) it was near 1 on
                  other games' cells too, and the compiled rules hurt Minesweeper
  --calibrate     the step's edges from the readout itself: lo, hi = the mean g at the empty cells with theta - 1/2 and
                  theta + 1/2 lines (in 14l g squeezed the larger counts: 2.65 at three lines)
  --edges Q       stage 14q: the neurons compare g with t e, and e is lower at the legal cells (0.89 at one line,
                  against 0.96 at the illegal ones), so with --calibrate a cell of theta - 1/2 lines was vetoed at
                  0.68 on average; the edges go instead to the 1 - Q quantile of g / e at the legal cells of
                  theta - 1/2 lines and the Q quantile at those of theta + 1/2 (if those cross, a step 0.2 wide
                  around their middle)
  --cell_weight W stage 14q: the empty cells weigh W in e's fit. Held to 0 on the other games and text with equal
                  weights, e varies 11% across the empty cells (0.88 at a legal cell of one line), and that, not
                  depth, is what separated the compiled rule from the hook; fitted on the cells alone it varies 4%
                  (but is 0.77 elsewhere)
  --mine M        hard negatives, found by e itself rather than named: after the fit, every token of the other tasks
                  where |e| > --mine_at (0.2) is added again, to weigh M, and e is refitted (twice, the sets growing),
                  which needs no list of what to avoid beyond the data to keep: it finds "#" itself. Stage 14r:
                  the compiled rules' writes on Minesweeper sat on its unopened cells ("#", e about 0.4: an empty cell
                  to the readout), and --cell_weight raised e there
  --plus P       also P windows of text around a "+" token, the board's empty cell (about one text token in 14,000,
                  so plain text windows hardly contain one): without them e fired on the "+" of "C++" or "n+1"
  --two_layer B1  each line first gets its own step, in block B1's MLP: two neurons per line, on a linear readout of
                  "legal through d" (edges 1/4, 3/4), writing alpha r, r the direction of least variance of the
                  residual leaving block B1; then g is fitted on the model with those neurons, where the count is a sum
                  of clean steps

Stage 14t: --sharpen B0 gives the threshold's write a sharper "empty cell" to scale with. The write was c step e u, so
a token of another task where e is about 0.4 and g low got 0.16 c u: on the cube's "D" face label the two-line rule's
threshold (in the inserted block) wrote enough to flip answers, and the cube was solved in one go 99.2% of the time.
Two more neurons in block B0 compute a sharp rising ramp of B0's own e, with the residual's near-constant direction b (a
readout fitted to 1 on every token of every set) for the constant (edges --sharpen_edges, 0.5 b and 0.7 b), and write it
along a quiet direction s (the least variance over the residuals leaving B0 and --block, away from the per-line steps'
r); at --block the threshold's up reads m, that ramp back off s (fitted on the Othello prompts on s and b), in place of
e: the write is c step m u, the same at the empty cells and about 0 where e < 0.5.

Stage 14u: --fit_games G fits everything on every position of G whole games of the normal rule (count_plant.game_items)
instead of --n_probe positions drawn one per game: how many games of the base at play the compiler needs.

Stage 14v: --auto is the whole method, with where to mount and the two settings that depended on the data found from
the games themselves (--fit_games), so the same command serves any rule and any number of games, and more games later
just refine it:

  where      --block -1: the oracle write (minus 3 u_L at the empty cells the rule vetoes, the true counts) at the input
             of each block L, on the fitted positions where the rule has a move; the answer's mass on the rule's
             squares is read off, and the rule goes into a new block at the latest L within 0.02 of the best (the
             per-line steps and the sharp step in block L - 1)
  e's fit    --cell_share S: the empty cells weigh S of the fit in all, whatever their number (a fixed --cell_weight
             10 was 0.65 of it on 5000 positions, 0.10 on 5 games, where e at the cells fell to 0.87); S 0.65
             (hard negatives weighing as much as a cell instead of 10 made it worse: e at the cells fell to 0.90 on
             5 games and rose on the cube)
  c          --c 0: the threshold's write scaled to each c of 1 .. 8 on the fitted positions where the rule has a
             move; the smallest within 0.01 of the best mass on the rule's squares
  the rest   --negatives 300 --plus 1000 --edges 0.05 --mine 10 --mine_at 0.35 --insert, as in 14t

To refine it with more games later: --fit_games more of them, or --add_items the edited model's own games under the
new rule (rule_play.py --dump), and compile again; nothing else changes.

Stage 14q: --insert puts a new block at index --block, its attention all zero (so it adds nothing there) and its MLP
only the rule's neurons; the later blocks move up one. The model spends its layers right up to where the answer reads
the cells (block 4), so a rule of two steps (each line's own step, then a threshold on their sum) does not fit before
it; with --two_layer 3 --block 4 --insert both steps happen before block 4 as it was.

    uv run python scripts/compile_plant.py ckpt/11d-quint-bidir-canon-120k.pt --rule two --out ckpt/14l-compiled-two.pt
    uv run python scripts/compile_plant.py ckpt/11d-quint-bidir-canon-120k.pt --rule three --negatives 300 --plus 1000 \
        --calibrate --two_layer 3 --block 4 --insert --out ckpt/14q-three.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.data import TokenData
from pinwheel.interp.common import auroc, prompts
from pinwheel.interp.hooks import capture, hook
from pinwheel.interp.othello import NAMES, boards
from pinwheel.interp.skill import OthelloSet, othello_scores
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import load_set
from pinwheel.sft import encode
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, POS, THETA, game_items, line_count, part_labels, probe_items, token_types  # noqa: E402

GAMES = ("mines-train-100k", "tiles-train-after", "cube8-train-200k")


@torch.no_grad()
def collect(model, x, block, batch_size=250):
    """Block `block`'s MLP input and the residual leaving the block, at every token: two (N, T, D), float16 CPU."""
    mi, ro = [], []
    for i in range(0, len(x), batch_size):
        got = []
        handle = model.blocks[block].mlp.register_forward_pre_hook(lambda m, a: got.append(a[0]))
        try:
            with capture(model, "resid", [block + 1]) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
                model(x[i : i + batch_size].cuda(), last=True)
        finally:
            handle.remove()
        mi.append(got[0].half().cpu())
        ro.append(rs[block + 1][0].half().cpu())
    return torch.cat(mi), torch.cat(ro)


def negative_prompts(tok, n, data_dir, plus=0):
    """Other tasks' prompts, (N, T) per task: n training items of each other game (its most common prompt length)
    and n windows of 256 tokens of pretraining text (the train split); and with plus, that many windows of text with a
    "+" token at a random place."""
    out = {}
    for name in GAMES:
        ex = encode(tok, load_set(name, 4 * n))
        rows = [list(map(int, e[0][: e[1]])) for e in ex]
        common = max({len(r) for r in rows}, key=lambda L: sum(len(r) == L for r in rows))
        out[name] = torch.tensor([r for r in rows if len(r) == common][:n])
    data = TokenData(data_dir)
    out["text"] = data.sequential_batch(n, 256, 0, "cpu")[0]
    if plus:
        ids = [t for t in range(tok.get_vocab_size()) if tok.decode([t]).strip() == "+"]
        seg = np.asarray(data._tokens("train")[256 * n : 256 * n + 200_000_000])
        at = np.flatnonzero(np.isin(seg, ids))
        at = at[np.linspace(0, len(at) - 1, plus).astype(int)]
        start = np.clip(at - np.random.default_rng(0).integers(0, 256, len(at)), 0, len(seg) - 256)
        out["text+"] = torch.from_numpy(np.stack([seg[s : s + 256] for s in start]).astype(np.int64))
    return out


def ridge(pairs, lam=1e-4, chunk=50_000):
    """W minimizing sum |X W - Y|^2 + lam tr(X'X)/D |W|^2 over (X, Y) pairs, no intercept (float64 on the GPU)."""
    A, B = None, None
    for X, Y in pairs:
        for i in range(0, len(X), chunk):
            Xc, Yc = X[i : i + chunk].cuda().double(), Y[i : i + chunk].cuda().double()
            if A is None:
                A = torch.zeros(Xc.size(1), Xc.size(1), dtype=torch.float64, device="cuda")
                B = torch.zeros(Xc.size(1), Yc.size(1), dtype=torch.float64, device="cuda")
            A += Xc.T @ Xc
            B += Xc.T @ Yc
    A += lam * A.diagonal().mean() * torch.eye(len(A), dtype=torch.float64, device="cuda")
    return torch.linalg.solve(A, B).float()


def ramp(e, z, lo, hi, k):
    """About clip((hi - z) / (hi - lo), 0, 1), with e for the constant: what the two neurons compute."""
    return (F.silu(k * (hi * e - z)) - F.silu(k * (lo * e - z))) / (k * (hi - lo))


def rise(c, z, lo, hi, k):
    """About c clip((z / c - lo) / (hi - lo), 0, 1): a rising ramp of z, c for the constant."""
    return (F.silu(k * (z - lo * c)) - F.silu(k * (z - hi * c))) / (k * (hi - lo))


def rise_neurons(w_c, w_z, lo, hi, k, w_m):
    """Gate and up rows of the two neurons whose sum is m rise(c, z, lo, hi, k)."""
    up = w_m / (k * (hi - lo))
    return torch.stack([k * (w_z - lo * w_c), k * (w_z - hi * w_c)]), torch.stack([up, -up])


def neurons(w_e, w_z, lo, hi, k, sign, w_m=None):
    """Gate and up rows of the two neurons whose sum is ramp(e, z, lo, hi, k) m / e, m = e unless w_m is given (sign -1:
    z and its edges negated, which gives the rising ramp clip((z - lo') / (hi' - lo')) for lo' = -hi, hi' = -lo)."""
    w_z = sign * w_z
    up = (w_e if w_m is None else w_m) / (k * (hi - lo))
    return torch.stack([k * (hi * w_e - w_z), k * (lo * w_e - w_z)]), torch.stack([up, -up])


def quiet(Rs, n, avoid=None):
    """The direction of least variance of the residuals Rs (each (N, T, D); the first n prompts), and its std; with
    avoid, a direction orthogonal to it."""
    D = Rs[0].size(-1)
    C = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    for R in Rs:
        mu = sum(R[i : i + 250].cuda().double().sum((0, 1)) for i in range(0, n, 250)) / (n * R.size(1))
        for i in range(0, n, 250):
            Rc = R[i : min(i + 250, n)].reshape(-1, D).cuda().double() - mu
            C += Rc.T @ Rc / (n * R.size(1))
    if avoid is not None:
        a = avoid.double() / avoid.norm()
        C += C.diagonal().max() * 10 * torch.outer(a, a)
    lam, vec = torch.linalg.eigh(C)
    return vec[:, 0].float(), lam[0].clamp(min=0).sqrt().item() / len(Rs) ** 0.5, lam[-1].sqrt().item()


def rule_set(tok, items, rule, n_max=500):
    """At most n_max of the positions where the rule has a move (evenly spread), with the rule's squares as their legal
    ones; and the empty cells the rule vetoes, (N, 64)."""
    bb = boards(items)
    allowed = torch.stack([line_count(me, opp, LINES[rule]) for me, opp in bb]) > THETA[rule]
    keep = allowed.any(1).nonzero()[:, 0].tolist()
    keep = keep[:: -(-len(keep) // n_max)]
    data, bb = OthelloSet(tok, [items[i] for i in keep]), [bb[i] for i in keep]
    data.legal = allowed[keep]
    empty = torch.stack([token_types(me, opp)[:, 0] for me, opp in bb])
    return data, empty & ~data.legal, empty, torch.stack([line_count(me, opp, LINES["normal"]) for me, opp in bb]) > 0


def mass(model, data):
    """The answer's probability mass on the rule's squares, and how often its greedy answer is one."""
    out = othello_scores(model, data, batch_size=len(data.x))["id"]
    return out["legal_mass"], out["legal"]


class Write(torch.nn.Module):
    """The model with minus c veto u added to the empty cells' tokens at the input of block L."""

    def __init__(self, model, L, c, veto, u):
        super().__init__()
        self.model, self.L, self.w = model, L, (c * veto.float().cuda())[..., None] * u

    def forward(self, x, last=True):
        def fn(h):
            h = h.clone()
            h[:, POS] -= self.w.to(h.dtype)
            return h

        with hook(self.model, "resid", self.L, fn):
            return self.model(x, last=True)


@torch.no_grad()
def locate(model, tok, items, rule, c=3.0, tol=0.02):
    """--block -1: the block whose input the rule's write is to reach (see the docstring)."""
    data, veto, empty, legal = rule_set(tok, items, rule)
    Ls = list(range(1, len(model.blocks)))
    with capture(model, "resid", Ls) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
        model(data.x.cuda(), last=True)
    res = {"none": mass(model, data)}
    for L in Ls:
        h = rs[L][0][:, POS].float()
        u = h[legal.cuda()].mean(0) - h[(empty & ~legal).cuda()].mean(0)
        res[L] = mass(Write(model, L, c, veto, u), data)
    del rs
    best = max(res[L][0] for L in Ls)
    pick = max(L for L in Ls if res[L][0] >= best - tol)
    print(f"where ({len(data.x)} positions): the answer's mass on the rule's squares, and greedy, with the oracle write "
          f"at block L's input:\n  " + ", ".join(f"{L}: {m:.3f} / {g:.3f}" for L, (m, g) in res.items())
          + f"\n  -> the rule's block at {pick}", flush=True)
    return pick, {str(L): v for L, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--rule", choices=sorted(THETA), default="two")
    ap.add_argument("--block", type=int, default=3, help="the MLP of the rule's neurons (3: they write into layer 4); -1: found")
    ap.add_argument("--c", type=float, default=3.0, help="0: the smallest c within 0.01 of the best (see the docstring)")
    ap.add_argument("--auto", action="store_true", help="the whole method, where and c from the games (see the docstring)")
    ap.add_argument("--cell_share", type=float, default=0.0, help="> 0: the empty cells' share of e's fit")
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--n_probe", type=int, default=6000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--fit_games", type=int, default=0, help="> 0: fit on every position of this many whole games")
    ap.add_argument("--add_items", nargs="*", default=[], help="jsonl of more positions to fit on (rule_play.py --dump)")
    ap.add_argument("--negatives", type=int, default=0, help="items (and text windows) per other task")
    ap.add_argument("--plus", type=int, default=0, help="text windows with a + token, as negatives too")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--cell_weight", type=float, default=1.0, help="the empty cells' weight in e's fit")
    ap.add_argument("--mine", type=float, default=0.0, help="> 1: refit e with its hard negatives weighing this")
    ap.add_argument("--mine_at", type=float, default=0.2, help="a hard negative: |e| above this")
    ap.add_argument("--edges", type=float, default=0.0,
                    help="> 0: the step's edges at quantiles of g / e instead (see the docstring)")
    ap.add_argument("--two_layer", type=int, default=-1, help="the block of the per-line steps (< --block)")
    ap.add_argument("--alpha", type=float, default=20.0, help="the per-line steps' write, in std of the residual on r")
    ap.add_argument("--insert", action="store_true", help="the rule's neurons in a new block at index --block")
    ap.add_argument("--sharpen", type=int, default=-1, help="the block of the sharp 'empty cell' step (< --block)")
    ap.add_argument("--sharpen_edges", type=float, nargs=2, default=(0.5, 0.7))
    ap.add_argument("--sharpen_k", type=float, default=30.0)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.auto:
        for k, v in dict(block=-1, c=0.0, cell_share=0.65, negatives=300, plus=1000, edges=0.05, mine=10.0, mine_at=0.35,
                         insert=True).items():
            if getattr(args, k) == ap.get_default(k):  # what is given on the command line stays
                setattr(args, k, v)
    torch.set_float32_matmul_precision("high")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    sd, d_ff = ck["model"], ck["model_config"]["d_ff"]
    theta, lines = THETA[args.rule], LINES[args.rule]
    if args.fit_games:  # every position of that many whole games to fit on; held out, n_val positions of other games
        fit = [it for g in game_items(args.fit_games) for it in g]
        seen = {it["id"].rsplit("-", 1)[0] for it in fit}
        val = [it for it in probe_items(2 * args.n_val) if it["id"].rsplit("-", 1)[0] not in seen][: args.n_val]
        print(f"fitted on {args.fit_games} games ({len(fit)} positions)", flush=True)
    else:
        fit = probe_items(args.n_probe)
        fit, val = fit[: -args.n_val], fit[-args.n_val :]
    for path in args.add_items:
        more = [json.loads(line) for line in open(path)]
        print(f"and {len(more)} positions of {path}", flush=True)
        fit += more
    items = fit + val
    n = len(items) - args.n_val
    where = None
    if args.block < 0:
        base = GPT(GPTConfig(**ck["model_config"])).cuda()
        base.load_state_dict(sd)
        args.block, where = locate(base.eval(), tok, items[:n], args.rule)
        del base
        if args.auto:
            args.two_layer = args.sharpen = args.block - 1
    assert args.two_layer < args.block and args.sharpen < args.block
    if args.insert:  # an empty block at index block: attention all zero, every norm's gain 1
        L = ck["model_config"]["n_layer"]
        for i in reversed(range(args.block, L)):
            for k in [k for k in sd if k.startswith(f"blocks.{i}.")]:
                sd[k.replace(f"blocks.{i}.", f"blocks.{i + 1}.", 1)] = sd.pop(k)
        for k in [k for k in sd if k.startswith(f"blocks.{args.block + 1}.")]:
            v = sd[k]
            sd[k.replace(f"blocks.{args.block + 1}.", f"blocks.{args.block}.", 1)] = (
                torch.ones_like(v) if k.endswith("norm.weight") else torch.zeros_like(v))
        ck["model_config"]["n_layer"] = L + 1
    two = args.two_layer >= 0
    extra = 2 * len(lines) + 2 * (args.sharpen == args.two_layer) if two else 2
    for i in range(ck["model_config"]["n_layer"]):  # room for the new neurons in every block, zero where unused
        for name in ("w_gate", "w_up"):
            W = sd[f"blocks.{i}.mlp.{name}.weight"]
            sd[f"blocks.{i}.mlp.{name}.weight"] = torch.cat([W, W.new_zeros(extra, W.size(1))])
        W = sd[f"blocks.{i}.mlp.w_down.weight"]
        sd[f"blocks.{i}.mlp.w_down.weight"] = torch.cat([W, W.new_zeros(W.size(0), extra)], 1)
    mcfg = {**ck["model_config"], "d_ff": d_ff + extra}
    dt = sd["blocks.0.mlp.w_gate.weight"].dtype

    def build():
        m = GPT(GPTConfig(**mcfg)).cuda()
        m.load_state_dict(sd)
        return m.eval()

    def put(block, slot, gate, up, down):
        p = f"blocks.{block}.mlp."
        sd[p + "w_gate.weight"][d_ff + slot : d_ff + slot + len(gate)] = gate.cpu().to(dt)
        sd[p + "w_up.weight"][d_ff + slot : d_ff + slot + len(up)] = up.cpu().to(dt)
        sd[p + "w_down.weight"][:, d_ff + slot : d_ff + slot + len(gate)] = down.cpu().to(dt)

    bb = boards(items)
    xp = prompts(tok, items)
    N, T = xp.shape
    empty = torch.stack([token_types(me, opp)[:, 0] for me, opp in bb])  # (N, 64)
    count = torch.stack([line_count(me, opp, lines) for me, opp in bb])
    legal = torch.stack([line_count(me, opp, LINES["normal"]) for me, opp in bb]) > 0
    is_cell = torch.zeros(N, T, dtype=torch.bool)
    is_cell[:, POS] = empty
    negs = negative_prompts(tok, args.negatives, args.data_dir, args.plus) if args.negatives else {}
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    if args.cell_share:  # the cells' weight, so that they are that share of e's fit
        cells = int(is_cell[:n].sum())
        rest = n * T - cells + sum(nfit[k] * v.size(1) for k, v in negs.items())
        args.cell_weight = max(1.0, args.cell_share / (1 - args.cell_share) * rest / cells)
        print(f"e's fit: {cells} empty cells, {rest} other tokens: the cells weigh {args.cell_weight:.1f}", flush=True)

    def held(NX):
        return {k: v[nfit[k] :].reshape(-1, v.size(-1)).cuda().float() for k, v in NX.items()}

    def fit_one(X, NX):
        """b, a readout of 1 at every token of every set: the constant."""
        pairs = [(X[:n].reshape(-1, X.size(-1)), torch.ones(n * X.size(1), 1))]
        pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)), torch.ones(nfit[k] * v.size(1), 1)) for k, v in NX.items()]
        return ridge(pairs)[:, 0]

    def fit_e(model, block, X, NX=None):
        """e at block's MLP input, with the other tasks' tokens as negatives; and those tokens' inputs, held out."""
        NX = NX if NX is not None else {k: collect(model, v, block)[0] for k, v in negs.items()}
        pairs = [(X[:n].reshape(-1, X.size(-1)), is_cell[:n].reshape(-1, 1).float())]
        pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)), torch.zeros(nfit[k] * v.size(1), 1)) for k, v in NX.items()]
        if args.cell_weight > 1:  # the empty cells once more, so that they weigh cell_weight in all
            Xe, a = X[:n][is_cell[:n]], (args.cell_weight - 1) ** 0.5
            pairs.append((Xe * a, torch.full((len(Xe), 1), a)))
        w = ridge(pairs)[:, 0]
        if args.mine > 1:  # hard negatives, found by e itself: the other tasks' tokens it still takes for cells
            hard = {k: torch.zeros(nfit[k] * v.size(1), dtype=torch.bool) for k, v in NX.items()}
            for r in range(2):
                for k, v in NX.items():
                    vf = v[: nfit[k]].reshape(-1, v.size(-1))
                    hard[k] |= ((vf.cuda().float() @ w).abs() > args.mine_at).cpu()
                    ids = negs[k][: nfit[k]].reshape(-1)[hard[k]]
                    vals, cnts = ids.unique(return_counts=True)
                    top = ", ".join(f"{tok.decode([int(vals[i])])!r} {int(cnts[i])}" for i in cnts.argsort(descending=True)[:4])
                    print(f"  round {r + 1}, {k}: {int(hard[k].sum())} hard negatives of {len(vf)} ({top})", flush=True)
                a = (args.mine - 1) ** 0.5
                Xh = torch.cat([v[: nfit[k]].reshape(-1, v.size(-1))[hard[k]] for k, v in NX.items()])
                w = ridge(pairs + [(Xh * a, torch.zeros(len(Xh), 1))])[:, 0]
        return w, held(NX)

    def report_e(w_e, X, NXv):
        e = X[n:].cuda().float() @ w_e
        ec = e[:, POS][empty[n:].cuda()]
        other = ~is_cell[n:].cuda()
        print(f"e at empty cells {ec.mean():.3f} (1% {ec.quantile(0.01):.3f}, below 0.8 {(ec < 0.8).float().mean():.4f});"
              f" other Othello tokens mean |e| {e[other].abs().mean():.4f}, max {e[other].abs().max():.3f}", flush=True)
        for k, v in NXv.items():
            ek = v @ w_e
            print(f"  e on {k}: mean |e| {ek.abs().mean():.4f}, max {ek.abs().max():.3f}, share above 0.2 "
                  f"{(ek.abs() > 0.2).float().mean():.4f}", flush=True)
        return e

    model = build()
    if two:  # the per-line steps, written along r
        b1 = args.two_layer
        X1, R1 = collect(model, xp, b1)
        w_e1, NX1v = fit_e(model, b1, X1)
        report_e(w_e1, X1, NX1v)
        Y8 = torch.stack([part_labels(me, opp, "cell8") for me, opp in bb])  # (N, 64, 8)
        Xc1 = X1[:, POS]
        W_l = ridge([(Xc1[:n][empty[:n]], Y8[:n][empty[:n]])])  # (D, 8)
        r, sd_r, top = quiet([R1], n)
        alpha = args.alpha * max(sd_r, 1e-3)
        print(f"r: residual std {sd_r:.4f} along it (largest {top:.1f}); the steps write alpha = {alpha:.3f} "
              f"per line", flush=True)
        Xv1 = Xc1[n:].cuda().float()
        e1 = Xv1 @ w_e1
        ev = empty[n:].cuda()
        for j, d in enumerate(NAMES):
            if d not in lines:
                continue
            s = 1 - ramp(e1, Xv1 @ W_l[:, j], 0.25, 0.75, args.k)
            y = Y8[n:, :, j].cuda().bool()
            print(f"  step {d:10s} at the empty cells: {s[ev & y].mean():.3f} where legal, {s[ev & ~y].mean():.3f} "
                  f"where not; acc {((s > 0.5) == y)[ev].float().mean():.4f}", flush=True)
        for i, d in enumerate(lines):
            gate, up = neurons(w_e1, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1)
            put(b1, 2 * i, gate, up, (alpha * r)[:, None].expand(-1, 2))
        del Xc1, Xv1
        model = build()

    if args.sharpen >= 0:  # a sharp step of "an empty cell" in block b0, written along s
        b0 = args.sharpen
        X0, R0 = (X1, R1) if two and b0 == b1 else collect(model, xp, b0)
        NX0 = {k: collect(model, v, b0)[0] for k, v in negs.items()}
        w_b0 = fit_one(X0, NX0)
        w_e0, NX0v = fit_e(model, b0, X0, NX0)
        print(f"block {b0}: the step's e", flush=True)
        report_e(w_e0, X0, NX0v)
        _, Rb = collect(model, xp[:n], args.block)
        s_dir, sd_s, _ = quiet([R0, Rb], n, r if two else None)
        a_s = args.alpha * max(sd_s, 1e-3)
        lo_s, hi_s = args.sharpen_edges
        step0 = lambda Xs: rise(Xs @ w_b0, Xs @ w_e0, lo_s, hi_s, args.sharpen_k) * (Xs @ w_b0)  # noqa: E731
        F0 = torch.cat([step0(X0[i : i + 250].cuda().float()) for i in range(0, N, 250)])  # (N, T)
        f0c = F0[n:][:, POS][empty[n:].cuda()]
        print(f"  the step at the empty cells: mean {f0c.mean():.3f}, 1% {f0c.quantile(0.01):.3f}, below 0.9 "
              f"{(f0c < 0.9).float().mean():.4f}; written x {a_s:.2f} along s (residual std {sd_s:.3f})", flush=True)
        for k, v in NX0v.items():
            fk = step0(v)
            print(f"  the step on {k}: mean |.| {fk.abs().mean():.5f}, max {fk.abs().max():.3f}, share above 0.1 "
                  f"{(fk.abs() > 0.1).float().mean():.5f}", flush=True)
        gate, up = rise_neurons(w_b0, w_e0, lo_s, hi_s, args.sharpen_k, w_b0)
        put(b0, 2 * len(lines) if two and b0 == b1 else 0, gate, up, (a_s * s_dir)[:, None].expand(-1, 2))
        del X0, R0, NX0, NX0v, Rb
        model = build()
    if two:
        del X1, R1

    X, R = collect(model, xp, args.block)
    w_e, NXv = fit_e(model, args.block, X)
    e = report_e(w_e, X, NXv)
    w_m = None  # what the threshold's write is scaled by: e, or the sharp step read off s
    if args.sharpen >= 0:
        w_s = s_dir.cuda() / sd[f"blocks.{args.block}.mlp_norm.weight"].cuda().float()
        NXb = {k: collect(model, v, args.block)[0] for k, v in negs.items()}
        w_bb = fit_one(X, NXb)
        del NXb
        A = torch.stack([X[:n].reshape(-1, X.size(-1)).cuda().float() @ w for w in (w_s, w_bb)], 1)
        coef = torch.linalg.lstsq(A.double(), F0[:n].reshape(-1, 1).double()).solution[:, 0].float()
        w_m = coef[0] * w_s + coef[1] * w_bb
        mc = (X[n:][:, POS].cuda().float() @ w_m)[empty[n:].cuda()]
        mo = (X[n:].cuda().float() @ w_m)[~is_cell[n:].cuda()]
        print(f"m (the step read at block {args.block}): at the empty cells mean {mc.mean():.3f}, 1% {mc.quantile(0.01):.3f}; "
              f"other Othello tokens mean |m| {mo.abs().mean():.4f}, max {mo.abs().max():.3f}", flush=True)
        for k, v in NXv.items():
            mk = v @ w_m
            print(f"  m on {k}: mean |m| {mk.abs().mean():.4f}, max {mk.abs().max():.3f}, share above 0.1 "
                  f"{(mk.abs() > 0.1).float().mean():.5f}", flush=True)
    Xc = X[:, POS]
    w_g = ridge([(Xc[:n][empty[:n]], count[:n][empty[:n]][:, None])])[:, 0]
    Rf = R[:n][:, POS].float()
    u = (Rf[legal[:n]].mean(0) - Rf[empty[:n] & ~legal[:n]].mean(0)).cuda()
    del Rf
    g_fit = Xc[:n][empty[:n]].cuda().float() @ w_g
    c_fit = count[:n][empty[:n]].cuda()
    if args.edges:  # the neurons compare g with t e, so place the edges on g / e at the legal cells
        q = (g_fit / (Xc[:n][empty[:n]].cuda().float() @ w_e).clamp(min=0.3))[legal[:n][empty[:n]].cuda()]
        cq = c_fit[legal[:n][empty[:n]].cuda()]
        lo = q[cq == theta - 0.5].quantile(1 - args.edges).item()
        hi = q[cq == theta + 0.5].quantile(args.edges).item()
        if hi - lo < 0.2:  # the two counts overlap there: a narrow step between them
            lo, hi = (lo + hi) / 2 - 0.1, (lo + hi) / 2 + 0.1
    elif args.calibrate:
        lo, hi = (g_fit[c_fit == c].mean().item() for c in (theta - 0.5, theta + 0.5))
    else:
        lo, hi = theta - 0.5, theta + 0.5
    print(f"step edges lo {lo:.3f}, hi {hi:.3f}", flush=True)

    Xv = X[n:].cuda().float()
    g = Xv[:, POS] @ w_g
    s = ramp(e[:, POS], g, lo, hi, args.k)
    cv, ev, lv = count[n:].cuda(), empty[n:].cuda(), legal[n:].cuda()
    print("g by true count at the empty cells: " + ", ".join(
        f"{int(c)}: {g[ev & (cv == c)].mean():.2f}" for c in cv[ev].unique().tolist()))
    pos = cv[lv] > theta
    print(f"g at the legal cells: auroc {auroc(g[lv].cpu(), pos.cpu()):.4f}, "
          f"acc {((g[lv] > (lo + hi) / 2) == pos).float().mean():.4f}")
    print("step by true count at the legal cells: " + ", ".join(
        f"{int(c)}: {s[lv & (cv == c)].mean():.3f}" for c in cv[lv].unique().tolist()))
    other = ~is_cell[n:].cuda()
    mult = lambda Xs, es: es if w_m is None else Xs @ w_m  # noqa: E731
    leak = (ramp(e, Xv @ w_g, lo, hi, args.k) * mult(Xv, e))[other]
    print(f"write elsewhere on Othello (step e, x c |u|, |u| = {u.norm():.1f}): mean |.| {leak.abs().mean():.4f}, "
          f"share above 0.1 {(leak.abs() > 0.1).float().mean():.5f}")
    for k, v in NXv.items():
        ek = v @ w_e
        lk = ramp(ek, v @ w_g, lo, hi, args.k) * mult(v, ek)
        print(f"  write on {k}: mean |.| {lk.abs().mean():.4f}, share above 0.1 {(lk.abs() > 0.1).float().mean():.5f}")

    gate, up = neurons(w_e, w_g, lo, hi, args.k, 1, w_m)
    cs = None
    if args.c <= 0:  # the smallest c within 0.01 of the best mass on the rule's squares, on the fitted positions
        data = rule_set(tok, items[:n], args.rule)[0]
        cs = {}
        for c in (1, 1.5, 2, 3, 4, 6, 8):
            put(args.block, 0, gate, up, (-c * u)[:, None].expand(-1, 2))
            cs[c] = mass(build(), data)
        best = max(m for m, _ in cs.values())
        args.c = min(c for c, (m, _) in cs.items() if m >= best - 0.01)
        print("c: the mass on the rule's squares / greedy, on the fitted positions: " + ", ".join(
            f"{c:g}: {m:.3f} / {g:.3f}" for c, (m, g) in cs.items()) + f" -> c {args.c:g}", flush=True)
    put(args.block, 0, gate, up, (-args.c * u)[:, None].expand(-1, 2))
    ck["model"], ck["model_config"] = sd, mcfg
    ck["compiled"] = {"rule": args.rule, "block": args.block, "c": args.c, "k": args.k, "base": args.ckpt,
                      "negatives": args.negatives, "plus": args.plus, "calibrate": args.calibrate, "edges": args.edges, "cell_weight": args.cell_weight, "mine": args.mine, "mine_at": args.mine_at, "two_layer": args.two_layer, "insert": args.insert,
                      "sharpen": args.sharpen, "fit_games": args.fit_games, "add_items": args.add_items, "sharpen_edges": list(args.sharpen_edges), "sharpen_k": args.sharpen_k,
                      "lo": lo, "hi": hi, "auto": args.auto, "cell_share": args.cell_share, "where": where,
                      "c_scan": cs and {str(c): v for c, v in cs.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out)

    # the saved model against the function above, on the held-out prompts
    compiled = build()
    _, R2 = collect(compiled, xp[n:], args.block)
    want = -args.c * (s * mult(Xv[:, POS], e[:, POS]))[..., None] * u
    got = R2[:, POS].cuda().float() - R[n:][:, POS].cuda().float()
    print(f"saved {args.out}: change leaving block {args.block} at the board tokens, against the function: "
          f"relative error {(got - want).norm() / want.norm():.4f}")


if __name__ == "__main__":
    main()
