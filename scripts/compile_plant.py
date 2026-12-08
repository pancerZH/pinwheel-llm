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

Stage 15: --game mines --rule nb3 (plant_games.py: each game gives its candidate cells, the 8 per-direction facts,
the cells its decision favours and its answer's two tokens; the method is the same for every game). Minesweeper's
answer names the row first and reads it off the row label, so the cell veto alone reaches 0.82 at best; the
compiler then also vetoes each row label whose row has no cell both allowed and favoured (15b: a readout of that at the
label, its ridge strength by 5-fold cross-validation over contiguous folds, so a game's positions stay in one fold; its
write scaled by a sharp step of "a row label", like the cells'). Off the game (15d/15e): the sharp steps are written
along directions quiet on every task's residual about the game's own mean (the threshold's write is ramp(e, g) times
the step read back, m, and m on the other tasks was 0.3-0.7 with a direction quiet on the game alone; now 0.03-0.06),
the per-line steps' r stays quiet on the game only (quiet on every task it made g worse, and its noise reaches the
other tasks only through m), and --balance makes the other tasks' tokens weigh at least as much as the game's own
other tokens (on all 5000 positions they were diluted). The positions the settings are chosen on are those where the
rule changes the decision (some favoured cell allowed and some vetoed), as mines_rule.py's. Minesweeper on 10 / 50
games / all: 0.741 / 0.814 / 0.856 of the positions answered with an allowed cell (base 0.515); Othello, cube, 2048
and text about unchanged. (15f/15g: a head in the new block's empty attention gathering each row's cells into its
label, from linear row codes or the base's own row-gathering head L7.h4, did worse and was dropped.)

Stage 15h-15n (in --auto): with the true vetoes in place of the readouts, on 10 games the cell count cost 0.13 and the
row readout 0.01; the count's readout (640 numbers, ridge 1e-4) fitted the 156 positions of 10 games too closely and
its edges were placed on its fitted values. --cv_count picks the count's ridge strength by cross-validation over
contiguous positions (games) and places the edges on its out-of-fold values, --cv_lines does the same for each line's
readout; reading the count back off r alone (the sum of the per-line steps, 2 numbers) was never the better one, and
did worse on Othello. With a row level, c and c_g are scanned together (c alone, with no row veto, came out too high).
Minesweeper on 10 / 20 / 50 games / all: 0.788 / 0.818 / 0.834 / 0.854 (15e 0.741 / 0.777 / 0.814 / 0.856); Othello
two lines on 10 games 0.926 (0.914). What is left above that is mostly the base keeping its own cell in its own row:
with the true vetoes 0.92-0.93, and 30 of the 35 failures in the row the base picks choose the base's own vetoed cell.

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
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.data import TokenData
from pinwheel.interp.common import auroc, prompts
from pinwheel.interp.hooks import capture, hook
from pinwheel.interp.othello import NAMES
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import load_set
from pinwheel.sft import encode
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from plant_games import GAMES, OTHER_TASKS, allowed, cell_scores  # noqa: E402
from plant_games import count as count_of  # noqa: E402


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


def negative_prompts(G, tok, n, data_dir, plus=0):
    """Other tasks' prompts, (N, T) per task: n training items of each other game (its most common prompt length)
    and n windows of 256 tokens of pretraining text (the train split); and with plus, that many windows of text with
    the game's cell token ("+", "#") at a random place."""
    out = {}
    for name in [t for t in OTHER_TASKS if t != G.task]:
        ex = encode(tok, load_set(name, 4 * n))
        rows = [list(map(int, e[0][: e[1]])) for e in ex]
        common = max({len(r) for r in rows}, key=lambda L: sum(len(r) == L for r in rows))
        out[name] = torch.tensor([r for r in rows if len(r) == common][:n])
    data = TokenData(data_dir)
    out["text"] = data.sequential_batch(n, 256, 0, "cpu")[0]
    if plus:
        ids = [t for t in range(tok.get_vocab_size()) if tok.decode([t]).strip() == G.cell_text]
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


def mean_res(R):
    """The mean residual over every token of R (M, T, D)."""
    return sum(R[i : i + 250].cuda().double().sum((0, 1)) for i in range(0, len(R), 250)) / (len(R) * R.size(1))


def quiet(Rs, avoid=()):
    """The direction of least variance of the residuals Rs, a list of (R (M, T, D), mu: the point it varies about, the
    game's own mean for the other tasks, so that their offset from it counts too; None: R's mean), and its std;
    orthogonal to every direction in avoid."""
    D = Rs[0][0].size(-1)
    C = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    for R, mu in Rs:
        mu = mean_res(R) if mu is None else mu
        for i in range(0, len(R), 250):
            Rc = R[i : i + 250].reshape(-1, D).cuda().double() - mu
            C += Rc.T @ Rc / (len(R) * R.size(1))
    for a in avoid:
        a = a.double() / a.norm()
        C += C.diagonal().max() * 10 * torch.outer(a, a)
    lam, vec = torch.linalg.eigh(C)
    return vec[:, 0].float(), lam[0].clamp(min=0).sqrt().item() / len(Rs) ** 0.5, lam[-1].sqrt().item()


def rule_set(G, tok, items, rule, n_max=500):
    """At most n_max of the positions where the rule changes the decision (evenly spread): some cell the normal
    rule's decision favours is allowed and some is vetoed (stage 15g: as mines_rule.py's positions; Minesweeper's
    allowed cells are not all safe, and where none is the rule asks for a mine). Their prompts, the cells the rule
    allows, the candidate cells, those the rule vetoes and those the decision favours, (N, n_cells)."""
    sts = [G.state(it) for it in items]
    ok = torch.stack([allowed(G, st, rule) for st in sts])
    fav = torch.stack([G.favoured(st) for st in sts])
    keep = ((ok & fav).any(1) & (fav & ~ok).any(1)).nonzero()[:, 0].tolist()
    keep = keep[:: -(-len(keep) // n_max)]
    cells = torch.stack([G.cells(sts[i]) for i in keep])
    return SimpleNamespace(x=prompts(tok, [items[i] for i in keep]), allowed=ok[keep], cells=cells,
                           veto=cells & ~ok[keep], favoured=fav[keep], answer=G.answer(tok), pos=G.pos)


def mass(model, data):
    """The answer's probability mass on the cells the rule allows, and how often its greedy answer is one."""
    lp, greedy = cell_scores(model, data.x, *data.answer, batch_size=len(data.x))
    ok = data.allowed[torch.arange(len(greedy)), greedy.clamp(min=0)] & (greedy >= 0)
    return (lp.exp() * data.allowed).sum(1).mean().item(), ok.float().mean().item()


class Write(torch.nn.Module):
    """The model with minus c veto u added to the candidate cells' tokens at the input of block L."""

    def __init__(self, model, L, c, veto, u, pos):
        super().__init__()
        self.model, self.L, self.pos, self.w = model, L, pos, (c * veto.float().cuda())[..., None] * u

    def forward(self, x, last=True):
        def fn(h):
            h = h.clone()
            h[:, self.pos] -= self.w.to(h.dtype)
            return h

        with hook(self.model, "resid", self.L, fn):
            return self.model(x, last=True)


@torch.no_grad()
def locate(G, model, tok, items, rule, c=3.0, tol=0.02):
    """--block -1: the block whose input the rule's write is to reach (see the docstring)."""
    data = rule_set(G, tok, items, rule)
    Ls = list(range(1, len(model.blocks)))
    with capture(model, "resid", Ls) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
        model(data.x.cuda(), last=True)
    res = {"none": mass(model, data)}
    for L in Ls:
        h = rs[L][0][:, G.pos].float()
        u = h[data.favoured.cuda()].mean(0) - h[(data.cells & ~data.favoured).cuda()].mean(0)
        res[L] = mass(Write(model, L, c, data.veto, u, G.pos), data)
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
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="two", help="one of the game's rules (plant_games.py)")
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
    ap.add_argument("--sharpen_auto", action="store_true", help="the step's lower edge above the other tasks' e")
    ap.add_argument("--cv_lines", action="store_true", help="each line's readout's ridge strength by cross-validation over games")
    ap.add_argument("--cv_count", action="store_true", help="the count's ridge strength and its edges by cross-validation over games")
    ap.add_argument("--balance", action="store_true",
                    help="the other tasks' tokens weigh at least as much as the game's own other tokens in every fit")
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.auto:
        for k, v in dict(block=-1, c=0.0, cell_share=0.65, negatives=300, plus=1000, edges=0.05, mine=10.0, mine_at=0.35,
                         insert=True, sharpen_auto=True, balance=True, cv_lines=True, cv_count=True).items():
            if getattr(args, k) == ap.get_default(k):  # what is given on the command line stays
                setattr(args, k, v)
    torch.set_float32_matmul_precision("high")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    sd, d_ff = ck["model"], ck["model_config"]["d_ff"]
    G = GAMES[args.game]
    lines, theta = G.rules[args.rule]
    fit, val = G.fit_val(args.fit_games, args.n_probe, args.n_val)  # held out: n_val positions of other games
    if args.fit_games:
        print(f"fitted on {args.fit_games} games ({len(fit)} positions)", flush=True)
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
        args.block, where = locate(G, base.eval(), tok, items[:n], args.rule)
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
    grp = 2 * bool(G.groups)  # the row level's neurons: a step beside the cells' step, a threshold beside theirs
    s_slot = 2 * len(lines) if two and args.sharpen == args.two_layer else 0
    extra = max(2 * len(lines) * two, (s_slot + 2 + grp) * (args.sharpen >= 0), 2 + grp)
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

    sts = [G.state(it) for it in items]
    xp = prompts(tok, items)
    N, T = xp.shape
    POS = G.pos
    empty = torch.stack([G.cells(st) for st in sts])  # (N, n_cells): the candidate cells
    count = torch.stack([count_of(G, st, args.rule) for st in sts])
    legal = torch.stack([G.favoured(st) for st in sts])  # what the normal rule's decision favours
    is_cell = torch.zeros(N, T, dtype=torch.bool)
    is_cell[:, POS] = empty
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus) if args.negatives else {}
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    neg_tok = sum(nfit[k] * v.size(1) for k, v in negs.items())
    neg_w = max(1.0, (n * T - int(is_cell[:n].sum())) / max(neg_tok, 1)) if args.balance else 1.0
    if args.cell_share:  # the cells' weight, so that they are that share of e's fit
        cells = int(is_cell[:n].sum())
        rest = n * T - cells + neg_w * neg_tok
        args.cell_weight = max(1.0, args.cell_share / (1 - args.cell_share) * rest / cells)
        print(f"e's fit: {cells} empty cells, {rest:.0f} other tokens (the other tasks' {neg_tok} weighing {neg_w:.1f}):"
              f" the cells weigh {args.cell_weight:.1f}", flush=True)
    if G.groups:  # stage 15b: the row level (see plant_games.py)
        P_g, mem = G.groups, torch.tensor(G.members)
        is_grp = torch.zeros(N, T, dtype=torch.bool)
        is_grp[:, P_g] = True
        ok = torch.stack([allowed(G, st, args.rule) for st in sts])
        y_g = (ok & legal)[:, mem].any(-1)  # (N, n_groups): a member the rule allows and the decision favours
        has_g = legal[:, mem].any(-1)  # a member the decision favours: u_g's split
        rest = n * T - n * len(P_g) + neg_w * neg_tok
        w_gw = max(1.0, args.cell_share / (1 - args.cell_share) * rest / (n * len(P_g))) if args.cell_share else 1.0

    def held(NX):
        return {k: v[nfit[k] :].reshape(-1, v.size(-1)).cuda().float() for k, v in NX.items()}

    def fit_one(X, NX):
        """b, a readout of 1 at every token of every set: the constant."""
        pairs = [(X[:n].reshape(-1, X.size(-1)), torch.ones(n * X.size(1), 1))]
        pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)), torch.ones(nfit[k] * v.size(1), 1)) for k, v in NX.items()]
        return ridge(pairs)[:, 0]

    def fit_e(model, block, X, NX=None, pos=None, weight=None):
        """e at block's MLP input (1 at the tokens pos, default the cells), with the other tasks' tokens as negatives;
        and those tokens' inputs, held out."""
        pos = is_cell if pos is None else pos
        weight = args.cell_weight if weight is None else weight
        NX = NX if NX is not None else {k: collect(model, v, block)[0] for k, v in negs.items()}
        pairs = [(X[:n].reshape(-1, X.size(-1)), pos[:n].reshape(-1, 1).float())]
        pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)) * neg_w**0.5, torch.zeros(nfit[k] * v.size(1), 1))
                  for k, v in NX.items()]
        if weight > 1:  # the positives once more, so that they weigh weight in all
            Xe, a = X[:n][pos[:n]], (weight - 1) ** 0.5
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
                a = ((args.mine - 1) * neg_w) ** 0.5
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
        Y8 = torch.stack([G.parts(st).float() for st in sts])  # (N, n_cells, 8)
        Xc1 = X1[:, POS]
        Xe1, Ye1 = Xc1[:n][empty[:n]], Y8[:n][empty[:n]]
        if args.cv_lines:  # each line's ridge strength by 5-fold cross-validation over contiguous positions (games)
            fe = (torch.arange(n) * 5 // n)[:, None].expand(n, empty.size(1))[empty[:n]]
            ee = (Xe1.cuda().float() @ w_e1)[:, None]
            lams = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
            acc = torch.zeros(len(lams), Ye1.size(1))
            for a, lam in enumerate(lams):
                oof = torch.zeros(Ye1.shape, device="cuda")
                for f in range(5):
                    tr, te = fe != f, fe == f
                    oof[te.cuda()] = Xe1[te].cuda().float() @ ridge([(Xe1[tr], Ye1[tr])], lam=lam)
                acc[a] = (((1 - ramp(ee, oof, 0.25, 0.75, args.k)) > 0.5) == Ye1.cuda().bool()).float().mean(0).cpu()
            best = acc.argmax(0).tolist()
            W_l = torch.stack([ridge([(Xe1, Ye1[:, j : j + 1])], lam=lams[b])[:, 0] for j, b in enumerate(best)], 1)
            print("the lines' ridge strengths (out-of-fold acc at 1e-4 -> chosen): " + ", ".join(
                f"{d} {lams[b]:g} ({acc[0, j]:.3f} -> {acc[b, j]:.3f})" for j, (d, b) in enumerate(zip(NAMES, best))), flush=True)
            del ee, oof
        else:
            W_l = ridge([(Xe1, Ye1)])  # (D, 8)
        del Xe1, Ye1
        # quiet on the game only: g on the other tasks is written only through m, quiet on every task (stage 15e: r
        # quiet on every task too made g at the cells worse, Minesweeper 50 games acc 0.956 -> 0.937)
        r, sd_r, top = quiet([(R1[:n], None)])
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
        _, Rb = collect(model, xp[:n], args.block)
        mub = mean_res(Rb)
        sets = [(R0[:n], None), (Rb, mub)] + [(collect(model, v[: nfit[k]], args.block)[1], mub) for k, v in negs.items()]

        def step_of(w_e0, NX0v, at, slot, avoid, what):
            """A sharp step of e (a readout of 1 at the tokens at) in block b0, written along a direction quiet on
            every task: its values at every token, and the direction."""
            lo_s, hi_s = args.sharpen_edges
            ec = (X0[n:].cuda().float() @ w_e0)[at[n:].cuda()]
            if args.sharpen_auto:  # the lower edge above (nearly) every token of every other task
                q = max((v @ w_e0).quantile(0.999).item() for v in NX0v.values())
                lo_s = max(lo_s, q + 0.05)
                hi_s = lo_s + args.sharpen_edges[1] - args.sharpen_edges[0]
                print(f"  the step's edges: other tasks' e 99.9% (the highest task) {q:.3f} -> lo {lo_s:.3f}, "
                      f"hi {hi_s:.3f} (e at the {what}: 1% {ec.quantile(0.01):.3f})", flush=True)
            d, sd_d, _ = quiet(sets, avoid)
            a_d = args.alpha * max(sd_d, 1e-3)
            step0 = lambda Xs: rise(Xs @ w_b0, Xs @ w_e0, lo_s, hi_s, args.sharpen_k) * (Xs @ w_b0)  # noqa: E731
            F0 = torch.cat([step0(X0[i : i + 250].cuda().float()) for i in range(0, N, 250)])  # (N, T)
            f0c = F0[n:][at[n:].cuda()]
            print(f"  the step at the {what}: mean {f0c.mean():.3f}, 1% {f0c.quantile(0.01):.3f}, below 0.9 "
                  f"{(f0c < 0.9).float().mean():.4f}; written x {a_d:.2f} (residual std {sd_d:.3f})", flush=True)
            for k, v in NX0v.items():
                fk = step0(v)
                print(f"  the step on {k}: mean |.| {fk.abs().mean():.5f}, max {fk.abs().max():.3f}, share above 0.1 "
                      f"{(fk.abs() > 0.1).float().mean():.5f}", flush=True)
            gate, up = rise_neurons(w_b0, w_e0, lo_s, hi_s, args.sharpen_k, w_b0)
            put(b0, slot, gate, up, (a_d * d)[:, None].expand(-1, 2))
            return F0, d, [lo_s, hi_s]

        w_e0, NX0v = fit_e(model, b0, X0, NX0)
        print(f"block {b0}: the step's e", flush=True)
        report_e(w_e0, X0, NX0v)
        avoid = [r] if two else []
        F0, s_dir, edges_used = step_of(w_e0, NX0v, is_cell, s_slot, avoid, "empty cells")
        if G.groups:
            w_eg0, NXg0v = fit_e(model, b0, X0, NX0, pos=is_grp, weight=w_gw)
            print(f"block {b0}: the row labels' step", flush=True)
            F0g, s_g, edges_g = step_of(w_eg0, NXg0v, is_grp, s_slot + 2, avoid + [s_dir], "row labels")
            edges_used = [edges_used, edges_g]
            del NXg0v
        del X0, R0, NX0, NX0v, Rb, sets
        model = build()
    if two:
        del X1, R1

    X, R = collect(model, xp, args.block)
    w_e, NXv = fit_e(model, args.block, X)
    e = report_e(w_e, X, NXv)
    w_m = None  # what the threshold's write is scaled by: e, or the sharp step read off s
    if args.sharpen >= 0:
        NXb = {k: collect(model, v, args.block)[0] for k, v in negs.items()}
        w_bb = fit_one(X, NXb)
        del NXb

        def read_back(d, F):
            """The step written along d, read at block from d and the constant."""
            w_d = d.cuda() / sd[f"blocks.{args.block}.mlp_norm.weight"].cuda().float()
            A = torch.stack([X[:n].reshape(-1, X.size(-1)).cuda().float() @ w for w in (w_d, w_bb)], 1)
            coef = torch.linalg.lstsq(A.double(), F[:n].reshape(-1, 1).double()).solution[:, 0].float()
            return coef[0] * w_d + coef[1] * w_bb

        w_m = read_back(s_dir, F0)
        mc = (X[n:][:, POS].cuda().float() @ w_m)[empty[n:].cuda()]
        mo = (X[n:].cuda().float() @ w_m)[~is_cell[n:].cuda()]
        print(f"m (the step read at block {args.block}): at the empty cells mean {mc.mean():.3f}, 1% {mc.quantile(0.01):.3f}; "
              f"other Othello tokens mean |m| {mo.abs().mean():.4f}, max {mo.abs().max():.3f}", flush=True)
        for k, v in NXv.items():
            mk = v @ w_m
            print(f"  m on {k}: mean |m| {mk.abs().mean():.4f}, max {mk.abs().max():.3f}, share above 0.1 "
                  f"{(mk.abs() > 0.1).float().mean():.5f}", flush=True)
    Xc = X[:, POS]
    Xe, ce = Xc[:n][empty[:n]], count[:n][empty[:n]].float()
    if args.cv_count:  # the count's ridge strength, and its edges, by 5-fold cross-validation over contiguous positions
        # (games). Stage 15i-15l: read back off the per-line steps' r alone (2 numbers) was never chosen, and did worse
        fits = {f"ridge {lam:g}": (lambda A, y, lam=lam: ridge([(A, y[:, None])], lam=lam)[:, 0])
                for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)}
        fe = (torch.arange(n) * 5 // n)[:, None].expand(n, empty.size(1))[empty[:n]]
        lg = legal[:n][empty[:n]]
        oofs = {}
        for name, fit in fits.items():
            oof = torch.zeros(len(Xe))
            for f in range(5):
                tr, te = fe != f, fe == f
                oof[te] = (Xe[te].cuda().float() @ fit(Xe[tr], ce[tr])).cpu()
            oofs[name] = (auroc(oof[lg], ce[lg] > theta), oof)
        name = max(oofs, key=lambda k: oofs[k][0])
        print("the count's readout, out-of-fold auroc at the legal cells: " + ", ".join(
            f"{k} {v[0]:.4f}" for k, v in oofs.items()) + f" -> {name}", flush=True)
        w_g, g_fit = fits[name](Xe, ce), oofs[name][1].cuda()  # the edges from the out-of-fold values
        count_info = {"readout": name, "auroc_oof": {k: v[0] for k, v in oofs.items()}}
        del oofs
    else:
        w_g = ridge([(Xe, ce[:, None])])[:, 0]
        g_fit, count_info = Xe.cuda().float() @ w_g, None
    del Xe, ce
    Rf = R[:n][:, POS].float()
    u = (Rf[legal[:n]].mean(0) - Rf[empty[:n] & ~legal[:n]].mean(0)).cuda()
    del Rf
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
    cs, c_auto = None, args.c <= 0
    if c_auto and not G.groups:  # the smallest c within 0.01 of the best mass on the rule's squares, on the fitted positions
        data = rule_set(G, tok, items[:n], args.rule)
        cs = {}
        for c in (1, 1.5, 2, 3, 4, 6, 8):
            put(args.block, 0, gate, up, (-c * u)[:, None].expand(-1, 2))
            cs[c] = mass(build(), data)
        best = max(m for m, _ in cs.values())
        args.c = min(c for c, (m, _) in cs.items() if m >= best - 0.01)
        print("c: the mass on the rule's squares / greedy, on the fitted positions: " + ", ".join(
            f"{c:g}: {m:.3f} / {g:.3f}" for c, (m, g) in cs.items()) + f" -> c {args.c:g}", flush=True)
    if not (c_auto and G.groups):  # with a row level, c is scanned with c_g below
        put(args.block, 0, gate, up, (-args.c * u)[:, None].expand(-1, 2))

    cg_scan, c_g, row_info = None, 0.0, None
    if G.groups:  # stage 15b: the row level, in the same block
        w_eg, NXg = fit_e(model, args.block, X, pos=is_grp, weight=w_gw)
        Xg = X[:, P_g]
        # the readout's ridge strength by 5-fold cross-validation over the positions, and the step at the threshold
        # that separates its out-of-fold values best (balanced accuracy), +- 0.1
        fold = torch.arange(n) * 5 // n  # contiguous: a game's positions, nearly alike, stay in one fold
        best_lam, best_auc, oof_best = None, -1.0, None
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            oof = torch.zeros(n, len(P_g))
            for f in range(5):
                tr, te = fold != f, fold == f
                w = ridge([(Xg[:n][tr].reshape(-1, Xg.size(-1)), y_g[:n][tr].reshape(-1, 1).float())], lam=lam)[:, 0]
                oof[te] = (Xg[:n][te].cuda().float() @ w).cpu()
            a = auroc(oof.flatten(), y_g[:n].flatten())
            if a > best_auc:
                best_lam, best_auc, oof_best = lam, a, oof
        ts = torch.linspace(0.05, 0.95, 91)
        yo, lab = oof_best.flatten(), y_g[:n].flatten()
        bal = torch.stack([((yo >= t) & lab).float().sum() / lab.sum() + ((yo < t) & ~lab).float().sum() / (~lab).sum()
                           for t in ts])
        t_g = ts[bal.argmax()].item()
        lo_g, hi_g = t_g - 0.1, t_g + 0.1
        row_info = {"lam": best_lam, "auroc_oof": best_auc, "step_at": t_g}
        print(f"the row readout: ridge {best_lam:g} (out-of-fold auroc {best_auc:.4f}), step at {t_g:.2f}", flush=True)
        w_y = ridge([(Xg[:n].reshape(-1, Xg.size(-1)), y_g[:n].reshape(-1, 1).float())], lam=best_lam)[:, 0]
        Rg = R[:n][:, P_g].float()
        u_g = (Rg[has_g[:n]].mean(0) - Rg[~has_g[:n]].mean(0)).cuda()
        del Rg
        Xgv = Xg[n:].cuda().float()
        eg, yg = Xgv @ w_eg, Xgv @ w_y
        sg = ramp(eg, yg, lo_g, hi_g, args.k)
        yv = y_g[n:].cuda()
        print(f"the row level ({len(P_g)} tokens a position, weighing {w_gw:.1f} in e_g's fit): e_g there {eg.mean():.3f}; "
              f"the readout 'a member allowed and favoured' auroc {auroc(yg.flatten().cpu(), yv.flatten().cpu()):.4f}; "
              f"the veto {sg[~yv].mean():.3f} where none, {sg[yv].mean():.3f} where one", flush=True)
        for k, v in NXg.items():
            ek = v @ w_eg
            print(f"  e_g on {k}: mean |e| {ek.abs().mean():.4f}, max {ek.abs().max():.3f}, share above 0.2 "
                  f"{(ek.abs() > 0.2).float().mean():.4f}", flush=True)
        w_mg = read_back(s_g, F0g) if args.sharpen >= 0 else None
        for k, v in NXg.items():
            ek = v @ w_eg
            lk = ramp(ek, v @ w_y, lo_g, hi_g, args.k) * (ek if w_mg is None else v @ w_mg)
            print(f"  the row write on {k}: mean |.| {lk.abs().mean():.4f}, share above 0.1 "
                  f"{(lk.abs() > 0.1).float().mean():.5f}", flush=True)
        gate_g, up_g = neurons(w_eg, w_y, lo_g, hi_g, args.k, 1, w_mg)
        data = rule_set(G, tok, items[:n], args.rule)
        # c and c_g together (stage 15l): c scanned alone, with no row veto, came out too high (6 where 3 is best)
        cg_scan = {}
        for c in (2, 3, 4, 6) if c_auto else (args.c,):
            put(args.block, 0, gate, up, (-c * u)[:, None].expand(-1, 2))
            for cg in (0, 2, 3, 4, 6, 8):
                put(args.block, 2, gate_g, up_g, (-cg * u_g)[:, None].expand(-1, 2))
                cg_scan[(c, cg)] = mass(build(), data)
        best = max(m for m, _ in cg_scan.values())
        args.c, c_g = min(k for k, (m, _) in cg_scan.items() if m >= best - 0.01)
        print("c / c_g: the mass on the rule's cells / greedy, on the fitted positions: " + ", ".join(
            f"{c:g}/{cg:g}: {m:.3f} / {g:.3f}" for (c, cg), (m, g) in cg_scan.items())
            + f" -> c {args.c:g}, c_g {c_g:g}", flush=True)
        put(args.block, 0, gate, up, (-args.c * u)[:, None].expand(-1, 2))
        put(args.block, 2, gate_g, up_g, (-c_g * u_g)[:, None].expand(-1, 2))
    ck["model"], ck["model_config"] = sd, mcfg
    ck["compiled"] = {"game": args.game, "rule": args.rule, "block": args.block, "c": args.c, "k": args.k, "base": args.ckpt,
                      "negatives": args.negatives, "plus": args.plus, "calibrate": args.calibrate, "edges": args.edges, "cell_weight": args.cell_weight, "mine": args.mine, "mine_at": args.mine_at, "two_layer": args.two_layer, "insert": args.insert,
                      "sharpen": args.sharpen, "fit_games": args.fit_games, "add_items": args.add_items, "sharpen_edges": list(args.sharpen_edges), "sharpen_k": args.sharpen_k,
                      "lo": lo, "hi": hi, "auto": args.auto, "cell_share": args.cell_share, "where": where,
                      "c_scan": cs and {str(c): v for c, v in cs.items()}, "c_g": c_g, "row": row_info, "count": count_info, "cv_lines": args.cv_lines,
                      "sharpen_used": edges_used if args.sharpen >= 0 else None,
                      "balance": neg_w,
                      "c_g_scan": cg_scan and {f"{c:g}/{cg:g}": v for (c, cg), v in cg_scan.items()}}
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
