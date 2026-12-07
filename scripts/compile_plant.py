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
  --two_layer B1  each line first gets its own step, in block B1's MLP: two neurons per line, on a linear readout of
                  "legal through d" (edges 1/4, 3/4), writing alpha r, r the direction of least variance of the
                  residual leaving block B1; then g is fitted on the model with those neurons, where the count is a sum
                  of clean steps

Stage 14o: a switch, so the base's own Othello is left as it was. With --cue Q the rule applies only to prompts whose
question is Q (the question follows the board, so the cells keep their positions); the plain prompts ("Move?") become
negatives like the other tasks. A linear readout cannot tell a cued prompt's empty cell from everything else (that is
an AND), so the switch is built in two earlier blocks, with the residual's near-constant direction b (a readout
fitted to 1 on every token of every task) for the constant:

  --switch_at (0: the cue reaches the cells most clearly right after the first attention)
              R(e) q: R a sharp rising ramp of "an empty cell" (edges 0.4 b, 0.6 b), q a readout fitted among the empty
              cells to 1 (cued) and 0 (plain), and to 0 on every other set; written along r1
  the next    the switch: a sharp rising ramp (edges 0.3 b, 0.7 b) of what is on r1 (read directly, scaled to a
              median of 1 at the cued cells), times this block's own "an empty cell"; written along r2
  block       the rule's two neurons, with e what is on r2 (read the same way), the write times this block's own
              "an empty cell" (at e = 0 the two gates are equal and the write is exactly 0); and a dead zone: g is
              read as g + d (b - e) against edges moved up by d, the same at e = 1, but at a small e both gates are
              far below 0, so the noise on r2 at a plain cell writes nothing (--deadzone d)

Each stage is an AND with its block's own reading of "an empty cell", so a token elsewhere has to fool all three.
With --plus, text windows around "+" (the empty cell's token, rare in text) are negatives too: without them the "+"
of "C++" or "n+1" opened the switch.

r1 and r2 are the directions of least variance of the residual over every token of every set and every layer from
the write to the read (the later blocks write along a direction that is quiet where it was chosen).

Reading r1 and r2 directly, not through a fitted readout, keeps everything else out: x r / rms(x) is the MLP input
(x / rms(x) times the norm's gain) times r / gain.

    uv run python scripts/compile_plant.py ckpt/11d-quint-bidir-canon-120k.pt --rule two --out ckpt/14l-compiled-two.pt
    uv run python scripts/compile_plant.py ckpt/11d-quint-bidir-canon-120k.pt --rule h --negatives 300 \
        --cue "Move? Row rule." --out ckpt/14o-h.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.data import TokenData
from pinwheel.interp.common import auroc, prompts
from pinwheel.interp.hooks import capture
from pinwheel.interp.othello import NAMES, boards
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import load_set
from pinwheel.sft import encode
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, POS, THETA, line_count, part_labels, probe_items, token_types  # noqa: E402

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
    "+" token (the board's empty cell, about one text token in 14,000) at a random place."""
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
    """About clip((z - lo c) / (hi - lo), 0, 1) for c near 1: the rising ramp."""
    return (F.silu(k * (z - lo * c)) - F.silu(k * (z - hi * c))) / (k * (hi - lo))


def neurons(w_e, w_z, lo, hi, k, w_m=None):
    """Gate and up rows of the two neurons whose sum is m ramp(e, z, lo, hi, k), m = e by default. At e = 0 the two
    gates are equal, so the sum is 0 whatever m and z."""
    up = (w_e if w_m is None else w_m) / (k * (hi - lo))
    return torch.stack([k * (hi * w_e - w_z), k * (lo * w_e - w_z)]), torch.stack([up, -up])


def rise_neurons(w_c, w_z, lo, hi, k, w_m):
    """Gate and up rows of the two neurons whose sum is m rise(c, z, lo, hi, k)."""
    up = w_m / (k * (hi - lo))
    return torch.stack([k * (w_z - lo * w_c), k * (w_z - hi * w_c)]), torch.stack([up, -up])


@torch.no_grad()
def residuals(model, x, layers, batch_size=250):
    """The residual entering each of layers, at every token: a list of (N, T, D), float16 CPU."""
    out = {L: [] for L in layers}
    for i in range(0, len(x), batch_size):
        with capture(model, "resid", layers) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
            model(x[i : i + batch_size].cuda(), last=True)
        for L in layers:
            out[L].append(rs[L][0].half().cpu())
    return [torch.cat(v) for v in out.values()]


def quiet_direction(Rs):
    """The direction of least variance of the residual over every token of Rs (a list of (..., D)), and its std."""
    D = Rs[0].size(-1)
    flat = [R.reshape(-1, D) for R in Rs]
    n = sum(len(R) for R in flat)
    mu = sum(R[i : i + 100_000].cuda().double().sum(0) for R in flat for i in range(0, len(R), 100_000)) / n
    C = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    for R in flat:
        for i in range(0, len(R), 100_000):
            Rc = R[i : i + 100_000].cuda().double() - mu
            C += Rc.T @ Rc
    lam, vec = torch.linalg.eigh(C / n)
    return vec[:, 0].float(), lam[0].clamp(min=0).sqrt().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--rule", choices=sorted(THETA), default="two")
    ap.add_argument("--block", type=int, default=3, help="the MLP of the rule's neurons (3: they write into layer 4)")
    ap.add_argument("--c", type=float, default=3.0)
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--n_probe", type=int, default=6000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--negatives", type=int, default=0, help="items (and text windows) per other task")
    ap.add_argument("--plus", type=int, default=0, help="text windows with a + token, as negatives")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--two_layer", type=int, default=-1, help="the block of the per-line steps (< --block)")
    ap.add_argument("--alpha", type=float, default=20.0, help="the per-line steps' write, in std of the residual on r")
    ap.add_argument("--cue", default="", help="the rule applies only to prompts with this question")
    ap.add_argument("--switch_k", type=float, default=50.0, help="the switch's steepness")
    ap.add_argument("--switch_at", type=int, default=0, help="the block of the switch's first stage (< block - 1)")
    ap.add_argument("--n_quiet", type=int, default=1500, help="prompts per set to find r1 and r2 on")
    ap.add_argument("--deadzone", type=float, default=0.5, help="with --cue, in lines")
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert args.two_layer < args.block
    assert not (args.cue and args.two_layer >= 0), "one or the other"
    assert not args.cue or args.switch_at < args.block - 1
    torch.set_float32_matmul_precision("high")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    sd, d_ff = ck["model"], ck["model_config"]["d_ff"]
    theta, lines = THETA[args.rule], LINES[args.rule]
    two = args.two_layer >= 0
    extra = 2 * len(lines) if two else 2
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

    items = probe_items(args.n_probe)
    bb = boards(items)
    xp = prompts(tok, [{**it, "question": args.cue} for it in items] if args.cue else items)
    N, T = xp.shape
    n = N - args.n_val
    empty = torch.stack([token_types(me, opp)[:, 0] for me, opp in bb])  # (N, 64)
    count = torch.stack([line_count(me, opp, lines) for me, opp in bb])
    legal = torch.stack([line_count(me, opp, LINES["normal"]) for me, opp in bb]) > 0
    is_cell = torch.zeros(N, T, dtype=torch.bool)
    is_cell[:, POS] = empty
    negs = negative_prompts(tok, args.negatives, args.data_dir, args.plus) if args.negatives else {}
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    if args.cue:  # the same boards, plainly asked: what the switch must leave alone
        negs["othello-plain"] = prompts(tok, items)
        nfit["othello-plain"] = n
        plain_cell = torch.zeros(negs["othello-plain"].shape, dtype=torch.bool)
        plain_cell[:, POS] = empty

    def fit_e(model, block, X, NX=None, y_neg=None):
        """e at block's MLP input, with the other tasks' tokens as negatives; and those tokens' inputs, held out.
        y_neg(k): the target on set k's tokens instead of 0, (N_k, T_k)."""
        NX = NX if NX is not None else {k: collect(model, v, block)[0] for k, v in negs.items()}
        y = (lambda k, v: y_neg(k).float()) if y_neg else (lambda k, v: torch.zeros(v.shape[:2]))
        pairs = [(X[:n].reshape(-1, X.size(-1)), is_cell[:n].reshape(-1, 1).float())]
        pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)), y(k, v)[: nfit[k]].reshape(-1, 1)) for k, v in NX.items()]
        return ridge(pairs)[:, 0], {k: v[nfit[k] :].reshape(-1, v.size(-1)).cuda().float() for k, v in NX.items()}

    def fit_one(X, NX):
        """b, a readout of 1 at every token of every set: the constant."""
        pairs = [(X[:n].reshape(-1, X.size(-1)), torch.ones(n * X.size(1), 1))]
        pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)), torch.ones(nfit[k] * v.size(1), 1)) for k, v in NX.items()]
        return ridge(pairs)[:, 0]

    def quiet(model, layers):
        """r: the least-variance direction over the layers' residuals, on n_quiet prompts of the rule and of each set."""
        sets = [xp[: args.n_quiet]] + [v[: min(nfit[k], args.n_quiet)] for k, v in negs.items()]
        return quiet_direction([R for x in sets for R in residuals(model, x, list(layers))])

    def direct(r, block, X):
        """A readout of what is on r in the residual entering block's MLP, scaled to a median of 1 at the cued cells."""
        w = r.cpu() / sd[f"blocks.{block}.mlp_norm.weight"].float()
        return w / (X[:n][:, POS][empty[:n]].float() @ w).median()

    def show(name, vals):
        """vals: {set: values}; the switch's value on each."""
        print(f"  {name}: " + "; ".join(f"{k} mean {v.mean():.3f} [1% {v.quantile(0.01):.3f}, 99.9% "
                                        f"{v.quantile(0.999):.3f}, max {v.max():.3f}]" for k, v in vals.items()),
              flush=True)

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
        C = torch.zeros(R1.size(-1), R1.size(-1), dtype=torch.float64, device="cuda")
        mu = sum(R1[i : i + 250].cuda().double().sum((0, 1)) for i in range(0, n, 250)) / (n * T)
        for i in range(0, n, 250):
            Rc = R1[i : min(i + 250, n)].reshape(-1, R1.size(-1)).cuda().double() - mu
            C += Rc.T @ Rc
        C /= n * T
        lam, vec = torch.linalg.eigh(C)
        r, sd_r = vec[:, 0].float(), lam[0].clamp(min=0).sqrt().item()
        alpha = args.alpha * max(sd_r, 1e-3)
        print(f"r: residual std {sd_r:.4f} along it (largest {lam[-1].sqrt():.1f}); the steps write alpha = {alpha:.3f} "
              f"per line", flush=True)
        Xv1 = Xc1[n:].cuda().float()
        e1 = Xv1 @ w_e1
        ev = empty[n:].cuda()
        for j, d in enumerate(NAMES):
            if d not in lines:
                continue
            s = rise(e1, Xv1 @ W_l[:, j], 0.25, 0.75, args.k)
            y = Y8[n:, :, j].cuda().bool()
            print(f"  step {d:10s} at the empty cells: {s[ev & y].mean():.3f} where legal, {s[ev & ~y].mean():.3f} "
                  f"where not; acc {((s > 0.5) == y)[ev].float().mean():.4f}", flush=True)
        for i, d in enumerate(lines):
            gate, up = rise_neurons(w_e1, W_l[:, NAMES.index(d)], 0.25, 0.75, args.k, w_e1)
            put(b1, 2 * i, gate, up, (alpha * r)[:, None].expand(-1, 2))
        del X1, R1, Xc1, Xv1
        model = build()

    if args.cue:  # the switch, in the two blocks before the rule's
        b1, K = args.switch_at, args.switch_k
        X1, R1 = collect(model, xp, b1)
        NX1 = {k: collect(model, v, b1)[0] for k, v in negs.items()}
        w_b = fit_one(X1, NX1)
        cells_too = lambda k: plain_cell if k == "othello-plain" else torch.zeros(negs[k].shape)  # noqa: E731
        w_e1, NX1v = fit_e(model, b1, X1, NX1, cells_too)
        print(f"block {b1}: e counts the plain prompts' empty cells too", flush=True)
        report_e(w_e1, X1, NX1v)
        Pl = NX1["othello-plain"][:, POS]
        # q matters only where R(e) is not 0: the cells, and the other sets' tokens that look like one (mostly the
        # "+" of text), at 0 and weighted up to a quarter of the cued cells
        hard = torch.cat([v[: nfit[k]].reshape(-1, v.size(-1))[(v[: nfit[k]].reshape(-1, v.size(-1)).float() @
                                                                  w_e1.cpu() > 0.3)]
                          for k, v in NX1.items() if k != "othello-plain"])
        n_cued = int(empty[:n].sum())
        wt = max(1.0, 0.25 * n_cued / max(len(hard), 1)) ** 0.5
        print(f"  q: {n_cued} cued and as many plain cells, {len(hard)} look-alikes elsewhere (weight {wt**2:.0f})")
        w_q = ridge([(X1[:n][:, POS][empty[:n]], torch.ones(n_cued, 1)), (Pl[:n][empty[:n]], torch.zeros(n_cued, 1)),
                     (hard.float() * wt, torch.zeros(len(hard), 1))])[:, 0]
        b2 = b1 + 1
        r1, sd1 = quiet(model, range(b1 + 1, b2 + 2))
        a1 = args.alpha * max(sd1, 1e-3)
        f = lambda Xs: rise(Xs @ w_b, Xs @ w_e1, 0.4, 0.6, K) * (Xs @ w_q)  # noqa: E731
        ev = empty[n:].cuda()
        show(f"R(e) q at block {b1} (written x {a1:.2f} along r1, residual std {sd1:.3f} there)",
             {"cued cells": f(X1[n:][:, POS].cuda().float())[ev], "plain cells": f(Pl[n:].cuda().float())[ev],
              "cued other tokens": f(X1[n:].cuda().float())[~is_cell[n:].cuda()],
              **{k: f(v) for k, v in NX1v.items() if k != "othello-plain"}})
        gate, up = rise_neurons(w_b, w_e1, 0.4, 0.6, K, w_q)
        put(b1, 0, gate, up, (a1 * r1)[:, None].expand(-1, 2))
        del X1, R1, NX1, NX1v, Pl
        model = build()

        X2, R2 = collect(model, xp, b2)
        NX2 = {k: collect(model, v, b2)[0] for k, v in negs.items()}
        w_b2 = fit_one(X2, NX2)
        w_z = direct(r1, b2, X2).cuda()
        w_c2, NX2v = fit_e(model, b2, X2, NX2, cells_too)
        r2, sd2 = quiet(model, range(b2 + 1, args.block + 2))
        a2 = args.alpha * max(sd2, 1e-3)
        f = lambda Xs: rise(Xs @ w_b2, Xs @ w_z, 0.3, 0.7, K) * (Xs @ w_c2)  # noqa: E731
        show(f"the switch at block {b2} (written x {a2:.2f} along r2, residual std {sd2:.3f} there)",
             {"cued cells": f(X2[n:][:, POS].cuda().float())[ev],
              "cued other tokens": f(X2[n:].cuda().float())[~is_cell[n:].cuda()],
              **{k: f(v) for k, v in NX2v.items()}})
        gate, up = rise_neurons(w_b2, w_z, 0.3, 0.7, K, w_c2)
        put(b2, 0, gate, up, (a2 * r2)[:, None].expand(-1, 2))
        del X2, R2, NX2, NX2v
        model = build()

    X, R = collect(model, xp, args.block)
    NX = {k: collect(model, v, args.block)[0] for k, v in negs.items()}
    w_e, NXv = fit_e(model, args.block, X, NX, cells_too if args.cue else None)
    w_m = w_e  # what the write is multiplied by
    if args.cue:  # e the switch, and the write also times "an empty cell"
        w_e = direct(r2, args.block, X).cuda()
        print("block 3: e is the switch read from r2; m, the cell readout above, counts the plain prompts' cells too")
    e = report_e(w_e, X, NXv)
    Xc = X[:, POS]
    w_g = ridge([(Xc[:n][empty[:n]], count[:n][empty[:n]][:, None])])[:, 0]
    Rf = R[:n][:, POS].float()
    u = (Rf[legal[:n]].mean(0) - Rf[empty[:n] & ~legal[:n]].mean(0)).cuda()
    del Rf
    g_fit = Xc[:n][empty[:n]].cuda().float() @ w_g
    if args.calibrate:
        c_fit = count[:n][empty[:n]].cuda()
        lo, hi = (g_fit[c_fit == c].mean().item() for c in (theta - 0.5, theta + 0.5))
    else:
        lo, hi = theta - 0.5, theta + 0.5
    print(f"step edges lo {lo:.3f}, hi {hi:.3f}", flush=True)
    dz = args.deadzone if args.cue else 0.0
    w_z = w_g + dz * fit_one(X, NX).cuda() if dz else w_g  # what the ramp reads, against lo + dz, hi + dz
    del NX

    Xv = X[n:].cuda().float()
    g = Xv[:, POS] @ w_g
    s = ramp(e[:, POS], Xv[:, POS] @ w_z, lo + dz, hi + dz, args.k)
    m = Xv @ w_m
    cv, ev, lv = count[n:].cuda(), empty[n:].cuda(), legal[n:].cuda()
    print("g by true count at the empty cells: " + ", ".join(
        f"{int(c)}: {g[ev & (cv == c)].mean():.2f}" for c in cv[ev].unique().tolist()))
    pos = cv[lv] > theta
    print(f"g at the legal cells: auroc {auroc(g[lv].cpu(), pos.cpu()):.4f}, "
          f"acc {((g[lv] > (lo + hi) / 2) == pos).float().mean():.4f}")
    print("step by true count at the legal cells: " + ", ".join(
        f"{int(c)}: {s[lv & (cv == c)].mean():.3f}" for c in cv[lv].unique().tolist()))
    other = ~is_cell[n:].cuda()
    leak = (ramp(e, Xv @ w_z, lo + dz, hi + dz, args.k) * m)[other]
    print(f"write elsewhere on Othello (step e, x c |u| = {args.c * u.norm():.1f}): mean |.| {leak.abs().mean():.4f}, "
          f"share above 0.1 {(leak.abs() > 0.1).float().mean():.5f}")
    for k, v in NXv.items():
        lk = ramp(v @ w_e, v @ w_z, lo + dz, hi + dz, args.k) * (v @ w_m)
        print(f"  write on {k}: mean |.| {lk.abs().mean():.4f}, share above 0.1 {(lk.abs() > 0.1).float().mean():.5f}")

    gate, up = neurons(w_e, w_z, lo + dz, hi + dz, args.k, w_m)
    put(args.block, 0, gate, up, (-args.c * u)[:, None].expand(-1, 2))
    ck["model"], ck["model_config"] = sd, mcfg
    ck["compiled"] = {"rule": args.rule, "block": args.block, "c": args.c, "k": args.k, "base": args.ckpt,
                      "negatives": args.negatives, "calibrate": args.calibrate, "two_layer": args.two_layer,
                      "cue": args.cue, "plus": args.plus, "deadzone": dz, "lo": lo, "hi": hi}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out)

    # the saved model against the function above, on the held-out prompts
    compiled = build()
    _, R2 = collect(compiled, xp[n:], args.block)
    want = -args.c * (s * m[:, POS])[..., None] * u
    got = R2[:, POS].cuda().float() - R[n:][:, POS].cuda().float()
    print(f"saved {args.out}: change leaving block {args.block} at the board tokens, against the function: "
          f"relative error {(got - want).norm() / want.norm():.4f}")


if __name__ == "__main__":
    main()
