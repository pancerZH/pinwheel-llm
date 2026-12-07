"""Stage 14l: count_plant.py's cell-local rule (--local) written into the weights. On a prefix-LM base (11d) every
line's legality is computed on the empty cell's own token, so the new rule is a function of that token's residual
alone. Two SwiGLU neurons are added to block B's MLP (d_ff + 2: every existing weight is kept, and the other blocks get
two zero neurons, which add nothing):

  e(x)   a linear readout of "this token is an empty board cell" (1, else 0), fitted on every prompt token
  g(x)   a linear readout of how many of the rule's lines the cell is legal through, fitted on the empty cells
  step   (silu(k ((theta + 1/2) e - g)) - silu(k ((theta - 1/2) e - g))) / k: about 1 where g <= theta - 1/2, about
         0 where g >= theta + 1/2 (k, the steepness)
  write  - c step e u into the residual: u is the mean residual leaving block B at a legal empty cell minus that at an
         illegal one

The neurons are silu(gate) * up with gate = k ((theta +- 1/2) e - g), up = +-e / k, and both write - c u. The
projections have no bias, so the readouts are fitted without an intercept; at an empty cell e stands in for the
constant. x is the MLP's input (after mlp_norm). Everything is fitted on ordinary positions under the normal rule: no
position of the new rule, no answer. The model's own heads carry the write to the answer. The checkpoint loads and
scores like any other (hrule_edit.py --no_edit).

    uv run python scripts/compile_plant.py ckpt/11d-quint-bidir-canon-120k.pt --rule two --out ckpt/14l-compiled-two.pt
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from pinwheel.interp.common import auroc, load_ckpt, prompts
from pinwheel.interp.hooks import capture
from pinwheel.interp.othello import boards

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, POS, THETA, line_count, probe_items, token_types  # noqa: E402

K = 2  # neurons added


@torch.no_grad()
def collect(model, x, block, batch_size=250):
    """Block `block`'s MLP input at every prompt token (N, T, D) and the residual leaving it at the board tokens
    (N, 64, D), float16 on the CPU."""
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
        ro.append(rs[block + 1][0][:, POS].half().cpu())
    return torch.cat(mi), torch.cat(ro)


def ridge(X, y, lam=1e-4, chunk=50_000):
    """w minimizing |X w - y|^2 + lam tr(X'X)/D |w|^2, no intercept (float64 on the GPU)."""
    D = X.size(1)
    A = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    b = torch.zeros(D, dtype=torch.float64, device="cuda")
    for i in range(0, len(X), chunk):
        Xc = X[i : i + chunk].cuda().double()
        A += Xc.T @ Xc
        b += Xc.T @ y[i : i + chunk].cuda().double()
    A += lam * A.diagonal().mean() * torch.eye(D, dtype=torch.float64, device="cuda")
    return torch.linalg.solve(A, b).float()


def step(e, g, theta, k):
    return (F.silu(k * ((theta + 0.5) * e - g)) - F.silu(k * ((theta - 0.5) * e - g))) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--rule", choices=sorted(THETA), default="two")
    ap.add_argument("--block", type=int, default=3, help="the MLP the neurons join (3: they write into layer 4)")
    ap.add_argument("--c", type=float, default=3.0)
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--n_probe", type=int, default=6000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    model, _mcfg, tok = load_ckpt(args.ckpt, "cuda")
    theta, lines = THETA[args.rule], LINES[args.rule]

    items = probe_items(args.n_probe)
    bb = boards(items)
    xp = prompts(tok, items)
    X, R = collect(model, xp, args.block)
    N, T, D = X.shape
    n = N - args.n_val
    empty = torch.stack([token_types(me, opp)[:, 0] for me, opp in bb])  # (N, 64)
    count = torch.stack([line_count(me, opp, lines) for me, opp in bb])
    legal = torch.stack([line_count(me, opp, LINES["normal"]) for me, opp in bb]) > 0
    is_cell = torch.zeros(N, T, dtype=torch.bool)
    is_cell[:, POS] = empty

    w_e = ridge(X[:n].reshape(-1, D), is_cell[:n].reshape(-1).float())
    Xc = X[:, POS]  # (N, 64, D)
    w_g = ridge(Xc[:n][empty[:n]], count[:n][empty[:n]])
    Rf = R[:n].float()
    u = (Rf[legal[:n]].mean(0) - Rf[empty[:n] & ~legal[:n]].mean(0)).cuda()
    del Rf

    # held out: the readouts and the compiled function
    Xv = X[n:].cuda().float()
    e = Xv @ w_e  # (n_val, T)
    g = Xv[:, POS] @ w_g  # (n_val, 64)
    s = step(e[:, POS], g, theta, args.k)
    cv, ev, lv, other = count[n:].cuda(), empty[n:].cuda(), legal[n:].cuda(), ~is_cell[n:].cuda()
    leak = (step(e, Xv @ w_g, theta, args.k) * e)[other]  # the write's size elsewhere, in units of c |u|
    ec = e[:, POS][ev]
    print(f"e at empty cells {ec.mean():.3f} (min {ec.min():.3f}, 1% {ec.quantile(0.01):.3f}, below 0.8 "
          f"{(ec < 0.8).float().mean():.4f}); elsewhere mean |e| {e[other].abs().mean():.4f}, max {e[other].abs().max():.3f}")
    print(f"g by true count at the empty cells: " + ", ".join(
        f"{int(c)}: {g[ev & (cv == c)].mean():.2f}" for c in cv[ev].unique().tolist()))
    pos = cv[lv] > theta
    print(f"g at the legal cells: auroc {auroc(g[lv].cpu(), pos.cpu()):.4f}, "
          f"acc {((g[lv] > theta) == pos).float().mean():.4f}")
    print(f"step by true count at the legal cells: " + ", ".join(
        f"{int(c)}: {s[lv & (cv == c)].mean():.3f}" for c in cv[lv].unique().tolist()))
    print(f"write elsewhere (step e, x c |u| = {args.c * u.norm():.1f}): mean |.| {leak.abs().mean():.4f}, "
          f"share above 0.1 {(leak.abs() > 0.1).float().mean():.5f}")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = ck["model"]
    for i in range(ck["model_config"]["n_layer"]):
        for name in ("w_gate", "w_up"):
            W = sd[f"blocks.{i}.mlp.{name}.weight"]
            sd[f"blocks.{i}.mlp.{name}.weight"] = torch.cat([W, W.new_zeros(K, W.size(1))])
        W = sd[f"blocks.{i}.mlp.w_down.weight"]
        sd[f"blocks.{i}.mlp.w_down.weight"] = torch.cat([W, W.new_zeros(W.size(0), K)], 1)
    p = f"blocks.{args.block}.mlp."
    dt = sd[p + "w_gate.weight"].dtype
    we, wg, k = w_e.cpu(), w_g.cpu(), args.k
    sd[p + "w_gate.weight"][-K:] = torch.stack([k * ((theta + 0.5) * we - wg), k * ((theta - 0.5) * we - wg)]).to(dt)
    sd[p + "w_up.weight"][-K:] = torch.stack([we / k, -we / k]).to(dt)
    sd[p + "w_down.weight"][:, -K:] = (-args.c * u.cpu())[:, None].expand(-1, K).to(dt)
    ck["model_config"]["d_ff"] += K
    ck["compiled"] = {"rule": args.rule, "block": args.block, "c": args.c, "k": args.k, "base": args.ckpt}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out)

    # the saved model against the function above, on the held-out prompts
    compiled, _, _ = load_ckpt(args.out, "cuda")
    with torch.no_grad():
        _, R2 = collect(compiled, xp[n:], args.block)
    want = -args.c * (s * e[:, POS])[..., None] * u
    got = R2.cuda().float() - R[n:].cuda().float()
    print(f"saved {args.out}: change leaving block {args.block} at the board tokens, against the function: "
          f"relative error {(got - want).norm() / want.norm():.4f}")


if __name__ == "__main__":
    main()
