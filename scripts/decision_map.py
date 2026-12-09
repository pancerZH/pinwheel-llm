"""Stage 16c, mechanism one: where a veto written into the old skill's decision bus reaches the answer.

On ordinary positions of the old rule (no new rule anywhere), write -eps * u_L at the token of the cell the base
model would play, at the input of block L, and measure the change of the log-odds of that cell's first answer token
(t1) and of its second (t2, given t1); log-odds, not log P, since the base is all but sure of its own move and log P
hardly moves there (its slope in the logit is 1 - P). u_L is the bus the growth scripts write along: the mean residual at block L over
the cells the decision favours (base-legal) minus the other candidates. The write reaches the answer only through
attention reading that token, so its effect splits over the layers that read it:

  e[L][M]     the effect with only layer M's attention seeing the write (the others see the clean value there)
  R(M)        = e[M][M]: how much a write just before layer M gets read there
  S(L -> M)   = e[L][M] / e[M][M]: how much of a write at block L is still there to be read at layer M
  F(L)        the effect with every layer open, ~ sum over M of e[L][M]

Effects are per unit eps (eps small: the linear regime, checked by doubling it), averaged over positions, and
signed so that a veto that works is positive. With every layer blocked the effect is 0 (a check).

    uv run python scripts/decision_map.py ckpt/11d-quint-bidir-canon-120k.pt --game mines --out runs/mech1/mines.json
"""

import argparse
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt, prompts
from pinwheel.interp.hooks import capture, hook

sys.path.insert(0, str(Path(__file__).parent))
from grow_16c import greedy_move
from grow_plant import game_slice
from plant_games import GAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--n", type=int, default=300, help="ordinary held-out positions")
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)

    model, _, tok = load_ckpt(args.ckpt, "cuda")
    model.eval()
    G = GAMES[args.game]
    n_layer = len(model.blocks)
    _, items = game_slice(G, 0, 0, args.n)
    x = prompts(tok, items)
    sts = [G.state(it) for it in items]
    first, second, cell_of = G.answer(tok)

    # the cell the base plays, kept where it is one the decision favours
    mv = greedy_move(model, x, first, second, cell_of)
    fav = torch.stack([G.favoured(st) for st in sts])
    cells = torch.stack([G.cells(st) for st in sts])
    keep = (mv >= 0) & fav[torch.arange(len(mv)), mv.clamp(min=0)]
    x, mv = x[keep].cuda(), mv[keep]
    fav, cells = fav[keep], cells[keep]
    N = len(mv)
    a_of = torch.empty(cell_of.numel(), dtype=torch.long)
    b_of = torch.empty(cell_of.numel(), dtype=torch.long)
    for a in range(cell_of.size(0)):
        for b in range(cell_of.size(1)):
            a_of[cell_of[a, b]], b_of[cell_of[a, b]] = a, b
    t1 = torch.as_tensor(first)[a_of[mv]].cuda()
    t2 = torch.as_tensor(second)[b_of[mv]].cuda()
    ar = torch.arange(N, device="cuda")
    tokpos = torch.as_tensor(G.pos)[mv].cuda()
    x2 = torch.cat([x, t1[:, None]], 1)
    print(f"[map] {args.game}: {N} of {len(keep)} positions (base plays a favoured cell), {n_layer} blocks", flush=True)

    # u_L at every block's input, and the clean attention input at the written token, per layer and pass
    Ls = list(range(1, n_layer))
    with capture(model, "resid", Ls) as rs:
        model(x, last=True)
    us = {}
    for L in Ls:
        h = rs[L][0][:, G.pos].float()
        us[L] = h[fav.cuda()].mean(0) - h[(cells & ~fav).cuda()].mean(0)
    del rs
    clean = {}
    with ExitStack() as st:
        for m in range(n_layer):
            def grab(mod, a, m=m):
                clean[m, a[0].size(1)] = a[0][ar, tokpos].clone()
            st.enter_context(_pre_hook(model.blocks[m].attn, grab))
        model(x, last=True)
        model(x2, last=True)

    def logps(L, eps, blocked):
        """The log-odds of t1 and of t2 (given t1) per position, with -eps * u_L written at block L and reads blocked."""
        with ExitStack() as st:
            if eps:
                def write(h):
                    h = h.clone()
                    h[ar, tokpos] -= (eps * us[L]).to(h.dtype)
                    return h
                st.enter_context(hook(model, "resid", L, write))
            for m in blocked:
                def restore(mod, a, m=m):
                    z = a[0].clone()
                    z[ar, tokpos] = clean[m, z.size(1)].to(z.dtype)
                    return (z, *a[1:])
                st.enter_context(_pre_hook(model.blocks[m].attn, restore))
            l1 = log_odds(model(x, last=True)[:, -1].float(), t1)
            l2 = log_odds(model(x2, last=True)[:, -1].float(), t2)
        return l1, l2

    base1, base2 = logps(1, 0.0, [])

    def effect(L, eps, blocked):
        l1, l2 = logps(L, eps, blocked)
        return [(-(l1 - base1) / eps).mean().item(), (-(l2 - base2) / eps).mean().item()]

    res = {"ckpt": args.ckpt, "game": args.game, "n": N, "eps": args.eps, "blocks": Ls,
           "F": {}, "F_2eps": {}, "all_blocked": {}, "e": {}}
    for L in Ls:
        later = list(range(L, n_layer))
        res["F"][L] = effect(L, args.eps, [])
        res["F_2eps"][L] = effect(L, 2 * args.eps, [])
        res["all_blocked"][L] = effect(L, args.eps, later)
        res["e"][L] = {M: effect(L, args.eps, [m for m in later if m != M]) for M in later}
        print(f"  block {L}: F t1 {res['F'][L][0]:.3f} t2 {res['F'][L][1]:.3f} | linear "
              f"{res['F_2eps'][L][0] / max(res['F'][L][0], 1e-9):.2f} | all blocked "
              f"{res['all_blocked'][L][0]:.4f} | sum_M e t1 {sum(v[0] for v in res['e'][L].values()):.3f}", flush=True)

    for k, name in ((0, "t1"), (1, "t2")):
        print(f"\n[{name}] R(M) = e[M][M]: " + "  ".join(f"{M}:{res['e'][M][M][k]:.3f}" for M in Ls))
        rmax = max(abs(res['e'][M][M][k]) for M in Ls)
        print(f"[{name}] S(L->M) = e[L][M] / e[M][M]  (rows L, columns M)")
        print("      " + "".join(f"{M:>7}" for M in Ls))
        for L in Ls:
            row = "".join(f"{res['e'][L][M][k] / res['e'][M][M][k]:7.2f}" if M >= L and abs(res['e'][M][M][k]) > 0.05 * rmax
                          else "      ." for M in Ls)  # . where layer M reads (next to) nothing
            print(f"  L={L} {row}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


def log_odds(logits, t):
    """log P(t) / (1 - P(t)) per row: linear in t's logit even where P(t) is near 1 (log P is flat there)."""
    rest = logits.clone()
    rest[torch.arange(len(t)), t] = float("-inf")
    return logits[torch.arange(len(t)), t] - rest.logsumexp(-1)


@contextmanager
def _pre_hook(module, fn):
    handle = module.register_forward_pre_hook(fn)
    try:
        yield
    finally:
        handle.remove()


if __name__ == "__main__":
    main()
