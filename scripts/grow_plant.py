"""Stage 16a: lightweight adaptive neuron growth and incremental continuation (--resume).

Instead of fixing upfront whether to add per-direction steps (2 * |lines| neurons) or a group-level veto (4 neurons),
every game and rule starts from the minimal 4-neuron cell module (2 sharpen in block B-1 + 2 cell veto in inserted
block B) and grows extra units only when data-driven criteria show a clear gain:

  1. cell   (always, 4 neurons): sharpen e in B-1 + cell veto in inserted block B; count fitted by 5-fold CV over games.
  2. lines  (optional, 2 * |lines| neurons in B-1): tried only if single-layer count OOF is below (0.995 auroc, 0.98 acc);
            kept only if OOF auroc rises >= 0.003 or OOF acc rises >= 0.01.
  3. group  (optional, 4 neurons: 2 sharpen in B-1 + 2 group veto in B): evaluated identically for any game with
            candidate groups (including Othello's row labels as a negative control); kept only if joint (c, c_g) scan
            raises rule-set mass by >= 0.02 over cell-only.

Incremental continuation (--resume STATE --game_range START END):
  Never reloads earlier games. Accumulates 640x640 sufficient statistics (X'X, X'Y) per CV fold and bus mean stats
  (sum_pos, n_pos, sum_neg, n_neg) into the saved state to refresh existing neurons in-place, and re-checks any
  ungrown optional unit on the new games.
"""

import argparse
import copy
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import auroc, prompts
from pinwheel.interp.othello import NAMES
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import load_set
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import (  # noqa: E402
    collect,
    locate,
    mass,
    mean_res,
    negative_prompts,
    neurons,
    quiet,
    ramp,
    ridge,
    rise,
    rise_neurons,
    rule_set,
)
from count_plant import game_items, probe_items  # noqa: E402
from plant_games import GAMES, Mines, allowed  # noqa: E402
from plant_games import count as count_of  # noqa: E402

# Candidate grouping tokens per game (Othello row labels 1..8 act as a negative control for auto-growth).
CANDIDATE_GROUPS = {
    "mines": (Mines.groups, Mines.members),
    "othello": ([13 + 11 * r for r in range(8)], [list(range(8 * r, 8 * r + 8)) for r in range(8)]),
}
LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def game_slice(G, start, end, n_val):
    """Fit items from whole games [start, end) and held-out val items from disjoint games."""
    if G.name == "mines":
        dev = load_set(Mines.DEV)
        fit = [it for it in dev if 10_000_000 + start <= int(it["id"][1:].split("-")[0]) < 10_000_000 + end]
        val = [it for it in dev if int(it["id"][1:].split("-")[0]) >= 10_000_200][:n_val]
        return fit, val
    games = game_items(end)
    fit = [it for g in games[start:end] for it in g]
    seen = {it["id"].rsplit("-", 1)[0] for g in games for it in g}
    val = [it for it in probe_items(2 * n_val) if it["id"].rsplit("-", 1)[0] not in seen][:n_val]
    return fit, val


def solve_ab(A, B, lam):
    """Solve (A + lam * mean(diag(A)) * I) W = B on GPU float64."""
    A_d = A.cuda().double()
    B_d = B.cuda().double()
    A_d = A_d + lam * A_d.diagonal().mean() * torch.eye(len(A_d), dtype=torch.float64, device="cuda")
    return torch.linalg.solve(A_d, B_d).float()


def fold_ab(X, Y, folds, n_folds=5, chunk=50_000):
    """Compute per-fold (A_f, B_f) = (X'X, X'Y) in float64 CPU for exact incremental ridge CV."""
    D, K = X.size(-1), Y.size(-1)
    As = torch.zeros(n_folds, D, D, dtype=torch.float64)
    Bs = torch.zeros(n_folds, D, K, dtype=torch.float64)
    for f in range(n_folds):
        idx = (folds == f).nonzero()[:, 0]
        if len(idx) == 0:
            continue
        A = torch.zeros(D, D, dtype=torch.float64, device="cuda")
        B = torch.zeros(D, K, dtype=torch.float64, device="cuda")
        for i in range(0, len(idx), chunk):
            ii = idx[i : i + chunk]
            Xc = X[ii].cuda().double()
            Yc = Y[ii].cuda().double()
            A += Xc.T @ Xc
            B += Xc.T @ Yc
        As[f], Bs[f] = A.cpu(), B.cpu()
    return As, Bs


def insert_empty_block(sd, cfg, block):
    """Return a copy of (sd, cfg) with an all-zero attention/MLP block inserted at `block`."""
    sd2 = {k: v.clone() for k, v in sd.items()}
    cfg2 = copy.deepcopy(cfg)
    L = cfg2["n_layer"]
    for i in reversed(range(block, L)):
        for k in [k for k in sd2 if k.startswith(f"blocks.{i}.")]:
            sd2[k.replace(f"blocks.{i}.", f"blocks.{i + 1}.", 1)] = sd2.pop(k)
    for k in [k for k in sd2 if k.startswith(f"blocks.{block + 1}.")]:
        v = sd2[k]
        sd2[k.replace(f"blocks.{block + 1}.", f"blocks.{block}.", 1)] = (
            torch.ones_like(v) if k.endswith("norm.weight") else torch.zeros_like(v)
        )
    cfg2["n_layer"] = L + 1
    return sd2, cfg2


def assemble(base_sd, base_cfg, block, prev_units, cur_units):
    """Build (model, sd, cfg) dynamically allocating only the exact number of grown neurons."""
    n_prev = sum(len(g) for g, _, _ in prev_units)
    n_cur = sum(len(g) for g, _, _ in cur_units)
    extra = max(n_prev, n_cur)
    d_ff = base_cfg["d_ff"]
    dt = base_sd["blocks.0.mlp.w_gate.weight"].dtype
    sd = {}
    for k, v in base_sd.items():
        if extra and k.endswith(("mlp.w_gate.weight", "mlp.w_up.weight")):
            sd[k] = torch.cat([v, v.new_zeros(extra, v.size(1))])
        elif extra and k.endswith("mlp.w_down.weight"):
            sd[k] = torch.cat([v, v.new_zeros(v.size(0), extra)], 1)
        else:
            sd[k] = v.clone()

    def write_all(b, units):
        slot = 0
        p = f"blocks.{b}.mlp."
        for gate, up, down in units:
            m = len(gate)
            sd[p + "w_gate.weight"][d_ff + slot : d_ff + slot + m] = gate.cpu().to(dt)
            sd[p + "w_up.weight"][d_ff + slot : d_ff + slot + m] = up.cpu().to(dt)
            sd[p + "w_down.weight"][:, d_ff + slot : d_ff + slot + m] = down.cpu().to(dt)
            slot += m

    if prev_units:
        write_all(block - 1, prev_units)
    if cur_units:
        write_all(block, cur_units)
    cfg = {**base_cfg, "d_ff": d_ff + extra}
    model = GPT(GPTConfig(**cfg)).cuda()
    model.load_state_dict(sd)
    return model.eval(), sd, cfg


def fit_e_with_stats(X, pos, NX, negs, nfit, neg_w, tok, cell_share, mine, mine_at, prev_pos_ab=None, prev_neg_ab=None):
    """Fit readout e using (optionally accumulated) sufficient stats, plus hard-negative mining on NX."""
    D = X.size(-1)
    # Accumulate positive/negative tokens of the target game in float64
    X_flat = X.reshape(-1, D)
    p_flat = pos.reshape(-1)
    n_pos_cur = int(p_flat.sum())
    n_oth_cur = len(p_flat) - n_pos_cur

    def ab_chunk(Xm, ym=None):
        A = torch.zeros(D, D, dtype=torch.float64, device="cuda")
        B = torch.zeros(D, 1, dtype=torch.float64, device="cuda")
        for i in range(0, len(Xm), 50_000):
            Xc = Xm[i : i + 50_000].cuda().double()
            A += Xc.T @ Xc
            if ym is not None:
                B += Xc.T @ ym[i : i + 50_000].cuda().double()
        return A.cpu(), B.cpu()

    Ap_cur, Bp_cur = ab_chunk(X_flat[p_flat], torch.ones(n_pos_cur, 1))
    Ao_cur, _ = ab_chunk(X_flat[~p_flat])
    if prev_pos_ab is not None:
        Ap = prev_pos_ab[0] + Ap_cur
        Bp = prev_pos_ab[1] + Bp_cur
        n_pos = prev_pos_ab[2] + n_pos_cur
        Ao = prev_neg_ab[0] + Ao_cur
        n_oth = prev_neg_ab[1] + n_oth_cur
    else:
        Ap, Bp, n_pos = Ap_cur, Bp_cur, n_pos_cur
        Ao, n_oth = Ao_cur, n_oth_cur

    neg_tok = sum(nfit[k] * v.size(1) for k, v in negs.items())
    neg_w_eff = max(1.0, n_oth / max(neg_tok, 1)) if neg_w else 1.0
    rest = n_oth + neg_w_eff * neg_tok
    weight = max(1.0, cell_share / (1 - cell_share) * rest / max(1, n_pos))

    A_ext = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    for k, v in NX.items():
        vf = v[: nfit[k]].reshape(-1, D)
        for i in range(0, len(vf), 50_000):
            Xc = vf[i : i + 50_000].cuda().double()
            A_ext += neg_w_eff * (Xc.T @ Xc)
    A_base = (weight * Ap + Ao).cuda() + A_ext
    B_base = (weight * Bp).cuda()
    w = solve_ab(A_base, B_base, 1e-4)[:, 0]

    if mine > 1:
        hard = {k: torch.zeros(nfit[k] * v.size(1), dtype=torch.bool) for k, v in NX.items()}
        for _ in range(2):
            A_h = torch.zeros(D, D, dtype=torch.float64, device="cuda")
            for k, v in NX.items():
                vf = v[: nfit[k]].reshape(-1, D)
                hard[k] |= ((vf.cuda().float() @ w).abs() > mine_at).cpu()
                Xh = vf[hard[k]]
                for i in range(0, len(Xh), 50_000):
                    Xc = Xh[i : i + 50_000].cuda().double()
                    A_h += (mine - 1) * neg_w_eff * (Xc.T @ Xc)
            w = solve_ab(A_base + A_h, B_base, 1e-4)[:, 0]

    held_nx = {k: v[nfit[k] :].reshape(-1, D).cuda().float() for k, v in NX.items()}
    return w, held_nx, (Ap, Bp, n_pos), (Ao, n_oth), weight, neg_w_eff


def cv_count_fit(Xe, ce, lg, e_vals, fe, theta, edges_q, prev_ab=None):
    """5-fold CV over games for 640-d count readout using exact fold sufficient stats; returns w_g, lo, hi, auroc, acc."""
    As_cur, Bs_cur = fold_ab(Xe, ce[:, None], fe)
    if prev_ab is not None:
        As = prev_ab[0] + As_cur
        Bs = prev_ab[1] + Bs_cur
    else:
        As, Bs = As_cur, Bs_cur
    A_tot, B_tot = As.sum(0), Bs.sum(0)

    best = None
    for lam in LAMS:
        oof = torch.zeros(len(Xe))
        for f in range(5):
            te = fe == f
            if not te.any():
                continue
            w = solve_ab(A_tot - As[f], B_tot - Bs[f], lam)[:, 0]
            oof[te] = (Xe[te].cuda().float() @ w).cpu()
        auc = auroc(oof[lg], ce[lg] > theta)
        q = (oof / e_vals.clamp(min=0.3))[lg]
        cq = ce[lg]
        if (cq == theta - 0.5).any() and (cq == theta + 0.5).any():
            lo = q[cq == theta - 0.5].quantile(1 - edges_q).item()
            hi = q[cq == theta + 0.5].quantile(edges_q).item()
            if hi - lo < 0.2:
                lo, hi = (lo + hi) / 2 - 0.1, (lo + hi) / 2 + 0.1
        else:
            lo, hi = theta - 0.5, theta + 0.5
        acc = ((q > (lo + hi) / 2) == (cq > theta)).float().mean().item()
        if best is None or auc > best[0]:
            best = (auc, acc, lam, lo, hi, oof)

    auc, acc, lam, lo, hi, _ = best
    w_g = solve_ab(A_tot, B_tot, lam)[:, 0]
    return w_g, lo, hi, auc, acc, lam, (As, Bs)


def cv_lines_fit(Xe1, Ye1, fe, w_e1, k_steep, prev_ab=None):
    """Per-direction 5-fold CV ridge strength using exact fold sufficient stats."""
    As_cur, Bs_cur = fold_ab(Xe1, Ye1, fe)
    if prev_ab is not None:
        As = prev_ab[0] + As_cur
        Bs = prev_ab[1] + Bs_cur
    else:
        As, Bs = As_cur, Bs_cur
    A_tot, B_tot = As.sum(0), Bs.sum(0)
    ee = (Xe1.cuda().float() @ w_e1)[:, None]
    acc = torch.zeros(len(LAMS), Ye1.size(1))
    for a, lam in enumerate(LAMS):
        oof = torch.zeros(Ye1.shape, device="cuda")
        for f in range(5):
            te = fe == f
            if not te.any():
                continue
            W = solve_ab(A_tot - As[f], B_tot - Bs[f], lam)
            oof[te.cuda()] = Xe1[te].cuda().float() @ W
        acc[a] = (((1 - ramp(ee, oof, 0.25, 0.75, k_steep)) > 0.5) == Ye1.cuda().bool()).float().mean(0).cpu()
    best = acc.argmax(0).tolist()
    W_l = torch.stack([solve_ab(A_tot, B_tot[:, j : j + 1], LAMS[b])[:, 0] for j, b in enumerate(best)], 1)
    return W_l, [LAMS[b] for b in best], acc.max(0).values.tolist(), (As, Bs)


def cv_group_fit(Xg, yg, fold, prev_ab=None):
    """5-fold CV for group-level readout using exact fold sufficient stats."""
    n, n_grp, D = Xg.shape
    fg = fold[:, None].expand(n, n_grp).reshape(-1)
    X_flat, y_flat = Xg.reshape(-1, D), yg.reshape(-1, 1).float()
    As_cur, Bs_cur = fold_ab(X_flat, y_flat, fg)
    if prev_ab is not None:
        As = prev_ab[0] + As_cur
        Bs = prev_ab[1] + Bs_cur
    else:
        As, Bs = As_cur, Bs_cur
    A_tot, B_tot = As.sum(0), Bs.sum(0)
    best = None
    for lam in LAMS:
        oof = torch.zeros(len(X_flat))
        for f in range(5):
            te = fg == f
            if not te.any():
                continue
            w = solve_ab(A_tot - As[f], B_tot - Bs[f], lam)[:, 0]
            oof[te] = (X_flat[te].cuda().float() @ w).cpu()
        a = auroc(oof, y_flat[:, 0])
        if best is None or a > best[0]:
            best = (a, lam, oof)
    auc, lam, oof = best
    ts = torch.linspace(0.05, 0.95, 91)
    lab = y_flat[:, 0].bool()
    bal = torch.stack([((oof >= t) & lab).float().sum() / lab.sum().clamp(min=1)
                       + ((oof < t) & ~lab).float().sum() / (~lab).sum().clamp(min=1) for t in ts])
    t_g = ts[bal.argmax()].item()
    w_y = solve_ab(A_tot, B_tot, lam)[:, 0]
    return w_y, t_g - 0.1, t_g + 0.1, auc, lam, t_g, (As, Bs)


def update_bus(R_sub, mask_pos, mask_neg, prev=None):
    """Exact incremental mean-difference bus u = mean(pos) - mean(neg)."""
    sp = R_sub[mask_pos].double().sum(0)
    np_ = int(mask_pos.sum())
    sn = R_sub[mask_neg].double().sum(0)
    nn_ = int(mask_neg.sum())
    if prev is not None:
        sp, np_, sn, nn_ = sp + prev[0], np_ + prev[1], sn + prev[2], nn_ + prev[3]
    u = (sp / max(1, np_) - sn / max(1, nn_)).float().cuda()
    return u, (sp, np_, sn, nn_)


def fit_one_const(X, NX, nfit):
    pairs = [(X.reshape(-1, X.size(-1)), torch.ones(X.size(0) * X.size(1), 1))]
    pairs += [(v[: nfit[k]].reshape(-1, v.size(-1)), torch.ones(nfit[k] * v.size(1), 1)) for k, v in NX.items()]
    return ridge(pairs)[:, 0]


def make_sharpen_unit(X0, NX0v, w_b0, w_e0, at, d, sd_d, alpha_mult, sharpen_edges, sharpen_k):
    lo_s, hi_s = sharpen_edges
    q = max((v @ w_e0).quantile(0.999).item() for v in NX0v.values())
    lo_s = max(lo_s, q + 0.05)
    hi_s = lo_s + sharpen_edges[1] - sharpen_edges[0]
    a_d = alpha_mult * max(sd_d, 1e-3)
    step0 = lambda Xs: rise(Xs @ w_b0, Xs @ w_e0, lo_s, hi_s, sharpen_k) * (Xs @ w_b0)  # noqa: E731
    F0 = torch.cat([step0(X0[i : i + 250].cuda().float()) for i in range(0, len(X0), 250)])
    gate, up = rise_neurons(w_b0, w_e0, lo_s, hi_s, sharpen_k, w_b0)
    down = (a_d * d)[:, None].expand(-1, 2)
    return (gate, up, down), F0, [lo_s, hi_s]


def read_back(X, F, d, w_bb, mlp_norm_w):
    w_d = d.cuda() / mlp_norm_w.cuda().float()
    A = torch.stack([X.reshape(-1, X.size(-1)).cuda().float() @ w for w in (w_d, w_bb)], 1)
    coef = torch.linalg.lstsq(A.double(), F.reshape(-1, 1).double()).solution[:, 0].float()
    return coef[0] * w_d + coef[1] * w_bb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="base checkpoint (11d)")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="two")
    ap.add_argument("--game_range", type=int, nargs=2, default=[0, 10], metavar=("START", "END"))
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--resume", default=None, help="state .pt from an earlier batch for incremental continuation")
    ap.add_argument("--save_state", default=None, help="save sufficient stats & grown structure for later --resume")
    ap.add_argument("--no_group_cand", action="store_true", help="disable candidate group check")
    ap.add_argument("--lines_auroc_tol", type=float, default=0.003)
    ap.add_argument("--lines_acc_tol", type=float, default=0.01)
    ap.add_argument("--group_tol", type=float, default=0.02)
    ap.add_argument("--negatives", type=int, default=300)
    ap.add_argument("--plus", type=int, default=1000)
    ap.add_argument("--cell_share", type=float, default=0.65)
    ap.add_argument("--mine", type=float, default=10.0)
    ap.add_argument("--mine_at", type=float, default=0.35)
    ap.add_argument("--edges", type=float, default=0.05)
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--sharpen_k", type=float, default=30.0)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    G = GAMES[args.game]
    lines, theta = G.rules[args.rule]
    start_g, end_g = args.game_range
    fit, val = game_slice(G, start_g, end_g, args.n_val)
    print(f"[grow] game={args.game} rule={args.rule} games=[{start_g},{end_g}) ({len(fit)} positions)", flush=True)

    state = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if state is not None:
        assert state["game"] == args.game and state["rule"] == args.rule
        block = state["block"]
        print(f"[grow] resuming from {args.resume} (prior games={state['n_games']}, block={block}, "
              f"lines={state['use_lines']}, group={state['use_group']})", flush=True)
    else:
        base = GPT(GPTConfig(**ck["model_config"])).cuda()
        base.load_state_dict(ck["model"])
        block, _ = locate(G, base.eval(), tok, fit, args.rule)
        del base

    ins_sd, ins_cfg = insert_empty_block(ck["model"], ck["model_config"], block)
    b_prev = block - 1
    POS = G.pos
    sts_fit = [G.state(it) for it in fit]
    xp_fit = prompts(tok, fit)
    n, T = xp_fit.shape
    empty = torch.stack([G.cells(st) for st in sts_fit])
    count = torch.stack([count_of(G, st, args.rule) for st in sts_fit])
    legal = torch.stack([G.favoured(st) for st in sts_fit])
    is_cell = torch.zeros(n, T, dtype=torch.bool)
    is_cell[:, POS] = empty
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    data_rule = rule_set(G, tok, fit, args.rule)
    fold_pos = torch.arange(n) * 5 // n
    fe = fold_pos[:, None].expand(n, empty.size(1))[empty]
    lg = legal[empty]
    ce = count[empty].float()
    Y8 = torch.stack([G.parts(st).float() for st in sts_fit])
    Ye1 = Y8[empty]

    # Collect activations at B-1 (invariant to anything grown in B-1 or B!)
    m_empty, _, _ = assemble(ins_sd, ins_cfg, block, [], [])
    X0, R0 = collect(m_empty, xp_fit, b_prev)
    NX0 = {k: collect(m_empty, v, b_prev)[0] for k, v in negs.items()}
    w_b0 = fit_one_const(X0, NX0, nfit)
    w_e0, NX0v, st_e0p, st_e0n, _, _ = fit_e_with_stats(
        X0, is_cell, NX0, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at,
        state["e0_pos"] if state else None, state["e0_neg"] if state else None,
    )

    # ---- Decision 1: grow per-direction steps (`lines`)? ----
    if state is not None and state["use_lines"]:
        use_lines = True
        r_dir, sd_r = state["r_dir"].cuda(), state["sd_r"]
        Xe1 = X0[:, POS][empty]
        W_l, lams_l, accs_l, st_lines = cv_lines_fit(Xe1, Ye1, fe, w_e0, args.k, state["lines_ab"])
        alpha_r = args.alpha * max(sd_r, 1e-3)
        line_units = [
            (*neurons(w_e0, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1), (alpha_r * r_dir)[:, None].expand(-1, 2))
            for d in lines
        ]
        print(f"[grow] lines (resumed): kept {2 * len(lines)} neurons", flush=True)
    else:
        # First evaluate single-layer count (0 direction neurons)
        X_base, _ = collect(m_empty, xp_fit, block)
        NX_base = {k: collect(m_empty, v, block)[0] for k, v in negs.items()}
        w_e_tmp, _, _, _, _, _ = fit_e_with_stats(
            X_base, is_cell, NX_base, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at,
            state["eb_pos"] if (state and not state["use_lines"]) else None,
            state["eb_neg"] if (state and not state["use_lines"]) else None,
        )
        e_tmp = (X_base[:, POS][empty].cuda().float() @ w_e_tmp).cpu()
        _, _, _, auc0, acc0, lam0, _ = cv_count_fit(
            X_base[:, POS][empty], ce, lg, e_tmp, fe, theta, args.edges,
            state["count_ab"] if (state and not state["use_lines"]) else None,
        )
        del X_base, NX_base
        print(f"[grow] lines check: 0-line single-layer OOF auroc={auc0:.4f}, acc={acc0:.4f} (lam={lam0:g})", flush=True)
        use_lines, line_units, r_dir, sd_r, st_lines = False, [], None, None, None
        if auc0 < 0.995 or acc0 < 0.98:
            Xe1 = X0[:, POS][empty]
            W_l, lams_l, accs_l, st_lines_try = cv_lines_fit(Xe1, Ye1, fe, w_e0, args.k)
            r_try, sd_r_try, _ = quiet([(R0, None)])
            alpha_r = args.alpha * max(sd_r_try, 1e-3)
            try_units = [
                (*neurons(w_e0, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1), (alpha_r * r_try)[:, None].expand(-1, 2))
                for d in lines
            ]
            m_try, _, _ = assemble(ins_sd, ins_cfg, block, try_units, [])
            X_try, _ = collect(m_try, xp_fit, block)
            NX_try = {k: collect(m_try, v, block)[0] for k, v in negs.items()}
            w_e_try, _, _, _, _, _ = fit_e_with_stats(
                X_try, is_cell, NX_try, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
            )
            e_try = (X_try[:, POS][empty].cuda().float() @ w_e_try).cpu()
            _, _, _, auc1, acc1, lam1, _ = cv_count_fit(X_try[:, POS][empty], ce, lg, e_try, fe, theta, args.edges)
            del m_try, X_try, NX_try
            gain_auc, gain_acc = auc1 - auc0, acc1 - acc0
            print(f"[grow] lines trial (+{2 * len(lines)} neurons): OOF auroc={auc1:.4f} ({gain_auc:+.4f}), "
                  f"acc={acc1:.4f} ({gain_acc:+.4f}, lam={lam1:g})", flush=True)
            if gain_auc >= args.lines_auroc_tol or gain_acc >= args.lines_acc_tol:
                use_lines, line_units, r_dir, sd_r, st_lines = True, try_units, r_try, sd_r_try, st_lines_try
                # If we just grew lines on a resumed batch, block B's input distribution changed -> reset block-B stats
                if state is not None:
                    state = None
                print(f"[grow] -> KEEP lines (+{2 * len(lines)} neurons)", flush=True)
            else:
                print("[grow] -> REJECT lines (0 neurons)", flush=True)
        else:
            print("[grow] -> SKIP lines (single-layer already near-perfect, 0 neurons)", flush=True)

    # ---- Unit 1: Cell sharpen (+ resumed group sharpen if already grown) in B-1 ----
    m_pre, _, _ = assemble(ins_sd, ins_cfg, block, line_units, [])
    _, Rb = collect(m_pre, xp_fit, block)
    mub = mean_res(Rb)
    sets = [(R0, None), (Rb, mub)] + [(collect(m_pre, v[: nfit[k]], block)[1], mub) for k, v in negs.items()]
    del m_pre, Rb

    avoid = [r_dir] if use_lines else []
    if state is not None:
        s_dir, sd_s = state["s_dir"].cuda(), state["sd_s"]
    else:
        s_dir, sd_s, _ = quiet(sets, avoid)
    cell_sharp_unit, F0, edges_cell_s = make_sharpen_unit(
        X0, NX0v, w_b0, w_e0, is_cell, s_dir, sd_s, args.alpha, (0.5, 0.7), args.sharpen_k
    )
    prev_units = line_units + [cell_sharp_unit]

    resumed_group = (state is not None and state["use_group"] and not args.no_group_cand and args.game in CANDIDATE_GROUPS)
    s_g, sd_sg, st_eg0p, st_eg0n, st_egp, st_egn, st_grp, st_ug = (None,) * 8
    F0g = None
    if resumed_group:
        P_g, members = CANDIDATE_GROUPS[args.game]
        mem = torch.tensor(members)
        is_grp = torch.zeros(n, T, dtype=torch.bool)
        is_grp[:, P_g] = True
        s_g, sd_sg = state["s_g"].cuda(), state["sd_sg"]
        w_eg0, NXg0v, st_eg0p, st_eg0n, _, _ = fit_e_with_stats(
            X0, is_grp, NX0, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at,
            state["eg0_pos"], state["eg0_neg"],
        )
        grp_sharp_unit, F0g, _ = make_sharpen_unit(
            X0, NXg0v, w_b0, w_eg0, is_grp, s_g, sd_sg, args.alpha, (0.5, 0.7), args.sharpen_k
        )
        prev_units = prev_units + [grp_sharp_unit]

    m_cell_pre, _, _ = assemble(ins_sd, ins_cfg, block, prev_units, [])
    X, R = collect(m_cell_pre, xp_fit, block)
    NX = {k: collect(m_cell_pre, v, block)[0] for k, v in negs.items()}
    del m_cell_pre
    w_e, NXv, st_ep, st_en, _, _ = fit_e_with_stats(
        X, is_cell, NX, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at,
        state["eb_pos"] if state else None, state["eb_neg"] if state else None,
    )
    w_bb = fit_one_const(X, NX, nfit)
    w_m = read_back(X, F0, s_dir, w_bb, ins_sd[f"blocks.{block}.mlp_norm.weight"])
    Xe = X[:, POS][empty]
    e_vals = (Xe.cuda().float() @ w_e).cpu()
    w_g, lo, hi, auc_c, acc_c, lam_c, st_count = cv_count_fit(
        Xe, ce, lg, e_vals, fe, theta, args.edges, state["count_ab"] if state else None
    )
    u, st_u = update_bus(R[:, POS].float(), legal, empty & ~legal, state["u_stats"] if state else None)
    gate_c, up_c = neurons(w_e, w_g, lo, hi, args.k, 1, w_m)
    print(f"[grow] cell unit: OOF auroc={auc_c:.4f}, acc={acc_c:.4f} (lam={lam_c:g}), edges=[{lo:.2f},{hi:.2f}]", flush=True)

    use_group, c_final, c_g = False, 3.0, 0.0
    cur_units = []
    group_info = None

    if resumed_group:
        use_group = True
        ok = torch.stack([allowed(G, st, args.rule) for st in sts_fit])
        y_g = (ok & legal)[:, mem].any(-1)
        has_g = legal[:, mem].any(-1)
        w_mg = read_back(X, F0g, s_g, w_bb, ins_sd[f"blocks.{block}.mlp_norm.weight"])
        w_eg, _, st_egp, st_egn, _, _ = fit_e_with_stats(
            X, is_grp, NX, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at,
            state["eg_pos"], state["eg_neg"],
        )
        w_y, lo_g, hi_g, auc_g, lam_g, t_g, st_grp = cv_group_fit(X[:, P_g], y_g, fold_pos, state["grp_ab"])
        u_g, st_ug = update_bus(R[:, P_g].float(), has_g, ~has_g, state["ug_stats"])
        gate_g, up_g = neurons(w_eg, w_y, lo_g, hi_g, args.k, 1, w_mg)
        cg_scan = {}
        for c in (2, 3, 4, 6):
            for cg in (0, 2, 3, 4, 6, 8):
                cu = [(gate_c, up_c, (-c * u)[:, None].expand(-1, 2)),
                      (gate_g, up_g, (-cg * u_g)[:, None].expand(-1, 2))]
                m_cg, _, _ = assemble(ins_sd, ins_cfg, block, prev_units, cu)
                cg_scan[(c, cg)] = mass(m_cg, data_rule)
                del m_cg
        best_g = max(m for m, _ in cg_scan.values())
        c_final, c_g = min(k for k, (m, _) in cg_scan.items() if m >= best_g - 0.01)
        cur_units = [(gate_c, up_c, (-c_final * u)[:, None].expand(-1, 2)),
                     (gate_g, up_g, (-c_g * u_g)[:, None].expand(-1, 2))]
        group_info = {"auroc_oof": auc_g, "lam": lam_g, "step_at": t_g, "best_mass": best_g}
        print(f"[grow] group (resumed): OOF auroc={auc_g:.4f} (lam={lam_g:g}), c={c_final:g}, c_g={c_g:g}, "
              f"mass={cg_scan[(c_final, c_g)][0]:.3f}", flush=True)
    else:
        # Scan cell-only c
        cs = {}
        for c in (1, 1.5, 2, 3, 4, 6, 8):
            cu = [(gate_c, up_c, (-c * u)[:, None].expand(-1, 2))]
            m_c, _, _ = assemble(ins_sd, ins_cfg, block, prev_units, cu)
            cs[c] = mass(m_c, data_rule)
            del m_c
        best_cell_mass = max(m for m, _ in cs.values())
        c_final = min(c for c, (m, _) in cs.items() if m >= best_cell_mass - 0.01)
        cur_units = [(gate_c, up_c, (-c_final * u)[:, None].expand(-1, 2))]
        print(f"[grow] cell-only scan: best mass={best_cell_mass:.3f} (c={c_final:g}, greedy={cs[c_final][1]:.3f})", flush=True)

        # ---- Decision 2: grow group-level veto (+4 neurons)? ----
        if not args.no_group_cand and args.game in CANDIDATE_GROUPS:
            P_g, members = CANDIDATE_GROUPS[args.game]
            mem = torch.tensor(members)
            is_grp = torch.zeros(n, T, dtype=torch.bool)
            is_grp[:, P_g] = True
            ok = torch.stack([allowed(G, st, args.rule) for st in sts_fit])
            y_g = (ok & legal)[:, mem].any(-1)
            has_g = legal[:, mem].any(-1)
            w_eg_try, _, _, _, _, _ = fit_e_with_stats(
                X, is_grp, NX, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
            )
            w_y_try, lo_g, hi_g, auc_g, lam_g, t_g, _ = cv_group_fit(X[:, P_g], y_g, fold_pos)
            u_g_try, _ = update_bus(R[:, P_g].float(), has_g, ~has_g)
            gate_g_try, up_g_try = neurons(w_eg_try, w_y_try, lo_g, hi_g, args.k, 1)
            cg_try = {}
            for c in (2, 3, 4, 6):
                for cg in (0, 2, 3, 4, 6, 8):
                    cu = [(gate_c, up_c, (-c * u)[:, None].expand(-1, 2)),
                          (gate_g_try, up_g_try, (-cg * u_g_try)[:, None].expand(-1, 2))]
                    m_cg, _, _ = assemble(ins_sd, ins_cfg, block, prev_units, cu)
                    cg_try[(c, cg)] = mass(m_cg, data_rule)
                    del m_cg
            best_no_g = max(m for (c, cg), (m, _) in cg_try.items() if cg == 0)
            best_with_g = max(m for m, _ in cg_try.values())
            gain_g = best_with_g - best_no_g
            c_pick, cg_pick = min(k for k, (m, _) in cg_try.items() if m >= best_with_g - 0.01)
            print(f"[grow] group trial (+4 neurons): OOF auroc={auc_g:.4f} (lam={lam_g:g}), "
                  f"mass {best_no_g:.3f} -> {best_with_g:.3f} ({gain_g:+.3f}, pick c={c_pick:g}/c_g={cg_pick:g})", flush=True)
            if gain_g >= args.group_tol and cg_pick > 0:
                use_group = True
                print("[grow] -> KEEP group (+4 neurons, fitting sharpened s_g)", flush=True)
                s_g, sd_sg, _ = quiet(sets, avoid + [s_dir])
                w_eg0, NXg0v, st_eg0p, st_eg0n, _, _ = fit_e_with_stats(
                    X0, is_grp, NX0, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
                )
                grp_sharp_unit, F0g, _ = make_sharpen_unit(
                    X0, NXg0v, w_b0, w_eg0, is_grp, s_g, sd_sg, args.alpha, (0.5, 0.7), args.sharpen_k
                )
                prev_units = line_units + [cell_sharp_unit, grp_sharp_unit]
                m_both_pre, _, _ = assemble(ins_sd, ins_cfg, block, prev_units, [])
                X, R = collect(m_both_pre, xp_fit, block)
                NX = {k: collect(m_both_pre, v, block)[0] for k, v in negs.items()}
                del m_both_pre
                w_e, NXv, st_ep, st_en, _, _ = fit_e_with_stats(
                    X, is_cell, NX, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
                )
                w_bb = fit_one_const(X, NX, nfit)
                w_m = read_back(X, F0, s_dir, w_bb, ins_sd[f"blocks.{block}.mlp_norm.weight"])
                w_mg = read_back(X, F0g, s_g, w_bb, ins_sd[f"blocks.{block}.mlp_norm.weight"])
                Xe = X[:, POS][empty]
                e_vals = (Xe.cuda().float() @ w_e).cpu()
                w_g, lo, hi, auc_c, acc_c, lam_c, st_count = cv_count_fit(
                    Xe, ce, lg, e_vals, fe, theta, args.edges
                )
                u, st_u = update_bus(R[:, POS].float(), legal, empty & ~legal)
                gate_c, up_c = neurons(w_e, w_g, lo, hi, args.k, 1, w_m)
                w_eg, _, st_egp, st_egn, _, _ = fit_e_with_stats(
                    X, is_grp, NX, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
                )
                w_y, lo_g, hi_g, auc_g, lam_g, t_g, st_grp = cv_group_fit(X[:, P_g], y_g, fold_pos)
                u_g, st_ug = update_bus(R[:, P_g].float(), has_g, ~has_g)
                gate_g, up_g = neurons(w_eg, w_y, lo_g, hi_g, args.k, 1, w_mg)
                cg_scan = {}
                for c in (2, 3, 4, 6):
                    for cg in (0, 2, 3, 4, 6, 8):
                        cu = [(gate_c, up_c, (-c * u)[:, None].expand(-1, 2)),
                              (gate_g, up_g, (-cg * u_g)[:, None].expand(-1, 2))]
                        m_cg, _, _ = assemble(ins_sd, ins_cfg, block, prev_units, cu)
                        cg_scan[(c, cg)] = mass(m_cg, data_rule)
                        del m_cg
                best_g = max(m for m, _ in cg_scan.values())
                c_final, c_g = min(k for k, (m, _) in cg_scan.items() if m >= best_g - 0.01)
                cur_units = [(gate_c, up_c, (-c_final * u)[:, None].expand(-1, 2)),
                             (gate_g, up_g, (-c_g * u_g)[:, None].expand(-1, 2))]
                group_info = {"auroc_oof": auc_g, "lam": lam_g, "step_at": t_g, "gain": gain_g, "best_mass": best_g}
                print(f"[grow] group sharpened scan: c={c_final:g}, c_g={c_g:g}, mass={cg_scan[(c_final, c_g)][0]:.3f}", flush=True)
            else:
                print("[grow] -> REJECT group (0 neurons)", flush=True)

    # Assemble & save final minimal checkpoint
    _, final_sd, final_cfg = assemble(ins_sd, ins_cfg, block, prev_units, cur_units)
    n_prev = sum(len(g) for g, _, _ in prev_units)
    n_cur = sum(len(g) for g, _, _ in cur_units)
    total_neurons = n_prev + n_cur
    ck["model"], ck["model_config"] = final_sd, final_cfg
    ck["grown"] = {
        "game": args.game, "rule": args.rule, "block": block,
        "game_range": [start_g, end_g], "resumed": bool(args.resume),
        "use_lines": use_lines, "use_group": use_group,
        "neurons_prev": n_prev, "neurons_cur": n_cur, "total_neurons": total_neurons,
        "d_ff_extra": max(n_prev, n_cur),
        "c": c_final, "c_g": c_g, "count_auroc_oof": auc_c, "count_lam": lam_c,
        "group_info": group_info,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out)
    print(f"[grow] SAVED {args.out}: block={block}, lines={use_lines}, group={use_group}, "
          f"active_neurons={total_neurons} (B-1:{n_prev}, B:{n_cur}, d_ff+{max(n_prev, n_cur)}), "
          f"c={c_final:g}, c_g={c_g:g}", flush=True)

    if args.save_state:
        prev_games = state["n_games"] if state else 0
        st_out = {
            "game": args.game, "rule": args.rule, "block": block,
            "n_games": prev_games + (end_g - start_g),
            "use_lines": use_lines, "use_group": use_group,
            "r_dir": r_dir.cpu() if r_dir is not None else None, "sd_r": sd_r,
            "s_dir": s_dir.cpu(), "sd_s": sd_s,
            "s_g": s_g.cpu() if s_g is not None else None, "sd_sg": sd_sg,
            "e0_pos": st_e0p, "e0_neg": st_e0n,
            "eb_pos": st_ep, "eb_neg": st_en,
            "lines_ab": st_lines, "count_ab": st_count, "u_stats": st_u,
            "eg0_pos": st_eg0p, "eg0_neg": st_eg0n,
            "eg_pos": st_egp, "eg_neg": st_egn,
            "grp_ab": st_grp, "ug_stats": st_ug,
        }
        Path(args.save_state).parent.mkdir(parents=True, exist_ok=True)
        torch.save(st_out, args.save_state)
        print(f"[grow] SAVED state {args.save_state} (total games={st_out['n_games']})", flush=True)


if __name__ == "__main__":
    main()
