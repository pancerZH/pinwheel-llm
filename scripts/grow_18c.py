"""Stage 18c (v3): Unified bidirectional-surprise signed SwiGLU growth with curiosity probing.

Unifies subtraction (h, v, two, three), pure addition (adj), mixed subtract+add (two_adj, three_adj),
and full-swap (anti) rules under ONE interaction loop and ONE jointly trained signed SwiGLU unit
inside the fixed 10-layer model (n_layer unchanged), with:
  - ZERO peeking at old-rule legality (no G.favoured in labeling or loss; no --keep_normal)
  - ZERO hardcoded sign phases / ordering (no --signs enable_veto vs veto_enable)
  - ZERO post-hoc OOF stability hack (no --stable; pure 5-fold OOF referee pass rate selects block & (c_neg, c_pos))

Bidirectional Surprise + Minimal Intervention (v3):
  1. Negative Surprise (boards where base greedy move m_0 failed):
     Backtrack up to K tries until one move passes (0 retries on passing boards). Push accepted
     move(s) above rejected moves with `m_0` (the actual greedy failure) carrying 50% of the board's
     pair weight; dead-end boards keep ONLY actual greedy rejected moves with full unit margin 1.0.
  2. Positive Surprise / Curiosity Probing (--curiosity K_cur, default 4, on passing boards):
     Using ONLY the base model's own probabilities `p_base` (no old-rule oracle!), sample up to
     K_cur empty cells where `p_base(c) < 1e-3` (cells the base thinks are impossible) and ask the
     1-bit referee:
       - referee == 1 (Positive Surprise!): push `f(c) >= +1.0` so the model learns the rule itself
         on ordinary boards, not just a pass-board fallback!
       - referee == 0 (Confirmed Illegal): apply `ReLU(f(c))^2 + 0.1 * f(c)^2` (forbid lifting
         illegal cells without suppressing unprobed new-legal cells).
  3. Original-Move Preservation: pin accepted base move `m_0` on passing boards via `f(m_0)^2`
     (do not swap among original legal moves).
  4. Jointly trained `f(x) = f_+(x) - f_-(x)` (`f_+, f_- in [0, 1]`) with independent OOF-selected
     `(c_neg, c_pos)` and automatic zero-half pruning.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pinwheel.interp.common import prompts
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import negative_prompts  # noqa: E402
from grow_16c import greedy_move  # noqa: E402
from grow_16c2 import (  # noqa: E402
    assemble_direct,
    build_block_site_ctx,
    collect_layers,
    compile_nonlin_ramps,
    compute_base_buses,
    eval_referee_pass,
    game_id_of,
    load_or_build_base_neg_cache,
    measure_external_fire,
    parse_blocks,
    referee,
    retry_pool,
    unit_neurons,
)
from grow_plant import game_slice  # noqa: E402
from plant_games import GAMES, cell_scores  # noqa: E402

torch.set_num_threads(4)

C_NEG_GRID = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)
C_POS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
C_PAIR_COARSE = (
    (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (6.0, 0.0),
    (0.0, 0.5), (0.0, 1.0), (0.0, 1.5), (0.0, 2.0),
    (1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (4.0, 1.5), (6.0, 1.0),
)


def stratified_game_folds(G, items, n_folds=5):
    """Assign 100% of items to strict whole-game folds via round-robin gi % n_folds."""
    gids, seen = [], set()
    for it in items:
        gid = game_id_of(G, it)
        if gid not in seen:
            seen.add(gid)
            gids.append(gid)
    gid_to_f = {gid: gi % n_folds for gi, gid in enumerate(gids)}
    folds = torch.tensor([gid_to_f[game_id_of(G, it)] for it in items], dtype=torch.long)
    return folds, len(gids)


@torch.no_grad()
def bus_illegal(R_b, u_b, site_pos, empty_all, iters=50):
    """Empty cells the base itself reads as illegal: the bus reading r = resid . u / |u|^2 (leaving block b) below the
    split of a 1-D two-means over all empty cells. A reading of legality, not of preference: a legal cell the base
    would never play (an X square) reads legal here and is not probed."""
    u = u_b.float()
    r = (R_b[:, site_pos].float() @ u) / u.dot(u)
    v = r[empty_all]
    lo, hi = v.min(), v.max()
    thr = (lo + hi) / 2
    for _ in range(iters):
        a, b = v[v < thr], v[v >= thr]
        if len(a) == 0 or len(b) == 0:
            break
        new = (a.mean() + b.mean()) / 2
        if torch.isclose(new, thr):
            break
        thr = new
    return empty_all & (r < thr), float(thr), r


def curiosity_probe_pool(model, xp, sts, empty_all, base_ok0, ans, G, rule, K_cur=4, p_thresh=1e-3, seed=0,
                         cand_mask=None):
    """On passing boards (`base_ok0`), probe up to K_cur empty cells the base deems impossible: by default those of
    low probability (`p_base < p_thresh`), or `cand_mask` when given (--probe_by bus: those it reads as illegal).

    Uses ONLY the base model's own outputs or activations (zero old-rule peeking in the labels).
    Returns {(board_i, cell_c): accepted_bool}.
    """
    if K_cur <= 0:
        return {}
    if cand_mask is None:
        lp, _ = cell_scores(model, xp, *ans)
        cand_mask = empty_all & (lp.exp().cpu() < p_thresh)
    gen = torch.Generator().manual_seed(seed)
    probe_b, probe_c = [], []
    for i in range(len(xp)):
        if not bool(base_ok0[i]):
            continue
        cand = cand_mask[i].nonzero(as_tuple=False)[:, 0]
        if len(cand) == 0:
            continue
        if len(cand) > K_cur:
            perm = torch.randperm(len(cand), generator=gen)[:K_cur]
            cand = cand[perm]
        for c in cand.tolist():
            probe_b.append(i)
            probe_c.append(c)
    if not probe_b:
        return {}
    sts_p = [sts[i] for i in probe_b]
    mv_p = torch.tensor(probe_c, dtype=torch.long)
    ok_p = referee(G, sts_p, mv_p, rule)
    return {(b, c): bool(o) for b, c, o in zip(probe_b, probe_c, ok_p.tolist())}


def build_experience_tensors(
    n_all, n_cells, empty_all, base_mv0, base_ok0, pool, greedy_neg=None, curiosity_pool=None,
):
    """Organize pure 1-bit referee experience (negative surprise + positive curiosity surprise + anchors).

    Zero old-rule peeking:
      - `anc_pos/anc_mv`: base accepted moves m_0 (pin to 0 so original moves don't swap).
      - `pos_surp_b/c`: curiosity probes accepted on passing boards despite p_base < 1e-3 -> push f >= +1.
      - `ill_b/c`: curiosity probes rejected on passing boards -> forbid lifting (ReLU(f)^2 + 0.1*f^2).
      - `pair_b/p/n/w`: surprise contrastive pairs, with actual greedy failure `m_0` carrying 50% of
        each board's pair weight so deep retries cannot dilute hard on-policy negatives.
      - `negonly_b/n`: dead-end surprise boards keep ONLY actual greedy rejected moves.
    """
    anc_pos, anc_mv = [], []
    pos_surp_b, pos_surp_c = [], []
    ill_b, ill_c = [], []
    pair_b, pair_p, pair_n, pair_w = [], [], [], []
    negonly_b, negonly_n = [], []

    by_board_pos = [[] for _ in range(n_all)]
    by_board_neg = [[] for _ in range(n_all)]
    for (i, c), ok in pool.items():
        if ok:
            if 0 <= c < n_cells and bool(empty_all[i, c]):
                by_board_pos[i].append(c)
        else:
            c_eff = c if (0 <= c < n_cells and bool(empty_all[i, c])) else -1
            if c_eff not in by_board_neg[i]:
                by_board_neg[i].append(c_eff)

    gneg_by_b = [set() for _ in range(n_all)]
    if greedy_neg is not None:
        for (i, c) in greedy_neg:
            c_eff = c if (0 <= c < n_cells and bool(empty_all[i, c])) else -1
            gneg_by_b[i].add(c_eff)
    else:
        for i in range(n_all):
            m0 = int(base_mv0[i])
            if not bool(base_ok0[i]):
                c_eff = m0 if (0 <= m0 < n_cells and bool(empty_all[i, m0])) else -1
                gneg_by_b[i].add(c_eff)

    if curiosity_pool:
        for (i, c), ok in curiosity_pool.items():
            if 0 <= c < n_cells and bool(empty_all[i, c]):
                if ok:
                    pos_surp_b.append(i)
                    pos_surp_c.append(c)
                else:
                    ill_b.append(i)
                    ill_c.append(c)

    for i in range(n_all):
        m0 = int(base_mv0[i])
        if bool(base_ok0[i]) and 0 <= m0 < n_cells and bool(empty_all[i, m0]):
            anc_pos.append(i)
            anc_mv.append(m0)
            for n_c in by_board_neg[i]:
                if n_c != m0:
                    pair_b.append(i)
                    pair_p.append(m0)
                    pair_n.append(n_c)
                    pair_w.append(1.0)
        else:
            ps = sorted(set(by_board_pos[i]))
            ns = by_board_neg[i]
            if ps and ns:
                gset = gneg_by_b[i]
                g_ns = [n_c for n_c in ns if n_c in gset]
                o_ns = [n_c for n_c in ns if n_c not in gset]
                # Give actual greedy failures 50% of this board's pair weight (100% if no other retries)
                for p_c in ps:
                    if g_ns and o_ns:
                        wg = 0.5 / (len(ps) * len(g_ns))
                        wo = 0.5 / (len(ps) * len(o_ns))
                        for n_c in g_ns:
                            if p_c != n_c:
                                pair_b.append(i); pair_p.append(p_c); pair_n.append(n_c); pair_w.append(wg)
                        for n_c in o_ns:
                            if p_c != n_c:
                                pair_b.append(i); pair_p.append(p_c); pair_n.append(n_c); pair_w.append(wo)
                    else:
                        w_eq = 1.0 / (len(ps) * len(ns))
                        for n_c in ns:
                            if p_c != n_c:
                                pair_b.append(i); pair_p.append(p_c); pair_n.append(n_c); pair_w.append(w_eq)
            else:
                for n_c in sorted(gneg_by_b[i]):
                    if n_c >= 0:
                        negonly_b.append(i)
                        negonly_n.append(n_c)

    return {
        "anc_pos": torch.tensor(anc_pos, dtype=torch.long),
        "anc_mv": torch.tensor(anc_mv, dtype=torch.long),
        "pos_surp_b": torch.tensor(pos_surp_b, dtype=torch.long),
        "pos_surp_c": torch.tensor(pos_surp_c, dtype=torch.long),
        "ill_b": torch.tensor(ill_b, dtype=torch.long),
        "ill_c": torch.tensor(ill_c, dtype=torch.long),
        "pair_b": torch.tensor(pair_b, dtype=torch.long),
        "pair_p": torch.tensor(pair_p, dtype=torch.long),
        "pair_n": torch.tensor(pair_n, dtype=torch.long),
        "pair_w": torch.tensor(pair_w, dtype=torch.float32),
        "negonly_b": torch.tensor(negonly_b, dtype=torch.long),
        "negonly_n": torch.tensor(negonly_n, dtype=torch.long),
    }


def _eval_ramps(Xn_flat, e_flat, W_g, t_lo, log_w, alpha, bias0, k_r):
    z = Xn_flat @ W_g.T
    width = F.softplus(log_w) + 0.15
    rmp = (
        F.silu(k_r * (z - t_lo * e_flat[:, None]))
        - F.silu(k_r * (z - (t_lo + width) * e_flat[:, None]))
    ) / (k_r * width[None, :])
    return bias0 * e_flat + (rmp * alpha[None, :]).sum(-1)


def compute_unified_loss(fp_grid, fn_grid, empty_gpu, exp_gpu, board_mask, beta=6.0, lam_quiet=1.0):
    """Unified Bidirectional-Surprise + Original-Move & Confirmed-Illegal Constraints + [0,1] Bounds."""
    f_grid = fp_grid - fn_grid
    loss_surp = f_grid.new_zeros(())
    n_surp_terms = 0

    # 1a. Negative-surprise contrastive pairs (m_0 carries 50% of board weight)
    pb = exp_gpu["pair_b"]
    if len(pb) > 0:
        pm = board_mask[pb]
        if pm.any():
            b_sel = pb[pm]
            p_sel = exp_gpu["pair_p"][pm]
            n_sel = exp_gpu["pair_n"][pm]
            w_sel = exp_gpu["pair_w"][pm]
            fp = f_grid[b_sel, p_sel]
            fn = torch.where(n_sel >= 0, f_grid[b_sel, n_sel.clamp(min=0)], torch.zeros_like(fp))
            raw = (F.softplus(beta * (1.0 - (fp - fn))) / beta) * w_sel
            uniq_b, inv = torch.unique(b_sel, return_inverse=True)
            sums = torch.zeros(len(uniq_b), device=f_grid.device).scatter_add_(0, inv, raw)
            wsums = torch.zeros(len(uniq_b), device=f_grid.device).scatter_add_(0, inv, w_sel)
            loss_surp = loss_surp + (sums / wsums.clamp(min=1e-6)).mean()
            n_surp_terms += 1

    # 1b. Dead-end negative-surprise boards (actual greedy rejected moves only, full unit margin 1.0)
    nb = exp_gpu["negonly_b"]
    if len(nb) > 0:
        nm = board_mask[nb]
        if nm.any():
            fn_only = f_grid[nb[nm], exp_gpu["negonly_n"][nm]]
            l_no = (F.softplus(beta * (1.0 + fn_only)) / beta).mean()
            loss_surp = loss_surp + (0.5 * l_no if n_surp_terms > 0 else l_no)
            n_surp_terms += 1

    # 1c. Positive-surprise curiosity probes on passing boards (low p_base cell ACCEPTED by referee!)
    psb = exp_gpu["pos_surp_b"]
    if len(psb) > 0:
        psm = board_mask[psb]
        if psm.any():
            f_ps = f_grid[psb[psm], exp_gpu["pos_surp_c"][psm]]
            l_ps = (F.softplus(beta * (1.0 - f_ps)) / beta).mean()
            loss_surp = loss_surp + l_ps
            n_surp_terms += 1

    # 2. Exact two minimal-intervention constraints on passing boards:
    #    (i) Pin accepted original move m_0 to 0 (do not swap among original legal moves)
    #   (ii) Confirmed-illegal probed cells must not be lifted (ReLU(f)^2 + gentle 0.1*f^2)
    #   Fallback when curiosity=0: gentle all-empty-cell silence as in v2.
    loss_quiet = f_grid.new_zeros(())
    ap = exp_gpu["anc_pos"]
    has_curiosity_data = (len(exp_gpu["ill_b"]) > 0) or (len(exp_gpu["pos_surp_b"]) > 0)
    if len(ap) > 0:
        am = board_mask[ap]
        if am.any():
            ab = ap[am]
            amv = exp_gpu["anc_mv"][am]
            f_anc = f_grid[ab]
            f_m0 = f_anc[torch.arange(len(ab), device=f_grid.device), amv]
            l_m0 = f_m0.square().mean()
            if has_curiosity_data:
                loss_quiet = loss_quiet + l_m0
            else:
                em = empty_gpu[ab].float()
                f_sq = (f_anc * em).square()
                l_mean = (f_sq.sum(-1) / em.sum(-1).clamp(min=1)).mean()
                l_max_pos = (F.relu(f_anc) * em).square().max(-1).values.mean()
                loss_quiet = loss_quiet + (0.5 * l_m0 + 0.5 * l_mean + 0.5 * l_max_pos)

    ib = exp_gpu["ill_b"]
    if len(ib) > 0:
        im = board_mask[ib]
        if im.any():
            f_ill = f_grid[ib[im], exp_gpu["ill_c"][im]]
            loss_quiet = loss_quiet + (F.relu(f_ill).square().mean() + 0.1 * f_ill.square().mean())

    # 3. Clean [0, 1] bounds on BOTH halves f_+ and f_- + tiny disentangling L2
    act_emp = empty_gpu & board_mask[:, None]
    if act_emp.any():
        ep = fp_grid[act_emp]
        en = fn_grid[act_emp]
        loss_range = (
            0.5 * (F.relu(-ep).square() + F.relu(ep - 1.0).square()).mean()
            + 0.5 * (F.relu(-en).square() + F.relu(en - 1.0).square()).mean()
            + 0.02 * (ep.square() + en.square()).mean()
        )
    else:
        loss_range = f_grid.new_zeros(())

    total = loss_surp + lam_quiet * loss_quiet + loss_range
    return total, loss_surp, loss_quiet


def fit_signed_from_ctx(
    ctx, empty_all, exp, fold_all, M=8, wds=(0.2, 0.5, 1.0),
    max_steps=300, eval_every=50, beta=6.0, k_r=4.0, lam_quiet=1.0,
):
    """Jointly fit positive half f_+ in [0,1] (M ramps) and negative half f_- in [0,1] (M ramps) in one pass."""
    if len(exp["pair_b"]) == 0 and len(exp["negonly_b"]) == 0 and len(exp["pos_surp_b"]) == 0:
        return None
    X_site = ctx["X_s_site"].cuda().float()
    N, C, D = X_site.shape
    scale = D ** 0.5
    empty_gpu = empty_all.cuda()
    idx_emp = empty_gpu.nonzero(as_tuple=False)
    emp_b, emp_c = idx_emp[:, 0], idx_emp[:, 1]
    Xn_emp = (X_site[emp_b, emp_c] / scale).detach()
    e_emp = (X_site[emp_b, emp_c] @ ctx["w_es"]).detach()
    exp_gpu = {k: v.cuda() for k, v in exp.items()}
    fold_gpu = fold_all.cuda()

    def make_half(seed):
        torch.manual_seed(seed)
        return (
            nn.Parameter(torch.randn(M, D, device="cuda") * (1.0 / D ** 0.5)),
            nn.Parameter(torch.randn(M, device="cuda") * 0.2),
            nn.Parameter(torch.full((M,), -0.2, device="cuda")),
            nn.Parameter(torch.zeros(M, device="cuda")),
            nn.Parameter(torch.tensor(0.0, device="cuda")),
        )

    def make_params(seed):
        return make_half(seed * 2 + 1), make_half(seed * 2 + 2)

    def forward_grids(p_pos, p_neg):
        vp = _eval_ramps(Xn_emp, e_emp, *p_pos, k_r)
        vn = _eval_ramps(Xn_emp, e_emp, *p_neg, k_r)
        fp_g = torch.zeros(N, C, device="cuda", dtype=vp.dtype)
        fn_g = torch.zeros(N, C, device="cuda", dtype=vn.dtype)
        fp_g[emp_b, emp_c] = vp
        fn_g[emp_b, emp_c] = vn
        return fp_g, fn_g

    def make_opt(p_pos, p_neg, wd):
        return torch.optim.AdamW([
            {"params": [p_pos[0], p_neg[0]], "weight_decay": wd},
            {"params": [p_pos[3], p_neg[3]], "weight_decay": 2e-2},
            {"params": [p_pos[1], p_pos[2], p_pos[4], p_neg[1], p_neg[2], p_neg[4]], "weight_decay": 1e-3},
        ], lr=1.5e-2)

    def train_one(tr_boards, wd, steps, seed):
        p_pos, p_neg = make_params(seed)
        opt = make_opt(p_pos, p_neg, wd)
        for _ in range(steps):
            fp_g, fn_g = forward_grids(p_pos, p_neg)
            loss, _, _ = compute_unified_loss(fp_g, fn_g, empty_gpu, exp_gpu, tr_boards, beta, lam_quiet)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return p_pos, p_neg

    best_cfg = None
    for wd in wds:
        step_losses = {s: 0.0 for s in range(eval_every, max_steps + 1, eval_every)}
        n_valid_f = 0
        for f in range(5):
            tr_b = fold_gpu != f
            te_b = fold_gpu == f
            if not te_b.any():
                continue
            p_pos, p_neg = make_params(f)
            opt = make_opt(p_pos, p_neg, wd)
            for step in range(1, max_steps + 1):
                fp_g, fn_g = forward_grids(p_pos, p_neg)
                loss, _, _ = compute_unified_loss(fp_g, fn_g, empty_gpu, exp_gpu, tr_b, beta, lam_quiet)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in step_losses:
                    with torch.no_grad():
                        fpe, fne = forward_grids(p_pos, p_neg)
                        lv, _, _ = compute_unified_loss(fpe, fne, empty_gpu, exp_gpu, te_b, beta, lam_quiet)
                        step_losses[step] += float(lv)
            n_valid_f += 1
        if n_valid_f == 0:
            continue
        for s, lv_sum in step_losses.items():
            lv_avg = lv_sum / n_valid_f
            if best_cfg is None or lv_avg < best_cfg[0]:
                best_cfg = (lv_avg, wd, s)

    if best_cfg is None:
        return None
    best_loss, wd_best, stp_best = best_cfg

    fold_gu = []
    for f in range(5):
        tr_b = fold_gpu != f
        pp, pn = train_one(tr_b, wd_best, stp_best, seed=f)
        gp, up = compile_nonlin_ramps(*pp, ctx["w_es"], ctx["w_m"], scale, k_r)
        gn, un = compile_nonlin_ramps(*pn, ctx["w_es"], ctx["w_m"], scale, k_r)
        fold_gu.append((gp, up, gn, un))

    pp_full, pn_full = train_one(torch.ones(N, dtype=torch.bool, device="cuda"), wd_best, stp_best, seed=0)
    with torch.no_grad():
        fp_f, fn_f = forward_grids(pp_full, pn_full)
        f_emp = (fp_f - fn_f)[empty_gpu]
        fp_max = float(fp_f[empty_gpu].max())
        fn_max = float(fn_f[empty_gpu].max())
        f_min, f_max = float(f_emp.min()), float(f_emp.max())
        _, ls_f, lq_f = compute_unified_loss(
            fp_f, fn_f, empty_gpu, exp_gpu, torch.ones(N, dtype=torch.bool, device="cuda"), beta, lam_quiet
        )
    gp_full, up_full = compile_nonlin_ramps(*pp_full, ctx["w_es"], ctx["w_m"], scale, k_r)
    gn_full, un_full = compile_nonlin_ramps(*pn_full, ctx["w_es"], ctx["w_m"], scale, k_r)
    mf_p, mt_p, _, _ = measure_external_fire(ctx["held_nx_s"], gp_full, up_full)
    mf_n, mt_n, _, _ = measure_external_fire(ctx["held_nx_s"], gn_full, un_full)
    return {
        "mode": f"signed2-nl{M}", "M": M, "prev": ctx["sharp_cpu"],
        "g_pos": gp_full, "u_pos": up_full, "g_neg": gn_full, "u_neg": un_full,
        "fold_gu": fold_gu, "avoid_dir": ctx["s_dir_cpu"],
        "oof_loss": best_loss, "wd": wd_best, "steps": stp_best,
        "f_min": f_min, "f_max": f_max, "fp_max": fp_max, "fn_max": fn_max,
        "loss_surp": float(ls_f), "loss_quiet": float(lq_f),
        "max_fire": max(mf_p, mf_n), "max_task": mt_p if mf_p >= mf_n else mt_n,
    }


def make_signed_unit(name, ctx, cand, c_neg, c_pos):
    """Build single unit writing (+c_pos * f_+ - c_neg * f_-) * u_site, pruning any zero-c half!"""
    gs, us, ds = [], [], []
    n_pos_n = 0
    if c_pos > 0:
        gp, up = cand["g_pos"], cand["u_pos"]
        n_pos_n = len(gp)
        gs.append(gp)
        us.append(up)
        ds.append((+c_pos * ctx["u_site"])[:, None].expand(-1, len(gp)).cpu())
    if c_neg > 0:
        gn, un = cand["g_neg"], cand["u_neg"]
        gs.append(gn)
        us.append(un)
        ds.append((-c_neg * ctx["u_site"])[:, None].expand(-1, len(gn)).cpu())
    active_tag = "both" if (c_pos > 0 and c_neg > 0) else ("pos" if c_pos > 0 else "neg")
    return {
        "name": name,
        "kind": "signed",
        "block": ctx["block"],
        "mode": f"{cand['mode']}-{active_tag}",
        "site_pos": list(ctx["site_pos"]),
        "prev": cand["prev"],
        "cur": (torch.cat(gs, 0), torch.cat(us, 0), torch.cat(ds, 1)),
        "avoid_dir": cand["avoid_dir"],
        "c": float(max(c_neg, c_pos)),
        "c_neg": float(c_neg),
        "c_pos": float(c_pos),
        "n_pos_neurons": n_pos_n,
    }


@torch.no_grad()
def eval_oof_signed_pair(
    base_sd, base_cfg, base_units, ctx, cand, xp_all, sts_all, fold_all, ans, G, rule,
    base_pass, refine_axes=True,
):
    """Evaluate 5 leak-free outer folds over (c_neg, c_pos) using PURE 1-bit referee pass rate."""
    n_all = len(xp_all)
    n_p = len(cand["g_pos"])
    n_n = len(cand["g_neg"])
    n_cur = n_p + n_n
    D = ctx["u_site"].size(0)
    dummy_cur = (torch.zeros(n_cur, D), torch.zeros(n_cur, D), torch.zeros(D, n_cur))
    placeholder = {
        "name": "_trial", "kind": "signed", "block": ctx["block"], "mode": cand["mode"],
        "site_pos": ctx["site_pos"], "prev": cand["prev"], "cur": dummy_cur, "avoid_dir": cand["avoid_dir"],
    }
    m, _, _, slots = assemble_direct(base_sd, base_cfg, base_units + [placeholder], return_slots=True)
    b_slot, s0, s1 = slots[-1]
    mlp = m.blocks[b_slot].mlp
    dt = mlp.w_gate.weight.dtype
    u_gpu = ctx["u_site"].to(dt)

    cache_rates = {}

    def eval_pairs(pair_list):
        new_pairs = [pr for pr in pair_list if pr not in cache_rates]
        if not new_pairs:
            return
        ok_by_pr = {pr: torch.zeros(n_all, dtype=torch.bool) for pr in new_pairs}
        for f in range(5):
            idx_f = (fold_all == f).nonzero()[:, 0]
            if len(idx_f) == 0:
                continue
            gp, up, gn, un = cand["fold_gu"][f]
            mlp.w_gate.weight.data[s0 : s0 + n_p] = gp.cuda().to(dt)
            mlp.w_up.weight.data[s0 : s0 + n_p] = up.cuda().to(dt)
            mlp.w_gate.weight.data[s0 + n_p : s1] = gn.cuda().to(dt)
            mlp.w_up.weight.data[s0 + n_p : s1] = un.cuda().to(dt)
            xp_f = xp_all[idx_f]
            sts_f = [sts_all[i] for i in idx_f.tolist()]
            for cn, cp in new_pairs:
                mlp.w_down.weight.data[:, s0 : s0 + n_p] = (+cp * u_gpu)[:, None].expand(-1, n_p)
                mlp.w_down.weight.data[:, s0 + n_p : s1] = (-cn * u_gpu)[:, None].expand(-1, n_n)
                mv_f = greedy_move(m, xp_f, *ans)
                ok_by_pr[(cn, cp)][idx_f] = referee(G, sts_f, mv_f, rule)
        for pr in new_pairs:
            cache_rates[pr] = ok_by_pr[pr].float().mean().item()

    def rank_key(pr):
        cn, cp = pr
        r = cache_rates[pr]
        n_halves = int(cn > 0) + int(cp > 0)
        return (round(r, 9), -n_halves, -(cn + cp))

    eval_pairs(C_PAIR_COARSE)
    best_pr = max(cache_rates, key=rank_key)
    if refine_axes:
        cn0, cp0 = best_pr
        extra = [(cn, cp0) for cn in C_NEG_GRID] + [(cn0, cp) for cp in C_POS_GRID]
        extra = [(cn, cp) for cn, cp in extra if cn > 0 or cp > 0]
        eval_pairs(extra)
        best_pr = max(cache_rates, key=rank_key)

    del m
    best_r = cache_rates[best_pr]
    if best_r <= base_pass + 1e-9:
        return (0.0, 0.0), base_pass, cache_rates
    return best_pr, best_r, cache_rates


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="base 11d checkpoint")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="adj")
    ap.add_argument("--fit_start", type=int, default=0)
    ap.add_argument("--fit_games", type=int, default=10)
    ap.add_argument("--items", default="", help="comma-separated JSON item lists fitted alongside fit_games")
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--blocks", default="all", help="candidate blocks (default 'all' = 1..8)")
    ap.add_argument("--top_k", type=int, default=2, help="top-k blocks from R0 refined over active rounds")
    ap.add_argument("--max_rounds", type=int, default=3, help="active closed-loop rounds")
    ap.add_argument("--retry", type=int, default=16, help="round-0 backtrack tries on surprise positions only")
    ap.add_argument("--curiosity", type=int, default=4,
                    help="low-prob empty cells probed per passing board for positive surprise (0 disables)")
    ap.add_argument("--p_thresh", type=float, default=1e-3, help="base probability threshold for curiosity probing")
    ap.add_argument("--probe_by", choices=("pbase", "bus"), default="pbase",
                    help="curiosity candidates: low base probability (v3) or read as illegal on the base's own bus")
    ap.add_argument("--bus_block", type=int, default=3, help="block whose output bus reading --probe_by bus uses")
    ap.add_argument("--nonlin_M", type=int, default=8, help="ramps per half (0 disables upgrade from M=1)")
    ap.add_argument("--lam_quiet", type=float, default=1.0, help="weight of original-move & illegal-cell constraints")
    ap.add_argument("--negatives", type=int, default=300)
    ap.add_argument("--plus", type=int, default=1000)
    ap.add_argument("--cell_share", type=float, default=0.65)
    ap.add_argument("--mine", type=float, default=10.0)
    ap.add_argument("--mine_at", type=float, default=0.35)
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--k_win", type=float, default=20.0)
    ap.add_argument("--sharpen_k", type=float, default=30.0)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--neg_budget", type=float, default=1e-4)
    ap.add_argument("--force_mode", choices=("auto", "single", "cross"), default="cross")
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    G = GAMES[args.game]
    base_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
    n_layer = base_cfg["n_layer"]
    cand_blocks = parse_blocks(args.blocks, n_layer)
    tok = load_tokenizer(Path(base_ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    ans = G.answer(tok)
    POS = G.pos

    fit = game_slice(G, args.fit_start, args.fit_start + args.fit_games, args.n_val)[0] if args.fit_games else []
    for path in filter(None, args.items.split(",")):
        fit = fit + json.loads(Path(path).read_text())
    fold_all, n_games_actual = stratified_game_folds(G, fit, n_folds=5)
    sts_all = [G.state(it) for it in fit]
    xp_all = prompts(tok, fit)
    n_all, T = xp_all.shape
    empty_all = torch.stack([G.cells(st) for st in sts_all])
    is_cell_all = torch.zeros(n_all, T, dtype=torch.bool)
    is_cell_all[:, POS] = empty_all

    print(f"[18c-v3] game={args.game} rule={args.rule} pos={n_all} (games={n_games_actual}), "
          f"blocks={cand_blocks}, retry={args.retry}, curiosity={args.curiosity}, M={args.nonlin_M}, "
          f"lam_quiet={args.lam_quiet:g}", flush=True)

    # Step 1: Collect base activations, negative cache, base bus u[b], negative-surprise & curiosity pools
    all_layers = list(range(0, n_layer - 1))
    m_base, _, _ = assemble_direct(base_sd, base_cfg, [])
    base_pass, base_mv0, base_ok0 = eval_referee_pass(m_base, xp_all, sts_all, ans, G, args.rule)
    X_base, R_base = collect_layers(m_base, xp_all, all_layers, want_resid=True)
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    NX_base, NR_base, hit = load_or_build_base_neg_cache(args.ckpt, args.game, m_base, negs, nfit, all_layers)

    fav_base = torch.stack([G.favoured(st) for st in sts_all])
    u_by_b = compute_base_buses(R_base, cand_blocks, POS, fav_base, empty_all & ~fav_base)

    pool0 = retry_pool(m_base, xp_all, sts_all, ans, G, args.rule, args.retry)
    probe_mask = None
    if args.probe_by == "bus":
        bb = args.bus_block
        u_bb = u_by_b[bb] if bb in u_by_b else compute_base_buses(R_base, [bb], POS, fav_base, empty_all & ~fav_base)[bb]
        probe_mask, thr, _ = bus_illegal(R_base[bb], u_bb, POS, empty_all)
        print(f"[18c-v3] bus probe candidates (block {bb}, split {thr:.3f}): {int(probe_mask.sum())} of "
              f"{int(empty_all.sum())} empty cells", flush=True)
    cur0 = curiosity_probe_pool(
        m_base, xp_all, sts_all, empty_all, base_ok0, ans, G, args.rule,
        K_cur=args.curiosity, p_thresh=args.p_thresh, seed=0, cand_mask=probe_mask,
    )
    if cur0:  # diagnostic only (the labels never see it): accepted probes on cells the normal rule already allows
        acc = [(i, c) for (i, c), ok in cur0.items() if ok]
        n_old = sum(int(fav_base[i, c]) for i, c in acc)
        print(f"[18c-v3] curiosity by {args.probe_by}: {len(cur0)} probes, {len(acc)} accepted "
              f"({n_old} on normally legal cells, {len(acc) - n_old} on new ones)", flush=True)
    gneg0 = {(i, int(base_mv0[i])) for i in range(n_all) if not bool(base_ok0[i]) and int(base_mv0[i]) >= 0}
    total_queries = len(pool0) + len(cur0)
    del m_base

    n_nosurp = int(base_ok0.sum())
    n_surp = n_all - n_nosurp
    n_cur_pos = sum(1 for v in cur0.values() if v)
    n_cur_neg = len(cur0) - n_cur_pos
    print(f"[18c-v3] base_pass={base_pass:.3f} (no_surprise={n_nosurp}, surprise={n_surp}, "
          f"curiosity={len(cur0)} [pos_surp={n_cur_pos}, ill={n_cur_neg}], "
          f"r0_queries={total_queries}, disk_cache={hit}, {time.time()-t0:.1f}s)", flush=True)

    e_cache = {}
    ctxs = {}
    for b in cand_blocks:
        ctxs[b] = build_block_site_ctx(
            base_sd, base_cfg, [], b, POS, is_cell_all, u_by_b[b],
            xp_all, negs, nfit, tok, X_base, R_base, NX_base, NR_base, args, e_cache=e_cache,
        )

    # Step 2: Round-0 screening across all candidate blocks (M=1 baseline)
    exp0 = build_experience_tensors(
        n_all, G.n_cells, empty_all, base_mv0, base_ok0, pool0, greedy_neg=gneg0, curiosity_pool=cur0,
    )
    print(f"[18c-v3] R0 experience: anchors={len(exp0['anc_pos'])}, pos_surp={len(exp0['pos_surp_b'])}, "
          f"ill={len(exp0['ill_b'])}, pairs={len(exp0['pair_b'])}, neg_only={len(exp0['negonly_b'])}", flush=True)

    r0_scores = []
    for b in cand_blocks:
        cand = fit_signed_from_ctx(ctxs[b], empty_all, exp0, fold_all, M=1, lam_quiet=args.lam_quiet)
        if cand is None:
            continue
        (cn, cp), oof_p, _ = eval_oof_signed_pair(
            base_sd, base_cfg, [], ctxs[b], cand, xp_all, sts_all, fold_all, ans, G, args.rule,
            base_pass, refine_axes=False,
        )
        print(f"  [18c-R0] b={b}: M=1 (c_neg={cn:g}, c_pos={cp:g}) 5-fold_OOF={oof_p:.3f} "
              f"f=[{cand['f_min']:.2f},{cand['f_max']:.2f}] E[a^2]={cand['max_fire']:.2e}", flush=True)
        r0_scores.append((oof_p, -(int(cn > 0) + int(cp > 0)), -(cn + cp), b))

    r0_scores.sort(reverse=True)
    top_blocks = [b for _, _, _, b in r0_scores[: max(1, args.top_k)]]
    print(f"[18c-v3] R0 top-{len(top_blocks)} blocks for active refinement: {top_blocks}", flush=True)

    # Step 3: Active closed-loop refinement on top-k blocks (M=1 baseline + optional M=nonlin_M upgrade)
    best_overall = None
    block_logs = {}
    for b in top_blocks:
        pool_b = dict(pool0)
        gneg_b = set(gneg0)
        best_b = None
        round_hist = []
        cur_unit = None

        for r in range(args.max_rounds):
            if r > 0 and cur_unit is not None:
                m_r, _, _ = assemble_direct(base_sd, base_cfg, [cur_unit])
                p_r, mv_r, ok_r = eval_referee_pass(m_r, xp_all, sts_all, ans, G, args.rule)
                del m_r
                new_q = 0
                for i, (m_i, o_i) in enumerate(zip(mv_r.tolist(), ok_r.tolist())):
                    if not o_i and m_i >= 0:
                        gneg_b.add((i, m_i))
                    if (i, m_i) not in pool_b:
                        pool_b[(i, m_i)] = bool(o_i)
                        new_q += 1
                total_queries += new_q
                if new_q == 0:
                    break

            exp_r = build_experience_tensors(
                n_all, G.n_cells, empty_all, base_mv0, base_ok0, pool_b, greedy_neg=gneg_b, curiosity_pool=cur0,
            )
            cand1 = fit_signed_from_ctx(ctxs[b], empty_all, exp_r, fold_all, M=1, lam_quiet=args.lam_quiet)
            (cn1, cp1), oof1, _ = eval_oof_signed_pair(
                base_sd, base_cfg, [], ctxs[b], cand1, xp_all, sts_all, fold_all, ans, G, args.rule,
                base_pass, refine_axes=True,
            ) if cand1 is not None else ((0.0, 0.0), base_pass, {})

            chosen_cand, chosen_cn, chosen_cp, chosen_oof = cand1, cn1, cp1, oof1

            if args.nonlin_M > 1:
                candM = fit_signed_from_ctx(
                    ctxs[b], empty_all, exp_r, fold_all, M=args.nonlin_M, lam_quiet=args.lam_quiet,
                )
                if candM is not None:
                    (cnM, cpM), oofM, _ = eval_oof_signed_pair(
                        base_sd, base_cfg, [], ctxs[b], candM, xp_all, sts_all, fold_all, ans, G, args.rule,
                        base_pass, refine_axes=True,
                    )
                    print(f"  [18c-b{b}-r{r}] M=1: ({cn1:g},{cp1:g}) OOF={oof1:.3f} | "
                          f"M={args.nonlin_M}: ({cnM:g},{cpM:g}) OOF={oofM:.3f} "
                          f"f=[{candM['f_min']:.2f},{candM['f_max']:.2f}] "
                          f"E[a^2]={candM['max_fire']:.2e}({candM['max_task']})", flush=True)
                    if oofM > chosen_oof + 1e-9:
                        chosen_cand, chosen_cn, chosen_cp, chosen_oof = candM, cnM, cpM, oofM
            else:
                print(f"  [18c-b{b}-r{r}] M=1: ({cn1:g},{cp1:g}) OOF={oof1:.3f}", flush=True)

            round_hist.append({
                "round": r, "pool_size": len(pool_b), "mode": chosen_cand["mode"] if chosen_cand else None,
                "c_neg": chosen_cn, "c_pos": chosen_cp, "oof": chosen_oof,
            })
            if chosen_cand is not None and (chosen_cn > 0 or chosen_cp > 0):
                u_r = make_signed_unit(f"{args.rule}-signed-b{b}", ctxs[b], chosen_cand, chosen_cn, chosen_cp)
                cur_unit = u_r
                key_r = (round(chosen_oof, 9), -unit_neurons(u_r), -(chosen_cn + chosen_cp))
                if best_b is None or key_r > best_b[:3]:
                    best_b = (*key_r, u_r, chosen_cand)

        block_logs[b] = round_hist
        if best_b is not None:
            if best_overall is None or best_b[:3] > best_overall[:3]:
                best_overall = best_b

    units = [best_overall[3]] if best_overall is not None else []
    best_oof = best_overall[0] if best_overall is not None else base_pass
    best_cand = best_overall[4] if best_overall is not None else None

    final_m, final_sd, final_cfg = assemble_direct(base_sd, base_cfg, units)
    final_pass, final_mv, final_ok = eval_referee_pass(final_m, xp_all, sts_all, ans, G, args.rule)
    anc_changed = float((final_mv[base_ok0] != base_mv0[base_ok0]).float().mean()) if base_ok0.any() else 0.0
    del final_m

    n_tot = sum(unit_neurons(u) for u in units)
    elapsed = time.time() - t0
    out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
    out_ck["grow16c2"] = {
        "base_ckpt": args.ckpt,
        "game": args.game,
        "units": units,
        "u_cell_by_block": u_by_b,
        "history": [{
            "stage": "18c-v3",
            "rule": args.rule,
            "fit_games": [args.fit_start, args.fit_start + args.fit_games],
            "items": args.items,
            "blocks_tried": cand_blocks,
            "top_blocks": top_blocks,
            "unit_summary": [
                (u["name"], u["kind"], u["block"], u["mode"], unit_neurons(u), u["c_neg"], u["c_pos"])
                for u in units
            ],
            "total_neurons": n_tot,
            "queries": total_queries,
            "curiosity_queries": len(cur0),
            "curiosity_pos_surp": n_cur_pos,
            "base_pass": base_pass,
            "oof_pass": best_oof,
            "fit_pass": final_pass,
            "fit_anchor_changed": anc_changed,
            "f_range": [best_cand["f_min"], best_cand["f_max"]] if best_cand else [0.0, 0.0],
            "max_fire": best_cand["max_fire"] if best_cand else 0.0,
            "block_logs": block_logs,
            "lam_quiet": args.lam_quiet,
            "retry": args.retry,
            "curiosity": args.curiosity,
            "probe_by": args.probe_by,
            "bus_block": args.bus_block,
            "elapsed_s": round(elapsed, 1),
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[18c-v3] SAVED {args.out}: units={[(u['name'], u['block'], u['mode'], unit_neurons(u), u['c_neg'], u['c_pos']) for u in units]}, "
          f"total_neurons={n_tot}, OOF={best_oof:.3f}, fit_pass={final_pass:.3f}, "
          f"fit_anchor_changed={anc_changed:.3f}, queries={total_queries}, elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
