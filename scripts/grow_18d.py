"""Stage 18d: Unsupervised Base-Bus Discovery + Decoupled 2x2 Belief-x-Verdict SwiGLU Growth.

Removes the last old-rule & hand-coded-threshold dependencies from Stage 18c:
  1. ZERO `G.favoured` anywhere in training, bus extraction, or probing:
     - `discover_base_bus` calibrates `u[b]` purely from the base model's own normal-game `log P(cell)`
       via 1-D two-means (zero hand-coded probability threshold like `p_thresh=1e-3`).
     - Automatically selects `b_bus = argmax_b Fisher_2means(r_b)` (zero hand-picked `--bus_block 3`),
       yielding `(thr_bus, mu_lo, mu_hi)` and the base model's own legality belief `base_legal` / `base_illegal`.
  2. Feedback-Clean 2x2 Belief x Verdict Decoupling (eliminates `f_+`/`f_-` cancellation bug on `three`
     and `f_+` bleed onto old/rejected moves on `adj`/`two_adj`):
     - Every queried empty cell `(i, c)` with 1-bit referee verdict `ok in {0, 1}` lands in one quadrant:
         CL = base_legal & ok       (Confirmed Legal   -> f_- = 0, f_+ = 0)
         NS = base_legal & ~ok      (Negative Surprise -> f_- >= 1, f_+ = 0)
         PS = base_illegal & ok     (Positive Surprise -> f_+ >= 1, f_- = 0)
         CI = base_illegal & ~ok    (Confirmed Illegal -> f_+ = 0; f_- unconstrained)
     - `f_-` (veto half) is ONLY trained if NS is non-empty (0 neurons on pure addition!).
     - `f_+` (enable half) is ONLY trained if PS is non-empty (0 neurons on pure subtraction!), and also
       pins high-confidence base-legal cells (`r >= mu_hi` on passing boards) to 0 at zero query cost.
     - Both halves are independently fitted with class-balanced 1:1 loss and strong `[0, 1]` bounds,
       then composed into one fixed-depth SwiGLU unit selected purely by 5-fold whole-game OOF pass rate.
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
    load_or_build_base_neg_cache,
    measure_external_fire,
    mines_sets_for_items,
    parse_blocks,
    referee,
    retry_pool,
    unit_neurons,
)
from grow_18c import (  # noqa: E402
    C_NEG_GRID,
    C_PAIR_COARSE,
    C_POS_GRID,
    _eval_ramps,
    stratified_game_folds,
)
from grow_plant import game_slice  # noqa: E402
from plant_games import GAMES, cell_scores  # noqa: E402

torch.set_num_threads(4)


def two_means_1d(v, iters=50):
    """Unsupervised 1-D two-means split: returns (thr, mu_lo, mu_hi, fisher_sep)."""
    v = v.float().reshape(-1)
    if len(v) < 2:
        val = float(v[0]) if len(v) == 1 else 0.0
        return val, val, val, 0.0
    lo, hi = v.min(), v.max()
    thr = (lo + hi) / 2.0
    for _ in range(iters):
        a, b = v[v < thr], v[v >= thr]
        if len(a) == 0 or len(b) == 0:
            break
        nxt = (a.mean() + b.mean()) / 2.0
        if torch.isclose(nxt, thr):
            break
        thr = nxt
    a, b = v[v < thr], v[v >= thr]
    if len(a) < 2 or len(b) < 2:
        mu = float(v.mean())
        return float(thr), mu, mu, 0.0
    mu_lo, mu_hi = float(a.mean()), float(b.mean())
    fisher = (mu_hi - mu_lo) ** 2 / max(float(a.var()) + float(b.var()), 1e-8)
    return float(thr), mu_lo, mu_hi, float(fisher)


@torch.no_grad()
def discover_base_bus(R_cal, lp_cal, empty_cal, cand_blocks, site_pos, R_all, empty_all):
    """Zero-oracle unsupervised base bus extraction + automatic legality-bus block discovery.

    Uses ONLY the base model's own `log P(cell)` on normal base-game prompts (`cal` slice) and
    its own residual activations `R_cal` — zero `G.favoured`, zero hand-coded probability thresholds,
    and zero hand-picked `bus_block`.
    """
    thr_lp, lp_lo, lp_hi, fisher_lp = two_means_1d(lp_cal[empty_cal])
    hi_lp = empty_cal & (lp_cal >= thr_lp)
    lo_lp = empty_cal & ~hi_lp
    if not hi_lp.any() or not lo_lp.any():
        # Degenerate fallback: greedy cell vs other empty cells
        greedy_c = lp_cal.masked_fill(~empty_cal, -1e9).argmax(-1)
        hi_lp = torch.zeros_like(empty_cal)
        hi_lp[torch.arange(len(empty_cal)), greedy_c] = True
        hi_lp &= empty_cal
        lo_lp = empty_cal & ~hi_lp

    u_by_b = compute_base_buses(R_cal, cand_blocks, site_pos, hi_lp, lo_lp)

    best_b, best_f, best_thr, best_mu_lo, best_mu_hi = None, -1.0, 0.0, 0.0, 0.0
    fisher_by_b = {}
    for b in cand_blocks:
        u = u_by_b[b].float()
        denom = float(u.dot(u))
        if denom < 1e-12:
            fisher_by_b[b] = 0.0
            continue
        r_cal = (R_cal[b][:, site_pos].float() @ u) / denom
        thr_b, mu_lo_b, mu_hi_b, f_b = two_means_1d(r_cal[empty_cal])
        fisher_by_b[b] = round(f_b, 3)
        if f_b > best_f:
            best_b, best_f, best_thr, best_mu_lo, best_mu_hi = b, f_b, thr_b, mu_lo_b, mu_hi_b

    u_bb = u_by_b[best_b].float()
    r_all = (R_all[best_b][:, site_pos].float() @ u_bb) / max(float(u_bb.dot(u_bb)), 1e-12)
    base_legal = empty_all & (r_all >= best_thr)
    base_illegal = empty_all & (r_all < best_thr)
    conf_legal = empty_all & (r_all >= best_mu_hi)
    bus_info = {
        "b_bus": best_b,
        "thr_bus": round(best_thr, 4),
        "mu_lo": round(best_mu_lo, 4),
        "mu_hi": round(best_mu_hi, 4),
        "fisher": round(best_f, 3),
        "fisher_by_b": fisher_by_b,
        "thr_lp": round(thr_lp, 4),
        "lp_lo": round(lp_lo, 4),
        "lp_hi": round(lp_hi, 4),
        "fisher_lp": round(fisher_lp, 3),
    }
    return u_by_b, base_legal, base_illegal, conf_legal, r_all, bus_info


@torch.no_grad()
def curiosity_probe_pool(sts, base_illegal, base_ok0, G, rule, K_cur=4, seed=0, mines_sets=None):
    """On passing boards (`base_ok0`), probe up to K_cur empty cells the base itself reads as illegal."""
    if K_cur <= 0:
        return {}
    gen = torch.Generator().manual_seed(seed)
    probe_b, probe_c = [], []
    for i in range(len(sts)):
        if not bool(base_ok0[i]):
            continue
        cand = base_illegal[i].nonzero(as_tuple=False)[:, 0]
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
    ms_p = [mines_sets[i] for i in probe_b] if mines_sets is not None else None
    mv_p = torch.tensor(probe_c, dtype=torch.long)
    ok_p = referee(G, sts_p, mv_p, rule, mines_sets=ms_p)
    return {(b, c): bool(o) for b, c, o in zip(probe_b, probe_c, ok_p.tolist())}


def build_2x2_experience(
    n_all, n_cells, empty_all, base_legal, conf_legal, base_mv0, base_ok0,
    pool, greedy_neg=None, curiosity_pool=None,
):
    """Sort ALL queried empty cells into the exact 2x2 (Base Belief x Referee Verdict) matrix.

      Quadrant | Definition              | Negative half f_-   | Positive half f_+
      ---------+-------------------------+---------------------+--------------------
      CL       | base_legal  & ok == 1   | 0 (never veto)      | 0 (already legal)
      NS       | base_legal  & ok == 0   | 1 (veto surprise!)  | 0 (never lift)
      PS       | ~base_legal & ok == 1   | 0 (never veto)      | 1 (enable surprise!)
      CI       | ~base_legal & ok == 0   | unconstrained       | 0 (confirmed illegal)

    Also includes `conf_legal` cells (`r >= mu_hi`) on passing boards (`base_ok0`) as zero-query
    negatives for `f_+ = 0` so all original legal moves stay untouched.
    """
    merged = {}
    for (i, c), ok in pool.items():
        if 0 <= c < n_cells and bool(empty_all[i, c]):
            merged[(i, c)] = bool(ok)
    if curiosity_pool:
        for (i, c), ok in curiosity_pool.items():
            if 0 <= c < n_cells and bool(empty_all[i, c]):
                merged[(i, c)] = bool(ok)
    for i in range(n_all):
        m0 = int(base_mv0[i])
        if 0 <= m0 < n_cells and bool(empty_all[i, m0]):
            merged.setdefault((i, m0), bool(base_ok0[i]))

    gneg_set = set(greedy_neg) if greedy_neg is not None else set()
    for i in range(n_all):
        m0 = int(base_mv0[i])
        if not bool(base_ok0[i]) and 0 <= m0 < n_cells and bool(empty_all[i, m0]):
            gneg_set.add((i, m0))

    cl_by_b = [[] for _ in range(n_all)]
    ns_g_by_b = [[] for _ in range(n_all)]
    ns_o_by_b = [[] for _ in range(n_all)]
    ps_by_b = [[] for _ in range(n_all)]
    ci_by_b = [[] for _ in range(n_all)]

    for (i, c), ok in merged.items():
        bl = bool(base_legal[i, c])
        if bl and ok:
            cl_by_b[i].append(c)
        elif bl and not ok:
            if (i, c) in gneg_set:
                ns_g_by_b[i].append(c)
            else:
                ns_o_by_b[i].append(c)
        elif (not bl) and ok:
            ps_by_b[i].append(c)
        else:
            ci_by_b[i].append(c)

    def pack_per_board(lists):
        bs, cs, ws = [], [], []
        for i, cells in enumerate(lists):
            if not cells:
                continue
            w = 1.0 / len(cells)
            for c in cells:
                bs.append(i); cs.append(c); ws.append(w)
        return (
            torch.tensor(bs, dtype=torch.long),
            torch.tensor(cs, dtype=torch.long),
            torch.tensor(ws, dtype=torch.float32),
        )

    # NS weighting: actual greedy failures carry 50% of each board's weight (100% if no other retries)
    ns_b, ns_c, ns_w = [], [], []
    for i in range(n_all):
        gs, os_ = ns_g_by_b[i], ns_o_by_b[i]
        if gs and os_:
            wg, wo = 0.5 / len(gs), 0.5 / len(os_)
            for c in gs:
                ns_b.append(i); ns_c.append(c); ns_w.append(wg)
            for c in os_:
                ns_b.append(i); ns_c.append(c); ns_w.append(wo)
        elif gs:
            wg = 1.0 / len(gs)
            for c in gs:
                ns_b.append(i); ns_c.append(c); ns_w.append(wg)
        elif os_:
            wo = 1.0 / len(os_)
            for c in os_:
                ns_b.append(i); ns_c.append(c); ns_w.append(wo)

    cl_b, cl_c, cl_w = pack_per_board(cl_by_b)
    ps_b, ps_c, ps_w = pack_per_board(ps_by_b)
    ci_b, ci_c, ci_w = pack_per_board(ci_by_b)

    # High-confidence base_legal cells on passing boards (zero-query original-move protection for f_+)
    conf_lists = [
        conf_legal[i].nonzero(as_tuple=False)[:, 0].tolist() if bool(base_ok0[i]) else []
        for i in range(n_all)
    ]
    cf_b, cf_c, cf_w = pack_per_board(conf_lists)

    return {
        "cl_b": cl_b, "cl_c": cl_c, "cl_w": cl_w,
        "ns_b": torch.tensor(ns_b, dtype=torch.long),
        "ns_c": torch.tensor(ns_c, dtype=torch.long),
        "ns_w": torch.tensor(ns_w, dtype=torch.float32),
        "ps_b": ps_b, "ps_c": ps_c, "ps_w": ps_w,
        "ci_b": ci_b, "ci_c": ci_c, "ci_w": ci_w,
        "cf_b": cf_b, "cf_c": cf_c, "cf_w": cf_w,
        "counts": {
            "CL": len(cl_b), "NS": len(ns_b), "PS": len(ps_b), "CI": len(ci_b), "conf_legal": len(cf_b),
        },
    }


def _weighted_mean(vals, weights):
    wsum = weights.sum().clamp(min=1e-8)
    return (vals * weights).sum() / wsum


def compute_half_loss(
    v_grid, empty_gpu, board_mask, pos_groups, neg_groups, beta=6.0, lam_range=4.0, lam_l2=0.02,
):
    """Class-balanced 1:1 loss for a single non-negative half f in [0, 1].

    Each group in `pos_groups` / `neg_groups` is `(b_idx, c_idx, w, group_weight)`.
    Non-empty groups within the positive (or negative) side are combined with their `group_weight`
    normalized to sum to 1.0, so positive and negative classes always carry equal 1:1 weight.
    """
    def side_loss(groups, is_pos):
        parts, gw_sum = [], 0.0
        for b_idx, c_idx, w, gw in groups:
            if len(b_idx) == 0:
                continue
            m = board_mask[b_idx]
            if not m.any():
                continue
            vv = v_grid[b_idx[m], c_idx[m]]
            ww = w[m]
            raw = (F.softplus(beta * (1.0 - vv)) / beta) if is_pos else vv.square()
            parts.append(gw * _weighted_mean(raw, ww))
            gw_sum += gw
        if gw_sum <= 0.0:
            return None
        return sum(parts) / gw_sum

    l_pos = side_loss(pos_groups, is_pos=True)
    l_neg = side_loss(neg_groups, is_pos=False)
    if l_pos is None:
        return None

    act = empty_gpu & board_mask[:, None]
    if act.any():
        va = v_grid[act]
        l_rng = lam_range * (F.relu(-va).square() + F.relu(va - 1.0).square()).mean()
        l_reg = lam_l2 * va.square().mean()
    else:
        l_rng = v_grid.new_zeros(())
        l_reg = v_grid.new_zeros(())

    total = l_pos + (l_neg if l_neg is not None else v_grid.new_zeros(())) + l_rng + l_reg
    return total


def fit_one_half(
    ctx, empty_all, pos_groups_cpu, neg_groups_cpu, fold_all, M=8,
    wds=(0.2, 0.5, 1.0), max_steps=300, eval_every=50, beta=6.0, k_r=4.0, seed_offset=0,
):
    """Fit ONE decoupled non-negative SwiGLU half `f in [0, 1]` with inner 5-fold CV over (wd, steps)."""
    n_pos_total = sum(len(g[0]) for g in pos_groups_cpu)
    if n_pos_total == 0:
        return None

    X_site = ctx["X_s_site"].cuda().float()
    N, C, D = X_site.shape
    scale = D ** 0.5
    empty_gpu = empty_all.cuda()
    idx_emp = empty_gpu.nonzero(as_tuple=False)
    emp_b, emp_c = idx_emp[:, 0], idx_emp[:, 1]
    Xn_emp = (X_site[emp_b, emp_c] / scale).detach()
    e_emp = (X_site[emp_b, emp_c] @ ctx["w_es"]).detach()
    fold_gpu = fold_all.cuda()

    pos_g = [(b.cuda(), c.cuda(), w.cuda(), gw) for b, c, w, gw in pos_groups_cpu]
    neg_g = [(b.cuda(), c.cuda(), w.cuda(), gw) for b, c, w, gw in neg_groups_cpu]

    def make_params(seed):
        torch.manual_seed(seed + seed_offset)
        return (
            nn.Parameter(torch.randn(M, D, device="cuda") * (1.0 / D ** 0.5)),
            nn.Parameter(torch.randn(M, device="cuda") * 0.2),
            nn.Parameter(torch.full((M,), -0.2, device="cuda")),
            nn.Parameter(torch.zeros(M, device="cuda")),
            nn.Parameter(torch.tensor(0.0, device="cuda")),
        )

    def forward_grid(params):
        v = _eval_ramps(Xn_emp, e_emp, *params, k_r)
        g = torch.zeros(N, C, device="cuda", dtype=v.dtype)
        g[emp_b, emp_c] = v
        return g

    def make_opt(params, wd):
        return torch.optim.AdamW([
            {"params": [params[0]], "weight_decay": wd},
            {"params": [params[3]], "weight_decay": 2e-2},
            {"params": [params[1], params[2], params[4]], "weight_decay": 1e-3},
        ], lr=1.5e-2)

    def train_one(tr_boards, wd, steps, seed):
        params = make_params(seed)
        opt = make_opt(params, wd)
        for _ in range(steps):
            vg = forward_grid(params)
            loss = compute_half_loss(vg, empty_gpu, tr_boards, pos_g, neg_g, beta=beta)
            if loss is None:
                return None
            opt.zero_grad()
            loss.backward()
            opt.step()
        return params

    best_cfg = None
    for wd in wds:
        step_losses = {s: 0.0 for s in range(eval_every, max_steps + 1, eval_every)}
        n_valid_f = 0
        for f in range(5):
            tr_b = fold_gpu != f
            te_b = fold_gpu == f
            if not te_b.any():
                continue
            # Ensure both train and test folds have positive targets for clean CV
            has_tr_pos = any(tr_b[b].any() for b, _, _, _ in pos_g if len(b) > 0)
            has_te_pos = any(te_b[b].any() for b, _, _, _ in pos_g if len(b) > 0)
            if not (has_tr_pos and has_te_pos):
                continue
            params = make_params(f)
            opt = make_opt(params, wd)
            for step in range(1, max_steps + 1):
                vg = forward_grid(params)
                loss = compute_half_loss(vg, empty_gpu, tr_b, pos_g, neg_g, beta=beta)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in step_losses:
                    with torch.no_grad():
                        lv = compute_half_loss(forward_grid(params), empty_gpu, te_b, pos_g, neg_g, beta=beta)
                        step_losses[step] += float(lv)
            n_valid_f += 1
        if n_valid_f == 0:
            continue
        for s, lv_sum in step_losses.items():
            lv_avg = lv_sum / n_valid_f
            if best_cfg is None or lv_avg < best_cfg[0]:
                best_cfg = (lv_avg, wd, s)

    if best_cfg is None:
        # Rare edge case (e.g. only 1 fold has a single positive example): use sensible middle default
        best_loss, wd_best, stp_best = float("inf"), 0.5, 150
    else:
        best_loss, wd_best, stp_best = best_cfg

    fold_gu = []
    for f in range(5):
        tr_b = fold_gpu != f
        p_f = train_one(tr_b, wd_best, stp_best, seed=f)
        if p_f is None:
            # Zero weights for this fold if training split had no positive targets
            n_n = 2 * M + 1
            fold_gu.append((torch.zeros(n_n, D), torch.zeros(n_n, D)))
        else:
            fold_gu.append(compile_nonlin_ramps(*p_f, ctx["w_es"], ctx["w_m"], scale, k_r))

    p_full = train_one(torch.ones(N, dtype=torch.bool, device="cuda"), wd_best, stp_best, seed=0)
    if p_full is None:
        return None
    with torch.no_grad():
        vf = forward_grid(p_full)[empty_gpu]
        v_min, v_max = float(vf.min()), float(vf.max())
    g_full, u_full = compile_nonlin_ramps(*p_full, ctx["w_es"], ctx["w_m"], scale, k_r)
    mf, mt, _, _ = measure_external_fire(ctx["held_nx_s"], g_full, u_full)
    return {
        "M": M,
        "g": g_full,
        "u": u_full,
        "fold_gu": fold_gu,
        "oof_loss": best_loss,
        "wd": wd_best,
        "steps": stp_best,
        "v_min": v_min,
        "v_max": v_max,
        "max_fire": mf,
        "max_task": mt,
    }


def fit_decoupled_halves(ctx, empty_all, exp, fold_all, M_neg=8, M_pos=8):
    """Fit `cand_neg` (veto) and `cand_pos` (enable) independently from the 2x2 experience."""
    neg_pos_g = [(exp["ns_b"], exp["ns_c"], exp["ns_w"], 1.0)]
    neg_neg_g = [
        (exp["cl_b"], exp["cl_c"], exp["cl_w"], 0.5),
        (exp["ps_b"], exp["ps_c"], exp["ps_w"], 0.5),
    ]
    cand_neg = (
        fit_one_half(ctx, empty_all, neg_pos_g, neg_neg_g, fold_all, M=M_neg, seed_offset=100)
        if M_neg > 0 and len(exp["ns_b"]) > 0
        else None
    )

    pos_pos_g = [(exp["ps_b"], exp["ps_c"], exp["ps_w"], 1.0)]
    pos_neg_g = [
        (exp["ci_b"], exp["ci_c"], exp["ci_w"], 0.5),
        (exp["cl_b"], exp["cl_c"], exp["cl_w"], 0.2),
        (exp["ns_b"], exp["ns_c"], exp["ns_w"], 0.2),
        (exp["cf_b"], exp["cf_c"], exp["cf_w"], 0.1),
    ]
    cand_pos = (
        fit_one_half(ctx, empty_all, pos_pos_g, pos_neg_g, fold_all, M=M_pos, seed_offset=200)
        if M_pos > 0 and len(exp["ps_b"]) > 0
        else None
    )
    return cand_neg, cand_pos


def make_decoupled_unit(name, ctx, cand_neg, cand_pos, c_neg, c_pos):
    """Assemble one fixed-depth SwiGLU unit writing (+c_pos * f_+ - c_neg * f_-) * u_site."""
    gs, us, ds = [], [], []
    n_pos_n, n_neg_n = 0, 0
    if cand_pos is not None and c_pos > 0:
        gp, up = cand_pos["g"], cand_pos["u"]
        n_pos_n = len(gp)
        gs.append(gp)
        us.append(up)
        ds.append((+c_pos * ctx["u_site"])[:, None].expand(-1, len(gp)).cpu())
    if cand_neg is not None and c_neg > 0:
        gn, un = cand_neg["g"], cand_neg["u"]
        n_neg_n = len(gn)
        gs.append(gn)
        us.append(un)
        ds.append((-c_neg * ctx["u_site"])[:, None].expand(-1, len(gn)).cpu())
    assert gs, "make_decoupled_unit called with both halves empty"
    if n_pos_n > 0 and n_neg_n > 0:
        tag = f"both-p{cand_pos['M']}-n{cand_neg['M']}"
    elif n_pos_n > 0:
        tag = f"pos-nl{cand_pos['M']}"
    else:
        tag = f"neg-nl{cand_neg['M']}"
    return {
        "name": name,
        "kind": "signed",
        "block": ctx["block"],
        "mode": f"18d-{tag}",
        "site_pos": list(ctx["site_pos"]),
        "prev": ctx["sharp_cpu"],
        "cur": (torch.cat(gs, 0), torch.cat(us, 0), torch.cat(ds, 1)),
        "avoid_dir": ctx["s_dir_cpu"],
        "c": float(max(c_neg, c_pos)),
        "c_neg": float(c_neg),
        "c_pos": float(c_pos),
        "n_pos_neurons": n_pos_n,
        "n_neg_neurons": n_neg_n,
    }


@torch.no_grad()
def eval_oof_decoupled(
    base_sd, base_cfg, base_units, ctx, cand_neg, cand_pos, xp_all, sts_all, fold_all, ans, G, rule,
    base_pass, refine_axes=True, mines_sets=None,
):
    """Evaluate 5 leak-free whole-game outer folds over (c_neg, c_pos) using pure 1-bit referee pass rate."""
    if cand_neg is None and cand_pos is None:
        return (0.0, 0.0), base_pass, {}

    n_all = len(xp_all)
    n_p = len(cand_pos["g"]) if cand_pos is not None else 0
    n_n = len(cand_neg["g"]) if cand_neg is not None else 0
    n_cur = n_p + n_n
    D = ctx["u_site"].size(0)
    dummy_cur = (torch.zeros(n_cur, D), torch.zeros(n_cur, D), torch.zeros(D, n_cur))
    placeholder = {
        "name": "_trial", "kind": "signed", "block": ctx["block"], "mode": "18d",
        "site_pos": ctx["site_pos"], "prev": ctx["sharp_cpu"], "cur": dummy_cur, "avoid_dir": ctx["s_dir_cpu"],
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
            if n_p > 0:
                gp, up = cand_pos["fold_gu"][f]
                mlp.w_gate.weight.data[s0 : s0 + n_p] = gp.cuda().to(dt)
                mlp.w_up.weight.data[s0 : s0 + n_p] = up.cuda().to(dt)
            if n_n > 0:
                gn, un = cand_neg["fold_gu"][f]
                mlp.w_gate.weight.data[s0 + n_p : s1] = gn.cuda().to(dt)
                mlp.w_up.weight.data[s0 + n_p : s1] = un.cuda().to(dt)
            xp_f = xp_all[idx_f]
            idx_list = idx_f.tolist()
            sts_f = [sts_all[i] for i in idx_list]
            ms_f = [mines_sets[i] for i in idx_list] if mines_sets is not None else None
            for cn, cp in new_pairs:
                if n_p > 0:
                    mlp.w_down.weight.data[:, s0 : s0 + n_p] = (+cp * u_gpu)[:, None].expand(-1, n_p)
                if n_n > 0:
                    mlp.w_down.weight.data[:, s0 + n_p : s1] = (-cn * u_gpu)[:, None].expand(-1, n_n)
                mv_f = greedy_move(m, xp_f, *ans)
                ok_by_pr[(cn, cp)][idx_f] = referee(G, sts_f, mv_f, rule, mines_sets=ms_f)
        for pr in new_pairs:
            cache_rates[pr] = ok_by_pr[pr].float().mean().item()

    def rank_key(pr):
        cn, cp = pr
        r = cache_rates[pr]
        n_halves = int(cn > 0) + int(cp > 0)
        return (round(r, 9), -n_halves, -(cn + cp))

    if n_p > 0 and n_n > 0:
        eval_pairs(C_PAIR_COARSE)
        best_pr = max(cache_rates, key=rank_key)
        if refine_axes:
            cn0, cp0 = best_pr
            extra = [(cn, cp0) for cn in C_NEG_GRID] + [(cn0, cp) for cp in C_POS_GRID]
            extra = [(cn, cp) for cn, cp in extra if cn > 0 or cp > 0]
            eval_pairs(extra)
            best_pr = max(cache_rates, key=rank_key)
    elif n_n > 0:
        eval_pairs([(cn, 0.0) for cn in C_NEG_GRID if cn > 0])
        best_pr = max(cache_rates, key=rank_key)
    else:
        eval_pairs([(0.0, cp) for cp in C_POS_GRID if cp > 0])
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
    ap.add_argument("--cal_games", type=int, default=10,
                    help="fallback normal base games for unsupervised bus calibration if --fit_games 0")
    ap.add_argument("--blocks", default="all", help="candidate blocks (default 'all' = 1..8)")
    ap.add_argument("--top_k", type=int, default=2, help="top-k blocks from R0 refined over active rounds")
    ap.add_argument("--max_rounds", type=int, default=3, help="active closed-loop rounds")
    ap.add_argument("--retry", type=int, default=16, help="round-0 backtrack tries on surprise positions")
    ap.add_argument("--curiosity", type=int, default=4,
                    help="base-illegal empty cells probed per passing board for positive surprise (0 disables)")
    ap.add_argument("--nonlin_M", type=int, default=8, help="ramps per half (0 disables upgrade from M=1)")
    ap.add_argument("--mines_referee", choices=("safe", "boom"), default="safe")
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

    fit_ord = game_slice(G, args.fit_start, args.fit_start + args.fit_games, args.n_val)[0] if args.fit_games else []
    n_ord = len(fit_ord)
    fit = list(fit_ord)
    for path in filter(None, args.items.split(",")):
        fit = fit + json.loads(Path(path).read_text())
    fold_all, n_games_actual = stratified_game_folds(G, fit, n_folds=5)
    sts_all = [G.state(it) for it in fit]
    xp_all = prompts(tok, fit)
    n_all, T = xp_all.shape
    empty_all = torch.stack([G.cells(st) for st in sts_all])
    is_cell_all = torch.zeros(n_all, T, dtype=torch.bool)
    is_cell_all[:, POS] = empty_all
    mines_sets = mines_sets_for_items(fit) if (args.game == "mines" and args.mines_referee == "boom") else None

    print(f"[18d] game={args.game} rule={args.rule} pos={n_all} (ord={n_ord}, games={n_games_actual}), "
          f"blocks={cand_blocks}, retry={args.retry}, curiosity={args.curiosity}, M={args.nonlin_M}", flush=True)

    # Step 1: Collect base activations, negative cache, UNSUPERVISED base bus u[b] & b_bus
    all_layers = list(range(0, n_layer - 1))
    m_base, _, _ = assemble_direct(base_sd, base_cfg, [])
    base_pass, base_mv0, base_ok0 = eval_referee_pass(m_base, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
    X_base, R_base = collect_layers(m_base, xp_all, all_layers, want_resid=True)
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    NX_base, NR_base, hit = load_or_build_base_neg_cache(args.ckpt, args.game, m_base, negs, nfit, all_layers)

    bus_blocks = sorted(set(range(1, n_layer - 1)) | set(cand_blocks))
    if n_ord > 0:
        lp_cal, _ = cell_scores(m_base, xp_all[:n_ord], *ans)
        lp_cal = lp_cal.cpu().float()
        R_cal = {b: R_base[b][:n_ord] for b in bus_blocks}
        empty_cal = empty_all[:n_ord]
    else:
        cal_items = game_slice(G, 0, args.cal_games, args.n_val)[0]
        sts_cal = [G.state(it) for it in cal_items]
        xp_cal = prompts(tok, cal_items)
        empty_cal = torch.stack([G.cells(st) for st in sts_cal])
        _, R_cal = collect_layers(m_base, xp_cal, bus_blocks, want_resid=True)
        lp_cal, _ = cell_scores(m_base, xp_cal, *ans)
        lp_cal = lp_cal.cpu().float()

    u_by_b, base_legal, base_illegal, conf_legal, _, bus_info = discover_base_bus(
        R_cal, lp_cal, empty_cal, bus_blocks, POS, R_base, empty_all,
    )
    print(f"[18d] unsupervised bus: b_bus={bus_info['b_bus']} (F={bus_info['fisher']}, thr={bus_info['thr_bus']}, "
          f"mu=[{bus_info['mu_lo']},{bus_info['mu_hi']}]), lp_thr={bus_info['thr_lp']} | "
          f"base_legal={int(base_legal.sum())}, base_illegal={int(base_illegal.sum())}, "
          f"conf_legal={int(conf_legal.sum())}", flush=True)

    pool0 = retry_pool(m_base, xp_all, sts_all, ans, G, args.rule, args.retry, mines_sets=mines_sets)
    cur0 = curiosity_probe_pool(
        sts_all, base_illegal, base_ok0, G, args.rule, K_cur=args.curiosity, seed=0, mines_sets=mines_sets,
    )
    gneg0 = {(i, int(base_mv0[i])) for i in range(n_all) if not bool(base_ok0[i]) and int(base_mv0[i]) >= 0}
    total_queries = len(pool0) + len(cur0)
    del m_base

    exp0 = build_2x2_experience(
        n_all, G.n_cells, empty_all, base_legal, conf_legal, base_mv0, base_ok0,
        pool0, greedy_neg=gneg0, curiosity_pool=cur0,
    )
    print(f"[18d] base_pass={base_pass:.3f} | 2x2 R0={exp0['counts']} | "
          f"r0_queries={total_queries} (retry={len(pool0)}, cur={len(cur0)}), "
          f"disk_cache={hit}, {time.time()-t0:.1f}s", flush=True)

    e_cache = {}
    ctxs = {}
    for b in cand_blocks:
        ctxs[b] = build_block_site_ctx(
            base_sd, base_cfg, [], b, POS, is_cell_all, u_by_b[b],
            xp_all, negs, nfit, tok, X_base, R_base, NX_base, NR_base, args, e_cache=e_cache,
        )

    # Step 2: Round-0 screening across all candidate blocks (M=1 per active half)
    r0_scores = []
    for b in cand_blocks:
        cn_cand, cp_cand = fit_decoupled_halves(ctxs[b], empty_all, exp0, fold_all, M_neg=1, M_pos=1)
        if cn_cand is None and cp_cand is None:
            continue
        (cn, cp), oof_p, _ = eval_oof_decoupled(
            base_sd, base_cfg, [], ctxs[b], cn_cand, cp_cand, xp_all, sts_all, fold_all, ans, G, args.rule,
            base_pass, refine_axes=False, mines_sets=mines_sets,
        )
        mf = max(cn_cand["max_fire"] if cn_cand else 0.0, cp_cand["max_fire"] if cp_cand else 0.0)
        print(f"  [18d-R0] b={b}: M=1 (c_neg={cn:g}, c_pos={cp:g}) 5-fold_OOF={oof_p:.3f} E[a^2]={mf:.2e}", flush=True)
        r0_scores.append((oof_p, -(int(cn > 0) + int(cp > 0)), -(cn + cp), b))

    r0_scores.sort(reverse=True)
    top_blocks = [b for _, _, _, b in r0_scores[: max(1, args.top_k)]]
    print(f"[18d] R0 top-{len(top_blocks)} blocks for active refinement: {top_blocks}", flush=True)

    # Step 3: Active closed-loop refinement on top-k blocks (decoupled M=1 vs M=nonlin_M per half)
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
                _, mv_r, ok_r = eval_referee_pass(m_r, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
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

            exp_r = build_2x2_experience(
                n_all, G.n_cells, empty_all, base_legal, conf_legal, base_mv0, base_ok0,
                pool_b, greedy_neg=gneg_b, curiosity_pool=cur0,
            )
            neg1, pos1 = fit_decoupled_halves(ctxs[b], empty_all, exp_r, fold_all, M_neg=1, M_pos=1)
            negM, posM = (
                fit_decoupled_halves(ctxs[b], empty_all, exp_r, fold_all, M_neg=args.nonlin_M, M_pos=args.nonlin_M)
                if args.nonlin_M > 1 else (None, None)
            )

            # Evaluate independent M combinations cleanly via outer 5-fold OOF pass rate
            combos = [("1/1", neg1, pos1)]
            if args.nonlin_M > 1:
                if negM is not None and posM is not None:
                    combos.extend([
                        (f"{args.nonlin_M}/1", negM, pos1),
                        (f"1/{args.nonlin_M}", neg1, posM),
                        (f"{args.nonlin_M}/{args.nonlin_M}", negM, posM),
                    ])
                elif negM is not None or posM is not None:
                    combos.append((f"{args.nonlin_M}/{args.nonlin_M}", negM, posM))

            best_r_tuple = None
            summary_parts = []
            for label, cn_c, cp_c in combos:
                if cn_c is None and cp_c is None:
                    continue
                (cn, cp), oof_c, _ = eval_oof_decoupled(
                    base_sd, base_cfg, [], ctxs[b], cn_c, cp_c, xp_all, sts_all, fold_all, ans, G, args.rule,
                    base_pass, refine_axes=True, mines_sets=mines_sets,
                )
                n_used = (
                    (len(cn_c["g"]) if (cn_c is not None and cn > 0) else 0)
                    + (len(cp_c["g"]) if (cp_c is not None and cp > 0) else 0)
                )
                summary_parts.append(f"{label}:({cn:g},{cp:g})={oof_c:.3f}")
                key_c = (round(oof_c, 9), -n_used, -(cn + cp))
                if best_r_tuple is None or key_c > best_r_tuple[:3]:
                    best_r_tuple = (*key_c, cn_c, cp_c, cn, cp, label)

            print(f"  [18d-b{b}-r{r}] 2x2={exp_r['counts']} | " + " | ".join(summary_parts), flush=True)
            if best_r_tuple is None:
                continue
            oof_best, _, _, cn_c, cp_c, cn, cp, label = best_r_tuple
            round_hist.append({
                "round": r, "counts": exp_r["counts"], "combo": label,
                "c_neg": cn, "c_pos": cp, "oof": oof_best,
            })
            if cn > 0 or cp > 0:
                u_r = make_decoupled_unit(f"{args.rule}-18d-b{b}", ctxs[b], cn_c, cp_c, cn, cp)
                cur_unit = u_r
                key_r = (round(oof_best, 9), -unit_neurons(u_r), -(cn + cp))
                if best_b is None or key_r > best_b[:3]:
                    best_b = (*key_r, u_r, cn_c, cp_c, exp_r["counts"])

        block_logs[b] = round_hist
        if best_b is not None:
            if best_overall is None or best_b[:3] > best_overall[:3]:
                best_overall = best_b

    units = [best_overall[3]] if best_overall is not None else []
    best_oof = best_overall[0] if best_overall is not None else base_pass
    best_neg_c = best_overall[4] if best_overall is not None else None
    best_pos_c = best_overall[5] if best_overall is not None else None
    best_counts = best_overall[6] if best_overall is not None else exp0["counts"]

    final_m, final_sd, final_cfg = assemble_direct(base_sd, base_cfg, units)
    final_pass, final_mv, final_ok = eval_referee_pass(
        final_m, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets,
    )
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
            "stage": "18d",
            "rule": args.rule,
            "fit_games": [args.fit_start, args.fit_start + args.fit_games],
            "items": args.items,
            "bus_info": bus_info,
            "blocks_tried": cand_blocks,
            "top_blocks": top_blocks,
            "unit_summary": [
                (u["name"], u["kind"], u["block"], u["mode"], unit_neurons(u), u["c_neg"], u["c_pos"])
                for u in units
            ],
            "total_neurons": n_tot,
            "queries": total_queries,
            "curiosity_queries": len(cur0),
            "exp_counts_r0": exp0["counts"],
            "exp_counts_best": best_counts,
            "base_pass": base_pass,
            "oof_pass": best_oof,
            "fit_pass": final_pass,
            "fit_anchor_changed": anc_changed,
            "neg_range": [best_neg_c["v_min"], best_neg_c["v_max"]] if best_neg_c else None,
            "pos_range": [best_pos_c["v_min"], best_pos_c["v_max"]] if best_pos_c else None,
            "max_fire": max(
                best_neg_c["max_fire"] if (best_neg_c and units and units[0]["c_neg"] > 0) else 0.0,
                best_pos_c["max_fire"] if (best_pos_c and units and units[0]["c_pos"] > 0) else 0.0,
            ),
            "block_logs": block_logs,
            "retry": args.retry,
            "curiosity": args.curiosity,
            "mines_referee": args.mines_referee,
            "elapsed_s": round(elapsed, 1),
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[18d] SAVED {args.out}: units={[(u['name'], u['block'], u['mode'], unit_neurons(u), u['c_neg'], u['c_pos']) for u in units]}, "
          f"total_neurons={n_tot}, OOF={best_oof:.3f}, fit_pass={final_pass:.3f}, "
          f"fit_anchor_changed={anc_changed:.3f}, queries={total_queries}, elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
