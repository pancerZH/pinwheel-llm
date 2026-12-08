"""Stage 16b (unified): adaptive single-layer / cross-layer growth + prune-grow-prune on 11d.

Unifies Stage 17's single-layer zero-offtarget triad and Stage 16a's cross-layer quiet-channel
sharpening into one automatic escalation hierarchy (4 neurons either way), serving as the
clean skeleton for Stage 16c:

  1. --neutral + binary veto readout: mask out cells/groups the base already treats as
     illegal/unsafe (neutral), fit binary veto (+1 veto, 0 keep).
  2. Unified single-layer -> cross-layer auto-escalation (zero manual switches, for both cell & group):
       - Compute unconstrained pure rule OOF baseline (auroc_free, bal_acc_free) in block B.
       - Tier 1 (single-layer, 4n in B, 0 in B-1): global constant w_c + closed oof/c window +
         adaptive negative margin (--tries "0.05:0,0.1:-1,0.2:-1") checked per external task.
         Stay single-layer iff max_fire <= --neg_budget AND accuracy drop vs free <= --acc_drop_tol.
       - Tier 2 (cross-layer, 2n in B-1 + 2n in B = 4n): triggered automatically when single-layer
         faces an isolation-vs-accuracy conflict. Sharpens the task/position indicator w_e0 in B-1
         into a quiet orthogonal channel s_dir (zero on all other tasks), reads back w_m in B, and
         fits an unconstrained pure binary veto readout w_z (output O(e*m) ~= 0 on all other tasks).
  3. Atomic units + anchored base bus u + prune-grow-prune continual switching:
       - Each logical unit stores its B-1 (`prev`) and B (`cur`) neurons together as one atomic
         object (so cross-layer pairs switch off/prune cleanly with zero orphaned neurons).
       - Pre-prune removes immediately harmful/obsolete units; post-prune (prune-grow-prune)
         catches partially-overlapping prior units (e.g. h -> two) that only become harmful once
         the new unit is installed.
"""

import argparse
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.interp.common import auroc, prompts
from pinwheel.interp.othello import NAMES
from pinwheel.model import GPT, GPTConfig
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
    rise_neurons,
    rule_set,
)
from grow_plant import (  # noqa: E402
    CANDIDATE_GROUPS,
    LAMS,
    cv_lines_fit,
    fit_e_with_stats,
    fit_one_const,
    game_slice,
    insert_empty_block,
    make_sharpen_unit,
    read_back,
)
from plant_games import GAMES, allowed  # noqa: E402

torch.set_num_threads(4)


def best_interval_weighted(s, y_w):
    """Maximum-subarray interval (t1, t2] over sorted scores s with signed float weights y_w."""
    order = np.argsort(s)
    v, ss = y_w[order], s[order]
    best, cur, i0, bi, bj = 0.0, 0.0, 0, 0, -1
    for i, x in enumerate(v):
        if cur <= 0.0:
            cur, i0 = 0.0, i
        cur += float(x)
        if cur > best:
            best, bi, bj = cur, i0, i
    if bj < 0:
        return -np.inf, np.inf, 0.0
    t1 = -np.inf if bi == 0 else float((ss[bi - 1] + ss[bi]) / 2)
    t2 = np.inf if bj == len(ss) - 1 else float((ss[bj] + ss[bj + 1]) / 2)
    return t1, t2, float(best)


def best_cutoff_weighted(s, y_w):
    """Best threshold t* maximizing sum(y_w[s > t*])."""
    if len(s) < 2:
        return 0.5, 0.0
    order = np.argsort(s)
    ss, ww = s[order], y_w[order]
    suf = np.cumsum(ww[::-1])[::-1]
    bi = int(np.argmax(suf[1:])) + 1
    return float(0.5 * (ss[bi - 1] + ss[bi])), float(suf[bi])


def solve_weighted(X, y, wt, lam=1e-4, chunk=50_000):
    """Weighted ridge without intercept in float64 on GPU."""
    wt = wt / wt.sum().clamp(min=1e-12)
    D = X.size(1)
    A = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    B = torch.zeros(D, dtype=torch.float64, device="cuda")
    for i in range(0, len(X), chunk):
        xc = X[i : i + chunk].cuda().double()
        wc = wt[i : i + chunk].cuda().double()
        yc = y[i : i + chunk].cuda().double()
        A += xc.T @ (xc * wc[:, None])
        B += xc.T @ (wc * yc)
    A += lam * A.diagonal().mean() * torch.eye(D, dtype=torch.float64, device="cuda")
    return torch.linalg.solve(A, B).float()


def fit_const_c(X, pos_mask, NX, nfit, n_neg_per_task=4000):
    """Global direction w_c near 1 everywhere, steadiest on target tokens (0.90 target, 0.05 other game, 0.05 ext)."""
    D = X.size(-1)
    Xt = X[pos_mask]
    Xo = X[~pos_mask]
    gen = torch.Generator().manual_seed(0)
    if len(Xo) > 20000:
        Xo = Xo[torch.randperm(len(Xo), generator=gen)[:20000]]
    ext_parts = []
    for k, v in NX.items():
        vf = v[: nfit[k]].reshape(-1, D)
        m = min(len(vf), n_neg_per_task)
        ext_parts.append(vf[torch.randperm(len(vf), generator=gen)[:m]])
    Xe = torch.cat(ext_parts)
    Xa = torch.cat([Xt, Xo, Xe])
    wt = torch.cat([
        torch.full((len(Xt),), 0.90 / max(1, len(Xt))),
        torch.full((len(Xo),), 0.05 / max(1, len(Xo))),
        torch.full((len(Xe),), 0.05 / max(1, len(Xe))),
    ])
    return solve_weighted(Xa, torch.ones(len(Xa)), wt, lam=1e-4)


def window_neurons(w_z, w_c, w_e, t1, h1, t2, h2, k_sharp):
    """4 SwiGLU neurons computing e * (rise(z/c, t1-h1, t1+h1) - rise(z/c, t2-h2, t2+h2))."""
    def pair(lo, hi, sign):
        k = k_sharp / max(hi - lo, 1e-4)
        gate = torch.stack([k * (w_z - lo * w_c), k * (w_z - hi * w_c)])
        up = sign * torch.stack([w_e, -w_e]) / (k * max(hi - lo, 1e-4))
        return gate, up

    g1, u1 = pair(t1 - h1, t1 + h1, 1.0)
    g2, u2 = pair(t2 - h2, t2 + h2, -1.0)
    return torch.cat([g1, g2], 0), torch.cat([u1, u2], 0)


def eval_act(X, gate, up):
    """Exact scalar write multiplier (before multiplying by -c u) for SwiGLU neurons on X (M, D)."""
    x = X.cuda().float()
    return (F.silu(x @ gate.cuda().T) * (x @ up.cuda().T)).sum(-1)


def measure_external_fire(held_nx, gate, up):
    """Per-task held-out write energy E[act^2] (second-order KL proxy) and hard-fire rate (|act|>0.25) on real tasks."""
    energies, hards = {}, {}
    for k, vk in held_nx.items():
        e_tot, h_tot = 0.0, 0.0
        for i in range(0, len(vk), 50_000):
            a = eval_act(vk[i : i + 50_000], gate, up)
            e_tot += (a * a).sum().item()
            h_tot += (a.abs() > 0.25).float().sum().item()
        n = max(1, len(vk))
        energies[k] = e_tot / n
        hards[k] = h_tot / n
    # Exclude synthetic text+ hard-negative probe (artificially injects cell symbol every 256 tokens) from real-task max
    real_keys = [k for k in energies if k != "text+"] or list(energies)
    max_task = max(real_keys, key=energies.get)
    max_hard_task = max(real_keys, key=hards.get)
    return energies[max_task], max_task, energies, hards[max_hard_task]


def fold_balanced_stats(X_active, y_bin, folds):
    """Precompute 5-fold balanced sufficient statistics (A_f, B_f, wt_act) on GPU float64."""
    D = X_active.size(-1)
    y_bin = y_bin.bool()
    n_pos, n_neg = int(y_bin.sum()), int((~y_bin).sum())
    wt_act = torch.where(y_bin, 0.5 / n_pos, 0.5 / n_neg)
    A_f = torch.zeros(5, D, D, dtype=torch.float64, device="cuda")
    B_f = torch.zeros(5, D, dtype=torch.float64, device="cuda")
    for f in range(5):
        idx = (folds == f).nonzero()[:, 0]
        if len(idx) == 0:
            continue
        xc = X_active[idx].cuda().double()
        wc = wt_act[idx].cuda().double()
        yc = y_bin[idx].cuda().double()
        A_f[f] = xc.T @ (xc * wc[:, None])
        B_f[f] = xc.T @ (wc * yc)
    return A_f, B_f, wt_act, n_pos, n_neg


def fit_pure_cutoff(X_active, y_bin, folds, scale_vec):
    """Unconstrained 5-fold CV balanced binary veto readout (+1 veto, 0 keep) with 1D cutoff on oof/scale."""
    D = X_active.size(-1)
    y_bin = y_bin.bool()
    n_pos, n_neg = int(y_bin.sum()), int((~y_bin).sum())
    if n_pos < 3 or n_neg < 3:
        return None
    A_f, B_f, wt_act, _, _ = fold_balanced_stats(X_active, y_bin, folds)
    A_tot, B_tot = A_f.sum(0), B_f.sum(0)
    sc = (X_active.cuda().float() @ scale_vec).clamp(min=0.3).cpu().numpy()
    y_np = y_bin.numpy()
    y_w = np.where(y_np, 1.0 / n_pos, -1.0 / n_neg)
    I_d = torch.eye(D, dtype=torch.float64, device="cuda")

    best = None
    for lam in LAMS:
        oof = torch.zeros(len(X_active))
        for f in range(5):
            te = folds == f
            if not te.any():
                continue
            w_rem = max(1e-6, float(1.0 - wt_act[te].sum()))
            A_tr = (1.0 / w_rem) * (A_tot - A_f[f])
            B_tr = (1.0 / w_rem) * (B_tot - B_f[f])
            w = torch.linalg.solve(A_tr + lam * A_tr.diagonal().mean() * I_d, B_tr).float()
            oof[te] = (X_active[te].cuda().float() @ w).cpu()
        q = oof.numpy() / sc
        t_star, net = best_cutoff_weighted(q, y_w)
        auc = auroc(torch.from_numpy(q), y_bin)
        if best is None or (net, auc) > (best[0], best[1]):
            best = (net, auc, lam, t_star, q)

    net, auc, lam, t_star, q = best
    w_z = torch.linalg.solve(A_tot + lam * A_tot.diagonal().mean() * I_d, B_tot).float()
    pred = q > t_star
    tpr = float(pred[y_np].mean())
    fpr = float(pred[~y_np].mean())
    bal_acc = 0.5 * (tpr + (1.0 - fpr))
    return {"w_z": w_z, "lam": lam, "t_star": t_star, "auroc": auc, "bal_acc": bal_acc, "tpr": tpr, "fpr": fpr}


def fit_single_window(X_active, y_bin, folds, w_c, w_e, X_oth_game, NX, nfit, tries, neg_budget, k_sharp, label):
    """Tier 1: single-layer binary veto window (4 neurons in B, 0 in B-1) with per-task adaptive margin."""
    D = X_active.size(-1)
    y_bin = y_bin.bool()
    n_pos, n_neg = int(y_bin.sum()), int((~y_bin).sum())
    if n_pos < 3 or n_neg < 3:
        return None

    A_f, B_f, wt_act, _, _ = fold_balanced_stats(X_active, y_bin, folds)
    A_tot, B_tot = A_f.sum(0), B_f.sum(0)

    gen = torch.Generator().manual_seed(1)
    n_per_task = 6000
    ext_A = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    ext_sum = torch.zeros(D, dtype=torch.float64, device="cuda")
    n_tasks = len(NX)
    for k, v in NX.items():
        vf = v[: nfit[k]].reshape(-1, D)
        m = min(len(vf), n_per_task)
        xs = vf[torch.randperm(len(vf), generator=gen)[:m]].cuda().double()
        w_t = (1.0 / n_tasks) / max(1, m)
        ext_A += w_t * (xs.T @ xs)
        ext_sum += w_t * xs.sum(0)

    m_oth = min(len(X_oth_game), 10000)
    xo = X_oth_game[torch.randperm(len(X_oth_game), generator=gen)[:m_oth]].cuda().double()
    oth_A = (1.0 / max(1, m_oth)) * (xo.T @ xo)

    held_nx = {k: v[nfit[k] :].reshape(-1, D).cuda().float() for k, v in NX.items()}
    c_act = (X_active.cuda().float() @ w_c).cpu().numpy()
    y_np = y_bin.numpy()
    y_w = np.where(y_np, 1.0 / n_pos, -1.0 / n_neg)
    I_d = torch.eye(D, dtype=torch.float64, device="cuda")

    chosen = None
    for neg_share, neg_y in tries:
        A_n = neg_share * (0.8 * ext_A + 0.2 * oth_A)
        B_n = neg_share * (0.8 * neg_y * ext_sum)

        best = None
        for lam in LAMS:
            oof = torch.zeros(len(X_active))
            for f in range(5):
                te = folds == f
                if not te.any():
                    continue
                w_rem = max(1e-6, float(1.0 - wt_act[te].sum()))
                A_tr = ((1.0 - neg_share) / w_rem) * (A_tot - A_f[f]) + A_n
                B_tr = ((1.0 - neg_share) / w_rem) * (B_tot - B_f[f]) + B_n
                w = torch.linalg.solve(A_tr + lam * A_tr.diagonal().mean() * I_d, B_tr).float()
                oof[te] = (X_active[te].cuda().float() @ w).cpu()
            s_ratio = oof.numpy() / np.clip(c_act, 0.3, None)
            t1, t2, net = best_interval_weighted(s_ratio, y_w)
            auc = auroc(torch.from_numpy(s_ratio), y_bin)
            if best is None or (net, auc) > (best[0], best[1]):
                best = (net, auc, lam, t1, t2, s_ratio)

        net, auc, lam, t1, t2, s_ratio = best
        A_full = (1.0 - neg_share) * A_tot + A_n
        B_full = (1.0 - neg_share) * B_tot + B_n
        w_z = torch.linalg.solve(A_full + lam * A_full.diagonal().mean() * I_d, B_full).float()

        inside = (s_ratio > t1) & (s_ratio <= t2)
        tgt = s_ratio[inside & y_np] if (inside & y_np).any() else s_ratio[y_np]
        span = float(tgt.max() - tgt.min() + 1e-4)
        t1_c = t1 if np.isfinite(t1) else float(tgt.min() - span)
        t2_c = t2 if np.isfinite(t2) else float(tgt.max() + span)
        sd = max(float(s_ratio[y_np].std()), 1e-4)
        h1 = max(0.35 * (float(np.quantile(tgt, 0.05)) - t1_c), 1e-3 * sd)
        h2 = max(0.35 * (t2_c - float(np.quantile(tgt, 0.95))), 1e-3 * sd)

        gate, up = window_neurons(w_z, w_c, w_e, t1_c, h1, t2_c, h2, k_sharp)
        max_fire, max_task, fires, max_hard = measure_external_fire(held_nx, gate, up)
        tpr = float(inside[y_np].mean())
        fpr = float(inside[~y_np].mean())
        bal_acc = 0.5 * (tpr + (1.0 - fpr))
        chosen = {
            "mode": "single", "prev": None, "gate": gate.cpu(), "up": up.cpu(), "avoid_dir": None,
            "lam": lam, "auroc": auc, "bal_acc": bal_acc, "tpr": tpr, "fpr": fpr,
            "interval": [t1_c, t2_c], "tier": [neg_share, neg_y],
            "max_fire": max_fire, "max_hard": max_hard, "max_task": max_task, "fires": fires,
        }
        print(f"  [{label}/single] tier ({neg_share:g},{neg_y:g}): lam={lam:g}, auroc={auc:.4f}, bal_acc={bal_acc:.4f} "
              f"(tpr={tpr:.3f}, fpr={fpr:.3f}), win=[{t1_c:.3f},{t2_c:.3f}], E[a^2]={max_fire:.2e} hard={max_hard:.2e} ({max_task})",
              flush=True)
        if max_fire <= neg_budget and max_hard <= 5 * neg_budget:
            break
    return chosen


def unit_neurons(u):
    return (len(u["prev"][0]) if u["prev"] is not None else 0) + (len(u["cur"][0]) if u["cur"] is not None else 0)


def prev_shell(units):
    """Keep only the B-1 (`prev`) tensors of existing units for collecting block-B activations."""
    return [{"prev": u["prev"], "cur": None} for u in units if u["prev"] is not None]


def assemble_from_units(base_sd, base_cfg, block, units):
    """Assemble model from base weights + atomic unit dicts. If units is empty, returns bit-for-bit base."""
    if not units:
        sd = {k: v.clone() for k, v in base_sd.items()}
        cfg = copy.deepcopy(base_cfg)
        m = GPT(GPTConfig(**cfg)).cuda()
        m.load_state_dict(sd)
        return m.eval(), sd, cfg

    ins_sd, ins_cfg = insert_empty_block(base_sd, base_cfg, block)
    prev_t = [u["prev"] for u in units if u.get("prev") is not None]
    cur_t = [u["cur"] for u in units if u.get("cur") is not None]
    n_prev = sum(len(g) for g, _, _ in prev_t)
    n_cur = sum(len(g) for g, _, _ in cur_t)
    extra = max(n_prev, n_cur)
    d_ff = ins_cfg["d_ff"]
    dt = ins_sd["blocks.0.mlp.w_gate.weight"].dtype
    sd = {}
    for k, v in ins_sd.items():
        if extra and k.endswith(("mlp.w_gate.weight", "mlp.w_up.weight")):
            sd[k] = torch.cat([v, v.new_zeros(extra, v.size(1))])
        elif extra and k.endswith("mlp.w_down.weight"):
            sd[k] = torch.cat([v, v.new_zeros(v.size(0), extra)], 1)
        else:
            sd[k] = v.clone()

    def write_group(b, tlist):
        slot = 0
        p = f"blocks.{b}.mlp."
        for g, u, d in tlist:
            m = len(g)
            sd[p + "w_gate.weight"][d_ff + slot : d_ff + slot + m] = g.cpu().to(dt)
            sd[p + "w_up.weight"][d_ff + slot : d_ff + slot + m] = u.cpu().to(dt)
            sd[p + "w_down.weight"][:, d_ff + slot : d_ff + slot + m] = d.cpu().to(dt)
            slot += m

    if prev_t:
        write_group(block - 1, prev_t)
    if cur_t:
        write_group(block, cur_t)
    cfg = {**ins_cfg, "d_ff": d_ff + extra}
    m = GPT(GPTConfig(**cfg)).cuda()
    m.load_state_dict(sd)
    return m.eval(), sd, cfg


def assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, ulist):
    """Assemble with ulist if non-empty, else an empty-inserted-block model (identity with block at index `block`)."""
    if ulist:
        m, _, _ = assemble_from_units(base_sd, base_cfg, block, ulist)
        return m
    m = GPT(GPTConfig(**ins_cfg0)).cuda()
    m.load_state_dict(ins_sd0)
    return m.eval()


def fit_unified_unit(
    base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_base, avoid_dirs,
    X0, R0, NX0, w_b0, xp_fit, negs, nfit, tok,
    X_cur, NX_cur, is_target, pos_idx, active_mask, y_bin, folds_act,
    tries, args, label,
):
    """Unified single-layer -> cross-layer auto-escalation for one 4-neuron binary veto unit.

    1. Fit unconstrained pure rule OOF baseline (free) in B.
    2. Try Tier 1 single-layer (4n in B, 0 in B-1) with adaptive negative margin.
       Stay single-layer iff max_fire <= neg_budget AND drop vs free <= acc_drop_tol.
    3. Otherwise escalate to Tier 2 cross-layer (2n B-1 sharpen w_e0 -> quiet s_dir, 2n B pure w_z * w_m)
       and pick whichever achieves cleaner isolation / higher balanced accuracy.
    """
    X_act = X_cur[:, pos_idx][active_mask]
    w_c = fit_const_c(X_cur, is_target, NX_cur, nfit)
    w_e, _, _, _, _, _ = fit_e_with_stats(
        X_cur, is_target, NX_cur, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
    )
    free = fit_pure_cutoff(X_act, y_bin, folds_act, w_c)
    if free is None:
        return None
    print(f"  [{label}/free] unconstrained OOF: lam={free['lam']:g}, auroc={free['auroc']:.4f}, "
          f"bal_acc={free['bal_acc']:.4f} (tpr={free['tpr']:.3f}, fpr={free['fpr']:.3f})", flush=True)

    single = fit_single_window(
        X_act, y_bin, folds_act, w_c, w_e, X_cur[~is_target],
        NX_cur, nfit, tries, args.neg_budget, args.k_win, label,
    )
    if single is None:
        return None

    drop_acc = free["bal_acc"] - single["bal_acc"]
    drop_auc = free["auroc"] - single["auroc"]
    single_ok = (
        single["max_fire"] <= args.neg_budget
        and single["max_hard"] <= 5 * args.neg_budget
        and drop_acc <= args.acc_drop_tol
        and drop_auc <= args.auc_drop_tol
    )
    if (single_ok and args.force_mode != "cross") or args.force_mode == "single":
        print(f"  [{label}] -> STAY single-layer (4n in B, 0 in B-1; E[a^2]={single['max_fire']:.2e}, "
              f"hard={single['max_hard']:.2e}, drop_acc={drop_acc:+.4f})", flush=True)
        return single

    # ---- Escalate to Tier 2: cross-layer sharpened mask (2n in B-1 + 2n in B = 4n) ----
    reason = []
    if single["max_fire"] > args.neg_budget or single["max_hard"] > 5 * args.neg_budget:
        reason.append(f"E[a^2]={single['max_fire']:.2e}/hard={single['max_hard']:.2e}")
    if drop_acc > args.acc_drop_tol:
        reason.append(f"drop_acc={drop_acc:+.4f}>{args.acc_drop_tol:g}")
    if drop_auc > args.auc_drop_tol:
        reason.append(f"drop_auc={drop_auc:+.4f}>{args.auc_drop_tol:g}")
    print(f"  [{label}] single conflict ({', '.join(reason)}) -> TRY cross-layer (2n B-1 + 2n B)", flush=True)

    w_e0, NX0v, _, _, _, _ = fit_e_with_stats(
        X0, is_target, NX0, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
    )
    m_pre = assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_base)
    _, Rb = collect(m_pre, xp_fit, block)
    mub = mean_res(Rb)
    sets = [(R0, None), (Rb, mub)] + [(collect(m_pre, v[: nfit[k]], block)[1], mub) for k, v in negs.items()]
    del m_pre, Rb

    avoid_gpu = [d.cuda() for d in avoid_dirs if d is not None]
    s_dir, sd_s, _ = quiet(sets, avoid_gpu)
    sharp_tup, F0, edges_s = make_sharpen_unit(
        X0, NX0v, w_b0, w_e0, is_target, s_dir, sd_s, args.alpha, (0.5, 0.7), args.sharpen_k
    )
    sharp_cpu = tuple(t.cpu() for t in sharp_tup)

    m_s, _, _ = assemble_from_units(base_sd, base_cfg, block, prev_base + [{"prev": sharp_cpu, "cur": None}])
    X_s, _ = collect(m_s, xp_fit, block)
    NX_s = {k: collect(m_s, v, block)[0] for k, v in negs.items()}
    del m_s

    w_es, _, _, _, _, _ = fit_e_with_stats(
        X_s, is_target, NX_s, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
    )
    w_bb = fit_one_const(X_s, NX_s, nfit)
    w_m = read_back(X_s, F0, s_dir, w_bb, ins_sd0[f"blocks.{block}.mlp_norm.weight"])
    pure_s = fit_pure_cutoff(X_s[:, pos_idx][active_mask], y_bin, folds_act, w_es)
    if pure_s is None:
        return single

    lo, hi = pure_s["t_star"] - 0.10, pure_s["t_star"] + 0.10
    gate_c, up_c = rise_neurons(w_es, pure_s["w_z"], lo, hi, args.k, w_m)
    held_nx_s = {k: v[nfit[k] :].reshape(-1, X_s.size(-1)).cuda().float() for k, v in NX_s.items()}
    max_fire_s, max_task_s, fires_s, max_hard_s = measure_external_fire(held_nx_s, gate_c, up_c)
    cross = {
        "mode": "cross", "prev": sharp_cpu, "gate": gate_c.cpu(), "up": up_c.cpu(), "avoid_dir": s_dir.cpu(),
        "lam": pure_s["lam"], "auroc": pure_s["auroc"], "bal_acc": pure_s["bal_acc"],
        "tpr": pure_s["tpr"], "fpr": pure_s["fpr"],
        "interval": [lo, hi], "tier": ["cross", edges_s],
        "max_fire": max_fire_s, "max_hard": max_hard_s, "max_task": max_task_s, "fires": fires_s,
    }
    print(f"  [{label}/cross] pure OOF: lam={cross['lam']:g}, auroc={cross['auroc']:.4f}, "
          f"bal_acc={cross['bal_acc']:.4f} (tpr={cross['tpr']:.3f}, fpr={cross['fpr']:.3f}), "
          f"edges=[{lo:.3f},{hi:.3f}], E[a^2]={max_fire_s:.2e} hard={max_hard_s:.2e} ({max_task_s})", flush=True)

    # Pick cross if it improves accuracy while staying clean on real tasks, OR fixes single fire violation
    cross_clean = max_fire_s <= max(args.neg_budget * 2, single["max_fire"] * 2) and max_hard_s <= 5 * args.neg_budget
    better = (
        args.force_mode == "cross"
        or ((single["max_fire"] > args.neg_budget or single["max_hard"] > 5 * args.neg_budget)
            and max_fire_s < single["max_fire"] and max_hard_s <= single["max_hard"])
        or (cross["bal_acc"] > single["bal_acc"] + 0.005 and cross_clean)
    )
    if better:
        print(f"  [{label}] -> ESCALATE cross-layer (2n B-1 + 2n B; bal_acc {single['bal_acc']:.4f}->{cross['bal_acc']:.4f}, "
              f"E[a^2] {single['max_fire']:.2e}->{max_fire_s:.2e})", flush=True)
        return cross
    print(f"  [{label}] -> KEEP single-layer (cross did not improve)", flush=True)
    return single


def make_eval_data(G, tok, items, rule, n_max=500):
    """Positions for rule mass evaluation; supports rule=='normal' (all favoured cells allowed)."""
    if rule != "normal":
        return rule_set(G, tok, items, rule, n_max=n_max)
    sts = [G.state(it) for it in items]
    fav = torch.stack([G.favoured(st) for st in sts])
    keep = fav.any(1).nonzero()[:, 0].tolist()
    keep = keep[:: -(-len(keep) // n_max)]
    sts = [sts[i] for i in keep]
    cells = torch.stack([G.cells(st) for st in sts])
    f = fav[keep]
    return SimpleNamespace(x=prompts(tok, [items[i] for i in keep]), allowed=f, cells=cells,
                           veto=torch.zeros_like(cells), favoured=f, answer=G.answer(tok), pos=G.pos)


def parse_tries(s):
    out = []
    for part in s.split(","):
        w, y = part.strip().split(":")
        out.append((float(w), float(y)))
    return out


def prune_pass(base_sd, base_cfg, block, units, data_rule, cur_mass, cur_greedy, prune_tol, tag, eligible_ids=None):
    """Atomic unit pruning pass (non-lines first, then lines). Returns (kept, mass, greedy, dropped_any)."""
    kept = list(units)
    dropped_any = False
    for pass_lines in (False, True):
        for idx in reversed(range(len(kept))):
            u = kept[idx]
            if (u["kind"] == "lines") != pass_lines:
                continue
            if eligible_ids is not None and id(u) not in eligible_ids:
                continue
            trial = kept[:idx] + kept[idx + 1 :]
            m_tr, _, _ = assemble_from_units(base_sd, base_cfg, block, trial)
            m_val, g_val = mass(m_tr, data_rule)
            del m_tr
            drop = (m_val >= cur_mass - prune_tol) and (g_val >= cur_greedy - prune_tol)
            print(f"  [{tag}] test off {u['name']} ({u['mode']}, {unit_neurons(u)}n): "
                  f"mass {cur_mass:.3f} -> {m_val:.3f}, greedy {cur_greedy:.3f} -> {g_val:.3f} "
                  f"-> {'PRUNE' if drop else 'KEEP'}", flush=True)
            if drop:
                kept = trial
                cur_mass, cur_greedy = m_val, g_val
                dropped_any = True
    return kept, cur_mass, cur_greedy, dropped_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="base 11d checkpoint OR a previously grown 16b checkpoint")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="two", help="game rule name, or 'normal' (return to base rule)")
    ap.add_argument("--fit_games", type=int, default=10)
    ap.add_argument("--fit_start", type=int, default=0, help="fit on games [fit_start, fit_start + fit_games)")
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--prune", type=int, default=1, help="1: prune-grow-prune (default); 0: pure append")
    ap.add_argument("--prune_tol", type=float, default=0.005)
    ap.add_argument("--tries", default="0.05:0,0.1:-1,0.2:-1")
    ap.add_argument("--neg_budget", type=float, default=1e-4)
    ap.add_argument("--acc_drop_tol", type=float, default=0.01)
    ap.add_argument("--auc_drop_tol", type=float, default=0.005)
    ap.add_argument("--force_mode", choices=("auto", "single", "cross"), default="auto")
    ap.add_argument("--lines_auroc_tol", type=float, default=0.005)
    ap.add_argument("--lines_acc_tol", type=float, default=0.01)
    ap.add_argument("--group_tol", type=float, default=0.02)
    ap.add_argument("--negatives", type=int, default=300)
    ap.add_argument("--plus", type=int, default=1000)
    ap.add_argument("--cell_share", type=float, default=0.65)
    ap.add_argument("--mine", type=float, default=10.0)
    ap.add_argument("--mine_at", type=float, default=0.35)
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--k_win", type=float, default=20.0)
    ap.add_argument("--sharpen_k", type=float, default=30.0)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    in_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    G = GAMES[args.game]
    tries = parse_tries(args.tries)

    prior = in_ck.get("grow16b")
    if prior is not None:
        base_path = prior["base_ckpt"]
        base_ck = torch.load(base_path, map_location="cpu", weights_only=True)
        base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
        block = prior["block"]
        units = copy.deepcopy(prior["units"])
        u_cell_fixed = prior["u_cell"].cuda() if prior["u_cell"] is not None else None
        u_grp_fixed = prior["u_group"].cuda() if prior["u_group"] is not None else None
        history = list(prior["history"])
        print(f"[16b] continuing from {args.ckpt} (base={base_path}, block={block}, "
              f"prior_units={[(u['name'], u['mode']) for u in units]})", flush=True)
    else:
        base_path = args.ckpt
        base_ck = in_ck
        base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
        block = None
        units = []
        u_cell_fixed = None
        u_grp_fixed = None
        history = []

    tok = load_tokenizer(Path(base_ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    fit, _ = game_slice(G, args.fit_start, args.fit_start + args.fit_games, args.n_val)
    print(f"[16b] game={args.game} rule={args.rule} fit_games={args.fit_start}-{args.fit_start + args.fit_games} "
          f"({len(fit)} positions), "
          f"prune={args.prune}, mode={args.force_mode}", flush=True)

    data_rule = make_eval_data(G, tok, fit, args.rule)
    if block is None:
        if args.rule == "normal":
            block = 4 if args.game == "othello" else 5
        else:
            m0, _, _ = assemble_from_units(base_sd, base_cfg, 0, [])
            block, _ = locate(G, m0, tok, fit, args.rule)
            del m0

    # ---- Step 1: Pre-growth atomic prune ----
    m_cur, _, _ = assemble_from_units(base_sd, base_cfg, block, units)
    cur_mass, cur_greedy = mass(m_cur, data_rule)
    del m_cur
    print(f"[16b] before prune: units={[(u['name'], u['mode']) for u in units]} "
          f"({sum(unit_neurons(u) for u in units)} neurons), rule mass={cur_mass:.3f} / greedy={cur_greedy:.3f}",
          flush=True)

    if args.prune and units:
        units, cur_mass, cur_greedy, _ = prune_pass(
            base_sd, base_cfg, block, units, data_rule, cur_mass, cur_greedy, args.prune_tol, "prune"
        )
        print(f"[16b] after prune: units={[(u['name'], u['mode']) for u in units]} "
              f"({sum(unit_neurons(u) for u in units)} neurons), rule mass={cur_mass:.3f} / greedy={cur_greedy:.3f}",
              flush=True)
    n_prior_kept = len(units)

    # ---- Step 2: Returning to normal rule ----
    if args.rule == "normal":
        final_m, final_sd, final_cfg = assemble_from_units(base_sd, base_cfg, block, units)
        del final_m
        n_tot = sum(unit_neurons(u) for u in units)
        out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
        out_ck["grow16b"] = {
            "base_ckpt": base_path, "game": args.game, "block": block, "units": units,
            "u_cell": u_cell_fixed.cpu() if u_cell_fixed is not None else None,
            "u_group": u_grp_fixed.cpu() if u_grp_fixed is not None else None,
            "history": history + [{"rule": "normal", "prune": bool(args.prune), "neurons": n_tot,
                                   "mass": cur_mass, "greedy": cur_greedy}],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_ck, args.out)
        print(f"[16b] SAVED {args.out}: normal rule, total_neurons={n_tot}, mass={cur_mass:.3f} / greedy={cur_greedy:.3f}",
              flush=True)
        return

    # ---- Step 3: Ordinary-game data, anchored base bus u, and invariant B-1 activations ----
    lines, _ = G.rules[args.rule]
    sts_fit = [G.state(it) for it in fit]
    xp_fit = prompts(tok, fit)
    n, T = xp_fit.shape
    POS = G.pos
    empty = torch.stack([G.cells(st) for st in sts_fit])
    legal = torch.stack([G.favoured(st) for st in sts_fit])
    ok = torch.stack([allowed(G, st, args.rule) for st in sts_fit])
    is_cell = torch.zeros(n, T, dtype=torch.bool)
    is_cell[:, POS] = empty
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    fold_pos = torch.arange(n) * 5 // n

    ins_sd0, ins_cfg0 = insert_empty_block(base_sd, base_cfg, block)
    if u_cell_fixed is None or (args.game in CANDIDATE_GROUPS and u_grp_fixed is None):
        m_e0 = GPT(GPTConfig(**ins_cfg0)).cuda()
        m_e0.load_state_dict(ins_sd0)
        _, R_base = collect(m_e0.eval(), xp_fit, block)
        del m_e0
        if u_cell_fixed is None:
            Rf = R_base[:, POS].float()
            u_cell_fixed = (Rf[legal].mean(0) - Rf[empty & ~legal].mean(0)).cuda()
        if args.game in CANDIDATE_GROUPS and u_grp_fixed is None:
            P_g, members = CANDIDATE_GROUPS[args.game]
            mem = torch.tensor(members)
            has_g = legal[:, mem].any(-1)
            Rg = R_base[:, P_g].float()
            u_grp_fixed = (Rg[has_g].mean(0) - Rg[~has_g].mean(0)).cuda()
        del R_base

    if units:
        m_diag, _, _ = assemble_from_units(base_sd, base_cfg, block, units)
        _, R_diag = collect(m_diag, xp_fit, block)
        del m_diag
        Rd = R_diag[:, POS].float()
        u_re = (Rd[legal].mean(0) - Rd[empty & ~legal].mean(0)).cuda()
        cos_u = F.cosine_similarity(u_cell_fixed[None], u_re[None]).item()
        ratio_u = (u_re.norm() / u_cell_fixed.norm()).item()
        print(f"[16b] diagnostic u drift if recomputed: len_ratio={ratio_u:.3f}, cos={cos_u:.4f} (using anchored base u)",
              flush=True)
        del R_diag

    # Collect B-1 activations once (invariant to anything grown in B-1 or B)
    b_prev = block - 1
    m_b0 = GPT(GPTConfig(**ins_cfg0)).cuda()
    m_b0.load_state_dict(ins_sd0)
    X0, R0 = collect(m_b0.eval(), xp_fit, b_prev)
    NX0 = {k: collect(m_b0, v, b_prev)[0] for k, v in negs.items()}
    del m_b0
    w_b0 = fit_one_const(X0, NX0, nfit)

    # ---- Step 4: Unified cell unit (0-line first, then optional +lines) ----
    active_mask = legal
    y_veto = (legal & ~ok)[active_mask]
    folds_act = fold_pos[:, None].expand(n, empty.size(1))[active_mask]

    prev_base = prev_shell(units)
    avoid_base = [u.get("avoid_dir") for u in units if u.get("avoid_dir") is not None]
    m_pre = assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_base)
    X_cur, _ = collect(m_pre, xp_fit, block)
    NX_cur = {k: collect(m_pre, v, block)[0] for k, v in negs.items()}
    del m_pre

    cell_0 = fit_unified_unit(
        base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_base, avoid_base,
        X0, R0, NX0, w_b0, xp_fit, negs, nfit, tok,
        X_cur, NX_cur, is_cell, POS, active_mask, y_veto, folds_act,
        tries, args, "cell-0line",
    )

    best_cell = cell_0
    added_lines_unit = None

    if cell_0 is not None and (cell_0["auroc"] < 0.995 or cell_0["bal_acc"] < 0.98):
        w_e1, _, _, _, _, _ = fit_e_with_stats(
            X0, is_cell, NX0, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
        )
        Y8 = torch.stack([G.parts(st).float() for st in sts_fit])
        fe_all = fold_pos[:, None].expand(n, empty.size(1))[empty]
        W_l, _, _, _ = cv_lines_fit(X0[:, POS][empty], Y8[empty], fe_all, w_e1, args.k)
        r_dir, sd_r, _ = quiet([(R0, None)], [d.cuda() for d in avoid_base])
        alpha_r = args.alpha * max(sd_r, 1e-3)
        g_l = torch.cat([neurons(w_e1, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1)[0] for d in lines], 0)
        u_l = torch.cat([neurons(w_e1, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1)[1] for d in lines], 0)
        d_l = (alpha_r * r_dir)[:, None].expand(-1, 2 * len(lines))
        lines_cand = {
            "name": f"{args.rule}-lines", "kind": "lines", "mode": "lines",
            "prev": (g_l.cpu(), u_l.cpu(), d_l.cpu()), "cur": None, "avoid_dir": r_dir.cpu(),
        }

        prev_try = prev_base + [{"prev": lines_cand["prev"], "cur": None}]
        m_try, _, _ = assemble_from_units(base_sd, base_cfg, block, prev_try)
        X_try, _ = collect(m_try, xp_fit, block)
        NX_try = {k: collect(m_try, v, block)[0] for k, v in negs.items()}
        del m_try

        cell_1 = fit_unified_unit(
            base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_try, avoid_base + [r_dir.cpu()],
            X0, R0, NX0, w_b0, xp_fit, negs, nfit, tok,
            X_try, NX_try, is_cell, POS, active_mask, y_veto, folds_act,
            tries, args, "cell+lines",
        )
        del X_try, NX_try
        gain_auc = cell_1["auroc"] - cell_0["auroc"]
        gain_acc = cell_1["bal_acc"] - cell_0["bal_acc"]
        print(f"[16b] lines comparison: auroc {cell_0['auroc']:.4f}->{cell_1['auroc']:.4f} ({gain_auc:+.4f}), "
              f"bal_acc {cell_0['bal_acc']:.4f}->{cell_1['bal_acc']:.4f} ({gain_acc:+.4f})", flush=True)
        if gain_auc >= args.lines_auroc_tol or gain_acc >= args.lines_acc_tol:
            best_cell, added_lines_unit = cell_1, lines_cand
            print(f"[16b] -> KEEP lines (+{2 * len(lines)} neurons in B-1)", flush=True)
        else:
            print("[16b] -> REJECT lines (0 neurons in B-1)", flush=True)
    else:
        print("[16b] -> SKIP lines (0-line already near-perfect, 0 line neurons in B-1)", flush=True)
    del X_cur, NX_cur

    def make_cell_dict(cand, c_val):
        down_c = (-c_val * u_cell_fixed)[:, None].expand(-1, len(cand["gate"])).cpu()
        return {
            "name": f"{args.rule}-cell", "kind": "cell", "mode": cand["mode"],
            "prev": cand["prev"], "cur": (cand["gate"], cand["up"], down_c),
            "avoid_dir": cand["avoid_dir"],
        }

    # Scan c for cell unit
    base_units_for_scan = list(units) + ([added_lines_unit] if added_lines_unit is not None else [])
    c_final, cell_unit = 0.0, None
    if best_cell is not None:
        cs = {}
        for c in (0, 1.5, 2, 3, 4, 6, 8):
            cu = base_units_for_scan if c == 0 else base_units_for_scan + [make_cell_dict(best_cell, c)]
            m_c, _, _ = assemble_from_units(base_sd, base_cfg, block, cu)
            cs[c] = mass(m_c, data_rule)
            del m_c
        best_m = max(m for m, _ in cs.values())
        c_pick = min(c for c, (m, _) in cs.items() if m >= best_m - 0.01)
        print("[16b] cell c scan: " + ", ".join(f"{c:g}:{m:.3f}/{g:.3f}" for c, (m, g) in cs.items())
              + f" -> c={c_pick:g}", flush=True)
        if c_pick > 0 and best_m > cs[0][0] + 0.01:
            c_final = c_pick
            cell_unit = make_cell_dict(best_cell, c_final)
            if added_lines_unit is not None:
                units.append(added_lines_unit)
            units.append(cell_unit)
            cur_mass, cur_greedy = cs[c_final]

    # ---- Step 5: Optional group-level veto (same unified single->cross escalation!) ----
    c_g_final, grp_info = 0.0, None
    if args.game in CANDIDATE_GROUPS:
        P_g, members = CANDIDATE_GROUPS[args.game]
        mem = torch.tensor(members)
        is_grp = torch.zeros(n, T, dtype=torch.bool)
        is_grp[:, P_g] = True
        has_g = legal[:, mem].any(-1)
        y_keep_g = (ok & legal)[:, mem].any(-1)
        yg_veto = (~y_keep_g)[has_g]
        fg_act = fold_pos[:, None].expand(n, len(P_g))[has_g]

        prev_for_g = prev_shell(units)
        avoid_for_g = [u.get("avoid_dir") for u in units if u.get("avoid_dir") is not None]
        m_pg = assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_for_g)
        X_g, _ = collect(m_pg, xp_fit, block)
        NX_g = {k: collect(m_pg, v, block)[0] for k, v in negs.items()}
        del m_pg

        grp_cand = fit_unified_unit(
            base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_for_g, avoid_for_g,
            X0, R0, NX0, w_b0, xp_fit, negs, nfit, tok,
            X_g, NX_g, is_grp, P_g, has_g, yg_veto, fg_act,
            tries, args, "group",
        )
        del X_g, NX_g

        if grp_cand is not None:
            def make_grp_dict(cg_val):
                down_g = (-cg_val * u_grp_fixed)[:, None].expand(-1, len(grp_cand["gate"])).cpu()
                return {
                    "name": f"{args.rule}-group", "kind": "group", "mode": grp_cand["mode"],
                    "prev": grp_cand["prev"], "cur": (grp_cand["gate"], grp_cand["up"], down_g),
                    "avoid_dir": grp_cand["avoid_dir"],
                }

            units_no_cell = [u for u in units if u is not cell_unit]
            c_grid = (2, 3, 4, 6) if cell_unit is not None else (0,)
            cg_scan = {}
            for c in c_grid:
                cu_base = list(units_no_cell)
                if cell_unit is not None:
                    cu_base.append(make_cell_dict(best_cell, c))
                for cg in (0, 2, 3, 4, 6, 8):
                    cu = cu_base if cg == 0 else cu_base + [make_grp_dict(cg)]
                    m_cg, _, _ = assemble_from_units(base_sd, base_cfg, block, cu)
                    cg_scan[(c, cg)] = mass(m_cg, data_rule)
                    del m_cg
            best_no_g = max(m for (c, cg), (m, _) in cg_scan.items() if cg == 0)
            best_with_g = max(m for m, _ in cg_scan.values())
            gain_g = best_with_g - best_no_g
            c_pick, cg_pick = min(k for k, (m, _) in cg_scan.items() if m >= best_with_g - 0.01)
            print(f"[16b] group joint scan: mass {best_no_g:.3f} -> {best_with_g:.3f} ({gain_g:+.3f}), "
                  f"pick c={c_pick:g}/c_g={cg_pick:g}", flush=True)
            if gain_g >= args.group_tol and cg_pick > 0:
                if cell_unit is not None:
                    c_final = c_pick
                    cell_unit["cur"] = make_cell_dict(best_cell, c_final)["cur"]
                c_g_final = cg_pick
                units.append(make_grp_dict(c_g_final))
                cur_mass, cur_greedy = cg_scan[(c_pick, cg_pick)]
                grp_info = {k: grp_cand[k] for k in ("mode", "auroc", "bal_acc", "lam", "tier", "max_fire", "max_task")}
                print(f"[16b] -> KEEP group ({grp_cand['mode']}, +4n, c={c_final:g}, c_g={c_g_final:g})", flush=True)
            else:
                print("[16b] -> REJECT group (0 neurons)", flush=True)

    # ---- Step 5b: Post-growth atomic prune (prune-grow-prune) ----
    if args.prune and n_prior_kept > 0 and len(units) > n_prior_kept:
        prior_ids = {id(u) for u in units[:n_prior_kept]}
        units, cur_mass, cur_greedy, post_dropped = prune_pass(
            base_sd, base_cfg, block, units, data_rule, cur_mass, cur_greedy,
            args.prune_tol, "post-prune", eligible_ids=prior_ids,
        )
        if post_dropped and cell_unit is not None and cell_unit in units:
            others = [u for u in units if u is not cell_unit]
            cs = {}
            for c in (1.5, 2, 3, 4, 6, 8):
                m_c, _, _ = assemble_from_units(base_sd, base_cfg, block, others + [make_cell_dict(best_cell, c)])
                cs[c] = mass(m_c, data_rule)
                del m_c
            best_m = max(m for m, _ in cs.values())
            c_final = min(c for c, (m, _) in cs.items() if m >= best_m - 0.01)
            cell_unit["cur"] = make_cell_dict(best_cell, c_final)["cur"]
            cur_mass, cur_greedy = cs[c_final]
            print("[16b] post-prune c rescan: " + ", ".join(f"{c:g}:{m:.3f}/{g:.3f}" for c, (m, g) in cs.items())
                  + f" -> c={c_final:g}", flush=True)

    # ---- Step 6: Assemble & save ----
    final_m, final_sd, final_cfg = assemble_from_units(base_sd, base_cfg, block, units)
    del final_m
    n_prev = sum(len(u["prev"][0]) for u in units if u.get("prev") is not None)
    n_cur = sum(len(u["cur"][0]) for u in units if u.get("cur") is not None)
    n_tot = n_prev + n_cur
    out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
    out_ck["grow16b"] = {
        "base_ckpt": base_path, "game": args.game, "block": block, "units": units,
        "u_cell": u_cell_fixed.cpu(),
        "u_group": u_grp_fixed.cpu() if u_grp_fixed is not None else None,
        "history": history + [{
            "rule": args.rule, "prune": bool(args.prune), "fit_games": [args.fit_start, args.fit_start + args.fit_games],
            "neurons_prev": n_prev, "neurons_cur": n_cur, "total_neurons": n_tot,
            "c": c_final, "c_g": c_g_final, "mass": cur_mass, "greedy": cur_greedy,
            "cell": {k: best_cell[k] for k in ("mode", "auroc", "bal_acc", "lam", "tier", "max_fire", "max_task")} if best_cell else None,
            "group": grp_info,
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[16b] SAVED {args.out}: block={block}, units={[(u['name'], u['mode']) for u in units]}, "
          f"total_neurons={n_tot} (B-1:{n_prev}, B:{n_cur}), c={c_final:g}, c_g={c_g_final:g}", flush=True)


if __name__ == "__main__":
    main()
