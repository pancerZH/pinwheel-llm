"""Stage 18c: Unified surprise-driven signed SwiGLU growth with zero old-rule peeking.

Unifies subtraction rules (h, v, two, three), addition rules (adj), and full-swap rules (anti)
under ONE interaction loop and ONE signed SwiGLU unit (+c * f(x) * u, f(x) in [-1, +1]) in the
fixed 10-layer model (n_layer unchanged), with:
  - ZERO peeking at old-rule legality (no G.favoured in labeling or loss; no --keep_normal)
  - ZERO hardcoded sign phases / ordering (no --signs enable_veto vs veto_enable)
  - ZERO post-hoc OOF stability hack (no --stable; pure 5-fold OOF referee pass rate selects block & c)

Two symmetric principles define the loss:
  1. Surprise Law (boards where current move failed, ok_0 == False):
     Backtrack down the model's preference order up to K tries until one move passes (0 retries on
     passing boards). Push accepted retry moves above rejected attempts:
       softplus(beta * (1 - (f(p) - f(n)))) / beta
     with f(non_empty) == 0 identically (so beating an occupied cell automatically forces f(p) >= +1).
  2. No-Surprise Minimal-Intervention Law (boards where base greedy move m_0 already passed):
     Pin m_0 to 0 (0.5 * f(m_0)^2), apply gentle two-sided silence across all empty cells of the
     board (0.5 * mean_j f(j)^2), and block any single empty cell from hijacking positive
     (0.5 * max_j ReLU(f(j))^2).
  3. Bounded range [-1, +1]: 0.5 * (ReLU(f - 1)^2 + ReLU(-1 - f)^2).

Usage:
  .venv/bin/python scripts/grow_18c.py ckpt/11d-quint-bidir-canon-120k.pt \\
      --rule adj --fit_start 0 --fit_games 10 --items runs/othello18/pass-fit-s0.json \\
      --out runs/othello18c/adj-s0.pt
"""

import argparse
import copy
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
from plant_games import GAMES  # noqa: E402

torch.set_num_threads(4)

C_GRID_18C = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def stratified_game_folds(G, items, n_folds=5):
    """Assign 100% of items to strict whole-game folds via round-robin gi % n_folds.

    Unlike contiguous splitting, this balances mixed item lists (e.g. ordinary games + pass items)
    across all folds while keeping every position from the same game in the same fold (zero leak).
    """
    gids, seen = [], set()
    for it in items:
        gid = game_id_of(G, it)
        if gid not in seen:
            seen.add(gid)
            gids.append(gid)
    gid_to_f = {gid: gi % n_folds for gi, gid in enumerate(gids)}
    folds = torch.tensor([gid_to_f[game_id_of(G, it)] for it in items], dtype=torch.long)
    return folds, len(gids)


def build_experience_tensors(n_all, n_cells, empty_all, base_mv0, base_ok0, pool):
    """Organize pure 1-bit referee experience into vectorized training/validation structures.

    Uses ZERO old-rule legality information:
      - No-Surprise anchors: positions where base's own greedy move `base_mv0[i]` passed (`base_ok0[i]`)
        and landed on an empty cell.
      - Surprise contrast sets: positions where `~base_ok0[i]`, with `pos_cells` (accepted tries)
        and `neg_cells` (rejected tries, including non-empty cells encoded as -1 where f == 0).
    """
    # Anchor boards (no surprise on base)
    anc_pos, anc_mv = [], []
    # Surprise pairwise tuples (board_idx, pos_cell, neg_cell_or_-1)
    pair_b, pair_p, pair_n = [], [], []
    # Surprise neg-only tuples (board_idx, neg_cell) for boards where no accepted move was found yet
    negonly_b, negonly_n = [], []

    by_board_pos = [[] for _ in range(n_all)]
    by_board_neg = [[] for _ in range(n_all)]
    for (i, c), ok in pool.items():
        if ok:
            if 0 <= c < n_cells and bool(empty_all[i, c]):
                by_board_pos[i].append(c)
        else:
            # Keep non-empty rejected moves as -1 (f(-1) == 0 identically!)
            c_eff = c if (0 <= c < n_cells and bool(empty_all[i, c])) else -1
            if c_eff not in by_board_neg[i]:
                by_board_neg[i].append(c_eff)

    for i in range(n_all):
        m0 = int(base_mv0[i])
        if bool(base_ok0[i]) and 0 <= m0 < n_cells and bool(empty_all[i, m0]):
            anc_pos.append(i)
            anc_mv.append(m0)
            # If a later round ever failed on an anchor board, also record that rejected move against m0!
            for n_c in by_board_neg[i]:
                if n_c != m0:
                    pair_b.append(i)
                    pair_p.append(m0)
                    pair_n.append(n_c)
        else:
            ps = sorted(set(by_board_pos[i]))
            ns = by_board_neg[i]
            if ps and ns:
                for p_c in ps:
                    for n_c in ns:
                        if p_c != n_c:
                            pair_b.append(i)
                            pair_p.append(p_c)
                            pair_n.append(n_c)
            elif ns:
                for n_c in ns:
                    if n_c >= 0:
                        negonly_b.append(i)
                        negonly_n.append(n_c)

    return {
        "anc_pos": torch.tensor(anc_pos, dtype=torch.long),
        "anc_mv": torch.tensor(anc_mv, dtype=torch.long),
        "pair_b": torch.tensor(pair_b, dtype=torch.long),
        "pair_p": torch.tensor(pair_p, dtype=torch.long),
        "pair_n": torch.tensor(pair_n, dtype=torch.long),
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


def compute_unified_loss(f_grid, empty_gpu, exp_gpu, board_mask, beta=6.0, lam_quiet=1.0):
    """Compute unified Surprise + No-Surprise Minimal-Intervention + Range loss on `board_mask`."""
    loss_surp = f_grid.new_zeros(())
    n_surp_terms = 0

    # 1a. Pairwise surprise separation: f(p) - f(n) >= 1.0 (with f(non_empty) == 0 identically)
    pb = exp_gpu["pair_b"]
    if len(pb) > 0:
        pm = board_mask[pb]
        if pm.any():
            b_sel = pb[pm]
            p_sel = exp_gpu["pair_p"][pm]
            n_sel = exp_gpu["pair_n"][pm]
            fp = f_grid[b_sel, p_sel]
            fn = torch.where(n_sel >= 0, f_grid[b_sel, n_sel.clamp(min=0)], torch.zeros_like(fp))
            # Weight each surprise board equally regardless of how many retries it took
            raw = F.softplus(beta * (1.0 - (fp - fn))) / beta
            uniq_b, inv = torch.unique(b_sel, return_inverse=True)
            sums = torch.zeros(len(uniq_b), device=f_grid.device).scatter_add_(0, inv, raw)
            cnts = torch.zeros(len(uniq_b), device=f_grid.device).scatter_add_(0, inv, torch.ones_like(raw))
            loss_surp = loss_surp + (sums / cnts.clamp(min=1)).mean()
            n_surp_terms += 1

    # 1b. Surprise boards where no passing move was found within K retries: push rejected moves negative
    nb = exp_gpu["negonly_b"]
    if len(nb) > 0:
        nm = board_mask[nb]
        if nm.any():
            fn_only = f_grid[nb[nm], exp_gpu["negonly_n"][nm]]
            l_no = (F.softplus(beta * (0.5 + fn_only)) / beta).mean()
            loss_surp = loss_surp + (0.5 * l_no if n_surp_terms > 0 else l_no)
            n_surp_terms += 1

    # 2. No-Surprise minimal-intervention law on anchor boards (where base greedy move already passed)
    loss_quiet = f_grid.new_zeros(())
    ap = exp_gpu["anc_pos"]
    if len(ap) > 0:
        am = board_mask[ap]
        if am.any():
            ab = ap[am]
            amv = exp_gpu["anc_mv"][am]
            f_anc = f_grid[ab]                     # (Na, 64)
            f_m0 = f_anc[torch.arange(len(ab), device=f_grid.device), amv]  # (Na,)
            # Minimal intervention on No-Surprise boards:
            # 1) Pin accepted base move m0 to 0 (0.5 * f(m0)^2)
            # 2) Gentle two-sided silence across all empty cells (0.5 * mean_j f(j)^2) — prevents
            #    giant negative-veto distortion on ordinary boards without hurting subtraction rules
            # 3) One-sided positive max (0.5 * max_j ReLU(f(j))^2) — blocks any hijacker cell > 0
            em = empty_gpu[ab].float()
            f_sq = (f_anc * em).square()
            l_m0 = f_m0.square().mean()
            l_mean = (f_sq.sum(-1) / em.sum(-1).clamp(min=1)).mean()
            l_max_pos = (F.relu(f_anc) * em).square().max(-1).values.mean()
            loss_quiet = 0.5 * l_m0 + 0.5 * l_mean + 0.5 * l_max_pos

    # 3. Signed range bound [-1, +1] on empty cells of active boards
    act_emp = empty_gpu & board_mask[:, None]
    f_emp = f_grid[act_emp]
    loss_range = 0.5 * (F.relu(f_emp - 1.0).square() + F.relu(-1.0 - f_emp).square()).mean() if len(f_emp) else f_grid.new_zeros(())

    total = loss_surp + lam_quiet * loss_quiet + loss_range
    return total, loss_surp, loss_quiet


def fit_signed_from_ctx(
    ctx, empty_all, exp, fold_all, M=8, wds=(0.2, 0.5, 1.0),
    max_steps=300, eval_every=50, beta=6.0, k_r=4.0, lam_quiet=1.0,
):
    """Fit M signed bounded SwiGLU ramps (2M+1 neurons in blocks[b].mlp + 2n mask in b-1) from pure 1-bit experience.

    Selects (wd, early-stop step) strictly by 5-fold OOF unified validation loss (L_surp + lam_quiet * L_quiet)
    and returns 5 leak-free outer-fold (gate, up) pairs plus full-data compiled weights.
    """
    if len(exp["pair_b"]) == 0 and len(exp["negonly_b"]) == 0:
        return None
    X_site = ctx["X_s_site"].cuda().float()   # (N, 64, D)
    N, C, D = X_site.shape
    scale = D ** 0.5
    empty_gpu = empty_all.cuda()
    idx_emp = empty_gpu.nonzero(as_tuple=False)
    emp_b, emp_c = idx_emp[:, 0], idx_emp[:, 1]
    Xn_emp = (X_site[emp_b, emp_c] / scale).detach()
    e_emp = (X_site[emp_b, emp_c] @ ctx["w_es"]).detach()
    exp_gpu = {k: v.cuda() for k, v in exp.items()}
    fold_gpu = fold_all.cuda()

    def forward_grid(W_g, t_lo, log_w, alpha, bias0):
        f_vals = _eval_ramps(Xn_emp, e_emp, W_g, t_lo, log_w, alpha, bias0, k_r)
        f_grid = torch.zeros(N, C, device="cuda", dtype=f_vals.dtype)
        f_grid[emp_b, emp_c] = f_vals
        return f_grid

    def make_params(seed):
        torch.manual_seed(seed)
        W_g = nn.Parameter(torch.randn(M, D, device="cuda") * (1.0 / D ** 0.5))
        t_lo = nn.Parameter(torch.randn(M, device="cuda") * 0.2)
        log_w = nn.Parameter(torch.full((M,), -0.2, device="cuda"))
        alpha = nn.Parameter(torch.zeros(M, device="cuda"))
        bias0 = nn.Parameter(torch.tensor(0.0, device="cuda"))
        return W_g, t_lo, log_w, alpha, bias0

    def train_one(tr_boards, wd, steps, seed):
        W_g, t_lo, log_w, alpha, bias0 = make_params(seed)
        opt = torch.optim.AdamW([
            {"params": [W_g], "weight_decay": wd},
            {"params": [alpha], "weight_decay": 2e-2},
            {"params": [t_lo, log_w, bias0], "weight_decay": 1e-3},
        ], lr=1.5e-2)
        for _ in range(steps):
            f_grid = forward_grid(W_g, t_lo, log_w, alpha, bias0)
            loss, _, _ = compute_unified_loss(f_grid, empty_gpu, exp_gpu, tr_boards, beta, lam_quiet)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return W_g, t_lo, log_w, alpha, bias0

    # Inner 5-fold OOF selection of (wd, step) strictly minimizing OOF validation loss
    best_cfg = None
    for wd in wds:
        step_losses = {s: 0.0 for s in range(eval_every, max_steps + 1, eval_every)}
        n_valid_f = 0
        for f in range(5):
            tr_b = fold_gpu != f
            te_b = fold_gpu == f
            if not te_b.any():
                continue
            W_g, t_lo, log_w, alpha, bias0 = make_params(f)
            opt = torch.optim.AdamW([
                {"params": [W_g], "weight_decay": wd},
                {"params": [alpha], "weight_decay": 2e-2},
                {"params": [t_lo, log_w, bias0], "weight_decay": 1e-3},
            ], lr=1.5e-2)
            for step in range(1, max_steps + 1):
                f_grid = forward_grid(W_g, t_lo, log_w, alpha, bias0)
                loss, _, _ = compute_unified_loss(f_grid, empty_gpu, exp_gpu, tr_b, beta, lam_quiet)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in step_losses:
                    with torch.no_grad():
                        fg_e = forward_grid(W_g, t_lo, log_w, alpha, bias0)
                        lv, _, _ = compute_unified_loss(fg_e, empty_gpu, exp_gpu, te_b, beta, lam_quiet)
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

    # Compile 5 leak-free outer-fold units + full-data unit
    fold_gu = []
    for f in range(5):
        tr_b = fold_gpu != f
        pf = train_one(tr_b, wd_best, stp_best, seed=f)
        fold_gu.append(compile_nonlin_ramps(*pf, ctx["w_es"], ctx["w_m"], scale, k_r))

    p_full = train_one(torch.ones(N, dtype=torch.bool, device="cuda"), wd_best, stp_best, seed=0)
    with torch.no_grad():
        fg_full = forward_grid(*p_full)
        f_emp_full = fg_full[empty_gpu]
        f_min, f_max = float(f_emp_full.min()), float(f_emp_full.max())
        _, ls_f, lq_f = compute_unified_loss(
            fg_full, empty_gpu, exp_gpu, torch.ones(N, dtype=torch.bool, device="cuda"), beta, lam_quiet
        )
    g_full, u_full = compile_nonlin_ramps(*p_full, ctx["w_es"], ctx["w_m"], scale, k_r)
    mf, mt, fires_nl, mh = measure_external_fire(ctx["held_nx_s"], g_full, u_full)
    return {
        "mode": f"signed-nl{M}", "M": M, "prev": ctx["sharp_cpu"], "gate": g_full, "up": u_full,
        "fold_gu": fold_gu, "avoid_dir": ctx["s_dir_cpu"],
        "oof_loss": best_loss, "wd": wd_best, "steps": stp_best,
        "f_min": f_min, "f_max": f_max, "loss_surp": float(ls_f), "loss_quiet": float(lq_f),
        "max_fire": mf, "max_hard": mh, "max_task": mt, "fires": fires_nl,
    }


def make_signed_unit(name, ctx, cand, c_val):
    """Build unit writing +c_val * f(x) * u_site (f(x) carries its own sign in [-1, +1]!)."""
    down_c = (+c_val * ctx["u_site"])[:, None].expand(-1, len(cand["gate"])).cpu()
    return {
        "name": name,
        "kind": "signed",
        "block": ctx["block"],
        "mode": cand["mode"],
        "site_pos": list(ctx["site_pos"]),
        "prev": cand["prev"],
        "cur": (cand["gate"], cand["up"], down_c),
        "avoid_dir": cand["avoid_dir"],
        "c": float(c_val),
    }


@torch.no_grad()
def eval_oof_signed(base_sd, base_cfg, base_units, ctx, cand, xp_all, sts_all, fold_all, ans, G, rule,
                    base_pass, c_grid=C_GRID_18C):
    """Evaluate all 5 leak-free outer folds across `c_grid` using PURE 1-bit referee pass rate (no --stable!)."""
    n_all = len(xp_all)
    n_cur = len(cand["gate"])
    dummy_cur = (
        torch.zeros_like(cand["gate"]),
        torch.zeros_like(cand["up"]),
        torch.zeros(ctx["u_site"].size(0), n_cur),
    )
    placeholder = {
        "name": "_trial", "kind": "signed", "block": ctx["block"], "mode": cand["mode"],
        "site_pos": ctx["site_pos"], "prev": cand["prev"], "cur": dummy_cur, "avoid_dir": cand["avoid_dir"],
    }
    m, _, _, slots = assemble_direct(base_sd, base_cfg, base_units + [placeholder], return_slots=True)
    b_slot, s0, s1 = slots[-1]
    mlp = m.blocks[b_slot].mlp
    dt = mlp.w_gate.weight.dtype
    u_gpu = ctx["u_site"].to(dt)

    ok_by_c = {c: torch.zeros(n_all, dtype=torch.bool) for c in c_grid}
    mv_by_c = {c: torch.full((n_all,), -1, dtype=torch.long) for c in c_grid}

    for f in range(5):
        idx_f = (fold_all == f).nonzero()[:, 0]
        if len(idx_f) == 0:
            continue
        gf, uf = cand["fold_gu"][f]
        mlp.w_gate.weight.data[s0:s1] = gf.cuda().to(dt)
        mlp.w_up.weight.data[s0:s1] = uf.cuda().to(dt)
        xp_f = xp_all[idx_f]
        sts_f = [sts_all[i] for i in idx_f.tolist()]
        for c in c_grid:
            mlp.w_down.weight.data[:, s0:s1] = (+c * u_gpu)[:, None].expand(-1, n_cur)
            mv_f = greedy_move(m, xp_f, *ans)
            ok_f = referee(G, sts_f, mv_f, rule)
            ok_by_c[c][idx_f] = ok_f
            mv_by_c[c][idx_f] = mv_f

    del m
    rates = {c: ok_by_c[c].float().mean().item() for c in c_grid}
    best_r = max(rates.values())
    if best_r <= base_pass + 1e-9:
        return 0.0, base_pass, rates, None, None
    c_pick = min(c for c, r in rates.items() if r >= best_r - 1e-9)
    return float(c_pick), rates[c_pick], rates, mv_by_c[c_pick], ok_by_c[c_pick]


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
    ap.add_argument("--nonlin_M", type=int, default=8, help="nonlinear ramp count (0 disables upgrade from M=1)")
    ap.add_argument("--lam_quiet", type=float, default=1.0, help="weight of No-Surprise minimal-intervention law")
    ap.add_argument("--c_grid", default="0.5,1,1.5,2,3,4,6")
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
    c_grid = tuple(float(x) for x in args.c_grid.split(",") if x.strip())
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

    print(f"[18c] game={args.game} rule={args.rule} pos={n_all} (games={n_games_actual}), "
          f"blocks={cand_blocks}, retry={args.retry}, M={args.nonlin_M}, lam_quiet={args.lam_quiet:g}", flush=True)

    # Step 1: Collect base activations, negative cache, and base decision bus u[b] (fixed base property)
    all_layers = list(range(0, n_layer - 1))
    m_base, _, _ = assemble_direct(base_sd, base_cfg, [])
    base_pass, base_mv0, base_ok0 = eval_referee_pass(m_base, xp_all, sts_all, ans, G, args.rule)
    X_base, R_base = collect_layers(m_base, xp_all, all_layers, want_resid=True)
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    NX_base, NR_base, hit = load_or_build_base_neg_cache(args.ckpt, args.game, m_base, negs, nfit, all_layers)

    # Base model's own unsupervised cell bus u[b] (computed on ordinary base games — zero new-rule info)
    fav_base = torch.stack([G.favoured(st) for st in sts_all])
    u_by_b = compute_base_buses(R_base, cand_blocks, POS, fav_base, empty_all & ~fav_base)

    # Round-0 experience: 0 retries on No-Surprise boards, backtrack up to K on Surprise boards!
    pool0 = retry_pool(m_base, xp_all, sts_all, ans, G, args.rule, args.retry)
    total_queries = len(pool0)
    del m_base

    n_nosurp = int(base_ok0.sum())
    n_surp = n_all - n_nosurp
    print(f"[18c] base_pass={base_pass:.3f} (no_surprise={n_nosurp}, surprise={n_surp}, "
          f"r0_queries={total_queries}, disk_cache={hit}, {time.time()-t0:.1f}s)", flush=True)

    # Precompute unsupervised block contexts (reused across all rounds!)
    e_cache = {}
    ctxs = {}
    for b in cand_blocks:
        ctxs[b] = build_block_site_ctx(
            base_sd, base_cfg, [], b, POS, is_cell_all, u_by_b[b],
            xp_all, negs, nfit, tok, X_base, R_base, NX_base, NR_base, args, e_cache=e_cache,
        )

    # Step 2: Round-0 screening across all candidate blocks (M=1 signed 5n baseline)
    exp0 = build_experience_tensors(n_all, G.n_cells, empty_all, base_mv0, base_ok0, pool0)
    print(f"[18c] R0 experience: anchors={len(exp0['anc_pos'])}, pairs={len(exp0['pair_b'])}, "
          f"neg_only={len(exp0['negonly_b'])}", flush=True)

    r0_scores = []
    for b in cand_blocks:
        cand = fit_signed_from_ctx(ctxs[b], empty_all, exp0, fold_all, M=1, lam_quiet=args.lam_quiet)
        if cand is None:
            continue
        c_val, oof_p, _, _, _ = eval_oof_signed(
            base_sd, base_cfg, [], ctxs[b], cand, xp_all, sts_all, fold_all, ans, G, args.rule,
            base_pass, c_grid=c_grid,
        )
        print(f"  [18c-R0] b={b}: M=1 (5n) c={c_val:g} 5-fold_OOF={oof_p:.3f} "
              f"f=[{cand['f_min']:.2f},{cand['f_max']:.2f}] E[a^2]={cand['max_fire']:.2e}", flush=True)
        r0_scores.append((oof_p, -c_val, b, cand, c_val))

    r0_scores.sort(reverse=True)
    top_blocks = [b for _, _, b, _, _ in r0_scores[: max(1, args.top_k)]]
    print(f"[18c] R0 top-{len(top_blocks)} blocks for active refinement: {top_blocks}", flush=True)

    # Step 3: Active closed-loop refinement on top-k blocks (M=1 baseline + optional M=nonlin_M upgrade)
    best_overall = None  # (oof_pass, -neurons, -c, unit, info)
    block_logs = {}
    for b in top_blocks:
        pool_b = dict(pool0)
        best_b = None  # (oof_pass, -neurons, -c, unit, cand)
        round_hist = []
        cur_unit = None

        for r in range(args.max_rounds):
            if r > 0 and cur_unit is not None:
                m_r, _, _ = assemble_direct(base_sd, base_cfg, [cur_unit])
                p_r, mv_r, ok_r = eval_referee_pass(m_r, xp_all, sts_all, ans, G, args.rule)
                del m_r
                new_q = 0
                for i, (m_i, o_i) in enumerate(zip(mv_r.tolist(), ok_r.tolist())):
                    if (i, m_i) not in pool_b:
                        pool_b[(i, m_i)] = bool(o_i)
                        new_q += 1
                total_queries += new_q
                if new_q == 0:
                    break

            exp_r = build_experience_tensors(n_all, G.n_cells, empty_all, base_mv0, base_ok0, pool_b)
            # Fit M=1 (5n) baseline
            cand1 = fit_signed_from_ctx(ctxs[b], empty_all, exp_r, fold_all, M=1, lam_quiet=args.lam_quiet)
            c1, oof1, _, _, _ = eval_oof_signed(
                base_sd, base_cfg, [], ctxs[b], cand1, xp_all, sts_all, fold_all, ans, G, args.rule,
                base_pass, c_grid=c_grid,
            ) if cand1 is not None else (0.0, base_pass, {}, None, None)

            chosen_cand, chosen_c, chosen_oof = cand1, c1, oof1

            # Try M=nonlin_M (19n) upgrade; accept ONLY if 5-fold OOF strictly improves!
            if args.nonlin_M > 1:
                candM = fit_signed_from_ctx(
                    ctxs[b], empty_all, exp_r, fold_all, M=args.nonlin_M, lam_quiet=args.lam_quiet,
                )
                if candM is not None:
                    cM, oofM, _, _, _ = eval_oof_signed(
                        base_sd, base_cfg, [], ctxs[b], candM, xp_all, sts_all, fold_all, ans, G, args.rule,
                        base_pass, c_grid=c_grid,
                    )
                    print(f"  [18c-b{b}-r{r}] M=1: c={c1:g} OOF={oof1:.3f} | "
                          f"M={args.nonlin_M}: c={cM:g} OOF={oofM:.3f} f=[{candM['f_min']:.2f},{candM['f_max']:.2f}] "
                          f"E[a^2]={candM['max_fire']:.2e}({candM['max_task']})", flush=True)
                    if oofM > chosen_oof + 1e-9:
                        chosen_cand, chosen_c, chosen_oof = candM, cM, oofM
            else:
                print(f"  [18c-b{b}-r{r}] M=1: c={c1:g} OOF={oof1:.3f}", flush=True)

            round_hist.append({
                "round": r, "pool_size": len(pool_b), "mode": chosen_cand["mode"] if chosen_cand else None,
                "c": chosen_c, "oof": chosen_oof,
            })
            if chosen_cand is not None and chosen_c > 0:
                u_r = make_signed_unit(f"{args.rule}-signed-b{b}", ctxs[b], chosen_cand, chosen_c)
                cur_unit = u_r
                key_r = (chosen_oof, -unit_neurons(u_r), -chosen_c)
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
            "stage": "18c",
            "rule": args.rule,
            "fit_games": [args.fit_start, args.fit_start + args.fit_games],
            "items": args.items,
            "blocks_tried": cand_blocks,
            "top_blocks": top_blocks,
            "unit_summary": [(u["name"], u["kind"], u["block"], u["mode"], unit_neurons(u), u["c"]) for u in units],
            "total_neurons": n_tot,
            "queries": total_queries,
            "base_pass": base_pass,
            "oof_pass": best_oof,
            "fit_pass": final_pass,
            "fit_anchor_changed": anc_changed,
            "f_range": [best_cand["f_min"], best_cand["f_max"]] if best_cand else [0.0, 0.0],
            "max_fire": best_cand["max_fire"] if best_cand else 0.0,
            "block_logs": block_logs,
            "lam_quiet": args.lam_quiet,
            "retry": args.retry,
            "elapsed_s": round(elapsed, 1),
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[18c] SAVED {args.out}: units={[(u['name'], u['block'], u['mode'], unit_neurons(u), u['c']) for u in units]}, "
          f"total_neurons={n_tot}, OOF={best_oof:.3f}, fit_pass={final_pass:.3f}, "
          f"fit_anchor_changed={anc_changed:.3f}, queries={total_queries}, elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
