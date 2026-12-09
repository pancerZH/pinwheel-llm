"""Stage 16c: compile Claude's nonlinear per-direction readout + 1-bit learned count (BN-logistic / BN-count)
into real GPT weights (zero hooks) via two inserted empty blocks, and test whether compiled weights preserve
the hook-version 0.867 / 0.911 / 0.902 scores on othello-threerule-eval1000 across slices 0:30, 30:60, 60:90.

Compiled circuit layout (n_layer = 12 = 10 original + 2 inserted empty blocks at indices 4 and 5;
original blocks 4..9 shift to 6..11; zero hooks at inference, loadable by hrule_edit.py & offtarget.py):
  - blocks[2].mlp  (2n):  sharpen cell mask m(x) -> quiet channel s_dir (zero on all other tasks).
  - blocks[3].mlp  (65n): 64 shared SiLU hidden units + 1 bias unit (exact standardized mlp_probe from
                          scripts/three_structure.py, trained on ordinary-rule per-direction labels only),
                          all up-gated by w_m3 (zero on other tasks), writing 8 direction logits into
                          8 mutually orthogonal quiet channels q_0..q_7.
  - blocks[4].mlp  (16n, Empty Block A, attn=0): 2 SwiGLU step neurons per direction d=0..7 thresholding
                          read-back logit_d > 0, up-gated by w_mA, writing weighted sum
                          S(x) = sum_d beta_d * step_d(x) into 1 quiet channel p_dir.
                          (For BN-logistic, beta is learned strictly from 3 rounds of 1-bit black-box
                          referee feedback on the compiled model's own greedy moves; for BN-count
                          diagnostic, beta_d = -1 and cut = -2.5.)
  - blocks[5].mlp  (2n,  Empty Block B, attn=0): 2 SwiGLU threshold neurons reading back S(x) off p_dir,
                          up-gated by w_mB, writing -c * u_cell directly into original Block 4 input
                          (blocks[6] input).

Usage:
  .venv/bin/python scripts/compile_three_bn.py ckpt/11d-quint-bidir-canon-120k.pt \\
      --fit 0:30 --kind BN-logistic --out runs/three_bn/bn-log-s0.pt
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pinwheel.interp.common import prompts
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import load_set
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import mean_res, negative_prompts, rise_neurons  # noqa: E402
from grow_16b import fit_const_c, measure_external_fire  # noqa: E402
from grow_16c import eval_referee_pass, greedy_move, referee  # noqa: E402
from grow_16c2 import (  # noqa: E402
    collect_layers,
    load_or_build_base_neg_cache,
    quiet_from_stats,
)
from grow_plant import (  # noqa: E402
    fit_e_with_stats,
    fit_one_const,
    game_slice,
    insert_empty_block,
    make_sharpen_unit,
    read_back,
)
from plant_games import GAMES, allowed  # noqa: E402
from three_structure import balanced_cut, logistic, mlp_probe  # noqa: E402

torch.set_num_threads(4)


def quiet_k_on_tensor(R_sub, k, avoid=(), neg_stats=None):
    """Return k mutually orthogonal quiet unit directions (and cell stds) of R_sub (N, D),
    orthogonal to `avoid`. If `neg_stats` is passed, also penalize E[(R_neg @ d)^2] across negative tasks."""
    D = R_sub.size(-1)
    X = R_sub.cuda().double()
    Xc = X - X.mean(0, keepdim=True)
    C_cell = (Xc.T @ Xc) / max(1, len(Xc))
    C = C_cell.clone()
    if neg_stats is not None and len(neg_stats) > 0:
        for _, err_k in neg_stats.values():
            C += err_k.cuda().double() / len(neg_stats)
    scale_pen = C.diagonal().max() * 10
    for a in avoid:
        ad = a.cuda().double()
        ad = ad / ad.norm().clamp(min=1e-12)
        C += scale_pen * torch.outer(ad, ad)
    lam, vec = torch.linalg.eigh(C)
    dirs = [vec[:, j].float() for j in range(k)]
    sds = [float(torch.sqrt((vec[:, j] @ C_cell @ vec[:, j]).clamp(min=0))) for j in range(k)]
    return dirs, sds


def assemble_multi_block_sd(ins_sd, ins_cfg, by_block):
    """Widen MLP blocks in `ins_sd` and write per-block lists of (gate, up, down) tuples."""
    extra = max((sum(len(g) for g, _, _ in tl) for tl in by_block.values()), default=0)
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
    for b, tlist in by_block.items():
        slot = 0
        p = f"blocks.{b}.mlp."
        for g, u, d in tlist:
            m_n = len(g)
            sd[p + "w_gate.weight"][d_ff + slot : d_ff + slot + m_n] = g.cpu().to(dt)
            sd[p + "w_up.weight"][d_ff + slot : d_ff + slot + m_n] = u.cpu().to(dt)
            sd[p + "w_down.weight"][:, d_ff + slot : d_ff + slot + m_n] = d.cpu().to(dt)
            slot += m_n
    cfg = {**ins_cfg, "d_ff": d_ff + extra}
    m = GPT(GPTConfig(**cfg)).cuda()
    m.load_state_dict(sd)
    return m.eval(), sd, cfg


def read_back_masked(X, F_tgt, d, w_c, mlp_norm_w, mask):
    """Fit 2-parameter linear readback a*(d/norm_w) + b*w_c to F_tgt on `mask` tokens (e.g. Othello empty cells)."""
    w_d = d.cuda() / mlp_norm_w.cuda().float()
    Xm = X[mask].cuda().float()
    Fm = F_tgt[mask].cuda().float()
    A = torch.stack([Xm @ w_d, Xm @ w_c.cuda().float()], 1).double()
    coef = torch.linalg.lstsq(A, Fm[:, None].double()).solution[:, 0].float()
    return coef[0] * w_d + coef[1] * w_c.cuda().float()


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="base 11d checkpoint")
    ap.add_argument("--fit", default="0:30", help="whole fit games start:end")
    ap.add_argument("--rule", default="three")
    ap.add_argument("--kind", choices=("BN-logistic", "BN-count"), default="BN-logistic")
    ap.add_argument("--set", default="othello-threerule-eval1000")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--c", type=float, default=3.0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--mlp_steps", type=int, default=3000)
    ap.add_argument("--mlp_lr", type=float, default=1e-3)
    ap.add_argument("--mlp_wd", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha_s", type=float, default=15.0, help="sharpen quiet-channel amplitude (in sd units)")
    ap.add_argument("--alpha_q", type=float, default=12.0, help="logit quiet-channel amplitude (in game-cell sd units)")
    ap.add_argument("--alpha_p", type=float, default=14.0, help="count-score quiet-channel amplitude (in game-cell sd units)")
    ap.add_argument("--eps_dir", type=float, default=0.20, help="half-width of per-direction step around logit=0")
    ap.add_argument("--k_dir", type=float, default=25.0, help="steepness of per-direction step")
    ap.add_argument("--eps_veto", type=float, default=0.08, help="half-width of final veto step around cut")
    ap.add_argument("--k_veto", type=float, default=25.0, help="steepness of final veto step")
    ap.add_argument("--logit_l2", type=float, default=1e-3, help="mild L2 penalty on mlp_probe logits to bound dynamic range")
    ap.add_argument("--negatives", type=int, default=300)
    ap.add_argument("--plus", type=int, default=1000)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    base_ck = torch.load(args.base, map_location="cpu", weights_only=True)
    base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
    tok = load_tokenizer(Path(base_ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    G = GAMES["othello"]
    ans = G.answer(tok)
    POS = G.pos

    # Fit games & eval1000 set (exact same as three_structure.py)
    s_g, e_g = map(int, args.fit.split(":"))
    fit_items, _ = game_slice(G, s_g, e_g, 0)
    sts_fit = [G.state(it) for it in fit_items]
    xp_fit = prompts(tok, fit_items)
    n_fit, T = xp_fit.shape
    cells_fit = torch.stack([G.cells(st) for st in sts_fit])
    fav_fit = torch.stack([G.favoured(st) for st in sts_fit])
    parts_fit = torch.stack([G.parts(st).bool() for st in sts_fit]) & cells_fit[..., None]
    is_cell_fit = torch.zeros(n_fit, T, dtype=torch.bool)
    is_cell_fit[:, POS] = cells_fit

    ev_items = load_set(args.set)
    sts_ev = [G.state(it) for it in ev_items]
    xp_ev = prompts(tok, ev_items)
    print(f"[compile-bn] fit={args.fit} ({n_fit} pos), kind={args.kind}, c={args.c:g}, eval={len(ev_items)} pos", flush=True)

    # Insert TWO empty blocks at index 4 (Empty Block A = idx 4, Empty Block B = idx 5; orig block 4 -> idx 6)
    ins1_sd, ins1_cfg = insert_empty_block(base_sd, base_cfg, 4)
    ins2_sd, ins2_cfg = insert_empty_block(ins1_sd, ins1_cfg, 5)
    del ins1_sd, ins1_cfg

    # Negative prompts + base cache (layers 0..5 on base -> covers b=2, b=3!)
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    m_base = GPT(GPTConfig(**base_cfg)).cuda()
    m_base.load_state_dict(base_sd)
    m_base.eval()
    X_base, R_base = collect_layers(m_base, xp_fit, [2, 3], want_resid=True)
    NX_base, NR_stats_base, hit = load_or_build_base_neg_cache(
        args.base, "othello", m_base, negs, nfit, list(range(9))
    )
    _, mv_base_ev, _ = eval_referee_pass(m_base, xp_ev, sts_ev, ans, G, "normal")
    del m_base
    print(f"[compile-bn] base cache ready (disk_hit={hit}, {time.time()-t0:.1f}s)", flush=True)

    # Anchored base decision bus u_cell at output of block 3 (= input of orig block 4 = input of block 6 after 2 inserts)
    Rf3 = R_base[3][:, POS].float()
    u_cell = (Rf3[fav_fit].mean(0) - Rf3[cells_fit & ~fav_fit].mean(0)).cuda()

    # =========================================================================
    # STAGE 0 (blocks[2].mlp, 2n): Sharpen cell mask m(x) -> quiet channel s_dir
    # =========================================================================
    w_b2 = fit_const_c(X_base[2], is_cell_fit, NX_base[2], nfit)
    w_e2, NX2v, _, _, _, _ = fit_e_with_stats(
        X_base[2], is_cell_fit, NX_base[2], negs, nfit, True, tok, 0.65, 10.0, 0.35
    )
    mub3 = mean_res(R_base[3])
    s_dir, sd_s, _ = quiet_from_stats(R_base[2], R_base[3], mub3, NR_stats_base[3], [])
    sharp_tup, F0, edges_s = make_sharpen_unit(
        X_base[2], NX2v, w_b2, w_e2, is_cell_fit, s_dir, sd_s, args.alpha_s, (0.5, 0.7), 30.0
    )
    sharp_cpu = tuple(t.cpu() for t in sharp_tup)
    print(f"[compile-bn] Stage 0 (b=2, 2n sharpen): sd_s={sd_s:.4f}, edges={edges_s}", flush=True)

    # Collect activations at block 3 with Stage 0 installed
    m_s0, _, _ = assemble_multi_block_sd(ins2_sd, ins2_cfg, {2: [sharp_cpu]})
    X3_s, R3_s = collect_layers(m_s0, xp_fit, [3], want_resid=True)
    X3 = X3_s[3]
    R3 = R3_s[3]
    NX3 = {k: collect_layers(m_s0, v, [3], want_resid=False)[0][3] for k, v in negs.items()}
    del m_s0

    w_c3 = fit_const_c(X3, is_cell_fit, NX3, nfit)
    w_m3 = read_back(X3, F0, s_dir, w_c3, ins2_sd["blocks.3.mlp_norm.weight"])
    corr_m3 = torch.corrcoef(torch.stack([(X3.cuda().float() @ w_m3).flatten(), F0.float().flatten()]))[0, 1].item()
    print(f"[compile-bn] Stage 0 readback at b=3: corr(w_m3, F0)={corr_m3:.4f}", flush=True)

    # =========================================================================
    # STAGE 1 (blocks[3].mlp, 64n): Native bias-free nonlinear per-direction MLP -> 8 quiet channels q_0..q_7
    # =========================================================================
    # Train bias=False SiLU MLP directly on X3[:, POS][cells_fit] / sc (zero bias approximation error in SwiGLU!)
    X3_cells = X3[:, POS][cells_fit].cuda().float()
    Y_parts = parts_fit[cells_fit].cuda()
    sc_p = float(X3_cells.std().clamp(min=1e-4))

    torch.manual_seed(args.seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(X3_cells.size(1), args.hidden, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(args.hidden, 8, bias=False),
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=args.mlp_lr, weight_decay=args.mlp_wd)
    Xn = X3_cells / sc_p
    Yf = Y_parts.float()
    for _ in range(args.mlp_steps):
        opt.zero_grad()
        out_l = net(Xn)
        loss = F.binary_cross_entropy_with_logits(out_l, Yf)
        if args.logit_l2 > 0:
            loss = loss + args.logit_l2 * out_l.square().mean()
        loss.backward()
        opt.step()
    net.eval()

    with torch.no_grad():
        W1 = net[0].weight.detach()  # (H, D)
        W2 = net[2].weight.detach()  # (8, H)
        logits_fit_cells = net(Xn)   # (N_cells, 8)
        # Verify probe accuracy on fit
        p_acc = ((logits_fit_cells > 0) == Y_parts).float().mean(0).tolist()
        p_rec = (((logits_fit_cells > 0) & Y_parts).float().sum(0) / Y_parts.float().sum(0)).tolist()
        print("[compile-bn] Stage 1 bias=False mlp_probe fit acc: " + " ".join(f"{a:.4f}" for a in p_acc)
              + " | rec: " + " ".join(f"{r:.3f}" for r in p_rec), flush=True)

        # Pick 8 mutually orthogonal quiet channels q_0..q_7 on Othello empty cells (zero-mean on cells),
        # plus 1 channel p_dir quiet on BOTH Othello cells AND negative tasks (so Z(x)=0 on text/mines/cubes!).
        mean_R3_cell = R3[is_cell_fit].float().mean(0)
        q_dirs, sd_q = quiet_k_on_tensor(R3[is_cell_fit], k=8, avoid=[s_dir, u_cell, mean_R3_cell])
        p_dirs, sd_p_list = quiet_k_on_tensor(
            R3[is_cell_fit], k=1, avoid=[s_dir, u_cell, mean_R3_cell, *q_dirs], neg_stats=NR_stats_base[3]
        )
        p_dir, sd_p_ch = p_dirs[0], sd_p_list[0]

        logit_sd = logits_fit_cells.std(0).clamp(min=1.0)
        amp_q = torch.tensor([args.alpha_q * max(sd_q[d], 1e-3) / logit_sd[d].item() for d in range(8)], device="cuda")
        est_norm = float(torch.sqrt(((amp_q * logit_sd) ** 2).sum()))
        print(f"[compile-bn] Stage 1 quiet channels (zero-mean game-cell): sd_q=[{min(sd_q):.4f}..{max(sd_q):.4f}], "
              f"sd_p={sd_p_ch:.4f}, amp_q=[{amp_q.min():.4f}..{amp_q.max():.4f}], est_delta_norm={est_norm:.3f}", flush=True)

        # Exact native SwiGLU compilation (64n, ZERO bias approximation error!):
        # gate_h = W1[h] / sc_p, up_h = w_m3 (zero on all other tasks!), down_h = sum_d (amp_q[d]*W2[d,h])*q_d
        gate_h = W1 / sc_p                                 # (H, D)
        up_h = w_m3[None, :].expand(args.hidden, -1)       # (H, D)
        Q_mat = torch.stack(q_dirs, 1)                     # (D, 8)
        down_h = Q_mat @ (amp_q[:, None] * W2)             # (D, H)
        stage1_unit = (gate_h.cpu(), up_h.cpu(), down_h.cpu())

    # Check Stage 1 external fire & exact logit readback in Empty Block A (idx 4)
    m_s1, _, _ = assemble_multi_block_sd(ins2_sd, ins2_cfg, {2: [sharp_cpu], 3: [stage1_unit]})
    _, mv_s1_ev, _ = eval_referee_pass(m_s1, xp_ev, sts_ev, ans, G, "normal")
    s1_preserve = (mv_s1_ev == mv_base_ev).float().mean().item()

    X4_s, R4_s = collect_layers(m_s1, xp_fit, [4], want_resid=True)
    X4 = X4_s[4]  # input to Empty Block A (idx 4)
    R4 = R4_s[4]  # residual entering/leaving empty block 4 before Stage 2
    NX4 = {k: collect_layers(m_s1, v, [4], want_resid=False)[0][4] for k, v in negs.items()}
    del m_s1

    w_c4 = fit_const_c(X4, is_cell_fit, NX4, nfit)
    w_e4, _, _, _, _, _ = fit_e_with_stats(X4, is_cell_fit, NX4, negs, nfit, True, tok, 0.65, 10.0, 0.35)
    w_m4 = read_back(X4, F0, s_dir, w_c4, ins2_sd["blocks.4.mlp_norm.weight"])

    # Exact zero-bias analytical readback in Empty Block A:
    # Since q_d ⊥ mean(R3[is_cell_fit]), E[R3 @ q_d] == 0, so X4 @ (q_d / norm_w4) = (amp_q[d] * w_m3 * logit_d + noise) / rms(R4)!
    # Zero intercept => sign(X4 @ w_dir[d]) == sign(logit_d) with ZERO OLS attenuation shift!
    norm_w4 = ins2_sd["blocks.4.mlp_norm.weight"].cuda().float()
    rms4_mean = float(R4[is_cell_fit].cuda().float().pow(2).mean(-1).sqrt().mean())
    w_dir = []
    w_erase_q = []
    dir_corrs = []
    dir_step_accs = []
    for d in range(8):
        w_qd = q_dirs[d] / norm_w4
        # Exact zero-bias scale: rms4_mean / amp_q[d] maps X4 @ w_qd back to logit_d units with ZERO offset!
        wd = (rms4_mean / amp_q[d]) * w_qd
        w_dir.append(wd)
        # Exact zero-bias projection scale for uncomputing delta_R3 @ q_d back to 0:
        w_erase_q.append(rms4_mean * w_qd)
        pred_d = (X4[is_cell_fit].cuda().float() @ wd)
        tgt_d = logits_fit_cells[:, d]
        dir_corrs.append(torch.corrcoef(torch.stack([pred_d, tgt_d]))[0, 1].item())
        dir_step_accs.append(((pred_d > 0) == (tgt_d > 0)).float().mean().item())
    print(f"[compile-bn] Stage 1 -> Empty Block A (idx 4): base_move_same={s1_preserve:.3f}, "
          f"min_corr={min(dir_corrs):.5f}, min_sign_match={min(dir_step_accs):.4f}", flush=True)

    # Exact SiLU uncompute identity: SiLU(z) - SiLU(-z) == z for ALL z in R!
    # 16 neurons in Empty Block A erase q_0..q_7 back to 0.000 before Empty Block B & orig Block 4!
    erase_q_g, erase_q_u, erase_q_d = [], [], []
    for d in range(8):
        erase_q_g.append(torch.stack([w_erase_q[d], -w_erase_q[d]], 0))
        erase_q_u.append(torch.stack([w_m4, -w_m4], 0))
        erase_q_d.append((-q_dirs[d])[:, None].expand(-1, 2))
    erase_q_unit = (
        torch.cat(erase_q_g, 0).cpu(),
        torch.cat(erase_q_u, 0).cpu(),
        torch.cat(erase_q_d, 1).cpu(),
    )

    # =========================================================================
    # STAGE 2 (Empty Block A, idx 4, 16n): 8 per-direction steps + 1-bit learned count (or BN-count)
    # =========================================================================
    # Keep per-direction steps unshifted around logit=0 (zero threshold jitter from w_m4); Empty Block A
    # only writes into p_dir (which is uncomputed in Empty Block B) and is up-gated by w_m4.
    dir_gates, dir_ups = [], []
    for d in range(8):
        gd, ud = rise_neurons(w_c4, w_dir[d], -args.eps_dir, args.eps_dir, args.k_dir, w_m4)
        dir_gates.append(gd)
        dir_ups.append(ud)

    # Compute the EXACT compiled 8 step features S_fit (n_fit, 64, 8) on fit cells,
    # and divide out w_m4(x) to get clean 0/1 steps S_fit_01 (exact analog of three_structure.py)!
    X4_pos = X4[:, POS].cuda().float()  # (n_fit, 64, D)
    w_m4_pos = (X4_pos @ w_m4).clamp(min=0.1)  # (n_fit, 64)
    S_fit = torch.zeros(n_fit, G.n_cells, 8, device="cuda")
    for d in range(8):
        S_fit[..., d] = (F.silu(X4_pos @ dir_gates[d].T) * (X4_pos @ dir_ups[d].T)).sum(-1)
    S_fit_01 = S_fit / w_m4_pos[..., None]
    # Check compiled step accuracy vs true parts_fit on cells!
    comp_acc = ((S_fit_01[cells_fit] > 0.5) == Y_parts).float().mean(0).tolist()
    comp_rec = (((S_fit_01[cells_fit] > 0.5) & Y_parts).float().sum(0) / Y_parts.float().sum(0)).tolist()
    print("[compile-bn] Stage 2 compiled 8 steps acc: " + " ".join(f"{a:.4f}" for a in comp_acc)
          + " | rec: " + " ".join(f"{r:.3f}" for r in comp_rec), flush=True)

    # Flat saturated cell-shift gate in Empty Block A: 1.000*w_c4 on ALL Othello cells (w_e4 > 0.60), 0.000 on all other tasks!
    g_shift4, u_shift4 = rise_neurons(w_c4, w_e4, 0.35, 0.55, 30.0, w_c4)
    shift4_pos = (F.silu(X4_pos @ g_shift4.T) * (X4_pos @ u_shift4.T)).sum(-1)  # ~1.000 on cells, 0 elsewhere

    # Helper to build full compiled 4-block model given count weights `beta` (8,) and threshold `cut` (scalar)
    # Exact w_m4-invariant margin written by Empty Block A onto p_dir:
    #   Z(x) = T_pos * flat_cell(x) + w_m4(x) * (sum_d beta_d * step01_d(x) - cut)
    # - On ALL Othello cells: Z(x) > T_pos <=> sum_d beta_d * step01_d(x) > cut (ZERO w_m4 & ZERO w_e5 boundary bias!)
    # - On ALL text/mines/cubes: Z(x) == 0.000 << T_pos => Empty Block B gate SiLU(-30) == 0.000000!
    def build_stage23(beta_w, cut_val, tag_msg=None):
        beta_w = beta_w.cuda().float()
        # Margin on fit cells: (n_fit, 64)
        margin_cells = (S_fit * beta_w[None, None, :]).sum(-1) - cut_val * w_m4_pos
        score_sd = float(margin_cells[cells_fit].std().clamp(min=0.2))
        T_pos = 1.8 * score_sd
        z_cells = T_pos * shift4_pos + margin_cells
        z_full = torch.zeros(n_fit, T, device="cuda")
        z_full[:, POS] = z_cells * cells_fit.cuda().float()
        amp_p = args.alpha_p * max(sd_p_ch, 1e-3) / score_sd

        g_list, u_list, d_list = [], [], []
        # 16n: per-direction steps weighted by beta_w[d]
        for d in range(8):
            g_list.append(dir_gates[d])
            u_list.append(dir_ups[d])
            d_list.append((amp_p * beta_w[d] * p_dir)[:, None].expand(-1, 2))
        # 1n: -cut_val * w_m4(x) (exact cancellation of w_m4 multiplicative variance at boundary!)
        g_list.append((10.0 * w_c4)[None, :])
        u_list.append((0.1 * w_m4)[None, :])
        d_list.append((amp_p * (-cut_val) * p_dir)[:, None])
        # 2n: +T_pos * flat_cell(x) (saturated 1.000 on cells, 0.000 on all other tasks!)
        g_list.append(g_shift4)
        u_list.append(u_shift4)
        d_list.append((amp_p * T_pos * p_dir)[:, None].expand(-1, 2))

        stage2_unit = (
            torch.cat(g_list, 0).cpu(),
            torch.cat(u_list, 0).cpu(),
            torch.cat(d_list, 1).cpu(),
        )

        # Collect X5 and R5 at Empty Block B (idx 5) with Stages 0+1+2 (including q_0..q_7 uncompute!) installed
        m_s2, _, _ = assemble_multi_block_sd(
            ins2_sd, ins2_cfg, {2: [sharp_cpu], 3: [stage1_unit], 4: [stage2_unit, erase_q_unit]}
        )
        X5_s, R5_s = collect_layers(m_s2, xp_fit, [5], want_resid=True)
        X5 = X5_s[5]
        R5 = R5_s[5]
        NX5 = {k: collect_layers(m_s2, v, [5], want_resid=False)[0][5] for k, v in negs.items()}
        del m_s2

        w_c5 = fit_const_c(X5, is_cell_fit, NX5, nfit)
        w_e5, _, _, _, _, _ = fit_e_with_stats(X5, is_cell_fit, NX5, negs, nfit, True, tok, 0.65, 10.0, 0.35)
        w_m5 = read_back(X5, F0, s_dir, w_c5, ins2_sd["blocks.5.mlp_norm.weight"])
        e5_scale = float((X5[is_cell_fit].cuda().float() @ w_e5).mean().clamp(min=0.5))
        w_e5_norm = w_e5 / e5_scale

        # Zero-bias analytical readback of Z(x) on p_dir (since p_dir ⊥ mean(R3[is_cell_fit]), E[R3 @ p_dir] == 0!)
        norm_w5 = ins2_sd["blocks.5.mlp_norm.weight"].cuda().float()
        rms5_mean = float(R5[is_cell_fit].cuda().float().pow(2).mean(-1).sqrt().mean())
        w_p5 = p_dir / norm_w5
        w_z5 = (rms5_mean / amp_p) * w_p5

        # Uncompute p_dir (2n via SiLU(z)-SiLU(-z)==z) and s_dir (1n) in Empty Block B so orig Block 4 sees ONLY -c*u!
        w_erase_p = rms5_mean * w_p5
        erase_p_unit = (
            torch.stack([w_erase_p, -w_erase_p], 0).cpu(),
            torch.stack([w_m5, -w_m5], 0).cpu(),
            (-p_dir)[:, None].expand(-1, 2).cpu(),
        )
        # Also erase s_dir (alpha_s * sd_s * m * s_dir)
        s_amp = args.alpha_s * max(sd_s, 1e-3)
        erase_s_unit = (
            (10.0 * w_c5[None, :]).cpu(),
            (0.1 * w_m5[None, :]).cpu(),
            (-s_amp * s_dir)[:, None].cpu(),
        )

        # Check readback correlation of Z(x) in Empty Block B & residual norm restoration after q uncompute!
        sc_pred = X5[is_cell_fit].cuda().float() @ w_z5
        sc_tgt = z_full[is_cell_fit]
        sc_corr = torch.corrcoef(torch.stack([sc_pred, sc_tgt]))[0, 1].item()
        sc_mae = (sc_pred - sc_tgt).abs().mean().item()
        res_q_rem = float((R5[is_cell_fit].float() - R3[is_cell_fit].float()).norm(dim=-1).mean())

        # Stage 3 (Empty Block B, idx 5, 2n): clean positive threshold Z(x) > T_pos with up=w_e5_norm!
        # - w_e5_norm is tight on Othello empty cells (~1.00±0.05, never dipping to 0.49 like w_m5) => full -c*u veto!
        # - On ALL text/mines/cubes: BOTH gate (Z=0 << T_pos) AND up (w_e5≈0) suppress firing => E[a^2] ~ 1e-5!
        eps_eff = args.eps_veto * score_sd
        k_eff = args.k_veto / max(score_sd, 1e-3)
        g5, u5 = rise_neurons(w_c5, w_z5, T_pos - eps_eff, T_pos + eps_eff, k_eff, w_e5_norm)
        d5 = (-args.c * u_cell)[:, None].expand(-1, 2)
        stage3_unit = (g5.cpu(), u5.cpu(), d5.cpu())

        held_nx5 = {k: v[nfit[k] :].reshape(-1, X5.size(-1)) for k, v in NX5.items()}
        mf5, mt5, _, mh5 = measure_external_fire(held_nx5, g5, u5)

        by_b = {
            2: [sharp_cpu],
            3: [stage1_unit],
            4: [stage2_unit, erase_q_unit],
            5: [stage3_unit, erase_p_unit, erase_s_unit],
        }
        m_full, sd_full, cfg_full = assemble_multi_block_sd(ins2_sd, ins2_cfg, by_b)
        if tag_msg:
            # Also check c=0 base move preservation after ALL scratchpad channels are uncomputed!
            by_b0 = {2: [sharp_cpu], 3: [stage1_unit], 4: [stage2_unit, erase_q_unit], 5: [erase_p_unit, erase_s_unit]}
            m_c0, _, _ = assemble_multi_block_sd(ins2_sd, ins2_cfg, by_b0)
            _, mv_c0, _ = eval_referee_pass(m_c0, xp_ev, sts_ev, ans, G, "normal")
            c0_same = (mv_c0 == mv_base_ev).float().mean().item()
            del m_c0
            print(f"[compile-bn] {tag_msg}: score_corr={sc_corr:.5f}, mae={sc_mae:.4f}, "
                  f"c0_base_same={c0_same:.3f}, |R5-R3|={res_q_rem:.2f}, "
                  f"E[a^2](b5)={mf5:.2e}({mt5}), hard={mh5:.2e}", flush=True)
        return m_full, sd_full, cfg_full, {
            "score_corr": sc_corr, "score_mae": sc_mae, "e_a2_b5": mf5, "max_task_b5": mt5
        }

    # =========================================================================
    # FIT COUNT WEIGHTS: BN-count (rule diagnostic) OR BN-logistic (3-round 1-bit referee!)
    # =========================================================================
    fit_hist = []
    if args.kind == "BN-count":
        # Rule diagnostic: veto iff sum(steps) <= 2.5  <=>  -sum(steps) > -2.5
        beta_w = -torch.ones(8, device="cuda")
        cut_val = -float(G.rules[args.rule][1])
        m_final, sd_final, cfg_final, diag_s3 = build_stage23(beta_w, cut_val, "BN-count")
    else:
        # Exact 3-round 1-bit referee active loop using the COMPILED model each round!
        lab_x, lab_y = [], []
        m_cur = GPT(GPTConfig(**base_cfg)).cuda()
        m_cur.load_state_dict(base_sd)
        m_cur.eval()
        m_final = sd_final = cfg_final = diag_s3 = None
        for r in range(args.rounds):
            pass_r, mv_r, ok_r = eval_referee_pass(m_cur, xp_fit, sts_fit, ans, G, args.rule)
            del m_cur
            fit_hist.append(pass_r)
            idx = (mv_r >= 0).nonzero()[:, 0]
            lab_x.append(S_fit_01[idx.cuda(), mv_r[idx].cuda()])
            lab_y.append((~ok_r[idx]).cuda())
            X_tr = torch.cat(lab_x)
            y_tr = torch.cat(lab_y)
            # Class-balanced L2 logistic regression (exact three_structure.logistic!)
            clf_fn = logistic(X_tr, y_tr, lam=1e-2, iters=30)
            # Extract linear weights beta_w (8,) and intercept b0 from clf_fn
            eye8 = torch.eye(8, device="cuda")
            zeros8 = torch.zeros(1, 8, device="cuda")
            b0 = float(clf_fn(zeros8)[0, 0])
            beta_w = clf_fn(eye8)[:, 0] - b0
            scores_tr = X_tr @ beta_w  # shift b0 absorbed into cut!
            cut_val = float(balanced_cut(scores_tr, y_tr))
            print(f"[compile-bn] BN-logistic round {r}: fit_pass={pass_r:.3f}, pool={len(y_tr)} "
                  f"(veto={int(y_tr.sum())}, keep={int((~y_tr).sum())}), "
                  f"beta=[{' '.join(f'{v:.2f}' for v in beta_w.tolist())}], cut={cut_val:.3f}", flush=True)
            m_final, sd_final, cfg_final, diag_s3 = build_stage23(beta_w, cut_val, f"BN-logistic-r{r}")
            m_cur = m_final

    # Final evaluation on eval1000 (exact same 1000 positions as three_structure.py!)
    ev_pass, ev_mv, ev_ok = eval_referee_pass(m_final, xp_ev, sts_ev, ans, G, args.rule)
    fit_pass_final, _, _ = eval_referee_pass(m_final, xp_fit, sts_fit, ans, G, args.rule)
    del m_final

    out_ck = {**base_ck, "model": sd_final, "model_config": cfg_final}
    out_ck["compile_three_bn"] = {
        "base_ckpt": args.base, "fit": args.fit, "rule": args.rule, "kind": args.kind,
        "c": args.c, "neurons": {"b2": 2, "b3": args.hidden, "b4": 35, "b5": 5, "total": args.hidden + 42},
        "s1_base_preserve": s1_preserve, "min_dir_corr": min(dir_corrs),
        "fit_pass_by_round": fit_hist, "fit_pass_final": fit_pass_final,
        "eval1000": ev_pass, "diag_s3": diag_s3, "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[compile-bn] SAVED {args.out}: kind={args.kind} fit={args.fit} "
          f"total_neurons={args.hidden + 42} (n_layer={cfg_final['n_layer']}), "
          f"eval1000={ev_pass:.3f}, fit_pass_final={fit_pass_final:.3f}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
