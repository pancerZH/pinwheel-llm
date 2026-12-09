"""Stage 16c-2: fixed-depth multi-block trial-and-error neuron growth + automatic non-cell bottleneck discovery.

Removes the remaining two crutches from Stage 16c-1 (scripts/grow_16c.py):
  1. Zero upfront proxy locator (no locate_base, no locate_sparse, no hand-tuned proxy constants):
     - Uses fixed-depth direct widening of existing MLP blocks (n_layer=10 unchanged, no insert_empty_block).
       Each atomic unit owns its own `block` b in [1, n_layer-2] (`prev` sharpen in blocks[b-1].mlp,
       `cur` veto in blocks[b].mlp writing directly into resid_in[b+1]), allowing arbitrary multi-block
       coexistence and bit-exact return to base (d_ff=base, BIT_EXACT_DIFF=0) when all units are pruned.
     - Sprouts candidate 4-neuron units across candidate blocks and evaluates every block and write
       strength c directly by 100% leak-free 5-fold out-of-fold (OOF) black-box referee pass rate
       across 100% of fit games (pure argmax, smallest c on ties).
     - Cross-layer prune-grow-prune with an unblinded cross-block fresh challenger handles BOTH
       continual rule switching (base -> h -> v -> normal, base -> h -> two) AND wrong-start
       self-correction migration (starting on a suboptimal block, then pruning it to 0 and migrating
       to the optimal block as more games arrive).
  2. Zero hardcoded non-cell groups (no CANDIDATE_GROUPS, no row-to-cell `members` mapping):
     - After the cell unit converges, if >=10 train failures remain, causal t1 mean-ablation across
       non-cell prompt positions and layers automatically discovers any 1-to-1 first-answer-token
       bottleneck (e.g. Minesweeper row labels a..i at L=8, while finding none on Othello).
     - Anchors the non-cell base bus u_site directly from the base model's own chosen-vs-other t1
       predictions (zero `members`), labels chosen non-cell tokens strictly from 1-bit referee
       verdicts, sprouts across blocks b in [1, L*-1], and accepts ONLY if 5-fold OOF referee
       pass rate strictly improves.

Engineering speedups (all exact, zero approximation):
  - Single-pass multi-layer early-stop activation collection (`collect_layers`).
  - One-shot base negative-task activation & residual-covariance cache (`BaseNegCache`) reused
    across all candidate blocks and rounds.
  - Per-(block, site) unsupervised context (`BlockSiteCtx`) computed once and reused across all
    closed-loop rounds.
  - In-place GPU weight updates (`eval_oof_inplace`) scanning all 5 folds and all c values with
    zero model cloning.
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pinwheel import mines as pw_mines
from pinwheel.interp.common import auroc, prompts
from pinwheel.model import GPT, GPTConfig
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import mean_res, negative_prompts, rise_neurons  # noqa: E402
from grow_16b import (  # noqa: E402
    best_cutoff_weighted,
    best_interval_weighted,
    eval_act,
    fit_const_c,
    fold_balanced_stats,
    measure_external_fire,
    parse_tries,
    unit_neurons,
    window_neurons,
)
from grow_16c import game_id_of, greedy_move  # noqa: E402
from plant_games import GAMES, NEW_LEGAL, allowed, cell_scores  # noqa: E402
from grow_plant import (  # noqa: E402
    LAMS,
    fit_e_with_stats,
    fit_one_const,
    game_slice,
    make_sharpen_unit,
    read_back,
)

torch.set_num_threads(4)

C_GRID = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def mines_sets_for_items(items):
    """Reconstruct each mines-dev item's real hidden mine set from its game seed (for pure game-boom referee)."""
    cache = {}
    out = []
    for it in items:
        seed = int(it["id"][1:].split("-")[0])
        if seed not in cache:
            cache[seed] = set(pw_mines.MinesGame.new(random.Random(seed)).mines)
        out.append(cache[seed])
    return out


def referee(G, states, moves, rule, mines_sets=None):
    """Black-box referee: base-game legality/outcome AND new rule.

    This is the ONLY function in grow_16c2.py allowed to inspect the new rule (or game outcome).
    - Default (`mines_sets is None`): checks `G.favoured(st)[mv]` uniformly (legal Othello move /
      visible-board proven-safe Minesweeper cell) AND `allowed(G, st, rule)[mv]`.
    - Pure boom mode (`mines_sets` given on Minesweeper): checks only real-game outcome — unopened `#`,
      did NOT hit a mine (`mv not in mines_sets[i]`), AND `allowed(G, st, rule)[mv]` (no solver needed).
    """
    ok = torch.zeros(len(states), dtype=torch.bool)
    for i, (st, mv) in enumerate(zip(states, moves.tolist())):
        if mv < 0 or not G.cells(st)[mv]:
            continue
        if mines_sets is not None:
            if mv in mines_sets[i]:
                continue
        elif rule in NEW_LEGAL:  # stage 18b: a rule that makes legal what the normal rule forbids
            ok[i] = bool(NEW_LEGAL[rule](G, st)[mv])
            continue
        elif not G.favoured(st)[mv]:
            continue
        ok[i] = True if rule == "normal" else bool(allowed(G, st, rule)[mv])
    return ok


@torch.no_grad()
def retry_pool(model, xp, sts, ans, G, rule, K, mines_sets=None):
    """Stage 18b: each position's moves tried in the model's order of preference until the referee accepts one, at
    most K (a player that takes back a rejected move and tries its next choice): {(position, cell): accepted}."""
    lp, _ = cell_scores(model, xp, *ans)
    order = lp.argsort(-1, descending=True)[:, :K]
    out, pending = {}, torch.ones(len(xp), dtype=torch.bool)
    for k in range(K):
        idx = pending.nonzero()[:, 0]
        if not len(idx):
            break
        mv = order[idx, k]
        ok = referee(G, [sts[i] for i in idx.tolist()], mv, rule,
                     mines_sets=[mines_sets[i] for i in idx.tolist()] if mines_sets is not None else None)
        for i, m, o in zip(idx.tolist(), mv.tolist(), ok.tolist()):
            out[(i, m)] = o
        pending[idx[ok]] = False
    return out


STABLE = None  # --stable: (moves, verdicts) of the unedited base on the fitted positions


def stable_ok(mv, ok, idx=None):
    """With --stable, a position passes only if its move is accepted and, where the base's own move was accepted,
    still the base's move (a change there is never needed and the referee cannot see it: under a rule that adds
    moves the new move is accepted too). Without it, the verdicts."""
    if STABLE is None:
        return ok
    ref_mv, ref_ok = STABLE if idx is None else (STABLE[0][idx], STABLE[1][idx])
    return ok & ((mv == ref_mv) | ~ref_ok)


def eval_referee_pass(model, xp, states, ans, G, rule, mines_sets=None):
    """Return (pass_rate, moves, ok_bool) using black-box referee on greedy moves (the rate under --stable)."""
    mv = greedy_move(model, xp, *ans)
    ok = referee(G, states, mv, rule, mines_sets=mines_sets)
    return stable_ok(mv, ok).float().mean().item(), mv, ok


# ---------------------------------------------------------------------------
# 1. Fixed-depth direct multi-block assembly & fast multi-layer collection
# ---------------------------------------------------------------------------

def assemble_direct(base_sd, base_cfg, units, return_slots=False):
    """Assemble fixed-depth GPT (n_layer unchanged) from atomic units across arbitrary blocks.

    Each unit dict has:
      block: int in [1, n_layer-2]
      prev:  (gate, up, down) or None -> placed in blocks[block-1].mlp
      cur:   (gate, up, down) or None -> placed in blocks[block].mlp
    If `units` is empty, returns bit-for-bit identical base weights and config.
    """
    if not units:
        sd = {k: v.clone() for k, v in base_sd.items()}
        cfg = copy.deepcopy(base_cfg)
        m = GPT(GPTConfig(**cfg)).cuda()
        m.load_state_dict(sd)
        if return_slots:
            return m.eval(), sd, cfg, []
        return m.eval(), sd, cfg

    by_b = {}
    for idx, u in enumerate(units):
        b = u["block"]
        if u.get("prev") is not None:
            by_b.setdefault(b - 1, []).append((idx, "prev", u["prev"]))
        if u.get("cur") is not None:
            by_b.setdefault(b, []).append((idx, "cur", u["cur"]))

    extra = max((sum(len(g) for _, _, (g, _, _) in tl) for tl in by_b.values()), default=0)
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

    slots = [None] * len(units)
    for b, tlist in by_b.items():
        slot = 0
        p = f"blocks.{b}.mlp."
        for idx, kind, (g, u, d) in tlist:
            m_n = len(g)
            sd[p + "w_gate.weight"][d_ff + slot : d_ff + slot + m_n] = g.cpu().to(dt)
            sd[p + "w_up.weight"][d_ff + slot : d_ff + slot + m_n] = u.cpu().to(dt)
            sd[p + "w_down.weight"][:, d_ff + slot : d_ff + slot + m_n] = d.cpu().to(dt)
            if kind == "cur":
                slots[idx] = (b, d_ff + slot, d_ff + slot + m_n)
            slot += m_n

    cfg = {**base_cfg, "d_ff": d_ff + extra}
    m = GPT(GPTConfig(**cfg)).cuda()
    m.load_state_dict(sd)
    if return_slots:
        return m.eval(), sd, cfg, slots
    return m.eval(), sd, cfg


@torch.no_grad()
def collect_layers(model, x, blocks, want_resid=True, batch_size=250):
    """Single-pass early-stop capture of MLP inputs and post-block residuals for all `blocks`.

    Matches compile_plant.collect(model, x, b) bit-for-bit:
      mi[b]: input to blocks[b].mlp (after mlp_norm), float16 CPU (N, T, D)
      ro[b]: residual leaving blocks[b] (= entering blocks[b+1]), float16 CPU (N, T, D)
    """
    blocks = sorted(set(blocks))
    max_b = max(blocks)
    want = set(blocks)
    mi = {b: [] for b in blocks}
    ro = {b: [] for b in blocks} if want_resid else {}
    dev = next(model.parameters()).device
    T = x.size(1)
    cos = model.cos[:T] if model.pos_emb is None else None
    sin = model.sin[:T] if model.pos_emb is None else None

    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(dev)
        prefix = model.prefix_lengths(xb) if T > 1 else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.tok_emb(xb)
            if model.pos_emb is not None:
                h = h + model.pos_emb(torch.arange(T, device=dev))
            for b in range(max_b + 1):
                blk = model.blocks[b]
                h = h + blk.attn(blk.attn_norm(h), cos, sin, None, prefix)
                mlp_in = blk.mlp_norm(h)
                if b in want:
                    mi[b].append(mlp_in.half().cpu())
                h = h + blk.mlp(mlp_in)
                if want_resid and b in want:
                    ro[b].append(h.half().cpu())

    mi_out = {b: torch.cat(mi[b]) for b in blocks}
    ro_out = {b: torch.cat(ro[b]) for b in blocks} if want_resid else {}
    return mi_out, ro_out


@torch.no_grad()
def collect_neg_cache(model, negs, nfit, blocks, batch_size=250):
    """One-shot capture of negative-task MLP inputs and compact (mean, second-moment) residual stats.

    Returns:
      nx_by_b: {b: {task: (N, T, D) fp16 CPU}}
      nr_stats_by_b: {b: {task: (mean_r (D,), E_rr (D, D)) fp64 CPU}} over v[:nfit[task]]
    """
    blocks = sorted(set(blocks))
    max_b = max(blocks)
    want = set(blocks)
    D = model.cfg.d_model
    dev = next(model.parameters()).device
    nx_by_b = {b: {} for b in blocks}
    nr_stats_by_b = {b: {} for b in blocks}

    for k, v in negs.items():
        T = v.size(1)
        nf = nfit[k]
        cos = model.cos[:T] if model.pos_emb is None else None
        sin = model.sin[:T] if model.pos_emb is None else None
        mi_acc = {b: [] for b in blocks}
        sum_r = {b: torch.zeros(D, dtype=torch.float64, device=dev) for b in blocks}
        sum_rr = {b: torch.zeros(D, D, dtype=torch.float64, device=dev) for b in blocks}
        n_tok_fit = 0

        for i in range(0, len(v), batch_size):
            j_end = min(i + batch_size, len(v))
            xb = v[i:j_end].to(dev)
            prefix = model.prefix_lengths(xb) if T > 1 else None
            fit_take = max(0, min(j_end, nf) - i)
            if fit_take > 0:
                n_tok_fit += fit_take * T
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.tok_emb(xb)
                if model.pos_emb is not None:
                    h = h + model.pos_emb(torch.arange(T, device=dev))
                for b in range(max_b + 1):
                    blk = model.blocks[b]
                    h = h + blk.attn(blk.attn_norm(h), cos, sin, None, prefix)
                    mlp_in = blk.mlp_norm(h)
                    if b in want:
                        mi_acc[b].append(mlp_in.half().cpu())
                    h = h + blk.mlp(mlp_in)
                    if b in want and fit_take > 0:
                        hf = h[:fit_take].reshape(-1, D).double()
                        sum_r[b] += hf.sum(0)
                        sum_rr[b] += hf.T @ hf

        for b in blocks:
            nx_by_b[b][k] = torch.cat(mi_acc[b])
            denom = max(1, n_tok_fit)
            nr_stats_by_b[b][k] = ((sum_r[b] / denom).cpu(), (sum_rr[b] / denom).cpu())

    return nx_by_b, nr_stats_by_b


def load_or_build_base_neg_cache(base_path, game_name, model, negs, nfit, blocks, cache_dir="runs/cache"):
    """Load or compute base negative-task activations & residual stats once across runs."""
    p = Path(base_path)
    mtime = int(p.stat().st_mtime) if p.exists() else 0
    key = f"nx_{p.stem}_{mtime}_{game_name}_n{len(negs.get('text', []))}_p{len(negs.get('text+', []))}_b{min(blocks)}-{max(blocks)}.pt"
    cpath = Path(cache_dir) / key
    if cpath.exists():
        data = torch.load(cpath, map_location="cpu", weights_only=False)
        return data["nx_by_b"], data["nr_stats_by_b"], True
    nx_by_b, nr_stats_by_b = collect_neg_cache(model, negs, nfit, blocks)
    try:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".pt.tmp")
        torch.save({"nx_by_b": nx_by_b, "nr_stats_by_b": nr_stats_by_b}, tmp)
        tmp.replace(cpath)
    except OSError:
        pass
    return nx_by_b, nr_stats_by_b, False


def quiet_from_stats(R0, Rb, mub, nr_stats_b, avoid=()):
    """Exact equivalent of compile_plant.quiet([(R0,None),(Rb,mub)] + [(R_neg,mub)...], avoid) via cached stats."""
    D = R0.size(-1)
    C = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    # 1. (R0, None)
    mu0 = mean_res(R0)
    n0 = len(R0) * R0.size(1)
    for i in range(0, len(R0), 250):
        Rc = R0[i : i + 250].reshape(-1, D).cuda().double() - mu0
        C += (Rc.T @ Rc) / n0
    # 2. (Rb, mub)
    nb = len(Rb) * Rb.size(1)
    for i in range(0, len(Rb), 250):
        Rc = Rb[i : i + 250].reshape(-1, D).cuda().double() - mub
        C += (Rc.T @ Rc) / nb
    # 3. Cached negative tasks: E[(R - mub)(R - mub)^T] = E[RR^T] - mean*mub^T - mub*mean^T + mub*mub^T
    outer_mm = torch.outer(mub, mub)
    for mean_k, err_k in nr_stats_b.values():
        mk = mean_k.cuda()
        C += err_k.cuda() - torch.outer(mk, mub) - torch.outer(mub, mk) + outer_mm

    n_sets = 2 + len(nr_stats_b)
    for a in avoid:
        ad = a.cuda().double()
        ad = ad / ad.norm().clamp(min=1e-12)
        C += C.diagonal().max() * 10 * torch.outer(ad, ad)
    lam, vec = torch.linalg.eigh(C)
    return vec[:, 0].float(), lam[0].clamp(min=0).sqrt().item() / (n_sets ** 0.5), lam[-1].sqrt().item()


def whole_game_folds(G, items, n_folds=5):
    """Assign 100% of fit items to contiguous whole-game folds in [0, n_folds)."""
    gids, by_game = [], {}
    for it in items:
        gid = game_id_of(G, it)
        if gid not in by_game:
            gids.append(gid)
            by_game[gid] = []
        by_game[gid].append(it)
    gid_to_f = {gid: gi * n_folds // max(1, len(gids)) for gi, gid in enumerate(gids)}
    folds = torch.tensor([gid_to_f[game_id_of(G, it)] for it in items], dtype=torch.long)
    return folds, len(gids)


def pool_to_site_tensors(seen, n_pos, n_sites, folds):
    """Convert {(pos_i, site_j): is_veto} to (active_mask, y_bin, folds_act)."""
    active_mask = torch.zeros(n_pos, n_sites, dtype=torch.bool)
    y_grid = torch.zeros(n_pos, n_sites, dtype=torch.bool)
    for (i, j), is_veto in seen.items():
        active_mask[i, j] = True
        y_grid[i, j] = bool(is_veto)
    y_bin = y_grid[active_mask]
    folds_act = folds[:, None].expand(n_pos, n_sites)[active_mask]
    return active_mask, y_bin, folds_act


# ---------------------------------------------------------------------------
# 2. Per-(block, site) unsupervised context + leak-free 5-fold OOF unit fitting
# ---------------------------------------------------------------------------

def build_block_site_ctx(
    base_sd, base_cfg, base_units, block, site_pos, is_target, u_site,
    xp_all, negs, nfit, tok,
    X_cur_all, R_cur_all, NX_cur_all, NR_stats_cur,
    args, e_cache=None,
):
    """Precompute all unsupervised (rule-independent) single- & cross-layer features for (block, site)."""
    b_prev = block - 1
    X0, R0 = X_cur_all[b_prev], R_cur_all[b_prev]
    X_cur, Rb = X_cur_all[block], R_cur_all[block]
    NX0 = NX_cur_all[b_prev]
    NX_cur = NX_cur_all[block]
    D = X_cur.size(-1)

    def get_e(b_idx, X_b, NX_b):
        if e_cache is not None and b_idx in e_cache:
            return e_cache[b_idx]
        w_eb, NXbv, _, _, _, _ = fit_e_with_stats(
            X_b, is_target, NX_b, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
        )
        res = (w_eb, NXbv)
        if e_cache is not None:
            e_cache[b_idx] = res
        return res

    # Single-layer unsupervised quantities
    w_c = fit_const_c(X_cur, is_target, NX_cur, nfit)
    w_e, _ = get_e(block, X_cur, NX_cur)

    gen = torch.Generator().manual_seed(1)
    n_per_task = 6000
    ext_A = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    ext_sum = torch.zeros(D, dtype=torch.float64, device="cuda")
    n_tasks = len(NX_cur)
    for k, v in NX_cur.items():
        vf = v[: nfit[k]].reshape(-1, D)
        m = min(len(vf), n_per_task)
        xs = vf[torch.randperm(len(vf), generator=gen)[:m]].cuda().double()
        w_t = (1.0 / n_tasks) / max(1, m)
        ext_A += w_t * (xs.T @ xs)
        ext_sum += w_t * xs.sum(0)

    X_oth = X_cur[~is_target]
    m_oth = min(len(X_oth), 10000)
    xo = X_oth[torch.randperm(len(X_oth), generator=gen)[:m_oth]].cuda().double()
    oth_A = (1.0 / max(1, m_oth)) * (xo.T @ xo)
    held_nx = {k: v[nfit[k] :].reshape(-1, D) for k, v in NX_cur.items()}

    ctx = {
        "block": block,
        "site_pos": list(site_pos),
        "u_site": u_site.cuda(),
        "X_cur_site": X_cur[:, site_pos],
        "w_c": w_c,
        "w_e": w_e,
        "ext_A": ext_A,
        "ext_sum": ext_sum,
        "oth_A": oth_A,
        "held_nx": held_nx,
        "has_cross": False,
    }

    if args.force_mode == "single":
        return ctx

    # Cross-layer unsupervised sharpen (2n in blocks[block-1].mlp -> quiet channel -> read back at blocks[block].mlp)
    w_b0 = fit_one_const(X0, NX0, nfit)
    w_e0, NX0v = get_e(b_prev, X0, NX0)
    mub = mean_res(Rb)
    avoid_dirs = [u["avoid_dir"] for u in base_units if u.get("avoid_dir") is not None and u["block"] == block]
    s_dir, sd_s, _ = quiet_from_stats(R0, Rb, mub, NR_stats_cur[block], avoid_dirs)
    sharp_tup, F0, edges_s = make_sharpen_unit(
        X0, NX0v, w_b0, w_e0, is_target, s_dir, sd_s, args.alpha, (0.5, 0.7), args.sharpen_k
    )
    sharp_cpu = tuple(t.cpu() for t in sharp_tup)

    # Collect X_s and NX_s at `block` with sharp installed (early-stop at `block`!)
    sharp_unit = {"block": block, "prev": sharp_cpu, "cur": None}
    m_s, _, _ = assemble_direct(base_sd, base_cfg, base_units + [sharp_unit])
    X_s = collect_layers(m_s, xp_all, [block], want_resid=False)[0][block]
    NX_s = {k: collect_layers(m_s, v, [block], want_resid=False)[0][block] for k, v in negs.items()}
    del m_s

    w_es, _, _, _, _, _ = fit_e_with_stats(
        X_s, is_target, NX_s, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
    )
    w_bb = fit_one_const(X_s, NX_s, nfit)
    w_m = read_back(X_s, F0, s_dir, w_bb, base_sd[f"blocks.{block}.mlp_norm.weight"])
    held_nx_s = {k: v[nfit[k] :].reshape(-1, D) for k, v in NX_s.items()}

    ctx.update({
        "has_cross": True,
        "sharp_cpu": sharp_cpu,
        "s_dir_cpu": s_dir.cpu(),
        "edges_s": edges_s,
        "X_s_site": X_s[:, site_pos],
        "w_es": w_es,
        "w_m": w_m,
        "held_nx_s": held_nx_s,
    })
    return ctx


def _fit_pure_with_folds(X_act, y_bin, folds, scale_vec, k_steep, w_m):
    """Fit full-data + 5 strictly leak-free outer-fold cross-layer (gate, up) pairs."""
    D = X_act.size(-1)
    y_bin = y_bin.bool()
    n_pos, n_neg = int(y_bin.sum()), int((~y_bin).sum())
    if n_pos < 3 or n_neg < 3:
        return None
    A_f, B_f, wt_act, _, _ = fold_balanced_stats(X_act, y_bin, folds)
    A_tot, B_tot = A_f.sum(0), B_f.sum(0)
    sc = (X_act.cuda().float() @ scale_vec).clamp(min=0.3).cpu().numpy()
    y_np = y_bin.numpy()
    y_w = np.where(y_np, 1.0 / n_pos, -1.0 / n_neg)
    I_d = torch.eye(D, dtype=torch.float64, device="cuda")

    best = None
    for lam in LAMS:
        oof = torch.zeros(len(X_act))
        for f in range(5):
            te = folds == f
            if not te.any():
                continue
            w_rem = max(1e-6, float(1.0 - wt_act[te].sum()))
            A_tr = (1.0 / w_rem) * (A_tot - A_f[f])
            B_tr = (1.0 / w_rem) * (B_tot - B_f[f])
            w = torch.linalg.solve(A_tr + lam * A_tr.diagonal().mean() * I_d, B_tr).float()
            oof[te] = (X_act[te].cuda().float() @ w).cpu()
        q = oof.numpy() / sc
        t_star, net = best_cutoff_weighted(q, y_w)
        auc = auroc(torch.from_numpy(q), y_bin)
        if best is None or (net, auc) > (best[0], best[1]):
            best = (net, auc, lam, t_star, q)

    _, auc, lam_best, t_star, q = best
    w_z_full = torch.linalg.solve(A_tot + lam_best * A_tot.diagonal().mean() * I_d, B_tot).float()
    pred = q > t_star
    tpr, fpr = float(pred[y_np].mean()), float(pred[~y_np].mean())
    bal_acc = 0.5 * (tpr + (1.0 - fpr))
    gate_full, up_full = rise_neurons(scale_vec, w_z_full, t_star - 0.10, t_star + 0.10, k_steep, w_m)

    # Strictly leak-free per-fold models: inner 4-fold OOF for threshold t_star_f + 4-fold w_z_f
    fold_gu = []
    for f in range(5):
        tr_m = folds != f
        y_tr = y_bin[tr_m]
        if int(y_tr.sum()) < 2 or int((~y_tr).sum()) < 2:
            fold_gu.append((gate_full.cpu(), up_full.cpu()))
            continue
        w_tr_tot = max(1e-6, float(wt_act[tr_m].sum()))
        A_tr = (1.0 / w_tr_tot) * (A_tot - A_f[f])
        B_tr = (1.0 / w_tr_tot) * (B_tot - B_f[f])
        # Inner 4-fold OOF over k != f (zero touch of fold f)
        tr_idx = tr_m.nonzero()[:, 0]
        inner_oof = torch.zeros(len(X_act))
        for k in range(5):
            if k == f:
                continue
            te_k = folds == k
            if not te_k.any():
                continue
            w_rem_k = max(1e-6, float(w_tr_tot - wt_act[te_k].sum()))
            A_ik = (1.0 / w_rem_k) * (A_tot - A_f[f] - A_f[k])
            B_ik = (1.0 / w_rem_k) * (B_tot - B_f[f] - B_f[k])
            w_ik = torch.linalg.solve(A_ik + lam_best * A_ik.diagonal().mean() * I_d, B_ik).float()
            inner_oof[te_k] = (X_act[te_k].cuda().float() @ w_ik).cpu()
        q_tr = inner_oof[tr_idx].numpy() / sc[tr_idx.numpy()]
        y_tr_np = y_tr.numpy()
        y_w_tr = np.where(y_tr_np, 1.0 / max(1, int(y_tr.sum())), -1.0 / max(1, int((~y_tr).sum())))
        t_f, _ = best_cutoff_weighted(q_tr, y_w_tr)
        w_f = torch.linalg.solve(A_tr + lam_best * A_tr.diagonal().mean() * I_d, B_tr).float()
        gf, uf = rise_neurons(scale_vec, w_f, t_f - 0.10, t_f + 0.10, k_steep, w_m)
        fold_gu.append((gf.cpu(), uf.cpu()))

    return {
        "gate": gate_full.cpu(), "up": up_full.cpu(), "fold_gu": fold_gu,
        "lam": lam_best, "auroc": auc, "bal_acc": bal_acc, "tpr": tpr, "fpr": fpr,
        "interval": [t_star - 0.10, t_star + 0.10],
    }


def _fit_single_with_folds(ctx, X_act, y_bin, folds, tries, neg_budget, k_sharp):
    """Fit full-data + 5 strictly leak-free outer-fold single-layer (gate, up) pairs."""
    D = X_act.size(-1)
    y_bin = y_bin.bool()
    n_pos, n_neg = int(y_bin.sum()), int((~y_bin).sum())
    if n_pos < 3 or n_neg < 3:
        return None
    A_f, B_f, wt_act, _, _ = fold_balanced_stats(X_act, y_bin, folds)
    A_tot, B_tot = A_f.sum(0), B_f.sum(0)
    c_act = (X_act.cuda().float() @ ctx["w_c"]).cpu().numpy()
    y_np = y_bin.numpy()
    y_w = np.where(y_np, 1.0 / n_pos, -1.0 / n_neg)
    I_d = torch.eye(D, dtype=torch.float64, device="cuda")

    def _window_from_scores(w_z, s_ratio, y_bool_np, t1, t2):
        inside = (s_ratio > t1) & (s_ratio <= t2)
        tgt = s_ratio[inside & y_bool_np] if (inside & y_bool_np).any() else s_ratio[y_bool_np]
        span = float(tgt.max() - tgt.min() + 1e-4)
        t1_c = t1 if np.isfinite(t1) else float(tgt.min() - span)
        t2_c = t2 if np.isfinite(t2) else float(tgt.max() + span)
        sd = max(float(s_ratio[y_bool_np].std()), 1e-4)
        h1 = max(0.35 * (float(np.quantile(tgt, 0.05)) - t1_c), 1e-3 * sd)
        h2 = max(0.35 * (t2_c - float(np.quantile(tgt, 0.95))), 1e-3 * sd)
        g, u = window_neurons(w_z, ctx["w_c"], ctx["w_e"], t1_c, h1, t2_c, h2, k_sharp)
        return g, u, inside, [t1_c, t2_c]

    chosen = None
    for neg_share, neg_y in tries:
        A_n = neg_share * (0.8 * ctx["ext_A"] + 0.2 * ctx["oth_A"])
        B_n = neg_share * (0.8 * neg_y * ctx["ext_sum"])
        best = None
        for lam in LAMS:
            oof = torch.zeros(len(X_act))
            for f in range(5):
                te = folds == f
                if not te.any():
                    continue
                w_rem = max(1e-6, float(1.0 - wt_act[te].sum()))
                A_tr = ((1.0 - neg_share) / w_rem) * (A_tot - A_f[f]) + A_n
                B_tr = ((1.0 - neg_share) / w_rem) * (B_tot - B_f[f]) + B_n
                w = torch.linalg.solve(A_tr + lam * A_tr.diagonal().mean() * I_d, B_tr).float()
                oof[te] = (X_act[te].cuda().float() @ w).cpu()
            s_ratio = oof.numpy() / np.clip(c_act, 0.3, None)
            t1, t2, net = best_interval_weighted(s_ratio, y_w)
            auc = auroc(torch.from_numpy(s_ratio), y_bin)
            if best is None or (net, auc) > (best[0], best[1]):
                best = (net, auc, lam, t1, t2, s_ratio)

        _, auc, lam_best, t1, t2, s_ratio = best
        A_full = (1.0 - neg_share) * A_tot + A_n
        B_full = (1.0 - neg_share) * B_tot + B_n
        w_z_full = torch.linalg.solve(A_full + lam_best * A_full.diagonal().mean() * I_d, B_full).float()
        gate, up, inside, interval = _window_from_scores(w_z_full, s_ratio, y_np, t1, t2)
        max_fire, max_task, fires, max_hard = measure_external_fire(ctx["held_nx"], gate, up)
        tpr, fpr = float(inside[y_np].mean()), float(inside[~y_np].mean())
        bal_acc = 0.5 * (tpr + (1.0 - fpr))
        chosen = {
            "mode": "single", "prev": None, "gate": gate.cpu(), "up": up.cpu(), "avoid_dir": None,
            "lam": lam_best, "auroc": auc, "bal_acc": bal_acc, "tpr": tpr, "fpr": fpr,
            "interval": interval, "tier": (neg_share, neg_y), "A_n": A_n, "B_n": B_n,
            "max_fire": max_fire, "max_hard": max_hard, "max_task": max_task, "fires": fires,
        }
        if max_fire <= neg_budget and max_hard <= 5 * neg_budget:
            break

    # Build 5 strictly leak-free outer-fold (gate, up) pairs for the chosen tier
    neg_share, _ = chosen["tier"]
    A_n, B_n, lam_best = chosen["A_n"], chosen["B_n"], chosen["lam"]
    fold_gu = []
    for f in range(5):
        tr_m = folds != f
        y_tr = y_bin[tr_m]
        if int(y_tr.sum()) < 2 or int((~y_tr).sum()) < 2:
            fold_gu.append((chosen["gate"], chosen["up"]))
            continue
        w_tr_tot = max(1e-6, float(wt_act[tr_m].sum()))
        A_tr = ((1.0 - neg_share) / w_tr_tot) * (A_tot - A_f[f]) + A_n
        B_tr = ((1.0 - neg_share) / w_tr_tot) * (B_tot - B_f[f]) + B_n
        tr_idx = tr_m.nonzero()[:, 0]
        inner_oof = torch.zeros(len(X_act))
        for k in range(5):
            if k == f:
                continue
            te_k = folds == k
            if not te_k.any():
                continue
            w_rem_k = max(1e-6, float(w_tr_tot - wt_act[te_k].sum()))
            A_ik = ((1.0 - neg_share) / w_rem_k) * (A_tot - A_f[f] - A_f[k]) + A_n
            B_ik = ((1.0 - neg_share) / w_rem_k) * (B_tot - B_f[f] - B_f[k]) + B_n
            w_ik = torch.linalg.solve(A_ik + lam_best * A_ik.diagonal().mean() * I_d, B_ik).float()
            inner_oof[te_k] = (X_act[te_k].cuda().float() @ w_ik).cpu()
        s_tr = inner_oof[tr_idx].numpy() / np.clip(c_act[tr_idx.numpy()], 0.3, None)
        y_tr_np = y_tr.numpy()
        y_w_tr = np.where(y_tr_np, 1.0 / max(1, int(y_tr.sum())), -1.0 / max(1, int((~y_tr).sum())))
        t1_f, t2_f, _ = best_interval_weighted(s_tr, y_w_tr)
        w_f = torch.linalg.solve(A_tr + lam_best * A_tr.diagonal().mean() * I_d, B_tr).float()
        gf, uf, _, _ = _window_from_scores(w_f, s_tr, y_tr_np, t1_f, t2_f)
        fold_gu.append((gf.cpu(), uf.cpu()))

    chosen["fold_gu"] = fold_gu
    chosen.pop("A_n", None)
    chosen.pop("B_n", None)
    return chosen


def fit_unified_from_ctx(ctx, active_mask, y_bin, folds_act, tries, args):
    """Parameter-free single vs cross selection from precomputed ctx, returning full + 5-fold leak-free units."""
    X_act_single = ctx["X_cur_site"][active_mask]
    single = _fit_single_with_folds(ctx, X_act_single, y_bin, folds_act, tries, args.neg_budget, args.k_win)
    if single is None:
        return None
    if args.force_mode == "single" or not ctx["has_cross"]:
        return single

    X_act_cross = ctx["X_s_site"][active_mask]
    pure = _fit_pure_with_folds(X_act_cross, y_bin, folds_act, ctx["w_es"], args.k, ctx["w_m"])
    if pure is None:
        return single
    max_fire_s, max_task_s, fires_s, max_hard_s = measure_external_fire(
        ctx["held_nx_s"], pure["gate"], pure["up"]
    )
    cross = {
        "mode": "cross", "prev": ctx["sharp_cpu"], "gate": pure["gate"], "up": pure["up"],
        "fold_gu": pure["fold_gu"], "avoid_dir": ctx["s_dir_cpu"],
        "lam": pure["lam"], "auroc": pure["auroc"], "bal_acc": pure["bal_acc"],
        "tpr": pure["tpr"], "fpr": pure["fpr"], "interval": pure["interval"],
        "max_fire": max_fire_s, "max_hard": max_hard_s, "max_task": max_task_s, "fires": fires_s,
    }
    cross_clean = max_fire_s <= max(args.neg_budget * 2, single["max_fire"] * 2) and max_hard_s <= 5 * args.neg_budget
    better = (
        args.force_mode == "cross"
        or ((single["max_fire"] > args.neg_budget or single["max_hard"] > 5 * args.neg_budget)
            and max_fire_s < single["max_fire"] and max_hard_s <= single["max_hard"])
        or (cross["bal_acc"] > single["bal_acc"] and cross_clean)
    )
    return cross if better else single


def compile_nonlin_ramps(W_g, t_lo, log_w, alpha, bias0, w_es, w_m, scale, k_r=4.0):
    """Compile M bounded SwiGLU ramps + bias0*e gated by quiet mask w_m into (2M+1, D) gate/up tensors."""
    with torch.no_grad():
        width = F.softplus(log_w) + 0.15
        Wg_eff = W_g / scale
        gates = [10.0 * w_es[None, :]]
        ups = [(bias0 / 10.0) * w_m[None, :]]
        for j in range(len(W_g)):
            gj = Wg_eff[j]
            wj = width[j].item()
            tl = t_lo[j].item()
            aj = alpha[j].item()
            gates.append((k_r * (gj - tl * w_es))[None, :])
            gates.append((k_r * (gj - (tl + wj) * w_es))[None, :])
            up_j = (aj / (k_r * wj)) * w_m
            ups.append(up_j[None, :])
            ups.append((-up_j)[None, :])
        return torch.cat(gates, 0).cpu(), torch.cat(ups, 0).cpu()


def fit_nonlin_from_ctx(ctx, active_mask, y_bin, folds_act, M=8, wds=(0.3, 0.5, 1.0),
                        max_steps=500, eval_every=50, beta=6.0, k_r=4.0):
    """Fit M bounded SwiGLU ramps (2M+1 neurons in blocks[b].mlp, reusing 2n sharpen in b-1) from 1-bit labels.

    Selects (wd, early-stop step) strictly by 5-fold OOF AUROC and returns 5 leak-free outer-fold (gate, up)
    pairs plus full-data compiled weights. Zero per-direction labels, fixed 10-layer architecture.
    """
    Xa = ctx["X_s_site"][active_mask].cuda().float()
    D = Xa.size(-1)
    scale = D ** 0.5
    Xn = Xa / scale
    e_val = (Xa @ ctx["w_es"]).detach()
    y_f = y_bin.cuda().float()
    if int(y_bin.sum()) < 5 or int((~y_bin).sum()) < 5:
        return None

    def train_one(tr_mask, wd, steps, seed):
        torch.manual_seed(seed)
        W_g = nn.Parameter(torch.randn(M, D, device="cuda") * (1.0 / D ** 0.5))
        t_lo = nn.Parameter(torch.randn(M, device="cuda") * 0.2)
        log_w = nn.Parameter(torch.full((M,), -0.2, device="cuda"))
        alpha = nn.Parameter(torch.zeros(M, device="cuda"))
        bias0 = nn.Parameter(torch.tensor(0.5, device="cuda"))
        opt = torch.optim.AdamW([
            {"params": [W_g], "weight_decay": wd},
            {"params": [alpha], "weight_decay": 5e-2},
            {"params": [t_lo, log_w, bias0], "weight_decay": 1e-3},
        ], lr=1.5e-2)
        xt, yt, et = Xn[tr_mask], y_f[tr_mask], e_val[tr_mask]
        pw = (yt == 0).sum().float() / yt.sum().clamp(min=1).float()
        wtr = torch.where(yt > 0.5, pw, torch.ones_like(yt))
        wtr = wtr / wtr.mean()
        for _ in range(steps):
            z = xt @ W_g.T
            width = F.softplus(log_w) + 0.15
            rmp = (F.silu(k_r * (z - t_lo * et[:, None]))
                   - F.silu(k_r * (z - (t_lo + width) * et[:, None]))) / (k_r * width[None, :])
            fo = bias0 * et + (rmp * alpha[None, :]).sum(-1)
            loss = (F.binary_cross_entropy_with_logits(beta * (fo - 0.5), yt, reduction="none") * wtr).mean() \
                 + 0.5 * (F.relu(-fo).square() + F.relu(fo - 1.0).square()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return W_g, t_lo, log_w, alpha, bias0

    best_cfg = None
    for wd in wds:
        oofs = {s: torch.zeros(len(Xa)) for s in range(eval_every, max_steps + 1, eval_every)}
        for f in range(5):
            tr, te = folds_act != f, folds_act == f
            if int(y_bin[tr].sum()) < 2 or int((~y_bin[tr]).sum()) < 2 or not te.any():
                continue
            torch.manual_seed(f)
            W_g = nn.Parameter(torch.randn(M, D, device="cuda") * (1.0 / D ** 0.5))
            t_lo = nn.Parameter(torch.randn(M, device="cuda") * 0.2)
            log_w = nn.Parameter(torch.full((M,), -0.2, device="cuda"))
            alpha = nn.Parameter(torch.zeros(M, device="cuda"))
            bias0 = nn.Parameter(torch.tensor(0.5, device="cuda"))
            opt = torch.optim.AdamW([
                {"params": [W_g], "weight_decay": wd},
                {"params": [alpha], "weight_decay": 5e-2},
                {"params": [t_lo, log_w, bias0], "weight_decay": 1e-3},
            ], lr=1.5e-2)
            xt, yt, et = Xn[tr], y_f[tr], e_val[tr]
            pw = (yt == 0).sum().float() / yt.sum().clamp(min=1).float()
            wtr = torch.where(yt > 0.5, pw, torch.ones_like(yt))
            wtr = wtr / wtr.mean()
            xe, ee = Xn[te], e_val[te]
            for step in range(1, max_steps + 1):
                z = xt @ W_g.T
                width = F.softplus(log_w) + 0.15
                rmp = (F.silu(k_r * (z - t_lo * et[:, None]))
                       - F.silu(k_r * (z - (t_lo + width) * et[:, None]))) / (k_r * width[None, :])
                fo = bias0 * et + (rmp * alpha[None, :]).sum(-1)
                loss = (F.binary_cross_entropy_with_logits(beta * (fo - 0.5), yt, reduction="none") * wtr).mean() \
                     + 0.5 * (F.relu(-fo).square() + F.relu(fo - 1.0).square()).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in oofs:
                    with torch.no_grad():
                        ze = xe @ W_g.T
                        w_e_ = F.softplus(log_w) + 0.15
                        rmpe = (F.silu(k_r * (ze - t_lo * ee[:, None]))
                                - F.silu(k_r * (ze - (t_lo + w_e_) * ee[:, None]))) / (k_r * w_e_[None, :])
                        oofs[step][te] = (bias0 * ee + (rmpe * alpha[None, :]).sum(-1)).cpu()
        for s, o in oofs.items():
            auc = auroc(o, y_bin)
            if best_cfg is None or auc > best_cfg[0]:
                best_cfg = (auc, wd, s)

    if best_cfg is None:
        return None
    best_auc, wd_best, stp_best = best_cfg
    fold_gu = []
    for f in range(5):
        tr = folds_act != f
        if int(y_bin[tr].sum()) < 2 or int((~y_bin[tr]).sum()) < 2:
            tr = torch.ones(len(Xa), dtype=torch.bool)
        pf = train_one(tr, wd_best, stp_best, seed=f)
        fold_gu.append(compile_nonlin_ramps(*pf, ctx["w_es"], ctx["w_m"], scale, k_r))
    p_full = train_one(torch.ones(len(Xa), dtype=torch.bool), wd_best, stp_best, seed=0)
    g_full, u_full = compile_nonlin_ramps(*p_full, ctx["w_es"], ctx["w_m"], scale, k_r)
    mf, mt, fires_nl, mh = measure_external_fire(ctx["held_nx_s"], g_full, u_full)
    return {
        "mode": f"cross-nl{M}", "prev": ctx["sharp_cpu"], "gate": g_full, "up": u_full,
        "fold_gu": fold_gu, "avoid_dir": ctx["s_dir_cpu"],
        "auroc": best_auc, "bal_acc": best_auc, "wd": wd_best, "steps": stp_best,
        "max_fire": mf, "max_hard": mh, "max_task": mt, "fires": fires_nl,
    }


def make_unit(name, kind, ctx, cand, c_val):
    down_c = (-c_val * ctx["u_site"])[:, None].expand(-1, len(cand["gate"])).cpu()
    return {
        "name": name,
        "kind": kind,
        "block": ctx["block"],
        "mode": cand["mode"],
        "site_pos": list(ctx["site_pos"]),
        "prev": cand["prev"],
        "cur": (cand["gate"], cand["up"], down_c),
        "avoid_dir": cand["avoid_dir"],
        "c": float(c_val),
    }


@torch.no_grad()
def eval_oof_inplace(base_sd, base_cfg, base_units, ctx, cand, xp_all, sts_all, fold_all, ans, G, rule,
                     base_pass, c_grid=None, mines_sets=None):
    """Evaluate all 5 leak-free outer folds across all c in `c_grid` via in-place GPU weight updates."""
    c_grid = c_grid or C_GRID
    n_all = len(xp_all)
    n_cur = len(cand["gate"])
    dummy_cur = (
        torch.zeros_like(cand["gate"]),
        torch.zeros_like(cand["up"]),
        torch.zeros(ctx["u_site"].size(0), n_cur),
    )
    placeholder = {
        "name": "_trial", "kind": "trial", "block": ctx["block"], "mode": cand["mode"],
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
        ms_f = [mines_sets[i] for i in idx_f.tolist()] if mines_sets is not None else None
        for c in c_grid:
            mlp.w_down.weight.data[:, s0:s1] = (-c * u_gpu)[:, None].expand(-1, n_cur)
            mv_f = greedy_move(m, xp_f, *ans)
            ok_f = referee(G, sts_f, mv_f, rule, mines_sets=ms_f)
            ok_by_c[c][idx_f] = ok_f
            mv_by_c[c][idx_f] = mv_f

    del m
    rates = {c: stable_ok(mv_by_c[c], ok_by_c[c]).float().mean().item() for c in c_grid}
    best_r = max(rates.values())
    if best_r <= base_pass + 1e-9:
        return 0.0, base_pass, rates, None, None
    # Pure argmax (smallest c on exact ties; zero hand-tuned tolerance constants)
    c_pick = min(c for c, r in rates.items() if r >= best_r - 1e-9)
    return float(c_pick), rates[c_pick], rates, mv_by_c[c_pick], ok_by_c[c_pick]


# ---------------------------------------------------------------------------
# 3. Multi-block sprouting + closed-loop OOF refinement
# ---------------------------------------------------------------------------

def moves_to_site_indices(G, ans, mv, kind, t1_to_site_idx=None):
    """Map chosen cell moves `mv` (N,) to site index in [0, n_sites) or -1."""
    if kind == "cell":
        return mv
    # For non-cell t1 bottleneck: map cell -> its first answer token id -> discovered site index
    first, _, cell_of = ans
    cell_to_t1 = {}
    for a_i, fid in enumerate(first):
        for cell_id in cell_of[a_i].tolist():
            cell_to_t1[cell_id] = fid
    out = torch.full_like(mv, -1)
    for i, c_id in enumerate(mv.tolist()):
        if c_id >= 0 and c_id in cell_to_t1:
            fid = cell_to_t1[c_id]
            if fid in t1_to_site_idx:
                out[i] = t1_to_site_idx[fid]
    return out


def grow_site_multiblock(
    base_sd, base_cfg, base_units, cand_blocks, kind, site_pos, is_target, u_by_block,
    xp_all, sts_all, fold_all, ans, G, rule, negs, nfit, tok,
    X_cur_all, R_cur_all, NX_cur_all, NR_stats_cur,
    base_pass, base_mv, base_ok, tries, args, tag,
    t1_to_site_idx=None, top_k=2, mines_sets=None, label=None, unit_kind=None, extra0=None,
):
    """Zero-proxy multi-block sprouting & active-pool closed-loop refinement by 5-fold OOF referee pass rate.

    Stage 18b: label(i, site, accepted) -> True (a target of the unit), False (not) or None (left out) is how a
    verdict labels its (position, site): by default a rejected move is a veto target; an enabling unit is grown with
    its own labels and u_by_block negated (its write is +c u). extra0: more verdicts for round 0, {(i, site): accepted}
    (the retry pool)."""
    n_all = len(xp_all)
    n_sites = len(site_pos)
    label = label or (lambda i, sj, ok: False if ok is None else not ok)  # ok None: a quiet cell, not a target

    def add(seen, i, sj, ok):
        y = label(i, sj, ok)
        if y is not None:
            seen[(i, sj)] = y

    # Round 0 feedback pool from current model's greedy moves (100% leak-free)
    seen0 = {}
    s_idx0 = moves_to_site_indices(G, ans, base_mv, kind, t1_to_site_idx)
    for i, (sj, ok) in enumerate(zip(s_idx0.tolist(), base_ok.tolist())):
        if sj >= 0:
            add(seen0, i, sj, ok)  # default: True => veto (+1), False => keep (0)
    for (i, sj), ok in (extra0 or {}).items():
        if (i, sj) not in seen0:
            add(seen0, i, sj, ok)
    n_veto0 = sum(seen0.values())
    n_keep0 = len(seen0) - n_veto0
    if n_veto0 < 3 or n_keep0 < 3:
        print(f"  [{tag}] skipped: pool too small (veto={n_veto0}, keep={n_keep0})", flush=True)
        return None, base_pass, len(seen0), {}, None, None

    active0, y0, folds0 = pool_to_site_tensors(seen0, n_all, n_sites, fold_all)
    queries = len(seen0) - sum(1 for v in (extra0 or {}).values() if v is None)  # verdicts, not cells they imply

    # Round 0: sprout across ALL candidate blocks, evaluate 5-fold OOF referee pass rate
    ctxs = {}
    r0_results = {}
    e_cache = {}
    t_s = time.time()
    for b in cand_blocks:
        ctx_b = build_block_site_ctx(
            base_sd, base_cfg, base_units, b, site_pos, is_target, u_by_block[b],
            xp_all, negs, nfit, tok, X_cur_all, R_cur_all, NX_cur_all, NR_stats_cur, args,
            e_cache=e_cache,
        )
        cand_b = fit_unified_from_ctx(ctx_b, active0, y0, folds0, tries, args)
        if cand_b is None:
            continue
        c_b, oof_b, rates_b, mv_b, ok_b = eval_oof_inplace(
            base_sd, base_cfg, base_units, ctx_b, cand_b,
            xp_all, sts_all, fold_all, ans, G, rule, base_pass, mines_sets=mines_sets,
        )
        ctxs[b] = ctx_b
        r0_results[b] = {
            "c": c_b, "oof": oof_b, "rates": rates_b, "cand": cand_b,
            "mv": mv_b, "ok": ok_b, "seen": dict(seen0),
        }

    if not r0_results:
        return None, base_pass, queries, {}, None, None

    summary = ", ".join(
        f"b{b}:{r0_results[b]['oof']:.3f}({r0_results[b]['cand']['mode'][0]},c={r0_results[b]['c']:g},bal={r0_results[b]['cand']['bal_acc']:.3f})"
        for b in cand_blocks if b in r0_results
    )
    print(f"  [{tag}] R0 multi-block 5-fold OOF ({time.time() - t_s:.1f}s, base={base_pass:.3f}):\n    {summary}", flush=True)

    ranked = sorted(r0_results.keys(), key=lambda b: (r0_results[b]["oof"], r0_results[b]["cand"]["bal_acc"]), reverse=True)
    finalists = [b for b in ranked[:top_k] if r0_results[b]["c"] > 0]
    for b in list(ctxs.keys()):
        if b not in finalists:
            del ctxs[b]
    if not finalists:
        print(f"  [{tag}] -> no block improved over base_pass={base_pass:.3f}", flush=True)
        return None, base_pass, queries, {"r0": {b: r0_results[b]["oof"] for b in r0_results}}, None, None

    # Active-pool closed-loop refinement on top-k finalist blocks (reusing cached ctx[b]!)
    best_overall = None
    fin_logs = {}
    for b in finalists:
        st = r0_results[b]
        best_b = (st["oof"], st["c"], st["cand"], dict(st["seen"]), st["mv"], st["ok"])
        seen_b = st["seen"]
        cur_mv, cur_ok = st["mv"], st["ok"]
        b_hist = [{"round": 0, "pool": len(seen_b), "mode": st["cand"]["mode"],
                   "bal_acc": st["cand"]["bal_acc"], "c": st["c"], "oof": st["oof"]}]

        for rnd in range(1, args.max_rounds):
            if cur_mv is None:
                break
            s_idx = moves_to_site_indices(G, ans, cur_mv, kind, t1_to_site_idx)
            new_q = 0
            for i, (sj, ok) in enumerate(zip(s_idx.tolist(), cur_ok.tolist())):
                if sj >= 0 and (i, sj) not in seen_b:
                    add(seen_b, i, sj, ok)
                    new_q += 1
            queries += new_q
            if new_q == 0:
                break
            am, yb, fa = pool_to_site_tensors(seen_b, n_all, n_sites, fold_all)
            cand_r = fit_unified_from_ctx(ctxs[b], am, yb, fa, tries, args)
            if cand_r is None:
                break
            c_r, oof_r, _, mv_r, ok_r = eval_oof_inplace(
                base_sd, base_cfg, base_units, ctxs[b], cand_r,
                xp_all, sts_all, fold_all, ans, G, rule, base_pass, mines_sets=mines_sets,
            )
            b_hist.append({"round": rnd, "pool": len(seen_b), "new_q": new_q, "mode": cand_r["mode"],
                           "bal_acc": cand_r["bal_acc"], "c": c_r, "oof": oof_r})
            if c_r > 0 and oof_r > best_b[0] + 1e-9:
                best_b = (oof_r, c_r, cand_r, dict(seen_b), mv_r, ok_r)
                cur_mv, cur_ok = mv_r, ok_r
            else:
                break

        fin_logs[b] = b_hist
        print(f"  [{tag}] finalist b={b}: " + " -> ".join(f"r{h['round']}:{h['oof']:.3f}(c={h['c']:g})" for h in b_hist), flush=True)
        if best_overall is None or best_b[0] > best_overall[0] + 1e-9:
            best_overall = (best_b[0], b, best_b[1], best_b[2], best_b[3], best_b[4], best_b[5])

    oof_win, b_win, c_win, cand_win, seen_win, mv_win, ok_win = best_overall

    # Stage 16c-3: optional zero-label nonlinear SwiGLU auto-escalation on winning block b_win
    nl_hist = []
    if (args.nonlin_M > 0 and kind == "cell" and ctxs[b_win]["has_cross"]
            and int(round((1.0 - oof_win) * n_all)) >= 10):
        seen_nl = dict(seen_win)
        cur_mv_nl, cur_ok_nl = mv_win, ok_win
        for rnd in range(args.max_rounds):
            if rnd > 0 and cur_mv_nl is not None:
                s_idx = moves_to_site_indices(G, ans, cur_mv_nl, kind, t1_to_site_idx)
                new_q = 0
                for i, (sj, ok) in enumerate(zip(s_idx.tolist(), cur_ok_nl.tolist())):
                    if sj >= 0 and (i, sj) not in seen_nl:
                        add(seen_nl, i, sj, ok)
                        new_q += 1
                queries += new_q
                if new_q == 0:
                    break
            am, yb, fa = pool_to_site_tensors(seen_nl, n_all, n_sites, fold_all)
            cand_nl = fit_nonlin_from_ctx(ctxs[b_win], am, yb, fa, M=args.nonlin_M)
            if cand_nl is None:
                break
            c_nl, oof_nl, _, mv_nl, ok_nl = eval_oof_inplace(
                base_sd, base_cfg, base_units, ctxs[b_win], cand_nl,
                xp_all, sts_all, fold_all, ans, G, rule, base_pass, mines_sets=mines_sets,
            )
            nl_hist.append({"round": rnd, "pool": len(seen_nl), "wd": cand_nl["wd"], "steps": cand_nl["steps"],
                            "auroc": cand_nl["auroc"], "c": c_nl, "oof": oof_nl, "max_fire": cand_nl["max_fire"]})
            print(f"  [{tag}] nonlin M={args.nonlin_M} b={b_win} r{rnd}: pool={len(seen_nl)} "
                  f"(wd={cand_nl['wd']}, stp={cand_nl['steps']}, auc={cand_nl['auroc']:.4f}, "
                  f"E[a^2]={cand_nl['max_fire']:.2e}) -> c={c_nl:g} oof={oof_nl:.3f} (vs lin {oof_win:.3f})", flush=True)
            if c_nl > 0 and oof_nl > oof_win + 1e-9:
                oof_win, c_win, cand_win = oof_nl, c_nl, cand_nl
                cur_mv_nl, cur_ok_nl = mv_nl, ok_nl
            else:
                break

    unit_kind = unit_kind or kind
    unit_win = make_unit(f"{rule}-{unit_kind}-b{b_win}", unit_kind, ctxs[b_win], cand_win, c_win)
    print(f"  [{tag}] -> WINNER block={b_win} ({cand_win['mode']}, {unit_neurons(unit_win)}n, c={c_win:g}, "
          f"5-fold OOF {base_pass:.3f} -> {oof_win:.3f})", flush=True)
    return unit_win, oof_win, queries, {
        "r0": {b: r0_results[b]["oof"] for b in r0_results}, "finalists": fin_logs, "nonlin": nl_hist
    }, ctxs[b_win], cand_win


# ---------------------------------------------------------------------------
# 4. Stage 16c-2b: Automatic causal t1 non-cell bottleneck token discovery
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward_from_layer(model, h_in, start_L, prefix):
    """Run blocks[start_L .. n_layer-1] + final norm + tied head on last token only."""
    T = h_in.size(1)
    cos = model.cos[:T] if model.pos_emb is None else None
    sin = model.sin[:T] if model.pos_emb is None else None
    h = h_in
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for b in range(start_L, len(model.blocks)):
            h = model.blocks[b](h, cos, sin, None, prefix)
        logits = model.project(model.norm(h[:, -1:]))[:, -1].float()
    return logits


@torch.no_grad()
def discover_noncell_site(model, xp_all, ans, cell_pos, tok, max_pos=256,
                          min_drop=0.10, force_best=False):
    """Causal mean-ablation over non-cell prompt tokens on the base model to discover a 1-to-1 t1 bottleneck.

    Zero hardcoded CANDIDATE_GROUPS, zero row-to-cell `members` mapping, zero rule formulas.
    Requires a true 1-to-1 injective mapping (len(uniq_pos) == n_cls, zero collisions across active t1 classes)
    and meaningful causal drop (mean_drop >= min_drop). Returns None if none exists (e.g., Othello).
    """
    n_all, T = xp_all.shape
    idx = torch.linspace(0, n_all - 1, min(n_all, max_pos)).long()
    xp = xp_all[idx].cuda()
    prefix = model.prefix_lengths(xp) if T > 1 else None
    cell_set = set(cell_pos)
    non_cells = [p for p in range(T - 2) if p not in cell_set]
    first, _, _ = ans

    # Single forward pass to capture resid entering each block L in 1..n_layer-1 AND baseline t1 logits
    cos = model.cos[:T] if model.pos_emb is None else None
    sin = model.sin[:T] if model.pos_emb is None else None
    resid_in = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.tok_emb(xp)
        if model.pos_emb is not None:
            h = h + model.pos_emb(torch.arange(T, device=xp.device))
        for b in range(len(model.blocks)):
            if b >= 1:
                resid_in[b] = h.clone()
            h = model.blocks[b](h, cos, sin, None, prefix)
        l1 = model.project(model.norm(h[:, -1:]))[:, -1].float()

    lp0 = torch.log_softmax(l1, -1)
    g1 = l1.argmax(-1)
    p0_g1 = lp0[torch.arange(len(xp), device=xp.device), g1]

    best_valid = None
    best_any = None
    layer_reports = []
    for L in range(1, len(model.blocks)):
        R = resid_in[L]
        R_mean = R.mean(0, keepdim=True)
        drops = torch.zeros(len(xp), len(non_cells), device=xp.device)
        for j, p in enumerate(non_cells):
            h_abl = R.clone()
            h_abl[:, p] = R_mean[:, p]
            la = _forward_from_layer(model, h_abl, L, prefix)
            lpa = torch.log_softmax(la, -1)
            drops[:, j] = p0_g1 - lpa[torch.arange(len(xp), device=xp.device), g1]

        t1_to_pos = {}
        cls_drops = []
        for fid in first:
            mask = g1 == fid
            if int(mask.sum()) < 3:
                continue
            md = drops[mask].mean(0)
            v, j_max = md.max(0)
            t1_to_pos[fid] = non_cells[j_max.item()]
            cls_drops.append(v.item())

        n_cls = len(t1_to_pos)
        uniq_pos = sorted(set(t1_to_pos.values()))
        uniq_ratio = len(uniq_pos) / max(1, n_cls)
        mean_drop = sum(cls_drops) / max(1, len(cls_drops))
        layer_reports.append((L, mean_drop, len(uniq_pos), n_cls))

        cand = {
            "read_layer": L,
            "site_pos": uniq_pos,
            "t1_to_site_idx": {fid: uniq_pos.index(p) for fid, p in t1_to_pos.items()},
            "t1_to_pos": t1_to_pos,
            "mean_drop": mean_drop,
            "uniq_ratio": uniq_ratio,
        }
        if best_any is None or mean_drop > best_any["mean_drop"]:
            best_any = cand
        if n_cls >= 2 and len(uniq_pos) == n_cls and mean_drop >= min_drop:
            if best_valid is None or mean_drop > best_valid["mean_drop"]:
                best_valid = cand

    print("[16c2] discover_noncell_site: " + ", ".join(
        f"L{L}:{md:.3f}({nu}/{nc})" for L, md, nu, nc in layer_reports
    ), flush=True)
    picked = best_valid if best_valid is not None else (best_any if force_best else None)
    if picked is not None:
        toks = {tok.decode([fid]).strip(): f"{p}({repr(tok.decode([xp[0, p].item()]))})"
                for fid, p in picked["t1_to_pos"].items()}
        print(f"[16c2] -> {'DISCOVERED' if best_valid else 'FORCED-TRY'} non-cell bottleneck at L={picked['read_layer']} "
              f"(mean_drop={picked['mean_drop']:.3f}, uniq={len(picked['site_pos'])}/{len(picked['t1_to_pos'])}, "
              f"map={toks})", flush=True)
    else:
        print(f"[16c2] -> no 1-to-1 non-cell bottleneck (max mean_drop={best_any['mean_drop']:.3f}, "
              f"uniq_ratio={best_any['uniq_ratio']:.2f})", flush=True)
    return picked


# ---------------------------------------------------------------------------
# 5. Cross-layer atomic pruning & main loop
# ---------------------------------------------------------------------------

def prune_pass_direct(base_sd, base_cfg, units, xp_all, sts_all, ans, G, rule, cur_pass, tag,
                      eligible_ids=None, mines_sets=None):
    """Cross-layer atomic pruning strictly by referee pass rate (zero tolerance: drop if pass rate >= cur)."""
    kept = list(units)
    dropped_any = False
    for idx in reversed(range(len(kept))):
        u = kept[idx]
        if eligible_ids is not None and id(u) not in eligible_ids:
            continue
        trial = kept[:idx] + kept[idx + 1 :]
        m_tr, _, _ = assemble_direct(base_sd, base_cfg, trial)
        tr_val, _, _ = eval_referee_pass(m_tr, xp_all, sts_all, ans, G, rule, mines_sets=mines_sets)
        del m_tr
        drop = tr_val >= cur_pass - 1e-9
        print(f"  [{tag}] test off {u['name']} (b={u['block']}, {u['mode']}, {unit_neurons(u)}n): "
              f"pass {cur_pass:.3f} -> {tr_val:.3f} -> {'PRUNE' if drop else 'KEEP'}", flush=True)
        if drop:
            kept = trial
            cur_pass = tr_val
            dropped_any = True
    return kept, cur_pass, dropped_any


def compute_base_buses(R_base_all, cand_blocks, site_pos, pos_mask, neg_mask):
    """Compute anchored base bus u[b] = mean(R_base[b][:, site_pos][pos_mask]) - mean(...[neg_mask])."""
    out = {}
    for b in cand_blocks:
        Rf = R_base_all[b][:, site_pos].float()
        out[b] = (Rf[pos_mask].mean(0) - Rf[neg_mask].mean(0)).cpu()
    return out


def parse_blocks(spec, n_layer):
    if spec == "all":
        return list(range(1, n_layer - 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="base 11d checkpoint OR a previously grown 16c2 checkpoint")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="two", help="black-box referee rule name, or 'normal'")
    ap.add_argument("--fit_start", type=int, default=0)
    ap.add_argument("--fit_games", type=int, default=30)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--blocks", default="all", help="candidate blocks, e.g. 'all' (1..8) or '2' for wrong-start test")
    ap.add_argument("--top_k", type=int, default=2, help="top-k blocks from R0 refined across active rounds")
    ap.add_argument("--max_rounds", type=int, default=3, help="active-pool closed-loop refit rounds")
    ap.add_argument("--discover_noncell", type=int, default=1, help="1: enable 16c-2b auto non-cell discovery")
    ap.add_argument("--nonlin_M", type=int, default=8,
                    help="16c-3 zero-label nonlinear bounded SwiGLU ramps (2M+3n total) auto-escalation; 0 disables")
    ap.add_argument("--force_noncell_try", action="store_true", help="negative-control stress test: force trying top non-cell")
    ap.add_argument("--mines_referee", choices=("safe", "boom"), default="safe",
                    help="Minesweeper referee base check: 'safe' (visible-board proven-safe) or 'boom' (real-game non-mine)")
    ap.add_argument("--prune", type=int, default=1, help="1: cross-layer prune-grow-prune + fresh challenger; 0: append")
    ap.add_argument("--tries", default="0.05:0,0.1:-1,0.2:-1")
    ap.add_argument("--neg_budget", type=float, default=1e-4)
    ap.add_argument("--force_mode", choices=("auto", "single", "cross"), default="auto")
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
    # stage 18b
    ap.add_argument("--items", default="", help="JSON item lists (comma-separated) fitted on with the --fit_games games")
    ap.add_argument("--c_grid", default="", help="write strengths tried (default 16c's)")
    ap.add_argument("--signs", choices=("veto", "enable", "both", "enable_veto"), default="veto",
                    help="units that veto rejected moves (16c), enable accepted ones (+c u), or both: veto first "
                         "(both) or the enabling unit first (enable_veto)")
    ap.add_argument("--quiet", type=int, default=0,
                    help="1: every other empty cell of a position whose unedited base move was accepted is a "
                         "non-target of every unit (the position needs nothing new)")
    ap.add_argument("--stable", type=int, default=0,
                    help="1: score out of fold by stable passes (where the unedited base's move was accepted, the "
                         "move must stay)")
    ap.add_argument("--keep_normal", type=int, default=1,
                    help="1: where the model's normal move was accepted, every other empty cell is a non-target of "
                         "the enabling unit (nothing new is needed there)")
    ap.add_argument("--retry", type=int, default=0,
                    help="K > 0: round 0 also tries each position's next choices until one is accepted, at most K")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.c_grid:
        global C_GRID
        C_GRID = tuple(float(c) for c in args.c_grid.split(","))

    torch.set_float32_matmul_precision("high")
    in_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    G = GAMES[args.game]
    tries = parse_tries(args.tries)

    prior = in_ck.get("grow16c2")
    if prior is not None:
        base_path = prior["base_ckpt"]
        base_ck = torch.load(base_path, map_location="cpu", weights_only=True)
        base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
        units = copy.deepcopy(prior["units"])
        u_cell_by_b = {int(k): v for k, v in prior.get("u_cell_by_block", {}).items()}
        u_noncell_by_b = {int(k): v for k, v in prior.get("u_noncell_by_block", {}).items()}
        history = list(prior["history"])
        print(f"[16c2] continuing from {args.ckpt} (base={base_path}, "
              f"prior_units={[(u['name'], u['block'], u['mode']) for u in units]})", flush=True)
    else:
        base_path = args.ckpt
        base_ck = in_ck
        base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
        units = []
        u_cell_by_b = {}
        u_noncell_by_b = {}
        history = []

    n_layer = base_cfg["n_layer"]
    cand_blocks = parse_blocks(args.blocks, n_layer)
    tok = load_tokenizer(Path(base_ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    ans = G.answer(tok)
    fit = game_slice(G, args.fit_start, args.fit_start + args.fit_games, args.n_val)[0] if args.fit_games else []
    for path in filter(None, args.items.split(",")):
        fit = fit + json.loads(Path(path).read_text())
    fold_all, n_games_actual = whole_game_folds(G, fit, n_folds=5)
    sts_all = [G.state(it) for it in fit]
    mines_sets = mines_sets_for_items(fit) if (args.game == "mines" and args.mines_referee == "boom") else None
    xp_all = prompts(tok, fit)
    n_all, T = xp_all.shape
    POS = G.pos
    print(f"[16c2] game={args.game} rule={args.rule} games={args.fit_start}-{args.fit_start + args.fit_games} "
          f"(n_games={n_games_actual}, pos={n_all}), blocks={cand_blocks}, prune={args.prune}"
          + (f", mines_referee={args.mines_referee}" if args.game == "mines" else ""), flush=True)

    # ---- Step 1: Pre-growth cross-layer atomic prune ----
    m_cur, _, _ = assemble_direct(base_sd, base_cfg, units)
    cur_pass, cur_mv, cur_ok = eval_referee_pass(m_cur, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
    del m_cur
    print(f"[16c2] before prune: units={[(u['name'], u['block'], u['mode']) for u in units]} "
          f"({sum(unit_neurons(u) for u in units)}n), fit_pass={cur_pass:.3f}", flush=True)

    if args.prune and units:
        units, cur_pass, _ = prune_pass_direct(
            base_sd, base_cfg, units, xp_all, sts_all, ans, G, args.rule, cur_pass, "pre-prune",
            mines_sets=mines_sets,
        )
        m_ap, _, _ = assemble_direct(base_sd, base_cfg, units)
        cur_pass, cur_mv, cur_ok = eval_referee_pass(m_ap, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
        del m_ap
        print(f"[16c2] after prune: units={[(u['name'], u['block'], u['mode']) for u in units]} "
              f"({sum(unit_neurons(u) for u in units)}n), fit_pass={cur_pass:.3f}", flush=True)
    n_prior_kept = len(units)

    # Early exit for returning to normal or already near-perfect
    if args.rule == "normal" or int(round((1.0 - cur_pass) * n_all)) < 3:
        final_m, final_sd, final_cfg = assemble_direct(base_sd, base_cfg, units)
        del final_m
        n_tot = sum(unit_neurons(u) for u in units)
        out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
        out_ck["grow16c2"] = {
            "base_ckpt": base_path, "game": args.game, "units": units,
            "u_cell_by_block": u_cell_by_b, "u_noncell_by_block": u_noncell_by_b,
            "history": history + [{"rule": args.rule, "prune": bool(args.prune), "total_neurons": n_tot,
                                   "fit_pass": cur_pass, "queries": 0, "elapsed_s": round(time.time() - t0, 1)}],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_ck, args.out)
        print(f"[16c2] SAVED {args.out}: rule={args.rule}, total_neurons={n_tot}, "
              f"fit_pass={cur_pass:.3f}, elapsed={time.time() - t0:.1f}s", flush=True)
        return

    # ---- Step 2: One-shot base activations & negative-task cache across all needed layers ----
    t_cache = time.time()
    all_layers = list(range(0, n_layer - 1))  # 0..8 covers prev=b-1 and cur=b for b in 1..8
    empty_all = torch.stack([G.cells(st) for st in sts_all])
    fav_all = torch.stack([G.favoured(st) for st in sts_all])
    is_cell_all = torch.zeros(n_all, T, dtype=torch.bool)
    is_cell_all[:, POS] = empty_all
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}

    m_base, _, _ = assemble_direct(base_sd, base_cfg, [])
    X_base_all, R_base_all = collect_layers(m_base, xp_all, all_layers, want_resid=True)
    NX_base_all, NR_stats_base, cache_hit = load_or_build_base_neg_cache(
        base_path, args.game, m_base, negs, nfit, all_layers
    )
    base_pass0, base_mv0, base_ok0 = eval_referee_pass(m_base, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
    del m_base
    if args.stable:
        global STABLE
        STABLE = (base_mv0, base_ok0)

    # Anchored base cell bus u_cell[b] for every block b in 1..n_layer-2
    missing_b = [b for b in range(1, n_layer - 1) if b not in u_cell_by_b]
    if missing_b:
        u_cell_by_b.update(compute_base_buses(R_base_all, missing_b, POS, fav_all, empty_all & ~fav_all))
    print(f"[16c2] base cache ready ({time.time() - t_cache:.1f}s, disk_hit={cache_hit}), base_pass={base_pass0:.3f}", flush=True)

    # Current-model activations (reuse base cache directly when units is empty!)
    if not units:
        X_cur_all, R_cur_all, NX_cur_all, NR_stats_cur = X_base_all, R_base_all, NX_base_all, NR_stats_base
    else:
        m_u, _, _ = assemble_direct(base_sd, base_cfg, units)
        X_cur_all, R_cur_all = collect_layers(m_u, xp_all, all_layers, want_resid=True)
        NX_cur_all, NR_stats_cur = collect_neg_cache(m_u, negs, nfit, all_layers)
        del m_u

    # ---- Step 3: Multi-block cell growth by 5-fold OOF referee pass rate ----
    total_queries = 0

    def retry(units_now):
        if not args.retry:
            return None
        m_r, _, _ = assemble_direct(base_sd, base_cfg, units_now)
        pool = retry_pool(m_r, xp_all, sts_all, ans, G, args.rule, args.retry, mines_sets=mines_sets)
        del m_r
        print(f"[16c2] retry pool (K={args.retry}): {len(pool)} tries, {sum(pool.values())} accepted", flush=True)
        return pool

    def quiet(extra):
        """--quiet: a position whose unedited base move was accepted needs nothing new, so every other empty cell
        of it is a non-target of the unit (17b's neutral cells), added to round 0 with no query."""
        extra = dict(extra or {})
        if args.quiet:
            for i, (mv_i, ok_i) in enumerate(zip(base_mv0.tolist(), base_ok0.tolist())):
                if ok_i and mv_i >= 0:
                    for s_ in empty_all[i].nonzero()[:, 0].tolist():
                        if s_ != mv_i:
                            extra.setdefault((i, s_), None)
        return extra or None

    def grow_enable(units):
        """Step 4b (18b): an enabling unit, +c u where the referee accepts what the normal rule forbids."""
        m_e, _, _ = assemble_direct(base_sd, base_cfg, units)
        e_pass, e_mv, e_ok = eval_referee_pass(m_e, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
        if units:
            X_e, R_e = collect_layers(m_e, xp_all, all_layers, want_resid=True)
            NX_e, NR_e = collect_neg_cache(m_e, negs, nfit, all_layers)
        else:
            X_e, R_e, NX_e, NR_e = X_base_all, R_base_all, NX_base_all, NR_stats_base
        del m_e

        def enable_label(i, sj, ok):
            """An accepted move the normal rule forbids is a target; one it allows was already the model's way
            (left out); a rejected move is not a target, nor (ok None) a cell of a position whose normal move was
            accepted."""
            if ok is None:
                return False
            return (None if fav_all[i, sj] else True) if ok else False

        extra_e = quiet(retry(units)) or {}
        if args.keep_normal:
            for i, (mv_i, ok_i) in enumerate(zip(e_mv.tolist(), e_ok.tolist())):
                if ok_i and mv_i >= 0 and fav_all[i, mv_i]:
                    for s_ in empty_all[i].nonzero()[:, 0].tolist():
                        if s_ != mv_i:
                            extra_e.setdefault((i, s_), None)

        en_unit, en_oof, q_en, enable_log, _, _ = grow_site_multiblock(
            base_sd, base_cfg, units, cand_blocks, "cell", POS, is_cell_all,
            {b: -u for b, u in u_cell_by_b.items()},
            xp_all, sts_all, fold_all, ans, G, args.rule, negs, nfit, tok,
            X_e, R_e, NX_e, NR_e, e_pass, e_mv, e_ok, tries, args, "enable", top_k=args.top_k,
            mines_sets=mines_sets, label=enable_label, unit_kind="enable", extra0=extra_e,
        )
        if en_unit is not None and en_oof > e_pass + 1e-9:
            units = units + [en_unit]
            print(f"[16c2] enable ACCEPT: {en_unit['name']} (b={en_unit['block']}, {en_unit['mode']}, "
                  f"{unit_neurons(en_unit)}n, c={en_unit['c']:g}, 5-fold OOF {e_pass:.3f} -> {en_oof:.3f})", flush=True)
        else:
            print(f"[16c2] enable REJECT (no strict 5-fold OOF gain over {e_pass:.3f})", flush=True)
        return units, enable_log, q_en

    enable_log = None
    if args.signs == "enable_veto":
        # the enabling unit first, then the veto grown on the model that has it
        units, enable_log, q_en = grow_enable(units)
        total_queries += q_en
        if units:
            m_u, _, _ = assemble_direct(base_sd, base_cfg, units)
            X_cur_all, R_cur_all = collect_layers(m_u, xp_all, all_layers, want_resid=True)
            NX_cur_all, NR_stats_cur = collect_neg_cache(m_u, negs, nfit, all_layers)
            cur_pass, cur_mv, cur_ok = eval_referee_pass(m_u, xp_all, sts_all, ans, G, args.rule,
                                                         mines_sets=mines_sets)
            del m_u

    cell_unit, cell_oof, q_cell, cell_log, cell_ctx, cell_cand = None, cur_pass, 0, None, None, None
    if args.signs in ("veto", "both", "enable_veto"):
        cell_unit, cell_oof, q_cell, cell_log, cell_ctx, cell_cand = grow_site_multiblock(
            base_sd, base_cfg, units, cand_blocks, "cell", POS, is_cell_all, u_cell_by_b,
            xp_all, sts_all, fold_all, ans, G, args.rule, negs, nfit, tok,
            X_cur_all, R_cur_all, NX_cur_all, NR_stats_cur,
            cur_pass, cur_mv, cur_ok, tries, args, "cell", top_k=args.top_k, mines_sets=mines_sets,
            extra0=quiet(retry(units)),
        )
    total_queries += q_cell
    kept_oof = cur_pass
    if cell_unit is not None:
        units.append(cell_unit)
        kept_oof = cell_oof

    # ---- Step 4: Post-growth cross-layer prune & unblinded cross-block fresh challenger ----
    fresh_log = None
    if args.prune and n_prior_kept > 0:
        prior_ids = {id(u) for u in units[:n_prior_kept]}
        post_dropped = False
        if len(units) > n_prior_kept:
            m_chk, _, _ = assemble_direct(base_sd, base_cfg, units)
            p_now, _, _ = eval_referee_pass(m_chk, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
            del m_chk
            units, _, post_dropped = prune_pass_direct(
                base_sd, base_cfg, units, xp_all, sts_all, ans, G, args.rule, p_now,
                "post-prune", eligible_ids=prior_ids, mines_sets=mines_sets,
            )
            if post_dropped and cell_unit is not None and cell_unit in units:
                # Compute apples-to-apples 5-fold OOF pass rate of surviving co-adapted unit after prior drop
                others = [u for u in units if u is not cell_unit]
                _, kept_oof, _, _, _ = eval_oof_inplace(
                    base_sd, base_cfg, others, cell_ctx, cell_cand,
                    xp_all, sts_all, fold_all, ans, G, args.rule,
                    base_pass=-1.0, c_grid=(cell_unit["c"],), mines_sets=mines_sets,
                )

        still_has_prior = any(id(u) in prior_ids for u in units)
        if (still_has_prior or post_dropped) and kept_oof < 0.999:
            why = "prior unit survived" if still_has_prior else "post-prune dropped prior after co-adapted growth"
            print(f"[16c2] {why} -> running unblinded cross-block fresh challenger from base", flush=True)
            f_unit, f_oof, q_f, fresh_log, _, _ = grow_site_multiblock(
                base_sd, base_cfg, [], cand_blocks, "cell", POS, is_cell_all, u_cell_by_b,
                xp_all, sts_all, fold_all, ans, G, args.rule, negs, nfit, tok,
                X_base_all, R_base_all, NX_base_all, NR_stats_base,
                base_pass0, base_mv0, base_ok0, tries, args, "fresh", top_k=args.top_k,
                mines_sets=mines_sets,
            )
            total_queries += q_f
            kept_n = sum(unit_neurons(u) for u in units)
            fresh_n = unit_neurons(f_unit) if f_unit is not None else 0
            print(f"[16c2] unblinded fresh comparison: kept_oof={kept_oof:.3f} ({kept_n}n, "
                  f"blocks={[u['block'] for u in units]}) vs fresh_oof={f_oof:.3f} ({fresh_n}n, "
                  f"block={f_unit['block'] if f_unit else None})", flush=True)
            if f_unit is not None and (f_oof > kept_oof + 1e-9 or (f_oof >= kept_oof - 1e-9 and fresh_n < kept_n)):
                units = [f_unit]
                kept_oof = f_oof
                print("[16c2] -> MIGRATE / REPLACE prior units with clean fresh unit", flush=True)

    if args.signs in ("enable", "both"):
        units, enable_log, q_en = grow_enable(units)
        total_queries += q_en

    # ---- Step 5 (16c-2b): Automatic non-cell bottleneck token discovery & multi-block OOF growth ----
    noncell_log = None
    m_mid, _, _ = assemble_direct(base_sd, base_cfg, units)
    mid_pass, mid_mv, mid_ok = eval_referee_pass(m_mid, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
    del m_mid
    n_fail_mid = int((~mid_ok & (mid_mv >= 0)).sum())
    if args.discover_noncell and n_fail_mid >= 10:
        m_b_disc, _, _ = assemble_direct(base_sd, base_cfg, [])
        disc = discover_noncell_site(
            m_b_disc, xp_all, ans, POS, tok, force_best=args.force_noncell_try,
        )
        del m_b_disc
        if disc is not None:
            L_star = disc["read_layer"]
            s_pos = disc["site_pos"]
            t1_map = disc["t1_to_site_idx"]
            nc_blocks = [b for b in range(1, L_star) if b in range(1, n_layer - 1)]
            if nc_blocks:
                # Anchor non-cell base bus u_noncell[b] from base model's own chosen t1 (zero `members`!)
                chosen_base = torch.zeros(n_all, len(s_pos), dtype=torch.bool)
                s_idx_b0 = moves_to_site_indices(G, ans, base_mv0, "noncell", t1_map)
                valid_b0 = s_idx_b0 >= 0
                chosen_base[valid_b0, s_idx_b0[valid_b0]] = True
                u_nc_cur = compute_base_buses(R_base_all, nc_blocks, s_pos, chosen_base, ~chosen_base)
                u_noncell_by_b.update(u_nc_cur)

                is_nc_all = torch.zeros(n_all, T, dtype=torch.bool)
                is_nc_all[:, s_pos] = True
                m_post, _, _ = assemble_direct(base_sd, base_cfg, units)
                nc_need_layers = list(range(0, L_star))
                X_nc_all, R_nc_all = collect_layers(m_post, xp_all, nc_need_layers, want_resid=True)
                NX_nc_all, NR_stats_nc = collect_neg_cache(m_post, negs, nfit, nc_need_layers)
                del m_post

                nc_unit, nc_oof, q_nc, noncell_log, _, _ = grow_site_multiblock(
                    base_sd, base_cfg, units, nc_blocks, "noncell", s_pos, is_nc_all, u_nc_cur,
                    xp_all, sts_all, fold_all, ans, G, args.rule, negs, nfit, tok,
                    X_nc_all, R_nc_all, NX_nc_all, NR_stats_nc,
                    mid_pass, mid_mv, mid_ok, tries, args, "noncell",
                    t1_to_site_idx=t1_map, top_k=args.top_k, mines_sets=mines_sets,
                )
                total_queries += q_nc
                if nc_unit is not None and nc_oof > mid_pass + 1e-9:
                    units.append(nc_unit)
                    print(f"[16c2] non-cell ACCEPT: {nc_unit['name']} (b={nc_unit['block']}, {nc_unit['mode']}, "
                          f"{unit_neurons(nc_unit)}n, 5-fold OOF {mid_pass:.3f} -> {nc_oof:.3f})", flush=True)
                else:
                    print(f"[16c2] non-cell REJECT (no strict 5-fold OOF gain over {mid_pass:.3f})", flush=True)

    # ---- Step 6: Assemble & save ----
    final_m, final_sd, final_cfg = assemble_direct(base_sd, base_cfg, units)
    final_pass, _, _ = eval_referee_pass(final_m, xp_all, sts_all, ans, G, args.rule, mines_sets=mines_sets)
    del final_m
    n_tot = sum(unit_neurons(u) for u in units)
    elapsed = time.time() - t0
    out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
    out_ck["grow16c2"] = {
        "base_ckpt": base_path,
        "game": args.game,
        "units": units,
        "u_cell_by_block": u_cell_by_b,
        "u_noncell_by_block": u_noncell_by_b,
        "history": history + [{
            "rule": args.rule,
            "prune": bool(args.prune),
            "fit_games": [args.fit_start, args.fit_start + args.fit_games],
            "blocks_tried": cand_blocks,
            "unit_summary": [(u["name"], u["kind"], u["block"], u["mode"], unit_neurons(u), u["c"]) for u in units],
            "total_neurons": n_tot,
            "queries": total_queries,
            "fit_pass": final_pass,
            "cell_log": cell_log,
            "fresh_log": fresh_log,
            "noncell_log": noncell_log,
            "enable_log": enable_log,
            "signs": args.signs,
            "retry": args.retry,
            "keep_normal": args.keep_normal,
            "stable": args.stable,
            "quiet": args.quiet,
            "elapsed_s": round(elapsed, 1),
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[16c2] SAVED {args.out}: units={[(u['name'], u['block'], u['mode'], unit_neurons(u)) for u in units]}, "
          f"total_neurons={n_tot}, queries={total_queries}, fit_pass={final_pass:.3f}, elapsed={elapsed:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
