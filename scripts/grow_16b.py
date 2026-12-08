"""Stage 16b: port Stage 17's key mechanisms back onto the 5-skill model (11d: Othello & Minesweeper).

Keeps Stage 14-16a's zero-new-rule-sample setting (ordinary games + rule definition), and tests three upgrades
ported from Stage 17b/17c under 5-skill coexistence pressure:

  1. --neutral + binary veto readout: mask out cells the base already treats as illegal/unsafe (neutral: pushing
     them toward -u does no harm), and fit a binary readout (+1 to veto, 0 to keep) instead of raw counts 0..8.
  2. Single-layer zero-offtarget triad (replacing Stage 14t-16a's cross-layer sharpen neurons in B-1):
       - global constant direction w_c (near 1 everywhere, steadiest on target tokens);
       - closed window (4 SwiGLU neurons) chosen on out-of-fold ratio (x w / c) maximizing balanced net gain;
       - per-unit adaptive negative constraint (--tries "0.05:0,0.1:-1,0.2:-1"): picks the loosest tier whose
         per-task held-out write rate on EVERY other task (other games + text) is <= --neg_budget.
  3. Prune-then-grow (--prune 1, default) for continual multi-rule switching on 11d:
       - checkpoints store base_ckpt, individual grown units, and the initial base bus u / u_g (anchored so u never
         drifts across switches);
       - when switching to a new rule (including returning to "normal"), each existing unit is first tested off and
         pruned unless removing it lowers rule mass by > 0.005; then new units grow on demand.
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
    negative_prompts,
    neurons,
    quiet,
    ramp,
    rule_set,
)
from grow_plant import CANDIDATE_GROUPS, LAMS, cv_lines_fit, fit_e_with_stats, game_slice, insert_empty_block  # noqa: E402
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
    w_c = solve_weighted(Xa, torch.ones(len(Xa)), wt, lam=1e-4)
    return w_c


def window_neurons(w_z, w_c, w_e, t1, h1, t2, h2, k_sharp):
    """4 SwiGLU neurons computing e * (rise(z/c, t1-h1, t1+h1) - rise(z/c, t2-h2, t2+h2)), written along -c u."""
    def pair(lo, hi, sign):
        k = k_sharp / max(hi - lo, 1e-4)
        gate = torch.stack([k * (w_z - lo * w_c), k * (w_z - hi * w_c)])
        up = sign * torch.stack([w_e, -w_e]) / (k * max(hi - lo, 1e-4))
        return gate, up

    g1, u1 = pair(t1 - h1, t1 + h1, 1.0)
    g2, u2 = pair(t2 - h2, t2 + h2, -1.0)
    return torch.cat([g1, g2], 0), torch.cat([u1, u2], 0)


def eval_window_act(X, gate, up):
    """Exact scalar write multiplier (before multiplying by -c u) for 4-neuron window on X (M, D)."""
    x = X.cuda().float()
    # sum over the 4 neurons of silu(x @ gate.T) * (x @ up.T)
    return (F.silu(x @ gate.cuda().T) * (x @ up.cuda().T)).sum(-1)


def fit_adaptive_window(X_active, y_bin, folds, w_c, w_e, X_oth_game, NX, nfit, tries, neg_budget, k_sharp, label):
    """Fit binary veto window (+1 veto, 0 keep) with --neutral active set, oof/c interval, and per-task budget."""
    D = X_active.size(-1)
    y_bin = y_bin.bool()
    n_pos = int(y_bin.sum())
    n_neg = int((~y_bin).sum())
    if n_pos < 3 or n_neg < 3:
        return None

    # Precompute balanced fold sufficient stats on GPU float64 (fast CV)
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
    A_tot, B_tot = A_f.sum(0), B_f.sum(0)

    # Balanced external negatives (per task equal share) + other tokens of target game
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
    y_w = np.where(y_np, 1.0 / n_pos, -1.0 / n_neg)  # balanced net gain (TPR + TNR - 1)

    I_d = torch.eye(D, dtype=torch.float64, device="cuda")
    chosen = None
    for neg_share, neg_y in tries:
        # 80% of neg_share goes to external tasks (target neg_y), 20% to target game's other tokens (target 0)
        A_n = neg_share * (0.8 * ext_A + 0.2 * oth_A)
        B_n = neg_share * (0.8 * neg_y * ext_sum)

        best = None
        for lam in LAMS:
            oof = torch.zeros(len(X_active))
            for f in range(5):
                te = folds == f
                if not te.any():
                    continue
                # exact fold scaling: remaining active weight is w_rem = 1 - wt_act[te].sum()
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
        # Close open ends well past targets so nothing far away triggers
        t1_c = t1 if np.isfinite(t1) else float(tgt.min() - span)
        t2_c = t2 if np.isfinite(t2) else float(tgt.max() + span)
        sd = max(float(s_ratio[y_np].std()), 1e-4)
        h1 = max(0.35 * (float(np.quantile(tgt, 0.05)) - t1_c), 1e-3 * sd)
        h2 = max(0.35 * (t2_c - float(np.quantile(tgt, 0.95))), 1e-3 * sd)

        gate, up = window_neurons(w_z, w_c, w_e, t1_c, h1, t2_c, h2, k_sharp)
        # Measure held-out firing rate on EACH external task separately
        fires = {}
        for k, vk in held_nx.items():
            # chunked evaluation
            tot = 0.0
            for i in range(0, len(vk), 50_000):
                tot += eval_window_act(vk[i : i + 50_000], gate, up).abs().sum().item()
            fires[k] = tot / max(1, len(vk))
        max_task = max(fires, key=fires.get)
        max_fire = fires[max_task]
        tpr = float(inside[y_np].mean())
        fpr = float(inside[~y_np].mean())
        bal_acc = 0.5 * (tpr + (1.0 - fpr))
        cand = {
            "gate": gate.cpu(), "up": up.cpu(), "w_z": w_z.cpu(),
            "lam": lam, "auroc": auc, "bal_acc": bal_acc, "tpr": tpr, "fpr": fpr,
            "interval": [t1_c, t2_c], "tier": [neg_share, neg_y],
            "max_fire": max_fire, "max_task": max_task, "fires": fires,
        }
        chosen = cand
        print(f"  [{label}] tier ({neg_share:g}, {neg_y:g}): lam={lam:g}, oof_auroc={auc:.4f}, bal_acc={bal_acc:.4f} "
              f"(tpr={tpr:.3f}, fpr={fpr:.3f}), win=[{t1_c:.3f},{t2_c:.3f}], max_fire={max_fire:.2e} ({max_task})",
              flush=True)
        if max_fire <= neg_budget:
            break
    return chosen


def assemble_from_units(base_sd, base_cfg, block, units):
    """Assemble model from base weights + list of unit dicts. If units is empty, returns bit-for-bit base."""
    if not units:
        sd = {k: v.clone() for k, v in base_sd.items()}
        cfg = copy.deepcopy(base_cfg)
        m = GPT(GPTConfig(**cfg)).cuda()
        m.load_state_dict(sd)
        return m.eval(), sd, cfg

    ins_sd, ins_cfg = insert_empty_block(base_sd, base_cfg, block)
    prev_u = [u for u in units if u["block_offset"] == -1]
    cur_u = [u for u in units if u["block_offset"] == 0]
    n_prev = sum(len(u["gate"]) for u in prev_u)
    n_cur = sum(len(u["gate"]) for u in cur_u)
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

    def write_group(b, ulist):
        slot = 0
        p = f"blocks.{b}.mlp."
        for u in ulist:
            m = len(u["gate"])
            sd[p + "w_gate.weight"][d_ff + slot : d_ff + slot + m] = u["gate"].cpu().to(dt)
            sd[p + "w_up.weight"][d_ff + slot : d_ff + slot + m] = u["up"].cpu().to(dt)
            sd[p + "w_down.weight"][:, d_ff + slot : d_ff + slot + m] = u["down"].cpu().to(dt)
            slot += m

    if prev_u:
        write_group(block - 1, prev_u)
    if cur_u:
        write_group(block, cur_u)
    cfg = {**ins_cfg, "d_ff": d_ff + extra}
    m = GPT(GPTConfig(**cfg)).cuda()
    m.load_state_dict(sd)
    return m.eval(), sd, cfg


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="base 11d checkpoint OR a previously grown 16b checkpoint")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="two", help="game rule name, or 'normal' (return to base rule)")
    ap.add_argument("--fit_games", type=int, default=10)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--prune", type=int, default=1, help="1: prune-then-grow (default); 0: pure append")
    ap.add_argument("--prune_tol", type=float, default=0.005)
    ap.add_argument("--tries", default="0.05:0,0.1:-1,0.2:-1")
    ap.add_argument("--neg_budget", type=float, default=1e-4)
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
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    in_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    G = GAMES[args.game]
    tries = parse_tries(args.tries)

    # Unpack base weights & prior units if continuing from a previously grown 16b checkpoint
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
              f"prior_units={[u['name'] for u in units]}, history={history})", flush=True)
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
    fit, _ = game_slice(G, 0, args.fit_games, args.n_val)
    print(f"[16b] game={args.game} rule={args.rule} fit_games={args.fit_games} ({len(fit)} positions), prune={args.prune}",
          flush=True)

    data_rule = make_eval_data(G, tok, fit, args.rule)
    if block is None:
        if args.rule == "normal":
            block = 4 if args.game == "othello" else 5
        else:
            m0, _, _ = assemble_from_units(base_sd, base_cfg, 0, [])
            block, _ = locate(G, m0, tok, fit, args.rule)
            del m0

    # ---- Step 1: Prune old units if --prune 1 ----
    m_cur, _, _ = assemble_from_units(base_sd, base_cfg, block, units)
    cur_mass, cur_greedy = mass(m_cur, data_rule)
    del m_cur
    print(f"[16b] before prune: units={[u['name'] for u in units]} ({sum(len(u['gate']) for u in units)} neurons), "
          f"rule mass={cur_mass:.3f} / greedy={cur_greedy:.3f}", flush=True)

    if args.prune and units:
        # Test removing each cur-block unit (cell/group) in reverse order; drop orphaned lines if no cell unit uses them
        kept = list(units)
        for idx in reversed(range(len(kept))):
            if kept[idx]["block_offset"] == -1:
                continue
            trial = kept[:idx] + kept[idx + 1 :]
            m_tr, _, _ = assemble_from_units(base_sd, base_cfg, block, trial)
            m_val, g_val = mass(m_tr, data_rule)
            del m_tr
            drop = (m_val >= cur_mass - args.prune_tol) and (g_val >= cur_greedy - args.prune_tol)
            print(f"  [prune] test off {kept[idx]['name']}: mass {cur_mass:.3f} -> {m_val:.3f}, "
                  f"greedy {cur_greedy:.3f} -> {g_val:.3f} -> {'PRUNE' if drop else 'KEEP'}", flush=True)
            if drop:
                kept = trial
                cur_mass, cur_greedy = m_val, g_val
        # Check any lines units left in B-1
        for idx in reversed(range(len(kept))):
            if kept[idx]["block_offset"] != -1:
                continue
            trial = kept[:idx] + kept[idx + 1 :]
            m_tr, _, _ = assemble_from_units(base_sd, base_cfg, block, trial)
            m_val, g_val = mass(m_tr, data_rule)
            del m_tr
            drop = (m_val >= cur_mass - args.prune_tol) and (g_val >= cur_greedy - args.prune_tol)
            print(f"  [prune] test off {kept[idx]['name']} (B-1): mass {cur_mass:.3f} -> {m_val:.3f}, "
                  f"greedy {cur_greedy:.3f} -> {g_val:.3f} -> {'PRUNE' if drop else 'KEEP'}", flush=True)
            if drop:
                kept = trial
                cur_mass, cur_greedy = m_val, g_val
        units = kept
        print(f"[16b] after prune: units={[u['name'] for u in units]} ({sum(len(u['gate']) for u in units)} neurons), "
              f"rule mass={cur_mass:.3f} / greedy={cur_greedy:.3f}", flush=True)
    n_prior_kept = len(units)

    # ---- Step 2: If returning to normal rule, check if done (pure append has nothing to veto under normal) ----
    if args.rule == "normal":
        final_m, final_sd, final_cfg = assemble_from_units(base_sd, base_cfg, block, units)
        del final_m
        n_tot = sum(len(u["gate"]) for u in units)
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

    # ---- Step 3: Prepare ordinary-game features & anchored base bus u ----
    lines, theta = G.rules[args.rule]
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

    # Always compute bus u from the clean base model (anchored: prevents 1.2x-4.0x drift across switches)
    if u_cell_fixed is None:
        m_ins0, _, _ = assemble_from_units(base_sd, base_cfg, block, [])
        # Collect block's residual leaving block on base (with empty inserted block == base block-1 output)
        ins_sd0, ins_cfg0 = insert_empty_block(base_sd, base_cfg, block)
        m_e0 = GPT(GPTConfig(**ins_cfg0)).cuda()
        m_e0.load_state_dict(ins_sd0)
        _, R_base = collect(m_e0.eval(), xp_fit, block)
        del m_ins0, m_e0
        Rf = R_base[:, POS].float()
        u_cell_fixed = (Rf[legal].mean(0) - Rf[empty & ~legal].mean(0)).cuda()
        if args.game in CANDIDATE_GROUPS:
            P_g, members = CANDIDATE_GROUPS[args.game]
            mem = torch.tensor(members)
            has_g = legal[:, mem].any(-1)
            Rg = R_base[:, P_g].float()
            u_grp_fixed = (Rg[has_g].mean(0) - Rg[~has_g].mean(0)).cuda()
        del R_base
    elif args.game in CANDIDATE_GROUPS and u_grp_fixed is None:
        ins_sd0, ins_cfg0 = insert_empty_block(base_sd, base_cfg, block)
        m_e0 = GPT(GPTConfig(**ins_cfg0)).cuda()
        m_e0.load_state_dict(ins_sd0)
        _, R_base = collect(m_e0.eval(), xp_fit, block)
        del m_e0
        P_g, members = CANDIDATE_GROUPS[args.game]
        mem = torch.tensor(members)
        has_g = legal[:, mem].any(-1)
        Rg = R_base[:, P_g].float()
        u_grp_fixed = (Rg[has_g].mean(0) - Rg[~has_g].mean(0)).cuda()
        del R_base

    # Measure u drift on current model (diagnostic, like 17c)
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

    # ---- Step 4: Single-layer vs +lines check (using --neutral binary veto + single-layer triad!) ----
    # Note: active set under --neutral is strictly `legal` (favoured cells); veto target is `legal & ~ok` (+1 vs 0)
    active_mask = legal
    y_veto = (legal & ~ok)[active_mask]
    folds_act = fold_pos[:, None].expand(n, empty.size(1))[active_mask]

    # Current B-1 units already present (if any)
    prev_only = [u for u in units if u["block_offset"] == -1]
    ins_sd0, ins_cfg0 = insert_empty_block(base_sd, base_cfg, block)
    m_pre, _, _ = assemble_from_units(base_sd, base_cfg, block, prev_only) if prev_only else (
        lambda: (lambda m: (m.load_state_dict(ins_sd0), m.eval())[1])(GPT(GPTConfig(**ins_cfg0)).cuda())
    )(), None, None
    X_cur, _ = collect(m_pre, xp_fit, block)
    NX_cur = {k: collect(m_pre, v, block)[0] for k, v in negs.items()}
    del m_pre

    w_c0 = fit_const_c(X_cur, is_cell, NX_cur, nfit)
    w_e0, _, _, _, _, _ = fit_e_with_stats(
        X_cur, is_cell, NX_cur, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
    )
    c_on_cells = X_cur[is_cell].cuda().float() @ w_c0
    print(f"[16b] w_c on cells: mean={c_on_cells.mean():.3f}, sd={c_on_cells.std():.4f}", flush=True)
    cell_0 = fit_adaptive_window(
        X_cur[:, POS][active_mask], y_veto, folds_act, w_c0, w_e0, X_cur[~is_cell],
        NX_cur, nfit, tries, args.neg_budget, args.k_win, "cell-0line",
    )

    best_cell = cell_0
    added_lines_unit = None
    X_use, NX_use = X_cur, NX_cur

    if cell_0 is not None and (cell_0["auroc"] < 0.995 or cell_0["bal_acc"] < 0.98):
        # Try growing per-direction steps in B-1
        b_prev = block - 1
        m_b0 = GPT(GPTConfig(**ins_cfg0)).cuda()
        m_b0.load_state_dict(ins_sd0)
        X1, R1 = collect(m_b0.eval(), xp_fit, b_prev)
        NX1 = {k: collect(m_b0, v, b_prev)[0] for k, v in negs.items()}
        del m_b0
        w_e1, _, _, _, _, _ = fit_e_with_stats(
            X1, is_cell, NX1, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
        )
        Y8 = torch.stack([G.parts(st).float() for st in sts_fit])
        fe_all = fold_pos[:, None].expand(n, empty.size(1))[empty]
        W_l, _, _, _ = cv_lines_fit(X1[:, POS][empty], Y8[empty], fe_all, w_e1, args.k)
        r_dir, sd_r, _ = quiet([(R1, None)])
        alpha_r = args.alpha * max(sd_r, 1e-3)
        g_l = torch.cat([neurons(w_e1, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1)[0] for d in lines], 0)
        u_l = torch.cat([neurons(w_e1, W_l[:, NAMES.index(d)], -0.75, -0.25, args.k, -1)[1] for d in lines], 0)
        d_l = (alpha_r * r_dir)[:, None].expand(-1, 2 * len(lines))
        lines_cand = {"name": f"{args.rule}-lines", "kind": "lines", "block_offset": -1,
                      "gate": g_l.cpu(), "up": u_l.cpu(), "down": d_l.cpu()}

        m_try, _, _ = assemble_from_units(base_sd, base_cfg, block, prev_only + [lines_cand])
        X_try, _ = collect(m_try, xp_fit, block)
        NX_try = {k: collect(m_try, v, block)[0] for k, v in negs.items()}
        del m_try, X1, R1, NX1
        w_c1 = fit_const_c(X_try, is_cell, NX_try, nfit)
        w_e1b, _, _, _, _, _ = fit_e_with_stats(
            X_try, is_cell, NX_try, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
        )
        cell_1 = fit_adaptive_window(
            X_try[:, POS][active_mask], y_veto, folds_act, w_c1, w_e1b, X_try[~is_cell],
            NX_try, nfit, tries, args.neg_budget, args.k_win, "cell+lines",
        )
        gain_auc = cell_1["auroc"] - cell_0["auroc"]
        gain_acc = cell_1["bal_acc"] - cell_0["bal_acc"]
        print(f"[16b] lines comparison: auroc {cell_0['auroc']:.4f}->{cell_1['auroc']:.4f} ({gain_auc:+.4f}), "
              f"bal_acc {cell_0['bal_acc']:.4f}->{cell_1['bal_acc']:.4f} ({gain_acc:+.4f})", flush=True)
        if gain_auc >= args.lines_auroc_tol or gain_acc >= args.lines_acc_tol:
            best_cell, added_lines_unit, X_use, NX_use = cell_1, lines_cand, X_try, NX_try
            print(f"[16b] -> KEEP lines (+{2 * len(lines)} neurons in B-1)", flush=True)
        else:
            del X_try, NX_try
            print("[16b] -> REJECT lines (0 neurons in B-1)", flush=True)
    else:
        print("[16b] -> SKIP lines (single-layer already near-perfect, 0 neurons in B-1)", flush=True)

    # Scan c for cell unit (on top of any surviving prior units!)
    base_units_for_scan = list(units) + ([added_lines_unit] if added_lines_unit is not None else [])
    c_final, cell_unit = 0.0, None
    if best_cell is not None:
        cs = {}
        for c in (0, 1.5, 2, 3, 4, 6, 8):
            if c == 0:
                cu = base_units_for_scan
            else:
                u_cand = {"name": f"{args.rule}-cell", "kind": "cell", "block_offset": 0,
                          "gate": best_cell["gate"], "up": best_cell["up"],
                          "down": (-c * u_cell_fixed)[:, None].expand(-1, len(best_cell["gate"])).cpu()}
                cu = base_units_for_scan + [u_cand]
            m_c, _, _ = assemble_from_units(base_sd, base_cfg, block, cu)
            cs[c] = mass(m_c, data_rule)
            del m_c
        best_m = max(m for m, _ in cs.values())
        c_pick = min(c for c, (m, _) in cs.items() if m >= best_m - 0.01)
        print("[16b] cell c scan: " + ", ".join(f"{c:g}:{m:.3f}/{g:.3f}" for c, (m, g) in cs.items())
              + f" -> c={c_pick:g}", flush=True)
        if c_pick > 0 and best_m > cs[0][0] + 0.01:
            c_final = c_pick
            cell_unit = {"name": f"{args.rule}-cell", "kind": "cell", "block_offset": 0,
                         "gate": best_cell["gate"], "up": best_cell["up"],
                         "down": (-c_final * u_cell_fixed)[:, None].expand(-1, len(best_cell["gate"])).cpu()}
            if added_lines_unit is not None:
                units.append(added_lines_unit)
            units.append(cell_unit)
            cur_mass, cur_greedy = cs[c_final]

    # ---- Step 5: Optional group-level veto (single-layer triad + --neutral!) ----
    c_g_final, grp_info = 0.0, None
    if args.game in CANDIDATE_GROUPS:
        P_g, members = CANDIDATE_GROUPS[args.game]
        mem = torch.tensor(members)
        is_grp = torch.zeros(n, T, dtype=torch.bool)
        is_grp[:, P_g] = True
        has_g = legal[:, mem].any(-1)
        y_keep_g = (ok & legal)[:, mem].any(-1)
        # Under --neutral: only rows that have a favoured cell (`has_g`) are active; veto target is `has_g & ~y_keep_g`
        Xg_act = X_use[:, P_g][has_g]
        yg_veto = (~y_keep_g)[has_g]
        fg_act = fold_pos[:, None].expand(n, len(P_g))[has_g]
        w_cg = fit_const_c(X_use, is_grp, NX_use, nfit)
        w_eg, _, _, _, _, _ = fit_e_with_stats(
            X_use, is_grp, NX_use, negs, nfit, True, tok, args.cell_share, args.mine, args.mine_at
        )
        grp_cand = fit_adaptive_window(
            Xg_act, yg_veto, fg_act, w_cg, w_eg, X_use[~is_grp],
            NX_use, nfit, tries, args.neg_budget, args.k_win, "group",
        )
        if grp_cand is not None:
            # Joint scan (c, c_g) if we just added cell_unit, else scan c_g alone
            units_no_cell = [u for u in units if u is not cell_unit]
            c_grid = (2, 3, 4, 6) if cell_unit is not None else (0,)
            cg_scan = {}
            for c in c_grid:
                cu_base = list(units_no_cell)
                if cell_unit is not None:
                    cu_base.append({**cell_unit, "down": (-c * u_cell_fixed)[:, None].expand(-1, len(cell_unit["gate"])).cpu()})
                for cg in (0, 2, 3, 4, 6, 8):
                    cu = list(cu_base)
                    if cg > 0:
                        cu.append({"name": f"{args.rule}-group", "kind": "group", "block_offset": 0,
                                   "gate": grp_cand["gate"], "up": grp_cand["up"],
                                   "down": (-cg * u_grp_fixed)[:, None].expand(-1, len(grp_cand["gate"])).cpu()})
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
                    cell_unit["down"] = (-c_final * u_cell_fixed)[:, None].expand(-1, len(cell_unit["gate"])).cpu()
                c_g_final = cg_pick
                units.append({"name": f"{args.rule}-group", "kind": "group", "block_offset": 0,
                              "gate": grp_cand["gate"], "up": grp_cand["up"],
                              "down": (-c_g_final * u_grp_fixed)[:, None].expand(-1, len(grp_cand["gate"])).cpu()})
                cur_mass, cur_greedy = cg_scan[(c_pick, cg_pick)]
                grp_info = {k: grp_cand[k] for k in ("auroc", "bal_acc", "lam", "tier", "max_fire", "max_task")}
                print(f"[16b] -> KEEP group (+4 neurons in B, c={c_final:g}, c_g={c_g_final:g})", flush=True)
            else:
                print("[16b] -> REJECT group (0 neurons)", flush=True)

    # ---- Step 5b: Post-growth prune (prune-grow-prune) for partially-overlapping prior units ----
    if args.prune and n_prior_kept > 0 and len(units) > n_prior_kept:
        prior_ids = {id(u) for u in units[:n_prior_kept]}
        kept = list(units)
        post_dropped = False
        for offset_pass in (0, -1):
            for idx in reversed(range(len(kept))):
                if id(kept[idx]) not in prior_ids or kept[idx]["block_offset"] != offset_pass:
                    continue
                trial = kept[:idx] + kept[idx + 1 :]
                m_tr, _, _ = assemble_from_units(base_sd, base_cfg, block, trial)
                m_val, g_val = mass(m_tr, data_rule)
                del m_tr
                drop = (m_val >= cur_mass - args.prune_tol) and (g_val >= cur_greedy - args.prune_tol)
                print(f"  [post-prune] test off {kept[idx]['name']}: mass {cur_mass:.3f} -> {m_val:.3f}, "
                      f"greedy {cur_greedy:.3f} -> {g_val:.3f} -> {'PRUNE' if drop else 'KEEP'}", flush=True)
                if drop:
                    kept = trial
                    cur_mass, cur_greedy = m_val, g_val
                    post_dropped = True
        units = kept
        if post_dropped and cell_unit is not None and cell_unit in units:
            # Re-scan c for the new cell_unit now that conflicting prior units are gone
            others = [u for u in units if u is not cell_unit]
            cs = {}
            for c in (1.5, 2, 3, 4, 6, 8):
                cu = others + [{**cell_unit, "down": (-c * u_cell_fixed)[:, None].expand(-1, len(cell_unit["gate"])).cpu()}]
                m_c, _, _ = assemble_from_units(base_sd, base_cfg, block, cu)
                cs[c] = mass(m_c, data_rule)
                del m_c
            best_m = max(m for m, _ in cs.values())
            c_final = min(c for c, (m, _) in cs.items() if m >= best_m - 0.01)
            cell_unit["down"] = (-c_final * u_cell_fixed)[:, None].expand(-1, len(cell_unit["gate"])).cpu()
            cur_mass, cur_greedy = cs[c_final]
            print("[16b] post-prune c rescan: " + ", ".join(f"{c:g}:{m:.3f}/{g:.3f}" for c, (m, g) in cs.items())
                  + f" -> c={c_final:g}", flush=True)

    # ---- Step 6: Assemble & save ----
    final_m, final_sd, final_cfg = assemble_from_units(base_sd, base_cfg, block, units)
    del final_m
    n_prev = sum(len(u["gate"]) for u in units if u["block_offset"] == -1)
    n_cur = sum(len(u["gate"]) for u in units if u["block_offset"] == 0)
    n_tot = n_prev + n_cur
    out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
    out_ck["grow16b"] = {
        "base_ckpt": base_path, "game": args.game, "block": block, "units": units,
        "u_cell": u_cell_fixed.cpu(),
        "u_group": u_grp_fixed.cpu() if u_grp_fixed is not None else None,
        "history": history + [{
            "rule": args.rule, "prune": bool(args.prune), "fit_games": args.fit_games,
            "neurons_prev": n_prev, "neurons_cur": n_cur, "total_neurons": n_tot,
            "c": c_final, "c_g": c_g_final, "mass": cur_mass, "greedy": cur_greedy,
            "cell": {k: best_cell[k] for k in ("auroc", "bal_acc", "lam", "tier", "max_fire", "max_task")} if best_cell else None,
            "group": grp_info,
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[16b] SAVED {args.out}: block={block}, units={[u['name'] for u in units]}, "
          f"total_neurons={n_tot} (B-1:{n_prev}, B:{n_cur}), c={c_final:g}, c_g={c_g_final:g}", flush=True)


if __name__ == "__main__":
    main()
