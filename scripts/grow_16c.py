"""Stage 16c-1: zero-formula, zero-label neuron growth from sparse black-box referee feedback.

Removes both the hand-written rule formula (allowed() over all cells) and hand-given per-direction
concept labels (lines) from grow_16b.py. The new rule exists ONLY inside a black-box referee that
checks the single cell the model chooses on each position and returns 1 bit (legal / illegal):

  1. Zero-formula block localization (locate_sparse): hooks block L's input with -c*u ONLY on the
     single rejected cell of round-0 failed positions, picking the block whose intervention yields
     the highest black-box referee pass rate.
  2. Multi-round closed-loop sparse growth (on 80% train / 20% held-out fit games):
       - Phase A (active-pool refit, up to --max_rounds): each round decodes greedy moves on train
         positions, queries the referee only on unseen (position, cell) pairs, adds them to the
         binary feedback pool (+1 veto, 0 keep; unplayed cells remain neutral), refits one 4n unit
         via grow_16b's parameter-free single/cross selector, and picks write strength c by held-out
         referee pass rate.
       - Phase B (optional residual 4n unit, --max_residual): if >=10 train failures remain after
         Phase A, fits a residual 4n unit on the surviving mistakes vs passes; kept only if held-out
         referee pass rate rises by >= 0.01.
  3. Sparse prune-grow-prune continual switching: reuses grow_16b's atomic units and anchored base
     bus u, evaluating both pre-prune and post-prune strictly by held-out referee pass rate.
"""

import argparse
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import torch
import torch.nn.functional as F

from pinwheel.interp.common import prompts
from pinwheel.interp.hooks import capture
from pinwheel.model import GPT, GPTConfig
from pinwheel.tokenizer import load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from compile_plant import Write, collect, negative_prompts  # noqa: E402
from grow_16b import (  # noqa: E402
    assemble_from_units,
    assemble_or_empty,
    fit_unified_unit,
    parse_tries,
    prev_shell,
    unit_neurons,
)
from grow_plant import fit_one_const, game_slice, insert_empty_block  # noqa: E402
from plant_games import GAMES, allowed  # noqa: E402

torch.set_num_threads(4)


def referee(G, states, moves, rule):
    """Black-box referee: given the model's 1 chosen cell per position, returns bool (legal under rule).

    This is the ONLY function in grow_16c.py allowed to inspect the new rule.
    For Minesweeper, only visible rule legality is checked (never peeks at hidden mines).
    """
    ok = torch.zeros(len(states), dtype=torch.bool)
    for i, (st, mv) in enumerate(zip(states, moves.tolist())):
        if mv < 0 or not G.cells(st)[mv]:
            continue
        if G.name == "othello" and not G.favoured(st)[mv]:
            continue
        ok[i] = True if rule == "normal" else bool(allowed(G, st, rule)[mv])
    return ok


@torch.no_grad()
def greedy_move(model, x, first, second, cell_of, batch_size=250):
    """Fast 2-pass greedy 2-token move decode; returns cell index in [0, n_cells) or -1 if malformed."""
    dev = next(model.parameters()).device
    f_ids = torch.tensor(first, device=dev)
    s_ids = torch.tensor(second, device=dev)
    cmap = cell_of.to(dev)
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g1 = model(xb, last=True)[:, -1].argmax(-1)
            g2 = model(torch.cat([xb, g1[:, None]], 1), last=True)[:, -1].argmax(-1)
        a_m = g1[:, None] == f_ids
        b_m = g2[:, None] == s_ids
        ok = a_m.any(-1) & b_m.any(-1)
        a = a_m.float().argmax(-1)
        b = b_m.float().argmax(-1)
        out.append(torch.where(ok, cmap[a, b], -1).cpu())
    return torch.cat(out)


def eval_referee_pass(model, xp, states, ans, G, rule):
    """Return (pass_rate, moves, ok_bool) using black-box referee on greedy moves."""
    mv = greedy_move(model, xp, *ans)
    ok = referee(G, states, mv, rule)
    return ok.float().mean().item(), mv, ok


def game_id_of(G, item):
    if G.name == "mines":
        return int(item["id"][1:].split("-")[0])
    return item["id"].rsplit("-", 1)[0]


def split_tr_ho(G, items, ho_frac=0.2):
    """Split items by whole game into train (80%) and held-out acceptance (20%), plus 5-fold game IDs for tr."""
    gids = []
    by_game = {}
    for it in items:
        gid = game_id_of(G, it)
        if gid not in by_game:
            gids.append(gid)
            by_game[gid] = []
        by_game[gid].append(it)
    n_g = len(gids)
    n_ho = max(1, round(ho_frac * n_g)) if n_g >= 2 else 0
    tr_gids = gids[: n_g - n_ho]
    ho_gids = gids[n_g - n_ho :] if n_ho > 0 else gids
    tr_items, tr_folds = [], []
    for gi, gid in enumerate(tr_gids):
        f = gi * 5 // max(1, len(tr_gids))
        for it in by_game[gid]:
            tr_items.append(it)
            tr_folds.append(f)
    ho_items = [it for gid in ho_gids for it in by_game[gid]]
    return tr_items, torch.tensor(tr_folds, dtype=torch.long), ho_items


@torch.no_grad()
def prob_of_cell(model, x, cells, first, second, cell_of, batch_size=250):
    """Exact 2-pass probability P(answer == cells[i]) for the specified cell of each position."""
    dev = next(model.parameters()).device
    a_of = torch.zeros(cell_of.numel(), dtype=torch.long)
    b_of = torch.zeros(cell_of.numel(), dtype=torch.long)
    for a in range(cell_of.size(0)):
        for b in range(cell_of.size(1)):
            a_of[cell_of[a, b]] = a
            b_of[cell_of[a, b]] = b
    f_all = torch.tensor([first[a_of[c]] for c in cells.tolist()], dtype=torch.long)
    s_all = torch.tensor([second[b_of[c]] for c in cells.tolist()], dtype=torch.long)
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(dev)
        ft = f_all[i : i + batch_size].to(dev)
        st = s_all[i : i + batch_size].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l1 = model(xb, last=True)[:, -1].float()
            l2 = model(torch.cat([xb, ft[:, None]], 1), last=True)[:, -1].float()
        lp1 = torch.log_softmax(l1, -1).gather(1, ft[:, None])[:, 0]
        lp2 = torch.log_softmax(l2, -1).gather(1, st[:, None])[:, 0]
        out.append((lp1 + lp2).exp().cpu())
    return torch.cat(out)


@torch.no_grad()
def locate_sparse(G, model, xp_tr, sts_tr, ans, rule, c=3.0, max_pos=250):
    """Zero-formula block localization: write -c*u ONLY on the rejected move and pick argmax(1 - P(rejected))."""
    pass0, mv0, ok0 = eval_referee_pass(model, xp_tr, sts_tr, ans, G, rule)
    fail = (~ok0 & (mv0 >= 0)).nonzero()[:, 0]
    if len(fail) == 0:
        default_b = 4 if G.name == "othello" else 5
        print(f"[16c] locate_sparse: 0 failures on tr (pass={pass0:.3f}) -> default block {default_b}", flush=True)
        return default_b, {}

    if len(fail) > max_pos:
        step = len(fail) / max_pos
        fail = fail[torch.tensor([int(i * step) for i in range(max_pos)])]
    x_f = xp_tr[fail]
    sts_f = [sts_tr[i] for i in fail.tolist()]
    mv_f = mv0[fail]
    cells_f = torch.stack([G.cells(st) for st in sts_f])
    fav_f = torch.stack([G.favoured(st) for st in sts_f])
    veto_1 = torch.zeros(len(fail), G.n_cells, dtype=torch.bool)
    veto_1[torch.arange(len(fail)), mv_f] = True

    Ls = list(range(1, len(model.blocks)))
    with capture(model, "resid", Ls) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
        model(x_f.cuda(), last=True)

    scores = {}
    for L in Ls:
        h = rs[L][0][:, G.pos].float()
        u_L = h[fav_f.cuda()].mean(0) - h[(cells_f & ~fav_f).cuda()].mean(0)
        p_stay = prob_of_cell(Write(model, L, c, veto_1, u_L, G.pos), x_f, mv_f, *ans, batch_size=len(x_f)).mean().item()
        scores[L] = 1.0 - p_stay
    del rs
    pick = max(Ls, key=lambda L: scores[L])
    print(f"[16c] locate_sparse ({len(fail)} failed tr positions, base pass={pass0:.3f}, 1-P(rejected) at c={c:g}):\n  "
          + ", ".join(f"{L}:{scores[L]:.3f}" for L in Ls) + f"\n  -> block {pick}", flush=True)
    return pick, scores


def prune_pass_sparse(base_sd, base_cfg, block, units, xp_ho, sts_ho, ans, G, rule, cur_ho, prune_tol, tag, eligible_ids=None):
    """Atomic unit pruning evaluated strictly by held-out referee pass rate."""
    kept = list(units)
    dropped_any = False
    for idx in reversed(range(len(kept))):
        u = kept[idx]
        if eligible_ids is not None and id(u) not in eligible_ids:
            continue
        trial = kept[:idx] + kept[idx + 1 :]
        m_tr, _, _ = assemble_from_units(base_sd, base_cfg, block, trial)
        ho_val, _, _ = eval_referee_pass(m_tr, xp_ho, sts_ho, ans, G, rule)
        del m_tr
        drop = ho_val >= cur_ho - prune_tol
        print(f"  [{tag}] test off {u['name']} ({u['mode']}, {unit_neurons(u)}n): "
              f"ho_pass {cur_ho:.3f} -> {ho_val:.3f} -> {'PRUNE' if drop else 'KEEP'}", flush=True)
        if drop:
            kept = trial
            cur_ho = ho_val
            dropped_any = True
    return kept, cur_ho, dropped_any


def pool_to_tensors(seen, n_tr, n_cells, fold_tr):
    """Convert {(pos_i, cell_j): is_veto} dict to (active_mask, y_bin, folds_act) for fit_unified_unit."""
    active_mask = torch.zeros(n_tr, n_cells, dtype=torch.bool)
    y_grid = torch.zeros(n_tr, n_cells, dtype=torch.bool)
    for (i, j), is_veto in seen.items():
        active_mask[i, j] = True
        y_grid[i, j] = bool(is_veto)
    y_bin = y_grid[active_mask]
    folds_act = fold_tr[:, None].expand(n_tr, n_cells)[active_mask]
    return active_mask, y_bin, folds_act


def make_unit_dict(name, cand, u_cell_fixed, c_val):
    down_c = (-c_val * u_cell_fixed)[:, None].expand(-1, len(cand["gate"])).cpu()
    return {
        "name": name, "kind": "cell", "mode": cand["mode"],
        "prev": cand["prev"], "cur": (cand["gate"], cand["up"], down_c),
        "avoid_dir": cand["avoid_dir"],
    }


def scan_c_sparse(base_sd, base_cfg, block, base_units, name, cand, u_cell_fixed, xp_ho, sts_ho, ans, G, rule,
                  c_grid=(0, 1.5, 2, 3, 4, 6, 8), min_gain=0.005):
    """Scan write strength c strictly by held-out referee pass rate; pick smallest c within 0.01 of best."""
    cs = {}
    for c in c_grid:
        cu = base_units if c == 0 else base_units + [make_unit_dict(name, cand, u_cell_fixed, c)]
        m_c, _, _ = assemble_from_units(base_sd, base_cfg, block, cu)
        cs[c], _, _ = eval_referee_pass(m_c, xp_ho, sts_ho, ans, G, rule)
        del m_c
    best_r = max(cs.values())
    if 0 in cs and best_r <= cs[0] + min_gain:
        return 0.0, cs[0], cs
    c_pick = min(c for c, r in cs.items() if c > 0 and r >= best_r - 0.01)
    return float(c_pick), cs[c_pick], cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="base 11d checkpoint OR a previously grown 16c checkpoint")
    ap.add_argument("--game", choices=sorted(GAMES), default="othello")
    ap.add_argument("--rule", default="two", help="black-box referee rule name, or 'normal'")
    ap.add_argument("--fit_start", type=int, default=0)
    ap.add_argument("--fit_games", type=int, default=30)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--max_rounds", type=int, default=3, help="active-pool closed-loop refit rounds")
    ap.add_argument("--max_residual", type=int, default=1, help="max extra residual 4n units after Phase A")
    ap.add_argument("--prune", type=int, default=1, help="1: prune-grow-prune (default); 0: pure append")
    ap.add_argument("--prune_tol", type=float, default=0.005)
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    in_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    G = GAMES[args.game]
    tries = parse_tries(args.tries)

    prior = in_ck.get("grow16c")
    if prior is not None:
        base_path = prior["base_ckpt"]
        base_ck = torch.load(base_path, map_location="cpu", weights_only=True)
        base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
        block = prior["block"]
        units = copy.deepcopy(prior["units"])
        u_cell_fixed = prior["u_cell"].cuda() if prior["u_cell"] is not None else None
        history = list(prior["history"])
        print(f"[16c] continuing from {args.ckpt} (base={base_path}, block={block}, "
              f"prior_units={[(u['name'], u['mode']) for u in units]})", flush=True)
    else:
        base_path = args.ckpt
        base_ck = in_ck
        base_sd, base_cfg = base_ck["model"], base_ck["model_config"]
        block = None
        units = []
        u_cell_fixed = None
        history = []

    tok = load_tokenizer(Path(base_ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    ans = G.answer(tok)
    fit, _ = game_slice(G, args.fit_start, args.fit_start + args.fit_games, args.n_val)
    tr_items, fold_tr, ho_items = split_tr_ho(G, fit)
    sts_tr = [G.state(it) for it in tr_items]
    sts_ho = [G.state(it) for it in ho_items]
    xp_tr = prompts(tok, tr_items)
    xp_ho = prompts(tok, ho_items)
    n_tr, T = xp_tr.shape
    POS = G.pos
    print(f"[16c] game={args.game} rule={args.rule} games={args.fit_start}-{args.fit_start + args.fit_games} "
          f"(tr={n_tr}, ho={len(ho_items)}), prune={args.prune}, mode={args.force_mode}", flush=True)

    # ---- Step 0: Zero-formula block localization ----
    if block is None:
        if args.rule == "normal":
            block = 4 if args.game == "othello" else 5
        else:
            m0, _, _ = assemble_from_units(base_sd, base_cfg, 0, [])
            block, _ = locate_sparse(G, m0, xp_tr, sts_tr, ans, args.rule)
            del m0

    # ---- Step 1: Pre-growth atomic prune (strictly by ho referee pass rate) ----
    m_cur, _, _ = assemble_from_units(base_sd, base_cfg, block, units)
    cur_ho, _, _ = eval_referee_pass(m_cur, xp_ho, sts_ho, ans, G, args.rule)
    cur_tr, _, _ = eval_referee_pass(m_cur, xp_tr, sts_tr, ans, G, args.rule)
    del m_cur
    print(f"[16c] before prune: units={[(u['name'], u['mode']) for u in units]} "
          f"({sum(unit_neurons(u) for u in units)}n), tr_pass={cur_tr:.3f}, ho_pass={cur_ho:.3f}", flush=True)

    if args.prune and units:
        units, cur_ho, _ = prune_pass_sparse(
            base_sd, base_cfg, block, units, xp_ho, sts_ho, ans, G, args.rule, cur_ho, args.prune_tol, "prune"
        )
        m_ap, _, _ = assemble_from_units(base_sd, base_cfg, block, units)
        cur_tr, _, _ = eval_referee_pass(m_ap, xp_tr, sts_tr, ans, G, args.rule)
        del m_ap
        print(f"[16c] after prune: units={[(u['name'], u['mode']) for u in units]} "
              f"({sum(unit_neurons(u) for u in units)}n), tr_pass={cur_tr:.3f}, ho_pass={cur_ho:.3f}", flush=True)
    n_prior_kept = len(units)

    # Early exit if returning to normal OR if tr already has <3 failures
    if args.rule == "normal" or int(round((1.0 - cur_tr) * n_tr)) < 3:
        final_m, final_sd, final_cfg = assemble_from_units(base_sd, base_cfg, block, units)
        del final_m
        n_tot = sum(unit_neurons(u) for u in units)
        out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
        out_ck["grow16c"] = {
            "base_ckpt": base_path, "game": args.game, "block": block, "units": units,
            "u_cell": u_cell_fixed.cpu() if u_cell_fixed is not None else None,
            "history": history + [{"rule": args.rule, "prune": bool(args.prune), "neurons": n_tot,
                                   "tr_pass": cur_tr, "ho_pass": cur_ho, "tr_queries": 0}],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_ck, args.out)
        print(f"[16c] SAVED {args.out}: rule={args.rule}, total_neurons={n_tot}, "
              f"tr_pass={cur_tr:.3f}, ho_pass={cur_ho:.3f}", flush=True)
        return

    # ---- Step 2: Prepare base ordinary-game features, anchored base bus u, and invariant B-1 activations ----
    empty_tr = torch.stack([G.cells(st) for st in sts_tr])
    fav_tr = torch.stack([G.favoured(st) for st in sts_tr])
    is_cell_tr = torch.zeros(n_tr, T, dtype=torch.bool)
    is_cell_tr[:, POS] = empty_tr
    negs = negative_prompts(G, tok, args.negatives, args.data_dir, args.plus)
    nfit = {k: int(0.8 * len(v)) for k, v in negs.items()}
    ins_sd0, ins_cfg0 = insert_empty_block(base_sd, base_cfg, block)

    if u_cell_fixed is None:
        m_e0 = GPT(GPTConfig(**ins_cfg0)).cuda()
        m_e0.load_state_dict(ins_sd0)
        _, R_base = collect(m_e0.eval(), xp_tr, block)
        del m_e0
        Rf = R_base[:, POS].float()
        u_cell_fixed = (Rf[fav_tr].mean(0) - Rf[empty_tr & ~fav_tr].mean(0)).cuda()
        del R_base

    b_prev = block - 1
    m_b0 = GPT(GPTConfig(**ins_cfg0)).cuda()
    m_b0.load_state_dict(ins_sd0)
    X0, R0 = collect(m_b0.eval(), xp_tr, b_prev)
    NX0 = {k: collect(m_b0, v, b_prev)[0] for k, v in negs.items()}
    del m_b0
    w_b0 = fit_one_const(X0, NX0, nfit)

    prev_base = prev_shell(units)
    avoid_base = [u.get("avoid_dir") for u in units if u.get("avoid_dir") is not None]
    m_pre = assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_base)
    X_cur, _ = collect(m_pre, xp_tr, block)
    NX_cur = {k: collect(m_pre, v, block)[0] for k, v in negs.items()}
    del m_pre

    # ---- Step 3 (Phase A): Multi-round active-pool sparse feedback refit of one 4n unit ----
    seen = {}
    tr_queries = 0
    best_unit = None
    best_cand = None
    best_c = 0.0
    best_ho = cur_ho
    best_tr = cur_tr
    round_logs = []

    for rnd in range(args.max_rounds):
        loop_units = units if best_unit is None else units + [best_unit]
        m_loop, _, _ = assemble_from_units(base_sd, base_cfg, block, loop_units)
        tr_r, mv_tr, ok_tr = eval_referee_pass(m_loop, xp_tr, sts_tr, ans, G, args.rule)
        del m_loop

        new_q = 0
        for i, (mv, ok) in enumerate(zip(mv_tr.tolist(), ok_tr.tolist())):
            if mv < 0:
                continue
            key = (i, mv)
            if key not in seen:
                seen[key] = not ok  # True => veto (+1), False => keep (0)
                new_q += 1
        tr_queries += new_q
        n_veto = sum(1 for v in seen.values() if v)
        n_keep = len(seen) - n_veto
        print(f"[16c] round {rnd}: tr_pass={tr_r:.3f}, new_queries={new_q} (total={tr_queries}), "
              f"pool={len(seen)} (veto={n_veto}, keep={n_keep})", flush=True)

        if rnd > 0 and new_q == 0:
            print("[16c] -> no new moves explored, stop Phase A", flush=True)
            break
        if n_veto < 3 or n_keep < 3:
            print("[16c] -> insufficient class counts in feedback pool, stop Phase A", flush=True)
            break

        active_mask, y_bin, folds_act = pool_to_tensors(seen, n_tr, G.n_cells, fold_tr)
        cand = fit_unified_unit(
            base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_base, avoid_base,
            X0, R0, NX0, w_b0, xp_tr, negs, nfit, tok,
            X_cur, NX_cur, is_cell_tr, POS, active_mask, y_bin, folds_act,
            tries, args, f"r{rnd}-cell",
        )
        if cand is None:
            break

        c_pick, ho_r, cs = scan_c_sparse(
            base_sd, base_cfg, block, units, f"{args.rule}-cell", cand, u_cell_fixed,
            xp_ho, sts_ho, ans, G, args.rule,
        )
        print(f"[16c] round {rnd} ho c scan: " + ", ".join(f"{c:g}:{r:.3f}" for c, r in cs.items())
              + f" -> c={c_pick:g} (ho_pass={ho_r:.3f})", flush=True)

        if c_pick > 0:
            u_cand = make_unit_dict(f"{args.rule}-cell", cand, u_cell_fixed, c_pick)
            m_chk, _, _ = assemble_from_units(base_sd, base_cfg, block, units + [u_cand])
            tr_after, _, _ = eval_referee_pass(m_chk, xp_tr, sts_tr, ans, G, args.rule)
            del m_chk
        else:
            u_cand, tr_after = None, cur_tr

        round_logs.append({
            "round": rnd, "tr_queries": tr_queries, "pool": len(seen),
            "mode": cand["mode"], "oof_bal_acc": cand["bal_acc"], "c": c_pick,
            "ho_pass": ho_r, "tr_pass_after": tr_after,
        })

        improved = (u_cand is not None) and (
            ho_r > best_ho + 1e-6 or (ho_r >= best_ho - 0.005 and tr_after > best_tr + 0.01)
        )
        if improved:
            best_unit, best_cand, best_c = u_cand, cand, c_pick
            best_ho, best_tr = ho_r, tr_after
            print(f"[16c] round {rnd} -> ACCEPT ({cand['mode']}, c={c_pick:g}, tr_pass={tr_after:.3f}, ho_pass={ho_r:.3f})",
                  flush=True)
        else:
            print(f"[16c] round {rnd} -> no ho gain (best ho={best_ho:.3f}), stop Phase A", flush=True)
            break

    if best_unit is not None:
        units.append(best_unit)
        cur_ho, cur_tr = best_ho, best_tr

    # ---- Step 4 (Phase B): Optional residual 4n unit on surviving tr mistakes ----
    res_logs = []
    for ri in range(args.max_residual):
        m_now, _, _ = assemble_from_units(base_sd, base_cfg, block, units)
        tr_now, mv_now, ok_now = eval_referee_pass(m_now, xp_tr, sts_tr, ans, G, args.rule)
        del m_now
        n_fail_now = int((~ok_now & (mv_now >= 0)).sum())
        n_pass_now = int((ok_now & (mv_now >= 0)).sum())
        if n_fail_now < 10 or n_pass_now < 10:
            print(f"[16c] residual {ri}: skipped (tr fails={n_fail_now}, passes={n_pass_now})", flush=True)
            break
        res_seen = {}
        new_q = 0
        for i, (mv, ok) in enumerate(zip(mv_now.tolist(), ok_now.tolist())):
            if mv < 0:
                continue
            res_seen[(i, mv)] = not ok
            if (i, mv) not in seen:
                seen[(i, mv)] = not ok
                new_q += 1
        tr_queries += new_q
        print(f"[16c] residual {ri}: tr_pass={tr_now:.3f}, new_queries={new_q} (total={tr_queries}), "
              f"fails={n_fail_now}, passes={n_pass_now}", flush=True)

        prev_res = prev_shell(units)
        avoid_res = [u.get("avoid_dir") for u in units if u.get("avoid_dir") is not None]
        m_pr = assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_res)
        X_res, _ = collect(m_pr, xp_tr, block)
        NX_res = {k: collect(m_pr, v, block)[0] for k, v in negs.items()}
        del m_pr

        active_r, y_r, folds_r = pool_to_tensors(res_seen, n_tr, G.n_cells, fold_tr)
        cand_r = fit_unified_unit(
            base_sd, base_cfg, ins_sd0, ins_cfg0, block, prev_res, avoid_res,
            X0, R0, NX0, w_b0, xp_tr, negs, nfit, tok,
            X_res, NX_res, is_cell_tr, POS, active_r, y_r, folds_r,
            tries, args, f"res{ri}-cell",
        )
        del X_res, NX_res
        if cand_r is None:
            break
        c_r, ho_r, cs_r = scan_c_sparse(
            base_sd, base_cfg, block, units, f"{args.rule}-res{ri}", cand_r, u_cell_fixed,
            xp_ho, sts_ho, ans, G, args.rule, min_gain=0.01,
        )
        print(f"[16c] residual {ri} ho c scan: " + ", ".join(f"{c:g}:{r:.3f}" for c, r in cs_r.items())
              + f" -> c={c_r:g} (ho_pass={ho_r:.3f} vs {cur_ho:.3f})", flush=True)
        if c_r > 0 and ho_r >= cur_ho + 0.01:
            u_res = make_unit_dict(f"{args.rule}-res{ri}", cand_r, u_cell_fixed, c_r)
            units.append(u_res)
            cur_ho = ho_r
            res_logs.append({"res": ri, "mode": cand_r["mode"], "c": c_r, "ho_pass": ho_r, "kept": True})
            print(f"[16c] residual {ri} -> ACCEPT (+4n, ho_pass={ho_r:.3f})", flush=True)
        else:
            res_logs.append({"res": ri, "mode": cand_r["mode"], "c": c_r, "ho_pass": ho_r, "kept": False})
            print(f"[16c] residual {ri} -> REJECT (gain < 0.01)", flush=True)
            break

    # ---- Step 5: Post-growth atomic prune & unblinded fresh-branch check (guards against sparse co-adaptation) ----
    if args.prune and n_prior_kept > 0 and len(units) > n_prior_kept:
        prior_ids = {id(u) for u in units[:n_prior_kept]}
        units, cur_ho, post_dropped = prune_pass_sparse(
            base_sd, base_cfg, block, units, xp_ho, sts_ho, ans, G, args.rule, cur_ho,
            args.prune_tol, "post-prune", eligible_ids=prior_ids,
        )
        if post_dropped and best_unit is not None and best_unit in units:
            others = [u for u in units if u is not best_unit]
            c_new, ho_new, cs_new = scan_c_sparse(
                base_sd, base_cfg, block, others, best_unit["name"], best_cand, u_cell_fixed,
                xp_ho, sts_ho, ans, G, args.rule, c_grid=(1.5, 2, 3, 4, 6, 8), min_gain=-1.0,
            )
            if c_new > 0:
                best_c = c_new
                best_unit["cur"] = make_unit_dict(best_unit["name"], best_cand, u_cell_fixed, best_c)["cur"]
                cur_ho = ho_new
                print("[16c] post-prune c rescan: " + ", ".join(f"{c:g}:{r:.3f}" for c, r in cs_new.items())
                      + f" -> c={best_c:g} (ho_pass={cur_ho:.3f})", flush=True)
        # If any prior unit still survived, check whether an unblinded fresh growth from base beats the co-adapted mix
        still_has_prior = any(id(u) in prior_ids for u in units)
        if still_has_prior:
            print("[16c] prior unit survived post-prune -> checking unblinded fresh growth from base", flush=True)
            m_b_fresh = assemble_or_empty(base_sd, base_cfg, ins_sd0, ins_cfg0, block, [])
            X_f, _ = collect(m_b_fresh, xp_tr, block)
            NX_f = {k: collect(m_b_fresh, v, block)[0] for k, v in negs.items()}
            ho_f0, _, _ = eval_referee_pass(m_b_fresh, xp_ho, sts_ho, ans, G, args.rule)
            tr_f0, _, _ = eval_referee_pass(m_b_fresh, xp_tr, sts_tr, ans, G, args.rule)
            del m_b_fresh
            seen_f, f_unit, f_ho, f_tr = {}, None, ho_f0, tr_f0
            for rnd in range(args.max_rounds):
                m_fl, _, _ = assemble_from_units(base_sd, base_cfg, block, [] if f_unit is None else [f_unit])
                _, mv_fl, ok_fl = eval_referee_pass(m_fl, xp_tr, sts_tr, ans, G, args.rule)
                del m_fl
                new_q = 0
                for i, (mv, ok) in enumerate(zip(mv_fl.tolist(), ok_fl.tolist())):
                    if mv >= 0 and (i, mv) not in seen_f:
                        seen_f[(i, mv)] = not ok
                        new_q += 1
                tr_queries += new_q
                if (rnd > 0 and new_q == 0) or sum(seen_f.values()) < 3 or len(seen_f) - sum(seen_f.values()) < 3:
                    break
                am_f, yb_f, fa_f = pool_to_tensors(seen_f, n_tr, G.n_cells, fold_tr)
                cand_f = fit_unified_unit(
                    base_sd, base_cfg, ins_sd0, ins_cfg0, block, [], [],
                    X0, R0, NX0, w_b0, xp_tr, negs, nfit, tok,
                    X_f, NX_f, is_cell_tr, POS, am_f, yb_f, fa_f, tries, args, f"fresh-r{rnd}",
                )
                if cand_f is None:
                    break
                cf, hor, _ = scan_c_sparse(
                    base_sd, base_cfg, block, [], f"{args.rule}-cell", cand_f, u_cell_fixed,
                    xp_ho, sts_ho, ans, G, args.rule,
                )
                if cf > 0:
                    uf = make_unit_dict(f"{args.rule}-cell", cand_f, u_cell_fixed, cf)
                    m_fc, _, _ = assemble_from_units(base_sd, base_cfg, block, [uf])
                    tr_fa, _, _ = eval_referee_pass(m_fc, xp_tr, sts_tr, ans, G, args.rule)
                    del m_fc
                else:
                    uf, tr_fa = None, tr_f0
                if uf is not None and (hor > f_ho + 1e-6 or (hor >= f_ho - 0.005 and tr_fa > f_tr + 0.01)):
                    f_unit, f_ho, f_tr = uf, hor, tr_fa
                else:
                    break
            del X_f, NX_f
            print(f"[16c] unblinded fresh comparison: kept ho_pass={cur_ho:.3f} ({sum(unit_neurons(u) for u in units)}n) "
                  f"vs fresh ho_pass={f_ho:.3f} ({unit_neurons(f_unit) if f_unit else 0}n)", flush=True)
            if f_unit is not None and f_ho >= cur_ho - args.prune_tol:
                units = [f_unit]
                cur_ho = f_ho
                print("[16c] -> REPLACE co-adapted units with clean fresh unit", flush=True)

    # ---- Step 6: Assemble & save ----
    final_m, final_sd, final_cfg = assemble_from_units(base_sd, base_cfg, block, units)
    final_tr, _, _ = eval_referee_pass(final_m, xp_tr, sts_tr, ans, G, args.rule)
    final_ho, _, _ = eval_referee_pass(final_m, xp_ho, sts_ho, ans, G, args.rule)
    del final_m
    n_prev = sum(len(u["prev"][0]) for u in units if u.get("prev") is not None)
    n_cur = sum(len(u["cur"][0]) for u in units if u.get("cur") is not None)
    n_tot = n_prev + n_cur
    out_ck = {**base_ck, "model": final_sd, "model_config": final_cfg}
    out_ck["grow16c"] = {
        "base_ckpt": base_path, "game": args.game, "block": block, "units": units,
        "u_cell": u_cell_fixed.cpu(),
        "history": history + [{
            "rule": args.rule, "prune": bool(args.prune),
            "fit_games": [args.fit_start, args.fit_start + args.fit_games],
            "neurons_prev": n_prev, "neurons_cur": n_cur, "total_neurons": n_tot,
            "tr_queries": tr_queries, "tr_pass": final_tr, "ho_pass": final_ho,
            "rounds": round_logs, "residuals": res_logs,
        }],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    print(f"[16c] SAVED {args.out}: block={block}, units={[(u['name'], u['mode']) for u in units]}, "
          f"total_neurons={n_tot} (B-1:{n_prev}, B:{n_cur}), tr_queries={tr_queries}, "
          f"tr_pass={final_tr:.3f}, ho_pass={final_ho:.3f}", flush=True)


if __name__ == "__main__":
    main()
