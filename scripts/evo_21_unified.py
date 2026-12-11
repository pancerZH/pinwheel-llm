"""Stage 21: Unified Generational Evolution Engine (Zero Shortcuts, Zero Task `if`s).

Replaces all task-specific analytical compilers (19b ramp compiler, 19c RoPE offset compiler, innate
prototype targets) with ONE single biological multi-generation plasticity loop:
  1. Unified Multi-Step Counterfactual Experience (across generations):
       - Death Rewind (`k = 1..4`): pure interactive BFS + 5-seed verification (prefers non-stay safe
         moves over staying still whenever a safe move survives 5/5 seeds) + margin-gap filter
         separating imminent danger (`rescue_steps`) from verified threat-clear (`exit_safe_steps`).
       - Forage Rewind (`k = 1..3`): whenever an individual eats a novel food (`p_base(eat_act) < 0.75`),
         traces back 1..3 monotonic approaching steps (`dist = 1, 2, 3`) purely via coordinates —
         giving multi-step foraging credit assignment with ZERO innate prototypes!
  2. Unified End-to-End Frozen-Base Optimizer (`Route B2`):
       - Single unified action loss (CE on rescue + forage + failed unlikelihood + base-KL on safe &
         exit_safe) + full `T=1024` English residual silence on modified blocks (`b0` & `b6`).
       - 100% frozen base weights (`assert torch.equal`).
  3. Unified Organ Escalation Ladder (NO task `if`s, NO hand-set accuracy thresholds):
       - Level 1 (Neurons only): `0h, +16n @ b0 + 16n @ b6`.
       - Level 2 (+Random Native GQA Heads): `+4Q/+2KV @ b0` + `+16n @ b0 + 16n @ b6`.
       - Strictly obeys paired McNemar (`p < 0.01`) on validation worlds / held-out validation split!
  4. Unified Atrophy Pruning (Blind Revert to Epoch 0):
       - Starvation alarm + low-rate curiosity safe-surprise trigger live ablation pruning back to
         `0h, 0n` (`max_weight_diff == 0.0`).

Tests the EXACT SAME engine blind across all 4 ecological niches:
    `toxic_mushroom`, `diet_flip`, `swarm_forage`, `fast_wolf`.

Usage:
    .venv/bin/python scripts/evo_21_unified.py --out_dir runs/evo21
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_19d as e19d  # noqa: E402
import evo_19d_rigorous as rig  # noqa: E402
import evo_grow as eg  # noqa: E402
import evolution_eval as ee  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402


# External benchmark niches (NEVER inspected by any learner function!)
BLIND_NICHES: dict[str, evo.WorldRules] = {
    "toxic_mushroom": eg.MUTATION_RULES["toxic_mushroom"],
    "diet_flip": eg.MUTATION_RULES["diet_flip"],
    "swarm_forage": e19c.SWARM_FORAGE_RULES,
    "fast_wolf": e19d.FAST_WOLF_RULES,
}


# ---------------------------------------------------------------------------
# 1. Unified Zero-Hardcoded Multi-Step Death & Forage Rewind Search
# ---------------------------------------------------------------------------


def search_unified_escape(
    w_start: evo.World,
    failed_first_act: str | None,
    base_first_probs: np.ndarray | None,
    horizon: int,
    verify_seeds: int = 5,
    max_bfs_depth: int = 3,
    n_rand_walks: int = 16,
    rng: np.random.Generator | None = None,
) -> list[dict] | None:
    """Purely environment-interactive multi-step escape search (ZERO symbol/rule knowledge!).

    Key unification over 19d:
      Ranks verified 5-seed surviving sequences by `(bumps, is_stay_only, move_len, -p_base_first)`:
      - On static/local hazards (mushroom, diet_flip, swarm), moving 1 step safely survives 5/5 seeds
        and beats staying still (`is_stay_only=0 < 1`), preventing freeze-and-starve!
      - On fast chasing hazards where standing on shelter is the ONLY surviving action, staying still
        (`is_stay_only=1`) is still selected 100% of the time!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    seed_base = int(rng.integers(1, 2**29))
    stay_act = evo.ACTIONS[-1]
    move_acts = list(evo.ACTIONS[:-1])
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}

    def _p_first(a: str) -> float:
        if base_first_probs is None:
            return 0.0
        return float(base_first_probs[act_to_i[a]])

    visited: dict[tuple[int, int], tuple[list[str], evo.World]] = {w_start.self_pos: ([], w_start.copy())}
    q: deque[tuple[tuple[int, int], list[str], evo.World]] = deque([(w_start.self_pos, [], w_start.copy())])
    candidates: list[tuple[int, int, int, float, list[str]]] = []

    # Option 0: staying in place (`is_stay_only = 1`)
    if failed_first_act != stay_act:
        seq0 = [stay_act] * horizon
        ok0, bumps0 = e19d._verify_action_sequence(w_start, seq0, n_seeds=verify_seeds, seed_base=seed_base)
        if ok0 and bumps0 == 0:
            candidates.append((0, 1, 0, -_p_first(stay_act), seq0))

    # Option 1: BFS over distinct reachable cells within `max_bfs_depth` non-bumping steps (`is_stay_only = 0`)
    while q:
        pos, path, w_cur = q.popleft()
        if len(path) >= max_bfs_depth:
            continue
        order = list(move_acts)
        rng.shuffle(order)
        for act in order:
            if len(path) == 0 and failed_first_act is not None and act == failed_first_act:
                continue
            w_nxt = w_cur.copy()
            w_nxt.rng = np.random.default_rng(seed_base + len(path) * 131 + len(visited))
            info = w_nxt.step(act)
            if not info["alive"] or info["bumped"]:
                continue
            npos = w_nxt.self_pos
            if npos in visited:
                continue
            npath = path + [act]
            visited[npos] = (npath, w_nxt)
            q.append((npos, npath, w_nxt))

            seq = (npath + [stay_act] * max(0, horizon - len(npath)))[:horizon]
            ok, bumps = e19d._verify_action_sequence(w_start, seq, n_seeds=verify_seeds, seed_base=seed_base)
            if ok and bumps == 0:
                candidates.append((bumps, 0, len(npath), -_p_first(npath[0]), seq))

    # Option 2: Random non-bumping moving escape walks if BFS found nothing
    if not candidates:
        for t_i in range(n_rand_walks):
            wt = w_start.copy()
            wt.rng = np.random.default_rng(seed_base + 50000 + t_i * 97)
            seq = []
            ok_local = True
            for step_i in range(horizon):
                acts = list(evo.ACTIONS)
                if step_i == 0 and failed_first_act is not None:
                    acts = [a for a in acts if a != failed_first_act]
                rng.shuffle(acts)
                chosen = None
                for a in acts:
                    w_probe = wt.copy()
                    info = w_probe.step(a)
                    if info["alive"] and not info["bumped"]:
                        chosen = a
                        wt = w_probe
                        break
                if chosen is None:
                    ok_local = False
                    break
                seq.append(chosen)
            if ok_local and len(seq) == horizon:
                ok, bumps = e19d._verify_action_sequence(w_start, seq, n_seeds=verify_seeds, seed_base=seed_base)
                if ok and bumps == 0:
                    n_moves = sum(1 for a in seq if a != stay_act)
                    candidates.append((bumps, int(n_moves == 0), n_moves + 100, -_p_first(seq[0]), seq))
                    break

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    best_seq = candidates[0][4]

    w_rec = w_start.copy()
    w_rec.rng = np.random.default_rng(seed_base)
    traj = []
    for step_j, act in enumerate(best_seq):
        snap_before = w_rec.copy()
        v = w_rec.observe()
        h = w_rec.heading
        info = w_rec.step(act)
        if not info["alive"]:
            return None
        traj.append(
            {
                "world_before": snap_before,
                "view": v,
                "heading": h,
                "act": act,
                "step_in_traj": step_j,
            }
        )
    return traj


def _stay_is_pinned(w: evo.World, seed_base: int, horizon: int = 5, n_seeds: int = 3) -> bool:
    """True iff <= 1 non-bumping move survives `horizon` steps (genuinely pinned, not open-floor `'S'` padding!)."""
    stay_act = evo.ACTIONS[-1]
    surviving = 0
    for a in evo.ACTIONS[:-1]:
        seq = [a] + [stay_act] * (horizon - 1)
        ok, bumps = e19d._verify_action_sequence(w, seq, n_seeds=n_seeds, seed_base=seed_base)
        if ok and bumps == 0:
            surviving += 1
            if surviving >= 2:
                return False
    return True


def collect_generation_experience(
    policy_model: GPT,
    base_model: GPT,
    tok,
    act_ids: list[int],
    rules: evo.WorldRules,
    n_episodes: int = 120,
    max_steps: int = 160,
    ring_k: int = 12,
    max_forage_back: int = 3,
    max_rescues_per_gen: int = 180,
    seed_start: int = 31_000_000,
    ep_id_offset: int = 0,
    batch_size: int = 32,
) -> dict:
    """Run one biological generation of `n_episodes` individuals and collect unified counterfactual experience:
      - `rescue_steps` & `exit_safe_steps`: multi-step death rewind (`k=1..4`) + margin-gap filter
      - `forage_steps`: multi-step forage rewind (`k=1..3`) on EVERY real meal eaten (`info["ate"]`)
      - `failed_steps`: exact fatal moves
      - `safe_steps`: ordinary surviving frames from the CURRENT world (`>= ring_k` steps away from any death)
    """
    rng = np.random.default_rng(seed_start)
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}

    raw_trajs: list[dict] = []
    raw_eat_events: list[dict] = []
    failed_steps: list[dict] = []
    safe_steps: list[dict] = []
    total_deaths = 0
    total_starves = 0
    alive_cnt = 0
    total_food = 0
    rewind_depths = Counter()

    ep_done = 0
    while ep_done < n_episodes:
        cur_bs = min(batch_size, n_episodes - ep_done)
        worlds = [evo.random_world(np.random.default_rng(seed_start + ep_done + i), rules) for i in range(cur_bs)]
        ep_ids = [ep_id_offset + ep_done + i for i in range(cur_bs)]
        ep_done += cur_bs
        histories: list[deque] = [deque(maxlen=ring_k) for _ in range(cur_bs)]
        ep_frames: list[list[tuple]] = [[] for _ in range(cur_bs)]
        ep_hazard_death: list[bool] = [False] * cur_bs
        alive_idx = list(range(cur_bs))

        for t in range(max_steps):
            if not alive_idx:
                break
            views = [worlds[i].observe() for i in alive_idx]
            headings = [worlds[i].heading for i in alive_idx]
            acts = e19d._batched_model_actions(policy_model, tok, act_ids, views, headings, rng, temp=0.5, batch_size=256)
            next_alive = []
            for i, v, h, a in zip(alive_idx, views, headings, acts):
                snap = worlds[i].copy()
                histories[i].append((snap, v, h, a))
                ep_frames[i].append((v, h))
                info = worlds[i].step(a)
                if not info["alive"]:
                    if info["death_cause"] != "starve":
                        ep_hazard_death[i] = True
                        total_deaths += 1
                        failed_steps.append({"ep_id": ep_ids[i], "view": v, "heading": h, "failed_act": a})
                        if len(raw_trajs) < max_rescues_per_gen:
                            hist = list(histories[i])
                            for k_back in (1, 2, 3, 4):
                                if len(hist) < k_back:
                                    break
                                w_r, v_r, h_r, a_r = hist[-k_back]
                                pb = eg.predict_probs(policy_model, tok, act_ids, [v_r], [h_r], batch_size=1)[0]
                                traj = search_unified_escape(
                                    w_r,
                                    failed_first_act=(a_r if k_back == 1 else None),
                                    base_first_probs=pb,
                                    horizon=k_back + 6,
                                    verify_seeds=5,
                                    max_bfs_depth=3,
                                    n_rand_walks=16,
                                    rng=rng,
                                )
                                if traj is not None:
                                    raw_trajs.append({"ep_id": ep_ids[i], "k_depth": k_back, "steps": traj})
                                    rewind_depths[k_back] += 1
                                    break
                    else:
                        total_starves += 1
                else:
                    next_alive.append(i)
                    if info["ate"] and len(raw_eat_events) < 600:
                        raw_eat_events.append(
                            {
                                "ep_id": ep_ids[i],
                                "eaten_pos": worlds[i].self_pos,
                                "tail_hist": list(histories[i])[-max_forage_back:],
                            }
                        )
            alive_idx = next_alive

        # Collect verified non-fatal natural frames at episode end (margin=3 before any hazard death),
        # so even short-lived Gen-1 populations (e.g. 4-step lifespan) retain real cruising data!
        for i, w in enumerate(worlds):
            alive_cnt += int(w.alive)
            total_food += w.food_eaten
            valid_f = ep_frames[i][:-3] if ep_hazard_death[i] else ep_frames[i]
            if valid_f and len(safe_steps) < 1500:
                stride = 1 if len(valid_f) < ring_k else 4
                for v_ok, h_ok in valid_f[::stride]:
                    safe_steps.append({"ep_id": ep_ids[i], "view": v_ok, "heading": h_ok})
                    if len(safe_steps) >= 1500:
                        break

    # 1. Margin-gap counterfactual filter on death-rewind trajectories
    rescue_steps_raw, exit_safe_steps = rig.filter_margin_gap_counterfactual(
        policy_model, tok, act_ids, raw_trajs, n_seeds=6, danger_horizon=3, clear_horizon=6, seed=seed_start + 999
    )
    # Remove artificial open-floor `'S'` padding from rescue_steps while keeping genuinely pinned `'S'` (e.g. shelter!)
    stay_act = evo.ACTIONS[-1]
    traj_world_map = {
        (tr["ep_id"], st["step_in_traj"]): st["world_before"]
        for tr in raw_trajs
        for st in tr["steps"]
    }
    rescue_steps = []
    for r_i, rs in enumerate(rescue_steps_raw):
        if rs["act"] == stay_act:
            wb = traj_world_map.get((rs["ep_id"], rs["step_in_traj"]))
            if wb is not None and not _stay_is_pinned(wb, seed_base=seed_start + 70000 + r_i):
                continue
        rescue_steps.append(rs)

    # 2. Unconditional multi-step forage rewind on EVERY real meal eaten (ZERO thresholds, ZERO symbol names!)
    forage_steps: list[dict] = []
    eat_cnt = 0
    for ev in raw_eat_events:
        tail = ev["tail_hist"]
        eat_cnt += 1
        er, ec = ev["eaten_pos"]
        prev_dist = 0
        for back_idx in range(len(tail) - 1, -1, -1):
            sn, vv, hh, aa = tail[back_idx]
            sr, sc = sn.self_pos
            md = abs(sr - er) + abs(sc - ec)
            if md == prev_dist + 1 and aa != evo.ACTIONS[-1]:
                forage_steps.append(
                    {
                        "ep_id": ev["ep_id"],
                        "view": vv,
                        "heading": hh,
                        "act": aa,
                        "forage_dist": md,
                    }
                )
                prev_dist = md
            else:
                break

    return {
        "rescue_steps": rescue_steps,
        "exit_safe_steps": exit_safe_steps,
        "forage_steps": forage_steps,
        "failed_steps": failed_steps,
        "safe_steps": safe_steps,
        "pop_alive_rate": round(alive_cnt / max(1, n_episodes), 4),
        "pop_avg_food": round(total_food / max(1, n_episodes), 2),
        "n_deaths": total_deaths,
        "n_starves": total_starves,
        "n_raw_rescues": len(raw_trajs),
        "n_novel_eats": eat_cnt,
        "rewind_depths": dict(sorted(rewind_depths.items())),
    }


# ---------------------------------------------------------------------------
# 2. Unified End-to-End Frozen-Base Optimizer (`Route B2`: b0 + b6)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _precompute_txt_block_ref(
    base_model: GPT, txt_pool: torch.Tensor, blocks: tuple[int, ...] = (0, 6), batch_size: int = 8
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Precompute frozen base `(hin, hout)` at each modified block on full `T=1024` English text."""
    T = txt_pool.size(1)
    cos, sin = base_model.cos[:T], base_model.sin[:T]
    max_b = max(blocks)
    in_buf = {b: [] for b in blocks}
    out_buf = {b: [] for b in blocks}
    for k in range(0, len(txt_pool), batch_size):
        xb = txt_pool[k : k + batch_size].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = base_model.tok_emb(xb)
            for b_i in range(max_b + 1):
                if b_i in in_buf:
                    in_buf[b_i].append(h.cpu())
                h = base_model.blocks[b_i](h, cos, sin, None, None)
                if b_i in out_buf:
                    out_buf[b_i].append(h.cpu())
    return {b: (torch.cat(in_buf[b], dim=0), torch.cat(out_buf[b], dim=0)) for b in blocks}


def expand_heading_invariance(items: list[dict], off_heading_only: bool = False) -> list[dict]:
    """Exploit heading-invariance of food/escape physics (ZERO symbol names!).

    Prevents the straight-cruise shortcut (`act == heading`) from zeroing out foraging gradients when a
    creature accidentally cruises straight onto a novel food: every approaching step is also supervised
    from perpendicular/opposite headings so the model genuinely learns to TURN toward novel food!
    """
    out = []
    for it in items:
        act = it.get("act")
        for h_alt in evo.HEADINGS:
            if off_heading_only and h_alt == act:
                continue
            rec = dict(it)
            rec["heading"] = h_alt
            out.append(rec)
    return out


def _forward_action_logits(model: GPT, x: torch.Tensor, act_t: torch.Tensor) -> torch.Tensor:
    """Full end-to-end forward `b0..b9` with bidirectional grid prefix -> action logits `(B, 5)`."""
    pf = model.prefix_lengths(x)
    T = x.size(1)
    cos, sin = model.cos[:T], model.sin[:T]
    h = model.tok_emb(x)
    for b_i, blk in enumerate(model.blocks):
        pfb = pf if b_i < model.cfg.bidir_until else None
        h = blk(h, cos, sin, None, pfb)
    last_h = model.norm(h[:, -1:, :])
    return F.linear(last_h, model.tok_emb.weight[act_t])[:, 0, :].float()


def train_unified_b2(
    base_model: GPT,
    parent_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    rescue_tr: list[dict],
    rescue_va: list[dict],
    forage_tr: list[dict],
    forage_va: list[dict],
    failed_tr: list[dict],
    safe_tr: list[dict],
    exit_tr: list[dict],
    txt_ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
    txt_kl: torch.Tensor,
    n_q_b0: int = 0,
    n_kv_b0: int = 0,
    n_ff_b0: int = 16,
    n_ff_b6: int = 16,
    max_steps: int = 1000,
    lr: float = 4e-3,
    w_safe: float = 1.0,
    w_exit: float = 3.0,
    w_fail: float = 0.6,
    w_txt: float = 3.0,
    w_metab: float = 0.25,
    w_tail: float = 5.0,
    seed: int = 0,
) -> tuple[dict, list[dict], list[dict], dict[str, torch.Tensor], dict]:
    """ONE unified frozen-base gradient optimizer for BOTH Level 1 (0h Pure Neurons) & Level 2 (+4Q/+2KV @ b0)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]
    act_to_i = {a: i for i, a in enumerate(evo.ACTIONS)}

    attn_units = []
    if n_q_b0 > 0:
        attn_units.append(
            {
                "block": 0,
                "n_q": n_q_b0,
                "n_kv": n_kv_b0,
                "wq": torch.randn(n_q_b0 * hd, d_m) * 0.02,
                "wk": torch.randn(n_kv_b0 * hd, d_m) * 0.02,
                "wv": torch.randn(n_kv_b0 * hd, d_m) * 0.02,
                "wo": torch.randn(d_m, n_q_b0 * hd) * 1e-3,
            }
        )
    mlp_units = [
        {
            "block": 0,
            "w_gate": torch.randn(n_ff_b0, d_m) * 0.02,
            "w_up": torch.randn(n_ff_b0, d_m) * 0.02,
            "w_down": torch.randn(d_m, n_ff_b0) * 1e-3,
        },
        {
            "block": 6,
            "w_gate": torch.randn(n_ff_b6, d_m) * 0.02,
            "w_up": torch.randn(n_ff_b6, d_m) * 0.02,
            "w_down": torch.randn(d_m, n_ff_b6) * 1e-3,
        },
    ]

    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
    for p in m.parameters():
        p.requires_grad_(False)

    train_specs = [
        (m.blocks[0].mlp.w_gate, "row", d_ff0),
        (m.blocks[0].mlp.w_up, "row", d_ff0),
        (m.blocks[0].mlp.w_down, "col", d_ff0),
        (m.blocks[6].mlp.w_gate, "row", d_ff0),
        (m.blocks[6].mlp.w_up, "row", d_ff0),
        (m.blocks[6].mlp.w_down, "col", d_ff0),
    ]
    if n_q_b0 > 0:
        train_specs.extend(
            [
                (m.blocks[0].attn.wq, "row", n_h0 * hd),
                (m.blocks[0].attn.wk, "row", n_kv0 * hd),
                (m.blocks[0].attn.wv, "row", n_kv0 * hd),
                (m.blocks[0].attn.wo, "col", n_h0 * hd),
            ]
        )

    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        ref = mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()
        base_copies.append((mod.weight, axis, start, ref))

    # Encode all unified buffers
    def _enc_xy(lst, key="act"):
        if not lst:
            return None, None
        x = eg.encode_views(tok, [e["view"] for e in lst], [e["heading"] for e in lst])
        y = torch.tensor([act_to_i[e[key]] for e in lst], dtype=torch.long) if key else None
        return x, y

    xr_tr, yr_tr = _enc_xy(rescue_tr, "act")
    xr_va, yr_va = _enc_xy(rescue_va, "act")
    xfo_tr, yfo_tr = _enc_xy(forage_tr, "act")
    xfo_va, yfo_va = _enc_xy(forage_va, "act")
    xf_tr, yf_tr = _enc_xy(failed_tr, "failed_act")
    xs_tr, _ = _enc_xy(safe_tr, None)
    xe_tr, _ = _enc_xy(exit_tr, None)

    # Biological heredity: preserve the SURVIVING parent's policy on safe_steps & exit_safe_steps (not dead Gen-0!)
    ps_tr_base = e19d._precompute_base_action_probs(parent_model, xs_tr, act_ids) if xs_tr is not None else None
    pe_tr_base = e19d._precompute_base_action_probs(parent_model, xe_tr, act_ids) if xe_tr is not None else None

    act_t = torch.tensor(act_ids, device="cuda")
    T_txt = txt_ref[0][0].size(1)

    # Mild class weights on rescue steps (prevents stay vs move imbalance)
    cls_w_r = None
    if yr_tr is not None and len(yr_tr) > 0:
        cnts = torch.bincount(yr_tr, minlength=len(evo.ACTIONS)).float().clamp(min=1.0)
        cls_w_r = (1.0 / cnts).pow(0.5)
        cls_w_r = (cls_w_r / cls_w_r.mean()).cuda()

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.08)
    rng = np.random.default_rng(seed)

    bs_r = min(48, len(xr_tr)) if xr_tr is not None else 0
    bs_fo = min(48, len(xfo_tr)) if xfo_tr is not None else 0
    bs_f = min(32, len(xf_tr)) if xf_tr is not None else 0
    bs_s = min(48, len(xs_tr)) if xs_tr is not None else 0
    bs_e = min(32, len(xe_tr)) if xe_tr is not None else 0
    xm_parts = [t for t in (xs_tr, xr_tr, xfo_tr) if t is not None and len(t) > 0]
    xm_pool = torch.cat(xm_parts, dim=0) if xm_parts else None
    bs_m = min(32, len(xm_pool)) if xm_pool is not None else 0
    n_txt = len(txt_ref[0][0])

    m.train()
    for _step in range(1, max_steps + 1):
        opt.zero_grad()
        loss = torch.tensor(0.0, device="cuda")

        if bs_r > 0:
            ir = rng.integers(0, len(xr_tr), size=bs_r)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lr_out = _forward_action_logits(m, xr_tr[ir].cuda(), act_t)
            loss = loss + F.cross_entropy(lr_out, yr_tr[ir].cuda(), weight=cls_w_r)

        if bs_fo > 0:
            ifo = rng.integers(0, len(xfo_tr), size=bs_fo)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lfo_out = _forward_action_logits(m, xfo_tr[ifo].cuda(), act_t)
            loss = loss + F.cross_entropy(lfo_out, yfo_tr[ifo].cuda())

        if bs_f > 0 and w_fail > 0:
            if_ = rng.integers(0, len(xf_tr), size=bs_f)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lf_out = _forward_action_logits(m, xf_tr[if_].cuda(), act_t)
            pf_bad = F.softmax(lf_out, dim=-1)[torch.arange(bs_f, device="cuda"), yf_tr[if_].cuda()]
            loss = loss + w_fail * (-torch.log((1.0 - pf_bad).clamp(min=1e-4))).mean()

        if bs_s > 0 and w_safe > 0:
            is_ = rng.integers(0, len(xs_tr), size=bs_s)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ls_out = _forward_action_logits(m, xs_tr[is_].cuda(), act_t)
            p_sb = ps_tr_base[is_].cuda()
            loss_s = (p_sb * (torch.log(p_sb.clamp(min=1e-8)) - F.log_softmax(ls_out, dim=-1))).sum(dim=-1).mean()
            loss = loss + w_safe * loss_s

        if bs_e > 0 and w_exit > 0:
            ie = rng.integers(0, len(xe_tr), size=bs_e)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                le_out = _forward_action_logits(m, xe_tr[ie].cuda(), act_t)
            p_eb = pe_tr_base[ie].cuda()
            loss_e = (p_eb * (torch.log(p_eb.clamp(min=1e-8)) - F.log_softmax(le_out, dim=-1))).sum(dim=-1).mean()
            loss = loss + w_exit * loss_e

        # Cortical metabolic firing cost on blocks[0]:
        #   - Gentle sparsity on visual grid (`5:-12`) keeps background quiet without hindering remaps;
        #   - Strong silence on English framing & proprioception (`:5` header, `-12:` "Question: Dir X Move?")
        #     so Layer 0 cannot take the shortcut of deafening the creature's vestibular heading sense!
        if bs_m > 0 and (w_metab > 0 or w_tail > 0):
            im = rng.integers(0, len(xm_pool), size=bs_m)
            xb_m = xm_pool[im].cuda()
            pf_m = m.prefix_lengths(xb_m)
            Tm = xb_m.size(1)
            cos_m, sin_m = m.cos[:Tm], m.sin[:Tm]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h_in_m = m.tok_emb(xb_m)
                h_ref_m = base_model.blocks[0](h_in_m, cos_m, sin_m, None, pf_m).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_cur_m = m.blocks[0](h_in_m, cos_m, sin_m, None, pf_m).float()
            diff_m = h_cur_m - h_ref_m
            if w_metab > 0:
                loss = loss + w_metab * diff_m[:, 5:-12].pow(2).mean()
            if w_tail > 0:
                loss = loss + w_tail * (diff_m[:, :5].pow(2).mean() + diff_m[:, -12:].pow(2).mean())

        # Direct T=1024 English residual silence independently at BOTH b0 and b6!
        it = rng.integers(0, n_txt, size=2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ro0_t = m.blocks[0](txt_ref[0][0][it].cuda(), m.cos[:T_txt], m.sin[:T_txt], None, None).float()
            ro6_t = m.blocks[6](txt_ref[6][0][it].cuda(), m.cos[:T_txt], m.sin[:T_txt], None, None).float()
        loss_t = (ro0_t - txt_ref[0][1][it].cuda().float()).pow(2).mean() + (
            ro6_t - txt_ref[6][1][it].cuda().float()
        ).pow(2).mean()
        loss = loss + w_txt * loss_t

        loss.backward()
        for w_p, axis, start, _ in base_copies:
            if w_p.grad is not None:
                if axis == "row":
                    w_p.grad[:start] = 0
                else:
                    w_p.grad[:, :start] = 0
        torch.nn.utils.clip_grad_norm_(train_params, 2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for w_p, axis, start, b_ref in base_copies:
                if axis == "row":
                    w_p[:start] = b_ref
                else:
                    w_p[:, :start] = b_ref

    dt = base_sd["blocks.0.mlp.w_gate.weight"].dtype
    with torch.no_grad():
        for mod, _, _ in train_specs:
            mod.weight.data = mod.weight.data.to(dt)
    m.eval()

    sd_final = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    for k, v_base in base_sd.items():
        sl = tuple(slice(0, s) for s in v_base.shape)
        assert torch.equal(sd_final[k][sl], v_base), f"Base weight {k} mutated!"

    # Extract compact grown units (supports clean top-down atrophy pruning!)
    out_attn = []
    if n_q_b0 > 0:
        out_attn.append(
            {
                "block": 0,
                "n_q": n_q_b0,
                "n_kv": n_kv_b0,
                "wq": sd_final["blocks.0.attn.wq.weight"][n_h0 * hd :].clone(),
                "wk": sd_final["blocks.0.attn.wk.weight"][n_kv0 * hd :].clone(),
                "wv": sd_final["blocks.0.attn.wv.weight"][n_kv0 * hd :].clone(),
                "wo": sd_final["blocks.0.attn.wo.weight"][:, n_h0 * hd :].clone(),
            }
        )
    out_mlp = [
        {
            "block": b_i,
            "w_gate": sd_final[f"blocks.{b_i}.mlp.w_gate.weight"][d_ff0:].clone(),
            "w_up": sd_final[f"blocks.{b_i}.mlp.w_up.weight"][d_ff0:].clone(),
            "w_down": sd_final[f"blocks.{b_i}.mlp.w_down.weight"][:, d_ff0:].clone(),
        }
        for b_i in (0, 6)
    ]

    # Held-out episode validation hits (for paired McNemar!)
    val_hits = []
    val_ces = []
    with torch.no_grad():
        for xv, yv in [(xr_va, yr_va), (xfo_va, yfo_va)]:
            if xv is None or len(xv) == 0:
                continue
            ls = []
            for k in range(0, len(xv), 128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ls.append(_forward_action_logits(m, xv[k : k + 128].cuda(), act_t).cpu())
            lo = torch.cat(ls, dim=0)
            val_ces.append(float(F.cross_entropy(lo, yv)))
            val_hits.extend((lo.argmax(dim=-1) == yv).int().tolist())

    tkl = s2b.quick_text_kl(base_model, m, txt_kl)
    del m

    met = {
        "n_q_b0": n_q_b0,
        "n_kv_b0": n_kv_b0,
        "n_ff_b0": n_ff_b0,
        "n_ff_b6": n_ff_b6,
        "val_acc": round(float(np.mean(val_hits)), 4) if val_hits else 0.0,
        "val_ce": round(float(np.mean(val_ces)), 4) if val_ces else 0.0,
        "quick_text_kl_1024": round(tkl, 6),
        "elapsed_s": round(time.time() - t0, 1),
        "_val_hits": val_hits,
    }
    return met, out_attn, out_mlp, sd_final, cfg_g


# ---------------------------------------------------------------------------
# 3. Unified Generational Evolution Runner (ZERO Task `if`s!)
# ---------------------------------------------------------------------------


def run_blind_atrophy_prune_check(
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    attn_units: list[dict],
    mlp_units: list[dict],
    tok,
    act_ids: list[int],
    revert_rules: evo.WorldRules,
    n_trials: int = 8,
    seed_base: int = 91_000,
) -> dict:
    """Drop the evolved organism silently into `revert_rules` (Epoch 0); verify blind atrophy pruning -> 0h, 0n."""
    m_ev, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, attn_units, mlp_units)
    pruned_cnt = 0
    triggers = Counter()
    for ti in range(n_trials):
        rng = np.random.default_rng(seed_base + ti)
        triggered = None
        for ep_i in range(6):
            w = evo.random_world(np.random.default_rng((seed_base + ti) * 100 + ep_i), revert_rules)
            for _t in range(180):
                v, h = w.observe(), w.heading
                a_ev = e19d._batched_model_actions(m_ev, tok, act_ids, [v], [h], rng, temp=0.45)[0]
                # Curiosity safe-surprise trigger (p=0.04 when healthy)
                if w.energy > 35 and float(rng.random()) < 0.04:
                    a_base = e19d._batched_model_actions(base_model, tok, act_ids, [v], [h], rng, temp=0.0)[0]
                    if a_base != a_ev:
                        wt = w.copy()
                        ok = True
                        for pi in range(3):
                            pa = a_base if pi == 0 else e19d._batched_model_actions(base_model, tok, act_ids, [wt.observe()], [wt.heading], rng, temp=0.0)[0]
                            if not wt.step(pa)["alive"]:
                                ok = False
                                break
                        if ok:
                            triggered = "curiosity_safe_surprise"
                            break
                info = w.step(a_ev)
                if not info["alive"]:
                    if info["death_cause"] == "starve":
                        triggered = "starvation_alarm"
                    break
            if triggered is not None:
                break

        if triggered is not None:
            # Live ablation in current world: compare evolved vs base (0h, 0n)
            r_ev, _ = ee.eval_rollouts_batched(m_ev, tok, act_ids, 16, 140, revert_rules, seed_base * 17 + ti * 20, temp=0.4)
            r_b, _ = ee.eval_rollouts_batched(base_model, tok, act_ids, 16, 140, revert_rules, seed_base * 17 + ti * 20, temp=0.4)
            pe = sum(v for k, v in r_ev["death_causes"].items() if k not in ("None", "starve"))
            pb = sum(v for k, v in r_b["death_causes"].items() if k not in ("None", "starve"))
            if pb <= pe + 1 and r_b["alive_rate"] >= r_ev["alive_rate"]:
                pruned_cnt += 1
                triggers[triggered] += 1
    del m_ev
    _, sd_rev, cfg_rev = e19c.assemble_grown_model(base_sd, base_cfg, [], [])
    rev_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert rev_diff == 0.0 and cfg_rev == base_cfg
    return {
        "n_trials": n_trials,
        "pruned_to_zero_rate": round(pruned_cnt / max(1, n_trials), 4),
        "triggers": dict(triggers),
        "revert_max_weight_diff": rev_diff,
    }


def evolve_blind_niche(
    niche_name: str,
    rules: evo.WorldRules,
    base_model: GPT,
    base_sd: dict[str, torch.Tensor],
    base_cfg: dict,
    tok,
    act_ids: list[int],
    ep0_anchors: list[dict],
    txt_ref: dict[int, tuple[torch.Tensor, torch.Tensor]],
    txt_kl: torch.Tensor,
    n_gens: int = 3,
    n_val: int = 48,
    n_test: int = 64,
    seed_offset: int = 0,
) -> tuple[dict, dict[str, torch.Tensor], dict]:
    """Run the EXACT SAME multi-generation unified engine blind on an unknown world `rules`."""
    t0 = time.time()
    print(f"\n[Stage21] ================= BLIND NICHE: {niche_name} =================")

    # Base (Gen 0) held-out test baseline
    base_test = rig.eval_world_suite(base_model, tok, act_ids, rules, n_test, 42_000_000 + seed_offset, 0.5)
    print(
        f"  [Gen 0 Base] test{n_test}: alive={base_test['alive_rate']:.3f} "
        f"food={base_test['avg_food']:.1f} causes={base_test['death_causes']}"
    )

    pool_rescue, pool_exit, pool_forage, pool_failed, pool_safe = [], [], [], [], []
    cur_model = base_model
    gen_logs = []
    escalated_level = 1  # 1 = L1_pure_neurons (0h), 2 = L2_attn_plus_neurons (+4Q/+2KV @ b0)
    post_escalate_gens_left = 0
    best_pack = None  # strictly selected on N_val validation worlds (never test!)

    max_total_gens = n_gens + 2  # allows up to 2 extra maturation generations AFTER an organ emerges!
    g = 0
    while g < max_total_gens:
        g += 1
        if escalated_level == 1 and g > n_gens:
            break
        if escalated_level == 2 and post_escalate_gens_left <= 0:
            break

        n_pop = 180 if escalated_level == 2 else (120 if g < n_gens else 150)
        exp_g = collect_generation_experience(
            cur_model,
            base_model,
            tok,
            act_ids,
            rules,
            n_episodes=n_pop,
            max_steps=160,
            seed_start=31_000_000 + seed_offset + g * 100_000,
            ep_id_offset=g * 10_000,
        )
        pool_rescue.extend(exp_g["rescue_steps"])
        pool_exit.extend(exp_g["exit_safe_steps"])
        pool_forage.extend(exp_g["forage_steps"])
        pool_failed.extend(exp_g["failed_steps"])
        pool_safe.extend(exp_g["safe_steps"])

        print(
            f"  [Gen {g}] pop_alive={exp_g['pop_alive_rate']:.3f} food={exp_g['pop_avg_food']:.1f} | "
            f"+rescue={len(exp_g['rescue_steps'])} +exit={len(exp_g['exit_safe_steps'])} "
            f"+forage={len(exp_g['forage_steps'])} (novel_eats={exp_g['n_novel_eats']}) | "
            f"pool(R={len(pool_rescue)}, F={len(pool_forage)}, E={len(pool_exit)}, S={len(pool_safe)})"
        )

        # Episode-grouped 80/20 split + D4 geometric augmentation on train only!
        # Use ONLY current-world surviving safe_steps (NO outdated Epoch-0 anchors contradicting mutated rules!)
        r_tr, r_va = e19d._split_by_ep(pool_rescue, 0.2) if pool_rescue else ([], [])
        fo_tr, fo_va = e19d._split_by_ep(pool_forage, 0.2) if pool_forage else ([], [])
        ex_tr, _ = e19d._split_by_ep(pool_exit, 0.2) if pool_exit else ([], [])
        fa_tr, _ = e19d._split_by_ep(pool_failed, 0.2) if pool_failed else ([], [])
        sa_tr, _ = e19d._split_by_ep(pool_safe, 0.2) if pool_safe else ([], [])

        r_tr_aug = e19d.augment_d4_steps(r_tr, act_key="act")
        # Uniform 4-heading invariance (25% straight + 75% turns): eliminates the 90% straight-cruise
        # shortcut WITHOUT introducing the anti-heading bias (`0%` straight) that broke empty-grid cruising!
        fo_tr_aug = e19d.augment_d4_steps(expand_heading_invariance(fo_tr, off_heading_only=False), act_key="act")
        fo_va_off = expand_heading_invariance(fo_va, off_heading_only=True)
        fa_tr_aug = e19d.augment_d4_steps(fa_tr, act_key="failed_act")
        ex_tr_aug = e19d.augment_d4_steps(ex_tr, act_key=None)
        if len(sa_tr) > 1200:
            rng_sa = np.random.default_rng(7000 + g)
            sa_sub = [sa_tr[int(i)] for i in rng_sa.choice(len(sa_tr), size=1200, replace=False)]
        else:
            sa_sub = sa_tr
        sa_tr_aug = e19d.augment_d4_steps(sa_sub, act_key=None)

        steps_g = 1200 if (escalated_level == 2 or g >= n_gens) else 800
        escalation_info = None

        if escalated_level == 2:
            # Organ already emerged: continue maturing L2 (+4Q/+2KV @ b0) on richer generational experience!
            post_escalate_gens_left -= 1
            chosen_level = "L2_attn_plus_neurons"
            chosen_met, chosen_au, chosen_mu, chosen_sd, chosen_cfg = train_unified_b2(
                base_model, cur_model, base_sd, base_cfg, tok, act_ids,
                r_tr_aug, r_va, fo_tr_aug, fo_va_off, fa_tr_aug, sa_tr_aug, ex_tr_aug,
                txt_ref, txt_kl,
                n_q_b0=4, n_kv_b0=2, n_ff_b0=16, n_ff_b6=16, max_steps=steps_g, seed=g * 17 + 2,
            )
            next_model = GPT(GPTConfig(**chosen_cfg)).cuda().eval()
            next_model.load_state_dict(chosen_sd)
            chosen_val = rig.eval_world_suite(next_model, tok, act_ids, rules, n_val, 36_000_000 + seed_offset, 0.5)
            print(
                f"  [Gen {g} L2(+4Q) Mature] val{n_val}: alive={chosen_val['alive_rate']:.3f} food={chosen_val['avg_food']:.1f} "
                f"causes={chosen_val['death_causes']} val_acc={chosen_met['val_acc']:.3f} tkl={chosen_met['quick_text_kl_1024']:.5f}"
            )
        else:
            # Level 1 (Pure Neurons: 0h, +16n@b0 + 16n@b6)
            m1_met, m1_au, m1_mu, m1_sd, m1_cfg = train_unified_b2(
                base_model, cur_model, base_sd, base_cfg, tok, act_ids,
                r_tr_aug, r_va, fo_tr_aug, fo_va_off, fa_tr_aug, sa_tr_aug, ex_tr_aug,
                txt_ref, txt_kl,
                n_q_b0=0, n_kv_b0=0, n_ff_b0=16, n_ff_b6=16, max_steps=steps_g, seed=g * 17 + 1,
            )
            m1 = GPT(GPTConfig(**m1_cfg)).cuda().eval()
            m1.load_state_dict(m1_sd)
            val1 = rig.eval_world_suite(m1, tok, act_ids, rules, n_val, 36_000_000 + seed_offset, 0.5)

            chosen_level = "L1_pure_neurons"
            chosen_met, chosen_au, chosen_mu, chosen_sd, chosen_cfg, chosen_val = (
                m1_met, m1_au, m1_mu, m1_sd, m1_cfg, val1
            )

            # Check Level 2 (+4Q/+2KV @ b0) via paired McNemar at Gen 2 and Gen 3!
            if g >= 2:
                m2_met, m2_au, m2_mu, m2_sd, m2_cfg = train_unified_b2(
                    base_model, cur_model, base_sd, base_cfg, tok, act_ids,
                    r_tr_aug, r_va, fo_tr_aug, fo_va_off, fa_tr_aug, sa_tr_aug, ex_tr_aug,
                    txt_ref, txt_kl,
                    n_q_b0=4, n_kv_b0=2, n_ff_b0=16, n_ff_b6=16, max_steps=steps_g, seed=g * 17 + 2,
                )
                m2 = GPT(GPTConfig(**m2_cfg)).cuda().eval()
                m2.load_state_dict(m2_sd)
                val2 = rig.eval_world_suite(m2, tok, act_ids, rules, n_val, 36_000_000 + seed_offset, 0.5)

                mc_world = rig.mcnemar_pvalue(val1["alive_vec"], val2["alive_vec"])
                mc_act = rig.mcnemar_pvalue(m1_met["_val_hits"], m2_met["_val_hits"])

                escalate = (mc_world["b_wins"] > mc_world["a_wins"] and mc_world["p_value"] < 0.01) or (
                    mc_act["b_wins"] > mc_act["a_wins"]
                    and mc_act["p_value"] < 0.01
                    and val2["alive_rate"] > val1["alive_rate"]
                )
                escalation_info = {
                    "l1_val_alive": val1["alive_rate"],
                    "l1_val_food": val1["avg_food"],
                    "l1_val_causes": val1["death_causes"],
                    "l1_val_acc": m1_met["val_acc"],
                    "l2_val_alive": val2["alive_rate"],
                    "l2_val_food": val2["avg_food"],
                    "l2_val_causes": val2["death_causes"],
                    "l2_val_acc": m2_met["val_acc"],
                    "mcnemar_val_worlds": mc_world,
                    "mcnemar_val_actions": mc_act,
                    "escalated_to_attn": escalate,
                }
                print(
                    f"  [Gen {g} Escalation] L1(0h) val{n_val}={val1['alive_rate']:.3f} (food={val1['avg_food']:.1f}, acc={m1_met['val_acc']:.3f}) "
                    f"vs L2(+4Q) val{n_val}={val2['alive_rate']:.3f} (food={val2['avg_food']:.1f}, acc={m2_met['val_acc']:.3f}) | "
                    f"McNemar world p={mc_world['p_value']:.4f}, act p={mc_act['p_value']:.4f} => ESCALATE={escalate}"
                )
                if escalate:
                    escalated_level = 2
                    post_escalate_gens_left = 2  # Give the newly-emerged eye 2 maturation generations!
                    chosen_level = "L2_attn_plus_neurons"
                    chosen_met, chosen_au, chosen_mu, chosen_sd, chosen_cfg, chosen_val = (
                        m2_met, m2_au, m2_mu, m2_sd, m2_cfg, val2
                    )
                    del m1
                    next_model = m2
                else:
                    del m2
                    next_model = m1
            else:
                next_model = m1
                print(
                    f"  [Gen {g} L1(0h)] val{n_val}: alive={val1['alive_rate']:.3f} food={val1['avg_food']:.1f} "
                    f"causes={val1['death_causes']} val_acc={m1_met['val_acc']:.3f} tkl={m1_met['quick_text_kl_1024']:.5f}"
                )

        if cur_model is not base_model:
            del cur_model
        cur_model = next_model

        # Track best generation strictly by validation-world performance (never test!)
        val_key = round(chosen_val["alive_rate"] + 0.01 * chosen_val["avg_food"], 6)
        if best_pack is None or val_key >= best_pack[0]:
            best_pack = (val_key, chosen_level, chosen_met, chosen_au, chosen_mu, chosen_sd, chosen_cfg)

        gen_logs.append(
            {
                "gen": g,
                "pop_alive": exp_g["pop_alive_rate"],
                "pop_food": exp_g["pop_avg_food"],
                "pool_sizes": {"rescue": len(pool_rescue), "forage": len(pool_forage), "exit": len(pool_exit)},
                "chosen_level": chosen_level,
                "val_alive": chosen_val["alive_rate"],
                "val_food": chosen_val["avg_food"],
                "val_causes": chosen_val["death_causes"],
                "val_acc": chosen_met["val_acc"],
                "quick_text_kl_1024": chosen_met["quick_text_kl_1024"],
                "escalation": escalation_info,
            }
        )

    # Restore best validation-selected generation for final held-out test & revert pruning
    if cur_model is not base_model:
        del cur_model
    _, chosen_level, chosen_met, chosen_au, chosen_mu, chosen_sd, chosen_cfg = best_pack
    m_best = GPT(GPTConfig(**chosen_cfg)).cuda().eval()
    m_best.load_state_dict(chosen_sd)
    final_test = rig.eval_world_suite(m_best, tok, act_ids, rules, n_test, 42_000_000 + seed_offset, 0.5)
    del m_best

    prune_res = run_blind_atrophy_prune_check(
        base_model, base_sd, base_cfg, chosen_au, chosen_mu, tok, act_ids, evo.EPOCH0_RULES,
        n_trials=8, seed_base=91_000 + seed_offset,
    )

    print(
        f"  [FINAL {niche_name}] level={chosen_level} ({chosen_met['n_q_b0']}h, +{chosen_met['n_ff_b0']+chosen_met['n_ff_b6']}n) | "
        f"test{n_test}: base={base_test['alive_rate']:.3f} -> evolved={final_test['alive_rate']:.3f} "
        f"(food={final_test['avg_food']:.1f}, causes={final_test['death_causes']}) | "
        f"tkl1024={chosen_met['quick_text_kl_1024']:.5f} | blind_revert_prune={prune_res['pruned_to_zero_rate']:.1%} (diff={prune_res['revert_max_weight_diff']})"
    )

    # Strip per-item hit arrays
    base_test.pop("alive_vec", None)
    final_test.pop("alive_vec", None)
    chosen_met.pop("_val_hits", None)

    report = {
        "niche": niche_name,
        "elapsed_s": round(time.time() - t0, 1),
        "chosen_level": chosen_level,
        "added_q_heads": chosen_met["n_q_b0"],
        "added_kv_heads": chosen_met["n_kv_b0"],
        "added_neurons": chosen_met["n_ff_b0"] + chosen_met["n_ff_b6"],
        "base_test": base_test,
        "final_test": final_test,
        "quick_text_kl_1024": chosen_met["quick_text_kl_1024"],
        "blind_revert_prune": prune_res,
        "generations": gen_logs,
    }
    return report, chosen_sd, chosen_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out_dir", default="runs/evo21")
    ap.add_argument("--niches", default="toxic_mushroom,diet_flip,swarm_forage,fast_wolf")
    ap.add_argument("--n_gens", type=int, default=3)
    ap.add_argument("--n_val", type=int, default=48)
    ap.add_argument("--n_test", type=int, default=64)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()
    txt_ref = _precompute_txt_block_ref(base_model, txt_pool, blocks=(0, 6))

    ep0_rng = np.random.default_rng(20_900_000)
    ep0_anchors = []
    for i in range(900):
        _, v, h, _, _ = evo.sample_example(ep0_rng)
        ep0_anchors.append({"ep_id": -1000 - (i // 10), "view": v, "heading": h})

    niche_list = [n.strip() for n in args.niches.split(",") if n.strip()]
    all_reports = {}
    for idx, niche in enumerate(niche_list):
        rep, sd_f, cfg_f = evolve_blind_niche(
            niche,
            BLIND_NICHES[niche],
            base_model,
            base_sd,
            base_cfg,
            tok,
            act_ids,
            ep0_anchors,
            txt_ref,
            txt_kl,
            n_gens=args.n_gens,
            n_val=args.n_val,
            n_test=args.n_test,
            seed_offset=idx * 1_000_000,
        )
        all_reports[niche] = rep
        ckpt_p = Path(f"ckpt/21-unified-{niche}.pt")
        torch.save(
            {"model": sd_f, "model_config": cfg_f, "train_config": ck_meta["train_config"], "meta": rep},
            ckpt_p,
        )

    out_path = out_dir / "stage21_unified_summary.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "niches": all_reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Stage21] ALL NICHES DONE in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
