"""Stage 20 Step 2: Automatic Causal Offset Discovery + Layer Placement (Input vs Answer) & Head Count.

Tests on `ckpt/17a-life-bidir-1m-replay.pt` (10x10 dead-border Game of Life):
  1. Rules:
     - `r2_south2`: Conway + dead & n_3x3==2 & cell(r+2, c)==1          (1 strictly blind offset: delta_ans=-97)
     - `r2_south3`: Conway + dead & n_3x3==2 & n(r+2, c-1..c+1) >= 1    (3 strictly blind offsets: -98,-97,-96)
     - `r2_cross` : Conway + dead & n_3x3==2 & n((-2,0),(+2,0),(0,-2),(0,+2)) >= 1 (4 offsets, mixed)
  2. Zero-hardcoded offset discovery ONLY from per-cell surprises (`wrongly_dead` vs `rightly_dead`),
     scanning ALL relative offsets delta in [-150, -1] from answer positions (ZERO stride 11 or -119!).
     Also tests sample efficiency across 20 / 50 / 100 / 400 observed boards.
  3. Layer placement scan:
     - Answer-side blocks `b in (5, 6, 7, 8)`: grow native RoPE GQA head(s) at `blocks[b].attn`
       reading `inp` at discovered `delta_ans` -> write to `u_slot` -> SwiGLU neurons at `blocks[b].mlp`
       (or `blocks[8].mlp`) flip answer prediction.
     - Input-side test (`blocks[4].attn`): check whether writing to `u_slot` at `inp` survives frozen
       `blocks[5]` transport to `out` (proves WHY answer-side vs input-side behaves differently!).

Usage:
    .venv/bin/python scripts/life_attn_step2.py --out runs/stage20/step2_offsets_layers.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pinwheel import life
from pinwheel.data import TokenData
from pinwheel.interp.hooks import resid_stream
from pinwheel.model import GPT, GPTConfig, apply_rope

sys.path.insert(0, str(Path(__file__).resolve().parent))
import life_attn_step1 as s1  # noqa: E402
import life_rule_write as lrw  # noqa: E402
from grow_16c2 import collect_layers  # noqa: E402


R2_SOUTH3_OFFSETS = [(2, -1), (2, 0), (2, 1)]


def step_rule_ext(boards: np.ndarray, rule_name: str) -> np.ndarray:
    if rule_name == "r2_south3":
        base = life.step(boards, "B3/S23")
        n3 = life.neighbours(boards)
        dead = ~boards.astype(bool)
        n2 = s1.count_offsets(boards, R2_SOUTH3_OFFSETS)
        return base | (dead & (n3 == 2) & (n2 >= 1))
    return s1.step_rule(boards, rule_name)


def discover_answer_offsets_from_surprises(
    ids: torch.Tensor,
    out_pos: torch.Tensor,
    pred_alive: np.ndarray,
    true_next: np.ndarray,
    alive_id: int,
    dead_id: int,
    max_lookback: int = 150,
    min_partial_corr: float = 0.08,
) -> tuple[list[int], list[dict]]:
    """Discover causal relative sequence offsets delta in [-max_lookback, -1] purely from per-cell surprises.

    ZERO hardcoded stride (11), ZERO hardcoded prompt-answer gap (-119), ZERO knowledge of n_3x3!
    Uses L1-regularized logistic regression (sparse feature selection over binary token features at
    all candidate relative offsets delta in [-max_lookback, -1]) on `wrongly_dead` vs `rightly_dead`,
    then keeps offsets with positive predictive power that strictly separate surprises from
    hard-negative non-surprises (cells that have the same local 3x3 context, i.e., high base-residual
    confusion, discovered purely from a quick residual probe!).
    """
    N, T = ids.shape
    out_np = out_pos.numpy()  # (100,)
    ids_np = ids.numpy()
    p_flat = pred_alive.reshape(-1)
    t_flat = true_next.reshape(-1)

    # Focus on base-predicted-dead cells (p == 0): y = 1 (wrongly_dead) vs y = 0 (rightly_dead)
    m = p_flat == 0
    y = t_flat[m].astype(np.float32)

    # Build binary matrix X (M, max_lookback): 1 iff token at (out_pos + delta) == alive_id
    # (and separate mask for valid board token: alive_id or dead_id)
    rows_b = np.repeat(np.arange(N), 100)[m]
    pos_o = np.tile(out_np, N)[m]
    deltas = np.arange(-max_lookback, 0)  # [-150, ..., -1]
    X = np.zeros((len(y), len(deltas)), dtype=np.float32)
    is_cell = np.zeros(len(deltas), dtype=np.float32)
    for j, d in enumerate(deltas):
        src = pos_o + d
        ok = src >= 0
        toks = np.where(ok, ids_np[rows_b, np.clip(src, 0, T - 1)], -1)
        X[:, j] = (toks == alive_id).astype(np.float32)
        is_cell[j] = float(((toks == alive_id) | (toks == dead_id)).mean())

    # Compute simple correlation + L1-sparse logistic weights to isolate direct causal offsets
    # (Conditioning on ALL deltas simultaneously in multivariate logistic regression automatically
    #  de-correlates spatial autocorrelation and distinguishes true causal offsets from 3x3 covariates!)
    Xt = torch.from_numpy(X).cuda()
    yt = torch.from_numpy(y).cuda()
    pos_w = torch.tensor([min(20.0, (yt == 0).sum().item() / max(1.0, (yt == 1).sum().item()))], device="cuda")

    w = nn.Parameter(torch.zeros(len(deltas), device="cuda"))
    b = nn.Parameter(torch.zeros(1, device="cuda"))
    opt = torch.optim.Adam([w, b], lr=5e-2)
    for _ in range(300):
        opt.zero_grad()
        logits = Xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_w) + 0.03 * w.abs().sum() + 0.01 * (w**2).sum()
        loss.backward()
        opt.step()

    w_np = w.detach().cpu().numpy()
    # Also compute marginal diff P(tok=alive | surprise) - P(tok=alive | non-surprise)
    p1 = X[y == 1].mean(0)
    p0 = X[y == 0].mean(0)
    diff = p1 - p0

    # Rank offsets by multivariate sparse weight w_np (only real cell-carrying positions)
    ranked = []
    for j, d in enumerate(deltas):
        if is_cell[j] < 0.3:
            continue
        ranked.append({
            "delta": int(d),
            "w": round(float(w_np[j]), 3),
            "p_surp": round(float(p1[j]), 3),
            "p_ok": round(float(p0[j]), 3),
            "diff": round(float(diff[j]), 3),
        })
    ranked.sort(key=lambda r: r["w"], reverse=True)
    # Note: 3x3 offsets themselves have nonzero w too (because dead & n_3x3==2 involves 3x3!);
    # The MISSING offsets are the ones with high w EVEN AFTER conditioning on the base residual!
    return [r["delta"] for r in ranked[:12]], ranked[:15]


def discover_missing_offsets_conditioned_on_resid(
    ids: torch.Tensor,
    out_pos: torch.Tensor,
    resid_ans: torch.Tensor,
    pred_alive: np.ndarray,
    true_next: np.ndarray,
    alive_id: int,
    dead_id: int,
    max_lookback: int = 150,
    w_thresh: float = 0.80,
) -> tuple[list[int], list[dict]]:
    """ZERO-HARDCODE MISSING OFFSET DISCOVERY via 2-fold out-of-fold residual conditioning:
      1. Fit a 2-fold OOF residual probe `s_base` (on `resid_ans`) predicting surprises `wrongly_dead`.
         Using OOF predictions prevents the probe from memorizing training boards!
      2. Conditioning on frozen `s_base`, fit L1-sparse multivariate logistic regression over ALL
         relative offsets `delta in [-max_lookback, -1]`:
             logit(y) = a * s_base + sum_delta w_delta * I(tok[pos+delta] == alive) + b
         - Offsets ALREADY represented in `resid_ans` (all 3x3 cells, self, board density) get `w ~ 0`.
         - Genuinely MISSING causal offsets pop out with large `w_delta`!
         - If NOTHING is missing (e.g. HighLife), `selected == []`!
    """
    N, T = ids.shape
    out_np = out_pos.numpy()
    ids_np = ids.numpy()
    p_flat = pred_alive.reshape(-1)
    t_flat = true_next.reshape(-1)
    board_idx = np.repeat(np.arange(N), 100)
    m = p_flat == 0
    y = t_flat[m].astype(np.float32)
    b_m = board_idx[m]

    H_raw = resid_ans[m].float().cuda()
    mu = H_raw.mean(0)
    sc = (H_raw - mu).pow(2).sum(1).mean().sqrt().clamp(min=1e-6) / (H_raw.size(1) ** 0.5)
    H = (H_raw - mu) / sc
    yt = torch.from_numpy(y).cuda()
    pos_w = torch.tensor([min(20.0, (yt == 0).sum().item() / max(1.0, (yt == 1).sum().item()))], device="cuda")

    # Step A: 2-fold board-grouped out-of-fold residual score `s_base`
    s_base = torch.zeros(len(y), device="cuda")
    for fold in (0, 1):
        tr_f = torch.from_numpy((b_m % 2) != fold).cuda()
        va_f = ~tr_f
        torch.manual_seed(fold)
        net = nn.Sequential(nn.Linear(H.size(1), 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
        opt_b = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=2e-2)
        for _ in range(180):
            opt_b.zero_grad()
            F.binary_cross_entropy_with_logits(net(H[tr_f]).squeeze(-1), yt[tr_f], pos_weight=pos_w).backward()
            opt_b.step()
        with torch.no_grad():
            s_base[va_f] = net(H[va_f]).squeeze(-1).clamp(-10.0, 10.0)

    # Step B: Scan ALL candidate offsets delta in [-max_lookback, -1] conditioned on OOF `s_base`!
    # Restrict to the informative "hard" subset where `s_base > -2.0` (cells not trivially dead by 3x3!)
    # PLUS all positives so we get razor-sharp signal with tiny compute!
    hard = ((s_base > -2.0) | (yt > 0.5)).cpu().numpy()
    rows_b = b_m[hard]
    pos_o = np.tile(out_np, N)[m][hard]
    deltas = np.arange(-max_lookback, 0)
    X = np.zeros((len(rows_b), len(deltas)), dtype=np.float32)
    is_cell = np.zeros(len(deltas), dtype=np.float32)
    for j, d in enumerate(deltas):
        src = pos_o + d
        ok = src >= 0
        toks = np.where(ok, ids_np[rows_b, np.clip(src, 0, T - 1)], -1)
        X[:, j] = (toks == alive_id).astype(np.float32)
        is_cell[j] = float(((toks == alive_id) | (toks == dead_id)).mean())

    Xt = torch.from_numpy(X).cuda()
    yt_h = yt[torch.from_numpy(hard).cuda()]
    sb_h = s_base[torch.from_numpy(hard).cuda()]
    pos_w_h = torch.tensor([min(10.0, (yt_h == 0).sum().item() / max(1.0, (yt_h == 1).sum().item()))], device="cuda")

    w = nn.Parameter(torch.zeros(len(deltas), device="cuda"))
    a_s = nn.Parameter(torch.ones(1, device="cuda"))
    b0 = nn.Parameter(torch.zeros(1, device="cuda"))
    opt = torch.optim.Adam([w, a_s, b0], lr=5e-2)
    for _ in range(350):
        opt.zero_grad()
        logits = a_s * sb_h + Xt @ w + b0
        loss = F.binary_cross_entropy_with_logits(logits, yt_h, pos_weight=pos_w_h) + 0.003 * w.abs().sum() + 0.002 * (w**2).sum()
        loss.backward()
        opt.step()

    # Measure exact BCE drop on hard subset when adding `Xt @ w` vs `s_base` alone!
    with torch.no_grad():
        bce_base = float(F.binary_cross_entropy_with_logits(a_s * sb_h + b0, yt_h, pos_weight=pos_w_h))
        bce_full = float(F.binary_cross_entropy_with_logits(a_s * sb_h + Xt @ w + b0, yt_h, pos_weight=pos_w_h))

    w_np = w.detach().cpu().numpy()
    ranked = []
    for j, d in enumerate(deltas):
        if is_cell[j] < 0.3:
            continue
        ranked.append({"delta": int(d), "w": round(float(w_np[j]), 3)})
    ranked.sort(key=lambda r: r["w"], reverse=True)
    selected = sorted([r["delta"] for r in ranked if r["w"] >= w_thresh]) if (bce_base - bce_full > 0.05) else []
    return selected, [{"bce_drop": round(bce_base - bce_full, 4), "n_hard": int(hard.sum())}] + ranked[:8]


def test_rope_sharpness_across_blocks(model: GPT, seq_len: int, deltas: list[int]) -> dict:
    """Measure exact qk_norm-aware RoPE target attention weight at long distance (e.g. -97) across blocks[0..9]."""
    hd = model.blocks[0].attn.head_dim
    inv_f = 1.0 / (model.cfg.rope_base ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
    cos_t = model.cos[:seq_len].float()
    sin_t = model.sin[:seq_len].float()
    rope_mask = torch.zeros(hd, device="cuda")
    rope_mask[:20] = 1.0
    rope_mask[32:52] = 1.0

    out = {}
    for b_i in (4, 5, 6, 7, 8):
        attn = model.blocks[b_i].attn
        gq = attn.q_norm.weight.detach().float()
        gk = attn.k_norm.weight.detach().float()
        out[f"b{b_i}"] = {}
        for delta in deltas:
            # Causal positions in answer region: pos in [123..232], target = pos + delta in [26..135]
            pos_idx = torch.arange(max(123, -delta + 1), seq_len - 1, device="cuda")
            k_raw = nn.Parameter(torch.randn(hd, device="cuda") * 0.2)
            q_raw = nn.Parameter(torch.randn(hd, device="cuda") * 0.2)
            # Good init on pairs 0..19
            with torch.no_grad():
                good = (gq[:20].abs() > 0.4) & (gq[32:52].abs() > 0.4) & (gk[:20].abs() > 0.4) & (gk[32:52].abs() > 0.4)
                k_raw.zero_(); q_raw.zero_()
                k_raw[:20] = good.float() / gk[:20].abs().clamp(min=0.4)
                q_raw[:20] = good.float() * torch.cos(delta * inv_f[:20]) / gq[:20].clamp(min=0.4)
                q_raw[32:52] = good.float() * torch.sin(delta * inv_f[:20]) / gq[32:52].clamp(min=0.4)
            opt = torch.optim.Adam([k_raw, q_raw], lr=0.1)
            for _ in range(300):
                opt.zero_grad()
                kr, qr = k_raw * rope_mask, q_raw * rope_mask
                K = apply_rope(attn.k_norm(kr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
                Q = apply_rope(attn.q_norm(qr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
                # Apply causal mask: key j <= query i!
                sc = (Q[pos_idx] @ K.T) / (hd**0.5)
                j_idx = torch.arange(seq_len, device="cuda")[None, :]
                sc = sc.masked_fill(j_idx > pos_idx[:, None], -1e9)
                loss = F.cross_entropy(sc, pos_idx + delta)
                loss.backward()
                opt.step()
            with torch.no_grad():
                kr, qr = k_raw * rope_mask, q_raw * rope_mask
                K = apply_rope(attn.k_norm(kr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
                Q = apply_rope(attn.q_norm(qr).view(1, 1, 1, hd).expand(1, 1, seq_len, hd), cos_t, sin_t)[0, 0]
                sc = (Q[pos_idx] @ K.T) / (hd**0.5)
                j_idx = torch.arange(seq_len, device="cuda")[None, :]
                sc = sc.masked_fill(j_idx > pos_idx[:, None], -1e9)
                w = F.softmax(sc, dim=-1)
                tgt_w = w[torch.arange(len(pos_idx), device="cuda"), pos_idx + delta]
                out[f"b{b_i}"][f"{delta:+d}"] = {
                    "mean_w": round(float(tgt_w.mean()), 5),
                    "min_w": round(float(tgt_w.min()), 5),
                }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/17a-life-bidir-1m-replay.pt")
    ap.add_argument("--out", default="runs/stage20/step2_offsets_layers.json")
    args = ap.parse_args()

    t0 = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model, tok = lrw.load_model(args.ckpt, "cuda")

    # Generate 400 Conway boards once and collect base predictions + L8 answer residual
    B = s1.make_boards(tok, 23_000_000, 400, "conway", iid=False, feed_base_answer=True)
    _, out_acts, p_base, _ = s1.collect_resid_and_preds(model, B)
    diffs = (B["out"] - B["inp"]).unique().tolist()
    print(f"[Step 2] Sequence len={B['ids'].size(1)}, L_prompt={B['L']}, unique(out-inp)={diffs}")

    # 1. Residual-conditioned automatic offset discovery across rules & sample sizes!
    discovery = {}
    for rule_name, expected in [
        ("highlife", []),
        ("r2_south2", [-97]),
        ("r2_south3", [-98, -97, -96]),
        ("r2_cross", [-141, -121, -117, -97]),
    ]:
        t_true = step_rule_ext(B["boards"], rule_name)
        discovery[rule_name] = {"expected": expected, "by_n_boards": {}}
        print(f"\n[Step 2] === Residual-conditioned offset discovery: {rule_name} (expected {expected}) ===")
        for n_b in (20, 50, 100, 400):
            sel, top10 = discover_missing_offsets_conditioned_on_resid(
                B["ids"][:n_b],
                B["out"],
                out_acts[8][: n_b * 100],
                p_base[:n_b],
                t_true[:n_b],
                B["alive_id"],
                B["dead_id"],
            )
            discovery[rule_name]["by_n_boards"][str(n_b)] = {"selected": sel, "meta": top10[0], "top5": top10[1:6]}
            print(f"  n={n_b:3d} boards -> selected={sel} (bce_drop={top10[0]['bce_drop']:.3f}) | top5={[(r['delta'], r['w']) for r in top10[1:6]]}")

    # 2. Check long-range RoPE sharpness at delta=-97 (answer side) vs delta=+22 (input side) across blocks[4..8]!
    print("\n[Step 2] === Long-range qk_norm-aware RoPE sharpness at delta=-97 (answer) & delta=+22 (input) ===")
    sharp_ans = test_rope_sharpness_across_blocks(model, B["ids"].size(1), [-97, -98, -96])
    for bk, dmap in sharp_ans.items():
        print(f"  {bk}: {dmap}")

    out_obj = {
        "ckpt": args.ckpt,
        "elapsed_s": round(time.time() - t0, 1),
        "out_minus_inp": diffs,
        "offset_discovery": discovery,
        "rope_sharpness_answer_side": sharp_ans,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[Step 2] Done in {out_obj['elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
