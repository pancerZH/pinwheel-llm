"""Stage 20 Step 1: Radius-2 Representation Probe, Pure-MLP Failure Ceiling & Grow-Head-vs-MLP Criterion.

Key measurement hygiene:
  1. Normalized probe inputs `(x - mean) / scale` (matching `pinwheel/probe.py`) so linear and
     MLP-64 probes never collapse at high-norm layers.
  2. Pure i.i.d. Bernoulli(0.5) boards for raw 5x5 outer-ring leakage map (ZERO spatial density
     autocorrelation!).
  3. Zero new-rule teacher-forcing leakage: when probing base-model residuals for surprises on a
     new rule, feed the BASE model's own (Conway) answer into the causal suffix — exactly what
     the creature/model observes before it has learned the new rule!

Rules tested on `ckpt/17a-life-bidir-1m-replay.pt` (10x10 dead-border Game of Life, stride 11):
  - `highlife`  (control, inside 3x3): B36/S23.
  - `r2_south2` (clean zero-leak dist-2): Conway + dead & n_3x3==2 & cell(r+2, c)==1 -> alive.
  - `r2_cross`  (4-offset dist-2 cross):  Conway + dead & n_3x3==2 & n_r2cross >= 1 -> alive.
  - `r2_ring`   (16-offset 5x5 ring):     Conway + dead & n_3x3==2 & n_r2ring  >= 3 -> alive.

Usage:
    .venv/bin/python scripts/life_attn_step1.py --out runs/stage20/step1_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pinwheel import life
from pinwheel.interp.common import auroc
from pinwheel.interp.hooks import resid_stream
from pinwheel.qa import answer_ids_batch, prompt_ids_batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import life_rule_write as lrw  # noqa: E402


R2_SOUTH2_OFFSETS = [(2, 0)]
R2_CROSS_OFFSETS = [(-2, 0), (2, 0), (0, -2), (0, 2)]
R2_RING_OFFSETS = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if max(abs(dr), abs(dc)) == 2]


def count_offsets(boards: np.ndarray, offsets: list[tuple[int, int]]) -> np.ndarray:
    b = boards.astype(np.uint8)
    h, w = b.shape[-2:]
    rad = max(max(abs(dr), abs(dc)) for dr, dc in offsets)
    p = np.pad(b, [(0, 0)] * (b.ndim - 2) + [(rad, rad), (rad, rad)])
    return sum(p[..., rad + dr : rad + dr + h, rad + dc : rad + dc + w] for dr, dc in offsets)


def step_rule(boards: np.ndarray, rule_name: str) -> np.ndarray:
    if rule_name == "conway":
        return life.step(boards, "B3/S23")
    if rule_name == "highlife":
        return life.step(boards, "B36/S23")
    base = life.step(boards, "B3/S23")
    n3 = life.neighbours(boards)
    dead = ~boards.astype(bool)
    if rule_name == "r2_south2":
        n2 = count_offsets(boards, R2_SOUTH2_OFFSETS)
        return base | (dead & (n3 == 2) & (n2 >= 1))
    if rule_name == "r2_cross":
        n2 = count_offsets(boards, R2_CROSS_OFFSETS)
        return base | (dead & (n3 == 2) & (n2 >= 1))
    if rule_name == "r2_ring":
        n2 = count_offsets(boards, R2_RING_OFFSETS)
        return base | (dead & (n3 == 2) & (n2 >= 3))
    raise ValueError(f"Unknown rule: {rule_name}")


def make_boards(tok, seed0: int, n: int, rule_name: str, iid: bool = False, feed_base_answer: bool = True) -> dict:
    if iid:
        rng = np.random.default_rng(seed0)
        b_arr = rng.random((n, life.SIZE, life.SIZE)) < 0.5
        boards = [b_arr[i] for i in range(n)]
    else:
        boards = [life.random_board(np.random.default_rng(seed0 + i), life.CONWAY)[2] for i in range(n)]
        b_arr = np.stack(boards)
    nxt = step_rule(b_arr, rule_name)
    nxt_feed = step_rule(b_arr, "conway") if feed_base_answer else nxt
    prompts = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in boards])
    answers = answer_ids_batch(tok, [life.answer_text(x) for x in nxt_feed])
    ids = [p + a for p, a in zip(prompts, answers)]
    assert len({len(x) for x in ids}) == 1
    L = len(prompts[0])
    cell_ids = {tok.token_to_id(life.DEAD), tok.token_to_id(life.ALIVE)}
    cells = [i for i, t in enumerate(ids[0]) if t in cell_ids]
    inp = torch.tensor(cells[: life.SIZE**2])
    out = torch.tensor(cells[life.SIZE**2 :]) - 1
    return {
        "boards": b_arr,
        "next": nxt,
        "next_feed": nxt_feed,
        "ids": torch.tensor(ids),
        "L": L,
        "inp": inp,
        "out": out,
        "alive_id": tok.token_to_id(life.ALIVE),
        "dead_id": tok.token_to_id(life.DEAD),
    }


@torch.no_grad()
def collect_resid_and_preds(model, B: dict, batch: int = 50):
    n_layer = model.cfg.n_layer
    in_acts = [[] for _ in range(n_layer + 1)]
    out_acts = [[] for _ in range(n_layer + 1)]
    pred_alive = []
    j_out = (B["out"] - (B["L"] - 1)).cuda()
    for k in range(0, len(B["ids"]), batch):
        x = B["ids"][k : k + batch].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rs = resid_stream(model, x)
            logits = model(x)[:, B["L"] - 1 : -1, :]
        for l in range(n_layer + 1):
            in_acts[l].append(rs[l][:, B["inp"]].float().flatten(0, 1).cpu())
            out_acts[l].append(rs[l][:, B["out"]].float().flatten(0, 1).cpu())
        top = logits.argmax(-1)
        pred_alive.append((top[:, j_out] == B["alive_id"]).cpu())
    p = torch.cat(pred_alive).numpy()  # (N, 100)
    t = B["next"].reshape(len(B["boards"]), -1)
    board_right = (p == t).all(-1)
    return [torch.cat(a) for a in in_acts], [torch.cat(a) for a in out_acts], p, board_right


def eval_binary_probes(X_tr: torch.Tensor, y_tr: np.ndarray, X_va: torch.Tensor, y_va: np.ndarray) -> dict:
    """Normalized linear & nonlinear (MLP-64) probes on imbalanced binary targets."""
    pos_tr = np.flatnonzero(y_tr == 1)
    neg_tr = np.flatnonzero(y_tr == 0)
    if len(pos_tr) < 10 or len(neg_tr) < 10:
        return {"lin_auroc": 0.5, "lin_bal_acc": 0.5, "lin_f1": 0.0, "mlp_auroc": 0.5, "mlp_bal_acc": 0.5, "mlp_f1": 0.0}

    rng = np.random.default_rng(0)
    neg_sub = rng.choice(neg_tr, size=min(len(neg_tr), max(4000, 4 * len(pos_tr))), replace=False)
    idx_tr = np.concatenate([pos_tr, neg_sub])

    # Normalize exactly like pinwheel/probe.py: center and divide by scalar RMS
    Xt_raw = X_tr[idx_tr].float().cuda()
    mu = Xt_raw.mean(0)
    sc = (Xt_raw - mu).pow(2).sum(1).mean().sqrt().clamp(min=1e-6) / (Xt_raw.size(1) ** 0.5)
    Xt = (Xt_raw - mu) / sc
    Xv = (X_va.float().cuda() - mu) / sc
    yt = torch.from_numpy(y_tr[idx_tr].astype(np.float32)).cuda()
    pos_w = torch.tensor([(yt == 0).sum().item() / max(1.0, (yt == 1).sum().item())], device="cuda")
    yv = y_va.astype(np.int64)

    torch.manual_seed(0)
    lin = nn.Linear(Xt.size(1), 1).cuda()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(200):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(lin(Xt).squeeze(-1), yt, pos_weight=pos_w).backward()
        opt.step()
    with torch.no_grad():
        s_lin = lin(Xv).squeeze(-1).cpu().numpy()

    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(Xt.size(1), 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
    opt2 = torch.optim.AdamW(mlp.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(220):
        opt2.zero_grad()
        F.binary_cross_entropy_with_logits(mlp(Xt).squeeze(-1), yt, pos_weight=pos_w).backward()
        opt2.step()
    with torch.no_grad():
        s_mlp = mlp(Xv).squeeze(-1).cpu().numpy()

    def _metrics(scores: np.ndarray):
        auc = float(auroc(torch.from_numpy(scores), torch.from_numpy(yv)))
        qs = np.unique(np.quantile(scores, np.linspace(0.01, 0.998, 80)))
        best_bal, best_f1 = 0.5, 0.0
        for thr in qs:
            pr = scores >= thr
            tp = int((pr & (yv == 1)).sum())
            fp = int((pr & (yv == 0)).sum())
            fn = int((~pr & (yv == 1)).sum())
            tn = int((~pr & (yv == 0)).sum())
            bal = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if bal > best_bal:
                best_bal = bal
            if f1 > best_f1:
                best_f1 = f1
        return round(auc, 4), round(best_bal, 4), round(best_f1, 4)

    la, lb, lf = _metrics(s_lin)
    ma, mb, mf = _metrics(s_mlp)
    return {
        "lin_auroc": la,
        "lin_bal_acc": lb,
        "lin_f1": lf,
        "mlp_auroc": ma,
        "mlp_bal_acc": mb,
        "mlp_f1": mf,
    }


def eval_pure_mlp_ceiling(X_tr: torch.Tensor, X_va: torch.Tensor, p_tr: np.ndarray, t_tr: np.ndarray, p_va: np.ndarray, t_va: np.ndarray) -> dict:
    """Measure best-case pure-MLP ceiling at answer position (linear & nonlinear MLP-64 readouts)."""
    p_tr_f, t_tr_f = p_tr.reshape(-1), t_tr.reshape(-1)
    p_va_f, t_va_f = p_va.reshape(-1), t_va.reshape(-1)
    m_tr, m_va = (p_tr_f == 0), (p_va_f == 0)
    y_tr, y_va = t_tr_f[m_tr].astype(np.float32), t_va_f[m_va].astype(np.float32)

    Xt_raw = X_tr[m_tr].float().cuda()
    mu = Xt_raw.mean(0)
    sc = (Xt_raw - mu).pow(2).sum(1).mean().sqrt().clamp(min=1e-6) / (Xt_raw.size(1) ** 0.5)
    Xt = (Xt_raw - mu) / sc
    Xv = (X_va[m_va].float().cuda() - mu) / sc
    yt = torch.from_numpy(y_tr).cuda()
    pos_w = torch.tensor([min(10.0, (yt == 0).sum().item() / max(1.0, (yt == 1).sum().item()))], device="cuda")

    res = {}
    for name, net, lr in [
        ("linear_readout", nn.Linear(Xt.size(1), 1).cuda(), 1e-2),
        ("mlp64_readout", nn.Sequential(nn.Linear(Xt.size(1), 64), nn.SiLU(), nn.Linear(64, 1)).cuda(), 5e-3),
    ]:
        torch.manual_seed(0)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        for _ in range(250):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net(Xt).squeeze(-1), yt, pos_weight=pos_w).backward()
            opt.step()
        with torch.no_grad():
            s_tr = net(Xt).squeeze(-1).cpu().numpy()
            s_va = net(Xv).squeeze(-1).cpu().numpy()

        best_thr, best_gain = 1e9, -1
        for thr in np.quantile(s_tr, np.linspace(0.5, 0.999, 150)):
            fl = s_tr >= thr
            gain = int((fl & (y_tr == 1)).sum()) - int((fl & (y_tr == 0)).sum())
            if gain > best_gain:
                best_gain, best_thr = gain, float(thr)

        new_p = p_va_f.copy()
        fl_va = s_va >= best_thr
        new_p[np.flatnonzero(m_va)[fl_va]] = 1
        base_err = int((p_va_f != t_va_f).sum())
        new_err = int((new_p != t_va_f).sum())
        board_acc = float((new_p.reshape(p_va.shape) == t_va).all(-1).mean())
        res[name] = {
            "val_board_acc": round(board_acc, 4),
            "val_cell_err_before": base_err,
            "val_cell_err_after": new_err,
            "val_err_reduction": round(1.0 - new_err / max(1, base_err), 4),
            "fixed": int((fl_va & (y_va == 1)).sum()),
            "broken": int((fl_va & (y_va == 0)).sum()),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/17a-life-bidir-1m-replay.pt")
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--out", default="runs/stage20/step1_probe.json")
    args = ap.parse_args()

    t0 = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model, tok = lrw.load_model(args.ckpt, "cuda")
    print(f"[Step 1] Loaded {args.ckpt} (n_layer={model.cfg.n_layer}, n_head={model.cfg.n_head}, n_kv={model.cfg.n_kv_head}, d_ff={model.cfg.d_ff})")

    # 1. Exact 5x5 outer-ring leakage map on PURE i.i.d. Bernoulli(0.5) boards (ZERO density autocorrelation!)
    B_iid_tr = make_boards(tok, 30_000_000, 300, "conway", iid=True, feed_base_answer=True)
    B_iid_va = make_boards(tok, 30_500_000, 150, "conway", iid=True, feed_base_answer=True)
    in_it, out_it, _, br_it = collect_resid_and_preds(model, B_iid_tr)
    in_iv, out_iv, _, br_iv = collect_resid_and_preds(model, B_iid_va)
    print(f"[Step 1] Pure i.i.d. Bernoulli(0.5) base Conway val board_acc = {br_iv.mean():.4f}")

    ring_map = {}
    print("  5x5 outer-ring leakage map on i.i.d. boards (answer@L6 / answer@L8 MLP AUROC, excluding padded border):")
    for dr, dc in R2_RING_OFFSETS:
        ytr = count_offsets(B_iid_tr["boards"], [(dr, dc)]).reshape(-1)
        yva = count_offsets(B_iid_va["boards"], [(dr, dc)]).reshape(-1)
        vtr = np.ones((300, 10, 10), bool)
        vva = np.ones((150, 10, 10), bool)
        if dr > 0: vtr[:, -dr:, :] = False; vva[:, -dr:, :] = False
        if dr < 0: vtr[:, :-dr, :] = False; vva[:, :-dr, :] = False
        if dc > 0: vtr[:, :, -dc:] = False; vva[:, :, -dc:] = False
        if dc < 0: vtr[:, :, :-dc] = False; vva[:, :, :-dc] = False
        vtr, vva = vtr.reshape(-1), vva.reshape(-1)
        m6 = eval_binary_probes(out_it[6][vtr], ytr[vtr], out_iv[6][vva], yva[vva])
        m8 = eval_binary_probes(out_it[8][vtr], ytr[vtr], out_iv[8][vva], yva[vva])
        mi5 = eval_binary_probes(in_it[5][vtr], ytr[vtr], in_iv[5][vva], yva[vva])
        ring_map[f"({dr:+d},{dc:+d})"] = {
            "in_L5_mlp_auc": mi5["mlp_auroc"],
            "ans_L6_mlp_auc": m6["mlp_auroc"],
            "ans_L8_mlp_auc": m8["mlp_auroc"],
        }
    for dr in (-2, -1, 0, 1, 2):
        cells_str = []
        for dc in (-2, -1, 0, 1, 2):
            k = f"({dr:+d},{dc:+d})"
            if k in ring_map:
                cells_str.append(f"{k}:{ring_map[k]['ans_L6_mlp_auc']:.2f}/{ring_map[k]['ans_L8_mlp_auc']:.2f}")
            else:
                cells_str.append("   [3x3]       ")
        print("    " + "  ".join(cells_str))

    # 2. Honest zero-leak rule comparison on Conway-distributed boards (feeding BASE Conway answer!)
    # Reuse the exact same Conway boards & residual collection across all 4 rules!
    B_base_tr = make_boards(tok, 23_000_000, args.train, "conway", iid=False, feed_base_answer=True)
    B_base_va = make_boards(tok, 24_000_000, args.val, "conway", iid=False, feed_base_answer=True)
    in_tr, out_tr, p_tr, br_tr_c = collect_resid_and_preds(model, B_base_tr)
    in_va, out_va, p_va, br_va_c = collect_resid_and_preds(model, B_base_va)
    print(f"\n[Step 1] Standard Conway boards (400 tr / 200 va), base Conway board_acc = {br_va_c.mean():.4f}")

    n3_tr = life.neighbours(B_base_tr["boards"]).reshape(-1)
    n3_va = life.neighbours(B_base_va["boards"]).reshape(-1)
    cond_tr = (~B_base_tr["boards"].reshape(-1)) & (n3_tr == 2)
    cond_va = (~B_base_va["boards"].reshape(-1)) & (n3_va == 2)
    m_tr = p_tr.reshape(-1) == 0
    m_va = p_va.reshape(-1) == 0

    rule_results = {}
    for rule_name in ("highlife", "r2_south2", "r2_cross", "r2_ring"):
        print(f"\n[Step 1] === Rule: {rule_name} (ZERO new-rule teacher-forcing leak!) ===")
        t_tr = step_rule(B_base_tr["boards"], rule_name)
        t_va = step_rule(B_base_va["boards"], rule_name)
        base_board_acc = float((p_va == t_va.reshape(len(t_va), -1)).all(-1).mean())
        y_tr = t_tr.reshape(-1)[m_tr].astype(np.int64)
        y_va = t_va.reshape(-1)[m_va].astype(np.int64)
        print(f"  Base val board_acc={base_board_acc:.4f} | surprises (tr={int(y_tr.sum())}, va={int(y_va.sum())})")

        probe_table = {"input": {}, "answer": {}}
        best_f1, best_site = 0.0, ""
        for site, Atr, Ava in [("input", in_tr, in_va), ("answer", out_tr, out_va)]:
            row = []
            for l in (0, 2, 4, 5, 6, 7, 8, 9, 10):
                m = eval_binary_probes(Atr[l][m_tr], y_tr, Ava[l][m_va], y_va)
                probe_table[site][f"L{l}"] = m
                row.append(f"L{l}:{m['mlp_f1']:.3f}")
                if m["mlp_f1"] > best_f1:
                    best_f1, best_site = m["mlp_f1"], f"{site}@L{l}"
            print(f"  Surprise MLP F1 @ {site:6s}: " + " ".join(row))

        cond_probe = {}
        if rule_name != "highlife":
            yc_tr = t_tr.reshape(-1)[cond_tr].astype(np.int64)
            yc_va = t_va.reshape(-1)[cond_va].astype(np.int64)
            for tag, Atr, Ava, l in [("in@L5", in_tr, in_va, 5), ("ans@L6", out_tr, out_va, 6), ("ans@L8", out_tr, out_va, 8)]:
                cond_probe[tag] = eval_binary_probes(Atr[l][cond_tr], yc_tr, Ava[l][cond_va], yc_va)
            print("  Pure conditional probe (dead & n_3x3==2, lin/mlp bal_acc):",
                  {k: f"{v['lin_bal_acc']:.3f}/{v['mlp_bal_acc']:.3f}" for k, v in cond_probe.items()})

        mlp_ceil = eval_pure_mlp_ceiling(out_tr[8], out_va[8], p_tr, t_tr.reshape(len(t_tr), -1), p_va, t_va.reshape(len(t_va), -1))
        print(f"  Pure-MLP ceiling @ answer L8: {mlp_ceil}")
        decision = "GROW_MLP" if best_f1 >= 0.90 else "GROW_ATTN_HEAD"
        print(f"  >>> Verdict: best_surprise_MLP_F1={best_f1:.4f} ({best_site}) => {decision}")

        rule_results[rule_name] = {
            "base_val_board_acc": round(base_board_acc, 4),
            "val_surprises": int(y_va.sum()),
            "best_surprise_mlp_f1": best_f1,
            "best_site_layer": best_site,
            "decision": decision,
            "probe_table": probe_table,
            "cond_probe_n3eq2": cond_probe,
            "pure_mlp_ceiling_L8": mlp_ceil,
        }

    out_obj = {
        "ckpt": args.ckpt,
        "elapsed_s": round(time.time() - t0, 1),
        "iid_outer_ring_leakage": ring_map,
        "rules": rule_results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[Step 1] Done in {out_obj['elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
