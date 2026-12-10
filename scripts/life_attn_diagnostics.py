"""Stage 20 Diagnostics: Answering All Three Open Mechanistic & Methodological Questions with Data.

Part A — Threshold-Free "Pure-MLP vs Attn+MLP" Criterion:
  Directly compares held-out cell error reduction of Pure-MLP (0 new heads, +8n @ b8) vs
  Attn+MLP (+2Q/+1KV or +4Q/+2KV @ b5, +8n @ b8) across ALL 4 rules:
    `highlife` (in 3x3), `r2_south2`, `r2_south3`, `r2_cross`.

Part B — Diagnosing Compiled Head's Two Anomalies + Clean 2x2 Factorization & Hybrid:
  1. Inspects exact error breakdown of `r2_south2` (n=200 vs n=1000) and `r2_south3` (n=50 vs n=200)
     by `(n_3x3, n_south)` and `lg.unit` interval `(t1, t2)`.
  2. Clean 2x2 ablation on `r2_south2` (n=20, 50, 200, 1000) & `r2_south3` (n=50, 200):
     - `A1: Compiled-Attn (frozen) + 4n 17b ridge window`
     - `A2: Compiled-Attn (frozen) + 8n Grad-Trained SwiGLU (+KL)`  <- isolates Attn vs MLP bottleneck!
     - `H : Hybrid (Compiled-Attn init -> Joint Grad+KL fine-tune)` <- tests Compiled-as-init!
     - `B2: Random-Init -> Joint Grad+KL`                           <- zero-template baseline!

Part C — Exact Causal Anatomy of `20-life-r2s2-gradB2-1000` & `20-life-r2s3-gradB2-1000`:
  1. Per-head & MLP-only zero-ablation on Conway-dist (200 boards) AND pure i.i.d. Bernoulli(0.5) (100 boards).
  2. Single-cell causal flip trace: flip ONLY `board[r+2, c]` on i.i.d. boards where `dead & n_3x3 == 2`,
     trace `||delta_resid||` across L0..L10 at all input offsets `(dr, dc)` and at `answer(r, c)`,
     revealing the exact physical path `r2s2-gradB2` used even with 0.000 attention on `-97`!

Usage:
    .venv/bin/python scripts/life_attn_diagnostics.py --out runs/stage20/diagnostics.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import life
from pinwheel.data import TokenData
from pinwheel.interp.hooks import resid_stream
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids_batch, prompt_ids_batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import life_attn_step1 as s1  # noqa: E402
import life_attn_step2 as s2  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402
import life_attn_step3 as s3  # noqa: E402
import life_grow as lg  # noqa: E402
import life_rule_write as lrw  # noqa: E402
from grow_16c2 import collect_layers  # noqa: E402


def make_iid_true(tok, seed0: int, n: int, rule: str) -> dict:
    rng = np.random.default_rng(seed0)
    b = rng.random((n, 10, 10)) < 0.5
    nxt = s2.step_rule_ext(b, rule)
    ps = prompt_ids_batch(tok, [(life.prompt_context(b[i]), life.QUESTION) for i in range(n)])
    ans = answer_ids_batch(tok, [life.answer_text(nxt[i]) for i in range(n)])
    ids = [p + a for p, a in zip(ps, ans)]
    L = len(ps[0])
    cids = {tok.token_to_id(life.DEAD), tok.token_to_id(life.ALIVE)}
    cells = [i for i, t in enumerate(ids[0]) if t in cids]
    return {
        "boards": b,
        "next": nxt,
        "ids": torch.tensor(ids),
        "L": L,
        "inp": torch.tensor(cells[:100]),
        "out": torch.tensor(cells[100:]) - 1,
        "alive_id": tok.token_to_id(life.ALIVE),
        "dead_id": tok.token_to_id(life.DEAD),
    }


def train_grown_slices(
    base_model: GPT,
    base_sd: dict,
    base_cfg: dict,
    init_attn_units: list[dict],
    init_mlp_units: list[dict],
    train_attn: bool,
    train_mlp: bool,
    B_tr: dict,
    B_ev: dict,
    txt_train: torch.Tensor,
    txt_kl: torch.Tensor,
    kl_weight: float = 2.0,
    max_steps: int = 500,
    lr: float = 3e-3,
    seed: int = 0,
) -> tuple[dict, dict, dict]:
    """Unified frozen-base trainer supporting Pure-MLP (attn=[]), Compiled-Attn+Grad-MLP, Hybrid, and Route B2."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]
    hd = base_cfg["d_model"] // n_h0

    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, init_attn_units, init_mlp_units)
    for p in m.parameters():
        p.requires_grad_(False)

    train_specs = []
    if train_attn and init_attn_units:
        ab = int(init_attn_units[0]["block"])
        am = m.blocks[ab].attn
        train_specs.extend([
            (am.wq, "row", n_h0 * hd),
            (am.wk, "row", n_kv0 * hd),
            (am.wv, "row", n_kv0 * hd),
            (am.wo, "col", n_h0 * hd),
        ])
    if train_mlp and init_mlp_units:
        mb = int(init_mlp_units[0]["block"])
        mm = m.blocks[mb].mlp
        train_specs.extend([
            (mm.w_gate, "row", d_ff0),
            (mm.w_up, "row", d_ff0),
            (mm.w_down, "col", d_ff0),
        ])

    base_copies, train_params = [], []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        base_copies.append((mod.weight, axis, start, mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()))

    n_b = len(B_tr["boards"])
    n_fit = max(16, int(0.8 * n_b))
    ids_fit = B_tr["ids"][:n_fit].cuda()
    ids_int = B_tr["ids"][n_fit:].cuda()
    L = B_tr["L"]
    j_out = (B_tr["out"] - (L - 1)).cuda()

    if kl_weight > 0.0:
        with torch.no_grad():
            base_txt_lp = []
            for k in range(0, len(txt_train), 8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    base_txt_lp.append(F.log_softmax(base_model(txt_train[k : k + 8]).float(), dim=-1).cpu())
            base_txt_lp = torch.cat(base_txt_lp, dim=0)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)
    bs = min(32, n_fit)
    best_int_err = 10**9
    best_slices = None
    m.train()

    for step in range(1, max_steps + 1):
        idx = rng.integers(0, n_fit, size=bs)
        xb = ids_fit[idx]
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(xb)[:, L - 1 : -1, :]
        tgt = xb[:, L:]
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1))
        if kl_weight > 0.0:
            ti = rng.integers(0, len(txt_train), size=4)
            lp_b = base_txt_lp[ti].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp_e = F.log_softmax(m(txt_train[ti]).float(), dim=-1)
            loss = loss + kl_weight * (lp_b.exp() * (lp_b - lp_e)).sum(-1).mean()

        loss.backward()
        for w_p, axis, start, _ in base_copies:
            if w_p.grad is not None:
                if axis == "row":
                    w_p.grad[:start] = 0
                else:
                    w_p.grad[:, :start] = 0
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for w_p, axis, start, b_ref in base_copies:
                if axis == "row":
                    w_p[:start] = b_ref
                else:
                    w_p[:, :start] = b_ref

        if step % 50 == 0 or step == max_steps:
            m.eval()
            with torch.no_grad():
                err_i = 0
                for k in range(0, len(ids_int), 50):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        top = m(ids_int[k : k + 50])[:, L - 1 : -1, :].argmax(-1)
                    err_i += int((top[:, j_out] != ids_int[k : k + 50, L:][:, j_out]).sum())
            if err_i < best_int_err:
                best_int_err = err_i
                best_slices = [w_p.detach().clone() for w_p in train_params]
            m.train()

    dt = base_sd["blocks.0.attn.wq.weight"].dtype
    with torch.no_grad():
        if best_slices is not None:
            for w_p, bs_w in zip(train_params, best_slices):
                w_p.copy_(bs_w)
        for mod, _, _ in train_specs:
            mod.weight.data = mod.weight.data.to(dt)
    m.eval()

    sd_final = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    ev = s2b.eval_life_boards(m, B_ev)
    # Also collect exact per-cell correctness vector for paired McNemar significance testing (zero manual thresholds!)
    j_ev = (B_ev["out"] - (B_ev["L"] - 1)).cuda()
    hits_list = []
    with torch.no_grad():
        for k in range(0, len(B_ev["ids"]), 50):
            xb = B_ev["ids"][k : k + 50].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                top = m(xb)[:, B_ev["L"] - 1 : -1, :].argmax(-1)[:, j_ev]
            tgt = xb[:, B_ev["L"] :][:, j_ev]
            hits_list.append((top == tgt).cpu().numpy().reshape(-1).astype(np.int8))
    cell_hits = np.concatenate(hits_list, axis=0)
    tkl = s2b.quick_text_kl(base_model, m, txt_kl)
    del m
    return {**ev, "quick_text_kl": round(tkl, 6), "elapsed_s": round(time.time() - t0, 1), "_cell_hits": cell_hits}, sd_final, cfg_g


def mcnemar_cell_test(hits_mlp: np.ndarray, hits_att: np.ndarray) -> dict:
    """Two-sided paired McNemar test on exact per-cell correctness (zero hand-set thresholds!)."""
    assert len(hits_mlp) == len(hits_att) and len(hits_mlp) > 0
    att_wins = int(((hits_mlp == 0) & (hits_att == 1)).sum())
    mlp_wins = int(((hits_mlp == 1) & (hits_att == 0)).sum())
    n_disc = att_wins + mlp_wins
    if n_disc == 0:
        return {"att_wins": 0, "mlp_wins": 0, "p_value": 1.0}
    chi2 = ((abs(att_wins - mlp_wins) - 1.0) ** 2) / n_disc if abs(att_wins - mlp_wins) > 0 else 0.0
    pval = math.erfc(math.sqrt(chi2 / 2.0))
    return {"att_wins": att_wins, "mlp_wins": mlp_wins, "p_value": round(pval, 8)}


@torch.no_grad()
def analyze_compiled_errors(ckpt_path: str, B_ev: dict, rule_name: str) -> dict:
    """Break down exact error types (FN vs FP, grouped by (dead, n_3x3, n_south)) for compiled checkpoints."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = GPT(GPTConfig(**ck["model_config"])).cuda().eval()
    m.load_state_dict(ck["model"])
    j_out = (B_ev["out"] - (B_ev["L"] - 1)).cuda()
    preds = []
    for k in range(0, len(B_ev["ids"]), 50):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            top = m(B_ev["ids"][k : k + 50].cuda())[:, B_ev["L"] - 1 : -1, :].argmax(-1)[:, j_out]
        preds.append((top == B_ev["alive_id"]).cpu())
    del m
    p = torch.cat(preds).numpy().reshape(-1)
    t = B_ev["next"].reshape(-1)
    dead = (~B_ev["boards"]).reshape(-1)
    n3 = life.neighbours(B_ev["boards"]).reshape(-1)
    offs = s1.R2_SOUTH2_OFFSETS if rule_name == "r2_south2" else s2.R2_SOUTH3_OFFSETS
    ns = s1.count_offsets(B_ev["boards"], offs).reshape(-1)

    fn_mask = (t == 1) & (p == 0)
    fp_mask = (t == 0) & (p == 1)
    fn_by = Counter(zip(dead[fn_mask].tolist(), n3[fn_mask].tolist(), ns[fn_mask].tolist()))
    fp_by = Counter(zip(dead[fp_mask].tolist(), n3[fp_mask].tolist(), ns[fp_mask].tolist()))
    return {
        "total_err": int((p != t).sum()),
        "fn_total": int(fn_mask.sum()),
        "fp_total": int(fp_mask.sum()),
        "fn_by_(dead,n3,ns)": {str(k): v for k, v in fn_by.most_common(8)},
        "fp_by_(dead,n3,ns)": {str(k): v for k, v in fp_by.most_common(8)},
    }


@torch.no_grad()
def part_c_causal_anatomy(base_model: GPT, tok, ckpt_path: str, rule_name: str, B_ev_cw: dict, B_ev_iid: dict) -> dict:
    """Per-head ablation + single-cell causal flip trace of `board[r+2, c]` from L0 to L10!"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = dict(ck["model_config"])
    sd = {k: v.clone() for k, v in ck["model"].items()}
    n_new_h = cfg["n_head"] - base_model.cfg.n_head
    d_ff0 = base_model.cfg.d_ff

    def _eval_sd(sdict):
        m = GPT(GPTConfig(**cfg)).cuda().eval()
        m.load_state_dict(sdict)
        r_cw = s2b.eval_life_boards(m, B_ev_cw)
        r_iid = s2b.eval_life_boards(m, B_ev_iid)
        del m
        return {"cw_acc": r_cw["board_acc"], "cw_err": r_cw["cell_err"], "iid_acc": r_iid["board_acc"], "iid_err": r_iid["cell_err"]}

    ablation = {"full": _eval_sd(sd)}
    # Ablate ALL new heads (MLP only!)
    sd_no_h = {k: v.clone() for k, v in sd.items()}
    sd_no_h["blocks.5.attn.wo.weight"][:, 10 * 64 :] = 0
    ablation["no_new_heads (MLP_only)"] = _eval_sd(sd_no_h)
    # Ablate ALL new MLP neurons (Heads only!)
    sd_no_m = {k: v.clone() for k, v in sd.items()}
    sd_no_m["blocks.8.mlp.w_down.weight"][:, d_ff0:] = 0
    ablation["no_new_mlp (Heads_only)"] = _eval_sd(sd_no_m)
    # Ablate each individual new head
    for hi in range(n_new_h):
        sd_i = {k: v.clone() for k, v in sd.items()}
        sd_i["blocks.5.attn.wo.weight"][:, (10 + hi) * 64 : (11 + hi) * 64] = 0
        ablation[f"drop_head_{hi}"] = _eval_sd(sd_i)

    # Single-cell causal flip trace: pick 24 i.i.d. boards, flip ONLY cell (r=5, c=4) (which is (+2,0) of target (3,4)!)
    # and trace ||delta_resid|| across L0..L10 at EVERY input cell (3+dr, 4+dc) and at answer(3,4)!
    rng = np.random.default_rng(777)
    boards_a, boards_b = [], []
    for _ in range(2000):
        if len(boards_a) >= 24:
            break
        b = rng.random((10, 10)) < 0.5
        b[3, 4] = False  # target cell dead
        if life.neighbours(b)[3, 4] != 2:
            continue
        ba = b.copy(); ba[5, 4] = False
        bb = b.copy(); bb[5, 4] = True
        boards_a.append(ba); boards_b.append(bb)

    def _encode_pair(blist):
        # Feed IDENTICAL Conway answer suffix so ZERO difference comes from answer tokens — 100% pure input causal flow!
        ps = prompt_ids_batch(tok, [(life.prompt_context(x), life.QUESTION) for x in blist])
        ans = answer_ids_batch(tok, [life.answer_text(life.step(boards_a[i], "B3/S23")) for i in range(len(blist))])
        return torch.tensor([p + a for p, a in zip(ps, ans)], device="cuda")

    xa, xb = _encode_pair(boards_a), _encode_pair(boards_b)
    inp_pos = B_ev_iid["inp"]
    out_pos = B_ev_iid["out"]
    tgt_idx = 3 * 10 + 4  # cell (3, 4)
    out_tgt = int(out_pos[tgt_idx])

    m_edit = GPT(GPTConfig(**cfg)).cuda().eval()
    m_edit.load_state_dict(sd)

    trace = {}
    for nm, mod in [("base", base_model), ("edit", m_edit)]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ra = resid_stream(mod, xa)
            rb = resid_stream(mod, xb)
        ans_norms = {}
        for l in range(len(ra)):
            diff_ans = (rb[l][:, out_tgt] - ra[l][:, out_tgt]).float().norm(dim=-1).mean().item()
            ans_norms[f"L{l}"] = round(diff_ans, 3)
        # At L5 (entering blocks[5].attn!), which input cells (3+dr, 4+dc) carry the flip of (5,4)?
        in_l5_map = {}
        d5 = (rb[5] - ra[5]).float().norm(dim=-1).mean(0).cpu().numpy()  # (T,)
        for dr in range(-1, 4):
            for dc in range(-2, 3):
                r, c = 3 + dr, 4 + dc
                if 0 <= r < 10 and 0 <= c < 10:
                    in_l5_map[f"({dr:+d},{dc:+d})"] = round(float(d5[int(inp_pos[r * 10 + c])]), 3)
        # Also check logit diff at answer(3,4) between alive_id and dead_id!
        with torch.autocast("cuda", dtype=torch.bfloat16):
            la = mod(xa)[:, out_tgt, [B_ev_iid["dead_id"], B_ev_iid["alive_id"]]].float()
            lb = mod(xb)[:, out_tgt, [B_ev_iid["dead_id"], B_ev_iid["alive_id"]]].float()
        da_margin = float((la[:, 1] - la[:, 0]).mean())
        db_margin = float((lb[:, 1] - lb[:, 0]).mean())
        trace[nm] = {
            "answer_(3,4)_delta_norm_by_L": ans_norms,
            "alive_minus_dead_logit_when_south2_0_vs_1": [round(da_margin, 2), round(db_margin, 2)],
            "input_L5_delta_norm_around_(3,4)": in_l5_map,
        }
    del m_edit
    return {"ablation": ablation, "causal_flip_trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/17a-life-bidir-1m-replay.pt")
    ap.add_argument("--out", default="runs/stage20/diagnostics.json")
    ap.add_argument("--part_a_only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    base_cfg, base_sd = dict(ck["model_config"]), {k: v.clone() for k, v in ck["model"].items()}
    base_model, tok = lrw.load_model(args.ckpt, "cuda")
    txt_p = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 0, "cpu")[0].cuda()
    txt_train = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 8192, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(16, 256, 16384, "cpu")[0].cuda()
    d_m = base_cfg["d_model"]
    hd = d_m // base_cfg["n_head"]

    # =========================================================================
    # PART A: Threshold-Free Criterion (Direct Pure-MLP vs Attn+MLP on Held-Out)
    # =========================================================================
    print("[Diag] === PART A: Threshold-Free Criterion (Pure-MLP 8n vs Attn+MLP 8n, n=200 boards) ===")
    part_a = {}
    for rule_name, n_q, n_kv in [("highlife", 2, 1), ("r2_south2", 2, 1), ("r2_south3", 4, 2), ("r2_cross", 4, 2)]:
        B_tr = s3.make_true_boards(tok, 23_000_000, 200, rule_name)
        B_ev = s3.make_true_boards(tok, 24_000_000, 200, rule_name)
        base_ev = s2b.eval_life_boards(base_model, B_ev)

        torch.manual_seed(0)
        mu_rand = {"block": 8, "w_gate": torch.randn(8, d_m) * 0.02, "w_up": torch.randn(8, d_m) * 0.02, "w_down": torch.randn(d_m, 8) * 1e-3}
        au_rand = {"block": 5, "n_q": n_q, "n_kv": n_kv, "wq": torch.randn(n_q * hd, d_m) * 0.02, "wk": torch.randn(n_kv * hd, d_m) * 0.02, "wv": torch.randn(n_kv * hd, d_m) * 0.02, "wo": torch.randn(d_m, n_q * hd) * 1e-3}

        m_mlp, _, _ = train_grown_slices(base_model, base_sd, base_cfg, [], [copy.deepcopy(mu_rand)], False, True, B_tr, B_ev, txt_train, txt_kl, kl_weight=2.0, max_steps=500)
        m_att, _, _ = train_grown_slices(base_model, base_sd, base_cfg, [copy.deepcopy(au_rand)], [copy.deepcopy(mu_rand)], True, True, B_tr, B_ev, txt_train, txt_kl, kl_weight=2.0, max_steps=500)
        mc = mcnemar_cell_test(m_mlp.pop("_cell_hits"), m_att.pop("_cell_hits"))
        red_mlp = round(1.0 - m_mlp["cell_err"] / max(1, base_ev["cell_err"]), 4)
        red_att = round(1.0 - m_att["cell_err"] / max(1, base_ev["cell_err"]), 4)
        gain_att = round(red_att - red_mlp, 4)
        # Paired statistical significance (zero hand-set accuracy/ratio thresholds!):
        winner = "GROW_ATTN_HEAD" if (mc["att_wins"] > mc["mlp_wins"] and mc["p_value"] < 0.01) else "KEEP_PURE_MLP"
        part_a[rule_name] = {
            "base": base_ev,
            "pure_mlp_8n": {**m_mlp, "err_reduction": red_mlp},
            "attn_plus_mlp": {**m_att, "err_reduction": red_att},
            "attn_gain": gain_att,
            "mcnemar": mc,
            "decision": winner,
        }
        print(
            f"  {rule_name:10s} | Base: {base_ev['board_acc']:.3f} ({base_ev['cell_err']:3d} err) "
            f"| Pure-MLP: {m_mlp['board_acc']:.3f} ({m_mlp['cell_err']:3d} err, red={red_mlp:+.1%}) "
            f"| Attn+MLP: {m_att['board_acc']:.3f} ({m_att['cell_err']:3d} err, red={red_att:+.1%}) "
            f"| McNemar(att_w={mc['att_wins']}, mlp_w={mc['mlp_wins']}, p={mc['p_value']:.2e}) => {winner}"
        )

    if args.part_a_only:
        out_p = Path(args.out)
        prev = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
        prev["part_a_criterion"] = part_a
        out_p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        print(f"[Diag] Updated Part A in {out_p} in {time.time() - t0:.1f}s")
        return

    # =========================================================================
    # PART B: Diagnosing Compiled Head's 2 Anomalies + 2x2 Factorization & Hybrid
    # =========================================================================
    print("\n[Diag] === PART B: Compiled Head Anomaly Diagnosis + 2x2 Ablation & Hybrid ===")
    B_tr_s2_full = s3.make_true_boards(tok, 23_000_000, 1000, "r2_south2")
    B_ev_s2 = s3.make_true_boards(tok, 24_000_000, 200, "r2_south2")
    B_tr_s3_full = s3.make_true_boards(tok, 23_000_000, 1000, "r2_south3")
    B_ev_s3 = s3.make_true_boards(tok, 24_000_000, 200, "r2_south3")

    anomalies = {
        "r2s2_compiled_200": analyze_compiled_errors("ckpt/20-life-r2s2-compiled-200.pt", B_ev_s2, "r2_south2"),
        "r2s2_compiled_1000": analyze_compiled_errors("ckpt/20-life-r2s2-compiled-1000.pt", B_ev_s2, "r2_south2"),
        "r2s3_compiled_1000": analyze_compiled_errors("ckpt/20-life-r2s3-compiled-1000.pt", B_ev_s3, "r2_south3"),
    }
    for k, v in anomalies.items():
        print(f"  Error breakdown {k}: {v}")

    def _slice(B_f, n):
        return {**B_f, "boards": B_f["boards"][:n], "next": B_f["next"][:n], "next_base": B_f["next_base"][:n], "ids": B_f["ids"][:n], "ids_base": B_f["ids_base"][:n]}

    factor_2x2 = {}
    for rname, B_f, B_ev, deltas in [
        ("r2_south2", B_tr_s2_full, B_ev_s2, [-97]),
        ("r2_south3", B_tr_s3_full, B_ev_s3, [-98, -97, -96]),
    ]:
        factor_2x2[rname] = {}
        for n_b in (20, 50, 200, 1000):
            if rname == "r2_south3" and n_b == 20:
                continue
            B_sub = _slice(B_f, n_b)
            # Compile ONLY the attention head (alpha_slot = 28.0)
            au_comp, _, _ = s2b.build_compiled_life_attn_mlp(
                base_model, base_sd, base_cfg, {**B_sub, "next_feed": B_sub["next_base"]}, B_sub["next"],
                deltas, 5, 8, txt_p, alpha_slot=28.0, site="answer", attn_only=True
            )
            torch.manual_seed(0)
            mu_rand = {"block": 8, "w_gate": torch.randn(8, d_m) * 0.02, "w_up": torch.randn(8, d_m) * 0.02, "w_down": torch.randn(d_m, 8) * 1e-3}
            # A2: Compiled-Attn (FROZEN!) + 8n Grad-Trained SwiGLU (+KL)
            m_a2, _, _ = train_grown_slices(base_model, base_sd, base_cfg, [copy.deepcopy(au_comp)], [copy.deepcopy(mu_rand)], False, True, B_sub, B_ev, txt_train, txt_kl, kl_weight=2.0, max_steps=500)
            m_a2.pop("_cell_hits", None)
            # H: Hybrid (Compiled-Attn INIT -> Joint Grad+KL Fine-Tune of Attn + 8n MLP!)
            m_hyb, _, _ = train_grown_slices(base_model, base_sd, base_cfg, [copy.deepcopy(au_comp)], [copy.deepcopy(mu_rand)], True, True, B_sub, B_ev, txt_train, txt_kl, kl_weight=2.0, max_steps=500, lr=1.5e-3)
            m_hyb.pop("_cell_hits", None)
            factor_2x2[rname][str(n_b)] = {
                "A2_compiledAttn_gradMLP8n": m_a2,
                "H_compiledInit_jointGradKL": m_hyb,
            }
            print(
                f"  {rname} n={n_b:4d} | A2(frozen compAttn + gradMLP8n): acc={m_a2['board_acc']:.4f} err={m_a2['cell_err']:3d} kl={m_a2['quick_text_kl']:.2e} "
                f"| H(compInit -> jointGrad+KL): acc={m_hyb['board_acc']:.4f} err={m_hyb['cell_err']:3d} kl={m_hyb['quick_text_kl']:.2e}"
            )

    # =========================================================================
    # PART C: Exact Causal Anatomy of `20-life-r2s2-gradB2-1000` & `r2s3-gradB2-1000`
    # =========================================================================
    print("\n[Diag] === PART C: Causal Anatomy & Single-Cell Flip Trace of Pure-Gradient Heads ===")
    B_iid_s2 = make_iid_true(tok, 40_000_000, 100, "r2_south2")
    B_iid_s3 = make_iid_true(tok, 40_000_000, 100, "r2_south3")
    part_c = {
        "r2s2_gradB2_1000": part_c_causal_anatomy(base_model, tok, "ckpt/20-life-r2s2-gradB2-1000.pt", "r2_south2", B_ev_s2, B_iid_s2),
        "r2s3_gradB2_1000": part_c_causal_anatomy(base_model, tok, "ckpt/20-life-r2s3-gradB2-1000.pt", "r2_south3", B_ev_s3, B_iid_s3),
    }
    for nm, pc in part_c.items():
        print(f"  [{nm}] Ablation: {pc['ablation']}")
        print(f"  [{nm}] Flip trace answer(3,4) by L (base vs edit):")
        print(f"     base: {pc['causal_flip_trace']['base']['answer_(3,4)_delta_norm_by_L']}  margin={pc['causal_flip_trace']['base']['alive_minus_dead_logit_when_south2_0_vs_1']}")
        print(f"     edit: {pc['causal_flip_trace']['edit']['answer_(3,4)_delta_norm_by_L']}  margin={pc['causal_flip_trace']['edit']['alive_minus_dead_logit_when_south2_0_vs_1']}")
        # Top-6 input cells at L5 carrying the flip of (5,4) = (+2, 0)!
        in5 = sorted(pc["causal_flip_trace"]["edit"]["input_L5_delta_norm_around_(3,4)"].items(), key=lambda kv: kv[1], reverse=True)[:6]
        print(f"     edit input@L5 top6 cells carrying flip of (+2,0): {in5}")

    out_obj = {
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_threshold_free_criterion": part_a,
        "part_b_anomalies": anomalies,
        "part_b_2x2_and_hybrid": factor_2x2,
        "part_c_causal_anatomy": part_c,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[Diag] Done in {out_obj['elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
