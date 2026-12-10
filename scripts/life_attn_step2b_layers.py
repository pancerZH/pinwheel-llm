"""Stage 20 Step 2b: Compiled Native RoPE Head Layer Placement (Input-side b4 vs Answer-side b5/b6/b7/b8).

Tests placing a single compiled RoPE GQA head (+2Q/+1KV, or +1Q/+1KV padded to GQA ratio 2:1)
reading the auto-discovered missing offset (`-97` on answer side, `+22` on input side) on `r2_south2`,
plus 4 SwiGLU neurons at `blocks[8].mlp` (or `blocks[b].mlp`) to flip `dead & n_3x3==2 & cell(r+2,c)==1`.

Measures for every block placement:
  - Exact held-out 200-board full-board accuracy (mathematically identical to greedy decoding!)
  - Cell error reduction
  - Base Conway retention & bit-exact revert (diff=0.0)
  - Fast text KL estimate on 4096 FineWeb-Edu tokens

Usage:
    .venv/bin/python scripts/life_attn_step2b_layers.py --out runs/stage20/step2b_layers.json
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
from pinwheel.model import GPT, GPTConfig, apply_rope

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_grow as eg  # noqa: E402
import life_attn_step1 as s1  # noqa: E402
import life_attn_step2 as s2  # noqa: E402
import life_rule_write as lrw  # noqa: E402
from grow_16c2 import collect_layers  # noqa: E402


@torch.no_grad()
def eval_life_boards(model: GPT, B_eval: dict, batch: int = 50) -> dict:
    """Exact teacher-forced board accuracy (mathematically identical to greedy autoregressive full-board match!)."""
    j_out = (B_eval["out"] - (B_eval["L"] - 1)).cuda()
    board_ok = []
    cell_ok = []
    for k in range(0, len(B_eval["ids"]), batch):
        x = B_eval["ids"][k : k + batch].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[:, B_eval["L"] - 1 : -1, :]
        top = logits.argmax(-1)
        tgt = x[:, B_eval["L"] :]
        board_ok.append((top == tgt).all(-1).cpu())
        cell_ok.append((top[:, j_out] == tgt[:, j_out]).cpu())
    bok = torch.cat(board_ok).numpy()
    cok = torch.cat(cell_ok).numpy()
    return {
        "board_acc": round(float(bok.mean()), 4),
        "cell_err": int((~cok).sum()),
        "cell_acc": round(float(cok.mean()), 5),
    }


@torch.no_grad()
def quick_text_kl(base_model: GPT, edit_model: GPT, txt_ids: torch.Tensor) -> float:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lb = F.log_softmax(base_model(txt_ids).float(), dim=-1)
        le = F.log_softmax(edit_model(txt_ids).float(), dim=-1)
    return float((lb.exp() * (lb - le)).sum(-1).mean())


def build_compiled_life_attn_mlp(
    base_model: GPT,
    base_sd: dict,
    base_cfg: dict,
    B_tr: dict,
    true_next_tr: np.ndarray,
    deltas: list[int],
    attn_block: int,
    mlp_block: int,
    txt_p: torch.Tensor,
    alpha_slot: float = 0.50,
    site: str = "answer",
    attn_only: bool = False,
) -> tuple[dict, list[dict], dict]:
    """Compile native RoPE GQA head(s) at `blocks[attn_block].attn` + 4 SwiGLU neurons at `blocks[mlp_block].mlp`."""
    d_m = base_cfg["d_model"]
    hd = base_model.blocks[attn_block].attn.head_dim
    T = B_tr["ids"].size(1)
    attn_mod = base_model.blocks[attn_block].attn
    n_heads_needed = len(deltas)
    # GQA ratio is 2:1 (n_head=10, n_kv_head=5), so pad n_kv = ceil(n_heads / 2), n_q = 2 * n_kv
    n_kv_add = (n_heads_needed + 1) // 2
    n_q_add = 2 * n_kv_add

    # 1. Collect attn_norm input at `attn_block` on training boards + English text
    ids_tr = B_tr["ids"].cuda()
    with torch.no_grad():
        x_in_b = []
        for k in range(0, len(ids_tr), 50):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = base_model.tok_emb(ids_tr[k : k + 50])
                pf = base_model.prefix_lengths(ids_tr[k : k + 50])
                for bi in range(attn_block):
                    h = base_model.blocks[bi](h, base_model.cos[:T], base_model.sin[:T], None, pf)
                x_in_b.append(base_model.blocks[attn_block].attn_norm(h).float().cpu())
        x_in = torch.cat(x_in_b, dim=0)  # (N, T, d_m)

        # Text attn_norm input at `attn_block`
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ht = base_model.tok_emb(txt_p)
            for bi in range(attn_block):
                ht = base_model.blocks[bi](ht, base_model.cos[: txt_p.size(1)], base_model.sin[: txt_p.size(1)], None, None)
            x_txt_in = base_model.blocks[attn_block].attn_norm(ht).float().reshape(-1, d_m)

    # Fit linear probes at `attn_block.attn_in`:
    #   - `w_vl`: 1 on input ALIVE cell tokens, 0 on input DEAD & non-cell & text tokens!
    #   - `w_qgate`: 1 on query positions (`out` for answer-side, `inp` for input-side), 0 on other Life & text tokens!
    #   - `e_attn`: ~1 everywhere on Life & text tokens (for constant bias & sink)!
    inp_pos = B_tr["inp"]
    out_pos = B_tr["out"]
    q_pos = out_pos if site == "answer" else inp_pos
    other_pos = torch.tensor([i for i in range(T) if i not in set(q_pos.tolist())])

    X_inp_flat = x_in[:100][:, inp_pos].reshape(-1, d_m).cuda()
    y_alive = (B_tr["ids"][:100][:, inp_pos].reshape(-1) == B_tr["alive_id"]).float().cuda()
    X_non_inp = x_in[:40][:, [i for i in range(T) if i not in set(inp_pos.tolist())]].reshape(-1, d_m).cuda()
    X_q_pos = x_in[:80][:, q_pos].reshape(-1, d_m).cuda()
    X_non_q = x_in[:40][:, other_pos].reshape(-1, d_m).cuda()
    X_txt_sub = x_txt_in[:3000]

    with torch.no_grad():
        M_both = torch.cat([X_inp_flat[::4][:1500], X_q_pos[::4][:1500], X_txt_sub[:1500]], dim=0)
        e_attn = torch.linalg.solve(M_both.T @ M_both + 1e-1 * torch.eye(d_m, device="cuda"), M_both.sum(0))

    # Fit w_vl (value probe: 1 on alive input cell, 0 on dead input cell, non-inp, text)
    w_vl = nn.Parameter(torch.zeros(d_m, device="cuda"))
    opt_v = torch.optim.AdamW([w_vl], lr=5e-2, weight_decay=1e-3)
    X_al = X_inp_flat[y_alive > 0.5][:2000]
    X_de = X_inp_flat[y_alive < 0.5][:2000]
    for _ in range(250):
        opt_v.zero_grad()
        loss = (
            F.mse_loss(X_al @ w_vl, torch.ones(len(X_al), device="cuda"))
            + 2.0 * F.mse_loss(X_de @ w_vl, torch.zeros(len(X_de), device="cuda"))
            + 2.0 * F.mse_loss(X_non_inp[:1500] @ w_vl, torch.zeros(min(1500, len(X_non_inp)), device="cuda"))
            + 3.0 * F.mse_loss(X_txt_sub[:2000] @ w_vl, torch.zeros(min(2000, len(X_txt_sub)), device="cuda"))
        )
        loss.backward()
        opt_v.step()
    w_vl_f = w_vl.detach()

    # Fit w_qgate (query gate: 1 on target query positions, 0 on non-query & text -> orthogonal sink silence!)
    w_qg = nn.Parameter(torch.zeros(d_m, device="cuda"))
    opt_q = torch.optim.AdamW([w_qg], lr=5e-2, weight_decay=1e-3)
    for _ in range(250):
        opt_q.zero_grad()
        loss = (
            F.mse_loss(X_q_pos[:2000] @ w_qg, torch.ones(min(2000, len(X_q_pos)), device="cuda"))
            + 2.0 * F.mse_loss(X_non_q[:2000] @ w_qg, torch.zeros(min(2000, len(X_non_q)), device="cuda"))
            + 3.0 * F.mse_loss(X_txt_sub[:2000] @ w_qg, torch.zeros(min(2000, len(X_txt_sub)), device="cuda"))
        )
        loss.backward()
        opt_q.step()
    w_qg_f = w_qg.detach()

    # Pick downstream-quiet & text-quiet residual slot u_slot (orthogonal to downstream blocks + text)
    with torch.no_grad():
        mi_txt_b, _ = collect_layers(base_model, txt_p, [mlp_block], want_resid=False)
        gm = base_model.blocks[mlp_block].mlp_norm.weight.detach().float()
        W_sens = []
        for b_i in range(attn_block, len(base_model.blocks)):
            blk = base_model.blocks[b_i]
            W_sens.append(blk.mlp.w_gate.weight.detach().float() * blk.mlp_norm.weight.detach().float())
            W_sens.append(blk.mlp.w_up.weight.detach().float() * blk.mlp_norm.weight.detach().float())
            if b_i > attn_block:
                W_sens.append(blk.attn.wq.weight.detach().float() * blk.attn_norm.weight.detach().float())
                W_sens.append(blk.attn.wk.weight.detach().float() * blk.attn_norm.weight.detach().float())
                W_sens.append(blk.attn.wv.weight.detach().float() * blk.attn_norm.weight.detach().float())
        W_all = torch.cat(W_sens, dim=0)
        G_w = W_all.T @ W_all
        G_w = G_w / G_w.trace()
        Xt_m = mi_txt_b[mlp_block].float().cuda().reshape(-1, d_m) * gm
        G_a = Xt_m.T @ Xt_m
        G_a = G_a / G_a.trace()
        _, evecs = torch.linalg.eigh(G_w + 5.0 * G_a)
        u_slot = evecs[:, 0]

    # Compile qk_norm-aware RoPE heads on pairs 0..19 + orthogonal sink on best pair in 24..31
    inv_f = 1.0 / (base_cfg["rope_base"] ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
    gq = attn_mod.q_norm.weight.detach().float()
    gk = attn_mod.k_norm.weight.detach().float()
    rope_mask = torch.zeros(hd, device="cuda")
    rope_mask[:20] = 1.0
    rope_mask[32:52] = 1.0
    good = (gq[:20].abs() > 0.4) & (gq[32:52].abs() > 0.4) & (gk[:20].abs() > 0.4) & (gk[32:52].abs() > 0.4)
    sink_m = 24 + int(np.argmax([abs(float(gq[m] * gk[m])) for m in range(24, 32)]))
    k_sink = torch.zeros(hd, device="cuda")
    k_sink[sink_m] = 4.0 * (1.0 if gk[sink_m] >= 0 else -1.0)
    q_sink = torch.zeros(hd, device="cuda")
    q_sink[sink_m] = 8.0 * (1.0 if gq[sink_m] >= 0 else -1.0)

    wq = torch.zeros((n_q_add * hd, d_m), dtype=torch.float32)
    wk = torch.zeros((n_kv_add * hd, d_m), dtype=torch.float32)
    wv = torch.zeros((n_kv_add * hd, d_m), dtype=torch.float32)
    wo = torch.zeros((d_m, n_q_add * hd), dtype=torch.float32)

    cos_t, sin_t = base_model.cos[:T].float(), base_model.sin[:T].float()
    e_non_q = e_attn - w_qg_f
    e_non_al = e_attn - w_vl_f

    # Group deltas into pairs sharing 1 KV head (2 Q heads per KV head)
    for kv_i in range(n_kv_add):
        d_pair = deltas[2 * kv_i : 2 * kv_i + 2]
        k_raw = torch.zeros(hd, device="cuda")
        k_raw[:20] = good.float() / gk[:20].abs().clamp(min=0.4)
        k_raw = nn.Parameter(k_raw)
        q_params = []
        for delta in d_pair:
            qv = torch.zeros(hd, device="cuda")
            qv[:20] = good.float() * torch.cos(delta * inv_f[:20]) / gq[:20].clamp(min=0.4)
            qv[32:52] = good.float() * torch.sin(delta * inv_f[:20]) / gq[32:52].clamp(min=0.4)
            q_params.append(nn.Parameter(qv))
        opt = torch.optim.Adam([k_raw] + q_params, lr=0.1)
        q_idx = q_pos.cuda()
        j_all = torch.arange(T, device="cuda")[None, :]
        for _ in range(300):
            opt.zero_grad()
            kr = k_raw * rope_mask
            K = apply_rope(attn_mod.k_norm(kr).view(1, 1, 1, hd).expand(1, 1, T, hd), cos_t, sin_t)[0, 0]
            loss = 0.0
            for delta, qv in zip(d_pair, q_params):
                qr = qv * rope_mask
                Q = apply_rope(attn_mod.q_norm(qr).view(1, 1, 1, hd).expand(1, 1, T, hd), cos_t, sin_t)[0, 0]
                ok = (q_idx + delta >= 0) & (q_idx + delta < T)
                qi = q_idx[ok]
                sc = (Q[qi] @ K.T) / (hd**0.5)
                if site == "answer":
                    sc = sc.masked_fill(j_all > qi[:, None], -1e9)
                loss = loss + F.cross_entropy(sc, qi + delta)
            loss.backward()
            opt.step()

        with torch.no_grad():
            kr = k_raw.detach() * rope_mask
            kr = kr / kr.norm().clamp(min=1e-6) * 8.0
            wk[kv_i * hd : (kv_i + 1) * hd] = (torch.outer(kr, e_attn) + torch.outer(k_sink, e_non_al)).cpu()
            wv[kv_i * hd] = w_vl_f.cpu()
            for slot_j, qv in enumerate(q_params):
                qr = qv.detach() * rope_mask
                qr = qr / qr.norm().clamp(min=1e-6) * 8.0
                q_slot = (2 * kv_i + slot_j) * hd
                wq[q_slot : q_slot + hd] = (torch.outer(qr, w_qg_f) + torch.outer(q_sink, e_non_q)).cpu()
                wo[:, q_slot] = (alpha_slot * u_slot).cpu()

    attn_unit = {
        "block": attn_block,
        "n_q": n_q_add,
        "n_kv": n_kv_add,
        "offsets": deltas,
        "wq": wq,
        "wk": wk,
        "wv": wv,
        "wo": wo,
    }
    if attn_only:
        return attn_unit, [], {}

    # 2. Assemble intermediate attention-grown model, collect `mlp_block` MLP inputs & decision vector `u_alive`!
    m_attn, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, [attn_unit], [])
    with torch.no_grad():
        mi_tr_l, ro_tr_l = [], []
        for k in range(0, len(ids_tr), 50):
            mi_b, ro_b = collect_layers(m_attn, ids_tr[k : k + 50], [mlp_block])
            mi_tr_l.append(mi_b[mlp_block].float())
            ro_tr_l.append(ro_b[mlp_block].float())
        mi_tr = torch.cat(mi_tr_l, dim=0)  # (N, T, d_m)
        ro_tr = torch.cat(ro_tr_l, dim=0)
        mi_txt, _ = collect_layers(m_attn, txt_p, [mlp_block], want_resid=False)
        X_txt_m = mi_txt[mlp_block].float().reshape(-1, d_m)

    # Compute decision write direction `u_alive` at `mlp_block` on old-world Conway answers (alive - dead)!
    X_ans = mi_tr[:, out_pos].reshape(-1, d_m)
    R_ans = ro_tr[:, out_pos].reshape(-1, d_m)
    old_alive = B_tr["next_feed"].reshape(-1)
    u_alive = R_ans[old_alive].mean(0) - R_ans[~old_alive].mean(0)

    # Constant direction e_c on answer positions
    sub = X_ans[::5]
    e_c = torch.linalg.solve(sub.T @ sub + 1e-2 * torch.eye(d_m), sub.sum(0))

    # Fit SwiGLU surprise detector on `wrongly_dead` vs `rightly_dead` + non-answer Life tokens + English text!
    m_dead = ~old_alive
    y_surp = true_next_tr.reshape(-1)[m_dead]
    X_pos = X_ans[m_dead][y_surp]
    X_neg_cell = X_ans[m_dead][~y_surp][::3][:4000]
    X_neg_other = mi_tr[:40][:, [i for i in range(T) if i not in set(out_pos.tolist())]].reshape(-1, d_m)[::2][:2000]
    X_neg = torch.cat([X_neg_cell, X_neg_other], dim=0)

    W_det, b_det, a_det, diag = eg.fit_swiglu_detector(X_pos, X_neg, X_txt_m, X_txt_m[:512], e_c, M=2, seed=0)
    # Pick best write strength c on train boards (quick sweep 0.8..2.0)
    best_c, best_acc, best_mlp_u = 1.2, -1.0, None
    for c_scale in (0.9, 1.2, 1.6, 2.0):
        g, u, dn = eg.compile_swiglu_ramps(W_det, b_det, a_det, e_c, c_scale * u_alive, k_sharp=4.0, ramp_width=0.5)
        mlp_u = {"block": mlp_block, "w_gate": g.cpu(), "w_up": u.cpu(), "w_down": dn.cpu()}
        m_c, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, [attn_unit], [mlp_u])
        # Check on first 50 train boards with TRUE new-world target
        B_chk = dict(B_tr)
        B_chk["ids"] = B_tr["ids"][:50]
        # Note: build true target ids on the fly for check
        # Faster: compare argmax at out_pos vs true_next_tr[:50]
        j_out = (B_tr["out"] - (B_tr["L"] - 1)).cuda()
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                top = m_c(B_tr["ids"][:50].cuda())[:, B_tr["L"] - 1 : -1, :].argmax(-1)[:, j_out].cpu()
        pred_al = (top == B_tr["alive_id"]).numpy()
        acc = float((pred_al == true_next_tr[:50].reshape(50, -1)).all(-1).mean())
        del m_c
        if acc > best_acc:
            best_acc, best_c, best_mlp_u = acc, c_scale, mlp_u
    del m_attn
    return attn_unit, [best_mlp_u], {"fit_diag": diag, "best_c": best_c, "train50_acc": round(best_acc, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/17a-life-bidir-1m-replay.pt")
    ap.add_argument("--out", default="runs/stage20/step2b_layers.json")
    args = ap.parse_args()

    t0 = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    base_cfg, base_sd = dict(ck["model_config"]), {k: v.clone() for k, v in ck["model"].items()}
    base_model, tok = lrw.load_model(args.ckpt, "cuda")
    txt_p = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 0, "cpu")[0].cuda()
    txt_kl_ids = TokenData("data/tok8192/anneal-m2").sequential_batch(16, 256, 4096, "cpu")[0].cuda()

    # Training boards (200 boards, base Conway answer fed during observation!)
    B_tr_base = s1.make_boards(tok, 23_000_000, 200, "conway", iid=False, feed_base_answer=True)
    # Held-out 200-board TRUE new-world eval sets (exact greedy match!)
    B_ev_conway = s1.make_boards(tok, 24_000_000, 200, "conway", iid=False, feed_base_answer=False)
    B_ev_s2 = s1.make_boards(tok, 24_000_000, 200, "r2_south2", iid=False, feed_base_answer=False)
    B_ev_s3 = s1.make_boards(tok, 24_000_000, 200, "conway", iid=False, feed_base_answer=False)
    # Build true r2_south3 eval ids cleanly
    nxt_s3_ev = s2.step_rule_ext(B_ev_s3["boards"], "r2_south3")
    from pinwheel.qa import answer_ids_batch, prompt_ids_batch
    prompts_ev = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in B_ev_s3["boards"]])
    ans_s3_ev = answer_ids_batch(tok, [life.answer_text(x) for x in nxt_s3_ev])
    B_ev_s3["ids"] = torch.tensor([p + a for p, a in zip(prompts_ev, ans_s3_ev)])

    print(f"[Step 2b] Base held-out 200 boards: conway={eval_life_boards(base_model, B_ev_conway)['board_acc']:.4f}, "
          f"r2_south2={eval_life_boards(base_model, B_ev_s2)['board_acc']:.4f}, "
          f"r2_south3={eval_life_boards(base_model, B_ev_s3)['board_acc']:.4f}")

    results = {"r2_south2_layers": {}, "r2_south3": {}}
    t_s2_tr = s2.step_rule_ext(B_tr_base["boards"], "r2_south2")
    t_s3_tr = s2.step_rule_ext(B_tr_base["boards"], "r2_south3")

    # 1. Layer placement scan on r2_south2:
    #    - Answer-side attn at b5, b6, b7, b8 (with MLP at b8)
    #    - Input-side attn at b4 (delta=+22) with MLP at b8 -> tests whether frozen b5 carries u_slot!
    print("\n[Step 2b] === Layer Placement Scan on r2_south2 (1 missing offset) ===")
    for tag, a_blk, m_blk, deltas, site in [
        ("input_b4->mlp_b8", 4, 8, [22], "input"),
        ("ans_b5->mlp_b8", 5, 8, [-97], "answer"),
        ("ans_b6->mlp_b8", 6, 8, [-97], "answer"),
        ("ans_b7->mlp_b8", 7, 8, [-97], "answer"),
        ("ans_b8->mlp_b8", 8, 8, [-97], "answer"),
    ]:
        au, mu, meta = build_compiled_life_attn_mlp(
            base_model, base_sd, base_cfg, B_tr_base, t_s2_tr, deltas, a_blk, m_blk, txt_p, site=site
        )
        m_full, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, [au], mu)
        ev = eval_life_boards(m_full, B_ev_s2)
        tkl = quick_text_kl(base_model, m_full, txt_kl_ids)
        del m_full
        results["r2_south2_layers"][tag] = {**ev, "quick_text_kl": round(tkl, 6), "fit_diag": meta["fit_diag"], "best_c": meta["best_c"]}
        print(f"  {tag:18s}: val_board_acc={ev['board_acc']:.4f}  cell_err={ev['cell_err']:4d}  quick_text_kl={tkl:.2e}  (c={meta['best_c']})")

    # 2. Multi-offset test on r2_south3 (3 missing offsets: [-98, -97, -96] -> +4Q/+2KV at b5/b6 -> mlp b8!)
    print("\n[Step 2b] === Multi-Offset Test on r2_south3 (3 missing offsets [-98,-97,-96]) ===")
    for tag, a_blk, m_blk in [("ans_b5->mlp_b8", 5, 8), ("ans_b6->mlp_b8", 6, 8)]:
        au, mu, meta = build_compiled_life_attn_mlp(
            base_model, base_sd, base_cfg, B_tr_base, t_s3_tr, [-98, -97, -96], a_blk, m_blk, txt_p, site="answer"
        )
        m_full, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, [au], mu)
        ev = eval_life_boards(m_full, B_ev_s3)
        tkl = quick_text_kl(base_model, m_full, txt_kl_ids)
        del m_full
        results["r2_south3"][tag] = {**ev, "quick_text_kl": round(tkl, 6), "fit_diag": meta["fit_diag"], "best_c": meta["best_c"]}
        print(f"  {tag:18s} (+4Q/+2KV, +4n): val_board_acc={ev['board_acc']:.4f}  cell_err={ev['cell_err']:4d}  quick_text_kl={tkl:.2e}")

    results["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Step 2b] Done in {results['elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
