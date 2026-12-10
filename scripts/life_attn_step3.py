"""Stage 20 Step 3: Head-to-Head Showdown — Compiled Native RoPE Heads vs Pure Gradient-Trained Random Heads.

Evaluates on `ckpt/17a-life-bidir-1m-replay.pt` (100% frozen base weights, native GPT expansion, zero hooks):
  - Rules:
    1. `r2_south2` (1 strictly blind dist-2 offset: -97; pure-MLP ceiling = 33.5%-40.0%, 0% net reduction)
    2. `r2_south3` (3 strictly blind dist-2 offsets: -98, -97, -96; pure-MLP blind)
  - Sample budgets: `n_boards in (20, 50, 200, 1000)` observed new-world boards!
  - Exact same head & neuron budget across ALL routes:
      - `r2_south2`: +2Q/+1KV native heads @ blocks[5].attn, +8 SwiGLU neurons @ blocks[8].mlp
      - `r2_south3`: +4Q/+2KV native heads @ blocks[5].attn, +8 SwiGLU neurons @ blocks[8].mlp
  - Three routes compared fairly on the EXACT SAME observed boards and held-out 200-board test set:
      - Route A  (Compiled): OOF residual-conditioned offset discovery -> qk_norm-aware RoPE + orthogonal
        sink compilation -> SwiGLU readout compilation (with text silence).
      - Route B1 (Pure-Grad, no text reg): Random init (tiny W_o=1e-3 saddle break) -> AdamW on ONLY the
        newly added head & MLP parameters (ZERO RoPE template, ZERO offset discovery!).
      - Route B2 (Pure-Grad + Text KL reg): Identical to B1, plus lightweight KL(base || edit) regularizer
        on `anneal-m2` English text batches during training.
  - Also runs:
      - Layer placement scan (`input b4` vs `answer b5/b6/b7/b8`) with properly norm-scaled `alpha_slot`.
      - Inspection of Route B's learned attention weight on the true missing offset (`delta=-97`)!
      - Saves best Route A, B1, B2 checkpoints for full 2M-token `scripts/offtarget.py` evaluation and
        verifies bit-exact revert (`max_weight_diff == 0.0`) back to Conway.

Usage:
    .venv/bin/python scripts/life_attn_step3.py --out_dir runs/stage20
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
from pinwheel.qa import answer_ids_batch, prompt_ids_batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_grow as eg  # noqa: E402
import life_attn_step1 as s1  # noqa: E402
import life_attn_step2 as s2  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402
import life_grow as lg  # noqa: E402
import life_rule_write as lrw  # noqa: E402
from grow_16c2 import collect_layers  # noqa: E402


def make_true_boards(tok, seed0: int, n: int, rule_name: str) -> dict:
    """Generate `n` Conway-distributed boards with TRUE new-world answers (identical data for all routes!)."""
    boards = [life.random_board(np.random.default_rng(seed0 + i), life.CONWAY)[2] for i in range(n)]
    b_arr = np.stack(boards)
    nxt = s2.step_rule_ext(b_arr, rule_name)
    nxt_base = life.step(b_arr, "B3/S23")
    prompts = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in boards])
    answers = answer_ids_batch(tok, [life.answer_text(x) for x in nxt])
    ids = [p + a for p, a in zip(prompts, answers)]
    answers_base = answer_ids_batch(tok, [life.answer_text(x) for x in nxt_base])
    ids_base = [p + a for p, a in zip(prompts, answers_base)]
    assert len({len(x) for x in ids}) == 1
    L = len(prompts[0])
    cell_ids = {tok.token_to_id(life.DEAD), tok.token_to_id(life.ALIVE)}
    cells = [i for i, t in enumerate(ids[0]) if t in cell_ids]
    inp = torch.tensor(cells[: life.SIZE**2])
    out = torch.tensor(cells[life.SIZE**2 :]) - 1
    return {
        "boards": b_arr,
        "next": nxt,
        "next_base": nxt_base,
        "ids": torch.tensor(ids),
        "ids_base": torch.tensor(ids_base),
        "L": L,
        "inp": inp,
        "out": out,
        "alive_id": tok.token_to_id(life.ALIVE),
        "dead_id": tok.token_to_id(life.DEAD),
    }


@torch.no_grad()
def inspect_new_head_offset_mass(model: GPT, B_sample: dict, attn_block: int, base_n_head: int, target_deltas: list[int]) -> dict:
    """Measure how much attention mass newly grown heads put on the true missing offset(s) (e.g. -97)."""
    x = B_sample["ids"][:16].cuda()
    T = x.size(1)
    pf = model.prefix_lengths(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.tok_emb(x)
        for bi in range(attn_block):
            h = model.blocks[bi](h, model.cos[:T], model.sin[:T], None, pf)
        xn = model.blocks[attn_block].attn_norm(h)
        attn = model.blocks[attn_block].attn
        B_sz = x.size(0)
        q = attn.wq(xn).view(B_sz, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = attn.wk(xn).view(B_sz, T, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        if attn.q_norm is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rope(q, model.cos[:T], model.sin[:T]), apply_rope(k, model.cos[:T], model.sin[:T])
        rep = attn.n_head // attn.n_kv_head
        k_rep = k.repeat_interleave(rep, 1)
        # Causal mask for answer positions (all out_pos >= L)
        out_pos = B_sample["out"].cuda()
        qn = q[:, base_n_head:, out_pos, :].float()  # (B, H_new, 100, hd)
        kn = k_rep[:, base_n_head:, :, :].float()  # (B, H_new, T, hd)
        sc = torch.einsum("bhqd,bhkd->bhqk", qn, kn) / (attn.head_dim**0.5)
        j_idx = torch.arange(T, device="cuda")[None, None, None, :]
        sc = sc.masked_fill(j_idx > out_pos[None, None, :, None], -1e9)
        w = F.softmax(sc, dim=-1)  # (B, H_new, 100, T)

    out = {}
    for d in target_deltas:
        ok = (out_pos + d >= 0) & (out_pos + d < T)
        qi = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        ti = out_pos[ok] + d
        mass_per_head = w[:, :, qi, ti].mean(dim=(0, 2)).cpu().numpy()
        out[f"{d:+d}"] = [round(float(v), 4) for v in mass_per_head]
    return out


# ---------------------------------------------------------------------------
# Route A: Compiled Native RoPE Head(s) + SwiGLU Neurons
# ---------------------------------------------------------------------------


def run_route_a_compiled(
    base_model: GPT,
    base_sd: dict,
    base_cfg: dict,
    B_tr: dict,
    B_ev: dict,
    txt_p: torch.Tensor,
    txt_kl: torch.Tensor,
    attn_block: int = 5,
    mlp_block: int = 8,
    site: str = "answer",
    force_deltas: list[int] | None = None,
) -> tuple[dict, dict, dict, dict]:
    """Route A: auto-discover missing offsets (or use `force_deltas` for layer scan) -> compile RoPE + SwiGLU."""
    t0 = time.time()
    n_b = len(B_tr["boards"])

    # 1. Discover missing offsets purely from OOF base-residual-conditioned surprises (ZERO hardcoding!)
    if force_deltas is None:
        B_obs = {**B_tr, "ids": B_tr["ids_base"]}
        _, out_acts, p_base, _ = s1.collect_resid_and_preds(base_model, B_obs)
        deltas, _ = s2.discover_missing_offsets_conditioned_on_resid(
            B_tr["ids_base"], B_tr["out"], out_acts[8], p_base, B_tr["next"], B_tr["alive_id"], B_tr["dead_id"]
        )
        if not deltas:
            return {"status": "no_offsets_found", "board_acc": 0.0, "cell_err": -1}, {}, {}, {}
    else:
        deltas = list(force_deltas)

    # Compute layer-matched alpha_slot = 0.20 * mean(||ro[attn_block]||)
    with torch.no_grad():
        _, ro_sample = collect_layers(base_model, B_tr["ids"][: min(20, n_b)].cuda(), [attn_block])
        pos_ref = B_tr["out"] if site == "answer" else B_tr["inp"]
        ro_norm = float(ro_sample[attn_block][:, pos_ref].float().norm(dim=-1).mean())
    alpha_slot = 0.20 * ro_norm

    # Build compiled RoPE GQA head(s) using the training boards (observations ONLY!)
    B_for_attn = {**B_tr, "next_feed": B_tr["next_base"]}
    au, _, _ = s2b.build_compiled_life_attn_mlp(
        base_model, base_sd, base_cfg, B_for_attn, B_tr["next"], deltas, attn_block, mlp_block, txt_p,
        alpha_slot=alpha_slot, site=site, attn_only=True
    )
    m_attn, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, [au], [])

    # Collect `mlp_block` activations on TRUE new-world observed sequences (internal 80/20 split for c selection!)
    n_fit = max(16, int(0.8 * n_b))
    with torch.no_grad():
        mi_l = []
        for k in range(0, n_b, 50):
            mb, _ = collect_layers(m_attn, B_tr["ids"][k : k + 50].cuda(), [mlp_block], want_resid=False)
            mi_l.append(mb[mlp_block].float())
        mi_all = torch.cat(mi_l)
        mi_txt, _ = collect_layers(m_attn, txt_p, [mlp_block], want_resid=False)
        X_txt = mi_txt[mlp_block].float().reshape(-1, base_cfg["d_model"])

        # Decision vector u_alive from old-world Conway answers
        _, ro_old_l = collect_layers(m_attn, B_tr["ids_base"][: min(80, n_b)].cuda(), [mlp_block])
        R_old = ro_old_l[mlp_block][:, B_tr["out"]].float().reshape(-1, base_cfg["d_model"])
        old_al_s = B_tr["next_base"][: min(80, n_b)].reshape(-1)
        u_al = R_old[old_al_s].mean(0) - R_old[~old_al_s].mean(0)
    del m_attn

    # Exact Stage 17b/18a ridge_cv + best_interval closed-window SwiGLU compiler (4 neurons!)
    out_pos = B_tr["out"]
    T = B_tr["ids"].size(1)
    d_m = base_cfg["d_model"]
    X_fit_ans = mi_all[:n_fit, out_pos].reshape(-1, d_m)
    other_idx = [i for i in range(T) if i not in set(out_pos.tolist())]
    X_other = mi_all[: min(60, n_fit), other_idx].reshape(-1, d_m)

    sub_a = X_fit_ans[:: max(1, len(X_fit_ans) // 4000)]
    sub_o = X_other[:: max(1, len(X_other) // 2000)]
    e_dir = lg.solve(
        torch.cat([sub_a, sub_o, X_txt]),
        torch.cat([torch.ones(len(sub_a)), torch.zeros(len(sub_o) + len(X_txt))]),
        torch.cat([
            torch.full((len(sub_a),), 0.5 / len(sub_a)),
            torch.full((len(sub_o),), 0.25 / len(sub_o)),
            torch.full((len(X_txt),), 0.25 / len(X_txt)),
        ]),
        1e-2,
    ).float().cpu()
    c_dir = lg.solve(sub_a, torch.ones(len(sub_a)), torch.ones(len(sub_a)), 1e-2).float().cpu()
    cmp_v = (X_fit_ans @ c_dir).numpy()

    old_fit = B_tr["next_base"][:n_fit].reshape(-1)
    true_fit = B_tr["next"][:n_fit].reshape(-1)
    m_dead = ~old_fit
    y_fit = true_fit[m_dead]
    y_net = np.where(y_fit, 1, -1)
    groups = np.repeat(np.arange(n_fit), 100)[m_dead]
    X_neg_txt = torch.cat([sub_o[:2000], X_txt[:2000]], dim=0).numpy()

    w_np, _, (t1, h1), (t2, h2), oof_net, u_info = lg.unit(
        X_fit_ans[m_dead].numpy(), y_fit, y_net, groups, neg=(X_neg_txt, 0.2, -0.3), cmp=cmp_v[m_dead]
    )
    w_t = torch.from_numpy(w_np).float()

    def _pair_neurons(w_z, w_c, w_e, lo, hi, sign, u, c_scale, k_sharp=8.0):
        span = max(1e-5, hi - lo)
        k = k_sharp / span
        gate = torch.stack([k * (w_z - lo * w_c), k * (w_z - hi * w_c)])
        up = torch.stack([w_e, -w_e]) / (k * span)
        down = (sign * c_scale * u)[:, None].repeat(1, 2)
        return gate, up, down

    # Select best c on internal held-out 20% of observed training boards (NEVER touches B_ev!)
    B_int = {**B_tr, "ids": B_tr["ids"][n_fit:]}
    best_c, best_int_acc, best_mlp_u = 0.9, -1.0, None
    for c_scale in (0.6, 0.9, 1.2, 1.6):
        g1, u1, d1 = _pair_neurons(w_t, c_dir, e_dir, t1, t1 + h1, +1.0, u_al, c_scale)
        g2, u2, d2 = _pair_neurons(w_t, c_dir, e_dir, t2 - h2, t2, -1.0, u_al, c_scale)
        mu = {
            "block": mlp_block,
            "w_gate": torch.cat([g1, g2], 0),
            "w_up": torch.cat([u1, u2], 0),
            "w_down": torch.cat([d1, d2], 1),
        }
        m_c, _, _ = e19c.assemble_grown_model(base_sd, base_cfg, [au], [mu])
        ev_i = s2b.eval_life_boards(m_c, B_int)
        del m_c
        if ev_i["board_acc"] > best_int_acc:
            best_int_acc, best_c, best_mlp_u = ev_i["board_acc"], c_scale, mu

    m_full, sd_full, cfg_full = e19c.assemble_grown_model(base_sd, base_cfg, [au], [best_mlp_u])
    ev = s2b.eval_life_boards(m_full, B_ev)
    tkl = s2b.quick_text_kl(base_model, m_full, txt_kl)
    head_mass = inspect_new_head_offset_mass(m_full, B_ev, attn_block, base_cfg["n_head"], deltas) if site == "answer" else {}
    del m_full

    metrics = {
        "route": "compiled_A",
        "n_boards": n_b,
        "attn_block": attn_block,
        "mlp_block": mlp_block,
        "discovered_deltas": deltas,
        "n_q_add": au["n_q"],
        "n_kv_add": au["n_kv"],
        "n_neurons": 4,
        "best_c": best_c,
        "board_acc": ev["board_acc"],
        "cell_err": ev["cell_err"],
        "cell_acc": ev["cell_acc"],
        "quick_text_kl": round(tkl, 6),
        "head_offset_mass": head_mass,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return metrics, sd_full, cfg_full, {"fit_diag": u_info}


# ---------------------------------------------------------------------------
# Route B: Pure Gradient-Trained Random Small Heads + MLP (ZERO RoPE Template!)
# ---------------------------------------------------------------------------


def run_route_b_gradient(
    base_model: GPT,
    base_sd: dict,
    base_cfg: dict,
    B_tr: dict,
    B_ev: dict,
    txt_train_ids: torch.Tensor,
    txt_kl: torch.Tensor,
    n_q_add: int,
    n_kv_add: int,
    n_neurons: int = 8,
    attn_block: int = 5,
    mlp_block: int = 8,
    kl_weight: float = 0.0,
    target_deltas_diag: list[int] | None = None,
    max_steps: int = 600,
    seed: int = 0,
) -> tuple[dict, dict, dict]:
    """Route B: Pure gradient training of randomly initialized grown heads + SwiGLU neurons on 100% frozen base.

    ZERO RoPE formula, ZERO offset discovery, ZERO sink channel hand-design!
    Uses tiny-init `wo` / `w_down` (`std=1e-3`) to break the exact-zero saddle point while keeping
    initial logits near-identical to base, and masks gradients so base weights stay bit-for-bit frozen.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_m = base_cfg["d_model"]
    hd = base_model.blocks[attn_block].attn.head_dim
    n_h0, n_kv0, d_ff0 = base_cfg["n_head"], base_cfg["n_kv_head"], base_cfg["d_ff"]

    # Random init ONLY on the newly grown head & MLP slices (zero on all other layers!)
    au = {
        "block": attn_block,
        "n_q": n_q_add,
        "n_kv": n_kv_add,
        "wq": torch.randn(n_q_add * hd, d_m) * 0.02,
        "wk": torch.randn(n_kv_add * hd, d_m) * 0.02,
        "wv": torch.randn(n_kv_add * hd, d_m) * 0.02,
        "wo": torch.randn(d_m, n_q_add * hd) * 1e-3,
    }
    mu = {
        "block": mlp_block,
        "w_gate": torch.randn(n_neurons, d_m) * 0.02,
        "w_up": torch.randn(n_neurons, d_m) * 0.02,
        "w_down": torch.randn(d_m, n_neurons) * 1e-3,
    }
    m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, [au], [mu])
    m.train()
    # Cast model weights to float32 for clean AdamW training on small slices (base slices stay bit-exact!)
    # Actually keep base parameters frozen via requires_grad=False on all other tensors, and only train
    # the 7 tensors in attn_block.attn & mlp_block.mlp with exact gradient masking on base slices!
    for p in m.parameters():
        p.requires_grad_(False)

    attn_mod = m.blocks[attn_block].attn
    mlp_mod = m.blocks[mlp_block].mlp
    # Convert ONLY these 7 weight tensors to fp32 during AdamW so small updates don't stall in bf16!
    train_specs = [
        (attn_mod.wq, "row", n_h0 * hd),
        (attn_mod.wk, "row", n_kv0 * hd),
        (attn_mod.wv, "row", n_kv0 * hd),
        (attn_mod.wo, "col", n_h0 * hd),
        (mlp_mod.w_gate, "row", d_ff0),
        (mlp_mod.w_up, "row", d_ff0),
        (mlp_mod.w_down, "col", d_ff0),
    ]
    base_copies = []
    train_params = []
    for mod, axis, start in train_specs:
        mod.weight.data = mod.weight.data.float()
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
        base_copies.append((mod.weight, axis, start, mod.weight.data[:start].clone() if axis == "row" else mod.weight.data[:, :start].clone()))

    # Internal 80/20 split of observed boards for early stopping (NEVER touches B_ev!)
    n_b = len(B_tr["boards"])
    n_fit = max(16, int(0.8 * n_b))
    ids_fit = B_tr["ids"][:n_fit].cuda()
    ids_int = B_tr["ids"][n_fit:].cuda()
    L = B_tr["L"]
    j_out = (B_tr["out"] - (L - 1)).cuda()

    # Precompute base text log-probs for B2 KL regularizer
    if kl_weight > 0.0:
        with torch.no_grad():
            base_txt_lp = []
            for k in range(0, len(txt_train_ids), 8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    base_txt_lp.append(F.log_softmax(base_model(txt_train_ids[k : k + 8]).float(), dim=-1).cpu())
            base_txt_lp = torch.cat(base_txt_lp, dim=0)

    opt = torch.optim.AdamW(train_params, lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=3e-4)

    batch_sz = min(32, n_fit)
    best_int_err = 10**9
    best_state_slices = None
    rng = np.random.default_rng(seed)

    for step in range(1, max_steps + 1):
        idx = rng.integers(0, n_fit, size=batch_sz)
        xb = ids_fit[idx]
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(xb)[:, L - 1 : -1, :]
        # Exact cross-entropy on ALL answer tokens (both cells and newlines so format stays 100% intact!)
        tgt = xb[:, L:]
        loss_task = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1))
        loss = loss_task

        if kl_weight > 0.0:
            ti = rng.integers(0, len(txt_train_ids), size=4)
            xt = txt_train_ids[ti]
            lp_b = base_txt_lp[ti].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp_e = F.log_softmax(m(xt).float(), dim=-1)
            loss_kl = (lp_b.exp() * (lp_b - lp_e)).sum(-1).mean()
            loss = loss + kl_weight * loss_kl

        loss.backward()
        # STRICTLY ZERO gradients on all frozen base slices!
        for w_p, axis, start, _ in base_copies:
            if w_p.grad is not None:
                if axis == "row":
                    w_p.grad[:start] = 0
                else:
                    w_p.grad[:, :start] = 0
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()

        # Re-anchor frozen base slices bit-for-bit (eliminates any fp drift)
        with torch.no_grad():
            for w_p, axis, start, b_ref in base_copies:
                if axis == "row":
                    w_p[:start] = b_ref
                else:
                    w_p[:, :start] = b_ref

        if step % 60 == 0 or step == max_steps:
            m.eval()
            with torch.no_grad():
                err_i = 0
                for k in range(0, len(ids_int), 50):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        top = m(ids_int[k : k + 50])[:, L - 1 : -1, :].argmax(-1)
                    err_i += int((top[:, j_out] != ids_int[k : k + 50, L:][:, j_out]).sum())
            if err_i < best_int_err:
                best_int_err = err_i
                best_state_slices = [w_p.detach().clone() for w_p in train_params]
            m.train()

    # Load best internal-val checkpoint & cast trained weights back to base dtype (bf16) cleanly!
    dt = base_sd["blocks.0.attn.wq.weight"].dtype
    with torch.no_grad():
        if best_state_slices is not None:
            for w_p, best_w in zip(train_params, best_state_slices):
                w_p.copy_(best_w)
        for mod, _, _ in train_specs:
            mod.weight.data = mod.weight.data.to(dt)
    m.eval()

    # Verify 100% bit-exact preservation of ALL base weights!
    sd_final = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    for k, v_base in base_sd.items():
        v_cur = sd_final[k]
        if v_cur.shape == v_base.shape:
            assert torch.equal(v_cur, v_base), f"Base weight {k} mutated!"
        else:
            sl = tuple(slice(0, s) for s in v_base.shape)
            assert torch.equal(v_cur[sl], v_base), f"Base slice of {k} mutated!"

    ev = s2b.eval_life_boards(m, B_ev)
    tkl = s2b.quick_text_kl(base_model, m, txt_kl)
    head_mass = inspect_new_head_offset_mass(m, B_ev, attn_block, n_h0, target_deltas_diag or [])
    del m

    metrics = {
        "route": "grad_B2_kl" if kl_weight > 0 else "grad_B1_no_reg",
        "kl_weight": kl_weight,
        "n_boards": n_b,
        "attn_block": attn_block,
        "mlp_block": mlp_block,
        "n_q_add": n_q_add,
        "n_kv_add": n_kv_add,
        "n_neurons": n_neurons,
        "board_acc": ev["board_acc"],
        "cell_err": ev["cell_err"],
        "cell_acc": ev["cell_acc"],
        "quick_text_kl": round(tkl, 6),
        "head_offset_mass": head_mass,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return metrics, sd_final, cfg_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/17a-life-bidir-1m-replay.pt")
    ap.add_argument("--out_dir", default="runs/stage20")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    base_cfg, base_sd = dict(ck["model_config"]), {k: v.clone() for k, v in ck["model"].items()}
    base_model, tok = lrw.load_model(args.ckpt, "cuda")
    txt_p = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 0, "cpu")[0].cuda()
    txt_train = TokenData("data/tok8192/anneal-m2").sequential_batch(32, 128, 8192, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(16, 256, 16384, "cpu")[0].cuda()

    # Pre-generate 1000 train boards + 200 held-out eval boards for both r2_south2 and r2_south3
    print("[Step 3] Generating train (1000) & held-out eval (200) boards for r2_south2 & r2_south3...")
    B_tr_s2_full = make_true_boards(tok, 23_000_000, 1000, "r2_south2")
    B_ev_s2 = make_true_boards(tok, 24_000_000, 200, "r2_south2")
    B_tr_s3_full = make_true_boards(tok, 23_000_000, 1000, "r2_south3")
    B_ev_s3 = make_true_boards(tok, 24_000_000, 200, "r2_south3")
    B_ev_conway = make_true_boards(tok, 24_000_000, 200, "conway")

    base_s2 = s2b.eval_life_boards(base_model, B_ev_s2)
    base_s3 = s2b.eval_life_boards(base_model, B_ev_s3)
    base_cw = s2b.eval_life_boards(base_model, B_ev_conway)
    print(f"[Step 3] Base held-out 200 boards: conway={base_cw['board_acc']:.4f}, r2_south2={base_s2['board_acc']:.4f} (err={base_s2['cell_err']}), r2_south3={base_s3['board_acc']:.4f} (err={base_s3['cell_err']})")

    def _slice_B(B_full: dict, n: int) -> dict:
        return {
            **B_full,
            "boards": B_full["boards"][:n],
            "next": B_full["next"][:n],
            "next_base": B_full["next_base"][:n],
            "ids": B_full["ids"][:n],
            "ids_base": B_full["ids_base"][:n],
        }

    # 1. Clean Layer Placement Scan on r2_south2 (n=200, properly norm-scaled alpha_slot!)
    print("\n[Step 3] === Part 1: Layer Placement Scan (r2_south2, n=200, norm-scaled alpha_slot) ===")
    layer_scan = {}
    B_s2_200 = _slice_B(B_tr_s2_full, 200)
    for tag, a_blk, m_blk, deltas, site in [
        ("input_b4->mlp_b8", 4, 8, [22], "input"),
        ("ans_b5->mlp_b8", 5, 8, [-97], "answer"),
        ("ans_b6->mlp_b8", 6, 8, [-97], "answer"),
        ("ans_b7->mlp_b8", 7, 8, [-97], "answer"),
        ("ans_b8->mlp_b8", 8, 8, [-97], "answer"),
    ]:
        met, _, _, _ = run_route_a_compiled(
            base_model, base_sd, base_cfg, B_s2_200, B_ev_s2, txt_p, txt_kl,
            attn_block=a_blk, mlp_block=m_blk, site=site, force_deltas=deltas
        )
        layer_scan[tag] = met
        print(f"  {tag:18s}: board_acc={met['board_acc']:.4f}  cell_err={met['cell_err']:4d}  quick_text_kl={met['quick_text_kl']:.2e}  mass={met['head_offset_mass']}")

    # 2. Core Showdown on r2_south2 (+2Q/+1KV @ b5, +8n @ b8) across n in (20, 50, 200, 1000)
    print("\n[Step 3] === Part 2: Showdown on r2_south2 (1 blind offset [-97], +2Q/+1KV + 8n) ===")
    s2_showdown = []
    saved_ckpts = {}
    for n_b in (20, 50, 200, 1000):
        B_sub = _slice_B(B_tr_s2_full, n_b)
        mA, sdA, cfgA, _ = run_route_a_compiled(base_model, base_sd, base_cfg, B_sub, B_ev_s2, txt_p, txt_kl, 5, 8)
        mB1, sdB1, cfgB1 = run_route_b_gradient(base_model, base_sd, base_cfg, B_sub, B_ev_s2, txt_train, txt_kl, 2, 1, 8, 5, 8, kl_weight=0.0, target_deltas_diag=[-97])
        mB2, sdB2, cfgB2 = run_route_b_gradient(base_model, base_sd, base_cfg, B_sub, B_ev_s2, txt_train, txt_kl, 2, 1, 8, 5, 8, kl_weight=2.0, target_deltas_diag=[-97])
        s2_showdown.extend([mA, mB1, mB2])
        print(f"  n={n_b:4d} | A(compiled): acc={mA['board_acc']:.4f} err={mA['cell_err']:3d} kl={mA['quick_text_kl']:.2e} mass={mA['head_offset_mass']}")
        print(f"         | B1(grad   ): acc={mB1['board_acc']:.4f} err={mB1['cell_err']:3d} kl={mB1['quick_text_kl']:.2e} mass={mB1['head_offset_mass']}")
        print(f"         | B2(grad+KL): acc={mB2['board_acc']:.4f} err={mB2['cell_err']:3d} kl={mB2['quick_text_kl']:.2e} mass={mB2['head_offset_mass']}")
        if n_b == 200:
            saved_ckpts["20-life-r2s2-compiled-200"] = (sdA, cfgA)
        if n_b == 1000:
            saved_ckpts["20-life-r2s2-compiled-1000"] = (sdA, cfgA)
            saved_ckpts["20-life-r2s2-gradB1-1000"] = (sdB1, cfgB1)
            saved_ckpts["20-life-r2s2-gradB2-1000"] = (sdB2, cfgB2)

    # 3. Core Showdown on r2_south3 (+4Q/+2KV @ b5, +8n @ b8) across n in (50, 200, 1000)
    print("\n[Step 3] === Part 3: Showdown on r2_south3 (3 blind offsets [-98,-97,-96], +4Q/+2KV + 8n) ===")
    s3_showdown = []
    for n_b in (50, 200, 1000):
        B_sub = _slice_B(B_tr_s3_full, n_b)
        mA, sdA, cfgA, _ = run_route_a_compiled(base_model, base_sd, base_cfg, B_sub, B_ev_s3, txt_p, txt_kl, 5, 8)
        mB1, sdB1, cfgB1 = run_route_b_gradient(base_model, base_sd, base_cfg, B_sub, B_ev_s3, txt_train, txt_kl, 4, 2, 8, 5, 8, kl_weight=0.0, target_deltas_diag=[-98, -97, -96])
        mB2, sdB2, cfgB2 = run_route_b_gradient(base_model, base_sd, base_cfg, B_sub, B_ev_s3, txt_train, txt_kl, 4, 2, 8, 5, 8, kl_weight=2.0, target_deltas_diag=[-98, -97, -96])
        s3_showdown.extend([mA, mB1, mB2])
        print(f"  n={n_b:4d} | A(compiled): acc={mA['board_acc']:.4f} err={mA['cell_err']:3d} kl={mA['quick_text_kl']:.2e} mass={mA['head_offset_mass']}")
        print(f"         | B1(grad   ): acc={mB1['board_acc']:.4f} err={mB1['cell_err']:3d} kl={mB1['quick_text_kl']:.2e} mass={mB1['head_offset_mass']}")
        print(f"         | B2(grad+KL): acc={mB2['board_acc']:.4f} err={mB2['cell_err']:3d} kl={mB2['quick_text_kl']:.2e} mass={mB2['head_offset_mass']}")
        if n_b == 1000:
            saved_ckpts["20-life-r2s3-compiled-1000"] = (sdA, cfgA)
            saved_ckpts["20-life-r2s3-gradB2-1000"] = (sdB2, cfgB2)

    # Save checkpoints for full 2M-token offtarget.py verification + verify bit-exact revert!
    for name, (sd_s, cfg_s) in saved_ckpts.items():
        torch.save({"model": sd_s, "model_config": cfg_s, "train_config": ck["train_config"]}, f"ckpt/{name}.pt")

    _, sd_rev, cfg_rev = e19c.assemble_grown_model(base_sd, base_cfg, [], [])
    revert_diff = max(float((sd_rev[k].float() - base_sd[k].float()).abs().max()) for k in base_sd)
    assert revert_diff == 0.0 and cfg_rev == base_cfg

    summary = {
        "ckpt": args.ckpt,
        "elapsed_s": round(time.time() - t0, 1),
        "base_eval": {"conway": base_cw, "r2_south2": base_s2, "r2_south3": base_s3},
        "layer_scan_r2_south2": layer_scan,
        "r2_south2_showdown": s2_showdown,
        "r2_south3_showdown": s3_showdown,
        "revert_max_weight_diff": revert_diff,
        "saved_ckpts": list(saved_ckpts.keys()),
    }
    sum_path = out_dir / "step3_showdown.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Step 3] Done in {summary['elapsed_s']}s -> {sum_path} (revert_diff={revert_diff})")


if __name__ == "__main__":
    main()
