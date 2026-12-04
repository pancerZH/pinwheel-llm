"""Quantify how a multi-task 50M checkpoint shares capacity across language, 2048, and CFOP cube (stage 8).

Implements two complementary, zero-retraining measurements:
  1. First-order Taylor / Fisher sensitivity Venn diagram (I = E[(g * w)^2]) across:
     - All transformer block parameters (45.5M) and full model (50.7M)
     - Structural units: 100 attention heads + 17,280 SwiGLU MLP neurons (plus per-layer breakdown)
     - Live pruning verification: actually zeroes the "unused" region (and task-exclusive regions) and re-measures
       all three dev losses and the SFT tasks' teacher-forced exact match, on held-out games and text, alongside three same-size random controls.
     With the default --fisher_batch 1 the squares are of per-example gradients (empirical Fisher). Caveat: a task at
     near-zero loss (cube ~3e-5) has near-zero first-order gradients, so its map is the least reliable; the pruning
     control and exact match are what check it.
  2. Scaling-law equivalent capacity cost (opportunity cost on language): an UPPER BOUND that counts every bit of
     language val_bpb rise against M2 (1.014) as lost parameters, though most of the 2-task rise is a one-off SFT
     optimisation tax (8b 2x2 factorial); only differences between rows are meaningful. Uses pinwheel-llm's own 5M-50M FineWeb-Edu scaling law (stage 1: BPB ~ N^-0.1024 joint, ~ N^-0.061
     pure-param after subtracting stage 2's data slope).

    uv run python scripts/capacity_map.py ckpt/8b-tri-small-w1.pt --val_bpb 1.12
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import load_set
from pinwheel.sft import answer_nll, collate, encode
from pinwheel.tokenizer import load_tokenizer


def load_ckpt(path: str, device: str):
    ck = torch.load(path, map_location=device, weights_only=True)
    mcfg = GPTConfig(**ck["model_config"])
    model = GPT(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, mcfg, tok


def split_game_examples(items, n_fit, n_eval=256):
    """Sample decisions from disjoint games, including multi-part cube stage IDs."""
    games = sorted({row["id"].split("-", 1)[0] for row in items})
    if len(games) < 2:
        raise ValueError("pruning validation needs at least two distinct games")
    rng = random.Random(0)
    rng.shuffle(games)
    eval_games = set(games[:max(1, len(games) // 3)])
    fit, held_out = [], []
    for row in items:
        group = held_out if row["id"].split("-", 1)[0] in eval_games else fit
        group.append(row)
    return rng.sample(fit, min(n_fit, len(fit))), rng.sample(held_out, min(n_eval, len(held_out)))


def pruning_language_batches(data_dir, n_fit, seq_len, device):
    data = TokenData(data_dir)
    batches = data.val_batches(8, seq_len, 64 * seq_len, device, start_token=n_fit * seq_len + 1)
    held_out = [(x, y) for x, y, _ in batches]
    if not held_out:
        raise ValueError("no held-out language windows after the Fisher sample")
    return held_out


def _add_grads(model, grads, k):
    """Sum each parameter's gradient into grads[k % 2]: gradients of even and odd batches kept apart."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.grad is not None:
                acc = grads[k % 2]
                if name not in acc:
                    acc[name] = torch.zeros_like(p, dtype=torch.float32)
                acc[name].add_(p.grad.float())


def _sft_sensitivity(model, examples, n_items: int, micro_batch: int, pad: int, device: str, grads=None):
    """Accumulate mean (g * w)^2 over batches for an SFT task, and return (scores_dict, mean_loss).

    grads: optional pair of dicts, filled with the summed gradients of even and odd batches (see _add_grads)."""
    n_items = min(n_items, len(examples))
    rows = list(range(n_items))
    scores = {name: torch.zeros_like(p, dtype=torch.float32) for name, p in model.named_parameters()}
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)

    total_nll = 0.0
    total_toks = 0
    n_batches = 0
    for k in range(0, n_items, micro_batch):
        chunk = rows[k : k + micro_batch]
        x, y = collate(examples, chunk, pad, device)
        n_ans = int((y != -100).sum().item())
        model.zero_grad(set_to_none=True)
        with autocast:
            nll = answer_nll(model, x, y)
            loss = nll / n_ans
        loss.backward()
        total_nll += nll.item()
        total_toks += n_ans
        if grads is not None:
            _add_grads(model, grads, n_batches)
        n_batches += 1
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.grad is not None:
                    gw = p.grad.float() * p.detach().float()
                    scores[name].add_(gw * gw)

    for name in scores:
        scores[name].div_(n_batches)
    model.zero_grad(set_to_none=True)
    return scores, total_nll / total_toks


def _lang_sensitivity(model, data_dir: str, n_seqs: int, seq_len: int, micro_batch: int, device: str, grads=None,
                      start_token: int = 0):
    """Accumulate mean (g * w)^2 over FineWeb-Edu val.bin windows, and return (scores_dict, mean_loss)."""
    td = TokenData(data_dir)
    scores = {name: torch.zeros_like(p, dtype=torch.float32) for name, p in model.named_parameters()}
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)

    total_loss = 0.0
    n_batches = 0
    for x, y, _ in td.val_batches(micro_batch, seq_len, n_seqs * seq_len, device, start_token=start_token):
        model.zero_grad(set_to_none=True)
        with autocast:
            loss = model(x, y)
        loss.backward()
        total_loss += loss.item()
        if grads is not None:
            _add_grads(model, grads, n_batches)
        n_batches += 1
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.grad is not None:
                    gw = p.grad.float() * p.detach().float()
                    scores[name].add_(gw * gw)

    for name in scores:
        scores[name].div_(n_batches)
    model.zero_grad(set_to_none=True)
    return scores, total_loss / n_batches


@torch.no_grad()
def eval_three_losses(model, lang_batches, tiles_ex, cube_ex, pad: int, micro_batch: int, device: str):
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    # Language
    ll = 0.0
    for x, y in lang_batches:
        with autocast:
            ll += model(x, y).item()
    ll /= len(lang_batches)

    out = {"lang": ll}
    for name, ex in (("tiles", tiles_ex), ("cube", cube_ex)):
        out[name], out[f"{name}_em"] = sft_eval(model, ex, pad, micro_batch, device)
    return out


@torch.no_grad()
def sft_eval(model, ex, pad: int, micro_batch: int, device: str) -> tuple[float, float]:
    """Mean answer-token loss, and teacher-forced exact match (the share of items whose every answer token is the
    argmax): a loss near 0 (cube) moves a lot under any perturbation, so exact match is the comparable number."""
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    tot, n, hit = 0.0, 0, 0
    for k in range(0, len(ex), micro_batch):
        x, y = collate(ex, list(range(k, min(k + micro_batch, len(ex)))), pad, device)
        keep = y != -100
        with autocast:
            logits = F.linear(model.hidden(x)[keep], model.tok_emb.weight).float()
        tot += F.cross_entropy(logits, y[keep], reduction="sum").item()
        n += int(keep.sum())
        bad = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        bad[keep.nonzero()[:, 0][logits.argmax(-1) != y[keep]]] = True
        hit += int((~bad).sum())
    return tot / n, hit / len(ex)


def random_mask_like(mask: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A uniformly random mask with as many True entries as `mask` (the pruning control)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(mask)
    out[torch.randperm(mask.numel(), generator=g)[: int(mask.sum())].to(mask.device)] = True
    return out


def evaluate_random_controls(mask, evaluate):
    controls = [evaluate(random_mask_like(mask, seed=seed)) for seed in range(3)]
    means = {key: sum(c[key] for c in controls) / len(controls) for key in controls[0]}
    return controls, means


def top_energy_mask(vec: torch.Tensor, frac: float) -> torch.Tensor:
    """Boolean mask of the smallest set of elements whose sum reaches `frac` of total energy."""
    total = vec.sum().item()
    if total <= 0:
        return torch.zeros_like(vec, dtype=torch.bool)
    vals, idx = torch.sort(vec, descending=True)
    csum = torch.cumsum(vals, dim=0)
    k = int(torch.searchsorted(csum, torch.tensor(frac * total, device=vec.device)).item()) + 1
    k = min(k, vec.numel())
    mask = torch.zeros_like(vec, dtype=torch.bool)
    mask[idx[:k]] = True
    return mask


def venn_stats(m_l: torch.Tensor, m_t: torch.Tensor, m_c: torch.Tensor) -> dict:
    n = m_l.numel()
    pct = lambda m: 100.0 * m.sum().item() / n
    return {
        "total_units": n,
        "marginal": {"lang": pct(m_l), "tiles": pct(m_t), "cube": pct(m_c)},
        "regions": {
            "lang_only": pct(m_l & ~m_t & ~m_c),
            "tiles_only": pct(~m_l & m_t & ~m_c),
            "cube_only": pct(~m_l & ~m_t & m_c),
            "lang_tiles": pct(m_l & m_t & ~m_c),
            "lang_cube": pct(m_l & ~m_t & m_c),
            "tiles_cube": pct(~m_l & m_t & m_c),
            "all_three": pct(m_l & m_t & m_c),
            "unused": pct(~m_l & ~m_t & ~m_c),
        },
        "jaccard": {
            "lang_tiles": (m_l & m_t).sum().item() / max(1, (m_l | m_t).sum().item()),
            "lang_cube": (m_l & m_c).sum().item() / max(1, (m_l | m_c).sum().item()),
            "tiles_cube": (m_t & m_c).sum().item() / max(1, (m_t | m_c).sum().item()),
        },
    }


def extract_unit_scores(scores: dict[str, torch.Tensor], mcfg: GPTConfig):
    """Aggregate parameter sensitivities into (100 attention heads, 17280 MLP neurons, 10 layers)."""
    hd = mcfg.d_model // mcfg.n_head
    head_vecs = []
    mlp_vecs = []
    layer_totals = []
    for l in range(mcfg.n_layer):
        p = f"blocks.{l}."
        # Attention head score: wq rows + wo cols per head (k/v are GQA-shared, skip or split evenly)
        wq = scores[p + "attn.wq.weight"].view(mcfg.n_head, hd, mcfg.d_model).sum(dim=(1, 2))
        wo = scores[p + "attn.wo.weight"].view(mcfg.d_model, mcfg.n_head, hd).sum(dim=(0, 2))
        head_vecs.append(wq + wo)

        # SwiGLU neuron score: w_gate rows + w_up rows + w_down cols
        wg = scores[p + "mlp.w_gate.weight"].sum(dim=1)
        wu = scores[p + "mlp.w_up.weight"].sum(dim=1)
        wd = scores[p + "mlp.w_down.weight"].sum(dim=0)
        mlp_vecs.append(wg + wu + wd)

        ltot = sum(v.sum().item() for k, v in scores.items() if k.startswith(p))
        layer_totals.append(ltot)

    return torch.cat(head_vecs), torch.cat(mlp_vecs), layer_totals


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def scaling_law_cost(bpb_base: float, bpb_two: float | None, bpb_tri: float):
    """Translate language BPB increase into equivalent parameter fraction via stage 1-2 scaling slopes."""
    # Stage 1 (5M-50M, D ~ N): BPB ~ N^-0.1024; Stage 2 data slope (1B-4B): alpha_D ~ 0.041 -> pure-param alpha_N ~ 0.061
    out = {}
    for label, alpha in (("upper_bound_joint_ND_alpha_0.1024", 0.1024), ("upper_bound_pure_N_alpha_0.061", 0.061)):
        rec = {}
        if bpb_two is not None:
            keep2 = (bpb_two / bpb_base) ** (-1.0 / alpha)
            rec["two_task_lang_equiv_pct"] = 100.0 * keep2
            rec["two_task_cost_pct"] = 100.0 * (1.0 - keep2)
        keep3 = (bpb_tri / bpb_base) ** (-1.0 / alpha)
        rec["tri_task_lang_equiv_pct"] = 100.0 * keep3
        rec["tri_task_cost_pct"] = 100.0 * (1.0 - keep3)
        if bpb_two is not None:
            rec["extra_cube_cost_pct"] = rec["tri_task_cost_pct"] - rec["two_task_cost_pct"]
        out[label] = rec
    return out


def print_venn(title: str, stats: dict):
    m = stats["marginal"]
    r = stats["regions"]
    j = stats["jaccard"]
    print(f"\n--- {title} (N={stats['total_units']:,}) ---")
    print(f"  Marginal active : Lang {m['lang']:5.1f}% | 2048 {m['tiles']:5.1f}% | Cube {m['cube']:5.1f}%")
    print(
        f"  Exclusive       : Lang-only {r['lang_only']:5.1f}% | 2048-only {r['tiles_only']:5.1f}% | Cube-only {r['cube_only']:5.1f}%"
    )
    print(
        f"  Shared          : L∩T {r['lang_tiles']:5.1f}% | L∩C {r['lang_cube']:5.1f}% | T∩C {r['tiles_cube']:5.1f}% | All-3 {r['all_three']:5.1f}%"
    )
    print(f"  Unused (outside): {r['unused']:5.1f}%  (sum = {sum(r.values()):.1f}%)")
    print(f"  Jaccard overlap : L-T {j['lang_tiles']:.3f} | L-C {j['lang_cube']:.3f} | T-C {j['tiles_cube']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="multi-task checkpoint path")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--tiles_dev", default="tiles-dev-after")
    ap.add_argument("--cube_dev", default="cube8-dev")
    ap.add_argument("--n_sft", type=int, default=512)
    ap.add_argument("--n_lang_seqs", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--fisher_batch", type=int, default=1, help="examples per gradient in the sensitivity pass")
    ap.add_argument("--energy", type=float, default=0.90, help="cumulative Fisher energy threshold for core mask")
    ap.add_argument("--val_bpb", type=float, default=0.0, help="measured language val_bpb of this ckpt")
    ap.add_argument("--base_bpb", type=float, default=1.014, help="M2 base language val_bpb")
    ap.add_argument("--two_bpb", type=float, default=1.100, help="two-task (lang+2048) baseline val_bpb")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="", help="optional JSON output path")
    args = ap.parse_args()

    model, mcfg, tok = load_ckpt(args.ckpt, args.device)
    pad = tok.token_to_id("<|pad|>")
    tiles_fit, tiles_holdout = split_game_examples(load_set(args.tiles_dev), args.n_sft)
    tiles_ex, tiles_eval = encode(tok, tiles_fit), encode(tok, tiles_holdout)
    cube_fit, cube_holdout = split_game_examples(load_set(args.cube_dev), args.n_sft)
    cube_ex, cube_eval = encode(tok, cube_fit), encode(tok, cube_holdout)

    print(f"Computing Taylor/Fisher importance on {args.ckpt} ...")
    s_lang, l_lang = _lang_sensitivity(model, args.lang_dir, args.n_lang_seqs, args.seq_len, args.fisher_batch, args.device)
    s_tiles, l_tiles = _sft_sensitivity(model, tiles_ex, args.n_sft, args.fisher_batch, pad, args.device)
    s_cube, l_cube = _sft_sensitivity(model, cube_ex, args.n_sft, args.fisher_batch, pad, args.device)
    print(f"Baseline dev losses: lang={l_lang:.4f} | tiles={l_tiles:.4f} | cube={l_cube:.5f}")

    # 1. Block-parameter level Venn (all blocks.* weights)
    block_names = [n for n, _ in model.named_parameters() if n.startswith("blocks.")]
    flat = lambda d: torch.cat([d[n].flatten() for n in block_names])
    fl, ft, fc = flat(s_lang), flat(s_tiles), flat(s_cube)
    ml_p = top_energy_mask(fl, args.energy)
    mt_p = top_energy_mask(ft, args.energy)
    mc_p = top_energy_mask(fc, args.energy)
    param_venn = venn_stats(ml_p, mt_p, mc_p)
    print_venn(f"Block parameters @ {int(100*args.energy)}% Fisher energy", param_venn)

    # 2. Structural unit level (Heads + MLP neurons)
    hl, ml_u, lay_l = extract_unit_scores(s_lang, mcfg)
    ht, mt_u, lay_t = extract_unit_scores(s_tiles, mcfg)
    hc, mc_u, lay_c = extract_unit_scores(s_cube, mcfg)

    head_venn = venn_stats(top_energy_mask(hl, args.energy), top_energy_mask(ht, args.energy), top_energy_mask(hc, args.energy))
    mlp_venn = venn_stats(top_energy_mask(ml_u, args.energy), top_energy_mask(mt_u, args.energy), top_energy_mask(mc_u, args.energy))
    print_venn(f"Attention heads @ {int(100*args.energy)}% Fisher energy", head_venn)
    print_venn(f"MLP neurons @ {int(100*args.energy)}% Fisher energy", mlp_venn)

    print("\n--- Cosine similarity of Fisher profiles ---")
    print(f"  Heads  : L-T {cosine_sim(hl, ht):.3f} | L-C {cosine_sim(hl, hc):.3f} | T-C {cosine_sim(ht, hc):.3f}")
    print(f"  MLP    : L-T {cosine_sim(ml_u, mt_u):.3f} | L-C {cosine_sim(ml_u, mc_u):.3f} | T-C {cosine_sim(mt_u, mc_u):.3f}")

    print("\n--- Per-layer Fisher energy share (%) ---")
    sl, st, sc = sum(lay_l), sum(lay_t), sum(lay_c)
    for i in range(mcfg.n_layer):
        print(f"  L{i:02d}: Lang {100*lay_l[i]/sl:5.1f}% | 2048 {100*lay_t[i]/st:5.1f}% | Cube {100*lay_c[i]/sc:5.1f}%")

    # 3. Live pruning verification (zero out unused / task-exclusive block params and re-eval)
    lang_batches = pruning_language_batches(args.lang_dir, args.n_lang_seqs, args.seq_len, args.device)
    orig_state = copy.deepcopy({n: model.state_dict()[n] for n in block_names})
    base_eval = eval_three_losses(model, lang_batches, tiles_eval, cube_eval, pad, args.micro_batch, args.device)

    def zero_and_eval(zero_mask: torch.Tensor):
        offset = 0
        with torch.no_grad():
            for n in block_names:
                p = model.get_parameter(n)
                sz = p.numel()
                p.copy_(orig_state[n])
                p[zero_mask[offset : offset + sz].view_as(p)] = 0.0
                offset += sz
        return eval_three_losses(model, lang_batches, tiles_eval, cube_eval, pad, args.micro_batch, args.device)

    def test_prune(label: str, zero_mask: torch.Tensor):
        res = zero_and_eval(zero_mask)
        controls, mean_control = evaluate_random_controls(zero_mask, zero_and_eval)
        frac = 100.0 * zero_mask.sum().item() / zero_mask.numel()
        d = lambda r, k: r[k] - base_eval[k]
        for tag, r in ((label, res), ("random mean", mean_control)):
            print(
                f"  Zero {tag:12s} ({frac:5.1f}%): dloss lang {d(r, 'lang'):+.3f} | 2048 {d(r, 'tiles'):+.3f} | "
                f"cube {d(r, 'cube'):+.4f} || EM 2048 {100*r['tiles_em']:5.1f}% | cube {100*r['cube_em']:5.1f}%"
            )
        return {"masked": res, "random_control": controls[0], "random_controls": controls, "random_mean": mean_control}

    print(f"\n--- Live pruning verification (base EM 2048 {100*base_eval['tiles_em']:.1f}% | "
          f"cube {100*base_eval['cube_em']:.1f}%) ---")
    prune_results = {
        "base": base_eval,
        "unused": test_prune("unused", ~ml_p & ~mt_p & ~mc_p),
        "cube_only": test_prune("cube_only", ~ml_p & ~mt_p & mc_p),
        "tiles_only": test_prune("tiles_only", ~ml_p & mt_p & ~mc_p),
        "lang_only": test_prune("lang_only", ml_p & ~mt_p & ~mc_p),
    }

    # 4. Scaling-law equivalent parameter cost
    sc_out = None
    if args.val_bpb > 0:
        sc_out = scaling_law_cost(args.base_bpb, args.two_bpb if args.two_bpb > 0 else None, args.val_bpb)
        print(f"\n--- Scaling-law language opportunity cost, UPPER BOUND (base {args.base_bpb} -> two {args.two_bpb} -> "
              f"tri {args.val_bpb}; the 2-task rise is mostly a one-off SFT tax, compare rows only) ---")
        for k, v in sc_out.items():
            print(
                f"  {k}: 2-task cost {v.get('two_task_cost_pct', 0):.1f}% | "
                f"3-task cost {v['tri_task_cost_pct']:.1f}% (extra from cube: {v.get('extra_cube_cost_pct', 0):+.1f}%)"
            )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {
                    "ckpt": args.ckpt,
                    "energy": args.energy,
                    "param_venn": param_venn,
                    "head_venn": head_venn,
                    "mlp_venn": mlp_venn,
                    "prune_results": prune_results,
                    "scaling_law": sc_out,
                },
                indent=2,
            )
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
