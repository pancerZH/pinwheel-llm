"""Fisher / Taylor sensitivity of the parameters per task, and the pruning checks of the capacity maps (stage 8 on):
which parameters each task leans on, I = E[(g * w)^2], and what zeroing them does to every task.

With micro_batch 1 the squares are of per-example gradients (empirical Fisher). A task at near-zero loss has
near-zero gradients, so its map is the least reliable; pruning and exact match are what check it.
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from pinwheel.data import TokenData
from pinwheel.model import GPTConfig
from pinwheel.sft import answer_nll, collate

GAMES = {"tiles": "2048", "cube": "Cube", "mines": "Mines", "othello": "Othello"}
DEV_SETS = {"tiles": "tiles-dev-after", "cube": "cube8-dev", "mines": "mines-dev", "othello": "othello-canon-dev"}
TRAIN_SETS = {"tiles": "tiles-train-fresh-after", "cube": "cube8-train-300k", "mines": "mines-train-160k",
              "othello": "othello-canon-train-60k"}
LABELS = {"lang": "Lang", **GAMES}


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


def sft_sensitivity(model, examples, n_items: int, micro_batch: int, pad: int, device: str, grads=None):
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


def lang_sensitivity(model, data_dir: str, n_seqs: int, seq_len: int, micro_batch: int, device: str, grads=None,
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


@torch.no_grad()
def eval_losses(model, lang_batches, sft_map: dict[str, list], pad: int, micro_batch: int, device: str):
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    ll = 0.0
    for x, y in lang_batches:
        with autocast:
            ll += model(x, y).item()
    out = {"lang": ll / len(lang_batches)}
    for name, ex in sft_map.items():
        out[name], out[f"{name}_em"] = sft_eval(model, ex, pad, micro_batch, device)
    return out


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
