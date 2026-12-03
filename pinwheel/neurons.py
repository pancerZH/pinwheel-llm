"""Task-specific FFN neurons, after Leng & Xiong (2024), "Towards Understanding Multi-Task Learning (Generalization)
of LLMs via Detecting and Exploring Task-Specific Neurons".

A neuron is one channel of a layer's SwiGLU intermediate activation (silu(x W_gate) * (x W_up), the input of W_down):
d_ff per layer. Its attribution to a task is the sum over the task's tokens of dL/dω · ω, with L the mean loss over
the task's target tokens: the first-order (Taylor) estimate of how much L changes when the neuron is zeroed on that
data (their Eq. 3; Eq. 2 is the exact change, `ablation_delta`). It is computed as the derivative of L with respect to
a scale on the neuron's output at 1, which is that sum exactly. Relevance is its absolute value; a task's neurons are
the top k% by relevance over the whole model (the paper uses k = 10 and does not say whether per layer or global).
"""

from contextlib import contextmanager

import torch

from pinwheel.sft import answer_nll


@contextmanager
def scaled(model, scales):
    """Multiply each layer's neurons by scales[l] (d_ff,) while inside the context."""
    hooks = [block.mlp.w_down.register_forward_pre_hook(lambda m, args, s=s: (args[0] * s.to(args[0]),))
             for block, s in zip(model.blocks, scales)]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def deactivate(model, mask):
    """Zero the neurons in mask (n_layer, d_ff) bool, as in the paper's deactivation experiments."""
    return scaled(model, (~mask).float())


def mean_loss(model, batches, autocast=None):
    """Mean cross-entropy over the target tokens (y != -100) of (x, y) batches, and how many tokens."""
    total, n = 0.0, 0
    with torch.no_grad(), autocast or torch.autocast("cpu", enabled=False):
        for x, y in batches:
            total += answer_nll(model, x, y).item()
            n += int((y != -100).sum())
    return total / n, n


def attribution(model, batches, autocast=None):
    """Signed attribution (n_layer, d_ff): the sum over all target tokens of dL/dω · ω, L the mean loss."""
    dev = model.tok_emb.weight.device
    scales = [torch.ones(b.mlp.w_down.in_features, device=dev, requires_grad=True) for b in model.blocks]
    grad = torch.zeros(len(scales), scales[0].numel(), dtype=torch.float64)
    n = 0
    needs = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        with scaled(model, scales):
            for x, y in batches:
                with autocast or torch.autocast("cpu", enabled=False):
                    nll = answer_nll(model, x, y)
                g = torch.autograd.grad(nll, scales)
                grad += torch.stack(g).double().cpu()
                n += int((y != -100).sum())
    finally:
        for p, r in zip(model.parameters(), needs):
            p.requires_grad_(r)
    return grad / n


def ablation_delta(model, batches, mask, autocast=None):
    """Exact change of the mean loss when the neurons in mask are zeroed (the paper's Eq. 2)."""
    base, _ = mean_loss(model, batches, autocast)
    with deactivate(model, mask):
        return mean_loss(model, batches, autocast)[0] - base


def top_fraction(scores, frac):
    """Bool mask of the top `frac` of all neurons by score (ties broken by position)."""
    flat = scores.flatten()
    k = round(frac * flat.numel())
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask[torch.argsort(flat, descending=True, stable=True)[:k]] = True
    return mask.view_as(scores)


def random_like(mask, seed):
    """A mask with as many neurons as `mask`, chosen at random over the whole model."""
    flat = torch.zeros(mask.numel(), dtype=torch.bool)
    flat[torch.randperm(mask.numel(), generator=torch.Generator().manual_seed(seed))[: int(mask.sum())]] = True
    return flat.view_as(mask)


def jaccard(a, b):
    """|a & b| / |a | b| of two neuron masks (the paper's overlap, Eq. 13)."""
    return (a & b).sum().item() / max(1, (a | b).sum().item())
