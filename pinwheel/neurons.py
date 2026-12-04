"""Task-specific FFN neurons, after Leng & Xiong (2024), "Towards Understanding Multi-Task Learning (Generalization)
of LLMs via Detecting and Exploring Task-Specific Neurons".

A neuron is one channel of a layer's SwiGLU intermediate activation (silu(x W_gate) * (x W_up), the input of W_down):
d_ff per layer. The paper's relevance (Eq. 2) is |ΔL|, the change of the task's loss L (here the mean over its target
tokens) when the neuron is zeroed on the task's data: `exact_relevance` computes it for every neuron. Their Eq. 3
approximates it to first order (Taylor), ΔL ≈ -dL/dω · ω summed over the tokens, assuming the higher-order terms
vanish: `attribution` gives dL/dω · ω, the derivative of L with respect to a scale on the neuron's output at 1. That
assumption fails on a few neurons that matter most: in 10e one layer-2 neuron has attribution -0.0045 (zeroing it
would help) while zeroing it costs +0.38 nats on language; the loss is flat near scale 1 and steep near 0. A task's
neurons are the top k% by relevance over the whole model (the paper uses k = 10 and does not say whether per layer or
global).
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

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


@torch.no_grad()
def exact_relevance(model, batches, chunk=32):
    """ΔL (n_layer, d_ff) of zeroing each neuron alone, in fp32: the mean loss over all target tokens with that neuron
    zeroed minus without. One forward caches every layer's neurons and output; zeroing neuron j of layer l subtracts
    ω_j · W_down[:, j] from that output (W_down has no bias), and only the layers after l run again, `chunk` neurons
    at a time, each in its own copy of the batch."""
    assert model.side is None and model.pos_emb is None and [b for b, _ in model.order] == list(range(len(model.blocks)))
    assert all(loop is None for _, loop in model.order)
    n_layer, d_ff = len(model.blocks), model.blocks[0].mlp.w_down.in_features
    dev = model.tok_emb.weight.device
    out = torch.zeros(n_layer, d_ff, dtype=torch.float64)
    n = 0

    def loss_rows(h, y, R):
        """Summed target-token loss of each of R copies, from the final residual stream h (R * B, T, D)."""
        keep = y != -100
        h = model.norm(h).view(R, *y.shape, -1)
        return torch.stack([F.cross_entropy(F.linear(h[r][keep], model.tok_emb.weight).float(), y[keep],
                                            reduction="sum").double() for r in range(R)])

    for x, y in batches:
        B, T = x.shape
        cos, sin = model.cos[:T], model.sin[:T]
        h, acts, outs = model.tok_emb(x), [], []
        for block in model.blocks:
            got = {}
            hook = block.mlp.w_down.register_forward_pre_hook(lambda m, args: got.update(w=args[0]))
            try:
                h = block(h, cos, sin)
            finally:
                hook.remove()
            acts.append(got["w"])
            outs.append(h)
        base = loss_rows(h, y, 1)[0]
        for layer in range(n_layer):
            W = model.blocks[layer].mlp.w_down.weight  # (D, d_ff)
            for j0 in range(0, d_ff, chunk):
                js = slice(j0, min(j0 + chunk, d_ff))
                R = js.stop - js.start
                h = (outs[layer][None] - torch.einsum("btr,dr->rbtd", acts[layer][..., js], W[:, js])).flatten(0, 1)
                for block in model.blocks[layer + 1 :]:
                    h = block(h, cos, sin)
                out[layer, js] += (loss_rows(h, y, R) - base).cpu()
        n += int((y != -100).sum())
    return out / n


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


def random_like(mask, seed, *, per_layer=False):
    """Sample as many neurons as the mask, matching either the global count or every layer's count."""
    g = torch.Generator().manual_seed(seed)
    if per_layer:
        return torch.stack([row[torch.randperm(row.numel(), generator=g)] for row in mask])
    flat = torch.zeros(mask.numel(), dtype=torch.bool)
    flat[torch.randperm(mask.numel(), generator=g)[: int(mask.sum())]] = True
    return flat.view_as(mask)


def jaccard(a, b):
    """|a & b| / |a | b| of two neuron masks (the paper's overlap, Eq. 13)."""
    return (a & b).sum().item() / max(1, (a | b).sum().item())
