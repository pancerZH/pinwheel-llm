"""Hooks on pinwheel's GPT for interpretability: read, set or add to activations inside a `with` block, which removes
its hooks on exit, also on an error.

A site is a place in a layer where an activation (B, T, width) passes:
  resid    the residual stream entering block l (width d_model); l = n_layer: leaving the last block
  z        the heads' outputs, concatenated, entering attn.wo (d_model; head h is channels h * head_dim:(h + 1) * head_dim)
  neurons  the MLP's hidden units (SwiGLU: silu(gate) * up), entering mlp.w_down (d_ff)
resid and z are pinwheel.patching's names for the same places. A hook sees every forward pass run inside its block,
also the extra passes of a two-step answer (Othello's column, then its row): x.size(1) tells the passes apart.

Paths recomputes heads at the last position with keys and values from another run (path patching through attention).
"""

from contextlib import ExitStack, contextmanager
import math

import torch
import torch.nn.functional as F

from pinwheel.model import apply_rope

SITES = ("resid", "z", "neurons")


def _module(model, site, layer):
    """The module at a site and whether the activation is its input (else its output)."""
    if model.cfg.n_loop != 1:
        raise ValueError("looped models reuse blocks; a site would be ambiguous")
    n = len(model.blocks)
    if site not in SITES:
        raise ValueError(f"unknown site {site!r}; one of {SITES}")
    if not 0 <= layer <= (n if site == "resid" else n - 1):
        raise ValueError(f"no layer {layer} at site {site}")
    if site == "resid":
        return (model.blocks[layer], True) if layer < n else (model.blocks[-1], False)
    block = model.blocks[layer]
    return (block.attn.wo, True) if site == "z" else (block.mlp.w_down, True)


@contextmanager
def hook(model, site, layer, fn):
    """Call fn(x) on the activation x at (site, layer) in every forward pass; a tensor it returns replaces x."""
    module, is_input = _module(model, site, layer)
    if is_input:
        def run(m, args):
            out = fn(args[0])
            return None if out is None else (out, *args[1:])
        handle = module.register_forward_pre_hook(run)
    else:
        handle = module.register_forward_hook(lambda m, args, output: fn(output))
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def capture(model, site, layers, fn=None):
    """Record fn(x) (default: x itself) at (site, l) for each l in layers, every forward pass: yields
    {layer: [one entry per pass]}."""
    got = {l: [] for l in layers}
    with ExitStack() as stack:
        for l in layers:
            stack.enter_context(hook(model, site, l, lambda x, l=l: got[l].append(x if fn is None else fn(x))))
        yield got


@torch.no_grad()
def resid_stream(model, x):
    """The residual stream of one forward pass, entering every block and leaving the last: n_layer + 1 tensors
    (B, T, d_model)."""
    layers = range(len(model.blocks) + 1)
    with capture(model, "resid", layers) as got:
        model(x)
    return [got[l][0] for l in layers]


@contextmanager
def mean_last(model, site, layers):
    """The mean activation at the last position over every row of every forward pass inside the block, per layer and
    pass length T: yields {(layer, T): (width,) float32}, filled in on exit. Keying by T keeps the two steps of a
    two-step answer apart."""
    sums, counts, means = {}, {}, {}

    def add(l, x):
        k = (l, x.size(1))
        sums[k] = sums.get(k, 0) + x[:, -1].float().sum(0)
        counts[k] = counts.get(k, 0) + len(x)

    with ExitStack() as stack:
        for l in layers:
            stack.enter_context(hook(model, site, l, lambda x, l=l: add(l, x)))
        yield means
    means.update({k: sums[k] / counts[k] for k in sums})


@contextmanager
def set_heads(model, heads, value, pos=-1):
    """Set heads' outputs (site z) at position pos in every forward pass. heads: [(layer, head)]; value(layer, x): the
    full z vector (d_model,) whose channels each head takes (e.g. a mean from mean_last, keyed by x.size(1)), or None
    to leave that pass alone."""
    d = model.cfg.d_model // model.cfg.n_head
    by_layer = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)

    def edit(l, x):
        v = value(l, x)
        if v is None:
            return None
        x = x.clone()
        for h in by_layer[l]:
            x[:, pos, h * d:(h + 1) * d] = v[h * d:(h + 1) * d].to(x.dtype)
        return x

    with ExitStack() as stack:
        for l in sorted(by_layer):
            stack.enter_context(hook(model, "z", l, lambda x, l=l: edit(l, x)))
        yield


@contextmanager
def set_neurons(model, layer, idx, value, pos=-1):
    """Set a layer's neurons idx (k,) to value, (k,) or one row per batch row (B, k), in every forward pass: at
    position pos, or where pos, a (B, T) bool mask, is True (a longer pass leaves its extra positions alone)."""
    mask = torch.is_tensor(pos) and pos.dtype == torch.bool

    def edit(x):
        x = x.clone()
        if mask:
            if pos.size(1) > x.size(1):
                raise ValueError("the position mask is longer than the pass")
            m = pos if pos.size(1) == x.size(1) else F.pad(pos, (0, x.size(1) - pos.size(1)))
            x[:, :, idx] = torch.where(m[:, :, None], value.to(x.dtype), x[:, :, idx])
        else:
            x[:, pos, idx] = value.to(x.dtype)
        return x

    with hook(model, "neurons", layer, edit):
        yield


@contextmanager
def steer(model, layer, vec, pos):
    """Add vec, (d_model,) or one per row (B, d_model), to the residual stream entering block `layer` at position
    pos[i] of row i (pos: (B,)), in every forward pass; vec None adds nothing (the unsteered baseline)."""
    if vec is None:
        yield
        return

    def edit(x):
        x = x.clone()
        x[torch.arange(len(x), device=x.device), pos] += vec
        return x

    with hook(model, "resid", layer, edit):
        yield


def random_directions(n, d, device=None):
    """n random unit vectors (d,) from seeds 0..n-1: the same-size null control for a probe direction."""
    return [F.normalize(torch.randn(d, generator=torch.Generator().manual_seed(s)), dim=0).to(device) for s in range(n)]


def qkv(attn, x, cos, sin):
    """q (B, H, T, d), and k, v (B, H_kv, T, d), as Attention.forward computes them."""
    B, T, _ = x.shape
    d = attn.head_dim
    q = attn.wq(x).view(B, T, attn.n_head, d).transpose(1, 2)
    k = attn.wk(x).view(B, T, attn.n_kv_head, d).transpose(1, 2)
    v = attn.wv(x).view(B, T, attn.n_kv_head, d).transpose(1, 2)
    if attn.q_norm is not None:
        q, k = attn.q_norm(q), attn.k_norm(k)
    if cos is not None:
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    return q, k, v


def head_at_last(q, k, v, h, group):
    """Head h's output at the last position (B, d) and its attention weights (B, T). The last position sees every
    position, under the causal mask and a prefix LM's alike."""
    w = torch.softmax((q[:, h, -1:] @ k[:, h // group].transpose(1, 2)).squeeze(1) / math.sqrt(q.size(-1)), -1)
    return (w[:, None] @ v[:, h // group]).squeeze(1), w


class Cache(dict):
    """{layer: (q, k, v)} of one run, and the run's prefix-LM lengths (B,) (None: causal)."""
    prefix = None


def attention(cache, l, group):
    """Attention weights of layer l (B, H, T, T) from a Paths cache, under the model's mask: causal, and both ways
    inside each row's prefix for a prefix LM."""
    q, k, _ = cache[l]
    k = k.repeat_interleave(group, 1)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    T = s.size(-1)
    hidden = torch.ones(T, T, dtype=torch.bool, device=s.device).triu(1)
    prefix = getattr(cache, "prefix", None)
    if prefix is not None:
        p = torch.arange(T, device=s.device)
        inside = (p[:, None] < prefix[:, None, None]) & (p[None, :] < prefix[:, None, None])  # (B, T, T)
        hidden = hidden & ~inside[:, None]
    s = s.masked_fill(hidden, float("-inf"))
    return s.softmax(-1).float().cpu()


class Paths:
    """Forward passes of the model with hooks: save each layer's q, k, v, or recompute chosen heads' output at the
    last position with keys and values of chosen positions taken from a saved run."""

    def __init__(self, model):
        self.model, self.attns = model, [b.attn for b in model.blocks]
        self.group = model.cfg.n_head // model.cfg.n_kv_head

    @torch.no_grad()
    def run(self, x, save=False, patch=(), source=None, mask=None):
        """Logits at the last position (B, V), and q, k, v of every layer if save (a Cache). patch: (layer, head)
        pairs whose output at the last position uses source's keys and values where mask (B, T) is True."""
        saved, hooks, by_layer = Cache(), [], {}
        for l, h in patch:
            by_layer.setdefault(l, []).append(h)
        for l, attn in enumerate(self.attns):
            if not save and l not in by_layer:
                continue

            def pre(mod, args, l=l):
                saved[l] = qkv(mod, *args[:3])
                saved.prefix = args[4] if len(args) > 4 else None
            hooks.append(attn.register_forward_pre_hook(pre))
            if l in by_layer:
                def pre_wo(mod, args, l=l):
                    (y,) = args
                    q, k, v = saved[l]
                    ks, vs = source[l][1], source[l][2]
                    m = mask[:, None, :, None]
                    k, v = torch.where(m, ks, k), torch.where(m, vs, v)
                    y = y.clone()
                    d = q.size(-1)
                    for h in by_layer[l]:
                        y[:, -1, h * d:(h + 1) * d] = head_at_last(q, k, v, h, self.group)[0]
                    return (y,)
                hooks.append(attn.wo.register_forward_pre_hook(pre_wo))
        try:
            logits = self.model(x)[:, -1]
        finally:
            for hk in hooks:
                hk.remove()
        return logits, saved
