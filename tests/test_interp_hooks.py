"""pinwheel.interp.hooks against a hand-written forward pass with explicit edit points, and against identities that
need no reference (a zeroed neuron is a zeroed w_down column, a zeroed head a zeroed slice of wo)."""

import pytest
import torch
import torch.nn.functional as F

from pinwheel.interp import hooks
from pinwheel.interp.hooks import Paths, attention, capture, head_at_last, mean_last, set_heads, set_neurons, steer
from pinwheel.model import GPT, GPTConfig, apply_rope


def tiny(n_layer=2, **kw):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, n_layer=n_layer, n_head=4, n_kv_head=2, d_model=32, d_ff=48, max_seq_len=16,
                    qk_norm=True, zero_init=False, **kw)
    return GPT(cfg).eval()


def reference(model, idx, resid=None, z=None, neurons=None):
    """Logits of a forward pass written out by hand; resid / z / neurons (layer, x) -> x edit those sites."""
    keep = lambda l, x: x
    resid, z, neurons = resid or keep, z or keep, neurons or keep
    B, T = idx.shape
    cos, sin = model.cos[:T], model.sin[:T]
    prefix = model.prefix_lengths(idx)
    x = model.tok_emb(idx)
    for l, b in enumerate(model.blocks):
        x = resid(l, x)
        a, h = b.attn, b.attn_norm(x)
        q = a.wq(h).view(B, T, a.n_head, a.head_dim).transpose(1, 2)
        k = a.wk(h).view(B, T, a.n_kv_head, a.head_dim).transpose(1, 2)
        v = a.wv(h).view(B, T, a.n_kv_head, a.head_dim).transpose(1, 2)
        q, k = apply_rope(a.q_norm(q), cos, sin), apply_rope(a.k_norm(k), cos, sin)
        rep = a.n_head // a.n_kv_head
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        p = torch.arange(T)
        mask = p[None, :] <= p[:, None]
        if prefix is not None:
            mask = mask | ((p[None, None, :] < prefix[:, None, None]) & (p[None, :, None] < prefix[:, None, None]))
            mask = mask[:, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + a.wo(z(l, y.transpose(1, 2).reshape(B, T, -1)))
        m = b.mlp_norm(x)
        x = x + b.mlp.w_down(neurons(l, F.silu(b.mlp.w_gate(m)) * b.mlp.w_up(m)))
    x = resid(len(model.blocks), x)
    return F.linear(model.norm(x), model.tok_emb.weight)


MODELS = {"causal": {}, "prefix LM": {"bidir_prefix": 5}}


@pytest.fixture(params=list(MODELS))
def model(request):
    return tiny(**MODELS[request.param])


def x_batch(B=3, T=10, seed=1):
    return torch.randint(64, (B, T), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def test_the_reference_is_the_model(model):
    x = x_batch()
    assert torch.allclose(reference(model, x), model(x), atol=1e-5)


@torch.no_grad()
def test_capture_reads_each_site(model):
    x = x_batch()
    want = {"resid": {}, "z": {}, "neurons": {}}

    def rec(site):
        def f(l, t):
            want[site][l] = t
            return t
        return f
    reference(model, x, resid=rec("resid"), z=rec("z"), neurons=rec("neurons"))
    L = len(model.blocks)
    for site, layers in (("resid", range(L + 1)), ("z", range(L)), ("neurons", range(L))):
        with capture(model, site, layers) as got:
            model(x)
            model(x[:, :7])  # a second pass is recorded after the first
        for l in layers:
            assert len(got[l]) == 2 and got[l][1].shape[1] == 7
            assert torch.allclose(got[l][0], want[site][l], atol=1e-5), (site, l)
    rs = hooks.resid_stream(model, x)
    assert len(rs) == L + 1 and torch.allclose(rs[L], want["resid"][L], atol=1e-5)


@torch.no_grad()
def test_capture_fn_reduces_and_leaves_the_pass_alone(model):
    x = x_batch()
    with capture(model, "neurons", [1], lambda h: h[:, -1].sum()) as got:
        out = model(x)
    assert got[1][0].dim() == 0 and torch.equal(out, model(x))


@torch.no_grad()
def test_set_neurons_matches_the_reference(model):
    x = x_batch()
    idx = torch.tensor([3, 7, 40])
    val = torch.tensor([1.5, -2.0, 0.25])

    def last(l, h):
        if l == 1:
            h = h.clone()
            h[:, -1, idx] = val
        return h
    with set_neurons(model, 1, idx, val):
        assert torch.allclose(model(x), reference(model, x, neurons=last), atol=1e-5)
    rows = torch.randn(3, 3)  # one value per batch row

    def per_row(l, h):
        if l == 0:
            h = h.clone()
            h[:, -1, idx] = rows
        return h
    with set_neurons(model, 0, idx, rows):
        assert torch.allclose(model(x), reference(model, x, neurons=per_row), atol=1e-5)


@torch.no_grad()
def test_set_neurons_mask_and_a_longer_pass(model):
    x = x_batch(T=9)
    mask = torch.zeros(3, 9, dtype=torch.bool)
    mask[0, 2] = mask[1, 8] = mask[2, 0] = True
    idx, val = torch.tensor([5, 6]), torch.tensor([0.5, -0.5])

    def masked(l, h):
        if l == 1:
            h = h.clone()
            m = F.pad(mask, (0, h.size(1) - mask.size(1)))
            h[:, :, idx] = torch.where(m[:, :, None], val, h[:, :, idx])
        return h
    longer = torch.cat([x, torch.ones(3, 1, dtype=torch.long)], 1)  # the extra position is left alone
    with set_neurons(model, 1, idx, val, pos=mask):
        for xx in (x, longer):
            assert torch.allclose(model(xx), reference(model, xx, neurons=masked), atol=1e-5)
        with pytest.raises(ValueError):
            model(x[:, :5])


@torch.no_grad()
def test_zeroing_a_neuron_everywhere_is_zeroing_its_w_down_column(model):
    x = x_batch()
    with set_neurons(model, 0, torch.tensor([11]), torch.zeros(1), pos=torch.ones(3, 10, dtype=torch.bool)):
        hooked = model(x)
    model.blocks[0].mlp.w_down.weight[:, 11] = 0.0
    assert torch.allclose(hooked, model(x), atol=1e-5)


@torch.no_grad()
def test_zeroing_a_head_everywhere_is_zeroing_its_slice_of_wo(model):
    x = x_batch()
    d = model.cfg.d_model // model.cfg.n_head
    zero = torch.zeros(model.cfg.d_model)
    with set_heads(model, [(1, 2), (0, 3)], lambda l, xx: zero, pos=slice(None)):
        hooked = model(x)
    model.blocks[1].attn.wo.weight[:, 2 * d:3 * d] = 0.0
    model.blocks[0].attn.wo.weight[:, 3 * d:4 * d] = 0.0
    assert torch.allclose(hooked, model(x), atol=1e-5)


@torch.no_grad()
def test_set_heads_at_the_last_position_and_passes_left_alone(model):
    x = x_batch()
    d = model.cfg.d_model // model.cfg.n_head
    v = torch.randn(model.cfg.d_model)

    def last(l, z):
        if l == 1:
            z = z.clone()
            z[:, -1, d:2 * d] = v[d:2 * d]
        return z
    with set_heads(model, [(1, 1)], lambda l, xx: v):
        assert torch.allclose(model(x), reference(model, x, z=last), atol=1e-5)
    base = model(x)
    with set_heads(model, [(1, 1)], lambda l, xx: v if xx.size(1) == 99 else None):
        assert torch.equal(model(x), base)


@torch.no_grad()
def test_mean_last_by_layer_and_pass_length(model):
    x = x_batch(B=4)
    with mean_last(model, "z", [0, 1]) as means:
        model(x)
        model(x[:2])
        model(torch.cat([x, x[:, :1]], 1))
    with capture(model, "z", [0, 1]) as got:
        model(x)
        model(x[:2])
        model(torch.cat([x, x[:, :1]], 1))
    for l in (0, 1):
        assert set(k for k in means if k[0] == l) == {(l, 10), (l, 11)}
        ten = torch.cat([got[l][0][:, -1], got[l][1][:, -1]])
        assert torch.allclose(means[l, 10], ten.mean(0), atol=1e-6)
        assert torch.allclose(means[l, 11], got[l][2][:, -1].mean(0), atol=1e-6)


@torch.no_grad()
def test_mean_ablation_of_identical_rows_changes_nothing(model):
    x = x_batch(B=1).repeat(4, 1)
    with mean_last(model, "z", [0, 1]) as means:
        base = model(x)
    with set_heads(model, [(0, 0), (1, 3)], lambda l, xx: means[l, xx.size(1)]):
        assert torch.allclose(model(x), base, atol=1e-5)


@torch.no_grad()
def test_steer_matches_the_reference(model):
    x = x_batch()
    pos = torch.tensor([2, 9, 4])
    vec = torch.randn(3, model.cfg.d_model)

    def add(l, h):
        if l == 1:
            h = h.clone()
            h[torch.arange(3), pos] += vec
        return h
    with steer(model, 1, vec, pos):
        assert torch.allclose(model(x), reference(model, x, resid=add), atol=1e-5)
    base = model(x)
    with steer(model, 0, torch.zeros(model.cfg.d_model), pos):
        assert torch.equal(model(x), base)
    with steer(model, 0, None, pos):
        assert torch.equal(model(x), base) and not model.blocks[0]._forward_pre_hooks


@torch.no_grad()
def test_hooks_go_away_after_an_error(model):
    x = x_batch()
    base = model(x)
    with pytest.raises(RuntimeError):
        with steer(model, 0, torch.ones(model.cfg.d_model), torch.zeros(3, dtype=torch.long)):
            raise RuntimeError
    assert torch.equal(model(x), base)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())


def test_bad_sites_and_looped_models_are_refused():
    m = tiny()
    for site, layer in (("mlp", 0), ("z", 2), ("resid", 3), ("neurons", -1)):
        with pytest.raises(ValueError):
            with hooks.hook(m, site, layer, lambda x: None):
                pass
    looped = tiny(n_layer=3, n_loop=2)
    with pytest.raises(ValueError):
        with capture(looped, "resid", [1]):
            pass


def test_random_directions_are_seeded_unit_vectors():
    a, b = hooks.random_directions(3, 32), hooks.random_directions(3, 32)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    assert all(abs(u.norm().item() - 1) < 1e-6 for u in a) and not torch.equal(a[0], a[1])


@torch.no_grad()
def test_paths_recomputation_matches_the_model(model):
    P = Paths(model)
    x = x_batch()
    base, cache = P.run(x, save=True)
    heads = [(l, h) for l in range(2) for h in range(4)]
    same, _ = P.run(x, patch=heads, source=cache, mask=torch.ones(3, 10, dtype=torch.bool))
    assert torch.allclose(same, base, atol=1e-5)
    none, _ = P.run(x, patch=heads, source=P.run(x_batch(seed=2), save=True)[1],
                    mask=torch.zeros(3, 10, dtype=torch.bool))
    assert torch.allclose(none, base, atol=1e-5)


@torch.no_grad()
def test_paths_all_keys_and_values_from_the_source():
    """One layer, the last token shared: with every key and value from the source, the last position's attention
    output is the source's, since the query is the same."""
    m = tiny(1)
    P = Paths(m)
    a = torch.randint(64, (2, 8))
    b = a.clone()
    b[:, 2] = (b[:, 2] + 1) % 64
    la, _ = P.run(a, save=True)
    lb, cb = P.run(b, save=True)
    patched, _ = P.run(a, patch=[(0, h) for h in range(4)], source=cb, mask=torch.ones(2, 8, dtype=torch.bool))
    assert not torch.allclose(la, lb, atol=1e-4)
    assert torch.allclose(patched, lb, atol=1e-4)


@torch.no_grad()
def test_attention_weights_give_the_heads_outputs(model):
    """Weights from attention() times the values reproduce every head's output at every position, under the
    model's own mask (causal, or both ways inside the prefix); head_at_last agrees at the last position."""
    P = Paths(model)
    x = x_batch()
    with capture(model, "z", [0, 1]) as z:
        _, cache = P.run(x, save=True)
    assert (cache.prefix is None) == (model.cfg.bidir_prefix == 0)
    d = model.cfg.d_model // model.cfg.n_head
    for l in (0, 1):
        w = attention(cache, l, P.group)  # (B, H, T, T)
        v = cache[l][2].repeat_interleave(P.group, 1)
        out = (w @ v).transpose(1, 2).reshape(3, 10, -1)
        assert torch.allclose(out, z[l][0], atol=1e-5)
        for h in range(4):
            o, wl = head_at_last(*cache[l], h, P.group)
            assert torch.allclose(wl, w[:, h, -1], atol=1e-6)
            assert torch.allclose(o, z[l][0][:, -1, h * d:(h + 1) * d], atol=1e-5)
