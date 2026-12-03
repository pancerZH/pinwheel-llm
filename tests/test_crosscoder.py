"""The crosscoder on synthetic two-model activations with planted shared and model-specific features: it should
find each of them and sort them by relative decoder norm, as the model-diffing analysis assumes, with the L1 penalty
and with BatchTopK; Latent Scaling should tell a really B-only latent from one whose A decoder was shrunk away."""

import pytest
import torch

from pinwheel.crosscoder import Crosscoder, evaluate, latent_scaling, norm_scales, train

D, N_EACH = 48, 16  # 16 shared, 16 A-only and 16 B-only features


def planted(n, seed):
    g = torch.Generator().manual_seed(100)  # the same features in every sample
    unit = lambda k: (lambda v: v / v.norm(dim=-1, keepdim=True))(torch.randn(k, D, generator=g))
    shared_a = unit(N_EACH)
    shared_b = unit(N_EACH) * 0.2 + shared_a  # a shared feature points nearly the same way in both models
    shared_b = shared_b / shared_b.norm(dim=-1, keepdim=True)
    only_a, only_b = unit(N_EACH), unit(N_EACH)
    s = torch.Generator().manual_seed(seed)
    coef = lambda: (torch.rand(n, N_EACH, generator=s) < 0.06) * (0.5 + torch.rand(n, N_EACH, generator=s))
    c_shared, c_a, c_b = coef(), coef(), coef()
    a = c_shared @ shared_a + c_a @ only_a
    b = c_shared @ shared_b + c_b @ only_b
    truth = {"shared": (shared_a, shared_b), "a": (only_a, None), "b": (None, only_b)}
    return torch.stack([a, b], 1), truth


def match(cc, vec, source, fire_rate):
    """The latent carrying a planted feature: among those whose decoder in `source` points along it (cosine > 0.9),
    the one that fires most. BatchTopK also learns rarer latents for pairs of co-occurring features, whose
    decoder in one source matches as well."""
    cos = torch.nn.functional.cosine_similarity(cc.W_dec[:, source].detach(), vec[None], dim=-1)
    cand = torch.nonzero(cos > 0.9).flatten()
    return int(cand[fire_rate[cand].argmax()]) if len(cand) else None


@pytest.mark.parametrize("k", [0, 4])
def test_crosscoder_recovers_planted_features_and_sorts_them_by_relative_norm(k):
    acts, truth = planted(60_000, 0)
    scales = norm_scales(acts)
    assert torch.allclose((acts / scales[:, None]).pow(2).sum(-1).mean(0), torch.full((2,), float(D)))
    acts = acts / scales[:, None]
    torch.manual_seed(0)
    cc = Crosscoder(2, D, 96, seed=0, k=k, dead_steps=200)
    g = torch.Generator().manual_seed(1)
    batches = iter(lambda: acts[torch.randint(0, acts.size(0), (512,), generator=g)], None)
    train(cc, batches, steps=4000, lam=0.5, lr=3e-3)

    test, _ = planted(5000, 1)
    test = test / scales[:, None]
    stats = evaluate(cc, test)
    assert max(stats["fvu"]) < 0.1, stats["fvu"]
    if k:  # the inference threshold keeps about k latents per token
        assert 0.5 * k < stats["l0"] < 2 * k, stats["l0"]

    rel, dcos = cc.relative_norm(), cc.decoder_cos()
    band = {"shared": lambda r: 0.3 < r < 0.7, "a": lambda r: r < 0.1, "b": lambda r: r > 0.9}
    found = {}
    for kind, (va, vb) in truth.items():
        found[kind] = [i for v, s in ((va, 0), (vb, 1)) if v is not None
                       for i in (match(cc, v[j], s, stats["fire_rate"]) for j in range(N_EACH)) if i is not None]
        right = [i for i in found[kind] if band[kind](rel[i].item())]
        assert len(right) >= (0.9 if k == 0 else 0.8) * N_EACH, (kind, rel[found[kind]])
        if kind == "shared":  # planted directions in A and B have cosine 0.98
            assert dcos[right].median() > 0.95 and (dcos[right] > 0.9).float().mean() >= 0.9, dcos[right]
        found[kind] = right

    # Latent Scaling: B-only latents are absent from A (nu near 0), shared ones present in both (nu near 1).
    ls = latent_scaling(cc, test, found["b"] + found["shared"])
    nb = len(found["b"])
    nu_err, nu_rec = ls["nu_err"][0], ls["nu_rec"][0]
    assert nu_err[:nb].abs().max() < 0.2 and nu_rec[:nb].abs().max() < 0.2, (nu_err, nu_rec)
    assert nu_rec[nb:].min() > 0.7, nu_rec


def test_loss_terms():
    cc = Crosscoder(3, 8, 5, seed=1)
    a = torch.randn(7, 3, 8)
    loss, stats = cc.loss(a, lam=2.0)
    f = cc.encode(a)
    rec = torch.stack([f @ cc.W_dec[:, s] + cc.b_dec[s] for s in range(3)], 1)
    mse = ((a - rec) ** 2).sum((1, 2)).mean()
    weights = sum(cc.W_dec[:, s].norm(dim=-1) for s in range(3))  # L1 over sources of per-source L2 norms
    sparsity = (f * weights).sum(1).mean()
    torch.testing.assert_close(loss, mse + 2.0 * sparsity)
    assert stats["l0"] == (f > 0).float().sum(1).mean().item()
    assert torch.allclose(cc.W_dec.norm(dim=-1), torch.full((5, 3), 0.1))
    torch.testing.assert_close(cc.W_enc, cc.W_dec.permute(1, 2, 0))


def test_latent_scaling_matches_least_squares_and_flags_complete_shrinkage():
    """One latent that both models carry along u, but whose A decoder is zero (complete shrinkage): its A decoder
    norm calls it B-only, while A's reconstruction error holds all of it (nu_err = 1, nu_rec = 0). A latent that
    only B carries gets nu = 0 on both."""
    g = torch.Generator().manual_seed(0)
    D2 = 6
    u = torch.randn(D2, generator=g)
    u = u / u.norm()
    c = torch.rand(500, generator=g) * (torch.rand(500, generator=g) < 0.5)
    noise = lambda: 0.01 * torch.randn(500, D2, generator=g)
    cc = Crosscoder(2, D2, 1, seed=0)
    with torch.no_grad():
        cc.W_enc.zero_()
        cc.W_enc[1, :, 0] = u  # reads B
        cc.W_dec.zero_()
        cc.W_dec[0, 1] = u  # writes B only
    for in_a, want in ((True, 1.0), (False, 0.0)):
        a = torch.stack([c[:, None] * u * in_a + noise(), c[:, None] * u + noise()], 1)
        ls = latent_scaling(cc, a, [0])
        assert ls["nu_err"][0, 0].item() == pytest.approx(want, abs=0.05)
        assert ls["nu_rec"][0, 0].item() == pytest.approx(0.0, abs=1e-6)  # A's reconstruction never had it
        # the closed form equals a least-squares fit of beta f d^B to A's activation (here also A's error)
        f = cc.encode(a)[:, 0]
        x = (f[:, None] * cc.W_dec[0, 1]).flatten()
        beta = (x @ a[:, 0].flatten()) / (x @ x)
        assert ls["beta_err"][0, 0].item() == pytest.approx(beta.item(), rel=1e-4)


def test_identical_sources_keep_identical_decoders():
    """A self-diff: both sources see the same activations, so every latent must stay shared with decoder cosine 1
    under either penalty (a random per-source init would leave a permanent difference with BatchTopK)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 16, generator=g) * (torch.rand(4096, 16, generator=g) < 0.2)
    acts = torch.stack([x, x], 1)
    for k in (0, 3):
        cc = Crosscoder(2, 16, 32, seed=0, k=k)
        batches = iter(lambda: acts[torch.randint(0, len(acts), (256,), generator=g)], None)
        train(cc, batches, steps=300, lam=0.5, lr=3e-3)
        assert cc.decoder_cos().min() > 0.999 and (cc.relative_norm() - 0.5).abs().max() < 1e-3



def test_batchtopk_keeps_the_strength_ratio_of_a_feature_weaker_in_one_model():
    """Minder et al.'s complete shrinkage, with ground truth: a feature both models have, at strength s in A and 1 in
    B, should get relative norm 1 / (1 + s) and Latent Scaling nu near s. An L1 crosscoder pushes r of the weak ones
    toward 1 (at lam 2, s = 0.2-0.4 gave r 0.91-1.00); BatchTopK should not."""
    g = torch.Generator().manual_seed(100)
    unit = lambda k: (lambda v: v / v.norm(dim=-1, keepdim=True))(torch.randn(k, D, generator=g))
    eq, weak = unit(12), unit(12)
    s_a = torch.tensor([0.2, 0.3, 0.4, 0.5] * 3)

    def data(n, seed):
        s = torch.Generator().manual_seed(seed)
        coef = lambda: (torch.rand(n, 12, generator=s) < 0.08) * (0.5 + torch.rand(n, 12, generator=s))
        ce, cw = coef(), coef()
        return torch.stack([ce @ eq + (cw * s_a) @ weak, ce @ eq + cw @ weak], 1)

    acts = data(60_000, 0)
    scales = norm_scales(acts)
    acts, test = acts / scales[:, None], data(20_000, 1) / scales[:, None]
    torch.manual_seed(0)
    cc = Crosscoder(2, D, 64, seed=0, k=2, dead_steps=200)
    gb = torch.Generator().manual_seed(1)
    train(cc, iter(lambda: acts[torch.randint(0, len(acts), (512,), generator=gb)], None), 4000, 0, lr=3e-3)
    fire = evaluate(cc, test)["fire_rate"]
    pairs = [(j, i) for j in range(12) if (i := match(cc, weak[j], 1, fire)) is not None]
    assert len(pairs) >= 10
    found, idx = torch.tensor([j for j, _ in pairs]), [i for _, i in pairs]
    ideal = (1 / (1 + s_a * scales[1] / scales[0]))[found]  # normalization rescales each model
    assert (cc.relative_norm()[idx] - ideal).abs().max() < 0.08, (cc.relative_norm()[idx], ideal)
    nu = latent_scaling(cc, test, idx)["nu_err"][0] * (scales[0] / scales[1]).item()
    ratio = nu / s_a[found]
    assert ratio.min() > 0.8 and ratio.max() < 1.4, ratio
