"""The crosscoder on synthetic two-model activations with planted shared and model-specific features: it should
find each of them and sort them by relative decoder norm, as the model-diffing analysis assumes."""

import torch

from pinwheel.crosscoder import Crosscoder, evaluate, norm_scales, train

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


def best_match(cc, vec, source):
    dec = cc.W_dec[:, source].detach()
    cos = torch.nn.functional.cosine_similarity(dec, vec[None], dim=-1)
    i = int(cos.argmax())
    return i, cos[i].item()


def test_crosscoder_recovers_planted_features_and_sorts_them_by_relative_norm():
    acts, truth = planted(60_000, 0)
    scales = norm_scales(acts)
    assert torch.allclose((acts / scales[:, None]).pow(2).sum(-1).mean(0), torch.full((2,), float(D)))
    acts = acts / scales[:, None]
    torch.manual_seed(0)
    cc = Crosscoder(2, D, 96, seed=0)
    g = torch.Generator().manual_seed(1)
    batches = iter(lambda: acts[torch.randint(0, acts.size(0), (512,), generator=g)], None)
    train(cc, batches, steps=4000, lam=0.5, lr=3e-3)

    test, _ = planted(5000, 1)
    stats = evaluate(cc, test / scales[:, None])
    assert max(stats["fvu"]) < 0.1, stats["fvu"]

    rel = cc.relative_norm()
    found = {"shared": [], "a": [], "b": []}
    for kind, (va, vb) in truth.items():
        for k in range(N_EACH):
            i, c = best_match(cc, va[k] if va is not None else vb[k], 0 if va is not None else 1)
            if c > 0.9:
                found[kind].append(rel[i].item())
                if kind == "shared":
                    assert cc.decoder_cos()[i] > 0.8
    for kind in found:
        assert len(found[kind]) >= 0.9 * N_EACH, (kind, len(found[kind]))
    assert max(found["a"]) < 0.15 and min(found["b"]) > 0.85
    assert all(0.3 < r < 0.7 for r in found["shared"])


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
