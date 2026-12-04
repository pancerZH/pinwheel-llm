import pytest
import torch

from pinwheel.probe import accuracy, f1, majority, train_probe

D, T, C = 32, 3, 3


def linear_data(n, seed, noise=0.1, offset=0.0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(D, T, C, generator=torch.Generator().manual_seed(99))  # the same truth in every split
    x = torch.randn(n, D, generator=g)
    y = (torch.einsum("nd,dtc->ntc", x, A) + noise * torch.randn(n, T, C, generator=g)).argmax(-1)
    return x * scale + offset, y


def test_probe_recovers_a_linear_code_at_any_scale():
    for scale, offset in [(1.0, 0.0), (300.0, 50.0), (0.01, -2.0)]:
        x, y = linear_data(4000, 0, scale=scale, offset=offset)
        xv, yv = linear_data(500, 1, scale=scale, offset=offset)
        xt, yt = linear_data(2000, 2, scale=scale, offset=offset)
        probe = train_probe(x, y, C, xv, yv, val_every=50, max_steps=1500)
        acc = accuracy(probe, xt, yt)
        assert acc.min() > 0.93, (scale, acc)
        assert (acc > majority(y, yt) + 0.4).all()


def test_probe_finds_nothing_in_random_labels():
    x, _ = linear_data(600, 0)
    xv, _ = linear_data(300, 1)
    xt, _ = linear_data(3000, 2)
    g = torch.Generator().manual_seed(5)
    rand = lambda n: torch.randint(0, C, (n, T), generator=g)
    probe = train_probe(x, rand(600), C, xv, rand(300), val_every=20, max_steps=1500)
    assert accuracy(probe, xt, rand(3000)).max() < 0.40  # chance is 1/3


def test_constant_input_returns_finite_class_priors():
    x = torch.full((7, 5), 0.1234567)
    y = torch.tensor([[1, -100]] * 5 + [[0, 2]] * 2)
    p = train_probe(x, y, 3, x, y)
    assert p.steps == 0
    assert torch.isfinite(p.logits(x)).all()
    assert p.predict(x)[0].tolist() == [1, 2]
    assert not p.direction(0, 1).any()


def test_ignored_labels_and_f1():
    x, y = linear_data(3000, 0)
    xv, yv = linear_data(500, 1)
    y = y.clone()
    y[:1500, 0] = -100
    probe = train_probe(x, y, C, xv, yv, val_every=50, max_steps=1500)
    xt, yt = linear_data(1000, 2)
    yt_masked = yt.clone()
    yt_masked[:500, 1] = -100
    acc = accuracy(probe, xt, yt_masked)
    want = ((probe.predict(xt)[500:, 1] == yt[500:, 1]).float().mean())
    assert acc[1].item() == pytest.approx(want.item())
    pred = probe.predict(xt)
    tp = ((pred == 2) & (yt == 2)).sum(0).float()
    want_f1 = 2 * tp / ((pred == 2).sum(0) + (yt == 2).sum(0))
    torch.testing.assert_close(f1(probe, xt, yt, positive=2), want_f1)


def test_direction_pushes_one_target_to_the_class():
    x, y = linear_data(4000, 0, scale=5.0, offset=1.0)
    xv, yv = linear_data(500, 1, scale=5.0, offset=1.0)
    probe = train_probe(x, y, C, xv, yv, val_every=50, max_steps=1500)
    xt, _ = linear_data(500, 2, scale=5.0, offset=1.0)
    for t in range(T):
        for c in range(C):
            d = probe.direction(t, c)
            assert d.norm().item() == pytest.approx(1.0)
            pushed = probe.predict(xt + 200 * d)
            assert (pushed[:, t] == c).float().mean() > 0.99
