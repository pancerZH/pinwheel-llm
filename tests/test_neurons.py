import pytest
import torch
import torch.nn.functional as F

from pinwheel.model import GPT, GPTConfig
from pinwheel.neurons import (ablation_delta, attribution, deactivate, exact_relevance, jaccard, mean_loss,
                              random_like, scaled, top_fraction)

V = 40


def model_and_batches(seed=0):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=V, n_layer=2, n_head=4, n_kv_head=2, d_model=32, d_ff=48, max_seq_len=16)
    model = GPT(cfg).double().eval()
    g = torch.Generator().manual_seed(seed + 1)
    batches = []
    for b in range(3):
        x = torch.randint(0, V, (4, 10), generator=g)
        y = torch.randint(0, V, (4, 10), generator=g)
        y[:, : 4 + b] = -100  # answer-only targets, a different count per batch
        batches.append((x, y))
    return model, batches


def double_loss(model, batches):
    """Mean target-token cross-entropy in float64 (answer_nll rounds the logits to float32)."""
    with torch.no_grad():
        nll = sum(F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum") for x, y in batches)
    return (nll / sum(int((y != -100).sum()) for _, y in batches)).item()


def test_attribution_is_the_derivative_of_the_mean_loss_in_each_neurons_scale():
    model, batches = model_and_batches()
    attr = attribution(model, batches)
    assert attr.shape == (2, 48)
    eps = 1e-5
    for layer, j in [(0, 0), (0, 17), (1, 5), (1, 47)]:
        up, down = [torch.ones(48, dtype=torch.float64) for _ in range(2)], [torch.ones(48, dtype=torch.float64)
                                                                              for _ in range(2)]
        up[layer][j], down[layer][j] = 1 + eps, 1 - eps
        with scaled(model, up):
            lu = double_loss(model, batches)
        with scaled(model, down):
            ld = double_loss(model, batches)
        assert attr[layer, j].item() == pytest.approx((lu - ld) / (2 * eps), rel=1e-3, abs=1e-8)
    assert attr.abs().max() > 1e-4


def test_attribution_leaves_the_model_trainable_and_weights_tokens_not_batches():
    model, batches = model_and_batches()
    whole = attribution(model, batches)
    assert all(p.requires_grad for p in model.parameters())
    x = torch.cat([b[0] for b in batches])
    y = torch.cat([b[1] for b in batches])
    torch.testing.assert_close(attribution(model, [(x, y)]), whole)


def test_deactivation_equals_zeroing_down_projection_columns():
    model, batches = model_and_batches()
    mask = torch.zeros(2, 48, dtype=torch.bool)
    mask[0, [1, 5, 9]] = True
    mask[1, 30] = True
    x = batches[0][0]
    with torch.no_grad(), deactivate(model, mask):
        hooked = model(x)
    after = model(x)
    with torch.no_grad():
        for layer in range(2):
            model.blocks[layer].mlp.w_down.weight[:, mask[layer]] = 0
        torch.testing.assert_close(hooked, model(x))
    assert not torch.allclose(after, model(x))  # the context restored the neurons


def test_taylor_estimate_tracks_exact_ablation():
    model, batches = model_and_batches()
    attr = attribution(model, batches)
    exact = torch.zeros_like(attr)
    for layer in range(2):
        for j in range(48):
            mask = torch.zeros(2, 48, dtype=torch.bool)
            mask[layer, j] = True
            exact[layer, j] = ablation_delta(model, batches, mask)
    # Zeroing is a step of -1 in the scale: the first-order change is -attribution.
    r = torch.corrcoef(torch.stack([-attr.flatten(), exact.flatten()]))[0, 1]
    assert r > 0.95


def test_exact_relevance_is_single_neuron_ablation():
    model, batches = model_and_batches()
    rel = exact_relevance(model, batches, chunk=5)  # chunks that do not divide d_ff
    for layer, j in ((0, 0), (0, 47), (1, 13), (1, 30)):
        mask = torch.zeros(2, 48, dtype=torch.bool)
        mask[layer, j] = True
        assert rel[layer, j].item() == pytest.approx(ablation_delta(model, batches, mask), abs=1e-6)


def test_selection_and_overlap():
    scores = torch.tensor([[5.0, 1.0, 3.0, 0.0], [4.0, 2.0, 0.5, 6.0]])
    top = top_fraction(scores, 0.25)
    assert top.tolist() == [[True, False, False, False], [False, False, False, True]]
    assert top_fraction(scores, 0.5).sum() == 4
    rnd = random_like(top, seed=0)
    assert rnd.sum() == top.sum() and torch.equal(rnd, random_like(top, seed=0))
    mask = torch.zeros(4, 20, dtype=torch.bool)
    for row, n in zip(mask, [0, 3, 12, 20]):
        row[:n] = True
    matched = random_like(mask, seed=0, per_layer=True)
    assert torch.equal(matched.sum(1), mask.sum(1)) and not torch.equal(matched, mask)
    assert torch.equal(matched, random_like(mask, seed=0, per_layer=True))
    a = torch.tensor([True, True, False, False])
    b = torch.tensor([False, True, True, False])
    assert jaccard(a, b) == pytest.approx(1 / 3)
    assert jaccard(a, a) == 1.0
