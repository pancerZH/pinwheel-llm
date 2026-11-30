import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from pinwheel.model import GPT, GPTConfig
from pinwheel.quant import QLinear, quantize

TINY = GPTConfig(vocab_size=512, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128, max_seq_len=64,
                 qk_norm=True)


@pytest.mark.parametrize("scheme", ["int8", "int4-g32"])
def test_rounding_error_is_at_most_half_a_step(scheme):
    torch.manual_seed(0)
    w = torch.randn(96, 64)
    m = QLinear(w, scheme)
    err = (m.weight() - w).abs()
    step = m.scale[:, None] if scheme == "int8" else m.scale.repeat_interleave(32, 1)
    assert (err <= step / 2 + 1e-6).all()
    assert err.max() > 0


@pytest.mark.parametrize("scheme", ["int8", "int4-g32"])
def test_cpu_kernel_matches_the_rounded_weights(scheme):
    torch.manual_seed(0)
    m = QLinear(torch.randn(96, 64), scheme)
    x = torch.randn(2, 3, 64)
    y = m(x)  # the int kernel
    assert y.shape == (2, 3, 96)
    torch.testing.assert_close(y, F.linear(x, m.weight()), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("scheme", ["int8", "int4-g32"])
def test_quantized_model_is_the_float_model_with_rounded_weights(scheme):
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    q = quantize(copy.deepcopy(model), scheme)
    assert not any(isinstance(m, nn.Linear) for m in q.blocks.modules())
    # The same function written as a float model: every linear weight replaced by its rounded copy.
    ref = copy.deepcopy(model)
    for (name, m), qm in zip(ref.blocks.named_modules(), q.blocks.modules()):
        if isinstance(m, nn.Linear):
            m.weight.data.copy_(qm.weight())
    ref.tok_emb.weight.data.copy_(q.head.weight())
    torch.testing.assert_close(q.tok_emb.weight, q.head.weight())  # still tied
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    with torch.no_grad():
        torch.testing.assert_close(q(x), ref(x), rtol=1e-4, atol=1e-4)
        assert (q(x) - model(x)).abs().max() > 1e-4  # rounding did change something
