"""Path patching by hooks: recomputing a head from its own run changes nothing; taking every key and value of the
only layer's heads from another run gives that run's attention output at the last position."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("nnsight")

from othello_seal_paths import Paths
from pinwheel.model import GPT, GPTConfig


def tiny(n_layer):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, n_layer=n_layer, n_head=4, n_kv_head=2, d_model=32, d_ff=48, max_seq_len=16,
                    qk_norm=True, zero_init=False)
    return GPT(cfg).eval()


def test_recomputation_matches_the_model():
    m = tiny(2)
    P = Paths(m)
    x = torch.randint(64, (3, 10))
    base, cache = P.run(x, save=True)
    heads = [(l, h) for l in range(2) for h in range(4)]
    same, _ = P.run(x, patch=heads, source=cache, mask=torch.ones(3, 10, dtype=torch.bool))
    assert torch.allclose(same, base, atol=1e-5)
    none, _ = P.run(x, patch=heads, source=P.run(torch.randint(64, (3, 10)), save=True)[1],
                    mask=torch.zeros(3, 10, dtype=torch.bool))
    assert torch.allclose(none, base, atol=1e-5)


def test_all_keys_and_values_from_the_source():
    """One layer, the first token shared: with every key and value from the source, the last position's attention
    output is the source's whenever the queries agree, which they do when the last tokens match."""
    m = tiny(1)
    P = Paths(m)
    a = torch.randint(64, (2, 8))
    b = a.clone()
    b[:, 2] = (b[:, 2] + 1) % 64  # one earlier token differs; the last token (and its query) is the same
    la, ca = P.run(a, save=True)
    lb, cb = P.run(b, save=True)
    patched, _ = P.run(a, patch=[(0, h) for h in range(4)], source=cb, mask=torch.ones(2, 8, dtype=torch.bool))
    assert not torch.allclose(la, lb, atol=1e-4)
    assert torch.allclose(patched, lb, atol=1e-4)
