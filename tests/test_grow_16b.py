import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from grow_16b import assemble_from_units, window_neurons

from pinwheel.model import GPT, GPTConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the grower builds its models on the GPU")


def tiny():
    cfg = {"vocab_size": 64, "n_layer": 3, "n_head": 2, "n_kv_head": 1, "d_model": 16, "d_ff": 24, "max_seq_len": 32}
    torch.manual_seed(0)
    return GPT(GPTConfig(**cfg)).state_dict(), cfg


def unit(gen, d, n_prev, n_cur, scale):
    """A unit with random neurons in blocks B-1 and B; scale multiplies what they write."""
    rnd = lambda n: torch.randn(n, d, generator=gen)
    prev = (rnd(n_prev), rnd(n_prev), scale * torch.randn(d, n_prev, generator=gen)) if n_prev else None
    return {"prev": prev, "cur": (rnd(n_cur), rnd(n_cur), scale * torch.randn(d, n_cur, generator=gen))}


@cuda
def test_no_units_is_the_base_bit_for_bit():
    sd, cfg = tiny()
    _, sd2, cfg2 = assemble_from_units(sd, cfg, 1, [])
    assert cfg2 == cfg and sd2.keys() == sd.keys() and all(torch.equal(sd[k], sd2[k]) for k in sd)


@cuda
def test_units_that_write_nothing_change_no_output():
    """Up to rounding: every block's MLP gets the extra (zero) neurons, which can change a matmul's summation order."""
    sd, cfg = tiny()
    gen = torch.Generator().manual_seed(1)
    base, _, _ = assemble_from_units(sd, cfg, 1, [])
    silent, _, cfg2 = assemble_from_units(sd, cfg, 1, [unit(gen, 16, 2, 4, 0.0), unit(gen, 16, 0, 4, 0.0)])
    assert cfg2["n_layer"] == 4 and cfg2["d_ff"] == 24 + 8  # the inserted block; the wider of B-1 (2) and B (8)
    x = torch.randint(0, 64, (2, 10), device="cuda")
    with torch.no_grad():
        assert torch.allclose(base(x), silent(x), atol=1e-5, rtol=0)


@cuda
def test_writing_units_change_the_output():
    sd, cfg = tiny()
    gen = torch.Generator().manual_seed(2)
    base, _, _ = assemble_from_units(sd, cfg, 1, [])
    grown, _, _ = assemble_from_units(sd, cfg, 1, [unit(gen, 16, 2, 2, 1.0)])
    x = torch.randint(0, 64, (2, 10), device="cuda")
    with torch.no_grad():
        assert not torch.allclose(base(x), grown(x))


def test_window_neurons_write_e_inside_the_window_only():
    d = 4
    w_z, w_c, w_e = torch.eye(d)[0], torch.eye(d)[1], torch.eye(d)[2]
    gate, up = window_neurons(w_z, w_c, w_e, 1.0, 0.05, 2.0, 0.05, 20.0)
    assert gate.shape == up.shape == (4, d)

    def act(z, e=1.5):
        x = torch.tensor([z, 1.0, e, 0.0])  # z / c = z, with the constant c = 1
        return (torch.nn.functional.silu(gate @ x) * (up @ x)).sum().item()

    assert act(1.5) == pytest.approx(1.5, rel=0.02)
    assert abs(act(0.5)) < 0.02 and abs(act(2.5)) < 0.02

