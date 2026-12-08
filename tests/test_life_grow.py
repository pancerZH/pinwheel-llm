import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from life_grow import best_interval, kmeans2  # noqa: E402
from life_rule_write import best_threshold, entry_masks  # noqa: E402


def test_best_interval_and_threshold():
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert best_interval(s, np.array([-1, 1, 1, -1, -1, -1])) == (0.15000000000000002, 0.35, 2)  # a window
    assert best_interval(s, np.array([-1, -1, -1, 1, 1, 1]))[1] == np.inf  # a rising step
    assert best_interval(s, np.array([1, 1, -1, -1, -1, -1]))[0] == -np.inf  # a falling step
    assert best_interval(s, -np.ones(6, int))[2] == 0
    assert best_threshold(np.array([0.9, 0.8, 0.7, 0.1]), np.array([1, 1, 0, 0], bool)) == 0.75
    assert best_threshold(np.array([0.9, 0.1]), np.array([0, 1], bool)) == float("inf")


def test_kmeans2_splits_two_blobs():
    rng = np.random.default_rng(0)
    Z = np.concatenate([rng.normal(0, 0.1, (50, 8)), rng.normal(3, 0.1, (30, 8))])
    lab = kmeans2(Z)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:])) == 1 and lab[0] != lab[-1]


def test_rise_neurons_make_a_step():
    # what Grower.pair compiles: e rise(e, z, lo, hi, k) from two SwiGLU neurons, with e standing in for the constant
    e, z = torch.ones(5), torch.tensor([0.0, 0.89, 0.9, 0.91, 2.0])
    lo, hi = 0.89, 0.91
    k = 20 / (hi - lo)
    out = (F.silu(k * (z - lo * e)) - F.silu(k * (z - hi * e))) * e / (k * (hi - lo))
    assert out[0] < 1e-3 and out[-1] > 0.999 and 0.3 < out[2] < 0.7


class _B:
    def __init__(self, boards):
        from pinwheel import life
        self.state = np.stack(boards)
        self.count = np.stack([life.neighbours(b) for b in boards])


def test_entry_masks_highlife():
    b = np.zeros((10, 10), bool)
    b[0, 0:3] = True
    b[2, 0:3] = True  # (1, 1) is dead with six live neighbours
    m = entry_masks(_B([b]), "B3/S23", "B36/S23")[0]
    assert m[1, 1] == 1 and (m != 0).sum() == 1
