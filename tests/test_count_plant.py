import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from count_plant import FWD, KMAX, LINES, N_PROBE, line_count, opposite, part_labels, wiring  # noqa: E402

from pinwheel.interp.othello import NAMES  # noqa: E402


def random_board(rng):
    me = opp = 0
    for s in range(64):
        z = rng.random()
        if z < 0.3:
            me |= 1 << s
        elif z < 0.65:
            opp |= 1 << s
    return me, opp


def test_opposite_pairs_every_line():
    assert {opposite(d) for d in FWD} | set(FWD) == set(NAMES)
    assert all(opposite(opposite(d)) == d for d in NAMES)


def test_the_wiring_adds_up_each_squares_lines():
    rng = random.Random(0)
    for _ in range(200):
        me, opp = random_board(rng)
        y = part_labels(me, opp)
        for rule, lines in LINES.items():
            assert torch.equal(y.view(-1) @ wiring(lines), line_count(me, opp, lines)), rule


def test_a_disc_seals_each_direction_at_one_length_at_most():
    rng = random.Random(1)
    for _ in range(100):
        y = part_labels(*random_board(rng))
        discs = y[:, len(FWD):].view(64, len(FWD), KMAX)
        assert discs.sum(-1).max() <= 1
        assert y.shape == (64, N_PROBE)


def test_the_cell8_wiring_adds_up_each_squares_lines_in_place():
    rng = random.Random(2)
    for _ in range(100):
        me, opp = random_board(rng)
        y = part_labels(me, opp, "cell8")
        assert y.shape == (64, 8)
        for rule, lines in LINES.items():
            assert torch.equal(y.view(-1) @ wiring(lines, "cell8"), line_count(me, opp, lines)), rule
