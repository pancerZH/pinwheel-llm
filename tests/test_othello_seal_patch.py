"""The seal-removal pairs: T legal in A only through the sealed line, illegal once the seal is gone, still legal
after the null edit, every board canonical."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("nnsight")

from othello_seal_patch import find_pair, is_canonical, on_a_line
from pinwheel import othello


def random_boards(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        me, opp = othello.INIT_BLACK, othello.INIT_WHITE
        for _ in range(rng.randrange(6, 50)):
            sqs = othello.mask_to_sqs(othello.legal_moves(me, opp))
            if not sqs:
                break
            me, opp = othello.apply_move(me, opp, rng.choice(sqs))
            me, opp = opp, me
        me, opp, _ = othello.canonical(me, opp)
        out.append((me, opp))
    return out


def test_pairs_isolate_the_sealing_disc():
    rng = random.Random(1)
    pairs = [q for b in random_boards(300) if (q := find_pair(*b, rng))]
    assert len(pairs) > 50
    for q in pairs:
        t, seal, (o1, o2) = q["t"], q["seal"], q["line"]
        (me, opp), (me_b, opp_b), (me_c, opp_c) = q["A"], q["B"], q["C"]
        assert othello.legal_moves(me, opp) >> t & 1
        assert not othello.legal_moves(me_b, opp_b) >> t & 1
        assert othello.legal_moves(me_c, opp_c) >> t & 1
        assert me ^ me_b == 1 << seal and opp == opp_b and me >> seal & 1
        assert opp >> o1 & 1 and opp >> o2 & 1 and 2 * o1 == t + o2 and 2 * o2 == o1 + seal  # one straight line
        assert me ^ me_c == 1 << q["null"] and not on_a_line(q["null"], t)
        assert all(is_canonical(*b) for b in (q["A"], q["B"], q["C"]))

