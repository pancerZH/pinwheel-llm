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


@pytest.mark.parametrize("n_opp", [1, 2, 3])
def test_pairs_isolate_the_sealing_disc(n_opp):
    rng = random.Random(1)
    pairs = [q for b in random_boards(300) if (q := find_pair(*b, rng, n_opp))]
    assert len(pairs) > 20
    for q in pairs:
        t, seal, line = q["t"], q["seal"], q["line"]
        (me, opp), (me_b, opp_b), (me_c, opp_c) = q["A"], q["B"], q["C"]
        assert othello.legal_moves(me, opp) >> t & 1
        assert not othello.legal_moves(me_b, opp_b) >> t & 1
        assert othello.legal_moves(me_c, opp_c) >> t & 1
        assert me ^ me_b == 1 << seal and opp == opp_b and me >> seal & 1
        assert len(line) == n_opp and all(opp >> o & 1 for o in line)
        (r, c), (r1, c1) = divmod(t, 8), divmod(([*line, seal])[0], 8)
        dr, dc = r1 - r, c1 - c  # one straight line of adjacent cells, in a direction that matches q["dir"]
        assert max(abs(dr), abs(dc)) == 1
        assert [*line, seal] == [(r + k * dr) * 8 + c + k * dc for k in range(1, n_opp + 2)]
        assert q["dir"] == ("vertical" if dc == 0 else "horizontal" if dr == 0 else "diagonal")
        assert q["step"] == {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right", (-1, -1): "up-left",
                             (-1, 1): "up-right", (1, -1): "down-left", (1, 1): "down-right"}[(dr, dc)]
        assert me ^ me_c == 1 << q["null"] and not on_a_line(q["null"], t)
        assert all(is_canonical(*b) for b in (q["A"], q["B"], q["C"]))

