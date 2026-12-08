import numpy as np

from pinwheel import life


def board(rows):
    return np.array([[c == "#" for c in r] for r in rows])


def test_blinker_glider_block():
    b = np.zeros((10, 10), bool)
    b[4, 3:6] = True
    assert (life.step(life.step(b)) == b).all() and not (life.step(b) == b).all()
    blk = np.zeros((10, 10), bool)
    blk[2:4, 2:4] = True
    assert (life.step(blk) == blk).all()
    g = np.zeros((10, 10), bool)
    for r, c in life.PATTERNS["glider"]:
        g[r + 1, c + 1] = True
    g4 = g
    for _ in range(4):
        g4 = life.step(g4)
    assert (g4 == np.roll(g, (1, 1), (0, 1))).all()


def test_dead_edge_and_torus():
    b = np.zeros((10, 10), bool)
    b[0, 0:3] = True  # a blinker on the top edge loses its upper half
    assert life.step(b).sum() == 2
    assert life.step(b, torus=True).sum() == 3


def test_rules_and_batch():
    assert life.parse_rule("B36/S23") == ({3, 6}, {2, 3})
    rng = np.random.default_rng(0)
    stack = rng.random((7, 10, 10)) < 0.4
    batch = life.step(stack, "B36/S23")
    assert all((batch[i] == life.step(stack[i], "B36/S23")).all() for i in range(7))
    # a dead cell with six live neighbours: born under HighLife, not under Conway
    b = board(["###", "+++", "###"])
    assert life.step(b, "B36/S23")[1, 1] and not life.step(b)[1, 1]


def test_text_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        kind, age, b = life.random_board(rng)
        assert kind in ("soup", "pattern") and 0 <= age <= 60
        assert (life.parse_board(life.answer_text(b)) == b).all()
        assert (life.parse_board(life.prompt_context(b)) == b).all()
    assert life.parse_board("After\n+#+") is None
