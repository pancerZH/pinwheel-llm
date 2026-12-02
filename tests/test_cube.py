import random

from pinwheel import cube


def test_move_group_axioms():
    for face in cube.FACES:
        # 4 quarter turns = identity
        s = cube.SOLVED
        for _ in range(4):
            s = cube.apply_move(s, face)
        assert s == cube.SOLVED
        # X followed by X' = identity
        assert cube.apply_moves(cube.SOLVED, [face, f"{face}'"]) == cube.SOLVED
        # X2 == X + X
        assert cube.apply_move(cube.SOLVED, f"{face}2") == cube.apply_moves(cube.SOLVED, [face, face])
    # Famous order-105 commutator check: (R U)^105 == identity, (R U R' U')^6 == identity
    s = cube.SOLVED
    for _ in range(6):
        s = cube.apply_moves(s, "R U R' U'")
    assert s == cube.SOLVED
    s = cube.SOLVED
    for _ in range(105):
        s = cube.apply_moves(s, "R U")
    assert s == cube.SOLVED
    # Superflip-style sanity: invert_moves undoes scramble
    rng = random.Random(123)
    st, seq = cube.scramble(rng, 30)
    assert cube.apply_moves(st, cube.invert_moves(seq)) == cube.SOLVED


def test_simplify_moves():
    rng = random.Random(7)
    for _ in range(50):
        seq = [rng.choice(cube.MOVES) for _ in range(20)]
        simp = cube.simplify_moves(seq)
        assert cube.apply_moves(cube.SOLVED, seq) == cube.apply_moves(cube.SOLVED, simp)
        assert len(simp) <= len(seq)


def test_cfop_teacher_scrambles_and_uniform_states():
    rng = random.Random(0)
    # Test both random scrambles and uniform legal states
    for i in range(200):
        st = cube.random_state(rng) if i % 2 == 0 else cube.scramble(rng, 25)[0]
        trace = cube.solve_cfop(st)
        cur = st
        prev_stage_idx = -1
        for sb, name, moves in trace:
            assert sb == cur
            idx = cube.STAGES.index(name)
            assert idx > prev_stage_idx
            prev_stage_idx = idx
            cur = cube.apply_moves(cur, moves)
            # After stage `name`, that stage (and all earlier stages) must be solved
            nxt = cube.current_stage(cur)
            assert nxt is None or cube.STAGES.index(nxt) > idx
        assert cur == cube.SOLVED


def test_text_format_and_parser():
    rng = random.Random(99)
    st = cube.random_state(rng)
    txt = cube.state_text(st)
    lines = txt.splitlines()
    assert len(lines) == 6
    assert all(len(line.split()) == 10 for line in lines)  # "U:" + 9 stickers

    trace = cube.solve_cfop(st)
    for _, name, moves in trace:
        ans = cube.answer_text(name, moves)
        p_name, p_moves = cube.parse_answer(ans)
        assert p_name == name
        assert p_moves == moves

    assert cube.parse_answer("nonsense") == (None, None)
    assert cube.parse_answer("OLL: R X U") == ("OLL", None)
