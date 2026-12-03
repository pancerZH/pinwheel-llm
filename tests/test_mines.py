import random

from pinwheel import mines


def test_new_game_and_flood_fill():
    rng = random.Random(0)
    for _ in range(50):
        g = mines.MinesGame.new(rng)
        assert len(g.mines) == mines.N_MINES
        assert mines.CENTER not in g.mines
        assert all(nb not in g.mines for nb in mines.NEIGHBORS[mines.CENTER])
        assert g.visible[mines.CENTER] == 0
        assert g.revealed >= 9


def test_board_text_and_parser():
    g = mines.MinesGame.new(random.Random(1))
    txt = mines.board_text(g.visible)
    lines = txt.splitlines()
    assert lines[0] == "Mines: 10"
    assert lines[1] == "  123456789"
    assert len(lines) == 11
    assert all(len(l) == 11 and l[1] == ":" for l in lines[2:])
    assert mines.parse_move("d4") == 3 * 9 + 3
    assert mines.parse_move("a1") == 0
    assert mines.parse_move("i9") == 80
    assert mines.parse_move("j1") is None
    assert mines.parse_move("nonsense") is None


def test_coupled_121_deduction():
    # Classic 1-2-1 along top edge: row 0 hidden, row 1 revealed [1, 2, 1] surrounded by 0s
    # Cells (0,0), (0,1), (0,2) must be [mine, safe, mine] -> coupled deduction finds (0,1) = a2 safe!
    vis = [0] * mines.N_CELLS
    for c in range(3):
        vis[c] = -1  # a1, a2, a3 hidden
    vis[9 + 0] = 1
    vis[9 + 1] = 2
    vis[9 + 2] = 1
    move, tier, safe, prob = mines.solve_step(vis, n_mines=2, full_safe=True)
    assert tier == "coupled"
    assert move == 1  # a2
    assert safe == {1}
    assert prob == 0.0


def test_teacher_plays_cleanly():
    rng = random.Random(42)
    wins = 0
    for _ in range(100):
        won, trace = mines.play_teacher_game(rng)
        wins += int(won)
        assert len(trace) >= 1
    assert wins >= 80


def test_guess_credits_any_minimum_risk_coordinate(monkeypatch):
    from scripts import mines_eval

    board = [-1] * mines.N_CELLS
    risks = {}
    gold, tier, _, minimum = mines.solve_step(board, guess_risks=risks)
    assert tier == "guess" and gold == 0
    assert len(risks) == mines.N_CELLS and set(risks.values()) == {minimum}
    monkeypatch.setattr(mines, "play_teacher_game", lambda rng: (True, [(board, gold, tier, minimum)]))
    monkeypatch.setattr(mines_eval, "prompt_ids", lambda *args: [])
    monkeypatch.setattr(mines_eval, "greedy_answers", lambda *args, **kwargs: ["b2", "invalid"])
    guess = mines_eval.evaluate_isolated_tiers(None, None, [1, 2])["guess"]
    assert (guess["n"], guess["exact_teacher"], guess["min_risk_ok"], guess["invalid"]) == (2, 0, 1, 1)
    assert guess["chosen_risk_sum"] == guess["min_risk_sum"] == minimum
