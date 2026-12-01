import random

from pinwheel.tiles import (
    board_text, corner_player, empty_cells, expectimax_player, from_rows, legal_moves, max_tile, move, move_values, play,
    random_player, spawn, to_rows, transpose,
)


def slow_move(rows, m):
    """Reference move on lists of tile values."""
    def left(row):
        tiles, out, score = [v for v in row if v], [], 0
        while tiles:
            if len(tiles) > 1 and tiles[0] == tiles[1]:
                out.append(2 * tiles[0])
                score += 2 * tiles[0]
                tiles = tiles[2:]
            else:
                out.append(tiles.pop(0))
        return out + [0] * (4 - len(out)), score
    cols = [list(c) for c in zip(*rows)]
    lines = {"left": rows, "right": [r[::-1] for r in rows], "up": cols, "down": [c[::-1] for c in cols]}[m]
    done = [left(line) for line in lines]
    out = [line for line, _ in done]
    if m == "right":
        out = [r[::-1] for r in out]
    elif m == "up":
        out = [list(r) for r in zip(*out)]
    elif m == "down":
        out = [list(r) for r in zip(*[c[::-1] for c in out])]
    return out, sum(s for _, s in done)


def random_rows(rng):
    return [[rng.choice([0, 0, 0, 2, 4, 8, 16, 2048]) for _ in range(4)] for _ in range(4)]


def test_board_round_trip_and_transpose():
    rows = [[2, 0, 0, 4], [0, 8, 2, 0], [2048, 16, 4, 2], [0, 0, 0, 2]]
    b = from_rows(rows)
    assert to_rows(b) == rows
    assert to_rows(transpose(b)) == [list(c) for c in zip(*rows)]
    assert transpose(transpose(b)) == b
    assert max_tile(b) == 2048
    assert len(empty_cells(b)) == 7


def test_moves_match_a_slow_reference():
    rng = random.Random(0)
    for _ in range(2000):
        rows = random_rows(rng)
        for m in ("up", "down", "left", "right"):
            after, score = move(from_rows(rows), m)
            assert (to_rows(after), score) == slow_move(rows, m), (rows, m)


def test_merges_once_per_move():
    assert to_rows(move(from_rows([[2, 2, 2, 2], [4, 0, 4, 8], [2, 2, 4, 0], [0, 0, 0, 0]]), "left")[0]) == [
        [4, 4, 0, 0], [8, 8, 0, 0], [4, 4, 0, 0], [0, 0, 0, 0]]
    assert move(from_rows([[2, 2, 2, 2], [0] * 4, [0] * 4, [0] * 4]), "right")[1] == 8


def test_legal_moves_and_spawn():
    full = from_rows([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert legal_moves(full) == []
    assert legal_moves(from_rows([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])) == ["down", "right"]
    rng = random.Random(1)
    b = from_rows([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    for _ in range(50):
        c = spawn(b, rng)
        assert len(empty_cells(c)) == 14 and sum(v in (2, 4) for r in to_rows(c) for v in r) == 2


def test_games_end_and_expectimax_values_every_legal_move():
    game = play(corner_player, seed=0, record=True)
    assert game["moves"] == len(game["states"]) > 10 and legal_moves(game["board"]) == []
    b = from_rows([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    assert set(move_values(b, 1)) == {"down", "right"}
    one = from_rows([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 0]])
    assert set(move_values(one, 2)) == set(legal_moves(one))
    smart = [play(expectimax_player(1), seed=s)["score"] for s in range(3)]
    dumb = [play(random_player, seed=s)["score"] for s in range(3)]
    assert sum(smart) > 2 * sum(dumb)


def test_board_text_is_one_letter_per_cell_or_the_tile_values():
    b = from_rows([[2, 0, 0, 4], [0, 8, 2, 0], [2048, 16, 4, 2], [0, 0, 0, 2]])
    assert board_text(b) == " b a a c\n a d b a\n l e c b\n a a a b"
    assert board_text(b, numbers=True) == "2 0 0 4\n0 8 2 0\n2048 16 4 2\n0 0 0 2"


def test_board_text_in_another_alphabet():
    from pinwheel.tiles import ALPHABET, SHUFFLED
    b = from_rows([[2, 0, 0, 4], [0] * 4, [0] * 4, [0] * 4])
    assert sorted(SHUFFLED) == sorted(ALPHABET) and SHUFFLED != ALPHABET
    assert board_text(b, alphabet=SHUFFLED).split("\n")[0] == "".join(" " + SHUFFLED[e] for e in (1, 0, 0, 2))


def test_lookahead_text_shows_each_move_or_a_dash():
    from pinwheel.tiles import lookahead_text
    b = from_rows([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    text = lookahead_text(b)
    assert text.startswith(board_text(b) + "\n\nup: -\ndown:\n")
    assert "left:\n" + board_text(from_rows([[4, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])) in text


def test_think_text_writes_the_boards_then_the_answer():
    from pinwheel.tiles import afters_text, lookahead_text, think_text
    b = from_rows([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    assert lookahead_text(b) == board_text(b) + "\n\n" + afters_text(b)
    assert think_text(b, "left") == afters_text(b) + "\nAnswer: left"
