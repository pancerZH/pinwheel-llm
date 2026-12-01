"""A 2048-style sliding tile game on a bitboard, and players for it (stage 7).

The board is a 64-bit integer: 16 cells of 4 bits, each the tile's exponent (0 empty, 1 a 2, 11 a 2048). Row r is
bits 16r to 16r + 15, top row first; within a row, cell c is bits 4c to 4c + 3, left cell first. Every move is four
lookups in tables over all 65536 rows; up and down are left and right on the transposed board.

After each move a tile appears on a random empty cell: a 2 with probability 0.9, a 4 with 0.1. A move that changes
nothing is not legal; the game ends when no move is. The score adds the value of every tile a merge makes.

Players take (board, legal moves, rng) and return (move, info): random, greedy (the move that scores most now),
corner (the first legal move of down, left, right, up) and expectimax (search over moves and tiles to a depth, with
the heuristic of nneonneo's 2048-ai; info holds every legal move's value, for a student to learn from).

board_text is the board as the model reads it: one token per cell, the exponent as a letter (" a" empty, " b" a 2,
" l" a 2048), rows on lines of their own; with numbers=True the tile values instead ("2048 16 4 2"). Another alphabet
(16 letters, the i-th for exponent i) breaks the match between alphabetical order and tile size. lookahead_text adds
the board each move leads to.
"""

import random
import statistics
from collections import Counter

MOVES = ("up", "down", "left", "right")
QUESTION = "Which way?"
ALPHABET = "abcdefghijklmnop"
SHUFFLED = "".join(random.Random(0).sample(ALPHABET, 16))
ROW = 0xFFFF
REACHED = (256, 512, 1024, 2048, 4096, 8192, 16384)


def _line(x):
    return [(x >> (4 * i)) & 0xF for i in range(4)]


def _pack(line):
    return sum(e << (4 * i) for i, e in enumerate(line))


def _slide(line):
    """A row moved left: (row, score)."""
    tiles, out, score = [e for e in line if e], [], 0
    while tiles:
        if len(tiles) > 1 and tiles[0] == tiles[1] and tiles[0] < 15:
            out.append(tiles[0] + 1)
            score += 2 ** (tiles[0] + 1)
            tiles = tiles[2:]
        else:
            out.append(tiles.pop(0))
    return out + [0] * (4 - len(out)), score


def _heuristic(line):
    """nneonneo's row score: empty cells and merges are good, rows that are not monotonic and big tiles cost."""
    empty = line.count(0)
    merges, prev, run = 0, 0, 0
    for e in line:
        if not e:
            continue
        if e == prev:
            run += 1
        elif run:
            merges, run = merges + 1 + run, 0
        prev = e
    merges += 1 + run if run else 0
    left = sum(a**4 - b**4 for a, b in zip(line, line[1:]) if a > b)
    right = sum(b**4 - a**4 for a, b in zip(line, line[1:]) if a <= b)
    return 200000 + 270 * empty + 700 * merges - 47 * min(left, right) - 11 * sum(e**3.5 for e in line)


LEFT, RIGHT, SCORE_LEFT, SCORE_RIGHT, EMPTY, HEUR = [], [], [], [], [], []
for _x in range(1 << 16):
    _l = _line(_x)
    _row, _s = _slide(_l)
    LEFT.append(_pack(_row))
    SCORE_LEFT.append(_s)
    _row, _s = _slide(_l[::-1])
    RIGHT.append(_pack(_row[::-1]))
    SCORE_RIGHT.append(_s)
    EMPTY.append(_l.count(0))
    HEUR.append(_heuristic(_l))


def transpose(b):
    a = (b & 0xF0F00F0FF0F00F0F) | ((b & 0x0000F0F00000F0F0) << 12) | ((b & 0x0F0F00000F0F0000) >> 12)
    return (a & 0xFF00FF0000FF00FF) | ((a & 0x00FF00FF00000000) >> 24) | ((a & 0x00000000FF00FF00) << 24)


def _rows(b, table):
    return table[b & ROW] | table[(b >> 16) & ROW] << 16 | table[(b >> 32) & ROW] << 32 | table[b >> 48] << 48


def _sum(b, table):
    return table[b & ROW] + table[(b >> 16) & ROW] + table[(b >> 32) & ROW] + table[b >> 48]


def move(b, m):
    """The board after move m (before the new tile), and the score it makes."""
    if m == "left":
        return _rows(b, LEFT), _sum(b, SCORE_LEFT)
    if m == "right":
        return _rows(b, RIGHT), _sum(b, SCORE_RIGHT)
    t = transpose(b)
    table, score = (LEFT, SCORE_LEFT) if m == "up" else (RIGHT, SCORE_RIGHT)
    return transpose(_rows(t, table)), _sum(t, score)


def legal_moves(b):
    return [m for m in MOVES if move(b, m)[0] != b]


def empty_cells(b):
    return [i for i in range(16) if not (b >> (4 * i)) & 0xF]


def spawn(b, rng):
    return b | (1 if rng.random() < 0.9 else 2) << (4 * rng.choice(empty_cells(b)))


def max_tile(b):
    return 2 ** max(_line(b) + _line(b >> 16) + _line(b >> 32) + _line(b >> 48))


def from_rows(rows):
    """A board from 4 rows of tile values (0 for empty), top row first."""
    return sum((v.bit_length() - 1 if v else 0) << (16 * r + 4 * c) for r, row in enumerate(rows) for c, v in enumerate(row))


def to_rows(b):
    return [[2**e if e else 0 for e in _line(b >> (16 * r))] for r in range(4)]


def board_text(b, numbers=False, alphabet=ALPHABET):
    if numbers:
        return "\n".join(" ".join(map(str, row)) for row in to_rows(b))
    return "\n".join("".join(" " + alphabet[e] for e in _line(b >> (16 * r))) for r in range(4))


def afters_text(b):
    """What each move would leave of the board (before the new tile), "-" for a move that changes nothing."""
    lines = []
    for m in MOVES:
        after = move(b, m)[0]
        lines.append(f"{m}:\n{board_text(after)}" if after != b else f"{m}: -")
    return "\n".join(lines)


def lookahead_text(b):
    """The board, then what each move would leave: what a player that looks one move ahead sees (stage 7d)."""
    return f"{board_text(b)}\n\n{afters_text(b)}"


def think_text(b, m):
    """A worked answer that looks one move ahead before choosing m (stage 7d-b)."""
    return f"{afters_text(b)}\nAnswer: {m}"


def evaluate(b):
    return _sum(b, HEUR) + _sum(transpose(b), HEUR)


def random_player(b, legal, rng):
    return rng.choice(legal), None


def greedy_player(b, legal, rng):
    best = max(move(b, m)[1] for m in legal)
    return rng.choice([m for m in legal if move(b, m)[1] == best]), None


def corner_player(b, legal, rng):
    return next(m for m in ("down", "left", "right", "up") if m in legal), None


def move_values(b, depth, legal=None, min_prob=1e-4):
    """Expectimax value of every legal move: depth tiles are placed (and depth - 1 moves made) after it, then the
    heuristic scores the board. Tiles reached with probability below min_prob are not searched further."""
    cache = {}

    def chance(b, depth, prob):
        if depth == 0 or prob < min_prob:
            return evaluate(b)
        key = (b, depth)
        if key not in cache:
            cells = empty_cells(b)
            total = 0.0
            for i in cells:
                for e, p in ((1, 0.9), (2, 0.1)):
                    total += p * best(b | e << (4 * i), depth - 1, prob * p / len(cells))
            cache[key] = total / len(cells)
        return cache[key]

    def best(b, depth, prob):
        if depth == 0:
            return evaluate(b)
        values = [chance(after, depth, prob) for after in (move(b, m)[0] for m in MOVES) if after != b]
        return max(values, default=0.0)

    return {m: chance(move(b, m)[0], depth, 1.0) for m in (legal or legal_moves(b))}


def expectimax_player(depth):
    def player(b, legal, rng):
        values = move_values(b, depth, legal)
        return max(values, key=values.get), values
    return player


def play(player, seed, record=False, max_moves=None):
    """One game: score, max tile, moves made, and with record, every (board, legal moves, move, info) on the way."""
    rng = random.Random(seed)
    b, score, n, states = spawn(spawn(0, rng), rng), 0, 0, []
    while (legal := legal_moves(b)) and (max_moves is None or n < max_moves):
        m, info = player(b, legal, rng)
        if record:
            states.append((b, legal, m, info))
        b, s = move(b, m)
        b, score, n = spawn(b, rng), score + s, n + 1
    return {"score": score, "max_tile": max_tile(b), "moves": n, "board": b, "states": states}


def summary(games):
    """How far games of one player got: games are dicts with score, max_tile, moves and seconds."""
    moves = sum(g["moves"] for g in games)
    return {
        "games": len(games),
        "mean_score": statistics.mean(g["score"] for g in games),
        "median_score": statistics.median(g["score"] for g in games),
        "mean_moves": moves / len(games),
        "ms_per_move": 1000 * sum(g["seconds"] for g in games) / moves,
        "reached": {t: sum(g["max_tile"] >= t for g in games) / len(games) for t in REACHED},
        "max_tile": dict(sorted(Counter(g["max_tile"] for g in games).items())),
    }


def summary_line(name, r):
    return (f"{name:7} games {r['games']:5}  mean {r['mean_score']:8.0f}  median {r['median_score']:8.0f}  "
            f"moves {r['mean_moves']:6.0f}  {r['ms_per_move']:6.2f} ms/move  reached "
            + "  ".join(f"{t} {100 * v:.0f}%" for t, v in r["reached"].items()))
