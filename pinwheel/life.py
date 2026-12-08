"""Conway's Game of Life and its Life-like relatives (stage 17): boards, rules, one token per cell, random boards.

A Life-like rule Bxx/Syy says which counts of live neighbours (of a cell's eight) bring a dead cell to life (B) and
keep a live cell alive (S); every other cell is dead in the next generation. Conway's Life is B3/S23. The board is
10x10 and the cells beyond its edge are always dead, unless torus is asked for.

Text: a header line, then one line per row, '+' a dead cell and '#' a live one; each is one token of the 8k
tokenizer, so a row is 10 tokens and its newline, and the cell above or below is 11 tokens away.
"""

import numpy as np

SIZE = 10
DEAD, ALIVE = "+", "#"
HEADER = "Life"
QUESTION = "Step?"
ANSWER_HEADER = "After"  # " After" is one token; " Next" is two
CONWAY = "B3/S23"

# Small patterns, live cells as (row, column).
PATTERNS = {
    "block": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "beehive": [(0, 1), (0, 2), (1, 0), (1, 3), (2, 1), (2, 2)],
    "loaf": [(0, 1), (0, 2), (1, 0), (1, 3), (2, 1), (2, 3), (3, 2)],
    "boat": [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1)],
    "blinker": [(0, 0), (0, 1), (0, 2)],
    "toad": [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)],
    "beacon": [(0, 0), (0, 1), (1, 0), (2, 3), (3, 2), (3, 3)],
    "glider": [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
    "lwss": [(0, 1), (0, 4), (1, 0), (2, 0), (2, 4), (3, 0), (3, 1), (3, 2), (3, 3)],
    "r_pentomino": [(0, 1), (0, 2), (1, 0), (1, 1), (2, 1)],
    "diehard": [(0, 6), (1, 0), (1, 1), (2, 1), (2, 5), (2, 6), (2, 7)],
    "acorn": [(0, 1), (1, 3), (2, 0), (2, 1), (2, 4), (2, 5), (2, 6)],
}


def parse_rule(rule: str) -> tuple[frozenset[int], frozenset[int]]:
    """'B36/S23' -> ({3, 6}, {2, 3})."""
    b, s = rule.upper().split("/")
    assert b[0] == "B" and s[0] == "S", rule
    return frozenset(map(int, b[1:])), frozenset(map(int, s[1:]))


def neighbours(boards: np.ndarray, torus: bool = False) -> np.ndarray:
    """Live neighbours of every cell, over the last two axes (one board or a stack of them)."""
    b = boards.astype(np.uint8)
    if torus:
        return sum(np.roll(b, (dr, dc), (-2, -1)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
    h, w = b.shape[-2:]
    p = np.pad(b, [(0, 0)] * (b.ndim - 2) + [(1, 1), (1, 1)])
    return sum(p[..., 1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)


def step(boards: np.ndarray, rule: str = CONWAY, torus: bool = False) -> np.ndarray:
    """The next generation (bool) of one board or a stack of them."""
    born, survive = parse_rule(rule)
    n = neighbours(boards, torus)
    alive = boards.astype(bool)
    return np.where(alive, np.isin(n, list(survive)), np.isin(n, list(born)))


def board_text(board: np.ndarray) -> str:
    return "\n".join("".join(ALIVE if v else DEAD for v in row) for row in board)


def prompt_context(board: np.ndarray) -> str:
    return f"{HEADER}\n{board_text(board)}"


def answer_text(board: np.ndarray) -> str:
    return f"{ANSWER_HEADER}\n{board_text(board)}"


def parse_board(text: str, size: int = SIZE) -> np.ndarray | None:
    """The board in an answer: its first `size` lines of exactly `size` cells, or None if there are not that many."""
    rows = [l for l in text.strip().splitlines() if len(l) == size and set(l) <= {DEAD, ALIVE}]
    if len(rows) < size:
        return None
    return np.array([[c == ALIVE for c in r] for r in rows[:size]])


def place(board: np.ndarray, cells, rng: np.random.Generator) -> None:
    """OR a pattern into the board at a random position, turned and mirrored at random (clipped at the edge)."""
    pts = np.array(cells)
    for _ in range(rng.integers(4)):
        pts = np.stack([pts[:, 1], -pts[:, 0]], 1)
    if rng.random() < 0.5:
        pts[:, 1] = -pts[:, 1]
    pts -= pts.min(0)
    h, w = board.shape
    r0 = rng.integers(-1, h - pts[:, 0].max() + 1)
    c0 = rng.integers(-1, w - pts[:, 1].max() + 1)
    for r, c in pts + (r0, c0):
        if 0 <= r < h and 0 <= c < w:
            board[r, c] = True


def random_start(rng: np.random.Generator, size: int = SIZE) -> tuple[str, np.ndarray]:
    """(kind, board) before any evolution: a random soup over the board or a part of it, or 1-3 known patterns."""
    board = np.zeros((size, size), bool)
    if rng.random() < 0.15:
        names = list(PATTERNS)
        for _ in range(rng.integers(1, 4)):
            place(board, PATTERNS[names[rng.integers(len(names))]], rng)
        return "pattern", board
    d = rng.uniform(0.05, 0.65)
    if rng.random() < 0.5:
        board[:] = rng.random((size, size)) < d
    else:
        h, w = rng.integers(3, size + 1, 2)
        r, c = rng.integers(0, size - h + 1), rng.integers(0, size - w + 1)
        board[r : r + h, c : c + w] = rng.random((h, w)) < d
    return "soup", board


def random_board(rng: np.random.Generator, rule: str = CONWAY, max_age: int = 60, size: int = SIZE):
    """(kind, age, board): a random start evolved for `age` generations (0 for 30% of boards, else 1..max_age). A board
    that dies out is taken at its last generation with a live cell, so empty boards stay rare."""
    kind, board = random_start(rng, size)
    age = 0 if rng.random() < 0.3 else int(rng.integers(1, max_age + 1))
    for t in range(age):
        nxt = step(board, rule)
        if not nxt.any():
            age = t
            break
        board = nxt
    return kind, age, board
