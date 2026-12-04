"""8x8 Othello (Reversi) 64-bit bitboard simulator, C alpha-beta + exact endgame teacher (stage 10).

Bit layout: sq = r * 8 + c, where r in 0..7 (rows '1'..'8') and c in 0..7 (cols 'a'..'h').
Standard Othello opening: d4/e5 White, e4/d5 Black; Black moves first.

Board representation (perspective-normalized so the side to move is always 'X' and opponent is 'O'):
  - Empty cell: '+' (not '.', '_' or '-' which tok8192 merges into multi-char tokens).
  - Side to move: 'X', opponent: 'O', optional legal-move marker: '*'.
  - Verified zero BPE merges in tok8192 across all 2/3/4-char combinations of {'+', 'X', 'O', '*'} and row prefixes.
  - Whole 8x8 board text is strictly 1 cell = 1 token (~100 tokens including header/question), shorter than Minesweeper.
  - Answer is standard algebraic coordinate 'a1'..'h8' (strictly 2 tokens in tok8192).
"""

from __future__ import annotations

import ctypes
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path

COLS = "abcdefgh"
ROWS = "12345678"
QUESTION = "Move?"

# Standard initial discs: d4 (27) & e5 (36) = White; e4 (28) & d5 (35) = Black
INIT_WHITE = (1 << 27) | (1 << 36)
INIT_BLACK = (1 << 28) | (1 << 35)

SQ_NAMES = tuple(f"{COLS[sq & 7]}{ROWS[sq >> 3]}" for sq in range(64))
NAME_TO_SQ = {name: sq for sq, name in enumerate(SQ_NAMES)}
_MOVE_RE = re.compile(r"\b([a-h][1-8])\b")

_LIB: ctypes.CDLL | None = None


def sq_name(sq: int) -> str:
    return SQ_NAMES[sq]


def parse_move(text: str) -> int | None:
    """Parse a model prediction like 'd3' into sq (0..63), or None if malformed."""
    s = text.strip().lower()
    if s in NAME_TO_SQ:
        return NAME_TO_SQ[s]
    m = _MOVE_RE.search(s)
    return NAME_TO_SQ[m.group(1)] if m else None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    here = Path(__file__).resolve().parent
    c_path = here / "othello_core.c"
    so_path = here / "_othello_core.so"

    need_build = (not so_path.exists()) or (so_path.stat().st_mtime < c_path.stat().st_mtime)
    if need_build:
        fd, tmp_name = tempfile.mkstemp(prefix="_othello_core_", suffix=".so", dir=str(here))
        os.close(fd)
        try:
            subprocess.run(
                ["cc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", tmp_name],
                check=True,
                capture_output=True,
                text=True,
            )
            os.replace(tmp_name, so_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    u64 = ctypes.c_uint64
    cint = ctypes.c_int
    cint_p = ctypes.POINTER(ctypes.c_int)
    cvoid_p = ctypes.c_void_p

    lib.othello_legal_moves.argtypes = [u64, u64]
    lib.othello_legal_moves.restype = u64

    lib.othello_flips.argtypes = [u64, u64, cint]
    lib.othello_flips.restype = u64

    lib.othello_engine_new.argtypes = []
    lib.othello_engine_new.restype = cvoid_p

    lib.othello_engine_free.argtypes = [cvoid_p]
    lib.othello_engine_free.restype = None

    lib.othello_engine_clear.argtypes = [cvoid_p]
    lib.othello_engine_clear.restype = None

    lib.othello_best_move.argtypes = [cvoid_p, u64, u64, cint, cint, cint_p, cint_p, cint_p]
    lib.othello_best_move.restype = cint

    lib.othello_greedy_move.argtypes = [u64, u64]
    lib.othello_greedy_move.restype = cint

    lib.othello_positional_move.argtypes = [u64, u64]
    lib.othello_positional_move.restype = cint

    _LIB = lib
    return lib


def legal_moves(me: int, opp: int) -> int:
    """Return 64-bit bitmask of legal moves for `me` against `opp`."""
    return int(_load_lib().othello_legal_moves(me, opp))


def flips(me: int, opp: int, sq: int) -> int:
    """Return 64-bit bitmask of opponent discs flipped by placing at `sq` (0 if illegal)."""
    return int(_load_lib().othello_flips(me, opp, sq))


def mask_to_sqs(mask: int) -> list[int]:
    out = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def apply_move(me: int, opp: int, sq: int) -> tuple[int, int]:
    """Apply legal move `sq` for `me`. Returns updated `(new_me, new_opp)` (same perspective)."""
    fl = flips(me, opp, sq)
    if not fl:
        raise ValueError(f"Illegal move {sq_name(sq)} ({sq})")
    return me | (1 << sq) | fl, opp ^ fl


def empties_count(me: int, opp: int) -> int:
    return 64 - (me | opp).bit_count()


def phase_name(me: int, opp: int, exact_empties: int = 12) -> str:
    emp = empties_count(me, opp)
    if emp > 44:
        return "opening"
    if emp <= exact_empties:
        return "endgame"
    return "midgame"


_K1, _K2, _K4 = 0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F


def transform(bb: int, t: int) -> int:
    """Apply symmetry t (0..7) of the square to a bitboard: transpose if t & 4, then mirror columns if t & 1,
    then mirror rows if t & 2. The rules are invariant under all 8; START_SYMS also keep the initial position."""
    if t & 4:  # (r, c) -> (c, r)
        x = 0x0F0F0F0F00000000 & (bb ^ (bb << 28))
        bb ^= x ^ (x >> 28)
        x = 0x3333000033330000 & (bb ^ (bb << 14))
        bb ^= x ^ (x >> 14)
        x = 0x5500550055005500 & (bb ^ (bb << 7))
        bb ^= x ^ (x >> 7)
    if t & 1:  # c -> 7 - c
        bb = ((bb >> 1) & _K1) | ((bb & _K1) << 1)
        bb = ((bb >> 2) & _K2) | ((bb & _K2) << 2)
        bb = ((bb >> 4) & _K4) | ((bb & _K4) << 4)
    if t & 2:  # r -> 7 - r
        bb = int.from_bytes(bb.to_bytes(8, "little"), "big")
    return bb


SYM_SQ = tuple(tuple(transform(1 << sq, t).bit_length() - 1 for sq in range(64)) for t in range(8))
SYM_INV_SQ = tuple(tuple(SYM_SQ[t].index(sq) for sq in range(64)) for t in range(8))
START_SYMS = (0, 3, 4, 7)  # identity, 180-degree turn, both diagonal reflections


def canonical(me: int, opp: int) -> tuple[int, int, int]:
    """The smallest `(me, opp)` over the 8 symmetries, and the symmetry t that gives it."""
    return min((transform(me, t), transform(opp, t), t) for t in range(8))


def board_text(me: int, opp: int, show_legal: bool = True) -> str:
    """Format canonical board from side-to-move perspective ('X' = me, 'O' = opp, '+' = empty, '*' = legal)."""
    lm = legal_moves(me, opp) if show_legal else 0
    lines = ["Othello", f"  {COLS}"]
    for r in range(8):
        row_chars = []
        base = r * 8
        for c in range(8):
            bit = 1 << (base + c)
            if me & bit:
                row_chars.append("X")
            elif opp & bit:
                row_chars.append("O")
            elif lm & bit:
                row_chars.append("*")
            else:
                row_chars.append("+")
        lines.append(f"{ROWS[r]}:{''.join(row_chars)}")
    return "\n".join(lines)


PROMPT_FORMATS = ("plain", "double", "blank", "moves", "flips")


def prompt_text(me: int, opp: int, fmt: str = "plain") -> str:
    """The raw board, and for the stage 11 format test more after it.

    plain: the board alone. double: the board written twice, so that in the second copy every cell's token comes after
    the whole board and can see all eight directions (under the causal mask a line's legality is otherwise computable
    only at its later end in the text). blank: double's control, the second copy with every cell '?': as many
    positions after the board, one per cell, but no board in them. moves: then the legal moves in reading order. flips: then each legal move with
    the discs it turns, a one-step lookahead as compact as the board allows (the board after a move follows from it).
    """
    board = board_text(me, opp, show_legal=False)
    if fmt == "plain":
        return board
    if fmt == "double":
        return f"{board}\n{board}"
    if fmt == "blank":
        lines = board.split("\n")
        return board + "\n" + "\n".join(lines[:2] + [line[:2] + "?" * 8 for line in lines[2:]])
    legal = mask_to_sqs(legal_moves(me, opp))
    if fmt == "moves":
        return f"{board}\nMoves: {' '.join(sq_name(sq) for sq in legal)}"
    if fmt == "flips":
        lines = [f"{sq_name(sq)}: {' '.join(sq_name(f) for f in mask_to_sqs(flips(me, opp, sq)))}" for sq in legal]
        return board + "\n" + "\n".join(lines)
    raise ValueError(f"unknown prompt format {fmt!r}")


class OthelloEngine:
    """Reusable C alpha-beta + exact endgame solver (one instance per worker process)."""

    def __init__(self):
        self._lib = _load_lib()
        self._ptr = self._lib.othello_engine_new()
        if not self._ptr:
            raise MemoryError("Failed to allocate Othello C engine")

    def close(self):
        if self._ptr:
            self._lib.othello_engine_free(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

    def best_move(
        self,
        me: int,
        opp: int,
        depth: int = 6,
        exact_empties: int = 12,
        all_scores: bool = False,
    ) -> tuple[int, int, bool, dict[int, int] | None]:
        """Return `(best_sq, best_score, is_exact, move_scores_or_None)`."""
        sc = ctypes.c_int(0)
        ex = ctypes.c_int(0)
        arr = (ctypes.c_int * 64)() if all_scores else None
        sq = self._lib.othello_best_move(
            self._ptr,
            me,
            opp,
            depth,
            exact_empties,
            ctypes.byref(sc),
            ctypes.byref(ex),
            arr,
        )
        scores_map = None
        if all_scores and arr is not None:
            lm = legal_moves(me, opp)
            scores_map = {s: int(arr[s]) for s in mask_to_sqs(lm)}
        return int(sq), int(sc.value), bool(ex.value), scores_map


def random_move(me: int, opp: int, rng: random.Random) -> int:
    sqs = mask_to_sqs(legal_moves(me, opp))
    return rng.choice(sqs) if sqs else -1


def greedy_move(me: int, opp: int) -> int:
    return int(_load_lib().othello_greedy_move(me, opp))


def positional_move(me: int, opp: int) -> int:
    return int(_load_lib().othello_positional_move(me, opp))


class OthelloGame:
    """Stateful 8x8 Othello game with automatic pass handling."""

    __slots__ = ("black", "white", "turn", "done", "plies")

    def __init__(self, black: int = INIT_BLACK, white: int = INIT_WHITE, turn: int = 0):
        self.black = black
        self.white = white
        self.turn = turn  # 0 = black, 1 = white
        self.done = False
        self.plies = 0
        self._sync_turn()

    def _sync_turn(self):
        me, opp = self.current_boards()
        if legal_moves(me, opp):
            return
        if legal_moves(opp, me):
            self.turn ^= 1
        else:
            self.done = True

    def current_boards(self) -> tuple[int, int]:
        """Return `(me, opp)` for the side currently to move."""
        return (self.black, self.white) if self.turn == 0 else (self.white, self.black)

    def legal_mask(self) -> int:
        if self.done:
            return 0
        me, opp = self.current_boards()
        return legal_moves(me, opp)

    def step(self, sq: int) -> bool:
        """Apply move `sq` for current side. Returns False if illegal or already done."""
        if self.done:
            return False
        me, opp = self.current_boards()
        fl = flips(me, opp, sq)
        if not fl:
            return False
        nme = me | (1 << sq) | fl
        nopp = opp ^ fl
        if self.turn == 0:
            self.black, self.white = nme, nopp
        else:
            self.white, self.black = nme, nopp
        self.plies += 1
        self.turn ^= 1
        self._sync_turn()
        return True

    def score(self) -> tuple[int, int]:
        """Return `(black_discs, white_discs)`."""
        return self.black.bit_count(), self.white.bit_count()

    def winner(self) -> int:
        """Return +1 if black wins, -1 if white wins, 0 for draw."""
        b, w = self.score()
        return 1 if b > w else (-1 if w > b else 0)


def choose_opponent_move(kind: str, eng: OthelloEngine, me: int, opp: int, rng: random.Random) -> int:
    if kind == "random":
        return random_move(me, opp, rng)
    if kind == "greedy":
        return greedy_move(me, opp)
    if kind == "positional":
        return positional_move(me, opp)
    if kind == "ab2":
        return eng.best_move(me, opp, depth=2, exact_empties=0)[0]
    if kind == "ab4":
        return eng.best_move(me, opp, depth=4, exact_empties=0)[0]
    if kind == "teacher":
        return eng.best_move(me, opp, depth=6, exact_empties=12)[0]
    raise ValueError(f"Unknown opponent kind: {kind}")


def play_teacher_game(
    eng: OthelloEngine,
    rng: random.Random,
    depth: int = 6,
    exact_empties: int = 12,
    rand_open_min: int = 4,
    rand_open_max: int = 8,
    mode: str = "mixed",
) -> list[tuple[int, int, int, str]]:
    """Play one game and return teacher-labelled non-forced positions `(me, opp, best_sq, phase)`.

    Modes:
      - 'self': teacher vs teacher after random opening.
      - 'mixed': samples a game archetype to cover both strong play and human-like blunders:
          50% noisy self-play (teacher with 10% random perturbation moves, labelled by teacher),
          20% teacher vs greedy,
          15% teacher vs positional,
          15% teacher vs ab2.
        On teacher's turns (and in noisy self-play, all non-opening turns) the position is labelled by the exact
        deterministic teacher (`depth`, `exact_empties`), skipping forced 1-move positions.
    """
    g = OthelloGame()
    open_plies = rng.randint(rand_open_min, rand_open_max)
    for _ in range(open_plies):
        if g.done:
            break
        me, opp = g.current_boards()
        sq = random_move(me, opp, rng)
        g.step(sq)

    archetype = "self"
    teacher_side = -1  # -1 means both sides are teacher
    eps = 0.0
    if mode == "mixed":
        u = rng.random()
        if u < 0.50:
            archetype = "self_noisy"
            eps = 0.10
        elif u < 0.70:
            archetype = "greedy"
            teacher_side = rng.randint(0, 1)
        elif u < 0.85:
            archetype = "positional"
            teacher_side = rng.randint(0, 1)
        else:
            archetype = "ab2"
            teacher_side = rng.randint(0, 1)
    elif mode != "self":
        raise ValueError(f"Unknown mode: {mode}")

    trace: list[tuple[int, int, int, str]] = []
    while not g.done:
        me, opp = g.current_boards()
        lm = legal_moves(me, opp)
        n_legal = lm.bit_count()

        if teacher_side == -1 or g.turn == teacher_side:
            if n_legal == 1:
                sq = lm.bit_length() - 1
            else:
                best_sq, _, _, _ = eng.best_move(me, opp, depth=depth, exact_empties=exact_empties)
                trace.append((me, opp, best_sq, phase_name(me, opp, exact_empties)))
                if eps > 0.0 and rng.random() < eps:
                    sq = random_move(me, opp, rng)
                else:
                    sq = best_sq
            g.step(sq)
        else:
            if n_legal == 1:
                sq = lm.bit_length() - 1
            else:
                sq = choose_opponent_move(archetype, eng, me, opp, rng)
            g.step(sq)

    return trace
