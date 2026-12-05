"""2048 pieces shared by the interpretability scripts: the 8 symmetries of the board (and how each maps a move), and
the token layout of the lookahead prompt (the board, then what each move would leave)."""

import torch

from pinwheel import tiles
from pinwheel.qa import prompt_ids

# a symmetry as (transpose first, mirror columns, mirror rows); turn_move maps the moves the same way
SYMS = [(t, c, r) for t in (0, 1) for c in (0, 1) for r in (0, 1)]


def turn_board(b, sym):
    t, c, r = sym
    if t:
        b = tiles.transpose(b)
    rows = [(b >> (16 * i)) & 0xFFFF for i in range(4)]
    if c:
        rows = [sum(((x >> (4 * j)) & 0xF) << (4 * (3 - j)) for j in range(4)) for x in rows]
    if r:
        rows = rows[::-1]
    return sum(x << (16 * i) for i, x in enumerate(rows))


def turn_move(m, sym):
    t, c, r = sym
    if t:
        m = {"up": "left", "left": "up", "down": "right", "right": "down"}[m]
    if c:
        m = {"left": "right", "right": "left"}.get(m, m)
    if r:
        m = {"up": "down", "down": "up"}.get(m, m)
    return m


def layout(tok, items):
    """Token ids (N, T) of prompts sharing one layout, and per block: its label token and its four row ends."""
    ids = [prompt_ids(tok, it["context"], it["question"]) for it in items]
    assert len({len(x) for x in ids}) == 1
    x = torch.tensor(ids)
    toks = [tok.id_to_token(int(t)) for t in ids[0]]
    nl = [i for i, t in enumerate(toks) if t == "Ċ"]
    blocks = []
    for m in tiles.MOVES:
        lab = toks.index("le" if m == "left" else m)
        lab_end = next(i for i in nl if i > lab)  # the newline after "move:"
        rows = [i for i in nl if i > lab_end][:4]  # the newline ending each of the block's rows
        blocks.append({"label": lab, "rows": [r - 1 for r in rows],
                       "cells": [i for i in range(lab_end + 1, rows[3]) if toks[i] != "Ċ"]})
        assert len(blocks[-1]["cells"]) == 16
    return x, blocks
