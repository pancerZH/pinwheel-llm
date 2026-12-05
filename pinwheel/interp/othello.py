"""Othello pieces shared by the interpretability scripts: boards from the prompt text, token positions of the cells,
per-cell labels (legal through which line, sealing discs), seal-removal pairs, the model's log P of every square
(column then row) and the residual stream and neurons at cell tokens.

The prompt is the canonical board text, one token per cell: square s = 8 r + c (row r = '1'..'8', column c = 'a'..'h')
sits at token CELL0 + ROW_STRIDE r + c. The answer is two tokens, the column (" a".." h") and then the row ("1".."8").
"""

import random

import torch

from pinwheel.interp.common import prompts
from pinwheel.interp.hooks import capture
from pinwheel.othello import board_text, canonical, legal_moves

COLS, ROWS = "abcdefgh", "12345678"


DIRS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
CELL0, ROW_STRIDE = 15, 11  # token index of a1 in the prompt, and tokens per board line ("1:" + 8 cells + newline)


def boards(items):
    """(me, opp) bitboards from the text board: row r = '1'..'8', column c = 'a'..'h', square r * 8 + c."""
    out = []
    for it in items:
        lines = [l for l in it["context"].splitlines() if l[:1] in ROWS and l[1:2] == ":"]
        me = opp = 0
        for r, line in enumerate(lines):
            for c, ch in enumerate(line[2:10]):
                if ch == "X":
                    me |= 1 << (r * 8 + c)
                elif ch == "O":
                    opp |= 1 << (r * 8 + c)
        out.append((me, opp))
    return out


@torch.no_grad()
def square_logprobs(patcher, tokens, col_ids, row_ids, steer=()):
    """log P(square) (B, 64) = log P(column) + log P(row | column), with the same steering in all 9 passes, through a
    pinwheel.patching.Patcher."""
    from pinwheel.patching import Run  # nnsight, only for this
    B, T = tokens.shape
    end = torch.full((B,), T - 1, device=tokens.device)
    col = torch.log_softmax(patcher.run(Run(tokens, end), steer=steer)[0], -1)[:, col_ids]  # (B, 8)
    out = torch.zeros(B, 64, device=tokens.device)
    for c, cid in enumerate(col_ids):
        x = torch.cat([tokens, torch.full((B, 1), cid, device=tokens.device)], 1)
        row = torch.log_softmax(patcher.run(Run(x, end + 1), steer=steer)[0], -1)[:, row_ids]
        out[:, [r * 8 + c for r in range(8)]] = col[:, c : c + 1] + row
    return out


@torch.no_grad()
def square_lp(model, x, col_ids, row_ids):
    """log P(square) (B, 64) from 9 passes."""
    B = len(x)
    col = torch.log_softmax(model(x)[:, -1].float(), -1)[:, col_ids]
    out = torch.zeros(B, 64, device=x.device)
    for c, cid in enumerate(col_ids):
        xc = torch.cat([x, torch.full((B, 1), cid, device=x.device)], 1)
        row = torch.log_softmax(model(xc)[:, -1].float(), -1)[:, row_ids]
        out[:, [r * 8 + c for r in range(8)]] = col[:, c:c + 1] + row
    return out


def cell_pos(sq):
    return CELL0 + (sq // 8) * ROW_STRIDE + sq % 8


def is_canonical(me, opp):
    return canonical(me, opp) == (me, opp, 0)


def on_a_line(s, t):
    (r, c), (r2, c2) = divmod(s, 8), divmod(t, 8)
    return r == r2 or c == c2 or abs(r - r2) == abs(c - c2)


def direction(dr, dc):
    return "vertical" if dc == 0 else "horizontal" if dr == 0 else "diagonal"


def step_name(dr, dc):
    """Where the seal lies from T: up = towards row 1, left = towards column a."""
    return ({-1: "up", 1: "down"}.get(dr, "") + "-" * (dr != 0 and dc != 0) + {-1: "left", 1: "right"}.get(dc, ""))


NAMES = [step_name(dr, dc) for dr, dc in DIRS]


VISIBLE = [dr < 0 or (dr == 0 and dc < 0) for dr, dc in DIRS]  # the line runs to earlier tokens


def cell_labels(me, opp):
    """Per empty cell: (square, adj (8,), leg (8,)): the next cell in direction d is an opponent disc; the cell is
    legal through d."""
    out = []
    for s in range(64):
        if (me | opp) >> s & 1:
            continue
        r, c = divmod(s, 8)
        adj, leg = [], []
        for dr, dc in DIRS:
            rr, cc, n = r + dr, c + dc, 0
            while 0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1:
                rr, cc, n = rr + dr, cc + dc, n + 1
            adj.append(n > 0)
            leg.append(n > 0 and 0 <= rr < 8 and 0 <= cc < 8 and bool(me >> (rr * 8 + cc) & 1))
        out.append((s, adj, leg))
    return out


def seal_labels(me, opp):
    """Per own disc: (square, adj (8,), seals (8,)): the next cell in e is an opponent disc; the run ends at an empty
    cell."""
    out = []
    for s in range(64):
        if not me >> s & 1:
            continue
        r, c = divmod(s, 8)
        adj, seal = [], []
        for dr, dc in DIRS:
            rr, cc, n = r + dr, c + dc, 0
            while 0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1:
                rr, cc, n = rr + dr, cc + dc, n + 1
            adj.append(n > 0)
            seal.append(n > 0 and 0 <= rr < 8 and 0 <= cc < 8 and not (me | opp) >> (rr * 8 + cc) & 1)
        out.append((s, adj, seal))
    return out


def find_pair(me, opp, rng, n_opp=2):
    """One (T, seal, line, null) on this board, or None; see the module docstring. The line has n_opp opponent
    discs between T and the seal."""
    lm = legal_moves(me, opp)
    for t in rng.sample(range(64), 64):
        if not lm >> t & 1:
            continue
        r, c = divmod(t, 8)
        for dr, dc in rng.sample(DIRS, 8):
            cells = [(r + k * dr, c + k * dc) for k in range(1, n_opp + 2)]
            if not all(0 <= a < 8 and 0 <= b < 8 for a, b in cells):
                continue
            *line, seal = (a * 8 + b for a, b in cells)
            if not (all(opp >> o & 1 for o in line) and me >> seal & 1):
                continue
            me_b = me & ~(1 << seal)
            if legal_moves(me_b, opp) >> t & 1 or not is_canonical(me_b, opp):
                continue
            nulls = [s for s in range(64) if me >> s & 1 and not on_a_line(s, t)]
            rng.shuffle(nulls)
            for s in nulls:
                me_c = me & ~(1 << s)
                if legal_moves(me_c, opp) >> t & 1 and is_canonical(me_c, opp):
                    return {"t": t, "seal": seal, "line": line, "null": s, "dir": direction(dr, dc), "step": step_name(dr, dc),
                            "A": (me, opp), "B": (me_b, opp), "C": (me_c, opp)}
    return None


def find_pairs(items, n, seed=0, n_opp=2):
    """Up to n pairs, one per game, from canonical boards in random order."""
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    pairs, games = [], set()
    for it in items:
        game = it["id"].split("-", 1)[0]
        if game in games:
            continue
        (me, opp), = boards([it])
        if not is_canonical(me, opp):
            continue
        pair = find_pair(me, opp, rng, n_opp)
        if pair:
            pairs.append(pair)
            games.add(game)
            if len(pairs) == n:
                break
    return pairs


def tokens(tok, bbs, col_ids, t):
    """Prompt + the column token of T (B, 111); the row is read out at the last position."""
    items = [{"id": "x-0", "context": board_text(*b, show_legal=False), "question": "Move?", "answers": ["a1"]}
             for b in bbs]
    x = prompts(tok, items)
    return torch.cat([x, torch.tensor([col_ids[s % 8] for s in t])[:, None]], 1)


# Layer 9 MLP neurons that gate each row (column) at the row (column) step of 10e and 10b: othello_row_gates.py
# (AUROC >= 0.9 for "that cell of the asked column is legal").
ROW_GATES = {"1": [1017], "2": [351], "3": [484, 1720], "4": [898, 212], "5": [503], "6": [586], "7": [1422],
             "8": [268, 1404]}


COL_GATES = {"a": [1166], "b": [1541], "c": [1483], "d": [1358], "e": [1222], "f": [1411], "g": [974], "h": [1078]}



@torch.no_grad()
def collect_cells(model, tok, items, device, batch_size=128):
    """At every empty cell's token: the residual stream entering each layer and leaving the last (n, L + 1, D) and
    every layer's neurons (n, L, F), both float16 on the CPU; the square, adj (n, 8): the next cell in direction d
    is an opponent disc, leg (n, 8): legal through d, and legal (n,)."""
    L = len(model.blocks)
    bb = boards(items)
    x_all = prompts(tok, items)
    res, hid, labs = [], [], []
    for i in range(0, len(items), batch_size):
        x = x_all[i:i + batch_size].to(device)
        with capture(model, "resid", range(L + 1)) as rs, capture(model, "neurons", range(L)) as hs:
            model(x)
        bi, pi = [], []
        for j, (me, opp) in enumerate(bb[i:i + batch_size]):
            for s, adj, leg in cell_labels(me, opp):
                bi.append(j)
                pi.append(cell_pos(s))
                labs.append((s, adj, leg, legal_moves(me, opp) >> s & 1))
        bi, pi = torch.tensor(bi, device=device), torch.tensor(pi, device=device)
        res.append(torch.stack([rs[l][0][bi, pi] for l in range(L + 1)], 1).half().cpu())
        hid.append(torch.stack([hs[l][0][bi, pi] for l in range(L)], 1).half().cpu())
    sq = torch.tensor([s for s, _, _, _ in labs])
    adj = torch.tensor([a for _, a, _, _ in labs])
    leg = torch.tensor([g for _, _, g, _ in labs])
    legal = torch.tensor([bool(z) for _, _, _, z in labs])
    assert torch.equal(legal, leg.any(1)), "per-direction legality adds up to the engine's"
    return torch.cat(res), torch.cat(hid), sq, adj, leg, legal


@torch.no_grad()
def collect_discs(model, tok, items, device, batch_size=128):
    """At every own disc's token: the residual stream (n, L + 1, D) and neurons (n, L, F) as in collect_cells, adj
    (n, 8) and seal (n, 8) from seal_labels."""
    L = len(model.blocks)
    bb, x_all = boards(items), prompts(tok, items)
    res, hid, adj, seal = [], [], [], []
    for i in range(0, len(items), batch_size):
        x = x_all[i:i + batch_size].to(device)
        with capture(model, "resid", range(L + 1)) as rs, capture(model, "neurons", range(L)) as hs:
            model(x)
        bi, pi = [], []
        for j, (me, opp) in enumerate(bb[i:i + batch_size]):
            for s, a, z in seal_labels(me, opp):
                bi.append(j)
                pi.append(cell_pos(s))
                adj.append(a)
                seal.append(z)
        bi, pi = torch.tensor(bi, device=device), torch.tensor(pi, device=device)
        res.append(torch.stack([rs[l][0][bi, pi] for l in range(L + 1)], 1).half().cpu())
        hid.append(torch.stack([hs[l][0][bi, pi] for l in range(L)], 1).half().cpu())
    return torch.cat(res), torch.cat(hid), torch.tensor(adj), torch.tensor(seal)
