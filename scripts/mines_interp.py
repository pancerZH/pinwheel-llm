"""Shared pieces for the Minesweeper interpretability scripts: boards, prompts, token positions and solver labels.

The prompt is the board text (rows a..i, columns 1..9, one token per cell), so cell s = 9 r + c sits at token
23 + 12 r + c. The answer is two tokens, the row letter (" a".." i") then the column digit ("1".."9"): the same
tokens Othello answers with, a letter first and a digit second, but here the letter names the row and the digit
the column. The teacher opens min(safe cells found by the single-cell rules) when there are any ("single"), else
the smallest frontier cell proven safe by the exact solver ("coupled"), else the least risky cell ("guess").
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from othello_probe import prompts  # noqa: F401  (generic: encodes any items with the chat template)
from pinwheel import mines

ROWS = "abcdefghi"
DIGITS = "123456789"


def cell_pos(s):
    return 23 + 12 * (s // 9) + s % 9


def visible(item):
    lines = [l for l in item["context"].splitlines() if l[:1] in ROWS and l[1:2] == ":"]
    return [-1 if ch == "#" else int(ch) for line in lines for ch in line[2:11]]


def answer_ids(tok):
    return [tok.token_to_id("Ġ" + r) for r in ROWS], [tok.token_to_id(d) for d in DIGITS]


def single_rules(vis):
    """Fixed point of the single-cell rules: (known safe, known mines)."""
    safe, mine = set(), set()
    clues = [i for i in range(81) if vis[i] > 0]
    changed = True
    while changed:
        changed = False
        for u in clues:
            m, rem = 0, []
            for nb in mines.NEIGHBORS[u]:
                if vis[nb] == -1:
                    if nb in mine:
                        m += 1
                    elif nb not in safe:
                        rem.append(nb)
            if not rem:
                continue
            if m == vis[u]:
                safe.update(rem)
                changed = True
            elif m + len(rem) == vis[u]:
                mine.update(rem)
                changed = True
    return safe, mine


def labels(item):
    """Per board: visible, single-rule safe set, known mines, all proven-safe cells, the teacher's cell and tier."""
    vis = visible(item)
    s1, m1 = single_rules(vis)
    _, _, all_safe, _ = mines.solve_step(vis, mines.N_MINES, full_safe=True)
    t = mines.NAME_TO_IDX[item["answers"][0]]
    return {"vis": vis, "single": s1, "mines": m1, "safe": set(all_safe) | s1, "target": t, "tier": item["subset"]}


def certifiers(lab, s):
    """The revealed clues next to safe cell s whose every mine is already known (each alone proves s safe)."""
    vis, mine = lab["vis"], lab["mines"]
    out = []
    for u in mines.NEIGHBORS[s]:
        if vis[u] > 0 and sum(1 for nb in mines.NEIGHBORS[u] if vis[nb] == -1 and nb in mine) == vis[u]:
            out.append(u)
    return out


@torch.no_grad()
def cell_logp(model, x, row_ids, col_ids, hooks_layer=None):
    """log P(cell) (B, 81) from 10 passes: the row letter, then each row's column digit. With hooks_layer, also the
    SwiGLU hidden of that layer at the last position: (B, F) at the letter step and (B, 9, F) at the digit step."""
    B = len(x)
    hs = []
    hook = None
    if hooks_layer is not None:
        hook = model.blocks[hooks_layer].mlp.w_down.register_forward_pre_hook(
            lambda m, a: hs.append(a[0][:, -1].float()))
    try:
        lr = torch.log_softmax(model(x)[:, -1].float(), -1)[:, row_ids]
        xr = torch.cat([x.repeat_interleave(9, 0), torch.tensor(row_ids, device=x.device).repeat(B)[:, None]], 1)
        lc = torch.log_softmax(model(xr)[:, -1].float(), -1)[:, col_ids].view(B, 9, 9)
    finally:
        if hook is not None:
            hook.remove()
    lp = (lr[:, :, None] + lc).reshape(B, 81)
    if hooks_layer is None:
        return lp
    return lp, hs[0], hs[1].view(B, 9, -1)


def ready_times(lab):
    """For each cell the single-cell rules settle (safe or mine), the earliest text position by which everything its
    proof reads has been written: a rule at clue u reads u's 3x3 block, plus the cells it relies on being known
    mines or safe. Minimised over proofs, iterating to a fixed point. A safe cell s with time <= s could be settled
    on its own token; later than s, only after it (like an Othello line whose later end is its sealing disc)."""
    vis = lab["vis"]
    known = {c: "mine" for c in lab["mines"]} | {c: "safe" for c in lab["single"]}
    T = {}
    block = {u: max([u, *mines.NEIGHBORS[u]]) for u in range(81) if vis[u] > 0}
    changed = True
    while changed:
        changed = False
        for u, bu in block.items():
            hid = [nb for nb in mines.NEIGHBORS[u] if vis[nb] == -1]
            mines_ = [nb for nb in hid if known.get(nb) == "mine" and nb in T]
            safes = [nb for nb in hid if known.get(nb) == "safe" and nb in T]
            rest = [nb for nb in hid if nb not in mines_ and nb not in safes]
            if not rest:
                continue
            if len(mines_) == vis[u]:  # every other hidden neighbour is safe
                t = max([bu, *(T[m] for m in mines_)])
                new = [nb for nb in rest if known.get(nb) == "safe"]
            elif len(mines_) + len(rest) == vis[u]:  # every unsettled hidden neighbour is a mine
                t = max([bu, *(T[m] for m in mines_), *(T[s] for s in safes)])
                new = [nb for nb in rest if known.get(nb) == "mine"]
            else:
                continue
            for nb in new:
                if t < T.get(nb, 10 ** 9):
                    T[nb] = t
                    changed = True
        # cells already timed can also be re-proved earlier: rerun the rules allowing them in `rest`
        for u, bu in block.items():
            hid = [nb for nb in mines.NEIGHBORS[u] if vis[nb] == -1]
            for nb in hid:
                if nb not in known:
                    continue
                others = [o for o in hid if o != nb]
                om = [o for o in others if known.get(o) == "mine" and o in T]
                os_ = [o for o in others if known.get(o) == "safe" and o in T]
                if len(om) + len(os_) < len(others):
                    continue
                if known[nb] == "safe" and len(om) == vis[u]:
                    t = max([bu, *(T[m] for m in om)])
                elif known[nb] == "mine" and len(om) + 1 == vis[u]:
                    t = max([bu, *(T[m] for m in om), *(T[s] for s in os_)])
                else:
                    continue
                if t < T.get(nb, 10 ** 9):
                    T[nb] = t
                    changed = True
    return T
