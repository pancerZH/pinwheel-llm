"""9x9 Beginner Minesweeper (10 mines) simulator and exact CSP + probability teacher (stage 9).

Standard Windows beginner rules:
  - 9x9 board (81 cells, rows a..i, cols 1..9), 10 mines.
  - First click is fixed at center e5 (r=4, c=4) with the 3x3 neighborhood around e5 guaranteed mine-free, so every
    game begins with an open zero-region and an active deduction frontier.
  - Each step opens one unrevealed cell (coordinate like "d4", 2 tokens in tok8192); no flagging is required.
  - Board text uses '#' for unrevealed cells and '0'..'8' for revealed counts, with NO spaces between cells: in
    tok8192 every cell is strictly 1 token (11 per row incl. "a:", 126 tokens for the whole board text), completely
    disjoint from 2048 (' a'..' p') and Rubik's cube (' W'/' Y'/...).

Exact teacher (solve_step):
  1. Tier 'single': iterative single-cell deduction (mine count == clue or unrevealed == clue).
  2. Tier 'coupled': exact backtracking enumeration per connected frontier component + global mine-count DP over
     remaining interior cells, finding all 100%-safe cells from coupled constraints (e.g. 1-2-1) or global count.
  3. Tier 'guess': when no cell has P(mine) == 0, picks the exact minimum P(mine) cell (ties: frontier first, then
     lexicographically smallest coordinate).
"""

from __future__ import annotations

import math
import random
from collections import deque

H = 9
W = 9
N_CELLS = H * W
N_MINES = 10
ROWS = "abcdefghi"
CENTER = 4 * W + 4  # e5
QUESTION = "Safe cell?"


def cell_name(idx: int) -> str:
    return f"{ROWS[idx // W]}{(idx % W) + 1}"


CELL_NAMES = tuple(cell_name(i) for i in range(N_CELLS))
NAME_TO_IDX = {name: i for i, name in enumerate(CELL_NAMES)}


def _build_neighbors() -> tuple[tuple[int, ...], ...]:
    out = []
    for r in range(H):
        for c in range(W):
            nb = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W:
                        nb.append(nr * W + nc)
            out.append(tuple(nb))
    return tuple(out)


NEIGHBORS = _build_neighbors()
_CENTER_SAFE = frozenset((CENTER, *NEIGHBORS[CENTER]))
_MINE_POOL = tuple(i for i in range(N_CELLS) if i not in _CENTER_SAFE)


class MinesGame:
    """One 9x9 Minesweeper game initialized with center e5 opened."""

    __slots__ = ("mines", "counts", "visible", "revealed", "done", "won")

    def __init__(self, mines: frozenset[int]):
        self.mines = mines
        counts = [0] * N_CELLS
        for m in mines:
            for nb in NEIGHBORS[m]:
                counts[nb] += 1
        self.counts = tuple(counts)
        self.visible = [-1] * N_CELLS
        self.revealed = 0
        self.done = False
        self.won = False
        self.open(CENTER)

    @classmethod
    def new(cls, rng: random.Random) -> MinesGame:
        return cls(frozenset(rng.sample(_MINE_POOL, N_MINES)))

    def open(self, idx: int) -> str:
        """Reveal cell `idx`. Returns 'win', 'boom', 'ok', or 'noop'."""
        if self.done or self.visible[idx] != -1:
            return "noop"
        if idx in self.mines:
            self.done = True
            self.won = False
            return "boom"
        q = deque([idx])
        self.visible[idx] = self.counts[idx]
        self.revealed += 1
        while q:
            u = q.popleft()
            if self.counts[u] == 0:
                for nb in NEIGHBORS[u]:
                    if self.visible[nb] == -1 and nb not in self.mines:
                        self.visible[nb] = self.counts[nb]
                        self.revealed += 1
                        if self.counts[nb] == 0:
                            q.append(nb)
        if self.revealed == N_CELLS - len(self.mines):
            self.done = True
            self.won = True
            return "win"
        return "ok"


def board_text(visible: list[int] | tuple[int, ...], n_mines: int = N_MINES) -> str:
    """Format 9x9 visible board with aligned header and row labels (constant stride = 12 tokens/row in tok8192)."""
    lines = [f"Mines: {n_mines}", "  123456789"]
    for r in range(H):
        row = visible[r * W : (r + 1) * W]
        lines.append(f"{ROWS[r]}:" + "".join("#" if v < 0 else str(v) for v in row))
    return "\n".join(lines)


def parse_move(text: str) -> int | None:
    """Parse model output coordinate like 'd4' -> cell index 0..80, or None if invalid."""
    tok = text.strip().split()
    if not tok:
        return None
    return NAME_TO_IDX.get(tok[0])


# ---------------------------------------------------------------------------
# Exact CSP + Global Mine Count Probability Solver
# ---------------------------------------------------------------------------

def _enumerate_component(
    vars_list: list[int],
    constraints: list[tuple[list[int], int]],
    max_mines: int,
) -> tuple[dict[int, int], list[dict[int, int]]]:
    """Exact backtracking over one connected component of frontier variables.

    Returns:
      ways_by_k: {k: number of valid assignments with k mines in this component}
      var_mine_ways: per-variable {k: number of valid assignments with k mines where this var == 1}
    """
    n_vars = len(vars_list)
    n_cons = len(constraints)

    # Order variables by degree descending for aggressive pruning
    deg = [0] * n_vars
    for vs, _ in constraints:
        for v in vs:
            deg[v] += 1
    order = sorted(range(n_vars), key=lambda i: (-deg[i], i))
    inv_order = [0] * n_vars
    for pos, orig in enumerate(order):
        inv_order[orig] = pos

    # Remap constraints into ordered variable indices
    var_to_cons: list[list[int]] = [[] for _ in range(n_vars)]
    rem_need = [0] * n_cons
    rem_unassigned = [0] * n_cons
    for ci, (vs, target) in enumerate(constraints):
        rem_need[ci] = target
        rem_unassigned[ci] = len(vs)
        for orig_v in vs:
            var_to_cons[inv_order[orig_v]].append(ci)

    ways_by_k: dict[int, int] = {}
    ord_mine_ways: list[dict[int, int]] = [{} for _ in range(n_vars)]
    assign = [0] * n_vars

    def dfs(pos: int, mines_so_far: int):
        if pos == n_vars:
            ways_by_k[mines_so_far] = ways_by_k.get(mines_so_far, 0) + 1
            for i in range(n_vars):
                if assign[i]:
                    d = ord_mine_ways[i]
                    d[mines_so_far] = d.get(mines_so_far, 0) + 1
            return

        cons = var_to_cons[pos]
        # Try val = 0, then val = 1
        for val in (0, 1):
            nm = mines_so_far + val
            if nm > max_mines:
                continue
            ok = True
            updated = 0
            for ci in cons:
                rem_unassigned[ci] -= 1
                rem_need[ci] -= val
                updated += 1
                need = rem_need[ci]
                if need < 0 or need > rem_unassigned[ci]:
                    ok = False
                    break
            if ok:
                assign[pos] = val
                dfs(pos + 1, nm)
            for j in range(updated):
                ci = cons[j]
                rem_unassigned[ci] += 1
                rem_need[ci] += val

    dfs(0, 0)
    # Map back to original variable indexing
    var_mine_ways: list[dict[int, int]] = [{} for _ in range(n_vars)]
    for pos, orig in enumerate(order):
        var_mine_ways[orig] = ord_mine_ways[pos]
    return ways_by_k, var_mine_ways


def _convolve(a: dict[int, int], b: dict[int, int], max_k: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            s = ka + kb
            if s <= max_k:
                out[s] = out.get(s, 0) + va * vb
    return out


def solve_step(
    visible: list[int] | tuple[int, ...],
    n_mines: int = N_MINES,
    full_safe: bool = False,
    *, guess_risks: dict[int, float] | None = None,
) -> tuple[int, str, set[int], float]:
    """Choose the next cell to open from visible state alone.

    On a guess, fill guess_risks (if supplied) with P(mine) for every hidden cell.
    Returns (cell_idx, tier, safe_set, mine_prob):
      - tier is 'single' (1-cell rule), 'coupled' (exact CSP / global count), or 'guess' (min P(mine)).
      - safe_set is the set of 100%-safe cells found (all of them when full_safe=True or tier!='single').
      - mine_prob is exact P(mine) of cell_idx (0.0 for 'single' and 'coupled').
    """
    known_mines: set[int] = set()
    known_safe: set[int] = set()

    # Phase 1: iterative single-cell rules to fixed point
    revealed_clues = [i for i in range(N_CELLS) if visible[i] > 0]
    changed = True
    while changed:
        changed = False
        for u in revealed_clues:
            v = visible[u]
            m = 0
            rem = []
            for nb in NEIGHBORS[u]:
                if visible[nb] == -1:
                    if nb in known_mines:
                        m += 1
                    elif nb not in known_safe:
                        rem.append(nb)
            if not rem:
                continue
            if m == v:
                known_safe.update(rem)
                changed = True
            elif m + len(rem) == v:
                known_mines.update(rem)
                changed = True

    single_safe = set(known_safe)
    if single_safe and not full_safe:
        return min(single_safe), "single", single_safe, 0.0

    # Phase 2: build remaining constraints over unresolved frontier variables
    rem_mines = n_mines - len(known_mines)
    all_hidden = [i for i in range(N_CELLS) if visible[i] == -1 and i not in known_mines and i not in known_safe]
    if not all_hidden:
        # All remaining hidden cells are already in known_safe or known_mines
        assert single_safe
        return min(single_safe), "single", single_safe, 0.0

    # Shortcut: if rem_mines == 0, every unresolved hidden cell is 100% safe!
    if rem_mines == 0:
        all_safe = single_safe | set(all_hidden)
        if single_safe:
            return min(single_safe), "single", all_safe, 0.0
        return min(all_safe), "coupled", all_safe, 0.0

    # Collect deduplicated constraints
    raw_cons: dict[tuple[int, ...], int] = {}
    frontier_set: set[int] = set()
    for u in revealed_clues:
        v = visible[u]
        m = 0
        rem = []
        for nb in NEIGHBORS[u]:
            if visible[nb] == -1:
                if nb in known_mines:
                    m += 1
                elif nb not in known_safe:
                    rem.append(nb)
        if rem:
            key = tuple(sorted(rem))
            raw_cons[key] = v - m
            frontier_set.update(rem)

    interior = [i for i in all_hidden if i not in frontier_set]

    # Split constraints into connected components of frontier variables
    cons_list = list(raw_cons.items())
    adj: dict[int, set[int]] = {v: set() for v in frontier_set}
    for vs, _ in cons_list:
        for v in vs:
            adj[v].update(vs)

    visited: set[int] = set()
    comp_vars: list[list[int]] = []
    comp_cons: list[list[tuple[list[int], int]]] = []
    for v in sorted(frontier_set):
        if v in visited:
            continue
        q = deque([v])
        visited.add(v)
        vs_c = []
        while q:
            x = q.popleft()
            vs_c.append(x)
            for y in adj[x]:
                if y not in visited:
                    visited.add(y)
                    q.append(y)
        vs_c.sort()
        local_idx = {cell: idx for idx, cell in enumerate(vs_c)}
        c_set = set(vs_c)
        cs_c = [([local_idx[cell] for cell in vs], tgt) for vs, tgt in cons_list if vs[0] in c_set]
        comp_vars.append(vs_c)
        comp_cons.append(cs_c)

    # Enumerate each connected component
    comp_ways: list[dict[int, int]] = []
    comp_var_mines: list[list[dict[int, int]]] = []
    for vs_c, cs_c in zip(comp_vars, comp_cons):
        wk, vmw = _enumerate_component(vs_c, cs_c, rem_mines)
        comp_ways.append(wk)
        comp_var_mines.append(vmw)

    # Interior distribution: {k: C(I, k)} for k = 0..min(I, rem_mines)
    n_int = len(interior)
    int_ways = {k: math.comb(n_int, k) for k in range(min(n_int, rem_mines) + 1)}

    # Combine all components via prefix/suffix convolution
    n_comp = len(comp_ways)
    prefix = [{0: 1}]
    for wk in comp_ways:
        prefix.append(_convolve(prefix[-1], wk, rem_mines))
    suffix = [{0: 1}] * (n_comp + 1)
    for j in range(n_comp - 1, -1, -1):
        suffix[j] = _convolve(suffix[j + 1], comp_ways[j], rem_mines)

    front_total = prefix[n_comp]
    total_ways = 0
    for kf, wf in front_total.items():
        ki = rem_mines - kf
        if 0 <= ki <= n_int:
            total_ways += wf * int_ways[ki]
    assert total_ways > 0, "inconsistent Minesweeper board state"

    # Compute exact mine probability for every frontier cell
    probs: dict[int, float] = {}
    csp_safe: set[int] = set()
    for j in range(n_comp):
        other_front = _convolve(prefix[j], suffix[j + 1], rem_mines)
        other_all = _convolve(other_front, int_ways, rem_mines)
        for local_i, cell in enumerate(comp_vars[j]):
            m_ways = 0
            for k, wk in comp_var_mines[j][local_i].items():
                ow = other_all.get(rem_mines - k, 0)
                if ow:
                    m_ways += wk * ow
            if m_ways == 0:
                csp_safe.add(cell)
                probs[cell] = 0.0
            else:
                probs[cell] = m_ways / total_ways

    # Exact mine probability for every interior cell (identical by symmetry)
    if n_int > 0:
        int_m_ways = 0
        for kf, wf in front_total.items():
            ki = rem_mines - kf
            if 1 <= ki <= n_int:
                int_m_ways += wf * math.comb(n_int - 1, ki - 1)
        p_int = int_m_ways / total_ways
        for cell in interior:
            probs[cell] = p_int
            if int_m_ways == 0:
                csp_safe.add(cell)

    all_safe = single_safe | csp_safe
    if single_safe:
        return min(single_safe), "single", all_safe, 0.0
    if csp_safe:
        front_safe = csp_safe & frontier_set
        best = min(front_safe) if front_safe else min(csp_safe)
        return best, "coupled", all_safe, 0.0

    # No guaranteed safe cell -> exact minimum mine probability (tie-break: frontier first, then lex)
    if guess_risks is not None:
        guess_risks.update(probs)
        guess_risks.update(dict.fromkeys(known_mines, 1.0))
    min_p = min(probs.values())
    cands = [c for c, p in probs.items() if p <= min_p + 1e-12]
    front_cands = [c for c in cands if c in frontier_set]
    best = min(front_cands) if front_cands else min(cands)
    return best, "guess", set(), probs[best]


def play_teacher_game(rng: random.Random) -> tuple[bool, list[tuple[list[int], int, str, float]]]:
    """Play one full game with the exact teacher. Returns (won, trace of (visible_copy, move_idx, tier, prob))."""
    g = MinesGame.new(rng)
    trace: list[tuple[list[int], int, str, float]] = []
    while not g.done:
        vis_copy = list(g.visible)
        move, tier, _, prob = solve_step(vis_copy, N_MINES, full_safe=False)
        trace.append((vis_copy, move, tier, prob))
        g.open(move)
    return g.won, trace
