"""3x3x3 Rubik's Cube simulator and deterministic CFOP teacher (stage 8).

Orientation is fixed throughout: White on D (-y), Yellow on U (+y), Green on F (+z), Red on R (+x), Blue on B (-z),
Orange on L (-x). Only the 18 outer-face quarter/half turns (U D F B L R x {none, ', 2}) are used — no whole-cube
rotations or slice moves — so centers never move and every stage output is plain Singmaster notation.

The state is a 54-char string in Kociemba face order (U, R, F, D, L, B, 9 stickers per face in row-major order when
looking straight at that face). Move permutations are derived directly from 3D coordinates so they cannot drift.

CFOP solver has 8 deterministic stages (Cross split 2+2 so every stage has <= 528 states):
  Cross-1 (DF+DR) -> Cross-2 (DB+DL) -> F2L-1 (FR) -> F2L-2 (FL) -> F2L-3 (BL) -> F2L-4 (BR) -> OLL -> PLL
Every stage is backed by an exact lookup table verified at build time to cover 100% of reachable states without
disturbing previously solved pieces:
  - Cross-1: exact BFS table over all 528 states of (DF, DR) (truly shortest in HTM).
  - Cross-2: Dijkstra table over all 360 states of (DB, DL), shortest among sequences built from the allowed macros
    (U/L/B turns and R/F triggers that restore DF and DR), not the true HTM optimum.
  - F2L-1..4: Dijkstra tables over all (corner_pose, edge_pose) states per slot, shortest among compositions of CFOP
    triggers and empty-slot extractions that strictly preserve Cross and already solved slots.
  - OLL: table over all 216 top-layer orientation states, shortest among compositions of the listed algorithms.
  - PLL: table over all 288 top-layer permutation + AUF states (one algorithm with pre/post AUF each).
Ties are broken lexicographically, so the teacher is a deterministic function of the state.
"""

from __future__ import annotations

import heapq
import random
from collections import deque

# Face order: U(0..8), R(9..17), F(18..26), D(27..35), L(36..44), B(45..53)
FACES = ("U", "R", "F", "D", "L", "B")
FACE_COLORS = ("Y", "R", "G", "W", "O", "B")  # U=Yellow, R=Red, F=Green, D=White, L=Orange, B=Blue
SOLVED = "".join(c * 9 for c in FACE_COLORS)

MOVES = tuple(f"{f}{s}" for f in FACES for s in ("", "'", "2"))
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}

STAGES = ("Cross-1", "Cross-2", "F2L-1", "F2L-2", "F2L-3", "F2L-4", "OLL", "PLL")
QUESTION = "Next stage?"


# ---------------------------------------------------------------------------
# 3D geometry -> exact 54-sticker permutations
# ---------------------------------------------------------------------------

_FACE_SPECS = {
    # face: (normal, row_vec, col_vec) where row goes top->bottom, col goes left->right when facing it
    "U": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "R": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "F": ((0, 0, 1), (0, -1, 0), (1, 0, 0)),
    "D": ((0, -1, 0), (0, 0, -1), (1, 0, 0)),
    "L": ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    "B": ((0, 0, -1), (0, -1, 0), (-1, 0, 0)),
}


def _add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale3(v, s):
    return (v[0] * s, v[1] * s, v[2] * s)


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rot_cw(v, axis):
    """Rotate 3D vector v by 90 degrees clockwise when looking from +axis toward origin."""
    proj = _scale3(axis, _dot3(v, axis))
    return _add3(proj, _cross3(v, axis))


def _build_geometry():
    stickers = []
    coord_to_idx = {}
    for face in FACES:
        n, rv, cv = _FACE_SPECS[face]
        for r in (-1, 0, 1):
            for c in (-1, 0, 1):
                pos = _add3(_add3(n, _scale3(rv, r)), _scale3(cv, c))
                idx = len(stickers)
                stickers.append((pos, n))
                coord_to_idx[(pos, n)] = idx

    # For each face clockwise 90 deg turn: dst gets sticker from src -> perm[dst] = src
    base_perms = {}
    for face in FACES:
        n = _FACE_SPECS[face][0]
        perm = list(range(54))
        for src, (pos, norm) in enumerate(stickers):
            if _dot3(pos, n) == 1:
                new_pos = _rot_cw(pos, n)
                new_norm = _rot_cw(norm, n)
                dst = coord_to_idx[(new_pos, new_norm)]
                perm[dst] = src
        base_perms[face] = tuple(perm)

    def compose(p1, p2):
        # apply p1 then p2: out[i] = (s after p1)[p2[i]] = s[p1[p2[i]]]
        return tuple(p1[p2[i]] for i in range(54))

    perms = {}
    for face in FACES:
        p1 = base_perms[face]
        p2 = compose(p1, p1)
        p3 = compose(p2, p1)
        perms[face] = p1
        perms[f"{face}2"] = p2
        perms[f"{face}'"] = p3

    return tuple(stickers), coord_to_idx, perms


STICKER_COORDS, _COORD_TO_IDX, MOVE_PERMS = _build_geometry()
MOVE_PERM_LIST = tuple(MOVE_PERMS[m] for m in MOVES)


def apply_move(state: str, move: str) -> str:
    p = MOVE_PERMS[move]
    return "".join(state[i] for i in p)


def apply_moves(state: str, moves: str | list[str] | tuple[str, ...]) -> str:
    if isinstance(moves, str):
        seq = moves.split()
    else:
        seq = moves
    for m in seq:
        p = MOVE_PERMS[m]
        state = "".join(state[i] for i in p)
    return state


def invert_move(move: str) -> str:
    if len(move) == 1:
        return f"{move}'"
    if move[1] == "'":
        return move[0]
    return move


def invert_moves(moves: list[str] | tuple[str, ...] | str) -> list[str]:
    seq = moves.split() if isinstance(moves, str) else list(moves)
    return [invert_move(m) for m in reversed(seq)]


def _move_power(move: str) -> tuple[str, int]:
    if len(move) == 1:
        return move, 1
    if move[1] == "2":
        return move[0], 2
    return move[0], 3


def _power_move(face: str, p: int) -> str | None:
    p %= 4
    if p == 0:
        return None
    if p == 1:
        return face
    if p == 2:
        return f"{face}2"
    return f"{face}'"


_OPPOSITE = {"U": "D", "D": "U", "F": "B", "B": "F", "L": "R", "R": "L"}


def simplify_moves(moves: list[str] | tuple[str, ...] | str) -> list[str]:
    """Cancel and merge adjacent moves on the same face (and commuting opposite faces)."""
    seq = moves.split() if isinstance(moves, str) else list(moves)
    out: list[tuple[str, int]] = []
    for m in seq:
        f, p = _move_power(m)
        if out and out[-1][0] == f:
            np = (out[-1][1] + p) % 4
            if np == 0:
                out.pop()
            else:
                out[-1] = (f, np)
        elif len(out) >= 2 and out[-1][0] == _OPPOSITE[f] and out[-2][0] == f:
            np = (out[-2][1] + p) % 4
            if np == 0:
                out.pop(-2)
            else:
                out[-2] = (f, np)
        else:
            out.append((f, p))
    return [_power_move(f, p) for f, p in out]  # type: ignore[misc]


def scramble(rng: random.Random, n_moves: int = 25) -> tuple[str, list[str]]:
    """Random scramble of length n_moves avoiding immediate same-face or A-B-A opposite repeats."""
    seq: list[str] = []
    last_face = ""
    prev_face = ""
    for _ in range(n_moves):
        while True:
            f = rng.choice(FACES)
            if f == last_face:
                continue
            if prev_face == f and last_face == _OPPOSITE[f]:
                continue
            break
        suf = rng.choice(("", "'", "2"))
        seq.append(f"{f}{suf}")
        prev_face, last_face = last_face, f
    return apply_moves(SOLVED, seq), seq


def _perm_parity(perm: list[int]) -> int:
    seen = [False] * len(perm)
    parity = 0
    for i in range(len(perm)):
        if not seen[i]:
            j = i
            length = 0
            while not seen[j]:
                seen[j] = True
                j = perm[j]
                length += 1
            parity ^= (length - 1) & 1
    return parity


def random_state(rng: random.Random) -> str:
    """Uniformly sample a legal 3x3x3 cube state from all 4.325e19 reachable states."""
    cp = list(range(8))
    rng.shuffle(cp)
    ep = list(range(12))
    rng.shuffle(ep)
    if _perm_parity(cp) != _perm_parity(ep):
        ep[0], ep[1] = ep[1], ep[0]
    co = [rng.randrange(3) for _ in range(7)]
    co.append((-sum(co)) % 3)
    eo = [rng.randrange(2) for _ in range(11)]
    eo.append(sum(eo) % 2)

    stickers = list(SOLVED)
    for slot, (a, b, c) in enumerate(CORNER_SLOTS):
        c0, c1, c2 = CORNER_COLORS[cp[slot]]
        o = co[slot]
        # orient=o puts primary sticker c0 at slot[o]
        cols = (c0, c1, c2)
        stickers[a] = cols[(-o) % 3]
        stickers[b] = cols[(1 - o) % 3]
        stickers[c] = cols[(2 - o) % 3]
    for slot, (a, b) in enumerate(EDGE_SLOTS):
        c0, c1 = EDGE_COLORS[ep[slot]]
        if eo[slot] == 0:
            stickers[a], stickers[b] = c0, c1
        else:
            stickers[a], stickers[b] = c1, c0
    return "".join(stickers)


# ---------------------------------------------------------------------------
# Cubie indexing (edges & corners) derived directly from 54-sticker geometry
# ---------------------------------------------------------------------------

# 12 edge positions: each is (sticker_idx_a, sticker_idx_b)
# First 4 are the D-layer Cross edges: DF, DR, DB, DL (primary sticker is D)
# Next 4 are middle-layer F2L edges: FR, FL, BL, BR (primary sticker is F/B)
# Last 4 are U-layer edges: UF, UR, UB, UL (primary sticker is U)
def _idx(face: str, r: int, c: int) -> int:
    return FACES.index(face) * 9 + r * 3 + c


EDGE_SLOTS = (
    # D edges (Cross): 0..3
    (_idx("D", 0, 1), _idx("F", 2, 1)),  # 0: DF (W, G)
    (_idx("D", 1, 2), _idx("R", 2, 1)),  # 1: DR (W, R)
    (_idx("D", 2, 1), _idx("B", 2, 1)),  # 2: DB (W, B)
    (_idx("D", 1, 0), _idx("L", 2, 1)),  # 3: DL (W, O)
    # Middle edges (F2L): 4..7
    (_idx("F", 1, 2), _idx("R", 1, 0)),  # 4: FR (G, R)
    (_idx("F", 1, 0), _idx("L", 1, 2)),  # 5: FL (G, O)
    (_idx("B", 1, 2), _idx("L", 1, 0)),  # 6: BL (B, O)
    (_idx("B", 1, 0), _idx("R", 1, 2)),  # 7: BR (B, R)
    # U edges: 8..11
    (_idx("U", 2, 1), _idx("F", 0, 1)),  # 8: UF (Y, G)
    (_idx("U", 1, 2), _idx("R", 0, 1)),  # 9: UR (Y, R)
    (_idx("U", 0, 1), _idx("B", 0, 1)),  # 10: UB (Y, B)
    (_idx("U", 1, 0), _idx("L", 0, 1)),  # 11: UL (Y, O)
)

# 8 corner positions: each is (sticker_0, sticker_1, sticker_2), counter-clockwise around the corner seen from outside
# (the reverse of Kociemba's order; only consistency across all corners matters for the twist invariant)
# First 4 are D-layer F2L corners (FR, FL, BL, BR), primary sticker is D
# Last 4 are U-layer corners (UFR, UFL, UBL, UBR), primary sticker is U
CORNER_SLOTS = (
    # D corners: 0..3 (matching F2L-1..4 order: FR, FL, BL, BR)
    (_idx("D", 0, 2), _idx("R", 2, 0), _idx("F", 2, 2)),  # 0: DFR (W, R, G)
    (_idx("D", 0, 0), _idx("F", 2, 0), _idx("L", 2, 2)),  # 1: DFL (W, G, O)
    (_idx("D", 2, 0), _idx("L", 2, 0), _idx("B", 2, 2)),  # 2: DBL (W, O, B)
    (_idx("D", 2, 2), _idx("B", 2, 0), _idx("R", 2, 2)),  # 3: DBR (W, B, R)
    # U corners: 4..7
    (_idx("U", 2, 2), _idx("F", 0, 2), _idx("R", 0, 0)),  # 4: UFR (Y, G, R)
    (_idx("U", 2, 0), _idx("L", 0, 2), _idx("F", 0, 0)),  # 5: UFL (Y, O, G)
    (_idx("U", 0, 0), _idx("B", 0, 2), _idx("L", 0, 0)),  # 6: UBL (Y, B, O)
    (_idx("U", 0, 2), _idx("R", 0, 2), _idx("B", 0, 0)),  # 7: UBR (Y, R, B)
)

EDGE_COLORS = tuple((SOLVED[a], SOLVED[b]) for a, b in EDGE_SLOTS)
CORNER_COLORS = tuple((SOLVED[a], SOLVED[b], SOLVED[c]) for a, b, c in CORNER_SLOTS)

# Map ordered sticker color tuples -> (cubie_id, orient)
_EDGE_LOOKUP: dict[tuple[str, str], tuple[int, int]] = {}
for _eid, (_c0, _c1) in enumerate(EDGE_COLORS):
    _EDGE_LOOKUP[(_c0, _c1)] = (_eid, 0)
    _EDGE_LOOKUP[(_c1, _c0)] = (_eid, 1)

_CORNER_LOOKUP: dict[tuple[str, str, str], tuple[int, int]] = {}
for _cid, (_c0, _c1, _c2) in enumerate(CORNER_COLORS):
    _CORNER_LOOKUP[(_c0, _c1, _c2)] = (_cid, 0)
    _CORNER_LOOKUP[(_c2, _c0, _c1)] = (_cid, 1)
    _CORNER_LOOKUP[(_c1, _c2, _c0)] = (_cid, 2)


def find_edge_poses(state: str) -> list[int]:
    """Return list of length 12: for each edge cubie id, its pose = slot * 2 + orient (0..23)."""
    poses = [0] * 12
    for slot, (a, b) in enumerate(EDGE_SLOTS):
        eid, ori = _EDGE_LOOKUP[(state[a], state[b])]
        poses[eid] = slot * 2 + ori
    return poses


def find_corner_poses(state: str) -> list[int]:
    """Return list of length 8: for each corner cubie id, its pose = slot * 3 + orient (0..23)."""
    poses = [0] * 8
    for slot, (a, b, c) in enumerate(CORNER_SLOTS):
        cid, ori = _CORNER_LOOKUP[(state[a], state[b], state[c])]
        poses[cid] = slot * 3 + ori
    return poses


# Precompute single-cubie pose transitions under each of the 18 moves
def _build_cubie_transitions():
    edge_trans = [[0] * 24 for _ in range(18)]
    corner_trans = [[0] * 24 for _ in range(18)]

    # Build move transition by tracking where sticker indices go
    for mi, m in enumerate(MOVES):
        p = MOVE_PERMS[m]
        inv_p = [0] * 54
        for dst, src in enumerate(p):
            inv_p[src] = dst

        # For each edge pose (slot, ori): a cubie with colors (c0, c1) at slot with orientation ori
        # has c0 at EDGE_SLOTS[slot][ori] and c1 at EDGE_SLOTS[slot][1 - ori].
        for slot in range(12):
            for ori in range(2):
                s0 = EDGE_SLOTS[slot][ori]
                s1 = EDGE_SLOTS[slot][1 - ori]
                ns0, ns1 = inv_p[s0], inv_p[s1]
                for nslot, (a, b) in enumerate(EDGE_SLOTS):
                    if (ns0, ns1) == (a, b):
                        edge_trans[mi][slot * 2 + ori] = nslot * 2 + 0
                        break
                    if (ns0, ns1) == (b, a):
                        edge_trans[mi][slot * 2 + ori] = nslot * 2 + 1
                        break

        # For each corner pose (slot, ori): c0 is at CORNER_SLOTS[slot][ori]
        for slot in range(8):
            for ori in range(3):
                s0 = CORNER_SLOTS[slot][ori]
                s1 = CORNER_SLOTS[slot][(ori + 1) % 3]
                s2 = CORNER_SLOTS[slot][(ori + 2) % 3]
                ns0, ns1, ns2 = inv_p[s0], inv_p[s1], inv_p[s2]
                for nslot, (a, b, c) in enumerate(CORNER_SLOTS):
                    if (ns0, ns1, ns2) == (a, b, c):
                        corner_trans[mi][slot * 3 + ori] = nslot * 3 + 0
                        break
                    if (ns0, ns1, ns2) == (b, c, a):
                        corner_trans[mi][slot * 3 + ori] = nslot * 3 + 1
                        break
                    if (ns0, ns1, ns2) == (c, a, b):
                        corner_trans[mi][slot * 3 + ori] = nslot * 3 + 2
                        break

    return tuple(tuple(row) for row in edge_trans), tuple(tuple(row) for row in corner_trans)


_EDGE_TRANS, _CORNER_TRANS = _build_cubie_transitions()
_INV_MOVE_IDX = tuple(MOVE_INDEX[invert_move(m)] for m in MOVES)


# ---------------------------------------------------------------------------
# Stage predicates (exact check for what is solved so far)
# ---------------------------------------------------------------------------

def is_cross1_solved(state: str) -> bool:
    for i in range(2):
        a, b = EDGE_SLOTS[i]
        if state[a] != SOLVED[a] or state[b] != SOLVED[b]:
            return False
    return True


def is_cross_solved(state: str) -> bool:
    for i in range(4):
        a, b = EDGE_SLOTS[i]
        if state[a] != SOLVED[a] or state[b] != SOLVED[b]:
            return False
    return True


def is_f2l_slot_solved(state: str, slot: int) -> bool:
    """slot in 0..3 -> FR, FL, BL, BR."""
    ca, cb, cc = CORNER_SLOTS[slot]
    ea, eb = EDGE_SLOTS[4 + slot]
    return (
        state[ca] == SOLVED[ca]
        and state[cb] == SOLVED[cb]
        and state[cc] == SOLVED[cc]
        and state[ea] == SOLVED[ea]
        and state[eb] == SOLVED[eb]
    )


def is_oll_solved(state: str) -> bool:
    if not is_cross_solved(state):
        return False
    for s in range(4):
        if not is_f2l_slot_solved(state, s):
            return False
    return state[:9] == "YYYYYYYYY"


def is_solved(state: str) -> bool:
    return state == SOLVED


def current_stage(state: str) -> str | None:
    """Return the first unsolved CFOP stage, or None if the cube is already solved."""
    if not is_cross1_solved(state):
        return "Cross-1"
    if not is_cross_solved(state):
        return "Cross-2"
    for s in range(4):
        if not is_f2l_slot_solved(state, s):
            return f"F2L-{s + 1}"
    if state[:9] != "YYYYYYYYY":
        return "OLL"
    if state != SOLVED:
        return "PLL"
    return None


# ---------------------------------------------------------------------------
# Stage 1: Cross exact BFS table (all 190,080 states, <= 8 moves)
# ---------------------------------------------------------------------------

_CROSS_TABLE: bytearray | None = None
_CROSS_DONE = 18
_CROSS_UNSEEN = 255


def _cross_key(p0: int, p1: int, p2: int, p3: int) -> int:
    return p0 + 24 * (p1 + 24 * (p2 + 24 * p3))


def _get_cross_table() -> bytearray:
    global _CROSS_TABLE
    if _CROSS_TABLE is not None:
        return _CROSS_TABLE

    table = bytearray([_CROSS_UNSEEN]) * (24 ** 4)
    start = _cross_key(0, 2, 4, 6)  # DF, DR, DB, DL at slots 0,1,2,3 orient 0
    table[start] = _CROSS_DONE
    q = deque([start])
    et = _EDGE_TRANS
    inv_m = _INV_MOVE_IDX

    while q:
        k = q.popleft()
        p0 = k % 24
        t = k // 24
        p1 = t % 24
        t //= 24
        p2 = t % 24
        p3 = t // 24
        for mi in range(18):
            row = et[mi]
            nk = row[p0] + 24 * (row[p1] + 24 * (row[p2] + 24 * row[p3]))
            if table[nk] == _CROSS_UNSEEN:
                # Moving backwards from k via mi reaches nk -> from nk, solve by inv_m[mi]
                table[nk] = inv_m[mi]
                q.append(nk)

    _CROSS_TABLE = table
    return table


def solve_cross(state: str) -> list[str]:
    table = _get_cross_table()
    poses = find_edge_poses(state)
    p0, p1, p2, p3 = poses[0], poses[1], poses[2], poses[3]
    et = _EDGE_TRANS
    out: list[str] = []
    while True:
        k = _cross_key(p0, p1, p2, p3)
        mi = table[k]
        if mi == _CROSS_DONE:
            return out
        out.append(MOVES[mi])
        row = et[mi]
        p0, p1, p2, p3 = row[p0], row[p1], row[p2], row[p3]


# ---------------------------------------------------------------------------
# Stage 1a & 1b: 2+2 Cross exact tables (Cross-1: DF+DR 528 states; Cross-2: DB+DL 360 states)
# ---------------------------------------------------------------------------

_CROSS1_TABLE: dict[tuple[int, int], list[str]] | None = None
_CROSS2_TABLE: dict[tuple[int, int], list[str]] | None = None


def _compose_edge_macro(moves: list[str]) -> list[int]:
    emap = list(range(24))
    for m in moves:
        et = _EDGE_TRANS[MOVE_INDEX[m]]
        emap = [et[x] for x in emap]
    return emap


def _get_cross1_table() -> dict[tuple[int, int], list[str]]:
    global _CROSS1_TABLE
    if _CROSS1_TABLE is not None:
        return _CROSS1_TABLE

    goal = (0, 2)  # DF at 0 orient 0, DR at 1 orient 0
    best: dict[tuple[int, int], tuple[int, list[str]]] = {goal: (0, [])}
    pq: list[tuple[int, str, tuple[int, int]]] = [(0, "", goal)]
    et = _EDGE_TRANS
    inv_m = _INV_MOVE_IDX

    while pq:
        cost, lex, st = heapq.heappop(pq)
        cur = best[st]
        if cost > cur[0] or (cost == cur[0] and lex > " ".join(cur[1])):
            continue
        p0, p1 = st
        suffix = cur[1]
        for mi in range(18):
            row = et[mi]
            prev_st = (row[p0], row[p1])
            cand_seq = simplify_moves([MOVES[inv_m[mi]]] + suffix)
            cand_cost = len(cand_seq)
            cand_lex = " ".join(cand_seq)
            old = best.get(prev_st)
            if old is None or cand_cost < old[0] or (cand_cost == old[0] and cand_lex < " ".join(old[1])):
                best[prev_st] = (cand_cost, cand_seq)
                heapq.heappush(pq, (cand_cost, cand_lex, prev_st))

    assert len(best) == 528, f"Cross-1 covered {len(best)}/528 states"
    _CROSS1_TABLE = {st: seq for st, (_, seq) in best.items()}
    return _CROSS1_TABLE


def _get_cross2_table() -> dict[tuple[int, int], list[str]]:
    global _CROSS2_TABLE
    if _CROSS2_TABLE is not None:
        return _CROSS2_TABLE

    # Single moves that never touch DF (edge 0) or DR (edge 1), plus 3-move triggers that extract FR while restoring DF & DR
    raw_macros: list[list[str]] = [
        [f"{f}{s}"] for f in ("U", "L", "B") for s in ("", "'", "2")
    ] + [
        alg.split()
        for alg in (
            "R U R'", "R U' R'", "R U2 R'",
            "R' U R", "R' U' R", "R' U2 R",
            "F' U' F", "F' U F", "F' U2 F",
            "F U F'", "F U' F'", "F U2 F'",
        )
    ]
    macros: list[tuple[list[str], list[int]]] = []
    for seq in raw_macros:
        fwd_e = _compose_edge_macro(seq)
        assert fwd_e[0] == 0 and fwd_e[2] == 2, f"Cross-2 macro {seq} disturbs DF/DR"
        inv_e = _compose_edge_macro(invert_moves(seq))
        macros.append((seq, inv_e))

    goal = (4, 6)  # DB at 2 orient 0, DL at 3 orient 0
    best: dict[tuple[int, int], tuple[int, list[str]]] = {goal: (0, [])}
    pq: list[tuple[int, str, tuple[int, int]]] = [(0, "", goal)]

    while pq:
        cost, lex, st = heapq.heappop(pq)
        cur = best[st]
        if cost > cur[0] or (cost == cur[0] and lex > " ".join(cur[1])):
            continue
        p2, p3 = st
        suffix = cur[1]
        for seq, inv_e in macros:
            prev_st = (inv_e[p2], inv_e[p3])
            cand_seq = simplify_moves(seq + suffix)
            cand_cost = len(cand_seq)
            cand_lex = " ".join(cand_seq)
            old = best.get(prev_st)
            if old is None or cand_cost < old[0] or (cand_cost == old[0] and cand_lex < " ".join(old[1])):
                best[prev_st] = (cand_cost, cand_seq)
                heapq.heappush(pq, (cand_cost, cand_lex, prev_st))

    assert len(best) == 360, f"Cross-2 covered {len(best)}/360 states"
    _CROSS2_TABLE = {st: seq for st, (_, seq) in best.items()}
    return _CROSS2_TABLE


def solve_cross1(state: str) -> list[str]:
    poses = find_edge_poses(state)
    return list(_get_cross1_table()[(poses[0], poses[1])])


def solve_cross2(state: str) -> list[str]:
    poses = find_edge_poses(state)
    return list(_get_cross2_table()[(poses[2], poses[3])])


# ---------------------------------------------------------------------------
# Stage 2: F2L-1..4 Dijkstra tables per slot (shortest over the trigger macros)
# ---------------------------------------------------------------------------

# Rotate a move string clockwise around U-D axis (y rotation: R->F, F->L, L->B, B->R)
_Y_FACE_MAP = {"U": "U", "D": "D", "R": "F", "F": "L", "L": "B", "B": "R"}


def _rot_y_move(m: str, k: int) -> str:
    f = m[0]
    for _ in range(k % 4):
        f = _Y_FACE_MAP[f]
    return f + m[1:]


def _rot_y_alg(alg: str, k: int) -> list[str]:
    return [_rot_y_move(m, k) for m in alg.split()]


# Standard FR-slot triggers & short CFOP algorithms (all strictly preserve Cross + FL/BL/BR)
_FR_TRIGGERS = (
    # Basic 3-move triggers (insert / extract on FR)
    "R U R'",
    "R U' R'",
    "R U2 R'",
    "F' U' F",
    "F' U F",
    "F' U2 F",
    # Sledgehammer & hedge (flips edge / pairs cleanly)
    "R' F R F'",
    "F R' F' R",
    # Short standard F2L cases that beat two-trigger compositions
    "R U' R' U R U' R'",
    "R U R' U' R U R'",
    "F' U F U' F' U F",
    "F' U' F U F' U' F",
    "R U2 R' U' R U R'",
    "F' U2 F U F' U' F",
    "R U' R' U' F' U F",
    "F' U F U R U' R'",
    "R U2 R' U R U' R'",
    "F' U2 F U' F' U F",
    "U R U' R' U' F' U F",
    "U' F' U F U R U' R'",
)

# Simple 3-move extraction triggers for an empty slot (in FR coordinates, rotated to each empty slot)
_EMPTY_SLOT_EXTRACTS = (
    "R U R'",
    "R U' R'",
    "R U2 R'",
    "F' U' F",
    "F' U F",
    "F' U2 F",
)

# Slot order: 0=FR (y^0), 1=FL (y^1), 2=BL (y^2), 3=BR (y^3)
_F2L_TABLES: list[dict[tuple[int, int], list[str]]] | None = None


def _compose_cubie_macro(moves: list[str]) -> tuple[list[int], list[int]]:
    """Compute (corner_map[24], edge_map[24]) for applying `moves` in order."""
    cmap = list(range(24))
    emap = list(range(24))
    for m in moves:
        mi = MOVE_INDEX[m]
        ct = _CORNER_TRANS[mi]
        et = _EDGE_TRANS[mi]
        cmap = [ct[x] for x in cmap]
        emap = [et[x] for x in emap]
    return cmap, emap


def _build_f2l_tables() -> list[dict[tuple[int, int], list[str]]]:
    tables: list[dict[tuple[int, int], list[str]]] = []

    for slot in range(4):
        # Collect allowed forward macros for this slot:
        #   - U, U', U2
        #   - all FR triggers rotated to `slot`
        #   - extraction triggers on any still-empty slots (slot+1 .. 3)
        raw_macros: list[list[str]] = [["U"], ["U'"], ["U2"]]
        for alg in _FR_TRIGGERS:
            raw_macros.append(_rot_y_alg(alg, slot))
        for other in range(slot + 1, 4):
            for alg in _EMPTY_SLOT_EXTRACTS:
                raw_macros.append(_rot_y_alg(alg, other))

        # Deduplicate macros and verify every macro strictly preserves Cross and solved slots 0..slot-1
        seen_alg: set[tuple[str, ...]] = set()
        macros: list[tuple[list[str], list[int], list[int]]] = []
        for seq in raw_macros:
            seq = simplify_moves(seq)
            key = tuple(seq)
            if not seq or key in seen_alg:
                continue
            seen_alg.add(key)
            # Check invariance of Cross (edges 0..3) and locked slots (corners 0..slot-1, edges 4..4+slot-1)
            inv_seq = invert_moves(seq)
            fwd_c, fwd_e = _compose_cubie_macro(seq)
            ok = all(fwd_e[i * 2] == i * 2 for i in range(4))
            for locked in range(slot):
                if fwd_c[locked * 3] != locked * 3 or fwd_e[(4 + locked) * 2] != (4 + locked) * 2:
                    ok = False
                    break
            assert ok, f"F2L macro {seq} disturbs Cross or locked slot < {slot}"
            inv_c, inv_e = _compose_cubie_macro(inv_seq)
            macros.append((seq, inv_c, inv_e))

        # Backward Dijkstra from solved (corner_pose = slot*3, edge_pose = (4+slot)*2)
        goal = (slot * 3, (4 + slot) * 2)
        best: dict[tuple[int, int], tuple[int, list[str]]] = {goal: (0, [])}
        # Priority queue items: (htm_cost, lex_key, state)
        pq: list[tuple[int, str, tuple[int, int]]] = [(0, "", goal)]

        while pq:
            cost, lex, st = heapq.heappop(pq)
            cur = best[st]
            if cost > cur[0] or (cost == cur[0] and lex > " ".join(cur[1])):
                continue
            cp, ep = st
            suffix = cur[1]
            for seq, inv_c, inv_e in macros:
                prev_st = (inv_c[cp], inv_e[ep])
                cand_seq = simplify_moves(seq + suffix)
                cand_cost = len(cand_seq)
                cand_lex = " ".join(cand_seq)
                old = best.get(prev_st)
                if old is None or cand_cost < old[0] or (cand_cost == old[0] and cand_lex < " ".join(old[1])):
                    best[prev_st] = (cand_cost, cand_seq)
                    heapq.heappush(pq, (cand_cost, cand_lex, prev_st))

        # Verify 100% coverage of all legal (corner_pose, edge_pose) outside locked slots
        avail_c = (8 - slot) * 3
        avail_e = (8 - slot) * 2
        expected = avail_c * avail_e
        assert len(best) == expected, f"F2L-{slot + 1} covered {len(best)}/{expected} states"
        tables.append({st: seq for st, (_, seq) in best.items()})

    return tables


def _get_f2l_tables() -> list[dict[tuple[int, int], list[str]]]:
    global _F2L_TABLES
    if _F2L_TABLES is None:
        _F2L_TABLES = _build_f2l_tables()
    return _F2L_TABLES


def solve_f2l_slot(state: str, slot: int) -> list[str]:
    tables = _get_f2l_tables()
    cposes = find_corner_poses(state)
    eposes = find_edge_poses(state)
    return list(tables[slot][(cposes[slot], eposes[4 + slot])])


# ---------------------------------------------------------------------------
# Stage 3: OLL exact table (all 216 top-layer orientation states, pure 6-face)
# ---------------------------------------------------------------------------

# Pure <U, D, F, B, L, R> OLL building blocks (strictly preserve F2L + Cross).
# Includes classic 1-look pure-outer OLLs (Sune, Antisune, T, U, L, Pi, H, Headlights, FRUR'U'F', etc.).
# Dijkstra over these generators (+ U/U'/U2) builds, for all 216 OLL states, the shortest (HTM) composition of them.
_OLL_GENERATORS = (
    # OCLL (all 7 edges-oriented cases)
    "R U R' U R U2 R'",                                # OLL 27 (Sune)
    "R U2 R' U' R U' R'",                              # OLL 26 (Antisune)
    "R U2 R' U' R U R' U' R U' R'",                    # OLL 21 (H)
    "R U2 R2 U' R2 U' R2 U2 R",                        # OLL 22 (Pi)
    "R2 D R' U2 R D' R' U2 R'",                        # OLL 23 (Headlights / U)
    "L F R' F' L' F R F'",                             # OLL 24 (Chameleon / T)
    "F' L F R' F' L' F R",                             # OLL 25 (Bowtie / L)
    # 6-move & 8-move pure-outer OLLs
    "F R U R' U' F'",                                  # OLL 45 (T)
    "F U R U' R' F'",                                  # OLL 44 (P)
    "F' U' L' U L F",                                  # OLL 43 (P mirror)
    "R U R' U' R' F R F'",                             # OLL 33 (T)
    "R' U' R' F R F' U R",                             # OLL 46 (C)
    "F R U R' U' R U R' U' F'",                        # OLL 48 (Small L)
    "F' L' U' L U L' U' L U F",                        # OLL 47 (Small L mirror)
    "F U R U' R' U R U' R' F'",                        # OLL 51 (I)
    "R U2 R2 F R F' R U2 R'",                          # OLL 35 (Fish)
    "R U R' U R' F R F' R U2 R'",                      # OLL 37 (Fish)
    "R U R' U R U' R' U' R' F R F'",                   # OLL 38 (W)
    "L' U' L U' L' U L U L F' L' F",                  # OLL 36 (W mirror)
    "R U R2 U' R' F R U R U' F'",                      # OLL 34 (C)
    "R' F R U R' U' F' U R",                           # OLL 40 (Lightning)
    "L F' L' U' L U F U' L'",                          # OLL 39 (Lightning mirror)
    "R' U' F U R U' R' F' R",                          # OLL 31 (P)
    "R U B' U' R' U R B R'",                           # OLL 32 (P mirror)
    "R U2 R2 F R F' U2 R' F R F'",                     # OLL 2 (Dot)
    "R U2 R2 F R F' U2 M'",                            # skipped if non-outer (filtered below)
    "F R U R' U' F' U F R U R' U' F'",                 # OLL 55/dot combos handled automatically too
    "R B' R' U' R U B U' R'",                          # OLL 49/mirror
    "L' B L U L' U' B' U L",                           # mirror
    "F R U R' U' S",                                   # filtered below
    "R U R' U R' F R F' U2 R' F R F'",                 # OLL 1 (Dot)
    "R' U' R U' R' U2 R F R U R' U' F'",               # OLL 42
    "R U R' U R U2 R' F R U R' U' F'",                 # OLL 41
    "R U2 R' U' R U' R' F U R U' R' F'",               # combo
    "R' F R2 B' R2 F' R2 B R'",                        # OLL 50
    "R B' R2 F R2 B R2 F' R",                          # OLL 49
    "R U R' U' B' R' F R F' B",                        # OLL 28-like pure outer
    "R' U' R U' R' U F' U F R",                        # OLL 52
    "R U R' U R U' B U' B' R'",                        # OLL 52 mirror
    "R U R' U' R' F R2 U R' U' F'",                    # OLL 9
    "R U R' U R' F R F' R U2 R'",                      # OLL 10-like
    "F U R U' R2 F' R U R U' R'",                      # OLL 13
    "R' F R U R' F' R F U' F'",                        # OLL 14
    "R U' R' U2 R U B U' B' U' R'",                    # OLL 29
    "F R' F R2 U' R' U' R U R' F2",                    # OLL 30
    "R U2 R' U' R U R' U' R U' R' F R U R' U' F'",
    "F R U' R' U' R U R' F'",                          # OLL 37 classic
    "R' F' L F R F' L' F",                             # OLL 24 alt
    "F R' F' L F R F' L'",                             # OLL 25 alt
    "R U R' U R U2 R' F' U' L' U L F",
    "L' U' L U' L' U2 L F U R U' R' F'",
    "R U2 R2 U' R2 U' R2 U2 R F R U R' U' F'",
    "R' F R' F' R2 U2 B' R B R'",                      # OLL 19/55
    "R U2 R2 U' R U' R' U2 F R F'",                    # OLL 55
    "F R U R' U' R F' L F R' F' L'",                  # OLL 56-like
    "R U R' U' L' U R U' L U' R' U R",                 # pure outer
)


def _oll_key(state: str) -> tuple[int, ...]:
    """Orientation signature of the U layer (tuple of 4 corner orientations + 4 edge orientations)."""
    # Corner slots 4..7, edge slots 8..11
    out = []
    for slot in range(4, 8):
        a, b, c = CORNER_SLOTS[slot]
        if state[a] == "Y":
            out.append(0)
        elif state[b] == "Y":
            out.append(1)
        else:
            out.append(2)
    for slot in range(8, 12):
        a, _ = EDGE_SLOTS[slot]
        out.append(0 if state[a] == "Y" else 1)
    return tuple(out)


_OLL_TABLE: dict[tuple[int, ...], list[str]] | None = None


def _get_oll_table() -> dict[tuple[int, ...], list[str]]:
    global _OLL_TABLE
    if _OLL_TABLE is not None:
        return _OLL_TABLE

    # Collect valid pure-6-face OLL generators + all 4 y-rotations of each
    valid_algs: list[list[str]] = [["U"], ["U'"], ["U2"]]
    seen: set[tuple[str, ...]] = {("U",), ("U'",), ("U2",)}
    for raw in _OLL_GENERATORS:
        toks = raw.split()
        if not all(t in MOVE_PERMS for t in toks):
            continue
        # Verify preserves F2L + Cross
        test_st = apply_moves(SOLVED, toks)
        if not (is_cross_solved(test_st) and all(is_f2l_slot_solved(test_st, s) for s in range(4))):
            continue
        for k in range(4):
            seq = simplify_moves(_rot_y_alg(raw, k))
            key = tuple(seq)
            if seq and key not in seen:
                seen.add(key)
                valid_algs.append(seq)

    # Represent each generator's inverse effect directly on the 216 OLL orientation states
    # Build transitions by applying inv(seq) to a canonical representative state for each OLL key
    goal_key = (0, 0, 0, 0, 0, 0, 0, 0)
    best: dict[tuple[int, ...], tuple[int, list[str]]] = {goal_key: (0, [])}
    rep: dict[tuple[int, ...], str] = {goal_key: SOLVED}
    pq: list[tuple[int, str, tuple[int, ...]]] = [(0, "", goal_key)]

    inv_algs = [(seq, invert_moves(seq)) for seq in valid_algs]

    while pq:
        cost, lex, key = heapq.heappop(pq)
        cur = best[key]
        if cost > cur[0] or (cost == cur[0] and lex > " ".join(cur[1])):
            continue
        st = rep[key]
        suffix = cur[1]
        for seq, inv_seq in inv_algs:
            prev_st = apply_moves(st, inv_seq)
            prev_key = _oll_key(prev_st)
            cand_seq = simplify_moves(seq + suffix)
            cand_cost = len(cand_seq)
            cand_lex = " ".join(cand_seq)
            old = best.get(prev_key)
            if old is None or cand_cost < old[0] or (cand_cost == old[0] and cand_lex < " ".join(old[1])):
                best[prev_key] = (cand_cost, cand_seq)
                rep[prev_key] = prev_st
                heapq.heappush(pq, (cand_cost, cand_lex, prev_key))

    assert len(best) == 216, f"OLL table covered {len(best)}/216 states"
    _OLL_TABLE = {k: seq for k, (_, seq) in best.items()}
    return _OLL_TABLE


def solve_oll(state: str) -> list[str]:
    return list(_get_oll_table()[_oll_key(state)])


# ---------------------------------------------------------------------------
# Stage 4: PLL exact table (all 288 top-layer permutation + AUF states)
# ---------------------------------------------------------------------------

# All 21 standard PLL algorithms in pure <U, D, F, B, L, R> notation
_PLL_ALGS = (
    # Edges only (4)
    "R U' R U R U R U' R' U' R2",                      # Ua
    "R2 U R U R' U' R' U' R' U R'",                    # Ub
    "R2 U2 R U2 R2 U2 R2 U2 R U2 R2",                  # H
    "R' U' R2 U R U R' U' R U R U' R U' R'",           # Z
    # Corners only (3)
    "R' F R' B2 R F' R' B2 R2",                        # Aa
    "R2 B2 R F R' B2 R F' R",                          # Ab
    "R' U L' D2 L U' R L' U R' D2 R U' L",             # E
    # Adjacent corner swaps (10)
    "R U R' U' R' F R2 U' R' U' R U R' F'",            # T
    "R U R' F' R U R' U' R' F R2 U' R' U'",            # Jb
    "L' U' L F L' U' L U L F' L2 U L U",              # Ja
    "R' U2 R U2 R' F R U R' U' R' F' R2",              # Rb
    "R U' R' U' R U R D R' U' R D' R' U2 R'",          # Ra
    "R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R",  # F
    "R2 U R' U R' U' R U' R2 D U' R' U R D'",          # Ga
    "R' U' R U D' R2 U R' U R U' R U' R2 D",           # Gb
    "R2 U' R U' R U R' U R2 D' U R U' R' D",           # Gc
    "R U R' U' D R2 U' R U' R' U R' U R2 D'",          # Gd
    # Diagonal corner swaps (4)
    "F R U' R' U' R U R' F' R U R' U' R' F R F'",      # Y
    "R' U R' U' B' R' B2 U' B' U B' R B R",            # V
    "R U R' U R U R' F' R U R' U' R' F R2 U' R' U2 R U' R'",  # Na
    "R' U R U' R' F' U' F R U R' F R' F' R U' R",      # Nb
)

# 12 top-layer side stickers in order: F top (18,19,20), R top (9,10,11), B top (45,46,47), L top (36,37,38)
_PLL_STICKERS = (18, 19, 20, 9, 10, 11, 45, 46, 47, 36, 37, 38)


def _pll_key(state: str) -> str:
    return "".join(state[i] for i in _PLL_STICKERS)


_PLL_TABLE: dict[str, list[str]] | None = None


def _get_pll_table() -> dict[str, list[str]]:
    global _PLL_TABLE
    if _PLL_TABLE is not None:
        return _PLL_TABLE

    solved_key = _pll_key(SOLVED)
    best: dict[str, tuple[int, list[str]]] = {solved_key: (0, [])}

    # Include pure AUF (PLL skip)
    for auf in ([], ["U"], ["U'"], ["U2"]):
        st = apply_moves(SOLVED, invert_moves(auf))
        k = _pll_key(st)
        c = len(auf)
        old = best.get(k)
        if old is None or c < old[0] or (c == old[0] and " ".join(auf) < " ".join(old[1])):
            best[k] = (c, auf)

    # For each of the 21 PLLs (and their 4 y-rotations), try all pre-AUF and post-AUF combinations
    auf_opts = ([], ["U"], ["U'"], ["U2"])
    for raw in _PLL_ALGS:
        toks = raw.split()
        test_st = apply_moves(SOLVED, toks)
        assert is_oll_solved(test_st), f"PLL alg breaks OLL/F2L: {raw}"
        for rot in range(4):
            alg = _rot_y_alg(raw, rot)
            for pre in auf_opts:
                for post in auf_opts:
                    full = simplify_moves(pre + alg + post)
                    st = apply_moves(SOLVED, invert_moves(full))
                    k = _pll_key(st)
                    c = len(full)
                    old = best.get(k)
                    if old is None or c < old[0] or (c == old[0] and " ".join(full) < " ".join(old[1])):
                        best[k] = (c, full)

    assert len(best) == 288, f"PLL table covered {len(best)}/288 states"
    _PLL_TABLE = {k: seq for k, (_, seq) in best.items()}
    return _PLL_TABLE


def solve_pll(state: str) -> list[str]:
    return list(_get_pll_table()[_pll_key(state)])


# ---------------------------------------------------------------------------
# Full CFOP teacher (stage-by-stage trace) & prompt/answer formatting
# ---------------------------------------------------------------------------

def solve_stage(state: str) -> tuple[str, list[str]] | None:
    """Solve the current first unsolved CFOP stage. Returns (stage_name, moves) or None if already solved."""
    st = current_stage(state)
    if st is None:
        return None
    if st == "Cross-1":
        return "Cross-1", solve_cross1(state)
    if st == "Cross-2":
        return "Cross-2", solve_cross2(state)
    if st.startswith("F2L-"):
        slot = int(st.split("-")[1]) - 1
        return st, solve_f2l_slot(state, slot)
    if st == "OLL":
        return "OLL", solve_oll(state)
    if st == "PLL":
        return "PLL", solve_pll(state)
    raise AssertionError(f"unknown stage {st}")


def solve_cfop(state: str) -> list[tuple[str, str, list[str]]]:
    """Solve any cube state step-by-step by CFOP stages.

    Returns a list of (state_before, stage_name, moves) for each unsolved stage encountered.
    """
    trace: list[tuple[str, str, list[str]]] = []
    cur = state
    for _ in range(len(STAGES)):
        res = solve_stage(cur)
        if res is None:
            break
        stage_name, moves = res
        assert moves, f"stage {stage_name} returned empty moves on unsolved cube"
        trace.append((cur, stage_name, moves))
        cur = apply_moves(cur, moves)
    assert cur == SOLVED, "CFOP teacher failed to solve cube"
    return trace


def state_text(state: str) -> str:
    """Format 54 stickers as 6 lines of 9 space-separated uppercase letters (1 sticker = 1 token in tok8192)."""
    lines = []
    for fi, face in enumerate(FACES):
        row = " ".join(state[fi * 9 : (fi + 1) * 9])
        lines.append(f"{face}: {row}")
    return "\n".join(lines)


def answer_text(stage_name: str, moves: list[str] | tuple[str, ...]) -> str:
    return f"{stage_name}: {' '.join(moves)}"


def parse_answer(text: str) -> tuple[str | None, list[str] | None]:
    """Parse model output '<Stage>: <m1> <m2> ...'. Returns (stage, moves) or (None, None) if invalid."""
    text = text.strip()
    if ":" not in text:
        return None, None
    head, rest = text.split(":", 1)
    stage = head.strip()
    if stage not in STAGES:
        return None, None
    moves = rest.strip().split()
    if not moves or not all(m in MOVE_PERMS for m in moves):
        return stage, None
    return stage, moves
