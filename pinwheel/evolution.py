"""《进化》 (Evolution) 2D sandbox world and paramecium base teacher (stage 19a).

A creature ('@') lives in a larger 2D grid world and observes a 9x9 egocentric window centered on itself.
Every cell symbol is chosen so that under the 8k BPE tokenizer (data/tok8192/tokenizer.json) NO two adjacent
symbols or newlines ever merge: every 9x9 grid is strictly 89 tokens with constant row stride 10.
The action is a single-token direction: U, D, L, R, or S (stay).

Epoch 0 (base world) has simple paramecium physics:
  - Eat '*' (food) to restore energy and score points.
  - Avoid '#' (wall), '^' (static spike), and 'P' (chasing predator).
  - '~' (narrow passage / bush) lets '@' pass, while large creatures ('P', 'W') cannot enter it.
  - '&' (mushroom), 'B' (beetle), 'W' (large beast) exist peacefully in epoch 0 as dormant ecological niches
    for future rule mutations (stage 19b+).
  - '?' (fog / unseen) masks cells outside the current vision radius during night/dim-vision steps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# 9x9 egocentric view (radius 4)
VIEW_RADIUS = 4
VIEW_SIZE = 2 * VIEW_RADIUS + 1  # 9

# Verified 1-token non-merging alphabet under data/tok8192/tokenizer.json
# Note: '@' is NOT written into the 9x9 observation; center (4,4) shows the actual terrain
# underneath the creature (e.g. '+' or '~') so standing inside a narrow passage is never occluded.
EMPTY = "+"
WALL = "#"
SELF = "@"  # used only for full-map ASCII/UI rendering, never inside the model's 9x9 view
FOOD = "*"
SPIKE = "^"
PREDATOR = "P"
FOG = "?"
NARROW = "~"
MUSHROOM = "&"
BEETLE = "B"
WOLF = "W"

ALPHABET = (EMPTY, WALL, FOOD, SPIKE, PREDATOR, FOG, NARROW, MUSHROOM, BEETLE, WOLF)

HEADER = "World"
HEADINGS = ("U", "D", "L", "R")
OPPOSITE_DIR = {"U": "D", "D": "U", "L": "R", "R": "L"}
QUESTION = "Move?"


def prompt_question(heading: str) -> str:
    """Question line carrying the creature's 1-token current heading ('Dir U Move?')."""
    h = heading if heading in OPPOSITE_DIR else "U"
    return f"Dir {h} Move?"

ACTIONS = ("U", "D", "L", "R", "S")
ACTION_DELTAS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
    "S": (0, 0),
}
DELTA_TO_ACTION = {v: k for k, v in ACTION_DELTAS.items()}

# Fog vision radius presets (Euclidean distance from center; 4 adjacent neighbors always stay visible)
FOG_RADII = (2.3, 3.2)
_FOG_MASK_CACHE: dict[float, np.ndarray] = {}


def _get_fog_mask(rad: float) -> np.ndarray:
    m = _FOG_MASK_CACHE.get(rad)
    if m is None:
        dr = np.arange(-VIEW_RADIUS, VIEW_RADIUS + 1)[:, None]
        dc = np.arange(-VIEW_RADIUS, VIEW_RADIUS + 1)[None, :]
        m = (dr * dr + dc * dc) > (rad * rad)
        m[VIEW_RADIUS, VIEW_RADIUS] = False
        _FOG_MASK_CACHE[rad] = m
    return m

# Precomputed (dr, dc) offsets ordered by Manhattan distance 2..5 for O(1)-avg beetle cohesion lookup
_BEETLE_COHESION_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (dr, dc)
    for d in (2, 3, 4, 5)
    for dr in range(-d, d + 1)
    for dc in sorted({-(d - abs(dr)), d - abs(dr)})
)


@dataclass(frozen=True)
class WorldRules:
    """Configurable world physics rules (epoch 0 defaults; extensible for future mutations / levels)."""

    map_size: int = 50
    max_energy: int = 90
    food_energy: int = 40
    target_food: int = 115
    num_predators: int = 12
    num_beetles: int = 26
    num_wolves: int = 14
    predator_aggro_dist: int = 4
    predator_speed: int = 1
    predator_move_prob: float = 0.75  # slightly slower than '@' so '@' can shake off a chase
    predator_blocked_by_narrow: bool = True
    # Future mutation hooks (inactive in epoch 0)
    spike_lethal: bool = True
    food_edible: bool = True
    food_lethal: bool = False
    mushroom_lethal: bool = False
    mushroom_edible: bool = False
    target_mushrooms: int | None = None  # None = Epoch 0 random count
    mushroom_swarm_lethal: int = 0  # 0 = off; k >= 2 = lethal if its orthogonally connected '&' patch has >= k cells
    mushroom_core_only_lethal: bool = False  # True: only cells with >= k-1 ortho '&' neighbors (dense core) are lethal
    mushroom_single_edible: bool = False  # True: stepping onto an isolated lone '&' eats it
    mushroom_cluster_prob: float = 0.0  # > 0: fraction of '&' seeded as orthogonal clusters (2-3 cells; 2..k if k >= 3)
    # '*' next to a 2+ cell '&' patch: "" = no effect; "near_lethal" = that '*' kills; "far_lethal" = every other '*' kills
    patch_food_rule: str = ""
    food_near_mushroom: float = 0.0  # fraction of '*' grown orthogonally next to a random '&'
    wolf_chases: bool = False
    wolf_lethal: bool = False
    wolf_speed: int = 1
    wolf_move_prob: float = 0.75
    wolf_blocked_by_narrow: bool = True
    wolf_loses_aggro_in_narrow: bool = False  # True: '@' sheltered inside '~' breaks wolf pursuit (burrow effect)
    beetle_swarm_lethal: int = 0  # 0 = harmless; k >= 2 = lethal if >= k beetles within dist 1
    beetle_cohesion: float = 0.0  # 0 = independent wander; >0 = prob to step toward nearby beetle (dist 2..4)
    beetle_single_edible: bool = False  # True: stepping onto an isolated lone 'B' (not in a swarm) eats it!
    narrow_scale: float = 1.0  # multiplier on narrow ('~') shelter density (1.0 = Epoch 0 default)
    animals_avoid_lethal_mushroom: bool = False  # True: P/W/B avoid stepping/spawning on lethal '&' (no hidden-mine occlusion)
    fog_radius: float | None = None  # None = full 9x9 daylight


EPOCH0_RULES = WorldRules()
# Fast equivalent-density 24x24 world used only when sampling 9x9 local training/eval views
SAMPLE_RULES = WorldRules(map_size=24, target_food=26, num_predators=3, num_beetles=6, num_wolves=3)


def grid_text(view: list[list[str]] | np.ndarray) -> str:
    return "\n".join("".join(row) for row in view)


def prompt_context(view: list[list[str]] | np.ndarray) -> str:
    return f"{HEADER}\n{grid_text(view)}"


def parse_action(text: str) -> str | None:
    s = text.strip().upper()
    if not s:
        return None
    tok = s.split()[0]
    if tok in ACTION_DELTAS:
        return tok
    if s[0] in ACTION_DELTAS:
        return s[0]
    return None


@dataclass
class World:
    """Mutable 2D sandbox world state."""

    terrain: np.ndarray  # (H, W) single-char U1: EMPTY, WALL, SPIKE, NARROW, MUSHROOM, FOOD
    self_pos: tuple[int, int]
    predators: list[tuple[int, int]] = field(default_factory=list)
    beetles: list[tuple[int, int]] = field(default_factory=list)
    wolves: list[tuple[int, int]] = field(default_factory=list)
    rules: WorldRules = field(default_factory=lambda: EPOCH0_RULES)
    heading: str = "U"
    energy: int = 90
    step_count: int = 0
    food_eaten: int = 0
    alive: bool = True
    death_cause: str | None = None
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @property
    def height(self) -> int:
        return int(self.terrain.shape[0])

    @property
    def width(self) -> int:
        return int(self.terrain.shape[1])

    def copy(self) -> "World":
        return World(
            terrain=self.terrain.copy(),
            self_pos=self.self_pos,
            predators=list(self.predators),
            beetles=list(self.beetles),
            wolves=list(self.wolves),
            rules=self.rules,
            heading=self.heading,
            energy=self.energy,
            step_count=self.step_count,
            food_eaten=self.food_eaten,
            alive=self.alive,
            death_cause=self.death_cause,
            rng=np.random.default_rng(int(self.rng.integers(0, 2**31 - 1))),
        )

    def render_full(self) -> list[str]:
        """Full map as list of strings (for debugging / replay export)."""
        grid = self.terrain.copy()
        for r, c in self.beetles:
            grid[r, c] = BEETLE
        for r, c in self.wolves:
            grid[r, c] = WOLF
        for r, c in self.predators:
            grid[r, c] = PREDATOR
        sr, sc = self.self_pos
        grid[sr, sc] = SELF
        return ["".join(row) for row in grid]

    def observe(self, fog_radius: float | None = None) -> np.ndarray:
        """9x9 egocentric view centered on self_pos.

        Center (4, 4) shows the true terrain underneath the creature (no '@' overlay), so standing
        on '~' (narrow shelter) or '&' (mushroom) stays fully visible. Out-of-bounds is WALL;
        outside fog_radius is FOG.
        """
        rad = self.rules.fog_radius if fog_radius is None else fog_radius
        sr, sc = self.self_pos
        h, w = self.height, self.width
        r0 = sr - VIEW_RADIUS
        c0 = sc - VIEW_RADIUS
        r1 = r0 + VIEW_SIZE
        c1 = c0 + VIEW_SIZE
        if r0 >= 0 and r1 <= h and c0 >= 0 and c1 <= w:
            view = self.terrain[r0:r1, c0:c1].copy()
        else:
            view = np.full((VIEW_SIZE, VIEW_SIZE), WALL, dtype="<U1")
            tr0, tr1 = max(0, r0), min(h, r1)
            tc0, tc1 = max(0, c0), min(w, c1)
            if tr0 < tr1 and tc0 < tc1:
                view[tr0 - r0 : tr1 - r0, tc0 - c0 : tc1 - c0] = self.terrain[tr0:tr1, tc0:tc1]

        # Overlay dynamic creatures in ascending priority (B < W < P), preserving center (4, 4) terrain
        for r, c in self.beetles:
            dr = r - sr
            if -VIEW_RADIUS <= dr <= VIEW_RADIUS:
                dc = c - sc
                if -VIEW_RADIUS <= dc <= VIEW_RADIUS and (dr != 0 or dc != 0):
                    view[dr + VIEW_RADIUS, dc + VIEW_RADIUS] = BEETLE
        for r, c in self.wolves:
            dr = r - sr
            if -VIEW_RADIUS <= dr <= VIEW_RADIUS:
                dc = c - sc
                if -VIEW_RADIUS <= dc <= VIEW_RADIUS and (dr != 0 or dc != 0):
                    view[dr + VIEW_RADIUS, dc + VIEW_RADIUS] = WOLF
        for r, c in self.predators:
            dr = r - sr
            if -VIEW_RADIUS <= dr <= VIEW_RADIUS:
                dc = c - sc
                if -VIEW_RADIUS <= dc <= VIEW_RADIUS and (dr != 0 or dc != 0):
                    view[dr + VIEW_RADIUS, dc + VIEW_RADIUS] = PREDATOR

        if rad is not None:
            view[_get_fog_mask(float(rad))] = FOG
        return view

    def _respawn_symbol(self, sym: str) -> None:
        occupied = {self.self_pos, *self.predators, *self.beetles, *self.wolves}
        empties = np.argwhere(self.terrain == EMPTY)
        if len(empties) == 0:
            return
        idx = self.rng.permutation(len(empties))
        for i in idx[:32]:
            r, c = int(empties[i, 0]), int(empties[i, 1])
            if (r, c) not in occupied:
                self.terrain[r, c] = sym
                return

    def _swarm_beetle_set(self) -> set[tuple[int, int]]:
        """Beetles that have at least one orthogonal adjacent beetle partner (a true cluster/swarm)."""
        bset = set(self.beetles)
        return {b for b in bset if any((b[0] + dr, b[1] + dc) in bset for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))}

    def _is_swarm_mushroom(self, r: int, c: int) -> bool:
        """True if (r, c) lies in an orthogonally connected mushroom patch of >= k cells (k = mushroom_swarm_lethal, min 2).
        When mushroom_core_only_lethal is True, only dense core cells with >= k-1 ortho '&' neighbors are lethal."""
        k = max(2, self.rules.mushroom_swarm_lethal)
        if self.rules.mushroom_core_only_lethal:
            h, w = self.height, self.width
            adj = sum(
                1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < h and 0 <= c + dc < w and self.terrain[r + dr, c + dc] == MUSHROOM
            )
            return adj >= k - 1
        return self._mushroom_patch_at_least(r, c, k)

    def _food_poisoned(self, r: int, c: int) -> bool:
        """patch_food_rule: is the '*' at (r, c) lethal given whether it touches a 2+ cell mushroom patch?"""
        h, w = self.height, self.width
        near = any(
            0 <= r + dr < h and 0 <= c + dc < w and self._mushroom_patch_at_least(r + dr, c + dc, 2)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        )
        return near if self.rules.patch_food_rule == "near_lethal" else not near

    def _mushroom_patch_at_least(self, r: int, c: int, k: int) -> bool:
        if self.terrain[r, c] != MUSHROOM:
            return False
        h, w = self.height, self.width
        seen = {(r, c)}
        stack = [(r, c)]
        while stack:
            pr, pc = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = pr + dr, pc + dc
                if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen and self.terrain[nr, nc] == MUSHROOM:
                    seen.add((nr, nc))
                    if len(seen) >= k:
                        return True
                    stack.append((nr, nc))
        return False

    def _respawn_mushroom_cluster(self) -> None:
        """Place a fresh isolated mushroom cluster of 2..k cells (k = mushroom_swarm_lethal >= 3)."""
        occupied = {self.self_pos, *self.predators, *self.beetles, *self.wolves}
        size = int(self.rng.integers(2, self.rules.mushroom_swarm_lethal + 1))
        for _ in range(64):
            if place_isolated_mushroom_cluster(self.terrain, self.rng, size, occupied):
                return

    def _respawn_lone_mushroom(self) -> None:
        occupied = {self.self_pos, *self.predators, *self.beetles, *self.wolves}
        empties = np.argwhere(self.terrain == EMPTY)
        if len(empties) == 0:
            return
        h, w = self.height, self.width
        idx = self.rng.permutation(len(empties))
        for i in idx[:64]:
            r, c = int(empties[i, 0]), int(empties[i, 1])
            if (r, c) in occupied:
                continue
            if any(0 <= r + dr < h and 0 <= c + dc < w and self.terrain[r + dr, c + dc] == MUSHROOM
                   for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                continue
            self.terrain[r, c] = MUSHROOM
            return
        self._respawn_symbol(MUSHROOM)

    def _respawn_beetle(self) -> None:
        occupied = {self.self_pos, *self.predators, *self.beetles, *self.wolves}
        sr, sc = self.self_pos
        blocked = (WALL, SPIKE, MUSHROOM) if (self.rules.animals_avoid_lethal_mushroom and self.rules.mushroom_lethal) else (WALL, SPIKE)
        for _ in range(40):
            r = int(self.rng.integers(1, self.height - 1))
            c = int(self.rng.integers(1, self.width - 1))
            if (r, c) not in occupied and self.terrain[r, c] not in blocked and abs(r - sr) + abs(c - sc) >= 4:
                self.beetles.append((r, c))
                return

    def _respawn_food(self) -> None:
        if self.rules.food_near_mushroom > 0 and self.rng.random() < self.rules.food_near_mushroom:
            occupied = {self.self_pos, *self.predators, *self.beetles, *self.wolves}
            if place_food_near_mushroom(self.terrain, self.rng, occupied):
                return
        self._respawn_symbol(FOOD)

    def _move_chaser(
        self,
        pos: tuple[int, int],
        other_blocked: set[tuple[int, int]],
        speed: int,
        move_prob: float,
        aggro_dist: int,
        blocked_by_narrow: bool,
        chases: bool,
        disengage: bool = False,
    ) -> tuple[int, int]:
        if move_prob < 1.0 and float(self.rng.random()) >= move_prob:
            return pos
        h, w = self.height, self.width
        cur = pos
        for _ in range(speed):
            r, c = cur
            sr, sc = self.self_pos
            dist_now = abs(r - sr) + abs(c - sc)
            cands: list[tuple[int, int]] = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                cell = self.terrain[nr, nc]
                if cell == WALL:
                    continue
                if cell == SPIKE and self.rules.spike_lethal:
                    continue
                if cell == MUSHROOM and self.rules.animals_avoid_lethal_mushroom and self.rules.mushroom_lethal:
                    continue
                if blocked_by_narrow and cell == NARROW:
                    continue
                if (nr, nc) in other_blocked:
                    continue
                if not chases and (nr, nc) == self.self_pos:
                    continue
                cands.append((nr, nc))
            if not cands:
                break
            if disengage and dist_now <= aggro_dist:
                dists = [abs(nr - sr) + abs(nc - sc) for nr, nc in cands]
                best = max(dists)
                best_cands = [p for p, d in zip(cands, dists) if d == best]
                cur = best_cands[int(self.rng.integers(len(best_cands)))]
            elif chases and dist_now <= aggro_dist:
                dists = [abs(nr - sr) + abs(nc - sc) for nr, nc in cands]
                best = min(dists)
                best_cands = [p for p, d in zip(cands, dists) if d == best]
                cur = best_cands[int(self.rng.integers(len(best_cands)))]
            else:
                cur = cands[int(self.rng.integers(len(cands)))]
            if chases and cur == self.self_pos:
                break
        return cur

    def step(self, action: str) -> dict:
        """Advance the world by one turn and return step diagnostics."""
        if not self.alive:
            return {"alive": False, "death_cause": self.death_cause, "ate": False, "bumped": False}
        if action not in ACTION_DELTAS:
            action = "S"

        self.step_count += 1
        dr, dc = ACTION_DELTAS[action]
        sr, sc = self.self_pos
        nr, nc = sr + dr, sc + dc
        bumped = False
        ate = False

        if 0 <= nr < self.height and 0 <= nc < self.width and self.terrain[nr, nc] != WALL:
            self.self_pos = (nr, nc)
            if action in OPPOSITE_DIR:
                self.heading = action
        else:
            bumped = action != "S"

        # 1. Immediate collision / terrain effects for '@'
        cr, cc = self.self_pos
        cell = self.terrain[cr, cc]
        if cell == SPIKE and self.rules.spike_lethal:
            self.alive, self.death_cause = False, "spike"
        elif cell == MUSHROOM and self.rules.mushroom_lethal:
            self.alive, self.death_cause = False, "mushroom"
        elif cell == MUSHROOM and self.rules.mushroom_swarm_lethal > 0 and self._is_swarm_mushroom(cr, cc):
            self.alive, self.death_cause = False, "mushroom_swarm"
        elif cell == FOOD and self.rules.food_lethal:
            self.alive, self.death_cause = False, "food_poison"
        elif cell == FOOD and self.rules.patch_food_rule and self._food_poisoned(cr, cc):
            self.alive, self.death_cause = False, "spore"
        elif self.self_pos in self.predators:
            self.alive, self.death_cause = False, "predator"
        elif self.rules.wolf_lethal and self.self_pos in self.wolves:
            self.alive, self.death_cause = False, "wolf"
        elif self.rules.beetle_swarm_lethal > 0:
            sw = self._swarm_beetle_set()
            if self.rules.beetle_single_edible:
                # Swarm-forage mode: stepping onto a clustered (swarm) beetle kills you;
                # stepping onto an isolated lone beetle is safe and eats it below!
                if self.self_pos in sw:
                    self.alive, self.death_cause = False, "beetle_swarm"
            else:
                near_b0 = sum(abs(br - cr) + abs(bc - cc) <= 1 for br, bc in self.beetles)
                if near_b0 >= self.rules.beetle_swarm_lethal:
                    self.alive, self.death_cause = False, "beetle_swarm"

        if not self.alive:
            return {"alive": False, "death_cause": self.death_cause, "ate": False, "bumped": bumped}

        if cell == FOOD and self.rules.food_edible:
            self.terrain[cr, cc] = EMPTY
            self.food_eaten += 1
            self.energy = min(self.rules.max_energy, self.energy + self.rules.food_energy)
            ate = True
            if int((self.terrain == FOOD).sum()) < self.rules.target_food:
                self._respawn_food()
        elif cell == MUSHROOM and (self.rules.mushroom_edible or self.rules.mushroom_single_edible):
            self.terrain[cr, cc] = EMPTY
            self.food_eaten += 1
            self.energy = min(self.rules.max_energy, self.energy + self.rules.food_energy)
            ate = True
            target_m = self.rules.target_mushrooms if self.rules.target_mushrooms is not None else self.rules.target_food
            if int((self.terrain == MUSHROOM).sum()) < target_m:
                if self.rules.mushroom_single_edible and self.rules.mushroom_swarm_lethal >= 3:
                    self._respawn_mushroom_cluster()
                elif self.rules.mushroom_single_edible and self.rules.mushroom_swarm_lethal > 0:
                    self._respawn_lone_mushroom()
                else:
                    self._respawn_symbol(MUSHROOM)
        elif self.rules.beetle_single_edible and self.self_pos in self.beetles:
            # Survived Phase 1 swarm check -> this beetle is guaranteed lone (isolated)! Eat it!
            self.beetles.remove(self.self_pos)
            self.food_eaten += 1
            self.energy = min(self.rules.max_energy, self.energy + self.rules.food_energy)
            ate = True
            if len(self.beetles) < self.rules.num_beetles:
                self._respawn_beetle()

        # 2. Move predators
        new_preds: list[tuple[int, int]] = []
        occupied_big = set(self.predators) | set(self.wolves)
        for p in self.predators:
            occupied_big.discard(p)
            np_pos = self._move_chaser(
                p,
                occupied_big,
                speed=self.rules.predator_speed,
                move_prob=self.rules.predator_move_prob,
                aggro_dist=self.rules.predator_aggro_dist,
                blocked_by_narrow=self.rules.predator_blocked_by_narrow,
                chases=True,
            )
            occupied_big.add(np_pos)
            new_preds.append(np_pos)
        self.predators = new_preds
        if self.self_pos in self.predators:
            self.alive, self.death_cause = False, "predator"
            return {"alive": False, "death_cause": self.death_cause, "ate": ate, "bumped": bumped}

        # 3. Move wolves
        self_sheltered = self.rules.wolf_loses_aggro_in_narrow and self.terrain[self.self_pos] == NARROW
        new_wolves: list[tuple[int, int]] = []
        for w_pos in self.wolves:
            occupied_big.discard(w_pos)
            nw_pos = self._move_chaser(
                w_pos,
                occupied_big,
                speed=self.rules.wolf_speed,
                move_prob=self.rules.wolf_move_prob,
                aggro_dist=self.rules.predator_aggro_dist,
                blocked_by_narrow=self.rules.wolf_blocked_by_narrow,
                chases=(self.rules.wolf_chases and not self_sheltered),
                disengage=self_sheltered,
            )
            occupied_big.add(nw_pos)
            new_wolves.append(nw_pos)
        self.wolves = new_wolves
        if self.rules.wolf_lethal and self.self_pos in self.wolves:
            self.alive, self.death_cause = False, "wolf"
            return {"alive": False, "death_cause": self.death_cause, "ate": ate, "bumped": bumped}

        # 4. Move beetles (when beetle_cohesion > 0, nearby beetles naturally flock into 2-4 beetle swarms
        # while isolated beetles still roam alone, giving clear single-vs-swarm contrast)
        new_beetles: list[tuple[int, int]] = []
        beetle_occ = set(self.beetles) | occupied_big | {self.self_pos}
        all_beetles_set = set(self.beetles)
        beetle_blocked = (WALL, SPIKE, MUSHROOM) if (self.rules.animals_avoid_lethal_mushroom and self.rules.mushroom_lethal) else (WALL, SPIKE)
        for b_pos in self.beetles:
            beetle_occ.discard(b_pos)
            move_p = 0.70 if self.rules.beetle_cohesion > 0 else 0.50
            if self.rng.random() < move_p:
                r, c = b_pos
                cands = []
                for dr2, dc2 in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr2, nc2 = r + dr2, c + dc2
                    if 0 <= nr2 < self.height and 0 <= nc2 < self.width:
                        if self.terrain[nr2, nc2] not in beetle_blocked and (nr2, nc2) not in beetle_occ:
                            cands.append((nr2, nc2))
                if not cands:
                    nb_pos = b_pos
                elif self.rules.beetle_cohesion > 0 and self.rng.random() < self.rules.beetle_cohesion:
                    # Find closest other beetle within Manhattan distance 2..5 (if already adjacent dist==1, drift together!)
                    target = None
                    for dr2, dc2 in _BEETLE_COHESION_OFFSETS:
                        cand = (r + dr2, c + dc2)
                        if cand in all_beetles_set:
                            target = cand
                            break
                    if target is not None:
                        tr, tc = target
                        dists = [abs(nr2 - tr) + abs(nc2 - tc) for nr2, nc2 in cands]
                        best_d = min(dists)
                        best_c = [p for p, d in zip(cands, dists) if d == best_d]
                        nb_pos = best_c[int(self.rng.integers(len(best_c)))]
                    else:
                        # Slightly drift toward '@' if already part of an adjacent swarm (dist==1 to another beetle)
                        has_adj = (
                            (r - 1, c) in all_beetles_set
                            or (r + 1, c) in all_beetles_set
                            or (r, c - 1) in all_beetles_set
                            or (r, c + 1) in all_beetles_set
                        )
                        if has_adj and abs(r - cr) + abs(c - cc) <= 5 and self.rng.random() < 0.6:
                            dists = [abs(nr2 - cr) + abs(nc2 - cc) for nr2, nc2 in cands]
                            best_d = min(dists)
                            best_c = [p for p, d in zip(cands, dists) if d == best_d]
                            nb_pos = best_c[int(self.rng.integers(len(best_c)))]
                        else:
                            nb_pos = cands[int(self.rng.integers(len(cands)))]
                else:
                    nb_pos = cands[int(self.rng.integers(len(cands)))]
            else:
                nb_pos = b_pos
            beetle_occ.add(nb_pos)
            new_beetles.append(nb_pos)
        self.beetles = new_beetles

        if self.rules.beetle_swarm_lethal > 0:
            if self.rules.beetle_single_edible:
                sw_after = self._swarm_beetle_set()
                if self.self_pos in sw_after:
                    self.alive, self.death_cause = False, "beetle_swarm"
                    return {"alive": False, "death_cause": self.death_cause, "ate": ate, "bumped": bumped}
            else:
                near_b = sum(abs(br - cr) + abs(bc - cc) <= 1 for br, bc in self.beetles)
                if near_b >= self.rules.beetle_swarm_lethal:
                    self.alive, self.death_cause = False, "beetle_swarm"
                    return {"alive": False, "death_cause": self.death_cause, "ate": ate, "bumped": bumped}

        # 5. Hunger / energy decay
        self.energy -= 1
        if self.energy <= 0:
            self.alive, self.death_cause = False, "starve"
            return {"alive": False, "death_cause": self.death_cause, "ate": ate, "bumped": bumped}

        return {"alive": True, "death_cause": None, "ate": ate, "bumped": bumped}


def place_isolated_mushroom_cluster(
    terrain: np.ndarray, rng: np.random.Generator, size: int, forbidden: set[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Grow one orthogonally connected cluster of `size` mushrooms by a random walk on empty interior cells.

    No cell of the cluster touches (8-neighborhood) any other mushroom, so clusters stay separate patches.
    Returns the placed cells, or [] (terrain untouched) if this attempt failed.
    """
    s = terrain.shape[0]

    def free(r: int, c: int, own: list[tuple[int, int]]) -> bool:
        if not (1 <= r < s - 1 and 1 <= c < s - 1) or terrain[r, c] != EMPTY or (r, c) in forbidden:
            return False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if (nr, nc) not in own and 0 <= nr < s and 0 <= nc < s and terrain[nr, nc] == MUSHROOM:
                    return False
        return True

    r, c = int(rng.integers(2, s - 2)), int(rng.integers(2, s - 2))
    if not free(r, c, []):
        return []
    cells = [(r, c)]
    terrain[r, c] = MUSHROOM
    while len(cells) < size:
        options = [
            (cr + dr, cc + dc)
            for cr, cc in cells
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if (cr + dr, cc + dc) not in cells and free(cr + dr, cc + dc, cells)
        ]
        if not options:
            for pr, pc in cells:
                terrain[pr, pc] = EMPTY
            return []
        nr, nc = options[int(rng.integers(len(options)))]
        terrain[nr, nc] = MUSHROOM
        cells.append((nr, nc))
    return cells


def place_food_near_mushroom(terrain: np.ndarray, rng: np.random.Generator, forbidden: set[tuple[int, int]]) -> bool:
    """Put one '*' on a random empty cell orthogonally next to a random mushroom; False if none was found."""
    mush = np.argwhere(terrain == MUSHROOM)
    if len(mush) == 0:
        return False
    s = terrain.shape[0]
    for i in rng.permutation(len(mush))[:32]:
        mr, mc = int(mush[i, 0]), int(mush[i, 1])
        for dr, dc in rng.permutation([(-1, 0), (1, 0), (0, -1), (0, 1)]):
            r, c = mr + int(dr), mc + int(dc)
            if 1 <= r < s - 1 and 1 <= c < s - 1 and terrain[r, c] == EMPTY and (r, c) not in forbidden:
                terrain[r, c] = FOOD
                return True
    return False


def random_world(rng: np.random.Generator, rules: WorldRules = EPOCH0_RULES) -> World:
    """Create a rich, walkable random 2D sandbox world with walls, narrow passages, hazards, food, and creatures."""
    s = rules.map_size
    terrain = np.full((s, s), EMPTY, dtype="<U1")
    terrain[0, :] = WALL
    terrain[-1, :] = WALL
    terrain[:, 0] = WALL
    terrain[:, -1] = WALL

    # Scale terrain features smoothly with interior area (reference: 22x22 = 484 cells)
    area_scale = max(0.5, ((s - 2) * (s - 2)) / 484.0)

    # Add short wall segments with occasional narrow ('~') gaps so shortcuts/shelters naturally occur
    n_segments = int(rng.integers(max(2, round(4 * area_scale)), max(4, round(10 * area_scale))))
    for _ in range(n_segments):
        horiz = bool(rng.integers(2))
        length = int(rng.integers(3, 8))
        r0 = int(rng.integers(2, s - 2))
        c0 = int(rng.integers(2, s - 2))
        gap_idx = int(rng.integers(length)) if rng.random() < 0.75 else -1
        for k in range(length):
            r = r0 if horiz else r0 + k
            c = c0 + k if horiz else c0
            if 2 <= r < s - 2 and 2 <= c < s - 2:
                terrain[r, c] = NARROW if k == gap_idx else WALL

    # Scatter extra standalone narrow bushes ('~')
    n_narrow_lo = max(2, round(4 * area_scale * rules.narrow_scale))
    n_narrow_hi = max(n_narrow_lo + 1, round(10 * area_scale * rules.narrow_scale))
    for _ in range(int(rng.integers(n_narrow_lo, n_narrow_hi))):
        r, c = int(rng.integers(1, s - 1)), int(rng.integers(1, s - 1))
        if terrain[r, c] == EMPTY:
            terrain[r, c] = NARROW

    # Scatter static spikes ('^') and dormant mushrooms ('&')
    def scatter(sym: str, count: int, forbidden: set[tuple[int, int]]) -> list[tuple[int, int]]:
        placed: list[tuple[int, int]] = []
        tries = 0
        while len(placed) < count and tries < count * 20:
            tries += 1
            r, c = int(rng.integers(1, s - 1)), int(rng.integers(1, s - 1))
            if terrain[r, c] == EMPTY and (r, c) not in forbidden:
                terrain[r, c] = sym
                placed.append((r, c))
                forbidden.add((r, c))
        return placed

    used: set[tuple[int, int]] = set()
    # Place '@' first on an open interior cell
    while True:
        sr, sc = int(rng.integers(2, s - 2)), int(rng.integers(2, s - 2))
        if terrain[sr, sc] == EMPTY:
            self_pos = (sr, sc)
            break
    # Keep immediate 1-step ring around spawn free of spikes and predators
    spawn_safe = {(sr + dr, sc + dc) for dr in range(-2, 3) for dc in range(-2, 3)}
    used |= spawn_safe

    scatter(SPIKE, int(rng.integers(max(4, round(8 * area_scale)), max(8, round(18 * area_scale)))), used)
    if rules.mushroom_swarm_lethal >= 3 or rules.patch_food_rule:
        # Isolated clusters of 2..k cells (k >= 3; only size-k patches are lethal), the rest isolated singles
        n_mush = rules.target_mushrooms if rules.target_mushrooms is not None else 120
        n_clust = int(round(n_mush * max(0.0, min(1.0, rules.mushroom_cluster_prob))))
        mush_placed = 0
        tries = 0
        while mush_placed < n_clust and tries < max(1, n_mush) * 40:
            tries += 1
            size = int(rng.integers(2, max(3, rules.mushroom_swarm_lethal) + 1))
            mush_placed += len(place_isolated_mushroom_cluster(terrain, rng, size, spawn_safe))
        tries = 0
        while mush_placed < n_mush and tries < max(1, n_mush) * 40:
            tries += 1
            mush_placed += len(place_isolated_mushroom_cluster(terrain, rng, 1, {self_pos}))
    elif rules.target_mushrooms is None and rules.mushroom_cluster_prob <= 0.0:
        scatter(MUSHROOM, int(rng.integers(max(4, round(8 * area_scale)), max(8, round(18 * area_scale)))), set([self_pos]))
    else:
        n_mush = rules.target_mushrooms if rules.target_mushrooms is not None else int(
            rng.integers(max(4, round(8 * area_scale)), max(8, round(18 * area_scale)))
        )
        n_clust = int(round(n_mush * max(0.0, min(1.0, rules.mushroom_cluster_prob))))
        mush_placed = 0
        tries = 0
        while mush_placed < n_clust and tries < max(1, n_mush) * 40:
            tries += 1
            r, c = int(rng.integers(2, s - 2)), int(rng.integers(2, s - 2))
            if terrain[r, c] != EMPTY or (r, c) in spawn_safe:
                continue
            cluster_sz = int(rng.integers(2, 4))
            placed_here = [(r, c)]
            terrain[r, c] = MUSHROOM
            for _ in range(cluster_sz - 1):
                if mush_placed + len(placed_here) >= n_clust:
                    break
                mr, mc = placed_here[-1]
                for dr2, dc2 in rng.permutation([(-1, 0), (1, 0), (0, -1), (0, 1)]):
                    nr2, nc2 = int(mr + dr2), int(mc + dc2)
                    if 1 <= nr2 < s - 1 and 1 <= nc2 < s - 1 and terrain[nr2, nc2] == EMPTY and (nr2, nc2) not in spawn_safe:
                        terrain[nr2, nc2] = MUSHROOM
                        placed_here.append((nr2, nc2))
                        break
            if len(placed_here) < 2:
                # Could not form a pair; undo so clusters stay genuine clusters
                terrain[r, c] = EMPTY
                continue
            mush_placed += len(placed_here)
        tries = 0
        while mush_placed < n_mush and tries < max(1, n_mush) * 40:
            tries += 1
            r, c = int(rng.integers(1, s - 1)), int(rng.integers(1, s - 1))
            if terrain[r, c] != EMPTY or (r, c) == self_pos:
                continue
            if rules.mushroom_swarm_lethal > 0 and any(
                terrain[r + dr2, c + dc2] == MUSHROOM for dr2, dc2 in ((-1, 0), (1, 0), (0, -1), (0, 1))
            ):
                continue
            terrain[r, c] = MUSHROOM
            mush_placed += 1
    if rules.food_near_mushroom > 0:
        n_near = int(round(rules.target_food * min(1.0, rules.food_near_mushroom)))
        for _ in range(n_near):
            place_food_near_mushroom(terrain, rng, {self_pos})
        scatter(FOOD, rules.target_food - n_near, set([self_pos]))
    else:
        scatter(FOOD, rules.target_food, set([self_pos]))

    # Place dynamic creatures
    animal_blocked = (WALL, SPIKE, MUSHROOM) if (rules.animals_avoid_lethal_mushroom and rules.mushroom_lethal) else (WALL, SPIKE)

    def place_creatures(count: int, min_dist_self: int, allow_narrow: bool) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        occ = {self_pos, *out}
        tries = 0
        while len(out) < count and tries < count * 40:
            tries += 1
            r, c = int(rng.integers(1, s - 1)), int(rng.integers(1, s - 1))
            if (r, c) in occ:
                continue
            cell = terrain[r, c]
            if cell in animal_blocked:
                continue
            if not allow_narrow and cell == NARROW:
                continue
            if abs(r - sr) + abs(c - sc) < min_dist_self:
                continue
            out.append((r, c))
            occ.add((r, c))
        return out

    predators = place_creatures(rules.num_predators, min_dist_self=4, allow_narrow=not rules.predator_blocked_by_narrow)
    occ_all = {self_pos, *predators}

    wolves: list[tuple[int, int]] = []
    wolf_min_dist = 4 if rules.wolf_lethal else 0
    wolf_blocked = (*animal_blocked, NARROW)
    for _ in range(rules.num_wolves * 25):
        if len(wolves) >= rules.num_wolves:
            break
        r, c = int(rng.integers(1, s - 1)), int(rng.integers(1, s - 1))
        if (
            (r, c) not in occ_all
            and terrain[r, c] not in wolf_blocked
            and abs(r - sr) + abs(c - sc) >= wolf_min_dist
        ):
            wolves.append((r, c))
            occ_all.add((r, c))

    beetles: list[tuple[int, int]] = []
    # If cohesion > 0, seed ~half the beetles as small 2-3 clusters and ~half as lone beetles
    if rules.beetle_cohesion > 0 and rules.num_beetles >= 6:
        n_clustered = rules.num_beetles // 2
        tries = 0
        while len(beetles) < n_clustered and tries < rules.num_beetles * 40:
            tries += 1
            r, c = int(rng.integers(2, s - 2)), int(rng.integers(2, s - 2))
            if (r, c) in occ_all or terrain[r, c] in animal_blocked or abs(r - sr) + abs(c - sc) < 4:
                continue
            cluster_sz = int(rng.integers(2, 4))
            placed_here = [(r, c)]
            occ_all.add((r, c))
            for _ in range(cluster_sz - 1):
                if len(beetles) + len(placed_here) >= n_clustered:
                    break
                br, bc = placed_here[-1]
                for dr2, dc2 in rng.permutation([(-1, 0), (1, 0), (0, -1), (0, 1)]):
                    nr2, nc2 = int(br + dr2), int(bc + dc2)
                    if 1 <= nr2 < s - 1 and 1 <= nc2 < s - 1 and (nr2, nc2) not in occ_all and terrain[nr2, nc2] not in animal_blocked:
                        placed_here.append((nr2, nc2))
                        occ_all.add((nr2, nc2))
                        break
            beetles.extend(placed_here)
    for _ in range(rules.num_beetles * 25):
        if len(beetles) >= rules.num_beetles:
            break
        r, c = int(rng.integers(1, s - 1)), int(rng.integers(1, s - 1))
        if (r, c) not in occ_all and terrain[r, c] not in animal_blocked:
            beetles.append((r, c))
            occ_all.add((r, c))

    return World(
        terrain=terrain,
        self_pos=self_pos,
        predators=predators,
        beetles=beetles,
        wolves=wolves,
        rules=rules,
        heading=HEADINGS[int(rng.integers(len(HEADINGS)))],
        energy=rules.max_energy,
        rng=rng,
    )


# ---------------------------------------------------------------------------
# Purely visual Epoch-0 Paramecium Teacher (reads ONLY the 9x9 view!)
# ---------------------------------------------------------------------------

_PASSABLE_SELF = frozenset((EMPTY, FOOD, NARROW, MUSHROOM, BEETLE, WOLF))
_PASSABLE_PRED = frozenset((EMPTY, FOOD, MUSHROOM, BEETLE, WOLF))


def _bfs_dists(view: np.ndarray, starts: list[tuple[int, int]], passable: frozenset[str]) -> np.ndarray:
    """Shortest-path distance on the 9x9 grid from any cell in `starts`, using only `passable` cells."""
    dist = np.full((VIEW_SIZE, VIEW_SIZE), 99, dtype=np.int16)
    q: deque[tuple[int, int]] = deque()
    for r, c in starts:
        if 0 <= r < VIEW_SIZE and 0 <= c < VIEW_SIZE and dist[r, c] > 0:
            dist[r, c] = 0
            q.append((r, c))
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < VIEW_SIZE and 0 <= nc < VIEW_SIZE and dist[nr, nc] > nd:
                if view[nr, nc] in passable:
                    dist[nr, nc] = nd
                    q.append((nr, nc))
    return dist


def classify_actions(view: np.ndarray) -> dict[str, str]:
    """Classify each of U/D/L/R/S as 'blocked', 'lethal', 'pred_risk', or 'safe' from the 9x9 view alone."""
    cr = cc = VIEW_RADIUS
    preds = [(int(r), int(c)) for r, c in np.argwhere(view == PREDATOR)]
    status: dict[str, str] = {}
    for act, (dr, dc) in ACTION_DELTAS.items():
        nr, nc = cr + dr, cc + dc
        cell = str(view[nr, nc])
        if cell == WALL:
            status[act] = "blocked"
        elif cell in (SPIKE, PREDATOR):
            status[act] = "lethal"
        elif cell != NARROW and any(abs(nr - pr) + abs(nc - pc) == 1 for pr, pc in preds):
            # Predator can step onto (nr, nc) immediately on the same turn unless (nr, nc) is NARROW
            status[act] = "pred_risk"
        else:
            status[act] = "safe"
    return status


def paramecium_optimal_actions(view: np.ndarray, heading: str = "U") -> list[str]:
    """Deterministic, 4-way symmetric optimal action set for Epoch-0 paramecium (9x9 view + 1-token heading).

    Hierarchy:
      1. Safety: avoid WALL, SPIKE, PREDATOR, and non-NARROW cells adjacent to a visible PREDATOR.
      2. Flee: if any predator is within path distance <= 4, maximize safe escape space & distance.
      3. Forage: otherwise, minimize BFS distance to nearest visible reachable FOOD '*' (prefer keeping
         current heading on ties for smooth motion).
      4. Cruise + Avoiding Reaction (real paramecium behavior): if no food is visible/reachable, keep
         swimming straight along `heading` while clear; upon hitting wall/spike/dead-end, turn 90 deg
         (left/right) and only reverse when both perpendicular turns are blocked.
    """
    cr = cc = VIEW_RADIUS
    status = classify_actions(view)
    safe = [a for a in ACTIONS if status[a] == "safe"]
    if not safe:
        fallback = [a for a in ACTIONS if status[a] == "pred_risk"]
        if fallback:
            return fallback
        fallback = [a for a in ACTIONS if status[a] == "blocked"]
        return ["S"] if "S" in fallback or not fallback else fallback

    preds = [(int(r), int(c)) for r, c in np.argwhere(view == PREDATOR)]
    foods = [(int(r), int(c)) for r, c in np.argwhere(view == FOOD)]

    pred_dist = _bfs_dists(view, preds, _PASSABLE_PRED) if preds else np.full((VIEW_SIZE, VIEW_SIZE), 99, dtype=np.int16)
    center_pred_d = int(pred_dist[cr, cc])
    food_dist = _bfs_dists(view, foods, _PASSABLE_SELF) if foods else np.full((VIEW_SIZE, VIEW_SIZE), 99, dtype=np.int16)

    def open_neighbors(r: int, c: int) -> int:
        cnt = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < VIEW_SIZE and 0 <= nc < VIEW_SIZE and view[nr, nc] in _PASSABLE_SELF:
                cnt += 1
        return cnt

    # Mode 1: Flee nearby predator (within BFS distance <= 4) without backing into corners
    if preds and center_pred_d <= 4:
        scores: dict[str, tuple[int, int, int, int]] = {}
        for a in safe:
            dr, dc = ACTION_DELTAS[a]
            nr, nc = cr + dr, cc + dc
            in_narrow = view[nr, nc] == NARROW
            pd = 12 if in_narrow else min(int(pred_dist[nr, nc]), 6)
            d_me = _bfs_dists(view, [(nr, nc)], _PASSABLE_SELF)
            esc = int(((d_me <= 3) & ((pred_dist >= 2) | (view == NARROW))).sum())
            safe_tier = 2 if (in_narrow or pd >= 3) else 1
            f_bonus = -int(food_dist[nr, nc]) if food_dist[nr, nc] < 99 else -20
            scores[a] = (safe_tier, esc // 3, pd, f_bonus)
        best = max(scores.values())
        return [a for a in safe if scores[a] == best]

    # Mode 2: Forage nearest reachable food
    safe_food_d = {a: int(food_dist[cr + ACTION_DELTAS[a][0], cc + ACTION_DELTAS[a][1]]) for a in safe}
    best_fd = min(safe_food_d.values())
    if best_fd < 99:
        cands = [a for a in safe if safe_food_d[a] == best_fd]
        non_s = [a for a in cands if a != "S"]
        if non_s:
            cands = non_s
        if len(cands) > 1 and preds:
            p_scores = {a: min(int(pred_dist[cr + ACTION_DELTAS[a][0], cc + ACTION_DELTAS[a][1]]), 6) for a in cands}
            mp = max(p_scores.values())
            cands = [a for a in cands if p_scores[a] == mp]
        if len(cands) > 1 and heading in cands:
            return [heading]
        return cands

    # Mode 3: Cruise straight along `heading`; on obstacle/dead-end, turn 90 deg before reversing
    move_safe = [a for a in safe if a != "S"]
    if not move_safe:
        return ["S"]
    good = [a for a in move_safe if open_neighbors(cr + ACTION_DELTAS[a][0], cc + ACTION_DELTAS[a][1]) >= 2]
    pool = good if good else move_safe
    if heading in pool:
        return [heading]
    opp = OPPOSITE_DIR.get(heading)
    perp = [a for a in pool if a != opp]
    return perp if perp else pool


def paramecium_teacher(view: np.ndarray, rng: np.random.Generator, heading: str = "U") -> str:
    """Sample uniformly among the 4-way symmetric optimal actions."""
    opts = paramecium_optimal_actions(view, heading)
    return opts[int(rng.integers(len(opts)))]


# ---------------------------------------------------------------------------
# Symmetry transforms (for unit testing equivariance)
# ---------------------------------------------------------------------------

_ROT90_ACT = {"U": "L", "L": "D", "D": "R", "R": "U", "S": "S"}  # np.rot90 (CCW)
_FLIPLR_ACT = {"U": "U", "D": "D", "L": "R", "R": "L", "S": "S"}


def rot90_view_action(view: np.ndarray, action: str, k: int = 1) -> tuple[np.ndarray, str]:
    v = np.rot90(view, k)
    a = action
    for _ in range(k % 4):
        a = _ROT90_ACT[a]
    return v, a


def fliplr_view_action(view: np.ndarray, action: str) -> tuple[np.ndarray, str]:
    return np.fliplr(view), _FLIPLR_ACT[action]


# ---------------------------------------------------------------------------
# Diverse training scenario sampler (all views come from valid Epoch-0 worlds)
# ---------------------------------------------------------------------------


def _inject_chase_scenario(w: World, rng: np.random.Generator) -> None:
    """Place 1-2 predators close to '@' (distance 1-3) so high-pressure flee & narrow-shelter frames are plentiful."""
    sr, sc = w.self_pos
    n_add = int(rng.integers(1, 3))
    occ = {w.self_pos, *w.predators, *w.wolves, *w.beetles}
    for _ in range(n_add):
        for _try in range(25):
            dr = int(rng.integers(-3, 4))
            dc = int(rng.integers(-3, 4))
            d = abs(dr) + abs(dc)
            if not (1 <= d <= 3):
                continue
            r, c = sr + dr, sc + dc
            if 1 <= r < w.height - 1 and 1 <= c < w.width - 1:
                if (r, c) not in occ and w.terrain[r, c] not in (WALL, SPIKE, NARROW):
                    w.predators.append((r, c))
                    occ.add((r, c))
                    break


def _inject_forage_scenario(w: World, rng: np.random.Generator) -> None:
    """Ensure 1-3 food items exist inside '@'s 9x9 view, possibly behind a wall/narrow gap or near spikes."""
    sr, sc = w.self_pos
    occ = {w.self_pos, *w.predators, *w.wolves, *w.beetles}
    for _ in range(int(rng.integers(1, 4))):
        for _try in range(20):
            dr = int(rng.integers(-VIEW_RADIUS, VIEW_RADIUS + 1))
            dc = int(rng.integers(-VIEW_RADIUS, VIEW_RADIUS + 1))
            if dr == 0 and dc == 0:
                continue
            r, c = sr + dr, sc + dc
            if 1 <= r < w.height - 1 and 1 <= c < w.width - 1:
                if (r, c) not in occ and w.terrain[r, c] == EMPTY:
                    w.terrain[r, c] = FOOD
                    occ.add((r, c))
                    break


def sample_example(rng: np.random.Generator, rules: WorldRules = SAMPLE_RULES) -> tuple[str, np.ndarray, str, str, list[str]]:
    """Sample one (subset, 9x9 view, heading, teacher_action, optimal_actions) training/eval example.

    Mixture:
      - ~50% rollout: natural frames after 0..25 teacher steps in a random sandbox world
      - ~18% chase: close-range predator flee & narrow-shelter situations
      - ~10% forage: local food-seeking around obstacles/narrow gaps
      - ~7%  cruise: no visible food (clear or wall-ahead) to sharpen straight cruise & 90-deg turning
      - ~15% fog: any of the above observed under dim/night vision (outer cells masked with '?')
    """
    u = float(rng.random())
    is_fog = u >= 0.85
    fog_rad = float(FOG_RADII[int(rng.integers(len(FOG_RADII)))]) if is_fog else None

    w = random_world(rng, rules)
    sub_u = float(rng.random()) if is_fog else (u / 0.85)
    if sub_u < 0.58:
        kind = "fog-rollout" if is_fog else "rollout"
        steps = int(rng.integers(0, 26))
        for _ in range(steps):
            v = w.observe(fog_rad)
            act = paramecium_teacher(v, rng, w.heading)
            w.step(act)
            if not w.alive:
                w = random_world(rng, rules)
    elif sub_u < 0.80:
        kind = "fog-chase" if is_fog else "chase"
        _inject_chase_scenario(w, rng)
    elif sub_u < 0.91:
        kind = "fog-forage" if is_fog else "forage"
        _inject_forage_scenario(w, rng)
    else:
        kind = "fog-cruise" if is_fog else "cruise"
        # Clear food inside the 9x9 view so straight cruise & wall-bounce turning get dense supervision
        sr, sc = w.self_pos
        r0, r1 = max(0, sr - VIEW_RADIUS), min(w.height, sr + VIEW_RADIUS + 1)
        c0, c1 = max(0, sc - VIEW_RADIUS), min(w.width, sc + VIEW_RADIUS + 1)
        sub = w.terrain[r0:r1, c0:c1]
        sub[sub == FOOD] = EMPTY

    view = w.observe(fog_rad)
    heading = w.heading
    opts = paramecium_optimal_actions(view, heading)
    act = opts[int(rng.integers(len(opts)))]
    return kind, view, heading, act, opts


# ---------------------------------------------------------------------------
# Episode rollout helper (shared by eval and replay generator)
# ---------------------------------------------------------------------------


def run_episode(
    policy: Callable[[np.ndarray, str], str],
    seed: int,
    max_steps: int = 200,
    rules: WorldRules = EPOCH0_RULES,
    record_frames: bool = False,
) -> dict:
    """Run one full sandbox episode and return summary stats (and optional frame-by-frame trace)."""
    rng = np.random.default_rng(seed)
    w = random_world(rng, rules)
    frames = []
    bumps = 0
    opt_hits = 0
    safe_hits = 0
    decisions = 0

    for t in range(max_steps):
        view = w.observe()
        heading = w.heading
        act = policy(view, heading)
        if act not in ACTION_DELTAS:
            act = "S"
        opts = paramecium_optimal_actions(view, heading)
        st = classify_actions(view)
        decisions += 1
        if act in opts:
            opt_hits += 1
        if st[act] == "safe":
            safe_hits += 1

        if record_frames:
            frames.append(
                {
                    "t": t,
                    "full": w.render_full(),
                    "view": ["".join(r) for r in view],
                    "self_pos": [w.self_pos[0], w.self_pos[1]],
                    "heading": heading,
                    "energy": w.energy,
                    "food_eaten": w.food_eaten,
                    "action": act,
                    "optimal": opts,
                }
            )

        info = w.step(act)
        if info["bumped"]:
            bumps += 1
        if not w.alive:
            if record_frames:
                frames.append(
                    {
                        "t": t + 1,
                        "full": w.render_full(),
                        "view": ["".join(r) for r in w.observe()],
                        "self_pos": [w.self_pos[0], w.self_pos[1]],
                        "heading": w.heading,
                        "energy": w.energy,
                        "food_eaten": w.food_eaten,
                        "action": None,
                        "optimal": [],
                        "death_cause": w.death_cause,
                    }
                )
            break

    out = {
        "seed": seed,
        "steps": w.step_count,
        "alive": w.alive,
        "death_cause": w.death_cause,
        "food_eaten": w.food_eaten,
        "bumps": bumps,
        "opt_acc": opt_hits / max(1, decisions),
        "safe_acc": safe_hits / max(1, decisions),
        "fog_radius": rules.fog_radius,
    }
    if record_frames:
        out["frames"] = frames
        out["map_size"] = rules.map_size
        out["max_energy"] = rules.max_energy
    return out
