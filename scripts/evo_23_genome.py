"""Stage 23: Zero-hardcoded developmental-genome blind evolution engine.

Pure natural selection over compact developmental genomes (zero RL, zero gradients,
zero world-copy rewind, zero death-cause inspection, zero task or symbol priors):

  1. SensoryRewire(src, dst)
     Rewires visual token `src` to `dst` in parallel on the raw observation grid.
  2. LateralGate(src, nbr, nbhd, match_dst, miss_dst)
     Local 2D lateral connection on the raw grid: if a cell holding `src` has at least
     one neighbor in `nbhd` holding `nbr`, remap to `match_dst`, else `miss_dst`
     (None keeps the underlying SensoryRewire or raw symbol).
  3. ReflexGate(cue_a, radius_a, cue_b, radius_b, mode, bias)
     Context-conditioned action logit bias over the generic action delta space.

Genes read the raw grid in parallel by default; a `serial` genome applies them in order instead,
each gene reading the previous gene's output (reflexes read the final remapped grid).
Frozen genomes of earlier epochs (the no-consolidation control) act after an individual's own genes.

All symbols are discovered online from raw observations during an initial unmutated
probe; mutations are blind random proposals filtered strictly by multi-generation
two-stage tournament survival + foraging - metabolic gene cost. Alternatively (evolve_fission)
individuals divide asexually in proportion to that fitness and the most abundant genotype wins.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids_batch, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

# Generic 2D local neighborhood offsets (no domain semantics)
NBHD_OFFSETS: dict[str, tuple[tuple[int, int], ...]] = {
    "ortho": ((-1, 0), (1, 0), (0, -1), (0, 1)),
    "diag": ((-1, -1), (-1, 1), (1, -1), (1, 1)),
    "moore": (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ),
    "off_u": ((-1, 0),),
    "off_d": ((1, 0),),
    "off_l": ((0, -1),),
    "off_r": ((0, 1),),
}
NBHD_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ortho",),
    ("moore",),
    ("diag",),
    ("off_u", "off_d", "off_l", "off_r"),
)

REFLEX_RADII: tuple[int, ...] = (0, 1, 2, 3, 4)
REFLEX_BIASES: tuple[float, ...] = (-8.0, -4.0, -2.0, 2.0, 4.0, 8.0)
REFLEX_MODES_SINGLE: tuple[str, ...] = ("stay", "toward_a", "away_a")
REFLEX_MODES_PAIR: tuple[str, ...] = ("stay", "toward_a", "away_a", "toward_b", "away_b")
ALL_PRIMITIVES: tuple[str, ...] = ("rewire", "lateral", "reflex")


# ---------------------------------------------------------------------------
# 1. Developmental Genome Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensoryRewire:
    src: str
    dst: str

    def to_dict(self) -> dict:
        return {"kind": "rewire", **asdict(self)}


@dataclass(frozen=True)
class LateralGate:
    src: str
    nbr: str
    nbhd: str
    match_dst: str | None
    miss_dst: str | None
    min_count: int = 1

    def to_dict(self) -> dict:
        d = {"kind": "lateral", **asdict(self)}
        if self.min_count == 1:
            d.pop("min_count", None)
        return d


@dataclass(frozen=True)
class ReflexGate:
    cue_a: str
    radius_a: int
    cue_b: str | None
    radius_b: int
    mode: str
    bias: float

    def to_dict(self) -> dict:
        return {"kind": "reflex", **asdict(self)}


Gene = Union[SensoryRewire, LateralGate, ReflexGate]


@dataclass(frozen=True)
class Genome:
    genes: tuple[Gene, ...] = ()
    serial: bool = False

    def __len__(self) -> int:
        return len(self.genes)

    def to_list(self) -> list[dict]:
        return [g.to_dict() for g in self.genes]

    @staticmethod
    def from_list(items: Sequence[dict], serial: bool = False) -> "Genome":
        out: list[Gene] = []
        for item in items:
            kind = item["kind"]
            if kind == "rewire":
                out.append(SensoryRewire(src=item["src"], dst=item["dst"]))
            elif kind == "lateral":
                out.append(
                    LateralGate(
                        src=item["src"],
                        nbr=item["nbr"],
                        nbhd=item["nbhd"],
                        match_dst=item["match_dst"],
                        miss_dst=item["miss_dst"],
                        min_count=int(item.get("min_count", 1)),
                    )
                )
            elif kind == "reflex":
                out.append(
                    ReflexGate(
                        cue_a=item["cue_a"],
                        radius_a=int(item["radius_a"]),
                        cue_b=item["cue_b"],
                        radius_b=int(item["radius_b"]),
                        mode=item["mode"],
                        bias=float(item["bias"]),
                    )
                )
            else:
                raise ValueError(f"Unknown gene kind: {kind}")
        return normalize_genome(Genome(tuple(out), serial))


def normalize_genome(genome: Genome, max_genes: int = 6) -> Genome:
    """Deduplicate identical genes; parallel genomes get canonical order (rewire -> lateral -> reflex),
    serial genomes keep their order (it is part of the phenotype)."""
    seen: set[Gene] = set()
    order_rank = {SensoryRewire: 0, LateralGate: 1, ReflexGate: 2}
    uniq: list[Gene] = []
    for g in genome.genes:
        if g not in seen:
            seen.add(g)
            uniq.append(g)
    if not genome.serial:
        uniq.sort(key=lambda g: (order_rank[type(g)], repr(g)))
    return Genome(tuple(uniq[:max_genes]), genome.serial)


def apply_sensory_genes(view: np.ndarray, genes: Sequence[Gene], serial: bool = False) -> np.ndarray:
    """Apply SensoryRewire and LateralGate in parallel on the raw 2D grid, or in order if `serial`."""
    if serial:
        out = view
        for g in genes:
            if isinstance(g, (SensoryRewire, LateralGate)):
                out = apply_sensory_genes(out, (g,))
        return out
    has_sensory = any(isinstance(g, (SensoryRewire, LateralGate)) for g in genes)
    if not has_sensory:
        return view
    out = view.copy()
    # Layer 1: parallel unconditional sensory rewires reading raw view
    for g in genes:
        if isinstance(g, SensoryRewire):
            out[view == g.src] = g.dst
    # Layer 2: local 2D lateral gates reading raw view, overriding when non-None
    h, w = view.shape
    for g in genes:
        if not isinstance(g, LateralGate):
            continue
        src_mask = view == g.src
        if not src_mask.any():
            continue
        nbr_mask = view == g.nbr
        nbr_cnt = np.zeros((h, w), dtype=np.int8)
        if nbr_mask.any():
            for dr, dc in NBHD_OFFSETS[g.nbhd]:
                r0 = max(0, -dr)
                r1 = min(h, h - dr)
                c0 = max(0, -dc)
                c1 = min(w, w - dc)
                nbr_cnt[r0:r1, c0:c1] += nbr_mask[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        matched = nbr_cnt >= g.min_count
        if g.match_dst is not None:
            out[src_mask & matched] = g.match_dst
        if g.miss_dst is not None:
            out[src_mask & (~matched)] = g.miss_dst
    return out


# Precomputed Manhattan distance grid around egocentric center
_CENTER = evo.VIEW_RADIUS
_GRID_R, _GRID_C = np.indices((evo.VIEW_SIZE, evo.VIEW_SIZE))
_MANHATTAN_CENTER = np.abs(_GRID_R - _CENTER) + np.abs(_GRID_C - _CENTER)
_ACT_DELTAS_LIST = [evo.ACTION_DELTAS[a] for a in evo.ACTIONS]
_STAY_IDX = next(i for i, (dr, dc) in enumerate(_ACT_DELTAS_LIST) if dr == 0 and dc == 0)


def _direction_mask(view: np.ndarray, sym: str, radius: int, toward: bool) -> np.ndarray:
    """Boolean mask over ACTIONS indicating moves that decrease (toward) or increase (away) distance to nearest sym."""
    mask = (view == sym) & (_MANHATTAN_CENTER <= radius)
    if not mask.any():
        return np.zeros(len(evo.ACTIONS), dtype=bool)
    rs, cs = np.nonzero(mask)
    dists = _MANHATTAN_CENTER[rs, cs]
    min_d = int(dists.min())
    nearest = [(int(r), int(c)) for r, c, d in zip(rs, cs, dists) if int(d) == min_d]
    out = np.zeros(len(evo.ACTIONS), dtype=bool)
    for a_idx, (dr, dc) in enumerate(_ACT_DELTAS_LIST):
        if dr == 0 and dc == 0:
            continue
        nr, nc = _CENTER + dr, _CENTER + dc
        for tr, tc in nearest:
            new_d = abs(tr - nr) + abs(tc - nc)
            if (toward and new_d < min_d) or ((not toward) and new_d > min_d):
                out[a_idx] = True
                break
    return out


def compute_reflex_bias(view: np.ndarray, genes: Sequence[Gene]) -> np.ndarray:
    """Compute additive action logit bias from all ReflexGate genes on raw view."""
    bias = np.zeros(len(evo.ACTIONS), dtype=np.float32)
    for g in genes:
        if not isinstance(g, ReflexGate):
            continue
        cond_a = bool(((view == g.cue_a) & (_MANHATTAN_CENTER <= g.radius_a)).any())
        if not cond_a:
            continue
        if g.cue_b is not None:
            cond_b = bool(((view == g.cue_b) & (_MANHATTAN_CENTER <= g.radius_b)).any())
            if not cond_b:
                continue
        if g.mode == "stay":
            bias[_STAY_IDX] += g.bias
        elif g.mode == "toward_a":
            bias[_direction_mask(view, g.cue_a, g.radius_a, toward=True)] += g.bias
        elif g.mode == "away_a":
            bias[_direction_mask(view, g.cue_a, g.radius_a, toward=False)] += g.bias
        elif g.mode == "toward_b" and g.cue_b is not None:
            bias[_direction_mask(view, g.cue_b, g.radius_b, toward=True)] += g.bias
        elif g.mode == "away_b" and g.cue_b is not None:
            bias[_direction_mask(view, g.cue_b, g.radius_b, toward=False)] += g.bias
    return bias


# ---------------------------------------------------------------------------
# 2. Fast Exact Token Table Encoder (matches prompt_ids_batch token-for-token)
# ---------------------------------------------------------------------------


class FastViewEncoder:
    """Exact lookup-table encoder for 9x9 grids + headings (100x faster than per-frame BPE)."""

    def __init__(self, tok) -> None:
        self.tok = tok
        self.templates: dict[str, np.ndarray] = {}
        self.sym_to_tid: dict[str, int] = {}
        self.grid_positions: np.ndarray | None = None

        # Discover exact grid token positions by comparing two distinct uniform grids
        base_sym = evo.ALPHABET[0]
        alt_sym = evo.ALPHABET[1]
        g0 = np.full((evo.VIEW_SIZE, evo.VIEW_SIZE), base_sym, dtype="<U1")
        g1 = np.full((evo.VIEW_SIZE, evo.VIEW_SIZE), alt_sym, dtype="<U1")
        seq0, seq1 = prompt_ids_batch(
            tok,
            [(evo.prompt_context(g0), evo.prompt_question(evo.HEADINGS[0])),
             (evo.prompt_context(g1), evo.prompt_question(evo.HEADINGS[0]))],
        )
        pos = [i for i, (a, b) in enumerate(zip(seq0, seq1)) if a != b]
        expected = evo.VIEW_SIZE * evo.VIEW_SIZE
        if len(pos) != expected:
            raise RuntimeError(f"Expected {expected} grid token positions, found {len(pos)}")
        self.grid_positions = np.asarray(pos, dtype=np.int64)
        self.seq_len = len(seq0)

        # Build templates per heading (and stacked table for vectorized encode_batch)
        self._heading_to_idx: dict[str, int] = {}
        tmpl_rows: list[np.ndarray] = []
        for idx_h, h in enumerate(evo.HEADINGS):
            ids = prompt_ids_batch(tok, [(evo.prompt_context(g0), evo.prompt_question(h))])[0]
            arr = np.asarray(ids, dtype=np.int64)
            self.templates[h] = arr
            self._heading_to_idx[h] = idx_h
            tmpl_rows.append(arr)
        self._tmpl_mat = np.stack(tmpl_rows, axis=0)

        # Lookup single-token id for every alphabet symbol
        for sym in evo.ALPHABET:
            gs = np.full((evo.VIEW_SIZE, evo.VIEW_SIZE), sym, dtype="<U1")
            ids = prompt_ids_batch(tok, [(evo.prompt_context(gs), evo.prompt_question(evo.HEADINGS[0]))])[0]
            self.sym_to_tid[sym] = int(ids[int(self.grid_positions[0])])

        # Fast ASCII-code lookup table for vectorized char -> tid mapping
        self._ascii_lut = np.full(256, self.sym_to_tid[base_sym], dtype=np.int64)
        for sym, tid in self.sym_to_tid.items():
            self._ascii_lut[ord(sym)] = tid

    def encode_batch(self, views: Sequence[np.ndarray], headings: Sequence[str]) -> torch.Tensor:
        n = len(views)
        if n == 0:
            return torch.empty((0, self.seq_len), dtype=torch.int64)
        h_map = self._heading_to_idx
        h_idx = [h_map.get(h, 0) for h in headings]
        out = self._tmpl_mat[h_idx].copy()
        codes = np.stack(views, axis=0).astype("<U1", copy=False).view(np.uint32).reshape(n, -1)
        out[:, self.grid_positions] = self._ascii_lut[codes]
        return torch.from_numpy(out)


def load_base_model(ckpt_path: str, device: str = "cuda", dtype: torch.dtype | None = None):
    """Load any standard-size GPT checkpoint (base or consolidated)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_cfg = copy.deepcopy(ck["model_config"])
    base_sd = {k: v.clone() for k, v in ck["model"].items()}
    tok_path = Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json"
    tok = load_tokenizer(tok_path)
    act_ids = [answer_ids_batch(tok, [a])[0][0] for a in evo.ACTIONS]
    model = GPT(GPTConfig(**base_cfg)).to(device)
    model.load_state_dict(base_sd)
    if dtype is None:
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = model.to(dtype=dtype).eval()
    return model, base_sd, base_cfg, tok, act_ids, ck


# ---------------------------------------------------------------------------
# 3. Batched Multi-Individual Natural Rollout Evaluator
# ---------------------------------------------------------------------------


@torch.inference_mode()
def genome_stages(
    views: Sequence[np.ndarray], genomes: Sequence[Genome], frozen: Sequence[Genome] = ()
) -> list[tuple[list[np.ndarray], list[np.ndarray], list[Genome]]]:
    """(input grids, output grids, genomes) per stage: each individual's own genome first, then the
    frozen genomes of earlier epochs, newest first, each reading what the stage before it produced.
    This mirrors a consolidated base, whose old concepts read the grid the new genes re-encoded."""
    n = len(views)
    cur = list(views)
    stages = []
    for stage_genomes in [list(genomes)] + [[fg] * n for fg in frozen]:
        out = [apply_sensory_genes(cur[i], stage_genomes[i].genes, stage_genomes[i].serial) for i in range(n)]
        stages.append((cur, out, stage_genomes))
        cur = out
    return stages


def forward_genome_logits(
    model: GPT,
    encoder: FastViewEncoder,
    act_t: torch.Tensor,
    views: Sequence[np.ndarray],
    headings: Sequence[str],
    genomes: Sequence[Genome],
    batch_size: int = 1024,
    device: str = "cuda",
    frozen: Sequence[Genome] = (),
) -> torch.Tensor:
    """Batched forward pass returning (N, len(ACTIONS)) float32 logits with sensory+reflex genes applied.

    `frozen` genomes (newest first) act after each individual's own genes, see `genome_stages`."""
    n = len(views)
    stages = genome_stages(views, genomes, frozen)
    mapped_views = stages[-1][1]
    x = encoder.encode_batch(mapped_views, headings)
    out_chunks = []
    use_amp = device.startswith("cuda") and next(model.parameters()).dtype == torch.float32
    for k in range(0, n, batch_size):
        xb = x[k : k + batch_size].to(device, non_blocking=True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(xb, last=True)[:, 0, :][:, act_t].float()
        else:
            lo = model(xb, last=True)[:, 0, :][:, act_t].float()
        out_chunks.append(lo.cpu())
    logits = torch.cat(out_chunks, dim=0)
    # Add reflex biases computed on each stage's input grid (on its remapped grid for serial genomes)
    for stage_in, stage_out, stage_genomes in stages:
        for i in range(n):
            gs = stage_genomes[i].genes
            if gs and any(isinstance(g, ReflexGate) for g in gs):
                b = compute_reflex_bias(stage_out[i] if stage_genomes[i].serial else stage_in[i], gs)
                logits[i] += torch.from_numpy(b)
    return logits


@torch.inference_mode()
def evaluate_genomes(
    model: GPT,
    encoder: FastViewEncoder,
    act_ids: Sequence[int],
    genomes: Sequence[Genome],
    world_factory: Callable[[np.random.Generator], evo.World],
    n_eps: int,
    seed_start: int,
    max_steps: int = 160,
    temp: float = 0.5,
    batch_size: int = 1024,
    gene_cost: float = 0.015,
    device: str = "cuda",
    frozen: Sequence[Genome] = (),
    shared_seeds: bool = True,
) -> list[dict]:
    """Evaluate a cohort of genomes in parallel on shared episode seeds (fair tournament).
    `frozen` genomes act after every individual's own genes and are not charged gene cost.
    With shared_seeds=False every (genome, episode) pair gets its own world instead.

    Returns one metrics dict per genome; death_causes is only collected for external reporting
    and is NEVER read by the evolutionary selection loop.
    """
    n_gen = len(genomes)
    if n_gen == 0 or n_eps == 0:
        return []
    act_t = torch.tensor(act_ids, device=device)

    # Flatten (genome_idx, ep_idx) into a single parallel world pool
    worlds: list[evo.World] = []
    owner: list[int] = []
    act_rngs: list[np.random.Generator] = []
    for gi in range(n_gen):
        for ei in range(n_eps):
            ep_seed = seed_start + ei + (0 if shared_seeds else gi * n_eps)
            worlds.append(world_factory(np.random.default_rng(ep_seed)))
            owner.append(gi)
            # Independent per-episode sampling rng (shared across genomes for variance reduction)
            act_rngs.append(np.random.default_rng(ep_seed * 17 + 31))

    alive_ids = list(range(len(worlds)))
    for _ in range(max_steps):
        if not alive_ids:
            break
        views = [worlds[wi].observe() for wi in alive_ids]
        headings = [worlds[wi].heading for wi in alive_ids]
        step_genomes = [genomes[owner[wi]] for wi in alive_ids]
        logits = forward_genome_logits(
            model, encoder, act_t, views, headings, step_genomes, batch_size=batch_size, device=device, frozen=frozen
        )
        if temp > 0:
            probs = F.softmax(logits / temp, dim=-1).numpy()
            cdfs = np.cumsum(probs, axis=-1)
            cdfs[:, -1] = 1.0
        else:
            cdfs = None
            argmax_a = logits.argmax(dim=-1).numpy()

        actions_tuple = evo.ACTIONS
        n_act_last = len(actions_tuple) - 1
        next_alive: list[int] = []
        for j, wi in enumerate(alive_ids):
            if cdfs is not None:
                u = act_rngs[wi].random()
                row = cdfs[j]
                a_idx = n_act_last
                for k_a in range(n_act_last):
                    if u < row[k_a]:
                        a_idx = k_a
                        break
            else:
                a_idx = int(argmax_a[j])
            info = worlds[wi].step(actions_tuple[a_idx])
            if info["alive"]:
                next_alive.append(wi)
        alive_ids = next_alive

    # Aggregate per genome
    results: list[dict] = []
    for gi in range(n_gen):
        lo = gi * n_eps
        hi = lo + n_eps
        ws = worlds[lo:hi]
        alive_cnt = sum(1 for w in ws if w.alive)
        alive_rate = alive_cnt / n_eps
        avg_steps = float(np.mean([w.step_count for w in ws]))
        avg_food = float(np.mean([w.food_eaten for w in ws]))
        causes: dict[str, int] = {}
        for w in ws:
            if not w.alive:
                k = str(w.death_cause)
                causes[k] = causes.get(k, 0) + 1
        fitness = (
            0.70 * alive_rate
            + 0.30 * (avg_steps / max(1, max_steps))
            + 0.005 * avg_food
            - gene_cost * len(genomes[gi])
        )
        results.append(
            {
                "alive_rate": round(alive_rate, 4),
                "avg_steps": round(avg_steps, 2),
                "avg_food": round(avg_food, 2),
                "fitness": round(float(fitness), 5),
                "n_genes": len(genomes[gi]),
                "death_causes": causes,
            }
        )
    return results


@torch.no_grad()
def discover_observed_symbols(
    model: GPT,
    encoder: FastViewEncoder,
    act_ids: Sequence[int],
    world_factory: Callable[[np.random.Generator], evo.World],
    n_eps: int = 8,
    max_steps: int = 60,
    seed: int = 1000,
    device: str = "cuda",
    frozen: Sequence[Genome] = (),
) -> list[str]:
    """Run an unmutated organism briefly to discover which symbols exist in its environment."""
    act_t = torch.tensor(act_ids, device=device)
    worlds = [world_factory(np.random.default_rng(seed + i)) for i in range(n_eps)]
    rng = np.random.default_rng(seed + 999)
    seen: set[str] = set()
    alive = list(range(n_eps))
    empty_genome = Genome()
    for _ in range(max_steps):
        if not alive:
            break
        views = [worlds[i].observe() for i in alive]
        for v in views:
            seen.update(np.unique(v).tolist())
        headings = [worlds[i].heading for i in alive]
        logits = forward_genome_logits(
            model, encoder, act_t, views, headings, [empty_genome] * len(alive), device=device, frozen=frozen
        )
        probs = F.softmax(logits / 0.8, dim=-1).numpy()
        nxt = []
        for j, i in enumerate(alive):
            p = probs[j] / probs[j].sum()
            a_idx = int(rng.choice(len(evo.ACTIONS), p=p))
            if worlds[i].step(evo.ACTIONS[a_idx])["alive"]:
                nxt.append(i)
        alive = nxt
    # Exclude fog symbol (unseen mask) if present
    seen.discard(evo.FOG)
    return sorted(seen)


# ---------------------------------------------------------------------------
# 4. Blind Developmental Mutation & Crossover Operators (Zero Task Priors)
# ---------------------------------------------------------------------------


def _pick(rng: np.random.Generator, items: Sequence):
    return items[int(rng.integers(len(items)))]


def _random_nbhd(rng: np.random.Generator) -> str:
    grp = _pick(rng, NBHD_GROUPS)
    return str(_pick(rng, grp))


def _genome_active_symbols(genome: Genome) -> list[str]:
    syms: list[str] = []
    for g in genome.genes:
        if isinstance(g, (SensoryRewire, LateralGate)):
            syms.append(g.src)
        elif isinstance(g, ReflexGate):
            syms.append(g.cue_a)
            if g.cue_b is not None:
                syms.append(g.cue_b)
    return sorted(set(syms))


def _genome_written_symbols(genome: Genome) -> list[str]:
    """Symbols produced by existing sensory genes (available for downstream serial reads)."""
    syms: list[str] = []
    for g in genome.genes:
        if isinstance(g, SensoryRewire):
            syms.append(g.dst)
        elif isinstance(g, LateralGate):
            if g.match_dst is not None:
                syms.append(g.match_dst)
            if g.miss_dst is not None:
                syms.append(g.miss_dst)
    return sorted(set(syms))


def _sample_min_count(rng: np.random.Generator, nbhd: str, max_threshold: int) -> int:
    """Sample neighbor count threshold k in [1, hi]; max_threshold <= 0 uses full len(nbhd)."""
    cap = len(NBHD_OFFSETS[nbhd]) if max_threshold <= 0 else min(max_threshold, len(NBHD_OFFSETS[nbhd]))
    if cap <= 1:
        return 1
    return int(rng.integers(1, cap + 1))


def random_gene(
    rng: np.random.Generator,
    symbols: Sequence[str],
    primitives: Sequence[str] = ALL_PRIMITIVES,
    coopt_symbols: Sequence[str] = (),
    target_symbols: Sequence[str] | None = None,
    max_threshold: int = 1,
) -> Gene:
    """Sample a blind random developmental gene from the allowed primitive set.

    `symbols` are stimuli observed in the current world (plus any upstream serial markers);
    `target_symbols` are all internal concept tokens known to the organism's brain.
    """
    targets = symbols if target_symbols is None else target_symbols
    kind = str(_pick(rng, primitives))
    if kind == "rewire":
        src = str(_pick(rng, symbols))
        dst = str(_pick(rng, [s for s in targets if s != src]))
        return SensoryRewire(src=src, dst=dst)

    if kind == "lateral":
        if coopt_symbols and rng.random() < 0.45:
            src = str(_pick(rng, coopt_symbols))
        else:
            src = str(_pick(rng, symbols))
        # Uniform sampling over observed stimuli (no artificial bias toward self-coupling nbr == src)
        nbr = str(_pick(rng, symbols))
        nbhd = _random_nbhd(rng)
        min_count = _sample_min_count(rng, nbhd, max_threshold)
        others = [s for s in targets if s != src]
        # Randomly choose whether match, miss, or both remap
        branch = int(rng.integers(3))
        if branch == 0:
            match_dst = str(_pick(rng, others))
            miss_dst = None
        elif branch == 1:
            match_dst = None
            miss_dst = str(_pick(rng, others))
        else:
            match_dst = str(_pick(rng, others))
            miss_dst = str(_pick(rng, [s for s in others if s != match_dst])) if len(others) > 1 else None
        return LateralGate(
            src=src, nbr=nbr, nbhd=nbhd, match_dst=match_dst, miss_dst=miss_dst, min_count=min_count
        )

    if kind == "reflex":
        # Co-option: 50% chance to build a reflex around a symbol already sensitized in the genome
        if coopt_symbols and rng.random() < 0.5:
            cue_a = str(_pick(rng, coopt_symbols))
        else:
            cue_a = str(_pick(rng, symbols))
        radius_a = int(_pick(rng, REFLEX_RADII))
        if rng.random() < 0.5:
            cue_b = str(_pick(rng, [s for s in symbols if s != cue_a]))
            radius_b = int(_pick(rng, REFLEX_RADII))
            mode = str(_pick(rng, REFLEX_MODES_PAIR))
        else:
            cue_b = None
            radius_b = 0
            mode = str(_pick(rng, REFLEX_MODES_SINGLE))
        bias = float(_pick(rng, REFLEX_BIASES))
        return ReflexGate(
            cue_a=cue_a,
            radius_a=radius_a,
            cue_b=cue_b,
            radius_b=radius_b,
            mode=mode,
            bias=bias,
        )

    raise ValueError(f"Unknown primitive: {kind}")


def mutate_single_gene(
    gene: Gene,
    rng: np.random.Generator,
    symbols: Sequence[str],
    primitives: Sequence[str],
    target_symbols: Sequence[str] | None = None,
    max_threshold: int = 1,
) -> Gene:
    """Point-mutate one attribute of an existing gene (or specialize rewire -> lateral)."""
    targets = symbols if target_symbols is None else target_symbols
    if isinstance(gene, SensoryRewire):
        # Gene duplication/specialization: optionally specialize into a LateralGate if allowed
        if "lateral" in primitives and rng.random() < 0.35:
            nbr = str(_pick(rng, symbols))
            nbhd = _random_nbhd(rng)
            min_count = _sample_min_count(rng, nbhd, max_threshold)
            others = [s for s in targets if s != gene.src and s != gene.dst]
            alt = _pick(rng, [None] + others) if others else None
            if rng.random() < 0.5:
                return LateralGate(
                    src=gene.src, nbr=nbr, nbhd=nbhd, match_dst=alt, miss_dst=gene.dst, min_count=min_count
                )
            return LateralGate(
                src=gene.src, nbr=nbr, nbhd=nbhd, match_dst=gene.dst, miss_dst=alt, min_count=min_count
            )
        if rng.random() < 0.5:
            dst = str(_pick(rng, [s for s in targets if s != gene.src]))
            return SensoryRewire(src=gene.src, dst=dst)
        src = str(_pick(rng, [s for s in symbols if s != gene.dst]))
        return SensoryRewire(src=src, dst=gene.dst)

    if isinstance(gene, LateralGate):
        n_fields = 6 if (max_threshold <= 0 or max_threshold > 1) else 5
        field_id = int(rng.integers(n_fields))
        others_tgt = [s for s in targets if s != gene.src]
        if field_id == 0:
            nbr = str(_pick(rng, symbols))
            return LateralGate(gene.src, nbr, gene.nbhd, gene.match_dst, gene.miss_dst, gene.min_count)
        if field_id == 1:
            nbhd = _random_nbhd(rng)
            mc = min(gene.min_count, len(NBHD_OFFSETS[nbhd]))
            return LateralGate(gene.src, gene.nbr, nbhd, gene.match_dst, gene.miss_dst, mc)
        if field_id == 2:
            cands = [None] + others_tgt if gene.miss_dst is not None else others_tgt
            return LateralGate(gene.src, gene.nbr, gene.nbhd, _pick(rng, cands), gene.miss_dst, gene.min_count)
        if field_id == 3:
            cands = [None] + others_tgt if gene.match_dst is not None else others_tgt
            return LateralGate(gene.src, gene.nbr, gene.nbhd, gene.match_dst, _pick(rng, cands), gene.min_count)
        if field_id == 5:
            mc = _sample_min_count(rng, gene.nbhd, max_threshold)
            return LateralGate(gene.src, gene.nbr, gene.nbhd, gene.match_dst, gene.miss_dst, mc)
        src = str(_pick(rng, symbols))
        nbr = src if gene.nbr == gene.src else gene.nbr
        return LateralGate(src, nbr, gene.nbhd, gene.match_dst, gene.miss_dst, gene.min_count)

    if isinstance(gene, ReflexGate):
        field_id = int(rng.integers(6))
        if field_id == 0:
            return ReflexGate(str(_pick(rng, symbols)), gene.radius_a, gene.cue_b, gene.radius_b, gene.mode, gene.bias)
        if field_id == 1:
            return ReflexGate(gene.cue_a, int(_pick(rng, REFLEX_RADII)), gene.cue_b, gene.radius_b, gene.mode, gene.bias)
        if field_id == 2:
            if gene.cue_b is None or rng.random() < 0.5:
                cue_b = str(_pick(rng, [s for s in symbols if s != gene.cue_a]))
                return ReflexGate(gene.cue_a, gene.radius_a, cue_b, int(_pick(rng, REFLEX_RADII)), gene.mode, gene.bias)
            mode = gene.mode if gene.mode in REFLEX_MODES_SINGLE else str(_pick(rng, REFLEX_MODES_SINGLE))
            return ReflexGate(gene.cue_a, gene.radius_a, None, 0, mode, gene.bias)
        if field_id == 3:
            return ReflexGate(gene.cue_a, gene.radius_a, gene.cue_b, int(_pick(rng, REFLEX_RADII)), gene.mode, gene.bias)
        if field_id == 4:
            modes = REFLEX_MODES_PAIR if gene.cue_b is not None else REFLEX_MODES_SINGLE
            return ReflexGate(gene.cue_a, gene.radius_a, gene.cue_b, gene.radius_b, str(_pick(rng, modes)), gene.bias)
        return ReflexGate(gene.cue_a, gene.radius_a, gene.cue_b, gene.radius_b, gene.mode, float(_pick(rng, REFLEX_BIASES)))

    return gene


def mutate_genome(
    genome: Genome,
    rng: np.random.Generator,
    symbols: Sequence[str],
    primitives: Sequence[str] = ALL_PRIMITIVES,
    max_genes: int = 6,
    target_symbols: Sequence[str] | None = None,
    max_threshold: int = 1,
) -> Genome:
    """Blindly mutate a genome by adding, deleting, point-mutating, or replacing a gene."""
    genes = list(genome.genes)
    coopt = _genome_active_symbols(genome)
    # In serial genomes, symbols written by upstream genes become readable by downstream genes
    read_syms = sorted(set(symbols) | set(_genome_written_symbols(genome))) if genome.serial else symbols
    if not genes:
        genes.append(
            random_gene(
                rng, read_syms, primitives, coopt, target_symbols=target_symbols, max_threshold=max_threshold
            )
        )
        return normalize_genome(Genome(tuple(genes), genome.serial), max_genes=max_genes)

    r = float(rng.random())
    if r < 0.35 and len(genes) < max_genes:
        # Add a new blind random gene (at a random position when order matters)
        new_gene = random_gene(
            rng, read_syms, primitives, coopt, target_symbols=target_symbols, max_threshold=max_threshold
        )
        if genome.serial:
            genes.insert(int(rng.integers(len(genes) + 1)), new_gene)
        else:
            genes.append(new_gene)
    elif r < 0.52:
        # Delete a random gene (allows pruning useless mutations under metabolic pressure)
        del genes[int(rng.integers(len(genes)))]
    elif r < 0.85:
        # Point-mutate one existing gene
        idx = int(rng.integers(len(genes)))
        genes[idx] = mutate_single_gene(
            genes[idx], rng, read_syms, primitives, target_symbols=target_symbols, max_threshold=max_threshold
        )
    else:
        # Replace one gene with a fresh random gene
        idx = int(rng.integers(len(genes)))
        genes[idx] = random_gene(
            rng, read_syms, primitives, coopt, target_symbols=target_symbols, max_threshold=max_threshold
        )
    return normalize_genome(Genome(tuple(genes), genome.serial), max_genes=max_genes)


def crossover_genomes(
    parent_a: Genome,
    parent_b: Genome,
    rng: np.random.Generator,
    max_genes: int = 6,
) -> Genome:
    """Uniform gene-set recombination of two parents."""
    pool = list(dict.fromkeys(parent_a.genes + parent_b.genes))
    if not pool:
        return Genome(serial=parent_a.serial)
    kept = [g for g in pool if rng.random() < 0.5]
    if not kept:
        kept = [_pick(rng, pool)]
    if len(kept) > max_genes:
        idx = rng.choice(len(kept), size=max_genes, replace=False)
        kept = [kept[int(i)] for i in idx]
    return normalize_genome(Genome(tuple(kept), parent_a.serial), max_genes=max_genes)


# ---------------------------------------------------------------------------
# 5. Multi-Generation Two-Stage Natural Selection Loop
# ---------------------------------------------------------------------------


def evolve_blind(
    model: GPT,
    encoder: FastViewEncoder,
    act_ids: Sequence[int],
    world_factory: Callable[[np.random.Generator], evo.World],
    *,
    pop_size: int = 96,
    generations: int = 20,
    screen_eps: int = 8,
    verify_top_k: int = 20,
    verify_eps: int = 24,
    elite_k: int = 6,
    max_genes: int = 6,
    gene_cost: float = 0.015,
    max_steps: int = 160,
    temp: float = 0.5,
    primitives: Sequence[str] = ALL_PRIMITIVES,
    evo_seed: int = 0,
    batch_size: int = 512,
    device: str = "cuda",
    verbose: bool = True,
    serial: bool = False,
    frozen: Sequence[Genome] = (),
    max_threshold: int = 1,
) -> dict:
    """Run blind multi-generation developmental evolution with zero task priors.

    Each generation uses fresh world seeds (shared across individuals within that generation)
    so survival cannot overfit fixed layouts.
    """
    t0 = time.time()
    rng = np.random.default_rng(evo_seed * 10007 + 42)
    primitives = tuple(primitives)

    # 1. Discover observed stimuli purely from unmutated environmental probes;
    #    target concept vocabulary is the organism's full innate/learned alphabet (excluding unseen mask).
    symbols = discover_observed_symbols(
        model, encoder, act_ids, world_factory, n_eps=8, max_steps=60, seed=10_000_000 + evo_seed * 1000, device=device,
        frozen=frozen,
    )
    target_symbols = sorted(set(symbols) | {s for s in evo.ALPHABET if s != evo.FOG})
    if verbose:
        print(
            f"[evo23 seed={evo_seed}] observed {len(symbols)} stimuli={symbols} | "
            f"brain concepts={len(target_symbols)} | primitives={primitives}",
            flush=True,
        )

    # 2. Initialize generation 0: unmutated base + blind 1-2 gene random variants
    empty = Genome(serial=serial)
    population: list[Genome] = [empty]
    seen_init: set[Genome] = {empty}
    tries = 0
    while len(population) < pop_size and tries < pop_size * 20:
        tries += 1
        n_g = 1 if (max_genes == 1 or rng.random() < 0.7) else min(2, max_genes)
        g = normalize_genome(
            Genome(
                tuple(
                    random_gene(
                        rng, symbols, primitives, target_symbols=target_symbols, max_threshold=max_threshold
                    )
                    for _ in range(n_g)
                ),
                serial,
            ),
            max_genes=max_genes,
        )
        if g not in seen_init:
            seen_init.add(g)
            population.append(g)
    while len(population) < pop_size:
        population.append(
            mutate_genome(
                empty,
                rng,
                symbols,
                primitives,
                max_genes=max_genes,
                target_symbols=target_symbols,
                max_threshold=max_threshold,
            )
        )

    history: list[dict] = []
    best_overall_genome = empty
    best_overall_fit = -1e9
    best_overall_metrics: dict = {}

    for gen in range(generations):
        gen_t0 = time.time()
        screen_seed = 20_000_000 + evo_seed * 1_000_000 + gen * 10_000
        verify_seed = screen_seed + 5_000

        # Stage 1: fast screening over all individuals (culls ~80% lethal/junk mutants cheaply)
        screen_res = evaluate_genomes(
            model,
            encoder,
            act_ids,
            population,
            world_factory,
            n_eps=screen_eps,
            seed_start=screen_seed,
            max_steps=max_steps,
            temp=temp,
            batch_size=batch_size,
            gene_cost=gene_cost,
            device=device,
            frozen=frozen,
        )
        order1 = sorted(range(len(population)), key=lambda i: screen_res[i]["fitness"], reverse=True)
        top_idx = order1[: min(verify_top_k, len(population))]

        # Stage 2: deeper tournament verification for top survivors
        top_genomes = [population[i] for i in top_idx]
        verify_res = evaluate_genomes(
            model,
            encoder,
            act_ids,
            top_genomes,
            world_factory,
            n_eps=verify_eps,
            seed_start=verify_seed,
            max_steps=max_steps,
            temp=temp,
            batch_size=batch_size,
            gene_cost=gene_cost,
            device=device,
            frozen=frozen,
        )

        # Combine screen + verify weighted by episode count
        total_eps = screen_eps + verify_eps
        combined: list[tuple[float, Genome, dict]] = []
        for rank_j, pop_i in enumerate(top_idx):
            s_m = screen_res[pop_i]
            v_m = verify_res[rank_j]
            alive_c = (s_m["alive_rate"] * screen_eps + v_m["alive_rate"] * verify_eps) / total_eps
            steps_c = (s_m["avg_steps"] * screen_eps + v_m["avg_steps"] * verify_eps) / total_eps
            food_c = (s_m["avg_food"] * screen_eps + v_m["avg_food"] * verify_eps) / total_eps
            fit_c = (s_m["fitness"] * screen_eps + v_m["fitness"] * verify_eps) / total_eps
            combined.append(
                (
                    fit_c,
                    population[pop_i],
                    {
                        "alive_rate": round(alive_c, 4),
                        "avg_steps": round(steps_c, 2),
                        "avg_food": round(food_c, 2),
                        "fitness": round(fit_c, 5),
                        "n_genes": len(population[pop_i]),
                    },
                )
            )
        combined.sort(key=lambda t: t[0], reverse=True)
        gen_best_fit, gen_best_genome, gen_best_m = combined[0]
        if gen_best_fit > best_overall_fit:
            best_overall_fit = gen_best_fit
            best_overall_genome = gen_best_genome
            best_overall_metrics = gen_best_m

        row = {
            "gen": gen,
            "best": gen_best_m,
            "best_genome": gen_best_genome.to_list(),
            "pop_mean_alive": round(float(np.mean([m["alive_rate"] for m in screen_res])), 4),
            "pop_mean_fit": round(float(np.mean([m["fitness"] for m in screen_res])), 4),
            "elapsed_s": round(time.time() - gen_t0, 1),
        }
        history.append(row)
        if verbose:
            print(
                f"  gen {gen:02d} | best alive={gen_best_m['alive_rate']:.3f} steps={gen_best_m['avg_steps']:5.1f} "
                f"food={gen_best_m['avg_food']:4.1f} fit={gen_best_fit:.4f} genes={len(gen_best_genome)} "
                f"| pop_alive={row['pop_mean_alive']:.3f} | {row['elapsed_s']:.1f}s | {gen_best_genome.to_list()}",
                flush=True,
            )

        # Build next generation: elites + crossover + blind mutation + fresh random immigrants
        if gen == generations - 1:
            break
        elites = [g for _, g, _ in combined[: min(elite_k, len(combined))]]
        parent_pool = [g for _, g, _ in combined[: min(max(elite_k * 2, 12), len(combined))]]
        parent_fits = np.asarray([f for f, _, _ in combined[: len(parent_pool)]], dtype=np.float64)

        def pick_parent() -> Genome:
            # 3-way tournament selection
            k = min(3, len(parent_pool))
            cand = rng.choice(len(parent_pool), size=k, replace=False)
            winner = max(cand, key=lambda idx: parent_fits[int(idx)])
            return parent_pool[int(winner)]

        next_pop: list[Genome] = list(elites)
        seen_next: set[Genome] = set(next_pop)
        # Keep ~10% fresh random immigrants to sustain diversity
        n_immigrants = max(4, pop_size // 10)
        for _ in range(n_immigrants):
            imm = normalize_genome(
                Genome(
                    (
                        random_gene(
                            rng, symbols, primitives, target_symbols=target_symbols, max_threshold=max_threshold
                        ),
                    ),
                    serial,
                ),
                max_genes=max_genes,
            )
            if imm not in seen_next and len(next_pop) < pop_size:
                seen_next.add(imm)
                next_pop.append(imm)

        attempts = 0
        while len(next_pop) < pop_size and attempts < pop_size * 15:
            attempts += 1
            if rng.random() < 0.35 and len(parent_pool) >= 2:
                child = crossover_genomes(pick_parent(), pick_parent(), rng, max_genes=max_genes)
                if rng.random() < 0.65:
                    child = mutate_genome(
                        child,
                        rng,
                        symbols,
                        primitives,
                        max_genes=max_genes,
                        target_symbols=target_symbols,
                        max_threshold=max_threshold,
                    )
            else:
                child = mutate_genome(
                    pick_parent(),
                    rng,
                    symbols,
                    primitives,
                    max_genes=max_genes,
                    target_symbols=target_symbols,
                    max_threshold=max_threshold,
                )
            if child not in seen_next:
                seen_next.add(child)
                next_pop.append(child)
        while len(next_pop) < pop_size:
            next_pop.append(
                mutate_genome(
                    pick_parent(),
                    rng,
                    symbols,
                    primitives,
                    max_genes=max_genes,
                    target_symbols=target_symbols,
                    max_threshold=max_threshold,
                )
            )
        population = next_pop

    # Final champion selection among last-generation elites + overall best on a dedicated validation block
    final_cands = list(dict.fromkeys([best_overall_genome] + [g for _, g, _ in combined[: min(8, len(combined))]]))
    val_res = evaluate_genomes(
        model,
        encoder,
        act_ids,
        final_cands,
        world_factory,
        n_eps=48,
        seed_start=38_000_000 + evo_seed * 1000,
        max_steps=max_steps,
        temp=temp,
        batch_size=batch_size,
        gene_cost=gene_cost,
        device=device,
        frozen=frozen,
    )
    champ_idx = max(range(len(final_cands)), key=lambda i: val_res[i]["fitness"])
    champ_genome = final_cands[champ_idx]
    champ_val = val_res[champ_idx]
    return {
        "evo_seed": evo_seed,
        "symbols": symbols,
        "primitives": list(primitives),
        "serial": serial,
        "champion_genome": champ_genome.to_list(),
        "champion_val48": champ_val,
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }


def fission_offspring(
    population: Sequence[Genome],
    fitness: Sequence[float],
    rng: np.random.Generator,
    mutate: Callable[[Genome], Genome],
    mut_rate: float,
    fission_power: float = 1.0,
    lineage: dict[Genome, tuple[int, Genome | None]] | None = None,
    gen: int = 0,
) -> list[Genome]:
    """Asexual fission: draw the next generation (same size) in proportion to fitness**fission_power;
    each daughter is an exact copy of its mother unless mutated (probability mut_rate)."""
    w = np.clip(np.asarray(fitness, dtype=np.float64), 1e-6, None) ** fission_power
    mothers = rng.choice(len(population), size=len(population), p=w / w.sum())
    daughters: list[Genome] = []
    for i in mothers:
        mom = population[int(i)]
        if rng.random() < mut_rate:
            child = mutate(mom)
            if lineage is not None and child != mom and child not in lineage:
                lineage[child] = (gen, mom)
            daughters.append(child)
        else:
            daughters.append(mom)
    return daughters


def abundance_ranking(
    population: Sequence[Genome],
    fitness: Sequence[float],
    fission_power: float = 1.0,
) -> list[tuple[Genome, float, int]]:
    """Genotypes ranked by expected share of the next generation (summed fitness**fission_power of their copies)."""
    total: dict[Genome, float] = {}
    copies: dict[Genome, int] = {}
    for g, f in zip(population, fitness):
        total[g] = total.get(g, 0.0) + max(float(f), 1e-6) ** fission_power
        copies[g] = copies.get(g, 0) + 1
    return sorted(((g, t, copies[g]) for g, t in total.items()), key=lambda x: x[1], reverse=True)


def _trace_lineage(champ: Genome, lineage: dict[Genome, tuple[int, Genome | None]]) -> list[dict]:
    """Reconstruct ancestral chain from founder -> champion (newest last)."""
    chain: list[dict] = []
    cur: Genome | None = champ
    seen: set[Genome] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        first_gen, parent = lineage.get(cur, (0, None))
        chain.append({"first_gen": first_gen, "n_genes": len(cur), "genome": cur.to_list()})
        cur = parent
    chain.reverse()
    return chain


def evolve_fission(
    model: GPT,
    encoder: FastViewEncoder,
    act_ids: Sequence[int],
    world_factory: Callable[[np.random.Generator], evo.World],
    *,
    pop_size: int = 1024,
    generations: int = 18,
    mut_rate: float = 0.2,
    fission_power: float = 1.0,
    max_genes: int = 6,
    gene_cost: float = 0.015,
    max_steps: int = 160,
    temp: float = 0.5,
    primitives: Sequence[str] = ALL_PRIMITIVES,
    evo_seed: int = 0,
    batch_size: int = 512,
    device: str = "cuda",
    verbose: bool = True,
    serial: bool = False,
    frozen: Sequence[Genome] = (),
    max_threshold: int = 1,
    init_genome: Genome | None = None,
) -> dict:
    """Asexual-fission evolution: a founder population of unmutated (or carried-over) organisms; every individual
    lives one episode in its own fresh world, then divides in proportion to fitness**fission_power.
    The champion is the genotype with the largest expected share of the next generation,
    so it is judged by all its copies' lives rather than by a best-of-many pick."""
    t0 = time.time()
    rng = np.random.default_rng(evo_seed * 10007 + 43)
    primitives = tuple(primitives)
    symbols = discover_observed_symbols(
        model, encoder, act_ids, world_factory, n_eps=8, max_steps=60, seed=10_000_000 + evo_seed * 1000, device=device,
        frozen=frozen,
    )
    target_symbols = sorted(set(symbols) | {s for s in evo.ALPHABET if s != evo.FOG})
    if verbose:
        print(
            f"[evo23 fission seed={evo_seed}] observed {len(symbols)} stimuli={symbols} | "
            f"brain concepts={len(target_symbols)} | primitives={primitives} | "
            f"power={fission_power} max_thr={max_threshold} gene_cost={gene_cost}",
            flush=True,
        )

    def mutate(g: Genome) -> Genome:
        return mutate_genome(
            g,
            rng,
            symbols,
            primitives,
            max_genes=max_genes,
            target_symbols=target_symbols,
            max_threshold=max_threshold,
        )

    founder = (
        normalize_genome(Genome(init_genome.genes, serial), max_genes=max_genes)
        if init_genome is not None
        else Genome(serial=serial)
    )
    lineage: dict[Genome, tuple[int, Genome | None]] = {founder: (0, None)}
    population: list[Genome] = []
    for _ in range(pop_size):
        if rng.random() < mut_rate:
            child = mutate(founder)
            if child != founder and child not in lineage:
                lineage[child] = (0, founder)
            population.append(child)
        else:
            population.append(founder)

    history: list[dict] = []
    for gen in range(generations):
        gen_t0 = time.time()
        res = evaluate_genomes(
            model, encoder, act_ids, population, world_factory,
            n_eps=1, seed_start=20_000_000 + evo_seed * 1_000_000 + gen * 10_000,
            max_steps=max_steps, temp=temp, batch_size=batch_size, gene_cost=gene_cost, device=device,
            frozen=frozen, shared_seeds=False,
        )
        fitness = [m["fitness"] for m in res]
        ranking = abundance_ranking(population, fitness, fission_power=fission_power)
        champ, _, n_copies = ranking[0]
        mine = [m for g, m in zip(population, res) if g == champ]
        champ_m = {
            k: round(float(np.mean([m[k] for m in mine])), 4) for k in ("alive_rate", "avg_steps", "avg_food", "fitness")
        }
        champ_m.update(n_genes=len(champ), copies=n_copies)
        row = {
            "gen": gen,
            "best": champ_m,
            "best_genome": champ.to_list(),
            "n_genotypes": len(ranking),
            "pop_mean_alive": round(float(np.mean([m["alive_rate"] for m in res])), 4),
            "pop_mean_fit": round(float(np.mean(fitness)), 4),
            "elapsed_s": round(time.time() - gen_t0, 1),
        }
        history.append(row)
        if verbose:
            print(
                f"  gen {gen:02d} | champ copies={n_copies}/{pop_size} alive={champ_m['alive_rate']:.3f} "
                f"fit={champ_m['fitness']:.4f} genes={len(champ)} | genotypes={len(ranking)} "
                f"pop_alive={row['pop_mean_alive']:.3f} | {row['elapsed_s']:.1f}s | {champ.to_list()}",
                flush=True,
            )
        if gen < generations - 1:
            population = fission_offspring(
                population,
                fitness,
                rng,
                mutate,
                mut_rate,
                fission_power=fission_power,
                lineage=lineage,
                gen=gen + 1,
            )
    return {
        "evo_seed": evo_seed,
        "symbols": symbols,
        "primitives": list(primitives),
        "serial": serial,
        "selection": "fission",
        "fission_power": fission_power,
        "max_threshold": max_threshold,
        "champion_genome": champ.to_list(),
        "champion_pooled": champ_m,
        "champion_lineage": _trace_lineage(champ, lineage),
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }


def prune_genome_ablation(
    model: GPT,
    encoder: FastViewEncoder,
    act_ids: Sequence[int],
    genome: Genome,
    world_factory: Callable[[np.random.Generator], evo.World],
    *,
    n_eps: int = 64,
    seed_start: int = 58_000_000,
    max_steps: int = 160,
    temp: float = 0.0,
    tol: float = 0.02,
    batch_size: int = 1024,
    device: str = "cuda",
    frozen: Sequence[Genome] = (),
) -> tuple[Genome, list[dict]]:
    """Greedy leave-one-out ablation pruning before sleep consolidation.

    Evaluates the current genome and every single-gene knockout on identical shared seeds (paired
    variance reduction, zero test leakage, reads only fitness). Iteratively drops the gene whose
    removal achieves the highest fitness as long as drop_fit >= cur_fit - tol, stripping dead code
    and neutral/harmful hitchhikers while keeping exploration completely tax-free.
    """
    cur = Genome(genome.genes, genome.serial)
    trace: list[dict] = []
    step_idx = 0
    while len(cur.genes) > 0:
        cands = [cur] + [
            Genome(cur.genes[:i] + cur.genes[i + 1 :], cur.serial) for i in range(len(cur.genes))
        ]
        res = evaluate_genomes(
            model,
            encoder,
            act_ids,
            cands,
            world_factory,
            n_eps=n_eps,
            seed_start=seed_start + step_idx * 1000,
            max_steps=max_steps,
            temp=temp,
            batch_size=batch_size,
            gene_cost=0.0,
            device=device,
            frozen=frozen,
            shared_seeds=True,
        )
        cur_fit = float(res[0]["fitness"])
        cur_alive = float(res[0]["alive_rate"])
        drop_fits = [float(r["fitness"]) for r in res[1:]]
        best_i = int(np.argmax(drop_fits))
        best_drop_fit = drop_fits[best_i]
        best_drop_alive = float(res[1 + best_i]["alive_rate"])
        dropped = best_drop_fit >= cur_fit - tol
        trace.append(
            {
                "step": step_idx,
                "n_genes_before": len(cur.genes),
                "cur_fit": round(cur_fit, 5),
                "cur_alive": round(cur_alive, 4),
                "candidate_drop_idx": best_i,
                "candidate_gene": cur.to_list()[best_i],
                "drop_fit": round(best_drop_fit, 5),
                "drop_alive": round(best_drop_alive, 4),
                "dropped": dropped,
            }
        )
        if not dropped:
            break
        cur = cands[1 + best_i]
        step_idx += 1
    return cur, trace
