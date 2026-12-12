"""Stage 23 unit tests and strict zero-hardcoding AST guard."""

from __future__ import annotations

import ast
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pinwheel import evolution as evo
from pinwheel.qa import prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evo_23_genome as g23  # noqa: E402
import evo_23_run as r23  # noqa: E402


def test_ast_guard_evo23_genome_zero_priors():
    """Strict AST guard on scripts/evo_23_genome.py:
    - No entity symbol literals ('&', '*', '^', 'P', 'W', 'B', '~', '#', '+', '@')
    - No evo.<ENTITY> attribute references
    - No benchmark niche names
    - No RL gradients (.backward) or world rewind (.copy on world)
    """
    src = (ROOT / "scripts" / "evo_23_genome.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    forbidden_char_literals = {
        evo.EMPTY,
        evo.WALL,
        evo.SELF,
        evo.FOOD,
        evo.SPIKE,
        evo.PREDATOR,
        evo.NARROW,
        evo.MUSHROOM,
        evo.BEETLE,
        evo.WOLF,
    }
    forbidden_substrings = (
        "toxic_mushroom",
        "diet_flip",
        "swarm_forage",
        "fast_wolf",
        "swarm_mushroom",
        "triple_mushroom",
        "spore_food",
        "patch_only_food",
        "wolf_awakens",
        "beetle_swarm",
    )
    forbidden_evo_attrs = {
        "EMPTY",
        "WALL",
        "SELF",
        "FOOD",
        "SPIKE",
        "PREDATOR",
        "NARROW",
        "MUSHROOM",
        "BEETLE",
        "WOLF",
        "EPOCH0_RULES",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            assert val not in forbidden_char_literals, f"Forbidden entity literal in evo_23_genome.py: {val!r}"
            low = val.lower()
            for sub in forbidden_substrings:
                assert sub not in low, f"Forbidden niche name {sub!r} in evo_23_genome.py: {val!r}"
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "evo":
                assert node.attr not in forbidden_evo_attrs, f"Forbidden evo.{node.attr} in evo_23_genome.py"
            assert node.attr != "backward", "RL/gradient .backward() forbidden in evo_23_genome.py"


def test_fast_view_encoder_exact_match():
    tok_path = ROOT / "data" / "tok8192" / "tokenizer.json"
    tok = load_tokenizer(tok_path)
    enc = g23.FastViewEncoder(tok)
    rng = np.random.default_rng(123)
    syms = list(evo.ALPHABET)
    views = [rng.choice(syms, size=(evo.VIEW_SIZE, evo.VIEW_SIZE)) for _ in range(16)]
    headings = [evo.HEADINGS[i % len(evo.HEADINGS)] for i in range(16)]

    fast = enc.encode_batch(views, headings)
    ref = torch.tensor(
        prompt_ids_batch(tok, [(evo.prompt_context(v), evo.prompt_question(h)) for v, h in zip(views, headings)]),
        dtype=torch.long,
    )
    assert torch.equal(fast, ref)


def test_sensory_rewire_parallel_no_cascade():
    """Simultaneous rewires (* -> ^ and & -> *) must NOT cascade & into ^."""
    view = np.full((9, 9), evo.EMPTY, dtype="<U1")
    view[2, 2] = evo.FOOD
    view[3, 3] = evo.MUSHROOM
    genes = [
        g23.SensoryRewire(src=evo.FOOD, dst=evo.SPIKE),
        g23.SensoryRewire(src=evo.MUSHROOM, dst=evo.FOOD),
    ]
    out = g23.apply_sensory_genes(view, genes)
    assert out[2, 2] == evo.SPIKE
    assert out[3, 3] == evo.FOOD
    assert out[4, 4] == evo.EMPTY


def test_lateral_gate_and_rewire_composition():
    """SensoryRewire(B -> *) + LateralGate(B, B, ortho, match=^, miss=None) splits lone vs clustered B."""
    view = np.full((9, 9), evo.EMPTY, dtype="<U1")
    view[1, 1] = evo.BEETLE  # lone beetle
    view[5, 5] = evo.BEETLE  # clustered pair
    view[5, 6] = evo.BEETLE
    genes = [
        g23.SensoryRewire(src=evo.BEETLE, dst=evo.FOOD),
        g23.LateralGate(src=evo.BEETLE, nbr=evo.BEETLE, nbhd="ortho", match_dst=evo.SPIKE, miss_dst=None),
    ]
    out = g23.apply_sensory_genes(view, genes)
    assert out[1, 1] == evo.FOOD
    assert out[5, 5] == evo.SPIKE
    assert out[5, 6] == evo.SPIKE


def test_reflex_gate_shelter_stay_and_toward():
    view = np.full((9, 9), evo.EMPTY, dtype="<U1")
    view[4, 4] = evo.NARROW  # standing on narrow shelter (radius 0)
    view[2, 4] = evo.WOLF  # wolf at Manhattan dist 2 (Up)
    stay_gene = g23.ReflexGate(cue_a=evo.WOLF, radius_a=4, cue_b=evo.NARROW, radius_b=0, mode="stay", bias=8.0)
    away_gene = g23.ReflexGate(cue_a=evo.WOLF, radius_a=4, cue_b=None, radius_b=0, mode="away_a", bias=4.0)

    b_stay = g23.compute_reflex_bias(view, [stay_gene])
    assert b_stay[evo.ACTIONS.index("S")] == 8.0
    assert b_stay[evo.ACTIONS.index("U")] == 0.0

    # If not standing on '~', stay_gene must not fire
    view2 = view.copy()
    view2[4, 4] = evo.EMPTY
    assert float(np.abs(g23.compute_reflex_bias(view2, [stay_gene])).sum()) == 0.0

    # Wolf is Up (2,4), so away_a increases distance by moving D (or L/R since dist(2,4 -> 4,3)=3 > 2)
    b_away = g23.compute_reflex_bias(view2, [away_gene])
    assert b_away[evo.ACTIONS.index("U")] == 0.0
    assert b_away[evo.ACTIONS.index("D")] == 4.0


def test_genome_roundtrip_and_mutation():
    rng = np.random.default_rng(7)
    syms = [s for s in evo.ALPHABET if s != evo.FOG]
    g = g23.Genome((g23.SensoryRewire(src=syms[0], dst=syms[1]),))
    for _ in range(30):
        g = g23.mutate_genome(g, rng, syms, max_genes=6)
        assert len(g) <= 6
        rt = g23.Genome.from_list(g.to_list())
        assert rt == g


def test_swarm_mushroom_physics():
    rules = r23.NICHES["swarm_mushroom"]
    # Build deterministic small world with 1 lone mushroom and 1 adjacent mushroom pair
    terrain = np.full((10, 10), evo.EMPTY, dtype="<U1")
    terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
    terrain[4, 5] = evo.MUSHROOM  # lone mushroom to the right of (4,4)
    terrain[4, 3] = evo.MUSHROOM  # clustered pair to the left of (4,4)
    terrain[4, 2] = evo.MUSHROOM

    w_eat = evo.World(terrain=terrain.copy(), self_pos=(4, 4), rules=rules, energy=50)
    info = w_eat.step("R")
    assert info["alive"] is True
    assert info["ate"] is True
    assert w_eat.food_eaten == 1
    assert w_eat.energy == 50 + rules.food_energy - 1

    w_die = evo.World(terrain=terrain.copy(), self_pos=(4, 4), rules=rules, energy=50)
    info2 = w_die.step("L")
    assert info2["alive"] is False
    assert info2["death_cause"] == "mushroom_swarm"

    # Random world generation populates both clustered and lone mushrooms
    rw = evo.random_world(np.random.default_rng(99), rules)
    m_coords = list(zip(*np.nonzero(rw.terrain == evo.MUSHROOM)))
    n_swarm = sum(1 for r, c in m_coords if rw._is_swarm_mushroom(int(r), int(c)))
    n_lone = len(m_coords) - n_swarm
    assert n_swarm >= 20 and n_lone >= 20, (n_swarm, n_lone)
    # Default Epoch-0 rules remain completely untouched
    w0 = evo.random_world(np.random.default_rng(42), replace(evo.EPOCH0_RULES))
    assert w0.alive is True


def test_triple_mushroom_patch_lethality():
    rules = r23.NICHES["triple_mushroom"]
    terrain = np.full((12, 12), evo.EMPTY, dtype="<U1")
    terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
    terrain[5, 6] = terrain[5, 7] = evo.MUSHROOM  # 2-cell patch to the right: edible
    terrain[5, 4] = terrain[5, 3] = terrain[5, 2] = evo.MUSHROOM  # 3-cell straight patch to the left: lethal

    w_eat = evo.World(terrain=terrain.copy(), self_pos=(5, 5), rules=rules, energy=50)
    info = w_eat.step("R")
    assert info["alive"] is True and info["ate"] is True
    info = w_eat.step("R")  # the partner is now a lone single: still edible
    assert info["alive"] is True and info["ate"] is True

    w_die = evo.World(terrain=terrain.copy(), self_pos=(5, 5), rules=rules, energy=50)
    info2 = w_die.step("L")  # end cell of the 3-cell patch
    assert info2["alive"] is False and info2["death_cause"] == "mushroom_swarm"

    # k = 2 keeps the old meaning: any orthogonal partner is lethal
    w_k2 = evo.World(terrain=terrain.copy(), self_pos=(5, 5), rules=r23.NICHES["swarm_mushroom"], energy=50)
    assert w_k2.step("R")["alive"] is False

    # triple_core_step: end of 3-cell patch (only 1 ortho '&' neighbor) is edible, center (>=2 ortho '&') is lethal
    w_core_end = evo.World(terrain=terrain.copy(), self_pos=(5, 5), rules=r23.NICHES["triple_core_step"], energy=50)
    assert w_core_end.step("L")["alive"] is True
    w_core_mid = evo.World(terrain=terrain.copy(), self_pos=(4, 3), rules=r23.NICHES["triple_core_step"], energy=50)
    info_mid = w_core_mid.step("D")
    assert info_mid["alive"] is False and info_mid["death_cause"] == "mushroom_swarm"


def test_triple_mushroom_world_patches():
    rules = r23.NICHES["triple_mushroom"]
    rw = evo.random_world(np.random.default_rng(7), rules)
    m = rw.terrain == evo.MUSHROOM
    seen = np.zeros_like(m)
    sizes = []
    for r, c in zip(*np.nonzero(m)):
        if seen[r, c]:
            continue
        stack, comp = [(r, c)], 0
        seen[r, c] = True
        while stack:
            pr, pc = stack.pop()
            comp += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = pr + dr, pc + dc
                if m[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    stack.append((nr, nc))
        sizes.append(comp)
    assert set(sizes) == {2, 3}, sorted(set(sizes))
    assert sum(sizes) >= 100


def test_serial_genome_composes_genes():
    view = np.full((evo.VIEW_SIZE, evo.VIEW_SIZE), evo.EMPTY, dtype="<U1")
    view[2, 2] = evo.MUSHROOM
    genes = (
        g23.SensoryRewire(src=evo.MUSHROOM, dst=evo.BEETLE),
        g23.SensoryRewire(src=evo.BEETLE, dst=evo.WALL),
    )
    par = g23.apply_sensory_genes(view, genes)
    ser = g23.apply_sensory_genes(view, genes, serial=True)
    assert par[2, 2] == evo.BEETLE  # parallel: the second gene only sees the raw grid
    assert ser[2, 2] == evo.WALL  # serial: the second gene reads the first gene's output

    rng = np.random.default_rng(3)
    syms = [evo.MUSHROOM, evo.BEETLE, evo.WALL, evo.FOOD]
    g = g23.Genome(serial=True)
    for _ in range(30):
        g = g23.mutate_genome(g, rng, syms, max_genes=6)
        assert g.serial
        assert g23.Genome.from_list(g.to_list(), serial=True) == g


def test_patch_food_rules():
    terrain = np.full((12, 12), evo.EMPTY, dtype="<U1")
    terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
    terrain[5, 7] = terrain[5, 8] = evo.MUSHROOM  # 2-cell patch, food at (5, 6) touches it
    terrain[5, 6] = evo.FOOD
    terrain[5, 2] = evo.MUSHROOM  # lone mushroom, food at (5, 3) touches it
    terrain[5, 3] = evo.FOOD
    terrain[3, 5] = evo.FOOD  # food touching no mushroom

    def go(niche, path):
        w = evo.World(terrain=terrain.copy(), self_pos=(5, 5), rules=r23.NICHES[niche], energy=50)
        info = {}
        for a in path:
            info = w.step(a)
        return info

    assert go("spore_food", "R")["death_cause"] == "spore"
    assert go("spore_food", "LL")["ate"] is True
    assert go("spore_food", "UU")["ate"] is True
    assert go("patch_only_food", "R")["ate"] is True
    assert go("patch_only_food", "LL")["death_cause"] == "spore"
    assert go("patch_only_food", "UU")["death_cause"] == "spore"

    rw = evo.random_world(np.random.default_rng(5), r23.NICHES["patch_only_food"])
    food = list(zip(*np.nonzero(rw.terrain == evo.FOOD)))
    assert len(food) >= 70
    assert all(
        any(rw.terrain[r + dr, c + dc] == evo.MUSHROOM for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        for r, c in food
    )


def test_frozen_genome_stages(tmp_path):
    """Own genes act first, then frozen genomes newest first, each on the previous stage's output."""
    view = np.full((9, 9), evo.EMPTY, dtype="<U1")
    view[2, 2] = evo.FOOD
    own = g23.Genome((g23.SensoryRewire(evo.FOOD, evo.MUSHROOM),))
    newest = g23.Genome((g23.SensoryRewire(evo.BEETLE, evo.SPIKE),))
    oldest = g23.Genome((g23.SensoryRewire(evo.MUSHROOM, evo.BEETLE),))
    stages = g23.genome_stages([view], [own], [newest, oldest])
    assert [s[1][0][2, 2] for s in stages] == [evo.MUSHROOM, evo.MUSHROOM, evo.BEETLE]
    only = g23.genome_stages([view], [own])
    assert len(only) == 1 and only[0][1][0][2, 2] == evo.MUSHROOM

    run = {
        "summary": {"best_val_genome": newest.to_list()},
        "config": {"serial": False, "frozen": [{"genes": oldest.to_list(), "serial": False}]},
    }
    path = tmp_path / "e2.json"
    path.write_text(json.dumps(run))
    assert r23.frozen_chain(str(path)) == [newest, oldest]
    assert r23.frozen_chain(None) == []


def test_fission_selection():
    """Fission draws daughters in proportion to fitness, copies are exact unless mutated,
    and the champion is the genotype with the largest summed fitness over its copies."""
    a = g23.Genome((g23.SensoryRewire(evo.FOOD, evo.SPIKE),))
    b = g23.Genome((g23.SensoryRewire(evo.MUSHROOM, evo.WALL),))
    dead = g23.Genome((g23.SensoryRewire(evo.WALL, evo.FOOD),))
    pop = [a, b, dead, dead]
    rng = np.random.default_rng(0)
    kids = g23.fission_offspring(pop, [1.0, 1.0, 0.0, 0.0], rng, mutate=lambda g: g23.Genome(), mut_rate=0.0)
    assert len(kids) == 4 and set(kids) <= {a, b}
    assert set(g23.fission_offspring(pop, [1.0] * 4, rng, mutate=lambda g: g23.Genome(), mut_rate=1.0)) == {g23.Genome()}

    ranking = g23.abundance_ranking([a, a, a, b], [0.2, 0.2, 0.2, 0.5])
    assert ranking[0][0] == a and ranking[0][2] == 3 and abs(ranking[0][1] - 0.6) < 1e-9
    assert ranking[1][0] == b and ranking[1][2] == 1

    # Power exponent amplifies selective advantage of surviving individuals over dead ones
    r_pow = g23.abundance_ranking([a, a, a, b], [0.2, 0.2, 0.2, 0.5], fission_power=3.0)
    assert r_pow[0][0] == b  # 0.5^3 = 0.125 > 3 * 0.2^3 = 0.024

    # Lineage reconstruction tracks founder -> mutant chain
    founder = g23.Genome()
    lin = {founder: (0, None)}
    kids_m = g23.fission_offspring(
        [founder] * 4, [1.0] * 4, np.random.default_rng(1), mutate=lambda _: a, mut_rate=1.0, lineage=lin, gen=2
    )
    assert kids_m[0] == a
    chain = g23._trace_lineage(a, lin)
    assert len(chain) == 2 and chain[0]["genome"] == [] and chain[1]["first_gen"] == 2


def test_lateral_threshold_solves_triple_mushroom():
    """2-gene serial LateralGate with min_count=2 distinguishes 3-cell straight/L patches from 2-cell and lone."""
    view = np.full((9, 9), evo.EMPTY, dtype="<U1")
    view[1, 1] = evo.MUSHROOM  # lone -> edible '*'
    view[1, 4] = view[1, 5] = evo.MUSHROOM  # 2-cell -> edible '*'
    view[4, 1] = view[4, 2] = view[4, 3] = evo.MUSHROOM  # 3-cell straight -> lethal '^'
    view[6, 5] = view[6, 6] = view[7, 6] = evo.MUSHROOM  # 3-cell L-shape -> lethal '^'

    genes = (
        g23.LateralGate(src=evo.MUSHROOM, nbr=evo.MUSHROOM, nbhd="ortho", match_dst=evo.SPIKE, miss_dst=None, min_count=2),
        g23.LateralGate(src=evo.MUSHROOM, nbr=evo.SPIKE, nbhd="ortho", match_dst=evo.SPIKE, miss_dst=evo.FOOD, min_count=1),
    )
    g = g23.Genome(genes, serial=True)
    # Roundtrip preserves min_count
    assert g23.Genome.from_list(g.to_list(), serial=True) == g
    out = g23.apply_sensory_genes(view, g.genes, serial=True)
    assert out[1, 1] == evo.FOOD
    assert out[1, 4] == evo.FOOD and out[1, 5] == evo.FOOD
    assert out[4, 1] == evo.SPIKE and out[4, 2] == evo.SPIKE and out[4, 3] == evo.SPIKE
    assert out[6, 5] == evo.SPIKE and out[6, 6] == evo.SPIKE and out[7, 6] == evo.SPIKE


def test_unbiased_sampling_and_stacked_niches():
    """Verify removed shortcuts: full radii, symmetric biases, natural nbhd threshold cap, and uniform nbr."""
    assert g23.REFLEX_RADII == (0, 1, 2, 3, 4)
    assert sorted(g23.REFLEX_BIASES) == sorted([-x for x in g23.REFLEX_BIASES])

    rng = np.random.default_rng(42)
    syms = [s for s in evo.ALPHABET if s != evo.FOG]
    # Natural cap (max_threshold=0): ortho draws 1..4, moore draws 1..8
    ortho_ks = {g23._sample_min_count(rng, "ortho", 0) for _ in range(200)}
    moore_ks = {g23._sample_min_count(rng, "moore", 0) for _ in range(400)}
    assert ortho_ks == {1, 2, 3, 4}
    assert moore_ks == set(range(1, 9))

    # Uniform nbr sampling (no 50% self-coupling bias): self-match rate should be near 1/len(syms) (~0.11)
    same = 0
    n_draws = 1000
    for _ in range(n_draws):
        g = g23.random_gene(rng, syms, primitives=("lateral",), max_threshold=0)
        if g.nbr == g.src:
            same += 1
    assert 0.06 <= same / n_draws <= 0.18, f"Expected uniform ~1/{len(syms)}, got {same / n_draws:.3f}"

    # Verify 3-act stacked niches build clean worlds with zero animal-on-mushroom occlusion
    for k in ("stack_1_mush", "stack_2_mush_swarm", "stack_3_mush_swarm_wolf"):
        w = evo.random_world(np.random.default_rng(7), r23.NICHES[k])
        assert w.alive is True and len(w.beetles) > 0 and len(w.wolves) > 0
        for _ in range(10):
            for pos in (*w.beetles, *w.wolves, *w.predators):
                assert w.terrain[pos] != evo.MUSHROOM
            w.step("S")


def test_prune_genome_ablation_strips_hitchhikers(monkeypatch):
    """Leave-one-out ablation pruning removes dead/harmful hitchhikers and preserves essential genes."""
    core = g23.LateralGate("B", "+", "ortho", "*", "^", min_count=4)
    dead = g23.SensoryRewire("B", "P")
    harmful = g23.SensoryRewire("#", "W")
    raw = g23.Genome((core, dead, harmful), serial=True)

    def fake_eval(_m, _enc, _act, genomes, _wf, **_kw):
        out = []
        for g in genomes:
            has_core = core in g.genes
            has_harm = harmful in g.genes
            fit = (0.95 if has_core else 0.15) - (0.04 if has_harm else 0.0)
            out.append({"fitness": fit, "alive_rate": fit})
        return out

    monkeypatch.setattr(g23, "evaluate_genomes", fake_eval)
    pruned, trace = g23.prune_genome_ablation(None, None, [], raw, lambda _: None, tol=0.02)
    assert pruned == g23.Genome((core,), serial=True)
    # 1st step drops harmful (+0.04), 2nd drops dead (0.00), 3rd stops because dropping core loses 0.80 > tol
    assert [t["dropped"] for t in trace] == [True, True, False]
