"""Unit tests for pinwheel.evolution (stage 19a)."""

import unittest
from pathlib import Path

import numpy as np

from pinwheel import evolution as evo
from pinwheel.qa import answer_ids_batch, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer


class TestEvolutionTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok_path = Path("data/tok8192/tokenizer.json")
        if not tok_path.exists():
            raise unittest.SkipTest("tokenizer.json not present")
        cls.tok = load_tokenizer(tok_path)

    def test_alphabet_zero_merges_and_constant_stride(self):
        rng = np.random.default_rng(123)
        alpha = np.array(evo.ALPHABET)
        cell_ids = {c: self.tok.token_to_id(c) for c in evo.ALPHABET}
        self.assertTrue(all(v is not None for v in cell_ids.values()))

        # Pairwise check including newline
        for a in list(evo.ALPHABET) + ["\n"]:
            for b in list(evo.ALPHABET) + ["\n"]:
                self.assertEqual(len(self.tok.encode(a + b).ids), 2, f"merged: {a+b!r}")

        # 200 random 9x9 grids through prompt_ids_batch with all 4 headings
        prefix_len = 2 + len(self.tok.encode(f"{evo.HEADER}\n").ids)
        for i in range(200):
            grid = rng.choice(alpha, size=(evo.VIEW_SIZE, evo.VIEW_SIZE))
            heading = evo.HEADINGS[i % 4]
            pids = prompt_ids_batch(self.tok, [(evo.prompt_context(grid), evo.prompt_question(heading))])[0]
            self.assertEqual(len(pids), 107)
            for r in range(evo.VIEW_SIZE):
                for c in range(evo.VIEW_SIZE):
                    self.assertEqual(pids[prefix_len + r * 10 + c], cell_ids[str(grid[r, c])])

    def test_actions_are_single_token(self):
        for a in evo.ACTIONS:
            aids = answer_ids_batch(self.tok, [a])[0]
            self.assertEqual(len(aids), 2, f"action {a} should be [tok, end], got {aids}")


class TestEvolutionMechanics(unittest.TestCase):
    def test_teacher_4way_and_mirror_equivariance(self):
        rng = np.random.default_rng(7)
        for _ in range(150):
            _, view, heading, _, opts = evo.sample_example(rng)
            opts_set = set(opts)
            for k in (1, 2, 3):
                v_rot, h_rot = evo.rot90_view_action(view, heading, k)
                rot_opts = set(evo.paramecium_optimal_actions(v_rot, h_rot))
                expected = {evo.rot90_view_action(view, a, k)[1] for a in opts_set}
                self.assertEqual(rot_opts, expected, f"rot90 k={k} broke equivariance")
            v_flip, h_flip = evo.fliplr_view_action(view, heading)
            flip_opts = set(evo.paramecium_optimal_actions(v_flip, h_flip))
            expected_flip = {evo.fliplr_view_action(view, a)[1] for a in opts_set}
            self.assertEqual(flip_opts, expected_flip, "fliplr broke equivariance")

    def test_cruise_and_avoiding_reaction(self):
        # Empty open space: keep cruising straight along heading (no Brownian jitter)
        blank = np.full((9, 9), evo.EMPTY, dtype="<U1")
        for h in evo.HEADINGS:
            self.assertEqual(evo.paramecium_optimal_actions(blank, h), [h])
        # Wall right ahead while heading U: turn 90 deg (L or R), do not bounce straight back to D
        wall_ahead = blank.copy()
        wall_ahead[3, :] = evo.WALL
        self.assertEqual(set(evo.paramecium_optimal_actions(wall_ahead, "U")), {"L", "R"})
        # Dead-end corridor heading U (walls on U, L, R): must reverse D
        corridor = blank.copy()
        corridor[3, 4] = corridor[4, 3] = corridor[4, 5] = evo.WALL
        self.assertEqual(evo.paramecium_optimal_actions(corridor, "U"), ["D"])

    def test_narrow_blocks_predator_but_allows_creature(self):
        terrain = np.full((7, 7), evo.EMPTY, dtype="<U1")
        terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
        terrain[3, 3] = evo.NARROW
        w = evo.World(
            terrain=terrain,
            self_pos=(3, 2),
            predators=[(3, 1)],
            rules=evo.EPOCH0_RULES,
            rng=np.random.default_rng(0),
        )
        # Step right into NARROW; predator at (3,1) tries to chase to (3,2) but cannot enter (3,3)
        info = w.step("R")
        self.assertTrue(info["alive"])
        self.assertEqual(w.self_pos, (3, 3))
        # Stay inside NARROW while predator is adjacent at (3,2) -> predator still cannot enter (3,3)
        info2 = w.step("S")
        self.assertTrue(info2["alive"])
        self.assertNotIn((3, 3), w.predators)

    def test_fog_keeps_4_neighbors_visible_and_masks_outer_ring(self):
        w = evo.random_world(np.random.default_rng(11))
        for rad in evo.FOG_RADII:
            v = w.observe(fog_radius=rad)
            self.assertEqual(v[4, 4], w.terrain[w.self_pos])
            self.assertNotEqual(v[4, 4], evo.SELF)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                self.assertNotEqual(v[4 + dr, 4 + dc], evo.FOG)
            self.assertEqual(v[0, 0], evo.FOG)
            self.assertEqual(v[8, 8], evo.FOG)

    def test_center_shows_narrow_without_occluding_shelter(self):
        # Regression for episode #1: standing inside '~' on a wall separating '@' from 'P' must NOT
        # look like an open breach in the wall, so '@' should not panic-flee downward and oscillate.
        view = np.full((9, 9), evo.EMPTY, dtype="<U1")
        view[4, :] = evo.WALL
        view[4, 4] = evo.NARROW  # creature is standing inside '~'
        view[2, 4] = evo.PREDATOR
        view[2, 5] = evo.FOOD
        st = evo.classify_actions(view)
        self.assertEqual(st["S"], "safe")
        # With 'P' separated by '~' and food above, teacher should stay sheltered ('S'), NOT flee 'D'
        self.assertNotIn("D", evo.paramecium_optimal_actions(view))

    def test_teacher_avoids_spike_and_eats_adjacent_food(self):
        view = np.full((9, 9), evo.EMPTY, dtype="<U1")
        view[3, 4] = evo.SPIKE
        view[4, 5] = evo.FOOD
        self.assertEqual(evo.paramecium_optimal_actions(view), ["R"])

    def test_teacher_survives_and_forages_in_sandbox(self):
        rng = np.random.default_rng(99)
        alive_cnt = 0
        foods = []
        for ep in range(20):
            res = evo.run_episode(lambda v, h: evo.paramecium_teacher(v, rng, h), seed=1000 + ep, max_steps=200)
            alive_cnt += int(res["alive"])
            foods.append(res["food_eaten"])
        self.assertGreaterEqual(alive_cnt, 18)
        self.assertGreaterEqual(np.mean(foods), 20.0)

    def test_swarm_forage_single_edible_vs_swarm_lethal(self):
        # Lone beetle at (3,4) is edible; pair of adjacent beetles at (3,4),(3,5) is lethal!
        terrain = np.full((7, 7), evo.EMPTY, dtype="<U1")
        terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
        rules = evo.WorldRules(
            map_size=7, target_food=0, food_edible=False, beetle_single_edible=True, beetle_swarm_lethal=2
        )
        # Case 1: lone beetle -> eaten!
        w1 = evo.World(terrain=terrain.copy(), self_pos=(3, 3), beetles=[(3, 4)], rules=rules, energy=50, rng=np.random.default_rng(0))
        info1 = w1.step("R")
        self.assertTrue(info1["alive"])
        self.assertTrue(info1["ate"])
        self.assertEqual(w1.food_eaten, 1)
        # Case 2: 2 adjacent beetles -> lethal!
        w2 = evo.World(terrain=terrain.copy(), self_pos=(3, 3), beetles=[(3, 4), (3, 5)], rules=rules, energy=50, rng=np.random.default_rng(0))
        info2 = w2.step("R")
        self.assertFalse(info2["alive"])
        self.assertEqual(info2["death_cause"], "beetle_swarm")

    def test_fast_wolf_narrow_burrow_disengage_and_scale(self):
        # Fast 2x-speed wolf cannot enter '~', and disengages when '@' shelters inside '~'
        terrain = np.full((9, 9), evo.EMPTY, dtype="<U1")
        terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
        terrain[4, 4] = evo.NARROW
        rules = evo.WorldRules(
            map_size=9,
            num_predators=0,
            num_wolves=1,
            wolf_chases=True,
            wolf_lethal=True,
            wolf_speed=2,
            wolf_move_prob=1.0,
            wolf_blocked_by_narrow=True,
            wolf_loses_aggro_in_narrow=True,
        )
        w = evo.World(terrain=terrain, self_pos=(4, 3), wolves=[(4, 6)], rules=rules, rng=np.random.default_rng(0))
        # Step onto '~' at (4,4); wolf is at dist 2 (<= aggro_dist=4), so it must disengage away from (4,4)
        info = w.step("R")
        self.assertTrue(info["alive"])
        self.assertEqual(w.self_pos, (4, 4))
        wr, wc = w.wolves[0]
        self.assertGreater(abs(wr - 4) + abs(wc - 4), 2)
        self.assertNotEqual((wr, wc), (4, 4))

        # narrow_scale > 1 increases narrow tile density without affecting EPOCH0_RULES default
        w_def = evo.random_world(np.random.default_rng(42), evo.EPOCH0_RULES)
        w_hi = evo.random_world(np.random.default_rng(42), evo.WorldRules(narrow_scale=12.0))
        self.assertGreater(int((w_hi.terrain == evo.NARROW).sum()), int((w_def.terrain == evo.NARROW).sum()))

    def test_mutation_rule_hooks_work(self):
        # Verify epoch-1+ rule hook (toxic mushroom) actually kills '@' when enabled
        terrain = np.full((7, 7), evo.EMPTY, dtype="<U1")
        terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
        terrain[3, 4] = evo.MUSHROOM
        rules = evo.WorldRules(mushroom_lethal=True)
        w = evo.World(terrain=terrain, self_pos=(3, 3), rules=rules, rng=np.random.default_rng(0))
        info = w.step("R")
        self.assertFalse(info["alive"])
        self.assertEqual(info["death_cause"], "mushroom")


if __name__ == "__main__":
    unittest.main()
