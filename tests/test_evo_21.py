"""Unit tests for Stage 21 Unified Generational Evolution Engine (scripts/evo_21_unified.py)."""

import ast
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evo_21_unified as e21  # noqa: E402
from pinwheel import evolution as evo  # noqa: E402


class TestEvo21Unified(unittest.TestCase):
    def test_no_hardcoded_symbols_stride_or_task_names_in_engine(self):
        """AST guard: Stage 21 unified engine must contain ZERO symbol literals, ZERO stride 10, ZERO task-name ifs."""
        src = Path("scripts/evo_21_unified.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_strs = {
            "&", "*", "^", "P", "W", "B", "~", "#", "+", "?",
            "toxic_mushroom", "diet_flip", "swarm_forage", "fast_wolf",
        }
        engine_fns = {
            "search_unified_escape",
            "_stay_is_pinned",
            "collect_generation_experience",
            "expand_heading_invariance",
            "_precompute_txt_block_ref",
            "_forward_action_logits",
            "train_unified_b2",
            "run_blind_atrophy_prune_check",
            "evolve_blind_niche",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in engine_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        self.assertNotIn(
                            sub.value,
                            forbidden_strs,
                            f"Forbidden hardcoded literal {sub.value!r} found inside {node.name}",
                        )
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, int):
                        self.assertNotEqual(
                            sub.value,
                            10,
                            f"Forbidden stride constant 10 found inside {node.name}",
                        )

    def test_unified_escape_prefers_moving_on_static_hazard_and_staying_on_wolf_shelter(self):
        """Same search_unified_escape must pick a safe move on toxic_mushroom AND stay 'S' on '~' under wolf chase."""
        # Case 1: Static toxic mushroom above -> must choose a safe non-stay move (not freeze 'S'!)
        terrain1 = np.full((7, 7), evo.EMPTY, dtype="<U1")
        terrain1[0, :] = terrain1[-1, :] = terrain1[:, 0] = terrain1[:, -1] = evo.WALL
        terrain1[2, 3] = evo.MUSHROOM
        rules1 = evo.WorldRules(map_size=7, num_predators=0, num_wolves=0, num_beetles=0, target_food=0, mushroom_lethal=True)
        w1 = evo.World(terrain=terrain1, self_pos=(3, 3), rules=rules1, rng=np.random.default_rng(0))
        tr1 = e21.search_unified_escape(
            w1, failed_first_act="U", base_first_probs=np.array([0.8, 0.02, 0.05, 0.13, 0.0]),
            horizon=6, verify_seeds=5, max_bfs_depth=2, rng=np.random.default_rng(1),
        )
        self.assertIsNotNone(tr1)
        self.assertEqual(tr1[0]["act"], "R")  # highest p_base non-failed safe move!

        # Case 2: Standing on '~' surrounded by 2x-speed wolf -> ONLY 'S' survives, must choose 'S'!
        terrain2 = np.full((9, 9), evo.EMPTY, dtype="<U1")
        terrain2[0, :] = terrain2[-1, :] = terrain2[:, 0] = terrain2[:, -1] = evo.WALL
        terrain2[4, 4] = evo.NARROW
        rules2 = evo.WorldRules(
            map_size=9, num_predators=0, num_wolves=1, num_beetles=0, target_food=0,
            wolf_chases=True, wolf_lethal=True, wolf_speed=2, wolf_move_prob=1.0,
            wolf_blocked_by_narrow=True, wolf_loses_aggro_in_narrow=True,
        )
        w2 = evo.World(terrain=terrain2, self_pos=(4, 4), wolves=[(4, 5)], rules=rules2, rng=np.random.default_rng(0))
        tr2 = e21.search_unified_escape(
            w2, failed_first_act="R", base_first_probs=np.array([0.25, 0.25, 0.25, 0.25, 0.0]),
            horizon=6, verify_seeds=5, max_bfs_depth=2, rng=np.random.default_rng(2),
        )
        self.assertIsNotNone(tr2)
        self.assertEqual(tr2[0]["act"], "S")


if __name__ == "__main__":
    unittest.main()
