"""Unit tests for Stage 19d multi-step death rewind + template-free decision growth (scripts/evo_19d.py)."""

import ast
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evo_19d as e19d  # noqa: E402
from pinwheel import evolution as evo  # noqa: E402


class TestEvo19d(unittest.TestCase):
    def test_no_hardcoded_symbols_or_stride_in_learners(self):
        """AST guard: 19d learner functions must NOT hardcode entity symbols or grid stride 10."""
        src = Path("scripts/evo_19d.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_syms = {"&", "*", "^", "P", "W", "B", "~", "#", "+", "?"}
        learner_fns = {
            "_verify_action_sequence",
            "search_multistep_escape",
            "_batched_model_actions",
            "filter_counterfactually_necessary",
            "filter_starvation_false_alarms",
            "collect_multistep_experience",
            "augment_d4_steps",
            "_precompute_block_inputs",
            "_precompute_base_action_probs",
            "_forward_from_block",
            "train_decision_growth",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in learner_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        self.assertNotIn(
                            sub.value,
                            forbidden_syms,
                            f"Hardcoded entity symbol {sub.value!r} found inside learner {node.name}",
                        )
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, int):
                        self.assertNotEqual(
                            sub.value,
                            10,
                            f"Hardcoded stride constant 10 found inside learner {node.name}",
                        )

    def test_search_multistep_escape_discovers_2step_shelter_without_symbol_knowledge(self):
        """Pure interactive BFS rewind must discover a 2-step route into '~' shelter against a 2x wolf."""
        terrain = np.full((9, 9), evo.EMPTY, dtype="<U1")
        terrain[0, :] = terrain[-1, :] = terrain[:, 0] = terrain[:, -1] = evo.WALL
        terrain[2, 4] = evo.NARROW  # 2 steps North of (4, 4)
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
        # Creature at (4,4), fast 2x wolf approaching from South at (7,4):
        # Going U, U reaches '~' at (2,4) on turn 2 before wolf (7,4)->(5,4)->(3,4) can catch it!
        w = evo.World(terrain=terrain, self_pos=(4, 4), wolves=[(7, 4)], rules=rules, rng=np.random.default_rng(0))
        traj = e19d.search_multistep_escape(
            w, failed_first_act="D", horizon=6, verify_seeds=5, max_bfs_depth=3, rng=np.random.default_rng(1)
        )
        self.assertIsNotNone(traj)
        acts = [s["act"] for s in traj]
        self.assertEqual(acts[:2], ["U", "U"])
        self.assertEqual(acts[2], "S")

    def test_pruner_no_hardcoded_symbols_or_stride(self):
        """AST guard: 19d online revert-pruner functions must NOT hardcode symbols or stride 10."""
        src = Path("scripts/evo_19d_finalize_and_prune.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_syms = {"&", "*", "^", "P", "W", "B", "~", "#", "+", "?"}
        pruner_fns = {
            "extract_pure_neuron_units",
            "run_live_ablation_prune",
            "run_online_trigger_and_prune_trial",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in pruner_fns:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        self.assertNotIn(sub.value, forbidden_syms, f"Hardcoded symbol {sub.value!r} in {node.name}")
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, int):
                        self.assertNotEqual(sub.value, 10, f"Hardcoded stride 10 in {node.name}")

    def test_augment_d4_steps_preserves_count_and_stay(self):
        view = np.full((9, 9), evo.EMPTY, dtype="<U1")
        view[3, 4] = evo.NARROW
        aug = e19d.augment_d4_steps([{"ep_id": 1, "view": view, "heading": "U", "act": "U"}], act_key="act")
        self.assertEqual(len(aug), 8)
        self.assertEqual(set(e["act"] for e in aug), {"U", "D", "L", "R"})
        aug_s = e19d.augment_d4_steps([{"ep_id": 1, "view": view, "heading": "U", "act": "S"}], act_key="act")
        self.assertEqual(set(e["act"] for e in aug_s), {"S"})


if __name__ == "__main__":
    unittest.main()
