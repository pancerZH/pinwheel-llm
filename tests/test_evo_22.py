"""Unit tests & AST guard for Stage 22 Pure-Biological Evolution Engine (scripts/evo_22_bio_engine.py)."""

import ast
import unittest
from pathlib import Path


class TestEvo22BioEngine(unittest.TestCase):
    def test_zero_symbols_zero_time_machine_in_bio_engine(self):
        """AST guard: Stage 22 bio engine must contain ZERO symbol literals, ZERO stride 10, ZERO task-name ifs, and ZERO world.copy() time machine."""
        src = Path("scripts/evo_22_bio_engine.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_strs = {
            "&", "*", "^", "P", "W", "B", "~", "#", "+", "?",
            "toxic_mushroom", "diet_flip", "swarm_forage", "fast_wolf",
        }
        engine_fns = {
            "collect_bio_rollouts",
            "probe_empty_cruising",
            "evolve_bio_lineage",
            "evolve_blind_niche_bio",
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
                    # Enforce ZERO time-machine world.copy() inside the biological rollout/plasticity loop!
                    if isinstance(sub, ast.Attribute) and sub.attr == "copy":
                        self.fail(f"Forbidden `.copy()` time-machine call inside {node.name}")


if __name__ == "__main__":
    unittest.main()
