"""Unit tests for Stage 19b zero-hardcoded evolution growth (scripts/evo_grow.py)."""

import ast
import unittest
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evo_grow as eg  # noqa: E402


class TestEvoGrowCore(unittest.TestCase):
    def test_compile_swiglu_ramps_matches_formula(self):
        torch.manual_seed(0)
        d = 64
        e = torch.randn(d)
        e = e / e.norm()
        w = torch.randn(2, d)
        b_sh = torch.tensor([0.2, -0.3])
        alpha = torch.tensor([0.6, 0.4])
        u_write = torch.randn(d)
        k_sharp = 4.0
        g, u, down = eg.compile_swiglu_ramps(w, b_sh, alpha, e, u_write, k_sharp=k_sharp, ramp_width=1.0)
        self.assertEqual(g.shape, (4, d))
        self.assertEqual(u.shape, (4, d))
        self.assertEqual(down.shape, (d, 4))

        x = torch.randn(16, d)
        # Forward through exact bias-free SwiGLU: (silu(x @ g.T) * (x @ u.T)) @ down.T
        y_swiglu = (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ down.T
        # Reference analytical formula (bias-free SwiGLU uses ramp_width * e_val)
        e_val = (x @ e).unsqueeze(-1)
        s = x @ w.T + b_sh.unsqueeze(0) * e_val
        r = (torch.nn.functional.silu(k_sharp * s) - torch.nn.functional.silu(k_sharp * (s - 1.0 * e_val))) / k_sharp
        y_ref = ((r * alpha.unsqueeze(0)).sum(-1) * e_val.squeeze(-1)).unsqueeze(-1) * u_write.unsqueeze(0)
        self.assertLess(float((y_swiglu - y_ref).abs().max()), 1e-5)

    def test_no_hardcoded_symbol_literals_in_learner_functions(self):
        """AST guard: learner functions (discover_base_prototypes, collect_experience,
        _detect_culprit_near_death, grow_evolution_units) must NOT hardcode grid entity symbols."""
        src = Path("scripts/evo_grow.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_syms = {"&", "*", "^", "P", "W", "B", "~", "#", "+", "?"}
        learner_fns = {
            "discover_base_prototypes",
            "collect_experience",
            "_detect_culprit_near_death",
            "grow_evolution_units",
            "prune_obsolete_units",
            "run_live_online_evolution",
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


if __name__ == "__main__":
    unittest.main()
