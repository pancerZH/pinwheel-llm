"""Unit tests for Stage 19c contextual attention-head + SwiGLU growth (scripts/evo_19c.py)."""

import ast
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evo_19c as e19c  # noqa: E402
from pinwheel.model import GPT, GPTConfig  # noqa: E402


class TestEvo19c(unittest.TestCase):
    def test_no_hardcoded_symbols_or_stride_in_learners(self):
        """AST guard: 19c learner functions must NOT hardcode entity symbols or grid stride 10."""
        src = Path("scripts/evo_19c.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_syms = {"&", "*", "^", "P", "W", "B", "~", "#", "+", "?"}
        learner_fns = {
            "detect_same_entity_contradiction",
            "discover_causal_offsets",
            "compile_rope_offset_heads",
            "grow_contextual_attn_swiglu",
            "prune_obsolete_units_19c",
            "run_arm3_live_online_19c",
        }
        stride_free_fns = {
            "detect_same_entity_contradiction",
            "discover_causal_offsets",
            "compile_rope_offset_heads",
            "grow_contextual_attn_swiglu",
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
                    if node.name in stride_free_fns and isinstance(sub, ast.Constant) and isinstance(sub.value, int):
                        self.assertNotEqual(
                            sub.value,
                            10,
                            f"Hardcoded stride constant 10 found inside learner {node.name}",
                        )

    def test_discover_causal_offsets_arbitrary_stride(self):
        """discover_causal_offsets must recover arbitrary non-10 strides (e.g. stride=7) automatically."""
        rng = np.random.default_rng(0)
        N, T, D = 40, 80, 16
        w_vl = torch.zeros(D)
        w_vl[0] = 1.0
        x0 = torch.zeros(N, T, D)
        act_pos = [35] * N
        y_ev = np.array([1] * 20 + [0] * 20)
        for i in range(N):
            x0[i, 35, 0] = 1.0  # entity itself
            if y_ev[i] == 1:
                # Place causal partner at arbitrary offset +-1 or +-7
                delta = int(rng.choice([-1, 1, -7, 7]))
                x0[i, 35 + delta, 0] = 1.0
            else:
                # Distractor entity at random far offset (> 10) occasionally
                if i % 3 == 0:
                    x0[i, 35 + 17, 0] = 1.0
        pairs, _ = e19c.discover_causal_offsets(x0, act_pos, y_ev, w_vl, max_offset=20)
        self.assertEqual(pairs, [1, 7])

    def test_assemble_grown_model_zero_init_and_bit_exact_revert(self):
        """Adding zero-weight grown heads + MLP neurons is exact no-op; empty units revert bit-for-bit."""
        torch.manual_seed(0)
        cfg = {
            "vocab_size": 64,
            "n_layer": 2,
            "n_head": 4,
            "n_kv_head": 2,
            "d_model": 64,
            "d_ff": 128,
            "head_dim": 16,
            "max_seq_len": 32,
            "qk_norm": True,
        }
        m0 = GPT(GPTConfig(**cfg)).eval()
        sd0 = {k: v.detach().clone() for k, v in m0.state_dict().items()}
        x = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            y0 = m0(x)

        # Zero-init grown heads (+2Q/+1KV) + 4 SwiGLU neurons must produce identical logits
        attn_u = {
            "block": 0,
            "n_q": 2,
            "n_kv": 1,
            "wq": torch.zeros(32, 64),
            "wk": torch.zeros(16, 64),
            "wv": torch.zeros(16, 64),
            "wo": torch.zeros(64, 32),
        }
        mlp_u = {
            "block": 0,
            "w_gate": torch.zeros(4, 64),
            "w_up": torch.zeros(4, 64),
            "w_down": torch.zeros(64, 4),
        }
        m_g, _, cfg_g = e19c.assemble_grown_model(sd0, cfg, [attn_u], [mlp_u], device="cpu")
        self.assertEqual(cfg_g["n_head"], 6)
        self.assertEqual(cfg_g["n_kv_head"], 3)
        self.assertEqual(cfg_g["d_ff"], 132)
        with torch.no_grad():
            y_g = m_g(x)
        self.assertLess(float((y_g - y0).abs().max()), 1e-5)

        # Reverting to ([], []) must be bit-for-bit identical
        _, sd_r, cfg_r = e19c.assemble_grown_model(sd0, cfg, [], [], device="cpu")
        self.assertEqual(cfg_r, cfg)
        max_diff = max(float((sd_r[k] - sd0[k]).abs().max()) for k in sd0)
        self.assertEqual(max_diff, 0.0)


if __name__ == "__main__":
    unittest.main()
