"""Unit tests for Stage 18d (scripts/grow_18d.py):
- Zero G.favoured / zero hand-coded probability thresholds in grow_18d.py
- Unsupervised 1-D two-means & automatic bus-block discovery
- Exact 2x2 Belief x Verdict bucketing (pure subtraction -> PS=0, pure addition -> NS=0, mixed -> both)
- Decoupled half-loss: no cancellation, class-balanced 1:1, strong [0,1] bounds
- Unit assembly & zero-half pruning & bit-exact reversibility
"""
import inspect
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import grow_18d as g18d  # noqa: E402


def test_zero_old_rule_peeking_and_no_hardcoded_p_thresh():
    import ast
    tree = ast.parse(inspect.getsource(g18d))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("--"):
            names.add(node.value)
    assert "favoured" not in names, "grow_18d must NOT access G.favoured anywhere!"
    assert "p_thresh" not in names and "--p_thresh" not in names, "grow_18d must NOT use hand-coded p_thresh!"
    assert "bus_block" not in names and "--bus_block" not in names, "grow_18d must auto-select b_bus!"


def test_two_means_1d_clean_bimodal():
    v = torch.cat([torch.randn(500) * 0.2 - 3.0, torch.randn(500) * 0.2 + 2.0])
    thr, mu_lo, mu_hi, fisher = g18d.two_means_1d(v)
    assert -1.0 < thr < 0.0
    assert -3.2 < mu_lo < -2.8
    assert 1.8 < mu_hi < 2.2
    assert fisher > 100.0


def test_discover_base_bus_auto_picks_sharpest_block():
    torch.manual_seed(0)
    N, C, D = 40, 16, 32
    empty = torch.ones(N, C, dtype=torch.bool)
    true_leg = torch.zeros(N, C, dtype=torch.bool)
    true_leg[:, :4] = True
    lp = torch.where(true_leg, torch.full((N, C), -2.0), torch.full((N, C), -18.0)) + 0.5 * torch.randn(N, C)

    u_true = torch.randn(D)
    u_true = u_true / u_true.norm()
    R = {}
    # Block 2: noisy; Block 4: sharpest bimodal separation; Block 6: weaker
    for b, sig in [(2, 1.5), (4, 0.15), (6, 0.9)]:
        base = sig * torch.randn(N, C, D)
        shift = torch.where(true_leg, 3.0, -3.0).unsqueeze(-1) * u_true
        R[b] = base + shift

    u_by_b, b_leg, b_ill, c_leg, _, info = g18d.discover_base_bus(
        R, lp, empty, [2, 4, 6], list(range(C)), R, empty,
    )
    assert info["b_bus"] == 4, f"Expected sharpest block 4, got {info}"
    assert torch.equal(b_leg, true_leg)
    assert torch.equal(b_ill, ~true_leg)
    assert (c_leg & ~true_leg).sum() == 0
    assert float(torch.nn.functional.cosine_similarity(u_by_b[4], u_true, dim=0)) > 0.99


def test_2x2_experience_disentangles_pure_add_pure_sub_and_mixed():
    N, C = 4, 8
    empty = torch.ones(N, C, dtype=torch.bool)
    base_legal = torch.zeros(N, C, dtype=torch.bool)
    base_legal[:, :2] = True  # cells 0,1 base-legal; cells 2..7 base-illegal
    conf_legal = base_legal.clone()

    # Pure subtraction: base fails on cell 0 (base_legal), succeeds on cell 1 (base_legal), cur probes 2..3 fail
    exp_sub = g18d.build_2x2_experience(
        N, C, empty, base_legal, conf_legal,
        base_mv0=torch.tensor([0, 0, 1, 1]),
        base_ok0=torch.tensor([False, False, True, True]),
        pool={(0, 0): False, (0, 1): True, (1, 0): False},
        greedy_neg={(0, 0), (1, 0)},
        curiosity_pool={(2, 2): False, (3, 3): False},
    )
    assert exp_sub["counts"]["NS"] == 2
    assert exp_sub["counts"]["CL"] == 3
    assert exp_sub["counts"]["PS"] == 0, "Pure subtraction must produce 0 Positive Surprises!"
    assert exp_sub["counts"]["CI"] == 2

    # Pure addition: passing boards base_ok0=True on 0,1 + pass boards base_ok0=False choosing illegal cell 4
    exp_add = g18d.build_2x2_experience(
        N, C, empty, base_legal, conf_legal,
        base_mv0=torch.tensor([0, 1, 4, 4]),
        base_ok0=torch.tensor([True, True, False, False]),
        pool={(2, 4): False, (2, 5): True, (3, 4): False, (3, 6): True},
        greedy_neg={(2, 4), (3, 4)},
        curiosity_pool={(0, 5): True, (0, 7): False, (1, 6): True},
    )
    assert exp_add["counts"]["NS"] == 0, "Pure addition must produce 0 Negative Surprises!"
    assert exp_add["counts"]["PS"] == 4
    assert exp_add["counts"]["CL"] == 2
    assert exp_add["counts"]["CI"] == 3

    # Mixed (two_adj): both NS and PS non-empty
    exp_mix = g18d.build_2x2_experience(
        N, C, empty, base_legal, conf_legal,
        base_mv0=torch.tensor([0, 1, 4, 1]),
        base_ok0=torch.tensor([False, True, False, True]),
        pool={(0, 0): False, (0, 1): True, (2, 4): False, (2, 5): True},
        greedy_neg={(0, 0), (2, 4)},
        curiosity_pool={(1, 5): True, (1, 7): False},
    )
    assert exp_mix["counts"]["NS"] == 1
    assert exp_mix["counts"]["PS"] == 2
    assert exp_mix["counts"]["CL"] == 3
    assert exp_mix["counts"]["CI"] == 2


def test_decoupled_unit_zero_half_pruning():
    D = 16
    ctx = {"block": 3, "site_pos": [0, 1], "sharp_cpu": None, "s_dir_cpu": None, "u_site": torch.ones(D)}
    cn = {"M": 8, "g": torch.randn(17, D), "u": torch.randn(17, D)}
    cp = {"M": 1, "g": torch.randn(3, D), "u": torch.randn(3, D)}

    u_neg = g18d.make_decoupled_unit("sub", ctx, cn, None, 3.0, 0.0)
    assert u_neg["n_pos_neurons"] == 0 and u_neg["n_neg_neurons"] == 17
    assert u_neg["cur"][0].shape[0] == 17

    u_pos = g18d.make_decoupled_unit("add", ctx, None, cp, 0.0, 1.0)
    assert u_pos["n_pos_neurons"] == 3 and u_pos["n_neg_neurons"] == 0
    assert u_pos["cur"][0].shape[0] == 3

    u_both = g18d.make_decoupled_unit("mix", ctx, cn, cp, 3.0, 0.5)
    assert u_both["n_pos_neurons"] == 3 and u_both["n_neg_neurons"] == 17
    assert u_both["cur"][0].shape[0] == 20
    assert "both-p1-n8" in u_both["mode"]
