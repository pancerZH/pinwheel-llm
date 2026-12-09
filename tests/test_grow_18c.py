"""Unit tests for Stage 18c unified surprise-driven signed SwiGLU growth."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from grow_18c import build_experience_tensors, compute_unified_loss, stratified_game_folds  # noqa: E402


class _DummyGame:
    name = "othello"


def test_stratified_game_folds_balances_mixed_sources():
    """Mixed ordinary games + pass items are evenly distributed across all 5 folds without game leakage."""
    items = [{"id": f"g{g}-m{k}"} for g in range(10) for k in range(30)]
    items += [{"id": f"p{p}-0"} for p in range(100)]
    folds, ng = stratified_game_folds(_DummyGame(), items, n_folds=5)
    assert ng == 110
    # Every game stays strictly in one fold
    by_gid = {}
    for it, f in zip(items, folds.tolist()):
        by_gid.setdefault(it["id"].rsplit("-", 1)[0], set()).add(f)
    assert all(len(v) == 1 for v in by_gid.values())
    # Ordinary items (first 300) are split evenly: 60 per fold
    for f in range(5):
        assert int((folds[:300] == f).sum()) == 60
        assert int((folds[300:] == f).sum()) == 20


def test_unified_loss_exact_zero_on_subtraction_and_addition_solutions():
    """Pure veto (f in {-1, 0}) and pure surprise-gated enable (f in {0, +1}) both achieve near-zero loss."""
    empty = torch.zeros(3, 8, dtype=torch.bool)
    empty[:, :4] = True  # cells 0..3 empty, 4..7 occupied
    # Board 0: No-surprise anchor (base picked 0, passed)
    # Board 1: Surprise with empty rejected (1) and empty accepted (0) -> subtraction pattern
    # Board 2: Surprise with OCCUPIED rejected (5 -> -1) and empty accepted (2) -> addition pattern
    base_mv0 = torch.tensor([0, 1, 5])
    base_ok0 = torch.tensor([True, False, False])
    pool = {(0, 0): True, (1, 1): False, (1, 0): True, (2, 5): False, (2, 2): True}
    exp = build_experience_tensors(3, 8, empty, base_mv0, base_ok0, pool)
    assert exp["pair_n"].tolist() == [1, -1]

    # Ideal signed solution: veto cell 1 (-1), enable cell 2 on pass board 2 (+1), silent on board 0 (0)
    f_grid = torch.zeros(3, 8)
    f_grid[0, 1] = -1.0   # 1 of 4 empty cells on passing board vetoed -> small mean f^2 = 0.125, zero max_pos
    f_grid[1, 1] = -1.0   # rejected cell on surprise board 1
    f_grid[2, 2] = +1.0   # enabled cell on pass board 2 (beats occupied cell f=0!)

    mask = torch.ones(3, dtype=torch.bool)
    tot, ls, lq = compute_unified_loss(f_grid, empty, exp, mask, beta=20.0, lam_quiet=1.0)
    assert float(ls) < 0.05
    assert float(lq) < 0.15
    assert float(tot) < 0.20


def test_unified_loss_penalizes_lifting_anchor_and_hijacking():
    """Both boosting a non-chosen cell AND lifting both m0 and another cell on an anchor board incur large penalty."""
    empty = torch.zeros(2, 8, dtype=torch.bool)
    empty[:, :4] = True
    base_mv0 = torch.tensor([0, 5])
    base_ok0 = torch.tensor([True, False])
    pool = {(0, 0): True, (1, 5): False, (1, 2): True}
    exp = build_experience_tensors(2, 8, empty, base_mv0, base_ok0, pool)
    mask = torch.ones(2, dtype=torch.bool)

    f_clean = torch.zeros(2, 8)
    f_clean[1, 2] = 1.0
    _, _, lq_clean = compute_unified_loss(f_clean, empty, exp, mask)

    f_hijack = f_clean.clone()
    f_hijack[0, 2] = 1.0  # hijacking ordinary board 0
    _, _, lq_hijack = compute_unified_loss(f_hijack, empty, exp, mask)

    f_lift_both = f_clean.clone()
    f_lift_both[0, 0] = 0.7  # trying to cheat by lifting both m0 and other cell!
    f_lift_both[0, 2] = 0.7
    _, _, lq_lift = compute_unified_loss(f_lift_both, empty, exp, mask)

    assert float(lq_clean) < 1e-6
    assert float(lq_hijack) > 0.5
    assert float(lq_lift) > 0.5
