"""Unit tests for Stage 18c (v2) unified surprise-driven signed SwiGLU growth."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from grow_18c import (  # noqa: E402
    build_experience_tensors,
    compute_unified_loss,
    make_signed_unit,
    stratified_game_folds,
)


class _DummyGame:
    name = "othello"


def test_stratified_game_folds_balances_mixed_sources():
    """Mixed ordinary games + pass items are evenly distributed across all 5 folds without game leakage."""
    items = [{"id": f"g{g}-m{k}"} for g in range(10) for k in range(30)]
    items += [{"id": f"p{p}-0"} for p in range(100)]
    folds, ng = stratified_game_folds(_DummyGame(), items, n_folds=5)
    assert ng == 110
    by_gid = {}
    for it, f in zip(items, folds.tolist()):
        by_gid.setdefault(it["id"].rsplit("-", 1)[0], set()).add(f)
    assert all(len(v) == 1 for v in by_gid.values())
    for f in range(5):
        assert int((folds[:300] == f).sum()) == 60
        assert int((folds[300:] == f).sum()) == 20


def test_dead_end_boards_keep_only_greedy_rejected_moves():
    """Unsolvable boards ignore deep retry probes and only keep actual greedy rejected moves."""
    empty = torch.zeros(2, 8, dtype=torch.bool)
    empty[:, :6] = True
    base_mv0 = torch.tensor([0, 1])
    base_ok0 = torch.tensor([False, False])
    # Board 0: dead-end (all 6 retries failed); Board 1: retry #2 succeeded
    pool = {(0, c): False for c in range(6)}
    pool.update({(1, 1): False, (1, 2): False, (1, 3): True})
    gneg = {(0, 0), (1, 1)}
    exp = build_experience_tensors(2, 8, empty, base_mv0, base_ok0, pool, greedy_neg=gneg)
    # Board 0 has ONLY cell 0 in neg_only (not cells 1..5!)
    assert exp["negonly_b"].tolist() == [0]
    assert exp["negonly_n"].tolist() == [0]
    # Board 1 has pairs (3, 1) and (3, 2)
    assert exp["pair_b"].tolist() == [1, 1]
    assert sorted(exp["pair_n"].tolist()) == [1, 2]


def test_unified_loss_disentangled_halves_and_hijack_penalty():
    """Clean f_+/f_- solutions achieve low loss while anchor hijacking or lifting incurs large penalty."""
    empty = torch.zeros(3, 8, dtype=torch.bool)
    empty[:, :4] = True
    base_mv0 = torch.tensor([0, 1, 5])
    base_ok0 = torch.tensor([True, False, False])
    pool = {(0, 0): True, (1, 1): False, (1, 0): True, (2, 5): False, (2, 2): True}
    exp = build_experience_tensors(3, 8, empty, base_mv0, base_ok0, pool)
    mask = torch.ones(3, dtype=torch.bool)

    fp = torch.zeros(3, 8)
    fn = torch.zeros(3, 8)
    fn[0, 1] = 1.0  # unused bad cell on passing board
    fn[1, 1] = 1.0  # veto rejected cell
    fp[2, 2] = 1.0  # enable accepted cell over occupied rejected move

    tot, ls, lq = compute_unified_loss(fp, fn, empty, exp, mask, beta=20.0, lam_quiet=1.0)
    assert float(ls) < 0.05
    assert float(lq) < 0.15
    assert float(tot) < 0.25

    fp_hijack = fp.clone()
    fp_hijack[0, 2] = 1.0
    _, _, lq_h = compute_unified_loss(fp_hijack, fn, empty, exp, mask)
    assert float(lq_h) > 0.5


def test_make_signed_unit_prunes_zero_half():
    """When c_pos == 0 or c_neg == 0, the unused half is pruned to zero neurons."""
    D = 16
    ctx = {"block": 3, "site_pos": [0, 1], "u_site": torch.ones(D)}
    cand = {
        "mode": "signed2-nl8", "prev": (torch.zeros(2, D), torch.zeros(2, D), torch.zeros(D, 2)),
        "g_pos": torch.ones(17, D), "u_pos": torch.ones(17, D),
        "g_neg": torch.ones(17, D), "u_neg": torch.ones(17, D),
        "avoid_dir": torch.zeros(D),
    }
    u_neg = make_signed_unit("v", ctx, cand, c_neg=3.0, c_pos=0.0)
    assert len(u_neg["cur"][0]) == 17 and u_neg["mode"].endswith("-neg")
    assert float(u_neg["cur"][2].mean()) == -3.0

    u_pos = make_signed_unit("e", ctx, cand, c_neg=0.0, c_pos=1.5)
    assert len(u_pos["cur"][0]) == 17 and u_pos["mode"].endswith("-pos")
    assert float(u_pos["cur"][2].mean()) == +1.5

    u_both = make_signed_unit("b", ctx, cand, c_neg=4.0, c_pos=1.0)
    assert len(u_both["cur"][0]) == 34 and u_both["mode"].endswith("-both")
