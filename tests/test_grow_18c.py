"""Unit tests for Stage 18c (v3) bidirectional-surprise signed SwiGLU growth with curiosity probing."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from grow_18c import (  # noqa: E402
    build_experience_tensors,
    bus_illegal,
    compute_unified_loss,
    make_signed_unit,
    stratified_game_folds,
)
from plant_games import GAMES, NEW_LEGAL, allowed  # noqa: E402


class _DummyGame:
    name = "othello"


def test_stratified_game_folds_balances_mixed_sources():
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


def test_dead_end_boards_and_greedy_pair_weighting():
    """Dead-end boards keep only greedy rejections; solvable boards give greedy failure 50% pair weight."""
    empty = torch.zeros(2, 8, dtype=torch.bool)
    empty[:, :6] = True
    base_mv0 = torch.tensor([0, 1])
    base_ok0 = torch.tensor([False, False])
    pool = {(0, c): False for c in range(6)}
    pool.update({(1, 1): False, (1, 2): False, (1, 4): False, (1, 3): True})
    gneg = {(0, 0), (1, 1)}
    exp = build_experience_tensors(2, 8, empty, base_mv0, base_ok0, pool, greedy_neg=gneg)
    assert exp["negonly_b"].tolist() == [0]
    assert exp["negonly_n"].tolist() == [0]
    # Board 1: greedy failure cell 1 gets weight 0.5; retry failures cells 2, 4 split 0.5 -> 0.25 each
    w_by_n = dict(zip(exp["pair_n"].tolist(), exp["pair_w"].tolist()))
    assert abs(w_by_n[1] - 0.5) < 1e-6
    assert abs(w_by_n[2] - 0.25) < 1e-6
    assert abs(w_by_n[4] - 0.25) < 1e-6


def test_curiosity_positive_surprise_vs_confirmed_illegal():
    """On passing boards with curiosity probes, accepted low-prob cells get +1 target while illegal cells cannot lift."""
    empty = torch.zeros(2, 8, dtype=torch.bool)
    empty[:, :4] = True
    base_mv0 = torch.tensor([0, 5])
    base_ok0 = torch.tensor([True, False])
    pool = {(0, 0): True, (1, 5): False, (1, 2): True}
    # Board 0 curiosity: cell 2 accepted (positive surprise!), cell 3 rejected (illegal)
    cur = {(0, 2): True, (0, 3): False}
    exp = build_experience_tensors(2, 8, empty, base_mv0, base_ok0, pool, curiosity_pool=cur)
    mask = torch.ones(2, dtype=torch.bool)

    # True rule solution: f(0)=0 (original legal), f(2)=+1 on BOTH board 0 & board 1, f(3)=0 (illegal)
    fp = torch.zeros(2, 8)
    fn = torch.zeros(2, 8)
    fp[0, 2] = 1.0
    fp[1, 2] = 1.0
    tot_rule, ls_rule, lq_rule = compute_unified_loss(fp, fn, empty, exp, mask, beta=20.0, lam_quiet=1.0)
    assert float(ls_rule) < 0.10
    assert float(lq_rule) < 1e-5

    # Fallback solution (silencing cell 2 on ordinary board 0!) now incurs large positive-surprise loss!
    fp_fb = fp.clone()
    fp_fb[0, 2] = 0.0
    _, ls_fb, _ = compute_unified_loss(fp_fb, fn, empty, exp, mask, beta=20.0, lam_quiet=1.0)
    assert float(ls_fb) > float(ls_rule) + 0.8

    # Lifting confirmed illegal cell 3 incurs large quiet penalty
    fp_ill = fp.clone()
    fp_ill[0, 3] = 1.0
    _, _, lq_ill = compute_unified_loss(fp_ill, fn, empty, exp, mask, beta=20.0, lam_quiet=1.0)
    assert float(lq_ill) > 0.5


def test_mixed_rules_spectrum_monotonic():
    """NEW_LEGAL forms exact inclusion chain: anti <= three_adj <= two_adj <= adj."""
    G = GAMES["othello"]
    # Standard Othello opening bitboard: (me_bits, opp_bits)
    st = ((1 << 28) | (1 << 35), (1 << 27) | (1 << 36))
    m_anti = NEW_LEGAL["anti"](G, st)
    m_3 = NEW_LEGAL["three_adj"](G, st)
    m_2 = NEW_LEGAL["two_adj"](G, st)
    m_adj = NEW_LEGAL["adj"](G, st)
    assert (m_anti <= m_3).all()
    assert (m_3 <= m_2).all()
    assert (m_2 <= m_adj).all()
    assert (m_adj == (m_anti | G.favoured(st))).all()


def test_make_signed_unit_prunes_zero_half():
    D = 16
    ctx = {"block": 3, "site_pos": [0, 1], "u_site": torch.ones(D)}
    cand = {
        "mode": "signed2-nl8", "prev": (torch.zeros(2, D), torch.zeros(2, D), torch.zeros(D, 2)),
        "g_pos": torch.ones(17, D), "u_pos": torch.ones(17, D),
        "g_neg": torch.ones(17, D), "u_neg": torch.ones(17, D),
        "avoid_dir": torch.zeros(D),
    }
    u_neg = make_signed_unit("v", ctx, cand, c_neg=3.0, c_pos=0.0)
    assert len(u_neg["cur"][0]) == 17 and u_neg["n_pos_neurons"] == 0
    u_both = make_signed_unit("b", ctx, cand, c_neg=4.0, c_pos=1.0)
    assert len(u_both["cur"][0]) == 34 and u_both["n_pos_neurons"] == 17


def test_bus_illegal_splits_on_the_reading_not_the_preference():
    torch.manual_seed(0)
    d, n, cells = 16, 50, 8
    u = torch.zeros(d)
    u[0] = 2.0
    site_pos = list(range(cells))
    legal = torch.zeros(n, cells, dtype=torch.bool)
    legal[:, :3] = True
    R = torch.randn(n, cells, d) * 0.05
    R[..., 0] += torch.where(legal, 2.0, 0.0)  # reading r = R . u / |u|^2: 1 on legal cells, 0 on illegal ones
    empty = torch.ones(n, cells, dtype=torch.bool)
    empty[:, 7] = False
    mask, thr, r = bus_illegal(R, u, site_pos, empty)
    assert 0.3 < thr < 0.7
    assert torch.equal(mask, empty & ~legal)
    assert torch.allclose(r[legal].mean(), torch.tensor(1.0), atol=0.05)
