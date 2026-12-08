"""Unit tests for Stage 16c-1 sparse referee-feedback primitives."""

import sys
from pathlib import Path

import torch

from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from grow_16c import greedy_move, pool_to_tensors, prob_of_cell, split_tr_ho  # noqa: E402
from plant_games import GAMES, cell_scores  # noqa: E402


def test_greedy_move_and_prob_match_cell_scores():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, n_layer=2, n_head=2, n_kv_head=1, d_model=32, d_ff=64, max_seq_len=32)
    m = GPT(cfg).cuda().eval()
    x = torch.randint(0, 64, (12, 10))
    first = [1, 2, 3, 4]
    second = [5, 6, 7, 8]
    cell_of = torch.arange(16).view(4, 4)
    lp_ref, g_ref = cell_scores(m, x, first, second, cell_of, batch_size=6)
    g_fast = greedy_move(m, x, first, second, cell_of, batch_size=6)
    assert torch.equal(g_fast, g_ref)
    cells = torch.randint(0, 16, (12,))
    p_fast = prob_of_cell(m, x, cells, first, second, cell_of, batch_size=6)
    p_ref = lp_ref.exp()[torch.arange(12), cells]
    assert torch.allclose(p_fast, p_ref, atol=1e-5)


def test_split_tr_ho_whole_games_disjoint():
    items = [{"id": f"g{g}-p{p}"} for g in range(10) for p in range(3)]
    tr, folds, ho = split_tr_ho(GAMES["othello"], items, ho_frac=0.2)
    assert len(tr) == 24 and len(ho) == 6
    tr_g = {it["id"].rsplit("-", 1)[0] for it in tr}
    ho_g = {it["id"].rsplit("-", 1)[0] for it in ho}
    assert tr_g.isdisjoint(ho_g)
    # Every game stays in a single CV fold
    by_g = {}
    for it, f in zip(tr, folds.tolist()):
        g = it["id"].rsplit("-", 1)[0]
        by_g.setdefault(g, set()).add(f)
    assert all(len(fs) == 1 for fs in by_g.values())


def test_pool_to_tensors_alignment():
    seen = {(0, 3): True, (0, 1): False, (2, 5): True}
    fold_tr = torch.tensor([0, 1, 4])
    mask, y, f = pool_to_tensors(seen, n_tr=3, n_cells=8, fold_tr=fold_tr)
    assert int(mask.sum()) == 3
    # Row-major order: (0,1)=False, (0,3)=True, (2,5)=True
    assert y.tolist() == [False, True, True]
    assert f.tolist() == [0, 0, 4]
