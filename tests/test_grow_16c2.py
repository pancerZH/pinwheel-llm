"""Unit tests for Stage 16c-2 fixed-depth multi-block growth & causal non-cell discovery primitives."""

import sys
from pathlib import Path

import torch

from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from compile_plant import collect, mean_res, quiet  # noqa: E402
from grow_16c import greedy_move  # noqa: E402
from grow_16c2 import (  # noqa: E402
    assemble_direct,
    collect_layers,
    collect_neg_cache,
    moves_to_site_indices,
    quiet_from_stats,
    whole_game_folds,
)
from plant_games import GAMES  # noqa: E402


def _tiny_model():
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=64, n_layer=5, n_head=2, n_kv_head=1, d_model=32, d_ff=64,
        max_seq_len=32, bidir_until=3,
    )
    m = GPT(cfg).cuda().eval()
    return m, {k: v.cpu().clone() for k, v in m.state_dict().items()}, cfg.__dict__


def test_collect_layers_matches_compile_plant_collect():
    m, _, _ = _tiny_model()
    x = torch.randint(4, 60, (10, 12))
    x[:, 5] = 3  # bidir_until token
    mi, ro = collect_layers(m, x, [0, 2, 3], want_resid=True, batch_size=4)
    for b in (0, 2, 3):
        mi_ref, ro_ref = collect(m, x, b, batch_size=4)
        assert torch.equal(mi[b], mi_ref)
        assert torch.equal(ro[b], ro_ref)


def test_quiet_from_stats_matches_compile_plant_quiet():
    m, _, _ = _tiny_model()
    x = torch.randint(4, 60, (12, 10))
    negs = {"t1": torch.randint(4, 60, (10, 8)), "t2": torch.randint(4, 60, (10, 6))}
    nfit = {"t1": 8, "t2": 8}
    _, ro = collect_layers(m, x, [1, 2], want_resid=True)
    _, nr_stats = collect_neg_cache(m, negs, nfit, [1, 2], batch_size=4)
    R0, Rb = ro[1], ro[2]
    mub = mean_res(Rb)
    sets = [(R0, None), (Rb, mub)] + [(collect(m, v[: nfit[k]], 2)[1], mub) for k, v in negs.items()]
    avoid = [torch.randn(32, device="cuda")]
    d_ref, sd_ref, _ = quiet(sets, avoid)
    d_fast, sd_fast, _ = quiet_from_stats(R0, Rb, mub, nr_stats[2], avoid)
    assert abs(sd_fast - sd_ref) < 1e-4
    # Eigenvector is unique up to sign
    cos = abs(float((d_ref * d_fast).sum()))
    assert cos > 0.999


def test_assemble_direct_multi_block_and_bit_exact_empty():
    _, base_sd, base_cfg = _tiny_model()
    # Empty units -> bit-for-bit identical base
    m0, sd0, cfg0 = assemble_direct(base_sd, base_cfg, [])
    assert cfg0["n_layer"] == base_cfg["n_layer"] and cfg0["d_ff"] == base_cfg["d_ff"]
    for k in base_sd:
        assert torch.equal(sd0[k], base_sd[k])

    # Coexisting units on different blocks (b=1 and b=3) keep n_layer fixed
    D = base_cfg["d_model"]
    u1 = {
        "name": "u1", "kind": "cell", "block": 1, "mode": "cross", "site_pos": [0],
        "prev": (torch.randn(2, D), torch.randn(2, D), torch.randn(D, 2)),
        "cur": (torch.randn(2, D), torch.randn(2, D), torch.randn(D, 2)),
        "avoid_dir": None, "c": 2.0,
    }
    u2 = {
        "name": "u2", "kind": "noncell", "block": 3, "mode": "single", "site_pos": [1],
        "prev": None,
        "cur": (torch.randn(4, D), torch.randn(4, D), torch.randn(D, 4)),
        "avoid_dir": None, "c": 3.0,
    }
    m2, sd2, cfg2, slots = assemble_direct(base_sd, base_cfg, [u1, u2], return_slots=True)
    assert cfg2["n_layer"] == base_cfg["n_layer"]
    assert cfg2["d_ff"] == base_cfg["d_ff"] + 4  # max(2 in b0, 2 in b1, 4 in b3) = 4
    assert slots == [(1, 64, 66), (3, 64, 68)]

    # Verify in-place scaling of u2 matches fresh assembly
    x = torch.randint(4, 60, (6, 10))
    ans = ([1, 2], [3, 4], torch.arange(4).view(2, 2))
    scale = 2.5
    u2_scaled = {**u2, "cur": (u2["cur"][0], u2["cur"][1], u2["cur"][2] * scale)}
    m_fresh, _, _ = assemble_direct(base_sd, base_cfg, [u1, u2_scaled])
    b_s, s0, s1 = slots[1]
    m2.blocks[b_s].mlp.w_down.weight.data[:, s0:s1] *= scale
    assert torch.equal(greedy_move(m2, x, *ans), greedy_move(m_fresh, x, *ans))


def test_whole_game_folds_and_moves_to_site_indices():
    items = [{"id": f"m{10_000_000 + g}-{p}"} for g in range(10) for p in range(3)]
    folds, n_g = whole_game_folds(GAMES["mines"], items, n_folds=5)
    assert n_g == 10 and len(folds) == 30
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    # Every game stays in exactly one fold
    for g in range(10):
        assert len(set(folds[3 * g : 3 * g + 3].tolist())) == 1

    # Non-cell cell -> t1 -> site_idx mapping
    ans = ([10, 20, 30], [1, 2], torch.tensor([[0, 1], [2, 3], [4, 5]]))
    t1_map = {10: 0, 20: 1, 30: 2}
    mv = torch.tensor([0, 1, 2, 5, -1])
    out = moves_to_site_indices(GAMES["mines"], ans, mv, "noncell", t1_map)
    assert out.tolist() == [0, 0, 1, 2, -1]


def test_mines_boom_referee_penalizes_mines_without_solver():
    from grow_16c2 import mines_sets_for_items, referee
    from pinwheel.qa import load_set

    items = load_set("mines-dev")[:1]
    st = GAMES["mines"].state(items[0])
    ms = mines_sets_for_items(items)
    mine_sq = next(iter(ms[0]))
    # Clicking a mine must be rejected by boom referee even under normal rule
    assert not bool(referee(GAMES["mines"], [st], torch.tensor([mine_sq]), "normal", mines_sets=ms)[0])
    # Clicking a non-mine unopened cell passes normal rule under boom referee
    non_mine_hidden = next(i for i, v in enumerate(st) if v < 0 and i not in ms[0])
    assert bool(referee(GAMES["mines"], [st], torch.tensor([non_mine_hidden]), "normal", mines_sets=ms)[0])


def test_compile_nonlin_ramps_matches_swiglu_formula():
    import torch.nn.functional as F
    from grow_16c2 import compile_nonlin_ramps

    torch.manual_seed(0)
    D, M, k_r = 32, 4, 4.0
    scale = D ** 0.5
    X = torch.randn(16, D, device="cuda")
    w_es = torch.randn(D, device="cuda")
    # Project X so e_val = X @ w_es == 1.0 (as on board cells)
    X = X - ((X @ w_es)[:, None] - 1.0) * w_es[None, :] / (w_es.norm() ** 2)
    w_m = torch.randn(D, device="cuda")
    W_g = torch.randn(M, D, device="cuda") * 0.2
    t_lo = torch.randn(M, device="cuda") * 0.2
    log_w = torch.zeros(M, device="cuda")
    alpha = torch.randn(M, device="cuda")
    bias0 = torch.tensor(0.4, device="cuda")

    gates, ups = compile_nonlin_ramps(W_g, t_lo, log_w, alpha, bias0, w_es, w_m, scale, k_r)
    assert gates.shape == (2 * M + 1, D) and ups.shape == (2 * M + 1, D)
    got = (F.silu(X @ gates.cuda().T) * (X @ ups.cuda().T)).sum(-1)

    e_val = X @ w_es
    m_val = X @ w_m
    z = (X / scale) @ W_g.T
    width = F.softplus(log_w) + 0.15
    rmp = (F.silu(k_r * (z - t_lo * e_val[:, None]))
           - F.silu(k_r * (z - (t_lo + width) * e_val[:, None]))) / (k_r * width[None, :])
    ref = (bias0 * e_val + (rmp * alpha[None, :]).sum(-1)) * m_val
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
