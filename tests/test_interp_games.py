"""The per-game pieces in pinwheel.interp: token positions against the real tokenizer (skipped without it), labels
against the game engines, the 2048 symmetries against tiles.move, and the two ways of scoring Othello squares."""

import random
from pathlib import Path

import pytest
import torch

from pinwheel import cube, mines, othello, tiles
from pinwheel.interp import cube as icube
from pinwheel.interp import mines as imines
from pinwheel.interp import othello as ioth
from pinwheel.interp import tiles as itiles
from pinwheel.interp.common import prompts
from pinwheel.interp.hooks import capture
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import prompt_ids
from pinwheel.tokenizer import load_tokenizer

TOKENIZER = Path("data/tok8192/tokenizer.json")


@pytest.fixture(scope="module")
def tok():
    if not TOKENIZER.exists():
        pytest.skip("needs data/tok8192/tokenizer.json")
    return load_tokenizer(TOKENIZER)


def random_boards(n, seed=0, canonical=True):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        me, opp = othello.INIT_BLACK, othello.INIT_WHITE
        for _ in range(rng.randrange(4, 50)):
            sqs = othello.mask_to_sqs(othello.legal_moves(me, opp))
            if not sqs:
                break
            me, opp = othello.apply_move(me, opp, rng.choice(sqs))
            me, opp = opp, me
        if canonical:
            me, opp, _ = othello.canonical(me, opp)
        out.append((me, opp))
    return out


def item(me, opp):
    return {"id": "0-0", "context": othello.board_text(me, opp, show_legal=False), "question": "Move?",
            "answers": ["a1"]}


def test_othello_cells_sit_at_cell_pos(tok):
    bb = random_boards(50)
    x = prompts(tok, [item(*b) for b in bb])
    for row, (me, opp) in zip(x, bb):
        for s in range(64):
            want = "X" if me >> s & 1 else "O" if opp >> s & 1 else "+"
            assert tok.id_to_token(int(row[ioth.cell_pos(s)])).lstrip("Ġ") == want
    assert ioth.boards([item(*b) for b in bb]) == bb


def test_othello_cell_and_seal_labels_agree_with_the_engine():
    for me, opp in random_boards(200, seed=1, canonical=False):
        lm = othello.legal_moves(me, opp)
        empties = 0
        for s, adj, leg in ioth.cell_labels(me, opp):
            empties += 1
            assert bool(lm >> s & 1) == any(leg) and all(a or not g for a, g in zip(adj, leg))
        assert empties == 64 - bin(me | opp).count("1")
        for s, adj, seal in ioth.seal_labels(me, opp):
            r, c = divmod(s, 8)
            for k, (dr, dc) in enumerate(ioth.DIRS):
                if seal[k]:  # the run of opponent discs from s in direction k ends at an empty, legal cell
                    rr, cc = r + dr, c + dc
                    while opp >> (rr * 8 + cc) & 1:
                        rr, cc = rr + dr, cc + dc
                    assert lm >> (rr * 8 + cc) & 1 and adj[k]


def test_mines_cells_sit_at_cell_pos(tok):
    rng = random.Random(0)
    for _ in range(30):
        vis = [rng.choice([-1, -1, 0, 1, 2, 3]) for _ in range(81)]
        it = {"context": mines.board_text(vis), "question": mines.QUESTION, "answers": ["a1"]}
        ids = prompt_ids(tok, it["context"], it["question"])
        assert imines.visible(it) == vis
        for s in range(81):
            assert tok.id_to_token(ids[imines.cell_pos(s)]) == ("#" if vis[s] < 0 else str(vis[s]))


def test_cube_stickers_sit_at_pos(tok):
    for i in range(20):
        st = cube.random_state(random.Random(i))
        it = {"context": cube.state_text(st), "question": cube.QUESTION}
        ids = prompt_ids(tok, it["context"], it["question"])
        assert icube.state(it) == st
        assert all(tok.id_to_token(ids[icube.pos(k)]).lstrip("Ġ") == st[k] for k in range(54))
        for colours in (p for ps in icube.TARGETS.values() for p in ps):
            assert {st[k] for k in icube.where(st, colours)} == colours


def random_tiles(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        b = tiles.spawn(tiles.spawn(0, rng), rng)
        for _ in range(rng.randrange(0, 60)):
            legal = tiles.legal_moves(b)
            if not legal:
                break
            b = tiles.spawn(tiles.move(b, rng.choice(legal))[0], rng)
        out.append(b)
    return out


def test_tiles_symmetries_commute_with_moves():
    for b in random_tiles(100):
        for s in itiles.SYMS:
            for m in tiles.MOVES:
                assert itiles.turn_board(tiles.move(b, m)[0], s) == tiles.move(itiles.turn_board(b, s),
                                                                               itiles.turn_move(m, s))[0]
    assert len({itiles.turn_board(0x1234_5678_9ABC_DEF1, s) for s in itiles.SYMS}) == 8


def test_tiles_layout_finds_each_blocks_cells(tok):
    bs = [b for b in random_tiles(200, seed=1) if len(tiles.legal_moves(b)) == 4][:10]
    items = [{"context": tiles.lookahead_text(b), "question": tiles.QUESTION} for b in bs]
    by_len = {}
    for it in items:
        by_len.setdefault(len(prompt_ids(tok, it["context"], it["question"])), []).append(it)
    for group in by_len.values():
        x, blocks = itiles.layout(tok, group)
        for j, it in enumerate(group):
            for k, m in enumerate(tiles.MOVES):
                after = tiles.move(int(bs[items.index(it)]), m)[0]
                cells = [tok.id_to_token(int(x[j, p])).lstrip("Ġ") for p in blocks[k]["cells"]]
                assert "".join(cells) == tiles.board_text(after).replace(" ", "").replace("\n", "")


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, d_model=32, d_ff=48, max_seq_len=24,
                         qk_norm=True)).eval()


def test_the_two_othello_square_scores_agree():
    pytest.importorskip("nnsight")
    from pinwheel.patching import Patcher

    m = tiny()
    x = torch.randint(64, (3, 12))
    cols, rows = list(range(8)), list(range(20, 28))
    a = ioth.square_lp(m, x, cols, rows)
    b = ioth.square_logprobs(Patcher(m), x, cols, rows)
    assert torch.allclose(a, b, atol=1e-5)


def test_mines_cell_logp_and_its_neurons():
    m = tiny()
    x = torch.randint(64, (2, 12))
    rows, cols = list(range(9)), list(range(30, 39))
    lp = imines.cell_logp(m, x, rows, cols)
    lp2, h1, h2 = imines.cell_logp(m, x, rows, cols, hooks_layer=1)
    assert torch.equal(lp, lp2) and h1.shape == (2, 48) and h2.shape == (2, 9, 48)
    with capture(m, "neurons", [1]) as got:
        m(x)
    assert torch.allclose(h1, got[1][0][:, -1])
    letter = torch.log_softmax(m(x)[:, -1], -1)[:, rows]
    assert torch.allclose(lp.view(2, 9, 9).logsumexp(2), letter + torch.log_softmax(
        m(torch.cat([x.repeat_interleave(9, 0), torch.tensor(rows).repeat(2)[:, None]], 1))[:, -1], -1)[:, cols]
        .logsumexp(1).view(2, 9), atol=1e-5)
