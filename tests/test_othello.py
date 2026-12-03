"""Tests for pinwheel.othello: bitboard rules vs pure-Python reference, exact solver, determinism, and tok8192."""

import random
from pathlib import Path

from pinwheel import othello
from pinwheel.qa import answer_ids, prompt_ids
from pinwheel.tokenizer import load_tokenizer


def _ref_flips(me: int, opp: int, sq: int) -> int:
    """Independent 2D-loop reference implementation of Othello flips."""
    if (me | opp) & (1 << sq):
        return 0
    r0, c0 = divmod(sq, 8)
    total = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r, c = r0 + dr, c0 + dc
            cand = 0
            while 0 <= r < 8 and 0 <= c < 8 and (opp & (1 << (r * 8 + c))):
                cand |= 1 << (r * 8 + c)
                r += dr
                c += dc
            if cand and 0 <= r < 8 and 0 <= c < 8 and (me & (1 << (r * 8 + c))):
                total |= cand
    return total


def _ref_legal(me: int, opp: int) -> int:
    mask = 0
    for sq in range(64):
        if _ref_flips(me, opp, sq):
            mask |= 1 << sq
    return mask


def _ref_exact(me: int, opp: int, passed: bool = False) -> int:
    """Independent brute-force minimax for exact endgame disc difference."""
    lm = _ref_legal(me, opp)
    if lm == 0:
        if passed:
            return me.bit_count() - opp.bit_count()
        return -_ref_exact(opp, me, True)
    best = -100
    for sq in othello.mask_to_sqs(lm):
        fl = _ref_flips(me, opp, sq)
        sc = -_ref_exact(opp ^ fl, me | (1 << sq) | fl, False)
        if sc > best:
            best = sc
    return best


def test_symmetries_match_coordinates_and_keep_rules():
    def ref(sq, t):
        r, c = divmod(sq, 8)
        if t & 4:
            r, c = c, r
        if t & 1:
            c = 7 - c
        if t & 2:
            r = 7 - r
        return r * 8 + c

    for t in range(8):
        assert list(othello.SYM_SQ[t]) == [ref(sq, t) for sq in range(64)]
        assert all(othello.SYM_INV_SQ[t][othello.SYM_SQ[t][sq]] == sq for sq in range(64))
    keep_start = [t for t in range(8)
                  if (othello.transform(othello.INIT_BLACK, t), othello.transform(othello.INIT_WHITE, t))
                  == (othello.INIT_BLACK, othello.INIT_WHITE)]
    assert keep_start == list(othello.START_SYMS)

    rng = random.Random(3)
    g = othello.OthelloGame()
    while not g.done:
        me, opp = g.current_boards()
        c_me, c_opp, ct = othello.canonical(me, opp)
        for t in range(8):
            a, b = othello.transform(me, t), othello.transform(opp, t)
            assert othello.legal_moves(a, b) == othello.transform(othello.legal_moves(me, opp), t)
            assert othello.canonical(a, b)[:2] == (c_me, c_opp)
        assert (othello.transform(me, ct), othello.transform(opp, ct)) == (c_me, c_opp)
        g.step(othello.random_move(me, opp, rng))


def test_initial_position_and_notation():
    g = othello.OthelloGame()
    me, opp = g.current_boards()
    assert g.score() == (2, 2)
    legal = sorted(othello.sq_name(sq) for sq in othello.mask_to_sqs(othello.legal_moves(me, opp)))
    assert legal == ["c4", "d3", "e6", "f5"]
    for sq in range(64):
        name = othello.sq_name(sq)
        assert othello.parse_move(name) == sq
        assert othello.parse_move(f" {name.upper()}\n") == sq
    assert othello.parse_move("i1") is None
    assert othello.parse_move("a9") is None
    assert othello.parse_move("pass") is None


def test_bitboard_matches_reference_over_random_games():
    rng = random.Random(42)
    for _ in range(100):
        g = othello.OthelloGame()
        while not g.done:
            me, opp = g.current_boards()
            assert (me & opp) == 0
            lm = othello.legal_moves(me, opp)
            assert lm == _ref_legal(me, opp)
            for sq in range(64):
                assert othello.flips(me, opp, sq) == _ref_flips(me, opp, sq)
            sq = rng.choice(othello.mask_to_sqs(lm))
            assert g.step(sq)
        # At game over neither side has a legal move
        assert othello.legal_moves(g.black, g.white) == 0
        assert othello.legal_moves(g.white, g.black) == 0


def test_pass_handling():
    # Construct a board where black has no moves, white does:
    # row 0: W B + + ... -> white can play c1 (sq=2), black has no moves
    black = 1 << 1
    white = 1 << 0
    g = othello.OthelloGame(black=black, white=white, turn=0)
    assert not g.done
    assert g.turn == 1  # automatically passed to white
    assert othello.mask_to_sqs(g.legal_mask()) == [2]
    assert g.step(2)
    assert g.done
    assert g.score() == (0, 3)
    assert g.winner() == -1


def test_exact_endgame_solver_matches_bruteforce():
    rng = random.Random(123)
    eng = othello.OthelloEngine()
    checked = 0
    for _ in range(40):
        g = othello.OthelloGame()
        while not g.done:
            me, opp = g.current_boards()
            emp = othello.empties_count(me, opp)
            if 2 <= emp <= 6:
                best_sq, best_sc, is_exact, all_scores = eng.best_move(
                    me, opp, depth=6, exact_empties=10, all_scores=True
                )
                assert is_exact
                ref_sc = _ref_exact(me, opp)
                assert best_sc == ref_sc
                assert all_scores[best_sq] == ref_sc
                # Verify deterministic lex tie-break
                best_candidates = [s for s, v in all_scores.items() if v == ref_sc]
                expected_sq = min(best_candidates, key=othello.sq_name)
                assert best_sq == expected_sq
                # Verify best_move without all_scores returns identical move & score
                sq2, sc2, ex2, _ = eng.best_move(me, opp, depth=6, exact_empties=10, all_scores=False)
                assert (sq2, sc2, ex2) == (best_sq, best_sc, True)
                checked += 1
                break
            g.step(othello.random_move(me, opp, rng))
    assert checked >= 20


def test_engine_determinism_order_independence():
    rng = random.Random(7)
    eng = othello.OthelloEngine()
    positions = []
    g = othello.OthelloGame()
    for _ in range(25):
        if g.done:
            break
        positions.append(g.current_boards())
        g.step(othello.random_move(*g.current_boards(), rng))

    forward = [eng.best_move(me, opp, depth=4, exact_empties=8)[:2] for me, opp in positions]
    backward = [eng.best_move(me, opp, depth=4, exact_empties=8)[:2] for me, opp in reversed(positions)]
    assert forward == list(reversed(backward))


def test_board_text_and_tok8192_invariants():
    tok_path = Path("data/tok8192/tokenizer.json")
    if not tok_path.exists():
        return
    tok = load_tokenizer(tok_path)

    rng = random.Random(99)
    for show_legal in (True, False):
        lengths = set()
        g = othello.OthelloGame()
        for _ in range(30):
            if g.done:
                break
            me, opp = g.current_boards()
            txt = othello.board_text(me, opp, show_legal=show_legal)
            rows = txt.splitlines()[2:]
            assert len(rows) == 8
            for r_i, line in enumerate(rows):
                assert line.startswith(f"{r_i + 1}:")
                cells = line[2:]
                assert len(cells) == 8
                # Strictly 1 token per cell
                assert len(tok.encode(cells).ids) == 8
                if not show_legal:
                    assert "*" not in cells
            pids = prompt_ids(tok, txt, othello.QUESTION)
            lengths.add(len(pids))
            g.step(othello.random_move(me, opp, rng))
        # Every board state produces the exact same prompt token count
        assert len(lengths) == 1

    # Every coordinate answer is strictly 2 tokens + <|end|> = 3 tokens
    for sq in range(64):
        aids = answer_ids(tok, othello.sq_name(sq))
        assert len(aids) == 3


def test_paired_data_generation_and_compare(tmp_path):
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import othello_data
    import othello_eval

    lines, phases = othello_data._gen_chunk((0, 4, 0, 4, 8, "mixed", ("marked", "raw", "canon")))
    m_lines, r_lines, c_lines = lines["marked"], lines["raw"], lines["canon"]
    assert len(m_lines) == len(r_lines) == len(c_lines) and len(m_lines) > 50
    assert sum(phases.values()) == len(m_lines)
    eng = othello.OthelloEngine()
    for ml, rl, cl in zip(m_lines, r_lines, c_lines):
        mi, ri, ci = json.loads(ml), json.loads(rl), json.loads(cl)
        assert mi["id"] == ri["id"] == ci["id"]
        assert mi["subset"] == ri["subset"] == ci["subset"]
        assert mi["answers"] == ri["answers"]
        assert "*" in mi["context"]
        assert "*" not in ri["context"]
        assert mi["context"].replace("*", "+") == ri["context"]
        # The canonical board is the raw board turned, labelled by the teacher in that orientation
        me, opp = othello_eval._parse_board(ri["context"])
        c_me, c_opp, _ = othello.canonical(me, opp)
        assert othello_eval._parse_board(ci["context"]) == (c_me, c_opp)
        assert ci["answers"] == [othello.sq_name(eng.best_move(c_me, c_opp, depth=4, exact_empties=8)[0])]

    # Smoke-test compare_reports direction (B - A)
    fa = tmp_path / "a.json"
    fb = tmp_path / "b.json"
    fa.write_text(json.dumps({"ladder": {"random": {"games": [{"won": False, "score": 0.0}] * 10}}}))
    fb.write_text(json.dumps({"ladder": {"random": {"games": [{"won": True, "score": 1.0}] * 10}}}))
    othello_eval.compare_reports(str(fa), str(fb))



def _eval_module():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import othello_eval

    return othello_eval


def test_eval_openings_are_distinct_and_unseen():
    othello_eval = _eval_module()
    openings = othello_eval.make_openings(30, 8, set())
    positions = []
    for moves in openings:
        g = othello.OthelloGame()
        for name in moves:
            assert g.step(othello.NAME_TO_SQ[name])
        positions.append(g.current_boards())
    assert len(set(positions)) == 30
    # A position listed as seen in training is never used as an opening
    seen = {othello_eval.board_key(*positions[0])}  # also excludes every orientation of it
    again = othello_eval.make_openings(30, 8, seen)
    assert openings[0] not in again and again[0] == openings[1]


def test_masked_decoding_picks_highest_joint_logprob_legal_move():
    import torch

    from pinwheel.model import GPT, GPTConfig

    tok_path = Path("data/tok8192/tokenizer.json")
    if not tok_path.exists():
        return
    tok = load_tokenizer(tok_path)
    othello_eval = _eval_module()
    torch.manual_seed(0)
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_kv_head=1, d_model=64, d_ff=128, max_seq_len=256)).eval()

    rng = random.Random(5)
    boards = []
    g = othello.OthelloGame()
    while len(boards) < 6 and not g.done:
        boards.append(g.current_boards())
        g.step(othello.random_move(*g.current_boards(), rng))
    for show_legal in (True, False):
        picks = othello_eval.model_player(model, tok, show_legal, "masked", batch_size=4)(boards)
        for (me, opp), sq in zip(boards, picks):
            prompt = prompt_ids(tok, othello.board_text(me, opp, show_legal=show_legal), othello.QUESTION)

            def joint(s):
                ids = prompt + answer_ids(tok, othello.sq_name(s))[:2]
                with torch.no_grad():
                    lp = torch.log_softmax(model(torch.tensor([ids])).float()[0], -1)
                return float(lp[len(prompt) - 1, ids[-2]] + lp[len(prompt), ids[-1]])

            legal = othello.mask_to_sqs(othello.legal_moves(me, opp))
            assert sq in legal
            assert joint(sq) >= max(joint(s) for s in legal) - 1e-4


def test_symmetric_and_canonical_players_return_legal_moves():
    import torch

    from pinwheel.model import GPT, GPTConfig

    tok_path = Path("data/tok8192/tokenizer.json")
    if not tok_path.exists():
        return
    tok = load_tokenizer(tok_path)
    othello_eval = _eval_module()
    torch.manual_seed(1)
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_kv_head=1, d_model=64, d_ff=128, max_seq_len=256)).eval()
    rng = random.Random(8)
    boards = []
    g = othello.OthelloGame()
    while len(boards) < 8 and not g.done:
        boards.append(g.current_boards())
        g.step(othello.random_move(*g.current_boards(), rng))
    for kw in ({"sym": True}, {"canon": True}):
        for (me, opp), sq in zip(boards, othello_eval.model_player(model, tok, False, "masked", 4, **kw)(boards)):
            assert othello.legal_moves(me, opp) >> sq & 1
