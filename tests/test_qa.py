import sys
from pathlib import Path

import numpy as np
import torch

from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids, f1, greedy_answers, normalize, prompt_ids, score
from pinwheel.sft import answer_nll, collate, encode, epoch_batches
from pinwheel.tokenizer import train_tokenizer

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from qa_data import kind, swap  # noqa: E402

CORPUS = ["The Denver Broncos won the game in 2016 at Levi's Stadium, near Santa Clara. Who won? 42 people."] * 50


def tokenizer():
    return train_tokenizer(CORPUS, vocab_size=300)


def test_normalize_and_f1_follow_the_squad_script():
    assert normalize("The  Denver Broncos!") == "denver broncos"
    assert score("the Broncos", ["Denver Broncos", "Broncos"]) == (1.0, 1.0)
    assert f1("Denver", "Denver Broncos") == 2 * (1 * 0.5) / (1 + 0.5)
    assert f1("", "a") == 1.0  # both empty after normalization
    assert score("Panthers", ["Broncos"]) == (0.0, 0.0)


def test_the_loss_covers_the_answer_and_end_only():
    tok = tokenizer()
    items = [{"context": "The Denver Broncos won.", "question": "Who won?", "answers": ["Denver Broncos"]},
             {"context": "Santa Clara.", "question": "Where?", "answers": ["Santa Clara"]}]
    examples = encode(tok, items)
    ids, start = examples[0]
    ids = ids.tolist()  # encode packs the examples into an int16 array
    assert ids[start:] == answer_ids(tok, "Denver Broncos")
    assert ids[:start] == prompt_ids(tok, items[0]["context"], items[0]["question"])
    # The answer is cut into the same tokens as inside the passage.
    assert tok.decode(answer_ids(tok, "Denver Broncos")[:-1]) == " Denver Broncos"
    pad = tok.token_to_id("<|pad|>")
    x, y = collate(examples, [0, 1], pad, "cpu")
    for r, (ids, start) in enumerate(examples):
        ids = ids.tolist()
        kept = (y[r] != -100).nonzero().squeeze(1).tolist()
        assert kept == list(range(start - 1, len(ids) - 1))
        assert y[r, kept].tolist() == ids[start:]
        assert x[r, : len(ids) - 1].tolist() == ids[:-1]
    assert (x[1, len(examples[1][0]) - 1 :] == pad).all()


def test_epoch_batches_use_every_example_once():
    examples = [([0] * n, 1) for n in np.random.default_rng(0).integers(2, 50, size=203)]
    batches = epoch_batches(examples, 16, np.random.default_rng(1), window=4)
    assert sorted(i for b in batches for i in b) == list(range(203))
    assert all(len(b) <= 16 for b in batches)


def test_greedy_answers_match_one_prompt_at_a_time():
    tok = tokenizer()
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=2, n_head=2, n_kv_head=1, d_model=32, d_ff=64,
                    max_seq_len=64, emb_std=0.02, zero_init=False)
    model = GPT(cfg).eval()
    prompts = [prompt_ids(tok, c, q) for c, q in [("The game.", "Who?"), ("Santa Clara.", "Where?"),
                                                  ("The game!", "Who?"), ("42 people.", "How many?")]]
    together = greedy_answers(model, tok, prompts, batch_size=2, max_new_tokens=6)
    alone = [greedy_answers(model, tok, [p], max_new_tokens=6)[0] for p in prompts]
    assert together == alone


def test_swap_moves_the_answer_and_keeps_its_kind():
    assert [kind(a) for a in ["2016", "1,200", "Denver Broncos", "the game", "Super Bowl 50"]] == \
        ["year", "number", "name", None, None]
    items = [
        {"id": "a", "title": "T1", "context": "The Denver Broncos won in 2016.", "question": "Who won?",
         "answers": ["Denver Broncos", "Denver Broncos"]},
        {"id": "b", "title": "T1", "context": "Carolina Panthers lost.", "question": "Who lost?",
         "answers": ["Carolina Panthers"]},
        {"id": "c", "title": "T2", "context": "It was 1999.", "question": "When?", "answers": ["1999"]},
        {"id": "d", "title": "T3", "context": "It was 2001.", "question": "When?", "answers": ["2001"]},
        {"id": "e", "title": "T3", "context": "They won.", "question": "Who won?", "answers": ["the team"]},
    ]
    out = {it["id"]: it for it in swap(items)}
    assert set(out) == {"a-swap", "b-swap", "c-swap", "d-swap"}
    a = out["a-swap"]
    assert a["answers"] == ["Carolina Panthers"]  # the same article's name comes first
    assert a["context"] == "The Carolina Panthers won in 2016." and a["subset"] == "name"
    assert a["orig_answers"] == ["Denver Broncos", "Denver Broncos"]
    assert out["c-swap"]["answers"] == ["2001"] and out["c-swap"]["context"] == "It was 2001."


def test_answer_nll_equals_the_full_loss_on_the_answer_tokens():
    tok = tokenizer()
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=2, n_head=2, n_kv_head=1, d_model=32, d_ff=64,
                    max_seq_len=64, emb_std=0.02, zero_init=False)
    model = GPT(cfg)
    items = [{"context": "The game.", "question": "Who?", "answers": ["Denver Broncos"]},
             {"context": "Santa Clara is near.", "question": "Where?", "answers": ["Santa Clara"]}]
    x, y = collate(encode(tok, items), [0, 1], tok.token_to_id("<|pad|>"), "cpu")
    full = model(x, y, reduction="none").sum()  # ignored targets add 0
    assert torch.allclose(answer_nll(model, x, y), full, rtol=1e-5)
