from dataclasses import asdict, replace

import pytest
import torch

from pinwheel.model import GPT, GPTConfig
from tests.test_model import TINY
import json
import random

import numpy as np

from pinwheel.train import (distill_loss, load_teacher, load_weights, prefix_lm_rows, rng_state, set_rng_state,
                            tail_averages, trim_logs, update_averages)


def test_tail_averages_parses_ema_decays_and_uniform():
    assert tail_averages("") == {}
    assert tail_averages("0.99, uniform") == {"ema0.99": 0.99, "uniform": None}


def test_update_averages_keeps_an_ema_and_a_plain_mean():
    steps = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 6.0]), torch.tensor([5.0, 4.0])]
    params = [torch.zeros(2), torch.zeros(1)]
    averages = {name: (decay, [torch.empty_like(p) for p in params])
                for name, decay in tail_averages("0.9,uniform").items()}
    ema = None
    for n, w in enumerate(steps, start=1):
        params[0].copy_(w)
        params[1].fill_(n)
        update_averages(averages, params, n)
        ema = w.clone() if ema is None else 0.9 * ema + 0.1 * w
    assert torch.allclose(averages["ema0.9"][1][0], ema)
    assert torch.allclose(averages["uniform"][1][0], torch.stack(steps).mean(0))
    assert torch.allclose(averages["uniform"][1][1], torch.tensor([2.0]))  # mean of 1, 2, 3


def test_load_weights_turns_a_plain_model_into_a_looped_one(tmp_path):
    cfg = GPTConfig(vocab_size=64, n_layer=4, n_head=2, n_kv_head=1, d_model=16, d_ff=32, max_seq_len=8)
    plain = GPT(cfg)
    torch.save({"model": plain.state_dict()}, tmp_path / "plain.pt")
    looped = GPT(replace(cfg, n_loop=2))
    assert load_weights(looped, tmp_path / "plain.pt") == ["loop_emb"]
    assert torch.equal(looped.blocks[2].attn.wq.weight, plain.blocks[2].attn.wq.weight)
    assert torch.count_nonzero(looped.loop_emb) == 0
    idx = torch.randint(0, 64, (1, 8))
    looped_once = looped(idx, idx, n_loop=1)  # one pass is the plain model again
    assert torch.allclose(looped_once, plain(idx, idx))
    with pytest.raises(ValueError):
        load_weights(GPT(replace(cfg, n_layer=3)), tmp_path / "plain.pt")


def test_rng_state_round_trip_continues_the_data_order():
    loop_rng = random.Random(0)
    np.random.seed(0)
    np.random.randint(0, 100, size=5)
    saved = rng_state(loop_rng) if torch.cuda.is_available() else None
    if saved is None:  # rng_state saves the CUDA generator too
        pytest.skip("needs CUDA")
    expected = np.random.randint(0, 10**9, size=8), loop_rng.random(), torch.rand(3)
    np.random.seed(123)
    set_rng_state(saved, loop_rng)
    got = np.random.randint(0, 10**9, size=8), loop_rng.random(), torch.rand(3)
    assert (got[0] == expected[0]).all() and got[1] == expected[1] and torch.equal(got[2], expected[2])


def test_trim_logs_keeps_what_came_before_the_checkpoint(tmp_path):
    lines = [{"step": 0, "val_bpb": 3.4}, {"step": 0, "loss": 9.0}, {"step": 100, "val_bpb": 1.9},
             {"step": 100, "loss": 2.0}, {"step": 110, "loss": 1.9}, {"step": 200, "val_bpb": 1.6}]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    (tmp_path / "samples.md").write_text("## step 100\n\n- a\n\n## step 200\n\n- b\n\n")
    trim_logs(tmp_path, 100)
    kept = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert kept == lines[:3]  # the eval at step 100 ran before the checkpoint; step 100's training after it
    assert (tmp_path / "samples.md").read_text() == "## step 100\n\n- a\n\n"


def test_distill_loss_is_the_cross_entropy_and_the_kl_to_the_teacher():
    torch.manual_seed(0)
    student, teacher = torch.randn(2, 5, 7), torch.randn(2, 5, 7)
    targets = torch.randint(0, 7, (2, 5))
    ce, kd = distill_loss(student, teacher, targets)
    assert torch.allclose(ce, torch.nn.functional.cross_entropy(student.view(-1, 7), targets.view(-1)))
    p = torch.distributions.Categorical(logits=teacher.view(-1, 7))
    q = torch.distributions.Categorical(logits=student.view(-1, 7))
    assert torch.allclose(kd, torch.distributions.kl_divergence(p, q).mean())
    assert distill_loss(teacher, teacher, targets)[1].abs() < 1e-6  # nothing to learn from an identical teacher
    # temperature: the KL of the softened distributions, times temp^2
    p2, q2 = (torch.distributions.Categorical(logits=z.view(-1, 7) / 2) for z in (teacher, student))
    assert torch.allclose(distill_loss(student, teacher, targets, temp=2)[1], 4 * torch.distributions.kl_divergence(p2, q2).mean())


def test_distill_loss_over_the_teachers_top_k():
    torch.manual_seed(0)
    student, teacher = torch.randn(2, 5, 7), torch.randn(2, 5, 7)
    targets = torch.randint(0, 7, (2, 5))
    assert torch.allclose(distill_loss(student, teacher, targets, topk=7)[1], distill_loss(student, teacher, targets)[1])
    # top-1: the teacher's argmax becomes a hard label for the student
    best = teacher.argmax(-1)
    hard = torch.nn.functional.cross_entropy(student.view(-1, 7), best.view(-1))
    assert torch.allclose(distill_loss(student, teacher, targets, topk=1)[1], hard)


def test_load_teacher_rebuilds_a_frozen_model_from_its_checkpoint(tmp_path):
    cfg = GPTConfig(vocab_size=64, n_layer=2, n_head=2, n_kv_head=1, d_model=16, d_ff=32, max_seq_len=8)
    model = GPT(cfg)
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg)}, tmp_path / "t.pt")
    teacher = load_teacher(tmp_path / "t.pt", 64, "cpu")
    idx = torch.randint(0, 64, (1, 8))
    assert torch.equal(teacher(idx), model(idx))
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    with pytest.raises(ValueError):
        load_teacher(tmp_path / "t.pt", 128, "cpu")


def test_prefix_lm_rows_scores_only_what_the_prefix_does_not_show():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (4, 17))
    x, y = x[:, :-1], x[:, 1:]
    p, masked = prefix_lm_rows(y, random.Random(0))
    assert ((1 <= p) & (p < 16)).all()
    for r, n in enumerate(p.tolist()):
        assert (masked[r, : n - 1] == -100).all() and (masked[r, n - 1 :] == y[r, n - 1 :]).all()
        seen = x.clone()
        seen[r, n - 1] = (x[r, n - 1] + 1) % TINY.vocab_size  # the last prefix token: seen by the whole prefix
        moved = model(seen, prefix=p)[r] - model(x, prefix=p)[r]
        assert n == 1 or moved[0].abs().max() > 0
        if n < 16:
            after = x.clone()
            after[r, n] = (x[r, n] + 1) % TINY.vocab_size  # the first scored target: no scored position sees it first
            torch.testing.assert_close(model(after, prefix=p)[r, :n], model(x, prefix=p)[r, :n])
