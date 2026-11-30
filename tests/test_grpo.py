import torch

from pinwheel.grpo import REWARDS, Curriculum, GRPOConfig, advantages, policy_loss, token_logprobs
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import pass_at_k, summarize_samples
from pinwheel.sft import answer_nll, collate, encode
from test_qa import tokenizer


def test_advantages_are_centred_per_group_and_zero_when_a_group_agrees():
    a = advantages([1.0, 0.0, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2], group=4)
    first, second = a[:4], a[4:]
    assert abs(first.sum()) < 1e-5 and abs(first.std(correction=0) - 1) < 1e-3
    assert torch.all(second == 0)  # every answer scored the same: no gradient
    assert torch.allclose(advantages([1.0, 0.0], 2, std=False), torch.tensor([0.5, -0.5]))


def test_rewards_and_the_flawed_recall_reward():
    item = {"answers": ["Denver Broncos"]}
    assert REWARDS["f1"]("Denver Broncos", item) == 1.0
    assert REWARDS["em"]("the Denver Broncos", item) == 1.0
    long = "The Denver Broncos won the game in 2016 at Levi's Stadium"
    assert REWARDS["recall"](long, item) == 1.0 and REWARDS["f1"](long, item) < 0.4
    sum_item = {"task": "mult", "answers": ["12"]}  # a reasoning item: solved or not
    assert REWARDS["em"]("3 * 4 = 12. Answer: 12", sum_item) == REWARDS["f1"]("Answer: 12", sum_item) == 1.0
    assert REWARDS["f1"]("Answer: 13", sum_item) == 0.0


def test_policy_loss_is_reinforce_on_fresh_samples_and_clips_stale_ones():
    cfg = GRPOConfig(beta=0.04, clip=0.2)
    logp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    rows = torch.tensor([0, 0, 1])  # answer 0 has two tokens, answer 1 one
    adv, n = torch.tensor([1.0, -2.0]), torch.tensor([2.0, 1.0])
    policy_loss(logp, logp.detach(), logp.detach(), adv, rows, n, cfg).backward()
    # ratio 1 and KL 0 at the start: the gradient is -advantage / answer length, per token.
    assert torch.allclose(logp.grad, torch.tensor([-0.5, -0.5, 2.0]))
    logp.grad = None
    old = logp.detach() - 0.5  # these tokens became much more likely since sampling: ratio e^0.5 > 1.2
    policy_loss(logp, old, logp.detach(), adv, rows, n, cfg).backward()
    assert logp.grad[0] == 0 and logp.grad[1] == 0  # positive advantage, ratio past 1 + clip: no more push
    assert logp.grad[2] != 0  # negative advantage: the unclipped term still applies


def test_token_logprobs_match_the_sft_answer_loss():
    tok = tokenizer()
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=2, n_head=2, n_kv_head=1, d_model=32, d_ff=64,
                    max_seq_len=64, emb_std=0.02, zero_init=False)
    model = GPT(cfg)
    items = [{"context": "The game.", "question": "Who?", "answers": ["Denver Broncos"]},
             {"context": "Santa Clara is near.", "question": "Where?", "answers": ["Santa Clara"]}]
    examples = encode(tok, items)
    x, y = collate(examples, [0, 1], tok.token_to_id("<|pad|>"), "cpu")
    logp, rows = token_logprobs(model, x, y)
    assert torch.allclose(-logp.sum(), answer_nll(model, x, y), rtol=1e-5)
    assert rows.tolist() == [r for r, (ids, start) in enumerate(examples) for _ in range(len(ids) - start)]


def test_pass_at_k_and_sample_summary():
    assert pass_at_k(4, 1, 1) == 0.25 and pass_at_k(4, 1, 4) == 1.0 and pass_at_k(4, 0, 2) == 0.0
    assert abs(pass_at_k(4, 2, 2) - (1 - 1 / 6)) < 1e-9
    rows = [{"subset": "", "em": [1, 0, 0, 0], "f1": [1.0, 0.5, 0.0, 0.0]},
            {"subset": "", "em": [0, 0, 0, 0], "f1": [0.2, 0.2, 0.2, 0.2]}]
    s = summarize_samples(rows)
    assert s["f1"] == 100 * (0.375 + 0.2) / 2 and s["same8"] == 50.0
    assert s["pass@1"] == 100 * 0.25 / 2 and s["best2_f1"] == 100 * (1.0 + 0.2) / 2 and "pass@8" not in s


def test_curriculum_draws_near_the_top_level_and_moves_up_once_it_is_mostly_solved():
    cfg = GRPOConfig(curriculum="track,mult,count", start="track:7,mult:5,count:5", window=4, promote=0.7)
    ladder = Curriculum(cfg, 0)
    items = ladder.draw(300)
    assert {it["task"] for it in items} == {"track", "mult", "count"}
    assert {it["subset"] for it in items if it["task"] == "track"} == {"track-05", "track-06", "track-07"}
    assert {it["subset"] for it in items if it["task"] == "count"} == {"count-3", "count-4", "count-5"}
    sizes = [tuple(map(int, it["subset"][5:].split("x"))) for it in items if it["task"] == "mult"]
    assert {max(s) for s in sizes} == {3, 4, 5} and (1, 5) in sizes and (5, 2) in sizes
    top = [it for it in items if it["subset"] == "track-07"][:4]
    low = [it for it in items if it["subset"] == "track-06"][:1]
    assert ladder.update(top[:3] + low, [[1, 1, 0, 1]] * 3 + [[1, 1, 1, 1]]) == []  # 3 groups at the top so far
    assert ladder.update(top[3:], [[1, 1, 1, 0]]) == ["track"] and ladder.top["track"] == 8
    assert ladder.solved()["track"] is None and ladder.top["count"] == 5
