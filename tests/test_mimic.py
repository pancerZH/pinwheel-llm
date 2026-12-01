import torch

from pinwheel.mimic import mimic_loss, targets
from pinwheel.model import GPT, GPTConfig

TINY = GPTConfig(vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128, max_seq_len=32)


def test_targets():
    x = torch.tensor([[5, 7, 5, 9, 7]])
    assoc, has, prev, has_prev = targets(x)
    assert has.tolist() == [[False, False, True, False, True]]
    assert assoc[0, 2].tolist() == [1, 0, 0, 0, 0] and assoc[0, 4].tolist() == [0, 1, 0, 0, 0]
    assert prev[0, 3].tolist() == [0, 0, 1, 0, 0] and not has_prev[0, 0]


def test_mimicking_teaches_both_heads():
    torch.manual_seed(0)
    model = GPT(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        x = torch.randint(8, (16, 24))
        loss, mass = mimic_loss(model, x)
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert mass[0] > 0.5 and mass[1] > 0.9, mass  # evenly over earlier copies is hard with RoPE; M2 itself reaches 0.58


def test_qk_only_mimicking_leaves_the_outputs_alone():
    torch.manual_seed(0)
    model = GPT(TINY)
    from pinwheel.mimic import QK
    before = {k: w.clone() for k, w in model.state_dict().items()}
    params = [p for k, p in model.named_parameters() if any(q in k for q in QK)]
    opt = torch.optim.AdamW(params, lr=3e-3)
    for _ in range(20):
        loss, _ = mimic_loss(model, torch.randint(8, (8, 16)), layers=1)
        loss.backward()
        opt.step()
        opt.zero_grad()
    after = model.state_dict()
    assert all(torch.equal(after[k], before[k]) for k in after if not any(q in k for q in QK))
    assert not torch.equal(after["blocks.0.attn.wq.weight"], before["blocks.0.attn.wq.weight"])


def test_random_target_control():
    from pinwheel.mimic import random_target
    t, has = random_target(torch.zeros(4, 6, dtype=torch.long))
    assert torch.equal(t.sum(-1)[:, 1:], torch.ones(4, 5)) and not has[:, 0].any()
    assert (t.triu() == 0).all()  # only earlier positions
