import torch

from pinwheel.model import GPT, GPTConfig
from pinwheel.sft import init_weights

TINY = GPTConfig(vocab_size=512, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128, max_seq_len=64)


def pretrained():
    torch.manual_seed(1)
    state = GPT(TINY).state_dict()
    return {k: torch.randn_like(w) for k, w in state.items()}  # nonzero everywhere, unlike a fresh init


def test_init_weights_shuffle_permute_and_keep():
    state = pretrained()
    torch.manual_seed(0)
    shuffled, permuted, kept = GPT(TINY), GPT(TINY), GPT(TINY)
    fresh = {k: w.clone() for k, w in kept.state_dict().items()}
    init_weights(shuffled, state, "shuffle", seed=0)
    init_weights(permuted, state, "permute", seed=0)
    init_weights(kept, state, "keep:attn,emb", seed=0)
    for k, w in state.items():
        s, p, c = shuffled.state_dict()[k], permuted.state_dict()[k], kept.state_dict()[k]
        assert torch.equal(s.flatten().sort().values, w.flatten().sort().values) and not torch.equal(s, w)
        if w.dim() == 2:
            assert torch.allclose(torch.linalg.svdvals(p), torch.linalg.svdvals(w), atol=1e-4)
        attn_or_emb = ".attn." in k or ".attn_norm." in k or k in ("tok_emb.weight", "norm.weight")
        assert torch.equal(c, w if attn_or_emb else fresh[k]), k


def test_init_weights_ablate_heads():
    state = pretrained()
    model = GPT(TINY)
    init_weights(model, state, "ablate:1.2", seed=0)
    sd, hd = model.state_dict(), TINY.d_model // TINY.n_head
    rows = slice(2 * hd, 3 * hd)
    assert not torch.equal(sd["blocks.1.attn.wq.weight"][rows], state["blocks.1.attn.wq.weight"][rows])
    assert sd["blocks.1.attn.wo.weight"][:, rows].abs().sum() == 0
    assert torch.equal(sd["blocks.1.attn.wq.weight"][:rows.start], state["blocks.1.attn.wq.weight"][:rows.start])
    assert torch.equal(sd["blocks.0.attn.wq.weight"], state["blocks.0.attn.wq.weight"])


def test_collate_weights_and_decision_only():
    from pinwheel.sft import collate, target_weights
    examples = [([1, 2, 3, 10, 11, 12, 99], 3)]  # prompt 1 2 3; answer 10 11 12 (12 = the move), then <|end|> 99
    x, y = collate(examples, [0], pad=0, device="cpu")
    assert y[0].tolist() == [-100, -100, 10, 11, 12, 99]
    assert target_weights(examples, [0], y, 5.0)[0].tolist() == [0, 0, 1, 1, 5, 1]
    x, y = collate(examples, [0], pad=0, device="cpu", decision_only=True)
    assert y[0].tolist() == [-100, -100, -100, -100, 12, 99]
    assert target_weights(examples, [0], y, 1.0)[0].tolist() == [0, 0, 0, 0, 1, 1]


def test_move_choice_loss_is_a_softmax_over_the_choices_only():
    from pinwheel.sft import answer_loss, answer_nll, collate
    torch.manual_seed(0)
    model = GPT(TINY)
    with torch.no_grad():
        model.tok_emb.weight.normal_()
    examples = [([1, 2, 3, 10, 11, 12, 99], 3), ([4, 5, 13, 99], 2)]  # moves 12 and 13, then <|end|> 99
    choices = torch.tensor([12, 13, 14, 15])
    x, y = collate(examples, [0, 1], pad=0, device="cpu", decision_only=True)
    h = model.hidden(x)
    want = sum(torch.nn.functional.cross_entropy(h[r, t] @ model.tok_emb.weight[choices].T, torch.tensor(c))
               for r, t, c in [(0, 4, 0), (1, 1, 1)])
    assert torch.allclose(answer_nll(model, x, y, choices=choices), want, atol=1e-5)
    total, n = answer_loss(model, examples, [0, 1], 2, 0, "cpu", choices=choices)
    assert n == 2 and torch.allclose(total, want, atol=1e-5)


def test_gradnorm_step_sum_preserving_and_no_jensen_lockin():
    from pinwheel.sft import gradnorm_step

    # Reproduces the 9d-gn-b-s0 late-stage state where mines is pinned at 0.1 while cube's equilibrium is ~0.265.
    # Previously, unnormalized targets (sum > sum(G) by Jensen for alpha > 1) + sign updates gave both tiles and cube
    # sign=-1, permanently trapping cube at min_w=0.1.
    w = [1.20, 0.10, 0.10]
    u = [0.375, 0.064, 0.327]
    r = [0.403, 0.05, 0.05]
    for _ in range(600):
        g = [wi * ui for wi, ui in zip(w, u)]
        w = gradnorm_step(w, g, r, gn_sum=1.4, alpha=1.5, lr=0.02, min_w=0.1)
        assert abs(sum(w) - 1.4) < 1e-9
        assert all(wi >= 0.1 - 1e-12 for wi in w)
    # Free tasks (0 and 1) must converge to G_0 / G_1 == (r_0 / r_1)^1.5 with task 2 pinned at 0.1.
    assert abs(w[2] - 0.1) < 1e-9
    ratio_g = (w[0] * u[0]) / (w[1] * u[1])
    want_ratio = (r[0] / r[1]) ** 1.5
    assert abs(ratio_g - want_ratio) / want_ratio < 1e-4

    # Edge cases: min_w > gn_sum / n clamps cleanly; zero norms are a no-op.
    w_clamped = gradnorm_step([0.5, 0.5], [1.0, 0.1], [1.0, 0.1], gn_sum=1.0, alpha=1.0, lr=0.05, min_w=0.8)
    assert all(abs(wi - 0.5) < 1e-9 for wi in w_clamped)
    assert gradnorm_step([0.7, 0.3], [0.0, 0.0], [1.0, 1.0], gn_sum=1.0, alpha=1.0, lr=0.05, min_w=0.1) == [0.7, 0.3]


def test_project_conflict_removes_only_the_opposing_component():
    from pinwheel.sft import project_conflict

    a, b = torch.nn.Parameter(torch.zeros(2, 2)), torch.nn.Parameter(torch.zeros(2, 2))
    a.grad = torch.tensor([[1.0, 0.0], [0.0, 0.0]])  # replay gradients
    b.grad = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    task = [torch.tensor([[-1.0, 1.0], [0.0, 0.0]]),  # conflicts with a's replay gradient
            torch.tensor([[1.0, 1.0], [0.0, 0.0]])]  # agrees with b's
    cos, frac = project_conflict([a, b], [t.clone() for t in task], apply=True)
    assert frac == 0.5
    assert abs(cos - 0.0) < 1e-6  # (-1 + 1) / ...
    assert torch.allclose(a.grad, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))  # replay + task without its -x part
    assert torch.allclose(b.grad, torch.tensor([[2.0, 1.0], [0.0, 0.0]]))  # untouched sum

    a.grad, b.grad = torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    project_conflict([a, b], [t.clone() for t in task], apply=False)
    assert torch.allclose(a.grad, torch.tensor([[0.0, 1.0], [0.0, 0.0]]))  # measured only: plain sum
