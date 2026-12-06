import math

import torch

from pinwheel.model import GPT, GPTConfig, KVCache

TINY = GPTConfig(vocab_size=512, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128, max_seq_len=64)


def test_v0_has_about_50m_params():
    with torch.device("meta"):
        model = GPT(GPTConfig())
    assert 50e6 < model.num_params() < 51.5e6


def test_initial_loss_is_about_ln_vocab():
    torch.manual_seed(0)
    x, y = torch.randint(0, TINY.vocab_size, (2, 4, 32))
    # Not y = x: with tied embeddings, the input token itself already scores higher at init.
    loss = GPT(TINY)(x, y)
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.1


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    caches = [KVCache(16) for _ in model.blocks]
    steps = [model(x[:, :8], caches=caches)]  # prompt, then one token at a time
    steps += [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    torch.testing.assert_close(torch.cat(steps, dim=1), model(x), atol=1e-5, rtol=1e-4)


def test_gpt2_arch_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    cfg = GPTConfig(**{**TINY.__dict__, "arch": "gpt2", "n_kv_head": 4})
    model = GPT(cfg).eval()
    assert model.pos_emb is not None and isinstance(model.norm, torch.nn.LayerNorm)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    caches = [KVCache(16) for _ in model.blocks]
    steps = [model(x[:, :8], caches=caches)]
    steps += [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    torch.testing.assert_close(torch.cat(steps, dim=1), model(x), atol=1e-5, rtol=1e-4)


def test_qk_norm_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**TINY.__dict__, "qk_norm": True})).eval()
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    caches = [KVCache(16) for _ in model.blocks]
    steps = [model(x[:, :8], caches=caches)]
    steps += [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    torch.testing.assert_close(torch.cat(steps, dim=1), model(x), atol=1e-5, rtol=1e-4)


def test_qk_norm_makes_attention_ignore_the_size_of_wq_and_wk():
    torch.manual_seed(0)
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    for qk_norm in (False, True):
        model = GPT(GPTConfig(**{**TINY.__dict__, "qk_norm": qk_norm})).eval()
        before = model(x)
        with torch.no_grad():
            for block in model.blocks:
                block.attn.wq.weight *= 3
                block.attn.wk.weight *= 3
        same = torch.allclose(model(x), before, atol=1e-4)
        assert same == qk_norm  # only QK-Norm makes the scores independent of the weights' scale


def test_zero_init_makes_every_block_the_identity():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**TINY.__dict__, "zero_init": True}))
    x = torch.randn(2, 16, TINY.d_model)
    cos, sin = model.cos[:16], model.sin[:16]
    for block in model.blocks:
        torch.testing.assert_close(block(x, cos, sin), x)


def test_emb_std_sets_the_embedding_scale():
    model = GPT(GPTConfig(**{**TINY.__dict__, "emb_std": 0.002}))
    assert abs(model.tok_emb.weight.std().item() - 0.002) < 0.0002


LOOPED = GPTConfig(**{**TINY.__dict__, "n_layer": 4, "n_loop": 3})  # block 0, blocks 1-2 three times, block 3


def test_loop_reruns_the_middle_blocks_with_one_embedding_per_pass():
    model = GPT(LOOPED)
    assert [b for b, _ in model.order] == [0, 1, 2, 1, 2, 1, 2, 3]
    assert [loop for _, loop in model.order] == [None, 0, None, 1, None, 2, None, None]
    plain = GPT(GPTConfig(**{**TINY.__dict__, "n_layer": 4}))
    d = TINY.d_model
    assert model.num_params() == plain.num_params() + 3 * d  # shared weights, plus the loop embedding
    block = sum(p.numel() for p in plain.blocks[0].parameters())
    # 4 more block passes, each with its matmuls and attention scores
    assert model.flops_per_token(64) - plain.flops_per_token(64) == 6 * (4 * block + 3 * d) + 12 * 4 * d * 64


def test_looped_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(LOOPED).eval()
    with torch.no_grad():
        model.loop_emb.normal_()  # 0 at init, which would hide a mix-up between passes
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    caches = [KVCache(16) for _ in model.order]
    steps = [model(x[:, :8], caches=caches)]
    steps += [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    torch.testing.assert_close(torch.cat(steps, dim=1), model(x), atol=1e-5, rtol=1e-4)


MTP2 = GPTConfig(**{**TINY.__dict__, "mtp": 2})


def test_mtp_adds_one_loss_per_module_and_leaves_the_next_token_loss_alone():
    torch.manual_seed(0)
    model = GPT(MTP2)
    x, y = torch.randint(0, TINY.vocab_size, (2, 2, 16))
    losses = model(x, y, mtp=True)
    assert len(losses) == 3
    torch.testing.assert_close(losses[0], model(x, y))
    assert [loss.numel() for loss in model(x, y, mtp=True, reduction="none")] == [32, 30, 28]


def test_mtp_modules_leave_the_trunk_init_unchanged():
    for zero_init in (False, True):
        cfg = GPTConfig(**{**TINY.__dict__, "zero_init": zero_init})
        torch.manual_seed(0)
        plain = GPT(cfg).state_dict()
        torch.manual_seed(0)
        with_mtp = GPT(GPTConfig(**{**cfg.__dict__, "mtp": 2}))
        for name, value in plain.items():
            assert torch.equal(with_mtp.state_dict()[name], value), name
        proj = [m.proj.weight for m in with_mtp.mtp]
        assert abs(proj[0].std().item() - 0.02) < 0.002 and not torch.equal(proj[0], proj[1])


def test_mtp_module_k_reads_tokens_up_to_i_plus_k_only():
    torch.manual_seed(0)
    model = GPT(MTP2).eval()
    seq = torch.randint(0, TINY.vocab_size, (1, 17))
    p = 10  # change token 10
    changed = seq.clone()
    changed[0, p] = (seq[0, p] + 1) % TINY.vocab_size
    before = model(seq[:, :-1], seq[:, 1:], mtp=True, reduction="none")
    after = model(changed[:, :-1], changed[:, 1:], mtp=True, reduction="none")
    for k, (a, b) in enumerate(zip(before, after)):  # k = 0 is the next-token head
        i = p - k - 1  # the first position whose target is token 10
        torch.testing.assert_close(a[:i], b[:i])
        assert not torch.allclose(a[i], b[i])


def test_mtp_residual_stream_stays_in_float32_under_autocast():
    model = GPT(GPTConfig(**{**TINY.__dict__, "mtp": 1}))
    seen = []
    model.mtp[0].block.attn_norm.register_forward_hook(lambda m, args, out: seen.append(args[0].dtype))
    x, y = torch.randint(0, TINY.vocab_size, (2, 2, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(x, y, mtp=True)
    assert seen == [torch.float32]  # as in the trunk, where the stream starts as the fp32 embedding


def test_n_loop_runs_fewer_passes_with_the_first_loop_embeddings():
    torch.manual_seed(0)
    model = GPT(LOOPED).eval()
    with torch.no_grad():
        model.loop_emb.normal_()
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    torch.testing.assert_close(model(x, n_loop=3), model(x))
    h = model.tok_emb(x)
    cos, sin = model.cos[:16], model.sin[:16]
    for b, loop in [(0, None), (1, 0), (2, None), (1, 1), (2, None), (3, None)]:  # two passes
        if loop is not None:
            h = h + model.loop_emb[loop]
        h = model.blocks[b](h, cos, sin)
    torch.testing.assert_close(model(x, n_loop=2), torch.nn.functional.linear(model.norm(h), model.tok_emb.weight))
    assert model.flops_per_token(64, 2) < model.flops_per_token(64)



def decode_logits(model, steps):
    """The tokens a generator yields and the last-position logits of the forward passes that produced them."""
    seen, forward = [], model.forward
    model.forward = lambda *args, **kwargs: seen.append(forward(*args, **kwargs)) or seen[-1]
    tokens = torch.stack(list(steps), 1)
    del model.forward
    return tokens, [out[:, -1] for out in seen[-(tokens.size(1) - 1):]]


def test_ragged_generation_matches_one_prompt_at_a_time():
    gpt2 = GPTConfig(**{**TINY.__dict__, "arch": "gpt2", "n_kv_head": 4})
    for cfg in (TINY, gpt2, LOOPED):
        torch.manual_seed(0)
        model = GPT(cfg).eval()
        # Different lengths, two of the same length, and one prompt twice (prefilled once for both rows).
        prompts = [torch.randint(0, cfg.vocab_size, (n,)).tolist() for n in (5, 9, 9, 12)]
        prompts.append(prompts[1])
        tokens, logits = decode_logits(model, model.generate_ragged(prompts, 8, temperature=0, prefill_rows=1))
        for r, p in enumerate(prompts):
            alone_tokens, alone_logits = decode_logits(model, model.generate(torch.tensor([p]), 8, temperature=0))
            assert tokens[r].tolist() == alone_tokens[0].tolist()
            for step, alone in zip(logits, alone_logits):
                torch.testing.assert_close(step[r], alone[0], atol=1e-5, rtol=1e-4)


def test_bidir_prefix_sees_later_prefix_tokens_only():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**TINY.__dict__, "bidir_prefix": 8})).eval()
    x = torch.randint(0, TINY.vocab_size, (1, 16))
    base = model(x)
    inside, after = x.clone(), x.clone()
    inside[0, 6] = (x[0, 6] + 1) % TINY.vocab_size
    after[0, 10] = (x[0, 10] + 1) % TINY.vocab_size
    assert not torch.allclose(model(inside)[0, :6], base[0, :6])  # earlier prefix positions see a later prefix token
    torch.testing.assert_close(model(after)[0, :10], base[0, :10])  # nothing sees a later token after the prefix
    causal = GPT(TINY).eval()
    causal.load_state_dict(model.state_dict())
    assert not torch.allclose(causal(x)[0, :8], base[0, :8])
    torch.testing.assert_close(causal(x[:, :1]), model(x[:, :1]))  # one position: nothing to see either way


def test_bidir_prefix_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**TINY.__dict__, "bidir_prefix": 8})).eval()
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    caches = [KVCache(16) for _ in model.blocks]
    steps = [model(x[:, :8], caches=caches)]
    steps += [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    torch.testing.assert_close(torch.cat(steps, dim=1), model(x), atol=1e-5, rtol=1e-4)


def test_bidir_until_is_a_prefix_lm_over_each_rows_own_prompt():
    torch.manual_seed(0)
    mark = 7
    model = GPT(GPTConfig(**{**TINY.__dict__, "bidir_until": mark})).eval()
    x = torch.randint(10, TINY.vocab_size, (3, 16))
    x[0, 5] = mark  # prefix of 6
    x[1, 9] = mark  # prefix of 10; row 2 has none: causal
    torch.testing.assert_close(model.prefix_lengths(x), torch.tensor([6, 10, 0]))
    ref = {}
    for r, n in ((0, 6), (1, 10)):
        fixed = GPT(GPTConfig(**{**TINY.__dict__, "bidir_prefix": n})).eval()
        fixed.load_state_dict(model.state_dict())
        ref[r] = fixed(x[r:r + 1])[0]
    causal = GPT(TINY).eval()
    causal.load_state_dict(model.state_dict())
    out = model(x)
    torch.testing.assert_close(out[0], ref[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out[1], ref[1], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out[2], causal(x[2:3])[0], atol=1e-5, rtol=1e-4)


def test_prefix_argument_sets_each_rows_prefix_for_one_pass():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (3, 16))
    out = model(x, prefix=torch.tensor([5, 12, 0]))
    for r, n in ((0, 5), (1, 12)):
        fixed = GPT(GPTConfig(**{**TINY.__dict__, "bidir_prefix": n})).eval()
        fixed.load_state_dict(model.state_dict())
        torch.testing.assert_close(out[r], fixed(x[r:r + 1])[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out[2], model(x[2:3])[0], atol=1e-5, rtol=1e-4)  # 0: causal


def test_bidir_until_generation_matches_full_forward():
    torch.manual_seed(0)
    mark = 7
    model = GPT(GPTConfig(**{**TINY.__dict__, "bidir_until": mark})).eval()
    prompts = [torch.randint(10, TINY.vocab_size, (n,)).tolist() for n in (6, 9)]
    for p in prompts:
        p[-1] = mark
    tokens, logits = decode_logits(model, model.generate_ragged(prompts, 5, temperature=0, prefill_rows=1))
    for r, p in enumerate(prompts):
        seq = torch.tensor([p + tokens[r].tolist()[:-1]])
        full = model(seq)[0, len(p):]  # the decode steps after the prefill
        for step, f in zip(logits, full):
            torch.testing.assert_close(step[r], f, atol=1e-5, rtol=1e-4)


def test_head_dim_can_differ_from_d_model_over_n_head():
    torch.manual_seed(0)
    cfg = GPTConfig(**{**TINY.__dict__, "head_dim": 32, "qk_norm": True})  # 4 heads x 32 = 128 != d_model 64
    model = GPT(cfg).eval()
    assert model.blocks[0].attn.wq.weight.shape == (128, 64) and model.cos.size(-1) == 16
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    caches = [KVCache(16) for _ in model.blocks]
    steps = [model(x[:, :8], caches=caches)] + [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    torch.testing.assert_close(torch.cat(steps, dim=1), model(x), atol=1e-5, rtol=1e-4)


def test_last_gives_the_last_positions_logits():
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    x = torch.randint(0, TINY.vocab_size, (2, 16))
    torch.testing.assert_close(model(x, last=True), model(x)[:, -1:])


def test_chunked_loss_matches_the_full_logits_loss_and_its_gradient():
    torch.manual_seed(0)
    x, y = torch.randint(0, TINY.vocab_size, (2, 3, 32))
    y[0, :10] = -100  # ignored, like a prefix-LM row's prefix or an SFT prompt
    full, chunked = GPT(TINY), GPT(TINY)
    chunked.load_state_dict(full.state_dict())
    chunked.cfg = GPTConfig(**{**TINY.__dict__, "ce_chunk": 7})  # chunks that do not divide the 54 targets
    for reduction in ("mean", "sum", "none"):
        torch.testing.assert_close(chunked(x, y, reduction=reduction), full(x, y, reduction=reduction))
    full(x, y).backward()
    chunked(x, y).backward()
    for (n, a), b in zip(full.named_parameters(), chunked.parameters()):
        torch.testing.assert_close(b.grad, a.grad, msg=n)
