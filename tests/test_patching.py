"""pinwheel.patching against an independent implementation with plain PyTorch hooks, plus the identities any
correct activation patching must satisfy, on a small pinwheel GPT and a small randomly initialized HF GPT-2."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("nnsight")
transformers = pytest.importorskip("transformers")

from pinwheel.model import GPT, GPTConfig  # noqa: E402
from pinwheel.patching import (GPT2, PINWHEEL, Patcher, Run, bootstrap, detect, effects, gaussian_noise,  # noqa: E402
                               heads, measure, significance, sweep, window)

V, T, B = 48, 9, 5


def pinwheel_model():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=V, n_layer=3, n_head=4, n_kv_head=2, d_model=32, d_ff=64, max_seq_len=16)
    return GPT(cfg).eval(), PINWHEEL


def gpt2_model():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=V, n_positions=16, n_embd=32, n_layer=3, n_head=4,
                                  resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    return transformers.GPT2LMHeadModel(cfg).eval(), GPT2


MODELS = [pinwheel_model, gpt2_model]


def runs():
    g = torch.Generator().manual_seed(1)
    clean = torch.randint(0, V, (B, T), generator=g)
    corrupt = clean.clone()
    corrupt[:, 3] = torch.randint(0, V, (B,), generator=g)  # tokens differ only at position 3
    corrupt[:, 5] = torch.randint(0, V, (B,), generator=g)
    end = torch.tensor([8, 7, 8, 6, 8])  # ragged: rows 1 and 3 are right-padded
    return Run(clean, end), Run(corrupt, end)


def plain_logits(model, tokens, end):
    out = model(tokens)
    logits = out if torch.is_tensor(out) else out.logits
    return logits[torch.arange(tokens.size(0)), end].float()


# --- the reference: forward hooks, no nnsight ---------------------------------------------------------------

def hook_run(model, sites, run, patch=(), source=None, save=(), head_dim=8):
    key = lambda s, l: (s, 0 if s == "embed" else l)
    groups = {}
    for site, layer, head, pos in patch:
        groups.setdefault(key(site, layer), []).append((head, pos))
    save = {key(*k) for k in save}
    saved, handles = {}, []

    def edit(k, x):
        if k[0] == "embed" and run.noise is not None:
            x = x + run.noise
        for head, pos in groups.get(k, []):
            x = x.clone()
            ch = slice(None) if head is None else slice(head * head_dim, (head + 1) * head_dim)
            if pos is None or isinstance(pos, int):
                idx = (slice(None), slice(None) if pos is None else pos, ch)
            else:
                idx = (torch.arange(x.size(0)), pos, ch)
            x[idx] = source[k][idx]
        if k in save:
            saved[k] = x.detach().clone()
        return x

    for k in set(groups) | save | ({("embed", 0)} if run.noise is not None else set()):
        path, side = sites[k[0]]
        module = model.get_submodule(path.format(k[1]))
        if side == "input":
            handles.append(module.register_forward_pre_hook(
                lambda m, args, kwargs, k=k: ((edit(k, args[0]), *args[1:]), kwargs), with_kwargs=True))
        else:
            handles.append(module.register_forward_hook(lambda m, args, out, k=k: edit(k, out)))
    try:
        with torch.no_grad():
            return plain_logits(model, run.tokens, run.end), saved
    finally:
        for h in handles:
            h.remove()


ALL_SITES = [("embed", 0)] + [(s, l) for l in range(3) for s in ("resid", "z", "attn", "mlp")]


@pytest.mark.parametrize("make", MODELS)
def test_unpatched_run_matches_plain_forward(make):
    model, _ = make()
    clean, _ = runs()
    logits, _ = Patcher(model).run(clean)
    torch.testing.assert_close(logits, plain_logits(model, clean.tokens, clean.end), rtol=0, atol=0)


@pytest.mark.parametrize("make", MODELS)
def test_saved_activations_match_hooks(make):
    model, sites = make()
    clean, _ = runs()
    _, got = Patcher(model).run(clean, save=ALL_SITES)
    _, want = hook_run(model, sites, clean, save=ALL_SITES)
    assert set(got) == set(want) == set(ALL_SITES)
    for k in ALL_SITES:
        torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, msg=str(k))


COMPONENTS = [
    [("z", 1, 2, None)],  # one head, all positions
    [("z", 0, 0, 7), ("z", 0, 3, 7)],  # two heads of a layer at one position
    [("resid", 2, None, torch.tensor([3, 5, 3, 5, 4]))],  # one position per row
    [("mlp", 0, None, None), ("attn", 1, None, 5), ("resid", 1, None, None)],  # mixed sites, given out of order
    [("embed", 0, None, 3)],
    window("mlp", 3, 1, 3),
]


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("ci", range(len(COMPONENTS)))
def test_patched_runs_match_hooks(make, ci):
    model, sites = make()
    clean, corrupt = runs()
    p = Patcher(model)
    _, cache = p.run(clean, save=ALL_SITES)
    got, _ = p.run(corrupt, patch=COMPONENTS[ci], source=cache)
    want, _ = hook_run(model, sites, corrupt, patch=COMPONENTS[ci], source=cache)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
    assert not torch.equal(got, p.run(corrupt)[0]) or ci == 2  # the patch did something (row-wise one may not)


@pytest.mark.parametrize("make", MODELS)
def test_patching_identities(make):
    model, _ = make()
    clean, corrupt = runs()
    p = Patcher(model)
    clean_logits, cache = p.run(clean, save=ALL_SITES)
    corrupt_logits, own = p.run(corrupt, save=ALL_SITES)
    patched = lambda comp, src=cache: p.run(corrupt, patch=comp, source=src)[0]
    close = lambda a, b: torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    # The whole residual stream at any layer carries everything: patching it restores the clean run.
    for layer in range(3):
        close(patched([("resid", layer, None, None)]), clean_logits)
    close(patched([("embed", 0, None, None)]), clean_logits)
    # A run patched with its own activations is unchanged.
    close(patched([("resid", 1, None, None), ("z", 2, 1, None)], own), corrupt_logits)
    # Positions before the first changed token are identical in both runs (causal attention).
    close(patched([("resid", 2, None, 0), ("resid", 2, None, 1), ("resid", 2, None, 2)]), corrupt_logits)
    # W_O is linear: all heads of a layer together equal the attention sublayer's write.
    for layer in range(3):
        close(patched([("z", layer, h, None) for h in range(4)]), patched([("attn", layer, None, None)]))
    # The residual stream into layer l+1 is resid(l) + attn(l) + mlp(l).
    close(patched([("resid", 1, None, None), ("attn", 1, None, None), ("mlp", 1, None, None)]),
          patched([("resid", 2, None, None)]))


@pytest.mark.parametrize("make", MODELS)
def test_gaussian_noise_corruption(make):
    model, sites = make()
    clean, _ = runs()
    p = Patcher(model)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, 3] = True
    std = 3 * p.embedding_std(clean.tokens)
    noise = gaussian_noise((B, T, 32), mask, std, torch.Generator().manual_seed(0))
    assert noise[~mask].abs().max() == 0 and noise[mask].abs().max() > 0
    again = gaussian_noise((B, T, 32), mask, std, torch.Generator().manual_seed(0))
    assert torch.equal(noise, again)
    big = gaussian_noise((4000, 1, 32), torch.ones(4000, 1, dtype=torch.bool), std, torch.Generator().manual_seed(1))
    assert abs(big.std().item() / std - 1) < 0.02
    noisy = Run(clean.tokens, clean.end, noise)
    got, saved = p.run(noisy, save=[("embed", 0), ("resid", 0)])
    want, ref = hook_run(model, sites, noisy, save=[("embed", 0), ("resid", 0)])
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
    torch.testing.assert_close(saved[("embed", 0)], ref[("embed", 0)], rtol=0, atol=0)
    clean_logits, cache = p.run(clean, save=[("embed", 0)])
    # Earlier positions do not see the noise; patching the clean embeddings back removes it.
    assert not torch.allclose(got, clean_logits)
    torch.testing.assert_close(p.run(noisy, patch=[("embed", 0, None, 3)], source=cache)[0], clean_logits,
                               rtol=1e-5, atol=1e-5)


def test_metrics():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.5, 1.5, 0.0]])
    logp = F.log_softmax(logits, -1)
    m = measure(logits, torch.tensor([0, 1]), torch.tensor([1, 0]), logp)
    torch.testing.assert_close(m["ld"], torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(m["prob"], logp[[0, 1], [0, 1]].exp())
    torch.testing.assert_close(m["kl"], torch.zeros(2), atol=1e-7, rtol=0)
    other = measure(torch.zeros(2, 3), torch.tensor([0, 1]), torch.tensor([1, 0]), logp)
    want_kl = (logp.exp() * (logp - torch.log(torch.tensor(1 / 3)))).sum(-1)
    torch.testing.assert_close(other["kl"], want_kl)
    e = effects(patched=m, clean=m, corrupt=other)
    assert e["ld"] == pytest.approx(1.0) and e["kl"] == pytest.approx(want_kl.mean().item())
    assert effects(patched=other, clean=m, corrupt=other) == {"ld": 0.0, "prob": 0.0, "kl": 0.0}
    vals = [0.0] * 20 + [1.0, -1.0]
    assert detect(vals) == ([20], [21])


def test_sweep_batching_and_denoising_effects():
    model, _ = pinwheel_model()
    clean, corrupt = runs()
    p = Patcher(model)
    r, r2 = torch.tensor([1, 2, 3, 4, 5]), torch.tensor([6, 7, 8, 9, 10])
    comps = [[("resid", 0, None, None)]] + heads(3, 4)
    whole = sweep(p, corrupt, clean, comps, r, r2)
    parts = sweep(p, corrupt, clean, comps, r, r2, batch_size=2)
    for k in ("ld", "prob", "kl"):
        # fp32 kernels round differently by batch shape; the normalized LD divides by (clean - corrupt).
        assert whole["effects"][k] == pytest.approx(parts["effects"][k], abs=1e-5)
    e = {k: v[0] for k, v in whole["effects"].items()}
    assert e["ld"] == pytest.approx(1.0, abs=1e-5)
    assert e["prob"] == pytest.approx((whole["clean"]["prob"] - whole["corrupt"]["prob"]).mean().item(), abs=1e-6)
    assert e["kl"] == pytest.approx(whole["corrupt"]["kl"].mean().item(), abs=1e-6)
    assert whole["clean"]["kl"].abs().max() < 1e-6


def test_bootstrap():
    model, _ = pinwheel_model()
    clean, corrupt = runs()
    r, r2 = torch.tensor([1, 2, 3, 4, 5]), torch.tensor([6, 7, 8, 9, 10])
    res = sweep(Patcher(model), corrupt, clean, [[("resid", 0, None, None)]] + heads(3, 4), r, r2)
    b = bootstrap(res, draws=200)
    assert b["ld"]["se"][0] < 1e-9  # restoring the whole stream gives exactly 1 on every resample
    assert all(0 <= x <= 1 for m in b.values() for x in m["above"] + m["below"])
    # The standard error of a mean of per-row values is about their SD / sqrt(n).
    rows = res["patched"]["prob"][1] - res["corrupt"]["prob"]
    assert b["prob"]["se"][1] == pytest.approx(rows.std(unbiased=False).item() / 5 ** 0.5, rel=0.25)
    # Effects recomputed from the kept per-row metrics agree with the sweep's own.
    for i in range(len(res["effects"]["ld"])):
        e = effects({k: v[i] for k, v in res["patched"].items()}, res["clean"], res["corrupt"])
        assert e == pytest.approx({k: v[i] for k, v in res["effects"].items()})


def test_sweep_slices_per_prompt_positions_and_preserves_zero_gap_controls():
    model, _ = pinwheel_model()
    clean, corrupt = runs()
    p = Patcher(model)
    r, r2 = torch.arange(1, 6), torch.arange(6, 11)
    comps = [[("resid", 0, None, torch.tensor([3, 5, 3, 3, 5]))]]
    whole = sweep(p, corrupt, clean, comps, r, r2)
    parts = sweep(p, corrupt, clean, comps, r, r2, batch_size=2)
    for metric in whole["patched"]:
        torch.testing.assert_close(parts["patched"][metric], whole["patched"][metric])
    null = sweep(p, clean, clean, comps, r, r2, batch_size=2)
    assert null["effects"] == {"ld": [None], "prob": [0.0], "kl": [0.0]}
    assert detect(null["effects"]["ld"]) == ([], [])
    boot = bootstrap(null, draws=12)
    assert boot["ld"]["valid_draws"] == 0 and boot["ld"]["se"] == [None]
    assert boot["kl"]["valid_draws"] == 12 and boot["kl"]["se"] == [0.0]


def test_two_sd_rule_flags_noise_and_significance_does_not():
    """100 components that do nothing (per-row effects are pure noise around 0) and one that does: the 2-SD rule
    still flags some of the null ones, the paired significance test keeps only the real one."""
    g = torch.Generator().manual_seed(0)
    n, c = 400, 100
    corrupt = {"prob": torch.rand(n, generator=g)}
    patched = corrupt["prob"] + 0.05 * torch.randn(c, n, generator=g)
    patched[7] += 0.2
    res = {"patched": {"prob": patched}, "corrupt": corrupt, "clean": {"prob": corrupt["prob"] + 1}}
    eff = (patched - corrupt["prob"]).mean(1).tolist()
    above, below = detect(eff)
    assert 7 in above
    sig = significance(res)["prob"]["significant"]
    assert [i for i, s in enumerate(sig) if s] == [7]
    # with less data a null component's noise mean reaches 2 SD among the others
    small = {"patched": {"prob": patched[:, :8]}, "corrupt": {"prob": corrupt["prob"][:8]}}
    small_eff = (patched[:, :8] - corrupt["prob"][:8]).mean(1)
    small_eff[7] = 0  # leave only the null ones
    flagged = sum(map(len, detect(small_eff.tolist())))
    assert flagged >= 1
    assert not any(s for i, s in enumerate(significance(small)["prob"]["significant"]) if i != 7)


@pytest.mark.parametrize("make", MODELS)
def test_steering_adds_vectors_where_asked(make):
    model, sites = make()
    clean, _ = runs()
    p = Patcher(model)
    g = torch.Generator().manual_seed(3)
    v, per_row = torch.randn(32, generator=g), torch.randn(B, 32, generator=g)
    rows = torch.tensor([2, 4, 6, 1, 0])
    _, base = p.run(clean, save=[("resid", 1), ("resid", 2)])
    for pos, vec in [(None, v), (4, v), (rows, per_row), (None, per_row), (4, per_row)]:
        _, got = p.run(clean, save=[("resid", 1), ("resid", 2)], steer=[("resid", 1, pos, vec)])
        want = base[("resid", 1)].clone()
        if pos is None:
            want += vec if vec.dim() == 1 else vec[:, None]
        elif isinstance(pos, int):
            want[:, pos] += vec
        else:
            want[torch.arange(B), pos] += vec
        torch.testing.assert_close(got[("resid", 1)], want)
        assert not torch.allclose(got[("resid", 2)], base[("resid", 2)])
    zero, _ = p.run(clean, steer=[("resid", 2, None, torch.zeros(32))])
    torch.testing.assert_close(zero, p.run(clean)[0], rtol=0, atol=0)


@pytest.mark.parametrize("make", MODELS)
def test_final_residual_site(make):
    model, _ = make()
    clean, corrupt = runs()
    p = Patcher(model)
    logits, saved = p.run(clean, save=[("resid", 3)])
    final = saved[("resid", 3)][torch.arange(B), clean.end]
    with torch.no_grad():
        if hasattr(model, "blocks"):
            want = torch.nn.functional.linear(model.norm(final), model.tok_emb.weight)
        else:
            want = model.lm_head(model.transformer.ln_f(final))
    torch.testing.assert_close(logits, want.float(), rtol=1e-5, atol=1e-5)
    patched, _ = p.run(corrupt, patch=[("resid", 3, None, None)], source=saved)
    torch.testing.assert_close(patched, logits, rtol=1e-5, atol=1e-5)
