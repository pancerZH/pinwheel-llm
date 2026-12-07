import torch

from pinwheel.adapters import attach, merge_lora
from pinwheel.model import GPT, GPTConfig, KVCache
from pinwheel.sample import load_checkpoint

TINY = GPTConfig(vocab_size=512, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128, max_seq_len=64)


def model_and_input():
    torch.manual_seed(0)
    model = GPT(TINY)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    return model, torch.randint(0, 512, (2, 16))


def test_lora_trains_only_itself_and_merges_into_the_same_function():
    model, x = model_and_input()
    before = model(x)
    params = attach(model, "lora:4")
    assert all(n.split(".")[-1] in ("lora_a", "lora_b") for n, p in model.named_parameters() if p.requires_grad)
    assert sum(p.numel() for p in params) == 2 * 4 * sum(64 + o for o in (64, 32, 32, 64)) + 2 * 3 * 4 * (64 + 128)
    assert torch.allclose(model(x), before)  # B starts at 0
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * 0.1)
    adapted = model(x)
    assert not torch.allclose(adapted, before)
    merge_lora(model)
    assert set(model.state_dict()) == set(GPT(TINY).state_dict())
    assert torch.allclose(model(x), adapted, atol=1e-5)


def test_side_network_starts_as_the_base_matches_the_cache_and_round_trips(tmp_path):
    model, x = model_and_input()
    before = model(x)
    params = attach(model, "side:8")
    assert all(n.startswith("side.") for n, p in model.named_parameters() if p.requires_grad) and params
    assert torch.allclose(model(x), before)  # its output projection starts at 0
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * 0.1)
    full = model(x)
    assert not torch.allclose(full, before)
    caches = [KVCache(16) for _ in model.blocks]  # position-wise, so it needs no cache of its own
    steps = [model(x[:, :8], caches=caches)] + [model(x[:, t : t + 1], caches=caches) for t in range(8, 16)]
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)
    path = tmp_path / "side.pt"
    torch.save({"model": model.state_dict(), "model_config": vars(TINY), "side": 8,
                "train_config": {"data_dir": "data/tok8192/fineweb-edu"}}, path)
    loaded, _ = load_checkpoint(path, device="cpu")
    assert torch.allclose(loaded(x), full, atol=1e-6)


def test_only_trains_the_named_parameters_and_adds_nothing():
    model, _ = model_and_input()
    params = attach(model, "only:blocks.1.mlp.,blocks.0.attn.")
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert names == {n for n in GPT(TINY).state_dict() if n.startswith(("blocks.1.mlp.", "blocks.0.attn."))}
    assert "blocks.0.attn_norm.weight" not in names and sum(p.numel() for p in params) > 0
    assert set(model.state_dict()) == set(GPT(TINY).state_dict())
