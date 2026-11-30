from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("llama_cpp")
pytest.importorskip("gguf")

from pinwheel.cpu import llama, quantize_gguf, to_checkpoint, write_f32  # noqa: E402
from pinwheel.model import GPT, GPTConfig  # noqa: E402

TOKENIZER_DIR = Path("data/tok8192")
CFG = GPTConfig(vocab_size=8192, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128, max_seq_len=64,
                qk_norm=True, zero_init=False)


@pytest.fixture
def ckpt(tmp_path):
    if not (TOKENIZER_DIR / "tokenizer.json").exists():
        pytest.skip("needs the 8k tokenizer")
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    with torch.no_grad():  # norm gains away from 1, so a misplaced norm weight shows
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1 + 0.5 * torch.rand_like(p))
    path = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict(), "model_config": asdict(CFG),
                "train_config": {"data_dir": str(TOKENIZER_DIR / "fineweb-edu")}}, path)
    return model, path


def test_llama_cpp_runs_the_same_model(ckpt, tmp_path):
    model, path = ckpt
    write_f32(path, tmp_path / "tiny.gguf")
    llm = llama(tmp_path / "tiny.gguf", threads=2, logits_all=True, n_ctx=64)
    ids = torch.randint(0, CFG.vocab_size, (1, 40), generator=torch.Generator().manual_seed(1))
    llm.eval(ids[0].tolist())
    with torch.no_grad():
        ref = model(ids)[0]
    got = torch.from_numpy(np.array(llm.scores[:40], dtype=np.float32))
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


def test_quantized_file_back_to_a_checkpoint(ckpt, tmp_path):
    model, path = ckpt
    write_f32(path, tmp_path / "tiny.gguf")
    quantize_gguf(tmp_path / "tiny.gguf", tmp_path / "tiny-q8_0.gguf", "q8_0", threads=2)
    types = to_checkpoint(tmp_path / "tiny-q8_0.gguf", path, tmp_path / "back.pt")
    assert "Q8_0" in types
    back = torch.load(tmp_path / "back.pt", weights_only=True)["model"]
    for k, v in model.state_dict().items():
        step = v.abs().max() / 127  # Q8_0 rounds each block of 32 to at most this step
        assert (back[k] - v).abs().max() <= step, k
    assert not torch.equal(back["blocks.0.mlp.w_up.weight"], model.state_dict()["blocks.0.mlp.w_up.weight"])
