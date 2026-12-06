"""A Qwen3-*-Base model from Hugging Face as a pinwheel checkpoint (stage 13: do the causal-mask findings hold at scale?).

Qwen3 has pinwheel v1's architecture (pinwheel.cpu exports v1 as llama.cpp's qwen3: RMSNorm, RoPE, GQA, SwiGLU, QK-Norm,
tied embeddings), so only the names change and sft, table_eval and squad_order run on it as they are. The 0.6B and 4B
models have 128-wide heads that do not multiply up to d_model, hence GPTConfig.head_dim. The weights are saved in bf16;
the tokenizer goes to data/qwen3/tokenizer.json, which train_config's data_dir points next to.

    uv run python scripts/qwen3_import.py 0.6B            # -> ckpt/qwen3-0.6b-base.pt
    uv run python scripts/qwen3_import.py 0.6B --check    # also compare the logits with transformers' Qwen3 (CPU, fp32)
"""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from pinwheel.model import GPT, GPTConfig

DATA = Path("data/qwen3")
NAMES = {"input_layernorm": "attn_norm", "post_attention_layernorm": "mlp_norm",
         "self_attn.q_proj": "attn.wq", "self_attn.k_proj": "attn.wk", "self_attn.v_proj": "attn.wv",
         "self_attn.o_proj": "attn.wo", "self_attn.q_norm": "attn.q_norm", "self_attn.k_norm": "attn.k_norm",
         "mlp.gate_proj": "mlp.w_gate", "mlp.up_proj": "mlp.w_up", "mlp.down_proj": "mlp.w_down"}


def config(hf, max_seq_len):
    assert hf["tie_word_embeddings"] and not hf.get("use_sliding_window") and hf["hidden_act"] == "silu"
    assert hf["rms_norm_eps"] == 1e-6 and not hf.get("attention_bias") and not hf.get("rope_scaling")
    return GPTConfig(vocab_size=hf["vocab_size"], n_layer=hf["num_hidden_layers"], n_head=hf["num_attention_heads"],
                     n_kv_head=hf["num_key_value_heads"], d_model=hf["hidden_size"], d_ff=hf["intermediate_size"],
                     max_seq_len=max_seq_len, rope_base=float(hf["rope_theta"]), qk_norm=True,
                     head_dim=hf["head_dim"])


def state_dict(snap):
    hf = {}
    for f in sorted(snap.glob("*.safetensors")):
        hf.update(load_file(f))
    out = {"tok_emb.weight": hf.pop("model.embed_tokens.weight"), "norm.weight": hf.pop("model.norm.weight")}
    head = hf.pop("lm_head.weight", None)
    assert head is None or torch.equal(head, out["tok_emb.weight"]), "the output head is not tied"
    for k, v in hf.items():
        _, _, i, rest = k.split(".", 3)  # model.layers.<i>.<rest>
        name, w = rest.rsplit(".", 1)
        out[f"blocks.{i}.{NAMES[name]}.{w}"] = v
    return out


@torch.no_grad()
def check(snap, cfg, sd):
    """Max |logit difference| against transformers' Qwen3 on a few texts, both in fp32 on the CPU."""
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32).eval()
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    texts = ["The quick brown fox jumps over the lazy dog.",
             "| name | score |\n|---|---|\n| Ada | 47 |\n\nQuestion: What is the score of Ada?",
             "<|im_start|>user\nWhat is 2 + 3?<|im_end|>\n<|im_start|>assistant\n"]
    model = GPT(cfg)
    model.load_state_dict(sd)
    model.eval()
    worst = 0.0
    for text in texts:
        ids = torch.tensor([tok.encode(text).ids])
        a, b = model(ids), ref(ids).logits
        diff = (a - b).abs().max().item()
        worst = max(worst, diff)
        print(f"  {len(ids[0]):3d} tokens  max |dlogit| {diff:.2e}  same argmax {bool((a.argmax(-1) == b.argmax(-1)).all())}")
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("size", help="0.6B, 1.7B, 4B or 8B")
    p.add_argument("--max_seq_len", type=int, default=4096)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    snap = Path(snapshot_download(f"Qwen/Qwen3-{args.size}-Base",
                                  allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"]))
    cfg = config(json.loads((snap / "config.json").read_text()), args.max_seq_len)
    sd = state_dict(snap)
    with torch.device("meta"):
        model = GPT(cfg)
    model.load_state_dict(sd, assign=True)  # also checks that every name matches
    DATA.mkdir(parents=True, exist_ok=True)
    shutil.copy(snap / "tokenizer.json", DATA / "tokenizer.json")
    out = Path(f"ckpt/qwen3-{args.size.lower()}-base.pt")
    torch.save({"model": {k: v.to(torch.bfloat16) for k, v in sd.items()}, "model_config": asdict(cfg),
                "train_config": {"data_dir": str(DATA / "fineweb-edu"), "source": f"Qwen/Qwen3-{args.size}-Base"}}, out)
    print(f"{out}: {model.num_params() / 1e9:.2f}B parameters")
    if args.check:
        worst = check(snap, cfg, sd)
        assert worst < 1e-2, f"logits differ from transformers by {worst:.2e}"


if __name__ == "__main__":
    main()
