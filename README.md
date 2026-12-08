# pinwheel-llm

A ~50M-parameter English language model trained from scratch on a single consumer GPU (RTX 5070 Ti, 16 GB), built for learning. The goal is to add one technique at a time—from pretraining and architecture ablations to post-training, RL, quantization, and non-text tasks—and understand every component rather than chase SOTA. Main pretraining metric: **validation bits-per-byte (val BPB)**, lower is better.

## Links

- **Data-flow page:** <https://pancerzh.github.io/pinwheel-llm/> — interactive walkthrough of one training step with real checkpoint tensors (`scripts/flow.py`)
- **Experiment tree:** <https://pancerzh.github.io/pinwheel-llm/tree/> — every run, its parent, val BPB delta, and verdict (`scripts/tree.py`)
- **Reading-QA demo:** <https://pancerzh.github.io/pinwheel-llm/demo/> — quantized 50M QA model running on CPU in-browser via WebAssembly (`scripts/demo_site.py`; weights CC BY-SA 4.0)
- **Games hub (2048 · 3D Cube · 9×9 Minesweeper · 8×8 Othello):** <https://pancerzh.github.io/pinwheel-llm/game/> — one shared 50M 5-task model (`11d-quint-bidir-canon-120k`: English + 2048 + CFOP Cube + Minesweeper + Othello, with a bidirectional prefix-LM prompt) playing all four games live in-browser via WebAssembly without reloading (`scripts/game_site.py`; weights Apache-2.0)
- **Brain view:** <https://pancerzh.github.io/pinwheel-llm/brain/> — every residual-stream channel and MLP neuron of the q4 base model lighting up token by token as it reads, laid out as a glowing 3D brain; activations recorded on the CPU in numpy and played back (`scripts/brain_viz.py`)
- **Experiment notes & codebase guide:** [docs/README.md](docs/README.md) — full results and takeaways for Stages 0–15, plus the module/script index

## Model architecture

Llama-style decoder (`pinwheel/model.py`, **50.7M parameters**):

| Component | Spec |
|---|---|
| Layers / Width / FFN | 10 layers, `d_model = 640`, SwiGLU `d_ff = 1728` |
| Attention | 10 query heads / 5 KV heads (GQA, `head_dim = 64`), RoPE (`base = 10000`), QK-Norm |
| Norms & Embeddings | Pre-RMSNorm, tied input/output embeddings, byte-level BPE vocab `8192`, context `1024` |
| Default training recipe | Muon (2-D block weights) + AdamW (embeddings/norms), batch `128k` tokens, LR `2e-3`, WSD with 20% `(1 − sqrt)` cooldown to 0, zero-init `wo`/`w_down`, `emb_std = 0.002`, bf16 + `torch.compile` |

Optional toggles built into the same model and training loops: `--arch gpt2`, `--n_loop` (looped layers), `--mtp` (multi-token prediction), `--teacher` (online logit distillation), and `--adapter` (`lora:<r>` / `side:<width>` in SFT).

## Local setup, training & development

Requires Python ≥ 3.12, [`uv`](https://docs.astral.sh/uv/), and a CUDA 12.8+ GPU for training (`pyproject.toml` pins PyTorch to the `cu128` index).

```bash
uv sync                       # core + dev dependencies (pytest)
uv sync --group cpu           # optional: GGUF export & llama.cpp CPU inference
```

### Pretrain & evaluate

```bash
uv run python scripts/prepare.py tokenizer
uv run python scripts/prepare.py tinystories              # or: fineweb-edu --max_tokens 1e9
uv run python -m pinwheel.train --data_dir data/tok8192/tinystories --max_tokens 5e8
uv run python -m pinwheel.sample ckpt/<run>.pt            # interactive sampling
uv run python -m pinwheel.bench ckpt/<run>.pt             # HellaSwag / ARC-Easy / PIQA / BLiMP
uv run python scripts/plot.py runs/<a> runs/<b>           # compare loss / BPB curves
```

### Post-training, RL & CPU export

```bash
uv run python -m pinwheel.sft --base ckpt/<run>.pt --run <name>        # answer-only SFT (--adapter, --replay_data)
uv run python -m pinwheel.grpo --base ckpt/<run>.pt --run <name>       # GRPO RL (rule reward, --curriculum, or --reward judge)
uv run python -m pinwheel.cpu export ckpt/<run>.pt                     # export & quantize to GGUF (f32 / q8_0 / q5_0 / q4_0)
uv run python -m pinwheel.cpu ask runs/gguf/<run>-q4_0.gguf --context passage.txt --question "..."
```

### Developing further

- **CLI flags:** every field on `TrainConfig` (`pinwheel/train.py`), `SFTConfig` (`pinwheel/sft.py`), and `GRPOConfig` (`pinwheel/grpo.py`) is exposed as a `--<field>` flag; run with `--help` to list all options.
- **Outputs:** each run writes `runs/<run>/` (`config.json`, `log.jsonl`, `samples.md`), `ckpt/<run>.pt`, and appends to `runs/{results,bench,sft,grpo}.tsv`. `data/`, `runs/`, and `ckpt/` are gitignored.
- **Tests:** `uv run pytest`
- **Layout:** `pinwheel/` (core model/training/eval/post-training), `scripts/` (data prep, analysis, site builders), `demo/` (browser WASM pages), `docs/` (experiment logs), `tests/`. See [docs/codebase.md](docs/codebase.md) for the full file map.

## License

Apache-2.0, see [LICENSE](LICENSE).
