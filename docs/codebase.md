# Codebase Guide

## Core package (`pinwheel/`)

| File | Role |
|---|---|
| `pinwheel/model.py` | Llama-style (and GPT-2) decoder, QK-Norm, looped layers, MTP, KV cache, `generate` / `generate_ragged` |
| `pinwheel/muon.py` | Muon optimizer for the 2-D weight matrices inside Transformer blocks |
| `pinwheel/train.py` | Pretraining loop (WSD / cosine, checkpoint resume, cooldown branching, distillation, tail averaging); every `TrainConfig` field is a CLI flag |
| `pinwheel/eval.py` | `val_bpb` and `val_bpb_clean` evaluation; checkpoint loader (`load_checkpoint`) |
| `pinwheel/bench.py` | Zero-shot benchmarks (HellaSwag, ARC-Easy, PIQA, BLiMP, SciQ, LAMBADA) and paired statistical tests |
| `pinwheel/data.py` | Memmapped token shards (`train.bin`, `val.bin`) |
| `pinwheel/tokenizer.py` | Byte-level BPE tokenizer and per-token byte counts |
| `pinwheel/sample.py` | Interactive / CLI text sampling from a checkpoint |
| `pinwheel/sft.py` | Supervised fine-tuning with answer-only loss (reading QA, reasoning, games); supports `--adapter`, `--replay_data`, multi-stream `--aux_set`/`--aux_weight`, `--gradnorm`, `--move_choice`, `--final_weight` |
| `pinwheel/adapters.py` | Frozen-trunk adapters for SFT: rank-stabilized LoRA (`lora:<r>`) and ladder side networks (`side:<width>`) |
| `pinwheel/qa.py` | Reading-QA formatting and test-set evaluation: greedy EM / F1, `pass@k`, paired comparisons |
| `pinwheel/grpo.py` | GRPO reinforcement learning: rule rewards (F1, EM), `--curriculum` for generated reasoning tasks, and `--reward judge` |
| `pinwheel/judge.py` | LLM-as-judge wrapper (via `agy` CLI) and blind judging harness |
| `pinwheel/quant.py` | Weight-only int8 / int4 rounding in PyTorch and CPU kernel checks against GPU |
| `pinwheel/cpu.py` | GGUF export (`qwen3` layout) and `llama.cpp` CPU inference (`export`, `check`, `speed`, `ask`; requires `uv sync --group cpu`) |
| `pinwheel/tasks.py` | Generated reasoning tasks (variable tracking, long multiplication, Countdown): worked solutions and verifier |
| `pinwheel/tiles.py` | 64-bit bitboard 2048 engine, text encodings (plain, lookahead, worked), baseline and expectimax players |
| `pinwheel/play.py` | Runs a checkpoint as a 2048 player (move-token logits or `--think` worked answers) and compares against teacher moves |
| `pinwheel/mimic.py` | Mimicking initialization: plant association and previous-token attention heads in a randomly initialized model |
| `pinwheel/cube.py` | 3×3×3 Rubik's Cube simulator (3D-derived 18 outer-face moves) and exact lookup-table 8-stage CFOP teacher |
| `pinwheel/mines.py` | 9×9 Beginner Minesweeper (10 mines) simulator and exact CSP + global mine-count probability teacher |
| `pinwheel/life.py` | Conway's Game of Life and Life-like `Bxx/Syy` rules on a 10×10 board with a dead edge (or a torus): one token per cell, random soups and known patterns (stage 17) |
| `pinwheel/patching.py` | Activation patching through nnsight (Zhang & Nanda 2024): STR / Gaussian-noise corruption, head / residual / attention / MLP sites with sliding windows, logit-difference, probability and KL effects, 2-SD detection (requires `uv sync --group interp`) |
| `pinwheel/neurons.py` | Task-specific FFN neurons (Leng & Xiong 2024): attribution sum of dL/dω·ω per SwiGLU channel, top-k% selection, deactivation, Jaccard overlap |
| `pinwheel/probe.py` | Linear probes with early stopping and probe directions for interventions (Nanda, Lee & Wattenberg 2023) |
| `pinwheel/crosscoder.py` | Sparse acausal crosscoders, L1-of-norms (Lindsey et al. 2024) or BatchTopK, with relative decoder norm, decoder cosine and Latent Scaling for model diffing (Minder et al. 2025) |
| `pinwheel/interp/` | What the interpretability scripts share: hooks at the residual stream, the heads' outputs and the MLP neurons that read, set or add to activations inside a `with` block (mean head outputs for mean-ablation, steering, path patching through attention with `Paths`, attention weights under causal or prefix-LM masks); checkpoint loading, same-length prompts, AUROC, Cohen's d, a cluster bootstrap; each game's prompt layout and labels; the capacity maps' Fisher code; scoring a hand-changed model (`skill.py`, stage 14) |

## Scripts (`scripts/`)

### Data preparation & analysis

| File | Role |
|---|---|
| `scripts/prepare.py` | Train the 8k BPE tokenizer and tokenize TinyStories / FineWeb-Edu |
| `scripts/anneal_data.py` | Tokenize high-quality sources and mix by token share for quality cooldowns |
| `scripts/decontam.py` | Mark validation tokens appearing verbatim in a training file (for `val_bpb_clean`) |
| `scripts/order_data.py` | Build early-vs-late document-order training streams (Stage 5c) |
| `scripts/qa_data.py` | Build SQuAD / MRQA train, dev, and fixed test sets |
| `scripts/reader_data.py` | Build broader reading-QA data (SQuAD 2.0 + Natural Questions + HotpotQA) |
| `scripts/xsum_data.py` | Build XSum one-sentence summarization datasets |
| `scripts/reason_data.py` | Generate Stage 6 reasoning train, dev, and test sets |
| `scripts/tiles_play.py` | Run baselines and the expectimax teacher; record teacher decisions |
| `scripts/tiles_data.py` | Convert teacher decisions into SFT datasets (plain, weighted, lookahead, worked) |
| `scripts/tiles_label.py` | Label student-reached boards with the teacher (DAgger) |
| `scripts/tiles_heads.py` | Measure attention heads attending to same tile, left cell, and cell above |
| `scripts/move_leak.py` | Measure whether 2048 move tokens (`--cube`, `--mines` for cube faces / `#`) leak into ordinary English continuations |
| `scripts/cube_data.py` | Generate uniform-scramble 8-stage CFOP Rubik's Cube SFT datasets |
| `scripts/cube_eval.py` | Closed-loop (strict & retry) and isolated per-stage Rubik's Cube evaluation + paired 95% CI comparator |
| `scripts/mines_data.py` | Generate 9×9 Minesweeper SFT datasets from the exact CSP + probability teacher |
| `scripts/mines_eval.py` | Closed-loop and per-tier (`single` / `coupled` / `guess`) Minesweeper evaluation + paired 95% CI comparator |
| `scripts/regress.py` | Standard 5-way multi-task regression runner and paired B−A 95% CI comparator |
| `scripts/capacity_map.py` | 3-task per-example Fisher sensitivity, random-mask-controlled surgical pruning, and scaling-law upper-bound cost |
| `scripts/capacity_map4.py` | multi-task extension of `capacity_map.py` (language, 2048, cube, Minesweeper, optional Othello) |
| `scripts/delta_svd.py` | Per-matrix SVD effective rank and Frobenius cosine of ΔW with same-task (`--ref_ckpt`) and random baselines |
| `scripts/plot.py` | Plot and compare training / validation BPB curves across runs |
| `scripts/scaling.py` | Fit and plot the Stage 1 mini scaling law (run via `scripts/scaling.sh`) |
| `scripts/gpt2_ref.py` | Score OpenAI GPT-2 124M on the same evaluation harness |
| `scripts/ioi_patching.py` | Validates `pinwheel/patching.py` by reproducing Zhang & Nanda's GPT-2 small IOI head detections (their Tables 4 and 5) |
| `scripts/task_neurons.py` | Task-specific FFN neurons of a multi-task checkpoint: overlap, depth, and deactivation against random controls |
| `scripts/othello_probe.py` | Per-layer linear probes for Othello board state and legal moves at the answer position, with controls, and probe-direction interventions |
| `scripts/crosscoder_diff.py` | Crosscoder model diff of two checkpoints on language and game tokens (BatchTopK by default, Latent Scaling of one-model latents, self-diff control) |
| `scripts/delta_compact.py` / `scripts/delta_spectrum.py` | Stage 14a/14g: how compact a fine-tuned skill delta is (scaling, SVD, sparsity) and how many directions it uses per matrix |
| `scripts/mirror_data.py` / `scripts/mirror_edit.py` | Stage 14b: Othello with mirrored answer coordinates, and the hand edit of the output layers |
| `scripts/hrule_data.py` / `scripts/hrule_edit.py` | Stage 14d/14f: Othello under a changed legality rule (row, column, two-line, three-line), and edits scored against it (`--no_edit` scores a checkpoint as it is) |
| `scripts/count_plant.py` | Stage 14h–14k: a hand-written counting circuit (linear probes of each line + a threshold) run with hooks |
| `scripts/plant_distill_data.py` / `scripts/distill_diag.py` | Stage 14j/14m: distilling the planted circuit's answers into the weights, and its diagnosis |
| `scripts/bus_test.py` | Stage 14l: veto (−u) and enable (+u) writes on one empty cell's token, no probe |
| `scripts/compile_plant.py` + `scripts/plant_games.py` | Stage 14l–15: compile a rule into added SwiGLU neurons (optionally in an inserted block) of a prefix-LM checkpoint; `--auto` finds the block and strengths from the games; Othello and Minesweeper through one game interface |
| `scripts/grow_plant.py` | Stage 16a: grows a compiled rule's units (cell veto, per-line steps, row-label veto) only when they raise out-of-fold accuracy or mass on the fit games; `--save_state` / `--resume` continue the fit from sufficient statistics on new games |
| `scripts/grow_16b.py` | Stage 16b: a binary veto with neutral cells, each unit single- or cross-layer by out-of-fold accuracy, units saved whole with the base's bus direction, and prune-grow-prune when the rule changes (`--rule normal` returns to the standard rule); tested by `tests/test_grow_16b.py` |
| `scripts/grow_16c.py` | Stage 16c-1: sparse 1-bit black-box referee growth prototype with 3-round active rollouts and prune-grow-prune; tested by `tests/test_grow_16c.py` |
| `scripts/grow_16c2.py` | Stage 16c-2 & 16c-3: zero-formula 1-bit referee growth inside fixed 10 layers — multi-block 5-fold OOF trial-and-error, causal `t1` base-model non-cell discovery, `--mines_referee {safe,boom}`, wrong-start migration, and conditional 19n nonlinear SwiGLU escalation (`--nonlin_M 8`); tested by `tests/test_grow_16c2.py` |
| `scripts/decision_map.py` / `scripts/block_power.py` | Stage 16c diagnostics: linear-regime layer read/survival maps for `t1`/`t2` and game-level bootstrap power for block selection |
| `scripts/veto_ceiling.py` / `scripts/three_errors.py` / `scripts/three_structure.py` | Stage 16c `three`-rule diagnostics: true-veto ceiling (`0.956`), per-line-count linear miss breakdown, and hook comparison of linear vs nonlinear per-direction readout + 1-bit counting |
| `scripts/compile_three_bn.py` | Stage 16c depth compilation check: compiles the nonlinear per-direction + 1-bit count circuit (`BN-logistic` / `BN-count`) into real `n_layer = 12` GPT weights across 2 inserted empty blocks with zero-mean orthogonal readback and exact SwiGLU scratchpad uncompute |
| `scripts/offtarget.py` | Stage 14o: per-token KL and changed answers of an edited checkpoint on text and the other games' dev sets |
| `scripts/rule_play.py` / `scripts/mines_rule.py` | Stage 14s/15: held-out positions and whole games under a changed rule (Othello, Minesweeper) |
| `scripts/life_data.py` / `scripts/life_eval.py` | Stage 17a: Game of Life SFT sets (the next generation, exact by simulation), and one-step accuracy with the 18-entry (state, live neighbours) error table, rollouts on the model's own output and gliders |
| `scripts/life_probe.py` | Stage 17a: linear probes of a cell's next state, live-neighbour count and own state at its token in the prompt and at the answer position that predicts it |
| `scripts/life_rule_write.py` | Stage 17b: when the world switches to another Life-like rule, writes of the model's own alive-minus-dead direction at one layer with hooks (oracle masks, or readouts grown on its surprises); scored teacher-forced |
| `scripts/life_grow.py` | Stage 17b/18a: a Life model grows SwiGLU neurons (windows of ridge readouts on its surprises, compiled against a constant direction) from observed boards of the new world alone, until held-out observations stop improving; a model grown before keeps its units, and with `--prune` (stage 17c) first drops the ones the new world needs not; tested by `tests/test_life_grow.py` |
| `scripts/life_where.py` | Stage 18a: 16c-style 5-fold OOF site × block selection for Game of Life (all 10 blocks × input/answer sites) over a `c` grid, refining the top two finalists |
| `scripts/othello_pass_items.py` / `scripts/add_eval.py` | Stage 18b: generate canonical Othello pass positions (no standard move) and evaluate checkpoints (and L4 true-label oracles) on held-out pass and ordinary positions |
| `scripts/grow_18c.py` / `scripts/unit_write.py` / `scripts/adj_best.py` | Stage 18c: unified bidirectional-surprise signed SwiGLU growth with ordinary-board curiosity probing (`--probe_by pbase|bus`), per-cell-kind bus write anatomy (`unit_write.py`), and depth-6 alpha-beta choice verification (`adj_best.py`); tested by `tests/test_grow_18c.py` |
| `scripts/grow_18d.py` | Stage 18d: zero-old-rule unsupervised base-bus & `b_bus` discovery (`discover_base_bus`) + decoupled 2×2 Belief × Verdict SwiGLU growth across Othello and Minesweeper (`--mines_referee {safe,boom}`); tested by `tests/test_grow_18d.py` |
| `scripts/life_rollout_figure.py` | Stage 17b: a rule's rollout from one start, the world and each checkpoint fed its own frames, wrong cells in red |
| `scripts/observe_bus.py` | Stage 14u: exact split of the legality bus entering a block into every head's and MLP neuron's share |
| `scripts/stage2_preflight.py` | Stage 2 batch-size sweep and WSD confirmation runner |
| `scripts/muon.sh` | Stage 2e 300M-token AdamW reference and Muon LR sweep |

### Static pages & browser demos

| File | Role |
|---|---|
| `scripts/flow.py` + `scripts/flow_template.html` | Build the interactive training-step data-flow page (`runs/flow.html`) from checkpoints |
| `scripts/tree.py` + `scripts/tree_template.html` | Build the interactive experiment tree (`runs/tree.html`) |
| `scripts/demo_site.py` + `demo/index.html` | Assemble the in-browser Reading-QA WASM demo into `runs/demo/` |
| `scripts/game_site.py` + `demo/game/` | Assemble the unified in-browser multi-game WASM demo (2048, 3D Cube, 9×9 Minesweeper, 8×8 Othello, sharing one 50M model) into `runs/game/` |
| `scripts/publish_pages.py` + `demo/pages-models.json` | Update `gh-pages` (without `.gguf` weights), upload model releases, and trigger the GitHub Actions Pages deploy |

## Local artifacts (gitignored)

- `data/` — tokenizer and tokenized `.bin` shards / task JSONL datasets
- `runs/<run>/` — per-run `config.json`, `log.jsonl`, `samples.md`, plus summary tables (`runs/results.tsv`, `runs/bench.tsv`, `runs/sft.tsv`, `runs/grpo.tsv`) and generated HTML/site outputs (`runs/flow.html`, `runs/tree.html`, `runs/demo/`, `runs/game/`, `runs/gguf/`)
- `ckpt/` — `.pt` checkpoints
- `prompts.txt` — fixed prompts sampled periodically during pretraining
- `tests/` — unit tests covering model, optimizers, data, eval, SFT, GRPO, quantization, tasks, tiles, and site builders (`uv run pytest`)
