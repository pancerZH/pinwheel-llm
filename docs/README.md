# Documentation

Detailed experiment results, ablations, and codebase notes for `pinwheel-llm`.

## Experiment Stages

| Stage | Focus | Headline result | Notes |
|---|---|---|---|
| 0–1 | Setup & v0 baseline | 8k BPE, FineWeb-Edu 1B baseline `1e-v0-lr2e-3` (val BPB **1.1212**), mini scaling law (`val BPB ≈ 9.32 · C^-0.052`) | [stage-0-1-baseline.md](stage-0-1-baseline.md) |
| 2 | v1 recipe & optimizer | Batch 128k, WSD, Muon + QK-Norm + zero-init + small emb init (`2e-stack-1b`, val BPB **1.0624**, −0.059 vs Stage 1); decontam check | [stage-2-recipe.md](stage-2-recipe.md) |
| 3 | v2 architecture ablations | MTP and looped layers (+ upcycling) both gain slightly at equal tokens/params but lose at equal compute → not adopted (`v2 = v1`) | [stage-3-architecture.md](stage-3-architecture.md) |
| 4 | v3 data scaling & distillation | 10B overtraining (`0.9836` val BPB) + quality cooldown (`M2`, HellaSwag **30.92** vs GPT-2 124M's 29.89); online logit KD tested | [stage-4-data.md](stage-4-data.md) |
| 5 | v4 post-training & CPU/WASM | Reading-QA SFT, GRPO (+1.5 OOD F1 over SFT), LLM-judge GRPO on XSum, GGUF `q4_0`/`q8_0` CPU & browser WASM demos | [stage-5-post-training.md](stage-5-post-training.md) |
| 6 | Verifiable-reward reasoning | Variable tracking, long multiplication, Countdown: SFT step-count wall, curriculum RL, demonstrations & digit-order ablations | [stage-6-reasoning.md](stage-6-reasoning.md) |
| 7 | Playing 2048 | Expectimax imitation, one-move lookahead (**91%** reach 2048), replay to prevent forgetting (val BPB **1.117**), why pretraining transfers | [stage-7-2048.md](stage-7-2048.md) |
| 8 | Rubik's Cube & 3-task coexistence | 8-stage 2+2 CFOP (**100.0%** strict), 3-task coexistence (English BPB **1.122** + 2048 **92.3%** + Cube **100.0%**), 31 MB `q4_0` retention | [stage-8-cube.md](stage-8-cube.md) |
| 9 | Minesweeper, 4-task coexistence & GradNorm | 9×9 Minesweeper (**93.1%** vs 95.3% teacher), 4-task scores (Cube **100%** + 2048 **90.2%** + Mines **93.1%** + BPB **1.128**), held-out pruning controls, GradNorm paused; incremental replay from the 3-task model saves 54% of the time but loses 2048's high end (reach 4096 **−8.9 pp**), closed | [stage-9-minesweeper.md](stage-9-minesweeper.md) |
| 10 | 8×8 Othello & 5-task coexistence | Bare board + D4 canonical orientation (+5–6 pp vs `ab4`); 5-task `10e` (Othello **40.3%** vs depth-4 alpha-beta, masked) with no significant regression vs 4 tasks; per-game language cost table, 10g capacity probe, 5-task capacity map | [stage-10-othello.md](stage-10-othello.md) |
| 11 | Interpretability, task interference & prefix-LM prompts | Validated tools with null controls; Othello legality circuit (computed at the later end of each line, read out by L9 row/column gates); the same far-side deficit in all four games; a prefix LM over the prompt removes it — `11d` beats `10e` on Othello (**+9.9 pp** free vs `ab4`), 2048 (**+3,750**) and Minesweeper (**+1.5 pp**) with no language cost | [stage-11-interpretability.md](stage-11-interpretability.md) |
| 12 | Transfer beyond games: tables, SQuAD, prefix-LM pretraining | Causal readers gain from question-first (table `colcmp` **+34.9 pp**, SQuAD **+4.3 F1**); bidirectional gains need rightward reading, which a 0.3B-token prefix-LM continued pretraining supplies (SQuAD question-after bidir **+5.85 F1** over a causal-pretrained control) | [stage-12-transfer.md](stage-12-transfer.md) |
| 13 | Scale-up check on Qwen3-0.6B/1.7B/4B-Base | The question-order effect holds and is stronger at scale: with the question after the table, aggregation questions are never learned (0 of 14 runs), and with it first they become learnable through a seed-dependent transition (100k tables: 1.7B **99.0%** vs **78.2%**); Qwen3 learns to read rightward without a prior, and neither bidirectional attention nor re-reading the table makes aggregation learnable | [stage-13-qwen3.md](stage-13-qwen3.md) |
| 14–15 | Teaching a skill by hand: rule variants compiled into the weights | A fine-tuned skill's ΔW is full-rank and spread over every layer (rank-64 truncation keeps ≤ 10% of EM), but a rule that recombines the model's own parts is cheap to write: on the prefix-LM `11d`, `compile_plant.py --auto` turns a rule into 2–20 added SwiGLU neurons fitted on 10 ordinary games, with no answer of the new rule and no training — Othello two-line **0.93** (base 0.29), row 0.99, column 0.96, three-line 0.76, no answer lost on the other games; on Minesweeper (open a cell only once 3 neighbours are revealed) **0.79 / 0.85** at 10 games / all (base 0.52), after adding a veto on the row label the answer is read from | [stage-14-15-skill-crafting.md](stage-14-15-skill-crafting.md) |
| 16 | Growing only the neurons a rule needs | A compiled rule's circuit grows by out-of-fold gain from 10 ordinary games: Othello's row and column rules stop at 4 neurons, the two- and three-line rules grow per-line steps (20), Minesweeper also a row-label veto (24), at the hand-built circuits' rates; sufficient statistics continue a fit on new games without the old ones (within 0.007 of a refit). Stage 17's tools on the five-skill model: a binary veto with neutral cells and the cross-layer unit lift the two-line rule to **0.956** (0.927) on three independent sets of fit games, with the other rules level; prune-grow-prune returns to the base bit for bit and keeps the column rule at 0.98 after the row rule, where pure append collapses to 0.50 | [stage-16-adaptive-growth.md](stage-16-adaptive-growth.md) |
| 17 | Game of Life: growing neurons when the world changes | A prefix-LM learns Conway's rule exactly (100% one step and over 40-generation rollouts) and keeps its language. When the world switches rule, neurons compiled from readouts of its own surprises (no rule, no labels, no training) reach HighLife **99.0%** (base 80.9), B3/S2 **99.98%**, Life without death **100%** and Day & Night **97.3%**, with text bpb unchanged. Prune-then-grow returns to Conway bit for bit and keeps neurons flat as the world alternates. Adapting takes hundreds of boards, against the million that learning took | [stage-17-game-of-life.md](stage-17-game-of-life.md) |

## Codebase & Workflows

- [codebase.md](codebase.md) — module-by-module guide (`pinwheel/`, `scripts/`, `demo/`, `tests/`), output layout (`data/`, `runs/`, `ckpt/`), and static site builders.

## Interactive Pages

- [Data-flow walkthrough](https://pancerzh.github.io/pinwheel-llm/) — tensors from real checkpoints across one training step
- [Experiment tree](https://pancerzh.github.io/pinwheel-llm/tree/) — every run, its parent, val BPB delta, and verdict
- [In-browser Reading-QA demo](https://pancerzh.github.io/pinwheel-llm/demo/) — quantized 50M QA model on CPU via WebAssembly
- [In-browser Games hub](https://pancerzh.github.io/pinwheel-llm/game/) — one shared 50M model playing 2048, 3D Cube, 9×9 Minesweeper, and 8×8 Othello live via WebAssembly
- [Game-circuit report](https://pancerzh.github.io/pinwheel-llm/othello-circuit/) — how the five-task model computes legality and safety in four games, causal vs prefix-LM
