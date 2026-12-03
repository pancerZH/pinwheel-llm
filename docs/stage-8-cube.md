# Stage 8: Playing 3×3×3 Rubik's Cube & 3-Task Coexistence (M8)

Goal: test whether the same 50.7M model (`M2`) can learn a deterministic 3D group-theory puzzle (Rubik's Cube via CFOP) and coexist with both English and 2048 without forgetting.

## Setup

- **Simulator & notation (`pinwheel/cube.py`):** fixed orientation (White D, Yellow U, Green F) with only the 18 outer-face turns (`U D F B L R` × `{none, ', 2}`), derived directly from 3D coordinates.
- **Tokenization:** 54 stickers written as 6 face lines of space-separated uppercase letters (`W Y G B R O`) — strictly **1 sticker = 1 token** in `tok8192`, disjoint from 2048's lowercase `a..p`. Prompt length is 84 tokens; longest answer (PLL + `<|end|>`) is 40 tokens (`MAX_NEW_TOKENS = 48`).
- **Interaction:** stage-by-stage self-tagged CFOP (`Question: Next stage?` → `<Stage>: <Singmaster moves>`). The model identifies the current stage itself and outputs the full stage sequence; the simulator applies it and feeds back the updated 54 stickers.
- **Evaluation (`scripts/cube_eval.py`):** 1,000 uniformly sampled legal cubes (disjoint seeds `20,000,000+`), reporting both **strict 1-shot-per-stage** (primary metric) and **retry-allowed** (up to 15 stage calls), plus isolated per-stage accuracy on teacher-reached states.

## 8a: 7-Stage Baseline & The Cross Bottleneck

Exact lookup tables for 7 stages: Cross (4 white edges jointly, 190,080 states via BFS, mean 5.76 HTM), F2L-1..4 (`[384, 294, 216, 150]` states, shortest over CFOP macros), OLL (216 states, pure 6-face), and PLL (288 states, pure 6-face). Teacher mean: 58.05 HTM.

Training `8a-cube-200k` from `M2` on 200k uniform cubes (1.39M stage items, 1 epoch, 0.38 h):

- **Strict 1-shot solve rate:** **30.4% ± 2.9 pp** (304/1000); **retry-allowed:** **60.1% ± 3.0 pp** (601/1000, +297 recovered).
- **All 696 strict failures occurred on Cross.** Isolated accuracy on F2L-1..4, OLL, and PLL was **100.0% across all 5,971 stage checks** (0 errors).
- On Cross (190,080 states, ~37% unseen in 200k cubes), the model solved 30.4% vs 23.0% exact teacher match — 7.4% were valid alternative Cross solutions — confirming generalization rather than pure lookup, while highlighting the 500× state-space gap between joint Cross and the remaining stages.

## 8b: 2+2 Cross Decomposition (Single-Task Upper Bound)

Rather than scaling brute-force Cross memorization (which consumes capacity needed for multi-task coexistence), Cross was split 2+2:

- **Cross-1 (DF + DR):** exact BFS over all **528** states (mean 3.31 HTM, max 5).
- **Cross-2 (DB + DL, preserving DF + DR):** exact shortest-HTM over `<U, L, B>` plus FR extraction macros covering all **360** states (mean 4.50 HTM, max 8).
- Total effective sub-states across all 8 stages drops from 191,628 to **2,436**, adding only ~2.3 HTM (teacher mean 60.08 HTM).

Single-task upper bound `8b-cube8-200k` (200k uniform cubes = 1.59M stages, 1 epoch, 0.42 h):

- **Strict 1-shot solve rate:** **100.0% (1000/1000)**, mean 60.08 HTM, 100.0% exact teacher match across all 8 stages (7,962/7,962 calls).
- **Forgetting:** FineWeb-Edu `val_bpb` degrades from 1.014 to **6.546**; free English continuations collapse into repeated cube notation (`303.4` face tokens / 1000 generated tokens).

## Multi-Stream SFT & 890k Weight Sweep

Because 2048 answers are 2 tokens while CFOP stage answers are 13–40 tokens, pooling them into one token-averaged batch weights cube gradients ~8–10× above 2048. `pinwheel/sft.py` was extended with separate per-stream mean losses (`L_tiles + w · L_cube + 0.1 · L_replay`).

890k-tiles probe sweep (3,481 steps, M2 base, `replay 0.1`):

| Run | `aux_weight` | Cube Strict / Retry (1000) | 2048 `dev_loss` | 2048 (400 games, screening) | val BPB |
|---|---|---|---|---|---|
| `7l-replay8-w0.1` | 0 | 0% | — | 74.3% *(1200 games)* | 1.100 |
| `8b-tri-small-w0.05` | 0.05 | 10.0% / 70.4% | 0.2138 | 68% / 33.2k | 1.1019 |
| **`8b-tri-small-w0.2`** | **0.2** | **98.3% / 100.0%** | **0.2068** | **67% / 31.8k** | **1.1060** |
| `8b-tri-small-w1` | 1.0 | 99.9% / 100.0% | 0.2134 | 61% / 29.5k | 1.1178 |

`aux_weight = 0.2` was selected for full-scale training.

## Full 3-Task Coexistence & 2×2 Factorial Matrix

`8b-tri-fresh-w0.2` trains from `M2` on 4.68M fresh 2048 lookahead decisions (bs 256, 18,273 steps) + 300k fresh 8-stage cubes (2.39M items, `aux_bs 128`, ~0.98 epoch zero-repeat, `w = 0.2`) + `anneal-m2` replay (`8 × 1024`, `λ = 0.1`). A 2-task Language + Cube control (`8b-cube8-replay`) completes the 2×2 factorial:

| Model (from 50.7M M2) | Cube Strict (1000) | 2048 / 4096 / Mean (1200 paired) | val BPB | HellaSwag | Free-text leak (moves / cube faces per 1k tok) |
|---|---|---|---|---|---|
| M2 (language only) | 0% | — | **1.014** | **30.9%** | 1.40 / 6.87 (max run 1) |
| `8b-cube8-200k` (cube only) | **100.0%** | — | 6.546 | — | 0.00 / 303.4 (broken) |
| `7d-after-fresh` (2048 only) | 0% | 90.33% / 52.08% / 53.99k | 9.65 | 25.6% | 972 / — (broken) |
| `8b-cube8-replay` (lang + cube) | **100.0%** | — | **1.1020** | **29.15%** | 1.36 / 8.26 (max run 1) |
| `7l-fresh-replay` (lang + 2048) | 0% | 91.00% / 54.33% / 53.60k | **1.117** | **28.7%** | 1.21 / — (max run 1) |
| **`8b-tri-fresh-w0.2` (3-task)** | **100.0%** | **92.25% / 57.17% / 55.23k** | **1.1220** | **28.24%** | **1.01 / 7.64 (max run 1)** |

- **Paired 95% CI comparisons:**
  - Cube vs `8b-cube8-200k`: 0 discordant pairs in 1,000 cubes (95% upper bound on the absolute difference: 0.30 pp).
  - 2048 vs `7l-fresh-replay` (1200 paired seeds): score `+1,634 ± 2,086 (p = 0.12)`, reach 2048 `+1.25 ± 2.25 pp (p = 0.28)`, reach 4096 `+2.83 ± 4.00 pp (p = 0.16)` — no degradation.
  - 2048 vs `7d-after-fresh` (1200 paired seeds): reach 4096 **`+5.08 ± 3.86 pp (p = 0.0098)`**.
- **2×2 takeaway on language cost:** going from M2 (1.014) to any single game with replay already pays `+0.088` (cube) to `+0.103` (2048) BPB — largely a one-time SFT optimization tax from leaving the cooldown minimum. Adding the second game on top costs only **`+0.005` BPB** (`1.117 → 1.1220`).
- **Note on ΔW cosine geometry (`scripts/delta_svd.py`):** raw Frobenius cosine between single-task ΔW matrices does **not** separate same-task from cross-task updates: two runs of the same 2048 task (`7d-after-fresh` vs `7l-fresh-replay`) have ΔW cosine `+0.010`, lower than 2048 vs cube (`+0.035`).

## GGUF Quantization Retention (3-Task)

Exported via `pinwheel.cpu export ckpt/8b-tri-fresh-w0.2.pt`:

| Format | File size | Cube Strict / Retry (1000) | 2048 / 4096 / Mean (400 games) | val BPB |
|---|---|---|---|---|
| bf16 | 101 MB | 100.0% / 100.0% | 92.25% / 57.17% / 55.23k *(1200)* | 1.1220 |
| **`q8_0`** | **52 MB** | **100.0% / 100.0%** | **94% / 56% / 57.20k** | **1.1221** |
| **`q4_0`** | **31 MB** | **99.4% / 100.0%** *(6 PLL errors, all recovered)* | **92% / 56% / 54.88k** | **1.1399** |
