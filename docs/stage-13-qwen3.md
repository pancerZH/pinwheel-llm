# Stage 13: Do the Findings Hold on Qwen3? (0.6B–4B Base, Tables, SQuAD, Prefix-LM Continued Pretraining)

Goal: check the stage 10–12 account of the causal mask on models 10–80 times larger than pinwheel's 50M. The test is only the predictions specific to that account. "Bidirectional attention helps large models" is already known (Bitune; the 8.6B and 34B document encoders), so it is not re-reported here. Every prediction was registered before its result. The short version:

- **The phenomena transfer.** The question-order effect (T1) holds on Qwen3 and is stronger there. The switch shock exists. Prefix-LM continued pretraining removes most of it at no causal cost.
- **One mechanism does not.** "Without a rightward-reading prior, fine-tuning cannot learn to read rightward" (B) is false on Qwen3: its bidirectional models read rightward heavily after ordinary SFT.
- **The remedies are worth less.** No bidirectional model and no read-twice layout learned the aggregation questions that a question-first layout makes learnable.
- **T1 is better described as learnability than as accuracy.** With the question after the table, a causal model never learned the aggregation questions in any cell. With the question first, it learned them through an abrupt, seed-dependent transition.

## What Was Tested

Five statements carried over from stages 10–12:

- **A.** A causal model with the question after the context does worse, and more so with more conditions (T1). If the cause is a workspace bottleneck (per-row judgments squeezed into the few positions after the question), the penalty should shrink with scale.
- **B.** Switching a causal base to a prefix LM causes a *switch shock*: the answer loss jumps at step 0 (+0.76 nats on M2, +0.05 on the 12c prefix-LM base). Fine-tuning then fails to learn cross-segment rightward reading within 2 epochs, for lack of a rightward prior.
- **C.** A bidirectional model has two rightward routes: across segments (the context reads the later question, equivalent to moving the question first) and inside the context (which question-first cannot replace).
- **D.** A short prefix-LM continued pretraining removes the switch shock and gives the bidirectional gain within 2 epochs, at almost no cost to causal use.
- **E** (50M, 13z). Prefix-LM continued pretraining also cures basin lock-in on warm starts.

### Predictions (Registered Before Results)

| | Prediction |
|---|---|
| **Z1** | 50M, warm start from a causal table model on the prefix-LM base P: still no rerouting (`t->q` cut < +0.1; non-`rank` bidirectional − causal ≤ +2 pp). |
| **S1** | At every Qwen3 scale, the zero-shot switch shock is ≥ +0.3 nats. |
| **S1b** (low confidence) | The shock does not vanish with scale: 4B's is at least half of 0.6B's. |
| **S2** | With no training (3-shot), a causal model gives the gold answer a lower loss with the question first. |
| **S3** (T1) | At every scale, causal question-first beats question-after, by more on cross-row questions than on single-row lookups, with the gap growing from `count1` to `count3`. |
| **S4** | At equal data and difficulty, the question-after penalty (in miss) is larger at 0.6B than at 1.7B, and grows with the number of rows. |
| **S5** | Original base, SQuAD, 2 epochs, question after: bidirectional − causal < +1.5 F1; cross-segment rightward cut < +0.05; within-passage rightward cut > 0; question-first gain for bidirectional ≥ +3 F1. |
| **S6** | Every rightward cut on a causal model is exactly 0 (a check on the measurement code). |
| **S7** | P − C val BPB ≤ +0.005, HellaSwag within ±0.5 pp, BLiMP drop ≤ 1 pp; neither P nor C loses more than 1 pp on HellaSwag, ARC-e, PIQA or BLiMP against the original base. |
| **S8** | After 0.1B tokens of continued pretraining, the switch shock is ≤ +0.1 on P and ≥ +0.3 on C. |
| **S9** | SQuAD, 2 epochs, question after, bidirectional: P − C ≥ +2 F1; on P, bidirectional − causal ≥ +3 F1; P relies more than C on the cross-segment rightward cut. |
| **S10** | Used causally, P and C are within ±1 F1 of each other. |
| **R1** (13e) | Re-reading the table after the question (T, Q, T) comes close to question-first: no more than one fewer seed learns aggregation, and the mean aggregation EM is within 0.10 of question-first's. |
| **R2** (13e) | Reading the table twice before the question (T, T, Q) stays close to question-after: no seed learns aggregation, and the mean is within +0.10 of question-after's. |
| **R3** (13e, low confidence) | On every seed, re-reading beats reading twice in total EM. |

## Setup

- **Models.** Qwen3-0.6B-, 1.7B- and 4B-Base: standard global causal attention in every layer, GQA, RoPE, SwiGLU, QK-Norm, the same structure as pinwheel v1, so all of pinwheel's tools run on them unchanged.
  - `scripts/qwen3_import.py` converts the Hugging Face weights. The logits match transformers exactly in fp32.
  - The ChatML tokens of the Base models were never trained: their embeddings equal those of unused tokens. Prompts therefore use a plain-text template, `<|endoftext|>…\nAnswer: <answer>\n`, and the prefix boundary is given by position.
  - 4B is measured without training only (13a). 4B training (13d) was dropped once 1.7B showed how little the remedies recover.
  - 0.6B was trained on 16 GB cards, 1.7B on a rented H100 80 GB (full-parameter AdamW, about 21.6k tokens/s).
- **Tables.** Labeled tables from stage 12 (`table_data.py --labeled`), with `--rows 8/16/32` as a difficulty knob. There are 13 question kinds and both orders, with identical text.
  - Training: 20k or 100k tables, 1 epoch, batch 64, AdamW at lr 3e-5. lr 1e-4 was worse (1.7B: 57.7% against 67.2%; 0.6B: 33.1% against 58.0%).
  - Evaluation: 13,000 items, 1,000 per kind, scored by exact match and by miss = 1 − P(answer).
  - **Aggregation EM** is the mean exact match on `colcmp` and `count1–3`, the kinds that need every row checked. A run has **learned** aggregation when this is ≥ 0.75.
- **SQuAD.** 2 epochs, AdamW at lr 1e-5 (1.7B dev F1: 87.66 at 1e-5, 87.01 at 3e-5). F1 is reported on a 4,824-question dev split and on the 10,566 squad-val questions. Differences use a paired bootstrap over questions.
- **13c continued pretraining** (`pinwheel/train.py`, as in 12c). 1.7B, 100M tokens of FineWeb-Edu, AdamW at lr 3e-5 with a 1 − √ decay to 0.
  - P: half of every step's micro-batches are prefix-LM.
  - C: all causal, on the same data windows.
  - Weights were saved every 25M tokens for a dose curve.
- **Switch shock** (`scripts/shock.py`). With no training, the gold-answer loss is measured under the prefix-LM mask minus the loss under the causal mask, on the same items.
- **Attention cuts** as in stage 12 (`table_eval.py block`): the rise in miss when one class of edges is masked at inference.
  - `t->q`: table reads question.
  - `q->t`: question reads table.
  - `t->t right`: rightward inside the table.
  - `right`: every rightward edge.
- **Seeds.** A seed fixes the order of the training data. Key 1.7B cells have 3–5 seeds, and 13e has 3.

## Results by Prediction

| | Verdict | Evidence |
|---|---|---|
| Z1 | **Mostly holds** (the non-`rank` gain sits at the +2 pp bound; E holds only within the table) | bidirectional − causal: +4.2 / +4.7 / +3.2 pp overall, +1.9 to +2.2 pp outside `rank`. `t->q` cut +0.060 / +0.068 / +0.014 (M2 warm starts: +0.01). The P base did pick up rightward reading *inside* the table: `t->t right` +0.083–0.089, against M2's +0.028. |
| S1 | **Holds** | Zero-shot shock, SQuAD / tables: 0.6B **+3.20 / +2.22**, 1.7B +1.88 / +1.48, 4B +0.63 / +0.34. |
| S1b | **Fails** | The shock falls fast with scale: 4B's is 15–20% of 0.6B's. This fits LLM2Vec's observation that a 7B model tolerates bidirectional attention with no training. |
| S2 | **Fails at every scale** | With 3 shots, question-first gives the gold answer a *higher* loss: 0.6B +0.32 (SQuAD) / +1.35 (tables), 1.7B +0.64 / +0.23, 4B +0.06 / −0.02. A Base model's layout prior (passage, then question) outweighs the computational advantage before any training. After SFT on the same template, question-first wins by up to 24 pp, so the prediction was mis-specified rather than T1 wrong. |
| S3 | **Holds, reframed** | Question-first is never worse. The whole gap is on cross-row kinds; single-row lookups differ by 0–2 pp. 1.7B seed 0: `colcmp` **22.7 → 97.6%** (+74.9 pp), `count1–3` +52 to +63. The gap is not monotone from `count1` to `count3`. It is a difference in *what can be learned*, not a stable effect size (next section). |
| S4 | **Fails as registered; the measure is unfit** | 1.7B's penalty (miss −0.276) exceeded 0.6B's (−0.117). A fixed-data gap appears only on kinds that one order learns and the other does not, so it mixes in learnability. Rows behave the same way: at 32 rows neither order learns aggregation at either scale, and the gap shrinks to famax only. |
| S5 | **First clause holds; the mechanism behind it fails** | 0.6B SQuAD: bidirectional − causal **+0.08 F1** [−0.57, +0.72] (near ceiling). But on tables, original-base bidirectional models read the question to their right heavily: `t->q` cut +0.52 (0.6B), +0.49 / +0.29 (1.7B). The 50M SQuAD figure was +0.021. SQuAD cuts and bidirectional question-first were not run. |
| S6 | **Holds** | 0.6B causal: `t->q`, `t->t right` and `right` cuts are all exactly +0.0000; `q->t` is +0.437. |
| S7 | **Holds** | P − C: val BPB **+0.0018**, HellaSwag −0.02 pp, BLiMP −0.31 pp. Against the original base, every benchmark of P and C is within 1 pp (largest: P on ARC-e, −0.93 pp). |
| S8 | **C clause holds; P clause misses its threshold** | At 100M tokens the shock is P **+0.29 / +0.30** (SQuAD / tables) and C +2.00 / +1.91. P removes about 85% of the shock but stays above +0.1. The dose was small: 100M tokens is 0.06× the parameter count, against 6× at 50M. |
| S9 | **Fails** | SQuAD, 1.7B dev F1: P bidirectional − C bidirectional **+0.64** [+0.13, +1.15]; on P, bidirectional − causal +0.63 [+0.12, +1.14]. SQuAD is at ceiling. The cut clause is reversed on tables: C relies on `t->q` at least as much as P in 3/3 seeds, and P relies more on `q->t` in 3/3. |
| S10 | **Holds** | SQuAD: P causal − C causal **−0.03 F1** [−0.42, +0.34]. Tables: P causal − original causal −0.5 pp [−1.2, +0.2]. The extra causal loss P showed with no training (+0.15–0.17 nats against C) disappears after SFT. |
| R1 | **Fails** | Mean aggregation EM 0.498 against question-first's 0.767 (threshold 0.667); 0/3 seeds learned. |
| R2 | **Holds** | 0/3 learned; mean 0.495 against question-after's 0.430 (threshold 0.530). |
| R3 | **Holds** | Re-read beats read-twice in total EM on every seed: +3.8, +1.4, +7.0 pp. |

## T1 at Scale: Learnable or Not

On 1.7B, 16 rows and 20k tables, a second seed of the question-first run reached 69.0% instead of 91.0%. The measurement checked out: the step-0 dev loss was identical (1.802), on the same dev set. The difference lies entirely in the aggregation kinds (`colcmp` 0.22 against 0.98, `count1` 0.30 against 1.00), and it comes from the learning dynamics. Aggregation dev loss:

| 1.7B, 16 rows, 20k | Step 100 | 200 | 300 | 313 (end) | Aggregation EM |
|---|---|---|---|---|---|
| question first, s0 | 0.56 | 0.28 | **0.04** | 0.03 | 0.990 |
| question first, s1 | 0.72 | 0.57 | 0.53 | 0.53 | 0.304 |
| question first, s2 | 0.61 | 0.53 | **0.17** | 0.15 | 0.849 |
| question first, s3 | 0.66 | 0.56 | 0.44 | 0.42 | 0.422 |
| question first, s4 | 0.65 | 0.59 | 0.52 | 0.51 | 0.304 |
| question after, s0–s2 | 0.59–0.69 | 0.51–0.56 | 0.47 | 0.46 | 0.375–0.383 |

A question-first run sits on a plateau, then drops abruptly at a seed-dependent step. A question-after run plateaus at 0.46 and stays there. This is the bimodality seen at 50M in stage 12. A single-seed "question-first gain" is one draw from that distribution: +23.9 pp on seed 0, +1.8 on seed 1.

Across every cell (aggregation EM per seed; bold where learned):

| Model | Rows | Tables | Question first | Question after |
|---|---|---|---|---|
| 0.6B | 8 | 20k | **0.815** / 0.749 / 0.738 (`count` learned 3/3, `colcmp` 0/3) | 0.427 / 0.429 / 0.433 |
| 0.6B | 16 | 20k | 0.331 / 0.271 / 0.264 | 0.263 / 0.295 / 0.273 |
| 0.6B | 16 | 100k | **0.971 / 0.999** | 0.493 / 0.515 |
| 0.6B | 32 | 20k | 0.202 | 0.210 |
| 1.7B | 16 | 20k | **0.990** / 0.304 / **0.849** / 0.422 / 0.304 | 0.377 / 0.383 / 0.375 |
| 1.7B | 16 | 100k | **0.978** | 0.530 |
| 1.7B | 32 | 20k | 0.212 | 0.231 |

- **Question after never learns aggregation.** That holds in all 14 question-after runs: both scales, 8 to 32 rows, 20k and 100k tables.
- **Question first can, when the budget allows.** At 100k tables it learns every time, and the total gap *widens* with data: 0.6B +11.1 pp at 20k becomes **+20.7 pp** at 100k (96.5 against 75.8%), and 1.7B reaches **+20.8 pp** (99.0 against 78.2%). At 100k, question-after still has `colcmp` at 0.30 (1.7B) and 0.31 (0.6B). So T1 is not "slower learning": more data separates the orders further.
- **Other kinds are seed-dependent too.** With 0.6B, 8 rows and the question after, `argmax` was 0.92 / 0.22 / 0.65 across seeds. Seed 1 named valid but wrong rows, so this is not a format failure. With the question first it was 0.98–0.99 every time.

## Read Twice (13e)

Just Read Twice (Arora et al. 2024, arXiv 2407.05483) shows that repeating the input closes the recall gap of fixed-memory recurrent models. Its prompts also add the question before the first copy, so ordering and repetition are mixed. Here the two are separated, on 0.6B, 8 rows, 20k tables. The cell was fixed before any 13e result. The read-twice sets match the question-after sets item by item, and 8 rows twice is shorter than 16 rows once, so nothing is truncated.

| Layout | Aggregation EM (s0 / s1 / s2) | Mean | `famax` | `rank-early` | Total EM | Final aggregation dev loss |
|---|---|---|---|---|---|---|
| T, Q (question after) | 0.427 / 0.429 / 0.433 | 0.430 | 0.50 / 0.20 / 0.40 | 0.45 / 0.20 / 0.19 | 68.6 / 46.0 / 56.1 | 0.44–0.45 |
| T, T, Q (read twice) | 0.532 / 0.491 / 0.461 | 0.495 | 0.54 / 0.53 / 0.56 | 0.75 / 0.67 / 0.52 | 77.5 / 75.0 / 71.0 | 0.37–0.42 |
| T, Q, T (re-read) | 0.524 / 0.494 / 0.477 | 0.498 | **0.95 / 0.75 / 0.86** | 0.79 / 0.65 / 0.72 | 81.3 / 76.4 / 78.0 | 0.37–0.40 |
| Q, T (question first) | **0.815** / 0.749 / 0.738 | 0.767 | 0.94 / 0.96 / 0.95 | 0.70 / 0.69 / 0.71 | 88.3 / 87.0 / 86.5 | 0.18–0.24 |

Each kind responds differently:

- **`famax` depends on order.** Re-reading recovers question-first's level; reading twice does not.
- **`rank` depends on repetition.** Either way of repeating reaches question-first's level.
- **Aggregation responds to neither.** Re-read and read-twice are the same (0.498 against 0.495), both only 0.07 above question-after, and no seed learns. The second copy of the table *is* encoded after the question, yet it does not make aggregation learnable within this budget.

So for aggregation, T1 is not just "the table was encoded without knowing the question". Question-first gives something that re-reading does not. Two candidate reasons, neither tested:

- The second copy repeats the first token for token, so the model may copy the first copy's question-blind representations, induction-style, instead of computing new ones.
- The longer, more repetitive sequence may push the transition beyond 313 steps.

## Bidirectional Attention on Qwen3

**The switch shock shrinks with scale.** All shocks below are zero-shot, with the question after, in nats per answer token.

| Base | SQuAD | Tables |
|---|---|---|
| 50M M2 | +0.795 | (cannot do the task) |
| 50M P (12c) | +0.024 | |
| Qwen3-0.6B | +3.20 | +2.22 |
| Qwen3-1.7B | +1.88 | +1.48 |
| Qwen3-4B | +0.63 | +0.34 |
| 1.7B + P, 25M / 50M / 75M / 100M tokens | +0.51 / +0.30 / +0.23 / +0.29 | +0.43 / +0.36 / +0.26 / +0.30 |
| 1.7B + C, 25M / 50M / 75M / 100M tokens | +1.89 / +2.05 / +1.99 / +2.00 | +1.85 / +1.97 / +1.90 / +1.91 |

Most of P's reduction happens within the first 25M tokens. C does not reduce the shock at all, so P's effect comes from the prefix-LM objective. The 25–75M points come from runs whose learning rate had not finished decaying, so they are approximate.

**Tables, bidirectional, question after.** 1.7B, 16 rows, 20k tables, total EM:

| Arm | s0 | s1 | s2 | Aggregation EM |
|---|---|---|---|---|
| original, causal | 67.1 | 67.2 | 67.4 | 0.38 |
| original, bidirectional | 68.3 | 71.9 | 69.7 | 0.33–0.35 |
| C, bidirectional | 69.9 | 72.6 | 73.9 | 0.33–0.37 |
| P, bidirectional | 74.2 | 76.6 | 73.6 | 0.39–0.42 |
| original, causal, question first | 91.0 | 69.0 | 86.9 | 0.30–0.99 |

- P beats the original base by **+5.9 / +4.7 / +3.9 pp** on every seed. Part of that is continued pretraining as such: C also beats the original by +1.6 / +0.8 / +4.2 pp.
- The prefix-LM-specific part, P − C, is +4.3 / +4.0 / −0.3 pp. It holds on 2 of 3 seeds, so it is not robust.
- The gains are on `famax` and `rank`. **None of the 9 bidirectional runs learned aggregation**, which 2 of 3 question-first seeds did.
- At 0.6B, bidirectional − causal is +2.45 / +4.65 / +0.6 pp.
- This is at a small dose (100M tokens of continued pretraining, 313 SFT steps). It does not show that bidirectional attention is inherently worse than question-first.

**Qwen3 learns to read rightward without a prior.** Rise in miss when cut; 16 rows, 20k tables, question after:

| Model | `t->q` | `q->t` | `t->t right` | `right` |
|---|---|---|---|---|
| 0.6B original, bidirectional, s1 | +0.52 | +0.05 | +0.29 | +0.49 |
| 0.6B original, causal, s1 | 0 | +0.44 | 0 | 0 |
| 1.7B original, bidirectional, s1 / s2 | +0.49 / +0.29 | +0.12 / +0.25 | +0.29 / +0.22 | +0.36 / +0.30 |
| 1.7B P, bidirectional, s0 / s1 / s2 | +0.14 / +0.45 / +0.19 | +0.45 / +0.37 / +0.35 | +0.17 / +0.25 / +0.14 | +0.26 / +0.33 / +0.20 |
| 1.7B C, bidirectional, s0 / s1 / s2 | +0.38 / +0.48 / +0.54 | +0.24 / +0.25 / +0.20 | +0.23 / +0.26 / +0.33 | +0.38 / +0.39 / +0.51 |

- **Every Qwen3 bidirectional model reads the question to its right, whatever the base, and none stalls.** At 50M, most cold bidirectional table runs stalled on a plateau, and only the one that fully learned rerouted (`t->q` +0.74). On SQuAD at 2 epochs the 50M model barely read rightward (+0.021). B described the small model.
- **P keeps more of the causal route; C reroutes more.** P relies more on question-reads-table and C more on table-reads-question, in 3/3 seeds each. This is the opposite of S9's cut clause.
- **A cut measures reliance, not benefit.** C relies on rightward reading the most and gains the least.

**SQuAD is at ceiling.** 1.7B dev F1 / squad-val F1:

| Arm | Original | P | C |
|---|---|---|---|
| causal | 87.66 / 93.59 | 87.61 / 93.92 | 87.64 / 93.86 |
| bidirectional | — | 88.24 / 94.34 | 87.60 / 93.99 |

squad-val is about 6 F1 above the held-out dev split, which suggests it was seen in pretraining. 0.6B: causal 86.47 / 92.05, bidirectional 86.56 / 92.04.

**Continued pretraining costs nothing measurable.** Benchmarks after 100M tokens (13c):

| Base | HellaSwag | ARC-e | PIQA | BLiMP | val BPB |
|---|---|---|---|---|---|
| original | 0.6512 | 0.7618 | 0.7552 | 0.8153 | 0.7657 (step 0) |
| P | 0.6495 | 0.7525 | 0.7541 | 0.8278 | 0.7626 |
| C | 0.6497 | 0.7559 | 0.7524 | 0.8309 | 0.7608 |

## Conclusions

1. **The phenomena extrapolate.**
   - With the question after the table, a causal model never learns aggregation in any tested cell. With the question first, these questions become learnable through an abrupt transition whose timing depends on seed, data and size. More data widens the gap.
   - The switch shock exists at every scale.
   - Prefix-LM continued pretraining removes about 85% of the shock and costs nothing in causal use.
2. **One mechanism does not extrapolate.** B is false on Qwen3: bidirectional fine-tuning alone teaches 0.6B and 1.7B to read rightward across segments. The switch shock also falls steeply with scale (4B: 15–20% of 0.6B). What scale removes is the obstacles to the bidirectional remedy, not the question-order bottleneck, which is larger at 1.7B than at 0.6B.
3. **The remedies are worth less at scale.** Bidirectional attention, with or without the prefix-LM base, improves `famax` and `rank` but not aggregation. Re-reading the table after the question fixes `famax` but not aggregation either. In practice, putting the question first is the fix for these tasks. The bidirectional result holds at this continued-pretraining dose (0.06× the parameter count) and SFT budget, and may not hold beyond them.
4. **T1 needs a sharper mechanism for aggregation.** Re-reading does not reproduce question-first (R1 fails). So "the table is encoded without the question" is not the whole story for questions that need every row.

## Limitations

- **One model family** (Qwen3) and synthetic tables. SQuAD was at ceiling and probably contaminated, so it decides nothing.
- **Few seeds.** Most cells have 1–3 seeds; the key 1.7B question-first cell has 5. Learnability is bimodal, so its rates are rough.
- **4B was not trained**, and the continued pretraining stopped at 100M tokens.
- **Cuts are out-of-distribution interventions.** They bound reliance on a route, not its value.

## Open Questions (Not Run)

- **Dependencies that no reordering removes.** Here every dependency runs from the question into the context, so moving the question first removes it. Prefix-bidirectional attention should be irreplaceable where the context depends on itself forward: use before definition, pointers into later rows, cyclic references.
  - Design: a synthetic table whose rows refer to later rows by name, with the reference depth as a knob.
  - Arms: causal (both orders), prefix-bidirectional, and causal with a chain of thought that writes the intermediate values. A chain of thought is the realistic competitor, since writing state out amounts to a second read.
- **Why re-reading fails on aggregation.**
  - Shuffle the row order of the second copy, which breaks token-for-token copying.
  - Train re-read at 100k tables.
  - If shuffling helps, the copy shortcut is the cause. If only 100k helps, the transition was simply slower.

## Reusable Tools

- **Tables with difficulty knobs.** `scripts/table_data.py` builds tables with `--rows` 8/16/32, `--orders after,before,reread,double` and `--labeled`. Paired items have identical text across orders.
- **Attention cuts.** `scripts/table_eval.py block` gives the rise in miss per edge class. It is exactly 0 for rightward cuts on causal models.
- **Zero-training switch shock.** `scripts/shock.py` gives bidirectional − causal answer loss at 0 and 3 shots, with no training.
- **Qwen3 as pinwheel checkpoints.** `scripts/qwen3_import.py` converts the weights. The chunked cross-entropy (`ce_chunk`) and answer-position projection fit 1.7B evaluation in 16 GB.

## Reproduce

```bash
uv run python scripts/qwen3_import.py 1.7B --check                    # ckpt/qwen3-1.7b-base.pt, logits vs transformers
uv run python scripts/shock.py ckpt/qwen3-1.7b-base.pt                # 13a switch shock and question-order effect
uv run python scripts/table_data.py --labeled --rows 16 --train 20000  # 13b tables (both orders)
uv run python scripts/table_data.py --labeled --orders reread,double   # 13e read-twice sets (8 rows)
uv run python -m pinwheel.sft --base ckpt/qwen3-1.7b-base.pt --run RUN \
    --train_set table-labeled-r16-after-train-20k --dev_set table-labeled-r16-after-dev \
    --epochs 1 --batch_size 64 --micro_batch 16 --optimizer adamw --lr 3e-5 --seed 0 \
    --dev_by_subset true --max_new_tokens 8                           # before for question first; --bidir_prompt true for bidirectional
uv run python scripts/table_eval.py run ckpt/RUN.pt --set table-labeled-r16-after-eval --limit 13000 --out OUT.jsonl
uv run python scripts/table_eval.py compare A.jsonl B.jsonl           # paired by table
uv run python scripts/table_eval.py block ckpt/RUN.pt --set table-labeled-r16-after-eval --limit 13000
uv run python scripts/table_eval.py curves runs/RUN/log.jsonl         # per-kind dev loss: when each kind is learned
uv run python -m pinwheel.train --data_dir data/qwen3/fineweb-edu --init_from ckpt/qwen3-1.7b-base.pt \
    --arch_from_init true --ce_chunk 1024 --prefix_frac 0.5 --max_tokens 1e8 --optimizer adamw --lr 3e-5 \
    --warmup_steps 50 --cooldown_frac 1.0 --run 13c-q1.7b-P-100m                    # 13c base P (prefix_frac 0 for C)
```
