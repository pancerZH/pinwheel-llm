# Stages 0–1: Setup & v0 Baseline

**Main metric: validation bits-per-byte (val BPB).** It measures how well the model predicts held-out text (lower is better). It does not depend on the vocabulary, but it does depend on the data, so compare runs only on the same validation set.

Stage 1 used the v0 shape (10 layers, `d_model=640`, 10 heads / 5 KV heads, `d_ff=1728`, vocab 8192, context 1024, **50.7M parameters**) with AdamW, batch 512k tokens, and a cosine LR schedule.

## Stage 0: Setup (M0) ✅

- ✅ Tokenizer: byte-level BPE with 8192 tokens, trained on 200k FineWeb-Edu documents.
- ✅ Data: TinyStories (549M train tokens) and FineWeb-Edu (1B train tokens).
- ✅ Sanity checks: initial loss 9.13 (expected ≈ ln 8192 = 9.01), and a single batch can be overfit to loss 0.0003.

## Stage 1: v0 Baseline (M1) ✅

| Step | What | Status / result |
|---|---|---|
| 1a | Train on TinyStories, 0.5B tokens | ✅ val BPB **0.517** in 0.82 h. Writes coherent short stories. Prompts about facts, math or code drift back into children's stories. |
| 1b | Learning-rate sweep on FineWeb-Edu, 100M tokens per run | ✅ Best LR **1e-3** (val BPB 1.668), with 2e-3 close behind (1.681). But at 1B tokens 2e-3 wins clearly (see 1e), so this 100M-token sweep picked the wrong LR. Warmup matters: with only 20 warmup steps, every LR ≥ 1e-3 stalled early and the sweep wrongly favored 5e-4. |
| 1c | Baseline: FineWeb-Edu, 1B tokens, warmup 100 | ✅ LR 1e-3: val BPB 1.147 in 1.64 h. That LR turned out too low (see 1e), so **the official baseline is `1e-v0-lr2e-3`: LR 2e-3, val BPB 1.1212**. Every later experiment is compared against it. Writes fluent, on-topic encyclopedia-style text, but facts are often wrong, it sometimes repeats itself, and it cannot do math or code. |
| 1d | Inference: KV cache, temperature / top-k / top-p, CLI | ✅ built during setup |
| 1e | Noise floor: the 1c config with 3 seeds, plus LR 2e-3 | ✅ Seeds 0 / 1 / 2: 1.1471 / 1.1442 / 1.1445, a spread of 0.003 (std 0.0016). A difference under about 0.005 between two runs does not count. LR 2e-3 reaches **1.1212**, 0.024 better than the seed mean, far above the noise; LR 4e-3 gives 1.1450, no better than 1e-3. So 2e-3 is the best LR and the new default. |
| side | Mini scaling law: 5M / 10M / 20M / 50M models at about 20 tokens per parameter (`scripts/scaling.sh`; the 50M point is 1c / 1e) | ✅ With the best LR per size, val BPB ≈ 9.32 · C^-0.052 (C = training FLOPs): each doubling of compute lowers BPB by about 3.6%. Best LR is 4e-3 for 5M–19M (8e-3 is worse, and worse the bigger the model) and 2e-3 for 50M (1e-3 and 4e-3 both reach about 1.145). Plot: `scripts/scaling.py`. |

### What 1a taught us

- **BPB depends on the data.** The same model scores 0.517 on TinyStories but 2.58 on FineWeb-Edu, because TinyStories uses simple words and repetitive plots.
- **No sign of overfitting, but not proven.** Train and val BPB are almost the same, and only about 60% of the training tokens were ever seen. That alone does not rule out memorization: 28% of the evaluated TinyStories val tokens sit in 64-token spans that also appear verbatim in the training file (2,350 of the 8,692 val stories have exact copies there). The val windows without such overlap score 0.5151 against 0.5171 overall, so the copies do not make val easier.

### What the scaling law taught us

- **Small models want larger learning rates.** 5M–19M models did best at 4e-3, while 8e-3 hurt more the bigger the model.
- **A sweep is done only when the best LR is inside the grid.** 2e-3 and then 4e-3 won at the edge; only 8e-3 losing closed the bracket.
- **Four points fit one power law within ±0.008 BPB** (after the 50M LR fix; ±0.016 before). The ends still sit above the line and the middle below it, by 3–5× the seed noise. Now that the 50M LR is bracketed, an irreducible-loss floor is the likelier reason, but four points cannot prove it.

### Zero-shot benchmarks

Evaluated with `pinwheel/bench.py` (HellaSwag, ARC-Easy and PIQA use `acc_norm`, BLiMP uses `acc`):

| Checkpoint | HellaSwag | ARC-Easy | PIQA | BLiMP |
|---|---|---|---|---|
| chance | 25.0 | 25.0 | 50.0 | 50.0 |
| 1a, TinyStories | 26.5 | 27.0 | 51.9 | 62.7 |
| 5M / 10M / 20M (scaling law) | 26.2 / 26.7 / 26.9 | 32.7 / 33.3 / 35.2 | 52.9 / 53.1 / 55.5 | 63.9 / 67.0 / 69.5 |
| 50M, LR 1e-3, seeds 0 / 1 / 2 | 27.4 / 27.2 / 27.2 | 37.8 / 37.9 / 38.0 | 58.1 / 56.5 / 56.5 | 73.9 / 74.2 / 73.0 |
| 50M, LR 4e-3 | 27.4 | 37.8 | 57.3 | 74.9 |
| **50M, LR 2e-3 (baseline)** | **27.6** | **38.1** | **57.5** | **74.2** |
| OpenAI GPT-2 124M (reference) | 29.9 | 40.5 | 62.5 | 82.5 |

What the benchmarks taught us:

- **Every score rises with model size**, and an untrained model gets chance (26.3 on HellaSwag), so the harness works.
- **They are much noisier than val BPB.** Across seeds, PIQA moves 1.6 points and BLiMP 1.1. LR 2e-3 beats 1e-3 by 0.024 BPB, far above the noise, but by only 0.2–0.4 points on HellaSwag, within the noise. So val BPB stays the main metric and the benchmarks are a sanity check.
- **HellaSwag is 27.6; GPT-2 124M scores 29.9 on the same harness, so the stretch goal needs 2.3 more points.** llm.c reports 29.55 for GPT-2 because it normalizes by tokens instead of bytes; our harness reproduces that number exactly under llm.c's protocol, so the two rulers differ only in that choice.
- GPT-2 is scored in fp32, the precision it was trained in (`scripts/gpt2_ref.py`, which also adds SciQ 68.2 and LAMBADA 33.7). Under the bf16 autocast our runs use, its HellaSwag rises to 30.3, while our bf16-trained models move by under 0.1 point between the two precisions; fp32 keeps the comparison fair.
- **On our main metric, the 4B-token run already ties GPT-2 124M**: on the same validation text (each 1024-token window decoded and re-tokenized per document by GPT-2's own tokenizer; the same pipeline reproduces 1.0250 for our model), GPT-2 reaches 1.0287 val BPB against our 1.0250, a 0.004 gap inside the noise floor. The text is FineWeb-Edu, the same distribution we train on and not GPT-2's WebText, so this is a home-field tie; on the downstream tasks GPT-2 is still ahead everywhere except ARC-Easy.
- TinyStories teaches grammar (BLiMP 62.7) but no world knowledge (the other three are at chance).
