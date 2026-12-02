# pinwheel-llm

A ~50M-parameter English language model trained from scratch on one RTX 5070 Ti (16 GB), for learning.
The idea is to add one technique at a time and understand every part. Beating state-of-the-art results is not the goal.

**Main metric: validation bits-per-byte (val BPB).** It measures how well the model predicts held-out text. Lower is better.
It does not depend on the vocabulary, but it does depend on the data, so compare runs only on the same validation set.

**Data-flow page: <https://pancerzh.github.io/pinwheel-llm/>** walks through one training step, stage by stage, with tensors from real checkpoints of the runs below. Swap a part (AdamW ⇄ Muon, QK-Norm, looped layers, MTP, …) and the page moves to the run that changed it. It is built by `scripts/flow.py`.

**Experiment tree: <https://pancerzh.github.io/pinwheel-llm/tree/>** shows every run as a node: the change it tested, its val BPB against the run it branched from, and what was concluded. It is built by `scripts/tree.py`.

**In-browser demo: <https://pancerzh.github.io/pinwheel-llm/demo/>** answers a question about a passage with a reading-QA model (M2 fine-tuned on SQuAD 2.0, Natural Questions and HotpotQA), quantized to 4 or 8 bits and run on your CPU by llama.cpp compiled to WebAssembly. The model (31.5 or 54 MB) is downloaded when you first ask. The weights are CC BY-SA 4.0, as the QA data is. It is built by `scripts/demo_site.py` from `demo/index.html`.

**In-browser 2048 demo: <https://pancerzh.github.io/pinwheel-llm/2048/>** lets the best 2048 lookahead model (`7l-fresh-replay`, 50.7M parameters, which still writes normal English) play 2048 live in your browser on your CPU via WebAssembly (`wllama`), in either `q4_0` (31.5 MB) or `q8_0` (54.2 MB), with 0.5s/step auto-play, single-step inspection and live move probabilities. The weights are Apache-2.0. It is built by `scripts/tiles_site.py` from `demo/2048.html`.

## Quick start

```
uv run python scripts/prepare.py tokenizer           # 8k byte-level BPE
uv run python scripts/prepare.py tinystories         # or: fineweb-edu --max_tokens 1e9
uv run python -m pinwheel.train --data_dir data/tok8192/tinystories --max_tokens 5e8
uv run python -m pinwheel.sample ckpt/<run>.pt       # interactive sampling
uv run python -m pinwheel.bench ckpt/<run>.pt        # HellaSwag / ARC-Easy / PIQA / BLiMP, about 30 s
uv run python scripts/plot.py runs/<a> runs/<b>      # compare loss / BPB curves
uv run pytest
```

Each run writes `runs/<run>/` (config, log, samples) and `ckpt/<run>.pt`, and adds a row to `runs/results.tsv` (val BPB and HellaSwag) and `runs/bench.tsv` (all four benchmarks). `data/`, `runs/` and `ckpt/` are not in git.

## The model (v0)

A Llama-style decoder with RMSNorm, RoPE, SwiGLU, grouped-query attention and tied embeddings:
10 layers, width 640, 10 heads (5 KV heads), FFN 1728, vocab 8192, context 1024, **50.7M parameters**.
It is trained with AdamW at batch 128k tokens and LR 2e-3, with a WSD schedule (warmup, constant, then a 20% (1 − sqrt) cooldown to 0), bf16 and `torch.compile`, at about 170k tokens/s (68% MFU). Stage 1 used batch 512k and cosine LR.
The training defaults have since moved on with stage 2: Muon for the block matrices, QK-Norm, zero-initialized residual projections and a 10× smaller embedding init.

## Milestones

✅ done · 🔄 in progress · TODO not started

### Stage 0: setup (M0) ✅
- ✅ Tokenizer: byte-level BPE with 8192 tokens, trained on 200k FineWeb-Edu documents.
- ✅ Data: TinyStories (549M train tokens) and FineWeb-Edu (1B train tokens).
- ✅ Sanity checks: initial loss 9.13 (expected ≈ ln 8192 = 9.01), and a single batch can be overfit to loss 0.0003.

### Stage 1: v0 baseline (M1)
| Step | What | Status / result |
|---|---|---|
| 1a | Train on TinyStories, 0.5B tokens | ✅ val BPB **0.517** in 0.82 h. Writes coherent short stories. Prompts about facts, math or code drift back into children's stories. |
| 1b | Learning-rate sweep on FineWeb-Edu, 100M tokens per run | ✅ Best LR **1e-3** (val BPB 1.668), with 2e-3 close behind (1.681). But at 1B tokens 2e-3 wins clearly (see 1e), so this 100M-token sweep picked the wrong LR. Warmup matters: with only 20 warmup steps, every LR ≥ 1e-3 stalled early and the sweep wrongly favored 5e-4. |
| 1c | Baseline: FineWeb-Edu, 1B tokens, warmup 100 | ✅ LR 1e-3: val BPB 1.147 in 1.64 h. That LR turned out too low (see 1e), so **the official baseline is `1e-v0-lr2e-3`: LR 2e-3, val BPB 1.1212**. Every later experiment is compared against it. Writes fluent, on-topic encyclopedia-style text, but facts are often wrong, it sometimes repeats itself, and it cannot do math or code. |
| 1d | Inference: KV cache, temperature / top-k / top-p, CLI | ✅ built during setup |
| 1e | Noise floor: the 1c config with 3 seeds, plus LR 2e-3 | ✅ Seeds 0 / 1 / 2: 1.1471 / 1.1442 / 1.1445, a spread of 0.003 (std 0.0016). A difference under about 0.005 between two runs does not count. LR 2e-3 reaches **1.1212**, 0.024 better than the seed mean, far above the noise; LR 4e-3 gives 1.1450, no better than 1e-3. So 2e-3 is the best LR and the new default. |
| side | Mini scaling law: 5M / 10M / 20M / 50M models at about 20 tokens per parameter (`scripts/scaling.sh`; the 50M point is 1c / 1e) | ✅ With the best LR per size, val BPB ≈ 9.32 · C^-0.052 (C = training FLOPs): each doubling of compute lowers BPB by about 3.6%. Best LR is 4e-3 for 5M–19M (8e-3 is worse, and worse the bigger the model) and 2e-3 for 50M (1e-3 and 4e-3 both reach about 1.145). Plot: `scripts/scaling.py`. |

What 1a taught us:
- **BPB depends on the data.** The same model scores 0.517 on TinyStories but 2.58 on FineWeb-Edu, because TinyStories uses simple words and repetitive plots.
- **No sign of overfitting, but not proven.** Train and val BPB are almost the same, and only about 60% of the training tokens were ever seen. That alone does not rule out memorization: 28% of the evaluated TinyStories val tokens sit in 64-token spans that also appear verbatim in the training file (2,350 of the 8,692 val stories have exact copies there). The val windows without such overlap score 0.5151 against 0.5171 overall, so the copies do not make val easier.

What the scaling law taught us:
- **Small models want larger learning rates.** 5M–19M models did best at 4e-3, while 8e-3 hurt more the bigger the model.
- **A sweep is done only when the best LR is inside the grid.** 2e-3 and then 4e-3 won at the edge; only 8e-3 losing closed the bracket.
- **Four points fit one power law within ±0.008 BPB** (after the 50M LR fix; ±0.016 before). The ends still sit above the line and the middle below it, by 3–5× the seed noise. Now that the 50M LR is bracketed, an irreducible-loss floor is the likelier reason, but four points cannot prove it.

Zero-shot benchmarks (`pinwheel/bench.py`; HellaSwag, ARC-Easy and PIQA use acc_norm, BLiMP uses acc):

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

### Stage 2: v1, shape and optimizer ablations (M2) ✅
Check published results before each experiment; where a reliable result exists, adopt it and run one confirmation instead of a sweep.
- ✅ Batch size first: DeepSeek LLM's hyperparameter scaling law predicts about 160k tokens for v0's compute (v0 uses 524k), and LR 2e-3, which matches what 1e found. Result (1B tokens, cosine, best LR per batch): 512k / 256k / 128k reach 1.1212 / 1.1006 / 1.0996, at the same throughput. 128k and 256k are tied, and both beat 512k by 0.02, well above the noise floor. New default: 128k, LR 1.4e-3. This agrees with the ~160k prediction but does not locate the optimum: the best LR of both sweeps sat at its upper edge, and the fixed 100-step warmup gave 128k and 512k 13M and 52M warmup tokens.
- ✅ WSD instead of cosine, with a (1 − sqrt) cooldown: adopted from Hägele et al. 2024 and confirmed with one run; it also lets one long run give results at several token budgets. Result: at 128k / 1.4e-3, the WSD recipe (a 20% cooldown to 0) reaches **1.0915**, 0.008 better than cosine decaying to 10% of the peak (one seed, within the stage 2 noise floor below, so this rests mainly on the paper). The curve shape and the final LR changed together, so the shape alone was not measured. **New baseline: `2b-wsd-1b`**, 0.030 below the stage 1 baseline (HellaSwag 27.9 / ARC-Easy 38.9 / PIQA 58.6 / BLiMP 77.3). A 100M cooldown branched from the 500M point of the same run reaches 1.1252, with 60% of the tokens.
- ✅ LR at batch 128k with WSD: 1.4e-3 / 2e-3 / 2.8e-3 reach 1.0915 / **1.0850** / 1.0849 (one seed each). All three are within the seed noise below, so the optimum is flat from 1.4e-3 to 2.8e-3. **New default and baseline: LR 2e-3 (`2b-wsd-lr2e-3`, 1.0850).** Shrinking the LR with √batch, a common rule, lost about 0.01 at both 256k and 128k: here the best LR barely depends on the batch size, as the DeepSeek scaling law says.
- ✅ Noise floor of the new baseline: seeds 0 / 1 / 2 reach **1.0850** / 1.0901 / 1.0919 (mean 1.0890, std 0.0036, spread 0.0069), over twice the stage 1 noise. It is not eval sampling: on the full validation set (12.5M tokens, in five chunks) every chunk shows the same gap in the same order. The gap forms by about 150M tokens and the cooldown does not shrink it, and seed 0 was the worst seed in stage 1 but the best here, so reusing a seed does not cancel the noise. With 3 seeds per config the two noise estimates are not significantly different (F = 5.1, 5% critical value 19); a 4× smaller batch at 2× the LR (8× the LR / batch ratio) may make runs noisier, but that is untested. **From here on, a difference under 0.01 between two single runs does not count** (2·√2·0.0036 ≈ 0.01).
- ✅ Vanilla baseline: the same model with GPT-2's LayerNorm, learned absolute positions, GELU MLP and plain multi-head attention (equal parameters, `--arch gpt2 --n_kv_head 10 --d_ff 2216`, same recipe) reaches 1.1072, **0.022 worse** than the Llama-style 1.0850 (0.018 worse than its three-seed mean, 5× the seed std). The gap is largest early (0.12 at 66M tokens, 0.03 at 330M). It trains 5% faster (179k vs 170k tokens/s), far too little to make up the gap.
- ✅ Vanilla baseline on the old stage 1 recipe (512k, cosine, LR 2e-3): **1.1543**, 0.033 worse than v0's 1.1212 on the same recipe. This is now the root of the experiment tree. The gap is 0.011 larger than on the new recipe (about 2σ for four single runs), but aligned by optimizer step the two gaps match (0.047 vs 0.052 at step 1000, 0.033 vs 0.037 near step 1900): the old recipe has 4× fewer steps, and the gap shrinks with steps, not tokens.

  | | Old recipe (512k, cosine) | New recipe (128k, WSD) | Recipe gain |
  |---|---|---|---|
  | Vanilla GPT-2 | 1.1543 | 1.1072 | −0.047 |
  | Llama-style | 1.1212 | 1.0850 | −0.036 |
  | Architecture gain | −0.033 | −0.022 | |
- Lesson: on ARC-Easy and SciQ, the log-prob of the correct answer alone (`target_bpb`) mostly measures whether the model expects a bare phrase after "Answer:". It moves all options together and varies by about 0.035 between seeds (val BPB: 0.0016–0.0036), so compare those tasks by accuracy and `prob`; `bench.py --compare` marks them.
- ✅ Muon for the 70 weight matrices inside the blocks (`--optimizer muon`), AdamW for the embedding and norms. The update is scaled to AdamW's RMS (Moonshot), so AdamW's LR and weight decay carry over. Predictions written before the runs all held:
  - 300M-token check-up (WSD, from scratch): AdamW 1.1732; Muon at LR 1e-3 / **2e-3** / 4e-3 reaches 1.1507 / **1.1449** / 1.1553. The AdamW optimum is also Muon's; in the constant-LR phase AdamW needs **1.41×** the tokens to match Muon (predicted 1.3–1.4×, Wen et al. 2025); at 4e-3 that falls from 1.37× to 1.12× and the largest attention score doubles to 58.
  - 1B tokens, two seeds: **1.0716** / 1.0708 (mean **1.0712**), 0.0178 below the three-seed AdamW mean 1.0890 (predicted 0.015–0.020; the two seeds differ by 0.0008). On the data-scaling curve that is worth about 1.4× the tokens. Throughput is 2.5% lower (the optimizer step takes 21 ms vs 2 ms). **New default and baseline: Muon (`2e-muon-1b`).**
- ✅ QK-Norm (`--qk_norm`): an RMSNorm on every head's queries and keys before RoPE, so the attention scores can no longer grow with the weights. 300M tokens on Muon: at LR 2e-3, 1.1449 → 1.1414 (−0.0035, within noise); at 4e-3 the largest attention score falls from 57.8 to 18.5 and doubling the LR costs 0.0040 instead of 0.0104 (the 4e-3 QK-Norm run was on the other machine, so that gap is not yet confirmed). The best LR stays at 2e-3. Throughput is 1.5% lower.
- ✅ Zero-initialized `wo` and `w_down` (`--zero_init`), so every block starts as the identity, and a 10× smaller embedding init (`--emb_std 0.002`). With tied embeddings, zero-init alone makes the step-0 model copy its input: the final hidden state is the input token's own embedding, which scores 0.02 · 640 = 12.8 against itself (initial loss 12.77; ln 8192 = 9.01). The small embedding init removes that. 300M tokens on Muon + QK-Norm (reference 1.1414): zero-init alone 1.1432 (+0.0018), the small embedding alone 1.1360 (−0.0054), both 1.1327 / 1.1333 (two seeds, mean −0.0084). Most of the gain is the small embedding. At the end of the reference run the embedding still holds 0.78× its random initial matrix (27.6% of the energy for the 512 most frequent tokens; 3.0% with the small init): the output layer is the same table, so the hidden states learn to point at those random vectors, which then get reinforced. That explanation is not tested on its own.
- ✅ All three together at 1B tokens, two seeds: **1.0620** / 1.0617 (mean **1.0619**, clean 1.0723), 0.0094 below Muon's mean (clean −0.0093), past the two-seed threshold of 0.007 and better than predicted (1.063–1.067). The lead is about 0.013 in the constant-LR phase and 0.0094 after the cooldown. The benchmarks are within noise (HellaSwag 28.3 / 28.1 vs 28.0 / 28.0). **New defaults and baseline: `2e-stack-1b`**, 0.027 below the AdamW baseline.
- Two machines: a second GPU (RTX 5080 under WSL2) now runs some experiments. Rerunning a 300M run with the same seed there gives 1.1736 vs 1.1732, so val BPB is comparable across machines; the runs are not bit-identical (early gaps are as large as a seed change), but the same seed means the same data order, so a rerun on the other machine is not an independent seed. Throughput is only compared on the same machine.
- Val overlap (found in a review): 11% of the evaluated FineWeb val tokens lie in 64-token spans that appear verbatim in the 4B training file, which starts with the 1B one (543 of 2,048 windows; `scripts/decontam.py`). The main metric stays as it is, so old and new runs remain comparable; runs now also report `val_bpb_clean` on the other 1,505 windows, and every saved checkpoint was rescored. It is about 0.01 higher for every run (0.008 at 300M, 0.010 at 1B, 0.011 at 4B) and no comparison changes sign: Muon vs AdamW −0.0174 clean (−0.0178 full), 4B vs 1B −0.059 (−0.060). On the clean windows GPT-2 124M scores 1.0352 and the 4B run 1.0361: still a tie, but GPT-2 is now the one ahead, since our training file holds copies of the val text and GPT-2's does not.
- ✅ Same parameter count, deeper and narrower, as MobileLLM and SmolLM2 chose: d448/L20 at 300M tokens reaches 1.1330, an exact tie with v0's two-seed mean of 1.1330 (with a single KV group: 1.1375). It is 16% slower (137k vs 164k tokens/s: more attention FLOPs per token, and the smaller matrices run at 59% MFU instead of 65%), which at equal wall-clock costs about 0.007. **Not adopted**: v0's d640/L10 stays.
- Not tested: vocab size and tied vs. untied embeddings. Tao et al. 2024 put v0's optimal vocab at about 7k–11k, with 8k–16k a flat basin, so a change would stay under the noise floor; 8k tied stays.
- ✅ Tail averaging of the weights (`--tail_avg`), as in modded-nanogpt: averages kept over the cooldown (the last 20% of steps) and scored against the same run's final weights, so seed noise does not enter. 1B tokens: final weights 1.0636; EMA 0.99 +0.0002, EMA 0.998 +0.0007, a plain mean +0.0033. **Not adopted**: the cooldown to LR 0 already removes the noise an average would cancel. The run doubles as the baseline's third seed (1.0620 / 1.0617 / 1.0636, mean 1.0624).
- Not done: ReLU² (mostly a throughput change at equal parameters) and a logit softcap (we skipped it after seeing output logits peak at 24.9 in 8 validation windows, but that reason does not hold: over the full validation set v1's logits peak at 29.75, and capping them at 30 at evaluation time costs 0.0049 BPB; training with a softcap is untested), as well as cautious weight decay and FP8 training.
- ✅ Goal met: v1 beats v0 on val BPB by more than the noise floor. **v1 = `2e-stack-1b`**: v0's shape, trained with batch 128k, LR 2e-3, WSD and Muon, with QK-Norm, zero-initialized residual projections and the small embedding init. Three seeds at 1B tokens: 1.0620 / 1.0617 / 1.0636, mean **1.0624**, 0.0266 below v0 on the stage 2 recipe with AdamW (three-seed mean 1.0890; worth about 1.8× the tokens on the data-scaling curve) and 0.059 below the stage 1 baseline. About 0.032 of the gain over stage 1 comes from the recipe (batch size, schedule, LR) and 0.027 from the optimizer and the init.

### Stage 3: v2, architecture experiments (M3) ✅
- ✅ Multi-token prediction (`--mtp`), as in DeepSeek-V3: one extra module takes the hidden state at position i and the embedding of token i+1, runs one more block and predicts token i+2 through the shared output head (loss weight 0.3; dropped at inference). With the same seed the MTP runs saw the same data as the baseline, but not the same initial weights: building the module drew random numbers before the model was initialized, so 51 of the 112 shared tensors (35.6M parameters, the embedding included) started differently. A review caught this; the init now leaves the trunk unchanged. 300M tokens: 1.1281, 0.0050 below the seven-run baseline mean of 1.1331; 1B tokens: **1.0592**, 0.0032 below the three-seed mean of 1.0624. Each is a single seed, so the gains are measured but not cleanly attributed to MTP, and the larger lead early in training (−0.014 at step 250 of the 1B run) is no evidence of a mechanism, since runs with different initial weights differ most early. We predicted a small loss at 300M (Gloeckle et al. 2024 see MTP hurt small models, with parallel heads); the sign was wrong. The module costs 19% more FLOPs per token. At equal compute in the constant-LR phase, MTP at step 4000 is 0.0045 behind the baseline at step 4750 (1.1363 vs 1.1318); the final gap at equal compute was not run. **Not adopted.**
- ✅ Looped layers (`--n_loop`): the first and last layer run once and the layers in between run r times with the same weights, with a learned vector added at the start of each pass. 300M tokens, against v0's 1.1330:

  | | Unique params | FLOPs | val BPB | vs v0 |
  |---|---|---|---|---|
  | 6 layers, no loop | 32.5M | 0.63× | 1.1638 | +0.031 |
  | 6 layers, middle 4 twice (10 deep, equal compute) | 32.5M | 1.0× | 1.1497 | +0.017 |
  | 10 layers, middle 8 twice (18 deep, equal parameters) | 50.7M | 1.73× | **1.1257** | **−0.007** |

  At equal parameters looping wins a little; at equal compute it loses, as the literature says. Measured against the 6-layer and 10-layer points, two passes through the middle layers are worth 2^φ times their parameters with φ ≈ 0.48 for the small model and 0.22 for the large one (non-embedding counts; the second extrapolates past the larger anchor). These are rough local estimates from two points, not a replication of the literature's 0.46, which comes from a joint fit over 116 runs. The same 73% of extra compute spent on more v0 tokens is worth about −0.032. Running more passes at inference than in training only hurts (1 / 2 / 3 / 4 passes: 1.354 / **1.126** / 1.151 / 1.192), since the model never saw another count; and the per-pass vectors ended up too small to matter (zeroing them costs 0.0004). Two follow-ups on the 6-layer model, scored at 4 passes: scaling each pass's update by 2/r at inference, as in *Training-Free Looped Transformers* (arXiv:2605.23872), slows the decline (1.225 → 1.188) but still never beats the 2 passes it was trained with; training with a random 1–4 passes per batch makes any count from 1 to 6 usable (1.155 at 4 passes, 1.176 even at 1), yet the extra passes add almost nothing, and its best count (3) is still 0.004 behind the fixed two-pass model. **Not adopted.**
- ✅ Upcycling, as GLM-5.4 is reported to do (a trained model made to run its layers twice, then trained further): v1 continued for 200M tokens with its middle 8 layers run twice, against v1 continued unchanged, with the same schedule and data order (`--init_from`). Before any training the looped model is 0.079 worse; by step 300 it is level with the unchanged run, but by then both have risen to 1.113 (v1 itself scores 1.062), so this does not show how cheap the surgery would be under a gentler schedule. At the end it is 0.0031 ahead at equal tokens (1.0723 vs 1.0754), a single pair at about the noise threshold, and 0.0066 behind at equal compute (v1 continued for 347M tokens: 1.0657), the same picture as looping from scratch. All three ended worse than v1's own 1.0620. The continuation changed three things at once (a fresh optimizer, warming back up to the peak learning rate, and a cooldown a fifth as long), and the curves jump as the learning rate rises, but which of the three costs most is untested. **Not adopted.**
- ✅ Noise floor for the 300M check-ups under the current recipe: seven runs of v0 (seed 0 three times, seeds 1–4 once) give a mean of 1.1331 with std 0.0011, so for this recipe two single runs must differ by about 0.003 before the gap counts. For other architectures or for continued training it is only a rough screen. Rerunning the same seed on the same machine is not bit-identical either: the gradient norms already differ at step 10, and the final scores spread by 0.0013, about as much as a change of seed.
- ✅ Goal met: a clear conclusion for each. Both win a little at equal tokens or parameters and lose at equal compute, so v2 is v1.

### Stage 4: v3, data and distillation (M4) ✅
- Overtrain to 5–10B tokens, then anneal on high-quality data.
- ✅ First data-scaling runs (the baseline config on a fresh 4B-token set, same validation set): 1B / 2.5B / 4B tokens reach 1.0850 / 1.0430 / **1.0250** (the 2.5B point is a 0.5B cooldown branched from the 2B checkpoint of the 4B run). Along this curve each doubling of the budget gains about 0.03 (0.032 then 0.027), so at 1B (20 tokens per parameter) the model is far from its capacity. The budget changes two things at once: the loader samples windows with replacement, so 1B / 2.5B / 4B cover about 0.63B / 1.86B / 2.53B distinct file positions, and the curve does not separate more steps from more new text. At 4B: HellaSwag **29.4**, 0.5 short of GPT-2 124M; CORE +0.273 → +0.302.
- ✅ v1 overtrained to 10B tokens (~200 per parameter) on all of FineWeb-Edu sample-10BT (12.04B tokens, same validation set), with a checkpoint every 0.8B and cooldowns branched from them for 1B / 2B / 4B / 8B, each a fifth of its total like a standalone WSD run. The five points, 1.0609 / 1.0311 / 1.0075 / 0.9886 / **0.9836**, lie on one power law, L ≈ 0.915 + 0.146·D^−0.33 with D in billions of tokens: fitted on 1B–4B it predicted 8B within 0.0002, and fitted on 1B–8B it predicted 10B within 0.0002. Each doubling gains less (0.030, 0.024, 0.019), no plateau yet. The 1B branch matches v1's own 1B runs (1.0609 vs a three-seed mean of 1.0624), and at 4B v1 leads the old AdamW recipe by 0.0175, down from 0.024 at 1B. All five landed inside the ranges written before the runs, though the point estimates were optimistic from 4B on.
- ✅ Stretch goal met: at 10B, HellaSwag **30.81** against GPT-2 124M's 29.89 (paired McNemar p = 0.011), ARC-Easy 44.8 against 40.5; GPT-2 still leads on PIQA (62.5 vs 60.8, not significant) and BLiMP (82.5 vs 79.5), with 2.4× our parameters. It crossed 29.9 between 4B and 8B.
- ✅ Does seeing copies of validation text help? Against the whole 12B file, 923 of the 2048 validation windows share a 64-token span with training text, up from 543 against the 4B file. The 380 newly marked windows have copies only in the last 8B of the file, so the 4B branch had a chance to see them and the old 4B run did not. Their difference against the 1125 clean windows changes by +0.0010 ± 0.0006 between the two models (bootstrap over windows): no measurable gain from having seen the text, at the 0.3–0.8 expected sightings per copy that these budgets give. Those 380 windows are easier for all our models, including ones that never saw them (by 0.006–0.008), but not for GPT-2, so they are typical FineWeb-Edu text rather than remembered text.
- ✅ Batch 256k at 4B: DeepSeek's hyperparameter scaling law puts the best batch near 250k at this compute, so v1 ran 4B with only the batch doubled, at lr 2e-3 and 1.5e-3. Final val BPB 1.0077 and 1.0091 against 1.0075 for 128k: a tie at best, so 128k stays. Both 256k runs led by about 0.02 at the end of the stable phase and lost it in the cooldown: a larger batch jitters less at a constant LR, and the cooldown removes the jitter anyway, so batch and LR only compare after a cooldown.
- ✅ Quality cooldown: the last 2B of the 10B run redone on a mix of FineWeb-Edu documents scoring ≥ 4 (60%), Cosmopedia v2 (25%) and FineMath 4+ (15%), picked from three mixes screened at 1B (`scripts/anneal_data.py`). Tier 2 CORE +0.3413 → **+0.3457**, mostly ARC-Easy (+3.5 points, p = 3e-6) at a cost on BLiMP (−1.8, p = 1e-5); HellaSwag 30.92; val BPB 0.9836 → 1.0140, the expected cost of moving away from the validation text. Against GPT-2 124M it is now a tie with different strengths: ahead on HellaSwag, ARC-Easy and SciQ, behind on BLiMP, LAMBADA and PIQA, CORE 0.002 short (+0.3457 vs +0.3476). Swapping half of the FineWeb-Edu share for plain web text lifted BLiMP and LAMBADA together at 1B, but cost 2.3 on ARC-Easy, and was not taken to 10B.
- ✅ Distillation at equal tokens: students trained from scratch on the v1 recipe against a frozen teacher with the same tokenizer, the 10B run itself (`--teacher`, `--kd_weight`, `--kd_temp`, `--kd_topk`; loss = 0.1 · cross-entropy + 0.9 · KL(teacher ‖ student), T = 1). Read off the power law above, the sample efficiency is 2.2× at 300M (1.0816 vs 1.1331), 2.0× at 1B (1.0319, the level of plain 2B) and 1.56× at 2B (1.0152). The student closes about a third of the gap between plain training at its budget and the teacher (34%, 39%, 33%), and a teacher only as strong as the student gives nothing after the cooldown, so a 10B student should land at the teacher. Teachers from 1B to 10B lift a 300M student by 0.037 to 0.052, saturating from 4B on; temperature 2, or no true labels at all, does slightly worse. The gain lives in the full distribution: distilling only the teacher's top 16 tokens, renormalized as stored top-k logits would allow, ends 0.0065 worse than no distillation (19% of true tokens fall outside the top 16, and the student learns to give them almost nothing), and its argmax alone ends 0.216 worse. Part of the lead is noise reduction that the cooldown brings anyway: the lead at the end of the stable phase shrinks by a quarter at 300M and by two thirds at 2B. At equal BPB the benchmarks match plain training (distilled 1B vs plain 2B: CORE +0.3042 vs +0.2993, no paired difference significant), and the gain is the same on the validation windows the teacher never saw a copy of. Not adopted: it costs 24% throughput, and a teacher trained on 10B first.
- Stretch goal: HellaSwag ≥ 29.9% on our harness, the level of GPT-2 124M (llm.c reports 29.55% with per-token normalization; random guessing gets 25%). Met at 10B tokens (above).

### Stage 5: v4, post-training (M5) ✅
- Direction: answering questions from a given passage (extractive reading comprehension), first with SFT, then with RL on a rule reward (F1); then an open task scored by an LLM judge, and the model quantized on the CPU. All on M2, the stage 4 model.
- ✅ SFT and fixed test sets (`pinwheel/sft.py`, `pinwheel/qa.py`, `scripts/qa_data.py`). Template `<|user|>{passage}\n\nQuestion: {question}<|end|><|assistant|> {answer}<|end|>`, loss on the answer only. Three test sets, fixed before any training: `squad-val` (10,566 questions on 48 held-out articles), `mrqa-ood` (the six out-of-domain MRQA 2019 sets, 7,719 questions that fit in 1024 tokens; their macro average is the main criterion) and `squad-swap` (2,655 questions whose answer in the passage is replaced by another of the same kind). Greedy decoding, the official SQuAD EM / F1, per-question paired comparisons.
- ✅ Bases after the same SFT (2 epochs, lr 3e-4): M2 and the plain 10B run tie (squad-val F1 72.53 vs 72.73, mrqa-ood 38.41 vs 38.41), so the cooldown's benchmark gains do not survive SFT; the 1B base is clearly behind (62.36 / 31.85). All of them follow the swapped answers: only 0.2–0.3% give the original one, so they copy from the passage rather than recall.
- ✅ Mixing the same 80M tokens of plain web text into a 1B run from the start or only in the cooldown: no difference after SFT (mrqa-ood late − early −1.20 and +0.77 for two seeds). The two bases of one seed differ by up to 2 points after SFT, far more than reshuffling the SFT batches alone (≤ 0.3 on the macro average, though up to 3 on a single set), so 1-point effects need several pretraining seeds. Mixing from the start is the simpler default.
- ✅ RL against SFT on the same questions (`pinwheel/grpo.py`): SQuAD train split by article into two halves; the start model is M2 fine-tuned on half A; then on half B either GRPO (F1 reward, 64 questions × 8 samples per step, group-normalized advantages, KL 0.04 to the start, 616 steps) or more SFT for the same steps, each at the learning rate that was best on dev (1e-5 and 3e-4). On mrqa-ood RL − SFT is +1.81 / +1.51 / +1.68 / +0.87 over four seeds (mean +1.47, 95% interval across seeds 0.8 to 2.1), mostly on DuoRC (+3.9) and TextbookQA (+3.3). More SFT does nothing out of domain (−0.3 against the start), RL adds +1.2; in domain (squad-val) RL − SFT is +1.2. The direction of *SFT Memorizes, RL Generalizes*, but small at this size, and under the 2 points set in advance as the bar.
- RL sharpens rather than widens: pass@1 51.6 → 60.3 on squad-val, but pass@16 80.8 → 77.2 (mrqa-ood 48.7 → 43.1); from 4 samples on the start model answers more questions. More SFT spreads the samples instead.
- Checks on the RL recipe, one seed each: a reward that counts only recall (flawed on purpose) doubles the answer length and costs 5.3 on mrqa-ood; RL straight from the base, without SFT, learns (dev F1 2.5 → 54.6) but never learns to stop, and instead pads the 32-token budget with `#` after the answer, which the SQuAD normalization deletes (94% of its answers). An EM reward, no KL, and groups of 4 or 16 stay within the noise of a single run (rerunning the same config moved mrqa-ood by 0.9).
- Sampling speed: decoding prompts of different lengths as one batch (`GPT.generate_ragged`) cut a sampling step from 2.6 s to 0.4 s. With a mask, PyTorch's attention falls back to a slow kernel for grouped-query attention, so the query heads that share a key head go in as extra query rows.
- ✅ An LLM judge as the reward (`pinwheel/judge.py`, `scripts/xsum_data.py`):
  - **Task.** One-sentence summaries of BBC articles (XSum: the article without its lead sentence; the lead is the reference). M2 is fine-tuned on 100k articles, then trained with GRPO on 16 other articles × 8 samples per step for 150 steps, with one of two rewards:
    - a 1–10 score from Gemini 4 Neon (High), called through the agy CLI once per group;
    - word F1 against the reference.
  - **Blind judging.** On 200 test articles, the start, both RL models and the reference were shuffled and scored together:
    - The judge-trained model gains +1.05 with Neon and +1.10 with Claude Opus 5.5, a judge it never saw (p ≈ 1e-12). The judges agree article by article (r = 0.90 on the per-article gain).
    - The F1-trained model gains nothing (−0.07 / −0.04), though its word F1 rises by 2.2.
    - The judge-trained model's word F1 falls by 2.1.
  - **What the judge reward buys.** No sign of gaming the judge at this length, but what it buys is narrow:
    - Its summaries are 30% shorter, copy three times as many 4-grams from the article, and invent fewer names and numbers: 21% of them contain one the article lacks, against 55% at the start.
    - Scored separately for faithfulness and for informativeness, it gains +1.9 / +1.8 on faithfulness (Neon / Opus) and nothing on informativeness (−0.1 / +0.0).
    - The F1 reward leans the other way: +0.34 / +0.16 on informativeness (significant with Neon only), nothing on faithfulness.
  - **Distance to the reference.** The human reference scores 7.3–7.6 and the best model 3.6; the gap is mostly informativeness, which neither reward moved much.
  - **Quota.** Neon allows about 1,400 calls per 5 hours, which capped the run at 150 steps.
- ✅ Quantized on the CPU (`pinwheel/cpu.py`, `pinwheel/quant.py`):
  - **Export.** The model maps onto llama.cpp's qwen3 architecture: QK-Norm, rotate-half RoPE and a tied head. The tokenizer matches ours token for token, and the f32 file gives the same loss as PyTorch. k-quants need rows of 256, which 640 and 1728 are not, so the formats are the 32-block ones: q8_0, q5_0 and q4_0. With q5_0 and q4_0, llama.cpp keeps the embedding and head at 8 bits.
  - **Scoring on the GPU.** Each quantized file is turned back into a PyTorch checkpoint of its rounded weights, so the usual evals score it on the GPU. On 4 validation windows and 200 questions, llama.cpp on the CPU and that checkpoint on the GPU differ no more than the float model does between CPU fp32 and GPU bf16 (loss within 0.002, 97–99% of greedy answers identical).
  - **Quality.** Against the float model:
    - 8 bits costs nothing: val BPB +0.0001, reading-QA F1 within 0.2, CORE unchanged.
    - q4_0 costs val BPB +0.018, F1 −0.7 on squad-val and mrqa-ood, −2.1 on squad-swap, and LAMBADA −1.8 points.
    - q5_0 is in between (+0.004 BPB, F1 −0.3 to −0.5).
  - **Speed.** Batch 1 on an i5-12600K with 6 threads:
    - Decoding goes from 5.4 ms/token in f32 to 1.68 ms (q8_0) and 1.07 ms (q4_0, 934 tokens/s); the file shrinks from 203 MB to 54 and 31.5 MB.
    - A 512-token prompt takes about 0.1 s in every format, since reading the prompt is bound by compute.
    - A SQuAD answer (about 200 prompt tokens) takes 65 / 49 / 37 ms in f32 / q8_0 / q4_0, and 162 ms with q4_0 on one thread.
  - **PyTorch's own kernels.** Its int8 and int4 weight-only kernels are slower than fp32 on this AVX2-only CPU: 2 to 6 s for the same prompt.
  - **In the browser.** The same q4_0 / q8_0 files run in the browser (wllama, llama.cpp in WebAssembly, on the CPU). With 8 threads, a SQuAD question takes about 120 ms and decoding 1.2 / 1.9 ms per token, close to native; with one thread it is about 0.65 s per question. A static host cannot send the cross-origin isolation headers that threads need, so the demo adds them with a service worker (coi-serviceworker).
- ✅ A sturdier reader for the demo (`scripts/reader_data.py`). People typed questions the SQuAD-only model could not handle, so M2 was fine-tuned again with the same recipe on broader data: SQuAD 2.0 (including its 41k unanswerable questions, answered `unanswerable`), the paragraph questions of Natural Questions and HotpotQA, 272k in all, with half the questions lower-cased or without their question mark.
  - **Refusals.** It refuses only when the probability that its answer starts with `unanswerable` is above 0.9; otherwise it gives the best answer from the passage. Taken greedily it also refuses 19% of the answerable questions.
  - **Against the SQuAD-only model:**

    | | squad-val | same, lower case, no `?` | mrqa-ood | unanswerable refused |
    |---|---|---|---|---|
    | SQuAD-only | 72.5 | 63.5 | 38.4 | 0% |
    | broader data | 71.1 | 70.2 | 40.3 | 33% (2.5% of answerable) |

  - **What it does not fix.** Casual questions no longer cost 9 points, and out-of-domain F1 rises by 1.9. Refusing works when the passage names the thing but not what is asked (the capital of a country it mentions). It rarely works for questions about things the passage never mentions, and plain reading errors remain.
- Goal, met: a measurable gain on an automatic eval (RL over SFT on the out-of-domain reading-QA sets, +1.5 over four seeds) and a CPU inference demo (`python -m pinwheel.cpu ask`: an answer in about 40 ms with the 31.5 MB q4_0 file).

### Stage 6: reasoning with a verifiable reward (M6) ✅
- Direction: problems that a program generates and checks, with a difficulty knob. This keeps a 50M model out of pure guessing and gives RL a reward it cannot game (`pinwheel/tasks.py`, `scripts/reason_data.py`). Three tasks:
  - **variable tracking**: the value of one variable in a list of assignments; d statements in its chain and as many distractors;
  - **long multiplication**: n digits × m digits;
  - **Countdown**: reach a target from k numbers with + − × ÷, each number used once.

  The model writes a worked solution. Only the result is checked; for Countdown, every step is checked too.
- ✅ **SFT** on 600k problems at the training levels (tracking d ≤ 6, multiplication n, m ≤ 4, Countdown k ≤ 4), 9 minutes. Accuracy is 96–100% inside the training levels and falls off a cliff one level above. Greedy accuracy, M2 / the same architecture from random init:
  - tracking: d 7 74 / 12.5, d 8 10.5 / 22, d 12 5.5 / 9.5;
  - multiplication: 5 digits × 1 digit 76 / 32; 0 when the second number has 5 or 6 digits;
  - Countdown: 0 at k 5 and 6.
- **Why it fails above the training levels: the number of steps is fixed by the training set.**
  - Countdown: with 5 numbers the model writes 3 steps, the most it was shown. With 16 samples it solves 1.8% of the problems, below the 13% that random legal moves reach.
  - Multiplication: with a 5-digit second number it writes 4 partial products.
  - Tracking: M2 copies the whole chain back but skips steps going forward. The random-init model stops after 6 lookups and makes up a number. That number is right 12–20% of the time at any depth, which is why it beats M2 from d 8 on: the answers are small numbers, so guessing pays.
  - Pretraining helps stretch a familiar step to longer numbers (5 × 1 digits: 76 vs 32). It does not help take more steps.
- ✅ **RL with the verdict only** (`grpo.py --curriculum`): problems are generated as it goes, on a ladder per task that moves up a level once 70% of the top level is solved. It is compared with RL on the training levels only, and with SFT on harder problems with worked solutions (the ceiling):

  | greedy % | start (SFT) | curriculum RL | RL on training levels | SFT on harder levels |
  |---|---|---|---|---|
  | tracking, d 8 | 10.5 | 95.5 | 9 | 100 |
  | tracking, d 10 | 7 | 37.5 | 8.5 | 100 |
  | 5 × 4 digits | 16 | 76 | 15 | 89 |
  | 5 × 5 digits | 0 | 0 | 0 | 86 |
  | Countdown, k 5 | 0 | 0.4 | 1 | 21 |

  - **It goes past the SFT boundary when the next level is sometimes solved.** At d 8 the start model solves 19.5% of the problems in 16 samples; after RL it solves 89% in one. Each level learned makes the next one reachable. What it fixed is exactly the skipped forward steps. The ladder climbed from d 7 to 10 in 62 steps and stayed there.
  - **It is stuck when the next level is never solved.** A 5th partial product: 0 of 160,000 samples at temperatures 1.0–1.6 on problems that need one. A 4th Countdown step is rare: 4–8% of samples write one, and 0.3–0.9% solve the problem, no better than random legal moves (0.9%). A higher temperature does not help. It scrambles every token, while the block is a single decision: when to stop.
  - **RL on the training levels moves nothing above them.** It makes the model reliable and narrow: on Countdown with 3 numbers, the share of problems with all 6 samples right goes from 39% to 67%, and pass@16 falls from 99% to 90%.
  - **SFT on harder problems only moves the length prior the other way.** The model writes too many steps on easy problems: tracking at d 3 drops to 65.5%.
- ✅ **Three ways past the step-count prior** (6d):
  - **More samples after RL on the training levels** (Countdown only). The start is the model that had RL on k ≤ 4 only; it solves k 5 with about one sample in a hundred. Curriculum RL with 16 answers per problem lifts k 5 from 1% to 26%. Per sample that is 22.6%, 25 times what random legal moves get.
    - It learned "4 steps for 5 numbers": with 4 numbers it still writes 3.
    - With 6 numbers it stays at 2%.
  - **30 demonstrations of the stuck level**, 10% of a 200-step SFT, then curriculum RL.
    - A 5-digit second factor goes from 0 to 55–97% (5 × 5 digits: 16%).
    - The ladder reaches 6-digit factors in 34 steps and stops there: a 6-digit second factor stays at ≤ 4%. Each level needs its own seed.
    - Demonstrations at k 5 alone make k 6 reachable: pass@16 0 → 21% after RL.
    - They also unsettle when to stop: with 4 numbers, 37% of Countdown answers run to 4–45 steps.
  - **Writing what is left after each step** ("Left 3 8 2.", "Left 73000."), so that when to stop can be read off the last line. Retrained from M2 on the same problems, it does not extrapolate at all: Countdown k 5 0%, a 5-digit second factor 3–9%.
    - The model fakes the state to fit the length it learned. After the first step of a 5-number problem it lists 3 numbers, as after the first step of a 4-number one, silently dropping one (all 500 problems).
    - When two cues always agree in training, it learns the cheaper one, length.
  - Extrapolation is noisy between runs: three SFT runs on the same tracking data reach 74%, 86.5% and 33.5% at d 7.
- ✅ **Two follow-ups** (6e):
  - **A lighter demonstration SFT, to leave RL room to explore.** The SFT stops after 25 steps instead of 200, when a 5-digit second factor is solved by 11% of samples rather than 32%. The same RL follows. The lighter start ends behind everywhere, including on the levels that had no demonstrations:

    | greedy % | 2 × 5 digits | 4 × 5 digits | 6 × 2 digits | Countdown k 5 | Countdown k 6, pass@16 |
    |---|---|---|---|---|---|
    | 200 SFT steps, then RL | 97 | 55 | 57 | 26.4 | 21.4 |
    | 25 SFT steps, then RL | 27 | 8 | 8 | 12.8 | 2.8 |

    - With a 0/1 reward, RL moves only as fast as it finds right answers. From 11%, the ladder took 121 steps to reach the next level instead of 34.
    - The next level's hits come from generalizing the demonstrations, so more SFT gave more of them.
    - "Heavy" here is still light: 200 steps, with each demonstration seen about 20 times. An SFT run until pass@k itself narrows was not tested.
  - **Multiplication written lowest digit first.** Models are trained on multiplication only: 1–6 digits, 200k problems, with what is left after each step. The two formats differ only in the digit order of the computed numbers (`343 * 70 = 01042.`).
    - **Within the training range:** 95.7% becomes 99.94%, and 6 × 6 digits go from 78% to 99%.
      - In the usual order, 149 of 154 errors are in the running sums, where each digit needs every carry below it.
      - Lowest digit first, each digit comes right after its carry.
    - **One digit past the training range (7 digits):** 72.5% against 72.8%, a tie.
      - Lowest digit first does better with a 7-digit second factor, which adds one partial product of the usual length (5 × 7 digits: 90% against 66%).
      - It does worse with a 7-digit first factor, which makes every partial product one digit longer (7 × 3 digits: 66% against 84%).
      - At 7 × 7 digits it gets 0%, against 18% in the usual order.
      - On some problems it cannot write 6 leading zeros, one more than it was shown, and repeats the line.
    - So writing lowest digit first raises the ceiling but not the reach. Steps, digits or zeros: any length the model has not seen fails the same way.
- Stopped here. RL with a checked answer goes past the SFT boundary where the next level is sometimes solved: tracking, and Countdown k 5 with more samples. A level that is never solved needs demonstrations, and each level needs its own. The common wall is the length learned in SFT.

### Stage 7: playing a 2048-style sliding tile game (M7)
- **Setup.**
  - The game runs on a 64-bit bitboard (`pinwheel/tiles.py`).
  - The model reads the board as one token per cell (the tile's exponent written as a letter) and answers with one word, the move. Illegal moves are masked (`pinwheel/play.py`).
  - The teacher is expectimax to depth 3 with nneonneo's heuristic: 96% of its games reach 2048 and 72% reach 4096.
  - Every number below comes from 200–400 games the model plays itself.
  - A small n-tuple network trained by TD wins over 97% of games (Szubert & Jaśkowski 2014), so the question is not whether the game can be learned. It is what a language model brings to it and what it cannot learn.
- ✅ **Baselines** (mean score, share of games reaching 2048):

  | random | greedy | corner | depth 1 | depth 2 | depth 3 (teacher) |
  |---|---|---|---|---|---|
  | 1.1k, 0 | 2.0k, 0 | 2.6k, 0 | 4.2k, 0 | 31.8k, 66% | 67.2k, 96% |

- ✅ **Imitating the teacher** (SFT on its moves, starting from M2):

  | training data | mean score | reach 2048 | reach 4096 |
  |---|---|---|---|
  | 0.89M teacher decisions, 1 pass | 12.6k | 14% | 0 |
  | the same, 3 passes | 21.7k | 44% | 4% |
  | the same, 10 passes | 23.4k | 49% | 8% |
  | DAgger, two rounds (1.7M decisions), 3 passes | 30.1k | 67% | 16% |
  | **9.4M fresh teacher decisions, 1 pass** | **41.9k** | **80%** | **37%** |

  - **Agreement with the teacher does not predict play.** Five variants agree with the teacher on 73–75% of its moves, yet reach 2048 in 2% to 23% of games. A model that memorized the data agrees most often (81%) and still reaches only 16%.
  - **Errors compound.** On the boards the student reaches itself, it agrees with the teacher 9 points less often and makes costly mistakes twice as often. It does not fall apart after one error: it plays a little worse everywhere and collapses in the last ~30 moves.
    - DAgger (the teacher labels the student's own boards) lifts it from 23% to 62%, then stops.
  - **That ceiling was the amount of data.** Fresh data beats repeated data at the same number of steps: 80% against 49%. Without DAgger or search, imitation passes depth-2 expectimax.
  - **Weighting matters a little.** Weighting each decision by how much a wrong move costs (the gap between the teacher's best two moves) adds 6 points over two seeds. Resampling toward crowded boards makes it worse.
- ✅ **Looking one move ahead:**
  - The prompt also shows the four boards each move would leave, computed by the program.
    - With the same 0.89M decisions, 14% becomes 75%.
    - With 4.7M fresh decisions it reaches 87% (4096: 52%, mean 54.2k, 81% of the teacher's score).
    - Quantized to GGUF (`pinwheel.cpu export`, 400 games each): `q8_0` (54.2 MB) is lossless (mean 56.1k, 2048 90.5%, 4096 57.3%, 70 ms/move on 6 CPU threads); `q4_0` (31.5 MB) reaches 2048 in 91.3% of games with a modest endgame drop (mean 52.1k, 4096 47.8%, 8192 4.3% vs 7.5%, 36 ms/move on 6 CPU threads).
    - The in-browser demo at `/2048/` runs the replay model below, quantized the same way. `q8_0` and `q4_0` reach 2048 in 92% and 90% of 400 games, with val BPB 1.117 and 1.133.
  - When the model writes those four boards itself, it gets them right 99.9% of the time, yet plays at only 56%.
    - The loss is averaged over the ~100 answer tokens, and the move is one of them.
    - Weighting the move's loss 20 times lifts it to 74% when the model writes the boards, and 80% when the program does.
- ✅ **Keeping the language.** Fine-tuning on moves alone wrecks the language model. Val BPB goes from 1.014 to 9.65, and after any English prefix the model writes only move words. Measured with the 4.7M lookahead decisions, 1200 games paired by seed:

  | | reach 2048 | reach 4096 | mean | val BPB | HellaSwag | move words per 1000 generated tokens |
  |---|---|---|---|---|---|---|
  | M2 (no 2048 training) | | | | 1.014 | 30.9 | 1.4 |
  | full fine-tuning | 90% | 52% | 54.0k | 9.65 | 25.6 | 986 |
  | **full fine-tuning + replay** | **91%** | **54%** | **53.6k** | **1.117** | **28.7** | **1.2** |
  | LoRA r64, frozen M2 | 82% | 36% | 43.1k | 6.14 | 25.7 | 526 |

  - **Replay.** Every step also trains on 8 × 1024 tokens of pretraining text. Its mean loss is weighted 0.1 against the moves' mean loss (`sft --replay_data --replay_weight`). Play is unchanged, and the text it writes is fluent again. With 0.89M decisions, weight 1 costs play (58% against 75%), while 0.1 and 0.01 do not and keep BPB at 1.10 and 1.15. The two gradients are nearly orthogonal (cosine about 0), so a light pull on the language keeps it in place.
  - **Adapters** (`pinwheel/adapters.py`) forget too. With 0.89M decisions, LoRA reaches 2048 in 12/27/39% of games at r 4/16/64, against 75% for full fine-tuning. A side network beside the frozen trunk learns nothing. With 4.7M decisions, r64 gets to 82%. Its one advantage is the switch: with the adapter off, the model is M2 again.
  - Training on the four move tokens only (a 4-way softmax, `--move_choice`) more than halves the forgetting but does not stop it: BPB 3.38, and the free text is word salad.
- ✅ **Why language pretraining helps a board game.** M2 against the same model from random init:
  - **The gap is real and lasting.** With 0.89M decisions and 1 pass: mean 12.6k against 8.8k, 2048 in 14% against 2%. Training 3 times longer does not close it. With 9.4M fresh decisions it shrinks to 41.9k against 36.1k but stays.
  - **1B tokens of pretraining give all of it.** Checkpoints at 1, 2, 4, 8 and 10B tokens play alike (val BPB 1.061 → 0.984).
  - **It is not the weights' statistics.** M2's weights shuffled within each tensor, or with each matrix's rows and columns permuted (singular values kept), play like random init.
  - **It is not token meaning.** Assigning the letters to tile sizes in shuffled order changes nothing.
  - **It is not one part.**
    - Keeping only M2's attention, or only its MLPs, plays like random init.
    - Keeping only its embedding recovers 30% of the gap.
    - Attention plus embedding is worse than random init. Only the whole network carries it.
  - **What is visible.** M2 already has heads that attend to earlier copies of the same token (the LEGO paper's association heads) and heads that attend to the previous token, which on the board is the cell to the left.
    - Fine-tuning reuses them and grows heads that look 5 tokens back, at the cell above.
    - Random-init models never grow clean heads, even with 9.4M decisions. They reach 72% some other way.
  - **Planting such heads.** Previous-token heads planted in a random-init model recover about half the gap.
    - How: a few dozen steps on random token sequences, updating only queries and keys.
    - A control with random target positions recovers nothing.
    - Planting them hard (all weights, 2000 steps) ruins the model: mean 2.7k.
  - **Removing such heads.** Removing M2's previous-token heads costs nothing, because other heads take over.
    - Removing one particular set of four heads with no visible pattern costs 2.6k (two seeds).
    - Removing any one of those four costs nothing.
  - So pretraining gives a starting point where generic local attention is easy to grow and to rebuild. About half of it can be planted. The rest is spread across the network.

## Code

```
pinwheel/model.py            model, KV cache, sampling
pinwheel/muon.py             Muon optimizer for the 2-D weights in the blocks
pinwheel/train.py            training loop; every config field is a command-line flag
pinwheel/eval.py             val BPB and the clean val BPB; scores checkpoints
pinwheel/bench.py            zero-shot benchmarks (HellaSwag, ARC-Easy, PIQA, BLiMP, SciQ, LAMBADA) and paired tests
pinwheel/data.py             memmapped token shards
pinwheel/tokenizer.py        BPE tokenizer and per-token byte counts
pinwheel/sample.py           sample from a checkpoint
pinwheel/sft.py              supervised fine-tuning on reading QA (loss on the answer only)
pinwheel/qa.py               reading-QA test sets: greedy EM / F1, pass@k, paired comparisons
pinwheel/grpo.py             GRPO with a rule reward (F1, EM) or an LLM judge
pinwheel/judge.py            an LLM judge called through the agy CLI, and blind judging of runs
pinwheel/quant.py            weight-only int8 / int4 rounding in PyTorch, CPU kernels against the GPU
pinwheel/cpu.py              GGUF export and llama.cpp on the CPU (uv sync --group cpu): check, speed, ask
pinwheel/tasks.py            generated reasoning problems (tracking, multiplication, Countdown): solutions and a checker
pinwheel/tiles.py            a 2048-style sliding tile game on a bitboard, its text forms, and baseline and expectimax players
pinwheel/play.py             the model as a tile-game player (move token, worked answer), scored in games and on the teacher's moves
pinwheel/mimic.py            mimicking initialization: plant association and previous-token heads in a random model
scripts/prepare.py           train the tokenizer, tokenize datasets
scripts/plot.py              plot loss / BPB curves
scripts/scaling.py           fit and plot the mini scaling law (run via scripts/scaling.sh)
scripts/tree.py              build interactive experiment tree webpage (runs/tree.html)
scripts/flow.py              build the training-step data-flow webpage from checkpoints (runs/flow.html)
scripts/gpt2_ref.py          score OpenAI GPT-2 124M on our bench (the stretch-goal reference)
scripts/stage2_preflight.py  Stage 2 batch-size sweep and WSD confirmation runner
scripts/muon.sh              Stage 2e Muon check-up: 300M-token AdamW reference and Muon LR sweep
scripts/decontam.py          mark val tokens found verbatim in a training file (for val_bpb_clean)
scripts/anneal_data.py       tokenize high-quality sources and mix them by token share for a quality cooldown
scripts/qa_data.py           SQuAD / MRQA test sets in the QA format
scripts/xsum_data.py         XSum one-sentence summaries in the QA format
scripts/reader_data.py       broader reading-QA training data (SQuAD 2.0, Natural Questions, HotpotQA) and its test sets
scripts/demo_site.py         assemble the in-browser demo (demo/index.html, wllama, the GGUF files) into runs/demo/
scripts/tiles_site.py        assemble the in-browser 2048 demo (demo/2048.html, wllama, the GGUF files) into runs/2048/
scripts/reason_data.py       the reasoning problems' training, dev and test sets (stage 6)
scripts/tiles_play.py        play the baselines and the teacher, and save the teacher's decisions (stage 7)
scripts/tiles_data.py        the teacher's decisions as training and dev sets (plain, weighted, with lookahead or worked answers)
scripts/tiles_label.py       the teacher's values for the boards a student reached (DAgger)
scripts/tiles_heads.py       which attention heads look at the same tile, the cell on the left and the cell above
```

## License

Apache-2.0, see [LICENSE](LICENSE).
