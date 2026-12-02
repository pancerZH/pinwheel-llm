# Stage 5: v4, Post-Training & CPU / Browser Deployment (M5) ✅

Direction: answering questions from a given passage (extractive reading comprehension), first with SFT, then with RL on a rule reward (F1); then an open task scored by an LLM judge; and finally quantizing the model to run on the CPU and in the browser. All runs start from `M2`, the stage 4 model.

## Reading-QA SFT & fixed test sets

- ✅ **Setup (`pinwheel/sft.py`, `pinwheel/qa.py`, `scripts/qa_data.py`):**
  - Template: `<|user|>{passage}\n\nQuestion: {question}<|end|><|assistant|> {answer}<|end|>`, loss on the answer only.
  - Three test sets, fixed before any training:
    - `squad-val` (10,566 questions on 48 held-out articles)
    - `mrqa-ood` (the six out-of-domain MRQA 2019 sets, 7,719 questions that fit in 1024 tokens; their macro average is the main criterion)
    - `squad-swap` (2,655 questions whose answer in the passage is replaced by another of the same kind)
  - Greedy decoding, official SQuAD EM / F1, per-question paired comparisons.
- ✅ **Comparing bases after the same SFT (2 epochs, LR 3e-4):** M2 and the plain 10B run tie (`squad-val` F1 72.53 vs 72.73, `mrqa-ood` 38.41 vs 38.41), so the cooldown's benchmark gains do not survive SFT; the 1B base is clearly behind (62.36 / 31.85). All of them follow the swapped answers: only 0.2–0.3% give the original one, so they copy from the passage rather than recall.
- ✅ **Early vs. late data mixing (`scripts/order_data.py`):** mixing the same 80M tokens of plain web text into a 1B run from the start or only in the cooldown shows no difference after SFT (`mrqa-ood` late − early: −1.20 and +0.77 for two seeds). The two bases of one seed differ by up to 2 points after SFT, far more than reshuffling the SFT batches alone (≤ 0.3 on the macro average, though up to 3 on a single set), so 1-point effects need several pretraining seeds. Mixing from the start is the simpler default.

## GRPO vs. SFT on reading QA

- ✅ **RL against SFT on the same questions (`pinwheel/grpo.py`):** SQuAD train split by article into two halves; the start model is M2 fine-tuned on half A; then on half B either GRPO (F1 reward, 64 questions × 8 samples per step, group-normalized advantages, KL 0.04 to the start, 616 steps) or more SFT for the same steps, each at the learning rate that was best on dev (1e-5 and 3e-4).
  - On `mrqa-ood`, RL − SFT is `+1.81 / +1.51 / +1.68 / +0.87` over four seeds (mean **+1.47**, 95% interval across seeds 0.8 to 2.1), mostly on DuoRC (+3.9) and TextbookQA (+3.3).
  - More SFT does nothing out of domain (−0.3 against the start); RL adds +1.2; in domain (`squad-val`), RL − SFT is +1.2.
  - Matches the direction of *SFT Memorizes, RL Generalizes*, but small at this size, and under the 2 points set in advance as the bar.
- **RL sharpens rather than widens:** `pass@1` 51.6 → 60.3 on `squad-val`, but `pass@16` 80.8 → 77.2 (`mrqa-ood` 48.7 → 43.1); from 4 samples on the start model answers more questions. More SFT spreads the samples instead.
- **Checks on the RL recipe (one seed each):**
  - A reward that counts only recall (flawed on purpose) doubles the answer length and costs 5.3 on `mrqa-ood`.
  - RL straight from the base, without SFT, learns (dev F1 2.5 → 54.6) but never learns to stop, and instead pads the 32-token budget with `#` after the answer, which SQuAD normalization deletes (94% of its answers).
  - An EM reward, no KL, and groups of 4 or 16 stay within the noise of a single run (rerunning the same config moved `mrqa-ood` by 0.9).
- **Sampling speed:** decoding prompts of different lengths as one batch (`GPT.generate_ragged`) cut a sampling step from 2.6 s to 0.4 s. With a mask, PyTorch's attention falls back to a slow kernel for grouped-query attention, so the query heads that share a key head go in as extra query rows.

## LLM judge as the reward (XSum summarization)

- ✅ **Setup (`pinwheel/judge.py`, `scripts/xsum_data.py`):**
  - **Task:** one-sentence summaries of BBC articles (XSum: the article without its lead sentence; the lead is the reference). M2 is fine-tuned on 100k articles, then trained with GRPO on 16 other articles × 8 samples per step for 150 steps, with one of two rewards:
    - a 1–10 score from Gemini 4 Neon (High), called through the `agy` CLI once per group;
    - word F1 against the reference.
- **Blind judging (200 test articles, start + both RL models + reference shuffled and scored together):**
  - The judge-trained model gains **+1.05** with Neon and **+1.10** with Claude Opus 5.5, a judge it never saw (`p ≈ 1e-12`). The judges agree article by article (`r = 0.90` on the per-article gain).
  - The F1-trained model gains nothing (−0.07 / −0.04), though its word F1 rises by 2.2.
  - The judge-trained model's word F1 falls by 2.1.
- **What the judge reward buys:** no sign of gaming the judge at this length, but what it buys is narrow:
  - Its summaries are 30% shorter, copy three times as many 4-grams from the article, and invent fewer names and numbers: 21% contain one the article lacks, against 55% at the start.
  - Scored separately for faithfulness and informativeness, it gains +1.9 / +1.8 on faithfulness (Neon / Opus) and nothing on informativeness (−0.1 / +0.0).
  - The F1 reward leans the other way: +0.34 / +0.16 on informativeness (significant with Neon only), nothing on faithfulness.
- **Distance to the reference:** the human reference scores 7.3–7.6 and the best model 3.6; the gap is mostly informativeness, which neither reward moved much.
- **Quota:** Neon allows about 1,400 calls per 5 hours, which capped the run at 150 steps.

## Quantized CPU & browser inference

- ✅ **Setup (`pinwheel/cpu.py`, `pinwheel/quant.py`):**
  - **Export:** the model maps onto llama.cpp's `qwen3` architecture: QK-Norm, rotate-half RoPE and a tied head. The tokenizer matches ours token for token, and the `f32` file gives the same loss as PyTorch. k-quants need rows of 256, which 640 and 1728 are not, so the formats are the 32-block ones: `q8_0`, `q5_0` and `q4_0`. With `q5_0` and `q4_0`, llama.cpp keeps the embedding and head at 8 bits.
  - **Scoring on the GPU:** each quantized file is turned back into a PyTorch checkpoint of its rounded weights, so the usual evals score it on the GPU. On 4 validation windows and 200 questions, llama.cpp on the CPU and that checkpoint on the GPU differ no more than the float model does between CPU fp32 and GPU bf16 (loss within 0.002, 97–99% of greedy answers identical).
- **Quality (against the float model):**
  - `q8_0` costs nothing: val BPB +0.0001, reading-QA F1 within 0.2, CORE unchanged.
  - `q4_0` costs val BPB +0.018, F1 −0.7 on `squad-val` and `mrqa-ood`, −2.1 on `squad-swap`, and LAMBADA −1.8 points.
  - `q5_0` is in between (+0.004 BPB, F1 −0.3 to −0.5).
- **Speed (batch 1 on an i5-12600K with 6 threads):**
  - Decoding goes from 5.4 ms/token in `f32` to 1.68 ms (`q8_0`) and **1.07 ms (`q4_0`, 934 tokens/s)**; the file shrinks from 203 MB to 54 and 31.5 MB.
  - A 512-token prompt takes about 0.1 s in every format, since reading the prompt is bound by compute.
  - A SQuAD answer (about 200 prompt tokens) takes 65 / 49 / 37 ms in `f32` / `q8_0` / `q4_0`, and 162 ms with `q4_0` on one thread.
  - **PyTorch's own kernels:** its int8 and int4 weight-only kernels are slower than fp32 on this AVX2-only CPU: 2 to 6 s for the same prompt.
- **In the browser (`scripts/demo_site.py`, `demo/index.html`):** the same `q4_0` / `q8_0` files run in the browser (`wllama`, llama.cpp in WebAssembly, on the CPU). With 8 threads, a SQuAD question takes about 120 ms and decoding 1.2 / 1.9 ms per token, close to native; with one thread it is about 0.65 s per question. A static host cannot send the cross-origin isolation headers that threads need, so the demo adds them with a service worker (`coi-serviceworker`).

## Sturdier reader for the demo

- ✅ **Broader reading-QA SFT (`scripts/reader_data.py`):** people typed questions the SQuAD-only model could not handle, so M2 was fine-tuned again with the same recipe on broader data: SQuAD 2.0 (including its 41k unanswerable questions, answered `unanswerable`), the paragraph questions of Natural Questions and HotpotQA, 272k in all, with half the questions lower-cased or without their question mark.
- **Refusals:** it refuses only when the probability that its answer starts with `unanswerable` is above 0.9; otherwise it gives the best answer from the passage. Taken greedily it also refuses 19% of the answerable questions.

| Model | `squad-val` | same, lower case, no `?` | `mrqa-ood` | unanswerable refused |
|---|---|---|---|---|
| SQuAD-only | 72.5 | 63.5 | 38.4 | 0% |
| broader data | 71.1 | 70.2 | 40.3 | 33% (2.5% of answerable) |

- **What it does not fix:** casual questions no longer cost 9 points, and out-of-domain F1 rises by 1.9. Refusing works when the passage names the thing but not what is asked (e.g., the capital of a country it mentions). It rarely works for questions about things the passage never mentions, and plain reading errors remain.

## Outcome

✅ **Goal met:** a measurable gain on an automatic eval (RL over SFT on out-of-domain reading QA, +1.5 over four seeds) and a CPU / browser inference demo (`python -m pinwheel.cpu ask`: an answer in ~40 ms with the 31.5 MB `q4_0` file; live at <https://pancerzh.github.io/pinwheel-llm/demo/>).
