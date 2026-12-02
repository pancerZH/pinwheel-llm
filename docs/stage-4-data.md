# Stage 4: v3, Data Scaling and Distillation (M4) ✅

Overtrain v1 to 10B tokens (~200 tokens/parameter), then anneal on high-quality data (`M2`), and test online logit distillation.

## Data scaling (1B → 10B tokens)

- ✅ **First data-scaling runs (AdamW baseline on a fresh 4B-token set, same validation set):** 1B / 2.5B / 4B tokens reach 1.0850 / 1.0430 / **1.0250** (the 2.5B point is a 0.5B cooldown branched from the 2B checkpoint of the 4B run). Along this curve each doubling of the budget gains about 0.03 (0.032 then 0.027), so at 1B (20 tokens per parameter) the model is far from its capacity. The budget changes two things at once: the loader samples windows with replacement, so 1B / 2.5B / 4B cover about 0.63B / 1.86B / 2.53B distinct file positions, and the curve does not separate more steps from more new text. At 4B: HellaSwag **29.4**, 0.5 short of GPT-2 124M; CORE +0.273 → +0.302.
- ✅ **v1 overtrained to 10B tokens (~200 per parameter)** on all of FineWeb-Edu `sample-10BT` (12.04B tokens, same validation set), with a checkpoint every 0.8B and cooldowns branched from them for 1B / 2B / 4B / 8B, each a fifth of its total like a standalone WSD run.
  - The five points — **1.0609 / 1.0311 / 1.0075 / 0.9886 / 0.9836** — lie on one power law: `L ≈ 0.915 + 0.146 · D^-0.33` with `D` in billions of tokens. Fitted on 1B–4B it predicted 8B within 0.0002, and fitted on 1B–8B it predicted 10B within 0.0002.
  - Each doubling gains less (0.030, 0.024, 0.019), with no plateau yet.
  - The 1B branch matches v1's own 1B runs (1.0609 vs a three-seed mean of 1.0624), and at 4B v1 leads the old AdamW recipe by 0.0175, down from 0.024 at 1B. All five landed inside the ranges written before the runs, though the point estimates were optimistic from 4B on.
- ✅ **Stretch goal met (HellaSwag ≥ 29.9%, GPT-2 124M level):** at 10B, HellaSwag reaches **30.81** against GPT-2 124M's 29.89 (paired McNemar `p = 0.011`), ARC-Easy 44.8 against 40.5; GPT-2 still leads on PIQA (62.5 vs 60.8, not significant) and BLiMP (82.5 vs 79.5), with 2.4× our parameters. Our model crossed 29.9 between 4B and 8B.

## Validation overlap & batch-size checks

- ✅ **Does seeing copies of validation text help?** Against the whole 12B file, 923 of the 2,048 validation windows share a 64-token span with training text, up from 543 against the 4B file. The 380 newly marked windows have copies only in the last 8B of the file, so the 4B branch had a chance to see them and the old 4B run did not. Their difference against the 1,125 clean windows changes by `+0.0010 ± 0.0006` between the two models (bootstrap over windows): no measurable gain from having seen the text, at the 0.3–0.8 expected sightings per copy that these budgets give. Those 380 windows are easier for all our models, including ones that never saw them (by 0.006–0.008), but not for GPT-2, so they are typical FineWeb-Edu text rather than remembered text.
- ✅ **Batch 256k at 4B:** DeepSeek's hyperparameter scaling law puts the best batch near 250k at this compute, so v1 ran 4B with only the batch doubled, at LR 2e-3 and 1.5e-3. Final val BPB 1.0077 and 1.0091 against 1.0075 for 128k: a tie at best, so 128k stays. Both 256k runs led by about 0.02 at the end of the stable phase and lost it in the cooldown: a larger batch jitters less at a constant LR, and the cooldown removes the jitter anyway, so batch and LR only compare after a cooldown.

## Quality cooldown (`M2`)

- ✅ The last 2B of the 10B run was redone on a mix of FineWeb-Edu documents scoring ≥ 4 (60%), Cosmopedia v2 (25%) and FineMath 4+ (15%), picked from three mixes screened at 1B (`scripts/anneal_data.py`).
- Tier 2 CORE +0.3413 → **+0.3457**, mostly ARC-Easy (+3.5 points, `p = 3e-6`) at a cost on BLiMP (−1.8, `p = 1e-5`); HellaSwag **30.92**; val BPB 0.9836 → 1.0140, the expected cost of moving away from the validation text.
- Against GPT-2 124M it is now a tie with different strengths: ahead on HellaSwag, ARC-Easy and SciQ, behind on BLiMP, LAMBADA and PIQA, CORE 0.002 short (+0.3457 vs +0.3476).
- Swapping half of the FineWeb-Edu share for plain web text lifted BLiMP and LAMBADA together at 1B, but cost 2.3 on ARC-Easy, and was not taken to 10B.

## Online logit distillation

- ✅ Students trained from scratch on the v1 recipe against a frozen teacher with the same tokenizer — the 10B run itself (`--teacher`, `--kd_weight`, `--kd_temp`, `--kd_topk`; `loss = 0.1 · cross-entropy + 0.9 · KL(teacher ‖ student)`, `T = 1`).
- Read off the power law above, the sample efficiency is **2.2×** at 300M (1.0816 vs 1.1331), **2.0×** at 1B (1.0319, the level of plain 2B) and **1.56×** at 2B (1.0152).
- The student closes about a third of the gap between plain training at its budget and the teacher (34%, 39%, 33%), and a teacher only as strong as the student gives nothing after the cooldown, so a 10B student should land at the teacher.
- Teachers from 1B to 10B lift a 300M student by 0.037 to 0.052, saturating from 4B on; temperature 2, or no true labels at all, does slightly worse.
- **The gain lives in the full distribution:** distilling only the teacher's top 16 tokens, renormalized as stored top-k logits would allow, ends 0.0065 worse than no distillation (19% of true tokens fall outside the top 16, and the student learns to give them almost nothing), and its argmax alone ends 0.216 worse.
- Part of the lead is noise reduction that the cooldown brings anyway: the lead at the end of the stable phase shrinks by a quarter at 300M and by two thirds at 2B.
- At equal BPB the benchmarks match plain training (distilled 1B vs plain 2B: CORE +0.3042 vs +0.2993, no paired difference significant), and the gain is the same on the validation windows the teacher never saw a copy of.
- **Not adopted:** it costs 24% throughput, and requires a teacher trained on 10B first.
