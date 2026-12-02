# Stage 3: v2, Architecture Experiments (M3) ✅

Both multi-token prediction and looped layers win a little at equal tokens or parameters and lose at equal compute, so **v2 = v1**.

## Multi-token prediction (`--mtp`)

- As in DeepSeek-V3: one extra module takes the hidden state at position `i` and the embedding of token `i+1`, runs one more block and predicts token `i+2` through the shared output head (loss weight 0.3; dropped at inference).
- With the same seed the MTP runs saw the same data as the baseline, but not the same initial weights: building the module drew random numbers before the model was initialized, so 51 of the 112 shared tensors (35.6M parameters, the embedding included) started differently. A review caught this; the init now leaves the trunk unchanged.
- 300M tokens: 1.1281, 0.0050 below the seven-run baseline mean of 1.1331; 1B tokens: **1.0592**, 0.0032 below the three-seed mean of 1.0624. Each is a single seed, so the gains are measured but not cleanly attributed to MTP, and the larger lead early in training (−0.014 at step 250 of the 1B run) is no evidence of a mechanism, since runs with different initial weights differ most early.
- We predicted a small loss at 300M (Gloeckle et al. 2024 see MTP hurt small models, with parallel heads); the sign was wrong.
- The module costs 19% more FLOPs per token. At equal compute in the constant-LR phase, MTP at step 4000 is 0.0045 behind the baseline at step 4750 (1.1363 vs 1.1318); the final gap at equal compute was not run.
- **Not adopted.**

## Looped layers (`--n_loop`)

The first and last layer run once and the layers in between run `r` times with the same weights, with a learned vector added at the start of each pass. 300M tokens, against v0's 1.1330:

| Configuration | Unique params | FLOPs | val BPB | vs v0 |
|---|---|---|---|---|
| 6 layers, no loop | 32.5M | 0.63× | 1.1638 | +0.031 |
| 6 layers, middle 4 twice (10 deep, equal compute) | 32.5M | 1.0× | 1.1497 | +0.017 |
| 10 layers, middle 8 twice (18 deep, equal parameters) | 50.7M | 1.73× | **1.1257** | **−0.007** |

- At equal parameters looping wins a little; at equal compute it loses, as the literature says.
- Measured against the 6-layer and 10-layer points, two passes through the middle layers are worth `2^φ` times their parameters with `φ ≈ 0.48` for the small model and `0.22` for the large one (non-embedding counts; the second extrapolates past the larger anchor). These are rough local estimates from two points, not a replication of the literature's 0.46, which comes from a joint fit over 116 runs. The same 73% of extra compute spent on more v0 tokens is worth about −0.032.
- Running more passes at inference than in training only hurts (1 / 2 / 3 / 4 passes: 1.354 / **1.126** / 1.151 / 1.192), since the model never saw another count; and the per-pass vectors ended up too small to matter (zeroing them costs 0.0004).
- Two follow-ups on the 6-layer model, scored at 4 passes:
  - Scaling each pass's update by `2/r` at inference, as in *Training-Free Looped Transformers* (arXiv:2605.23872), slows the decline (1.225 → 1.188) but still never beats the 2 passes it was trained with.
  - Training with a random 1–4 passes per batch makes any count from 1 to 6 usable (1.155 at 4 passes, 1.176 even at 1), yet the extra passes add almost nothing, and its best count (3) is still 0.004 behind the fixed two-pass model.
- **Not adopted.**

## Upcycling (GLM-5.4 style)

- A trained model made to run its layers twice, then trained further: v1 continued for 200M tokens with its middle 8 layers run twice, against v1 continued unchanged, with the same schedule and data order (`--init_from`).
- Before any training the looped model is 0.079 worse; by step 300 it is level with the unchanged run, but by then both have risen to 1.113 (v1 itself scores 1.062), so this does not show how cheap the surgery would be under a gentler schedule.
- At the end it is 0.0031 ahead at equal tokens (1.0723 vs 1.0754), a single pair at about the noise threshold, and 0.0066 behind at equal compute (v1 continued for 347M tokens: 1.0657), the same picture as looping from scratch.
- All three ended worse than v1's own 1.0620. The continuation changed three things at once (a fresh optimizer, warming back up to the peak learning rate, and a cooldown a fifth as long), and the curves jump as the learning rate rises, but which of the three costs most is untested.
- **Not adopted.**

## 300M noise floor

- Seven runs of v0 under the current recipe (seed 0 three times, seeds 1–4 once) give a mean of **1.1331** with std **0.0011**, so for this recipe two single runs must differ by about **0.003** before the gap counts. For other architectures or for continued training it is only a rough screen.
- Rerunning the same seed on the same machine is not bit-identical either: the gradient norms already differ at step 10, and the final scores spread by 0.0013, about as much as a change of seed.
