# Stage 11: Interpretability, Task Interference & Prefix-LM Prompts (M11)

Goal: find out *how* the five-task model plays its games, and use what we find. The stage has four parts:
1. Validated interpretability tools.
2. Task interference: does co-training help, and can gradient projection protect English?
3. The circuits of all four games.
4. A fix suggested by the circuits: a prefix LM over the prompt. It became the model the games hub now serves.

Interactive report covering the four games and the causal vs bidirectional comparison: <https://pancerzh.github.io/pinwheel-llm/othello-circuit/>.

## Tools and Null Checks

| Module | What it does | Validation |
|---|---|---|
| `pinwheel/patching.py` | Activation patching through nnsight (Zhang & Nanda 2024): STR and Gaussian-noise corruption; residual, head, attention, MLP and embedding sites; LD, probability and KL effects | Matches an independent PyTorch-hook reference exactly. Reproduces GPT-2 small IOI on 500 prompts (`scripts/ioi_patching.py`): 7 of 12 detection cells identical to the paper; the rest differ at borderline heads (bootstrap detection rate 0.5–0.9), plus one stable extra detection under S2-GN KL. |
| `pinwheel/neurons.py` | Task-specific neurons (Leng & Xiong 2024) | Uses exact single-neuron ablation (`exact_relevance`). |
| `pinwheel/probe.py` | Linear probes and steering | Recovers planted codes; does not fit random labels. |
| `pinwheel/crosscoder.py` | Crosscoders with L1 or BatchTopK sparsity, plus Latent Scaling (Minder et al. 2025) | Recovers 48 planted features at cosine 1.000; a model compared with itself yields 0 one-sided latents. |
| `pinwheel/interp/` | Shared hooks, `Paths` (attention path patching), checkpoint loading and a cluster bootstrap | Used by all later analysis scripts. |

Each tool got a null or known-truth control. Three published shortcuts failed:

- **First-order Taylor attribution misses the neurons that matter most.** Zeroing L7.308 costs Othello +0.92 nats, while Taylor estimates about 0. Ranking now uses exact ablation.
- **The 2-SD patching rule has no null hypothesis.** It flags about 5% of components even when none has any effect. Detections are now checked with a sign-flip permutation test under Bonferroni correction.
- **A readable board is not a world model.** The M2 base, which never saw Othello, reads the board as well as 10e does: board state 0.952 vs 0.920, legal-move F1 0.665 vs 0.648. Our prompts *contain* the board, so claims must rest on how 10e differs from the base, or on interventions.

## 11a / 11b: Task Interference

Every run starts from M2 and trains 9,317 steps (one epoch of the 60k Othello set) with one seed.

| Run | Change | `val_bpb` | Othello vs `ab2` / `ab4` |
|---|---|---|---|
| `11a-oth` | Othello only, replay 0.1 | 1.1265 | 82.0 / 40.1% |
| `11a-both` | Othello + 2048 | 1.1466 | 75.6 / 38.6% |
| `11b-proj-ffn` | PCGrad projection of FFN gradients off the language gradient | 1.1256 | 78.7 / 39.4% |
| `11b-proj-vof` | PCGrad on V, O and FFN | 1.1254 | 76.0 / 39.0% |
| `11b-rw02` | replay 0.2 | **1.1062** | 75.4 / 39.3% |
| `11b-rw04` | replay 0.4 | **1.0942** | 77.6 / 36.4% |

- **Co-training (E1).**
  - 2048 gains a little: 4096 reach rate +6.5 pp (p ≈ 0.07), mean score +2.3k.
  - Othello does not gain: −6.4 pp against `ab2`, level against `ab4`.
  - The two tasks' English costs add up.
- **Projection vs replay (E2).**
  - Neither projection recovers English.
  - Raising replay is the cheap lever: 0.1 → 0.2 → 0.4 gives 1.1265 → 1.1062 → 1.0942. Othello does not drop significantly until 0.4.
- **Where 10e's English cost lives** (`scripts/lang_token_loss.py`, `scripts/lang_restore_scan.py`).
  - **Uniform loss.** The extra loss is spread over token classes in proportion to how often they occur; the largest is on `.`, `,`, `the` and `of`. It is a uniform loss of fluency.
  - **No part restores it alone.** Restoring any single module (Q/K, V/O, FFN or norms) to its base value makes English *worse*: the parts moved together.
  - **Shrinking helps a little.** Interpolating 10% of the way back to the base recovers 8.3% of the English gap and leaves the four games' teacher-forced accuracy unchanged.

## The Game Circuits (10e, Replicated on 10b)

### Othello: How Legality Is Computed

1. **Neighbour heads (L0–L1).**
   - They attend at exact token offsets (1, 10, 11, 12), using RoPE's highest-frequency dimensions.
   - Zeroing 4 q/k-norm parameters makes every game collapse (Othello exact match −23).
2. **Direction neurons (L1–L6).**
   - They detect the end of a line, whatever its length (e.g. L3.54, L1.924).
   - **Legality is computed at whichever end of a line comes later in the text.** Up-left lines are computed on the empty cell itself (probe AUROC ≈ 1). Down-right lines are computed on the sealing disc, which comes later.
   - Ablation is direction-specific: legal-move probability mass drops 14–21% on the matching side.
3. **Readout heads.**
   - Heads that read the target cell (L9.6, L7.2, L7.3) serve *near* cells.
   - Heads that read the sealing disc (L9.5, L9.7, L7.8, L8.1 in 10e) serve *far* cells.
   - Pushing on the residual gives a double dissociation: near cells respond only to their own token, far cells only to the sealing disc.
4. **L9 row and column gates.**
   - There are 1–2 neurons per row or column, with legal-vs-trap AUROC 0.92–1.00. Each suppresses its row by default and opens it when the cell is legal.
   - They are recruited from M2's own digit and letter output neurons: all 19 share their sign with the base, and their direct effects are amplified 3.5–15.5×.

**Behaviour follows from this.** Trap errors follow how far apart the line's ends are in the text, not their direction on the board. After a transpose, a down-left trap (far) becomes up-right (near), and its error drops from 0.0012 to 0.0003; the reverse change raises the error from 0.0002 to 0.0017.

### Minesweeper, Cube, 2048: The Same Rule

| Game | Finding |
|---|---|
| Minesweeper | Safety is computed where the proof's last clue is written. A teacher cell whose proof finishes *after* it (far) has about 20× more unsafe mass in a within-position orientation test (10e; 7× in 10b). L7.5 reads the "proof complete" tokens 8.5× more than other blocks. The Othello L9 gates also act here, but supply only 10–15% of the logit margin. |
| Cube | An edge piece's identity appears only on its *later* sticker: probe 0.985 at L8, against 0.50 on the earlier sticker. Swapping the last sticker's K/V costs 2.9–4.7 nats; swapping the earlier one, about 0 (Cross-1 positions). |
| 2048 | A move's value is summed up *after* its block. Swapping only the 3 tokens after the teacher's block costs as much as swapping the whole block (−1.33 vs −1.35). Damage grows row by row (−0.09 → −0.68). See the stage 12 addendum for how a prefix LM moves this. |

**Common account:** under a causal mask, information can only be combined at the last token where all its inputs have appeared. Readout heads in L7–L9 then fetch it from those positions. When the needed inputs come later in the text than the position that needs them, the model is worse there: this is the *far-side deficit*.

## 11c: Fixing the Far-Side Deficit

Single-task Othello uses the 10c recipe (50k canonical games) with five variants:
- **`double`**: the board written twice.
- **`blank`**: a second copy filled with `?`, controlling for the extra positions.
- **`moves`**: a list of legal moves appended.
- **`flips`**: the discs each move would flip, appended.
- **`bidir`**: a true prefix LM. The prompt attends both ways; the answer stays causal. The model config option is `bidir_prefix`; `sft --bidir_prompt` makes each prompt bidirectional through `<|assistant|>`.

| Variant | Masked vs `ab2` / `ab4` | Far-trap vs near-trap mass |
|---|---|---|
| `10c` (causal) | 79.3 / 38.1% | 0.0012 vs 0.0003 |
| `double` | 78.4 / 37.4% | **0.0003 vs 0.0003** |
| `blank` | 77.3 / 37.1% | 0.0013 vs 0.0003 |
| `bidir` | 82.5 / 37.7% | **0.0003 vs 0.0001** |
| `moves` | 71.2 / 31.0% (worse, p ≤ 0.01) | — |

- **Which variants remove the deficit.** Re-reading the board (`double`) or reading it bidirectionally removes it; extra positions alone (`blank`) do not.
- **Where legality is computed under `bidir`.** It moves back onto the empty cell's own token: every direction probe reaches 1.000 by L2–L4, while the causal model plateaus at 0.79–0.87 for far directions.
- **Why masked decoding showed no gain at 50k.** Masked decoding removes legality from the measurement by design.
- **Free decoding shows the gain.** Illegal moves fall 4–6×. Against `greedy`: +4.8 pp (p = 0.004). Against `ab4`: +5.6 pp (p = 0.057).
- **More data widens the gap:**

| Comparison (paired, 472 games per opponent) | vs `ab4` | vs `teacher` |
|---|---|---|
| 120k canonical, masked: `10d` → `bidir` | 44.5 → **53.0%** (+8.5, p = 0.005) | 12.9 → 16.7% |
| 120k, 2 seeds × 2 seeds (cross pairs) | +8.5 to +10.8 pp in all 4 pairs | — |
| 120k raw orientation, free decoding | 40.3 → **53.6%** (+13.4, p = 9e-6) | 10.6 → 17.4% (+6.8, p = 0.0015) |
| 250k canonical, masked | 56.4 → 54.7% (−1.7, p = 0.54) | 16.6 → **23.0%** (+6.4, p = 0.009) |

With the prefix LM, neither crutch helps much anymore. Raw orientation with free decoding (53.6%) matches canonical orientation with masked decoding (53–55%). For causal models, the two crutches are still worth about 4 pp.

### 11e: Minesweeper Under a Prefix LM

- **Win rate** (teacher ceiling 95.3%): 92.8% causal, 94.8% bidir at 100k games (+2.0 pp, p = 0.0004), 95.1% at 160k, **95.5% at 320k**. On those same 1,000 games the teacher wins 95.3%.
- **Unsafe probability mass** (`scripts/mines_margin.py`, 3,000 games, paired):
  - At 100k, bidir vs causal: −82% on single-rule positions, −29% on coupled positions, −28% excess risk on guesses.
  - Bidir at 160k ≈ causal at 320k, so the prefix LM is worth about twice the data.
- **The far–near gap.** In the training orientation it is already gone at 100k: probe AUROC for far-safe cells is 0.997, the same as near. In the 7 unseen orientations the gap shrinks with data (0.00089 → 0.00032 → ≈ 0) and reaches 0 at 320k.

## 11d: The Five-Task Model With a Prefix-LM Prompt

`11d-quint-bidir-canon-120k` is the 10e recipe plus `--bidir_prompt true`. Paired comparison with 10e:

| Benchmark | 10e | 11d | Δ |
|---|---|---|---|
| Othello masked vs `ab4` / `teacher` | 40.3 / 10.0% | 46.2 / 16.6% | +5.9 (p = 0.039) / +6.7 (p = 0.0005) |
| Othello free vs `ab4` | 38.2% | **48.1%** | **+9.9 pp** (p = 0.0009) |
| 2048 mean score / reach 4096 | 55,081 / 55.3% | **58,831** / 61.6% | +3,750 ± 2,233 (p = 0.001) / +6.3 pp (p = 0.002) |
| Minesweeper win rate | 93.0% | 94.5% | +1.5 pp (p = 0.004) |
| Minesweeper unsafe mass, single rule | — | — | −95% (CI excludes 0) |
| Cube strict / miss | 100% / 7.4e-4 | 100% / 5.1e-4 | miss −30% (CI excludes 0) |
| `val_bpb` / HellaSwag | 1.1387 / 28.07% | 1.1335 / 27.84% | −0.005 / −0.23 pp (p = 0.45) |

- **Deployment.** All four games improved or held and English did not regress, so 11d replaced 10e in the [games hub](https://pancerzh.github.io/pinwheel-llm/game/).
- **In the browser.** A GGUF with `causal = false`, plus a prompt cache, gives exactly a prefix LM in llama.cpp/wllama: the prompt is prefilled in one bidirectional pass, and every decoded token then sees the whole cache. A single-task bidir model agreed with PyTorch on 60/60 positions in headless Chromium.

## Predictions Registered Before Results (11c–11e)

| | Prediction | Outcome |
|---|---|---|
| P1 | Minesweeper bidir: far/near unsafe-mass ratio < 3 | **Failed as stated** (ratio ≈ 4). The ratio was a poor metric: near mass fell too. The far deficit is gone in the training orientation and fades with data elsewhere (11e). |
| P2 | Minesweeper bidir win rate > causal | Holds: +2.0 pp (p = 0.0004). |
| P3 | 120k Othello, second seed: all 4 cross pairs positive against `ab4`, mean > +4 pp | Holds: mean +9.6 pp. |
| P4 | 250k Othello: bidir − causal ≥ +6 pp against `ab4` | **Fails** (−1.7 pp, n.s.); against the teacher +6.4 pp (p = 0.009). |
| P5 | 120k raw, free decoding: +9 to +20 pp against `ab4` | Holds: +13.4 pp. |
| P6 / P7 | Minesweeper single-rule unsafe mass falls (single-task / 11d) | Hold: −82% / −95%. |

## Takeaways

1. **The causal mask decides where a computation can happen.** In all four games, information is assembled at the latest token among its inputs, and positions whose inputs arrive later are measurably worse.
2. **A prefix LM over the prompt removes that constraint** at no English cost. It improves Othello, 2048 and Minesweeper, and slightly improves Cube's margins.
3. **Measurement can hide gains:**
   - masked decoding, which removes legality from what is scored;
   - win rates near a teacher's ceiling;
   - probabilities on saturated outputs, where logit margins are what move;
   - ratio metrics whose denominator also shrinks.

[Stage 12](stage-12-transfer.md) tests whether the account transfers to tables and SQuAD.
