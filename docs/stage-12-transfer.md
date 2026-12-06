# Stage 12: Do the Causal-Mask Findings Transfer Beyond Games? (Tables, SQuAD, Prefix-LM Continued Pretraining)

Goal: test whether what the board games showed about the causal mask also holds on ordinary reading tasks: synthetic markdown-table QA (12a) and SQuAD (12b). The predictions were written down before any result came in. Then 12c gives the base model a rightward-reading prior through prefix-LM continued pretraining, because learning to read rightward from a causal base turned out to be the bottleneck.

## Background: Two Deficits of a Causal Reader

On the game boards (Othello, Minesweeper, 2048), a causal model judges each cell from what came before it. Two things follow:

1. **Question after the context.** While reading the context, the model does not yet know what will be asked. Every per-row judgment must be squeezed into the few positions after the question.
2. **Dependencies that point right.** Within the context, a cell whose answer depends on later text (the board's "far side") is judged without that text.

A prefix LM (`--bidir_prompt`: the prompt attends both ways up to `<|assistant|>`) removed the far-side deficit on the games. The bidirectional five-task model `11d-quint-bidir-canon-120k` is the one now serving the [games hub](https://pancerzh.github.io/pinwheel-llm/game/); see the [four-game mechanism report](https://pancerzh.github.io/pinwheel-llm/othello-circuit/). Putting the question first fixes deficit 1 but not deficit 2. So the two masks make different, testable predictions.

### Predictions (Registered Before Results)

| | Prediction |
|---|---|
| **T1** | A causal model does worse with the question after the context than before it, and more so on questions that need many rows and columns. |
| **T2** | A bidirectional model is insensitive to question order. |
| **T3 / T3′** | With the question after, bidirectional beats causal, by more on cross-row and cross-column questions than on single-row lookups. |
| **T4** | A causal model does worse on *far* items (the condition column is right of the target column in the same row) than on *near* items, even with the question first. A bidirectional model shows near ≈ far. |
| **T5** (discriminating) | With the question first for both, bidirectional ≈ causal on near items but still beats it on far items. If T5 failed, the direction mechanism would not have transferred. |
| **T6** | Causal, question first: *rank-late* (reference row among the last 4) is harder than *rank-early*. Bidirectional: no difference. |
| **12b** (low confidence) | On SQuAD with the question after, bidirectional beats causal by less than 1 F1. |

## Setup

- **12a tables (`scripts/table_data.py`).** Each table has 8 rows: a name column plus 5 number columns with values 0–99, distinct within each column.
  - Question kinds:
    - Single-row controls: `lookup1` and `lookup2-near/far`.
    - `count1–3`: 1–3 conditions.
    - `argmax`, plus `argmax2-near/far`: the target is read from the argmax row.
    - `colcmp`: how many rows have A greater than B.
    - `rank-early/late`: how many rows have a larger A than a named row.
    - `famax`: filter, then take the max across rows.
  - Every item exists in both orders with identical text, so pairs differ only in question placement.
  - Three table formats:
    - variable-width (plain markdown);
    - `--fixed`: zero-padded numbers and one-token names, so every row has the same length;
    - `--labeled`: every cell names its column, e.g. `score=47`.
  - Training: SFT from M2 (`4b-anneal-m2-10b`) with lr 1e-3, batch 256, 1 epoch.
  - Evaluation (`scripts/table_eval.py run`): 4,000 tables × 13 kinds. Two scores:
    - exact match;
    - miss = 1 − P(answer) under teacher forcing.
  - Statistics: paired bootstrap over tables.
- **12b SQuAD.**
  - `scripts/squad_qfirst.py` writes the question-first sets.
  - Recipe: the stage 5a reading recipe, with lr 3e-4 and batch 64, trained for 2 or 6 epochs.
  - Scoring: F1 on all 10,566 squad-val questions, with a paired bootstrap over questions.
- **Attention cuts** (`table_eval.py block`, `squad_order.py block`). One class of attention edges is masked at inference, and the cut's effect is the rise in miss on the gold answer. Cuts:
  - `t->q`: table tokens attend to question tokens;
  - `q->t`: question tokens attend to table tokens;
  - `t->t right`: rightward attention inside the table;
  - `right`: every rightward edge;
  - for SQuAD, the same cuts with passage `p` in place of table `t`.

  Controls: with nothing cut, the logits match the uncut model exactly. On causal models, every rightward cut is exactly 0.

## Results by Prediction

| | Verdict | Evidence |
|---|---|---|
| T1 | **Holds** | Tables (variable-width, 1M rows): `colcmp` **+34.9 pp** (65.0 → 99.9%), `count2` +17.0, `count3` +15.8, `famax` +11.7. Single-row lookups are at ceiling in both orders. Seed noise is 2–6 pp. Labeled tables, 250k: +12.2 pp overall. SQuAD: **+4.3 F1** (2 epochs) and +5.2 (6 epochs); about +4.4 on every base. |
| T2 | **Fails before the rightward route is learned; holds after** | SQuAD on M2, 2 epochs: bidirectional gains **+6.3 F1** from question-first, more than causal's +4.3. The gain shrinks to +2.2 at 6 epochs, and to +1.7 at 2 epochs on the prefix-LM base. Tables: after a cross-order warm start (below), question-after bidirectional (86–100%) matches question-first bidirectional (86–99%). |
| T3 / T3′ | **Holds once bidirectional learns** | SQuAD, question after: +5.5 F1 at 6 epochs (three seeds, +4.9 to +5.6). On the prefix-LM base, +6.9 already at 2 epochs. Tables, the one cold M2 bidirectional run that learned: +20.3 pp over the same-seed causal model, driven by `colcmp` +28.5, `famax` +25.0 and `count1` +18.2 while single-row lookups were at ceiling; it is also the only M2 run to learn `rank` (95%). |
| T4 | **Holds in direction; small and transient** | `argmax2` far − near miss, causal: +0.016 (question first, 250k), +0.006 (500k), +0.016 (variable-width, question after). All 13 bidirectional runs: ≈ 0. Causal models learn near before far (`argmax2`: step 250 vs step 400). |
| T5 | **Holds in direction on `argmax2`; weak-to-moderate evidence** | Both question first, 250k, paired on the same tables, bidirectional − causal exact match. On the C base: near **−0.05 pp** [−0.43, +0.30], far **+0.83 pp** [+0.37, +1.27]. On the P base: near +0.60, far +1.38. `lookup2` is at ceiling. |
| T6 | **Untested** | Causal models never learned `rank` on labeled tables (≈ 12%, chance), even question-first at 500k. |
| 12b | **Underestimated** | On M2 at 2 epochs: +0.3 [−0.5, +1.1] F1, as predicted. But with more training or a prefix-LM base the gain is 5–7 F1. |

## The Table Plateau: Column Binding, Not Direction

On variable-width tables, all 5 cold bidirectional runs (both orders, seeds 0–1, 250k and 1M rows) stayed at 25–30% exact match, with dev loss 0.53 against causal's 0.16. The stuck models found the right row 100% of the time but picked a column unrelated to the one asked (about 1 in 5 correct). In other words, they never bound header names to column positions. Fixed-width tables did not rescue them, and made the causal model stall too (24.5%), so the cause is not "a bidirectional model cannot count `|`". Writing the column into every cell (`--labeled`) let causal models learn reliably (3/3). Bidirectional runs still varied by seed: question after, s0 71.2% and s1 91.4%; question first, s0 stuck at 20.9%. On the plateau the gradient norm is low (0.34–0.37 against causal's 0.4–0.6) and the loss is flat. Four times the steps did not help.

## Which Route the Model Uses (Attention Cuts)

- **Tables, labeled, question after, 250k.**
  - Causal: cutting `q->t` costs +0.40 miss. Every rightward cut is 0.
  - The bidirectional run that learned (91.4%) took the opposite route. Cutting `t->q` costs **+0.74**; cutting `q->t` costs only +0.004. Every table token reads the question to its right, and the answer is then pulled from table tokens. This is the same information flow as a causal model with the question first, mirrored.
  - Cutting rightward attention inside the table costs +0.92 on `lookup2-far` against +0.08 on `lookup2-near`. Far items depend on attention to the right within the row, which is the T4 mechanism.
- **SQuAD on M2, 2 epochs.** The bidirectional model hardly uses cross-segment rightward attention. With the question after, cutting "passage reads the later question" costs +0.021 miss. It already uses rightward attention inside the passage: +0.080 (question after) and +0.141 (question first).
- **SQuAD on M2, 6 epochs.**
  - Cross-segment rightward attention grows to +0.082. This is what drives the 6-epoch bidirectional gain with the question after.
  - The question-first bidirectional model's extra F1 runs through within-passage rightward attention (+0.157), not through the question reading the passage (+0.014). A cut's cost bounds how much the model relies on that path. It does not measure the gain.

## Warm Starts: Stable, but Locked In

Starting from labeled causal checkpoints, switching to bidirectional and training on 250k fresh tables:

- **Stability.** 6/6 runs learned, against 1 fully learned, 1 partly learned and 1 stuck cold. The switch shock (question after: dev loss 0.26 → 1.23) recovered within 100–200 steps.
- **Question after, no rerouting.** The models kept the causal `q->t` route (cut +0.48; `t->q` only +0.01) and gained about +1 pp. Training one more round of 250k tables began the rerouting: +9.3 pp, `colcmp` +49, and the `t->q` cut cost rose from +0.01 to +0.16.
- **Cross-order warm start.** Starting from a *question-first* causal model and switching to question-after bidirectional gave 99.75% and 86.2% for seeds 0 and 1. The same start kept causal reached 54.0% and 47.2%. These models reuse the question-first "table reads question" circuit, now pointing right (`t->q` cut +0.94 / +0.81; `q->t` 0.0001). This is the clearest table evidence that bidirectional attention is equivalent to moving the question first.

## 12c: Prefix-LM Continued Pretraining

`pinwheel/train.py --prefix_frac 0.5` makes half of each step's micro-batches prefix-LM. Each row gets a random prefix length P ∈ [1, 1024). The prefix is bidirectional, and the loss counts only positions ≥ P − 1. The prefix lengths come from the loop RNG, so both bases read the same data windows.

- **Bases.** Both start from M2 and see 0.3B tokens of the M2 anneal mix, at lr 3e-4 with a √ decay to 0.
  - **P** = `12c-m2-prefix-300m`.
  - **C** = `12c-m2-causal-300m`: the same run with `prefix_frac 0`, as a control.
- **Causal quality** (P − C, paired):

  | Measure | P − C |
  |---|---|
  | val BPB | +0.0021 (P 1.0154, C 1.0133, M2 1.0140) |
  | HellaSwag | −0.28 pp [−0.53, −0.04] |
  | BLiMP | −0.80 pp [−0.97, −0.62] (not predicted) |
  | ARC-e, PIQA | not significant |

- **Why it helps.** At step 0 of SQuAD SFT, flipping the mask from causal to bidirectional raises the answer loss by +0.76 nats on M2 and on C, but by only +0.05 on P. P can read bidirectionally from the start; M2 and C lose their causal reading.
- **SQuAD, 2 epochs** (F1):

  | Arm | P | C | P − C |
  |---|---|---|---|
  | bidir, question after | **79.2** | 73.4 | **+5.85** [5.13, 6.49] |
  | bidir, question first | 80.9 | 79.3 | +1.57 [0.92, 2.16] |
  | causal, question after | 72.3 | 72.2 | +0.06 |
  | causal, question first | 76.7 | 76.8 | −0.08 |

  P at 2 epochs already beats M2 at 6 epochs (77.1). On P, the bidirectional model uses the cross-segment rightward cut from the start: +0.122 against C's +0.025.
- **Tables, labeled, bidirectional, question after.** Accuracy on non-`rank` kinds, then on `rank`, in %:

  | Seed | P | C | M2 |
  |---|---|---|---|
  | s0 | 88.1 / 13 | 94.3 / 13 | 81.7 / 13 |
  | s1 | 88.7 / 12 | 79.9 / 13 | 90.7 / 95 |
  | s2 | 92.2 / 13 | 52.4 / 20 | — |

  P never stalled. With 500k tables and per-kind dev loss logged every 50 steps (`sft --dev_by_subset`), P passed column binding within 250 steps on both seeds. C took 1,050 steps on one seed and 250 on the other. After that, C was no slower.
  - At 500k, all four runs reach 97–100% on non-`rank` kinds.
  - `rank` was learned in 2 of 4 runs (P s0, C s2). Each time it was an abrupt jump at a random step, so it does not depend on the prefix prior.
- **Convention adopted.** Later bidirectional experiments start from P, so that slow rightward learning does not hide the bidirectional gain.

## SQuAD Seeds (6 Epochs, M2)

| Seed | causal-after | bidir-after | bidir − causal | causal-before | bidir-before | bidir − causal |
|---|---|---|---|---|---|---|
| 0 | 71.66 | 77.12 | +5.46 | 76.87 | 79.31 | +2.44 |
| 1 | 72.19 | 77.13 | +4.94 | 77.08 | 79.81 | +2.73 |
| 2 | 71.54 | 77.13 | +5.59 | 77.28 | 79.72 | +2.44 |

Across seeds, question-first raises causal F1 by +4.9 to +5.7 and bidirectional F1 by only +2.2 to +2.7. With the question first, bidirectional still leads by +2.4 to +2.7. Seed-to-seed spread (at most 0.65 F1) is smaller than the paired interval from question sampling, so the 6-epoch gaps hold.

The three identical bidirectional F1 scores with the question after are a coincidence. The seeds really are 0, 1 and 2, and only about 65% of predictions agree pairwise.

## Addendum: Where a 2048 Move Is Summed Up (10e vs 11d)

`scripts/tiles_causal.py` blocks the answer position from reading parts of the teacher move's block. It runs on 2,000 held-out positions with four legal moves. The table shows the change in log P(teacher move); the two models differ only in the mask.

| Part of the teacher's block | 10e (causal) | 11d (prefix LM) |
|---|---|---|
| 3 tokens right after the block | **−1.33** | −0.18 (other blocks: −0.15) |
| Row-end newlines | −0.40 | −0.003 |
| Rows 1 / 2 / 3 / 4 | −0.09 / −0.22 / −0.35 / −0.68 | −0.08 / −0.23 / −0.22 / −0.10 |
| 16 cells | −0.71 | **−0.98** |
| Label before the block | −0.06 | **−0.45** |

The causal model can only sum up a board after it: in the last row, the row ends and the tokens that follow the block. The prefix LM sums it up inside the cells and in the label *before* the block. Only a model that reads rightward could do the latter. Ablating heads gives no specific result for either model: the top heads cost no more than random head groups.

## Conclusions

1. **The causal-mask account transfers.**
   - Question placement matters to a causal reader on tables and on SQuAD, most on questions that need many rows (T1).
   - On tables, the within-row direction deficit appears as predicted, but it is small and mostly makes far items learn later (T4, T5).
2. **Bidirectional gains need a model that has learned to read rightward.** From a causal base, this is slow (SQuAD) or a gamble on a plateau (tables). A short prefix-LM continued pretraining fixes most of it at little causal cost.
3. **Once learned, bidirectional attention gives what a question-first layout gives, and more.**
   - The same information flow appears, mirrored: the context reads the question.
   - Bidirectional models also read rightward inside the context, which question-first cannot do.
4. **Unresolved:** `rank`, which needs every row compared with a reference row, is learned in abrupt jumps at random steps whatever the mask or base. T6 could not be tested at 50M.

## Reproduce

```bash
uv run python scripts/table_data.py --labeled --train 250000         # 12a sets (both orders)
uv run python scripts/squad_qfirst.py                                 # 12b question-first SQuAD
uv run python -m pinwheel.train --init_from ckpt/4b-anneal-m2-10b.pt --data_dir data/tok8192/anneal-m2 \
    --prefix_frac 0.5 --max_tokens 3e8 --lr 3e-4 --muon_lr 3e-4 --warmup_steps 100 --cooldown_frac 1.0 \
    --run 12c-m2-prefix-300m                                          # 12c base P (prefix_frac 0 for C)
uv run python scripts/table_eval.py run CKPT --set table-labeled-after-eval --out OUT.jsonl
uv run python scripts/table_eval.py compare A.jsonl B.jsonl           # paired by table
uv run python scripts/table_eval.py block CKPT --set table-labeled-after-eval --limit 26000
uv run python scripts/table_eval.py curves runs/RUN/log.jsonl         # sft --dev_by_subset learning steps
uv run python scripts/squad_order.py block --suffix -e6
uv run python scripts/tiles_causal.py ckpt/11d-quint-bidir-canon-120k.pt
```
