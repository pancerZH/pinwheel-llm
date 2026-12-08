# Stage 17: A Game of Life World Model That Grows Neurons When the World Changes

Goal: show a model growing new pathways by itself when the world it predicts changes. The world is Conway's Game of Life on a 10×10 board. The model is trained on Conway's rule, then the world switches to another Life-like rule. The model is given only boards of the new world and what followed them: no rule, no labels, no training. From its own wrong predictions it grows SwiGLU neurons until it stops being surprised. Throughout, it has to keep its language.

Every prediction was registered in the plan before its run. The short version:

- **A clean world model (17a).**
  - The clean prefix-LM base `12c-m2-prefix-300m` (language only, no game) learns Conway's rule from 1M boards in 39 minutes.
  - On held-out boards it is 100% right: 5000 boards one step, 500 fresh starts for 40 generations on its own output, and gliders in all four orientations.
  - The rule is computed at the answer positions. Block 5's attention gathers the 3×3 neighbourhood there, and block 6's MLP applies the table.
  - Trained with language replay, it keeps its language: text bpb 1.015 → 1.085, against 15.45 without replay.
- **Growth from surprises alone (17b).** When the world switches, the model's wrong cells on observed boards become targets of ridge readouts. Each readout is compiled into a window of 4 SwiGLU neurons added to block 8.

  | New world | Before (one step / 40-gen rollouts) | After | Neurons |
  |---|---|---|---|
  | Conway (no change: control) | 100 / 100 | 100 / 100 | 0 |
  | HighLife B36/S23 | 80.9 / 32.2 | **99.00 / 83.0** | 4 |
  | B3/S2 | 70.3 / 16.6 | **99.98 / 99.8** | 4 |
  | DryLife B37/S23 | 92.5 / 45.8 | **99.52 / 93.4** | 4 |
  | Life without death B3/S012345678 | 2.5 / 1.8 | **100 / 100** | 4 |
  | Day & Night B3678/S34678 | 52.0 / 11.2 | **97.34 / 71.0** | 24 |

  Each run uses 2000 observed boards. Text bpb stays at 1.0849 (Day & Night 1.0850), and the mean text KL is at most 5e-4. For scale, the same model in bf16 against fp32 gives 2e-4. Another set of observed boards grows the same number of neurons, with one step within 0.2 points and rollouts within 3.
- **The world keeps switching (17c).** Before growing, prune-then-grow switches off each old unit that the held-out observations do not need.
  - Back to Conway it removes everything, and the model is bit for bit the one before.
  - In a conflict (Life without death → B3/S2) it ends with 4 neurons against pure append's 20. Rollouts are 99.8% against 91.4%, and text is unchanged against bpb +0.0035.
  - A unit the new world still needs is kept and reused.
- **How many observations (17d).** What the new world needs depends on how often its change shows up.
  - B3/S2 (1.8 changed cells a board) is done at 50 boards, about 70 changed cells seen.
  - DryLife (0.13 a board) is done at 500, about 50.
  - HighLife (0.46 a board) needs 1000, about 370.
  - Day & Night climbs steadily from 78% (50 boards) to 97% (2000).
  - With few boards, the limit is the held-out acceptance test, not the readout.
- **Limits.**
  - Day & Night's rollouts stay at 71%.
  - The block, the write strength and the text budget were chosen by hand.
  - The model knows only Life and text, so damage to other skills cannot be measured here.

## The World and How It Is Scored

- **Rules.** A Life-like rule is an 18-entry table over (cell alive, live neighbours 0–8). Conway is B3/S23: a dead cell with 3 live neighbours is born, and a live cell with 2 or 3 survives. Changing the rule flips some entries.
  - HighLife adds birth at 6.
  - DryLife adds birth at 7.
  - B3/S2 drops survival at 3.
  - Life without death makes every live cell survive.
  - Day & Night changes 8 entries, and its survival set is not monotonic in the count (4 survives, 5 dies, 6–8 survive).
- **Board.** 10×10, with a dead edge (`pinwheel/life.py`).
- **Text format.**
  - The prompt is `Life` and then 10 rows, with `+` dead and `#` alive, one token per cell; the row stride is 11 tokens.
  - The question is `Step?`.
  - The answer is ` After` and the next generation's 10 rows, 112 tokens.
- **Data** (`scripts/life_data.py`). The simulator gives exact answers, so no teacher is needed.
  - 85% are random soups (density 0.05–0.65, on the whole board or a random rectangle).
  - 15% are 1–3 known patterns (blinker, glider, spaceship, R-pentomino, …).
  - 30% are taken as they are; the rest are evolved 1–60 generations first.
- **Scores** (`scripts/life_eval.py`).
  - One step: 5000 held-out boards, the share answered right in every cell.
  - Rollouts: 500 fresh starts, each fed its own previous answer for 40 generations; the share right all the way.
  - Gliders: 4 orientations, 40 generations.
  - Answers are teacher-forced. Greedy decoding gives the true answer exactly when every answer token is the argmax after the true ones before it, so this is the same number, at a hundredth of the time. Checked against decoding on four models: one step identical, rollouts within 0.4 points (bfloat16 ties).
- **Text** (`scripts/offtarget.py`). Mean per-token KL(before ‖ after) and bpb on 2M tokens of FineWeb-Edu validation text, against the model before any growth.

## 17a — The World Model

The model is `12c-m2-prefix-300m` (stage 12: M2 plus 0.3B tokens of prefix-LM continued pretraining) after single-task SFT, with attention bidirectional over the prompt and causal over the answer (`--bidir_prompt`). Training used 1M boards (about 230M tokens), one epoch, lr 1e-3 (AdamW and Muon), batch 256.

- **It learns the rule exactly.**
  - 5000 held-out boards: 100%, with not one of 500,000 cells wrong.
  - Rollouts: 500 × 40 generations, all right.
  - Gliders: 4/4.
  - 200 boards for 100 generations: all right.
  - Soups of density 0.3–0.95 (training went to 0.65): 100%.
  - A trial run on 20k boards reached 46%, so the evaluation separates.
- **Causal control.** A causal model trained the same way is also 100%, with zero paired disagreements, and it learns no slower: dev answer loss 3.2e-3 at 250 steps, against 5.8e-3 for the bidirectional model. The prefix LM's far-side advantage (stage 11) has nothing to fix here, since the answer tokens see the whole board either way.
- **Where the rule is computed** (`scripts/life_probe.py`, linear probes on active cells).
  - On a cell's own token in the prompt, its neighbour count reads at most 74% and its next state at most 84%. The prefix LM does **not** compute the rule on the board (prediction ✗).
  - At the answer position that predicts the cell, everything is near the baseline up to block 5. After block 5, the cell's own state and count read 100% and its next state 96%; from block 7, the next state reads 100%.
  - So block 5's attention gathers the 3×3 neighbourhood to the answer position, and block 6's MLP applies the table. The causal model does the same two blocks later.
- **Keeping language.** Single-task SFT forgot language: text bpb 15.45. Retrained with stage 11d's replay of pretraining text (weight 0.1, 8 windows a step, 0.8 hours), `17a-life-bidir-1m-replay` is still 100% on Life and reads text at bpb 1.0849 (the base: 1.0154). Every growth below starts from it.
- **Measurement trap.** The SFT loop's dev EM/F1 is useless for Life. SQuAD normalization deletes `+` and `#`, so the trial run showed EM 100 after 79 steps. Only `life_eval.py` counts.

## 17b — Growing Neurons From Surprises

### What a write must do

Hooks first (`scripts/life_rule_write.py`). In the HighLife world the base model gets 81% of boards right, and every one of the 929 changed cells (dead with 6 neighbours) wrong. Write the oracle, the true rule's difference, along the model's own alive-minus-dead direction u:

- On the cells' tokens in the prompt, at any layer, no board is fixed. The answer is not read from there.
- At the answer positions, block 5–7 writes are undone downstream. From block 8 (strength 4) or block 9 (strength 2) the boards are 100% right, with no other cell changed.

A single linear readout of the surprises cannot do it. The count is a monotonic feature, so the best readout is "dead with 6 *or more*", which breaks the cells with 7 and 8 and stalls at 91% however many boards are observed. Grown in rounds, the second round's surprises are exactly those over-written cells. A falling step is then grown, and the two steps make a window: exactly 6.

### The growth loop (`scripts/life_grow.py`)

Inputs are only observed boards of the new world and the boards that followed them. A fifth of them is held out. Every round:

1. The model as it is now answers the observed boards. The cells it gets wrong are its surprises, split by the cell's own state in the board (part of the observation, not a label): wrongly dead and wrongly alive, for cells that were dead and cells that were alive.
2. For each kind, a ridge readout of block 8's MLP input at the answer positions is fitted to those cells (both classes weighted equally, strength by 5-fold cross-validation over boards). The interval of its scores with the best out-of-fold net gain (cells fixed minus cells broken) becomes its window. If it recalls under 90% of its targets, or the window catches over 5% as many other cells, the targets are also split in two by k-means and fitted apart.
3. The window is compiled into 4 SwiGLU neurons appended to block 8's MLP, using stage 14's rise step: `(silu(k(z − lo·c)) − silu(k(z − hi·c))) / (k(hi − lo))`, times e, written along ±4u.
4. Units are tried in order of gain. Each is kept only if the held-out observed boards answered wrong fall by at least 1%; whole boards are counted, so a broken answer format counts too. Growth stops when a round keeps nothing.

Here z = x·w is the readout. c is a direction near 1 everywhere and steadiest at the cells, and the threshold is compared with t·c. e is a readout of "an answer position that predicts a cell", 1 there and 0 on other Life tokens and on text. u is the mean residual leaving block 8 at cells the model answers alive, minus those it answers dead.

### What made it work

Each of these was found by a result that contradicted the theory and was traced to the measurement or the compile.

| Change | Effect |
|---|---|
| **Neutral cells.** A cell the model already answers right in the write's direction is not a false positive: pushing a dead cell further dead breaks nothing. | A band of counts can be a step. Day & Night (Life-only model, block 7): 77.8% → 93.6% |
| **Compare against a constant, c, not the amplitude e.** e varies 5% at the cells; c varies 1%. | A narrow window compared with t·e missed a third of its cells. Day & Night 83.1% → 97.8% (together with the next row's fit on the answer's other tokens) |
| **Readouts also fitted on text (to −1) and on the answer's other tokens (to 0).** Open steps are closed into windows. | Without this, HighLife cost text bpb +0.036, B3/S2 +0.04, and Day & Night's answers lost their newlines |
| **Pick the window on the compiled score, x·w / c.** | c is 0.985 at HighLife's targets, which pushed them past the window's upper edge. HighLife 96.2% → 98.0%, DryLife rollouts 77.6% → 96.4% |
| **Each readout picks its own text constraint**: the loosest of (weight 0.05, text fitted to 0) and (0.1, text fitted to −1) whose units fire on 50,000 held-out text tokens under 5e-5 full writes a token. | A narrow window high above 0 needs no constraint and loses precision to one (HighLife 98.0% → 99.0%). A wide, low one leaks without it, and gets the strict one |

### Results

See the table at the top. Each new world grows one window per changed region. HighLife and DryLife get one band of counts, B3/S2 and Life without death one band of the live cells. Day & Night gets births at 6–8, survival at 4 and 6–8, and death at 2, in 24 neurons. In Conway, where nothing changed, it grows nothing. HighLife's replicator is a pattern whose centre needs a birth at 6: the base gets it wrong at generation 2, and the grown model runs it correctly. A second set of observed boards grows the same number of neurons in every rule.

## 17c — When the World Keeps Switching

A grown checkpoint records its units and u. Growing again loads them off the base weights, so each unit can be switched off. Two modes:

- **Pure append** (`--prune 0`): old units stay, and new ones are added.
- **Prune, then grow** (`--prune 1`, the default): each old unit is switched off for good unless the held-out observed boards, or the cells on them, are answered wrong more often without it. Then the rounds grow what is still missing.

u is kept from the first growth. Recomputed on a grown model it keeps its direction (cosine ≥ 0.995) but grows: 1.21 times as long after one HighLife unit, 4.0 times after the Life without death unit, because the cells the units turn alive carry their write into the alive group.

Starting from the HighLife model (or the Life without death model), last world:

| Chain | Pure append: one step / rollouts / neurons / text KL | Prune, then grow |
|---|---|---|
| Back: Conway → HighLife → Conway | 100 / 100 / 8 / 2.1e-4 | 100 / 100 / **0 / 0**, bit for bit the model before |
| Alternating: C → HL → C → HL → C | neurons 4, 8, 12, 16 | neurons 4, 0, 4, 0; the second HighLife identical to the first |
| Reuse: HighLife → Day & Night | 97.62 / 72.4 / 24 / 5.8e-4 | the same: the HighLife unit is kept |
| Conflict: HighLife → DryLife | 99.32 / 92.8 / 12 / 4.1e-4 | **99.58 / 94.6 / 4** / 1.9e-4 |
| Conflict: Life without death → B3/S2 | 98.98 / 91.4 / 20 / 9.2e-3 (bpb +0.0035) | **99.98 / 99.8 / 4** / 3.1e-4 (bpb unchanged) |

- **Pruning needs cells, not just boards.** Right after a switch nearly every held-out board is wrong: 192 of 400 in Day & Night. Switching off the HighLife unit made more cells wrong (1960 → 2116) but no more boards, so with boards alone it was pruned and then regrown. Counting cells too keeps it. The birth unit grown after it then covers only the 281 cells with 7 or 8 neighbours, not 999.
- **Pure append returned to Conway without the expected edge artifacts.** The undoing window (0.56–1.24) is wider than HighLife's (0.88–1.09) and covers it, because pushing dead cells further dead breaks nothing. Its costs are neurons that grow with every switch, and text damage on a sharp turn. Life without death → B3/S2 needs wide undoing windows, which fire on text even under the strict constraint.

## 17d — How Many Observations Growth Needs

Each rule was grown from the replay model with N observed boards, for two sets of boards. One step / 40-gen rollouts, the mean of the two:

| N | Life w/o death | B3/S2 | Day & Night | HighLife | DryLife |
|---|---|---|---|---|---|
| 50 | 98.0 / 95.9 | 99.9 / 99.6 | 78.1 / 42.7 | 86.4 / 35.9 | 94.5 / 48.8 |
| 100 | 98.9 / 96.8 | 100 / 100 | 84.1 / 46.1 | 92.4 / 42.2 | 92.5 / 45.8 |
| 200 | 99.6 / 99.1 | 100 / 100 | 93.2 / 55.6 | 96.2 / 60.8 | 93.9 / 49.6 |
| 500 | 100 / 100 | 99.9 / 99.8 | 95.2 / 60.4 | 97.1 / 61.0 | 99.4 / 91.6 |
| 1000 | 100 / 100 | 100 / 99.8 | 96.6 / 67.4 | 99.1 / 80.5 | 99.4 / 93.1 |
| 2000 | 100 / 100 | 100 / 99.9 | 97.3 / 71.2 | 99.0 / 83.2 | 99.4 / 91.9 |

- **What sets the need is how often the change occurs, not the number of boards.** Changed cells per observed board:
  - Life without death: 38
  - Day & Night: 5.4
  - B3/S2: 1.8
  - HighLife: 0.46
  - DryLife: 0.13

  Counted on the four fifths that are fitted, the rules are done after about:
  - 70 deaths at 3 for B3/S2 (50 boards);
  - 50 births at 7 for DryLife (500 boards);
  - 370 births at 6 for HighLife (1000 boards). At 500 boards, with about 180, HighLife is at 97%.

  So the count needed is tens to hundreds, and it depends on the rule: probably because a window around 6 has to be cut from the common 5 and the 7 on both sides. Life without death changes 38 cells a board yet needs 500 boards: with fewer, its wide window also writes on some other cells.
- **The model needed 1M boards to learn Conway, and a few hundred to a thousand to adapt.** Growth does not relearn counting. It reads the count that blocks 5–6 already compute, and only decides where to write.
- **With few boards, the bottleneck is the acceptance test.** In 3 of 4 DryLife runs on 100–200 boards nothing grew. The readout was right (out-of-fold net gain 9–36), but the 20–40 held-out boards held only 0–3 wrong ones, so no unit could lower that count. Rotating the held-out fifth (K-fold acceptance) would let rare entries through; it was not tried.
- **Rollouts need more than one step.** At 99% one step, HighLife's rollouts are at 80%: small errors compound over 40 generations.
- **Text is unaffected at every N:** bpb at most +0.0003.
- **Neurons:** 38 of 40 runs of the four one-window rules grew 4 neurons. Day & Night grows from 8 (50 boards) to 24 (2000).

## Conclusions

- **A world model can be adapted by growing, not training.** Neurons compiled from readouts of its own surprises reach 97–100% one step in five new worlds, from observations alone, with every old weight and the model's language untouched.
- **New pathways are built on old features.** The neighbour count computed for Conway is reused by every new rule. That is why adapting takes about a thousandth of the data learning took.
- **Units make growth reversible.** Because each grown unit can be switched off and tested, the model returns exactly to a world it has seen, does not accumulate neurons when the world alternates, and keeps what it can reuse.
- **Most failures were measurement.** These all looked like limits of the method:
  - a threshold compared on the wrong score;
  - a comparator that varies at the cells;
  - a stop test on boards when cells were needed;
  - an acceptance set too small for rare events.

  Each was a mismatch between what was scored and what the neurons compute.

## Limitations

- Day & Night reaches 97% one step but only 71% of 40-generation rollouts, with 24 neurons.
- The block (8), the write strength (4), the ramp sharpness and the text budget (5e-5) were chosen by hand. Stage 14's `--auto` search was not ported.
- The model knows only Life and text, so damage to other skills cannot be measured. Text damage is at the bf16 noise level.
- Growth replaces the rule. The grown model answers the old world by the new rule, by design; prune-then-grow is how it goes back.
- With few observations, rare rule entries are rejected by the held-out test (K-fold acceptance not tried).
- One board size with a dead edge. Changes that need new attention pathways, such as a torus or another neighbourhood, were not tried.

## Reusable Tools

| Script | What it does |
|---|---|
| `pinwheel/life.py` | Life-like rules on a 10×10 board, random soups and known patterns, and the text format |
| `scripts/life_data.py` | SFT sets with exact next generations |
| `scripts/life_eval.py` | One step, rollouts and gliders, teacher-forced (`--greedy` decodes) |
| `scripts/life_probe.py` | Linear probes of next state, count and own state, on the prompt and at the answer |
| `scripts/life_rule_write.py` | Hook-level writes along the model's own decision direction (oracle, or readouts of its surprises) |
| `scripts/life_grow.py` | Growth from observed boards; `--prune` for a model grown before; `--seed` for another set of observations |
| `scripts/life_rollout_figure.py` | One start rolled out by the world and by each checkpoint, wrong cells in red |
| `scripts/offtarget.py` | Per-token KL and bpb on text against the model before |

## Reproduce

```bash
# 17a: data, and the Life model with language replay
uv run python scripts/life_data.py --n 1000000 --suffix=-1m --workers 16
uv run python -m pinwheel.sft --base ckpt/12c-m2-prefix-300m.pt --run 17a-life-bidir-1m-replay \
  --train_set life-train-1m --dev_set life-dev --bidir_prompt true --epochs 1 --batch_size 256 --micro_batch 64 \
  --max_new_tokens 120 --lr 1e-3 --muon_lr 1e-3 \
  --replay_data data/tok8192/anneal-m2 --replay_seqs 8 --replay_weight 0.1
B=ckpt/17a-life-bidir-1m-replay.pt
uv run python scripts/life_eval.py $B --out runs/life/17a-replay.json
# 17b: the world switches to HighLife; grow from 2000 observed boards, then score and check text
uv run python scripts/life_grow.py $B --rule B36/S23 --fit 2000 --out ckpt/17b-highlife.pt
uv run python scripts/life_eval.py ckpt/17b-highlife.pt --rule B36/S23 --out runs/life/17b-highlife.json
uv run python scripts/offtarget.py $B ckpt/17b-highlife.pt --items 200 --out runs/life/offtarget-17b-highlife.json
# 17c: and back to Conway (prune, then grow; --prune 0 appends)
uv run python scripts/life_grow.py ckpt/17b-highlife.pt --rule B3/S23 --out ckpt/17c-back.pt
# 17d: fewer observations, another set of boards
uv run python scripts/life_grow.py $B --rule B37/S23 --fit 500 --seed 1 --out ckpt/17d-dry-500-s1.pt
```

Training takes about 0.8 hours on one GPU (RTX 5080 or similar). A growth takes 20 seconds to 2 minutes, an evaluation about 30 seconds.
