# Stages 14–15: Teaching a Skill by Hand (Weight Deltas, Hand-Written Circuits, Compiled Rules)

Goal: teach the model a rule it was never trained on, with very little data or none, by editing its circuits and weights directly. The test bed is Othello under changed legality rules (stage 14), then Minesweeper (stage 15). The first step has to give a *clean answer sheet*:

- **Learned.** The model really plays by the new rule. Legality is the measure; playing strength is only glanced at.
- **Replaced.** The new rule replaces the standard one, with no switch in the prompt.
- **Nothing else damaged.** The other skills keep their answers. This is measured as a diagnostic, not used as a constraint that outranks learning.

Every prediction was registered in the plan before its run. The short version:

- **A fine-tuned skill is not compact in weight space (14a–14g).**
  - The Muon SFT delta for Othello is full-rank, small, and spread over every layer. Scaling it down works; truncating it to rank 64 does not.
  - Low-rank solutions exist: LoRA rank 1 gets 73% of full fine-tuning's exact match. In few-shot learning of a rule variant, the optimizer matters more than the rank: from 64 examples, Muon spreads the update over about 500 directions and AdamW over about 70.
- **A rule that recombines what the model already computes is expensive to learn and cheap to write (14f–14k).**
  - Take the rule "a move is legal only if it outflanks along at least two lines". Fine-tuning needs 4096 examples to reach 0.91.
  - Adding up linear probes of the model's own per-line evidence and thresholding the sum at 1.5 reaches 0.91–0.94, with no example of the new rule.
- **On the prefix-LM base `11d`, the rule compiles into the weights (14l–14x).**
  - By block 3, every line's legality is already computed on the empty cell's own token. A veto written there before block 4 reaches the answer through the model's own readout.
  - The rule becomes 2–20 added SwiGLU neurons. Every existing weight is kept; there is no training and no answer of the new rule.
  - `compile_plant.py --auto` chooses where to mount the rule and how strong to make it from the games themselves. Fitted on the positions of 10 ordinary games, it reaches:

    | Rule | Legal (11d base) |
    |---|---|
    | two lines | **0.93** (0.29) |
    | horizontal | **0.99** (0.38) |
    | vertical | **0.96** (0.37) |
    | three lines | **0.76** (0.14) |

    The cube and Minesweeper lose no answer.
- **The method transfers to Minesweeper with one change (stage 15).**
  - Minesweeper's answer names the row first, so the decision is made in two places. Vetoing cells alone reaches at most 0.82, so the compiler also vetoes row labels.
  - Rule nb3 (a cell may be opened only once 3 of its 8 neighbours are revealed): **0.79 / 0.83 / 0.85** at 10 / 50 games / all positions (base 0.52), with the other skills about unchanged.
  - With the true vetoes in place of the compiled readouts the method tops out at 0.92–0.93: what is left is the base keeping its own (vetoed) cell in the row it picks.
- **Limits.**
  - The bus can only veto: a write that enables a move loses to the model's downstream evaluation.
  - RMSNorm compresses the count, so three-line rules stay at 0.76–0.85.
  - In Minesweeper a veto does not always move the base off its own cell, and an attention head that gathers each row into its label could not be compiled.

## The Rules and How They Are Scored

| Game | Rule | A move is legal only if… | 11d base |
|---|---|---|---|
| Othello | `h` | it outflanks along its own row | 0.381 |
| | `v` | it outflanks along its own column | 0.370 |
| | `two` | it outflanks along at least two of its eight lines | 0.287 |
| | `three` | it outflanks along at least three lines | 0.135 |
| Minesweeper | `nb3` | at least 3 of the cell's 8 neighbours are revealed | 0.515 |

- **Single moves (held out).** These are 1000 positions from normal games where the rule changes the answer: at least one square is legal by the new rule, and at least one is legal by the standard rule only.
  - The score is the share of greedy answers that are legal under the new rule.
  - Sources: `scripts/hrule_data.py` and `scripts/hrule_edit.py --no_edit` for Othello; `scripts/mines_rule.py` for Minesweeper.
- **Whole games.**
  - Othello (`scripts/rule_play.py`): 20 random opening plies are played by the standard rule. From then on every player, the model and its opponents (random, greedy, 2-ply), plays by the new rule, and an illegal move loses.
  - Minesweeper (`scripts/mines_rule.py`): see stage 15 for why its whole games are scored only on some steps.
- **Damage elsewhere** (`scripts/offtarget.py`).
  - Per-token KL(base ‖ edited) and changed top tokens, on 2M tokens of text and on the teacher-forced answers of every other game's dev set.
  - For full answer sheets, also paired games for the other skills.
  - Zero-signal control: the same base in bf16 against fp32 gives a text KL of 2.0e-4.

## Part I — How Compact Is a Learned Skill? (14a–14g)

| Step | Question | Result |
|---|---|---|
| 14a | Is the Othello delta ΔW (`M2` → `10d`/`11c`, Muon SFT) compact? | Scaled by 0.25 it recovers 84–92% of the legality gain; scaled by 0.5, 76–80% of the exact-match (EM) gain. A rank-64 SVD per matrix recovers ≤ 10% of EM (input-weighted: 19–43%). Keeping the largest 25% of entries recovers 85–87%. Two seeds' deltas have cosine ≈ 0.1, yet their average still plays (EM 0.55). The delta is full-rank, small and spread across all layers. |
| 14b | Rewrite the output by hand: answer with the rows (or columns) mirrored | The row is written by the long tail of the L9 MLP: the 11 row gates agree only 0.12 of the time. Rewriting L7–L9 gives 0.89, and permuting the output head 0.996. The best fine-tune, on 16k examples, reaches 0.78 and breaks the column step. Columns are written mainly by L9 attention. |
| 14c | How many directions does the skill need? (LoRA on 50k Othello positions) | Rank 1 / 4 / 16 / 64: EM 0.478 / 0.533 / 0.580 / 0.602 (full 0.659), legality 0.95–1.00. A rank-1 solution exists; Muon simply does not go there. |
| 14d | Horizontal rule by deletion | Erasing 6 "line closed" directions per layer: 0.40 → 0.58–0.61. Ablating neurons that track a direction: ≤ +4 pp. Fine-tuning on 16 / 64 / 256 / 1024 examples: 0.53 / 0.83 / 0.88 / 0.94. |
| 14e / 14g | Few-shot learning, localized | From 64 examples: full Muon 0.78, full AdamW 0.83, LoRA r1 0.80–0.83, LoRA r64 0.88. Training only L1–L3: 0.70 (0.93 from 256 examples); only L7–L9: 0.72. Effective rank of ΔW: Muon 502, AdamW 67, LoRA 1–6. The optimizer matters, not the rank. A subtractive rule is learned at its source (L1–L3), not at the readout. |
| 14f | Two-line rule, which needs a recombination | Full fine-tuning on 16 / 64 / 256 / 1024 / 4096 examples: 0.49 / 0.56 / 0.60 / 0.81 / 0.91, about 4× the horizontal rule's cost. Shrinking every line's evidence (a linear edit) mostly flattens the choice: 0.41, against 0.39 for a uniform pick among legal squares. |

Steps 14b–14k use the causal 5-task model `10e` (and `10b`).

## Part II — Writing the Combination by Hand (14h–14k)

`scripts/count_plant.py` builds the two-line rule from parts the model already has, and runs it with hooks:

1. **Probes.** Linear probes on the board tokens read each line's legality. Their labels come from the standard rule only.
2. **Count.** The probes are wired into a count g per square, using only fixed board positions.
3. **Threshold.** allowed = σ(8(g − 1.5)).
4. **Write.** β(allowed − 1) is added to the answer's logits.

- **Two-line results.** On `10e` 0.909 (EM 0.511); on `10b` 0.941.
  - Controls: true counts give 0.958 / 0.975 (the oracle), and shuffled counts 0.31.
  - This is level with 4096 fine-tuning examples, and above every learner at 1024.
- **The parts are the model's own.**
  - `M2` never saw Othello. Its probes separate "≥ 2 lines" from "1 line" at AUROC 0.85; `10e`'s reach 0.97.
  - `M2` reads horizontal lines perfectly (AUROC 1.000), so a horizontal plant proves nothing about the Othello circuit.
- **The parts are cheap to fit (14i).**
  - Probes fitted on 120 normal positions come close to 1024 new-rule examples, and 30 positions to 256. Each position carries dense labels, though: every token × every probe.
  - The same parts give the vertical rule 0.900 and the three-line rule 0.815.
- **Distillation into weights (14j–14k) was dropped.**
  - Fine-tuning on the planted model's answers (LoRA r1 or L1–L3) gave 0.78 / 0.84 / 0.86 at 256 / 1024 / 4096 examples, 2–5 pp below engine labels.
  - Better probes (14k: 0.930 planted) gave *worse* students; the cause was not found.
  - The diagnosis run (14m) was cancelled once compiling (Part III) made distillation unnecessary.

## Part III — Compiled Into the Weights (14l–14x)

### Why the prefix-LM base (14l, 14r)

On `11d` the prompt is bidirectional. All eight lines are readable on the empty cell's own token, with a miss rate of 0.1–0.5%, and the two-line count reaches AUROC 0.998–1.000. The null, the prefix-LM text base `12c`, reaches 0.86–0.92.

- **The local write.** At that token, entering block 4, write −c(1 − allowed)·u with c = 3. Here u is the mean residual of a legal empty cell minus that of an illegal one. The same write on causal `10e` gets much less, because in a causal model later tokens have already read the cell.

  | Model, counts | two | h | v | three |
  |---|---|---|---|---|
  | `11d`, from probes | 0.974 | 0.995 | 0.989 | 0.907 |
  | `11d`, true | 0.986 | 0.995 | 0.995 | 0.950 |
  | `10e` (causal), true | 0.549 | 0.633 | 0.620 | 0.367 |
- **The window is narrow.** Two-line legality by write layer: L3 0.918, L4 0.974, L5 0.908, L6 0.60.
- **Attention reads the veto, relayed over L4–L9.** L5 is the heaviest reader, but no single layer reads it alone.
- **The bus can only veto.** Writing +u at an illegal square works only when no legal square competes: it is then the top choice 0.88 of the time. Otherwise that drops to 0.03, because the write loses to the downstream evaluation.

### The compiled circuit

`scripts/compile_plant.py` compiles the rule. It adds neurons and keeps every existing weight.

1. **Concepts become linear readouts.** Ridge readouts are fitted at the MLP input on ordinary games: each line's legality, and e ("this is an empty cell"). Since SwiGLU has no bias, e stands in for the constant.
2. **Logic becomes SwiGLU neuron pairs.**
   - Two SiLUs subtracted give a step, and gate × up gives an AND.
   - Comparisons are written as g against t·e, so that the normalization cancels.
3. **Block L − 1 builds the count and a gate.**
   - It sums the per-line steps into a count along a quiet direction r.
   - It also writes a sharp step of e along s, read back as m. "Quiet" means a residual direction of least variance: r is quiet on this game, and s on every task.
4. **A new block L writes the veto.**
   - It is inserted with zero attention, so with no writes it is identical to the base.
   - It writes ramp(e, g)·m as −c·u, onto the bus the model already reads.
5. **Isolation comes from data, not from lists.**
   - Other tasks' tokens serve as negatives.
   - Hard negatives are mined automatically. They turned out to be Minesweeper's `#`, 2048's column letters, the cube's colours, and `+` in text.
   - Gates are sharpened into steps before they multiply, and step edges come from quantiles.
6. **`--auto` (14v–14x) sets the rest from the games.**
   - The block comes from an oracle write at each block's input: the latest block within 0.02 of the best. That is block 4 for all four rules, from 2 games on.
   - Empty cells weigh 0.65 of e's fit.
   - c is the smallest of 1..8 within 0.01 of the best, on positions where the rule has a move.

### Answer sheets

Single-move legality under the new rule:

| Version | two | h | v | three | Other skills |
|---|---|---|---|---|---|
| `11d` base | 0.287 | 0.381 | 0.370 | 0.135 | — |
| 14l: 2 neurons in block 3 | 0.911 | 0.983 | 0.970 | 0.724 | Minesweeper teacher-forced EM falls from 0.997 to 0.72–0.91 |
| 14p: negatives, two-layer count (2–18 neurons) | 0.885 | 0.988 | 0.971 | 0.763 | Cube, 2048, Minesweeper: no significant change. Text KL 1.4–3.5e-4 (control 2.0e-4) |
| 14s: inserted block, weighted empty cells, mined negatives | 0.926 | 0.994 | 0.991 | 0.830 | Cube one-shot 99.2% / 99.0% on `two` / `three` (p 0.005 / 0.002), from a write on the cube's `D` face label |
| 14t: e sharpened into a step | 0.942 | — | — | 0.850 | Cube KL 2.4e-4 → 2.6e-7, lost answers 5 → 0 |
| 14x `--auto`, 10 games | 0.928 | 0.991* | 0.964* | 0.760 | Cube and Minesweeper lose no answer (from 5 games, the cube loses 9 of 4000) |
| 14x `--auto`, all positions | 0.941 | — | — | 0.836 (50 games) | |

\* From 5 games.

- **Whole games (14s, 472 games).** Per-move legality:

  | | h | v | two | three |
  |---|---|---|---|---|
  | 14s | 98.5% | 96.9% | 91.3% | 69% |
  | `11d` base | 38% | 33% | 20% | 10% |

  - The 10-game `--auto` two-line model: 90.6% against random opponents and 90.3% against greedy ones.
  - Strength, glanced at: choosing only among legal moves, the edited model scores within 3 points of the base.
- **Self-play.** Five games, plus 10 games the 5-game model played under the new rule, give 0.924. Ten normal games give 0.926.

### Data cost for the two-line rule

| Method | New-rule answers used | Two-line legality |
|---|---|---|
| Full fine-tune, `10e` | 4096 | 0.91 |
| Full fine-tune, `11d` (AdamW) | 1024 | 0.922 (the cube falls to 0.49) |
| Fine-tune MLPs only, `11d` | 1024 | 0.966 (bpb +0.015) |
| Hand-written count with hooks, `10e` | 0 (probes on 6000 normal positions) | 0.909 |
| Compiled, `--auto` | 0 (10 normal games) | 0.928 |
| Compiled, `--auto` | 0 (all ~5000 positions) | 0.941 |

### Watching the base play (14u)

`scripts/observe_bus.py` splits exactly the legal-minus-illegal difference along u, entering block 4, into the share of every head and every MLP neuron in blocks 0–3.

| Writer | Share |
|---|---|
| All heads | 44% |
| All block-3 neurons | 34% |
| Top 50 parts | 68% |
| Largest single part, L3.h7 | 14% |

- The top writers mostly track "legal" and the line count rather than any single line: the best per-line |r| is 0.59–0.78.
- Two games rank the writers with a correlation of 0.92 against 300 games. Observation therefore needs 2–5 games. Compiling needed about 50 before `--auto`, and needs 10 with it.

### What did not help

- **A prompt cue as a switch (14o).** Removed: the new rule replaces the standard one.
- **Inserting a block (14q).** It fixed the depth but not the accuracy. The gap to the hook version comes from two things:
  - e standing in for a constant;
  - RMSNorm compressing the count: the residual's norm grows with the line count, from 119 at 1 line to 142 at 5.
- **Weighting hard negatives like empty cells (14w).** Learning got worse, and isolation did not improve.

## Stage 15 — Minesweeper

### The game interface

`scripts/plant_games.py` gives the compiler five things for each game:

- the candidate cells;
- the 8 per-direction facts;
- the cells its decision favours (in Minesweeper, cells proven safe);
- the rule as a threshold on those facts (nb3: θ = 2.5 on "neighbour revealed");
- the two tokens of its answer.

The method itself is unchanged.

### Two-level decision

The answer gives the row letter first, and the model reads that letter off the row label.

| Oracle veto written at | Best reachable |
|---|---|
| Cells only | 0.82 |
| Cells and row labels | 0.91 (c = 3) / 0.94 (c = 6) |
| Cells, row labels and column headers | no gain over cells and row labels |

So the compiler adds a row level (15b). At each row label it fits a readout of "this row has a cell that is both allowed and safe".

- The ridge strength is chosen by 5-fold cross-validation over contiguous folds, so that a game's positions stay in one fold. Rotating folds had inflated the AUROC to 0.99, against a real 0.87.
- The threshold is written as −c_g·u_g and is gated by a sharp step of its own.

### Isolation (15d–15e)

- **m's direction quiet on every task.** The direction s along which the multiplier m is read back must be quiet on every task, centred at the game's mean. This cut m's noise on the other tasks from 0.29–0.66 to 0.03–0.06.
- **r quiet on the game only.** The count's direction r must be quiet on this game only. Quiet on every task, it made the count worse (0.956 → 0.937 at 50 games), and its noise reaches other tasks only through m anyway.
- **`--balance`.** The other tasks' tokens weigh at least as much as the game's own other tokens, so they are not diluted when all positions are used.

### Results

Single-move legality under nb3, by the number of games fitted:

| Version | 10 games | 50 games | All positions | Damage elsewhere (all positions) |
|---|---|---|---|---|
| Base | 0.515 | 0.515 | 0.515 | — |
| 15a: cells only | 0.680 | 0.771 | 0.780 | |
| 15b: plus row labels | 0.715 | 0.845 | 0.843 | Text KL 1.4e-3; cube loses 11 answers; Othello one-step answers −82 / +29 of 12000 |
| 15e: plus isolation | 0.741 | 0.814 | **0.856** | Text KL 2.5e-4; cube 0; Othello −12 / +12; 2048 −3 / +1 |
| 15m: readouts by cross-validation (`--auto` now) | **0.788** | **0.834** | 0.854 | Text KL 2.5e-4; cube 0; Othello −11 / +10; 2048 −3 / +2 |

The isolation fixes cost some of 15b's learning at 50 games, but not at 10 games or on all positions. 15m at 20 games: 0.818.

- **Whole games.** Under nb3 a whole game is nearly always fatal.
  - An oracle that keeps to the rule meets a "forced" step in 199 of 200 games: a step where some cell is allowed but none is proven safe. In 168 games every allowed cell at that step is a mine, and the oracle wins only 1 game.
  - So win rate does not measure learning. `mines_rule.py` counts legality on *bound* steps, where some allowed cell is proven safe, and reports forced steps separately.
  - 15e is legal on 62 / 73 / 79% of bound steps (base 34%), and keeps to the rule on 24–29% of forced steps (base 5%).
- **Othello still works with the generalized compiler.** Two-line rule from 10 games: 0.914 with 15e, 0.926 with the cross-validated readouts.
- **Reproducible across machines.** The same 10-game compile, on a different GPU, chose the same block, c and c_g and scored 0.741 again.
- **A gather head failed twice.** The idea was an attention head in the inserted block that gathers each row's cells into its label.
  - 15f matched rows by content. The cells carry no linear row code: a 9-way readout gets only 0.69–0.73, and other rows' cells outscored the row's own.
  - 15g transplanted the base's own row-gathering head, L7.h4. The row readout rose only from 0.908 to 0.922, and held-out legality fell to 0.704 / 0.795 / 0.817.
  - A purely positional window cannot be built from RoPE's frequencies.
  - The information is there: the maximum of a row's cell readouts predicts the row label's target at AUROC 0.966 from 10 games. What is missing is a channel that gathers it accurately into the label.

### Where the rest is lost (15h–15n)

- **Swapping each level's readout for the truth.** In 15e's inserted block the activations of the cell neurons, the row neurons, or both, are replaced by the true vetoes, with the same c and u.

  | 15e fitted on | As compiled | True cells | True rows | Both true |
  |---|---|---|---|---|
  | 10 games | 0.741 | 0.873 | 0.753 | 0.886 |
  | All positions | 0.856 | 0.891 | 0.880 | 0.915 |

  On 10 games nearly all the loss is the cell count. Wrong rows were mostly the cell readout's errors carried up to the row, not the row readout itself.
- **Data is counted in positions.** A Minesweeper game is about 16 steps, so 10 games are 156 positions; 10 Othello games are 322.
- **The fix.** The count's readout, a ridge regression over the 640 residual dimensions with a fixed strength of 1e-4, fitted the 156 positions too closely, and its step edges sat on its fitted values.
  - `--cv_count` picks its strength by cross-validation over contiguous positions (whole games) and places the edges on out-of-fold values.
  - `--cv_lines` does the same for each line's readout; it adds only +0.002 to +0.012.
  - With a row level, c and c_g are scanned together. This gains nothing on held-out positions, but picks a smaller c (3 instead of 6 on all positions).
  - Reading the count back off the per-line steps alone (2 numbers instead of 640) was tried and dropped. It was never the better one under cross-validation, and it lowered Othello's two-line rule to 0.889: the 640-number readout also carries the model's own count.
  - Without the new options the compile is unchanged, to the bit (0 of 123 tensors differ).
- **The ceiling.** On the base, with both true vetoes at block 5 and the model decoding freely:
  - Strength matters: c 3 with a row veto of 6 or 8 gives 0.922 or 0.929, while c 6 with 4 gives 0.877.
  - When the row veto pushes the model to another row, its column is legal 96.6% of the time.
  - In the row the base picks itself, 94.6%: 30 of its 35 failures choose the base's own cell, vetoed. A stronger veto does not help (41 failures at c 6). Writing earlier as well (block 2 and block 5) gives 0.920.
- **A measurement trap.** An earlier test forced the row letter to every row with an allowed safe cell. It found the column legal only 0.81 of the time in rows the model would not pick, often carrying over the column of its own cell. But the teacher always opens the first provably safe cell in reading order, so most of those forced rows never occur in training. Forced inputs should be limited to states the model reaches by itself.

## Conclusions

1. **What fine-tuning learns is spread out, but it is built from parts the model reuses.**
   - A skill delta cannot be truncated into a hand-editable form.
   - Its ingredients can be read off by linear probes from a few games.
2. **Recombining existing parts is where learning is expensive and writing is cheap.**
   - "At least two lines" costs thousands of fine-tuning examples.
   - It costs one sum and one threshold.
3. **Bidirectional prompts make local edits possible.**
   - In the prefix-LM model, a decision computed on one token can be changed on that token before anyone reads it.
   - In the causal model, the same write barely acts.
4. **The method is driven by data and transfers between games.**
   - What is specific to a game: its board facts, the rule's formula, and, in Minesweeper, the two-level answer.
   - Where to mount the rule, how strong to make it, and what to protect all come from games and other tasks' tokens.
5. **The clean answer sheet is reached for Othello.**
   - From 10 ordinary games, with no answer of the new rule and no training: two lines 0.93, horizontal 0.99, vertical 0.96, three lines 0.76.
   - The other games lose no answer, and text KL is at the level of bf16 rounding.
   - Minesweeper is learned partly: 0.79 from 10 games, 0.85 from all positions, against a ceiling of about 0.92 for this kind of edit.

## Limitations

- **Only subtractive rules.** A veto works; enabling a move the base thinks illegal loses to its downstream evaluation.
- **The inputs are given by hand.** The game program supplies the concept labels, and a person writes the rule's formula.
- **Counts above two are compressed.** RMSNorm squeezes them, so three-line rules misveto about 9% of three-line cells.
- **Minesweeper's ceiling.** Even with the true vetoes the base sometimes keeps its own vetoed cell in the row it picks, which caps this kind of edit at about 0.92–0.93.
- **Some measurable shift remains.** Paired over ten thousand items, Δbpb is on the order of 1e-4. Text was not used as a gate.

## Reusable Tools

| Script | Purpose |
|---|---|
| `pinwheel/interp/skill.py` | Score a hand-changed model: Othello under a square mapping, language bpb, each game's teacher-forced loss |
| `scripts/delta_compact.py`, `scripts/delta_spectrum.py` | How compact a fine-tuned skill delta is (scaling, SVD, sparsity) and how many directions it uses |
| `scripts/mirror_data.py`, `scripts/mirror_edit.py` | Mirrored-coordinate Othello sets and the hand edit (14b) |
| `scripts/hrule_data.py`, `scripts/hrule_edit.py` | Othello rule-variant sets, and edits and scores against them |
| `scripts/count_plant.py`, `scripts/plant_distill_data.py`, `scripts/distill_diag.py` | The hand-written counting circuit with hooks, and its distillation (14h–14m) |
| `scripts/bus_test.py` | Veto and enable writes on one cell's token, with no probe (14l) |
| `scripts/compile_plant.py` + `scripts/plant_games.py` | Compile a rule into added neurons; `--auto` finds the mount point and strengths from the games |
| `scripts/offtarget.py` | Per-token KL and changed answers of an edited model on text and the other games |
| `scripts/rule_play.py`, `scripts/mines_rule.py` | Whole games and held-out positions under a changed rule (Othello, Minesweeper) |
| `scripts/observe_bus.py` | Exact split of the legality bus into every head's and neuron's share |

## Reproduce

```bash
B=ckpt/11d-quint-bidir-canon-120k.pt
# Othello: the rule's held-out set, a compile from 10 games, its score and whole games
uv run python scripts/hrule_data.py --rule two
uv run python scripts/compile_plant.py $B --rule two --fit_games 10 --auto --out ckpt/two-g10.pt
uv run python scripts/hrule_edit.py ckpt/two-g10.pt --rule two --no_edit --out runs/interp/two-g10.json
uv run python scripts/rule_play.py $B ckpt/two-g10.pt --rule two --out runs/othello/rule-two-g10.json
# Minesweeper, rule nb3
uv run python scripts/compile_plant.py $B --game mines --rule nb3 --fit_games 10 --auto --out ckpt/mines-g10.pt
uv run python scripts/mines_rule.py $B ckpt/mines-g10.pt --out runs/mines/rule-nb3-g10.json
# Damage elsewhere
uv run python scripts/offtarget.py $B ckpt/mines-g10.pt --out runs/interp/offtarget-mines-g10.json
```

A compile takes 1–3 minutes on one GPU (RTX 5080 or similar), and an evaluation about 30 seconds.
