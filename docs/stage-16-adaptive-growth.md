# Stage 16: Growing Only the Neurons a Rule Needs

Goal: let the data decide how many neurons a compiled rule gets and what shape its circuit takes. Stages 14–15 compiled a changed rule of Othello or Minesweeper into added SwiGLU neurons ([stage-14-15-skill-crafting.md](stage-14-15-skill-crafting.md)), but a person chose the circuit. A person decided whether it counted lines one by one in the block before, and whether it also vetoed Minesweeper's row labels. Stage 16 grows those parts only when the games show they are needed. It then brings back the tools that let the Game of Life model grow and prune neurons as its world changed ([stage-17-game-of-life.md](stage-17-game-of-life.md)), and tests them on the five-skill model `11d`, where four other skills share the weights.

Every prediction was registered in the plan before its run. The short version:

- **The circuit's size comes from the data (16a, `scripts/grow_plant.py`).**
  - Every rule starts from 4 neurons. Per-line steps (16 neurons) and a row-label veto (4) are each added only if they improve the fit.
  - From 10 ordinary games, the row and column rules stop at 4 neurons, and the two- and three-line rules grow the per-line steps (20). Minesweeper grows both parts (24). Othello is offered its own row labels as a negative control and rejects them every time.
  - Rule rates are within 0.005 of the hand-built circuits of stages 14–15.
  - New games refresh the fit from saved sufficient statistics, without the old games: 10 → 20 → 50 games lands within 0.007 of refitting on all 50.
- **Stage 17's tools on the five-skill model (16b, `scripts/grow_16b.py`).**
  - A binary veto readout that leaves out the cells the base already rejects.
  - One 4-neuron unit in two forms, chosen by out-of-fold accuracy: single-layer as in stage 17, or cross-layer as in 16a.
  - Units saved whole, the base's bus direction kept fixed, and prune-grow-prune when the rule changes.
- **Against 16a, over three sets of fit games.** Means over independent game slices (10 games for 16a/16b; 30 games for 16c Othello, 60 games for `three` in 16c-3; 50 games for Minesweeper `nb3`), each scored on 1000 held-out positions:

  | Rule | 16a (formula) | 16b (formula) | 16c-2 (1-bit, linear) | 16c-3 (1-bit, nonlinear) | Neurons (16c-3) |
  |---|---|---|---|---|---|
  | row `h` | 0.988 | 0.990 | **0.994** | **0.992** (s0) | 4 |
  | column `v` | 0.975 | 0.974 | **0.987** | **0.990** (s0) | 4 |
  | two lines | 0.927 | **0.956** | 0.931 | **0.945** | 19 |
  | three lines | 0.781 | 0.781 | 0.805 | **0.861** (60g) / 0.810 (30g) | 19 |
  | Mines `nb3` (`legal` / `legal_safe`) | 0.830 / 0.796 | 0.831 / 0.783 | **0.859** / 0.834 | 0.852 / **0.838** | 8–23 |

- **Zero-formula 1-bit black-box growth (16c, `scripts/grow_16c2.py`).**
  - Removes the rule formula, per-line concepts, proxy block locator, and hand-listed candidate groups. Every rule is learned strictly from 1-bit referee verdicts on the model's own greedy moves over 3 active rounds, inside the fixed 10-layer trunk (`n_layer = 10` unchanged).
  - **Where to write** is found without proxy heuristics: candidate blocks are tried and selected by leak-free 5-fold out-of-fold referee pass rate (Othello selects block 3 on 12/12 runs), and non-cell bottlenecks are discovered directly on the base model via causal mean-ablation of the first answer token (Minesweeper automatically discovers all 9/9 row labels `a..i` at layer 8; Othello triggers zero false positives).
  - **Conditional nonlinear upgrade (16c-3, `--nonlin_M 8`).** After the 4-neuron linear baseline, the winning block tries 8 bounded SwiGLU ramps (19 neurons total, gated by the same quiet cell mask) and upgrades only if 5-fold OOF referee pass rate strictly improves. Simple rules (`h`, `v`) reject the upgrade and stay at 4 neurons; `two` reaches 0.945 and `three` (60 games) breaks the linear ceiling at 0.861, with lower text KL than the 4-neuron linear units.
- **The rule can keep changing.** Back to the standard rule, the model is bit for bit `11d`. In a conflict (row → column) or wrong-start migration (seeded on a suboptimal block), prune-grow-prune removes the obsolete or wrong-block unit down to 0 neurons and matches from-scratch performance.
- **Limits.**
  - At 30 games, sparse 1-bit feedback provides only a few hundred positive examples on `three`, so 16c-3's zero-label 19-neuron readout averages 0.810 (upgrading 1/3 slices) and needs 60 games to reach 0.861 reliably.
  - A diagnostic hook with old-rule per-direction nonlinear probes + 1-bit count reaches 0.867–0.911 at 30 games (`scripts/three_structure.py`), and compiling it into real weights via two inserted empty blocks (`scripts/compile_three_bn.py`, 106 neurons, `n_layer = 12`) preserves 0.899–0.905 (`BN-count`) / 0.852 (`BN-logistic`) on slice 0–30, but requires hand-specified per-direction supervision and scratchpad uncompute engineering.

## The Rules and How They Are Scored

The rules, the held-out positions and the damage measure are those of stages 14–15:

- Othello `h`, `v`, `two`, `three`: a move is legal only if it outflanks along its row, its column, at least two lines, or at least three.
- Minesweeper `nb3`: a cell may be opened only once 3 of its 8 neighbours are revealed.

- **Rule rate.** On 1000 held-out positions where the rule changes the answer, the share of greedy answers legal under the new rule (`scripts/hrule_edit.py --no_edit`, `scripts/mines_rule.py`). The `11d` base scores 0.381 / 0.370 / 0.287 / 0.135 on the four Othello rules and 0.515 on `nb3`. With 1000 positions, one standard error is about 0.004 near 0.98 and 0.007 near 0.95.
- **Fit games.** Ordinary games played by the standard rule; nothing is played or labelled under the new rule. 16b's `--fit_start` takes another slice of games, so a result can be repeated on independent fits.
- **Damage elsewhere** (`scripts/offtarget.py`). Per-token KL(base ‖ grown) and bpb on 2M tokens of text, and answers changed on 4000 teacher-forced dev items of each other game. Following stage 14's decision, this is a diagnostic, not a gate. Zero-signal control: the same base in bf16 against fp32 gives a text KL of 2.0e-4.
- **Write strength c.** Both stages pick it the same way: the smallest of 0, 1.5, 2, 3, 4, 6, 8 within 0.01 of the best rule mass on the fit positions.

## 16a — Growing by Need

Three candidate units, all built from the same SwiGLU step pairs as stages 14–15:

1. **`cell`, always grown (4 neurons).** 2 neurons in block B−1 sharpen "this is an empty cell" into a gate on a quiet direction. 2 neurons in an inserted block B read a count of the cell's legal lines and veto the cell when the rule fails.
2. **`lines`, optional (2 per line, 16).** Per-line steps in block B−1 write the count along a quiet direction. They are tried only if the single-layer count is not already near perfect out of fold (AUROC < 0.995 or accuracy < 0.98). They are kept only if they raise out-of-fold AUROC by 0.003 or accuracy by 0.01.
3. **`group`, optional (4).** A veto on the row label the answer is read from, as in stage 15. Othello is offered its own row labels `1..8` as a negative control. Kept only if the best rule mass over (c, c_g) beats cells alone by 0.02, with c_g > 0.

Results from 10 games (Minesweeper also 20 and 50, two lines also 50):

| Rule | `lines` (out-of-fold accuracy) | `group` (mass gain) | Neurons | Rule rate (hand-built, stages 14–15) |
|---|---|---|---|---|
| `h` | 0.9994 alone: not tried | +0.000: rejected | **4** (8) | 0.983 (0.987) |
| `v` | 0.9841 alone: not tried | +0.001: rejected | **4** (8) | 0.976 (0.981) |
| `two` | 0.9455 → 0.9764: kept | +0.002: rejected | 20 | 0.926 (0.926) |
| `three` | 0.9553 → 0.9745: kept | +0.007: rejected | 20 | 0.761 (0.759) |
| `two`, 50 games | 0.9457 → 0.9722: kept | +0.002: rejected | 20 | 0.952 (0.952) |
| `nb3`, 10 / 20 / 50 games | 0.908–0.931 → 0.980–0.985: kept | +0.036 / +0.041 / +0.072: kept | 24 | 0.787 / 0.822 / 0.830 (0.788 / 0.818 / 0.834) |

- The row and column rules now use 4 neurons where `--auto` used 8, at the same rate.
- Minesweeper's single-layer count is the weakest (0.908–0.931 out of fold), so its per-line steps add 5–8 points. The guess before the run, that Minesweeper could drop them, was wrong, and the data said so.
- **Continuing with new games (`--save_state`, `--resume`).** Every readout is a closed-form ridge fit, so a fold keeps only its 640 × 640 sums XᵀX and XᵀY and the bus statistics. A new batch of games adds to them, and the units are refitted without reading the old games.

  | Games | Minesweeper `nb3` | Two lines |
  |---|---|---|
  | 0–10 | 0.787 | 0.926 |
  | + 10–20 | 0.815 (refit on 20: 0.822) | 0.928 |
  | + 20–50 | 0.823 (refit on 50: 0.830) | 0.947 (refit on 50: 0.952) |

  The +30-game step took 1 min 43 s against 3 min 11 s for a refit on all 50.
- **Damage.** Othello's units cost the cube at most 1 answer and Minesweeper at most 1. Minesweeper's units cost the cube none and change Othello's answers at KL 1.3–1.5e-4 (8–15 lost, 12–16 gained, of 4000). Text KL is 2.1–4.3e-4, and bpb changes by at most 0.0001.

## 16b — Stage 17's Tools on the Five-Skill Model

### A binary veto with neutral cells

16a fits the count of legal lines (0–8) and vetoes its low end. 16b fits what the veto has to decide:

- **Veto (+1).** The cell is legal by the standard rule and illegal by the new one.
- **Keep (0).** The cell is legal by both.
- **Neutral.** Cells the base already rejects are left out of the fit. A veto there can only push the answer the way it already goes (stage 17's `--neutral`).

### One unit, two forms

Both forms are 4 neurons and write −c·u onto the bus the model already reads:

- **Single-layer (stage 17).** All 4 neurons are in block B and nothing is added to block B−1. They form a closed window on the readout, measured against a direction that is constant on every task. The other tasks' tokens are fitted to a margin of −1, with weight tried from loose to strict (0.05 → 0.1 → 0.2). The loosest weight is taken whose write energy E[a²] stays at or below 1e-4 on every other task.
- **Cross-layer (16a).** 2 neurons in B−1 sharpen the empty-cell readout into a step along a direction quiet on every task. 2 neurons in B multiply that gate by the binary readout. On other tasks the gate is about 0, so the readout needs no negatives at all.

**Single-layer alone pays a tax on this model.** In the first version every unit was single-layer. All six runs were pushed to the strictest weight, mostly by the sibling board games (Minesweeper and Othello against each other, and 2048), and each lost accuracy at 10 games: `h` 0.974, `v` 0.955, `two` 0.880, `three` 0.653, `nb3` 0.738. With 50 games Minesweeper reached 16a's 0.828, but its writes moved Othello's answers 12 times as much (KL 1.62e-3 against 1.3e-4). From 10 games, one readout cannot both classify the rule and hold four similar tasks at −1.

**Choosing the form.** Both forms are fitted with folds over games. The unit keeps the one with the higher out-of-fold balanced accuracy; a tie keeps single-layer. It also goes cross-layer when no single-layer weight stays within the energy budget and the cross-layer unit fires less.

- The first unified version kept single-layer whenever it lost at most 1 point to an unconstrained readout. It went cross-layer only if that gained at least 0.005.
- Over three sets of fit games, that version cost the row rule 1.2 points against 16a (0.976 against 0.988):
  - About two thirds came from c. The single-layer unit's fit curve is flat from c = 2, so the smallest c was taken. Rescaled to c = 3 or 4 it reaches 0.983–0.984.
  - The rest came from staying single-layer. The cross-layer unit was more accurate out of fold on all three sets (1.000 / 0.999 / 0.999 against 0.995 / 0.994 / 0.995). Forced cross-layer, the row rule reaches 0.990.
- With the direct comparison, **every cell unit went cross-layer**: all four Othello rules on all three sets, and Minesweeper. Only row-label units ever stay single-layer, where it is as accurate or better, and most of those are then dropped at c_g = 0.

### Results over three sets of fit games

Rule rate on 1000 held-out positions, fitted on games 0–10 / 10–20 / 20–30:

| Rule | 16a | 16a mean ± sd | 16b | 16b mean ± sd | 16b circuit |
|---|---|---|---|---|---|
| `h` | 0.983 / 0.991 / 0.991 | 0.988 ± 0.005 | 0.988 / 0.994 / 0.988 | **0.990 ± 0.003** | cross-layer 4n, c = 3 |
| `v` | 0.976 / 0.976 / 0.972 | 0.975 ± 0.002 | 0.980 / 0.976 / 0.967 | 0.974 ± 0.007 | cross-layer 4n |
| `two` | 0.926 / 0.919 / 0.935 | 0.927 ± 0.008 | 0.960 / 0.958 / 0.950 | **0.956 ± 0.005** | lines + cross-layer, 20n |
| `three` | 0.761 / 0.797 / 0.786 | 0.781 ± 0.018 | 0.748 / 0.845 / 0.750 | 0.781 ± 0.055 | lines + cross-layer, 20n (24n on the first set) |

- **Two lines gain 2.9 points on every set.** The gain is in the readout, not only in the strength. Rescaled to 16a's c = 3, 16b's model on games 0–10 still scores 0.945 against 0.926. 16a's mass peaks at c = 3, while 16b's cross-layer unit keeps rising to c = 8, so c = 4 is chosen.
- **The other three rules are level.** The three-line rule varies three times as much between sets.
- **The first fit set alone overstated it.** On games 0–10 alone, 16b looked ahead on the column rule as well (0.980 against 0.976, 4 positions). The three sets show only the two-line gain is real.
- **Minesweeper `nb3`, games 0–10 / 0–50:**

  | Measure | 16a | 16b |
  |---|---|---|
  | Legal | 0.787 / 0.830 | 0.748 / 0.831 |
  | Legal and safe | 0.765 / 0.796 | 0.719 / 0.783 |
  | Safe | 0.963 / 0.949 | 0.938 / 0.928 |

  The binary readout loses where the count had more to learn from: 10 games hold only 156 positions, and the count 0–8 carries more than a veto/keep label. At 50 games the rule rate is level, and safety is 2 points lower.

**Damage elsewhere** (diagnostic; per set of fit games):

| Rule | Text KL 16a | Text KL 16b | bpb 16b | Cube answers lost 16b (of 4000) | Minesweeper lost 16b |
|---|---|---|---|---|---|
| `h` | 2.3–2.5e-4 | 5.7–6.3e-4 | +0.0001–0.0002 | 0 / 0 / 0 | 1 / 0 / 0 |
| `v` | 2.1–2.3e-4 | 4.6–7.3e-4 | +0.0001–0.0002 | 0 / 0 / 0 | 1 / 0 / 0 |
| `two` | 3.9–4.1e-4 | 0.69–1.1e-3 | +0.0002–0.0004 | 1 / 0 / 0 | 1 / 0 / 1 |
| `three` | 4.2–4.3e-4 | 1.9–2.2e-3 | +0.0007–0.0008 | 6 / 2 / 1 | 1 / 0 / 0 |

- 16a's cube and Minesweeper losses are 0–1 everywhere. 2048 loses 2–5 of 4000 answers under 16a and 5–9 under 16b, and gains 0–8.
- In 16b's two-line model, a text KL of 4e-4 is already there at c = 0, from the block B−1 steps and gate alone. The rest grows with c. 16b's writes leak more per unit of c than 16a's: at c = 3 the two-line model's text KL is 7.5e-4, against 16a's 4.0e-4.
- The three-line rule's cube losses come from its c = 6 cell unit. Without the row-label unit it still loses 6; rescaled to c = 4 it loses 1.
- Minesweeper's units: text KL 3.4–3.5e-4, bpb unchanged, cube 0, Othello KL 3.5e-4 / 6.0e-4 at 10 / 50 games (16a: 1.5e-4 / 1.3e-4).

### When the rule keeps switching

A grown model is saved as a list of units, each holding its own B−1 and B neurons, together with the base's bus direction u. A new rule (or `normal`, the standard one) starts from such a model:

1. **Prune.** Each old unit is switched off in turn. It is removed for good if the new rule's mass does not drop by more than 0.005 and no more moves become wrong.
2. **Grow** the new rule's units as above.
3. **Prune again.** With the new units in place, each old unit is tested again.

These chains ran before the current selection rule: with single-layer units only, and with the first unified rule, under which the row rule was single-layer and the others cross-layer.

- **The bus direction must stay the base's.** After one row-rule unit, recomputing u keeps its direction (cosine 1.0000) but shrinks it to 0.33–0.52 of its length. The veto has pulled legal cells toward illegal ones. Every later unit writes along the base's u.
- **Alternating (row → standard → row → standard).** Pruning goes 4 → 0 → 4 → 0 neurons and ends bit for bit as `11d`. Pure append cannot remove the row veto, so standard Othello stays broken: teacher-forced exact match falls from 0.702 to 0.306.
- **Conflict (row → column).** Pruning removes the row unit, and the column rule reaches 0.980 (0.955 with single-layer units only). Pure append keeps both vetoes, and the column rule collapses to 0.497. Then back to `normal`: the cross-layer column unit is removed with both of its layers, and the model is bit for bit `11d`.
- **Upgrade (row → two lines).** The two rules overlap: the row veto rejects many illegal single-line moves, but also legal column-plus-diagonal ones.
  - Before two lines grow, switching the row unit off lowers the two-line mass (0.504 → 0.297), so pruning only before growing keeps it. With single-layer units, two lines then stop at 0.738 with 24 neurons, against 0.880 grown from the base.
  - The second prune tests it again once two lines have grown. With the unified rule, switching it off now raises the mass from 0.809 to 0.965. The unit is removed and c re-scanned, ending at 0.960 with 20 neurons, the same as growing two lines from the base. Stage 17's prune-then-grow never met this case, because its old units were either needed or not.

## 16c — Growing from a 1-Bit Black-Box Referee

Stage 16c removes the remaining hand-supplied priors from 16a/16b: no rule formula, no per-line legality concepts, no hand-listed candidate row-label groups, and no proxy block locator. The only supervision about the new rule is a 1-bit referee verdict (`pass` / `reject`) on the model's own greedy move across three active rollout rounds.

### 16c-1 — Sparse 1-bit feedback and why proxy block location fails (`scripts/grow_16c.py`)

With only a 1-bit referee, 4-neuron cross-layer units already match or beat 16a/16b on Othello (`h` 0.994, `v` 0.981, `two` 0.934, `three` 0.755) and return bit for bit to `11d` on `normal`, while Minesweeper stalls at 0.749 without its row-label veto.

However, locating the write block via a single-cell write proxy (`-c·u` at fixed `c = 3`, picking the block that drops the rejected move's probability the most) failed cleanly under audit:
- In Othello, blocks 3, 4 and 5 all saturate at `1 - P = 0.98–0.998` at `c = 3`, so block 3 vs block 4 margins were `≤ 0.002` (noise), mis-locating 3/18 runs onto block 3 at a cost of 4–7 points (`v`: 0.940 vs 0.982; `three`: 0.702 vs 0.769).
- Lowering `c` separated Othello but mis-located Minesweeper onto block 6 (0.712–0.743 vs block 5's 0.745–0.759). Mechanism diagnostics (`scripts/decision_map.py`, `scripts/block_power.py`) explained why: Othello's block 3 partially overwrites its own input, while Minesweeper outputs row before column so block 6 mostly moves the second token (`t2`) after `t1` has already been read.
- Rather than post-hoc tuning a multi-`c` proxy score to fit both games, 16c-2 dropped the proxy locator altogether.

### 16c-2 — Direct in-place multi-block sprouting and causal non-cell discovery (`scripts/grow_16c2.py`)

Three design changes remove both the proxy locator and hand-listed candidate groups while keeping `n_layer = 10` fixed (direct MLP widening inside existing blocks, no inserted empty blocks):

1. **Multi-block 5-fold OOF trial-and-error.** Candidate blocks (`blocks[2..5]`) each sprout a 4-neuron cross-layer cell unit (`2n` quiet-channel mask in `b-1`, `2n` readout in `b`) using the 3-round 1-bit referee pool. The block is selected by leak-free 5-fold game-level out-of-fold referee pass rate directly on the target metric (no proxy constants).
2. **Base-model causal `t1` mean-ablation for non-cell bottlenecks.** Using only ordinary base-model prompts (zero new-rule labels), each non-cell prompt position is mean-ablated at layers 5–8 to measure how much it drops the log-probability of the first answer token (`t1`). A position group is accepted as a non-cell veto candidate only if it forms a strict 1-to-1 bijection with the answer classes (`t1` classes) and beats the cell-only model out of fold.
   - On **Minesweeper**, layer 8 exposes a sharp 1-to-1 bottleneck across all 9/9 row labels (`a..i -> prompt positions 21..117`, mean drop 1.13–1.51 nats) on 3/3 slices.
   - On **Othello**, max causal drop is 0.05–0.09 nats with class collisions, triggering 0/12 false positives (and even under `--force_noncell_try`, 5-fold OOF rejects the non-cell unit).
3. **Cross-layer prune-grow-prune & wrong-start migration.** Units live across arbitrary blocks (e.g. cell unit in `b4` + auto-discovered row unit in `b5`/`b6`), and when post-pruning drops a stale or wrong-block unit, an unblinded fresh challenger competes apples-to-apples by 5-fold OOF referee pass rate.

**Results over three independent slices** (Othello 30 games × 3: `0:30 / 30:60 / 60:90`; Minesweeper 50 games × 3: `0:50 / 50:100 / 100:150`; 1000 held-out positions):

| Rule (`11d`) | 16c-2 three slices | Mean ± sd | Auto-selected circuit (`n_layer = 10`) | 16b (formula) |
|---|---|---|---|---|
| Othello `h` | 0.992 / 0.995 / 0.995 | **0.994 ± 0.002** | 3/3 `b3` (4n, 0 non-cell) | 0.990 ± 0.003 (4n) |
| Othello `v` | 0.990 / 0.985 / 0.986 | **0.987 ± 0.003** | 3/3 `b3` (4n, 0 non-cell) | 0.974 ± 0.007 (4n) |
| Othello `two` | 0.933 / 0.932 / 0.928 | **0.931 ± 0.003** | 3/3 `b3` (4n, 0 non-cell) | **0.956** ± 0.005 (20n) |
| Othello `three` | 0.801 / 0.816 / 0.799 | **0.805 ± 0.009** | 3/3 `b3` (4n, 0 non-cell) | 0.781 ± 0.055 (20–24n) |
| Mines `nb3` (`safe` referee) | `legal` 0.847 / 0.847 / 0.882<br>`legal_safe` 0.830 / 0.821 / 0.852<br>`safe` 0.954 / 0.935 / 0.946 | **`0.859 ± 0.020`**<br>**`0.834 ± 0.016`**<br>**`0.945 ± 0.009`** | 3/3 auto 9/9 rows (`L=8`), 8n (`b4+b5`, `b4+b6`, `b3+b5`) | `0.831 / 0.783 / 0.928` (24n) |
| Mines `nb3` (`boom` referee control) | `legal` 0.873 / 0.878 / 0.856<br>`legal_safe` 0.840 / 0.775 / 0.829<br>`safe` 0.941 / 0.884 / 0.926 | **`0.869 ± 0.012`**<br>**`0.815 ± 0.035`**<br>**`0.917 ± 0.029`** | 3/3 auto 9/9 rows, 8n (pure real-game feedback: legal and did not hit a mine) | — |

- **Minesweeper referee note.** A legal-only referee reward-hacked legality at the expense of safety (`legal 0.87`, `safe 0.863`, `legal_safe 0.754`). Including real-game mine explosions (`--mines_referee boom`, no solver) restores `legal_safe = 0.815` (`safe = 0.917`), and the uniform `G.favoured` referee (`safe`) reaches `0.859 / 0.834 / 0.945` with one third the neurons of 16a/16b.
- **Wrong-start migration (3/3).** Starting from a bad seed block and continuing with new games prunes the wrong block down to 0 neurons and matches from-scratch growth: `v` (`b2` 5g `0.927` → `b3` 4n `0.991`), `three` (`b2` 5g `0.450` → `b3` 4n `0.801`), and Mines `nb3` (`b5` 10g `0.680 / 0.657` → `b2+b6` 8n `0.843 / legal_safe 0.822 / safe 0.955`).
- **Continual switching.** `base → h → v → normal` reaches `v = 0.990` and returns bit for bit to `11d` (`max |diff| = 0`); `base → h → two` drops `h` and recovers `0.933` (4n).

### 16c-3 — Conditional single-block nonlinear SwiGLU ramps (`scripts/grow_16c2.py --nonlin_M 8`)

To break the linear readout ceiling on `two` and `three` without adding depth or per-direction labels, 16c-3 tries replacing the 2-neuron linear readout inside `blocks[b*].mlp` with `M = 8` bounded SwiGLU ramps (`2M + 1 = 17` neurons in `b*` + the same `2` quiet-mask neurons in `b*-1` = **19 neurons**, fixed 10 layers). The ramps are trained strictly on the 1-bit referee pool with soft BCE, a `[0, 1]` hinge, strong weight decay, `alpha` L2, and OOF early stopping, and replace the 4-neuron linear unit **only** if 5-fold OOF referee pass rate strictly increases.

**Results over three independent slices** (`11d`, 1000 held-out positions):

| Rule (`11d`) | 16c-3 three slices | Mean ± sd | Auto-selected circuit (`n_layer = 10`) | 16c-2 linear |
|---|---|---|---|---|
| Othello `h` (30g s0) | 0.992 | **0.992** | **stayed 4n** (rejected 19n: OOF 0.915 < 0.917) | 0.992 (4n) |
| Othello `v` (30g s0) | 0.990 | **0.990** | **stayed 4n** (rejected 19n: OOF 0.949 < 0.952) | 0.990 (4n) |
| Othello `two` (30g × 3) | 0.945 / 0.943 / 0.947 | **0.945 ± 0.002** | **3/3 upgraded to 19n** (`b3`, `c = 2/3/3`) | 0.931 ± 0.003 (4n) |
| Othello `three` (30g × 3) | 0.816 / 0.799 / 0.815 | **0.810 ± 0.010** | **1/3 upgraded to 19n** (s0 `0.801 → 0.816`; s30/s60 stayed 4n) | 0.805 ± 0.009 (4n) |
| Othello `three` (60g × 3) | 0.849 / 0.873 / 0.860 | **0.861 ± 0.012** | **3/3 upgraded to 19n** (`b3`, `c = 2/3/2`) | ~0.83 (4n, 60g) |
| Mines `nb3` (50g × 3) | `legal` 0.847 / 0.847 / 0.862<br>`legal_safe` 0.842 / 0.829 / 0.844<br>`safe` 0.957 / 0.938 / 0.947 | **`0.852 ± 0.009`**<br>**`0.838 ± 0.008`**<br>**`0.947 ± 0.010`** | **2/3 upgraded to 23n** (19n cell + 4n row); s50 stayed 8n | `0.859 / 0.834 / 0.945` (8n) |

- **Cleaner off-target damage than 4n linear (`offtarget.py`, slice 0).** Because the sharper nonlinear boundary lowers the chosen strength `c` from `6` to `2` while keeping every ramp up-gated by `w_m`, 19n units leak *less* than 4n linear ones:
  - `two` 30g (19n): text KL **`4.26e-4`** (vs 4n `4.95e-4`, bpb `+0.0001`), Minesweeper 0 lost, 2048 net 0, cube 0 lost.
  - `three` 60g (19n): text KL **`9.93e-4`** (vs 4n `1.32e-3`, bpb `+0.0003`), Minesweeper 0 lost, 2048 net `+2`, cube 0 lost.
  - Mines `nb3` (23n): text KL `1.59e-3` (bpb `+0.0005`), cube 0 lost, Othello KL `8.46e-4` (net `+5`).
- **Full-board binary diagnostic.** With dense binary board labels (still zero 8-direction labels), the same fixed-10-layer 19n circuit reaches `three = 0.862` at 30 games and `0.885` at 60 games, confirming that the 30-game 1-bit bottleneck (`0.810`) is sparse sample count rather than single-block capacity.

### Diagnosing `three`'s ceiling and multi-block depth compilation (`scripts/veto_ceiling.py`, `scripts/three_errors.py`, `scripts/three_structure.py`, `scripts/compile_three_bn.py`)

Four companion diagnostics pinned down the remaining gap on `three`:
- **True-veto ceiling (`scripts/veto_ceiling.py`).** Writing the rule's exact ground-truth veto `-c·u` at block 4 input reaches **`0.956`** (`c ≥ 2`). Fixing only the veto strength along `u` on a grown model recovers `0.947–0.958`—the entire gap is the 2-line vs 3-line readout, not the write bus or location.
- **Why linear per-direction probes miss (`scripts/three_errors.py`, `scripts/three_structure.py`).** Linear per-direction probes miss real lines at a rate that grows 7–11× with line count even in-sample (from 0.6% on 1-line cells to 5–6% on 3-line cells). Replacing linear probes with one shared 64-SiLU hidden layer trained on ordinary-rule per-direction labels cuts 3-line miss rate to 1.6–2.5% and, paired with 3-round 1-bit logistic counting, lifts hook-version `three` (30 games, `0:30 / 30:60 / 60:90`) to **`0.867 / 0.911 / 0.902`** (`BN-count` diagnostic: `0.904 / 0.911 / 0.902`). Placing the probe in block 2 (no inserted depth) drops to `0.765–0.840` because the up-right line is not yet computed there.
- **Real-weight 2-empty-block compilation check (`scripts/compile_three_bn.py`).** To test whether that multi-stage circuit compiles into real weights without hooks, two empty blocks were inserted after block 3 (`n_layer = 12`, 106 added neurons: `b2` 2n cell mask → `b3` 64n bias-free SwiGLU writing 8 logits into zero-mean orthogonal cell-quiet channels `q_0..q_7` → empty `b4` 19n per-direction steps + `w_m4`-invariant margin `Z(x)` onto `p_dir` + 16n exact SwiGLU uncompute `SiLU(z) - SiLU(-z) == z` erasing `q_0..q_7` → empty `b5` 2n positive-threshold veto `-3·u` + 3n erasing `p_dir` and `s_dir`). On slice `0:30` (`othello-threerule-eval1000`):
  - With flat `up = w_c5` (`T_pos = 1.5`): **`BN-count` = `0.905`** (matching hook `0.905` with zero loss) and **`BN-logistic` = `0.852`** (hook `0.867–0.878`), with text fire `E[a^2](b5) = 1.89e-2`.
  - With normalized cell gate `up = w_e5_norm` (`T_pos = 1.8`): **`BN-count` = `0.899`** (`-0.5 pp` vs hook) while cutting `b5` text fire 225× to `E[a^2] = 8.36e-5` (the same regime where `offtarget.py` gives text KL `1.07e-3`, Minesweeper 0 lost, cube 0 lost).
  - Multi-block depth compilation works in real weights, but requires old-rule per-direction supervision, 2 inserted blocks, and 106 neurons of scratchpad/uncompute engineering; 16c-3 remains the general zero-prior growth method.

## Conclusions

1. **How big a compiled rule should be can be read from ordinary games (16a).** Out-of-fold gains decide between 4, 20 and 24 neurons and match what was hand-picked in stages 14–15. A negative control (Othello's row labels) is rejected every time, and sufficient statistics continue a fit from 10 to 50 games within 0.007 of a refit.
2. **What carried over from stage 17 depends on the neighbours (16b).** The binary veto with neutral cells lifts Othello's two-line rule by 2.9 points on every fit set, while single-layer windows lose to cross-layer quiet-channel gates on every cell unit when four board games share the weights.
3. **Zero-formula 1-bit black-box growth works without proxy heuristics or manual groups (16c-2).** Direct multi-block 5-fold OOF trial-and-error locates Othello `b3` on 12/12 runs, causal `t1` mean-ablation on the base model discovers all 9/9 Minesweeper row labels with zero Othello false positives (8n beats 24n full-formula: `0.859 / legal_safe 0.834`), and prune-grow-prune migrates 3/3 wrong starts cleanly and returns to `11d` bit for bit.
4. **Single-block nonlinear SwiGLU ramps break the linear ceiling with zero direction labels and lower damage (16c-3).** Conditional 19-neuron upgrades keep simple rules (`h`, `v`) at 4 neurons, push `two` (30g) to `0.945` and `three` (60g) to `0.861`, and cut text KL below the 4-neuron linear units because `c` drops from 6 to 2.
5. **Multi-block depth compiles into real weights, at higher engineering cost.** `compile_three_bn.py` preserves `0.899–0.905` (`BN-count`) and `0.852` (`BN-logistic`) on `0:30` with 106 neurons across 2 inserted empty blocks using zero-mean orthogonal readback, `w_m`-invariant margin cancellation, and exact SwiGLU uncompute.
6. **Repeat on independent fit sets and avoid post-hoc proxy criteria.** Across 16b and 16c, testing three disjoint game slices caught single-slice flukes and ruled out hand-tuned multi-`c` block locators in favour of direct out-of-fold evaluation of the target metric.

## Limitations

- **Sparse 1-bit sample efficiency on `three`.** At 30 games, zero-label 16c-3 averages `0.810` and needs 60 games to reach `0.861` reliably; bridging 30 games to `0.87–0.90` currently requires old-rule per-direction supervision plus 2 inserted blocks (`compile_three_bn.py`, validated on slice `0:30` only).
- **Minesweeper `boom` referee variance.** Without the `safe` solver, ~85% lucky-guess survival on 10-mine boards adds noise (`boom` slice 50–100 slipped to `b2`, `safe 0.884`, `legal_safe 0.775`; mean `0.815 ± 0.035` vs `safe` referee `0.834 ± 0.016`).
- **Off-target damage remains a diagnostic.** 16c-3 lowers text KL to `4.3e-4` (`two`) and `9.9e-4` (`three` 60g) with 0 cube/Minesweeper losses, while 16b's `three` reaches `2.2e-3` (up to 6/4000 cube answers lost). Nothing caps KL during growth.
- **Rules that require new game mechanics.** Stage 16 adapts rules that recombine representations already computed by the base model (legality, line counts, row labels); inventing wholly absent board features still requires training.

## Reusable Tools

- `scripts/grow_plant.py` (16a): grows `cell`, `lines` and `group` units by out-of-fold gain; `--save_state` / `--resume` continue a fit from sufficient statistics.
- `scripts/grow_16b.py` (16b): binary veto with neutral cells, single- or cross-layer units by out-of-fold accuracy, atomic unit checkpoints, and prune-grow-prune (`tests/test_grow_16b.py`).
- `scripts/grow_16c.py` (16c-1): first 1-bit sparse referee growth prototype (`tests/test_grow_16c.py`).
- `scripts/grow_16c2.py` (16c-2 & 16c-3): fixed-depth multi-block 5-fold OOF trial-and-error, causal `t1` base-model non-cell discovery, `--mines_referee {safe,boom}`, wrong-start migration / continual prune-grow-prune, and conditional nonlinear SwiGLU escalation (`--nonlin_M 8`, `tests/test_grow_16c2.py`).
- `scripts/decision_map.py`, `scripts/block_power.py`, `scripts/veto_ceiling.py`, `scripts/three_errors.py`, `scripts/three_structure.py`: 16c mechanism and readout-structure diagnostics (layer read/survival maps, sample power, true-veto ceiling, multi-line error breakdown, hook-based readout comparison).
- `scripts/compile_three_bn.py`: compiles the 2-empty-block nonlinear per-direction + 1-bit count circuit (`BN-logistic` / `BN-count`) into real `n_layer = 12` GPT weights with exact SwiGLU scratchpad uncompute.

## Reproduce

```bash
B=ckpt/11d-quint-bidir-canon-120k.pt
# 16a: grow by need from 10 games, continue to 20 without the first 10
uv run python scripts/grow_plant.py $B --game othello --rule two --game_range 0 10 --save_state runs/grow/two-s10.pt --out ckpt/16a-two.pt
uv run python scripts/grow_plant.py $B --game othello --rule two --resume runs/grow/two-s10.pt --game_range 10 20 --out ckpt/16a-two-inc20.pt

# 16b: grow on games 10-20, score, and switch rules
uv run python scripts/grow_16b.py $B --game othello --rule two --fit_start 10 --fit_games 10 --out ckpt/16b-two.pt
uv run python scripts/grow_16b.py ckpt/16b-two.pt --game othello --rule v --out ckpt/16b-v.pt
uv run python scripts/grow_16b.py ckpt/16b-v.pt --game othello --rule normal --out ckpt/16b-normal.pt

# 16c-2: zero-formula 1-bit black-box growth (multi-block OOF + causal non-cell discovery)
uv run python scripts/grow_16c2.py $B --game othello --rule three --fit_start 0 --fit_games 30 --out ckpt/16c2-three.pt
uv run python scripts/grow_16c2.py $B --game mines --rule nb3 --fit_start 0 --fit_games 50 --out ckpt/16c2-mines.pt
uv run python scripts/grow_16c2.py $B --game mines --rule nb3 --mines_referee boom --fit_start 0 --fit_games 50 --out ckpt/16c2-mines-boom.pt

# 16c-3: conditional 19n nonlinear SwiGLU escalation (fixed 10 layers, zero direction labels)
uv run python scripts/grow_16c2.py $B --game othello --rule two --fit_start 0 --fit_games 30 --nonlin_M 8 --out ckpt/16c3-two.pt
uv run python scripts/grow_16c2.py $B --game othello --rule three --fit_start 0 --fit_games 60 --nonlin_M 8 --out ckpt/16c3-three60.pt

# Score and check off-target damage
uv run python scripts/hrule_edit.py ckpt/16c3-three60.pt --rule three --no_edit --out runs/grow16c3/eval-three60.json
uv run python scripts/mines_rule.py ckpt/16c2-mines.pt --out runs/grow16c2/eval-mines.json
uv run python scripts/offtarget.py $B ckpt/16c3-three60.pt --out runs/grow16c3/off-three60.json

# 16c multi-block depth compilation diagnostic for three (n_layer = 12, 106n)
uv run python scripts/compile_three_bn.py $B --fit 0:30 --kind BN-count --out runs/three_bn/bn-cnt-s0.pt
uv run python scripts/compile_three_bn.py $B --fit 0:30 --kind BN-logistic --out runs/three_bn/bn-log-s0.pt
```

On one GPU (RTX 5070 Ti / 5080), a 16a/16b run takes ~3 minutes, a 16c-2/16c-3 multi-block growth run ~2–4 minutes (with cached negative activations), `compile_three_bn.py` ~40 seconds, and `offtarget.py` ~1 minute.
