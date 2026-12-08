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
- **Against 16a, over three sets of fit games.** Means over games 0–10, 10–20 and 20–30, each scored on 1000 held-out positions:

  | Rule | 16a | 16b | Neurons (16b) |
  |---|---|---|---|
  | row `h` | 0.988 | 0.990 | 4 |
  | column `v` | 0.975 | 0.974 | 4 |
  | two lines | 0.927 | **0.956** | 20 |
  | three lines | 0.781 | 0.781 | 20–24 |

  The two-line rule gains 2.9 points on every set; the others are level.
- **The rule can keep changing.** Back to the standard rule, the model is bit for bit `11d`. In a conflict (row → column), pruning keeps the column rule at 0.955–0.980, where pure append collapses to 0.497. An old unit that seemed useful before the new rule grew is removed after it grows.
- **Limits.**
  - Minesweeper from 10 games drops to 0.748 (16a 0.787).
  - 16b's writes reach text and the other games more than 16a's: text KL up to 4.3e-4 for 16a against 2.2e-3 for 16b, and the three-line rule loses up to 6 of 4000 cube answers.
  - The per-line concepts, the candidate row labels and the rule itself are still given by hand.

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

## Conclusions

1. **How big a compiled rule should be can be read from ordinary games.** Out-of-fold gains decide between 4, 20 and 24 neurons and match what was hand-picked in stages 14–15. A negative control (Othello's row labels) is rejected every time.
2. **The fit can be continued, because it is closed-form.** Sufficient statistics take a rule from 10 to 50 games without the old games, within 0.007 of a refit.
3. **What carried over from stage 17 depends on the neighbours.**
   - The binary veto with neutral cells is a better readout for Othello's two-line rule, by 2.9 points on every set of fit games.
   - The single-layer window, which was enough on the Life model with only text beside it, loses to the cross-layer gate on every cell unit here. With four similar board games sharing the weights and 10 games to fit on, the quiet direction in block B−1 is what keeps the readout free to classify.
4. **Switching rules is reversible when units are kept whole and the bus is fixed.** Prune-grow-prune returns to the base bit for bit, prevents conflicts, and removes an old unit that only looked useful before the new rule grew.
5. **Repeat on another fit set before claiming a gain.** One set of 10 games made 16b look ahead on two rules; three sets show one. The tolerances in the first selection rule cost the row rule 1.2 points. Comparing the two forms directly removed both tolerances.

## Limitations

- Minesweeper from 10 games: the binary readout gives 0.748 against 16a's 0.787, and safety is 2–3 points lower than 16a's at 10 and 50 games. Minesweeper was fitted on one set of games only.
- 16b leaks more than 16a per unit of strength: text KL up to 2.2e-3 (bpb +0.0008) on the three-line rule, and up to 6 of 4000 cube answers. Stage 14's decision treats this as a diagnostic. Nothing here caps it.
- The three-line rule varies a lot between fit sets (0.748–0.845).
- c is chosen on the fit positions themselves, not out of fold.
- Still given by hand: the per-line legality concepts, the candidate row-label groups, and the rule. Growing from a referee's sparse feedback with none of these (stage 16c) is not done.

## Reusable Tools

- `scripts/grow_plant.py` (16a): grows `cell`, `lines` and `group` units by out-of-fold gain. `--save_state` / `--resume` continue a fit from sufficient statistics on new games (`--game_range`).
- `scripts/grow_16b.py` (16b): the binary veto with neutral cells, single- or cross-layer units by out-of-fold accuracy (`--force_mode` to force one), units saved whole with the base's u, and prune-grow-prune (`--prune 0` appends). Its input is the base or a model it grew before; `--rule normal` returns to the standard rule. `--fit_start` fits on another set of games. Tested by `tests/test_grow_16b.py`: with no units the model is the base bit for bit, and units that write nothing change no output.

## Reproduce

```bash
B=ckpt/11d-quint-bidir-canon-120k.pt
# 16a: grow by need from 10 games, then score
uv run python scripts/grow_plant.py $B --game othello --rule two --game_range 0 10 --save_state runs/grow/two-s10.pt --out ckpt/16a-two.pt
uv run python scripts/hrule_edit.py ckpt/16a-two.pt --rule two --no_edit --out runs/grow/eval-two.json
# 16a: continue with games 10-20 without the first 10
uv run python scripts/grow_plant.py $B --game othello --rule two --resume runs/grow/two-s10.pt --game_range 10 20 --out ckpt/16a-two-inc20.pt
# 16b: grow on games 10-20, score, and check the other skills
uv run python scripts/grow_16b.py $B --game othello --rule two --fit_start 10 --fit_games 10 --out ckpt/16b-two.pt
uv run python scripts/hrule_edit.py ckpt/16b-two.pt --rule two --no_edit --out runs/grow16b/eval-two.json
uv run python scripts/offtarget.py $B ckpt/16b-two.pt --out runs/grow16b/off-two.json
uv run python scripts/grow_16b.py $B --game mines --rule nb3 --fit_games 50 --out ckpt/16b-mines.pt
uv run python scripts/mines_rule.py ckpt/16b-mines.pt --out runs/grow16b/eval-mines.json
# 16b: switch rules (prune-grow-prune), and back to the standard rule
uv run python scripts/grow_16b.py ckpt/16b-two.pt --game othello --rule v --out ckpt/16b-v.pt
uv run python scripts/grow_16b.py ckpt/16b-v.pt --game othello --rule normal --out ckpt/16b-normal.pt
```

On one GPU (RTX 5080 or similar), a growth from 10 games and its evaluation take about 3 minutes, and `offtarget.py` about a minute.
