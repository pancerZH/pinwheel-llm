# Stage 9: Playing 9×9 Minesweeper, 4-Task Coexistence, GradNorm & Incremental Replay (M9)

Goal: add Minesweeper to the 50.7M model as its fourth task (imperfect information, 2D deduction and probability-based guesses), verify 4-task regression, evaluate dynamic GradNorm as a candidate automatic weighting recipe for adding future games, and test whether a new game can be added to an existing model with a small replay of the old ones instead of retraining every task.

## Setup

- **Engine & exact teacher (`pinwheel/mines.py`):** standard beginner **9×9, 10 mines**, fixed first click at center `e5` with its 3×3 neighborhood mine-free. Each step opens one unrevealed coordinate (`a1..i9`, 2 tokens; no flagging).
- **Tokenization:** aligned column header (`  123456789`) + 9 row-prefixed lines (`a:#########`, `#` hidden, `0–8` clues, no spaces between cells) — strictly **1 cell = 1 token** in `tok8192`, constant vertical stride of 12 tokens, ~127 prompt tokens, disjoint from 2048 and Rubik's Cube symbols.
- **Exact solver:** iterative single-cell rules (`single`), connected-component exact backtracking + global mine-count DP (`coupled`, capturing `1-2-1` and global count deductions), and exact minimum `P(mine)` selection (`guess`). Verified identical to brute-force enumeration across 2,983 endgames. On the 1,000 held-out eval seeds (`20,000,000+`), the exact teacher wins **95.3%** of games.

## 9a: Single-Task Reference

`9a-mines-100k` (M2 + 100k games = 1.63M decisions, 1 epoch, 6,374 steps, 0.61 h):

- **Closed-loop win rate (1,000 games):** **92.8% ± 1.6 pp** (928/1000 vs 95.3% exact teacher; mean 70.4 / 71 cells revealed, mean 16.61 steps on wins).
- **Isolated per-tier accuracy (400 teacher games):** `single` **99.9%** safe (`n=6,386`), `coupled` **92.2%** safe (`n=256`, 87.9% exact teacher), `guess` **79.2%** exact teacher coordinate and **85.4%** any minimum-risk coordinate (`38/48` and `41/48`), 0.0% invalid/repeat.
- **Forgetting:** `val_bpb` degrades to **4.981** (free English collapses into coordinate streams).

## 9c: Full 4-Task Coexistence (5-Way Standard Regression)

`9c-quad-fresh` trains from `M2` on 4.68M fresh 2048 decisions (bs 256, 18,273 steps) + 300k fresh cubes (`aux_bs 128`, `w = 0.2`) + 160k fresh Minesweeper games (`2.61M` decisions, `aux_bs 128`, ~0.90 epoch zero-repeat, `w = 0.2`) + `anneal-m2` replay (`8 × 1024`, `λ = 0.1`).

Game deltas pair the same evaluation seeds across checkpoints. The intervals describe evaluation sampling for these trained weights. Each training configuration used one seed.

| Benchmark | `9c-quad-fresh` (4-task) | Reference | Paired `B − A` (95% CI) |
|---|---|---|---|
| **Cube** (1,000 cubes) | **100.00%** Strict (1000/1000) | `8b-tri-fresh-w0.2` / `8b-cube8-200k` (100.00%) | 0 discordant pairs; 95% upper bound on absolute difference **0.30 pp** |
| **Minesweeper** (1,000 games; teacher 95.3%) | **93.10%** (single 99.9% / coupled 93.4% / guess 81.2% exact teacher, 85.4% minimum-risk) | `9a-mines-100k` (92.80%) | **+0.30 ± 1.09 pp** (`p = 0.59`) |
| **2048** (1,200 paired games; dev agree 90.0%) | Mean **54,437** / 2048 **90.17%** / 4096 **55.33%** / 8192 **5.58%** | vs `7l-fresh-replay` (53,601 / 91.00% / 54.33% / 4.58%) | score `+836 ± 2,109 (p = 0.44)`, 2048 `-0.83 ± 2.34 pp (p = 0.49)`, 4096 `+1.00 ± 3.90 pp (p = 0.62)` |
| **2048** (same 1,200 games) | Same | vs `8b-tri-fresh-w0.2` (55,234 / 92.25% / 57.17% / 4.75%) | score `-798 ± 2,138 (p = 0.46)`, 2048 `-2.08 ± 2.16 pp (p = 0.059)`, 4096 `-1.83 ± 4.06 pp (p = 0.38)` |
| **Language** | `val_bpb` **1.1277** / HellaSwag **28.30%** | 1→2→3 tasks: `1.014 → 1.117 → 1.1220` / HellaSwag `30.9 → 28.7 → 28.24%` | `+0.0057` BPB vs 3-task; HellaSwag +0.06 ± 0.55 pp |
| **Leakage in English continuations** (`move_leak.py --cube --mines`) | moves 1.14 / cube faces 7.48 / `#` 0.09 per 1k tok | M2 base: 1.40 / 6.87 / 0.12 | coordinates per 1k tokens: 0.00 for both |

The 2048 reach-rate difference against the three-task checkpoint has a 95% interval of **[−4.24, +0.08] pp**. Language modeling shows a small cost. On 96 disjoint 1,024-token FineWeb-Edu validation windows drawn beyond the standard prefix (sampling seed 20261202, CPU fp32), BPB was 1.11543 vs 1.11955. The byte-weighted difference was **+0.00412** (paired window bootstrap, 20,000 resamples, 95% interval **[+0.00239, +0.00587]**).

The leakage check counts whole output coordinates such as `g9` and the longest whitespace-separated coordinate run within each continuation. Across 512 continuations of 128 generated tokens each, 9c produced zero coordinates. The single-task 9a positive control produced **318.27 coordinates per 1,000 generated tokens**, with a longest run of **44**, while its `#` rate was only 0.06 per 1,000.

`scripts/regress.py compare A B` requires all five sections, including paired HellaSwag item scores and coordinate leakage. Use `--allow-partial` for a reference trained on fewer tasks. The comparison prints missing measurements and exits unsuccessfully if the runs share no measurements.

## Controlled Capacity & Pruning Analysis (`scripts/capacity_map4.py`)

The revised check uses 512 decisions per game task to select the 90%-energy masks, then measures teacher-forced exact match (EM) on 256 decisions from held-out games per task. Language mask selection and evaluation use separate blocks of 64 windows. Each selected mask is compared with three same-size random masks (seeds 0–2). Unpruned EM was **89.8%** for 2048, **100.0%** for Cube and **99.2%** for Minesweeper.

| Zeroed region (% of block parameters) | 2048 EM vs random mean | Cube EM vs random mean | Mines EM vs random mean | Language Δloss vs random mean |
|---|---|---|---|---|
| `tiles_only` (1.4%) | 80.1% vs 88.7% | 80.9% vs 65.9% | 99.2% vs 99.2% | +0.066 vs +0.359 |
| `cube_only` (3.1%) | 88.3% vs 86.2% | 0.0% vs 12.0% | 98.8% vs 95.4% | +0.212 vs +0.777 |
| `mines_only` (0.9%) | 89.5% vs 88.9% | 99.6% vs 82.2% | 95.3% vs 99.2% | +0.041 vs +0.278 |
| `lang_only` (5.8%) | 0.0% vs 60.3% | 0.0% vs 0.4% | 9.0% vs 58.2% | +7.145 vs +1.795 |
| `unused` (80.5%) | 0.0% vs 0.0% | 0.0% vs 0.0% | 0.0% vs 0.0% | +5.435 vs +9.155 |

Each game-selected mask reduced its own held-out EM more than each of its three random controls. Cube was sensitive to random mask placement: at the 3.1% size, its three control EM values ranged from 2.0% to 30.9%. The region sizes describe this checkpoint, sample and threshold. The original in-sample analysis found 1.2%–1.7% game-exclusive regions and used one random control per region.

The module composition reported for those original masks was 91.5% attention in the four-way intersection and 76.9% FFN in the language-only mask. Among attention parameters, Q+K shares were 64.0% (tiles), 53.4% (cube), 42.8% (mines) and 19.5% (language). These composition figures refer to the original masks.

- **Scaling-law language cost (upper bound; compare task-count steps only):** 2→3 tasks adds `+1.4%–1.7%`, 3→4 tasks adds `+1.5%–1.8%`.

## GradNorm Validation (Paused)

To test whether dynamic weighting could replace manual sweeps when adding future games, GradNorm was added to `pinwheel/sft.py` over the game streams (keeping language replay anchored at `0.1`).

- **Failure mode found in initial probe (`9b-quad-small-gradnorm`):** because Cube cross-entropy drops toward `~1e-3`, its loss ratio `L(t)/L(0) → 0` drives target gradient to ~0 and collapses `w_cube` to the 0.01 floor (Cube Strict dropped 98.5% → 92.2%), regardless of which layers the gradient norm is measured over. Furthermore, initializing `L(0)` from a step-0 EMA contaminated early weights with untrained losses.
- **Fix (`2a323ea`):** `--gradnorm_min_ratio 0.05`, `--gradnorm_min_w 0.1`, `L(0)` from the 20 raw post-warmup steps, and logging per-task gradient norms `g_i`.
- **Seed-0 validation (`9d-gn-b-s0`, `α=1.5, min_ratio=0.05, min_w=0.1`) vs manual `[1.0, 0.2, 0.2]` (`9b-quad-small-manual`), five evaluation sections:**
  - Cube: `98.50% → 98.20%` (`-0.30 ± 1.09 pp, p = 0.59`) — collapse fixed, no significant drop.
  - 2048 (1,200 games): score `31,197 → 32,939` (**`+1,742 ± 1,423, p = 0.016`**), reach 2048 `+0.92 ± 3.70 pp`, reach 4096 `+2.67 ± 3.13 pp`.
  - Minesweeper (1,000 games): `85.40% → 83.10%` (**`-2.30 ± 1.95 pp, p = 0.021` — failed**).
  - Language: `val_bpb` `1.1094 → 1.1082`, HellaSwag `29.50% → 28.66%` (−0.84 pp, paired 95% CI [−1.39, −0.28], McNemar p = 0.0037 across 10,042 items).
  - Trajectory: Minesweeper stayed pinned at `min_w = 0.1` from step 300 onward and Cube from step 1,500 onward (`w = [1.20, 0.10, 0.10]`).
- **Offline root-cause analysis & decision:** replaying the logged `L(t)` and unweighted gradient norms `u_i = g_i / w_i` revealed a structural mismatch for heterogeneous-entropy games (all three datasets are `≤ 1` epoch, so this is not overfitting):
  1. **Irreducible entropy mismatch + larger unweighted Minesweeper gradients:** 2048 retains `r ≈ 0.40` (Bayes floor `~0.21` at 890k) while deterministic Cube/Minesweeper drop to `r ≈ 0.001–0.03`, and Minesweeper's `u_i` is `1.5–1.7×` larger than 2048's. Its unconstrained equilibrium `w* ∝ r^α / u` sits at `0.106–0.117` even at `α = 1.0`, so `α = 1.0, min_w = 0.2` would still pin Minesweeper at the floor for ~90% of steps.
  2. **Late-stage rebound of solved tasks:** once Cube converges (`u_cube → 0.064`), `min_ratio = 0.05` holds its numerator up so `r^α / u` surges, pulling weight back toward an already-solved task (`w_cube → 0.50` at `α = 1.0`, `0.90` at `α = 0.5`, `1.01` at `α = 0`).
  3. **Implementation changes after the seed-0 run (tested on a fixed trajectory in a unit test):** in `pinwheel/sft.py` (`gradnorm_step`), targets are now normalized so `sum(target_g) == sum(g)` (fixing Jensen bias for `α > 1` that gave both 2048 and Cube `sign = -1` simultaneously and trapped Cube at `min_w`), updates use smooth `tanh(log(target_g / g))` instead of `sign`, and floor projection preserves `sum(w) == gn_sum` exactly.
  4. **Decision:** pause further GradNorm sweeps and continue using fixed `aux_weight = 0.2` for the measured three- and four-task recipes.

## 9e / 9f: Adding Minesweeper Incrementally (Closed)

Full multi-task training gets slower with every game, because each step still trains on a batch of every earlier game. All three runs below start from M2 and take 18,273 steps (wall time includes in-training evaluation):

| Run | Tasks | Hours |
|---|---|---|
| `7l-fresh-replay` | English + 2048 | 1.82 |
| `8b-tri-fresh-w0.2` | + Cube | 2.38 |
| `9c-quad-fresh` | + Minesweeper | 3.23 |

The cheaper route tested here starts from the existing three-task model and trains the new game with a small replay of the old ones.

- **Recipe (`9e-incremental-from-8b-s0`).**
  - Base `8b-tri-fresh-w0.2`.
  - Each step: 256 new Minesweeper decisions (weight 1), 32 replayed 2048 decisions (weight 1), 32 replayed Cube stages (weight 0.2), and `anneal-m2` English replay `8 × 1024` at λ = 0.1.
  - Full-parameter Muon + AdamW, peak lr 5e-4, 50 warmup steps, linear decay planned over 8,000 steps.
  - A one-hour wall-clock budget stopped it at step 7,283, before the lr reached zero: 1.86M Minesweeper decisions and 233k of each old game.
- **Continuation (`9f-continue-9e-s0`).** From 9e's weights with a fresh optimizer, the same streams and data order, and the lr decaying linearly from 9e's final 4.5e-5 to zero over 30 more minutes: 3,637 more steps (0.93M Minesweeper decisions, 116k of each old game), 10,920 in total.
- **Acceptance thresholds, fixed before the runs** (relative to 9c): Minesweeper ≥ 92.1%, Cube strict ≥ 99.5%, reach 2048 ≥ 88.17%, `val_bpb` ≤ 1.1377, HellaSwag ≥ 27.30%.

Paired against 9c on the same evaluation seeds (± is the 95% interval half-width):

| Benchmark | `9c-quad-fresh` | 9e (1 h) | 9f (1.5 h) | 9f − 9c |
|---|---|---|---|---|
| Minesweeper win rate (1,000 games) | 93.10% | 89.80% | 92.40% | −0.70 ± 1.31 pp |
| Cube strict (1,000 cubes) | 100.00% | 99.90% | 100.00% | 0 discordant pairs |
| 2048 mean score (1,200 games) | 54,437 | 48,066 | 49,154 | −5,283 ± 2,105 |
| Reach 2048 | 90.17% | 87.50% | 87.83% | −2.33 ± 2.56 pp |
| Reach 4096 | 55.33% | 45.25% | 46.42% | **−8.92 ± 3.97 pp** |
| Reach 8192 | 5.58% | 2.92% | 3.00% | −2.58 ± 1.64 pp |
| `val_bpb` | 1.1277 | 1.1439 | 1.1398 | +0.0121 |
| HellaSwag | 28.30% | 28.57% | 28.45% | +0.15 ± 0.58 pp |
| Thresholds met | — | 2 of 5 | 3 of 5 | |

- **Time.** On top of an existing 8b, 9e + 9f took 1.50 h of training, against 3.23 h for 9c from M2 (−54%).
- **The new game and the Cube were fine.** 9f's Minesweeper is within noise of 9c, and the Cube kept 1000/1000 with only 233k + 116k replayed stages.
- **2048's high end was not.** Against `8b-tri-fresh-w0.2`, the model before Minesweeper, 9f's reach-4096 rate fell **10.75 ± 4.04 pp**; the full 9c recipe costs 1.83 ± 4.06 pp. The model still plays 2048 but loses the long games that go past it.
- **Leakage.** 9f wrote no Minesweeper coordinates in its English continuations (9e: 0.05 per 1k tokens).
- **Decision.** The fixed small-replay route is closed, and later games ([stage 10](stage-10-othello.md)) keep training every task from M2. Only one replay recipe and one training seed were tested, so the least replay that keeps 2048's high end is still unknown.
