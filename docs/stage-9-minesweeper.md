# Stage 9: Playing 9×9 Minesweeper, 4-Task Coexistence & GradNorm (M9)

Goal: add a fourth, qualitatively different game (imperfect information + 2D local constraint deduction + exact probability guessing) to the same 50.7M model, verify 4-task regression, and evaluate dynamic GradNorm as a candidate automatic weighting recipe for adding future games.

## Setup

- **Engine & exact teacher (`pinwheel/mines.py`):** standard beginner **9×9, 10 mines**, fixed first click at center `e5` with its 3×3 neighborhood mine-free. Each step opens one unrevealed coordinate (`a1..i9`, 2 tokens; no flagging).
- **Tokenization:** aligned column header (`  123456789`) + 9 row-prefixed lines (`a:#########`, `#` hidden, `0–8` clues, no spaces between cells) — strictly **1 cell = 1 token** in `tok8192`, constant vertical stride of 12 tokens, ~127 prompt tokens, disjoint from 2048 and Rubik's Cube symbols.
- **Exact solver:** iterative single-cell rules (`single`), connected-component exact backtracking + global mine-count DP (`coupled`, capturing `1-2-1` and global count deductions), and exact minimum `P(mine)` selection (`guess`). Verified identical to brute-force enumeration across 2,983 endgames. On the 1,000 held-out eval seeds (`20,000,000+`), the exact teacher wins **95.3%** of games.

## 9a: Single-Task Upper Bound

`9a-mines-100k` (M2 + 100k games = 1.63M decisions, 1 epoch, 6,374 steps, 0.61 h):

- **Closed-loop win rate (1,000 games):** **92.8% ± 1.6 pp** (928/1000 vs 95.3% exact teacher; mean 70.4 / 71 cells revealed, mean 16.61 steps on wins).
- **Isolated per-tier accuracy (400 teacher games):** `single` **99.9%** safe (`n=6,386`), `coupled` **92.2%** safe (`n=256`, 87.9% exact teacher), `guess` **79.2%** exact minimum-probability cell (`n=48`), 0.0% invalid/repeat.
- **Forgetting:** `val_bpb` degrades to **4.981** (free English collapses into coordinate streams).

## 9c: Full 4-Task Coexistence (5-Way Standard Regression)

`9c-quad-fresh` trains from `M2` on 4.68M fresh 2048 decisions (bs 256, 18,273 steps) + 300k fresh cubes (`aux_bs 128`, `w = 0.2`) + 160k fresh Minesweeper games (`2.61M` decisions, `aux_bs 128`, ~0.90 epoch zero-repeat, `w = 0.2`) + `anneal-m2` replay (`8 × 1024`, `λ = 0.1`).

Evaluated with the standard 5-way regression suite (`scripts/regress.py`, all paired B − A with 95% CI):

| Benchmark | `9c-quad-fresh` (4-task) | Reference | Paired `B − A` (95% CI) |
|---|---|---|---|
| **Cube** (1,000 cubes) | **100.00%** Strict (1000/1000) | `8b-tri-fresh-w0.2` / `8b-cube8-200k` (100.00%) | **+0.00 ± 0.00 pp** (`p = 1`) |
| **Minesweeper** (1,000 games; teacher 95.3%) | **93.10%** (single 99.9% / coupled 93.4% / guess 81.2%) | `9a-mines-100k` (92.80%) | **+0.30 ± 1.09 pp** (`p = 0.59`) |
| **2048** (1,200 paired games; dev agree 90.0%) | Mean **54,437** / 2048 **90.17%** / 4096 **55.33%** / 8192 **5.58%** | vs `7l-fresh-replay` (53,601 / 91.00% / 54.33% / 4.58%) | score `+836 ± 2,109 (p = 0.44)`, 2048 `-0.83 ± 2.34 pp (p = 0.49)`, 4096 `+1.00 ± 3.90 pp (p = 0.62)` |
| **2048** (same 1,200 games) | Same | vs `8b-tri-fresh-w0.2` (55,234 / 92.25% / 57.17% / 4.75%) | score `-798 ± 2,138 (p = 0.46)`, 2048 `-2.08 ± 2.16 pp (p = 0.059)`, 4096 `-1.83 ± 4.06 pp (p = 0.38)` |
| **Language** | `val_bpb` **1.1277** / HellaSwag **28.30%** | 1→2→3 tasks: `1.014 → 1.117 → 1.1220` / HellaSwag `30.9 → 28.7 → 28.24%` | `+0.0057` BPB vs 3-task; HellaSwag flat |
| **4-way leakage** (`move_leak.py --cube --mines`) | moves 1.14 / cube faces 7.48 / `#` 0.09 per 1k tok | M2 base: 1.40 / 6.87 / 0.12 | Zero leakage, fluent English |

Every regression check passed with no statistically significant degradation.

## Controlled Capacity & Pruning Analysis (`scripts/capacity_map4.py`)

Using per-example first-order Taylor/Fisher sensitivity (`--fisher_batch 1`, 90% energy masks over the 45.5M block parameters), every pruned region is evaluated **next to a same-size random mask** on teacher-forced exact match (base EM: 2048 `89.1%`, Cube `100.0%`, Mines `99.2%`):

| Zeroed region (% of block params) | 2048 EM (vs random) | Cube EM (vs random) | Mines EM (vs random) | Lang Δloss (vs random) |
|---|---|---|---|---|
| `tiles_only` (1.7%) | **73.8%** vs 87.5% (**−13.7 pp**) | 30.5% vs 30.9% | 100.0% vs 98.8% | `+0.091` vs `+0.629` |
| `cube_only` (1.4%) | 88.3% vs 87.9% | **9.8%** vs 31.2% (**−21.4 pp**) | 99.6% vs 99.2% | `+0.064` vs `+0.600` |
| `mines_only` (1.2%) | 88.3% vs 87.9% | 96.5% vs 59.4% | **88.3%** vs 99.2% (**−10.9 pp**) | `+0.057` vs `+0.528` |
| `lang_only` (7.0%) | 0.0% vs 5.1% | 0.0% vs 0.0% | 1.2% vs 9.8% | **`+6.840`** vs `+2.569` |
| `unused` (82.2%) | 0.0% vs 0.0% | 0.0% vs 0.0% | 0.0% vs 0.0% | `+5.470` vs `+8.986` |

- **Takeaway:** only regions significantly worse than a same-size random control indicate task-specific specialization. Each game exhibits a small (1.2%–1.7%) target-specific parameter region; meanwhile `lang_only` hurts all four tasks (language acts as shared scaffolding), and the 82% tail cannot be zeroed without total collapse.
- **Module composition of the 90% masks** (vs natural block parameter baseline of **27.0% Attention / 73.0% FFN**): `shared_all4` (1.1%) is 91.5% Attention (+ 2.8% Norm); `lang_only` is 76.9% FFN; the three game-exclusive masks are enriched in Attention (`tiles_only` 62.3%, `mines_only` 42.3%, `cube_only` 38.4%). Within each exclusive mask's Attention parameters (natural Q+K : V+O = 50 : 50), Q+K share ranks `tiles_only` 64.0% > `cube_only` 53.4% > `mines_only` 42.8% > `lang_only` 19.5%.
- **Scaling-law language cost (upper bound; compare task-count steps only):** 2→3 tasks adds `+1.4%–1.7%`, 3→4 tasks adds `+1.5%–1.8%`.

## GradNorm Validation (Paused)

To test whether dynamic weighting could replace manual sweeps when adding future games, GradNorm was added to `pinwheel/sft.py` over the game streams (keeping language replay anchored at `0.1`).

- **Failure mode found in initial probe (`9b-quad-small-gradnorm`):** because Cube cross-entropy drops toward `~1e-3`, its loss ratio `L(t)/L(0) → 0` drives target gradient to ~0 and collapses `w_cube` to the 0.01 floor (Cube Strict dropped 98.5% → 92.2%), regardless of which layers the gradient norm is measured over. Furthermore, initializing `L(0)` from a step-0 EMA contaminated early weights with untrained losses.
- **Fix (`2a323ea`):** `--gradnorm_min_ratio 0.05`, `--gradnorm_min_w 0.1`, `L(0)` from the 20 raw post-warmup steps, and logging per-task gradient norms `g_i`.
- **Seed-0 validation (`9d-gn-b-s0`, `α=1.5, min_ratio=0.05, min_w=0.1`) vs manual `[1.0, 0.2, 0.2]` (`9b-quad-small-manual`), full 5-way regression (95% CI):**
  - Cube: `98.50% → 98.20%` (`-0.30 ± 1.09 pp, p = 0.59`) — collapse fixed, no significant drop.
  - 2048 (1,200 games): score `31,197 → 32,939` (**`+1,742 ± 1,423, p = 0.016`**), reach 2048 `+0.92 ± 3.70 pp`, reach 4096 `+2.67 ± 3.13 pp`.
  - Minesweeper (1,000 games): `85.40% → 83.10%` (**`-2.30 ± 1.95 pp, p = 0.021` — failed**).
  - Language: `val_bpb` `1.1094 → 1.1082`, HellaSwag `29.50% → 28.66%`, zero leakage.
  - Trajectory: Minesweeper stayed pinned at `min_w = 0.1` from step 300 onward and Cube from step 1,500 onward (`w = [1.20, 0.10, 0.10]`).
- **Offline root-cause analysis & decision:** replaying the logged `L(t)` and unweighted gradient norms `u_i = g_i / w_i` revealed a structural mismatch for heterogeneous-entropy games (all three datasets are `≤ 1` epoch, so this is not overfitting):
  1. **Irreducible entropy mismatch + larger unweighted Minesweeper gradients:** 2048 retains `r ≈ 0.40` (Bayes floor `~0.21` at 890k) while deterministic Cube/Minesweeper drop to `r ≈ 0.001–0.03`, and Minesweeper's `u_i` is `1.5–1.7×` larger than 2048's. Its unconstrained equilibrium `w* ∝ r^α / u` sits at `0.106–0.117` even at `α = 1.0`, so `α = 1.0, min_w = 0.2` would still pin Minesweeper at the floor for ~90% of steps.
  2. **Late-stage rebound of solved tasks:** once Cube converges (`u_cube → 0.064`), `min_ratio = 0.05` holds its numerator up so `r^α / u` surges, pulling weight back toward an already-solved task (`w_cube → 0.50` at `α = 1.0`, `0.90` at `α = 0.5`, `1.01` at `α = 0`).
  3. **Implementation bugs fixed and kept for future use:** in `pinwheel/sft.py` (`gradnorm_step`), targets are now normalized so `sum(target_g) == sum(g)` (fixing Jensen bias for `α > 1` that gave both 2048 and Cube `sign = -1` simultaneously and trapped Cube at `min_w`), updates use smooth `tanh(log(target_g / g))` instead of `sign`, and floor projection preserves `sum(w) == gn_sum` exactly.
  4. **Decision:** pause further GradNorm sweeps and continue using fixed `aux_weight = 0.2` (which passed both 3-task and 4-task full regression cleanly).
