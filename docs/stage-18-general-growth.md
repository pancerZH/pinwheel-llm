# Stage 18: Toward One General Growth Method Across Games and Rule Directions

Goal: unify the zero-formula 1-bit Othello/Minesweeper growth of stage 16c ([stage-16-adaptive-growth.md](stage-16-adaptive-growth.md)) and the Game of Life surprise-driven growth of stage 17 ([stage-17-game-of-life.md](stage-17-game-of-life.md)) into a single method that works across games and across all rule directions (subtraction, addition, mixed subtract+add, and full swap), without peeking at the old rule's legality formula or relying on hand-tuned thresholds.

Every stage's predictions were registered in the plan before running. The short version:

- **18a — Automatic site and block selection on Game of Life (`scripts/life_where.py`).**
  - Applying stage 16c's leak-free 5-fold out-of-fold trial-and-error across all 10 blocks × 2 token sites (`input` cell token vs `answer` position) automatically selects answer positions in blocks 7–9 on all five Life rules, identically across two independent 2000-board seeds.
  - One-step accuracy and 40-generation rollouts match or exceed stage 17b's hand-picked block 8 / `c = 4` on every rule (`Day & Night` reaches **97.9% / 98.1%** one-step and **71.6% / 76.0%** 40-gen rollout with 20 neurons vs 17b's 24).
- **18b — Othello addition rules expose the "fallback vs rule" trap (`scripts/grow_16c2.py`, `scripts/add_eval.py`).**
  - Adding moves (`adj`: any empty square adjacent to an opponent disc) or swapping all moves (`anti`: only non-flipping adjacent squares) via enabling writes (`+c·u`) solves pass positions (`0.973` on `adj`, `0.799` on `anti`).
  - Splitting ordinary-board move changes into **new move (`old → new`)** vs **swap among old moves (`old → old`)** shows that 18b's low-change `--stable` configuration (`F`) avoided side effects only by never playing new moves (`0–0.2%`), and even unconstrained enabling (`E`/`G`, `~3.7%`) learned a **pass-board fallback** rather than the rule itself.
- **18c — Unified bidirectional surprise, curiosity probing, and choice verification (`scripts/grow_18c.py`, `scripts/unit_write.py`, `scripts/adj_best.py`).**
  - Replaces 18b's hardcoded sign order (`--signs`), old-rule label peeking, and `--stable` patch with one jointly trained signed SwiGLU unit (`f = f_+ - f_-`) and independent OOF `(c_neg, c_pos)`.
  - Adding **curiosity probing** on ordinary passing boards (v3) turns the pass-board fallback into the context-free rule itself: across 3 independent `adj` slices, held-out pass rate is **0.973 / 0.980 / 0.987**, the ordinary-over-pass write ratio on new cells jumps from `0.19–0.25` (fallback) to **0.99–1.02** (bootstrap 95% CIs all include 1.0), and a depth-6 alpha-beta choice test (`scripts/adj_best.py`) confirms the model plays new moves **35–41%** where a new move is best vs **7.5–9.5%** where an old move is best (matching the true-label L4 oracle's `25–42%` vs `3.6–6.4%`).
  - Probing on the base's own bus reading (`--probe_by bus`) eliminates false positive probes on tactically bad-but-legal moves (X-squares), lifting `three60` from `0.758` to `0.795`, while `--retry 0` falsifies the retry-dilution hypothesis (`0.759 / 0.762`).
- **18d — Zero-old-rule unsupervised bus + decoupled 2×2 Belief × Verdict growth (`scripts/grow_18d.py`).**
  - Removes the last old-rule dependency (`G.favoured`) and hand-coded thresholds (`p_thresh`, `--bus_block`): 1-D two-means on normal-game base `log P(cell)` extracts `u[b]` (`cos 0.980–0.985` on Othello, `0.909–0.936` on Minesweeper), and `argmax_b Fisher_2means(r_b)` automatically selects the base legality bus block (`b4` on Othello with `0.055%` FP; `b3` on Minesweeper with `0.0%` FP).
  - Sorting every queried empty cell into the 2×2 `(base_legal, referee_ok)` confusion matrix (`CL / NS / PS / CI`) trains `f_-` and `f_+` independently with 1:1 class balance and strong `[0, 1]` bounds, eliminating both the `f_+`/`f_-` cancellation bug on `three` and `f_+` bleed onto rejected old moves on `two_adj`.
  - Headline 18d results (zero `G.favoured`, zero hand-coded thresholds, bit-exact reversible):
    - `two`: **0.955** at **19n** (`c_pos = 0`, auto-skipped positive half, text KL `4.44e-4`).
    - `three60` (3 slices: `0 / 60 / 120`, 60g): **0.831** (`0.820 / 0.824 / 0.850`, all 3/3 pick `b3`, 19n, `c = (4.0, 0)`, `PS = 0`; 2-vs-3 line write margin doubled from `1.51` to `2.98`).
    - `two_adj` (3 slices, pure 30g ordinary, zero pass boards): ordinary **0.964** (`0.972 / 0.961 / 0.960`) / pass **0.801** (`0.820 / 0.763 / 0.820`); `c_pos = 1.0` survives naturally on 3/3 slices without injected pass boards.
    - `two_adj-pf` (3 slices, 30g + pass boards): ordinary **0.971** (`0.974 / 0.967 / 0.971`) / pass **0.927** (`0.910 / 0.943 / 0.927`, 22–36n); every slice beats E6 (`0.920 / 0.880`) and the L4 true-label oracle (`0.955`).
    - `adj`: pass **0.973**, ordinary/pass write ratio **0.99 [0.95, 1.03]**, `adj_best` (`30.6%` vs `5.5%`, between L4 oracle `c = 1` and `c = 1.5`), text KL **2.05e-4** (though ordinary `swap_old` is `10.7%` vs 18c v3b's `8.5%`).
    - `anti`: ordinary **0.745** (below 18c v2's `0.779` / 18b B's `0.799`), pass **0.850** (`+10.3 pp` over 18c v3b), text KL **2.95e-4**.
    - Minesweeper `nb3` (`boom` referee, cell-only): **legal 0.819 / legal_safe 0.778** at 19n (auto-picked `b_bus = 3`, beating 16c-1 cell-only `0.749` which used `G.favoured`; below 16c-2's `0.834` which adds row-label non-cell discovery).

---

## 18a — Where to Write on Game of Life (`scripts/life_where.py`)

Stage 17b grew SwiGLU units on the Game of Life model (`17a-life-bidir-1m-replay`) at a hand-picked location: answer positions of block 8, with fixed write strength `c = 4`. Stage 18a removes both choices by applying stage 16c's out-of-fold selection:

- **Candidates:** all 10 blocks × 2 token sites (`input` cell token in the prompt, and `answer` position predicting that cell), over `c ∈ {1, 1.5, 2, 3, 4, 6, 8}`.
- **Selection:** round-0 units fitted on 4 folds of 2000 observed boards and scored on the 5th fold by whole-board pass rate (tie-breakers: cells wrong, then smaller `c`). Top 2 `(site, block)` finalists run 17b's full multi-round growth out of fold; winner refits on all 2000 boards via `scripts/life_grow.py`.

Results across 5 rules and 2 independent 2000-board seeds (every rule picked the **exact same `(site, block, c)`** on both seeds):

| Rule | Auto winner (`site`, `block`, `c`) | Neurons (17b) | 1-step exact s0 / s1 (17b s0 / s1) | 40-gen rollout s0 / s1 (17b s0 / s1) |
|---|---|---|---|---|
| Day & Night (`B3678/S34678`) | `answer`, b9, `c=2` | **20** (24) | **0.9790 / 0.9810** (0.9734 / 0.9722) | **0.716 / 0.760** (0.710 / 0.714) |
| HighLife (`B36/S23`) | `answer`, b8, `c=6` | 4 (4) | **0.9910 / 0.9936** (0.9900 / 0.9902) | **0.862 / 0.864** (0.830 / 0.834) |
| `B37/S23` | `answer`, b7, `c=8` | 4 (4) | **0.9982 / 0.9986** (0.9952 / 0.9932) | **0.982 / 0.964** (0.934 / 0.904) |
| Life without death (`B3/S0–8`) | `answer`, b7, `c=6` | 4 (4) | **1.0000 / 1.0000** (1.0000 / 1.0000) | **1.000 / 1.000** (1.000 / 1.000) |
| `B3/S2` | `answer`, b8, `c=2` | 4 (4) | **1.0000 / 1.0000** (0.9998 / 1.0000) | **1.000 / 1.000** (0.998 / 1.000) |

- **Cliff reproduced without hooks.** On HighLife, answer blocks 0–6 all remain at the base rate (81.1%) while blocks 7–9 jump to 99.1%, automatically rediscovering stage 17b's hook finding that writes before layer 7 are overwritten. Input-cell positions never reach the top two (`+0.0` to `+2.4 pp`).
- **Off-target:** text KL is `1.5e-4` to `3.4e-4`, matching 17b.

---

## 18b — Othello Addition Rules and the "Fallback vs Rule" Trap

Stage 18b tested stage 16c's growth (`scripts/grow_16c2.py`) on Othello rules that **add** moves forbidden under the standard rule (`scripts/plant_games.py` `NEW_LEGAL`):

- **`adj`:** every empty square adjacent to an opponent disc is legal (flipping or not). All standard legal moves remain legal; positions with no standard move ("pass positions", generated by `scripts/othello_pass_items.py`) now have legal moves.
- **`anti`:** only non-flipping adjacent empty squares are legal (every standard move is forbidden — a full swap).
- **Round-0 backtracking (`--retry K`):** when the referee rejects the model's greedy move, the player takes it back and tries its next highest-probability moves up to `K` times until one passes. Without `--retry`, `anti` has zero surviving base moves and cannot start.

Scored by `scripts/add_eval.py` on 300 held-out pass positions and 1000 held-out ordinary positions (base `11d`: `adj` pass `0.323`, `anti` ordinary `0.000`). Key slice-0 findings:

| Config (`18b`) | `adj` pass | Ordinary `old → new` | Ordinary `old → old` (true perturbation) | `adj` text KL |
|---|---|---|---|---|
| Oracle ceiling (true labels along `u` at L4, `c=1`) | 0.990 | 14.7% | 9.0% | — |
| `A` (16c veto-only) | 0.920 | 20% | 14–21% | 9.3e-4 |
| `E` (enable-only, `b2` 19n `c=1`) | 0.970 | 3.8% | 6.5% | 2.4e-4 |
| `G` (enable-first, no `--stable`) | 0.973 | 3.7% | 10.6% | 4.4e-4 |
| `F` (enable-first + `--stable`) | 0.897 | **0–0.2%** | 7.0–8.9% | 2.1–2.3e-4 |

- **Enable-first beats veto-first** in both pass rate and text KL (`2.1–4.4e-4` vs `9.3e-4–6.9e-3`), and on `anti` (861/1000 solvable), `anti-B` reaches `0.799` (`KL 6.9e-3`) and `anti-F` reaches `0.766` (vs L4 oracle `0.822`).
- **Diagnostic correction (splitting ordinary move changes):** treating all ordinary-board move changes as "side effects" was misleading, because under `adj` a new move is legal and may be better than any old move. Splitting changes into `old → new` (using the new rule) vs `old → old` (swapping among old moves) exposed two facts:
  1. `F`'s apparent "lowest side effects" came entirely from **never playing new moves (`0–0.2%`)**; its `old → old` perturbation matched `E` and stayed within the oracle's 9.0%.
  2. Even `E`/`G` played new moves on only `~3.7%` of ordinary boards vs `14.7%` for the L4 oracle: pass-board pass rate cannot distinguish learning the **rule itself** from learning a **pass-board fallback** ("only lift adjacent squares when no standard move exists").

---

## 18c — Unified Signed Growth, Curiosity Probing, and Choice Verification

Stage 18c (`scripts/grow_18c.py`) removed 18b's hardcoded sign phases (`--signs`), old-rule peeking in labels (`--keep_normal`), and post-hoc `--stable` scoring, replacing them with one jointly trained signed SwiGLU unit (`f = f_+ - f_-`) selected by 5-fold whole-game OOF pass rate (`gi % 5` stratified folds). It progressed through three iterations and a verification wrap-up:

1. **v1 (`7d2ab38`) — Single symmetric signed unit + minimal-intervention anchor loss:**
   - `adj` across 3 slices automatically picked single-unit `b2` (19n), pass **0.953 / 0.977 / 0.987** (mean `0.972`), text KL `2.34e-4`; `two` `0.953`.
   - However, `anti` dropped to `0.723` (symmetric `c` could not pair heavy veto `-3·u` with gentle enable `+1·u`), `three60` dropped to `0.744`, and `scripts/unit_write.py` confirmed v1 was still a **fallback**: on `adj`, the write along `u` on new cells in ordinary boards was only **0.19–0.24×** its write in pass boards (v2: `0.25×`; 18b `E`: `0.20×`), because the anchor minimal-intervention loss penalized all empty cells on ordinary boards.
2. **v2 (`a324c66`) — Asymmetric `(c_neg, c_pos)` + greedy-only dead-end negatives:**
   - Independent OOF `(c_neg, c_pos)` with automatic zero-half pruning lifted `anti` by **+5.6 pp** to `0.779` (`c_neg=3.0, c_pos=0.5`, KL `2.77e-4` — 25× cleaner than 18b `B`) and `three60` to `0.774`.
3. **v3 (`8667d48`) — Ordinary-board curiosity probing + mixed-rule spectrum (`two_adj`, `three_adj`):**
   - On passing ordinary boards, probing up to `K_cur = 4` empty cells that the base considers impossible breaks the fallback shortcut:
     - **Context-free rule confirmed across 3 `adj` slices (`scripts/unit_write.py`):** `v3-adj` hits pass **0.973 / 0.980 / 0.987**, ordinary `old → new` **19–23%**, text KL **2.06e-4**, and ordinary/pass new-cell write ratio **1.02 / 0.99 / 1.00** (all 95% bootstrap CIs include 1.0).
     - **Idea ① choice verification (`scripts/adj_best.py`):** a depth-6 alpha-beta search under `adj` itself (requiring depth 5 and depth 6 to agree with margin `≥ 20`) labelled 804 held-out `new-best` and 440 `old-best` positions from 4000 unseen boards:

       | Model | `new-best` (`n=804`): plays new / hits searched best | `old-best` (`n=440`): plays new / hits searched best |
       |---|---|---|
       | Base `11d` | 0.0% / 0.0% | 0.0% / 31.6% |
       | Fallbacks (18b `E`/`F`/`G`, 18c v1/v2) | 0.2–13.4% / 0.0–5.6% | 0.0–3.4% / 30.9–32.7% |
       | True-label L4 oracle (`c = 1 / 1.5`) | 25.1–42.4% / 6.8–15.3% | 3.6–6.4% / 31.8–33.6% |
       | **18c v3 (3 slices) / v3b** | **35.0–41.0% / 11.8–16.9%** | **7.5–9.5% / 31.1–32.7%** |
       | **18d (`18d-adj-s0`)** | **30.6% / 10.2%** | **5.5% / 32.0%** |

       v3 and 18d play new moves **4.3–5.6×** more often where a new move is actually best while preserving base choice accuracy (`31–33%`) where an old move is best: the grown circuit adds options to the base's valuation rather than biasing toward new squares.
     - **Mixed rules (`two_adj`, `three_adj`):** pure 30 ordinary games lift `two_adj` from `0.300 → 0.911` (pass `0.830`) and `three_adj` from `0.079 → 0.854` (pass `0.900`), matching the L4 true-label oracle's new/old move split (`45–57%` / `25–38%` old moves).
4. **18c wrap-up (`75058f0`, `99b9c73`) — `--probe_by bus` and three open mysteries:**
   - v3's `p_base < 1e-3` probe confused low tactical preference (legal X-squares) with illegality (`78/1033` false positives on `two`, `10/390` on `three60`). Switching to `--probe_by bus` (1-D two-means on block 3's bus reading) dropped false-positive probes on old legal moves to **0**, cut `adj` `ordinary-kept` lift from `+0.55` to `+0.19` (`swap_old` `8.5%`), and lifted `three60` from `0.758` to **`0.795`**.
   - Three gaps remained at the end of 18c:
     1. Base bus `u` still used `G.favoured`, and `--bus_block 3` was picked by hand.
     2. `--retry 0` falsified retry dilution on `three60` (`0.759` / `0.762` with bus, below `0.795`), leaving the ~6 pp gap to 16c-3 (`0.861 ± 0.012`) unexplained.
     3. On `two_adj` with `--probe_by bus` and no pass boards, OOF pruned `c_pos = 0` (`pass 0.743`, `ordinary 0.947`); adding pass boards (`E6`) restored `c_pos = 0.5` (`pass 0.880`), but ordinary dropped `-2.7 pp` (`0.920`) and OOF barely preferred `c_pos = 0.5` (`0.927` vs `0.925`).

---

## 18d — Zero-Old-Rule Unsupervised Bus and 2×2 Belief × Verdict Decoupling

Before changing any architecture, mechanistic autopsies of 18c's checkpoints (`v3b-three60-s0`, `v3b-two_adj-s0`, `v3b-two_adj-pf-s0`) pinpointed the exact cause of both remaining mysteries:

1. **Why `v3b-three60` stalled at `0.795` (feedback skew × coupled cancellation):**
   - Measuring each half's write along `u` by line count on `v3b-three60-s0` (`c_neg = 2.0, c_pos = 2.0`, `M = 1`) showed: `1-line (-0.50, -2.13)`, `2-line (+0.26, -1.96)`, **`3-line (+1.65, -1.83)`**, `4+-line (+1.84, -1.67)`.
   - Because `three` has only 5.8% passing anchor boards and `f = f_+ - f_-` is invariant to shifting both halves together, `f_-` took the linear shortcut of vetoing **all** old legal moves (including 3-line at `-1.83`), forcing `f_+` to cancel it out (`+1.65`). That cancellation locked `c_neg` at `2.0` (larger `c_neg` killed 3-line moves) and compressed the 2-vs-3 margin to `1.51`.
2. **Why `v3b-two_adj` pruned `c_pos = 0`:**
   - Without pinning `f_+ = 0` on all base-legal cells (including rejected 1-line moves), `f_+` bled onto 1-line cells, costing ordinary boards `-2.7 pp` in E6 and wiping out its OOF gain on pass boards.

### Method (`scripts/grow_18d.py`, tested by `tests/test_grow_18d.py`)

1. **Unsupervised base bus & auto-selected `b_bus` (`discover_base_bus`):**
   - Calibrated strictly on normal base-game boards (`fit_games`, zero `G.favoured`, zero hand-coded thresholds): 1-D two-means on base `log P(cell)` over empty cells yields `hi_lp` vs `lo_lp`, giving `u[b] = mean(R[b][hi_lp]) - mean(R[b][lo_lp])`. Cosine with `u_oracle` is **0.980–0.985** on Othello (blocks 2–5) and **0.909–0.936** on Minesweeper (blocks 2–6).
   - Across all layers `1..n_layer-2`, `b_bus = argmax_b Fisher_2means(r_b)` automatically picks **`b4`** on Othello (`F = 10.48`, `FP = 3/5441 = 0.055%` on ordinary boards and `FP = 0`, recall `92.3%` on unseen pass boards) and **`b3`** on Minesweeper (`F = 13.83`, `FP = 0/3172 = 0.0%`).
2. **2×2 Belief × Verdict decoupling (`build_2x2_experience`):**
   - Every queried empty cell `(i, c)` with 1-bit referee verdict `ok ∈ {0, 1}` lands in one quadrant:
     - `CL` (`base_legal & ok`): Confirmed Legal → `f_- = 0`, `f_+ = 0`
     - `NS` (`base_legal & ~ok`): Negative Surprise → `f_- ≥ 1` (greedy failures 50% per-board weight), `f_+ = 0`
     - `PS` (`~base_legal & ok`): Positive Surprise → `f_+ ≥ 1`, `f_- = 0`
     - `CI` (`~base_legal & ~ok`): Confirmed Illegal → `f_+ = 0` (`f_-` unconstrained so subtraction focuses 100% on `NS` vs `CL`)
   - High-confidence base-legal cells (`r ≥ μ_hi` on passing boards) provide zero-query `f_+ = 0` anchors.
   - `f_-` and `f_+` are fitted **independently** with 1:1 class-balanced loss and strong `[0, 1]` bounds (`lam_range = 4.0`). When `PS = 0` (pure subtraction) or `NS = 0` (pure addition), the inactive half is skipped automatically (0 neurons). Outer 5-fold whole-game OOF pass rate selects block, independent nonlinearities `(M_neg, M_pos) ∈ {1, 8}²`, and `(c_neg, c_pos)`.

### Single-Slice Full Suite (`e1cbe89`, `blocks = all`)

| Rule | Auto `b_bus` | 2×2 R0 (`CL/NS/PS/CI`) | Winner unit & neurons | Held-out score (vs 18c v3b / E6) | Text KL (Mines / Cube lost) |
|---|---|---|---|---|---|
| `two` (30g s0) | `b4` | `1010 / 2895 / 0 / 1524` | `b3`, `neg-nl8`, **19n** `(3.0, 0)` | **0.955** (0.941, 36n) | 4.44e-4 (0 / 0) |
| `three60` (60g s0) | `b4` | `956 / 15199 / 0 / 4803` | `b3`, `neg-nl8`, **19n** `(4.0, 0)` | **0.820** (0.795, 8n) | 6.03e-4 (0 / 0) |
| `adj` (10g+pass s0) | `b4` | `430 / 13 / 513 / 1487` | `b2`, `both-p1-n8`, **22n** `(1.0, 1.5)` | pass **0.973**, ratio **0.99 [0.95, 1.03]**, `new 17.6%`, `swap_old 10.7%` | **2.05e-4** (0 / 0) |
| `two_adj` (30g s0, no pass) | `b4` | `1022 / 2762 / 292 / 879` | `b3`, `both-p8-n8`, **36n** `(4.0, 1.0)` | ord **0.972** / pass **0.820** (0.947 / 0.743, `c_pos=0`) | — |
| `two_adj-pf` (30g+pass s0) | `b4` | `1125 / 2777 / 588 / 1476` | `b3`, `both-p1-n8`, **22n** `(6.0, 1.5)` | ord **0.974** / pass **0.910** (0.920 / 0.880, 36n) | 8.84e-4 (0 / 0) |
| `anti` (30g s0) | `b4` | `196 / 9168 / 491 / 930` | `b3`, `both-p8-n8`, **36n** `(3.0, 1.5)` | ord 0.745 / pass **0.850** (0.757 / 0.747) | 2.95e-4 (0 / 0) |
| Mines `nb3` (50g, `boom`) | **`b3`** | `713 / 1519 / 0 / 1874` | `b2`, `neg-nl8`, **19n** `(6.0, 0)` | legal **0.819** / **legal_safe 0.778** (16c-1 cell-only: 0.749) | — |

- **Bit-exact reversibility:** setting `units = []` restores base weights with `max |ΔW| = 0.0`.

### Multi-Slice Confirmation (`three60`, `two_adj`, `two_adj-pf`, `blocks = 2,3`)

To verify that the single-slice gains on `three60` (`0.820` vs `0.795`) and both `two_adj` settings (`0.972 / 0.820` and `0.974 / 0.910`) hold across independent game slices (with `discover_base_bus` still scanning all layers `1..8`, commit `ab34726`):

| Rule (3 independent slices) | Slice `s0` | Slice `s1` (`s60`) | Slice `s2` (`s120`) | **3-slice mean** | Winner config across slices |
|---|---|---|---|---|---|
| `three60` (60g) | 0.820 | 0.824 | **0.850** | **0.831** (vs 18c v3b 0.795) | 3/3 `b3`, `neg-nl8`, **19n**, `(4.0, 0)`, `PS = 0` |
| `two_adj` (30g, no pass) — ord / pass | 0.972 / 0.820 | 0.961 / 0.763 | 0.960 / 0.820 | **0.964 / 0.801** (vs v3b 0.947 / 0.743) | 3/3 `b3`, 36n, **`c_pos = 1.0` survives on 3/3** |
| `two_adj-pf` (30g + pass) — ord / pass | 0.974 / 0.910 | 0.967 / **0.943** | 0.971 / 0.927 | **0.971 / 0.927** (vs E6 0.920 / 0.880) | 3/3 `b3`, 22–36n, `c_neg = 4–6`, `c_pos = 1.5–2.0` |

Every slice on all three settings confirms the single-slice result:
- `three60` reaches **0.831** mean (`0.820–0.850`) with identical 19-neuron `b3` `(4.0, 0)` units and zero positive-surprise false positives on 3/3 slices (lifting `+3.6 pp` over 18c v3b's `0.795`, and approaching 16c-3's `0.861 ± 0.012` without `G.favoured` or second-unit stacking).
- `two_adj` without pass boards preserves `c_pos = 1.0` on **3/3 slices** (**0.964** ordinary / **0.801** pass), while adding pass-board feedback coverage (`two_adj-pf`) adds a further **+12.6 pp** on pass boards (**0.971** ordinary / **0.927** pass, **+5.1 / +4.7 pp** over E6, with all 3 slices exceeding the L4 true-label oracle's `0.955` on ordinary boards). Both disentangling `f_+` bleed and providing pass-board coverage matter.

### Mechanistic Autopsy: Separating Feedback Limitations from Structural Limitations

Post-hoc write autopsies on 18d's checkpoints clarify both why it succeeded and where its remaining limits come from:

- **Eliminated cancellation (`three60`):** `18d-three60-s0` writes `pos = +0.000` everywhere and `neg = -4.48 / -3.40 / -0.41 / +0.10` on `1 / 2 / 3 / 4+` lines — doubling the 2-vs-3 margin (`1.51 → 2.98`). The remaining ~3–4 pp gap to 16c-3 (`0.849–0.861`) splits into a **structural limit** (single unit on `b3` with 2/3-line spread `std = 1.45 / 1.00` vs 16c-3's optional second unit) and a **feedback-distribution skew** (`NS` contains far more 1-line cells than 2-line cells, spending gradient pushing 1-line down to `-4.48`).
- **Eliminated bleed (`two_adj`):** `18d-two_adj-pf-s0` writes `1-line = -6.15 (pos +0.13, neg -6.28)`, `2+-line = -0.46 (pos -0.01)`, `adj_new = +1.21 (pos +1.46, neg -0.21)`, and `non_adj = +0.02`. Removing `f_+` bleed into `NS` lets `c_pos = 1.0` survive across 3/3 pure-ordinary slices (`0.964 / 0.801`), while pass-board feedback coverage still accounts for the remaining `+12.6 pp` pass gain (`0.801 → 0.927`).
- **Residual feedback-boundary noise (`adj` and `anti`) and text KL tradeoff:**
  - On `adj`, 13 late-game pass-board illegal cells fell slightly above `thr_bus` (`NS = 13`), triggering a `c_neg = 1.0` half alongside `c_pos = 1.5` (`ordinary-kept = +0.304`, `ordinary-illegal = +0.092`), increasing `swap_old` to `10.7%` (vs `8.5%` in 18c v3b); on `adj_best`, `30.6% / 5.5%` sits cleanly between L4 oracle `c = 1` (`25.1 / 3.6`) and `c = 1.5` (`42.4 / 6.4`), on par with v3b (`40.7 / 9.5`).
  - On `anti`, 196 `adj_nonflip` cells fell above `thr_bus` into `CL` (pushed to `f_+ = 0`), and `14.7%` of ordinary boards still pick a high-value old move against `-3.1·u` (ordinary `0.745` vs 18c v2's `0.779` and 18b B's `0.799`, trading off against lower text KL `2.95e-4`).
  - Nonlinear 18d units with larger `c_neg` (`3–6`) raise text KL slightly (`4.4–8.8e-4` vs `~2.5e-4` in 18c v3b), with `Δbpb ≤ +0.0003` and 0 answers lost on Minesweeper and Rubik's Cube.

## Limits & What Stage 18 Leaves Open

- **Single-unit, single-site scope in `grow_18d.py`:** `grow_18d.py` currently grows one cell-site unit per rule (`n_layer` fixed at 10) and does not yet include 16c-2's non-cell bottleneck discovery (Minesweeper row labels, which lifted `nb3` from `~0.75` to `0.834` in 16c-2) or 16c-3's multi-unit stacking.
- **Discrete-grid bus structure:** `discover_base_bus` extracts one shared scalar bus `u[b]` per cell token. Generalizing to multi-action single-token decision spaces (e.g., 4-direction agents) requires extending `u` from one scalar cell bus to per-action logit/activation buses.
- **Negative-task enumeration for quiet gating:** cross-task zero collateral damage still relies on negative prompts from the other coexisting tasks (`text`, `mines`, `tiles`, `cube8`) to construct the quiet channel mask `w_m`.
