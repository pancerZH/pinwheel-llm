# Stage 10: 8×8 Othello & 5-Task Coexistence (M10)

Goal: add Othello as the fifth task. It is the first two-player game in the project, so people can play against the model. The stage first explores the recipe on single-task runs, then integrates Othello once into the four-task model (English + 2048 + Cube + Minesweeper). Before that run, we fixed a rule for choosing the final checkpoint.

## Setup

- **Engine and teacher (`pinwheel/othello.py`, `pinwheel/othello_core.c`).**
  - The engine is a C 64-bit bitboard.
  - The teacher searches depth-6 alpha-beta. Its evaluation weighs corner, X- and C-squares, mobility, frontier discs and stable edges.
  - With 12 empty squares or fewer, it solves the endgame exactly (fastest-first ordering, a generation-cleared transposition table).
  - It is fully deterministic, breaking ties by the lexicographically first square.
- **Game data (`scripts/othello_data.py`).**
  - Each game starts with 4–8 random opening moves.
  - The rest is a mix: 50% noisy self-play (10% random moves), 20% against greedy, 15% against positional and 15% against `ab2`.
  - Forced single moves are skipped.
- **Board text.**
  - Symbols: `+` empty, `X` side to move, `O` opponent, and optionally `*` for legal moves. No spaces; rows are prefixed `1:`…`8:`.
  - Every cell is exactly one token in `tok8192`. The prompt is 110 tokens, including the header and `Question: Move?`.
  - The view is normalized so the player to move is always `X`, and passes are played by the engine.
  - The answer is a square `a1`…`h8`, which is 2 tokens: column, then row.
- **Evaluation (`scripts/othello_eval.py`).**
  - 472 games per opponent, from deduplicated 8-move openings never seen in training (seeds from 20,000,000), playing both colours.
  - Opponent ladder: `random`, `greedy`, `positional`, `ab2`, `ab4`, `teacher`.
  - An illegal move loses the game. Score rate = wins + ½ draws.
  - Two decoding modes:
    - *free*: plain greedy decoding;
    - *masked*: column, then row, restricted to legal moves, maximizing the joint probability.
  - The teacher scores 100% against `random`/`greedy`/`positional`, 98.1% against `ab2` and 86.1% against `ab4`.
  - Comparisons pair the same openings across checkpoints.

## 10a: Marking Legal Moves (`*`) vs a Bare Board

M2 + 50k games (1.99M decisions), 1 epoch, 7,763 steps, batch 256, lr 1e-3; 0.58 h per run.

- **Free decoding.** The bare (`raw`) board loses 17–64 games per opponent to illegal moves; the single-step legality rate is 99.4–99.9%. The marked board loses at most one game per opponent.
- **Masked decoding.** The two are level everywhere except against `ab2`, where `raw` is **+8.05 ± 5.33 pp** better (p = 0.003). Against `ab4`: 29.6% (marked) vs 32.5% (raw).
- **Language.** Single-task training without replay leaves `val_bpb` at **9.46** with marks against **4.31** without (M2: 1.014). The `*` token costs far more English.
- **Decision:** `*` only buys legality, which masked decoding provides anyway, so all later runs use the bare board.

## 10c: Canonical Orientation

The standard opening is invariant only under a 4-element subgroup of D4 (identity, 180° rotation, the two diagonal flips). Random openings make the four first moves equally likely. Rotating every board to a canonical D4 orientation, and letting the teacher relabel it there, merges those four views into one.

| Masked, 472 games | raw | raw + 4-view test-time ensemble | canonical |
|---|---|---|---|
| vs `greedy` | 89.4% | 90.7% | **94.6%** (+5.2 pp, p = 0.001) |
| vs `ab4` | 33.5% | 39.3% | **38.1%** (+4.7 pp, p = 0.10) |
| vs `teacher` | 7.4% | 11.0% | 10.3% |

- Canonical orientation matches the 4-view ensemble at a quarter of the inference cost.
- A second seed confirms it: against `ab4`, 31.7% → 37.7% (**+6.0 ± 5.7 pp**, p = 0.037).

## 10d / 10f: More Games, More Epochs

Same recipe, canonical boards, single task:

| Run | Data | vs `ab2` | vs `ab4` | vs `teacher` |
|---|---|---|---|---|
| `10c-othello-canon` | 50k games, 1 epoch | 79.3% | 38.1% | 10.3% |
| `10d` | 120k games (4.77M decisions), 1 epoch | 83.9% (+4.6, p = 0.043) | **44.5%** (+6.4, p = 0.025) | 12.9% |
| `10f` | 120k games, 2 epochs | 89.2% (+5.3, p = 0.018) | **53.1%** (+8.6, p = 0.004) | 17.2% |

Two canonical seeds at 50k differ by only 0.4 pp against `ab4`, so the gains come from data and steps. Single-task Othello was saturated in neither. Opening accuracy on unseen positions also rose (61.6 → 65.7%), so there is no sign of overfitting.

## 10b / 10e: Five-Task Coexistence

Both runs use the 9c recipe: M2 base, 2048 as the main stream, Cube, Minesweeper and Othello as auxiliary streams at weight 0.2, and `anneal-m2` replay at λ = 0.1.

- **`10b-quint-canon`** adds 60k canonical Othello games (aux batch 128, 18,273 steps).
- **`10e-quint-canon-120k`** uses 120k games (aux batch 256; 5 h 15 m including the full evaluation).

**Selection rule**, fixed before 10e finished. Choose 10e only if both hold; otherwise keep 10b:

1. Against `ab4` (masked), 10e is at least 10b's 37.6%.
2. Against 9c, 10e shows no significant regression (p < 0.05) that 10b did not.

| Benchmark | `9c-quad-fresh` | `10b` | `10e` (selected) |
|---|---|---|---|
| Othello, masked: vs `ab2` / `ab4` / `teacher` | — | 74.9 / 37.6 / 9.5% | 76.5 / **40.3** [35.9, 44.7] / 10.0% |
| Othello, free: vs `ab4` (legality) | — | — | 38.2% (99.75%) |
| Cube strict | 100% | 100% | 100% |
| 2048 mean score | 54,437 | 53,845 (p = 0.59) | 55,081 (p = 0.57) |
| Minesweeper win rate | 93.1% | 92.1% (p = 0.086) | 93.0% |
| `val_bpb` | 1.1277 | 1.1380 | 1.1387 |
| HellaSwag | 28.30% | 27.74% (**−0.56 pp, p = 0.048**) | 28.07% (−0.23 pp, p = 0.43) |

10e met both conditions and became the stage 10 model. In the five-task model, Othello still trails its single-task upper bound (`10d`): −7.4 pp against `ab2` (p = 0.002) and −4.2 pp against `ab4` (p = 0.15).

### The Cost of Each Added Game (`scripts/game_cost.py`)

| Checkpoint | Tasks | `val_bpb` (Δ) | HellaSwag |
|---|---|---|---|
| M2 base | English | 1.0140 | 30.92 |
| `7l-fresh-replay` | + 2048 | 1.1166 (+0.1026) | 28.71 |
| `8b-tri-fresh-w0.2` | + Cube | 1.1220 (+0.0054) | 28.24 |
| `9c-quad-fresh` | + Minesweeper | 1.1277 (+0.0057) | 28.30 |
| `10b-quint-canon` | + Othello (60k) | 1.1380 (+0.0103) | 27.74 |
| `10e-quint-canon-120k` | + Othello (120k) | 1.1387 (+0.0110 vs 9c) | 28.07 |

- Most of the English cost comes with the first game.
- Othello costs about twice as much as Cube or Minesweeper did.
- Doubling the Othello data did not raise the cost further.

### 10g: Is the Language Cost Under-Training or Capacity?

From 10b, we continued for 1,827 steps (lr 2e-4) at replay weight 0.15, with a 0.10 control:

- **Language.** `val_bpb` was 1.1373 and 1.1381, against 10b's 1.1380: no rebound.
- **Othello.** Against `ab4`, both runs lost about 5 pp, from re-warming an annealed checkpoint rather than from the replay weight.

The rule set beforehand reads this as a capacity cost, not under-training. Stage 11 E2 refines this: raising replay *from the start* does recover English. So the capacity reading holds only for repairing a five-task model after the fact.

### Capacity Map (`scripts/capacity_map4.py`, 90% Fisher Energy)

| Task | Marginal share, 10b → 10e | Exclusive share, 10b → 10e |
|---|---|---|
| Language | 12.5 → 12.3% | 5.4 → 4.7% |
| 2048 | 6.1 → 6.3% | 1.0 → 1.0% |
| Cube | 5.7 → 7.9% | 1.5 → 1.8% |
| Minesweeper | 5.8 → 4.5% | 1.1 → 0.6% |
| Othello | 9.6 → 11.6% | 2.0 → 2.7% |

- **Pruning.** In 10e, zeroing Othello's exclusive region drops Othello exact match from 66.0% to **32.8%**; a same-size random mask drops it to 54.9%.
- **Gradient cosines.**
  - Language vs Othello: −0.105 → −0.073.
  - 2048 vs Othello: about +0.32 in both models.
  - Both the conflict and the help sit in V/O and FFN; Q/K cosines stay within ±0.03.
- **Ranking parameters correctly.** Ranking must use weight matrices only. A naive top-0.01% Fisher set is almost entirely RMSNorm gains, and zeroing those silences whole channels for every task (`scripts/fisher_reliability.py`).

## Games Hub

`demo/game/game-othello.js` adds Othello to the in-browser [games hub](https://pancerzh.github.io/pinwheel-llm/game/).

- **Canonical orientation.** The board is rotated to canonical orientation in JavaScript, and the answer is rotated back.
- **Masked decoding.** It uses wllama logprobs: one call for legal column probabilities, then one call per column for row probabilities. Branch-and-bound stops once no remaining column can beat the best joint probability. That averages 2.1 forward passes, or about 100 ms per move on a headless CPU.
- **Agreement with PyTorch masked decoding** (10b, 60 positions): q8_0 57/60, q4_0 54/60. Every disagreement is a near-tie in PyTorch's own probabilities.

Since stage 11d, the hub serves the prefix-LM model `11d-quint-bidir-canon-120k` ([stage 11](stage-11-interpretability.md)).

## Reproduce

```bash
uv run python scripts/othello_data.py --games 120000 --suffix=-120k --variants canon --workers 16
uv run python -m pinwheel.sft --base ckpt/4b-anneal-m2-10b.pt --run 10e-quint-canon-120k \
    --train_set tiles-train-fresh-after --dev_set tiles-dev-after \
    --aux_set cube8-train-300k,mines-train-160k,othello-canon-train-120k \
    --aux_dev_set cube8-dev,mines-dev,othello-canon-dev \
    --aux_batch_size 128,128,256 --aux_weight 0.2,0.2,0.2 \
    --epochs 1 --batch_size 256 --micro_batch 128 --max_new_tokens 2 --lr 1e-3 --muon_lr 1e-3 \
    --replay_data data/tok8192/anneal-m2 --replay_seqs 8 --replay_weight 0.1
uv run python scripts/regress.py run ckpt/10e-quint-canon-120k.pt
uv run python scripts/regress.py compare 9c-quad-fresh 10e-quint-canon-120k
uv run python scripts/othello_eval.py ckpt/10e-quint-canon-120k.pt --raw --canon --decode masked --out OUT.json
uv run python scripts/game_cost.py 7l-fresh-replay 8b-tri-fresh-w0.2 9c-quad-fresh 10b-quint-canon
```
