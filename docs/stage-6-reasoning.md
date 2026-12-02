# Stage 6: Reasoning with a Verifiable Reward (M6) ✅

Direction: problems that a program generates and checks, with a difficulty knob. This keeps a 50M model out of pure guessing and gives RL a reward it cannot game (`pinwheel/tasks.py`, `scripts/reason_data.py`).

Three tasks:
- **Variable tracking:** the value of one variable in a list of assignments; `d` statements in its chain and as many distractors.
- **Long multiplication:** `n` digits × `m` digits.
- **Countdown:** reach a target from `k` numbers with `+ − × ÷`, each number used once.

The model writes a worked solution. Only the result is checked; for Countdown, every step is checked too.

## SFT and the step-count wall

- ✅ **SFT** on 600k problems at the training levels (tracking `d ≤ 6`, multiplication `n, m ≤ 4`, Countdown `k ≤ 4`), 9 minutes. Accuracy is 96–100% inside the training levels and falls off a cliff one level above. Greedy accuracy (`M2` / same architecture from random init):
  - tracking: `d=7` 74 / 12.5, `d=8` 10.5 / 22, `d=12` 5.5 / 9.5;
  - multiplication: `5 × 1` digits 76 / 32; 0 when the second number has 5 or 6 digits;
  - Countdown: 0 at `k=5` and `6`.
- **Why it fails above the training levels: the number of steps is fixed by the training set.**
  - Countdown: with 5 numbers the model writes 3 steps, the most it was shown. With 16 samples it solves 1.8% of the problems, below the 13% that random legal moves reach.
  - Multiplication: with a 5-digit second number it writes 4 partial products.
  - Tracking: M2 copies the whole chain back but skips steps going forward. The random-init model stops after 6 lookups and makes up a number. That number is right 12–20% of the time at any depth, which is why it beats M2 from `d=8` on: the answers are small numbers, so guessing pays.
  - Pretraining helps stretch a familiar step to longer numbers (`5 × 1` digits: 76 vs 32). It does not help take more steps.

## Curriculum RL with the verdict only

✅ `grpo.py --curriculum`: problems are generated as it goes, on a ladder per task that moves up a level once 70% of the top level is solved. Compared with RL on the training levels only, and with SFT on harder problems with worked solutions (the ceiling):

| greedy % | start (SFT) | curriculum RL | RL on training levels | SFT on harder levels |
|---|---|---|---|---|
| tracking, `d=8` | 10.5 | 95.5 | 9 | 100 |
| tracking, `d=10` | 7 | 37.5 | 8.5 | 100 |
| `5 × 4` digits | 16 | 76 | 15 | 89 |
| `5 × 5` digits | 0 | 0 | 0 | 86 |
| Countdown, `k=5` | 0 | 0.4 | 1 | 21 |

- **It goes past the SFT boundary when the next level is sometimes solved.** At `d=8` the start model solves 19.5% of the problems in 16 samples; after RL it solves 89% in one. Each level learned makes the next one reachable. What it fixed is exactly the skipped forward steps. The ladder climbed from `d=7` to `10` in 62 steps and stayed there.
- **It is stuck when the next level is never solved.** A 5th partial product: 0 of 160,000 samples at temperatures 1.0–1.6 on problems that need one. A 4th Countdown step is rare: 4–8% of samples write one, and 0.3–0.9% solve the problem, no better than random legal moves (0.9%). A higher temperature does not help. It scrambles every token, while the block is a single decision: when to stop.
- **RL on the training levels moves nothing above them.** It makes the model reliable and narrow: on Countdown with 3 numbers, the share of problems with all 6 samples right goes from 39% to 67%, and `pass@16` falls from 99% to 90%.
- **SFT on harder problems only moves the length prior the other way.** The model writes too many steps on easy problems: tracking at `d=3` drops to 65.5%.

## Three ways past the step-count prior (6d)

- ✅ **More samples after RL on the training levels (Countdown only):** starting from the model that had RL on `k ≤ 4` only (which solves `k=5` with about 1 sample in 100), curriculum RL with 16 answers per problem lifts `k=5` from 1% to 26%. Per sample that is 22.6%, 25× what random legal moves get.
  - It learned "4 steps for 5 numbers": with 4 numbers it still writes 3.
  - With 6 numbers it stays at 2%.
- ✅ **30 demonstrations of the stuck level (10% of a 200-step SFT), then curriculum RL:**
  - A 5-digit second factor goes from 0 to 55–97% (`5 × 5` digits: 16%).
  - The ladder reaches 6-digit factors in 34 steps and stops there: a 6-digit second factor stays at ≤ 4%. Each level needs its own seed.
  - Demonstrations at `k=5` alone make `k=6` reachable: `pass@16` 0 → 21% after RL.
  - They also unsettle when to stop: with 4 numbers, 37% of Countdown answers run to 4–45 steps.
- ✅ **Writing what is left after each step** (`"Left 3 8 2."`, `"Left 73000."`), so that when to stop can be read off the last line. Retrained from M2 on the same problems, it does not extrapolate at all: Countdown `k=5` 0%, a 5-digit second factor 3–9%.
  - The model fakes the state to fit the length it learned. After the first step of a 5-number problem it lists 3 numbers, as after the first step of a 4-number one, silently dropping one (all 500 problems).
  - When two cues always agree in training, it learns the cheaper one: length.
- Extrapolation is noisy between runs: three SFT runs on the same tracking data reach 74%, 86.5% and 33.5% at `d=7`.

## Two follow-ups (6e)

- ✅ **A lighter demonstration SFT, to leave RL room to explore:** stopping SFT after 25 steps instead of 200 (when a 5-digit second factor is solved by 11% of samples rather than 32%) followed by the same RL ends behind everywhere, including on levels that had no demonstrations:

| greedy % | `2 × 5` digits | `4 × 5` digits | `6 × 2` digits | Countdown `k=5` | Countdown `k=6`, `pass@16` |
|---|---|---|---|---|---|
| 200 SFT steps, then RL | 97 | 55 | 57 | 26.4 | 21.4 |
| 25 SFT steps, then RL | 27 | 8 | 8 | 12.8 | 2.8 |

  - With a 0/1 reward, RL moves only as fast as it finds right answers. From 11%, the ladder took 121 steps to reach the next level instead of 34.
  - The next level's hits come from generalizing the demonstrations, so more SFT gave more of them.
  - "Heavy" here is still light: 200 steps, with each demonstration seen about 20 times. An SFT run until `pass@k` itself narrows was not tested.

- ✅ **Multiplication written lowest digit first:** trained on multiplication only (1–6 digits, 200k problems, with what is left after each step). The two formats differ only in the digit order of the computed numbers (`343 * 70 = 01042.`).
  - **Within the training range:** 95.7% becomes **99.94%**, and `6 × 6` digits go from 78% to **99%**. In the usual order, 149 of 154 errors are in the running sums, where each digit needs every carry below it; lowest digit first, each digit comes right after its carry.
  - **One digit past the training range (7 digits):** 72.5% against 72.8%, a tie.
    - Better with a 7-digit second factor, which adds one partial product of the usual length (`5 × 7`: 90% vs 66%).
    - Worse with a 7-digit first factor, which makes every partial product one digit longer (`7 × 3`: 66% vs 84%).
    - At `7 × 7` digits it gets 0%, against 18% in the usual order.
    - On some problems it cannot write 6 leading zeros, one more than it was shown, and repeats the line.
  - Writing lowest digit first raises the ceiling but not the reach. Steps, digits or zeros: any length the model has not seen fails the same way.

## Conclusion

RL with a checked answer goes past the SFT boundary where the next level is sometimes solved (tracking, and Countdown `k=5` with more samples). A level that is never solved needs demonstrations, and each level needs its own. The common wall is the length learned in SFT.
