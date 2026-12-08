"""Stage 17b figure: the world switches rule; each model is fed its own previous frame. One row for the world, one row
per checkpoint, wrong cells in red (dark: alive but should be dead; light: dead but should be alive).

The start is a named pattern (--pattern replicator) or the first rollout start (life_eval's seeds) whose true boards
keep changing for --gens generations and that the last checkpoint gets right throughout: a picked example, so report
it next to life_eval's rollout rates.

    uv run python scripts/life_rollout_figure.py --rule B36/S23 --pattern replicator \
        ckpt/17a-life-bidir-1m-replay.pt ckpt/17b-life-replay-highlife-b8n.pt --names base grown --out fig.png
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pinwheel import life  # noqa: E402

_spec = importlib.util.spec_from_file_location("life_eval", Path(__file__).parent / "life_eval.py")
le = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(le)

PATTERNS = {"replicator": ["..###", ".#..#", "#...#", "#..#.", "###.."]}  # HighLife's replicator


def from_rows(rows):
    b = np.zeros((life.SIZE, life.SIZE), bool)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            b[r + 2, c + 2] = ch == "#"
    return b


def roll(model, tok, start, gens):
    seq = [start]
    for _ in range(gens):
        p = le.predict(model, tok, [seq[-1]])[0]
        seq.append(p if p is not None else np.zeros_like(start))
    return seq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--names", nargs="+")
    p.add_argument("--rule", required=True)
    p.add_argument("--pattern", choices=sorted(PATTERNS))
    p.add_argument("--gens", type=int, default=9)
    p.add_argument("--search", type=int, default=300)  # rollout starts tried when no pattern is given
    p.add_argument("--out", required=True)
    a = p.parse_args()
    names = a.names or [Path(c).stem for c in a.ckpts]
    models = [le.load_model(c, "cuda") for c in a.ckpts]

    if a.pattern:
        start, label = from_rows(PATTERNS[a.pattern]), a.pattern
    else:
        model, tok = models[-1]
        for i in range(a.search):
            cand = life.random_start(np.random.default_rng(le.ROLLOUT_SEED_START + i))[1]
            truth = [cand]
            for _ in range(a.gens):
                truth.append(life.step(truth[-1], a.rule))
            if any((x == y).all() for x, y in zip(truth[1:], truth[:-1])):
                continue
            if all((x == y).all() for x, y in zip(roll(model, tok, cand, a.gens), truth)):
                start, label = cand, f"rollout start {i}"
                break
        else:
            raise SystemExit(f"no start of {a.search} kept changing and was answered right throughout")
    truth = [start]
    for _ in range(a.gens):
        truth.append(life.step(truth[-1], a.rule))
    rows = [(f"world ({a.rule})", truth)] + [(n, roll(m, t, start, a.gens)) for n, (m, t) in zip(names, models)]

    fig, axes = plt.subplots(len(rows), a.gens + 1, figsize=(1.25 * (a.gens + 1), 1.45 * len(rows) + 0.4))
    for i, (name, seq) in enumerate(rows):
        for g, board in enumerate(seq):
            ax = axes[i, g]
            img = np.ones((life.SIZE, life.SIZE, 3))
            img[board] = (0.13, 0.13, 0.13)
            if i:
                wrong = board != truth[g]
                img[wrong & board] = (0.85, 0.2, 0.2)
                img[wrong & ~board] = (1.0, 0.75, 0.75)
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#999")
            if i == 0:
                ax.set_title(f"gen {g}", fontsize=9)
        axes[i, 0].set_ylabel(name, fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle(f"{a.rule}, {label}: each model fed its own previous frame (red: wrong cells)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print(f"saved {a.out} ({label})")


if __name__ == "__main__":
    main()
