"""Stage 17b: the world switches to another Life-like rule; can one write into the residual stream make a Game of Life
model follow it? Hook-level only (the ceiling before compiling neurons, as stage 14's "hook first, compile second").

A write adds c * u at one layer's input, at every cell's own token in the prompt (--site input) or at the answer position
that predicts it (--site answer). u is the model's own decision direction there: the mean residual of cells it
predicts alive minus of cells it predicts dead (on boards of the old world). Which cells get it:
  oracle   every cell whose (state, live-neighbour) entry differs between the rules, with the sign of the new entry
           (labels from the simulator: the ceiling)
  grow     no rule, no labels: on `--fit` boards of the new world, the cells where the model's answer is wrong (its
           "surprise") are the targets of ridge readouts of the residual there (wrongly dead -> +u, wrongly alive
           -> -u); a cell gets the write where a readout passes its threshold. Then the model, with those writes,
           looks at the same boards again, and what it still gets wrong is the target of the next round's readouts,
           until a round finds nothing to gain (every readout reads the residual before the writes, as neurons added
           to one block would). Readouts and thresholds come from the fit boards only (ridge strength by 5-fold
           cross-validation over boards). Each readout is one step: two SwiGLU neurons once compiled.

Scoring is teacher-forced: one forward pass over prompt + the new world's answer; a board is right when every answer
token is the argmax at its position, which is exactly when greedy decoding writes the whole board right.

    uv run python scripts/life_rule_write.py ckpt/17a-life-bidir-1m.pt --rule B36/S23 --mode oracle
    uv run python scripts/life_rule_write.py ckpt/17a-life-bidir-1m.pt --rule B36/S23 --mode grow --fit 200 \
        --site answer --layers 8
"""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # its solves are 640 x 640: 16 threads made them 50-100 times slower

import numpy as np
import torch

from pinwheel import life
from pinwheel.interp.hooks import capture, hook
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids_batch, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

FIT_SEED_START = 23_000_000
EVAL_SEED_START = 24_000_000
OLD_SEED_START = 25_000_000


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")


class Boards:
    """Boards of one world, their token ids with the true answer, and where each cell sits."""

    def __init__(self, tok, seed0, n, rule):
        self.boards = [life.random_board(np.random.default_rng(seed0 + i), rule)[2] for i in range(n)]
        self.next = np.stack([life.step(b, rule) for b in self.boards])
        self.count = np.stack([life.neighbours(b) for b in self.boards])
        self.state = np.stack(self.boards)
        prompts = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in self.boards])
        answers = answer_ids_batch(tok, [life.answer_text(x) for x in self.next])
        ids = [p + a for p, a in zip(prompts, answers)]
        assert len({len(x) for x in ids}) == 1
        self.L = len(prompts[0])
        cell_ids = {tok.token_to_id(life.DEAD), tok.token_to_id(life.ALIVE)}
        cells = [i for i, t in enumerate(ids[0]) if t in cell_ids]
        self.inp = torch.tensor(cells[: life.SIZE**2])
        self.out = torch.tensor(cells[life.SIZE**2 :]) - 1  # the position whose next token is the cell
        self.ids = torch.tensor(ids)
        self.alive_id = tok.token_to_id(life.ALIVE)

    def positions(self, site):
        return self.inp if site == "input" else self.out


@torch.no_grad()
def run(model, B, layer=None, site="input", write=None, grab=None, batch=100):
    """Teacher-forced pass over all boards. write(x_rows, k) -> (rows, 100, d) added at (layer, site) positions
    for boards k..; grab: also return the residual there (before the write). Returns (board right, cell right, cell
    predicted alive (N, 100)), and the grabbed residual."""
    pos = B.positions(site)
    right, cell_right, alive, grabbed = [], [], [], []
    j = (B.out - (B.L - 1)).cuda()
    for k in range(0, len(B.boards), batch):
        x = B.ids[k : k + batch].cuda()

        def fn(h, k=k):
            if grab is not None:
                grabbed.append(h[:, pos].float().cpu())
            if write is not None:
                h = h.clone()
                h[:, pos] += write(h[:, pos], k).to(h.dtype)
                return h

        ctx = hook(model, "resid", layer, fn) if layer is not None else nullcontext()
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        pred = logits[:, B.L - 1 : -1].argmax(-1)
        tgt = x[:, B.L :]
        right.append((pred == tgt).all(1).cpu())
        cell_right.append((pred[:, j] == tgt[:, j]).cpu())
        alive.append((pred[:, j] == B.alive_id).cpu())
    out = torch.cat(right).numpy(), torch.cat(cell_right).numpy(), torch.cat(alive).numpy()
    return (out, torch.cat(grabbed)) if grab is not None else out


def entry_masks(B, old, new):
    """Per cell: +1 where the new rule makes it alive and the old dead, -1 the reverse, 0 where they agree."""
    ob, os_ = life.parse_rule(old)
    nb, ns = life.parse_rule(new)
    s, n = B.state, B.count
    old_alive = np.where(s, np.isin(n, list(os_)), np.isin(n, list(ob)))
    new_alive = np.where(s, np.isin(n, list(ns)), np.isin(n, list(nb)))
    return new_alive.astype(int) - old_alive.astype(int)


def table(B, cell_right):
    t = {}
    for s in (0, 1):
        for k in range(9):
            m = (B.state == s) & (B.count == k)
            if m.any():
                t[f"{'S' if s else 'B'}{k}"] = [int(m.sum()), int((~cell_right[m.reshape(len(B.boards), -1)]).sum())]
    return t


def ridge_cv(X, y, groups, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1), Xn=None, neg_share=0.2, neg_y=0.0, intercept=True):
    """Ridge readout of y (0/1) from X (rows RMS-normalized by the caller), the two classes weighted equally (the
    targets are rare: a fraction of a percent of the cells), ridge strength by 5-fold cross-validation over boards on
    the net gain of the best threshold. Xn: rows fitted to neg_y (one value or one per row) in every fold (other tokens the readout must stay low on,
    such as text), weighing neg_share of the total. intercept=False: no intercept (b = 0). Returns (w, b, out-of-fold scores with the chosen strength,
    strength)."""
    folds = groups % 5
    pos = y > 0
    wp, wq = 0.5 / max(pos.sum(), 1), 0.5 / max((~pos).sum(), 1)  # the weight of a target row, of another row
    # weighted sums per fold, from which each of the 26 fits puts its normal equations together (instead of
    # concatenating and reweighting the rows, the negatives among them, for every fit)
    st = []
    for f in range(5):
        m = folds == f
        Xf, wf = X[m], np.where(pos[m], wp, wq)
        st.append((np.array([wf.sum()]), (Xf * wf[:, None]).T @ Xf, wf @ Xf, (wf * y[m]) @ Xf, np.array([wf @ y[m]])))
    if Xn is not None:
        yn = np.broadcast_to(neg_y, (len(Xn),)).astype(float)
        neg = [Xn.T @ Xn / len(Xn), Xn.mean(0), yn @ Xn / len(Xn), yn.mean()]

    def fit(fs, a):
        s, G, mu, b, ym = (sum(st[f][i] for f in fs) for i in range(5))
        k = 1 / s[0] if Xn is None else (1 - neg_share) / s[0]
        G, mu, b, ym = k * G, k * mu, k * b, k * ym[0]
        if Xn is not None:
            G, mu, b, ym = (G + neg_share * neg[0], mu + neg_share * neg[1], b + neg_share * neg[2],
                            ym + neg_share * neg[3])
        if not intercept:
            return np.linalg.solve(G + a * np.eye(len(G)), b), 0.0
        w = np.linalg.solve(G - np.outer(mu, mu) + a * np.eye(len(G)), b - mu * ym)  # centred: weights sum to 1
        return w, ym - mu @ w

    best = None
    for a in alphas:
        oof = np.zeros(len(y))
        for f in range(5):
            te = folds == f
            w, b = fit([g for g in range(5) if g != f], a)
            oof[te] = X[te] @ w + b
        t = best_threshold(oof, y > 0)
        gain = np.sum((oof > t) & (y > 0)) - np.sum((oof > t) & (y == 0))
        if best is None or gain > best[0]:
            best = (gain, a, oof)
    w, b = fit(range(5), best[1])
    return w, b, best[2], best[1]


def _ridge(X, y, wt, alpha, intercept=True):
    wt = wt / wt.sum()
    if not intercept:
        return np.linalg.solve(X.T @ (X * wt[:, None]) + alpha * np.eye(X.shape[1]), X.T @ (wt * y)), 0.0
    mu, ym = wt @ X, wt @ y
    Xc = X - mu
    w = np.linalg.solve(Xc.T @ (Xc * wt[:, None]) + alpha * np.eye(X.shape[1]), Xc.T @ (wt * (y - ym)))
    return w, ym - mu @ w


def best_threshold(scores, y):
    """The threshold that maximizes the net gain of writing above it: cells it fixes (y) minus cells it breaks (not y).
    inf (no write) if no threshold gains."""
    order = np.argsort(-scores)
    net = np.cumsum(np.where(y[order], 1, -1))
    k = int(np.argmax(net))
    if net[k] <= 0:
        return float("inf")
    return float((scores[order[k]] + scores[order[k + 1]]) / 2) if k + 1 < len(order) else float(scores[order[k]] - 1e-6)


def normalize(h):
    return h.float() / h.float().pow(2).mean(-1, keepdim=True).sqrt()


def readout_write(readouts, u, c):
    """The write of a set of readouts (w, b, threshold, sign): c u times the sum of the signs of those that fire."""
    def write(h, k):
        hn = normalize(h)
        out = torch.zeros(h.shape[:-1], device=h.device)
        for w, b, t, sgn in readouts:
            out += sgn * ((hn @ w + b) > t).float()
        return c * out[..., None] * u
    return write


def grow(model, F, layer, site, u, c, rounds):
    """Readouts grown round by round on the fit boards' surprises (see the docstring), and a log of each round."""
    _, X = run(model, F, layer, site, grab=True)
    X = normalize(X).reshape(-1, X.size(-1)).numpy().astype(np.float64)
    groups = np.repeat(np.arange(len(F.boards)), life.SIZE**2)
    truth = F.next.reshape(-1)
    readouts, log = [], []
    for r in range(rounds + 1):
        _, _, alive = run(model, F, layer, site, write=readout_write(readouts, u, c) if readouts else None)
        pa = alive.reshape(-1)
        entry = {"round": r, "wrongly_dead": int((truth & ~pa).sum()), "wrongly_alive": int((~truth & pa).sum())}
        log.append(entry)
        if r == rounds:
            break
        added = 0
        for name, y, sgn in (("plus", truth & ~pa, 1.0), ("minus", ~truth & pa, -1.0)):
            if y.sum() < 3:
                continue
            w, b, oof, alpha = ridge_cv(X, y.astype(float), groups)
            t = best_threshold(oof, y)
            if not np.isfinite(t):
                continue
            readouts.append((torch.tensor(w, dtype=torch.float32).cuda(), float(b), t, sgn))
            entry[name] = {"targets": int(y.sum()), "alpha": alpha, "oof_recall": float(np.mean(oof[y] > t)),
                           "oof_false": int(np.sum(oof[~y] > t))}
            added += 1
        if not added:
            break
    return readouts, log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--rule", default="B36/S23")
    p.add_argument("--old", default=life.CONWAY)
    p.add_argument("--mode", choices=("oracle", "grow"), default="oracle")
    p.add_argument("--site", choices=("input", "answer"), default="answer")
    p.add_argument("--layers", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--cs", default="0.5,1,2,4,8")  # oracle: the strengths scanned; grow: the first is used
    p.add_argument("--fit", type=int, default=200)  # new-world boards the grown readouts learn from
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--dir_boards", type=int, default=300)  # old-world boards for u
    p.add_argument("--out")
    a = p.parse_args()
    model, tok = load_model(a.ckpt)
    E = Boards(tok, EVAL_SEED_START, a.n, a.rule)
    D = Boards(tok, OLD_SEED_START, a.dir_boards, a.old)
    base_right, base_cells, _ = run(model, E)
    diff = entry_masks(E, a.old, a.rule).reshape(len(E.boards), -1)
    changed = diff != 0
    res = {"ckpt": a.ckpt, "rule": a.rule, "mode": a.mode, "site": a.site, "fit": a.fit,
           "base": {"board": float(base_right.mean()), "cell": float(base_cells.mean()),
                    "changed_cells": int(changed.sum()), "changed_right": float(base_cells[changed].mean()),
                    "other_right": float(base_cells[~changed].mean()), "table": table(E, base_cells)},
           "runs": []}
    print(f"{a.ckpt} in a {a.rule} world ({a.n} boards): board {100 * base_right.mean():.2f}%, cells whose entry "
          f"changed {changed.sum()} right {100 * base_cells[changed].mean():.1f}%, other cells "
          f"{100 * base_cells[~changed].mean():.4f}%")

    def score(layer, c, write, extra):
        right, cells, _ = run(model, E, layer, a.site, write=write)
        r = {"layer": layer, "c": c, "board": float(right.mean()), "cell": float(cells.mean()),
             "changed_right": float(cells[changed].mean()), "other_right": float(cells[~changed].mean()),
             "table": table(E, cells), **extra}
        res["runs"].append(r)
        print(f"  L{layer} c={c:g}: board {100 * r['board']:.2f}%, changed {100 * r['changed_right']:.1f}%, "
              f"other {100 * r['other_right']:.4f}%", flush=True)

    for layer in map(int, a.layers.split(",")):
        (_, _, alive_d), hd = run(model, D, layer, a.site, grab=True)
        hd = hd.reshape(-1, hd.size(-1))
        u = (hd[alive_d.reshape(-1)].mean(0) - hd[~alive_d.reshape(-1)].mean(0)).cuda()
        if a.mode == "oracle":
            sign = torch.tensor(diff, dtype=torch.float32)
            for c in map(float, a.cs.split(",")):
                score(layer, c, lambda h, k, c=c: c * sign[k : k + h.size(0), :, None].cuda() * u, {})
        else:
            c = float(a.cs.split(",")[0])
            F = Boards(tok, FIT_SEED_START, a.fit, a.rule)
            readouts, log = grow(model, F, layer, a.site, u, c, a.rounds)
            for e in log:
                print(f"  L{layer} round {e['round']}: fit surprises dead/alive {e['wrongly_dead']}/{e['wrongly_alive']}"
                      + "".join(f", grew {k} ({e[k]})" for k in ("plus", "minus") if k in e))
            for m in range(1, len(readouts) + 1):  # the model after each readout grown
                print(f"  with the first {m} readout(s) ({2 * m} neurons):", end="")
                score(layer, c, readout_write(readouts[:m], u, c), {"readouts": m, "log": log})
    best = max(res["runs"], key=lambda r: r["board"])
    print(f"best: L{best['layer']} c={best['c']:g} board {100 * best['board']:.2f}%")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
