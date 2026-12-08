"""Evaluate a Game of Life checkpoint (stage 17): one step on held-out boards, and rollouts on its own output.

One step: `--n` boards (seeds from 20_000_000, the same generator as the training sets): the share of answers whose
format is right, of boards right in every cell, of cells right, and the errors by (cell alive, live neighbours), the 18
entries of the rule's table, by subset.

Teacher-forced by default: one pass over the true answers. Greedy decoding gives the true answer exactly when every
answer token is the argmax after the true ones before it, so the boards right and a rollout's first wrong generation
(before it the model was fed the true boards) are what greedy decoding gives, at a hundredth of the time; a cell is
predicted after the true cells before it (greedy decoding's cells after a first mistake follow the mistake). `--greedy`
decodes as before (the share of answers that parse in place of the format's).

Rollout: `--rollouts` fresh starts (pinwheel.life.random_start, not evolved: a soup or patterns, so the board keeps
changing for a while; seeds from 21_000_000) fed back their own predicted next board for `--steps` generations
against the simulator; the generation of the first wrong board, and how many generations the true board still changed
(a board that has settled into a still life tests little). Plus gliders: one glider in the top-left corner, in
its four orientations that head into the board, which crosses the board diagonally (about 28 generations) and
turns into a block at the far corner.

    uv run python scripts/life_eval.py ckpt/17a-life-bidir.pt --out runs/life/17a-life-bidir.json
    uv run python scripts/life_eval.py --compare runs/life/A.json runs/life/B.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pinwheel import life
from pinwheel.bench import paired_rate_report
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_ids_batch, greedy_answers, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

EVAL_SEED_START = 20_000_000
ROLLOUT_SEED_START = 21_000_000
MAX_NEW_TOKENS = 2 + life.SIZE * (life.SIZE + 1) + 4


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, tok


@torch.no_grad()
def predict(model, tok, boards, batch_size=256):
    """The model's next board for each board (None where its answer does not parse)."""
    prompts = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in boards])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        texts = greedy_answers(model, tok, prompts, batch_size, MAX_NEW_TOKENS)
    return [life.parse_board(t) for t in texts]


@torch.no_grad()
def teacher_forced(model, tok, boards, nexts, batch_size=250):
    """Per board: every answer token right after the true ones before it, the format tokens right, and the board of
    cells predicted (each after the true answer before it)."""
    prompts = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in boards])
    ids = torch.tensor([p + a for p, a in zip(prompts, answer_ids_batch(tok, [life.answer_text(x) for x in nexts]))])
    L = len(prompts[0])
    cell_ids = torch.tensor([tok.token_to_id(life.DEAD), tok.token_to_id(life.ALIVE)])
    is_cell = torch.isin(ids[0, L:], cell_ids)
    assert int(is_cell.sum()) == life.SIZE**2
    exact, fmt, cells = [], [], []
    for k in range(0, len(ids), batch_size):
        x = ids[k : k + batch_size].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)[:, L - 1 : -1].argmax(-1).cpu()
        ok = pred == x[:, L:].cpu()
        exact.append(ok.all(1))
        fmt.append(ok[:, ~is_cell].all(1))
        cells.append((pred[:, is_cell] == tok.token_to_id(life.ALIVE)).reshape(-1, life.SIZE, life.SIZE))
    return torch.cat(exact).numpy(), torch.cat(fmt).numpy(), torch.cat(cells).numpy()


def one_step(model, tok, n, rule, greedy=False):
    items = [life.random_board(np.random.default_rng(EVAL_SEED_START + i), rule) for i in range(n)]
    boards = [b for _, _, b in items]
    if greedy:
        preds = predict(model, tok, boards)
        exact_tf = fmt = [None] * n
    else:
        exact_tf, fmt, preds = teacher_forced(model, tok, boards, [life.step(b, rule) for b in boards])
    table_n, table_err = Counter(), Counter()
    exact, cells_ok, parsed = [], 0, 0
    by_subset = Counter(), Counter()
    for (kind, age, b), p, ex, fm in zip(items, preds, exact_tf, fmt):
        true = life.step(b, rule)
        nb = life.neighbours(b)
        sub = f"{kind}-{'fresh' if age == 0 else 'aged'}"
        for s in (0, 1):
            for k in range(9):
                m = (b == s) & (nb == k)
                table_n[s, k] += int(m.sum())
                if p is None:
                    table_err[s, k] += int(m.sum())
                else:
                    table_err[s, k] += int((m & (p != true)).sum())
        ok = bool(ex) if not greedy else p is not None and bool((p == true).all())
        parsed += bool(fm) if not greedy else p is not None
        cells_ok += 0 if p is None else int((p == true).sum())
        exact.append(ok)
        by_subset[0][sub] += 1
        by_subset[1][sub] += ok
    return {
        "n": n,
        "parsed": parsed / n,
        "board_exact": float(np.mean(exact)),
        "cell_acc": cells_ok / (n * life.SIZE**2),
        "exact": [int(x) for x in exact],
        "table": {f"{'S' if s else 'B'}{k}": [table_n[s, k], table_err[s, k]] for s in (0, 1) for k in range(9)},
        "by_subset": {k: [by_subset[0][k], by_subset[1][k]] for k in sorted(by_subset[0])},
    }


def rollout(model, tok, starts, steps, rule, greedy=False):
    """Generation of each start's first wrong board (steps + 1 if none was wrong)."""
    if not greedy:  # every generation of every start at once, fed the true boards
        frames = [[b] for b in starts]
        for f in frames:
            for _ in range(steps):
                f.append(life.step(f[-1], rule))
        ok = teacher_forced(model, tok, [f[t] for f in frames for t in range(steps)],
                            [f[t + 1] for f in frames for t in range(steps)])[0].reshape(len(starts), steps)
        return [steps + 1 if r.all() else int(np.argmin(r)) + 1 for r in ok]
    cur, true = list(starts), list(starts)
    first_wrong = [steps + 1] * len(starts)
    alive = list(range(len(starts)))
    for t in range(1, steps + 1):
        if not alive:
            break
        preds = predict(model, tok, [cur[i] for i in alive])
        nxt = []
        for i, p in zip(alive, preds):
            true[i] = life.step(true[i], rule)
            if p is None or not (p == true[i]).all():
                first_wrong[i] = t
            else:
                cur[i] = p
                nxt.append(i)
        alive = nxt
    return first_wrong


def changing(board, steps, rule):
    """The last generation (up to steps) at which the true board differs from the one before it."""
    last = 0
    for t in range(1, steps + 1):
        nxt = life.step(board, rule)
        if (nxt != board).any():
            last = t
        board = nxt
    return last


def gliders():
    out = []
    for flip_r in (False, True):
        for flip_c in (False, True):
            g = np.zeros((life.SIZE, life.SIZE), bool)
            for r, c in life.PATTERNS["glider"]:  # heads down-right from the top-left corner
                g[r, c] = True
            if flip_r:
                g = g[::-1]
            if flip_c:
                g = g[:, ::-1]
            out.append(g.copy())
    return out


def summarize(res):
    lines = [f"{res['ckpt']}  rule {res['rule']}",
             f"one step on {res['one_step']['n']} boards: {'parsed' if res.get('greedy', True) else 'format right'} "
             f"{100 * res['one_step']['parsed']:.2f}%, "
             f"board exact {100 * res['one_step']['board_exact']:.2f}%, cell acc {100 * res['one_step']['cell_acc']:.4f}%"]
    lines.append("  by subset (boards, exact): " + ", ".join(
        f"{k} {n} {100 * c / n:.2f}%" for k, (n, c) in res["one_step"]["by_subset"].items()))
    lines.append("  errors / cells by (state, live neighbours):")
    for s in "BS":
        row = [f"{k}:{res['one_step']['table'][f'{s}{k}'][1]}/{res['one_step']['table'][f'{s}{k}'][0]}"
               for k in range(9)]
        lines.append(f"    {'dead ' if s == 'B' else 'alive'} " + "  ".join(row))
    fw = np.array(res["rollout"]["first_wrong"])
    T = res["rollout"]["steps"]
    lines.append(f"rollout of {len(fw)} boards for {T} generations: all right {100 * np.mean(fw > T):.1f}%, "
                 f"median first wrong {np.median(fw):.0f}, right through 10 / 20: "
                 f"{100 * np.mean(fw > 10):.1f}% / {100 * np.mean(fw > 20):.1f}%")
    ch = np.array(res["rollout"]["changing"])
    lines.append(f"  the true boards still change at generation 10 / 20 / 40: {100 * np.mean(ch >= 10):.1f}% / "
                 f"{100 * np.mean(ch >= 20):.1f}% / {100 * np.mean(ch >= T):.1f}% (oscillators count as changing); "
                 f"generations right in a row, summed over boards: {int(np.minimum(fw - 1, T).sum())} of {len(fw) * T}")
    lines.append(f"gliders (4 orientations, {res['gliders']['steps']} generations): first wrong {res['gliders']['first_wrong']}")
    return "\n".join(lines)


def compare(path_a, path_b):
    a, b = json.loads(Path(path_a).read_text()), json.loads(Path(path_b).read_text())
    print(f"A = {a['ckpt']}\nB = {b['ckpt']}")
    print(paired_rate_report("board exact", np.array(a["one_step"]["exact"]), np.array(b["one_step"]["exact"])))
    fa, fb = np.array(a["rollout"]["first_wrong"]), np.array(b["rollout"]["first_wrong"])
    T = a["rollout"]["steps"]
    print(paired_rate_report(f"rollout {T}", (fa > T).astype(float), (fb > T).astype(float)))
    print(paired_rate_report("rollout 10", (fa > 10).astype(float), (fb > 10).astype(float)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="?")
    p.add_argument("--rule", default=life.CONWAY)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--rollouts", type=int, default=500)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--glider_steps", type=int, default=40)
    p.add_argument("--greedy", action="store_true")  # decode the answers instead of teacher forcing
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    if a.compare:
        return compare(*a.compare)
    model, tok = load_model(a.ckpt, "cuda")
    res = {"ckpt": a.ckpt, "rule": a.rule, "greedy": a.greedy, "one_step": one_step(model, tok, a.n, a.rule, a.greedy)}
    starts = [life.random_start(np.random.default_rng(ROLLOUT_SEED_START + i))[1] for i in range(a.rollouts)]
    res["rollout"] = {"steps": a.steps, "first_wrong": rollout(model, tok, starts, a.steps, a.rule, a.greedy),
                      "changing": [changing(b, a.steps, a.rule) for b in starts]}
    res["gliders"] = {"steps": a.glider_steps,
                      "first_wrong": rollout(model, tok, gliders(), a.glider_steps, a.rule, a.greedy)}
    print(summarize(res))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
