"""The cube below the 100% ceiling: how sure the model is of the teacher's whole answer, per CFOP stage.

Closed-loop solving is 1000/1000 with the teacher's exact moves for every coexistence model, so the solve rate cannot
tell two of them apart. Here each teacher answer ("<Stage>: <moves>" then <|end|>) on held-out cubes (the eval seeds of
cube_eval.py, disjoint from train and dev) is scored token by token with teacher forcing:
  - miss: 1 - P(the whole teacher answer), the probability mass that sampling would put on anything else;
  - nll: -log P(the whole teacher answer), in nats;
  - margin: the smallest logit gap over the answer's tokens between the teacher's token and the best other one (how
    close greedy decoding came to leaving the teacher's path).
The first checkpoint is the baseline; each other one is compared with it on the same answers, the difference's 95%
interval from a bootstrap over cubes (the stages of a cube are not independent).

    uv run python scripts/cube_margin.py ckpt/10e-quint-canon-120k.pt ckpt/10b-quint-canon.pt \
        ckpt/11d-quint-bidir-canon-120k.pt --out runs/cube/margin-10e-10b-11d.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from cube_eval import EVAL_SEED_START
from pinwheel import cube
from pinwheel.qa import answer_ids, prompt_ids

MEASURES = ("miss", "nll", "margin")


def items(n_cubes, tok):
    """(cube index, stage, prompt ids, answer ids) for every stage the teacher solves on the held-out cubes."""
    out = []
    for i in range(n_cubes):
        st = cube.random_state(random.Random(EVAL_SEED_START + i))
        for sb, stage, moves in cube.solve_cfop(st):
            out.append((i, stage, prompt_ids(tok, cube.state_text(sb), cube.QUESTION),
                        answer_ids(tok, cube.answer_text(stage, moves))))
    return out


@torch.no_grad()
def measures(model, rows, batch_size, device):
    """Per answer: (miss, nll, margin). Rows are right-padded; each row's prompt is its own prefix."""
    out = []
    for k in range(0, len(rows), batch_size):
        batch = rows[k:k + batch_size]
        seqs = [p + a for _, _, p, a in batch]
        T = max(map(len, seqs))
        x = torch.zeros(len(seqs), T, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x.to(device)).float()
        for j, (_, _, p, a) in enumerate(batch):
            lg = logits[j, len(p) - 1:len(p) + len(a) - 1]  # the logits that predict each answer token
            tgt = torch.tensor(a, device=lg.device)
            nll = -F.log_softmax(lg, -1).gather(1, tgt[:, None]).sum()
            other = lg.scatter(1, tgt[:, None], float("-inf")).max(1).values
            margin = (lg.gather(1, tgt[:, None])[:, 0] - other).min()
            out.append((float(-torch.expm1(-nll)), float(nll), float(margin)))
    return torch.tensor(out, dtype=torch.float64)


def boot_diff(d, cubes, gen, n=1000):
    """95% interval of the mean difference, resampling cubes."""
    ids = cubes.unique()
    per = torch.stack([d[cubes == c].sum(0) for c in ids])
    cnt = torch.tensor([float((cubes == c).sum()) for c in ids], dtype=torch.float64)
    boot = []
    for _ in range(n):
        ix = torch.randint(len(ids), (len(ids),), generator=gen)
        boot.append(per[ix].sum(0) / cnt[ix].sum())
    boot = torch.stack(boot)
    return boot.quantile(0.025, 0), boot.quantile(0.975, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--cubes", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    res, rows = {}, None
    for ck in args.ckpts:
        model, _, tok = load_ckpt(ck, args.device)
        if rows is None:
            rows = items(args.cubes, tok)
            print(f"--- {args.cubes} held-out cubes (seeds from {EVAL_SEED_START}), {len(rows)} teacher answers ---")
        res[ck] = measures(model, rows, args.batch_size, args.device)
        del model
    stages = [s for s in cube.STAGES if any(r[1] == s for r in rows)]
    cubes = torch.tensor([r[0] for r in rows])
    groups = {"all": torch.ones(len(rows), dtype=torch.bool)}
    groups.update({s: torch.tensor([r[1] == s for r in rows]) for s in stages})

    print("  mean per answer: miss = 1 - P(teacher answer) | nll (nats) | min logit margin  [and answers with margin < 2]")
    report = {"cubes": args.cubes, "n": {g: int(m.sum()) for g, m in groups.items()}, "mean": {}, "vs_base": {}}
    for ck, r in res.items():
        report["mean"][ck] = {}
        print(f"  {Path(ck).stem}")
        for g, m in groups.items():
            mean = r[m].mean(0).tolist()
            low = float((r[m][:, 2] < 2).double().mean())
            report["mean"][ck][g] = mean + [low]
            print(f"    {g:8s} miss {mean[0]:.2e}  nll {mean[1]:.2e}  margin {mean[2]:6.2f}  [<2: {100 * low:.2f}%]")
    base = args.ckpts[0]
    gen = torch.Generator().manual_seed(0)
    for ck in args.ckpts[1:]:
        print(f"--- {Path(ck).stem} minus {Path(base).stem} (95% interval, bootstrap over cubes) ---")
        report["vs_base"][ck] = {}
        for g, m in groups.items():
            d = res[ck][m] - res[base][m]
            lo, hi = boot_diff(d, cubes[m], gen)
            mean = d.mean(0)
            report["vs_base"][ck][g] = {"diff": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
            print(f"    {g:8s} " + "   ".join(f"{k} {mean[i]:+.2e} [{lo[i]:+.2e}, {hi[i]:+.2e}]"
                                             for i, k in enumerate(MEASURES)))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
