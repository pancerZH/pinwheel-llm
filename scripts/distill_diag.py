"""Stage 14m: why a more accurate planted teacher (14k's scoped probes) gave worse students than 14j's binary probes.
On the training positions the students learned from (the first --n of {prefix}-train-16384), per teacher:

  entropy     of its distribution over the 64 squares (column then row, renormalized), its top probability and the
              margin to the second: how hard the teacher is (the students saw only its greedy answer)
  base nll    -log p_base(label) under the unmodified model, and how often the label is the base's own greedy move:
              how far the labels pull from what the model already prefers
  obeys       the label is legal by the new rule; engine: it is the engine's answer

and, for each pair of teachers, how often their labels agree and, where they differ, the same numbers on the
differing positions only. Then on the held-out eval positions, per student (teacher=ckpt): how often its greedy move
is its teacher's greedy move (does it learn its teacher, or something easier?), and the other teachers'.

    uv run python scripts/distill_diag.py ckpt/10e-quint-canon-120k.pt \\
        --teachers binary=runs/interp/plant-10e.probes.pt,scoped=runs/interp/plant14k-10e.probes.pt \\
        --students binary=ckpt/14j-lora1-1024.pt,scoped=ckpt/14k-lora1-1024.pt --out runs/interp/distill14m.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt
from pinwheel.interp.othello import boards
from pinwheel.interp.skill import OthelloSet, othello_scores
from pinwheel.othello import sq_name
from pinwheel.qa import load_set

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, THETA, Planted, to_device, wiring  # noqa: E402
from hrule_data import PREFIX, rule_sets  # noqa: E402


def answers(model, tok, items, probes=None, rule="two", beta=10.0, kappa=8.0, chunk=500):
    """Greedy squares (N,) (-1: malformed) and log-probabilities of the 64 squares (N, 64), of the model as it is or
    with the circuit of these probes planted (as plant_distill_data.py)."""
    greedy, lp = [], []
    for i in range(0, len(items), chunk):
        data = OthelloSet(tok, items[i : i + chunk])
        m = Planted(model, probes, data.x.size(1), data.col_ids, data.row_ids)
        if probes is not None:
            m.cfg = {"W": wiring(LINES[rule], probes.get("layout", "fwd")).cuda(), "theta": THETA[rule],
                     "kappa": kappa, "beta": beta, "oracle_g": None, "perm": None}
        with torch.no_grad():
            sc = othello_scores(m, data, batch_size=len(data.x), keep_lp=True)
        greedy.append(torch.tensor(sc["_greedy"])), lp.append(sc["_lp"])
    return torch.cat(greedy), torch.log_softmax(torch.cat(lp), -1)  # renormalized over the squares


def label_stats(label, lp_t, lp_base, base_greedy, new, engine, mask):
    """Mean statistics of one teacher's labels over the positions in mask (bool (N,))."""
    m = mask & (label >= 0)
    lab = label.clamp(min=0)
    p = lp_t.exp()
    top2 = p.topk(2, -1).values
    nll = -lp_base.gather(1, lab[:, None])[:, 0]
    rank = (lp_base > lp_base.gather(1, lab[:, None])).sum(-1).float()
    f = lambda v: v[m].float().mean().item()  # noqa: E731
    return {"n": int(m.sum()), "entropy": f(-(p * lp_t.clamp(min=-60)).sum(-1)), "top_p": f(top2[:, 0]),
            "margin": f(top2[:, 0] - top2[:, 1]), "base_nll": f(nll), "base_rank": f(rank),
            "is_base_greedy": f(lab == base_greedy), "obeys": f(new.gather(1, lab[:, None])[:, 0]),
            "engine": f(lab == engine)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--teachers", required=True, help="name=probes,...")
    ap.add_argument("--students", default="", help="teacher name=ckpt,... (a name may repeat)")
    ap.add_argument("--rule", default="two")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    model, _, tok = load_ckpt(args.ckpt, "cuda")
    teachers = {k: to_device(torch.load(v), "cuda") for k, v in (s.split("=") for s in args.teachers.split(","))}
    pre = PREFIX[args.rule]
    out = {"args": vars(args), "train": {}, "pairs": {}, "students": {}}

    def sets(items):
        new = torch.tensor([[s in rule_sets(me, opp, args.rule)[0] for s in range(64)] for me, opp in boards(items)])
        square = {sq_name(s): s for s in range(64)}
        return new, torch.tensor([square[it["answers"][0]] for it in items])

    items = load_set(f"{pre}-train-16384")[: args.n]
    new, engine = sets(items)
    base_g, base_lp = answers(model, tok, items)
    labels, lps = {}, {}
    everyone = torch.ones(len(items), dtype=torch.bool)
    for name, probes in teachers.items():
        labels[name], lps[name] = answers(model, tok, items, probes, args.rule)
        out["train"][name] = label_stats(labels[name], lps[name], base_lp, base_g, new, engine, everyone)
        print(f"train, teacher {name}: {out['train'][name]}", flush=True)
    out["train"]["base"] = label_stats(base_g, base_lp, base_lp, base_g, new, engine, everyone)
    print(f"train, the base itself: {out['train']['base']}", flush=True)
    names = list(teachers)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ok = (labels[a] >= 0) & (labels[b] >= 0)
            diff = ok & (labels[a] != labels[b])
            out["pairs"][f"{a}/{b}"] = {"agree": (labels[a] == labels[b])[ok].float().mean().item(),
                                        a: label_stats(labels[a], lps[a], base_lp, base_g, new, engine, diff),
                                        b: label_stats(labels[b], lps[b], base_lp, base_g, new, engine, diff)}
            print(f"pair {a}/{b}: {out['pairs'][f'{a}/{b}']}", flush=True)

    ev = load_set(f"{pre}-eval1000")
    new_e, _ = sets(ev)
    teach_e = {name: answers(model, tok, ev, probes, args.rule)[0] for name, probes in teachers.items()}
    for spec in filter(None, args.students.split(",")):
        name, path = spec.split("=")
        student, _, _ = load_ckpt(path, "cuda")
        g, _ = answers(student, tok, ev)
        del student
        r = {"teacher": name, "obeys": new_e.gather(1, g.clamp(min=0)[:, None])[:, 0].logical_and(g >= 0).float().mean().item()}
        for t, tg in teach_e.items():
            r[f"matches_{t}"] = (g == tg).float().mean().item()
        out["students"][Path(path).stem] = r
        print(f"student {Path(path).stem}: {r}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
