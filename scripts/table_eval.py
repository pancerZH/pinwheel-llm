"""Evaluate and compare stage-12 runs (table QA, and paired comparisons of any per-item result files).

  run      greedy answers on a table set: exact match, and with teacher forcing the miss 1 - P(gold answer), its nll
           and the smallest logit margin over the answer's tokens (cube_margin.measures), one JSON line per item;
  compare  B - A on the items both files hold (same ids: e.g. question-after vs question-before runs), per subset and
           overall, 95% intervals from a bootstrap over clusters (a table: the id up to its first '-');
  gap      within one file, subset Y - subset X on the same tables (e.g. lookup2-far - lookup2-near).

    uv run python scripts/table_eval.py run ckpt/12a-table-causal-after-1m.pt --set table-after-eval \
        --out runs/table/12a-table-causal-after-1m.jsonl
    uv run python scripts/table_eval.py compare runs/table/A.jsonl runs/table/B.jsonl
    uv run python scripts/table_eval.py gap runs/table/A.jsonl lookup2-near lookup2-far
    uv run python scripts/table_eval.py compare runs/qa/A/squad-val.jsonl runs/qa/B/squad-before-val.jsonl --keys em f1
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from cube_margin import measures
from pinwheel.qa import answer_ids, greedy_answers, load_set, prompt_ids


def run(args):
    model, _, tok = load_ckpt(args.ckpt, args.device)
    its = load_set(args.set, args.limit)
    prompts = [prompt_ids(tok, it["context"], it["question"]) for it in its]
    preds = greedy_answers(model, tok, prompts, batch_size=args.batch_size, max_new_tokens=8)
    rows = [(i, it["subset"], p, answer_ids(tok, it["answers"][0])) for i, (it, p) in enumerate(zip(its, prompts))]
    m = measures(model, rows, args.batch_size, args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for it, pred, (miss, nll, margin) in zip(its, preds, m.tolist()):
            f.write(json.dumps({"id": it["id"], "subset": it["subset"], "pred": pred,
                                "em": float(pred.strip() == it["answers"][0]), "miss": miss, "nll": nll,
                                "margin": margin}) + "\n")
    summary(args.out, ("em", "miss"))


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def summary(path, keys):
    rows = list(load(path).values())
    groups = defaultdict(list)
    for r in rows:
        groups[r["subset"]].append(r)
    print(f"--- {path}: {len(rows)} items ---")
    for name, g in [("all", rows)] + sorted(groups.items()):
        print(f"  {name:14s} n {len(g):6d}  " + "  ".join(f"{k} {sum(r[k] for r in g) / len(g):.4f}" for k in keys))


def boot(diffs, clusters, gen, n=1000):
    """Mean of diffs (items x keys) and its 95% interval, resampling clusters."""
    ids = sorted(set(clusters))
    index = {c: i for i, c in enumerate(ids)}
    cl = torch.tensor([index[c] for c in clusters])
    d = torch.tensor(diffs, dtype=torch.float64)
    per = torch.zeros(len(ids), d.shape[1], dtype=torch.float64).index_add_(0, cl, d)
    cnt = torch.zeros(len(ids), dtype=torch.float64).index_add_(0, cl, torch.ones(len(cl), dtype=torch.float64))
    bs = []
    for _ in range(n):
        ix = torch.randint(len(ids), (len(ids),), generator=gen)
        bs.append(per[ix].sum(0) / cnt[ix].sum())
    bs = torch.stack(bs)
    return d.mean(0), bs.quantile(0.025, 0), bs.quantile(0.975, 0)


def report(label, pairs, keys, gen):
    """pairs: (cluster, subset, a row, b row); prints b - a per subset and overall."""
    groups = defaultdict(list)
    for p in pairs:
        groups["all"].append(p)
        groups[p[1]].append(p)
    print(f"--- {label} (95% interval, bootstrap over tables/items) ---")
    out = {}
    for name in ["all"] + sorted(k for k in groups if k != "all"):
        g = groups[name]
        mean, lo, hi = boot([[b[k] - a[k] for k in keys] for _, _, a, b in g], [c for c, *_ in g], gen)
        base = [sum(a[k] for *_, a, _ in g) / len(g) for k in keys]
        out[name] = {k: {"a": base[i], "diff": float(mean[i]), "lo": float(lo[i]), "hi": float(hi[i])}
                     for i, k in enumerate(keys)}
        print(f"  {name:14s} n {len(g):6d}  " + "  ".join(
            f"{k} {base[i]:.4f} {mean[i]:+.4f} [{lo[i]:+.4f}, {hi[i]:+.4f}]" for i, k in enumerate(keys)))
    return out


def compare(args):
    a, b = load(args.a), load(args.b)
    shared = [i for i in a if i in b]
    pairs = [(i.split("-")[0], a[i].get("subset", ""), a[i], b[i]) for i in shared]
    out = report(f"{args.b} - {args.a}, {len(shared)} items", pairs, args.keys, torch.Generator().manual_seed(0))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


def gap(args):
    rows = load(args.file)
    by_table = defaultdict(dict)
    for r in rows.values():
        by_table[r["id"].split("-")[0]][r["subset"]] = r
    pairs = [(t, f"{args.y} - {args.x}", s[args.x], s[args.y]) for t, s in by_table.items() if args.x in s and args.y in s]
    report(f"{args.file}: {args.y} - {args.x} on the same tables", pairs, args.keys, torch.Generator().manual_seed(0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("ckpt")
    r.add_argument("--set", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int)
    r.add_argument("--batch_size", type=int, default=64)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--keys", nargs="+", default=["em", "miss"])
    c.add_argument("--out", default="")
    g = sub.add_parser("gap")
    g.add_argument("file")
    g.add_argument("x")
    g.add_argument("y")
    g.add_argument("--keys", nargs="+", default=["em", "miss"])
    args = ap.parse_args()
    {"run": run, "compare": compare, "gap": gap}[args.cmd](args)


if __name__ == "__main__":
    main()
