"""Evaluate and compare stage-12 runs (table QA, and paired comparisons of any per-item result files).

  run      greedy answers on a table set: exact match, and with teacher forcing the miss 1 - P(gold answer), its nll
           and the smallest logit margin over the answer's tokens (cube_margin.measures), one JSON line per item;
  compare  B - A on the items both files hold (same ids: e.g. question-after vs question-before runs), per subset and
           overall, 95% intervals from a bootstrap over clusters (a table: the id up to its first '-');
  gap      within one file, subset Y - subset X on the same tables (e.g. lookup2-far - lookup2-near);
  block    which attention a prefix-LM model uses: with teacher forcing, the miss and nll of the gold answer with the
           prompt intact and with one kind of attention cut (squad_order.attn_forward): t->q (table tokens attending to
           question tokens), q->t, t->t right (table tokens attending to later table tokens) and right (every prompt
           token attending to a later one: the model run causally). Blocked - intact per subset, bootstrap over tables.
           With the question after the table, t->q and t->t right are the rightward attention only a prefix LM has; on
           a causal model every rightward cut changes nothing (a null control of the masking).

    uv run python scripts/table_eval.py run ckpt/12a-table-causal-after-1m.pt --set table-after-eval \
        --out runs/table/12a-table-causal-after-1m.jsonl
    uv run python scripts/table_eval.py compare runs/table/A.jsonl runs/table/B.jsonl
    uv run python scripts/table_eval.py gap runs/table/A.jsonl lookup2-near lookup2-far
    uv run python scripts/table_eval.py block ckpt/A.pt --set table-labeled-after-eval --limit 13000 --out runs/table/A-block.json
    uv run python scripts/table_eval.py compare runs/qa/A/squad-val.jsonl runs/qa/B/squad-before-val.jsonl --keys em f1
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cube_margin import measures
from pinwheel.qa import answer_ids, greedy_answers, load_set, prompt_ids
from pinwheel.tokenizer import chat_template
from pinwheel.interp.common import cluster_boot, load_ckpt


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
    lo, hi = cluster_boot(diffs, clusters, gen, n)
    return torch.tensor(diffs, dtype=torch.float64).mean(0), lo, hi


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


CUTS = ("t->q", "q->t", "t->t right", "right")


def sides(tok, it):
    """Prompt ids and, per prompt token, 't' (the table), 'q' (the question line) or '' (special tokens, blank lines)."""
    text = it["question"]
    assert text.count("| name |") == 1 and text.count("Question: ") == 1, \
        "the cut test knows one table and one question (not the reread and double orders)"
    if text.startswith("Question: "):  # question before: "Question: <q>\n\n<table>"
        cut = text.index("\n\n")
        side = lambda a: "q" if a < cut else "t"
    else:  # question after: "<table>\n\nQuestion: <q>"
        cut = text.rindex("\n\nQuestion: ")
        side = lambda a: "t" if a < cut else "q"
    c = chat_template(tok)
    enc = tok.encode(text + c.sep)
    ids = prompt_ids(tok, "", text)
    assert ids == c.head + enc.ids + c.tail, "prompt is not <template head> text <template tail>"
    return ids, [""] * len(c.head) + [side(a) if text[a:b].strip() else "" for a, b in enc.offsets] + [""] * len(c.tail)


@torch.no_grad()
def block(args):
    import squad_order
    from pinwheel import model as M

    import torch.nn.functional as F

    M.Attention.forward = squad_order.attn_forward
    model, _, tok = load_ckpt(args.ckpt, args.device)
    its = load_set(args.set, args.limit)
    rows = [(it["id"].split("-")[0], it["subset"], *sides(tok, it), answer_ids(tok, it["answers"][0])) for it in its]
    res = {}
    for cond in ("intact",) + CUTS:
        vals = []
        for k in range(0, len(rows), args.batch_size):
            batch = rows[k:k + args.batch_size]
            T = max(len(p) + len(a) for *_, p, _, a in batch)
            x = torch.zeros(len(batch), T, dtype=torch.long)
            extra = torch.ones(len(batch), 1, T, T, dtype=torch.bool)
            later = torch.ones(T, T, dtype=torch.bool).triu(1)  # [query, key]: the key comes after the query
            for j, (*_, p, side, a) in enumerate(batch):
                x[j, :len(p) + len(a)] = torch.tensor(p + a)
                st = torch.tensor([c == "t" for c in side] + [False] * (T - len(side)))
                sq = torch.tensor([c == "q" for c in side] + [False] * (T - len(side)))
                cut = {"intact": torch.zeros(T, T, dtype=torch.bool), "t->q": st[:, None] & sq[None, :],
                       "q->t": sq[:, None] & st[None, :], "t->t right": st[:, None] & st[None, :] & later,
                       "right": later}[cond]
                extra[j, 0] &= ~cut
            squad_order.EXTRA = extra.to(args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                h = model.hidden(x.to(args.device))  # the output head runs only on the answer positions (151k vocab, stage 13)
                lgs = [F.linear(h[j, len(p) - 1:len(p) + len(a) - 1], model.tok_emb.weight).float()
                       for j, (*_, p, _, a) in enumerate(batch)]
            for (*_, p, _, a), lg in zip(batch, lgs):
                nll = -F.log_softmax(lg, -1).gather(1, torch.tensor(a, device=lg.device)[:, None]).sum()
                vals.append([float(-torch.expm1(-nll)), float(nll)])
        res[cond] = vals
    gen = torch.Generator().manual_seed(0)
    base = torch.tensor(res["intact"], dtype=torch.float64)
    out = {"intact": {}}
    print(f"--- {args.ckpt} on {args.set}: {len(rows)} items; miss = 1 - P(answer), nll in nats; "
          f"blocked - intact, 95% interval over tables ---")
    groups = defaultdict(list)
    for i, (_, subset, *_) in enumerate(rows):
        groups["all"].append(i)
        groups[subset].append(i)
    names = ["all"] + sorted(k for k in groups if k != "all")
    for name in names:
        out["intact"][name] = base[groups[name]].mean(0).tolist()
    for cond in CUTS:
        d = torch.tensor(res[cond], dtype=torch.float64) - base
        out[cond] = {}
        print(f"  {cond}")
        for name in names:
            ix = groups[name]
            mean, lo, hi = boot(d[ix].tolist(), [rows[i][0] for i in ix], gen)
            out[cond][name] = {"diff": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
            print(f"    {name:14s} n {len(ix):6d}  intact miss {base[ix, 0].mean():.4f}  "
                  f"miss {mean[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]  nll {mean[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


def curves(args):
    """Each dev subset's answer loss over training (logged by sft --dev_by_subset) for runs side by side: the first step
    at which it falls below --below (when that question type was learned), then the loss every --every steps."""
    logs = {}
    for path in args.logs:
        name = Path(path).parent.name.removeprefix("12a-table-labeled-")
        logs[name] = [r for r in map(json.loads, open(path)) if any(k.startswith("dev_loss:") for k in r)]
    subsets = sorted({k.split(":", 1)[1] for rows in logs.values() for r in rows for k in r if k.startswith("dev_loss:")})
    width = max(14, *map(len, logs))
    print(f"--- first step with dev loss below {args.below} nats (-: never), and the last loss ---")
    print(f"  {'subset':14s} " + "  ".join(f"{n:>{width}s}" for n in logs))
    for s in subsets:
        cells = []
        for rows in logs.values():
            hit = next((r["step"] for r in rows if r.get(f"dev_loss:{s}", float("inf")) < args.below), "-")
            cells.append(f"{hit} ({rows[-1][f'dev_loss:{s}']:.3f})" if rows else "")
        print(f"  {s:14s} " + "  ".join(f"{c:>{width}s}" for c in cells))
    print(f"--- dev loss every {args.every} steps ---")
    for s in subsets:
        for name, rows in logs.items():
            pts = " ".join(f"{r[f'dev_loss:{s}']:.2f}" for r in rows if r["step"] % args.every == 0 or r is rows[-1])
            print(f"  {s:14s} {name:{width}s} {pts}")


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
    b = sub.add_parser("block")
    b.add_argument("ckpt")
    b.add_argument("--set", required=True)
    b.add_argument("--out", default="")
    b.add_argument("--limit", type=int)
    b.add_argument("--batch_size", type=int, default=32)
    b.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    v = sub.add_parser("curves")
    v.add_argument("logs", nargs="+", help="runs/<run>/log.jsonl of sft runs with --dev_by_subset")
    v.add_argument("--below", type=float, default=0.1)
    v.add_argument("--every", type=int, default=250)
    args = ap.parse_args()
    {"run": run, "compare": compare, "gap": gap, "block": block, "curves": curves}[args.cmd](args)


if __name__ == "__main__":
    main()
