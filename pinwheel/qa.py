"""Short-passage reading QA (stage 5): the chat template, SQuAD-style EM / F1, batched greedy answers.

    uv run python -m pinwheel.qa ckpt/<sft run>.pt [--sets squad-val mrqa-ood squad-swap]
    uv run python -m pinwheel.qa --compare <run a> <run b> [--sets ...]

Test sets are data/tok8192/qa/<set>.jsonl (scripts/qa_data.py). A full run writes every prediction to
runs/qa/<run>/<set>.jsonl and one row per set to runs/qa.tsv; --compare pairs two runs item by item.
"""

import argparse
import json
import math
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from pinwheel.bench import paired_diff_test

QA_DIR = Path("data/tok8192/qa")
SETS = ("squad-val", "mrqa-ood", "squad-swap")
MAX_ANSWER_TOKENS = 32  # greedy budget, also kept free when test passages are filtered by length
PUNCT = set(string.punctuation)


def prompt_ids(tok, context, question):
    """<|bos|><|user|>{context}\\n\\nQuestion: {question}<|end|><|assistant|>"""
    s = lambda name: tok.token_to_id(f"<|{name}|>")
    return [s("bos"), s("user"), *tok.encode(f"{context}\n\nQuestion: {question}").ids, s("end"), s("assistant")]


def answer_ids(tok, answer):
    """The answer after a space, so it is cut into the same tokens as inside the passage, then <|end|>."""
    return [*tok.encode(" " + answer.strip()).ids, tok.token_to_id("<|end|>")]


def normalize(s):
    """The official SQuAD normalization: lower case, no punctuation, no articles, single spaces."""
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def score(pred, answers):
    """(EM, F1) of a prediction against the best-matching gold answer."""
    return max(float(normalize(pred) == normalize(a)) for a in answers), max(f1(pred, a) for a in answers)


@torch.no_grad()
def greedy_answers(model, tok, prompts, batch_size=64, max_new_tokens=MAX_ANSWER_TOKENS):
    """The greedy answer to every prompt (lists of token ids), up to <|end|>.

    Prompts of the same length share a batch, so there is no padding to mask.
    """
    device = next(model.parameters()).device
    end = tok.token_to_id("<|end|>")
    by_len = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    out = [None] * len(prompts)
    for rows in by_len.values():
        for k in range(0, len(rows), batch_size):
            chunk = rows[k : k + batch_size]
            x = torch.tensor([prompts[i] for i in chunk], device=device)
            steps, done = [], torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for t in model.generate(x, max_new_tokens, temperature=0):
                steps.append(t)
                done |= t == end
                if done.all():
                    break
            for i, ids in zip(chunk, torch.stack(steps, 1).tolist()):
                out[i] = tok.decode(ids[: ids.index(end)] if end in ids else ids).strip()
    return out


def load_set(name, limit=None):
    with open(QA_DIR / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f][:limit]


def evaluate(model, tok, items, batch_size=64):
    """One row per item: prediction, EM, F1; on the swap set also `stale`, whether it gave the replaced answer."""
    preds = greedy_answers(model, tok, [prompt_ids(tok, it["context"], it["question"]) for it in items], batch_size)
    rows = []
    for it, pred in zip(items, preds):
        em, f = score(pred, it["answers"])
        row = {"id": it["id"], "subset": it.get("subset", ""), "pred": pred, "em": em, "f1": f}
        if "orig_answers" in it:
            row["stale"] = score(pred, it["orig_answers"])[0]
        rows.append(row)
    return rows


def by_subset(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["subset"]].append(r)
    return dict(sorted(groups.items()))


def summarize(rows):
    """EM / F1 in percent; with several subsets the headline is their macro average (as MRQA reports)."""
    mean = lambda rs, k: 100 * sum(r[k] for r in rs) / len(rs)
    groups = by_subset(rows)
    s = {"n": len(rows), "em": sum(mean(g, "em") for g in groups.values()) / len(groups),
         "f1": sum(mean(g, "f1") for g in groups.values()) / len(groups)}
    if len(groups) > 1:
        s["subsets"] = {name: round(mean(g, "f1"), 2) for name, g in groups.items()}
    if "stale" in rows[0]:
        s["stale"] = mean(rows, "stale")
    return s


def append_qa_row(run, name, s, path=Path("runs/qa.tsv")):
    if not path.exists():
        path.write_text("run\tdate\tset\tn\tem\tf1\tnotes\n")
    notes = []
    if "subsets" in s:
        notes.append("F1 " + ", ".join(f"{k} {v:.1f}" for k, v in s["subsets"].items()))
    if "stale" in s:
        notes.append(f"stale {s['stale']:.1f}")
    with open(path, "a") as f:
        f.write(f"{run}\t{time.strftime('%Y-%m-%d')}\t{name}\t{s['n']}\t{s['em']:.2f}\t{s['f1']:.2f}\t"
                f"{'; '.join(notes)}\n")


def compare(run_a, run_b, sets=SETS, root=Path("runs/qa")):
    """Paired F1 / EM differences (B - A) per subset, and for the macro average, on the items both runs scored."""
    for name in sets:
        a, b = ({r["id"]: r for r in map(json.loads, open(root / run / f"{name}.jsonl"))} for run in (run_a, run_b))
        shared = [i for i in a if i in b]
        print(f"{name}: {run_b} - {run_a}, {len(shared)} items")
        groups = by_subset([a[i] for i in shared])
        for key in ("f1", "em"):
            diffs = []
            for sub, rows in groups.items():
                d, se, p = paired_diff_test([r[key] for r in rows], [b[r["id"]][key] for r in rows])
                diffs.append((d, se))
                if len(groups) > 1:
                    print(f"  {key} {sub:20s} {100 * d:+6.2f} ± {196 * se:5.2f}  p {p:.3g}  (n {len(rows)})")
            d = sum(x for x, _ in diffs) / len(diffs)
            se = math.sqrt(sum(s * s for _, s in diffs)) / len(diffs)
            p = math.erfc(abs(d / se) / math.sqrt(2)) if se > 0 else 1.0
            print(f"  {key} {'macro' if len(groups) > 1 else 'all':20s} {100 * d:+6.2f} ± {196 * se:5.2f}  p {p:.3g}")


def main():
    from pinwheel.sample import load_checkpoint

    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="?")
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--limit", type=int, help="smoke test: first n items of each set, nothing saved")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    args = p.parse_args()
    if args.compare:
        compare(*args.compare, sets=args.sets)
        return
    if not args.ckpt:
        p.error("ckpt is required unless --compare is given")

    model, tok = load_checkpoint(args.ckpt)
    run = Path(args.ckpt).stem
    for name in args.sets:
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows = evaluate(model, tok, load_set(name, args.limit), args.batch_size)
        s = summarize(rows)
        print(f"{name}: n {s['n']}  EM {s['em']:.2f}  F1 {s['f1']:.2f}"
              + (f"  stale {s['stale']:.1f}" if "stale" in s else "") + f"  ({time.time() - t0:.0f} s)")
        for sub, v in s.get("subsets", {}).items():
            print(f"  {sub:20s} F1 {v:.2f}")
        if args.limit is None:
            out = Path("runs/qa") / run
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f"{name}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            append_qa_row(run, name, s)


if __name__ == "__main__":
    main()
