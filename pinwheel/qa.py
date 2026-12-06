"""Short-passage reading QA (stage 5): the chat template, SQuAD-style EM / F1, batched greedy answers.

    uv run python -m pinwheel.qa ckpt/<sft run>.pt [--sets squad-val mrqa-ood squad-swap]
    uv run python -m pinwheel.qa --compare <run a> <run b> [--sets ...]
    uv run python -m pinwheel.qa ckpt/<run>.pt --sample 16      # 16 answers per item at temperature 1: pass@k

Test sets are data/tok8192/qa/<set>.jsonl (scripts/qa_data.py). A full run writes every prediction to
runs/qa/<run>/<set>.jsonl and one row per set to runs/qa.tsv; --compare pairs two runs item by item. With --sample
every sample's EM and F1 go to runs/qa/<run>/<set>.sample<n>.jsonl.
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

from pinwheel import tasks
from pinwheel.tokenizer import chat_template
from pinwheel.bench import paired_diff_test

QA_DIR = Path("data/tok8192/qa")
SETS = ("squad-val", "mrqa-ood", "squad-swap")
MAX_ANSWER_TOKENS = 32  # greedy budget, also kept free when test passages are filtered by length
PUNCT = set(string.punctuation)


def prompt_ids(tok, context, question):
    """<|bos|><|user|>{context}\\n\\nQuestion: {question}<|end|><|assistant|> (Qwen3: tokenizer.chat_template), or just
    the question without context."""
    return prompt_ids_batch(tok, [(context, question)])[0]


def prompt_ids_batch(tok, pairs):
    """prompt_ids of many (context, question) pairs at once: the tokenizer runs them in parallel."""
    c = chat_template(tok)
    texts = [(f"{context}\n\nQuestion: {question}" if context else question) + c.sep for context, question in pairs]
    return [c.head + e.ids + c.tail for e in tok.encode_batch(texts)]


def answer_ids(tok, answer):
    """The answer after a space, so it is cut into the same tokens as inside the passage, then <|end|>."""
    return answer_ids_batch(tok, [answer])[0]


def answer_ids_batch(tok, answers):
    end = chat_template(tok).end
    return [e.ids + [end] for e in tok.encode_batch([" " + a.strip() for a in answers])]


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


def score_item(it, pred):
    """(EM, F1) of a prediction for an item; a reasoning item (pinwheel.tasks) scores 1 for both if it is solved."""
    if "task" in it:
        ok = float(tasks.check(it, pred))
        return ok, ok
    return score(pred, it["answers"])


# The decoding cache's budget in elements: 2**18 tokens of the stage-2 model (10 layers x 5 kv heads x 64 dims, keys and
# values), about 3.4 GB in bf16. A Qwen3 token caches 9 times as much (28 layers x 8 x 128), so it gets 9 times fewer.
CACHE_ELEMENTS = 2**18 * 2 * 10 * 5 * 64


@torch.no_grad()
def answer_tokens(model, tok, prompts, batch_size=64, max_new_tokens=MAX_ANSWER_TOKENS, temperature=0.0,
                  generator=None, batch_tokens=None):
    """The answer to every prompt (lists of token ids): up to and including <|end|>, or max_new_tokens without it.

    Greedy at temperature 0, else sampled. Prompts sorted by length are decoded together while the batch's cache
    (rows x the longest prompt plus max_new_tokens) stays within batch_tokens (default: CACHE_ELEMENTS over what one
    token caches); batch_size distinct prompts of one length are prefilled together (GPT.generate_ragged).
    """
    if batch_tokens is None:
        c = model.cfg
        batch_tokens = CACHE_ELEMENTS // (2 * c.n_layer * c.n_kv_head * c.attn_head_dim())
    device = next(model.parameters()).device
    end = chat_template(tok).end
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    k = 0
    while k < len(order):
        n = 1
        while k + n < len(order) and (n + 1) * (len(prompts[order[k + n]]) + max_new_tokens) <= batch_tokens:
            n += 1
        chunk, k = order[k : k + n], k + n
        steps, done = [], torch.zeros(len(chunk), dtype=torch.bool, device=device)
        for t in model.generate_ragged([prompts[i] for i in chunk], max_new_tokens, temperature=temperature,
                                       generator=generator, prefill_rows=batch_size):
            steps.append(t)
            done |= t == end
            if done.all():
                break
        for i, ids in zip(chunk, torch.stack(steps, 1).tolist()):
            out[i] = ids[: ids.index(end) + 1] if end in ids else ids
    return out


def answer_text(tok, ids):
    end = chat_template(tok).end
    return tok.decode(ids[:-1] if ids and ids[-1] == end else ids).strip()


def greedy_answers(model, tok, prompts, batch_size=64, max_new_tokens=MAX_ANSWER_TOKENS):
    """The greedy answer to every prompt, as text without <|end|>."""
    return [answer_text(tok, ids) for ids in answer_tokens(model, tok, prompts, batch_size, max_new_tokens)]


def pass_at_k(n, c, k):
    """The chance that k of n samples, c of them right, include a right one (the unbiased estimator of Chen et al.)."""
    return 1.0 if n - c < k else 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def sample_evaluate(model, tok, items, n, batch_size=64, seed=0, max_new_tokens=MAX_ANSWER_TOKENS):
    """n answers per item at temperature 1: one row per item with every sample's EM and F1."""
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    prompts = [prompt_ids(tok, it["context"], it["question"]) for it in items]
    ids = answer_tokens(model, tok, [p for p in prompts for _ in range(n)], batch_size, max_new_tokens,
                        temperature=1.0, generator=gen)
    rows = []
    for j, it in enumerate(items):
        scores = [score_item(it, answer_text(tok, a)) for a in ids[j * n : (j + 1) * n]]
        rows.append({"id": it["id"], "subset": it.get("subset", ""), "em": [e for e, _ in scores],
                     "f1": [f for _, f in scores]})
    return rows


def summarize_samples(rows, ks=(1, 2, 4, 8, 16)):
    """Percent, macro over subsets: mean F1 of a sample, pass@k on EM, best F1 among the first k samples, and the
    share of items whose first 8 samples all score the same F1 (a GRPO group of 8 there gives no gradient)."""
    n = len(rows[0]["f1"])
    ks = [k for k in ks if k <= n]
    metrics = {"f1": lambda r: sum(r["f1"]) / n,
               "same8": lambda r: float(len(set(r["f1"][:8])) == 1)}
    for k in ks:
        metrics[f"pass@{k}"] = lambda r, k=k: pass_at_k(n, int(sum(r["em"])), k)
        metrics[f"best{k}_f1"] = lambda r, k=k: max(r["f1"][:k])
    groups = by_subset(rows).values()
    return {name: 100 * sum(sum(map(m, g)) / len(g) for g in groups) / len(groups) for name, m in metrics.items()}


def load_set(name, limit=None):
    with open(QA_DIR / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f][:limit]


def iter_set(name):
    """The items of a set one at a time, so a large one need not be held in memory as dicts."""
    with open(QA_DIR / f"{name}.jsonl") as f:
        yield from map(json.loads, f)


def evaluate(model, tok, items, batch_size=64, max_new_tokens=MAX_ANSWER_TOKENS):
    """One row per item: prediction, EM, F1; on the swap set also `stale`, whether it gave the replaced answer."""
    preds = greedy_answers(model, tok, [prompt_ids(tok, it["context"], it["question"]) for it in items], batch_size,
                           max_new_tokens)
    rows = []
    for it, pred in zip(items, preds):
        em, f = score_item(it, pred)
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
    p.add_argument("--sample", type=int, help="n answers per item at temperature 1 (pass@k) instead of greedy")
    p.add_argument("--max_new_tokens", type=int, default=MAX_ANSWER_TOKENS, help="answer budget (64 for summaries)")
    p.add_argument("--quant", help="a pinwheel.quant scheme (int8, int4-g32, ...); results go under <run>-<scheme>")
    args = p.parse_args()
    if args.compare:
        compare(*args.compare, sets=args.sets)
        return
    if not args.ckpt:
        p.error("ckpt is required unless --compare is given")

    model, tok = load_checkpoint(args.ckpt, quant=args.quant)
    run = Path(args.ckpt).stem + (f"-{args.quant}" if args.quant else "")
    for name in args.sets:
        t0 = time.time()
        if args.sample:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rows = sample_evaluate(model, tok, load_set(name, args.limit), args.sample, args.batch_size,
                                       max_new_tokens=args.max_new_tokens)
            s = summarize_samples(rows)
            print(f"{name}: n {len(rows)} x {args.sample} samples ({time.time() - t0:.0f} s)  "
                  + "  ".join(f"{k} {v:.2f}" for k, v in s.items()))
            if args.limit is None:
                out = Path("runs/qa") / run
                out.mkdir(parents=True, exist_ok=True)
                with open(out / f"{name}.sample{args.sample}.jsonl", "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows = evaluate(model, tok, load_set(name, args.limit), args.batch_size, args.max_new_tokens)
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
