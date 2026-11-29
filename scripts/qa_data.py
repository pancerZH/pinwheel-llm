"""Reading-QA sets for stage 5 (pinwheel/qa.py), written once to data/tok8192/qa/<set>.jsonl.

    uv run python scripts/qa_data.py

squad-train, squad-dev  SQuAD v1.1 train split by article: every 20th title (sorted) is dev, for tuning SFT
squad-train-a, -b       squad-train in two halves by article (alternate sorted titles), for SFT on one and
                        reinforcement learning or more SFT on the other (stage 5d)
squad-val               SQuAD v1.1 validation: 48 articles the training never sees
mrqa-ood                the six out-of-domain MRQA 2019 test sets, only passages that fit the context window
squad-swap              squad-val questions whose answer (a year, a number or a name) is replaced throughout the
                        passage by another answer of the same kind, from the same article when it has one (so a team
                        tends to become another team); the gold answer moves with it
Every item has id, subset, context, question and answers; swap items also orig_answers, and their subset is the
answer kind (names can still change type: a magazine may become a person; years and numbers cannot). Test passages must
leave MAX_ANSWER_TOKENS free in the 1024-token context; training passages must fit with their answer.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from pinwheel.qa import MAX_ANSWER_TOKENS, QA_DIR, answer_ids, normalize, prompt_ids
from pinwheel.tokenizer import load_tokenizer

CONTEXT = 1024
DEV_EVERY = 20
SEED = 0


def read(repo, name):
    return pq.read_table(hf_hub_download(repo, name, repo_type="dataset")).to_pylist()


def squad(split):
    rows = read("rajpurkar/squad", f"plain_text/{split}-00000-of-00001.parquet")
    return [{"id": r["id"], "subset": "SQuAD", "title": r["title"], "context": r["context"],
             "question": r["question"], "answers": list(r["answers"]["text"])} for r in rows]


def mrqa_ood():
    rows = read("mrqa-workshop/mrqa", "plain_text/test-00000-of-00001.parquet")
    return [{"id": r["qid"], "subset": r["subset"], "context": r["context"], "question": r["question"],
             "answers": list(r["answers"])} for r in rows]


def kind(answer):
    """year, number or name: the answers a swap can replace without breaking the sentence; else None."""
    if re.fullmatch(r"1[0-9]{3}|20[0-9]{2}", answer):
        return "year"
    if re.fullmatch(r"[0-9][0-9,.]*", answer):
        return "number"
    words = answer.split()
    if 1 <= len(words) <= 4 and all(w[0].isupper() for w in words) and not re.search(r"[0-9]", answer):
        return "name"
    return None


def swap(items, seed=SEED):
    """Counterfactual copies of the items with one agreed answer of a known kind that the passage states and the
    question does not. The substitute appears nowhere in the passage and comes from the same article if it can."""
    rng = random.Random(seed)
    keep = [it for it in items if len({normalize(a) for a in it["answers"]}) == 1 and kind(a := it["answers"][0])
            and a in it["context"] and a not in it["question"]]
    pools = defaultdict(list)
    for it in keep:
        a = it["answers"][0]
        pools[kind(a)].append((it["title"], a, normalize(a)))
    out = []
    for it in keep:
        a = it["answers"][0]
        na, context = normalize(a), normalize(it["context"])
        choices = {same: sorted({b for title, b, nb in pools[kind(a)] if (title == it["title"]) == same
                                 and nb not in context and na not in nb and nb not in na}) for same in (True, False)}
        b = rng.choice(choices[True] or choices[False])
        out.append({**it, "id": it["id"] + "-swap", "subset": kind(a), "context": it["context"].replace(a, b),
                    "answers": [b], "orig_answers": it["answers"]})
    return out


def halves(items):
    """Two lists of items whose articles alternate in sorted title order."""
    titles = sorted({it["title"] for it in items})
    first = set(titles[::2])
    return [it for it in items if it["title"] in first], [it for it in items if it["title"] not in first]


def main():
    tok = load_tokenizer(QA_DIR.parent / "tokenizer.json")
    test_fits = lambda it: len(prompt_ids(tok, it["context"], it["question"])) <= CONTEXT - MAX_ANSWER_TOKENS
    train = squad("train")
    titles = sorted({it["title"] for it in train})
    dev_titles = set(titles[::DEV_EVERY])
    train_fits = lambda it: (len(prompt_ids(tok, it["context"], it["question"]))
                             + len(answer_ids(tok, it["answers"][0])) <= CONTEXT)
    val = [it for it in squad("validation") if test_fits(it)]
    sets = {
        "squad-train": [it for it in train if it["title"] not in dev_titles and train_fits(it)],
        "squad-dev": [it for it in train if it["title"] in dev_titles and test_fits(it)],
        "squad-val": val,
        "mrqa-ood": [it for it in mrqa_ood() if test_fits(it)],
        "squad-swap": [it for it in swap(val) if test_fits(it)],
    }
    sets["squad-train-a"], sets["squad-train-b"] = halves(sets["squad-train"])
    QA_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, items in sets.items():
        with open(QA_DIR / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in items)
        meta[name] = {"items": len(items), "subsets": dict(Counter(it["subset"] for it in items))}
        print(name, meta[name])
    meta["note"] = (f"test passages leave {MAX_ANSWER_TOKENS} of {CONTEXT} tokens free; squad-dev = every "
                    f"{DEV_EVERY}th sorted train title ({len(dev_titles)} articles); swap seed {SEED}")
    (QA_DIR / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
