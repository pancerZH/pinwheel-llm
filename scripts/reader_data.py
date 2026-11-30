"""A broader reading-QA training set for the in-browser reader (stage 5g), and two test sets for what it should fix.

    uv run python scripts/reader_data.py

reader-train     SQuAD 2.0 train, answerable and unanswerable questions (the squad-dev articles left out), plus the
                 paragraph passages of Natural Questions and HotpotQA from the MRQA 2019 train sets, cleaned of MRQA's
                 markup. An unanswerable question's answer is NO_ANSWER. Questions are lower-cased and lose their "?"
                 at random, as people type them (Natural Questions are search queries already).
squad2-unans     the unanswerable questions of SQuAD 2.0 validation: the right answer is NO_ANSWER
squad-val-lower  squad-val with the questions lower-cased and without the question mark
Licenses: SQuAD 2.0 CC BY-SA 4.0, Natural Questions CC BY-SA 3.0, HotpotQA CC BY-SA 4.0.
"""

import json
import random
import re

from qa_data import CONTEXT, DEV_EVERY, read, squad

from pinwheel.qa import MAX_ANSWER_TOKENS, QA_DIR, answer_ids, load_set, prompt_ids
from pinwheel.tokenizer import load_tokenizer

NO_ANSWER = "unanswerable"
SEED = 0


def squad2(split):
    rows = read("rajpurkar/squad_v2", f"squad_v2/{split}-00000-of-00001.parquet")
    return [{"id": r["id"], "subset": "SQuAD2", "title": r["title"], "context": r["context"], "question": r["question"],
             "answers": list(r["answers"]["text"]) or [NO_ANSWER]} for r in rows]


def detokenize(s):
    """Natural Questions in MRQA is split into tokens: 'Mumbai , Maharashtra ( India )' -> 'Mumbai, Maharashtra (India)'."""
    s = re.sub(r" ([,.;:!?%)\]}]|'s|n't)", r"\1", s)
    s = re.sub(r"([(\[{$]) ", r"\1", s)
    return s.replace(" -- ", " – ")


def mrqa_train(subset, shards):
    out = []
    for i in shards:
        for r in read("mrqa-workshop/mrqa", f"plain_text/train-0000{i}-of-00009.parquet"):
            if r["subset"] != subset:
                continue
            ctx, answers = r["context"], list(r["answers"])
            if subset.startswith("NaturalQuestions"):
                if not ctx.startswith("<P>"):  # tables and lists read badly as plain text
                    continue
                ctx = detokenize(re.sub(r"</?[A-Za-z][^>]*>", " ", ctx))
                answers = [detokenize(a) for a in answers]
            else:  # HotpotQA: "[PAR] [TLE] title [SEP] text" for each of its paragraphs
                ctx = re.sub(r"\[PAR\] \[TLE\] (.*?) \[SEP\]", r" \1:", ctx)
            ctx = " ".join(ctx.split())
            answers = [a for a in answers if a and a in ctx]
            if answers:
                out.append({"id": r["qid"], "subset": subset.removesuffix("Short"), "context": ctx,
                            "question": r["question"], "answers": answers})
    return out


def casual(question, rng):
    """The question as people often type it: half the time lower-cased, half the time without '?'."""
    if rng.random() < 0.5:
        question = question.lower()
    if rng.random() < 0.5:
        question = question.rstrip(" ?")
    return question


def main():
    tok = load_tokenizer("data/tok8192/tokenizer.json")
    rng = random.Random(SEED)
    titles = sorted({it["title"] for it in squad("train")})
    dev_titles = set(titles[::DEV_EVERY])  # squad-dev of scripts/qa_data.py
    train_fits = lambda it: (len(prompt_ids(tok, it["context"], it["question"]))
                             + len(answer_ids(tok, it["answers"][0])) <= CONTEXT)
    test_fits = lambda it: len(prompt_ids(tok, it["context"], it["question"])) <= CONTEXT - MAX_ANSWER_TOKENS

    parts = {"SQuAD2": [it for it in squad2("train") if it["title"] not in dev_titles],
             "NaturalQuestions": mrqa_train("NaturalQuestionsShort", (7, 8)),
             "HotpotQA": mrqa_train("HotpotQA", (6, 7))}
    train = []
    for name, items in parts.items():
        kept = [it for it in items if train_fits(it)]
        print(f"{name}: {len(kept)} of {len(items)} fit, {sum(it['answers'][0] == NO_ANSWER for it in kept)} unanswerable")
        train += kept
    for it in train:
        if it["subset"] != "NaturalQuestions":
            it["question"] = casual(it["question"], rng)
    rng.shuffle(train)

    sets = {"reader-train": train,
            "squad2-unans": [it for it in squad2("validation") if it["answers"] == [NO_ANSWER] and test_fits(it)],
            "squad-val-lower": [{**it, "question": it["question"].lower().rstrip(" ?")} for it in load_set("squad-val")]}
    for name, items in sets.items():
        with open(QA_DIR / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in items)
        print(f"{name}: {len(items)} items")


if __name__ == "__main__":
    main()
