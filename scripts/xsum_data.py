"""One-sentence news summaries (stage 5e): XSum (BBC articles, each with its one-sentence summary) in the QA format.

    uv run python scripts/xsum_data.py

The article is the passage and the question asks what it is about, so pinwheel.sft, pinwheel.qa and pinwheel.grpo
work unchanged; F1 against the summary is a word-overlap score (about ROUGE-1). Writes data/tok8192/qa/:
xsum-sft (articles for SFT), xsum-rl (other articles, prompts for RL), xsum-dev (from validation) and xsum-test
(from test). Only articles whose prompt leaves SUMMARY_TOKENS free in the 1024-token window are kept.
"""

import json
import random

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from pinwheel.qa import QA_DIR, answer_ids, prompt_ids
from pinwheel.tokenizer import load_tokenizer

QUESTION = "What is this article about? Answer in one sentence."
SUMMARY_TOKENS = 64
SIZES = {"xsum-sft": 100_000, "xsum-rl": 20_000, "xsum-dev": 500, "xsum-test": 2_000}


def main():
    tok = load_tokenizer("data/tok8192/tokenizer.json")
    load = lambda split: pq.read_table(hf_hub_download("EdinburghNLP/xsum", f"data/{split}-00000-of-00001.parquet",
                                                       repo_type="dataset")).to_pylist()

    def fitting(rows):
        out = []
        for r in rows:
            item = {"id": r["id"], "context": " ".join(r["document"].split()), "question": QUESTION,
                    "answers": [r["summary"].strip()]}
            if (item["context"] and item["answers"][0]
                    and len(prompt_ids(tok, item["context"], QUESTION)) + SUMMARY_TOKENS <= 1024
                    and len(answer_ids(tok, item["answers"][0])) <= SUMMARY_TOKENS):
                out.append(item)
        return out

    train = fitting(load("train"))
    random.Random(0).shuffle(train)
    sets = {"xsum-sft": train[: SIZES["xsum-sft"]],
            "xsum-rl": train[SIZES["xsum-sft"] : SIZES["xsum-sft"] + SIZES["xsum-rl"]]}
    for name, split in (("xsum-dev", "validation"), ("xsum-test", "test")):
        rows = fitting(load(split))
        random.Random(0).shuffle(rows)
        sets[name] = rows[: SIZES[name]]
    QA_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in sets.items():
        with open(QA_DIR / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in items)
        print(f"{name}: {len(items)} articles")
    print(f"kept {len(train)} of the training articles")


if __name__ == "__main__":
    main()
