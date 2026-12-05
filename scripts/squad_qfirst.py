"""SQuAD with the question before the passage (stage 12b): squad-before-{train,dev,val} from squad-{train,dev,val}.

pinwheel.qa writes a prompt as "<passage>\n\nQuestion: <question>". The variant keeps the item (id, answers) and puts
"Question: <question>\n\n<passage>" in the question field with an empty context, so the prompt holds the same text with
only the order changed. The original sets serve as the question-after arm.

    uv run python scripts/squad_qfirst.py
"""

import json
from pathlib import Path

QA_DIR = Path("data/tok8192/qa")


def before(it):
    return {**it, "context": "", "question": f"Question: {it['question']}\n\n{it['context']}"}


def main():
    for split in ("train", "dev", "val"):
        src, dst = QA_DIR / f"squad-{split}.jsonl", QA_DIR / f"squad-before-{split}.jsonl"
        n = 0
        with open(src) as f, open(dst, "w") as g:
            for line in f:
                g.write(json.dumps(before(json.loads(line))) + "\n")
                n += 1
        print(f"{dst}: {n}")


if __name__ == "__main__":
    main()
