"""The same documents in two orders, for the early-vs-late mixing test (stage 5c).

    uv run python scripts/order_data.py --seed 0     # data/tok8192/mix5c-early-s0, mix5c-late-s0
    uv run python -m pinwheel.train --data_dir data/tok8192/mix5c-early-s0 --sequential true --max_tokens 1e9 ...

Both files hold the same whole documents: enough FineWeb-Edu documents (from the 1B file) to fill the budget
together with the first `web` tokens of plain FineWeb (src-web). Each source is shuffled by document with the seed.
The early file puts the web documents at uniformly random places in the whole stream; the late file puts them at
random places after the first `tokens - late` tokens, which are education documents only. The education documents
keep one relative order in both files, and so do the web documents: only where the web text sits differs. Training
reads the file once, in order (--sequential), so the run sees every document exactly once.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pinwheel.data import DTYPE
from pinwheel.tokenizer import BOS, load_tokenizer

ROOT = Path("data/tok8192")


def documents(tokens, bos):
    """(start, end) of every document; each one starts with BOS."""
    starts = np.flatnonzero(tokens == bos)
    return np.stack([starts, np.append(starts[1:], len(tokens))], 1)


def take(docs, n_tokens):
    """The first documents that hold at least n_tokens."""
    k = int(np.searchsorted(np.cumsum(docs[:, 1] - docs[:, 0]), n_tokens)) + 1
    assert k <= len(docs), f"only {(docs[:, 1] - docs[:, 0]).sum():,} tokens"
    return docs[:k]


def orders(edu_lens, n_web, late_from, rng):
    """For each arm, a bool per slot of the merged stream: True where a web document goes.

    early: web slots uniformly among all slots. late: uniformly among the slots after the education documents
    that fill the first late_from tokens.
    """
    n = len(edu_lens) + n_web
    early = np.zeros(n, bool)
    early[rng.choice(n, n_web, replace=False)] = True
    k = int(np.searchsorted(np.cumsum(edu_lens), late_from)) + 1  # education documents that end at late_from or later
    late = np.zeros(n, bool)
    late[k + rng.choice(n - k, n_web, replace=False)] = True
    return {"early": early, "late": late}


def write(path, edu, web, edu_docs, web_docs, is_web):
    """Write the merged stream; returns (start, length) of every web document in it."""
    i = j = pos = 0
    web_starts = []
    with open(path, "wb") as f:
        for w in is_web:
            if w:
                s, e = web_docs[j]
                web_starts.append((pos, e - s))
                web[s:e].tofile(f)
                j += 1
            else:
                s, e = edu_docs[i]
                edu[s:e].tofile(f)
                i += 1
            pos += e - s
    return np.array(web_starts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tokens", type=float, default=1e9, help="the training budget")
    p.add_argument("--web", type=float, default=8e7)
    p.add_argument("--late", type=float, default=2e8, help="the late file's web text sits in the last this many")
    p.add_argument("--edu_dir", default="fineweb-edu")
    args = p.parse_args()
    tokens, web_tokens, late = int(args.tokens), int(args.web), int(args.late)
    bos = load_tokenizer(ROOT / "tokenizer.json").token_to_id(BOS)
    edu = np.memmap(ROOT / args.edu_dir / "train.bin", dtype=DTYPE, mode="r")
    web = np.memmap(ROOT / "src-web" / "train.bin", dtype=DTYPE, mode="r")
    rng = np.random.default_rng(args.seed)
    web_docs = take(documents(web, bos), web_tokens)
    web_docs = web_docs[rng.permutation(len(web_docs))]
    web_total = int((web_docs[:, 1] - web_docs[:, 0]).sum())
    edu_docs = documents(edu, bos)
    edu_docs = take(edu_docs[rng.permutation(len(edu_docs))], tokens + 1 - web_total)  # the budget, plus a target
    edu_lens = edu_docs[:, 1] - edu_docs[:, 0]
    for arm, is_web in orders(edu_lens, len(web_docs), tokens - late, rng).items():
        out = ROOT / f"mix5c-{arm}-s{args.seed}"
        out.mkdir(parents=True, exist_ok=True)
        starts = write(out / "train.bin", edu, web, edu_docs, web_docs, is_web)
        ends = starts.sum(1)
        inside = lambda lo, hi: int(np.clip(np.minimum(ends, hi) - np.maximum(starts[:, 0], lo), 0, None).sum())
        read, last = inside(0, tokens), inside(tokens - late, tokens)  # web tokens the run reads, in its last part
        (out / "val.bin").unlink(missing_ok=True)
        (out / "val.bin").symlink_to(Path("..") / args.edu_dir / "val.bin")
        meta = {"dataset": out.name, "vocab_size": 8192, "train_tokens": int(edu_lens.sum()) + web_total,
                "val_tokens": json.loads((ROOT / args.edu_dir / "meta.json").read_text())["val_tokens"],
                "seed": args.seed, "budget": tokens, "edu_docs": len(edu_docs), "edu_tokens": int(edu_lens.sum()),
                "web_docs": len(web_docs), "web_tokens": web_total, "web_tokens_in_budget": read,
                "web_tokens_in_last": last, "late": late, "arm": arm}
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(meta)


if __name__ == "__main__":
    main()
