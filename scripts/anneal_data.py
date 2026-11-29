"""Data for the quality cooldown: high-quality sources tokenized one at a time, then mixed by token share.

    uv run python scripts/anneal_data.py source edu4                    # FineWeb-Edu sample-10BT, int_score >= 4
    uv run python scripts/anneal_data.py source cosmo --max_tokens 1e9  # Cosmopedia v2 (synthetic textbooks)
    uv run python scripts/anneal_data.py source math --max_tokens 6e8   # FineMath 4+
    uv run python scripts/anneal_data.py source web --max_tokens 5e8    # FineWeb sample-10BT, not filtered for education
    uv run python scripts/anneal_data.py source books --max_tokens 5e8  # PG-19 books published 1880 or later
    uv run python scripts/anneal_data.py mix anneal-m2 edu4:0.6 cosmo:0.25 math:0.15 --tokens 1.6e9

A source goes to data/tok<V>/src-<name>/train.bin. A mix takes the first share * tokens of each source into
data/tok<V>/<name>/train.bin; the loader samples windows uniformly, so token share is sampling share. The mix
links val.bin and the 4B val_overlap.npy of fineweb-edu-10bt, so its val BPB and clean part stay comparable with
every other run. Run a cooldown on it with --cooldown_from <checkpoint> --data_dir data/tok8192/<name>.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from pinwheel.data import DTYPE
from pinwheel.tokenizer import load_tokenizer
from prepare import FINEWEB_EDU, FINEWEB_VAL_DOCS, write_split  # scripts/ is on sys.path when run as a script

SOURCES = {
    "edu4": FINEWEB_EDU,
    "cosmo": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/"),
    "math": ("HuggingFaceTB/finemath", "finemath-4plus/"),
    "web": ("HuggingFaceFW/fineweb", "sample/10BT/"),
    "books": ("emozilla/pg19", "data/train-"),
}
BOOKS_FROM = 1880  # older books are mostly archaic English
VAL_FROM = "fineweb-edu-10bt"


def unwrap(text):
    """Join the hard line breaks inside Gutenberg paragraphs, keeping the blank lines between them. Lines are often
    indented, so the spaces around every line break go first."""
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


def texts(name):
    """Documents of a source in file order. edu4 skips the validation documents, then keeps int_score >= 4;
    books keeps books published from BOOKS_FROM on, unwrapped."""
    repo, prefix = SOURCES[name]
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(".parquet"))
    seen = 0
    for f in files:
        cols = {"edu4": ["text", "int_score"], "books": ["text", "publication_date"]}.get(name, ["text"])
        for batch in pq.ParquetFile(hf_hub_download(repo, f, repo_type="dataset")).iter_batches(1024, columns=cols):
            text = batch.column("text").to_pylist()
            if name == "edu4":
                score = batch.column("int_score").to_pylist()
                keep = [t for i, (t, s) in enumerate(zip(text, score)) if seen + i >= FINEWEB_VAL_DOCS and s >= 4]
                seen += len(text)
                text = keep
            if name == "books":
                year = batch.column("publication_date").to_pylist()
                text = [unwrap(t) for t, y in zip(text, year) if y and y >= BOOKS_FROM]
            yield from text


def parse_shares(specs):
    shares = {}
    for spec in specs:
        src, share = spec.split(":")
        shares[src] = float(share)
    assert abs(sum(shares.values()) - 1) < 1e-6, f"shares sum to {sum(shares.values())}, not 1"
    return shares


def build_mix(root, name, shares, tokens, vocab_size=8192):
    """Concatenate the first share * tokens of each source into root/name/train.bin and link the val files."""
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(out / "train.bin", "wb") as f:
        for src, share in shares.items():
            data = np.memmap(root / f"src-{src}" / "train.bin", dtype=DTYPE, mode="r")
            n = int(share * tokens)
            assert n <= len(data), f"{src} has {len(data):,} tokens, the mix needs {n:,}"
            data[:n].tofile(f)
            counts[src] = n
    for f in ("val.bin", "val_overlap.npy"):
        (out / f).unlink(missing_ok=True)
        (out / f).symlink_to(Path("..") / VAL_FROM / f)
    val_tokens = json.loads((root / VAL_FROM / "meta.json").read_text())["val_tokens"]
    meta = {"dataset": name, "vocab_size": vocab_size, "train_tokens": sum(counts.values()),
            "val_tokens": val_tokens, "mix": counts}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("name", choices=list(SOURCES))
    s.add_argument("--max_tokens", type=float)
    m = sub.add_parser("mix")
    m.add_argument("name")
    m.add_argument("shares", nargs="+", help="source:share, shares summing to 1")
    m.add_argument("--tokens", type=float, required=True)
    p.add_argument("--vocab_size", type=int, default=8192)
    args = p.parse_args()
    root = Path("data") / f"tok{args.vocab_size}"
    if args.cmd == "source":
        out = root / f"src-{args.name}"
        out.mkdir(parents=True, exist_ok=True)
        tok = load_tokenizer(root / "tokenizer.json")
        n = write_split(out / "train.bin", texts(args.name), tok, int(args.max_tokens) if args.max_tokens else None)
        (out / "meta.json").write_text(json.dumps({"source": SOURCES[args.name], "train_tokens": n}, indent=2))
        print(f"{args.name}: {n:,} tokens")
    else:
        print(build_mix(root, args.name, parse_shares(args.shares), args.tokens, args.vocab_size))


if __name__ == "__main__":
    main()
