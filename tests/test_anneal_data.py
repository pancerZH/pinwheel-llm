import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import anneal_data  # noqa: E402

from pinwheel.data import DTYPE, TokenData  # noqa: E402


def test_mix_takes_each_share_and_reads_the_shared_val(tmp_path):
    root = tmp_path / "tok8192"
    val = root / anneal_data.VAL_FROM
    val.mkdir(parents=True)
    np.arange(50, dtype=DTYPE).tofile(val / "val.bin")
    np.save(val / "val_overlap.npy", np.zeros(50, bool))
    (val / "meta.json").write_text(json.dumps({"val_tokens": 50}))
    for k, src in enumerate(["a", "b"]):
        (root / f"src-{src}").mkdir()
        np.full(100, k + 1, dtype=DTYPE).tofile(root / f"src-{src}" / "train.bin")
    meta = anneal_data.build_mix(root, "mix", anneal_data.parse_shares(["a:0.75", "b:0.25"]), 80)
    assert meta["mix"] == {"a": 60, "b": 20} and meta["train_tokens"] == 80
    train = np.fromfile(root / "mix" / "train.bin", dtype=DTYPE)
    assert (train[:60] == 1).all() and (train[60:] == 2).all()
    data = TokenData(root / "mix")
    assert data.val_overlap is not None and (data._tokens("val") == np.arange(50)).all()
    with pytest.raises(AssertionError, match="has 100 tokens"):
        anneal_data.build_mix(root, "too-big", {"a": 1.0}, 200)


def test_shares_must_sum_to_one():
    with pytest.raises(AssertionError):
        anneal_data.parse_shares(["a:0.5", "b:0.4"])


def test_unwrap_joins_lines_inside_a_paragraph_and_keeps_paragraphs():
    assert anneal_data.unwrap("It was a dark\nand stormy night.\n\nThe end.") == "It was a dark and stormy night.\n\nThe end."
    assert anneal_data.unwrap("    It was a dark   \n    and stormy night.\n    \n    The end.") == "    It was a dark and stormy night.\n\nThe end."
