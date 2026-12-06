import json

import numpy as np
import pytest

from pinwheel.data import TokenData


def test_sequential_batches_read_the_file_once_in_order(tmp_path):
    np.arange(100, dtype=np.uint16).tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({}))
    data = TokenData(tmp_path)
    x, y = data.random_batch(2, 8, "cpu")
    assert (y == x + 1).all()
    for index in range(3):
        x, y = data.sequential_batch(2, 8, index, "cpu")
        start = index * 16
        assert x.flatten().tolist() == list(range(start, start + 16))
        assert y.flatten().tolist() == list(range(start + 1, start + 17))
    with pytest.raises(AssertionError):
        data.sequential_batch(2, 8, 6, "cpu")  # tokens 96..112 are not all there


def test_meta_names_the_token_dtype_for_vocabularies_past_uint16(tmp_path):
    ids = np.array([0, 70_000, 151_935, 5] * 10, dtype=np.uint32)
    ids.tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"dtype": "uint32"}))
    x, y = TokenData(tmp_path).sequential_batch(1, 8, 0, "cpu")
    assert x[0].tolist() == ids[:8].tolist() and y[0].tolist() == ids[1:9].tolist()
