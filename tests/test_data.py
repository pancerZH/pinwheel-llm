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
