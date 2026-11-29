import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from order_data import documents, orders, take, write  # noqa: E402

BOS = 0


def corpus(first_id, lengths):
    """Documents [BOS, id, id, ...], each with its own id, so the order can be read back."""
    return np.concatenate([[BOS] + [first_id + i] * (n - 1) for i, n in enumerate(lengths)]).astype(np.uint16)


def doc_ids(path):
    tokens = np.fromfile(path, dtype=np.uint16)
    return [int(tokens[s + 1]) for s, _ in documents(tokens, BOS)], tokens


def test_both_orders_hold_the_same_documents_and_differ_only_in_where_the_web_text_sits(tmp_path):
    rng = np.random.default_rng(0)
    edu = corpus(1, rng.integers(5, 40, size=300))
    web = corpus(1000, rng.integers(5, 40, size=60))
    edu_docs, web_docs = documents(edu, BOS), take(documents(web, BOS), 500)
    assert (web_docs[:, 1] - web_docs[:, 0]).sum() >= 500
    tokens, late = 4000, 1000
    edu_docs = take(edu_docs, tokens + 1 - (web_docs[:, 1] - web_docs[:, 0]).sum())
    arms = orders(edu_docs[:, 1] - edu_docs[:, 0], len(web_docs), tokens - late, rng)
    seen = {}
    for arm, is_web in arms.items():
        starts = write(tmp_path / arm, edu, web, edu_docs, web_docs, is_web)
        ids, stream = doc_ids(tmp_path / arm)
        seen[arm] = ids
        assert len(stream) >= tokens + 1
        assert [i for i in ids if i < 1000] == [int(edu[s + 1]) for s, _ in edu_docs]
        assert [i for i in ids if i >= 1000] == [int(web[s + 1]) for s, _ in web_docs]
        if arm == "late":
            assert starts[:, 0].min() >= tokens - late  # only after the education-only part
    assert sorted(seen["early"]) == sorted(seen["late"]) and seen["early"] != seen["late"]
    early_web = write(tmp_path / "e", edu, web, edu_docs, web_docs, arms["early"])[:, 0]
    assert early_web.min() < (tokens - late) / 2  # spread over the whole stream
