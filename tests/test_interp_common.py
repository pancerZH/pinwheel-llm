"""pinwheel.interp.common: AUROC and Cohen's d against direct formulas, the cluster bootstrap against the two copies
it replaces, prompts' same-length rule."""

import math
import random
import sys
from pathlib import Path

import pytest
import torch

from pinwheel.interp.common import auroc, cluster_boot, cohen, prompts
from pinwheel.tokenizer import train_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_auroc_is_the_share_of_correctly_ordered_pairs_with_ties_half():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        n = int(torch.randint(2, 40, (1,), generator=g))
        score = torch.randint(0, 5, (n,), generator=g).float()  # many ties
        y = torch.rand(n, generator=g) < 0.4
        if y.all() or not y.any():
            continue
        pos, neg = score[y], score[~y]
        want = ((pos[:, None] > neg[None]).float() + 0.5 * (pos[:, None] == neg[None]).float()).mean().item()
        assert abs(auroc(score, y) - want) < 1e-6
    assert math.isnan(auroc(torch.tensor([1.0, 2.0]), torch.tensor([True, True])))  # one class only


def test_cohen_d_per_neuron_and_layer():
    g = torch.Generator().manual_seed(1)
    h = torch.randn(50, 2, 3, generator=g)
    m = torch.rand(50, generator=g) < 0.8
    y = torch.rand(50, generator=g) < 0.5
    d = cohen(h, m, y)
    for l in range(2):
        for f in range(3):
            a, b = h[m & y, l, f], h[m & ~y, l, f]
            sd = (((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2)).sqrt()
            assert abs(d[l, f].item() - ((a.mean() - b.mean()) / sd).item()) < 1e-5


def old_cube_boot(d, cubes, gen, n=1000):
    """scripts/cube_margin.py's boot_diff before it used cluster_boot (mines_margin.py had the same loop inline)."""
    ids = cubes.unique()
    per = torch.stack([d[cubes == c].sum(0) for c in ids])
    cnt = torch.tensor([float((cubes == c).sum()) for c in ids], dtype=torch.float64)
    boot = []
    for _ in range(n):
        ix = torch.randint(len(ids), (len(ids),), generator=gen)
        boot.append(per[ix].sum(0) / cnt[ix].sum())
    boot = torch.stack(boot)
    return boot.quantile(0.025, 0), boot.quantile(0.975, 0)


def test_cluster_boot_matches_the_copies_it_replaces():
    from table_eval import boot

    rng = random.Random(0)
    clusters = [rng.randrange(30) for _ in range(300)]
    d = torch.randn(300, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    lo, hi = cluster_boot(d, clusters, torch.Generator().manual_seed(0))
    _, lo2, hi2 = boot(d.tolist(), clusters, torch.Generator().manual_seed(0))
    lo3, hi3 = old_cube_boot(d, torch.tensor(clusters), torch.Generator().manual_seed(0))
    for a, b in ((lo, lo2), (hi, hi2), (lo, lo3), (hi, hi3)):
        assert torch.allclose(a, b, rtol=0, atol=1e-12)
    titles = [f"article {c}" for c in clusters]  # string labels, as SQuAD's titles
    lo4, hi4 = cluster_boot(d[:, 0], titles, torch.Generator().manual_seed(0))
    assert lo4.dim() == 0 and lo4 < d[:, 0].mean() < hi4


def test_prompts_are_one_tensor_of_equal_lengths():
    tok = train_tokenizer(["a b c d e f g h Question: Move? " * 20] * 20, vocab_size=300)
    items = [{"context": "a b c", "question": "Move?", "answers": ["d"]},
             {"context": "d e f", "question": "Move?", "answers": ["g"]}]
    x = prompts(tok, items)
    assert x.shape[0] == 2 and x.dtype == torch.long
    with pytest.raises(AssertionError):
        prompts(tok, items + [{"context": "a b c d e f g", "question": "Move?", "answers": ["h"]}])
