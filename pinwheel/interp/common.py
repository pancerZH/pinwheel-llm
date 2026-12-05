"""Shared pieces of the interpretability scripts: loading a checkpoint, encoding prompts, and the statistics they
report (AUROC, Cohen's d, a cluster bootstrap)."""

from pathlib import Path

import torch

from pinwheel.model import GPT, GPTConfig
from pinwheel.sft import encode
from pinwheel.tokenizer import load_tokenizer


def load_ckpt(path: str, device: str):
    ck = torch.load(path, map_location=device, weights_only=True)
    mcfg = GPTConfig(**ck["model_config"])
    model = GPT(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model, mcfg, tok


def prompts(tok, items):
    """The prompts of QA items (context + question, chat template, no answer) as one (N, T) tensor; they must all
    have the same length, since the model has no padding mask."""
    ex = encode(tok, items)
    rows = [ex[i][0][: ex[i][1]] for i in range(len(ex))]
    assert len({len(r) for r in rows}) == 1, "the prompts should all be the same length"
    return torch.tensor([list(map(int, r)) for r in rows])


def auroc(score, y):
    """Area under the ROC curve (ties averaged)."""
    y = y.bool()
    n1, n0 = y.sum().item(), (~y).sum().item()
    if not n1 or not n0:
        return float("nan")
    ranks = torch.empty_like(score, dtype=torch.float)
    order = score.argsort()
    ranks[order] = torch.arange(1, len(score) + 1, dtype=torch.float)
    s_sorted = score[order]
    # average ranks over ties
    uniq, inv, counts = torch.unique(s_sorted, return_inverse=True, return_counts=True)
    if len(uniq) < len(score):
        sums = torch.zeros(len(uniq)).scatter_add_(0, inv, ranks[order])
        ranks[order] = (sums / counts)[inv]
    return ((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()


def cohen(h, m, y):
    """Standardized mean difference per neuron of h (N, L, F) between y and not y among the rows m, a layer at a
    time to keep memory down."""
    out = []
    for l in range(h.size(1)):
        x = h[m, l].float()
        a, b = x[y[m]], x[~y[m]]
        sd = ((a.var(0) * (len(a) - 1) + b.var(0) * (len(b) - 1)) / (len(a) + len(b) - 2)).sqrt()
        out.append((a.mean(0) - b.mean(0)) / sd.clamp(min=1e-6))
    return torch.stack(out)


def cluster_boot(d, clusters, gen, n=1000):
    """95% interval (lo, hi) of the mean of d (N,) or (N, K), resampling whole clusters (one label per row): the
    ratio of resampled cluster sums to resampled cluster sizes."""
    ids = sorted(set(clusters.tolist() if torch.is_tensor(clusters) else clusters))
    index = {c: i for i, c in enumerate(ids)}
    cl = torch.tensor([index[c] for c in (clusters.tolist() if torch.is_tensor(clusters) else clusters)])
    d = torch.as_tensor(d, dtype=torch.float64)
    per = torch.zeros(len(ids), *d.shape[1:], dtype=torch.float64).index_add_(0, cl, d)
    cnt = torch.zeros(len(ids), dtype=torch.float64).index_add_(0, cl, torch.ones(len(cl), dtype=torch.float64))
    boot = []
    for _ in range(n):
        ix = torch.randint(len(ids), (len(ids),), generator=gen)
        boot.append(per[ix].sum(0) / cnt[ix].sum())
    boot = torch.stack(boot)
    return boot.quantile(0.025, 0), boot.quantile(0.975, 0)
