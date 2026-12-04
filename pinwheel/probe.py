"""Linear probes and probe-direction interventions, after Nanda, Lee & Wattenberg (2023), "Emergent Linear
Representations in World Models of Self-Supervised Sequence Models".

A probe reads activations x (N, D) and predicts n_targets labels of n_classes each, softmax(x W + b) per target with
W (D, n_targets, n_classes): their linear probe, all 64 squares at once. Labels of -100 are ignored. Training follows
their Table 4: AdamW, lr 1e-2, weight decay 1e-2, betas (0.9, 0.99), a validation loss every `val_every` (200) steps,
stopping after `patience` (10) checks without improvement and keeping the best weights. Activations are centred and
divided by one scalar (their RMS) from the training set, so one learning rate suits every layer and directions in
the normalized space stay directions in the raw one.

An intervention adds alpha times a unit probe direction to the residual stream, x' = x + alpha d (their Sec. 4.1);
the direction that pushes target t toward class c is W[:, t, c] minus the mean of W[:, t, :] over classes.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class Probe:
    W: torch.Tensor  # (D, n_targets, n_classes)
    b: torch.Tensor  # (n_targets, n_classes)
    mean: torch.Tensor  # (D,)
    scale: float
    steps: int = 0

    def logits(self, x):
        return torch.einsum("nd,dtc->ntc", (x.float() - self.mean) / self.scale, self.W) + self.b

    def predict(self, x):
        logits = self.logits(x)
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite probe logits")
        return logits.argmax(-1)

    def direction(self, target, cls):
        w = self.W[:, target]
        d = w[:, cls] - w.mean(1)
        return F.normalize(d, dim=0)


def _loss(probe, x, y):
    logits = probe.logits(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)


def train_probe(x, y, n_classes, x_val, y_val, lr=1e-2, weight_decay=1e-2, batch_size=1024, val_every=200,
                patience=10, max_steps=50_000, seed=0):
    """Fit a probe on (x (N, D), y (N, n_targets)) with early stopping on (x_val, y_val)."""
    x, y = x.float(), y.long()
    g = torch.Generator().manual_seed(seed)
    W = torch.zeros(x.size(1), y.size(1), n_classes, device=x.device, requires_grad=True)
    # Identical input rows carry only class priors. A rounded mean can otherwise create a spurious tiny scale.
    if torch.equal(x, x[:1].expand_as(x)):
        counts = torch.stack([(y == c).sum(0) for c in range(n_classes)], dim=-1)
        return Probe(W.detach(), (counts.float() + 1).log(), x[0], 1.0)
    mean = x.mean(0)
    scale = (x - mean).pow(2).sum(1).mean().sqrt().item() / x.size(1) ** 0.5
    b = torch.zeros(y.size(1), n_classes, device=x.device, requires_grad=True)
    probe = Probe(W, b, mean, scale)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=weight_decay, betas=(0.9, 0.99))
    best, best_state, bad = float("inf"), None, 0
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, x.size(0), (min(batch_size, x.size(0)),), generator=g).to(x.device)
        loss = _loss(probe, x[idx], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % val_every == 0:
            with torch.no_grad():
                val = _loss(probe, x_val.float(), y_val.long()).item()
            if not math.isfinite(val):
                raise ValueError("non-finite probe validation loss")
            if val < best - 1e-6:
                best, best_state, bad = val, (W.detach().clone(), b.detach().clone(), step), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is None:
        best_state = (W.detach().clone(), b.detach().clone(), step)
    return Probe(best_state[0], best_state[1], mean, scale, best_state[2])


@torch.no_grad()
def accuracy(probe, x, y):
    """Accuracy per target (n_targets,), over the labels that are not -100."""
    keep = y != -100
    hit = (probe.predict(x) == y) & keep
    return hit.sum(0).float() / keep.sum(0).clamp(min=1)


@torch.no_grad()
def f1(probe, x, y, positive=1):
    """F1 of the `positive` class per target (for rare classes, e.g. legal squares)."""
    keep = y != -100
    pred, true = (probe.predict(x) == positive) & keep, (y == positive) & keep
    tp = (pred & true).sum(0).float()
    return 2 * tp / (pred.sum(0) + true.sum(0)).clamp(min=1)


def majority(y_train, y):
    """Accuracy per target of always answering the training set's most common class (their probabilistic baseline)."""
    out = []
    for t in range(y.size(1)):
        known = y_train[:, t][y_train[:, t] != -100]
        common = torch.mode(known).values if known.numel() else torch.tensor(0)
        keep = y[:, t] != -100
        out.append(((y[:, t] == common) & keep).sum().float() / keep.sum().clamp(min=1))
    return torch.stack(out)
