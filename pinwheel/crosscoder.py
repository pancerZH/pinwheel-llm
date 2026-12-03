"""Sparse crosscoders, after Lindsey et al. (2024), "Sparse Crosscoders for Cross-Layer Features and Model Diffing".

One dictionary of F latents reads from and writes to S sources (layers of one model, or one layer of several
models), their acausal crosscoder:
  f = ReLU(sum_s W_enc[s] a_s + b_enc)        a'_s = W_dec[:, s] f + b_dec[s]
  loss = sum_s ||a_s - a'_s||^2 + lam * sum_i f_i * sum_s ||W_dec[i, s]||
The sparsity term weights each latent by the L1 norm of its per-source decoder norms (their "L1 of norms", used for
all their experiments: it lets latents be specific to one source, where the L2 version finds only shared ones).
Each source is divided by a constant so that its mean squared norm is d ("we separately normalize the activations
of each layer").

The note gives no training recipe; ours follows Anthropic's April 2024 SAE update: decoder vectors in random
directions with norm 0.1 per source, W_enc = W_dec transposed, zero biases, Adam, lam ramped up from 0 over the first
5% of steps and the learning rate decayed to 0 over the last 20%.

Model diffing with two sources A and B: the relative decoder norm r_i = ||d_i^B|| / (||d_i^A|| + ||d_i^B||) is near
0 for latents only A uses, near 1 for B-only ones and near 0.5 for shared ones, whose decoder vectors in A and B
should point the same way (cosine near 1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Crosscoder(nn.Module):
    def __init__(self, n_sources, d, n_latents, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dec = torch.randn(n_latents, n_sources, d, generator=g)
        dec = 0.1 * dec / dec.norm(dim=-1, keepdim=True)
        self.W_dec = nn.Parameter(dec)  # (F, S, d)
        self.W_enc = nn.Parameter(dec.permute(1, 2, 0).clone())  # (S, d, F)
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.b_dec = nn.Parameter(torch.zeros(n_sources, d))

    def encode(self, a):
        """Latent activations (N, F) of activations a (N, S, d)."""
        return F.relu(torch.einsum("nsd,sdf->nf", a, self.W_enc) + self.b_enc)

    def decode(self, f):
        return torch.einsum("nf,fsd->nsd", f, self.W_dec) + self.b_dec

    def decoder_norms(self):
        return self.W_dec.norm(dim=-1)  # (F, S)

    def loss(self, a, lam):
        f = self.encode(a)
        mse = (a - self.decode(f)).pow(2).sum((1, 2)).mean()
        sparsity = (f * self.decoder_norms().sum(1)).sum(1).mean()
        return mse + lam * sparsity, {"mse": mse.item(), "sparsity": sparsity.item(),
                                      "l0": (f > 0).float().sum(1).mean().item()}

    @torch.no_grad()
    def relative_norm(self, a=0, b=1):
        n = self.decoder_norms()
        return n[:, b] / (n[:, a] + n[:, b]).clamp(min=1e-12)

    @torch.no_grad()
    def decoder_cos(self, a=0, b=1):
        return F.cosine_similarity(self.W_dec[:, a], self.W_dec[:, b], dim=-1)


def norm_scales(acts):
    """One constant per source (S,) that makes its mean squared norm d: divide activations (N, S, d) by it."""
    return (acts.float().pow(2).sum(-1).mean(0) / acts.size(-1)).sqrt()


def train(cc, batches, steps, lam, lr=1e-4, warmup=0.05, decay=0.2, log_every=0, log=print):
    """Train on an iterator of normalized (B, S, d) batches; returns the last step's statistics."""
    opt = torch.optim.Adam(cc.parameters(), lr=lr)
    ramp, tail = max(1, int(warmup * steps)), max(1, int(decay * steps))
    stats = {}
    for step in range(steps):
        a = next(batches)
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (steps - step) / tail)
        loss, stats = cc.loss(a, lam * min(1.0, (step + 1) / ramp))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_every and (step + 1) % log_every == 0:
            log(f"step {step + 1}: mse {stats['mse']:.4f} sparsity {stats['sparsity']:.3f} l0 {stats['l0']:.1f}")
    return stats


@torch.no_grad()
def evaluate(cc, acts, batch_size=4096):
    """Fraction of variance unexplained per source, mean L0, and how often each latent fires, on (N, S, d)."""
    err = torch.zeros(acts.size(1), dtype=torch.float64)
    fires = torch.zeros(cc.b_enc.numel(), dtype=torch.float64)
    l0 = 0.0
    mean = acts.float().mean(0)
    var = (acts.float() - mean).pow(2).sum((0, 2)).double()
    for i in range(0, acts.size(0), batch_size):
        a = acts[i : i + batch_size].float()
        f = cc.encode(a)
        err += (a - cc.decode(f)).pow(2).sum((0, 2)).double().cpu()
        fires += (f > 0).sum(0).double().cpu()
        l0 += (f > 0).float().sum().item()
    n = acts.size(0)
    return {"fvu": (err / var.cpu()).tolist(), "l0": l0 / n, "fire_rate": fires / n,
            "dead": (fires == 0).double().mean().item()}
