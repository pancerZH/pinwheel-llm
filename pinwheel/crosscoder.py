"""Sparse crosscoders, after Lindsey et al. (2024), "Sparse Crosscoders for Cross-Layer Features and Model Diffing",
with the BatchTopK variant and Latent Scaling of Minder et al. (2025), "Overcoming Sparsity Artifacts in Crosscoders
to Interpret Chat-Tuning".

One dictionary of F latents reads from and writes to S sources (layers of one model, or one layer of several
models), their acausal crosscoder:
  f = ReLU(sum_s W_enc[s] a_s + b_enc)        a'_s = W_dec[:, s] f + b_dec[s]
  L1:       loss = sum_s ||a_s - a'_s||^2 + lam * sum_i f_i * sum_s ||W_dec[i, s]||
  BatchTopK (k > 0): no sparsity term; over a batch of N tokens only the k * N largest f_i * sum_s ||W_dec[i, s]||
            stay on (k per token on average), and at inference the ones above a threshold, the running mean of the
            smallest score kept in training. An auxiliary loss (Gao et al. 2024) has latents dead for a while
            reconstruct the error, so that they come back.
The L1 sparsity term weights each latent by the L1 norm of its per-source decoder norms (their "L1 of norms"; the L2
version finds only shared latents). Each source is divided by a constant so that its mean squared norm is d.

Recipe, from Anthropic's April 2024 SAE update: decoder vectors in random directions, norm 0.1 per source (1 for
BatchTopK as in Minder et al.), W_enc = W_dec transposed, zero biases, Adam, lam ramped up from 0 over the first 5% of
steps and the learning rate decayed to 0 over the last 20%. A latent starts with the same decoder vector in every
source (Minder et al. pair them): sources that see the same data get the same gradient, so a random difference at
init would never go away, and without an L1 term to shrink it, it shows as a low decoder cosine (in a self-diff,
median 0.42 instead of 1).

Model diffing with two sources A and B: the relative decoder norm r_i = ||d_i^B|| / (||d_i^A|| + ||d_i^B||) is near
0 for latents only A uses, near 1 for B-only ones and near 0.5 for shared ones. Minder et al. show the L1 penalty
makes latents look B-only that are not: it shrinks d^A to zero when the latent matters less in A even though A still
has it (complete shrinkage), or lets a B-only latent and an A-only one split a concept both models share (latent
decoupling). Latent Scaling checks a B-only latent: how much of its B decoder direction, scaled by its activation, is
present in A's reconstruction error with the latent's own term added back (nu_err) and in A's reconstruction
(nu_rec), relative to B. Near 0: really B-only; they keep nu_err < 0.2 and nu_rec < 0.5.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Crosscoder(nn.Module):
    def __init__(self, n_sources, d, n_latents, seed=0, k=0, init_norm=None, dead_steps=1000, k_aux=512,
                 aux_weight=1 / 32):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dec = torch.randn(n_latents, 1, d, generator=g).expand(-1, n_sources, -1)  # the same in every source
        dec = (init_norm or (1.0 if k else 0.1)) * dec / dec.norm(dim=-1, keepdim=True)
        self.W_dec = nn.Parameter(dec)  # (F, S, d)
        self.W_enc = nn.Parameter(dec.permute(1, 2, 0).clone())  # (S, d, F)
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.b_dec = nn.Parameter(torch.zeros(n_sources, d))
        self.k, self.dead_steps, self.k_aux, self.aux_weight = k, dead_steps, k_aux, aux_weight
        self.register_buffer("threshold", torch.tensor(-1.0))  # BatchTopK inference threshold, -1 until trained
        self.register_buffer("idle", torch.zeros(n_latents, dtype=torch.long))  # steps since each latent fired

    def pre(self, a):
        return F.relu(torch.einsum("nsd,sdf->nf", a, self.W_enc) + self.b_enc)

    def encode(self, a):
        """Latent activations (N, F) of activations a (N, S, d)."""
        f = self.pre(a)
        if not self.k:
            return f
        score = f * self.decoder_norms().sum(1)
        if not self.training:
            return f * (score > self.threshold)
        keep = score.flatten().topk(min(self.k * len(f), score.numel())).indices
        mask = torch.zeros_like(score).flatten().index_fill_(0, keep, 1.0).view_as(score)
        with torch.no_grad():
            kept = score.flatten()[keep]
            kept = kept[kept > 0]
            if len(kept):
                low = kept.min()
                self.threshold.copy_(low if self.threshold < 0 else 0.99 * self.threshold + 0.01 * low)
        return f * mask

    def decode(self, f):
        return torch.einsum("nf,fsd->nsd", f, self.W_dec) + self.b_dec

    def decoder_norms(self):
        return self.W_dec.norm(dim=-1)  # (F, S)

    def loss(self, a, lam):
        """L1: reconstruction + lam * sparsity. BatchTopK: reconstruction + the dead latents' auxiliary loss."""
        f = self.encode(a)
        err = a - self.decode(f)
        mse = err.pow(2).sum((1, 2)).mean()
        sparsity = (f * self.decoder_norms().sum(1)).sum(1).mean()
        stats = {"mse": mse.item(), "sparsity": sparsity.item(), "l0": (f > 0).float().sum(1).mean().item()}
        if not self.k:
            return mse + lam * sparsity, stats
        with torch.no_grad():
            self.idle.add_(1).masked_fill_((f > 0).any(0), 0)
        dead = self.idle > self.dead_steps
        stats["dead"] = dead.float().mean().item()
        if not dead.any():
            return mse, stats
        pre = self.pre(a)[:, dead]
        top = pre.topk(min(self.k_aux, pre.size(1)), dim=1)
        f_aux = torch.zeros_like(pre).scatter_(1, top.indices, top.values)
        rec = torch.einsum("nf,fsd->nsd", f_aux, self.W_dec[dead])
        aux = (err.detach() - rec).pow(2).sum((1, 2)).mean()
        return mse + self.aux_weight * aux, stats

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
    cc.train()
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
            log(f"step {step + 1}: " + " ".join(f"{k} {v:.4g}" for k, v in stats.items()))
    cc.eval()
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


@torch.no_grad()
def latent_scaling(cc, acts, latents, source=1, batch_size=4096):
    """Latent Scaling (Minder et al. 2025, Eqs. 4, 29, 33-36) of `latents` along their decoder direction in `source`.

    For each source s, beta fits beta * f_j(x) d_j^source to a target over the tokens (closed form
    beta = sum_i f_ij <y_i, d_j> / (sum_i f_ij^2 ||d_j||^2)), with two targets: the error, s's activation minus its
    reconstruction from every other latent and the bias (err_s + f_j d_j^s), and the reconstruction a'_s.
    Returns beta_err, beta_rec (S, J) and nu_err, nu_rec (S, J), each beta divided by the source's own.
    """
    d = cc.W_dec[latents, source]  # (J, D)
    num_err = torch.zeros(cc.W_dec.size(1), len(latents), dtype=torch.float64)
    num_rec = torch.zeros_like(num_err)
    f2 = torch.zeros(len(latents), dtype=torch.float64)
    own = torch.einsum("jsd,jd->sj", cc.W_dec[latents], d)  # <d_j^s, d_j^source>
    for i in range(0, acts.size(0), batch_size):
        a = acts[i : i + batch_size].float()
        f = cc.encode(a)
        rec = cc.decode(f)
        fj = f[:, latents]  # (N, J)
        for s in range(a.size(1)):
            num_rec[s] += (fj * (rec[:, s] @ d.T)).sum(0).double().cpu()
            num_err[s] += (fj * ((a[:, s] - rec[:, s]) @ d.T) + fj.pow(2) * own[s]).sum(0).double().cpu()
        f2 += fj.pow(2).sum(0).double().cpu()
    den = (f2 * d.pow(2).sum(-1).double().cpu()).clamp(min=1e-12)
    beta_err, beta_rec = num_err / den, num_rec / den
    return {"beta_err": beta_err, "beta_rec": beta_rec,
            "nu_err": beta_err / beta_err[source], "nu_rec": beta_rec / beta_rec[source]}
