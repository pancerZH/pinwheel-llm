"""Activation patching through nnsight, following Zhang & Nanda (ICLR 2024), "Towards Best Practices of
Activation Patching in Language Models: Metrics and Methods".

A run is a batch of token ids, the index of each row's last real token (rows may be right-padded: attention is
causal, so the padding never reaches it) and, for Gaussian-noising (GN) corruption, noise added to the token
embeddings. Symmetric token replacement (STR) is just a second batch of tokens.

A component is a list of patch points (site, layer, head, pos). Sites, in the order a layer runs them:
  resid  the residual stream entering the layer           z     the heads' outputs, concatenated, before W_O
  attn   the attention sublayer's write (W_O's output)     mlp   the MLP's write
plus embed, the token embeddings (layer is ignored); resid at layer n_layer is the stream entering the final norm.
head picks one head's channels of z; pos is None (all
positions), a position, or one position per row. Patching runs `base` with those activations taken from `source`:
denoising (the paper's direction) is base = corrupt, source = clean; noising is the reverse.

Metrics, read at each row's last token (the paper's definitions):
  logit difference  LD = logit(r) - logit(r'); effect (LD_pt - LD_*) / (LD_cl - LD_*), on means over rows
  probability       P(r); effect P_pt - P_*
  KL                KL(P_cl || P); effect KL_* - KL_pt
A component is detected when its effect is more than 2 SD from the mean effect over all components.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import nnsight
from nnsight import NNsight

ORDER = {"embed": 0, "resid": 1, "z": 2, "attn": 3, "mlp": 4}

# (module path, which side of it) for each site; {} is the layer.
PINWHEEL = {"final": ("norm", "input"), "embed": ("tok_emb", "output"), "resid": ("blocks.{}", "input"), "z": ("blocks.{}.attn.wo", "input"),
            "attn": ("blocks.{}.attn.wo", "output"), "mlp": ("blocks.{}.mlp.w_down", "output")}
GPT2 = {"final": ("transformer.ln_f", "input"), "embed": ("transformer.wte", "output"), "resid": ("transformer.h.{}", "input"),
        "z": ("transformer.h.{}.attn.c_proj", "input"), "attn": ("transformer.h.{}.attn.c_proj", "output"),
        "mlp": ("transformer.h.{}.mlp.c_proj", "output")}


@dataclass
class Run:
    tokens: torch.Tensor  # (B, T)
    end: torch.Tensor  # (B,) index of each row's last real token
    noise: torch.Tensor | None = None  # (B, T, d_model), added to the token embeddings


def heads(n_layer, n_head):
    """One component per attention head: its output at every position."""
    return [[("z", l, h, None)] for l in range(n_layer) for h in range(n_head)]


def window(site, layers, center, size, pos=None):
    """Sliding-window patching: `site` in the `size` layers centred on `center`, clipped to the model."""
    lo = max(0, center - size // 2)
    return [(site, l, None, pos) for l in range(lo, min(layers, lo + size))]


class Patcher:
    def __init__(self, model):
        model.eval()
        if hasattr(model, "blocks"):
            if model.cfg.n_loop != 1:
                raise ValueError("looped models reuse blocks; patching sites would be ambiguous")
            self.sites, self.n_layer, self.n_head = PINWHEEL, model.cfg.n_layer, model.cfg.n_head
            self.head_dim = model.cfg.d_model // model.cfg.n_head
            self.embedding = model.tok_emb.weight
        else:  # Hugging Face GPT-2
            c = model.config
            self.sites, self.n_layer, self.n_head, self.head_dim = GPT2, c.n_layer, c.n_head, c.n_embd // c.n_head
            self.embedding = model.transformer.wte.weight
        self.model, self.nn = model, NNsight(model)

    def _envoy(self, site, layer):
        path, side = self.sites["final" if site == "resid" and layer == self.n_layer else site]
        envoy = self.nn
        for part in path.format(layer).split("."):
            envoy = envoy[int(part)] if part.isdigit() else getattr(envoy, part)
        return envoy, side

    def _index(self, x, head, pos):
        """Index into a (B, T, D) activation for one patch point."""
        ch = slice(None) if head is None else slice(head * self.head_dim, (head + 1) * self.head_dim)
        if pos is None or isinstance(pos, int):
            return (slice(None), slice(None) if pos is None else pos, ch)
        return (torch.arange(x.size(0), device=x.device), pos.to(x.device), ch)

    @torch.no_grad()
    def run(self, run, save=(), patch=(), source=None, steer=()):
        """Logits at each row's last token (B, V), and the activations at `save` ((site, layer) pairs).

        patch: patch points whose activations come from `source`, a dict {(site, layer): tensor} saved by an
        earlier run on a batch of the same shape.
        steer: (site, layer, pos, vector) edits that add a vector, (D,) or one per row (B, D), at pos (None, a
        position or one per row), after any patching; probe-direction interventions (Nanda et al. 2023).
        """
        key = lambda site, layer: (site, 0 if site == "embed" else layer)
        groups = {}
        for site, layer, head, pos in patch:
            groups.setdefault(key(site, layer), []).append((head, pos))
        adds = {}
        for site, layer, pos, vec in steer:
            adds.setdefault(key(site, layer), []).append((pos, vec))
        save = {key(*k) for k in save}
        keys = set(groups) | set(adds) | save
        if run.noise is not None:
            keys.add(("embed", 0))
        keys = sorted(keys, key=lambda k: (k[1] if k[0] != "embed" else -1, ORDER[k[0]]))
        saved = {}
        with self.nn.trace(run.tokens):
            for site, layer in keys:  # nnsight wants the modules in the order they run
                envoy, side = self._envoy(site, layer)
                x = getattr(envoy, side)
                if side == "input" and isinstance(x, tuple):
                    x = x[0]
                changed = site == "embed" and run.noise is not None
                if changed:
                    x = x + run.noise.to(x)
                if (site, layer) in groups:
                    x = x.clone() if not changed else x
                    src = source[(site, layer)]
                    for head, pos in groups[(site, layer)]:
                        idx = self._index(x, head, pos)
                        x[idx] = src[idx].to(x)
                    changed = True
                if (site, layer) in adds:
                    x = x.clone() if not changed else x
                    for pos, vec in adds[(site, layer)]:
                        idx = self._index(x, None, pos)
                        vec = vec.to(x)
                        if vec.dim() == 2 and pos is None:
                            vec = vec[:, None]  # one vector per row, at every position
                        x[idx] = x[idx] + vec
                    changed = True
                if changed:
                    setattr(envoy, side, x)
                if (site, layer) in save:
                    saved[(site, layer)] = nnsight.save(x)
            out = self.nn.output
            logits = out if torch.is_tensor(out) else out.logits
            final = nnsight.save(logits[torch.arange(logits.size(0)), run.end.to(logits.device)].float())
        return final, {k: v.detach().clone() for k, v in saved.items()}

    def embedding_std(self, tokens):
        """Standard deviation of the token embeddings of a dataset; GN uses 3 times this (Meng et al. 2022)."""
        return self.embedding[tokens.flatten().to(self.embedding.device)].float().std().item()


def gaussian_noise(shape, positions, std, generator=None):
    """GN corruption: N(0, std^2) noise at the given positions (a (B, T) bool mask), zero elsewhere."""
    noise = torch.randn(shape, generator=generator) * std
    return noise * positions.unsqueeze(-1)


def measure(logits, r, r2, clean_logp=None):
    """Per-row metrics from last-token logits (B, V): logit difference, P(r) and KL(P_clean || P)."""
    logits = logits.float()
    rows = torch.arange(logits.size(0))
    logp = F.log_softmax(logits, -1)
    m = {"ld": logits[rows, r] - logits[rows, r2], "prob": logp[rows, r].exp()}
    if clean_logp is not None:
        m["kl"] = (clean_logp.exp() * (clean_logp - logp)).sum(-1)
    return m


def effects(patched, clean, corrupt):
    """Effects on the means. Normalized LD is undefined (None) when clean and corrupt have equal mean LD."""
    mean = lambda m, k: m[k].double().mean().item()
    gap = mean(clean, "ld") - mean(corrupt, "ld")
    out = {"ld": (mean(patched, "ld") - mean(corrupt, "ld")) / gap if gap else None,
           "prob": mean(patched, "prob") - mean(corrupt, "prob")}
    if "kl" in patched:
        out["kl"] = mean(corrupt, "kl") - mean(patched, "kl")
    return out


def sweep(patcher, base, source, components, r, r2, batch_size=None):
    """Effects of patching each component (denoising when base is the corrupted run), with the run metrics.

    Rows are processed in batches of `batch_size`; per-row metrics are kept and the effects taken on the means
    over all rows. Returns {"effects": {metric: [one per component]}, "clean": ..., "corrupt": ...}.
    """
    n = base.tokens.size(0)
    batch_size = batch_size or n
    sites = {(s, l) for comp in components for s, l, _, _ in comp}
    rows = {"clean": [], "corrupt": [], "patched": [[] for _ in components]}
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        part = lambda run: Run(run.tokens[sl], run.end[sl], None if run.noise is None else run.noise[sl])
        b, s = part(base), part(source)
        src_logits, cache = patcher.run(s, save=sites)
        clean_logp = F.log_softmax(src_logits, -1)
        base_logits, _ = patcher.run(b)
        rows["clean"].append(measure(src_logits, r[sl], r2[sl], clean_logp))
        rows["corrupt"].append(measure(base_logits, r[sl], r2[sl], clean_logp))
        for c, comp in enumerate(components):
            points = [(site, layer, head, pos[sl] if torch.is_tensor(pos) and pos.ndim else pos)
                      for site, layer, head, pos in comp]
            logits, _ = patcher.run(b, patch=points, source=cache)
            rows["patched"][c].append(measure(logits, r[sl], r2[sl], clean_logp))
    cat = lambda parts: {k: torch.cat([p[k].cpu() for p in parts]) for k in parts[0]}
    clean, corrupt = cat(rows["clean"]), cat(rows["corrupt"])
    patched = [cat(p) for p in rows["patched"]]
    per = [effects(p, clean, corrupt) for p in patched]
    return {"effects": {k: [e[k] for e in per] for k in per[0]}, "clean": clean, "corrupt": corrupt,
            "patched": {k: torch.stack([p[k] for p in patched]) for k in patched[0]}}  # (components, rows)


def bootstrap(res, draws=1000, k=2.0, seed=0):
    """Resample the prompts of a sweep: each effect's standard error, and how often each component is detected
    above / below (k SD from the mean), per metric. A finding that holds in under ~95% of draws is fragile."""
    n = res["clean"]["ld"].numel()
    idx = torch.randint(0, n, (draws, n), generator=torch.Generator().manual_seed(seed))
    out = {}
    for m in res["patched"]:
        pt = res["patched"][m].double()[:, idx].mean(-1)  # (components, draws)
        cl, co = res["clean"][m].double()[idx].mean(-1), res["corrupt"][m].double()[idx].mean(-1)
        e = co - pt if m == "kl" else pt - co
        if m == "ld":
            valid = cl != co
            e = e[:, valid] / (cl - co)[valid]
        count = e.size(1)
        if not count:
            out[m] = {key: [None] * len(pt) for key in ("se", "above", "below")}
            out[m]["valid_draws"] = 0
            continue
        mu, sd = e.mean(0), e.std(0, unbiased=False)
        out[m] = {"valid_draws": count, "se": e.std(1).tolist() if count > 1 else [None] * len(pt),
                  "above": (e > mu + k * sd).double().mean(1).tolist(),
                  "below": (e < mu - k * sd).double().mean(1).tolist()}
    return out


def significance(res, alpha=0.05, draws=10_000, seed=0):
    """Per metric, whether each component's effect differs from zero: a paired sign-flip permutation test over the
    prompts (patched minus corrupted per row; under "patching does nothing" each row's difference is as likely
    negated), Bonferroni over components. The k-SD rule flags outliers among components even when no component
    does anything (about 5% of them for k = 2), so a detection should also pass this."""
    out = {}
    g = torch.Generator().manual_seed(seed)
    for m, pt in res["patched"].items():
        d = pt.double() - res["corrupt"][m].double()  # (components, rows)
        signs = torch.randint(0, 2, (d.size(1), draws), generator=g).double() * 2 - 1
        null = (d @ signs).abs() / d.size(1)  # (components, draws)
        obs = d.mean(1).abs()
        p = ((null >= obs[:, None] - 1e-12).sum(1) + 1).double() / (draws + 1)
        out[m] = {"p": p.tolist(), "significant": (p * len(p) < alpha).tolist()}
    return out


def detect(values, k=2.0):
    """Indices of components whose effect is more than k SD above / below the mean effect."""
    if all(v is None for v in values):  # normalized LD has no clean-corrupt gap
        return [], []
    v = torch.tensor(values, dtype=torch.float64)
    mu, sd = v.mean(), v.std(unbiased=False)
    return (torch.nonzero(v > mu + k * sd).flatten().tolist(), torch.nonzero(v < mu - k * sd).flatten().tolist())
