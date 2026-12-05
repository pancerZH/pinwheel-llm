"""Model diffing with a sparse crosscoder (Lindsey et al. 2024): what multi-task training added to and removed from
the base model's residual stream.

Both models read the same tokens, a mix of language windows and every game's training examples (prompt and answer;
BOS, padding and each window's first token dropped: they carry huge activations that would dominate the error), and the crosscoder is trained on the residual stream
entering one layer of each, refilled with fresh tokens as it trains. Then, for each live latent, the relative
decoder norm r = |d_B| / (|d_A| + |d_B|): about 0 means only model A uses it, about 1 only model B, about 0.5 both;
the decoder cosine of shared latents; and which data each latent fires on. --self_control diffs a model against
itself, where every latent must come out shared: the check that the method finds no differences where none exist.

The default is the BatchTopK crosscoder (--k 100) with Latent Scaling of every one-model latent (Minder et al. 2025):
an L1 crosscoder (--k 0) makes latents look one-model-only that the other model has too. A one-model latent counts
only if the other model has little of it in its reconstruction error (nu_err < 0.2) and its reconstruction
(nu_rec < 0.5). Scaling checks every latent leaning to one model (r < 0.3 or r > 0.7: BatchTopK puts few beyond 0.1
and 0.9; Minder et al. check the top ones by relative norm) that fires at least --min_fires times in the evaluation
tokens.

    uv run python scripts/crosscoder_diff.py ckpt/4b-anneal-m2-10b.pt ckpt/10b-quint-canon.pt --layer 5
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from pinwheel.crosscoder import Crosscoder, evaluate, latent_scaling, norm_scales, train
from pinwheel.data import TokenData
from pinwheel.qa import iter_set
from pinwheel.sft import collate, encode
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.fisher import DEV_SETS, TRAIN_SETS

SOURCES = ["lang", "tiles", "cube", "mines", "othello"]


class Stop(Exception):
    pass


@torch.no_grad()
def resid(model, x, layer):
    """The residual stream entering `layer` (B, T, D); the layers after it are not run."""
    got = {}

    def hook(_, args):
        got["x"] = args[0]
        raise Stop

    h = model.blocks[layer].register_forward_pre_hook(hook)
    try:
        model(x)
    except Stop:
        pass
    finally:
        h.remove()
    return got["x"].float()


class Activations:
    """Fresh (tokens, 2, D) activations of models A and B with each token's data source, a mixture by token count."""

    def __init__(self, a, b, layer, tok, lang_dir, n_examples, device, seed):
        self.a, self.b, self.layer, self.device = a, b, layer, device
        self.pad, self.bos = tok.token_to_id("<|pad|>"), tok.token_to_id("<|bos|>")
        self.lang = TokenData(lang_dir)
        self.games, self.fit_games = {}, {}
        for g in SOURCES[1:]:
            items = list(itertools.islice(iter_set(TRAIN_SETS[g]), n_examples))
            self.fit_games[g] = {it["id"].split("-", 1)[0] for it in items}
            self.games[g] = encode(tok, items)
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)  # TokenData.random_batch draws from the global generator
        torch.manual_seed(seed)

    def _one(self, x, source):
        keep = (x != self.pad) & (x != self.bos)
        if source == "lang":  # a window's first token has no context and turns into a huge attention sink
            keep[:, 0] = False
        acts = torch.stack([resid(self.a, x, self.layer)[keep], resid(self.b, x, self.layer)[keep]], 1)
        return acts, torch.full((len(acts),), SOURCES.index(source))

    def refill(self, n_tokens, lang_share=0.5):
        parts = []
        for _ in range(max(1, int(n_tokens * lang_share) // (32 * 256))):
            x, _ = self.lang.random_batch(32, 256, self.device)
            parts.append(self._one(x, "lang"))
        per_game = n_tokens * (1 - lang_share) / len(self.games)
        for g, ex in self.games.items():
            got = 0
            while got < per_game:
                rows = self.rng.integers(0, len(ex), 64).tolist()
                x, _ = collate(ex, rows, self.pad, self.device)
                part = self._one(x, g)
                parts.append(part)
                got += len(part[1])
        acts = torch.cat([p[0] for p in parts])
        src = torch.cat([p[1] for p in parts])
        perm = torch.randperm(len(src))
        return acts[perm], src[perm]

    def held_out(self, tok, n_tokens):
        """Evaluate once on validation text and disjoint dev games, without resampling examples."""
        parts = []
        rng = np.random.default_rng(0)  # the same held-out sample for different training seeds and step counts

        def collect(source, batches, quota):
            remaining = quota
            for x in batches:
                acts, src = self._one(x, source)
                if len(src) > remaining:
                    keep = rng.choice(len(src), remaining, replace=False)
                    acts, src = acts[keep], src[keep]
                parts.append((acts, src))
                remaining -= len(src)
                if remaining == 0:
                    break
            if remaining == quota:
                raise ValueError(f"no usable held-out tokens for {source}")

        if n_tokens < 2 * len(self.games):
            raise ValueError("evaluation needs tokens from language and each game")
        lang_quota = n_tokens // 2
        batch = min(32, (lang_quota + 255) // 256)
        windows = self.lang.val_batches(batch, 256, (lang_quota + batch) * 256, self.device)
        collect("lang", (x for x, _, _ in windows), lang_quota)
        per_game, extra = divmod(n_tokens - lang_quota, len(self.games))
        for i, g in enumerate(SOURCES[1:]):
            items = [it for it in iter_set(DEV_SETS[g]) if it["id"].split("-", 1)[0] not in self.fit_games[g]]
            if not items:
                raise ValueError(f"{g}: no dev games disjoint from the training sample")
            ex = encode(tok, items)
            rows = rng.permutation(len(ex))
            batches = (collate(ex, rows[start:start + 64].tolist(), self.pad, self.device)[0]
                       for start in range(0, len(rows), 64))
            collect(g, batches, per_game + (i < extra))
        return torch.cat([a for a, _ in parts]), torch.cat([src for _, src in parts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_a")
    ap.add_argument("model_b")
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--self_control", action="store_true", help="diff model_b against itself")
    ap.add_argument("--latents", type=int, default=16384)
    ap.add_argument("--k", type=int, default=100, help="BatchTopK latents per token; 0 = L1 penalty with --lam")
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--init_norm", type=float, default=None, help="decoder norm per source at init (0.1 L1, 1 BatchTopK)")
    ap.add_argument("--min_fires", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--buffer", type=int, default=1 << 19, help="tokens per refill")
    ap.add_argument("--eval_tokens", type=int, default=1 << 18)
    ap.add_argument("--n_examples", type=int, default=50000, help="training examples per game to sample from")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/interp/crosscoder")
    args = ap.parse_args()

    b, cfg, tok = load_ckpt(args.model_b, args.device)
    a = b if args.self_control else load_ckpt(args.model_a, args.device)[0]
    data = Activations(a, b, args.layer, tok, args.lang_dir, args.n_examples, args.device, args.seed)
    first, _ = data.refill(args.buffer)
    scales = norm_scales(first).to(args.device)
    print(f"normalization scales (RMS norm / sqrt(d)): A {scales[0]:.3f} B {scales[1]:.3f}", flush=True)
    norms = (first / scales[:, None]).norm(dim=-1)  # a few huge tokens would dominate the squared error
    for i, m in enumerate("AB"):
        qs = torch.quantile(norms[:, i].cpu(), torch.tensor([0.5, 0.99, 0.999])).tolist()
        print(f"  token norm / sqrt(d), model {m}: median {qs[0] / cfg.d_model ** 0.5:.2f} 99% "
              f"{qs[1] / cfg.d_model ** 0.5:.2f} 99.9% {qs[2] / cfg.d_model ** 0.5:.2f} "
              f"max {norms[:, i].max().item() / cfg.d_model ** 0.5:.2f}", flush=True)

    def batches():
        acts = first
        while True:
            for i in range(0, len(acts) - args.batch_size + 1, args.batch_size):
                yield acts[i : i + args.batch_size] / scales[:, None]
            acts, _ = data.refill(args.buffer)

    cc = Crosscoder(2, cfg.d_model, args.latents, seed=args.seed, k=args.k, init_norm=args.init_norm).to(args.device)
    train(cc, batches(), args.steps, args.lam, args.lr, log_every=1000)

    del first
    acts, src = data.held_out(tok, args.eval_tokens)
    acts = acts / scales[:, None]
    st = evaluate(cc, acts)
    live = (st["fire_rate"] > 0).to(args.device)
    rel, dcos = cc.relative_norm()[live].cpu(), cc.decoder_cos()[live].cpu()
    hist = np.histogram(rel.numpy(), bins=[0, 0.1, 0.3, 0.7, 0.9, 1.0 + 1e-9])[0].tolist()
    print(f"\nFVU A {st['fvu'][0]:.3f} B {st['fvu'][1]:.3f} | L0 {st['l0']:.1f} | dead {100 * st['dead']:.1f}%")
    print(f"relative norm of {int(live.sum())} live latents, bins [0,.1) [.1,.3) [.3,.7) [.7,.9) [.9,1]: {hist}")
    shared = (rel > 0.3) & (rel < 0.7)
    q = torch.quantile(dcos[shared], torch.tensor([0.05, 0.25, 0.5])).tolist() if shared.any() else []
    print("decoder cosine of shared latents, 5/25/50th percentiles: " + " ".join(f"{v:.3f}" for v in q))

    # Which data each latent fires on: share of its activation mass per source, over the eval tokens.
    mass = torch.zeros(args.latents, len(SOURCES), dtype=torch.float64)
    with torch.no_grad():
        for i in range(0, len(acts), 4096):
            f = cc.encode(acts[i : i + 4096]).double().cpu()
            mass += f.T @ torch.nn.functional.one_hot(src[i : i + 4096], len(SOURCES)).double()
    tokens_per_source = torch.bincount(src, minlength=len(SOURCES)).double()
    density = mass / tokens_per_source  # mean activation per token of each source
    share = density / density.sum(1, keepdim=True).clamp(min=1e-12)
    r = cc.relative_norm().cpu()
    groups = {"A-only": r < 0.1, "B-only": r > 0.9, "shared": (r > 0.3) & (r < 0.7)}

    # Latent Scaling of the one-model latents along their decoder in their own model; nu = the other model's share.
    frequent = (st["fire_rate"] * len(acts) >= args.min_fires).cpu()
    scaling = {}
    for name, own, lean in (("A-only", 0, r < 0.3), ("B-only", 1, r > 0.7)):
        idx = torch.nonzero(lean & frequent).flatten()
        if not len(idx):
            continue
        ls = latent_scaling(cc, acts, idx.tolist(), source=own)
        nu_err, nu_rec = ls["nu_err"][1 - own], ls["nu_rec"][1 - own]
        real = (ls["beta_err"][1 - own] >= 0) & (nu_err < 0.2) & (nu_rec < 0.5)
        groups[f"{name} (scaled)"] = torch.zeros_like(r, dtype=torch.bool).index_fill_(0, idx[real], True)
        quart = lambda v: " ".join(f"{x:.2f}" for x in torch.quantile(v.float(), torch.tensor([.25, .5, .75])).tolist())
        print(f"Latent Scaling, r {'< 0.3' if own == 0 else '> 0.7'}, firing >= {args.min_fires} times: {len(idx)} "
              f"latents, nu_err quartiles "
              f"{quart(nu_err)}, nu_rec quartiles {quart(nu_rec)}; really {name[0]}-only (nu_err < 0.2, nu_rec < 0.5): {int(real.sum())}")
        scaling[name] = {"latents": idx.tolist(), "nu_err": nu_err.tolist(), "nu_rec": nu_rec.tolist(),
                         "beta_err": ls["beta_err"].tolist(), "beta_rec": ls["beta_rec"].tolist()}

    summary = {}
    for name, m in groups.items():
        m = m & live.cpu()
        top_src = share[m].argmax(1)
        counts = {s: int((top_src == i).sum()) for i, s in enumerate(SOURCES)}
        summary[name] = {"count": int(m.sum()), "by_top_source": counts}
        print(f"{name:16s} {int(m.sum()):6d} latents; most active on: "
              + " ".join(f"{s} {c}" for s, c in counts.items()))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(args.model_a).stem if not args.self_control else Path(args.model_b).stem}-vs-" \
          f"{Path(args.model_b).stem}-L{args.layer}-{f'k{args.k}' if args.k else f'l1-{args.lam:g}'}"
    torch.save({"state": cc.state_dict(), "scales": scales.cpu(), "args": vars(args)}, out / f"{tag}.pt")
    (out / f"{tag}.json").write_text(json.dumps({
        "args": vars(args), "eval_sets": {"lang": "val.bin", **DEV_SETS},
        "eval_tokens": dict(zip(SOURCES, tokens_per_source.long().tolist())),
        "fvu": st["fvu"], "l0": st["l0"], "dead": st["dead"], "rel_hist": hist,
        "shared_cos_quantiles": q, "groups": summary, "latent_scaling": scaling, "share": share.tolist(),
        "relative_norm": cc.relative_norm().cpu().tolist(), "fire_rate": st["fire_rate"].tolist()}, indent=1))


if __name__ == "__main__":
    main()
