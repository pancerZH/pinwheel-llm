"""Weight-only quantization for CPU inference (stage 5f).

    uv run python -m pinwheel.quant ckpt/<run>.pt --check --set squad-val   # CPU kernels against the GPU path
    uv run python -m pinwheel.quant ckpt/<run>.pt --speed                   # CPU latency of every scheme

quantize(model, scheme) swaps each linear layer of the blocks, and the tied output head, for a QLinear holding
rounded weights: "int8" (one scale per output row, symmetric) or "int4-g<G>" (a scale and a zero per group of G
inputs, the layout of PyTorch's int4 CPU kernel). The embedding table gets the same rounded values, so input and
output stay tied. Norms, RoPE and attention stay in floating point. On the CPU, with float32 inputs, a QLinear
calls PyTorch's int8 / int4 weight-only matmul; anywhere else it multiplies by the rounded weights in floating
point, which is the same function, so the quality evals (pinwheel.qa / eval / bench --quant) run on the GPU.
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMES = ("int8", "int4-g32", "int4-g64")  # groups of 128 do not divide d_ff = 1728


def parse(scheme):
    """(bits, group size); the group is None for int8, which has one scale per row."""
    if scheme == "int8":
        return 8, None
    bits, _, group = scheme.partition("-g")
    if bits != "int4" or not group.isdigit():
        raise ValueError(f"unknown scheme {scheme!r}, expected one of {SCHEMES}")
    return 4, int(group)


class QLinear(nn.Module):
    """A bias-free linear layer with int8 or int4 weights."""

    def __init__(self, weight, scheme):
        super().__init__()
        self.scheme = scheme
        self.bits, self.group = parse(scheme)
        w = weight.detach().float()
        self.out_features, self.in_features = n, k = w.shape
        if self.bits == 8:
            scale = (w.abs().amax(1) / 127).clamp(min=1e-12)
            self.register_buffer("q", torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale)
            self.zero = None
        else:  # w ~ (q - 8) * scale + zero for q in 0..15, per group of inputs
            if k % self.group:
                raise ValueError(f"{scheme}: {k} inputs do not split into groups of {self.group}")
            g = w.view(n, k // self.group, self.group)
            lo, hi = g.amin(-1), g.amax(-1)
            scale = ((hi - lo) / 15).clamp(min=1e-12)
            q = torch.round((g - lo[..., None]) / scale[..., None]).clamp(0, 15)
            self.register_buffer("q", q.to(torch.uint8).view(n, k))
            self.register_buffer("scale", scale)
            self.register_buffer("zero", lo + 8 * scale)
        self._dense = self._packed = None  # caches: float weights off the CPU, the int4 kernel's layout on it

    def weight(self):
        """The rounded weights, float32."""
        if self.bits == 8:
            return self.q.float() * self.scale[:, None]
        n, k, g = self.out_features, self.in_features, self.group
        q = self.q.view(n, k // g, g).float()
        return ((q - 8) * self.scale[..., None] + self.zero[..., None]).view(n, k)

    def forward(self, x):
        if x.device.type != "cpu" or x.dtype != torch.float32:
            if self._dense is None:
                self._dense = self.weight()
            return F.linear(x, self._dense.to(x.dtype))
        flat = x.reshape(-1, self.in_features).contiguous()
        if self.bits == 8:
            y = torch.ops.aten._weight_int8pack_mm(flat, self.q, self.scale)
        else:
            if self._packed is None:
                self._packed = (torch.ops.aten._convert_weight_to_int4pack_for_cpu(self.q.int(), 1),
                                torch.stack([self.scale, self.zero], -1).transpose(0, 1).contiguous())
            y = torch.ops.aten._weight_int4pack_mm_for_cpu(flat, self._packed[0], self.group, self._packed[1])
        return y.view(*x.shape[:-1], self.out_features)


def quantize(model, scheme):
    """Quantize a GPT in place: every linear layer of the blocks and the tied head / embedding."""
    for module in list(model.blocks.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, QLinear(child.weight, scheme))
    model.head = QLinear(model.tok_emb.weight, scheme)
    with torch.no_grad():
        model.tok_emb.weight.copy_(model.head.weight())
    return model


def stored_mb(model):
    """MB of weights the forward pass reads: rounded weights with fp16 scales (the embedding shares the head's),
    everything else in float32."""
    q = [m for m in model.modules() if isinstance(m, QLinear)]
    rest = sum(p.numel() for n, p in model.named_parameters()
               if not n.startswith("mtp.") and not (q and n == "tok_emb.weight"))
    return (sum(m.q.numel() * m.bits / 8 + 2 * (m.scale.numel() + (0 if m.zero is None else m.zero.numel()))
                for m in q) + 4 * rest) / 1e6


@torch.no_grad()
def window_losses(model, windows):
    """Mean next-token loss of each window (rows of a (n, T + 1) token tensor)."""
    x, y = windows[:, :-1], windows[:, 1:]
    return torch.stack([model(x[i : i + 1], y[i : i + 1]) for i in range(len(windows))]).float()


@torch.no_grad()
def check(path, schemes, data_dir, n_windows, qa_set, limit):
    """Each scheme on the CPU (float32, int kernels) against the GPU (bfloat16, as the evals run)."""
    import numpy as np

    from pinwheel.data import TokenData
    from pinwheel.qa import evaluate, load_set, summarize
    from pinwheel.sample import load_checkpoint

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    T = ckpt["model_config"]["max_seq_len"]
    val = TokenData(data_dir)._tokens("val")
    windows = torch.from_numpy(np.stack([val[i * T : (i + 1) * T + 1] for i in range(n_windows)]).astype(np.int64))
    items = load_set(qa_set, limit) if qa_set else None
    for scheme in [None, *schemes]:
        name = scheme or "bf16 / fp32"
        cpu, tok = load_checkpoint(path, "cpu", scheme)
        gpu, _ = load_checkpoint(path, "cuda", scheme)
        lc = window_losses(cpu, windows)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = window_losses(gpu, windows.cuda()).cpu()
            lc_logits, lg_logits = cpu(windows[:1, :-1]), gpu(windows[:1, :-1].cuda()).float().cpu()
        top1 = (lc_logits.argmax(-1) == lg_logits.argmax(-1)).float().mean().item()
        print(f"{name:12s} val loss over {n_windows} windows: cpu {lc.mean():.4f}  gpu {lg.mean():.4f}  "
              f"diff {(lc - lg).mean():+.4f} (max per window {(lc - lg).abs().max():.4f})  same top-1 {top1:.4f}")
        if items:
            rc = evaluate(cpu, tok, items, batch_size=16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rg = evaluate(gpu, tok, items, batch_size=64)
            same = sum(a["pred"] == b["pred"] for a, b in zip(rc, rg)) / len(items)
            print(f"{'':12s} {qa_set} first {len(items)}: F1 cpu {summarize(rc)['f1']:.2f}  "
                  f"gpu {summarize(rg)['f1']:.2f}  same answer {same:.3f}")
        del cpu, gpu
        torch.cuda.empty_cache()


@torch.no_grad()
def speed(path, schemes, prompt_len, new_tokens, threads, reps):
    """Batch-1 CPU latency: the prompt's forward pass (time to first token) and greedy decoding."""
    from pinwheel.sample import load_checkpoint

    torch.set_num_threads(threads)
    ids = torch.randint(100, 8000, (1, prompt_len), generator=torch.Generator().manual_seed(0))
    print(f"CPU, {threads} threads, prompt {prompt_len} tokens, then {new_tokens} greedy tokens, best of {reps}")
    for scheme in [None, *schemes]:
        model, _ = load_checkpoint(path, "cpu", scheme)
        first, per_token = [], []
        for _ in range(reps + 1):  # the first round warms up (and packs the int4 weights)
            t0 = time.perf_counter()
            gen = model.generate(ids, new_tokens, temperature=0)
            next(gen)
            t1 = time.perf_counter()
            for _ in gen:
                pass
            t2 = time.perf_counter()
            first.append(t1 - t0)
            per_token.append((t2 - t1) / (new_tokens - 1))
        first, per_token = min(first[1:]), min(per_token[1:])
        print(f"  {scheme or 'fp32':10s} weights {stored_mb(model):5.1f} MB  first token {1000 * first:6.1f} ms"
              f"  then {1000 * per_token:5.2f} ms/token ({1 / per_token:5.0f} tok/s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    p.add_argument("--check", action="store_true", help="CPU against GPU for each scheme")
    p.add_argument("--data_dir", default="data/tok8192/fineweb-edu", help="--check: its val.bin")
    p.add_argument("--windows", type=int, default=8, help="--check: val windows of max_seq_len tokens")
    p.add_argument("--set", help="--check: also greedy answers on this QA set")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--speed", action="store_true", help="batch-1 CPU latency for each scheme")
    p.add_argument("--prompt_len", type=int, default=512)
    p.add_argument("--new_tokens", type=int, default=128)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    # Run as -m this file is __main__, while load_checkpoint quantizes with pinwheel.quant: use that module's
    # functions, so that isinstance(m, QLinear) sees one class.
    from pinwheel import quant

    if args.check:
        quant.check(args.ckpt, args.schemes, args.data_dir, args.windows, args.set, args.limit)
    if args.speed:
        quant.speed(args.ckpt, args.schemes, args.prompt_len, args.new_tokens, args.threads, args.reps)


if __name__ == "__main__":
    main()
