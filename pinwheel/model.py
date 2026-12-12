"""A small Llama-style decoder: RMSNorm, RoPE, GQA, SwiGLU, tied embeddings.

qk_norm=True adds an RMSNorm on every head's queries and keys (QK-Norm), so attention scores depend
only on the angle between q and k and on the norms' gains, not on how large wq and wk grow.

arch="gpt2" swaps three of them back to GPT-2: LayerNorm, learned absolute positions and a GELU MLP
(pair it with n_kv_head = n_head for plain multi-head attention).

n_loop > 1 runs the middle layers n_loop times with the same weights (looped / recurrent depth): the
first n_prelude and the last n_coda layers run once, and a learned loop embedding, one vector per pass,
is added to the residual stream at the start of each pass.

mtp > 0 adds DeepSeek-V3's multi-token prediction modules, used only in training: module k mixes the
hidden state at position i with the embedding of token i + k, runs one more block and predicts token
i + k + 1 through the shared output head. forward(..., mtp=True) returns their losses too.
"""

import math
from collections import defaultdict
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    n_layer: int = 10
    n_head: int = 10
    n_kv_head: int = 5
    d_model: int = 640
    d_ff: int = 1728
    max_seq_len: int = 1024
    rope_base: float = 10000.0
    arch: str = "llama"  # "llama" or "gpt2" (see the module docstring)
    qk_norm: bool = False
    zero_init: bool = False  # wo and w_down start at 0, so every block starts as the identity
    emb_std: float = 0.02  # init std of the tied embedding
    n_loop: int = 1  # passes through the middle layers (see the module docstring)
    n_prelude: int = 1  # with n_loop > 1: layers before the loop, run once
    n_coda: int = 1  # with n_loop > 1: layers after the loop, run once
    mtp: int = 0  # multi-token prediction modules (see the module docstring)
    bidir_prefix: int = 0  # the first this many positions attend to each other both ways (a prefix LM); 0: all causal
    bidir_until: int = -1  # >= 0: a prefix LM whose prefix is each row's own, through its first token of this id (the
    # SFT prompt's <|assistant|>, or Qwen3's "Answer"); rows without it (pretraining text) stay causal
    head_dim: int = 0  # width of an attention head; 0: d_model // n_head (Qwen3 0.6B and 4B differ, stage 13)
    ce_chunk: int = 0  # > 0: the training loss never builds the (B, T, V) logits, see GPT.chunked_loss (stage 13)

    def attn_head_dim(self):
        return self.head_dim or self.d_model // self.n_head


def rope_tables(head_dim, max_len, base):
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)  # (max_len, head_dim / 2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each pair of channels (x1, x2) by an angle that depends on the position."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class KVCache:
    """Keys and values of one layer, filled in as tokens are generated.

    For prompts of different lengths (GPT.generate_ragged) every prompt is put in right-aligned, so all rows
    write their next token into the same slot; `start` is the slot where each row's prompt begins, and
    `mask` hides the empty slots in front of it.
    """

    def __init__(self, max_len):
        self.max_len, self.pos, self.k, self.v = max_len, 0, None, None
        self.start = self.mask = None

    def put(self, rows, k, v, end, batch):
        """The prefilled keys and values of some rows of a batch, placed so they end just before slot `end`."""
        if self.k is None:
            self.k = k.new_zeros(batch, k.size(1), self.max_len, k.size(3))
            self.v = v.new_zeros(batch, v.size(1), self.max_len, v.size(3))
        self.k[rows, :, end - k.size(2) : end] = k
        self.v[rows, :, end - v.size(2) : end] = v

    def update(self, k, v):
        B, H, T, D = k.shape
        assert T == 1 or self.pos == 0, "a prompt can only go into an empty cache"
        if self.k is None:
            self.k = k.new_zeros(B, H, self.max_len, D)
            self.v = v.new_zeros(B, H, self.max_len, D)
        self.k[:, :, self.pos : self.pos + T] = k
        self.v[:, :, self.pos : self.pos + T] = v
        self.pos += T
        return self.k[:, :, : self.pos], self.v[:, :, : self.pos]


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.n_kv_head = cfg.n_head, cfg.n_kv_head
        self.head_dim = cfg.attn_head_dim()
        self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.d_model, bias=False)
        # One head_dim gain for queries and one for keys, shared by the heads of a layer.
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if cfg.qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if cfg.qk_norm else None

    def forward(self, x, cos, sin, cache=None, prefix=None):
        """prefix: (B,) prefix-LM lengths, or None for causal."""
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:  # norm 8 (= sqrt(head_dim)) times the gain, so |score| <= 8 * gain^2
            q, k = self.q_norm(q), self.k_norm(k)
        if cos is not None:  # RoPE; gpt2 adds learned positions to the input instead
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v)
        if cache is not None and cache.mask is not None:
            # Prompts of different lengths, one new token each: the mask hides the empty slots before each prompt.
            # With a mask SDPA's GQA falls back to a slow kernel (10x here), so the query heads that share a key
            # head go in as that head's query rows instead.
            q = q.reshape(B, self.n_kv_head, -1, self.head_dim)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=cache.mask[..., : k.size(2)])
            y = y.reshape(B, self.n_head, T, self.head_dim)
        elif prefix is not None and T > 1:
            if prefix == "bidir":
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
            elif prefix == "causal":
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                # Prefix LM: causal, except that positions inside a row's prefix also see the later ones there.
                if prefix.ndim == 4:
                    mask = prefix
                else:
                    S = k.size(2)
                    qp, kp = torch.arange(S - T, S, device=x.device)[:, None], torch.arange(S, device=x.device)
                    inside = prefix[:, None, None, None]
                    mask = (kp <= qp) | ((kp < inside) & (qp < inside))  # (B, 1, T, S)
                rep = self.n_head // self.n_kv_head
                y = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=mask)
        else:
            # A prompt needs the causal mask; a single new token may see everything in the cache.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GeluMLP(nn.Module):
    """GPT-2's MLP: up-projection, GELU, down-projection."""

    def __init__(self, cfg):
        super().__init__()
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.gelu(self.w_up(x), approximate="tanh"))


def make_norm(cfg):
    return nn.LayerNorm(cfg.d_model) if cfg.arch == "gpt2" else nn.RMSNorm(cfg.d_model, eps=1e-6)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = make_norm(cfg)
        self.attn = Attention(cfg)
        self.mlp_norm = make_norm(cfg)
        self.mlp = GeluMLP(cfg) if cfg.arch == "gpt2" else SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None, prefix=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, prefix)
        return x + self.mlp(self.mlp_norm(x))


class MTP(nn.Module):
    """One multi-token prediction module (DeepSeek-V3); its output goes through the shared head."""

    def __init__(self, cfg):
        super().__init__()
        self.h_norm, self.e_norm = make_norm(cfg), make_norm(cfg)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = Block(cfg)
        self.norm = make_norm(cfg)

    def forward(self, h, e, cos, sin):
        """h: hidden states at positions i, e: embeddings of tokens i + k; returns new hidden states."""
        x = self.proj(torch.cat([self.h_norm(h), self.e_norm(e)], dim=-1))
        # Under autocast proj returns bf16; keep this residual stream in h's dtype (fp32), like the trunk's.
        return self.block(x.to(h.dtype), cos, sin)


def layer_order(cfg):
    """(block index, loop pass starting there or None) for every layer, in the order they run."""
    if cfg.n_loop == 1:
        return [(b, None) for b in range(cfg.n_layer)]
    first, end = cfg.n_prelude, cfg.n_layer - cfg.n_coda
    if not 0 <= first < end <= cfg.n_layer:
        raise ValueError("the loop needs at least one layer between the prelude and the coda")
    return ([(b, None) for b in range(first)]
            + [(b, r if b == first else None) for r in range(cfg.n_loop) for b in range(first, end)]
            + [(b, None) for b in range(end, cfg.n_layer)])


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.arch not in ("llama", "gpt2"):
            raise ValueError(f"unknown arch: {cfg.arch}")
        self.cfg = cfg
        self.order = layer_order(cfg)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model) if cfg.arch == "gpt2" else None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = make_norm(cfg)
        self.head = None  # pinwheel.quant puts a quantized copy of the tied output head here
        self.side = None  # pinwheel.adapters: a side network reading every block's output (stage 7l)
        self.loop_emb = nn.Parameter(torch.zeros(cfg.n_loop, cfg.d_model)) if cfg.n_loop > 1 else None
        with torch.random.fork_rng(devices=[]):  # their default init would move the trunk's draws
            self.mtp = nn.ModuleList(MTP(cfg) for _ in range(cfg.mtp))
        cos, sin = rope_tables(cfg.attn_head_dim(), cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # The trunk draws first and the MTP modules after it, so with the same seed the trunk
        # starts from the same weights with or without them (the stage 3a MTP runs predate this and did not).
        for mtp_part in (False, True):
            for name, m in self.named_modules():
                if name.startswith("mtp.") == mtp_part and isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)
            if not mtp_part:
                nn.init.normal_(self.tok_emb.weight, std=cfg.emb_std)
            # Projections that write into the residual stream start smaller, so its variance
            # does not grow with depth; with zero_init they start at 0.
            for name, p in self.named_parameters():
                if name.startswith("mtp.") == mtp_part and name.endswith(("wo.weight", "w_down.weight")):
                    if cfg.zero_init:
                        nn.init.zeros_(p)
                    else:
                        nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def forward(self, idx, targets=None, caches=None, reduction="mean", mtp=False, n_loop=None, prefix=None, last=False):
        """Logits (B, T, V), or the cross-entropy loss when targets are given. last: only the last position's
        logits (B, 1, V), as generation needs.

        With mtp=True, a list: the next-token loss, then the loss of each MTP module (module k scores
        the T - k positions whose token i + k + 1 is still among the targets). n_loop runs fewer passes
        through the loop than cfg.n_loop (training with a random number of passes). prefix: (B,) prefix-LM
        lengths for this pass instead of the config's (prefix-LM pretraining, stage 12c; 0 is causal).
        """
        T = idx.size(1)
        x, cos, sin = self._trunk(idx, caches, n_loop, prefix)
        h = self.norm(x[:, -1:] if last else x)
        if targets is not None and self.cfg.ce_chunk and not mtp:
            return self.chunked_loss(h, targets, reduction)
        logits = self.project(h)
        if targets is None:
            return logits
        losses = [self._loss(logits, targets, reduction)]
        for k, module in enumerate(self.mtp if mtp else [], start=1):
            n = T - k
            x = module(x[:, :n], self.tok_emb(targets[:, k - 1 : k - 1 + n]),
                       None if cos is None else cos[:n], None if sin is None else sin[:n])
            losses.append(self._loss(F.linear(module.norm(x), self.tok_emb.weight), targets[:, k:], reduction))
        return losses if mtp else losses[0]

    def _trunk(self, idx, caches=None, n_loop=None, prefix=None):
        """The residual stream after the last block, and the RoPE tables of these positions."""
        T = idx.size(1)
        pos = caches[0].pos if caches else 0
        start = caches[0].start if caches else None
        # Rows of different lengths count positions from the start of their own prompt: (B, T).
        positions = None if start is None else pos - start[:, None] + torch.arange(T, device=idx.device)
        x = self.tok_emb(idx)
        if self.pos_emb is None and positions is None:
            cos, sin = self.cos[pos : pos + T], self.sin[pos : pos + T]
        elif self.pos_emb is None:
            cos, sin = self.cos[positions][:, None], self.sin[positions][:, None]  # (B, 1, T, head_dim / 2)
        else:
            cos = sin = None
            x = x + self.pos_emb(torch.arange(pos, pos + T, device=idx.device) if positions is None else positions)
        order = self.order if n_loop is None else self.loop_order(n_loop)
        if prefix is None and T > 1 and pos == 0:  # later tokens see the whole cache anyway
            prefix = self.prefix_lengths(idx)
        # Fast-path uniform full-bidirectional or pure-causal batches into FlashAttention (enable_gqa=True),
        # and otherwise build the 4D prefix mask once instead of rebuilding it in every block.
        block_prefix = prefix
        if isinstance(prefix, torch.Tensor) and T > 1 and caches is None:
            if bool((prefix >= T).all()):
                block_prefix = "bidir"
            elif bool((prefix <= 1).all()):
                block_prefix = "causal"
            else:
                qp = torch.arange(T, device=idx.device)[:, None]
                kp = torch.arange(T, device=idx.device)
                inside = prefix[:, None, None, None]
                block_prefix = (kp <= qp) | ((kp < inside) & (qp < inside))  # (B, 1, T, T)
        states = []
        for i, (b, loop) in enumerate(order):
            if loop is not None:
                x = x + self.loop_emb[loop]
            x = self.blocks[b](x, cos, sin, caches[i] if caches else None, block_prefix)
            states.append(x)
        if self.side is not None:
            x = x + self.side(states)
        return x, cos, sin

    def prefix_lengths(self, idx):
        """Each row's prefix-LM length (B,), or None for a causal model."""
        cfg = self.cfg
        if cfg.bidir_until >= 0:
            hit = idx == cfg.bidir_until
            return torch.where(hit.any(1), hit.int().argmax(1) + 1, 0)
        if cfg.bidir_prefix:
            return torch.full((idx.size(0),), cfg.bidir_prefix, device=idx.device)
        return None

    def project(self, h):
        """Logits of hidden states: the output head is tied to the embedding (pinwheel.quant may put a copy here)."""
        return F.linear(h, self.tok_emb.weight) if self.head is None else self.head(h)

    def hidden(self, idx, prefix=None):
        """The final normalized hidden states (B, T, d_model); the logits are these times the embedding. prefix: (B,)
        prefix-LM lengths for this pass, as in forward."""
        return self.norm(self._trunk(idx, prefix=prefix)[0])

    def chunked_loss(self, h, targets, reduction):
        """The cross-entropy of F.cross_entropy(logits, targets) (ignore_index -100), without the (B, T, V) logits: with
        Qwen3's 151,936-token vocabulary they take ~5 GB in fp32 at 4 x 1024 tokens, more with their gradient. Only
        the positions with a target go through the output head, ce_chunk at a time, and each chunk's logits are
        computed again in the backward pass instead of being kept."""
        keep = targets != -100
        hs, ts = h[keep], targets[keep]
        ce = lambda a, b: F.cross_entropy(F.linear(a, self.tok_emb.weight).float(), b, reduction="none")
        c = self.cfg.ce_chunk
        losses = torch.cat([checkpoint(ce, hs[i : i + c], ts[i : i + c], use_reentrant=False)
                            for i in range(0, len(ts), c)]) if len(ts) else hs.new_zeros(0, dtype=torch.float)
        if reduction == "mean":
            return losses.mean()
        if reduction == "sum":
            return losses.sum()
        return losses.new_zeros(targets.numel()).masked_scatter(keep.view(-1), losses)  # flat, like _loss

    @staticmethod
    def _loss(logits, targets, reduction):
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), reduction=reduction)

    def loop_order(self, n_loop):
        if not 1 <= n_loop <= self.cfg.n_loop:
            raise ValueError(f"n_loop must be between 1 and {self.cfg.n_loop}")
        return layer_order(replace(self.cfg, n_loop=n_loop))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def flops_per_token(self, seq_len, n_loop=None):
        """Training FLOPs per token: 6 per parameter (forward + backward) plus the attention scores.

        A looped block counts once per pass, and every MTP module uses the output head once more.
        """
        cfg = self.cfg
        order = self.order if n_loop is None else self.loop_order(n_loop)
        block_params = [sum(p.numel() for p in block.parameters()) for block in self.blocks]
        reused = sum(block_params[b] for b, _ in order) - sum(block_params)
        matmul_params = self.num_params() + reused + cfg.mtp * cfg.vocab_size * cfg.d_model
        return 6 * matmul_params + 12 * (len(order) + cfg.mtp) * cfg.n_head * cfg.attn_head_dim() * seq_len

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
        """Yield sampled token ids, a (B,) tensor per step, using a KV cache."""
        max_new_tokens = min(max_new_tokens, self.cfg.max_seq_len - idx.size(1))
        caches = [KVCache(idx.size(1) + max_new_tokens) for _ in self.order]  # one per layer run
        logits = self(idx, caches=caches, last=True)[:, -1]
        yield from self._decode(logits, caches, max_new_tokens, temperature, top_k, top_p, generator)

    @torch.no_grad()
    def generate_ragged(self, prompts, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None,
                        prefill_rows=64):
        """generate() for prompts of different lengths (lists of ids), decoded together as one batch.

        Each distinct prompt is prefilled once, with up to prefill_rows others of its length and no padding;
        its keys and values then go right-aligned into one cache for all the rows that hold it.
        """
        device = self.tok_emb.weight.device
        end = max(map(len, prompts))
        max_new_tokens = min(max_new_tokens, self.cfg.max_seq_len - end)
        caches = [KVCache(end + max_new_tokens) for _ in self.order]
        rows_of = defaultdict(list)  # distinct prompt -> the rows that hold it
        for i, p in enumerate(prompts):
            rows_of[tuple(p)].append(i)
        by_len = defaultdict(list)
        for p in rows_of:
            by_len[len(p)].append(p)
        logits = None
        for group in by_len.values():
            for k in range(0, len(group), prefill_rows):
                chunk = group[k : k + prefill_rows]
                sub = [KVCache(len(chunk[0])) for _ in self.order]
                out = self(torch.tensor(chunk, device=device), caches=sub, last=True)[:, -1]
                src = torch.tensor([j for j, p in enumerate(chunk) for _ in rows_of[p]], device=device)
                rows = torch.tensor([r for p in chunk for r in rows_of[p]], device=device)
                if logits is None:
                    logits = out.new_empty(len(prompts), out.size(-1))
                logits[rows] = out[src]
                for cache, s in zip(caches, sub):
                    cache.put(rows, s.k[src], s.v[src], end, len(prompts))
        start = end - torch.tensor([len(p) for p in prompts], device=device)
        mask = (torch.arange(end + max_new_tokens, device=device) >= start[:, None])[:, None, None]  # (B, 1, 1, S)
        for cache in caches:
            cache.pos, cache.start, cache.mask = end, start, mask
        yield from self._decode(logits, caches, max_new_tokens, temperature, top_k, top_p, generator)

    def _decode(self, logits, caches, max_new_tokens, temperature, top_k, top_p, generator):
        """Sample from the prompt's last logits, then feed each new token back through the cache."""
        for i in range(max_new_tokens):
            next_id = sample_next(logits, temperature, top_k, top_p, generator)
            yield next_id
            if i + 1 < max_new_tokens:
                logits = self(next_id[:, None], caches=caches)[:, -1]


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if top_k:
        kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth, -float("inf"))
    if top_p is not None and top_p < 1:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        # Keep the smallest set of tokens whose probabilities add up to top_p.
        drop = probs.cumsum(-1) - probs > top_p
        logits = logits.scatter(-1, order, sorted_logits.masked_fill(drop, -float("inf")))
    return torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1)
