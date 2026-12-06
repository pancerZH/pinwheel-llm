"""Tokenized datasets on disk: data/tok<V>/<dataset>/{train,val}.bin, flat token ids: uint16, or the dtype meta.json
names (uint32 past 65536 tokens: Qwen3's 151936, stage 13)."""

import json
from pathlib import Path

import numpy as np
import torch

DTYPE = np.uint16


def token_dtype(vocab_size):
    """The narrowest unsigned dtype that holds every token id."""
    return np.uint16 if vocab_size <= 1 << 16 else np.uint32


class TokenData:
    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.dtype = np.dtype(self.meta.get("dtype", "uint16"))
        self.tokenizer_path = self.dir.parent / "tokenizer.json"
        # Val tokens inside a 64-token span found verbatim in training text (scripts/decontam.py).
        overlap = self.dir / "val_overlap.npy"
        self.val_overlap = np.load(overlap) if overlap.exists() else None

    def _tokens(self, split):
        # A fresh memmap on every call keeps numpy from holding on to the pages (nanoGPT trick).
        return np.memmap(self.dir / f"{split}.bin", dtype=self.dtype, mode="r")

    def random_batch(self, B, T, device):
        """B random windows of T + 1 tokens from train.bin, as (inputs, targets)."""
        data = self._tokens("train")
        starts = np.random.randint(0, len(data) - T - 1, size=B)
        x = torch.from_numpy(np.stack([data[s : s + T + 1] for s in starts]).astype(np.int64))
        if torch.device(device).type == "cuda":
            x = x.pin_memory()
        x = x.to(device, non_blocking=True)
        return x[:, :-1], x[:, 1:]

    def sequential_batch(self, B, T, index, device):
        """Batch `index` of one pass through train.bin in order: B consecutive windows of T tokens."""
        data = self._tokens("train")
        start = index * B * T
        assert start + B * T + 1 <= len(data), f"train.bin has {len(data):,} tokens, batch {index} needs more"
        x = torch.from_numpy(data[start : start + B * T + 1].astype(np.int64))
        if torch.device(device).type == "cuda":
            x = x.pin_memory()
        x = x.to(device, non_blocking=True)
        return x[:-1].view(B, T), x[1:].view(B, T)

    def val_batches(self, B, T, n_tokens, device, *, start_token=0):
        """The same windows every time: n_tokens of val.bin from start_token, cut into (B, T) batches.

        Also yields a (B,) bool tensor: True for a window with no token in val_overlap, or None
        when there is no mask for this part of val.
        """
        data = self._tokens("val")
        for b in range(min(n_tokens, len(data) - start_token - 1) // (B * T)):
            lo = start_token + b * B * T
            hi = lo + B * T + 1
            chunk = torch.from_numpy(data[lo:hi].astype(np.int64)).to(device)
            clean = None
            if self.val_overlap is not None and hi <= len(self.val_overlap):
                ov = self.val_overlap[lo:hi]
                clean = torch.tensor([not ov[i * T : i * T + T + 1].any() for i in range(B)], device=device)
            yield chunk[:-1].view(B, T), chunk[1:].view(B, T), clean
