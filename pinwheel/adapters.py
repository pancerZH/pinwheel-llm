"""Adapters on a frozen base (stage 7l): LoRA on every linear layer of the blocks, or a ladder side network; or only
some of the model's own weights trained (stage 14e).

    lora:<r>     each nn.Linear in the blocks gets W x + s B A x, A (r, in) and B (out, r), B starting at 0 and
                 s = 4 / sqrt(r) (1 at r = 16; rank-stabilized, so one lr suits every rank). merge_lora folds B A
                 into W, after which the model is a plain GPT again.
    side:<width> a small network beside the frozen trunk (ladder side-tuning, Sung et al. 2022, position-wise): the
                 output of every block, RMS-normalized and projected down to `width`, is added to the side stream,
                 which then passes a SwiGLU MLP (hidden 4 * width); the side stream is projected back up (from 0)
                 and added to the trunk's output before the final norm. It needs no backward pass through the
                 trunk, and no cache of its own when generating. Saved with the checkpoint as "side".
    only:<names> the model's own parameters whose names start with one of the comma-separated prefixes (e.g.
                 blocks.9.mlp.,blocks.8.attn.) are trained, the rest frozen; nothing is added.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int):
        super().__init__()
        self.base = base
        self.scale = 4 / math.sqrt(r)
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_a), self.lora_b)

    def merged(self):
        with torch.no_grad():
            self.base.weight += (self.scale * self.lora_b.float() @ self.lora_a.float()).to(self.base.weight.dtype)
        return self.base


def _linears(model, kind):
    return [(parent, name) for parent in model.blocks.modules() for name, m in parent.named_children()
            if isinstance(m, kind)]


def add_lora(model, r):
    for parent, name in _linears(model, nn.Linear):
        setattr(parent, name, LoRALinear(getattr(parent, name), r))


def merge_lora(model):
    for parent, name in _linears(model, LoRALinear):
        setattr(parent, name, getattr(parent, name).merged())


class SideNet(nn.Module):
    def __init__(self, d_model, n_layer, width):
        super().__init__()
        self.width = width
        self.down = nn.ModuleList(nn.Linear(d_model, width, bias=False) for _ in range(n_layer))
        self.norms = nn.ModuleList(nn.RMSNorm(width, eps=1e-6) for _ in range(n_layer))
        self.gate_up = nn.ModuleList(nn.Linear(width, 8 * width, bias=False) for _ in range(n_layer))
        self.mlp_down = nn.ModuleList(nn.Linear(4 * width, width, bias=False) for _ in range(n_layer))
        self.up = nn.Linear(width, d_model, bias=False)
        for m in [*self.down, *self.gate_up, *self.mlp_down]:
            nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.up.weight)  # starts as the base model

    def forward(self, states):
        """states: the output of each block (B, T, d_model); returns what to add to the last one."""
        h = 0
        for s, down, norm, gate_up, mlp_down in zip(states, self.down, self.norms, self.gate_up, self.mlp_down):
            h = h + down(F.rms_norm(s, s.shape[-1:]))
            g, u = gate_up(norm(h)).chunk(2, dim=-1)
            h = h + mlp_down(F.silu(g) * u)
        return self.up(h)


def attach(model, spec):
    """Freeze the model and add the adapter `spec` (lora:<r>, side:<width> or only:<names>); returns the trainable
    parameters."""
    kind, size = spec.split(":", 1)
    model.requires_grad_(False)
    if kind == "only":
        prefixes = tuple(size.split(","))
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith(prefixes))
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError(f"no parameter matches {spec}")
    elif kind == "lora":
        add_lora(model, int(size))
    elif kind == "side":
        model.side = SideNet(model.cfg.d_model, model.cfg.n_layer, int(size)).to(model.tok_emb.weight.device)
    else:
        raise ValueError(f"unknown adapter: {spec}")
    return [p for p in model.parameters() if p.requires_grad]
