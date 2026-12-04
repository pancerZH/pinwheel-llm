"""Why does the seal's removal reach T along a row or a diagonal but not along a column? Attention of the layer 0-1
heads by token offset.

Follow-up to othello_seal_patch.py --dir: along a row, L0.3 copies the seal's change into the next opponent cell and
it reaches T by layer 2; along a column, the layer 0-1 writes into the line and T are about zero. On a board line of
11 tokens, neighbouring cells are 1 token apart along a row, 11 along a column and 10 or 12 along a diagonal.

1. Offset profile: each layer 0-1 head's mean attention from a board cell to the board cell 1, 10, 11, 12, 2, 20,
   22, 24 tokens back, against what a uniform head (1 / (query position + 1)) would give.
2. On the seal pairs (A, the seal before T in the prompt: up, up-left, up-right, left): each head's attention from the
   opponent cell next to the seal to the seal, and from T to the opponent cell next to it, by step.
3. Both again with the q_norm and k_norm gains of rotary dims 0 and 32 (the highest frequency) zeroed in layers 0 and
   1, which breaks the board games (super_weights.py).

    uv run python scripts/othello_relay_attention.py ckpt/10e-quint-canon-120k.pt --out runs/interp/relay-attn-10e.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_probe import COLS
from othello_seal_patch import cell_pos, find_pairs, tokens
from othello_seal_paths import Paths
from pinwheel.qa import iter_set

OFFSETS = (1, 10, 11, 12, 2, 20, 22, 24)
SEAL_FIRST = ("up", "up-left", "up-right", "left")


def attention(cache, l, group):
    """Causal attention weights of layer l (B, H, T, T)."""
    q, k, _ = cache[l]
    k = k.repeat_interleave(group, 1)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    T = s.size(-1)
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
    return s.softmax(-1).float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="othello-canon-dev")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    P = Paths(model)
    layers = [int(l) for l in args.layers.split(",")]
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    pairs = {n: find_pairs(iter_set(args.set), args.n, n_opp=n) for n in (1, 2, 3)}
    cells = torch.tensor([cell_pos(s) for s in range(64)])
    qk = [model.blocks[l].attn.get_parameter(f"{x}_norm.weight") for l in layers for x in "qk"]
    saved = [p.detach().clone() for p in qk]
    report = {}

    for cond in ("base", "dims 0/32 zeroed"):
        with torch.no_grad():
            for p, s in zip(qk, saved):
                p.copy_(s)
                if cond != "base":
                    p[[0, 32]] = 0.0
        # Offset profile over the A boards of every pair.
        qs = [q for n in pairs for q in pairs[n]]
        prof = {f"L{l}.{h}": {d: [] for d in OFFSETS} for l in layers for h in range(cfg.n_head)}
        seal = {}  # (n_opp, step) -> head -> [line cell -> seal], [T -> line cell next to T]
        for n in pairs:
            for i in range(0, len(pairs[n]), 100):
                b = pairs[n][i:i + 100]
                x = tokens(tok, [q["A"] for q in b], col_ids, torch.tensor([q["t"] for q in b])).to(args.device)
                _, cache = P.run(x, save=True)
                for l in layers:
                    a = attention(cache, l, P.group)
                    for h in range(cfg.n_head):
                        for d in OFFSETS:
                            src = cells[cells - d >= cells[0]]
                            ok = torch.isin(src - d, cells)
                            prof[f"L{l}.{h}"][d].append(a[:, h, src[ok], src[ok] - d].flatten())
                        for j, q in enumerate(b):
                            if q["step"] not in SEAL_FIRST:
                                continue
                            s, near, t = cell_pos(q["seal"]), cell_pos(q["line"][-1]), cell_pos(q["t"])
                            first = cell_pos(q["line"][0])
                            d = seal.setdefault(f"opp{n} {q['step']}", {}).setdefault(f"L{l}.{h}", [[], []])
                            d[0].append(a[j, h, near, s].item())
                            d[1].append(a[j, h, t, first].item())
        uni = {}
        for d in OFFSETS:
            src = cells[cells - d >= cells[0]]
            uni[d] = (1 / (src[torch.isin(src - d, cells)].float() + 1)).mean().item()
        prof = {hd: {d: torch.cat(v).mean().item() for d, v in m.items()} for hd, m in prof.items()}
        seal = {k: {hd: [sum(v[0]) / len(v[0]), sum(v[1]) / len(v[1]), len(v[0])] for hd, v in m.items()}
                for k, m in sorted(seal.items())}
        report[cond] = {"profile": prof, "uniform": uni, "seal": seal}

        print(f"\n=== {cond}: mean attention from a board cell to the cell d tokens back"
              f" (row: 1, 2; diagonal: 10, 12, 20, 24; column: 11, 22)")
        print("  head  " + "".join(f"{d:>8d}" for d in OFFSETS))
        print("  unif  " + "".join(f"{uni[d]:8.3f}" for d in OFFSETS))
        for hd, m in prof.items():
            print(f"  {hd:5s} " + "".join(f"{m[d]:8.3f}" for d in OFFSETS))
        print(f"\n--- {cond}: on the seal pairs, attention (opponent cell next to the seal -> seal | T -> the opponent"
              f" cell next to T), heads with either >= 0.1 ---")
        for k, m in seal.items():
            n = next(iter(m.values()))[2]
            top = sorted(m.items(), key=lambda kv: -max(kv[1][:2]))
            print(f"  {k:16s} (n {n:3d}): " + ", ".join(f"{hd} {v[0]:.2f}|{v[1]:.2f}" for hd, v in top
                                                         if max(v[:2]) >= 0.1))

    with torch.no_grad():
        for p, s in zip(qk, saved):
            p.copy_(s)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ckpt": args.ckpt, **report}, indent=1))


if __name__ == "__main__":
    main()
