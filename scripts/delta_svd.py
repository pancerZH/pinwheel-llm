"""SVD effective rank and subspace orthogonality of weight deltas (dW = W_task - W_base) across tasks (stage 8).

Zero-retraining geometric companion to capacity_map.py:
  - Computes effective rank (Roy & Vetterli entropy rank, and 90% singular-value energy rank) of dW_tiles and dW_cube
    for every 2D block weight matrix.
  - Computes Frobenius cosine similarity between dW_tiles and dW_cube, and subspace overlap between their top-k
    left/right singular subspaces.
  - Compares dW_tri against dW_tiles and dW_cube to see how the joint model combines the two task updates.

    uv run python scripts/delta_svd.py ckpt/4b-anneal-m2-10b.pt ckpt/7l-fresh-replay.pt ckpt/8b-cube8-200k.pt ckpt/8b-tri-fresh.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def load_weights(path: str) -> dict[str, torch.Tensor]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.float() for k, v in ck["model"].items()}


def eff_rank(s: torch.Tensor) -> float:
    p = (s * s) / (s.pow(2).sum() + 1e-12)
    h = -(p * (p + 1e-12).log()).sum().item()
    return math.exp(h)


def rank_for_energy(s: torch.Tensor, frac: float = 0.90) -> int:
    e = s * s
    csum = torch.cumsum(e, dim=0) / (e.sum() + 1e-12)
    return int((csum < frac).sum().item()) + 1


def subspace_overlap(u1: torch.Tensor, u2: torch.Tensor, k: int) -> float:
    """Mean squared cosine of principal angles between top-k column subspaces: ||U1_k^T U2_k||_F^2 / k."""
    k = min(k, u1.shape[1], u2.shape[1])
    m = u1[:, :k].T @ u2[:, :k]
    return float((m * m).sum().item() / k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("tiles_ckpt")
    ap.add_argument("cube_ckpt")
    ap.add_argument("tri_ckpt", nargs="?", default="")
    ap.add_argument("--top_k", type=int, default=32)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    w0 = load_weights(args.base)
    wt = load_weights(args.tiles_ckpt)
    wc = load_weights(args.cube_ckpt)
    w3 = load_weights(args.tri_ckpt) if args.tri_ckpt else None

    mats = [k for k, v in w0.items() if k.startswith("blocks.") and v.ndim == 2]
    per_mat = []

    print(f"Analyzing {len(mats)} 2D block matrices (top_k={args.top_k})...")
    for k in mats:
        dt = wt[k] - w0[k]
        dc = wc[k] - w0[k]
        ut, st, vht = torch.linalg.svd(dt, full_matrices=False)
        uc, sc, vhc = torch.linalg.svd(dc, full_matrices=False)
        min_dim = min(dt.shape)
        rec = {
            "name": k,
            "shape": list(dt.shape),
            "norm_tiles": dt.norm().item(),
            "norm_cube": dc.norm().item(),
            "rel_norm_tiles": dt.norm().item() / (w0[k].norm().item() + 1e-12),
            "rel_norm_cube": dc.norm().item() / (w0[k].norm().item() + 1e-12),
            "erank_tiles": eff_rank(st),
            "erank_cube": eff_rank(sc),
            "r90_tiles": rank_for_energy(st, 0.90),
            "r90_cube": rank_for_energy(sc, 0.90),
            "min_dim": min_dim,
            "frob_cos_tc": float((dt * dc).sum().item() / (dt.norm().item() * dc.norm().item() + 1e-12)),
            "left_overlap_tc": subspace_overlap(ut, uc, args.top_k),
            "right_overlap_tc": subspace_overlap(vht.T, vhc.T, args.top_k),
        }
        if w3 is not None:
            d3 = w3[k] - w0[k]
            _, s3, _ = torch.linalg.svd(d3, full_matrices=False)
            rec["norm_tri"] = d3.norm().item()
            rec["rel_norm_tri"] = d3.norm().item() / (w0[k].norm().item() + 1e-12)
            rec["erank_tri"] = eff_rank(s3)
            rec["r90_tri"] = rank_for_energy(s3, 0.90)
            rec["frob_cos_3t"] = float((d3 * dt).sum().item() / (d3.norm().item() * dt.norm().item() + 1e-12))
            rec["frob_cos_3c"] = float((d3 * dc).sum().item() / (d3.norm().item() * dc.norm().item() + 1e-12))
        per_mat.append(rec)

    def mean(key):
        return sum(r[key] for r in per_mat) / len(per_mat)

    print("\n=== Summary across 70 2D block matrices (d_model=640) ===")
    print(
        f"  Relative ||dW||/||W0|| : 2048 {100*mean('rel_norm_tiles'):5.1f}% | Cube {100*mean('rel_norm_cube'):5.1f}%"
        + (f" | Tri {100*mean('rel_norm_tri'):5.1f}%" if w3 else "")
    )
    print(
        f"  Effective rank (mean)  : 2048 {mean('erank_tiles'):5.1f} ({100*mean('erank_tiles')/640:4.1f}%) | "
        f"Cube {mean('erank_cube'):5.1f} ({100*mean('erank_cube')/640:4.1f}%)"
        + (f" | Tri {mean('erank_tri'):5.1f} ({100*mean('erank_tri')/640:4.1f}%)" if w3 else "")
    )
    print(
        f"  90%-energy rank (mean) : 2048 {mean('r90_tiles'):5.1f} | Cube {mean('r90_cube'):5.1f}"
        + (f" | Tri {mean('r90_tri'):5.1f}" if w3 else "")
    )
    print(
        f"  2048 vs Cube geometry  : Frob cos {mean('frob_cos_tc'):+.4f} | "
        f"top-{args.top_k} subspace overlap L={mean('left_overlap_tc'):.3f} R={mean('right_overlap_tc'):.3f} "
        f"(random baseline ~ {args.top_k/640:.3f})"
    )
    if w3:
        print(f"  Tri alignment          : cos(dW_tri, dW_tiles)={mean('frob_cos_3t'):+.4f} | cos(dW_tri, dW_cube)={mean('frob_cos_3c'):+.4f}")

    # Per-layer summary
    print("\n--- Per-layer mean relative ||dW||/||W0|| (%) and Frob cos(T, C) ---")
    for l in range(10):
        sub = [r for r in per_mat if r["name"].startswith(f"blocks.{l}.")]
        m = lambda key: sum(r[key] for r in sub) / len(sub)
        extra = f" | Tri {100*m('rel_norm_tri'):5.1f}% (cosT {m('frob_cos_3t'):+.2f}, cosC {m('frob_cos_3c'):+.2f})" if w3 else ""
        print(
            f"  L{l:02d}: 2048 {100*m('rel_norm_tiles'):5.1f}% (erank {m('erank_tiles'):5.1f}) | "
            f"Cube {100*m('rel_norm_cube'):5.1f}% (erank {m('erank_cube'):5.1f}) | cosTC {m('frob_cos_tc'):+.3f}{extra}"
        )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"per_mat": per_mat}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
