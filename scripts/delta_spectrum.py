"""How many directions a fine-tuning update really uses (stage 14g): per block matrix, the singular values of
dW = W_ft - W_base, as the share of |dW|^2 in the top 1 and top 8 directions and the effective rank exp(H(p)) with
p = s^2 / sum(s^2); medians over the block matrices, and |dW| of the blocks, the embedding and the norm gains.
A LoRA of rank r caps the rank at r, but not how much of it is used; Muon's orthogonalized steps spread an update
over every direction (stage 7l).

    uv run python scripts/delta_spectrum.py ckpt/10e-quint-canon-120k.pt ckpt/14d-ft-64.pt ckpt/14g-lora64-h-64.pt
"""

import argparse

import torch


def load(path):
    return torch.load(path, map_location="cuda", weights_only=True)["model"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("ckpts", nargs="+")
    args = ap.parse_args()
    base = load(args.base)
    print(f"{'checkpoint':34s} {'top1':>6s} {'top8':>6s} {'eff.rank':>8s} {'|dW| blocks':>11s} {'emb':>7s} {'norms':>7s}")
    for path in args.ckpts:
        ft = load(path)
        top1, top8, eff = [], [], []
        norm = {"blocks": 0.0, "emb": 0.0, "norms": 0.0}
        for name, w in base.items():
            d = (ft[name].float() - w.float())
            part = "emb" if name.startswith("tok_emb") else "blocks" if name.startswith("blocks.") and w.dim() == 2 \
                else "norms"
            norm[part] += d.pow(2).sum().item()
            if part != "blocks" or d.abs().max() == 0:
                continue
            p = torch.linalg.svdvals(d).pow(2)
            p = p / p.sum()
            top1.append(p[0].item())
            top8.append(p[:8].sum().item())
            eff.append(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()).item())
        med = lambda v: float(torch.tensor(v).median()) if v else float("nan")  # noqa: E731
        print(f"{path.split('/')[-1][:-3]:34s} {med(top1):6.3f} {med(top8):6.3f} {med(eff):8.1f} "
              f"{norm['blocks'] ** 0.5:11.3f} {norm['emb'] ** 0.5:7.3f} {norm['norms'] ** 0.5:7.3f}  ({len(eff)} matrices)")


if __name__ == "__main__":
    main()
