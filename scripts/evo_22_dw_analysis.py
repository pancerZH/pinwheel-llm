"""Read a consolidated skill: what does dW = student - base look like, and which parts of it carry the skill?

For each consolidated student (a base-sized net that learned a niche skill, e.g. from evo_22_consolidate.py):
  * size: relative norm ||dW|| / ||W|| per block and per matrix
  * shape: energy rank (singular values needed for 90% of ||dW||_F^2) per matrix
  * function (survival in the niche on fresh analysis worlds, seed 44M, never used for selection):
      - the full student and the base
      - revert one block (or the embedding/final norm, "other") to the base: is that part necessary?
      - apply only one block's dW to the base: is that part sufficient?
      - keep only the top-k singular directions of every dW matrix: how low-rank is the skill?

Usage:
    .venv/bin/python scripts/evo_22_dw_analysis.py --student all=runs/evo22_consolidate/toxic-all.pt \
        --student b06=runs/evo22_consolidate/toxic-b06.pt --out runs/evo22_consolidate/dw-toxic.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19d_rigorous as rig  # noqa: E402
import evo_22_gated as gated  # noqa: E402
import evo_grow as eg  # noqa: E402


def group_of(key: str) -> str:
    return f"b{key.split('.')[1]}" if key.startswith("blocks.") else "other"


def energy_rank(s: torch.Tensor, frac: float = 0.9) -> int:
    s2 = s.pow(2)
    return int((torch.cumsum(s2, 0) / s2.sum() < frac).sum().item()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--niche", default="toxic_mushroom")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=44_000_000)
    ap.add_argument("--ranks", default="1,2,4,8,16,32")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _, base_sd, base_cfg, tok, act_ids, _ = eg.load_base_checkpoint(args.ckpt)
    rules = gated.combine_niches(args.niche)
    model = GPT(GPTConfig(**base_cfg)).cuda().float().eval()

    def survive(sd: dict) -> dict:
        model.load_state_dict(sd)
        r = rig.eval_world_suite(model, tok, act_ids, rules, args.n, args.seed, 0.5)
        return {"alive": r["alive_rate"], "causes": r["death_causes"]}

    report = {"niche": args.niche, "n": args.n, "seed": args.seed, "base": survive(base_sd), "students": {}}
    print(f"base: {report['base']}", flush=True)
    for spec in args.student:
        label, path = spec.split("=", 1)
        st = torch.load(path, map_location="cpu", weights_only=True)["model"]
        dw = {k: st[k].float() - base_sd[k].float() for k in base_sd}
        groups = sorted({group_of(k) for k in dw if dw[k].abs().max() > 0}, key=lambda g: (g == "other", g))
        res = {"path": path, "groups_changed": groups, "size": {}, "matrices": {}, "function": {}}

        for g in groups:
            ks = [k for k in dw if group_of(k) == g]
            num = sum(dw[k].pow(2).sum() for k in ks).sqrt()
            den = sum(base_sd[k].float().pow(2).sum() for k in ks).sqrt()
            res["size"][g] = round(float(num / den), 5)
        svd = {k: torch.linalg.svd(d.cuda().double(), full_matrices=False)
               for k, d in dw.items() if d.dim() == 2 and d.abs().max() > 0}
        for k, (_, s, _) in svd.items():
            res["matrices"][k] = {"rel_norm": round(float(dw[k].norm() / base_sd[k].float().norm()), 5),
                                  "rank90": energy_rank(s), "full_rank": min(dw[k].shape)}
        print(f"[{label}] changed groups {groups}", flush=True)
        print(f"  rel ||dW|| per group: {res['size']}", flush=True)
        for k, v in sorted(res["matrices"].items(), key=lambda kv: -kv[1]["rel_norm"])[:12]:
            print(f"  {k:28s} rel={v['rel_norm']:.4f} rank90={v['rank90']}/{v['full_rank']}", flush=True)

        fn = res["function"]
        fn["student"] = survive(st)
        print(f"  student: {fn['student']}", flush=True)
        for g in groups:
            fn[f"revert_{g}"] = survive({k: base_sd[k] if group_of(k) == g else st[k] for k in base_sd})
            fn[f"only_{g}"] = survive({k: st[k] if group_of(k) == g else base_sd[k] for k in base_sd})
            print(f"  {g:5s} revert -> {fn[f'revert_{g}']['alive']:.3f} | only -> {fn[f'only_{g}']['alive']:.3f}",
                  flush=True)
        for r in map(int, args.ranks.split(",")):
            sd = {k: base_sd[k].float() + ((svd[k][0][:, :r] * svd[k][1][:r]) @ svd[k][2][:r]).float().cpu()
                  if k in svd else st[k] for k in dw}
            fn[f"rank{r}"] = survive(sd)
            print(f"  rank-{r:<2d} dW everywhere -> {fn[f'rank{r}']}", flush=True)
        report["students"][label] = res

    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
