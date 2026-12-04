"""Which heads carry near and far safety to the Minesweeper answer? Mean-ablating groups of heads at the answer steps.

mines_ready_token.py: at the answer steps, some heads attend to the tokens where far safe cells' proofs complete
(L7.5 above all, in 10e and 10b), others to near safe cells' own tokens (L8.2, L8.3, L7.1 at the digit step). If
each group carries its kind, ablating one should hurt boards whose teacher cell is of that kind more, as the Othello
cell readers and seal readers did (othello_head_ablation.py).

On held-out single-tier boards: each group's output at the last position replaced by its mean there (per step: the
answer position for the row letter, the row letter's token for the digit), at both steps. Reported by the teacher
cell's kind: change in log P(teacher's cell) and in the mass on unsafe cells; random groups of as many heads from the
same layers as the control.

    uv run python scripts/mines_head_ablation.py ckpt/10e-quint-canon-120k.pt --groups "L7.5,L8.0,L8.1;L8.2,L8.3,L7.1" \
        --out runs/interp/mines-heads-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import answer_ids, labels, prompts, ready_times
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--groups", required=True)
    ap.add_argument("--set", default="mines-dev")
    ap.add_argument("--n_boards", type=int, default=2000)
    ap.add_argument("--n_random", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    d = cfg.d_model // cfg.n_head
    row_ids, col_ids = answer_ids(tok)
    pool = [it for it in iter_set(args.set) if it["subset"] == "single"]
    items = random.Random(15).sample(pool, args.n_boards)
    labs = [labels(it) for it in items]
    kind = ["near" if ready_times(lab)[lab["target"]] <= lab["target"] else "far" for lab in labs]
    tgt = torch.tensor([lab["target"] for lab in labs])
    unsafe = torch.zeros(len(items), 81, dtype=torch.bool)
    for i, lab in enumerate(labs):
        unsafe[i] = torch.tensor([v == -1 and s not in lab["safe"] for s, v in enumerate(lab["vis"])])
    x_all = prompts(tok, items)
    groups = {g: [tuple(map(int, h[1:].split("."))) for h in g.split(",")] for g in args.groups.split(";")}
    layers = sorted({l for hs in groups.values() for l, _ in hs})
    rng = random.Random(0)
    for r in range(args.n_random):
        size = len(next(iter(groups.values())))
        named = {h for hs in groups.values() if len(hs) == size for h in hs}  # not a larger whole-layer group
        choice = rng.sample([(l, h) for l in layers for h in range(cfg.n_head) if (l, h) not in named], size)
        groups[f"random {r}"] = choice

    means = {}  # (step, layer) -> mean head outputs at the last position

    def run(heads=(), collect=False):
        """log P(cell) (N, 81): the row letter at the answer position, then every row's digit."""
        out = []
        step = {"s": 0}
        hooks = []
        for l in sorted({l for l, _ in heads} | (set(layers) if collect else set())):
            hh = [h for ll, h in heads if ll == l]

            def pre(m, a, l=l, hh=hh):
                key = (step["s"], l)
                if collect:
                    means[key] = means.get(key, 0) + a[0][:, -1].float().sum(0)
                    return None
                y = a[0].clone()
                for h in hh:
                    y[:, -1, h * d:(h + 1) * d] = means[key][h * d:(h + 1) * d]
                return (y,)
            hooks.append(model.blocks[l].attn.wo.register_forward_pre_hook(pre))
        try:
            with torch.no_grad():
                for i in range(0, len(items), args.batch_size):
                    x = x_all[i:i + args.batch_size].to(args.device)
                    B = len(x)
                    step["s"] = 0
                    lr = torch.log_softmax(model(x)[:, -1].float(), -1)[:, row_ids]
                    step["s"] = 1
                    xr = torch.cat([x.repeat_interleave(9, 0), torch.tensor(row_ids, device=args.device).repeat(B)[:, None]], 1)
                    lc = torch.log_softmax(model(xr)[:, -1].float(), -1)[:, col_ids].view(B, 9, 9)
                    out.append((lr[:, :, None] + lc).reshape(B, 81).cpu())
        finally:
            for hk in hooks:
                hk.remove()
        return torch.cat(out)

    base = run(collect=True)
    means = {k: v / (len(items) * (9 if k[0] == 1 else 1)) for k, v in means.items()}
    kinds = {k: torch.tensor([z == k for z in kind]) for k in ("near", "far")}
    lp_t = lambda lp: lp[torch.arange(len(items)), tgt]
    mass_u = lambda lp: (lp.exp() * unsafe).sum(1)
    report = {"ckpt": args.ckpt, "n": {k: int(v.sum()) for k, v in kinds.items()},
              "base": {k: {"logp": lp_t(base)[m].mean().item(), "unsafe": mass_u(base)[m].mean().item()}
                       for k, m in kinds.items()}, "groups": {}}
    b = report["base"]
    print(f"--- {len(items)} single-tier boards ({report['n']['near']} near, {report['n']['far']} far teacher cells);"
          f" base log P(teacher) {b['near']['logp']:+.3f} | {b['far']['logp']:+.3f}, unsafe mass"
          f" {b['near']['unsafe']:.5f} | {b['far']['unsafe']:.5f}. Ablating a group at both steps: d log P(teacher)"
          " near | far; unsafe mass near | far ---")
    for name, heads in groups.items():
        lp = run(heads)
        r = {k: {"dlogp": (lp_t(lp) - lp_t(base))[m].mean().item(), "unsafe": mass_u(lp)[m].mean().item()}
             for k, m in kinds.items()}
        r["heads"] = [f"L{l}.{h}" for l, h in heads]
        report["groups"][name] = r
        print(f"  {', '.join(r['heads']):28s} {r['near']['dlogp']:+.3f} | {r['far']['dlogp']:+.3f}   "
              f"{r['near']['unsafe']:.5f} | {r['far']['unsafe']:.5f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
