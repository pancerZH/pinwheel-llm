"""Stage 14j: put the hand-written circuit of count_plant.py into the weights without one answer of the new rule. The
planted model (beta 10) answers the training positions of a rule set greedily, and a plain fine-tune then learns its
answers. Writes {prefix}-plant-train-{N}: the first N positions of {prefix}-train-16384 whose planted answer is a
well-formed move, with that move as the answer (nested, like the engine-labelled sets, which they follow closely:
only malformed answers are skipped). Prints how often the planted answers obey the rule and match the engine's.
With --temperature T > 0 (stage 14m) each answer is instead a square sampled from the planted model's distribution
over the 64 squares at temperature T: trained on with cross-entropy, a sample is an unbiased stand-in for the
teacher's soft distribution.

    uv run python scripts/plant_distill_data.py ckpt/10e-quint-canon-120k.pt runs/interp/plant-10e.probes.pt --rule two
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt
from pinwheel.interp.othello import boards
from pinwheel.interp.skill import OthelloSet, othello_scores
from pinwheel.othello import sq_name
from pinwheel.qa import QA_DIR, load_set

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, THETA, Planted, to_device, wiring  # noqa: E402
from hrule_data import PREFIX, rule_sets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("probes")
    ap.add_argument("--rule", choices=sorted(PREFIX), default="two")
    ap.add_argument("--sizes", default="256,1024,4096")
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--tag", default="", help="the sets are named {prefix}-plant{tag}-train-{N}")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0: the greedy answer; else a square sampled from the planted model's distribution over "
                         "the 64 squares at this temperature (stage 14m)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    sizes = sorted(map(int, args.sizes.split(",")))
    model, _, tok = load_ckpt(args.ckpt, "cuda")
    probes = to_device(torch.load(args.probes), "cuda")
    pre = PREFIX[args.rule]
    items = load_set(f"{pre}-train-16384")[: int(max(sizes) * 1.05) + 64]
    cfg = {"W": wiring(LINES[args.rule], probes.get("layout", "fwd")).cuda(), "theta": THETA[args.rule], "kappa": args.kappa, "beta": args.beta,
           "oracle_g": None, "perm": None}
    greedy, gen = [], torch.Generator().manual_seed(args.seed)
    for i in range(0, len(items), args.chunk):
        data = OthelloSet(tok, items[i : i + args.chunk])
        planted = Planted(model, probes, data.x.size(1), data.col_ids, data.row_ids)
        planted.cfg = cfg
        sc = othello_scores(planted, data, batch_size=len(data.x), keep_lp=args.temperature > 0)
        if args.temperature > 0:
            p = torch.softmax(sc["_lp"] / args.temperature, -1)
            greedy += torch.multinomial(p, 1, generator=gen)[:, 0].tolist()
        else:
            greedy += sc["_greedy"]
    kept, legal, engine = [], [], []
    for it, g, (me, opp) in zip(items, greedy, boards(items)):
        if g < 0:
            continue
        legal.append(g in rule_sets(me, opp, args.rule)[0])
        engine.append(sq_name(g) == it["answers"][0])
        kept.append({**it, "id": it["id"] + "-plant", "answers": [sq_name(g)]})
    print(f"{len(items)} positions, {len(items) - len(kept)} malformed answers skipped")
    assert len(kept) >= max(sizes), len(kept)
    for size in sizes:
        with open(QA_DIR / f"{pre}-plant{args.tag}-train-{size}.jsonl", "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in kept[:size])
        print(f"{pre}-plant{args.tag}-train-{size}: of the answers {sum(legal[:size]) / size:.3f} obey the rule, "
              f"{sum(engine[:size]) / size:.3f} are the engine's move")


if __name__ == "__main__":
    main()
