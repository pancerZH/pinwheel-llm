"""Does a model trained on raw-orientation Othello boards choose the same move whatever the board's orientation?

The 4 symmetries that keep the initial position (othello.START_SYMS) keep the game, so a raw-orientation training set
holds each kind of position in all 4. Under the causal mask which lines of a cell are near and which far in the text
changes with the orientation, so a causal model may learn each orientation apart; a prefix-bidirectional one sees all
eight directions alike and could share what it learns across them (stage 11c: bidir closed the raw-vs-canonical gap).
On held-out boards, each turned by the 4 symmetries: the masked choice (the legal move of highest joint log-prob), mapped
back to the original squares. Reported: mean pairwise agreement of the 4 choices, the share of boards where all 4
agree, and agreement with the teacher in each orientation.

    uv run python scripts/othello_orient_consistency.py ckpt/10a-othello-raw.pt ckpt/11c-othello-bidir-raw.pt \
        --out runs/interp/orient-consistency.json
"""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from othello_eval import best_scored, legal_logprobs, load_model
from othello_format_data import parse_board
from pinwheel import othello
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--set", default="othello-raw-dev")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    items = random.Random(12).sample(list(iter_set(args.set)), args.n)
    boards = [parse_board(it["context"]) for it in items]
    teacher = [othello.parse_move(it["answers"][0]) for it in items]
    report = {"set": args.set, "n": args.n, "models": {}}
    print(f"--- {args.n} held-out boards x the 4 start-preserving symmetries; masked choice mapped back ---")
    for path in args.ckpts:
        model, tok = load_model(path, args.device)
        picks = []
        for t in othello.START_SYMS:
            turned = [(othello.transform(me, t), othello.transform(opp, t)) for me, opp in boards]
            with torch.no_grad():
                scores = legal_logprobs(model, tok, turned, False, args.batch_size)
            picks.append([othello.SYM_INV_SQ[t][best_scored(s)] for s in scores])
        pair = [sum(a == b for a, b in zip(picks[i], picks[j])) / args.n for i, j in itertools.combinations(range(4), 2)]
        r = {"pairwise_agree": sum(pair) / len(pair),
             "all_four_agree": sum(len(set(z)) == 1 for z in zip(*picks)) / args.n,
             "teacher_agree": {f"sym{t}":
                               sum(p == q for p, q in zip(picks[k], teacher)) / args.n
                               for k, t in enumerate(othello.START_SYMS)}}
        report["models"][Path(path).stem] = r
        print(f"  {Path(path).stem:32s} pairwise agreement {r['pairwise_agree']:.3f}, all 4 agree {r['all_four_agree']:.3f};"
              f" teacher agreement by orientation " + " ".join(f"{k}:{v:.3f}" for k, v in r["teacher_agree"].items()),
              flush=True)
        del model
        torch.cuda.empty_cache()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
