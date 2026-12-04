"""Rewrite the canonical Othello sets in another prompt format (stage 11 format test), same positions and labels.

othello.prompt_text: double (the board twice), moves (then the legal moves), flips (then each legal move with the
discs it turns). Reads othello-canon-<split>.jsonl, writes othello-<format>-<split>.jsonl.

    uv run python scripts/othello_format_data.py --formats double,moves,flips --splits train-50k,dev
"""

import argparse
import json

from pinwheel import othello
from pinwheel.qa import QA_DIR

_ME, _OPP = str.maketrans("XO+*", "1000"), str.maketrans("XO+*", "0100")


def parse_board(context: str) -> tuple[int, int]:
    cells = "".join(line[2:] for line in context.splitlines()[2:10])[::-1]
    return int(cells.translate(_ME), 2), int(cells.translate(_OPP), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", default="double,moves,flips")
    ap.add_argument("--splits", default="train-50k,dev")
    args = ap.parse_args()
    fmts = args.formats.split(",")
    for split in args.splits.split(","):
        outs = {f: open(QA_DIR / f"othello-{f}-{split}.jsonl", "w") for f in fmts}
        n = 0
        with open(QA_DIR / f"othello-canon-{split}.jsonl") as src:
            for line in src:
                item = json.loads(line)
                me, opp = parse_board(item["context"])
                assert othello.board_text(me, opp, show_legal=False) == item["context"]
                for f, out in outs.items():
                    out.write(json.dumps(item | {"context": othello.prompt_text(me, opp, f)}) + "\n")
                n += 1
        for out in outs.values():
            out.close()
        print(f"othello-canon-{split}: {n} items -> {', '.join(f'othello-{f}-{split}' for f in fmts)}")


if __name__ == "__main__":
    main()
