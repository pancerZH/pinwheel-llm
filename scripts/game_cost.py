"""What each added game cost: one row per multi-game checkpoint, from the regression-suite outputs already on disk.

Language (val_bpb, HellaSwag) and every game's headline number, with the change from the previous row, so the cost of
a new game shows as the step between consecutive rows. Missing results print as '-'.

    uv run python scripts/game_cost.py 7l-fresh-replay 8b-tri-fresh-w0.2 9c-quad-fresh 10b-quint-canon
"""

import argparse
import json
from pathlib import Path

from regress import _read_bpb, _read_hs

BASE = "4b-anneal-m2-10b"


def _json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def metrics(name):
    m = {"val_bpb": _read_bpb(name)}
    hs = _read_hs(name)
    m["hellaswag"] = None if hs is None else 100 * hs.mean()
    if tiles := _json(f"runs/tiles/{name}-1200.json"):
        games = tiles["games"]
        m["2048_score"] = sum(g[1] for g in games) / len(games)
        m["reach_4096"] = 100 * sum(g[2] >= 4096 for g in games) / len(games)
    if cube := _json(f"runs/cube/{name}-1000.json"):
        m["cube_solved"] = 100 * sum(r["strict_solved"] for r in cube["per_cube"]) / len(cube["per_cube"])
    if mines := _json(f"runs/mines/{name}-1000.json"):
        m["mines_win"] = 100 * sum(r["won"] for r in mines["per_game"]) / len(mines["per_game"])
    if oth := _json(f"runs/othello/{name}-masked.json"):
        m["othello_ab4"] = 100 * oth["ladder"]["ab4"]["score_rate"]
    return m


COLS = [("val_bpb", "{:.4f}"), ("hellaswag", "{:.2f}"), ("2048_score", "{:.0f}"), ("reach_4096", "{:.1f}"),
        ("cube_solved", "{:.1f}"), ("mines_win", "{:.1f}"), ("othello_ab4", "{:.1f}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="checkpoint names in the order games were added")
    args = ap.parse_args()
    rows = [(name, metrics(name)) for name in [BASE, *args.names]]
    print(f"{'checkpoint':24s}" + "".join(f"{c:>20s}" for c, _ in COLS))
    prev = {}
    for name, m in rows:
        cells = []
        for col, fmt in COLS:
            v = m.get(col)
            if v is None:
                cells.append(f"{'-':>20s}")
                continue
            d = "" if prev.get(col) is None else f" ({v - prev[col]:+{fmt[2:-1]}})"
            cells.append(f"{fmt.format(v) + d:>20s}")
        print(f"{name:24s}" + "".join(cells))
        prev = {**prev, **{k: v for k, v in m.items() if v is not None}}


if __name__ == "__main__":
    main()
