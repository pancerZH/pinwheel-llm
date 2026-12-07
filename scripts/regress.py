"""Standard regression test suite and paired B-A comparator (95% CI) for multi-task checkpoints.

Runs (skipping already-computed outputs unless --force):
  1. Cube       : scripts/cube_eval.py (1000 uniform cubes) -> runs/cube/<name>-1000.json
  2. 2048       : pinwheel.play (1200 fixed-seed games, lookahead; --tiles_games for fewer) -> runs/tiles/<name>-1200.json
  3. Minesweeper: scripts/mines_eval.py (1000 games) -> runs/mines/<name>-1000.json
  4. Language   : pinwheel.eval (val_bpb) + pinwheel.bench (hellaswag) -> runs/regress/<name>-{bpb.tsv,hellaswag.txt}
  5. Leakage    : scripts/move_leak.py --cube --mines --othello -> runs/regress/<name>-leak.txt

    uv run python scripts/regress.py run ckpt/9c-quad-fresh.pt
    uv run python scripts/regress.py compare 9b-quad-small-manual 9d-gn-b-s0
    uv run python scripts/regress.py compare 8b-tri-fresh-w0.2 9c-quad-fresh --allow-partial
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from pinwheel.bench import mcnemar_test, paired_diff_test, paired_rate_report

PY = sys.executable


def _run_cmd(cmd: list[str], out_file: Path | None = None):
    print(f"$ {' '.join(cmd)}", flush=True)
    if out_file is None:
        subprocess.run(cmd, check=True)
        return
    out_file.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    out_file.write_text(res.stdout)
    print(res.stdout.rstrip(), flush=True)


def run_regression(ckpt: str, force: bool = False, tiles_games: int = 1200):
    name = Path(ckpt).stem
    for d in ("runs/cube", "runs/tiles", "runs/mines", "runs/regress"):
        Path(d).mkdir(parents=True, exist_ok=True)

    cube_json = Path(f"runs/cube/{name}-1000.json")
    if force or not cube_json.exists():
        _run_cmd([PY, "scripts/cube_eval.py", ckpt, "--cubes", "1000", "--out", str(cube_json)],
                 Path(f"runs/cube/{name}-1000.txt"))

    tiles_json = Path(f"runs/tiles/{name}-{tiles_games}.json")
    if force or not tiles_json.exists():
        _run_cmd([PY, "-m", "pinwheel.play", ckpt, "--games", str(tiles_games), "--dev", "tiles-dev-after",
                  "--lookahead", "--out", str(tiles_json)], Path(f"runs/tiles/{name}-{tiles_games}.txt"))

    mines_json = Path(f"runs/mines/{name}-1000.json")
    if force or not mines_json.is_file() or not _has_guess_scores(mines_json):
        _run_cmd([PY, "scripts/mines_eval.py", ckpt, "--games", "1000", "--out", str(mines_json)],
                 Path(f"runs/mines/{name}-1000.txt"))

    bpb_file = Path(f"runs/regress/{name}-bpb.tsv")
    if force or not bpb_file.exists() or _read_bpb(name) is None:
        res = subprocess.run([PY, "-m", "pinwheel.eval", ckpt], check=True, stdout=subprocess.PIPE, text=True)
        lines = [l for l in res.stdout.splitlines() if "val_bpb" in l]
        if not lines:
            raise ValueError("evaluation produced no val_bpb")
        bpb_file.write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)

    hs_file = Path(f"runs/regress/{name}-hellaswag.txt")
    if force or not hs_file.exists() or _read_hs(name) is None:
        _run_cmd([PY, "-m", "pinwheel.bench", ckpt, "--tasks", "hellaswag"], hs_file)

    leak_file = Path(f"runs/regress/{name}-leak.txt")
    if force or set(_read_leak(name)) != set(LEAK_METRICS):
        _run_cmd([PY, "scripts/move_leak.py", ckpt, "--samples", "512", "--show", "2", "--cube", "--mines",
                  "--othello"], leak_file)


def _has_guess_scores(path):
    report = json.loads(path.read_text())
    return "min_risk_ok" in report.get("summary", {}).get("isolated", {}).get("guess", {})


def _reports(name, suffix):
    for folder in ("regress", "mines", "cube"):
        path = Path("runs") / folder / f"{name}-{suffix}"
        if path.is_file():
            yield path


def _read_bpb(name):
    for path in _reports(name, "bpb.tsv"):
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 3 and Path(fields[0]).stem == name and fields[1] == "val_bpb":
                try:
                    value = float(fields[2])
                except ValueError:
                    continue
                if np.isfinite(value):
                    return value
    return None


def _read_hs(name):
    path = Path("runs/bench") / f"{name}.npz"
    if path.is_file():
        with np.load(path) as scores:
            if "hellaswag__correct" in scores:
                correct = scores["hellaswag__correct"]
                if correct.shape == (10042,) and np.isin(correct, [0, 1]).all():
                    return correct.astype(float)
    return None


LEAK_METRICS = ("move-token", "cube-face", "mines-#", "mines-coord", "othello-cell")


def _read_leak(name):
    for path in _reports(name, "leak.txt"):
        results = {}
        for line in path.read_text().splitlines():
            ckpt, sep, rest = line.partition("\t")
            if not sep or Path(ckpt).stem != name:
                continue
            match = re.fullmatch(r"(\S+)\s+.*?free text ([0-9.]+) per 1000 tokens\s+longest run (\d+)", rest)
            if match and match[1] in LEAK_METRICS:
                results[match[1]] = (float(match[2]), int(match[3]))
        if results:
            return results
    return {}


def _check_pairs(seeds_a, seeds_b, count):
    if len(set(seeds_a)) != count or len(seeds_a) != count or seeds_a != seeds_b:
        raise ValueError(f"expected {count} unique, matching game seeds")


def compare_runs(a: str, b: str, allow_partial: bool = False, tiles_games: int = 1200):
    print(f"=== Paired regression comparison: A={a} vs B={b} (B - A) ===")
    missing = []
    compared = False

    # 1. Cube (1000)
    ca_p, cb_p = Path(f"runs/cube/{a}-1000.json"), Path(f"runs/cube/{b}-1000.json")
    if ca_p.exists() and cb_p.exists():
        ca = json.loads(ca_p.read_text())["per_cube"]
        cb = json.loads(cb_p.read_text())["per_cube"]
        _check_pairs([r["seed"] for r in ca], [r["seed"] for r in cb], 1000)
        print("[Cube, n=1000]")
        for metric in ("strict_solved", "retry_solved"):
            print(paired_rate_report(metric, [r[metric] for r in ca], [r[metric] for r in cb]))
        compared = True
    else:
        missing.extend(str(path) for path in (ca_p, cb_p) if not path.is_file())

    # 2. 2048 (1200, or tiles_games)
    ta_p, tb_p = Path(f"runs/tiles/{a}-{tiles_games}.json"), Path(f"runs/tiles/{b}-{tiles_games}.json")
    if ta_p.exists() and tb_p.exists():
        ga = json.loads(ta_p.read_text())["games"]
        gb = json.loads(tb_p.read_text())["games"]
        _check_pairs([g[0] for g in ga], [g[0] for g in gb], tiles_games)
        print(f"[2048, n={tiles_games}]")
        sa, sb = [float(g[1]) for g in ga], [float(g[1]) for g in gb]
        diff, se, p = paired_diff_test(sa, sb)
        print(f"  {'score':14s}: A={sum(sa)/len(sa):7.0f} -> B={sum(sb)/len(sb):7.0f} | "
              f"B-A {diff:+7.0f} +/- {1.96*se:5.0f} (95% CI, p={p:.4g})")
        for tile in (2048, 4096, 8192):
            print(paired_rate_report(f"reach_{tile}", [g[2] >= tile for g in ga], [g[2] >= tile for g in gb]))
        compared = True
    else:
        missing.extend(str(path) for path in (ta_p, tb_p) if not path.is_file())

    # 3. Minesweeper (1000)
    ma_p, mb_p = Path(f"runs/mines/{a}-1000.json"), Path(f"runs/mines/{b}-1000.json")
    if ma_p.exists() and mb_p.exists():
        da, db = json.loads(ma_p.read_text()), json.loads(mb_p.read_text())
        ga, gb = da["per_game"], db["per_game"]
        _check_pairs([r["seed"] for r in ga], [r["seed"] for r in gb], 1000)
        t_pct = 100 * db["summary"]["teacher_win_rate"]
        print(f"[Minesweeper, n=1000 | exact teacher {t_pct:.1f}%]")
        print(paired_rate_report("win_rate", [float(r["won"]) for r in ga], [float(r["won"]) for r in gb]))
        compared = True
    else:
        missing.extend(str(path) for path in (ma_p, mb_p) if not path.is_file())

    # 4. Language
    print("[Language]")
    ba, bb = _read_bpb(a), _read_bpb(b)
    if ba is None or bb is None:
        missing.extend(f"{name}: val_bpb" for name, value in ((a, ba), (b, bb)) if value is None)
    else:
        print(f"  val_bpb       : A={ba:.4f} -> B={bb:.4f} | B-A {bb-ba:+.4f}")
        compared = True
    ha, hb = _read_hs(a), _read_hs(b)
    if ha is None or hb is None:
        missing.extend(f"{name}: 10042 HellaSwag item scores" for name, h in ((a, ha), (b, hb)) if h is None)
    else:
        print(paired_rate_report("HellaSwag norm", ha, hb))
        _, _, p = mcnemar_test(ha, hb)
        print(f"  paired McNemar p={p:.4g} (n={len(ha)})")
        compared = True

    print("[Leakage, occurrences per 1000 generated tokens / longest run]")
    la, lb = _read_leak(a), _read_leak(b)
    for metric in LEAK_METRICS:
        if metric in la and metric in lb:
            print(f"  {metric:14s}: A={la[metric][0]:.2f}/{la[metric][1]} -> B={lb[metric][0]:.2f}/{lb[metric][1]}")
            compared = True
        else:
            missing.extend(f"{name}: {metric}" for name, data in ((a, la), (b, lb)) if metric not in data)
    if missing:
        print("INCOMPLETE comparison. Missing: " + ", ".join(missing))
    return not missing or (allow_partial and compared)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("ckpt")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--tiles_games", type=int, default=1200)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("a")
    p_cmp.add_argument("b")
    p_cmp.add_argument("--allow-partial", action="store_true", help="allow missing metrics if a shared metric exists")
    p_cmp.add_argument("--tiles_games", type=int, default=1200)
    args = ap.parse_args()
    if args.cmd == "run":
        run_regression(args.ckpt, force=args.force, tiles_games=args.tiles_games)
    else:
        if not compare_runs(args.a, args.b, args.allow_partial, args.tiles_games):
            sys.exit(1)


if __name__ == "__main__":
    main()
