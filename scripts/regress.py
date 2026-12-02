"""Standard regression test suite and paired B-A comparator (95% CI) for multi-task checkpoints.

Runs (skipping already-computed outputs unless --force):
  1. Cube       : scripts/cube_eval.py (1000 uniform cubes) -> runs/cube/<name>-1000.json
  2. 2048       : pinwheel.play (1200 fixed-seed games, lookahead) -> runs/tiles/<name>-1200.json
  3. Minesweeper: scripts/mines_eval.py (1000 games) -> runs/mines/<name>-1000.json
  4. Language   : pinwheel.eval (val_bpb) + pinwheel.bench (hellaswag) -> runs/regress/<name>-{bpb.tsv,hellaswag.txt}
  5. Leakage    : scripts/move_leak.py --cube --mines -> runs/regress/<name>-leak.txt

    uv run python scripts/regress.py run ckpt/9c-quad-fresh.pt
    uv run python scripts/regress.py compare 9b-quad-small-manual 9b-quad-small-gn-s0
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from pinwheel.bench import paired_diff_test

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


def run_regression(ckpt: str, force: bool = False):
    name = Path(ckpt).stem
    for d in ("runs/cube", "runs/tiles", "runs/mines", "runs/regress"):
        Path(d).mkdir(parents=True, exist_ok=True)

    cube_json = Path(f"runs/cube/{name}-1000.json")
    if force or not cube_json.exists():
        _run_cmd([PY, "scripts/cube_eval.py", ckpt, "--cubes", "1000", "--out", str(cube_json)],
                 Path(f"runs/cube/{name}-1000.txt"))

    tiles_json = Path(f"runs/tiles/{name}-1200.json")
    if force or not tiles_json.exists():
        _run_cmd([PY, "-m", "pinwheel.play", ckpt, "--games", "1200", "--dev", "tiles-dev-after", "--lookahead",
                  "--out", str(tiles_json)], Path(f"runs/tiles/{name}-1200.txt"))

    mines_json = Path(f"runs/mines/{name}-1000.json")
    if force or not mines_json.exists():
        _run_cmd([PY, "scripts/mines_eval.py", ckpt, "--games", "1000", "--out", str(mines_json)],
                 Path(f"runs/mines/{name}-1000.txt"))

    bpb_file = Path(f"runs/regress/{name}-bpb.tsv")
    if force or not bpb_file.exists():
        res = subprocess.run([PY, "-m", "pinwheel.eval", ckpt], check=True, stdout=subprocess.PIPE, text=True)
        lines = [l for l in res.stdout.splitlines() if "val_bpb" in l]
        bpb_file.write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)

    hs_file = Path(f"runs/regress/{name}-hellaswag.txt")
    if force or not hs_file.exists():
        _run_cmd([PY, "-m", "pinwheel.bench", ckpt, "--tasks", "hellaswag"], hs_file)

    leak_file = Path(f"runs/regress/{name}-leak.txt")
    if force or not leak_file.exists():
        _run_cmd([PY, "scripts/move_leak.py", ckpt, "--samples", "512", "--show", "2", "--cube", "--mines"], leak_file)


def _find_file(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _read_bpb(name: str) -> str:
    p = _find_file([Path(f"runs/regress/{name}-bpb.tsv"), Path(f"runs/mines/{name}-bpb.tsv"), Path(f"runs/cube/{name}-bpb.tsv")])
    if not p:
        return "n/a"
    m = re.search(r"val_bpb\s+([0-9.]+)", p.read_text())
    return m.group(1) if m else "n/a"


def _read_hs(name: str) -> str:
    p = _find_file([Path(f"runs/regress/{name}-hellaswag.txt"), Path(f"runs/mines/{name}-hellaswag.txt"), Path(f"runs/cube/{name}-hellaswag.txt")])
    if not p:
        return "n/a"
    for line in p.read_text().splitlines():
        if line.startswith("hellaswag"):
            parts = line.split()
            if len(parts) >= 3:
                return f"{100 * float(parts[2]):.2f}%"
    return "n/a"


def _fmt_pp(label: str, va: list[float], vb: list[float]):
    diff, se, p = paired_diff_test(va, vb)  # mean(b - a)
    print(f"  {label:14s}: A={100*sum(va)/len(va):6.2f}% -> B={100*sum(vb)/len(vb):6.2f}% | "
          f"B-A {100*diff:+6.2f}pp +/- {196*se:5.2f}pp (95% CI, p={p:.4g})")


def compare_runs(a: str, b: str):
    print(f"=== Paired regression comparison: A={a} vs B={b} (B - A, 95% CI) ===")

    # 1. Cube (1000)
    ca_p, cb_p = Path(f"runs/cube/{a}-1000.json"), Path(f"runs/cube/{b}-1000.json")
    if ca_p.exists() and cb_p.exists():
        ca = json.loads(ca_p.read_text())["per_cube"]
        cb = json.loads(cb_p.read_text())["per_cube"]
        assert [r["seed"] for r in ca] == [r["seed"] for r in cb]
        print("[Cube, n=1000]")
        _fmt_pp("strict_solved", [float(r["strict_solved"]) for r in ca], [float(r["strict_solved"]) for r in cb])
        _fmt_pp("retry_solved", [float(r["retry_solved"]) for r in ca], [float(r["retry_solved"]) for r in cb])

    # 2. 2048 (1200)
    ta_p, tb_p = Path(f"runs/tiles/{a}-1200.json"), Path(f"runs/tiles/{b}-1200.json")
    if ta_p.exists() and tb_p.exists():
        ga = json.loads(ta_p.read_text())["games"]
        gb = json.loads(tb_p.read_text())["games"]
        assert len(ga) == 1200 and len(gb) == 1200 and [g[0] for g in ga] == [g[0] for g in gb]
        print("[2048, n=1200]")
        sa, sb = [float(g[1]) for g in ga], [float(g[1]) for g in gb]
        diff, se, p = paired_diff_test(sa, sb)
        print(f"  {'score':14s}: A={sum(sa)/len(sa):7.0f} -> B={sum(sb)/len(sb):7.0f} | "
              f"B-A {diff:+7.0f} +/- {1.96*se:5.0f} (95% CI, p={p:.4g})")
        for tile in (2048, 4096, 8192):
            _fmt_pp(f"reach_{tile}", [1.0 if g[2] >= tile else 0.0 for g in ga], [1.0 if g[2] >= tile else 0.0 for g in gb])

    # 3. Minesweeper (1000)
    ma_p, mb_p = Path(f"runs/mines/{a}-1000.json"), Path(f"runs/mines/{b}-1000.json")
    if ma_p.exists() and mb_p.exists():
        da, db = json.loads(ma_p.read_text()), json.loads(mb_p.read_text())
        ga, gb = da["per_game"], db["per_game"]
        assert [r["seed"] for r in ga] == [r["seed"] for r in gb]
        t_pct = 100 * db["summary"]["teacher_win_rate"]
        print(f"[Minesweeper, n=1000 | exact teacher {t_pct:.1f}%]")
        _fmt_pp("win_rate", [float(r["won"]) for r in ga], [float(r["won"]) for r in gb])

    # 4. Language
    print("[Language]")
    print(f"  val_bpb       : A={_read_bpb(a)} -> B={_read_bpb(b)}")
    print(f"  HellaSwag norm: A={_read_hs(a)} -> B={_read_hs(b)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("ckpt")
    p_run.add_argument("--force", action="store_true")
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("a")
    p_cmp.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "run":
        run_regression(args.ckpt, force=args.force)
    else:
        compare_runs(args.a, args.b)


if __name__ == "__main__":
    main()
