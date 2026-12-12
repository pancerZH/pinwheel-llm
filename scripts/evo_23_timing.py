"""Stage 23 sleep-timing 3-arm controller (Never Bake vs Eager Bake vs Full-Slot Bake).

Runs a 3-act cumulative multi-rule progression (`stack_1_mush` -> `stack_2_mush_swarm` ->
`stack_3_mush_swarm_wolf`) under the unbiased golden recipe:
  - selection=fission, fission_power=3.0, pop=1024, serial=True, max_threshold=0 (full nbhd cap),
    gene_cost=0.0, max_genes=4 (compact slot budget so capacity pressure is real).

Arms:
  - never    : 0 sleep consolidations; carries the active genome directly across acts via --init_from.
  - eager    : consolidates (bakes) into the 50M base and clears genes after EVERY act (2 bakes before Act 3).
  - fullslot : carries genes across acts without sleeping until the champion occupies >= `bake_at`
               slots (default 3 out of 4), then automatically bakes once into 50M and clears slots.

Usage:
  .venv/bin/python scripts/evo_23_timing.py --arm fullslot --seed 0 --out_dir runs/evo23_timing/s0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ACTS = ("stack_1_mush", "stack_2_mush_swarm", "stack_3_mush_swarm_wolf")


def run_step(cmd: list[str]) -> None:
    print(">>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("never", "eager", "fullslot"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--pop", type=int, default=1024)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--act_gens", default=None, help="optional comma-separated per-act generations (e.g. 10,10,25)")
    ap.add_argument("--max_genes", type=int, default=2)
    ap.add_argument("--bake_at", type=int, default=2, help="fullslot: trigger sleep consolidation when n_genes >= bake_at")
    ap.add_argument("--rounds", type=int, default=8, help="DAgger consolidation rounds")
    ap.add_argument("--mut_rate", type=float, default=0.2)
    ap.add_argument("--acts", default="stack_1_mush,stack_2_mush_swarm,stack_3_mush_swarm_wolf")
    ap.add_argument("--prune", action="store_true", help="leave-one-out prune hitchhikers before slot count & bake")
    ap.add_argument("--prune_tol", type=float, default=0.02)
    ap.add_argument("--act1_json", default=None, help="optional shared Act 1 evolve JSON so all arms branch identically")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    py = sys.executable
    runner = str(Path(__file__).resolve().parent / "evo_23_run.py")
    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    cur_ckpt = args.base_ckpt
    carry_from: str | None = None
    bakes = 0
    acts = tuple(a.strip() for a in args.acts.split(",") if a.strip())
    if args.act_gens:
        act_gens = [int(x) for x in args.act_gens.split(",") if x.strip()]
        if len(act_gens) != len(acts):
            raise ValueError(f"--act_gens length {len(act_gens)} != acts length {len(acts)}")
    else:
        act_gens = [args.gens] * len(acts)
    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "max_genes": args.max_genes,
        "bake_at": args.bake_at,
        "prune": args.prune,
        "acts_spec": list(acts),
        "act_gens": act_gens,
        "acts": [],
    }

    for act_idx, (niche, n_gens) in enumerate(zip(acts, act_gens), start=1):
        ev_json = str(out_dir / f"act{act_idx}_{niche}.json")
        if act_idx == 1 and args.act1_json:
            ev_json = args.act1_json
        else:
            cmd = [
                py, runner, "evolve",
                "--niche", niche,
                "--ckpt", cur_ckpt,
                "--selection", "fission",
                "--fission_power", "3.0",
                "--serial",
                "--max_threshold", "0",
                "--gene_cost", "0.0",
                "--max_genes", str(args.max_genes),
                "--pop", str(args.pop),
                "--gens", str(n_gens),
                "--mut_rate", str(args.mut_rate),
                "--seeds", str(args.seed * 100 + act_idx),
                "--out", ev_json,
            ]
            if carry_from is not None:
                cmd += ["--init_from", carry_from]
            run_step(cmd)

        ev = json.loads(Path(ev_json).read_text(encoding="utf-8"))
        r0 = ev["runs"][0]
        raw_genes = r0["champion_genome"]
        n_genes = len(raw_genes)
        bake_src_json = ev_json
        eff_genes = raw_genes
        if args.prune and n_genes > 0:
            pruned_json = str(out_dir / f"act{act_idx}_{niche}_pruned.json")
            run_step([
                py, runner, "prune",
                "--niche", niche,
                "--ckpt", cur_ckpt,
                "--evolve_json", ev_json,
                "--prune_tol", str(args.prune_tol),
                "--out", pruned_json,
            ])
            pr = json.loads(Path(pruned_json).read_text(encoding="utf-8"))
            eff_genes = pr["pruned_genome"]
            bake_src_json = pruned_json
        n_eff = len(eff_genes)
        act_rec = {
            "act": act_idx,
            "niche": niche,
            "start_ckpt": cur_ckpt,
            "carried_from": carry_from,
            "base_alive": ev["base_test"]["alive_rate"],
            "evolved_alive": r0["champion_test"]["alive_rate"],
            "evolved_food": r0["champion_test"]["avg_food"],
            "evolved_causes": r0["champion_test"]["death_causes"],
            "n_genes": n_genes,
            "n_eff_genes": n_eff,
            "genome": raw_genes,
            "eff_genome": eff_genes,
            "baked": False,
        }

        # Decide whether to trigger sleep consolidation before the next act
        is_last = act_idx == len(acts)
        want_bake = False
        if not is_last:
            if args.arm == "eager" and n_eff > 0:
                want_bake = True
            elif args.arm == "fullslot" and n_eff >= args.bake_at:
                want_bake = True

        if want_bake:
            bakes += 1
            baked_ckpt = str(out_dir / f"baked_after_act{act_idx}.pt")
            baked_json = str(out_dir / f"bake_after_act{act_idx}.json")
            run_step([
                py, runner, "consolidate",
                "--niche", niche,
                "--ckpt", cur_ckpt,
                "--evolve_json", bake_src_json,
                "--rounds", str(args.rounds),
                "--lr", "1e-4",
                "--save", baked_ckpt,
                "--out", baked_json,
            ])
            bk = json.loads(Path(baked_json).read_text(encoding="utf-8"))
            act_rec["baked"] = True
            act_rec["baked_alive"] = bk["test"]["student_zero_gene"]["alive_rate"]
            act_rec["baked_causes"] = bk["test"]["student_zero_gene"]["death_causes"]
            cur_ckpt = baked_ckpt
            carry_from = None  # gene slots cleared after bake
        else:
            carry_from = ev_json

        summary["acts"].append(act_rec)

    summary["total_bakes"] = bakes
    summary["final_act3_alive"] = summary["acts"][-1]["evolved_alive"]
    summary["elapsed_s"] = round(time.time() - t0, 1)
    out_summary = out_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== TIMING ARM={args.arm} seed={args.seed} | bakes={bakes} | "
        f"acts={[a['evolved_alive'] for a in summary['acts']]} | {summary['elapsed_s']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
