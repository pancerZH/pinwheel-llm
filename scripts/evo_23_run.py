"""Stage 23 experiment runner:
  1) evolve      : Blind developmental-genome evolution across niches (3 seeds, 128-world blind test).
  2) consolidate : Sleep distillation of a champion genome back into a zero-gene base-sized 50M GPT.
  3) transfer    : Cross-epoch "new concept birth" test on unseen species `swarm_mushroom`
                   (base vs Epoch-1 consolidated base under 1st-order SensoryRewire only).
  4) eval        : Test-set evaluation of fixed genomes, or of every generation's best genome of an
                   evolve run (generations-to-threshold curves).

Usage:
  .venv/bin/python scripts/evo_23_run.py evolve --niche swarm_forage --seeds 0,1,2 \
      --out runs/evo23/evolve_swarm_forage.json
  .venv/bin/python scripts/evo_23_run.py consolidate --niche swarm_forage \
      --evolve_json runs/evo23/evolve_swarm_forage.json \
      --save runs/evo23/consolidated_swarm_base.pt \
      --out runs/evo23/consolidate_swarm_forage.json
  .venv/bin/python scripts/evo_23_run.py transfer \
      --base_ckpt ckpt/19a-evo-v3-bidir-500k-replay.pt \
      --consolidated_ckpt runs/evo23/consolidated_swarm_base.pt \
      --out runs/evo23/transfer_swarm_mushroom.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_23_genome as g23  # noqa: E402


# External benchmark niches (ONLY used by the world simulator, NEVER seen by evo_23_genome.py)
NICHES: dict[str, evo.WorldRules] = {
    "toxic_mushroom": replace(evo.EPOCH0_RULES, mushroom_lethal=True),
    "diet_flip": replace(evo.EPOCH0_RULES, food_edible=False, food_lethal=True, mushroom_edible=True),
    "swarm_forage": replace(
        evo.EPOCH0_RULES,
        target_food=0,
        food_edible=False,
        num_beetles=120,
        beetle_swarm_lethal=2,
        beetle_cohesion=0.6,
        beetle_single_edible=True,
    ),
    # Stepping-stone variant of swarm_forage: scarce '*' (15) lets simple rewire(B->#) survive ~50%
    # as a stepping stone before evolving LateralGate(B) to reach ~95% (and transfer zero-shot to swarm_forage).
    "swarm_step": replace(
        evo.EPOCH0_RULES,
        target_food=15,
        food_edible=True,
        num_beetles=100,
        beetle_swarm_lethal=2,
        beetle_cohesion=0.6,
        beetle_single_edible=True,
    ),
    "fast_wolf": replace(
        evo.EPOCH0_RULES,
        target_food=150,
        num_predators=0,
        num_wolves=12,
        wolf_chases=True,
        wolf_lethal=True,
        wolf_speed=2,
        wolf_move_prob=0.75,
        wolf_blocked_by_narrow=True,
        wolf_loses_aggro_in_narrow=True,
        narrow_scale=18.0,
    ),
    # Epoch-2 unseen species for cross-epoch "new concept birth" test:
    # No '*' food, no 'B' beetles; lone '&' is edible while orthogonal-adjacent '&&' clusters are lethal.
    "swarm_mushroom": replace(
        evo.EPOCH0_RULES,
        target_food=0,
        food_edible=False,
        num_beetles=0,
        target_mushrooms=120,
        mushroom_swarm_lethal=2,
        mushroom_single_edible=True,
        mushroom_cluster_prob=0.5,
    ),
    # Depth test: isolated mushroom patches of 2 or 3 cells (no lone '&' at start, no '*', no 'B');
    # 2-cell patches (and singles left after eating) are edible, 3-cell patches are lethal.
    # No 'W': wandering wolves standing on a patch cell hide it from view.
    "triple_mushroom": replace(
        evo.EPOCH0_RULES,
        target_food=0,
        food_edible=False,
        num_beetles=0,
        num_wolves=0,
        target_mushrooms=300,
        mushroom_swarm_lethal=3,
        mushroom_single_edible=True,
        mushroom_cluster_prob=1.0,
    ),
    # Ecological stepping-stone precursor for triple_mushroom (depth-2 composition):
    # same 2-cell & 3-cell mushroom patches, but initially only the crowded core (>=2 ortho '&' neighbors) is toxic;
    # later in triple_mushroom the toxin spreads to the entire 3-cell mycelium (forcing depth-2 serial propagation).
    "triple_core_step": replace(
        evo.EPOCH0_RULES,
        target_food=0,
        food_edible=False,
        num_beetles=0,
        num_wolves=0,
        target_mushrooms=300,
        mushroom_swarm_lethal=3,
        mushroom_core_only_lethal=True,
        mushroom_single_edible=True,
        mushroom_cluster_prob=1.0,
    ),
    # Depth-2 tests: inert '&' as isolated singles and 2-3 cell patches, '*' grown next to a '&'.
    # spore_food: '*' touching a patch is lethal (half the '*' grow next to a '&', half anywhere).
    # patch_only_food: only '*' touching a patch is edible (all '*' grow next to a '&').
    # No 'W' / 'B': wandering creatures standing on a cell hide it from view.
    "spore_food": replace(
        evo.EPOCH0_RULES,
        target_food=80,
        num_beetles=0,
        num_wolves=0,
        target_mushrooms=120,
        mushroom_cluster_prob=0.5,
        patch_food_rule="near_lethal",
        food_near_mushroom=0.5,
    ),
    "patch_only_food": replace(
        evo.EPOCH0_RULES,
        target_food=80,
        num_beetles=0,
        num_wolves=0,
        target_mushrooms=120,
        mushroom_cluster_prob=0.8,
        patch_food_rule="far_lethal",
        food_near_mushroom=1.0,
    ),
    # 3-act cumulative multi-rule niches (orthogonal symbols: '&' -> 'B' -> 'W') for sleep-timing comparison:
    # animals_avoid_lethal_mushroom=True prevents moving animals from hiding lethal '&' underneath them.
    "stack_1_mush": replace(
        evo.EPOCH0_RULES,
        target_food=90,
        num_predators=4,
        num_beetles=80,
        num_wolves=8,
        narrow_scale=16.0,
        mushroom_lethal=True,
        animals_avoid_lethal_mushroom=True,
    ),
    "stack_2_mush_wolf": replace(
        evo.EPOCH0_RULES,
        target_food=90,
        num_predators=4,
        num_beetles=80,
        num_wolves=10,
        narrow_scale=16.0,
        mushroom_lethal=True,
        animals_avoid_lethal_mushroom=True,
        wolf_chases=True,
        wolf_lethal=True,
        wolf_speed=1,
        wolf_move_prob=0.75,
        wolf_blocked_by_narrow=True,
        wolf_loses_aggro_in_narrow=True,
    ),
    "stack_2_mush_swarm": replace(
        evo.EPOCH0_RULES,
        target_food=0,
        food_edible=False,
        num_predators=4,
        num_beetles=100,
        num_wolves=8,
        narrow_scale=16.0,
        mushroom_lethal=True,
        animals_avoid_lethal_mushroom=True,
        beetle_swarm_lethal=2,
        beetle_cohesion=0.6,
        beetle_single_edible=True,
    ),
    "stack_2_mush_swarm_step": replace(
        evo.EPOCH0_RULES,
        target_food=15,
        food_edible=True,
        num_predators=4,
        num_beetles=100,
        num_wolves=8,
        narrow_scale=16.0,
        mushroom_lethal=True,
        animals_avoid_lethal_mushroom=True,
        beetle_swarm_lethal=2,
        beetle_cohesion=0.6,
        beetle_single_edible=True,
    ),
    "stack_3_mush_swarm_wolf": replace(
        evo.EPOCH0_RULES,
        target_food=0,
        food_edible=False,
        num_predators=4,
        num_beetles=100,
        num_wolves=10,
        narrow_scale=16.0,
        mushroom_lethal=True,
        animals_avoid_lethal_mushroom=True,
        beetle_swarm_lethal=2,
        beetle_cohesion=0.6,
        beetle_single_edible=True,
        wolf_chases=True,
        wolf_lethal=True,
        wolf_speed=1,
        wolf_move_prob=0.75,
        wolf_blocked_by_narrow=True,
        wolf_loses_aggro_in_narrow=True,
    ),
    "stack_3_mush_swarm_wolf_step": replace(
        evo.EPOCH0_RULES,
        target_food=15,
        food_edible=True,
        num_predators=4,
        num_beetles=100,
        num_wolves=10,
        narrow_scale=16.0,
        mushroom_lethal=True,
        animals_avoid_lethal_mushroom=True,
        beetle_swarm_lethal=2,
        beetle_cohesion=0.6,
        beetle_single_edible=True,
        wolf_chases=True,
        wolf_lethal=True,
        wolf_speed=1,
        wolf_move_prob=0.75,
        wolf_blocked_by_narrow=True,
        wolf_loses_aggro_in_narrow=True,
    ),
}


def frozen_from_config(config: dict) -> list[g23.Genome]:
    return [g23.Genome.from_list(f["genes"], serial=f["serial"]) for f in config.get("frozen", [])]


def frozen_chain(evolve_json: str | None) -> list[g23.Genome]:
    """An earlier epoch's champion followed by what that run had frozen: newest first."""
    if not evolve_json:
        return []
    ev = json.loads(Path(evolve_json).read_text(encoding="utf-8"))
    champ = g23.Genome.from_list(ev["summary"]["best_val_genome"], serial=bool(ev["config"].get("serial", False)))
    return [champ] + frozen_from_config(ev["config"])


def make_world_factory(niche: str):
    rules = NICHES[niche]
    return lambda rng: evo.random_world(rng, rules)


def blind_eval(
    model: GPT,
    encoder: g23.FastViewEncoder,
    act_ids: list[int],
    genome: g23.Genome,
    niche: str,
    n_test: int = 128,
    test_seed: int = 45_000_000,
    max_steps: int = 160,
    temp: float = 0.5,
    batch_size: int = 512,
    device: str = "cuda",
    frozen: Sequence[g23.Genome] = (),
) -> dict:
    return g23.evaluate_genomes(
        model,
        encoder,
        act_ids,
        [genome],
        make_world_factory(niche),
        n_eps=n_test,
        seed_start=test_seed,
        max_steps=max_steps,
        temp=temp,
        batch_size=batch_size,
        gene_cost=0.0,
        device=device,
        frozen=frozen,
    )[0]


# ---------------------------------------------------------------------------
# Subcommand 1: evolve
# ---------------------------------------------------------------------------


def cmd_evolve(args) -> None:
    t0 = time.time()
    model, _, _, tok, act_ids, _ = g23.load_base_model(args.ckpt, device=args.device)
    encoder = g23.FastViewEncoder(tok)
    primitives = tuple(p.strip() for p in args.primitives.split(",") if p.strip())
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    frozen = frozen_chain(args.freeze_from)
    init_genome = None
    if args.init_from:
        prev_ev = json.loads(Path(args.init_from).read_text(encoding="utf-8"))
        init_genome = g23.Genome.from_list(prev_ev["summary"]["best_val_genome"], serial=args.serial)

    print(
        f"=== Stage 23 Blind Evolution | niche={args.niche} | ckpt={args.ckpt} "
        f"| pop={args.pop} gens={args.gens} primitives={primitives} seeds={seeds} "
        f"| init={init_genome.to_list() if init_genome else []} | frozen={[g.to_list() for g in frozen]} ===",
        flush=True,
    )
    base_test = blind_eval(
        model,
        encoder,
        act_ids,
        g23.Genome(),
        args.niche,
        n_test=args.n_test,
        test_seed=args.test_seed,
        max_steps=args.max_steps,
        temp=args.temp,
        batch_size=args.batch_size,
        device=args.device,
        frozen=frozen,
    )
    print(
        f"[base test{args.n_test}] alive={base_test['alive_rate']:.3f} steps={base_test['avg_steps']:.1f} "
        f"food={base_test['avg_food']:.1f} causes={base_test['death_causes']}",
        flush=True,
    )

    runs = []
    common = dict(
        max_genes=args.max_genes,
        gene_cost=args.gene_cost,
        max_steps=args.max_steps,
        temp=args.temp,
        primitives=primitives,
        batch_size=args.batch_size,
        device=args.device,
        verbose=True,
        serial=args.serial,
        frozen=frozen,
        max_threshold=args.max_threshold,
    )
    for seed in seeds:
        if args.selection == "fission":
            evo_res = g23.evolve_fission(
                model, encoder, act_ids, make_world_factory(args.niche),
                pop_size=args.pop, generations=args.gens, mut_rate=args.mut_rate,
                fission_power=args.fission_power, evo_seed=seed, init_genome=init_genome, **common,
            )
        else:
            evo_res = g23.evolve_blind(
                model,
                encoder,
                act_ids,
                make_world_factory(args.niche),
                pop_size=args.pop,
                generations=args.gens,
                screen_eps=args.screen_eps,
                verify_top_k=args.verify_top_k,
                verify_eps=args.verify_eps,
                elite_k=args.elite_k,
                evo_seed=seed,
                **common,
            )
        champ = g23.Genome.from_list(evo_res["champion_genome"], serial=args.serial)
        test_m = blind_eval(
            model,
            encoder,
            act_ids,
            champ,
            args.niche,
            n_test=args.n_test,
            test_seed=args.test_seed,
            max_steps=args.max_steps,
            temp=args.temp,
            batch_size=args.batch_size,
            device=args.device,
            frozen=frozen,
        )
        evo_res["champion_test"] = test_m
        runs.append(evo_res)
        print(
            f"  --> [seed={seed} test{args.n_test}] alive={test_m['alive_rate']:.3f} "
            f"steps={test_m['avg_steps']:.1f} food={test_m['avg_food']:.1f} "
            f"causes={test_m['death_causes']} | genome={evo_res['champion_genome']}",
            flush=True,
        )

    best_run = max(runs, key=lambda r: (r.get("champion_val48") or r["champion_pooled"])["fitness"])
    mean_alive = float(np.mean([r["champion_test"]["alive_rate"] for r in runs]))
    mean_food = float(np.mean([r["champion_test"]["avg_food"] for r in runs]))
    report = {
        "niche": args.niche,
        "ckpt": args.ckpt,
        "config": {
            "selection": args.selection,
            "mut_rate": args.mut_rate,
            "fission_power": args.fission_power,
            "max_threshold": args.max_threshold,
            "pop_size": args.pop,
            "generations": args.gens,
            "screen_eps": args.screen_eps,
            "verify_top_k": args.verify_top_k,
            "verify_eps": args.verify_eps,
            "elite_k": args.elite_k,
            "max_genes": args.max_genes,
            "serial": args.serial,
            "frozen": [{"genes": g.to_list(), "serial": g.serial} for g in frozen],
            "gene_cost": args.gene_cost,
            "max_steps": args.max_steps,
            "temp": args.temp,
            "primitives": list(primitives),
            "n_test": args.n_test,
            "test_seed": args.test_seed,
        },
        "base_test": base_test,
        "summary": {
            "seeds": seeds,
            "mean_test_alive": round(mean_alive, 4),
            "mean_test_food": round(mean_food, 2),
            "best_val_seed": best_run["evo_seed"],
            "best_val_genome": best_run["champion_genome"],
            "best_val_test_alive": best_run["champion_test"]["alive_rate"],
        },
        "runs": runs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== Done {args.niche} | base={base_test['alive_rate']:.3f} -> mean_evolved={mean_alive:.3f} "
        f"(best_val={best_run['champion_test']['alive_rate']:.3f}) | {report['elapsed_s']}s ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: consolidate (sleep distillation from genome teacher -> base-sized GPT)
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_student_or_teacher_frames(
    model: GPT,
    encoder: g23.FastViewEncoder,
    act_ids: list[int],
    genome: g23.Genome,
    niche: str,
    n_episodes: int,
    seed_start: int,
    max_steps: int = 160,
    temp_schedule: tuple[float, ...] = (0.5, 0.8),
    batch_size: int = 512,
    device: str = "cuda",
) -> tuple[list[np.ndarray], list[str]]:
    """Collect raw (view, heading) frames visited by a policy (teacher with genome or zero-gene student)."""
    act_t = torch.tensor(act_ids, device=device)
    wf = make_world_factory(niche)
    worlds = [wf(np.random.default_rng(seed_start + i)) for i in range(n_episodes)]
    rng = np.random.default_rng(seed_start + 7777)
    temps = [temp_schedule[i % len(temp_schedule)] for i in range(n_episodes)]

    raw_views: list[np.ndarray] = []
    raw_headings: list[str] = []
    alive = list(range(n_episodes))
    for _ in range(max_steps):
        if not alive:
            break
        views = [worlds[i].observe() for i in alive]
        headings = [worlds[i].heading for i in alive]
        raw_views.extend(views)
        raw_headings.extend(headings)
        logits = g23.forward_genome_logits(
            model, encoder, act_t, views, headings, [genome] * len(alive), batch_size=batch_size, device=device
        )
        t_vec = torch.tensor([temps[i] for i in alive], dtype=torch.float32)[:, None]
        probs = F.softmax(logits / t_vec, dim=-1).numpy()
        nxt = []
        for j, i in enumerate(alive):
            p = probs[j] / probs[j].sum()
            a_idx = int(rng.choice(len(evo.ACTIONS), p=p))
            if worlds[i].step(evo.ACTIONS[a_idx])["alive"]:
                nxt.append(i)
        alive = nxt
    return raw_views, raw_headings


@torch.no_grad()
def label_with_genome_teacher(
    base_model: GPT,
    encoder: g23.FastViewEncoder,
    act_ids: list[int],
    genome: g23.Genome,
    raw_views: list[np.ndarray],
    raw_headings: list[str],
    batch_size: int = 512,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode raw frames for the zero-gene student and label each frame with the genome teacher's log-probs."""
    act_t = torch.tensor(act_ids, device=device)
    x_raw = encoder.encode_batch(raw_views, raw_headings)
    teacher_logits = g23.forward_genome_logits(
        base_model,
        encoder,
        act_t,
        raw_views,
        raw_headings,
        [genome] * len(raw_views),
        batch_size=batch_size,
        device=device,
    )
    lp_teacher = F.log_softmax(teacher_logits, dim=-1)
    return x_raw, lp_teacher


@torch.no_grad()
def student_logp(model: GPT, x: torch.Tensor, act_t: torch.Tensor, bs: int = 512, device: str = "cuda") -> torch.Tensor:
    out = []
    use_amp = device.startswith("cuda")
    for k in range(0, len(x), bs):
        xb = x[k : k + bs].to(device, non_blocking=True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(xb, last=True)[:, 0, :][:, act_t].float()
        else:
            lo = model(xb, last=True)[:, 0, :][:, act_t].float()
        out.append(F.log_softmax(lo, dim=-1).cpu())
    return torch.cat(out, dim=0)


def dist_agreement(lp_s: torch.Tensor, lp_t: torch.Tensor) -> dict:
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1).mean()
    agree = (lp_s.argmax(-1) == lp_t.argmax(-1)).float().mean()
    tv = 0.5 * (lp_s.exp() - lp_t.exp()).abs().sum(-1).mean()
    return {"kl": round(float(kl), 4), "argmax_agree": round(float(agree), 4), "tv": round(float(tv), 4)}


def cmd_consolidate(args) -> None:
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = g23.load_base_model(args.ckpt, device=args.device)
    encoder = g23.FastViewEncoder(tok)
    act_t = torch.tensor(act_ids, device=args.device)

    # Load champion genome either from --evolve_json (best val seed) or --genome_json
    if args.evolve_json:
        ev = json.loads(Path(args.evolve_json).read_text(encoding="utf-8"))
        genome_list = ev["summary"]["best_val_genome"]
        serial = bool(ev["config"].get("serial", False))
    elif args.genome_json:
        genome_list = json.loads(args.genome_json)
        serial = bool(args.serial)
    else:
        raise ValueError("Provide either --evolve_json or --genome_json")
    raw_genome_list = list(genome_list)
    teacher_genome = g23.Genome.from_list(genome_list, serial=serial)
    prune_trace: list[dict] = []
    if getattr(args, "prune", False) and len(teacher_genome.genes) > 0:
        teacher_genome, prune_trace = g23.prune_genome_ablation(
            base_model,
            encoder,
            act_ids,
            teacher_genome,
            make_world_factory(args.niche),
            n_eps=args.prune_eps,
            seed_start=58_000_000 + args.seed * 100_000,
            max_steps=args.max_steps,
            temp=0.0,
            tol=args.prune_tol,
            batch_size=args.batch_size,
            device=args.device,
        )
        genome_list = teacher_genome.to_list()
        print(
            f"  [pre-sleep ablation prune] {len(raw_genome_list)} -> {len(genome_list)} genes | kept={genome_list}",
            flush=True,
        )

    # Student starts as an exact zero-gene copy of the base model (same 50M parameter count)
    student = GPT(GPTConfig(**base_cfg)).to(args.device)
    student.load_state_dict(base_sd)
    student = student.float().eval()

    params = list(student.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    print(
        f"=== Stage 23 Sleep Consolidation | niche={args.niche} | teacher_genome={genome_list} "
        f"| rounds={args.rounds} lr={args.lr} ===",
        flush=True,
    )

    # Round 0: teacher trajectories on raw views
    rv0, rh0 = collect_student_or_teacher_frames(
        base_model,
        encoder,
        act_ids,
        teacher_genome,
        args.niche,
        n_episodes=args.teacher_eps,
        seed_start=61_000_000 + args.seed * 100_000,
        max_steps=args.max_steps,
        temp_schedule=(0.5, 0.8),
        batch_size=args.batch_size,
        device=args.device,
    )
    x_buf, lp_buf = label_with_genome_teacher(
        base_model, encoder, act_ids, teacher_genome, rv0, rh0, batch_size=args.batch_size, device=args.device
    )
    print(f"  round 0: collected {len(x_buf)} teacher frames", flush=True)

    rounds_log = []
    best_val_alive = -1.0
    best_student_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    use_amp = args.device.startswith("cuda")

    for rnd in range(0, args.rounds + 1):
        if rnd > 0:
            rv_new, rh_new = collect_student_or_teacher_frames(
                student,
                encoder,
                act_ids,
                g23.Genome(),
                args.niche,
                n_episodes=args.student_eps,
                seed_start=62_000_000 + args.seed * 100_000 + rnd * 10_000,
                max_steps=args.max_steps,
                temp_schedule=(0.5,),
                batch_size=args.batch_size,
                device=args.device,
            )
            x_new, lp_new = label_with_genome_teacher(
                base_model, encoder, act_ids, teacher_genome, rv_new, rh_new, batch_size=args.batch_size, device=args.device
            )
            on_policy = dist_agreement(student_logp(student, x_new, act_t, device=args.device), lp_new)
            x_buf = torch.cat([x_buf, x_new], dim=0)
            lp_buf = torch.cat([lp_buf, lp_new], dim=0)
        else:
            on_policy = dist_agreement(student_logp(student, x_buf, act_t, device=args.device), lp_buf)

        student.train()
        losses = []
        n_buf = len(x_buf)
        for _ in range(args.steps):
            idx = torch.from_numpy(rng.integers(0, n_buf, size=args.bs))
            xb = x_buf[idx].to(args.device, non_blocking=True)
            lt = lp_buf[idx].to(args.device, non_blocking=True)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = student(xb, last=True)[:, 0, :][:, act_t]
            else:
                lo = student(xb, last=True)[:, 0, :][:, act_t]
            ls = F.log_softmax(lo.float(), dim=-1)
            loss = (lt.exp() * (lt - ls)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.item()))
        student.eval()

        v = blind_eval(
            student,
            encoder,
            act_ids,
            g23.Genome(),
            args.niche,
            n_test=48,
            test_seed=36_000_000,
            max_steps=args.max_steps,
            temp=0.5,
            batch_size=args.batch_size,
            device=args.device,
        )
        if v["alive_rate"] >= best_val_alive:
            best_val_alive = v["alive_rate"]
            best_student_sd = {k: t.detach().cpu().clone() for k, t in student.state_dict().items()}
        row = {
            "round": rnd,
            "frames": int(len(x_buf)),
            "on_policy_before_train": on_policy,
            "train_kl_last50": round(float(np.mean(losses[-50:])), 4),
            "val48_alive": v["alive_rate"],
            "val48_food": v["avg_food"],
            "val48_causes": v["death_causes"],
        }
        rounds_log.append(row)
        print(
            f"  round {rnd}: frames={len(x_buf)} on-policy(before) {on_policy} train_kl={row['train_kl_last50']} "
            f"| val48 alive={v['alive_rate']:.3f} food={v['avg_food']:.1f} {v['death_causes']} | {time.time() - t0:.0f}s",
            flush=True,
        )

    # Restore best-val checkpoint before final blind test
    student.load_state_dict({k: v.to(args.device) for k, v in best_student_sd.items()})
    student.eval()

    test_base = blind_eval(
        base_model, encoder, act_ids, g23.Genome(), args.niche,
        n_test=args.n_test, test_seed=args.test_seed, max_steps=args.max_steps, device=args.device,
    )
    test_teacher = blind_eval(
        base_model, encoder, act_ids, teacher_genome, args.niche,
        n_test=args.n_test, test_seed=args.test_seed, max_steps=args.max_steps, device=args.device,
    )
    test_student = blind_eval(
        student, encoder, act_ids, g23.Genome(), args.niche,
        n_test=args.n_test, test_seed=args.test_seed, max_steps=args.max_steps, device=args.device,
    )
    print(
        f"  [test{args.n_test}] base={test_base['alive_rate']:.3f} (food={test_base['avg_food']:.1f}) | "
        f"teacher(genome)={test_teacher['alive_rate']:.3f} (food={test_teacher['avg_food']:.1f}) | "
        f"student(0-gene)={test_student['alive_rate']:.3f} (food={test_student['avg_food']:.1f})",
        flush=True,
    )

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": best_student_sd,
                "model_config": base_cfg,
                "train_config": ck_meta["train_config"],
                "consolidated_from": {
                    "base_ckpt": args.ckpt,
                    "niche": args.niche,
                    "teacher_genome": genome_list,
                },
            },
            args.save,
        )
        print(f"  saved zero-gene consolidated checkpoint -> {args.save}", flush=True)

    res = {
        "niche": args.niche,
        "ckpt": args.ckpt,
        "raw_teacher_genome": raw_genome_list,
        "teacher_genome": genome_list,
        "prune_trace": prune_trace,
        "rounds": rounds_log,
        "test_seed": args.test_seed,
        "n_test": args.n_test,
        "test": {"base": test_base, "teacher_genome": test_teacher, "student_zero_gene": test_student},
        "saved_ckpt": args.save,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand 3: transfer (Cross-Epoch "New Concept Birth" proof on swarm_mushroom)
# ---------------------------------------------------------------------------


def cmd_transfer(args) -> None:
    t0 = time.time()
    niche = args.niche
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(
        f"=== Stage 23 Cross-Epoch New-Concept Transfer | niche={niche} "
        f"| base={args.base_ckpt} vs consolidated={args.consolidated_ckpt} ===",
        flush=True,
    )

    all_targets = [s for s in evo.ALPHABET if s != evo.FOG]
    probe_src = evo.MUSHROOM  # external diagnostic sweep only; blind evolution discovers symbols online

    out = {"niche": niche, "base_ckpt": args.base_ckpt, "consolidated_ckpt": args.consolidated_ckpt, "arms": {}}
    for arm_name, ckpt_path in (("epoch0_base", args.base_ckpt), ("epoch1_consolidated", args.consolidated_ckpt)):
        model, _, _, tok, act_ids, _ = g23.load_base_model(ckpt_path, device=args.device)
        encoder = g23.FastViewEncoder(tok)
        print(f"\n--- Arm: {arm_name} ({ckpt_path}) ---", flush=True)

        # Part A: Exhaustive 1st-order single-rewire probe table (& -> X) on 128 fresh blind test worlds
        probe_genomes = [g23.Genome()] + [
            g23.Genome((g23.SensoryRewire(src=probe_src, dst=dst),))
            for dst in all_targets
            if dst != probe_src
        ]
        probe_names = ["none"] + [f"{probe_src}->{dst}" for dst in all_targets if dst != probe_src]
        probe_res = g23.evaluate_genomes(
            model,
            encoder,
            act_ids,
            probe_genomes,
            make_world_factory(niche),
            n_eps=args.n_test,
            seed_start=args.test_seed,
            max_steps=args.max_steps,
            temp=0.5,
            batch_size=args.batch_size,
            gene_cost=0.0,
            device=args.device,
        )
        probe_table = {name: res for name, res in zip(probe_names, probe_res)}
        for name, res in probe_table.items():
            print(
                f"  [1st-order probe {name:6s}] alive={res['alive_rate']:.3f} "
                f"steps={res['avg_steps']:5.1f} food={res['avg_food']:4.1f} causes={res['death_causes']}",
                flush=True,
            )

        # Part B: Blind 1st-order-only evolution (primitives=("rewire",), max_genes=1) over 3 seeds
        blind_runs = []
        for seed in seeds:
            ev = g23.evolve_blind(
                model,
                encoder,
                act_ids,
                make_world_factory(niche),
                pop_size=args.pop,
                generations=args.gens,
                screen_eps=8,
                verify_top_k=12,
                verify_eps=24,
                elite_k=4,
                max_genes=1,
                gene_cost=0.015,
                max_steps=args.max_steps,
                temp=0.5,
                primitives=("rewire",),
                evo_seed=seed,
                batch_size=args.batch_size,
                device=args.device,
                verbose=True,
            )
            champ = g23.Genome.from_list(ev["champion_genome"])
            test_m = blind_eval(
                model,
                encoder,
                act_ids,
                champ,
                niche,
                n_test=args.n_test,
                test_seed=args.test_seed,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                device=args.device,
            )
            ev["champion_test"] = test_m
            blind_runs.append(ev)
            print(
                f"  --> [{arm_name} blind 1st-order seed={seed}] test{args.n_test} alive={test_m['alive_rate']:.3f} "
                f"food={test_m['avg_food']:.1f} genome={ev['champion_genome']}",
                flush=True,
            )

        mean_blind_alive = float(np.mean([r["champion_test"]["alive_rate"] for r in blind_runs]))
        best_probe_key = max(probe_table, key=lambda k: probe_table[k]["alive_rate"])
        out["arms"][arm_name] = {
            "probe_1st_order": probe_table,
            "best_probe": {"edit": best_probe_key, **probe_table[best_probe_key]},
            "blind_1st_order_mean_alive": round(mean_blind_alive, 4),
            "blind_1st_order_runs": blind_runs,
        }
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    out["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== Transfer Summary ({niche}) ===\n"
        f"  epoch0_base         : best_1st_probe={out['arms']['epoch0_base']['best_probe']['edit']} "
        f"alive={out['arms']['epoch0_base']['best_probe']['alive_rate']:.3f} | "
        f"blind_3seed_mean={out['arms']['epoch0_base']['blind_1st_order_mean_alive']:.3f}\n"
        f"  epoch1_consolidated : best_1st_probe={out['arms']['epoch1_consolidated']['best_probe']['edit']} "
        f"alive={out['arms']['epoch1_consolidated']['best_probe']['alive_rate']:.3f} | "
        f"blind_3seed_mean={out['arms']['epoch1_consolidated']['blind_1st_order_mean_alive']:.3f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 4: eval (fixed genomes, or every generation's best genome of an evolve run, on the test set)
# ---------------------------------------------------------------------------


def cmd_eval(args) -> None:
    t0 = time.time()
    model, _, _, tok, act_ids, _ = g23.load_base_model(args.ckpt, device=args.device)
    encoder = g23.FastViewEncoder(tok)

    named: list[tuple[str, g23.Genome]] = []
    frozen: list[g23.Genome] = []
    if args.genomes_json:
        for name, items in json.loads(args.genomes_json).items():
            named.append((name, g23.Genome.from_list(items, serial=args.serial)))
    if args.evolve_json:
        ev = json.loads(Path(args.evolve_json).read_text(encoding="utf-8"))
        ev_serial = bool(ev["config"].get("serial", False))
        frozen = frozen_from_config(ev["config"])
        for run in ev["runs"]:
            for row in run["history"]:
                g = g23.Genome.from_list(row["best_genome"], serial=ev_serial)
                named.append((f"seed{run['evo_seed']}/gen{row['gen']:02d}", g))
    if not named:
        raise ValueError("Provide --genomes_json and/or --evolve_json")

    uniq = list(dict.fromkeys(g for _, g in named))
    res = g23.evaluate_genomes(
        model,
        encoder,
        act_ids,
        uniq,
        make_world_factory(args.niche),
        n_eps=args.n_test,
        seed_start=args.test_seed,
        max_steps=args.max_steps,
        temp=0.5,
        batch_size=args.batch_size,
        gene_cost=0.0,
        device=args.device,
        frozen=frozen,
    )
    by_genome = dict(zip(uniq, res))
    table = {name: {"genome": g.to_list(), **by_genome[g]} for name, g in named}
    for name, m in table.items():
        print(
            f"  {name:16s} alive={m['alive_rate']:.3f} food={m['avg_food']:4.1f} "
            f"causes={m['death_causes']} | {m['genome']}",
            flush=True,
        )
    out = {
        "niche": args.niche,
        "ckpt": args.ckpt,
        "evolve_json": args.evolve_json,
        "frozen": [{"genes": g.to_list(), "serial": g.serial} for g in frozen],
        "n_test": args.n_test,
        "test_seed": args.test_seed,
        "results": table,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_prune(args) -> None:
    """Standalone leave-one-out ablation pruning of an evolved champion genome."""
    t0 = time.time()
    ev = json.loads(Path(args.evolve_json).read_text(encoding="utf-8"))
    raw_list = ev["summary"]["best_val_genome"]
    serial = bool(ev["config"].get("serial", False))
    raw_genome = g23.Genome.from_list(raw_list, serial=serial)

    model, _, _, tok, act_ids, _ = g23.load_base_model(args.ckpt, device=args.device)
    encoder = g23.FastViewEncoder(tok)
    pruned, trace = g23.prune_genome_ablation(
        model,
        encoder,
        act_ids,
        raw_genome,
        make_world_factory(args.niche),
        n_eps=args.prune_eps,
        seed_start=args.prune_seed,
        max_steps=args.max_steps,
        temp=0.0,
        tol=args.prune_tol,
        batch_size=args.batch_size,
        device=args.device,
    )
    pruned_list = pruned.to_list()
    out = {
        "niche": args.niche,
        "ckpt": args.ckpt,
        "config": {"serial": serial},
        "raw_genome": raw_list,
        "pruned_genome": pruned_list,
        "n_raw": len(raw_list),
        "n_pruned": len(pruned_list),
        "summary": {"best_val_genome": pruned_list},
        "runs": [{"champion_genome": pruned_list}],
        "prune_trace": trace,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== Prune {args.niche} | {len(raw_list)} -> {len(pruned_list)} genes | "
        f"kept={pruned_list} | {out['elapsed_s']}s ===",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("evolve")
    p_ev.add_argument("--niche", required=True, choices=sorted(NICHES.keys()))
    p_ev.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    p_ev.add_argument("--seeds", default="0,1,2")
    p_ev.add_argument("--pop", type=int, default=96)
    p_ev.add_argument("--gens", type=int, default=20)
    p_ev.add_argument("--screen_eps", type=int, default=8)
    p_ev.add_argument("--verify_top_k", type=int, default=16)
    p_ev.add_argument("--verify_eps", type=int, default=16)
    p_ev.add_argument("--elite_k", type=int, default=6)
    p_ev.add_argument(
        "--selection", default="tournament", choices=["tournament", "fission"],
        help="fission: one life per individual, fitness-proportional asexual division, most abundant genotype wins",
    )
    p_ev.add_argument("--mut_rate", type=float, default=0.2, help="fission only: chance a daughter is mutated")
    p_ev.add_argument("--fission_power", type=float, default=1.0, help="fission only: exponent p on fitness**p division weight")
    p_ev.add_argument("--max_threshold", type=int, default=1, help="max neighbor count threshold k for LateralGate (>=k)")
    p_ev.add_argument("--max_genes", type=int, default=6)
    p_ev.add_argument("--gene_cost", type=float, default=0.015)
    p_ev.add_argument("--max_steps", type=int, default=160)
    p_ev.add_argument("--temp", type=float, default=0.5)
    p_ev.add_argument("--primitives", default="rewire,lateral,reflex")
    p_ev.add_argument("--serial", action="store_true", help="genes act in order, each reading the previous output")
    p_ev.add_argument(
        "--freeze_from",
        default=None,
        help="earlier epoch's evolve json: its champion (and what it froze) acts after every new genome, unconsolidated",
    )
    p_ev.add_argument(
        "--init_from",
        default=None,
        help="fission only: seed the founder population with an earlier run's champion genome (unconsolidated carry-over)",
    )
    p_ev.add_argument("--n_test", type=int, default=128)
    p_ev.add_argument("--test_seed", type=int, default=45_000_000)
    p_ev.add_argument("--batch_size", type=int, default=1024)
    p_ev.add_argument("--device", default="cuda")
    p_ev.add_argument("--out", required=True)
    p_ev.set_defaults(func=cmd_evolve)

    p_co = sub.add_parser("consolidate")
    p_co.add_argument("--niche", default="swarm_forage", choices=sorted(NICHES.keys()))
    p_co.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    p_co.add_argument("--evolve_json", default=None)
    p_co.add_argument("--genome_json", default=None)
    p_co.add_argument("--serial", action="store_true", help="used with --genome_json when genes act serially")
    p_co.add_argument("--rounds", type=int, default=8)
    p_co.add_argument("--teacher_eps", type=int, default=312)
    p_co.add_argument("--student_eps", type=int, default=156)
    p_co.add_argument("--steps", type=int, default=400)
    p_co.add_argument("--bs", type=int, default=256)
    p_co.add_argument("--lr", type=float, default=1e-4)
    p_co.add_argument("--max_steps", type=int, default=160)
    p_co.add_argument("--seed", type=int, default=0)
    p_co.add_argument("--n_test", type=int, default=128)
    p_co.add_argument("--test_seed", type=int, default=45_000_000)
    p_co.add_argument("--prune", action="store_true", help="leave-one-out ablation prune before distillation")
    p_co.add_argument("--prune_tol", type=float, default=0.02)
    p_co.add_argument("--prune_eps", type=int, default=64)
    p_co.add_argument("--batch_size", type=int, default=1024)
    p_co.add_argument("--device", default="cuda")
    p_co.add_argument("--save", required=True)
    p_co.add_argument("--out", required=True)
    p_co.set_defaults(func=cmd_consolidate)

    p_tr = sub.add_parser("transfer")
    p_tr.add_argument("--niche", default="swarm_mushroom", choices=sorted(NICHES.keys()))
    p_tr.add_argument("--base_ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    p_tr.add_argument("--consolidated_ckpt", required=True)
    p_tr.add_argument("--seeds", default="0,1,2")
    p_tr.add_argument("--pop", type=int, default=48)
    p_tr.add_argument("--gens", type=int, default=4)
    p_tr.add_argument("--max_steps", type=int, default=160)
    p_tr.add_argument("--n_test", type=int, default=128)
    p_tr.add_argument("--test_seed", type=int, default=45_000_000)
    p_tr.add_argument("--batch_size", type=int, default=1024)
    p_tr.add_argument("--device", default="cuda")
    p_tr.add_argument("--out", required=True)
    p_tr.set_defaults(func=cmd_transfer)

    p_ea = sub.add_parser("eval")
    p_ea.add_argument("--niche", required=True, choices=sorted(NICHES.keys()))
    p_ea.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    p_ea.add_argument("--genomes_json", default=None, help='{"name": [gene dicts], ...}')
    p_ea.add_argument(
        "--evolve_json", default=None, help="evaluate every generation's best genome (with the run's frozen genomes, if any)"
    )
    p_ea.add_argument("--serial", action="store_true", help="--genomes_json genomes act in order")
    p_ea.add_argument("--max_steps", type=int, default=160)
    p_ea.add_argument("--n_test", type=int, default=128)
    p_ea.add_argument("--test_seed", type=int, default=45_000_000)
    p_ea.add_argument("--batch_size", type=int, default=1024)
    p_ea.add_argument("--device", default="cuda")
    p_ea.add_argument("--out", required=True)
    p_ea.set_defaults(func=cmd_eval)

    p_pr = sub.add_parser("prune")
    p_pr.add_argument("--niche", required=True, choices=sorted(NICHES.keys()))
    p_pr.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    p_pr.add_argument("--evolve_json", required=True)
    p_pr.add_argument("--prune_tol", type=float, default=0.02)
    p_pr.add_argument("--prune_eps", type=int, default=64)
    p_pr.add_argument("--prune_seed", type=int, default=58_000_000)
    p_pr.add_argument("--max_steps", type=int, default=160)
    p_pr.add_argument("--batch_size", type=int, default=1024)
    p_pr.add_argument("--device", default="cuda")
    p_pr.add_argument("--out", required=True)
    p_pr.set_defaults(func=cmd_prune)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
