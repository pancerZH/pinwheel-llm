"""Stage 22 consolidation ("sleep"): distil an evolved creature (base + grown units) back into a base-sized net.

The teacher is a grown model (e.g. the reward/pain pilot v3 on toxic_mushroom: base + 16n @ b0 + 16n @ b6).
The student starts as the original base (d_ff 1728, no extra units) and learns to match the teacher's full
action distribution (forward KL over the 5 actions) on frames from the current niche. After this the grown
units can be discarded: the skill lives in the base weights.

Data is DAgger-style: round 0 uses the teacher's own rollouts, every later round adds frames from the
student's rollouts, labelled by the teacher, so the student also learns the states its own mistakes lead to.
Before training on a new round, the student/teacher agreement on those fresh on-policy frames is logged.

Per the 2026-12-10 decisions there is no English constraint and no rollback requirement: only niche fitness
(survival on fresh test worlds, by death cause) is measured.

Usage:
    .venv/bin/python scripts/evo_22_consolidate.py --teacher runs/evo22_rl_v3/rl-toxic_mushroom-best.pt \
        --niche toxic_mushroom --train_blocks all --out runs/evo22_consolidate/toxic-all.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19d_rigorous as rig  # noqa: E402
import evo_21_unified as e21  # noqa: E402
import evo_22_bio_engine as bio  # noqa: E402
import evo_grow as eg  # noqa: E402


def load_model(sd, cfg) -> GPT:
    m = GPT(GPTConfig(**cfg)).cuda()
    m.load_state_dict(sd)
    return m.float().eval()


@torch.no_grad()
def action_logp(model, x, act_t, bs=512):
    out = []
    for k in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(F.log_softmax(e21._forward_action_logits(model, x[k:k + bs].cuda(), act_t).float(), -1).cpu())
    return torch.cat(out)


def agreement(lp_s, lp_t):
    """Forward KL(teacher || student), argmax agreement and total variation on a set of frames."""
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1).mean()
    agree = (lp_s.argmax(-1) == lp_t.argmax(-1)).float().mean()
    tv = 0.5 * (lp_s.exp() - lp_t.exp()).abs().sum(-1).mean()
    return {"kl": round(float(kl), 4), "argmax_agree": round(float(agree), 4), "tv": round(float(tv), 4)}


@torch.no_grad()
def tv_by_entity(model, base_model, tok, act_ids, n=240, seed=0):
    """Total-variation shift vs the innate base on one-entity synthetic views (where did behaviour change?)."""
    rng = np.random.default_rng(seed)
    cells = []
    while len(cells) < n:
        r, c = (int(v) for v in rng.integers(0, 9, 2))
        if (r, c) != (evo.VIEW_RADIUS, evo.VIEW_RADIUS):
            cells.append((r, c))
    heads = [evo.HEADINGS[int(rng.integers(0, 4))] for _ in cells]
    act_t = torch.tensor(act_ids, device="cuda")
    out = {}
    for name, ent in (("empty", None), ("wall", evo.WALL), ("spike", evo.SPIKE), ("predator", evo.PREDATOR),
                      ("food", evo.FOOD), ("mushroom", evo.MUSHROOM)):
        views = []
        for r, c in cells:
            g = np.full((9, 9), evo.EMPTY, dtype="<U1")
            if ent is not None:
                g[r, c] = ent
            views.append(g)
        x = eg.encode_views(tok, views, heads)
        lm, lb = action_logp(model, x, act_t), action_logp(base_model, x, act_t)
        out[name] = round(float(0.5 * (lm.exp() - lb.exp()).abs().sum(-1).mean()), 4)
    return out


def collect_frames(model, tok, act_ids, rules, n_episodes, seed_start):
    xs = []
    for k in range(0, n_episodes, 39):
        batch, _ = bio.collect_bio_rollouts(model, tok, act_ids, rules, n_episodes=min(39, n_episodes - k),
                                            max_steps=160, seed_start=seed_start + k * 1000)
        xs.append(batch["x"].cpu())
    return torch.cat(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--niche", default="toxic_mushroom")
    ap.add_argument("--train_blocks", default="all", help="'all' (every parameter) or comma list of block ids")
    ap.add_argument("--rounds", type=int, default=8, help="DAgger rounds after the teacher round")
    ap.add_argument("--teacher_eps", type=int, default=312)
    ap.add_argument("--student_eps", type=int, default=156)
    ap.add_argument("--steps", type=int, default=400, help="optimizer steps per round")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=128)
    ap.add_argument("--test_seed", type=int, default=43_000_000)
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--save", default=None, help="where to save the consolidated base checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    base_model = base_model.cuda().float().eval()
    tck = torch.load(args.teacher, map_location="cpu", weights_only=True)
    teacher = load_model(tck["model"], tck["model_config"])
    student = load_model(base_sd, base_cfg)
    rules = e21.BLIND_NICHES[args.niche]
    act_t = torch.tensor(act_ids, device="cuda")

    for p in student.parameters():
        p.requires_grad_(False)
    if args.train_blocks == "all":
        params = list(student.parameters())
    else:
        params = [p for b in map(int, args.train_blocks.split(",")) for p in student.blocks[b].parameters()]
    for p in params:
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    print(f"[consolidate {args.niche}] teacher={args.teacher} train_blocks={args.train_blocks} "
          f"({n_train / 1e6:.1f}M params)", flush=True)

    t0 = time.time()
    x_buf = collect_frames(teacher, tok, act_ids, rules, args.teacher_eps, 61_000_000 + args.seed * 100_000)
    lp_buf = action_logp(teacher, x_buf, act_t)
    print(f"  round 0: {len(x_buf)} teacher frames", flush=True)
    log = []
    for rnd in range(0, args.rounds + 1):
        if rnd > 0:  # DAgger: the student's own states, labelled by the teacher
            x_new = collect_frames(student, tok, act_ids, rules, args.student_eps,
                                   62_000_000 + args.seed * 100_000 + rnd * 10_000)
            lp_new = action_logp(teacher, x_new, act_t)
            on_policy = agreement(action_logp(student, x_new, act_t), lp_new)
            x_buf, lp_buf = torch.cat([x_buf, x_new]), torch.cat([lp_buf, lp_new])
        else:
            on_policy = agreement(action_logp(student, x_buf, act_t), lp_buf)

        student.train()
        losses = []
        for _ in range(args.steps):
            idx = torch.from_numpy(rng.integers(0, len(x_buf), size=args.bs))
            xb, lt = x_buf[idx].cuda(), lp_buf[idx].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = e21._forward_action_logits(student, xb, act_t)
            ls = F.log_softmax(lo.float(), -1)
            loss = (lt.exp() * (lt - ls)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.item())
        student.eval()
        v = rig.eval_world_suite(student, tok, act_ids, rules, 48, 36_000_000, 0.5)
        row = {"round": rnd, "frames": len(x_buf), "on_policy_before_train": on_policy,
               "train_kl_last50": round(float(np.mean(losses[-50:])), 4),
               "val48_alive": v["alive_rate"], "val48_causes": v["death_causes"]}
        log.append(row)
        print(f"  round {rnd}: frames={len(x_buf)} on-policy(before) {on_policy} train_kl={row['train_kl_last50']} "
              f"| val48 alive={v['alive_rate']:.3f} {v['death_causes']} | {time.time() - t0:.0f}s", flush=True)

    res = {"niche": args.niche, "teacher": args.teacher, "train_blocks": args.train_blocks, "n_train_params": n_train,
           "rounds": log, "test_seed": args.test_seed, "n_test": args.n_test, "test": {}, "tv_vs_base": {}}
    for name, m in (("base", base_model), ("teacher", teacher), ("student", student)):
        t = rig.eval_world_suite(m, tok, act_ids, rules, args.n_test, args.test_seed, 0.5)
        t.pop("alive_vec", None)
        res["test"][name] = t
        res["tv_vs_base"][name] = tv_by_entity(m, base_model, tok, act_ids)
        print(f"  test{args.n_test} {name:8s} alive={t['alive_rate']:.3f} food={t['avg_food']:.1f} "
              f"causes={t['death_causes']} | TV vs base {res['tv_vs_base'][name]}", flush=True)
    res["cruise"] = {"teacher": bio.probe_empty_cruising(teacher, tok, act_ids),
                     "student": bio.probe_empty_cruising(student, tok, act_ids)}
    res["elapsed_s"] = round(time.time() - t0, 1)
    print(f"  cruise {res['cruise']} | {res['elapsed_s']}s", flush=True)

    if args.save:
        sd = {k: t.detach().cpu() for k, t in student.state_dict().items()}
        torch.save({"model": sd, "model_config": base_cfg, "train_config": ck_meta["train_config"]}, args.save)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
