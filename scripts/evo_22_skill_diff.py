"""What did a consolidated skill add or remove, and can it be computed instead of learned?

Compares a consolidated student (base-sized net that learned toxic_mushroom by RL + distillation) with the
innate base on three levels, and tests zero-sample "relabel" edits that copy one entity's input embedding onto
another (both niches only re-assign existing consequences: a toxic mushroom kills exactly like a spike; in
diet_flip food kills like a spike and mushrooms feed like food).

  1. behaviour atlas: one entity on an empty 9x9 view, every non-centre cell x 4 headings; TV vs base by
     Manhattan distance from the creature, and P(step onto the entity) from the 4 adjacent cells
  2. representation: at every layer, does the student's state for '&' move toward the base's state for
     another entity (spike, wall, predator, food, empty)? cos and fraction of the way, at the entity token
     and at the answer position
  3. survival on the fresh test worlds (seed 43M, n=128, as every other stage-22 test) for base, student and
     the relabel edits, in toxic_mushroom and diet_flip

Usage:
    .venv/bin/python scripts/evo_22_skill_diff.py --student runs/evo22_consolidate/toxic-all.pt \
        --out runs/evo22_consolidate/skill-diff-toxic.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19d_rigorous as rig  # noqa: E402
import evo_21_unified as e21  # noqa: E402
import evo_grow as eg  # noqa: E402

C = evo.VIEW_RADIUS
ENTITIES = {"food": evo.FOOD, "mushroom": evo.MUSHROOM, "spike": evo.SPIKE, "wall": evo.WALL,
            "predator": evo.PREDATOR}
STEP_INTO = {(C - 1, C): 0, (C + 1, C): 1, (C, C - 1): 2, (C, C + 1): 3}  # cell -> action index (U, D, L, R)


def one_entity_views(tok, ent, cells, heads):
    views = []
    for r, c in cells:
        g = np.full((9, 9), evo.EMPTY, dtype="<U1")
        if ent is not None:
            g[r, c] = ent
        views.append(g)
    return eg.encode_views(tok, views, heads)


@torch.no_grad()
def probs(model, x, act_t, bs=512):
    out = []
    for k in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(F.softmax(e21._forward_action_logits(model, x[k:k + bs].cuda(), act_t).float(), -1).cpu())
    return torch.cat(out)


@torch.no_grad()
def states(model, x, pos):
    """Residual stream at (entity token, answer token) after the embedding and after every block."""
    x = x.cuda()
    pf, T = model.prefix_lengths(x), x.size(1)
    idx = torch.arange(len(x), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.tok_emb(x)
        out = [(h[idx, pos].float(), h[:, -1].float())]
        for b_i, blk in enumerate(model.blocks):
            h = blk(h, model.cos[:T], model.sin[:T], None, pf if b_i < model.cfg.bidir_until else None)
            out.append((h[idx, pos].float(), h[:, -1].float()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--n_test", type=int, default=128)
    ap.add_argument("--test_seed", type=int, default=43_000_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _, base_sd, base_cfg, tok, act_ids, _ = eg.load_base_checkpoint(args.ckpt)
    act_t = torch.tensor(act_ids, device="cuda")

    def build(sd):
        m = GPT(GPTConfig(**base_cfg)).cuda()
        m.load_state_dict(sd)
        return m.float().eval()

    # token id of each entity symbol, read off an encoded view (cell (0, 0) sits at token position 5)
    tid = {name: int(one_entity_views(tok, ent, [(0, 0)], ["U"])[0, 5]) for name, ent in ENTITIES.items()}
    assert len(set(tid.values())) == len(tid), tid

    def relabel(pairs):
        sd = {k: v.clone() for k, v in base_sd.items()}
        for dst, src in pairs:  # input embedding of dst := base embedding of src (only inputs: actions are U/D/L/R/S)
            sd["tok_emb.weight"][tid[dst]] = base_sd["tok_emb.weight"][tid[src]]
        return build(sd)

    models = {
        "base": build(base_sd),
        "student": build(torch.load(args.student, map_location="cpu", weights_only=True)["model"]),
        "mushroom=spike": relabel([("mushroom", "spike")]),
        "mushroom=wall": relabel([("mushroom", "wall")]),
        "diet:mushroom=food,food=spike": relabel([("mushroom", "food"), ("food", "spike")]),
        "diet:mushroom=food,food=wall": relabel([("mushroom", "food"), ("food", "wall")]),
    }
    report = {"student": args.student, "token_ids": tid, "atlas": {}, "representation": {}, "survival": {}}

    # 1. behaviour atlas
    cells = [(r, c) for r in range(9) for c in range(9) if (r, c) != (C, C)]
    cells4 = [rc for rc in cells for _ in range(4)]
    heads4 = [h for _ in cells for h in evo.HEADINGS]
    dist = np.array([abs(r - C) + abs(c - C) for r, c in cells4])
    rings = {"d1": dist == 1, "d2": dist == 2, "d3+": dist >= 3}
    for name, ent in ENTITIES.items():
        x = one_entity_views(tok, ent, cells4, heads4)
        p = {k: probs(m, x, act_t) for k, m in models.items()}
        row = {}
        for k in models:
            tv = 0.5 * (p[k] - p["base"]).abs().sum(-1).numpy()
            tv_s = 0.5 * (p[k] - p["student"]).abs().sum(-1).numpy()
            step = [float(p[k][i, STEP_INTO[rc]]) for i, rc in enumerate(cells4) if rc in STEP_INTO]
            row[k] = {**{f"tv_base_{rn}": round(float(tv[mask].mean()), 4) for rn, mask in rings.items()},
                      "tv_student_all": round(float(tv_s.mean()), 4), "p_step_onto": round(float(np.mean(step)), 4)}
        report["atlas"][name] = row
        print(f"[atlas] {name}", flush=True)
        for k, v in row.items():
            print(f"   {k:32s} {v}", flush=True)

    # 2. representation: does the student's '&' move toward the base's state for another entity?
    rng = np.random.default_rng(0)
    cs = [cells[i] for i in rng.integers(0, len(cells), 240)]
    hs = [evo.HEADINGS[int(i)] for i in rng.integers(0, 4, 240)]
    pos = torch.tensor([5 + 10 * r + c for r, c in cs], device="cuda")
    st = {(mk, en): states(models[mk], one_entity_views(tok, ENTITIES.get(en), cs, hs), pos)
          for mk in ("base", "student") for en in ("mushroom", "spike", "wall", "predator", "food", "empty")}
    for where, wi in (("entity_token", 0), ("answer", 1)):
        rep = {}
        for layer in range(len(st[("base", "mushroom")])):
            hb, hs_ = st[("base", "mushroom")][layer][wi], st[("student", "mushroom")][layer][wi]
            shift = hs_ - hb
            rep[layer] = {"shift_norm_rel": round(float(shift.norm(dim=-1).mean() / hb.norm(dim=-1).mean()), 4)}
            for tgt in ("spike", "wall", "predator", "food", "empty"):
                d = st[("base", tgt)][layer][wi] - hb
                cos = F.cosine_similarity(shift, d, dim=-1).mean()
                frac = ((shift * d).sum(-1) / d.pow(2).sum(-1).clamp_min(1e-6)).mean()
                rep[layer][tgt] = {"cos": round(float(cos), 3), "frac": round(float(frac), 3)}
        report["representation"][where] = rep
        print(f"[representation @ {where}] layer: rel shift | cos/frac toward base spike, wall, predator, food, empty",
              flush=True)
        for layer, v in rep.items():
            print(f"   L{layer - 1:<2d} {v['shift_norm_rel']:.3f} | " + "  ".join(
                f"{t} {v[t]['cos']:+.2f}/{v[t]['frac']:+.2f}" for t in ("spike", "wall", "predator", "food", "empty")),
                flush=True)

    # 3. survival on the fresh test worlds
    for niche in ("toxic_mushroom", "diet_flip"):
        rules = e21.BLIND_NICHES[niche]
        report["survival"][niche] = {}
        for k, m in models.items():
            if niche == "toxic_mushroom" and k.startswith("diet:") or niche == "diet_flip" and k.startswith("mushroom="):
                continue
            r = rig.eval_world_suite(m, tok, act_ids, rules, args.n_test, args.test_seed, 0.5)
            r.pop("alive_vec", None)
            report["survival"][niche][k] = r
            print(f"[{niche}] {k:32s} alive={r['alive_rate']:.3f} food={r['avg_food']:.1f} {r['death_causes']}",
                  flush=True)

    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
