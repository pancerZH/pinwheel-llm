"""Can the creature find the analogy itself, from a handful of painful or pleasant experiences?

The relabel edits of evo_22_skill_diff.py (mushroom := spike, ...) were chosen by hand. Here the innate base
lives E episodes in the mutated niche and notes what it felt: pain (a trauma death) or pleasure (it ate).
The "culprit" is the symbol in the cell it had just stepped onto, read off its own view. For every culprit,
each known symbol X (and "keep as is") is tried as an analogy, by giving the culprit X's input embedding:

    pain    : score = mean pi_X(fatal action)  on the culprit's pain frames      (want low)
    pleasure: score = 1 - mean pi_X(eat action) on the culprit's pleasure frames (want low)
    both    : + mean TV(pi_X, pi_base) on the culprit's neutral frames (culprit in view, nothing felt)

The lowest score wins (no weights to tune: both terms are probabilities). No death-cause labels, rules or
rewards beyond pain/pleasure are used. The chosen edit is then tested on the fresh test worlds (43M x 128).
Several independent lives (draws) per budget E show how many episodes the analogy needs.

Usage:
    .venv/bin/python scripts/evo_22_analogy.py --niche toxic_mushroom --out runs/evo22_analogy/toxic.json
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
SYMBOLS = [s for s in evo.ALPHABET if s != evo.FOG]


@torch.no_grad()
def action_probs(model, x, act_t, bs=512):
    out = []
    for k in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(F.softmax(e21._forward_action_logits(model, x[k:k + bs].cuda(), act_t).float(), -1).cpu())
    return torch.cat(out) if out else torch.zeros(0, len(act_t))


@torch.no_grad()
def live(model, tok, act_ids, rules, n_eps, seed, max_steps=160):
    """Base rollouts (hunger temperature as in the stage-22 engine); returns felt events and every frame."""
    act_t = torch.tensor(act_ids, device="cuda")
    rng = np.random.default_rng(seed)
    worlds = [evo.random_world(np.random.default_rng(seed + i), rules) for i in range(n_eps)]
    frames, events = [], []  # events: (frame index, action index, culprit symbol, "pain" | "pleasure")
    alive = list(range(n_eps))
    for _ in range(max_steps):
        if not alive:
            break
        views = [worlds[i].observe() for i in alive]
        x = eg.encode_views(tok, views, [worlds[i].heading for i in alive])
        temps = torch.tensor([0.70 + 0.65 * max(0.0, 1 - worlds[i].energy / rules.max_energy) for i in alive])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = e21._forward_action_logits(model, x.cuda(), act_t).float().cpu()
        p = F.softmax(lo / temps[:, None], -1).numpy()
        nxt = []
        for j, i in enumerate(alive):
            a = int(rng.choice(len(evo.ACTIONS), p=p[j] / p[j].sum()))
            dr, dc = evo.ACTION_DELTAS[evo.ACTIONS[a]]
            culprit = str(views[j][C + dr, C + dc])
            info = worlds[i].step(evo.ACTIONS[a])
            frames.append(x[j])
            if not info["alive"] and info["death_cause"] != "starve":
                events.append((len(frames) - 1, a, culprit, "pain"))
            elif info["alive"] and info["ate"]:
                events.append((len(frames) - 1, a, culprit, "pleasure"))
            if info["alive"]:
                nxt.append(i)
        alive = nxt
    return torch.stack(frames), events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niche", default="toxic_mushroom")
    ap.add_argument("--budgets", default="1,2,4,8")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n_test", type=int, default=128)
    ap.add_argument("--test_seed", type=int, default=43_000_000)
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _, base_sd, base_cfg, tok, act_ids, _ = eg.load_base_checkpoint(args.ckpt)
    rules = e21.BLIND_NICHES[args.niche]
    act_t = torch.tensor(act_ids, device="cuda")
    model = GPT(GPTConfig(**base_cfg)).cuda().float().eval()
    model.load_state_dict(base_sd)
    emb = model.tok_emb.weight
    emb0 = emb.detach().clone()
    probe = eg.encode_views(tok, [np.full((9, 9), s, dtype="<U1") for s in SYMBOLS], ["U"] * len(SYMBOLS))
    tid = {s: int(probe[i, 5]) for i, s in enumerate(SYMBOLS)}
    assert len(set(tid.values())) == len(tid), tid
    grid = torch.tensor([5 + 10 * r + c for r in range(9) for c in range(9)])

    def set_edit(edit: dict):
        with torch.no_grad():
            emb.copy_(emb0)
            for dst, src in edit.items():
                emb[tid[dst]] = emb0[tid[src]]

    report = {"niche": args.niche, "lives": [], "survival": {}}
    for E in map(int, args.budgets.split(",")):
        for d in range(args.draws):
            set_edit({})
            frames, events = live(model, tok, act_ids, rules, E, 71_000_000 + E * 10_000 + d * 1000)
            p_base = action_probs(model, frames, act_t)
            edit, decisions = {}, {}
            for culprit in sorted({e[2] for e in events}):
                evs = [e for e in events if e[2] == culprit]
                felt = {e[0] for e in evs}
                in_view = (frames[:, grid] == tid[culprit]).any(1).tolist()
                neutral = [i for i in range(len(frames)) if in_view[i] and i not in felt]
                scores = {}
                for cand in ["keep"] + [s for s in SYMBOLS if s != culprit]:
                    set_edit({} if cand == "keep" else {culprit: cand})
                    pe = action_probs(model, frames[[e[0] for e in evs]], act_t)
                    pa = pe[torch.arange(len(evs)), torch.tensor([e[1] for e in evs])]
                    felt_term = sum(float(pa[k]) if e[3] == "pain" else 1 - float(pa[k]) for k, e in enumerate(evs))
                    tv = 0.0
                    if neutral:
                        pn = action_probs(model, frames[neutral], act_t)
                        tv = float(0.5 * (pn - p_base[neutral]).abs().sum(-1).mean())
                    scores[cand] = round(felt_term / len(evs) + tv, 4)
                best = min(scores, key=scores.get)
                decisions[culprit] = {"n_pain": sum(e[3] == "pain" for e in evs),
                                      "n_pleasure": sum(e[3] == "pleasure" for e in evs),
                                      "n_neutral": len(neutral), "choice": best, "scores": scores}
                if best != "keep":
                    edit[culprit] = best
            key = ",".join(f"{k}={v}" for k, v in sorted(edit.items())) or "none"
            report["lives"].append({"episodes": E, "draw": d, "n_frames": len(frames), "edit": key,
                                    "decisions": decisions})
            print(f"E={E} draw={d}: frames={len(frames)} edit [{key}] | " + "; ".join(
                f"{c}: pain {v['n_pain']} pleas {v['n_pleasure']} neut {v['n_neutral']} -> {v['choice']}"
                for c, v in decisions.items()), flush=True)
            if key not in report["survival"]:
                set_edit(edit)
                r = rig.eval_world_suite(model, tok, act_ids, rules, args.n_test, args.test_seed, 0.5)
                r.pop("alive_vec", None)
                report["survival"][key] = r
                print(f"   test{args.n_test} [{key}] alive={r['alive_rate']:.3f} {r['death_causes']}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
