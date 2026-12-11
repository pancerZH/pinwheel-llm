"""Stage 22 gating test: does a firing cost on the grown units remove the anchor trade-off?

Hypothesis (from the locality probes): grown units fire in every situation, so behaviour stays local only
while a global KL anchor holds it in place; loosening the anchor (needed to overturn an innate preference,
e.g. diet_flip) lets the always-on units leak into unrelated behaviour (cruise, predator avoidance).
If firing costs energy, units should stay silent unless pain/pleasure pays for them, and wherever they are
silent the creature is exactly its innate base - an implicit, context-gated anchor.

Arms (same reward/pain engine as evo_22_bio_engine.py, L1 = +16n @ b0 + 16n @ b6, no new heads):
  dual : neutral frames anchored to pi_old (w_parent) + base (w_base); no firing cost  (Gemini step 1)
  fire : neutral frames anchored to pi_old only;             firing cost w_fire on the units' residual write
         (mean over frames and positions of ||new-unit output||_2 at b0 and b6, on every trained frame)

Checkpoints are chosen on val48 (seed 36M) as in evo_22_bio_engine; reported on a fresh test set
(seed 43M, n=128) in the mutated niche AND in the Epoch-0 world (old-skill health, before any pruning).

Usage:
    .venv/bin/python scripts/evo_22_gated.py --arm fire --w_fire 0.01 --seed 0 --out runs/evo22_gated/fire0.01-s0.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import evolution as evo
from pinwheel.data import TokenData
from pinwheel.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evo_19c as e19c  # noqa: E402
import evo_19d_rigorous as rig  # noqa: E402
import evo_21_unified as e21  # noqa: E402
import evo_22_bio_engine as bio  # noqa: E402
import evo_grow as eg  # noqa: E402
import life_attn_step2b_layers as s2b  # noqa: E402

GROWN_BLOCKS = (0, 6)


def train_lineage(rules, base_model, base_sd, base_cfg, tok, act_ids, txt_ref, txt_kl, *, w_parent, w_base, w_fire,
                  seed, fire_reduce="mean", ep0_curve=False, grow="units", full_lr=3e-5, total_episodes=1560, eps_per_iter=39, eval_every=8, n_ff=16, lr=2.5e-3, updates=20, mb=64,
                  w_tail=3.0, w_txt=3.0, gamma=0.72):
    torch.manual_seed(seed)
    d_m, d_ff0 = base_cfg["d_model"], base_cfg["d_ff"]
    params, frozen = [], []
    if grow == "full":  # control: no new units, the same signals train every base parameter directly
        assert w_fire == 0, "firing cost needs grown units"
        cfg_g = dict(base_cfg)
        m = GPT(GPTConfig(**cfg_g)).cuda()
        m.load_state_dict(base_sd)
        m.float()
        params = list(m.parameters())
    else:
        units = [{"block": b, "w_gate": torch.randn(n_ff, d_m) * 0.02, "w_up": torch.randn(n_ff, d_m) * 0.02,
                  "w_down": torch.randn(d_m, n_ff) * 1e-3} for b in GROWN_BLOCKS]
        m, _, cfg_g = e19c.assemble_grown_model(base_sd, base_cfg, [], units)
        for p in m.parameters():
            p.requires_grad_(False)
        for b in GROWN_BLOCKS:
            mlp = m.blocks[b].mlp
            for mod, axis in ((mlp.w_gate, "row"), (mlp.w_up, "row"), (mlp.w_down, "col")):
                mod.weight.data = mod.weight.data.float()
                mod.weight.requires_grad_(True)
                params.append(mod.weight)
                ref = mod.weight.data[:d_ff0].clone() if axis == "row" else mod.weight.data[:, :d_ff0].clone()
                frozen.append((mod.weight, axis, ref))

    # Capture the grown units' hidden activations to price their residual write (the "firing cost").
    cap: dict[int, torch.Tensor] = {}
    if w_fire > 0:
        for b in GROWN_BLOCKS:
            m.blocks[b].mlp.w_down.register_forward_hook(lambda mod, inp, out, b=b: cap.__setitem__(b, inp[0]))

    def fire_cost() -> torch.Tensor:
        tot = 0.0
        for b in GROWN_BLOCKS:
            w_new = m.blocks[b].mlp.w_down.weight[:, d_ff0:]
            write = cap[b][..., d_ff0:].float() @ w_new.T
            norms = write.norm(dim=-1)  # (frames, positions)
            # mean: average over positions (one always-on write at the answer costs 1/T);
            # sum: every position pays for its own firing (total energy per frame)
            tot = tot + (norms.mean() if fire_reduce == "mean" else norms.sum(dim=1).mean())
        return tot

    n_iters = total_episodes // eps_per_iter
    if grow == "full":  # no decay toward zero on pretrained weights; lr ~ 1/10 of the base's pretraining peak
        opt = torch.optim.AdamW(params, lr=full_lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters * updates, eta_min=full_lr * 0.1)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters * updates, eta_min=2e-4)
    act_t = torch.tensor(act_ids, device="cuda")
    rng = np.random.default_rng(seed + 100)
    bufs = {k: deque(maxlen=2500) for k in ("pain", "pleasure", "neutral")}
    T_txt, n_txt = txt_ref[0][0].size(1), len(txt_ref[0][0])
    curve, best = [], None

    def fwd(xb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = e21._forward_action_logits(m, xb, act_t)
        return lo.float(), (fire_cost() if w_fire > 0 else torch.zeros((), device="cuda"))

    def sample(name, k):
        buf = bufs[name]
        if not buf:
            return None
        idx = rng.integers(0, len(buf), size=min(k, len(buf)))
        cols = list(zip(*[buf[i] for i in idx]))
        return (torch.stack(cols[0]).cuda(), torch.tensor(cols[1], device="cuda"),
                torch.tensor(cols[2], dtype=torch.float32, device="cuda"),
                torch.stack(cols[3]).cuda(), torch.stack(cols[4]).cuda())

    for it in range(1, n_iters + 1):
        batch, stats = bio.collect_bio_rollouts(m, tok, act_ids, rules, n_episodes=eps_per_iter, max_steps=160,
                                                gamma=gamma, seed_start=51_000_000 + seed * 100_000 + it * 1000)
        m.eval()
        olp, blp = [], []
        with torch.no_grad():
            for k in range(0, len(batch["x"]), 256):
                xk = batch["x"][k:k + 256].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    olp.append(F.log_softmax(e21._forward_action_logits(m, xk, act_t).float(), -1).cpu())
                    blp.append(F.log_softmax(e21._forward_action_logits(base_model, xk, act_t).float(), -1).cpu())
        olp, blp = torch.cat(olp), torch.cat(blp)
        for i in range(len(batch["x"])):
            g = float(batch["ret"][i])
            item = (batch["x"][i], int(batch["act"][i]), g, olp[i], blp[i])
            if g <= -1.5:
                bufs["pain"].append(item)
            elif g >= 0.34:
                bufs["pleasure"].append(item)
            elif abs(g) < 0.05:
                bufs["neutral"].append(item)

        m.train()
        for _ in range(updates):
            opt.zero_grad()
            loss = torch.zeros((), device="cuda")
            fires, tail_x = [], None
            s = sample("pain", mb)
            if s is not None:  # acute pain: -log(1 - pi(a)) in log space
                xb, ab, gb, _, _ = s
                tail_x = xb
                lo, fc = fwd(xb)
                fires.append(fc)
                mask = F.one_hot(ab, lo.size(-1)).bool()
                nl1mp = (torch.logsumexp(lo, -1) - torch.logsumexp(lo.masked_fill(mask, -1e4), -1)).clamp(0, 12)
                loss = loss + ((-gb).clamp(max=5) / 5 * nl1mp).mean()
            s = sample("pleasure", mb // 2)
            if s is not None:  # pleasure: LTP on the rewarded action + gentle parent trust region
                xb, ab, gb, ol, _ = s
                tail_x = xb if tail_x is None else tail_x
                lo, fc = fwd(xb)
                fires.append(fc)
                lp = F.log_softmax(lo, -1)
                loss = loss - (gb.clamp(max=2) / 2 * lp[torch.arange(len(ab), device="cuda"), ab]).mean()
                loss = loss + 0.10 * w_parent * (lp.exp() * (lp - ol)).sum(-1).mean()
            s = sample("neutral", mb // 2)
            if s is not None:  # neutral: parent trust region (+ base spring in the dual arm)
                xb, _, _, ol, bl = s
                lo, fc = fwd(xb)
                fires.append(fc)
                lp = F.log_softmax(lo, -1)
                p = lp.exp()
                loss = loss + w_parent * (p * (lp - ol)).sum(-1).mean() + w_base * (p * (lp - bl)).sum(-1).mean()
            if w_fire > 0 and fires:
                loss = loss + w_fire * torch.stack(fires).mean()
            if tail_x is not None and w_tail > 0:  # same framing/proprioception silence on b0 as evo_22_bio_engine
                xm = tail_x[:32]
                pf, T = m.prefix_lengths(xm), xm.size(1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h_in = m.tok_emb(xm)
                    with torch.no_grad():
                        h_ref = base_model.blocks[0](h_in, m.cos[:T], m.sin[:T], None, pf).float()
                    diff = m.blocks[0](h_in, m.cos[:T], m.sin[:T], None, pf).float() - h_ref
                loss = loss + w_tail * (diff[:, :5].pow(2).mean() + diff[:, -12:].pow(2).mean())
            if w_txt > 0:
                itx = rng.integers(0, n_txt, size=2)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lt = sum((m.blocks[b](txt_ref[b][0][itx].cuda(), m.cos[:T_txt], m.sin[:T_txt], None, None).float()
                              - txt_ref[b][1][itx].cuda().float()).pow(2).mean() for b in GROWN_BLOCKS)
                loss = loss + w_txt * lt
            loss.backward()
            for w_p, axis, _ in frozen:
                if axis == "row":
                    w_p.grad[:d_ff0] = 0
                else:
                    w_p.grad[:, :d_ff0] = 0
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for w_p, axis, ref in frozen:
                    if axis == "row":
                        w_p[:d_ff0] = ref
                    else:
                        w_p[:, :d_ff0] = ref

        if it % eval_every == 0 or it == n_iters:
            m.eval()
            v = rig.eval_world_suite(m, tok, act_ids, rules, 48, 36_000_000, 0.5)
            cr = bio.probe_empty_cruising(m, tok, act_ids)
            score = v["alive_rate"] + 0.005 * v["avg_food"]
            row = {"episodes": it * eps_per_iter, "val48_alive": v["alive_rate"], "val48_food": v["avg_food"],
                   "val48_causes": v["death_causes"], "cruise": cr}
            if ep0_curve:  # old-skill health on Epoch-0 validation worlds (same val seeds, never the test set)
                v0 = rig.eval_world_suite(m, tok, act_ids, evo.EPOCH0_RULES, 48, 36_000_000, 0.5)
                row.update(ep0_val48_alive=v0["alive_rate"], ep0_val48_causes=v0["death_causes"])
            curve.append(row)
            print(f"    ep={it * eps_per_iter:5d} val48 alive={v['alive_rate']:.3f} food={v['avg_food']:.1f} "
                  f"causes={v['death_causes']} cruise={cr:.3f}"
                  + (f" | ep0 val48={row['ep0_val48_alive']:.3f} {row['ep0_val48_causes']}" if ep0_curve else ""),
                  flush=True)
            if best is None or score >= best[0]:
                best = (score, it * eps_per_iter, {k: t.detach().cpu().to(base_sd[k].dtype).clone()
                                                    for k, t in m.state_dict().items()})
    del m
    if grow == "units":
        for k, v_base in base_sd.items():
            assert torch.equal(best[2][k][tuple(slice(0, s) for s in v_base.shape)], v_base), k
    return best[1], best[2], cfg_g, curve


@torch.no_grad()
def selectivity(model, base_model, tok, act_ids, d_ff0, n=240, seed=0):
    """New-unit write at the entity's own token (b0) and at the answer position (b6) for one-entity views."""
    rng = np.random.default_rng(seed)
    C = evo.VIEW_RADIUS
    cells = []
    while len(cells) < n:
        r, c = (int(x) for x in rng.integers(0, 9, 2))
        if (r, c) != (C, C):
            cells.append((r, c))
    heads = [evo.HEADINGS[int(rng.integers(0, 4))] for _ in cells]
    pos = torch.tensor([5 + 10 * r + c for r, c in cells], device="cuda")
    act_t = torch.tensor(act_ids, device="cuda")
    cap: dict[int, torch.Tensor] = {}
    hooks = [model.blocks[b].mlp.w_down.register_forward_hook(lambda mod, i, o, b=b: cap.__setitem__(b, i[0].float()))
             for b in GROWN_BLOCKS]
    out = {}
    for name, ent in (("empty", None), ("wall", evo.WALL), ("spike", evo.SPIKE), ("predator", evo.PREDATOR),
                      ("food", evo.FOOD), ("mushroom", evo.MUSHROOM)):
        views = []
        for r, c in cells:
            g = np.full((9, 9), evo.EMPTY, dtype="<U1")
            if ent is not None:
                g[r, c] = ent
            views.append(g)
        x = eg.encode_views(tok, views, heads).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lm = F.log_softmax(e21._forward_action_logits(model, x, act_t).float(), -1)
            lb = F.log_softmax(e21._forward_action_logits(base_model, x, act_t).float(), -1)
        w0 = model.blocks[0].mlp.w_down.weight.float()[:, d_ff0:]
        w6 = model.blocks[6].mlp.w_down.weight.float()[:, d_ff0:]
        b0 = (cap[0][..., d_ff0:] @ w0.T)[torch.arange(n), pos].norm(dim=-1).mean()
        b6 = (cap[6][..., d_ff0:] @ w6.T)[:, -1].norm(dim=-1).mean()
        tv = 0.5 * (lm.exp() - lb.exp()).abs().sum(-1).mean()  # total-variation shift vs base
        out[name] = {"b0_at_entity": round(float(b0), 3), "b6_at_answer": round(float(b6), 3),
                     "tv_vs_base": round(float(tv), 4)}
    for h in hooks:
        h.remove()
    return out


def combine_niches(name: str) -> evo.WorldRules:
    """'toxic_mushroom+fast_wolf' -> one world where every listed mutation holds (later names win on conflicts)."""
    names = name.split("+")
    rules = e21.BLIND_NICHES[names[0]]
    for n in names[1:]:
        r = e21.BLIND_NICHES[n]
        rules = replace(rules, **{f.name: getattr(r, f.name) for f in fields(r)
                                  if getattr(r, f.name) != getattr(evo.EPOCH0_RULES, f.name)})
    return rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("dual", "fire"), required=True)
    ap.add_argument("--w_parent", type=float, default=0.20)
    ap.add_argument("--w_base", type=float, default=None, help="default: 0.03 for dual, 0 for fire")
    ap.add_argument("--w_fire", type=float, default=0.0)
    ap.add_argument("--fire_reduce", choices=("mean", "sum"), default="mean")
    ap.add_argument("--ep0_curve", action="store_true", help="also track Epoch-0 val48 survival at every eval")
    ap.add_argument("--grow", choices=("units", "full"), default="units",
                    help="units: +16n @ b0/b6 on a frozen base; full: no new units, train every base parameter")
    ap.add_argument("--full_lr", type=float, default=3e-5)
    ap.add_argument("--w_txt", type=float, default=3.0, help="English silence on b0/b6 (0 = off)")
    ap.add_argument("--w_tail", type=float, default=3.0, help="b0 framing-token silence (0 = off)")
    ap.add_argument("--save_dir", default=None, help="save each niche's val-selected model here")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--niches", default="toxic_mushroom,diet_flip")
    ap.add_argument("--total_episodes", type=int, default=1560)
    ap.add_argument("--n_test", type=int, default=128)
    ap.add_argument("--test_seed", type=int, default=43_000_000)
    ap.add_argument("--ckpt", default="ckpt/19a-evo-v3-bidir-500k-replay.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    w_base = args.w_base if args.w_base is not None else (0.03 if args.arm == "dual" else 0.0)
    w_fire = args.w_fire if args.arm == "fire" else 0.0

    base_model, base_sd, base_cfg, tok, act_ids, ck_meta = eg.load_base_checkpoint(args.ckpt)
    txt_pool = TokenData("data/tok8192/anneal-m2").sequential_batch(64, 1024, 0, "cpu")[0].cuda()
    txt_kl = TokenData("data/tok8192/anneal-m2").sequential_batch(4, 1024, 131072, "cpu")[0].cuda()
    txt_ref = e21._precompute_txt_block_ref(base_model, txt_pool, blocks=GROWN_BLOCKS)
    report = {"arm": args.arm, "grow": args.grow, "full_lr": args.full_lr, "w_txt": args.w_txt, "w_tail": args.w_tail,
              "ckpt": args.ckpt, "w_parent": args.w_parent, "w_base": w_base, "w_fire": w_fire,
              "fire_reduce": args.fire_reduce, "seed": args.seed,
              "test_seed": args.test_seed, "n_test": args.n_test, "niches": {}}
    t0 = time.time()
    for idx, niche in enumerate(n.strip() for n in args.niches.split(",") if n.strip()):
        rules = combine_niches(niche)
        print(f"[gated {args.arm} w_fire={w_fire}/{args.fire_reduce} w_base={w_base} seed={args.seed}] {niche}", flush=True)
        ep, sd, cfg, curve = train_lineage(rules, base_model, base_sd, base_cfg, tok, act_ids, txt_ref, txt_kl,
                                           w_parent=args.w_parent, w_base=w_base, w_fire=w_fire,
                                           fire_reduce=args.fire_reduce, ep0_curve=args.ep0_curve, grow=args.grow,
                                           full_lr=args.full_lr, w_txt=args.w_txt, w_tail=args.w_tail, seed=args.seed * 1000 + idx * 100 + 1, total_episodes=args.total_episodes)
        m = GPT(GPTConfig(**cfg)).cuda().eval()
        m.load_state_dict(sd)
        test = rig.eval_world_suite(m, tok, act_ids, rules, args.n_test, args.test_seed, 0.5)
        ep0 = rig.eval_world_suite(m, tok, act_ids, evo.EPOCH0_RULES, args.n_test, args.test_seed, 0.5)
        sel = selectivity(m, base_model, tok, act_ids, base_cfg["d_ff"])
        res = {"val_selected_ep": ep, "test": test, "epoch0": ep0, "cruise": bio.probe_empty_cruising(m, tok, act_ids),
               "quick_text_kl": round(s2b.quick_text_kl(base_model, m, txt_kl), 6), "selectivity": sel,
               "val_curve": curve}
        print(f"  -> test{args.n_test} alive={test['alive_rate']:.3f} causes={test['death_causes']} | "
              f"epoch0 alive={ep0['alive_rate']:.3f} causes={ep0['death_causes']} | cruise={res['cruise']:.3f} "
              f"| ep={ep}", flush=True)
        for k, v in sel.items():
            print(f"     {k:9s} b0@entity={v['b0_at_entity']:7.2f} b6@answer={v['b6_at_answer']:7.2f} "
                  f"TV(base)={v['tv_vs_base']:.3f}", flush=True)
        report["niches"][niche] = res
        if args.save_dir:
            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
            torch.save({"model": sd, "model_config": cfg, "train_config": ck_meta["train_config"]},
                       Path(args.save_dir) / f"{niche}-s{args.seed}.pt")
        del m
    report["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
