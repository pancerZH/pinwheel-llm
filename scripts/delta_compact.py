"""How compact a fine-tuned skill is in weight space, by what it still does (stage 14a; zero training).

The fine-tuning delta dW = W_ft - W_base is rebuilt in many ways and each rebuilt model is scored on held-out
Othello positions (log P of the teacher's move, greedy exact match and legality, the probability mass on legal
squares) and on language (val bits per byte). Recovery = (score - base) / (fine-tuned - base). The energy spectrum
of dW says little here: Muon's orthogonalized steps make every update full rank (stage 7l), so the question is how
much of dW the skill needs, not how much of dW there is.

  scale     base + alpha * dW
  rank      each block matrix keeps the top r singular directions of its dW (embedding and norm gains keep all
            of theirs); against a random r-dimensional projection of the same dW
  arank     the same, but the best rank r for what dW does to this matrix's inputs on Othello prompts (other
            positions than the scored ones): dW_r = U_r U_r^T dW with U from the SVD of dW C^(1/2), C = E[x x^T],
            which minimizes |(dW - dW_r) x| over those inputs (the covariance weighting of ROME / MEMIT)
  sparse    each block matrix keeps its largest p% entries of |dW|; against a random p%
  where     one layer only / all but one layer; attention only / MLP only; all but one kind of matrix; the
            embedding, the norm gains or the block matrices alone
  seeds     with --ref (the same task, another seed): cosine and top-k subspace overlap of the two dW per matrix
            (random baseline k / n), dW projected on the ref's top-r singular subspaces, and the mean of the two dW

    uv run python scripts/delta_compact.py ckpt/4b-anneal-m2-10b.pt ckpt/10d-othello-canon-120k-s1.pt \
        --ref ckpt/10d-othello-canon-120k-5080.pt --out runs/interp/delta-compact-10d-s1.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from pinwheel.data import TokenData
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.skill import OthelloSet, othello_scores, text_scores
from pinwheel.qa import load_set
from pinwheel.tokenizer import token_byte_lengths

KINDS = {"q": "attn.wq", "k": "attn.wk", "v": "attn.wv", "o": "attn.wo",
         "gate": "mlp.w_gate", "up": "mlp.w_up", "down": "mlp.w_down"}
ATTN = ("attn.", "attn_norm")
MLP = ("mlp.", "mlp_norm")


def state(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    return {k: v.float() for k, v in ck["model"].items()}


def is_matrix(name):
    return name.startswith("blocks.") and name.endswith(".weight") and any(f".{v}." in name for v in KINDS.values())


def layer_of(name):
    return int(name.split(".")[1]) if name.startswith("blocks.") else None


@torch.no_grad()
def input_weighted_svd(model, x, delta, mats, dev, batch_size=250):
    """Per block matrix, the left singular vectors of dW C^(1/2), where C is the second moment of the matrix's inputs
    over every position of the prompts x in the fine-tuned model."""
    mods = dict(model.named_modules())
    cov, hooks = {}, []
    for k in mats:
        name = k.removesuffix(".weight")

        def pre(_m, inp, name=name):
            a = inp[0].reshape(-1, inp[0].size(-1)).float()
            cov[name] = cov.get(name, 0) + a.T @ a
        hooks.append(mods[name].register_forward_pre_hook(pre))
    for i in range(0, len(x), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x[i : i + batch_size].to(dev))
    for h in hooks:
        h.remove()
    out = {}
    for k in mats:
        lam, q = torch.linalg.eigh(cov[k.removesuffix(".weight")].double())
        root = (q * lam.clamp(min=0).sqrt()) @ q.T
        out[k] = torch.linalg.svd((delta[k].double() @ root), full_matrices=False)[0].float()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("ft")
    ap.add_argument("--ref", default="", help="the same task fine-tuned with another seed")
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--text_tokens", type=int, default=262144)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    dev = args.device
    t0 = time.time()

    model, mcfg, tok = load_ckpt(args.ft, dev)
    base, ft = state(args.base, dev), state(args.ft, dev)
    delta = {k: ft[k] - base[k] for k in base}
    mats = [k for k in base if is_matrix(k)]
    n_layer = mcfg.n_layer
    svd = {k: torch.linalg.svd(delta[k], full_matrices=False) for k in mats}
    e_total = sum(delta[k].pow(2).sum().item() for k in mats)

    items = load_set("othello-canon-dev", 2 * args.positions)
    oth = OthelloSet(tok, items[: args.positions])
    asvd = input_weighted_svd(model, OthelloSet(tok, items[args.positions :]).x, delta, mats, dev)
    text = TokenData(args.data_dir)
    token_bytes = token_byte_lengths(tok).to(dev)
    gen = torch.Generator(device=dev).manual_seed(0)

    def build(fn):
        """base + fn(name, dW) for every parameter (fn returns the part of dW to keep)."""
        return {k: base[k] + fn(k, delta[k]) for k in base}

    def rank_r(r):
        def f(k, d):
            if not is_matrix(k):
                return d
            U, S, Vh = svd[k]
            return (U[:, :r] * S[:r]) @ Vh[:r]
        return f

    def arank_r(r):
        return lambda k, d: asvd[k][:, :r] @ (asvd[k][:, :r].T @ d) if is_matrix(k) else d

    def rand_proj(r):
        qs = {k: torch.linalg.qr(torch.randn(delta[k].shape[0], r, device=dev, generator=gen))[0] for k in mats}
        return lambda k, d: qs[k] @ (qs[k].T @ d) if is_matrix(k) else d

    def sparse(p, random=False):
        def f(k, d):
            if not is_matrix(k):
                return d
            n_keep = max(1, int(p / 100 * d.numel()))
            score = torch.rand(d.shape, device=dev, generator=gen) if random else d.abs()
            thr = score.flatten().kthvalue(d.numel() - n_keep + 1).values
            return d * (score >= thr)
        return f

    def keep_if(pred):
        return lambda k, d: d if pred(k) else torch.zeros_like(d)

    conds = [("base", lambda k, d: torch.zeros_like(d)), ("full", lambda k, d: d)]
    conds += [(f"alpha{a}", (lambda a: lambda k, d: a * d)(a)) for a in (0.25, 0.5, 0.75, 1.25)]
    conds += [(f"rank{r}", rank_r(r)) for r in (1, 2, 4, 8, 16, 32, 48, 64, 128, 256)]
    conds += [(f"arank{r}", arank_r(r)) for r in (1, 2, 4, 8, 16, 32, 64, 128, 256)]
    for l in range(n_layer):  # one layer truncated, the rest whole: is it every layer, or the errors adding up?
        for r in (8, 64):
            f = arank_r(r)
            conds.append((f"L{l}_arank{r}", (lambda l, f: lambda k, d: f(k, d) if layer_of(k) == l else d)(l, f)))
    conds += [(f"randproj{r}", rand_proj(r)) for r in (8, 32, 128)]
    conds += [(f"sparse{p}", sparse(p)) for p in (1, 5, 10, 25, 50)]
    conds += [(f"randsparse{p}", sparse(p, random=True)) for p in (10, 25)]
    conds += [("matrices_only", keep_if(is_matrix)),
              ("emb_only", keep_if(lambda k: k == "tok_emb.weight")),
              ("norms_only", keep_if(lambda k: k.endswith("norm.weight"))),
              ("blocks_base_emb_norm", keep_if(lambda k: not k.startswith("blocks.") or k.endswith("norm.weight")))]
    for l in range(n_layer):
        conds.append((f"layer{l}_only", keep_if((lambda l: lambda k: layer_of(k) in (None, l))(l))))
    for l in range(n_layer):
        conds.append((f"drop_layer{l}", keep_if((lambda l: lambda k: layer_of(k) != l)(l))))
    conds += [("attn_only", keep_if(lambda k: layer_of(k) is None or any(s in k for s in ATTN))),
              ("mlp_only", keep_if(lambda k: layer_of(k) is None or any(s in k for s in MLP)))]
    for kind, sub in KINDS.items():
        conds.append((f"drop_{kind}", keep_if((lambda sub: lambda k: f".{sub}." not in k)(sub))))

    seeds = {}
    if args.ref:
        ref = state(args.ref, dev)
        dref = {k: ref[k] - base[k] for k in base}
        svd_ref = {k: torch.linalg.svd(dref[k], full_matrices=False) for k in mats}
        for k in mats:
            a, b = delta[k].flatten(), dref[k].flatten()
            U, _, Vh = svd[k]
            U2, _, Vh2 = svd_ref[k]
            row = {"cos": torch.nn.functional.cosine_similarity(a, b, 0).item()}
            for kk in (16, 64):
                row[f"left{kk}"] = (U[:, :kk].T @ U2[:, :kk]).pow(2).sum().item() / kk
                row[f"right{kk}"] = (Vh[:kk] @ Vh2[:kk].T).pow(2).sum().item() / kk
                row[f"left{kk}_rand"] = kk / U.shape[0]
                row[f"right{kk}_rand"] = kk / Vh.shape[1]
            seeds[k] = row

        def proj_ref(r):
            def f(k, d):
                if not is_matrix(k):
                    return d
                U2, _, Vh2 = svd_ref[k]
                return U2[:, :r] @ (U2[:, :r].T @ d @ Vh2[:r].T) @ Vh2[:r]
            return f

        def proj_rand2(r):
            qs = {k: (torch.linalg.qr(torch.randn(delta[k].shape[0], r, device=dev, generator=gen))[0],
                      torch.linalg.qr(torch.randn(delta[k].shape[1], r, device=dev, generator=gen))[0]) for k in mats}
            return lambda k, d: qs[k][0] @ (qs[k][0].T @ d @ qs[k][1]) @ qs[k][1].T if is_matrix(k) else d

        conds += [(f"projref{r}", proj_ref(r)) for r in (16, 64, 256)]
        conds += [("projrand64", proj_rand2(64)),
                  ("ref_full", lambda k, d: dref[k]),
                  ("mean_ref", lambda k, d: (d + dref[k]) / 2)]

    rows = {}
    for name, fn in conds:
        sd = build(fn)
        energy = sum((sd[k] - base[k]).pow(2).sum().item() for k in mats) / e_total
        model.load_state_dict(sd)
        r = {"energy": energy, **othello_scores(model, oth)["id"],
             **text_scores(model, text, token_bytes, args.text_tokens)}
        rows[name] = r
        print(f"{name:22s} energy {energy:.3f}  logp {r['logp']:7.3f}  em {r['em']:.3f}  legal {r['legal']:.3f}  "
              f"lmass {r['legal_mass']:.3f}  bpb {r['bpb']:.3f}   [{time.time() - t0:.0f}s]", flush=True)

    b, f = rows["base"], rows["full"]
    for r in rows.values():
        for m in ("logp", "em", "legal", "legal_mass", "bpb"):
            r[f"R_{m}"] = (r[m] - b[m]) / (f[m] - b[m]) if f[m] != b[m] else float("nan")

    print("\nrecovery (R = (x - base) / (full - base)); R_bpb is the share of the language damage kept")
    print(f"{'condition':22s} {'energy':>7s} {'R_logp':>7s} {'R_em':>7s} {'R_legal':>7s} {'R_lmass':>7s} {'R_bpb':>7s}")
    for name, r in rows.items():
        print(f"{name:22s} {r['energy']:7.3f} {r['R_logp']:7.3f} {r['R_em']:7.3f} {r['R_legal']:7.3f} "
              f"{r['R_legal_mass']:7.3f} {r['R_bpb']:7.3f}")
    if seeds:
        print("\nseed overlap per matrix kind (mean over layers): cos, top-16/64 left/right overlap (random)")
        for kind, sub in KINDS.items():
            ks = [k for k in mats if f".{sub}." in k]
            m = {c: sum(seeds[k][c] for k in ks) / len(ks) for c in seeds[ks[0]]}
            print(f"  {kind:5s} cos {m['cos']:.3f}  L16 {m['left16']:.3f} ({m['left16_rand']:.3f})  "
                  f"R16 {m['right16']:.3f} ({m['right16_rand']:.3f})  L64 {m['left64']:.3f} ({m['left64_rand']:.3f})  "
                  f"R64 {m['right64']:.3f} ({m['right64_rand']:.3f})")

    spectrum = {k: {"energy_top16": (svd[k][1][:16].pow(2).sum() / svd[k][1].pow(2).sum()).item(),
                    "energy_top64": (svd[k][1][:64].pow(2).sum() / svd[k][1].pow(2).sum()).item(),
                    "norm": svd[k][1].pow(2).sum().sqrt().item()} for k in mats}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "rows": rows, "seeds": seeds, "spectrum": spectrum},
                                         indent=1))
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
