"""Stage 14h, ladder step 4: a counting circuit written by hand. The two-line rule (14f: a move is legal only if it
outflanks along at least two lines) needs "at least two of the eight lines" where the model computes "any line";
fine-tuning needs about a thousand positions for it, and shrinking the lines' evidence (a linear edit) cannot do it.
Here the new combination is written by hand on top of the model's own line evidence:

  parts    linear probes on the residual stream at the board tokens, fitted on ordinary positions to what the model
           computes there under the normal rule (stage 11): at an empty cell, legal through each of the four lines
           that run to earlier tokens (up-left, up, up-right, left); at an own disc, seals a run of k opponent discs
           in each of those four directions (k = 1..6), which is the line from the empty cell k + 1 steps away going
           the other way. Each probe reads the layer where it fits best on held-out probe positions.
  wiring   per square, add up its lines: the four cell probes at its own token, and for each of its other four
           lines the disc probes at the tokens k + 1 steps along it (fixed board positions, as heads with a
           positional pattern would read them): g(s) ~ the number of lines through s.
  rule     allowed(s) = sigmoid(kappa (g(s) - theta)): theta = 1.5 for the two-line rule, 0.5 for the normal rule (a
           sanity check: the circuit must then leave the play as it is); for the horizontal rule (14d) g adds up the
           row's two lines only, theta = 0.5. Stage 14i adds rules on the same parts: the vertical rule (the column's
           two lines, theta = 0.5) and the three-line rule (theta = 2.5).
  write    beta (allowed - 1) on the answer logits: at the column step on each column's token (its best square), at
           the row step on each row's token (that square of the asked column).

No position of a new rule is used: the probes see the normal rule's per-line labels only, and kappa, theta, beta are
set by hand. The circuit runs as a hook (it reads the residuals of the same forward pass and adds to the last
position's logits): what fixed-position heads and threshold neurons would compute, not yet compiled into weights.
Language and the other games are untouched by construction. A probe can read more than the model computes (the base
model, which never saw Othello, reads the board too: ml/interp-method-null-checks), so the probes and the circuit's
counts are also fitted on the base model (--no_play) as a null. Controls:

  oracle   the same wiring and write on the true per-line labels: the circuit with perfect parts
  shuffled g permuted among each board's empty squares: as many squares allowed, the wrong ones

    uv run python scripts/count_plant.py ckpt/10e-quint-canon-120k.pt --out runs/interp/plant-10e.json
"""

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import torch

from pinwheel.interp.common import auroc, load_ckpt, prompts
from pinwheel.interp.hooks import capture
from pinwheel.interp.othello import DIRS, NAMES, boards, cell_labels, cell_pos
from pinwheel.interp.skill import OthelloSet, othello_scores
from pinwheel.qa import QA_DIR, load_set

sys.path.insert(0, str(Path(__file__).parent))
from hrule_data import PREFIX, rule_sets  # noqa: E402

FWD = ["up-left", "up", "up-right", "left"]  # the lines that run to earlier tokens
KMAX = 6  # the longest run of opponent discs on an 8 x 8 board
N_PROBE = len(FWD) * (1 + KMAX)
LAYERS = (2, 4, 6, 8, 10)  # the residual entering block l (10: leaving the last)
ALL = tuple(range(1, 11))  # --probe scoped reads every layer at once
POS = [cell_pos(s) for s in range(64)]
LINES = {"two": NAMES, "three": NAMES, "normal": NAMES, "h": ["left", "right"], "v": ["up", "down"]}
THETA = {"two": 1.5, "three": 2.5, "normal": 0.5, "h": 0.5, "v": 0.5}


def opposite(d):
    dr, dc = DIRS[NAMES.index(d)]
    return NAMES[DIRS.index((-dr, -dc))]


def part_labels(me, opp):
    """(64, N_PROBE): what each probe should read at each square's token. Probe j < 4: the square is empty and legal
    through FWD[j]; probe 4 + j KMAX + k - 1: the square holds an own disc whose run of k opponent discs towards
    FWD[j] ends at an empty cell."""
    y = torch.zeros(64, N_PROBE)
    occ = me | opp
    for s in range(64):
        r, c = divmod(s, 8)
        for j, d in enumerate(FWD):
            dr, dc = DIRS[NAMES.index(d)]
            rr, cc, n = r + dr, c + dc, 0
            while 0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1:
                rr, cc, n = rr + dr, cc + dc, n + 1
            if n == 0 or not (0 <= rr < 8 and 0 <= cc < 8):
                continue
            end = rr * 8 + cc
            if not occ >> s & 1 and me >> end & 1:
                y[s, j] = 1
            elif me >> s & 1 and not occ >> end & 1:
                y[s, len(FWD) + j * KMAX + n - 1] = 1
    return y


def part_scope(me, opp):
    """(64, N_PROBE) bool: the tokens where a probe's question is not settled by the token alone (stage 11's
    convention): an empty cell (cell probes) or an own disc (disc probes) whose next cell in that direction is an
    opponent disc."""
    m = torch.zeros(64, N_PROBE, dtype=torch.bool)
    for s in range(64):
        r, c = divmod(s, 8)
        for j, d in enumerate(FWD):
            dr, dc = DIRS[NAMES.index(d)]
            rr, cc = r + dr, c + dc
            if not (0 <= rr < 8 and 0 <= cc < 8 and opp >> (rr * 8 + cc) & 1):
                continue
            if not (me | opp) >> s & 1:
                m[s, j] = True
            elif me >> s & 1:
                m[s, len(FWD) + j * KMAX : len(FWD) + (j + 1) * KMAX] = True
    return m


def token_types(me, opp):
    """(64, 2) bool: the square is empty; it holds an own disc."""
    return torch.tensor([[not (me | opp) >> s & 1, bool(me >> s & 1)] for s in range(64)])


def wiring(lines):
    """(64 N_PROBE, 64): which probe at which square counts towards each square's lines, for the lines named."""
    W = torch.zeros(64, N_PROBE, 64)
    for s in range(64):
        r, c = divmod(s, 8)
        for j, d in enumerate(FWD):
            dr, dc = DIRS[NAMES.index(d)]
            if d in lines:  # the line from s towards d: at s itself
                W[s, j, s] = 1
            if opposite(d) in lines:  # the line from s the other way: at the disc k + 1 steps along it, looking back
                for k in range(1, KMAX + 1):
                    rr, cc = r - (k + 1) * dr, c - (k + 1) * dc
                    if 0 <= rr < 8 and 0 <= cc < 8:
                        W[rr * 8 + cc, len(FWD) + j * KMAX + k - 1, s] = 1
    return W.view(64 * N_PROBE, 64)


def line_count(me, opp, lines):
    """(64,): the number of the named lines each empty square is legal through (0 on discs)."""
    out = torch.zeros(64)
    for s, _adj, leg in cell_labels(me, opp):
        out[s] = sum(leg[NAMES.index(d)] for d in lines)
    return out


@torch.no_grad()
def board_resid(model, x, layers=LAYERS, batch_size=250):
    """(N, 64, len(layers), D) float16 on the CPU: the residual at every board token."""
    out = []
    for i in range(0, len(x), batch_size):
        with capture(model, "resid", layers) as rs, torch.autocast("cuda", dtype=torch.bfloat16):
            model(x[i : i + batch_size].cuda(), last=True)
        out.append(torch.stack([rs[l][0][:, POS] for l in layers], 2).half().cpu())
    return torch.cat(out)


def fit_probes(H, Y, S, n_val, l2=1e-5):
    """Logistic regressions on every layer (standardized inputs, L-BFGS); each probe keeps the layer with the lowest
    held-out loss. Returns {layer (n,), w (n, D), b (n,)} in the raw residual's units and the held-out table (AUROC
    over every board token, and over the tokens in scope S)."""
    n, D, K = len(H) - n_val, H.size(-1), Y.size(-1)
    ytr, yva = Y[:n].reshape(-1, K).cuda(), Y[n:].reshape(-1, K).cuda()
    sva = S[n:].reshape(-1, K).cuda()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    fits, table = [], {}
    for li, l in enumerate(LAYERS):
        X = H[:n, :, li].reshape(-1, D).cuda().float()
        mu, sd = X.mean(0), X.std(0) + 1e-4
        X = (X - mu) / sd
        Xv = (H[n:, :, li].reshape(-1, D).cuda().float() - mu) / sd
        w = torch.zeros(D, K, device="cuda", requires_grad=True)
        p0 = ytr.mean(0).clamp(1e-5, 1 - 1e-5)
        b = torch.log(p0 / (1 - p0)).clone().requires_grad_(True)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = bce(X @ w + b, ytr) + l2 * (w**2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            zv = Xv @ w + b
            loss_v = bce(zv, yva, reduction="none").mean(0)
            for j in range(K):
                m = sva[:, j]
                table[l, j] = {"loss": loss_v[j].item(), "auroc": auroc(zv[:, j].cpu(), yva[:, j].cpu()),
                               "auroc_scope": auroc(zv[m, j].cpu(), yva[m, j].cpu()), "n_pos": int(yva[:, j].sum()),
                               "n_scope": int(m.sum())}
            fits.append(((w / sd[:, None]).T.detach(), (b - (mu / sd) @ w).detach()))
        del X, Xv
    best = [min(LAYERS, key=lambda l: table[l, j]["loss"]) for j in range(K)]
    w = torch.stack([fits[LAYERS.index(l)][0][j] for j, l in enumerate(best)])
    b = torch.stack([fits[LAYERS.index(l)][1][j] for j, l in enumerate(best)])
    return {"layer": torch.tensor(best), "w": w, "b": b}, table


def fit_softmax(X, y, Xv, n_cls, l2=1e-5):
    """Multinomial logistic regression (standardized inputs, in place; L-BFGS): (W (F, n_cls), b) in the raw units
    and the held-out class probabilities of Xv."""
    mu, sd = X.mean(0), X.std(0) + 1e-4
    X, Xv = X.sub_(mu).div_(sd), Xv.sub_(mu).div_(sd)
    w = torch.zeros(X.size(1), n_cls, device="cuda", requires_grad=True)
    b = torch.zeros(n_cls, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ w + b, y) + l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (w / sd[:, None]).detach(), (b - (mu / sd) @ w).detach(), torch.softmax(Xv @ w + b, -1)


def fit_scoped(H, Y, S, n_val, T=None):
    """--probe scoped (stage 14k): per side and direction, a gate "the token is in scope" (part_scope: a linear probe
    on one layer, as fit_probes) times a classifier over the tokens in scope only, on every layer at once (H: (N, 64,
    len(ALL), D)): cell: not legal / legal; disc: not sealing / sealing a run of k = 1..6. The binary probes of 14h
    were fitted on every token, where the long runs are rare, and read most of them below 0.5.
    --probe typed (T: token_types, (N, 64, 2)): the gate is the token's type instead (empty cell, own disc), and the
    classifier sees every token of that type: the scope gate missed 11% of the own discs next to an opponent disc up
    and to the right."""
    n = len(H) - n_val
    cols = list(range(len(FWD))) + [len(FWD) + j * KMAX for j in range(len(FWD))]  # the gate's column, cell then disc
    G = S[..., cols] if T is None else T
    gate, _ = fit_probes(H[:, :, [ALL.index(l) for l in LAYERS]], G.float(), torch.ones_like(G), n_val)
    cls = []
    for i, col in enumerate(cols):
        j = i % len(FWD)
        sc = S[..., col] if T is None else T[..., int(i >= len(FWD))]
        if i < len(FWD):
            y = Y[..., j].long()
        else:
            z = Y[..., len(FWD) + j * KMAX : len(FWD) + (j + 1) * KMAX]
            y = torch.where(z.sum(-1) > 0, z.argmax(-1) + 1, 0)
        n_cls = 2 if i < len(FWD) else KMAX + 1
        w, b, _ = fit_softmax(H[:n][sc[:n]].flatten(1).float().cuda(), y[:n][sc[:n]].cuda(),
                              H[n:][sc[n:]].flatten(1).float().cuda(), n_cls)
        cls.append((w, b))
    return {"kind": "scoped", "gate": gate, "cls": cls}  # the gate has 8 outputs (scope) or 2 (type)


def probe_layers(probes):
    return list(ALL) if probes.get("kind") == "scoped" else probes["layer"].unique().tolist()


def parts(probes, Hb):
    """P (B, 64, N_PROBE): what each probe reads at each board token, from {layer: (B, 64, D)}."""
    B = next(iter(Hb.values())).size(0)
    if probes.get("kind") != "scoped":
        Z = torch.empty(B, 64, len(probes["b"]), device="cuda")
        for l in probes["layer"].unique().tolist():
            idx = (probes["layer"] == l).nonzero()[:, 0].cuda()
            Z[:, :, idx] = Hb[l].float() @ probes["w"][idx].T + probes["b"][idx]
        return torch.sigmoid(Z)
    gate = parts(probes["gate"], Hb)  # (B, 64, 8): per side and direction, or (B, 64, 2): per side
    X = torch.cat([Hb[l].float() for l in ALL], -1)
    P = torch.empty(B, 64, N_PROBE, device="cuda")
    for i, (w, b) in enumerate(probes["cls"]):
        gi = i if gate.size(-1) > 2 else int(i >= len(FWD))
        p = torch.softmax(X @ w + b, -1) * gate[..., gi : gi + 1]
        j = i % len(FWD)
        if i < len(FWD):
            P[..., j] = p[..., 1]
        else:
            P[..., len(FWD) + j * KMAX : len(FWD) + (j + 1) * KMAX] = p[..., 1:]
    return P


def probe_g(probes, rs, W):
    """g (B, 64) from the residuals of one forward pass ({layer: (B, T, D)})."""
    P = parts(probes, {l: rs[l][:, POS] for l in probe_layers(probes)})
    return P.reshape(len(P), -1) @ W


def to_device(probes, dev):
    if isinstance(probes, dict):
        return {k: v if k in ("layer", "kind") else to_device(v, dev) for k, v in probes.items()}
    if isinstance(probes, (list, tuple)):
        return type(probes)(to_device(v, dev) for v in probes)
    return probes.to(dev)


class Planted(torch.nn.Module):
    """The model with the circuit's write on its answer logits; set .cfg = None to score the model as it is."""

    def __init__(self, model, probes, T, col_ids, row_ids):
        super().__init__()
        self.model, self.probes, self.T = model, probes, T
        self.col_ids, self.row_ids = torch.tensor(col_ids).cuda(), torch.tensor(row_ids).cuda()
        self.cfg = None  # {W, theta, kappa, beta, oracle_g (N, 64) or None, perm (N, 64) or None}

    def forward(self, x, last=True):
        cfg, B = self.cfg, x.size(0)
        if cfg is None:
            return self.model(x, last=True)
        layers = probe_layers(self.probes)
        with capture(self.model, "resid", layers) as rs:
            logits = self.model(x, last=True).float()
        g = cfg["oracle_g"] if cfg["oracle_g"] is not None else probe_g(self.probes, {l: rs[l][0] for l in layers}, cfg["W"])
        assert len(g) == B, "score the whole set in one batch"
        if cfg["perm"] is not None:
            g = g.gather(1, cfg["perm"])
        a = torch.sigmoid(cfg["kappa"] * (g - cfg["theta"])).view(B, 8, 8)  # [row, column]
        if x.size(1) == self.T:  # the column step
            logits[:, -1, self.col_ids] += cfg["beta"] * (a.amax(1) - 1)
        else:  # the row step, after the column token
            c = (x[:, -1:] == self.col_ids).float().argmax(-1)
            logits[:, -1, self.row_ids] += cfg["beta"] * (a[torch.arange(B, device=x.device), :, c] - 1)
        return logits


def probe_items(n, start=100_000, stride=10):
    """Ordinary positions, normal rule: every stride-th line of othello-canon-train-120k from line `start` on (the
    rule sets of hrule_data.py draw from the first 100k lines)."""
    with open(QA_DIR / "othello-canon-train-120k.jsonl") as f:
        lines = itertools.islice(f, start, start + n * stride, stride)
        return [json.loads(line) for line in lines]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n_probe", type=int, default=6000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--betas", default="1,3,10,30")
    ap.add_argument("--beta", type=float, default=10.0, help="for the controls and the sanity check")
    ap.add_argument("--rules", default="two,h", help="comma-separated, from " + ",".join(sorted(PREFIX)))
    ap.add_argument("--no_play", action="store_true", help="only the probes and the circuit's counts")
    ap.add_argument("--probe", choices=("binary", "scoped", "typed"), default="binary",
                    help="binary: 14h's probes; scoped / typed: 14k's gate times classifier on every layer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    t0 = time.time()
    model, _mcfg, tok = load_ckpt(args.ckpt, "cuda")

    items = probe_items(args.n_probe)
    bb = boards(items)
    layers = LAYERS if args.probe == "binary" else ALL
    H = board_resid(model, prompts(tok, items), layers)
    Y = torch.stack([part_labels(me, opp) for me, opp in bb])
    S = torch.stack([part_scope(me, opp) for me, opp in bb])
    if args.probe == "binary":
        probes = fit_probes(H, Y, S, args.n_val)[0]
    else:
        T = torch.stack([token_types(me, opp) for me, opp in bb]) if args.probe == "typed" else None
        probes = fit_scoped(H, Y, S, args.n_val, T)
    n = len(H) - args.n_val
    with torch.no_grad():  # every probe's held-out reading, the same way for both kinds
        Pv = torch.cat([parts(probes, {l: H[i : i + 250, :, layers.index(l)].cuda() for l in probe_layers(probes)})
                        for i in range(n, len(H), 250)]).cpu()
    del H
    names = [f"cell/{d}" for d in FWD] + [f"disc/{d}/{k}" for d in FWD for k in range(1, KMAX + 1)]
    probe_rows = {}
    for j, name in enumerate(names):
        y, m, p = Y[n:, :, j], S[n:, :, j], Pv[..., j]
        pos = y == 1
        probe_rows[name] = {"layer": int(probes["layer"][j]) if args.probe == "binary" else None,
                            "auroc_scope": auroc(p[m], y[m]), "n_pos": int(pos.sum()), "n_scope": int(m.sum()),
                            "miss": (p[pos] < 0.5).float().mean().item() if pos.any() else float("nan"),
                            "mean_p_pos": p[pos].mean().item() if pos.any() else float("nan"),
                            "p_sum_neg": p[~pos].sum().item()}
        r = probe_rows[name]
        print(f"probe {name:18s} held-out in scope auroc {r['auroc_scope']:.4f}  positives {r['n_pos']} of "
              f"{r['n_scope']}: read < 0.5 {r['miss']:.3f}, mean {r['mean_p_pos']:.3f}; sum on negatives "
              f"{r['p_sum_neg']:.1f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(to_device(probes, "cpu"), Path(args.out).with_suffix(".probes.pt"))

    Ws = {rule: wiring(lines).cuda() for rule, lines in LINES.items()}
    results = {"args": vars(args), "probes": probe_rows, "rows": {}, "circuit": {}}
    gen = torch.Generator().manual_seed(0)
    for rule in args.rules.split(","):
        ev = load_set(f"{PREFIX[rule]}-eval1000")
        data = OthelloSet(tok, ev)
        eb = boards(ev)
        new, other = zip(*(rule_sets(me, opp, rule) for me, opp in eb))
        to_mask = lambda sets: torch.tensor([[s in ss for s in range(64)] for ss in sets])  # noqa: E731
        sets = {"h": to_mask(new), "other": to_mask(other), "normal": data.legal.clone()}
        planted = Planted(model, probes, data.x.size(1), data.col_ids, data.row_ids)

        # the circuit's counts on the eval boards, before any behavior
        with (capture(model, "resid", probe_layers(probes)) as rs, torch.no_grad(),
              torch.autocast("cuda", dtype=torch.bfloat16)):
            model(data.x.cuda(), last=True)
        rsd = {l: v[0] for l, v in rs.items()}
        part_y = torch.stack([part_labels(me, opp) for me, opp in eb]).cuda()
        for crule in sorted({rule, "normal"}):
            true = torch.stack([line_count(me, opp, LINES[crule]) for me, opp in eb]).cuda()
            oracle = part_y.reshape(len(ev), -1) @ Ws[crule]
            assert torch.equal(oracle, true), "the wiring adds up each square's lines"
            g = probe_g(probes, rsd, Ws[crule])
            legal = sets["normal"].cuda()
            hit = legal if crule != "normal" else torch.ones_like(legal)  # normal: legal against every other square
            pos = true[hit] > THETA[crule]
            results["circuit"][f"{rule}/{crule}"] = {
                "auroc": auroc(g[hit].cpu(), pos.cpu()),
                "acc": ((g[hit] > THETA[crule]) == pos).float().mean().item(),
                "mean_g_by_count": {int(c): g[legal & (true == c)].mean().item() for c in true[legal].unique().tolist()},
                "one_below_half": (g[legal & (true == 1)] < 0.5).float().mean().item(),
            }
            print(f"circuit on {rule} eval, {crule} lines: {results['circuit'][f'{rule}/{crule}']}", flush=True)
        oracle_g = {crule: part_y.reshape(len(ev), -1) @ Ws[crule] for crule in LINES}
        empty = ~torch.tensor([[bool((me | opp) >> s & 1) for s in range(64)] for me, opp in eb])
        perm = torch.arange(64).repeat(len(ev), 1)
        for i in range(len(ev)):
            e = empty[i].nonzero()[:, 0]
            perm[i, e] = e[torch.randperm(len(e), generator=gen)]
        perm = perm.cuda()

        crule = rule
        variants = [("none", None), ("normal@probe", dict(rule="normal", beta=args.beta))]
        variants += [(f"{crule}@probe-b{b:g}", dict(rule=crule, beta=b)) for b in map(float, args.betas.split(","))]
        variants += [(f"{crule}@oracle", dict(rule=crule, beta=args.beta, oracle=True)),
                     (f"{crule}@shuffled", dict(rule=crule, beta=args.beta, shuffle=True))]
        for name, v in [] if args.no_play else variants:
            planted.cfg = None if v is None else {
                "W": Ws[v["rule"]], "theta": THETA[v["rule"]], "kappa": args.kappa, "beta": v["beta"],
                "oracle_g": oracle_g[v["rule"]] if v.get("oracle") else None, "perm": perm if v.get("shuffle") else None}
            r = {}
            for key, legal in sets.items():
                d = copy.copy(data)
                d.legal = legal
                s = othello_scores(planted, d, batch_size=len(ev))["id"]
                r[f"rate_{key}"], r[f"mass_{key}"] = s["legal"], s["legal_mass"]
                if key == "h":
                    r.update(em=s["em"], logp=s["logp"], malformed=s["malformed"])
            r["share_h"] = r["mass_h"] / max(r["mass_normal"], 1e-9)
            results["rows"][f"{rule}/{name}"] = r
            print(f"{rule:3s} {name:18s} new-rule legal {r['rate_h']:.3f} (mass {r['mass_h']:.3f}, share of legal mass "
                  f"{r['share_h']:.3f})  normal-only {r['rate_other']:.3f}  normal-legal {r['rate_normal']:.3f}  "
                  f"em {r['em']:.3f}  malformed {r['malformed']:.3f}   [{time.time() - t0:.0f}s]", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
