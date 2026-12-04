"""Linear probes and probe-direction interventions on Othello (Nanda, Lee & Wattenberg 2023, on pinwheel's text board).

Our model reads the board as 64 cell tokens (X = side to move, O = opponent, + = empty) and answers a square. At the
answer position (the last prompt token, where the move is decided) and in the residual stream entering every layer,
linear probes read (a) each square's state, empty / mine / theirs, and (b) whether each square is a legal move:
does the model gather a board and its legal moves where it decides? Baselines: the majority class per square,
the same probes on a randomly initialized model and on control checkpoints (e.g. the base model that never saw
Othello).

Intervention (their Sec. 4): at the answer position, add alpha times each layer's legal-move probe direction to the
residual stream of the layers from --steer_from on, to make the model's top move look illegal, or an illegal empty
square look legal, and measure the change in the model's log-probability of that square (col then row: 9 forward
passes give all 64), next to random directions of the same size, and the change at another empty square chosen at
random (a direction that only shifts probability around would move both alike). alpha is in units of the stream's
RMS norm.

Unlike Othello-GPT, which sees only moves, our model is given the board as text: a probe can read the board state
because the input spells it out. The base model that never saw Othello (--controls) tells reading apart from
learning: it has the same input. Legality likewise: a linear probe on the board itself (one-hot cells) gets legal F1
0.78 and the rule "empty and next to an opponent disc" 0.70, more than probes at the answer position of 10e or of
the base model (about 0.65), so those baselines are printed too.

    uv run --group interp python scripts/othello_probe.py ckpt/10b-quint-canon.pt --controls ckpt/4b-anneal-m2-10b.pt
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch

from capacity_map import load_ckpt
from pinwheel.model import GPT
from pinwheel.othello import legal_moves
from pinwheel.patching import Patcher, Run
from pinwheel.probe import accuracy, f1, majority, train_probe
from pinwheel.qa import QA_DIR
from pinwheel.sft import encode

COLS, ROWS = "abcdefgh", "12345678"


def game_id(item):
    return item["id"].split("-", 1)[0]


def spread_sample(groups, n, rng):
    """Take one random position per game before taking a second position from any game."""
    active = list(groups)
    for rows in active:
        rng.shuffle(rows)
    chosen = []
    while active and len(chosen) < n:
        rng.shuffle(active)
        chosen.extend(rows.pop() for rows in active[:n - len(chosen)])
        active = [rows for rows in active if rows]
    return chosen


def sample_boards(path, n, rng, *, n_val=0, exclude=()):
    """Index offsets so sampling across all games does not require keeping a whole training file in RAM."""
    groups = defaultdict(list)
    with path.open("rb") as f:
        offset = 0
        for line in f:
            game = game_id(json.loads(line))
            if game not in exclude:
                groups[game].append(offset)
            offset += len(line)
        games = list(groups.values())
        rng.shuffle(games)
        cut = 0
        if n_val:
            # Divide games roughly in proportion to the requested counts, with enough positions on both sides.
            target = round(len(games) * n_val / (n + n_val))
            left, total = 0, sum(map(len, games))
            for rows in games:
                if left >= n_val and (cut >= target or total - left - len(rows) < n):
                    break
                left += len(rows)
                cut += 1
            if left < n_val or total - left < n:
                raise ValueError("insufficient disjoint games for the requested probe fit and validation sizes")
        def read(offsets):
            items = []
            for pos in offsets:
                f.seek(pos)
                items.append(json.loads(f.readline()))
            return items
        return read(spread_sample(games[cut:], n, rng)), read(spread_sample(games[:cut], n_val, rng))


def bootstrap_weights(games, draws=1000):
    """Row multiplicities in bootstrap samples of whole games, reused for paired metrics."""
    ids = {game: i for i, game in enumerate(sorted(set(games)))}
    n = len(ids)
    if n < 2:
        return None
    picks = torch.randint(n, (draws, n), generator=torch.Generator().manual_seed(0))
    counts = torch.zeros(draws, n).scatter_add_(1, picks, torch.ones_like(picks, dtype=torch.float))
    return counts[:, [ids[g] for g in games]]


def mean_ci(weights, values):
    if weights is None:
        return None
    means = (weights @ values.detach().float().cpu()) / weights.sum(1)
    return torch.quantile(means, torch.tensor([0.025, 0.975])).tolist()


def legal_scores(pred, true, weights):
    tp = (pred & true).float()
    den = pred.float() + true.float()
    hit = (pred == true).float().mean(1)
    ci = None
    if weights is not None:
        draws = ((2 * (weights @ tp)) / (weights @ den).clamp(min=1)).mean(1)
        ci = torch.quantile(draws, torch.tensor([0.025, 0.975])).tolist()
    return {"legal_acc": hit.mean().item(), "legal_acc_ci95": mean_ci(weights, hit),
            "legal_f1": (2 * tp.sum(0) / den.sum(0).clamp(min=1)).mean().item(), "legal_f1_ci95": ci}


def boards(items):
    """(me, opp) bitboards from the text board: row r = '1'..'8', column c = 'a'..'h', square r * 8 + c."""
    out = []
    for it in items:
        lines = [l for l in it["context"].splitlines() if l[:1] in ROWS and l[1:2] == ":"]
        me = opp = 0
        for r, line in enumerate(lines):
            for c, ch in enumerate(line[2:10]):
                if ch == "X":
                    me |= 1 << (r * 8 + c)
                elif ch == "O":
                    opp |= 1 << (r * 8 + c)
        out.append((me, opp))
    return out


def labels(bb):
    state = torch.zeros(len(bb), 64, dtype=torch.long)
    legal = torch.zeros(len(bb), 64, dtype=torch.long)
    for i, (me, opp) in enumerate(bb):
        lm = legal_moves(me, opp)
        for sq in range(64):
            state[i, sq] = 1 if me >> sq & 1 else 2 if opp >> sq & 1 else 0
            legal[i, sq] = lm >> sq & 1
    return state, legal


def prompts(tok, items):
    ex = encode(tok, items)
    rows = [ex[i][0][: ex[i][1]] for i in range(len(ex))]
    assert len({len(r) for r in rows}) == 1, "Othello prompts should all be the same length"
    return torch.tensor([list(map(int, r)) for r in rows])


@torch.no_grad()
def collect(patcher, tokens, batch_size, device):
    """Residual stream at the answer position entering each layer and the final norm: (N, n_layer + 1, D)."""
    sites = [("resid", l) for l in range(patcher.n_layer + 1)]
    out = []
    for i in range(0, len(tokens), batch_size):
        x = tokens[i : i + batch_size].to(device)
        end = torch.full((len(x),), x.size(1) - 1, device=device)
        _, saved = patcher.run(Run(x, end), save=sites)
        out.append(torch.stack([saved[s][:, -1].float().cpu() for s in sites], 1))
    return torch.cat(out)


@torch.no_grad()
def square_logprobs(patcher, tokens, col_ids, row_ids, steer=()):
    """log P(square) (B, 64) = log P(column) + log P(row | column), with the same steering in all 9 passes."""
    B, T = tokens.shape
    end = torch.full((B,), T - 1, device=tokens.device)
    col = torch.log_softmax(patcher.run(Run(tokens, end), steer=steer)[0], -1)[:, col_ids]  # (B, 8)
    out = torch.zeros(B, 64, device=tokens.device)
    for c, cid in enumerate(col_ids):
        x = torch.cat([tokens, torch.full((B, 1), cid, device=tokens.device)], 1)
        row = torch.log_softmax(patcher.run(Run(x, end + 1), steer=steer)[0], -1)[:, row_ids]
        out[:, [r * 8 + c for r in range(8)]] = col[:, c : c + 1] + row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--controls", default="", help="comma-separated checkpoints to probe the same way")
    ap.add_argument("--train_set", default="othello-canon-train-60k")
    ap.add_argument("--test_set", default="othello-canon-dev")
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--n_steer", type=int, default=256)
    ap.add_argument("--steer_from", default="4,6,8")
    ap.add_argument("--alphas", default="0.25,0.5,1")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--probe_steps", type=int, default=50_000, help="maximum optimizer steps per probe")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.manual_seed(0)

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    if min(args.n_train, args.n_val, args.n_test, args.n_steer, args.probe_steps) < 1:
        ap.error("probe sample counts and steps must be positive")
    rng = random.Random(0)
    test_items, _ = sample_boards(QA_DIR / f"{args.test_set}.jsonl", args.n_test, rng)
    test_games = [game_id(it) for it in test_items]
    fit_items, val_items = sample_boards(QA_DIR / f"{args.train_set}.jsonl", args.n_train, rng,
                                         n_val=args.n_val, exclude=set(test_games))
    train_items = fit_items + val_items
    tr_tok, te_tok = prompts(tok, train_items), prompts(tok, test_items)
    tr_boards, te_boards = boards(train_items), boards(test_items)
    tr_state, tr_legal = labels(tr_boards)
    te_state, te_legal = labels(te_boards)
    fit_boards = set(tr_boards[: args.n_train])
    seen = torch.tensor([b in fit_boards for b in te_boards])
    print(f"test boards also in the probe's training set: {int(seen.sum())}/{len(seen)}")
    n = args.n_train
    report = {"majority": {"state": majority(tr_state[:n], te_state).mean().item(),
                           "legal_acc": majority(tr_legal[:n], te_legal).mean().item()}}
    report["games"] = {name: len(set(map(game_id, items))) for name, items in
                       (("train", fit_items), ("val", val_items), ("test", test_items))}
    report["probe_steps"] = args.probe_steps
    test_weights = bootstrap_weights(test_games)
    print(f"majority baseline: state {report['majority']['state']:.3f} legal {report['majority']['legal_acc']:.3f}")
    # What legality a linear probe gets from the board itself, and from "empty and next to an opponent disc": a
    # probe on the model that does no better has shown only that the model holds the board, not that it computes
    # legal moves.
    onehot = lambda st: torch.nn.functional.one_hot(st, 3).flatten(1).float()
    pb = train_probe(onehot(tr_state[:n]), tr_legal[:n], 2, onehot(tr_state[n:]), tr_legal[n:],
                     max_steps=args.probe_steps)
    grid = torch.nn.functional.pad((te_state.view(-1, 1, 8, 8) == 2).float(), (1, 1, 1, 1))
    near = (torch.nn.functional.conv2d(grid, torch.ones(1, 1, 3, 3)).view(-1, 64) > 0) & (te_state == 0)
    tp, fp, fn = (near & (te_legal == 1)).sum(0), (near & (te_legal == 0)).sum(0), (~near & (te_legal == 1)).sum(0)
    report["board_probe"] = {"legal_acc": accuracy(pb, onehot(te_state), te_legal).mean().item(),
                             "legal_f1": f1(pb, onehot(te_state), te_legal).mean().item(),
                             "adjacency_rule_f1": (2 * tp / (2 * tp + fp + fn).clamp(min=1)).float().mean().item()}
    print(f"legality from the board itself: linear probe acc {report['board_probe']['legal_acc']:.3f} F1 "
          f"{report['board_probe']['legal_f1']:.3f}; rule 'empty next to an opponent disc' F1 "
          f"{report['board_probe']['adjacency_rule_f1']:.3f}")

    random_model = GPT(cfg).to(args.device).eval()
    subjects = [("model", model), ("random-init", random_model)]
    for path in filter(None, args.controls.split(",")):
        subjects.append((Path(path).stem, load_ckpt(path, args.device)[0]))

    probes = {}
    for name, m in subjects:
        p = Patcher(m)
        xtr, xte = collect(p, tr_tok, args.batch_size, args.device), collect(p, te_tok, args.batch_size, args.device)
        rows = []
        for layer in range(cfg.n_layer + 1):
            dv = lambda t: t.to(args.device)
            fit = lambda y, k: train_probe(dv(xtr[:n, layer]), dv(y[:n]), k, dv(xtr[n:, layer]), dv(y[n:]),
                                           max_steps=args.probe_steps)
            ps, pl = fit(tr_state, 3), fit(tr_legal, 2)
            hit = (ps.predict(dv(xte[:, layer])) == dv(te_state)).float().cpu()  # (N, 64)
            row = {"layer": layer, "prior_only": ps.steps == 0, "state": hit.mean().item(),
                   "state_ci95": mean_ci(test_weights, hit.mean(1)),
                   "state_unseen": hit[~seen].mean().item() if (~seen).any() else None,
                   **legal_scores(pl.predict(dv(xte[:, layer])).cpu().bool(), te_legal.bool(), test_weights)}
            rows.append(row)
            if name == "model":
                probes[layer] = pl
            print(f"[{name}] resid->L{layer:02d}: state acc {row['state']:.3f} (unseen boards "
                  f"{row['state_unseen'] if row['state_unseen'] is None else round(row['state_unseen'], 3)}) | "
                  f"legal acc {row['legal_acc']:.3f} "
                  f"F1 {row['legal_f1']:.3f}", flush=True)
        report[name] = rows

    # Interventions on the trained model: push one square's legality with each layer's probe direction.
    p = Patcher(model)
    col_ids = [tok.token_to_id("Ġ" + c) for c in COLS]
    row_ids = [tok.token_to_id(r) for r in ROWS]
    eligible = defaultdict(list)
    for i in torch.nonzero(((te_legal == 0) & (te_state == 0)).any(1) & te_legal.any(1)).flatten().tolist():
        eligible[test_games[i]].append(i)
    ok = spread_sample(eligible.values(), args.n_steer, rng)
    if not ok:
        raise ValueError("no test board has both a legal move and an illegal empty square")
    steer_games = [test_games[i] for i in ok]
    report["games"]["steer"] = len(set(steer_games))
    report["steer_boards"] = len(ok)
    print(f"independent games: {report['games']} ({len(ok)} steering boards)")
    steer_weights = bootstrap_weights(steer_games)
    x, legal, state = te_tok[ok].to(args.device), te_legal[ok].bool().to(args.device), te_state[ok].to(args.device)
    base = square_logprobs(p, x, col_ids, row_ids)
    top = base.masked_fill(~legal, -1e9).argmax(-1)  # the model's move among legal squares
    g = torch.Generator().manual_seed(1)
    illegal = []
    for i in range(len(x)):
        options = torch.nonzero(~legal[i] & (state[i] == 0)).flatten()
        illegal.append(options[torch.randint(0, len(options), (1,), generator=g)])
    illegal = torch.cat(illegal)
    others = {}
    for name, sq in (("top", top), ("illegal", illegal)):  # another empty square per board, for specificity
        pick = []
        for i in range(len(x)):
            options = torch.nonzero((state[i] == 0) & (torch.arange(64, device=state.device) != sq[i])).flatten()
            pick.append(options[torch.randint(0, len(options), (1,), generator=g)])
        others[name] = torch.cat(pick)
    rms = collect(p, x[:64].cpu(), 64, args.device).square().sum(-1).mean(0).sqrt().tolist()
    rows_i = torch.arange(len(x), device=args.device)
    report["steer"] = []
    for start in map(int, args.steer_from.split(",")):
        for alpha in map(float, args.alphas.split(",")):
            for target, sq, cls, other in (("top move -> illegal", top, 0, others["top"]),
                                           ("illegal empty -> legal", illegal, 1, others["illegal"])):
                res = {}
                for kind in ("probe", "random"):
                    steer = []
                    for l in range(start, cfg.n_layer):
                        if kind == "probe":
                            d = torch.stack([probes[l].direction(int(s), cls) for s in sq.tolist()])
                        else:
                            d = torch.randn(len(x), probes[l].W.size(0), generator=g).to(args.device)
                            d = d / d.norm(dim=-1, keepdim=True)
                        steer.append(("resid", l, torch.full((len(x),), x.size(1) - 1, device=args.device),
                                      alpha * rms[l] * d))
                    new = square_logprobs(p, x, col_ids, row_ids, steer)
                    delta = new[rows_i, sq] - base[rows_i, sq]
                    delta_other = new[rows_i, other] - base[rows_i, other]
                    moved = (new.argmax(-1) != base.argmax(-1)).float().mean().item()
                    res[kind] = {"dlogp": delta.mean().item(), "dlogp_ci95": mean_ci(steer_weights, delta),
                                 "dlogp_other": delta_other.mean().item(), "argmax_changed": moved,
                                 "target_minus_other_ci95": mean_ci(steer_weights, delta - delta_other)}
                line = (f"steer L{start}+ alpha {alpha:.2f} {target:24s}: probe dlogP {res['probe']['dlogp']:+7.3f} "
                        f"(other square {res['probe']['dlogp_other']:+7.3f}, argmax moved "
                        f"{res['probe']['argmax_changed']:.2f}) | random dlogP {res['random']['dlogp']:+7.3f} "
                        f"(other {res['random']['dlogp_other']:+7.3f}, {res['random']['argmax_changed']:.2f})")
                print(line, flush=True)
                report["steer"].append({"from": start, "alpha": alpha, "target": target, **res})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
