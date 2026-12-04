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
import itertools
import json
from pathlib import Path

import torch

from capacity_map import load_ckpt
from pinwheel.model import GPT
from pinwheel.othello import legal_moves
from pinwheel.patching import Patcher, Run
from pinwheel.probe import accuracy, f1, majority, train_probe
from pinwheel.qa import iter_set
from pinwheel.sft import encode

COLS, ROWS = "abcdefgh", "12345678"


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
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.manual_seed(0)

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    train_items = list(itertools.islice(iter_set(args.train_set), args.n_train + args.n_val))
    test_items = list(itertools.islice(iter_set(args.test_set), args.n_test))
    tr_tok, te_tok = prompts(tok, train_items), prompts(tok, test_items)
    tr_boards, te_boards = boards(train_items), boards(test_items)
    tr_state, tr_legal = labels(tr_boards)
    te_state, te_legal = labels(te_boards)
    seen = torch.tensor([b in set(tr_boards[: args.n_train]) for b in te_boards])  # position in the probe's training
    print(f"test boards also in the probe's training set: {int(seen.sum())}/{len(seen)}")
    n = args.n_train
    report = {"majority": {"state": majority(tr_state[:n], te_state).mean().item(),
                           "legal_acc": majority(tr_legal[:n], te_legal).mean().item()}}
    print(f"majority baseline: state {report['majority']['state']:.3f} legal {report['majority']['legal_acc']:.3f}")
    # What legality a linear probe gets from the board itself, and from "empty and next to an opponent disc": a
    # probe on the model that does no better has shown only that the model holds the board, not that it computes
    # legal moves.
    onehot = lambda st: torch.nn.functional.one_hot(st, 3).flatten(1).float()
    pb = train_probe(onehot(tr_state[:n]), tr_legal[:n], 2, onehot(tr_state[n:]), tr_legal[n:])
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
            fit = lambda y, k: train_probe(dv(xtr[:n, layer]), dv(y[:n]), k, dv(xtr[n:, layer]), dv(y[n:]))
            ps, pl = fit(tr_state, 3), fit(tr_legal, 2)
            hit = (ps.predict(dv(xte[:, layer])) == dv(te_state)).float().cpu()  # (N, 64)
            row = {"layer": layer, "state": accuracy(ps, dv(xte[:, layer]), dv(te_state)).mean().item(),
                   "state_unseen": hit[~seen].mean().item() if (~seen).any() else None,
                   "legal_acc": accuracy(pl, dv(xte[:, layer]), dv(te_legal)).mean().item(),
                   "legal_f1": f1(pl, dv(xte[:, layer]), dv(te_legal)).mean().item()}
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
    ok = torch.nonzero(((te_legal == 0) & (te_state == 0)).any(1)).flatten()[: args.n_steer]  # an illegal empty square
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
    rms = {l: (collect(p, x[:64].cpu(), 64, args.device)[:, l].pow(2).sum(-1).mean().sqrt().item())
           for l in range(cfg.n_layer + 1)}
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
                    delta = (new[rows_i, sq] - base[rows_i, sq]).mean().item()
                    delta_other = (new[rows_i, other] - base[rows_i, other]).mean().item()
                    moved = (new.argmax(-1) != base.argmax(-1)).float().mean().item()
                    res[kind] = {"dlogp": delta, "dlogp_other": delta_other, "argmax_changed": moved}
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
