"""Do Othello's layer 9 gates gate Minesweeper answers too? Forcing them open or closed on Minesweeper boards.

mines_gates.py: on Minesweeper boards the Othello gates are among the best layer 9 predictors of their token, the
letter gates of the row holding a safe cell and the digit gates of a safe cell in the asked row. Here, causally, as
othello_row_gates.py did on Othello: each token's Othello gates are set at the last position to their mean where the
label holds (open) or not (closed), and P(token) is read where it holds and where not. Letter step: label "this
row holds a proven-safe cell". Digit step (after the teacher's row letter): label "this cell is proven safe", the
other side being hidden cells not proven safe. Control: the same forcing on as many layer 9 neurons that write the
same token at least half as strongly but do not track the label (AUROC within 0.45-0.55). The token's logit centred
over the 9 letters or digits is reported too: Minesweeper answers are often near certain, where a logit shift barely
moves P.

    uv run python scripts/mines_gate_force.py ckpt/10e-quint-canon-120k.pt --out runs/interp/mines-gate-force-10e.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from mines_interp import DIGITS, ROWS, answer_ids, labels, prompts
from othello_cell_legality import auroc
from othello_gate_origin import COL_GATES, ROW_GATES
from pinwheel.qa import iter_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", default="mines-dev")
    ap.add_argument("--n_boards", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    row_ids, col_ids = answer_ids(tok)
    items = random.Random(12).sample(list(iter_set(args.set)), args.n_boards)
    labs = [labels(it) for it in items]
    N = len(items)
    x_all = prompts(tok, items)
    trow = torch.tensor([lab["target"] // 9 for lab in labs])
    x_digit = torch.cat([x_all, torch.tensor(row_ids)[trow][:, None]], 1)
    safe = torch.zeros(N, 81, dtype=torch.bool)
    hidden = torch.zeros(N, 81, dtype=torch.bool)
    for i, lab in enumerate(labs):
        safe[i, list(lab["safe"])] = True
        hidden[i] = torch.tensor([v == -1 for v in lab["vis"]])
    sv, hv = safe.view(N, 9, 9), hidden.view(N, 9, 9)
    g = model.norm.weight.detach().float()
    W = model.blocks[9].mlp.w_down.weight.detach().float()
    E = model.tok_emb.weight.detach().float()

    def probs(x, ids, over=None):
        out, hs = [], []
        hooks = [model.blocks[9].mlp.w_down.register_forward_pre_hook(lambda m, a: hs.append(a[0][:, -1].float().cpu()))]
        if over is not None:
            hooks.append(model.blocks[9].mlp.w_down.register_forward_pre_hook(over))
        try:
            with torch.no_grad():
                for i in range(0, N, args.batch_size):
                    lg = model(x[i:i + args.batch_size].to(args.device))[:, -1].float()
                    out.append(torch.cat([torch.softmax(lg, -1)[:, ids], lg[:, ids] - lg[:, ids].mean(1, keepdim=True)], 1).cpu())
        finally:
            for hk in hooks:
                hk.remove()
        o = torch.cat(out)
        return o[:, :len(ids)], o[:, len(ids):], torch.cat(hs)

    report = {"ckpt": args.ckpt, "n": N}
    for step, x, ids, names, gates, pos, neg in (
            ("letter", x_all, row_ids, ROWS, COL_GATES, sv.any(2), ~sv.any(2)),
            ("digit", x_digit, col_ids, DIGITS, ROW_GATES, sv[torch.arange(N), trow], hv[torch.arange(N), trow] & ~sv[torch.arange(N), trow])):
        base, base_lg, h = probs(x, ids)
        dla = (E[torch.tensor(ids, device=args.device)] @ (g[:, None] * W)).cpu()
        dla = dla - dla.mean(0)
        print(f"\n--- {step} step: forcing Othello's gates (and matched non-tracking writers of the same token) open or"
              " closed: mean P(token) where the label holds | where not; and the token's logit centred over the 9 ---")
        out = {}
        for tname, ns in gates.items():
            k = names.index(tname)
            y = pos[:, k]
            m = pos[:, k] | neg[:, k]
            if y[m].all() or not y[m].any():
                continue
            strength = min(dla[k, n].abs().item() for n in ns)
            cands = [n for n in range(cfg.d_ff) if n not in ns and dla[k, n].abs() >= strength / 2
                     and 0.45 <= auroc(h[m, n] * dla[k, n], y[m]) <= 0.55]
            null = random.Random(k).sample(cands, min(len(ns), len(cands)))
            res = {"gates": ns, "null": null}
            for which, idxs in (("gates", ns), ("null", null)):
                if not idxs:
                    continue
                idx = torch.tensor(idxs)
                for mode, cond in (("open", y & m), ("closed", ~y & m)):
                    val = h[cond][:, idx].mean(0).to(args.device)

                    def over(mod, a, idx=idx.to(args.device), val=val):
                        z = a[0].clone()
                        z[:, -1, idx] = val
                        return (z,)
                    p, lg, _ = probs(x, ids, over)
                    res[f"{which} {mode}"] = {"pos": p[y & m, k].mean().item(), "neg": p[~y & m, k].mean().item(),
                                              "logit_pos": lg[y & m, k].mean().item(), "logit_neg": lg[~y & m, k].mean().item()}
            res["base"] = {"pos": base[y & m, k].mean().item(), "neg": base[~y & m, k].mean().item(),
                           "logit_pos": base_lg[y & m, k].mean().item(), "logit_neg": base_lg[~y & m, k].mean().item()}
            # the gates' summed contribution to the token's logit where the label holds and where not
            contrib = (h[:, torch.tensor(ns)] * dla[k, torch.tensor(ns)]).sum(1)
            res["contribution"] = {"pos": contrib[y & m].mean().item(), "neg": contrib[~y & m].mean().item()}
            out[tname] = res
            f = lambda key: f"{res[key]['pos']:.3f} | {res[key]['neg']:.3f}" if key in res else "  -  "
            print(f"  {tname} ({', '.join(f'L9.{n}' for n in ns)}): contribution {res['contribution']['pos']:+6.2f} |"
                  f" {res['contribution']['neg']:+6.2f}   P base {f('base')}   open {f('gates open')}   closed"
                  f" {f('gates closed')}    null open {f('null open')}   closed {f('null closed')}", flush=True)
            g_ = lambda key, side: res[key][f"logit_{side}"] - res["base"][f"logit_{side}"] if key in res else float("nan")
            print(f"      centred logit: base {res['base']['logit_pos']:+.2f} | {res['base']['logit_neg']:+.2f};"
                  f" closing moves the first by {g_('gates closed', 'pos'):+.2f}, opening the second by"
                  f" {g_('gates open', 'neg'):+.2f} (null {g_('null closed', 'pos'):+.2f}, {g_('null open', 'neg'):+.2f})",
                  flush=True)
        report[step] = out
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
