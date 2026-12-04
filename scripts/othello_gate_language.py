"""What did layer 9's row and column gates do before Othello? Their contribution on ordinary text.

othello_gate_origin.py: in the base model that never saw Othello, each gate neuron is already among the top layer 9
writers of its own digit (row) or letter (column) token, with the same sign. Here, on validation text: each gate's
contribution to its own token's logit (activation times its direct effect, centred over the 8 tokens) at every
position, against whether the next token is that token; among all positions, and among the positions where the
next token is one of the 8 (which digit, which letter: the choice the gate makes on a board).

    uv run python scripts/othello_gate_language.py ckpt/4b-anneal-m2-10b.pt --out runs/interp/gate-language-m2.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from othello_cell_legality import auroc
from othello_gate_origin import COL_GATES, ROW_GATES
from othello_probe import COLS, ROWS
from pinwheel.data import TokenData


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--n_seqs", type=int, default=512)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    W = model.blocks[9].mlp.w_down.weight.detach().float()
    E = model.tok_emb.weight.detach().float()
    g = model.norm.weight.detach().float()
    kinds = []
    for kind, gates, toks in (("row", ROW_GATES, list(ROWS)), ("column", COL_GATES, ["Ġ" + c for c in COLS])):
        ids = torch.tensor([tok.token_to_id(t) for t in toks], device=args.device)
        dla = E[ids] @ (g[:, None] * W)
        dla = dla - dla.mean(0)
        neur = [(i, n) for i, ns in enumerate(gates.values()) for n in ns]
        kinds.append((kind, list(gates), ids, torch.tensor([n for _, n in neur], device=args.device),
                      torch.tensor([i for i, _ in neur]), dla))
    acts, nxt = [], []
    hook = model.blocks[9].mlp.w_down.register_forward_pre_hook(lambda m, a: acts.append(a[0].float().flatten(0, 1)))
    data = TokenData(args.lang_dir)
    with torch.no_grad():
        for x, y, _ in data.val_batches(args.batch_size, args.seq_len, args.n_seqs * args.seq_len, args.device):
            model(x)
            nxt.append(y.flatten())
            acts[-1] = acts[-1][:, torch.cat([k[3] for k in kinds])].cpu()
    hook.remove()
    h, nxt = torch.cat(acts), torch.cat(nxt).cpu()
    report = {"ckpt": args.ckpt, "n_positions": len(nxt)}
    off = 0
    for kind, names, ids, neurons, which, dla in kinds:
        ids = ids.cpu()
        contrib = h[:, off:off + len(neurons)] * dla[which.to(args.device), neurons].cpu()
        off += len(neurons)
        is_one = (nxt[:, None] == ids[None]).any(1)
        print(f"--- {ckpt_name(args.ckpt)}, {kind} gates on {len(nxt)} text positions ({is_one.sum().item()} before one of"
              f" the 8 tokens): contribution AUROC for the next token being its own token, among all positions | among"
              " those before one of the 8; mean contribution before its own token vs before another of the 8 ---")
        out = {}
        for j in range(len(neurons)):
            own = nxt == ids[which[j]]
            a_all = auroc(contrib[:, j], own) if own.any() else float("nan")
            a_8 = auroc(contrib[is_one, j], own[is_one]) if own.any() else float("nan")
            name = f"{names[which[j]]} L9.{neurons[j].item()}"
            out[name] = {"n_own": int(own.sum()), "auroc_all": a_all, "auroc_among_8": a_8,
                         "mean_before_own": contrib[own, j].mean().item(),
                         "mean_before_other": contrib[is_one & ~own, j].mean().item()}
            print(f"  {name:10s} n {own.sum().item():5d}  AUROC {a_all:.3f} | {a_8:.3f}   mean"
                  f" {out[name]['mean_before_own']:+.2f} vs {out[name]['mean_before_other']:+.2f}", flush=True)
        report[kind] = out
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


def ckpt_name(p):
    return Path(p).stem


if __name__ == "__main__":
    main()
