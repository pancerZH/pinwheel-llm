"""Where do layer 9's row and column gates come from? Their direct effect on their token, checkpoint by checkpoint.

Weights only, no forward pass: for each gate neuron (othello_row_gates.py, rows and columns of 10e), its direct effect
on its own row or column token (through the final norm's gain and the unembedding, centred over the 8 tokens), and
where that ranks among all layer 9 neurons writing the same token; for the base model that never saw Othello, the
earlier checkpoints and the Othello models.

    uv run python scripts/othello_gate_origin.py ckpt/4b-anneal-m2-10b.pt ckpt/9c-quad-fresh.pt ckpt/10b-quint-canon.pt \
        ckpt/10e-quint-canon-120k.pt
"""

import sys

import torch
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.othello import COLS, ROWS
from pinwheel.interp.othello import COL_GATES, ROW_GATES



def main():
    for ck in sys.argv[1:]:
        m, cfg, tok = load_ckpt(ck, "cpu")
        W = m.blocks[9].mlp.w_down.weight.detach().float()
        print(ck)
        for kind, gates, toks in (("row", ROW_GATES, list(ROWS)), ("column", COL_GATES, ["Ġ" + c for c in COLS])):
            ids = torch.tensor([tok.token_to_id(t) for t in toks])
            dla = m.tok_emb.weight.detach().float()[ids] @ (m.norm.weight.detach().float()[:, None] * W)
            dla = dla - dla.mean(0)
            out = []
            for i, (name, ns) in enumerate(gates.items()):
                for n in ns:
                    pct = (dla[i].abs() < dla[i, n].abs()).float().mean().item() * 100
                    top = list(gates)[dla[:, n].abs().argmax().item()]
                    out.append(f"{name} L9.{n} {dla[i, n]:+.2f} ({pct:.1f}%, max on {top})")
            print(f"  {kind} gates: direct effect on own token (percentile among layer 9 neurons, token it writes most):")
            print("    " + ", ".join(out))


if __name__ == "__main__":
    main()
