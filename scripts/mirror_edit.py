"""Rewrite a skill by hand (stage 14b): make 10e answer Othello with the rows mirrored (1<->8, 2<->7, ...) or the
columns mirrored (a<->h, ...), without training, and measure what else the edit breaks.

Every edit acts on the output side of a set of writers into the residual stream. With U the effective unembedding
of the 8 answer tokens (their embedding rows times the final norm gain), a writer's output w moves those 8 logits by
U w; the edit maps w to w + U+ (P - I) U w, which permutes that effect by the mirror P and leaves every component
of w outside the row space of U as it was. The writers, from few to many:

  gates     the L9 row (or column) gate neurons of stage 11 (their w_down columns)
  L9top<k>  the k L9 neurons that move the 8 logits most on Othello prompts (mean |activation| x |U w_down[:, n]|)
  L9mlp     every L9 neuron;  L9: and the L9 attention output;  L7_9: layers 7-9;  all: every layer
  head      the interface: an untied output head with the 8 rows permuted (no writer changed)
  tied      the 8 rows of the tied embedding permuted, so the answer token is also read back mirrored

Scored: Othello on held-out positions under the identity and under the mirror (log P, greedy exact match and
legality, the column, the row once the target column is forced); language bits per byte and the loss where the
next token is a row digit or a column letter; the other three games' teacher-forced answers (mines answers are a
row letter and a column digit, so both mirrors touch them). With --no_edit it scores the checkpoint as it is (the
fine-tuned baselines).

    uv run python scripts/mirror_edit.py ckpt/10e-quint-canon-120k.pt --mirror row --out runs/interp/mirror-row-10e.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from pinwheel.data import TokenData
from pinwheel.interp.common import load_ckpt
from pinwheel.interp.othello import COL_GATES, ROW_GATES
from pinwheel.interp.skill import MAPS, OthelloSet, answer_scores, coord_ids, othello_scores, text_scores
from pinwheel.qa import load_set
from pinwheel.tokenizer import token_byte_lengths

GAMES = ("mines-dev", "tiles-dev-after", "cube8-dev")


def mirror_map(U, P):
    """A = I + U+ (P - I) U: U A w = P U w, and A w = w for w orthogonal to the rows of U."""
    Up = U.T @ torch.linalg.inv(U @ U.T)
    return torch.eye(U.shape[1], device=U.device) + Up @ (P - torch.eye(len(P), device=U.device)) @ U


@torch.no_grad()
def neuron_scores(model, x, layer, U):
    """Per neuron of a layer's MLP: mean |activation| at the last position of x, times |U w_down[:, n]|."""
    acts = []
    h = model.blocks[layer].mlp.w_down.register_forward_pre_hook(lambda m, inp: acts.append(inp[0][:, -1].float()))
    for i in range(0, len(x), 250):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x[i : i + 250])
    h.remove()
    a = torch.cat(acts).abs().mean(0)
    return a * (U @ model.blocks[layer].mlp.w_down.weight.float()).norm(dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--mirror", choices=("row", "col"), required=True)
    ap.add_argument("--no_edit", action="store_true", help="score the checkpoint as it is")
    ap.add_argument("--ref_json", default="", help="an edit run's output: agreement is with its unedited moves")
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--game_items", type=int, default=300)
    ap.add_argument("--text_tokens", type=int, default=262144)
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    t0 = time.time()

    model, mcfg, tok = load_ckpt(args.ckpt, dev)
    orig = {k: v.clone() for k, v in model.state_dict().items()}
    col_ids, row_ids = coord_ids(tok)
    ids = row_ids if args.mirror == "row" else col_ids
    gates = [n for ns in (ROW_GATES if args.mirror == "row" else COL_GATES).values() for n in ns]
    P = torch.flip(torch.eye(8, device=dev), [0])
    U = orig["tok_emb.weight"][ids] * orig["norm.weight"]
    A = mirror_map(U, P)

    items = load_set("othello-canon-dev", 2 * args.positions)
    oth = OthelloSet(tok, items[: args.positions])
    held = OthelloSet(tok, items[args.positions :])
    x_sel = held.x.to(dev)  # the step whose token is mirrored: the column step, or the row step after the teacher's column
    if args.mirror == "row":
        x_sel = torch.cat([x_sel, torch.tensor(col_ids, device=dev)[held.teacher.to(dev) % 8][:, None]], 1)
    games = {g: load_set(g, args.game_items) for g in GAMES}
    text = TokenData(args.data_dir)
    token_bytes = token_byte_lengths(tok).to(dev)
    L = mcfg.n_layer - 1

    def writers(layers, attn=True, neurons=None):
        def f(sd):
            for l in layers:
                k = f"blocks.{l}.mlp.w_down.weight"
                if neurons is None:
                    sd[k] = A @ sd[k]
                else:
                    sd[k][:, neurons] = A @ sd[k][:, neurons]
                if attn:
                    sd[f"blocks.{l}.attn.wo.weight"] = A @ sd[f"blocks.{l}.attn.wo.weight"]
            return sd
        return f

    def tied(sd):
        e = sd["tok_emb.weight"]
        e[ids] = e[ids][list(range(7, -1, -1))]
        return sd

    edits = [("none", lambda sd: sd)]
    if not args.no_edit:
        ranked = neuron_scores(model, x_sel, L, U).argsort(descending=True).tolist()
        edits += [("gates", writers([L], attn=False, neurons=gates))]
        edits += [(f"L9top{k}", writers([L], attn=False, neurons=ranked[:k])) for k in (8, 32, 128, 512)]
        edits += [("L9mlp", writers([L], attn=False)), ("L9", writers([L])),
                  ("L7_9", writers(range(L - 2, L + 1))), ("all", writers(range(mcfg.n_layer))),
                  ("head", "head"), ("tied", tied)]
        print(f"gates {gates}; their rank among L9 neurons: {sorted(ranked.index(g) for g in gates)}")

    rows = {}
    for name, fn in edits:
        sd = {k: v.clone() for k, v in orig.items()}
        model.head = None
        if fn != "head":
            sd = fn(sd)
        model.load_state_dict(sd)
        changed = sum((sd[k] - orig[k]).pow(2).sum().item() for k in sd) ** 0.5
        if fn == "head":
            head = torch.nn.Linear(mcfg.d_model, mcfg.vocab_size, bias=False, device=dev)
            w = orig["tok_emb.weight"].clone()
            w[ids] = w[ids][list(range(7, -1, -1))]
            head.weight.data.copy_(w)
            model.head = head
            changed = (w - orig["tok_emb.weight"]).norm().item()
        r = {"edit_norm": changed, "othello": othello_scores(model, oth, maps=("id", args.mirror)),
             "text": text_scores(model, text, token_bytes, args.text_tokens, watch=(row_ids, col_ids)),
             "games": {g: answer_scores(model, tok, it) for g, it in games.items()}}
        rows[name] = r
        greedy = torch.tensor(r["othello"].pop("_greedy"))
        if name == "none":
            ref = torch.tensor(json.loads(Path(args.ref_json).read_text())["ref_greedy"]) if args.ref_json else greedy
        # the share of positions where the move is exactly the mirror of what the unedited model plays (ceiling 1)
        mapped = torch.tensor([MAPS[args.mirror](s) for s in range(64)])[ref.clamp(min=0)]
        r["othello"]["agree_mirror_of_orig"] = ((greedy == mapped) & (ref >= 0)).float().mean().item()
        o, m, t = r["othello"]["id"], r["othello"][args.mirror], r["text"]
        print(f"{name:9s} |edit| {changed:7.2f}  mirror: agree {r['othello']['agree_mirror_of_orig']:.3f} "
              f"em {m['em']:.3f} legal {m['legal']:.3f} logp {m['logp']:6.2f} "
              f"col {m['col']:.3f} row|col {m['row_given_col']:.3f}  orig em {o['em']:.3f}  bpb {t['bpb']:.4f} "
              f"digit {t['watch0_nll']:.3f} letter {t['watch1_nll']:.3f}  "
              + "  ".join(f"{g.split('-')[0]} {s['tf_em']:.3f}/{s['nll']:.3f}" for g, s in r["games"].items())
              + f"   [{time.time() - t0:.0f}s]", flush=True)
    model.head = None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "gates": gates, "ref_greedy": ref.tolist(), "rows": rows}, indent=1))
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
