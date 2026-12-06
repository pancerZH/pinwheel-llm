"""Why the question's place matters to the 12b SQuAD models even with a bidirectional prompt (stage 12b, T2).

The prefix-LM model sees the same text in both orders (every prompt token sees every other), yet question-first scores
6.3 F1 more. Two parts:
  positions  greedy F1 of each run (runs/qa/<run>/<set>.jsonl) by where the answer lies in the passage (thirds), and
             the before - after difference per third, 95% interval from a bootstrap over articles;
  block      with teacher forcing on the first gold answer: miss = 1 - P(answer) and its nll with the prompt intact,
             with the passage's tokens kept from attending to the question's (block p->q), and with the question's
             kept from attending to the passage's (block q->p). On a prefix-LM model with the question after the
             passage, p->q is the backward (rightward) attention only bidirectionality gives; if blocking it costs
             little, the model does not use it. On a causal model with the question after, block p->q changes nothing
             (a null control of the masking code). block p->p right keeps every passage token from attending to the
             later passage tokens: the rightward reading inside the passage (nothing on a causal model).

    uv run python scripts/squad_order.py positions
    uv run python scripts/squad_order.py block --limit 3000
    uv run python scripts/squad_order.py block --suffix=-e6 --out runs/table/12b-block-e6.json   # the 6-epoch runs
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from table_eval import boot
from pinwheel import model as M
from pinwheel.qa import QA_DIR, answer_ids, load_set
from pinwheel.interp.common import load_ckpt
from pinwheel.tokenizer import chat_template

RUNS = {"causal-after": "squad-val", "bidir-after": "squad-val", "causal-before": "squad-before-val",
        "bidir-before": "squad-before-val"}
CUTS = ("block p->q", "block q->p", "block p->p right")
EXTRA = None  # (B, 1, T, T) bool: attention allowed besides the model's own mask; None: the model's own mask only


def attn_forward(self, x, cos, sin, cache=None, prefix=None):
    """Attention.forward for a whole prompt with no cache, its mask ANDed with EXTRA."""
    B, T, _ = x.shape
    q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
    k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
    v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
    if self.q_norm is not None:
        q, k = self.q_norm(q), self.k_norm(k)
    if cos is not None:
        q, k = M.apply_rope(q, cos, sin), M.apply_rope(k, cos, sin)
    pos = torch.arange(T, device=x.device)
    qp, kp = pos[:, None], pos
    mask = kp <= qp
    if prefix is not None:
        inside = prefix[:, None, None, None]
        mask = mask | ((kp < inside) & (qp < inside))
    mask = mask & EXTRA
    rep = self.n_head // self.n_kv_head
    y = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=mask)
    return self.wo(y.transpose(1, 2).reshape(B, T, -1))


def spans(tok, it):
    """Prompt ids and, per prompt token, 'p' (passage), 'q' (question) or '' (the special tokens around them)."""
    if it["context"]:  # question after: "<passage>\n\nQuestion: <q>"
        text, cut, q_first = f"{it['context']}\n\nQuestion: {it['question']}", len(it["context"]), False
    else:  # question first: "Question: <q>\n\n<passage>"
        text = it["question"]
        cut, q_first = text.index("\n\n"), True
    c = chat_template(tok)
    enc = tok.encode(text + c.sep)
    ids = c.head + enc.ids + c.tail
    side = [""] * len(c.head) + [("q" if a < cut else "p") if q_first else ("p" if a < cut else "q") for a, _ in enc.offsets]
    return ids, side + [""] * len(c.tail)


@torch.no_grad()
def block(args):
    global EXTRA
    M.Attention.forward = attn_forward
    out = {}
    for run, name in RUNS.items():
        model, _, tok = load_ckpt(f"ckpt/12b-squad-{run}{args.suffix}.pt", args.device)
        its = load_set(name, args.limit)
        rows = []
        for it in its:
            ids, side = spans(tok, it)
            rows.append((it["title"], ids, side, answer_ids(tok, it["answers"][0])))
        res = {}
        for cond in ("intact",) + CUTS:
            vals = []
            for k in range(0, len(rows), args.batch_size):
                batch = rows[k:k + args.batch_size]
                T = max(len(p) + len(a) for _, p, _, a in batch)
                x = torch.zeros(len(batch), T, dtype=torch.long)
                extra = torch.ones(len(batch), 1, T, T, dtype=torch.bool)
                later = torch.ones(T, T, dtype=torch.bool).triu(1)  # [query, key]: the key comes after the query
                for j, (_, p, side, a) in enumerate(batch):
                    x[j, :len(p) + len(a)] = torch.tensor(p + a)
                    sp = torch.tensor([c == "p" for c in side] + [False] * (T - len(side)))
                    sq = torch.tensor([c == "q" for c in side] + [False] * (T - len(side)))
                    if cond == "block p->q":
                        extra[j, 0] &= ~(sp[:, None] & sq[None, :])
                    elif cond == "block q->p":
                        extra[j, 0] &= ~(sq[:, None] & sp[None, :])
                    elif cond == "block p->p right":
                        extra[j, 0] &= ~(sp[:, None] & sp[None, :] & later)
                EXTRA = extra.to(args.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                    h = model.hidden(x.to(args.device))  # the output head runs only on the answer positions (151k vocab, stage 13)
                    lgs = [F.linear(h[j, len(p) - 1:len(p) + len(a) - 1], model.tok_emb.weight).float()
                           for j, (_, p, _, a) in enumerate(batch)]
                for (_, p, _, a), lg in zip(batch, lgs):
                    nll = -F.log_softmax(lg, -1).gather(1, torch.tensor(a, device=lg.device)[:, None]).sum()
                    vals.append([float(-torch.expm1(-nll)), float(nll)])
            res[cond] = vals
        del model
        titles = [t for t, *_ in rows]
        gen = torch.Generator().manual_seed(0)
        base = torch.tensor(res["intact"], dtype=torch.float64)
        print(f"--- {run}{args.suffix}: {len(rows)} items; miss = 1 - P(first gold answer), nll in nats; "
              f"blocked - intact, 95% interval over articles ---")
        print(f"  intact        miss {base[:, 0].mean():.4f}  nll {base[:, 1].mean():.3f}")
        out[run] = {"intact": base.mean(0).tolist()}
        for cond in CUTS:
            d = (torch.tensor(res[cond], dtype=torch.float64) - base).tolist()
            mean, lo, hi = boot(d, titles, gen)
            out[run][cond] = {"diff": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
            print(f"  {cond:12s}  miss {mean[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]  "
                  f"nll {mean[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


def positions(args):
    items = {it["id"]: it for it in load_set("squad-val")}
    third = {}
    for i, it in items.items():
        at = it["context"].find(it["answers"][0])
        if at >= 0:
            third[i] = min(2, 3 * at // max(1, len(it["context"])))
    res = {run: {r["id"]: r["f1"] for r in map(json.loads, open(f"runs/qa/12b-squad-{run}{args.suffix}/{name}.jsonl"))}
           for run, name in RUNS.items()}
    ids = [i for i in third if all(i in r for r in res.values())]
    print(f"--- greedy F1 by where the first gold answer starts in the passage ({len(ids)} items) ---")
    print("  third    n     " + "  ".join(f"{run:>13s}" for run in RUNS))
    for t in range(3):
        g = [i for i in ids if third[i] == t]
        print(f"  {('early', 'middle', 'late')[t]:6s} {len(g):5d}  " +
              "  ".join(f"{100 * sum(res[run][i] for i in g) / len(g):13.2f}" for run in RUNS))
    gen = torch.Generator().manual_seed(0)
    for a, b in (("causal-after", "causal-before"), ("bidir-after", "bidir-before"), ("causal-after", "bidir-after"),
                 ("causal-before", "bidir-before")):
        print(f"--- {b} - {a}, F1 points, 95% interval over articles ---")
        for t in range(3):
            g = [i for i in ids if third[i] == t]
            mean, lo, hi = boot([[100 * (res[b][i] - res[a][i])] for i in g], [items[i]["title"] for i in g], gen)
            print(f"  {('early', 'middle', 'late')[t]:6s} {mean[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("positions")
    p.add_argument("--suffix", default="", help="run name suffix, e.g. -e6")
    b = sub.add_parser("block")
    b.add_argument("--suffix", default="", help="run name suffix, e.g. -e6")
    b.add_argument("--limit", type=int)
    b.add_argument("--batch_size", type=int, default=32)
    b.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    b.add_argument("--out", default="")
    args = ap.parse_args()
    {"positions": positions, "block": block}[args.cmd](args)


if __name__ == "__main__":
    main()
