"""Stage 13a: the switch shock and the question-order effect, with no training.

For every item, the gold answer's nll (its tokens and the end token, teacher forced) in the SFT prompt format
(pinwheel.qa.prompt_ids), once with the prompt causal and once bidirectional (a prefix LM through the prompt), with the
question after and before the passage or table, and with 0 or 3 examples written the same way inside the prompt.

  shock         bidir - causal, nats per answer token (stage 12c measured it at SFT step 0: M2 +0.76, 12c-P +0.05).
                Read it at 0 shots: with examples, a bidirectional prompt also lets them see the test item.
  order effect  causal, question before - after, nats per answer token. Read it at 3 shots: with none, a base model's
                prior for the two layouts differs before the order matters.

95% intervals resample passages (SQuAD) or tables. Both masks go through the same masked attention (a zero-length
prefix is the causal mask), so nothing but the mask differs between them.

    uv run python scripts/shock.py ckpt/qwen3-0.6b-base.pt --shots 0 3
    uv run python scripts/shock.py ckpt/4b-anneal-m2-10b.pt --shots 0
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from pinwheel.model import GPT, GPTConfig, rope_tables
from pinwheel.qa import answer_ids, load_set, prompt_ids
from pinwheel.tokenizer import load_tokenizer

SETS = {"squad": ("squad-val", "squad-before-val", "squad-train", "squad-before-train"),
        "table": ("table-labeled-after-eval", "table-labeled-before-eval",
                  "table-labeled-after-train-20k", "table-labeled-before-train-20k")}


def load(path, device):
    """The model in the dtype it was saved in (Qwen3 imports: bf16, so 4B fits), and its tokenizer."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ck["model_config"])
    with torch.device("meta"):
        model = GPT(cfg)
    model.load_state_dict({k: v.to(device) for k, v in ck["model"].items()}, assign=True)
    cos, sin = rope_tables(cfg.attn_head_dim(), cfg.max_seq_len, cfg.rope_base)  # buffers, not in the state dict
    model.cos, model.sin = cos.to(device), sin.to(device)
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    return model.eval(), tok


def text(it):
    return f"{it['context']}\n\nQuestion: {it['question']}" if it["context"] else it["question"]


def rows(tok, items, demos):
    """(prompt ids, answer ids) per item; demos go before the item's text as '<text>\\nAnswer: <answer>\\n\\n'."""
    shots = "".join(f"{text(d)}\nAnswer: {d['answers'][0]}\n\n" for d in demos)
    return [(prompt_ids(tok, "", shots + text(it)), answer_ids(tok, it["answers"][0])) for it in items]


@torch.no_grad()
def nlls(model, rs, budget):
    """(causal nll, bidir nll) summed over each row's answer tokens, both through the prefix-LM attention mask."""
    device = model.tok_emb.weight.device
    out = [None] * len(rs)
    order = sorted(range(len(rs)), key=lambda i: len(rs[i][0]) + len(rs[i][1]))
    k = 0
    while k < len(order):
        n = 1
        while k + n < len(order) and (n + 1) * (len(rs[order[k + n]][0]) + len(rs[order[k + n]][1])) <= budget:
            n += 1
        batch = order[k:k + n]
        T = max(len(rs[i][0]) + len(rs[i][1]) for i in batch)
        x = torch.zeros(len(batch), T, dtype=torch.long)
        for j, i in enumerate(batch):
            p, a = rs[i]
            x[j, :len(p) + len(a)] = torch.tensor(p + a)
        x = x.to(device)
        plen = torch.tensor([len(rs[i][0]) for i in batch], device=device)
        res = []
        for prefix in (torch.zeros_like(plen), plen):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = model.hidden(x, prefix=prefix)
                lgs = [F.linear(h[j, len(rs[i][0]) - 1:len(rs[i][0]) + len(rs[i][1]) - 1], model.tok_emb.weight).float()
                       for j, i in enumerate(batch)]
            res.append([float(-F.log_softmax(lg, -1).gather(1, torch.tensor(rs[i][1], device=device)[:, None]).sum())
                        for lg, i in zip(lgs, batch)])
        for j, i in enumerate(batch):
            out[i] = (res[0][j], res[1][j])
        k += n
    return out


def ratio_boot(d, n, clusters, gen, reps=1000):
    """sum(d) / sum(n) and its 95% interval, resampling whole clusters."""
    ids = sorted(set(clusters))
    index = {c: i for i, c in enumerate(ids)}
    cl = torch.tensor([index[c] for c in clusters])
    sd = torch.zeros(len(ids), dtype=torch.float64).index_add_(0, cl, torch.tensor(d, dtype=torch.float64))
    sn = torch.zeros(len(ids), dtype=torch.float64).index_add_(0, cl, torch.tensor(n, dtype=torch.float64))
    ix = torch.randint(len(ids), (reps, len(ids)), generator=gen)
    b = sd[ix].sum(1) / sn[ix].sum(1)
    return float(sd.sum() / sn.sum()), float(b.quantile(0.025)), float(b.quantile(0.975))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--shots", type=int, nargs="+", default=[0, 3])
    p.add_argument("--n", type=int, nargs=2, default=[10566, 4000], help="items at 0 shots: SQuAD, tables")
    p.add_argument("--n_shots", type=int, nargs=2, default=[3000, 2000], help="items with examples: SQuAD, tables")
    p.add_argument("--budget", type=int, default=8192, help="tokens per forward pass")
    p.add_argument("--out", default="")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(args.ckpt, device)
    name = Path(args.ckpt).stem
    out = {"ckpt": args.ckpt, "results": {}}
    gen = torch.Generator().manual_seed(0)
    for kind, (after, before, tr_after, tr_before) in SETS.items():
        its = {"after": load_set(after), "before": load_set(before)}
        trains = {"after": load_set(tr_after, 5000), "before": load_set(tr_before, 5000)}
        demo_ix = random.Random(0).sample(range(5000), 3)
        for shots in args.shots:
            limit = (args.n if shots == 0 else args.n_shots)[kind == "table"]
            pick = sorted(random.Random(1).sample(range(len(its["after"])), min(limit, len(its["after"]))))
            clusters = [its["after"][i].get("title") or its["after"][i]["id"].split("-")[0] for i in pick]
            res = {}
            for order in ("after", "before"):
                demos = [trains[order][i] for i in demo_ix] if shots else []
                rs = rows(tok, [its[order][i] for i in pick], demos[:shots])
                vals = nlls(model, rs, args.budget)
                res[order] = {"causal": [v[0] for v in vals], "bidir": [v[1] for v in vals],
                              "n_tok": [len(r[1]) for r in rs], "prompt_len": sum(len(r[0]) for r in rs) / len(rs)}
            key = f"{kind}-{shots}shot"
            summary = {}
            for order in ("after", "before"):
                r = res[order]
                n = r["n_tok"]
                summary[f"causal_nll_{order}"] = sum(r["causal"]) / sum(n)
                summary[f"shock_{order}"] = ratio_boot([b - c for b, c in zip(r["bidir"], r["causal"])], n, clusters, gen)
                miss = lambda v: -torch.expm1(-torch.tensor(v, dtype=torch.float64))
                dm = (miss(r["bidir"]) - miss(r["causal"])).tolist()
                summary[f"shock_miss_{order}"] = ratio_boot(dm, [1] * len(dm), clusters, gen)
            n = res["after"]["n_tok"]
            summary["order_causal"] = ratio_boot([b - a for a, b in zip(res["after"]["causal"], res["before"]["causal"])],
                                                 n, clusters, gen)
            summary["order_bidir"] = ratio_boot([b - a for a, b in zip(res["after"]["bidir"], res["before"]["bidir"])],
                                                n, clusters, gen)
            summary["items"], summary["prompt_len"] = len(pick), {o: res[o]["prompt_len"] for o in res}
            out["results"][key] = {"summary": summary, "items": res}
            f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
            print(f"{name} {key:13s} n={len(pick)}  causal nll/tok after {summary['causal_nll_after']:.3f} "
                  f"before {summary['causal_nll_before']:.3f}  shock after {f(summary['shock_after'])} "
                  f"before {f(summary['shock_before'])}  order (causal, before - after) {f(summary['order_causal'])}",
                  flush=True)
    path = Path(args.out or f"runs/13a/{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
