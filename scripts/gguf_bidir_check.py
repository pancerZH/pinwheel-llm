"""Does llama.cpp run a prefix-bidirectional checkpoint as PyTorch does? (stage 11c, before a web deployment)

The GGUF of a checkpoint with bidir_prefix or bidir_until carries attention.causal = false (pinwheel.cpu.export): llama.cpp then
attends both ways within each batch. Run as the web player does: the prompt as one batch, then the column token
alone (reusing the cache). On held-out Othello boards, the column logits at the prompt's end and the row logits after
the column token, llama.cpp (f32) against PyTorch, max abs difference and argmax agreement; and the two ways it could
go wrong: the same weights run causally in PyTorch (the flag ignored), and prompt + column token as a single batch
(the column token inside the bidirectional part).

    uv run --group cpu python -m pinwheel.cpu export ckpt/11c-othello-bidir.pt --types
    uv run --group cpu python scripts/gguf_bidir_check.py ckpt/11c-othello-bidir.pt
    uv run --group cpu python scripts/gguf_bidir_check.py ckpt/11d-quint-bidir-canon-120k.pt \\
        --set tiles-dev-after cube8-dev mines-dev othello-canon-dev     # bidir_until: each prompt up to <|assistant|>
"""

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pinwheel.cpu import gguf_path, last_logits, llama
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import iter_set, prompt_ids
from pinwheel.tokenizer import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set", nargs="+", default=["othello-canon-dev"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ck["model_config"])
    assert cfg.bidir_prefix or cfg.bidir_until >= 0, "not a prefix-bidirectional checkpoint"
    tok = load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for name, c in (("bidir", cfg), ("causal", replace(cfg, bidir_prefix=0, bidir_until=-1))):
        models[name] = GPT(c).to(dev).eval()
        models[name].load_state_dict(ck["model"])
    llm = llama(gguf_path(Path(args.ckpt).stem, "f32"), args.threads)
    for name in args.set:
        check(name, args.n, tok, cfg, models, llm, dev)


def check(name, n, tok, cfg, models, llm, dev):
    """Logits after the prompt and after the answer's first token: llama.cpp as the web page runs it vs PyTorch."""
    items = random.Random(0).sample(list(iter_set(name)), n)
    stats = {k: [] for k in ("cpp prompt", "cpp col", "cpp one batch col", "causal prompt", "causal col")}
    agree = {k: [] for k in stats}
    for it in items:
        p = prompt_ids(tok, it["context"], it["question"])
        col = tok.encode(" " + it["answers"][0]).ids[0]  # the answer's first token
        inside = int(models["bidir"].prefix_lengths(torch.tensor([p + [col]]))[0])
        assert inside == len(p), (inside, len(p))  # the whole prompt is the bidirectional part, the answer is not
        with torch.no_grad():
            ref = {k: m(torch.tensor([p + [col]], device=dev))[0].float().cpu().numpy() for k, m in models.items()}
        llm.reset()
        llm.eval(p)
        a = last_logits(llm).copy()
        llm.eval([col])
        b = last_logits(llm).copy()
        llm.reset()
        llm.eval(p + [col])
        c = last_logits(llm).copy()
        pairs = {"cpp prompt": (a, ref["bidir"][-2]), "cpp col": (b, ref["bidir"][-1]),
                 "cpp one batch col": (c, ref["bidir"][-1]), "causal prompt": (ref["causal"][-2], ref["bidir"][-2]),
                 "causal col": (ref["causal"][-1], ref["bidir"][-1])}
        for k, (x, y) in pairs.items():
            stats[k].append(float(np.abs(x - y).max()))
            agree[k].append(int(x.argmax() == y.argmax()))
    print(f"--- {name}: {n} prompts; against PyTorch with the bidirectional prefix: max |logit diff| (mean over"
          f" prompts), argmax agreement ---")
    for k in stats:
        print(f"  {k:18s} {np.mean(stats[k]):8.4f}  {np.mean(agree[k]):.2f}")

if __name__ == "__main__":
    main()
