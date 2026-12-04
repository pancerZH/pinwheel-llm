"""Run a checkpoint on the CPU with llama.cpp (stage 5f). Needs the cpu group: uv sync --group cpu.

    uv run python -m pinwheel.cpu export ckpt/<run>.pt               # runs/gguf/<run>-{f32,q8_0,q5_0,q4_0}.gguf
    uv run python -m pinwheel.cpu check ckpt/<run>.pt --set squad-val
    uv run python -m pinwheel.cpu speed ckpt/<run>.pt --set squad-val
    uv run python -m pinwheel.cpu ask runs/gguf/<run>-q4_0.gguf --context passage.txt --question "Who ...?"

export writes the model as a GGUF file of llama.cpp's qwen3 architecture (a Llama with an RMSNorm on each head's
queries and keys before rotate-half RoPE, and a head tied to the embedding unless given: the same model as ours),
with the tokenizer, and quantizes it with llama.cpp. Each quantized file is also turned back into a PyTorch
checkpoint, ckpt/<run>-<type>.pt, holding the float values its weights round to, so pinwheel.qa / eval / bench
score it on the GPU. llama.cpp also rounds the activations to 8 bits for its int dot products, which those
checkpoints do not: check compares llama.cpp on the CPU with the checkpoint on the GPU.
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch

TYPES = ("q8_0", "q5_0", "q4_0")  # blocks of 32: k-quants want rows of 256, and d_model = 640, d_ff = 1728
OUT = Path("runs/gguf")


def gguf_names(cfg):
    """PyTorch state-dict name -> GGUF tensor name."""
    names = {"tok_emb.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}
    parts = {"attn_norm": "attn_norm", "attn.wq": "attn_q", "attn.wk": "attn_k", "attn.wv": "attn_v",
             "attn.wo": "attn_output", "attn.q_norm": "attn_q_norm", "attn.k_norm": "attn_k_norm",
             "mlp_norm": "ffn_norm", "mlp.w_gate": "ffn_gate", "mlp.w_up": "ffn_up", "mlp.w_down": "ffn_down"}
    for i in range(cfg["n_layer"]):
        names.update({f"blocks.{i}.{a}.weight": f"blk.{i}.{b}.weight" for a, b in parts.items()})
    return names


def gguf_path(run, typ):
    return OUT / f"{run}-{typ}.gguf"


def write_f32(ckpt_path, out, name=None, license=None):
    import gguf

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["model_config"]
    if cfg["arch"] != "llama" or not cfg["qk_norm"] or cfg["n_loop"] != 1 or cfg["mtp"]:
        raise ValueError("only the v1 recipe maps onto qwen3: llama arch, QK-Norm, no loop")
    w = gguf.GGUFWriter(str(out), "qwen3")
    if name:
        w.add_name(name)
    if license:
        w.add_license(license)
    w.add_context_length(cfg["max_seq_len"])
    w.add_embedding_length(cfg["d_model"])
    w.add_block_count(cfg["n_layer"])
    w.add_feed_forward_length(cfg["d_ff"])
    w.add_head_count(cfg["n_head"])
    w.add_head_count_kv(cfg["n_kv_head"])
    w.add_key_length(cfg["d_model"] // cfg["n_head"])
    w.add_value_length(cfg["d_model"] // cfg["n_head"])
    w.add_rope_freq_base(cfg["rope_base"])
    w.add_layer_norm_rms_eps(1e-6)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    if cfg.get("bidir_prefix") or cfg.get("bidir_until", -1) >= 0:
        # A prefix LM (stage 11c): llama.cpp then runs a whole batch non-causally, so the prompt must go in as one batch
        # (n_ubatch >= its length) and every later token one at a time, which sees the whole cache either way.
        w.add_causal_attention(False)

    tj = json.loads((Path(ckpt["train_config"]["data_dir"]).parent / "tokenizer.json").read_text())
    vocab = tj["model"]["vocab"]
    tokens = [""] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    special = {a["id"] for a in tj["added_tokens"] if a["special"]}
    w.add_tokenizer_model("gpt2")  # byte-level BPE
    w.add_tokenizer_pre("starcoder")  # single digits, then the GPT-2 regex: our pre-tokenizer
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.CONTROL if i in special else gguf.TokenType.NORMAL for i in range(len(tokens))])
    w.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]])
    w.add_bos_token_id(vocab["<|bos|>"])
    w.add_eos_token_id(vocab["<|end|>"])
    w.add_add_bos_token(False)

    names = gguf_names(cfg)
    for k, v in ckpt["model"].items():
        if not k.startswith("mtp."):
            w.add_tensor(names[k], v.float().numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def quantize_gguf(src, dst, typ, threads=12):
    import llama_cpp

    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = getattr(llama_cpp, f"LLAMA_FTYPE_MOSTLY_{typ.upper()}")
    params.nthread = threads
    if llama_cpp.llama_model_quantize(str(src).encode(), str(dst).encode(), ctypes.byref(params)) != 0:
        raise RuntimeError(f"llama.cpp could not quantize {src} to {typ}")


def to_checkpoint(gguf_file, ckpt_path, out):
    """A PyTorch checkpoint with the float values of a GGUF file's (rounded) weights; returns their types."""
    import gguf
    from gguf.quants import dequantize

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    back = {g: k for k, g in gguf_names(ckpt["model_config"]).items()}
    model, types = dict(ckpt["model"]), {}
    for t in gguf.GGUFReader(str(gguf_file)).tensors:
        k = back[t.name]
        model[k] = torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)).view(model[k].shape)
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + t.n_elements
    torch.save({**ckpt, "model": model, "gguf": str(gguf_file)}, out)
    return types


def export(ckpt_path, types, name=None, license=None):
    run = Path(ckpt_path).stem
    OUT.mkdir(parents=True, exist_ok=True)
    f32 = gguf_path(run, "f32")
    write_f32(ckpt_path, f32, name, license)
    print(f"{f32}: {f32.stat().st_size / 1e6:.1f} MB")
    for typ in types:
        q = gguf_path(run, typ)
        quantize_gguf(f32, q, typ)
        out = Path("ckpt") / f"{run}-{typ}.pt"
        mix = to_checkpoint(q, ckpt_path, out)
        total = sum(mix.values())
        print(f"{q}: {q.stat().st_size / 1e6:.1f} MB, weights "
              + ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in sorted(mix.items(), key=lambda kv: -kv[1]))
              + f"; floats in {out}")


def llama(gguf_file, threads, logits_all=False, n_ctx=1024):
    from llama_cpp import Llama

    return Llama(model_path=str(gguf_file), n_ctx=n_ctx, n_batch=n_ctx, n_ubatch=n_ctx, n_threads=threads,
                 n_threads_batch=threads, logits_all=logits_all, verbose=False)


def last_logits(llm):
    """Logits after the last token evaluated (llm.scores is only kept up to date with logits_all)."""
    import llama_cpp

    return np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(llm.ctx, -1), shape=(llm.n_vocab(),))


def llama_greedy(llm, prompt, max_new_tokens, end):
    llm.reset()
    llm.eval(prompt)
    out = []
    for _ in range(max_new_tokens):
        t = int(np.argmax(last_logits(llm)))
        out.append(t)
        if t == end:
            break
        llm.eval([t])
    return out


@torch.no_grad()
def check(ckpt_path, types, data_dir, n_windows, qa_set, limit, threads):
    """llama.cpp on the CPU against the same rounded weights in PyTorch on the GPU (bfloat16, as the evals run)."""
    from pinwheel.data import TokenData
    from pinwheel.qa import MAX_ANSWER_TOKENS, answer_text, evaluate, load_set, prompt_ids, score, summarize
    from pinwheel.quant import window_losses
    from pinwheel.sample import load_checkpoint

    run = Path(ckpt_path).stem
    T = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_config"]["max_seq_len"]
    val = TokenData(data_dir)._tokens("val")
    windows = torch.from_numpy(np.stack([val[i * T : (i + 1) * T + 1] for i in range(n_windows)]).astype(np.int64))
    items = load_set(qa_set, limit) if qa_set else []
    for typ in ["f32", *types]:
        llm = llama(gguf_path(run, typ), threads, logits_all=True)
        lc = []
        for wnd in windows:
            llm.reset()
            llm.eval(wnd[:-1].tolist())
            logits = torch.from_numpy(np.array(llm.scores[:T], dtype=np.float32))
            lc.append(torch.nn.functional.cross_entropy(logits, wnd[1:]))
        lc = torch.stack(lc)
        gpu, tok = load_checkpoint(ckpt_path if typ == "f32" else Path("ckpt") / f"{run}-{typ}.pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = window_losses(gpu, windows.cuda()).cpu()
        print(f"{typ:5s} val loss over {n_windows} windows: llama.cpp {lc.mean():.4f}  gpu {lg.mean():.4f}  "
              f"diff {(lc - lg).mean():+.4f} (max per window {(lc - lg).abs().max():.4f})")
        if items:
            end = tok.token_to_id("<|end|>")
            preds = [answer_text(tok, llama_greedy(llm, prompt_ids(tok, it["context"], it["question"]),
                                                   MAX_ANSWER_TOKENS, end)) for it in items]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rg = evaluate(gpu, tok, items, batch_size=64)
            f1c = 100 * np.mean([score(p, it["answers"])[1] for p, it in zip(preds, items)])
            same = np.mean([p == r["pred"] for p, r in zip(preds, rg)])
            print(f"{'':5s} {qa_set} first {len(items)}: F1 llama.cpp {f1c:.2f}  gpu {summarize(rg)['f1']:.2f}  "
                  f"same answer {same:.3f}")
        del gpu, llm
        torch.cuda.empty_cache()


def speed(ckpt_path, types, prompt_len, new_tokens, threads, reps, qa_set=None, limit=50):
    """Batch-1 CPU latency in llama.cpp: the prompt (time to first token), then greedy decoding; with a QA set,
    also the time to answer each of its first questions."""
    from pinwheel.qa import MAX_ANSWER_TOKENS, load_set, prompt_ids
    from pinwheel.tokenizer import load_tokenizer

    run = Path(ckpt_path).stem
    tok = load_tokenizer("data/tok8192/tokenizer.json")
    prompts = [prompt_ids(tok, it["context"], it["question"]) for it in load_set(qa_set, limit)] if qa_set else []
    ids = torch.randint(100, 8000, (prompt_len,), generator=torch.Generator().manual_seed(0)).tolist()
    print(f"llama.cpp on the CPU, {threads} threads, prompt {prompt_len} tokens, then {new_tokens} greedy tokens, "
          f"best of {reps}")
    for typ in ["f32", *types]:
        f = gguf_path(run, typ)
        llm = llama(f, threads)
        first, per_token = [], []
        for _ in range(reps + 1):  # the first round warms up
            t0 = time.perf_counter()
            llm.reset()
            llm.eval(ids)
            t = int(np.argmax(last_logits(llm)))
            t1 = time.perf_counter()
            for _ in range(new_tokens - 1):
                llm.eval([t])
                t = int(np.argmax(last_logits(llm)))
            t2 = time.perf_counter()
            first.append(t1 - t0)
            per_token.append((t2 - t1) / (new_tokens - 1))
        first, per_token = min(first[1:]), min(per_token[1:])
        line = (f"  {typ:5s} file {f.stat().st_size / 1e6:5.1f} MB  first token {1000 * first:6.1f} ms"
                f"  then {1000 * per_token:5.2f} ms/token ({1 / per_token:5.0f} tok/s)")
        if prompts:
            end = tok.token_to_id("<|end|>")
            t0 = time.perf_counter()
            n_out = sum(len(llama_greedy(llm, p, MAX_ANSWER_TOKENS, end)) for p in prompts)
            per_q = (time.perf_counter() - t0) / len(prompts)
            line += (f"  |  {qa_set} {len(prompts)} questions ({np.mean([len(p) for p in prompts]):.0f} prompt tokens,"
                     f" {n_out / len(prompts):.1f} answer tokens): {1000 * per_q:.0f} ms each")
        print(line)
        del llm


def ask(gguf_file, context, question, threads):
    """Answer a question about a passage on the CPU, with the time it took."""
    from pinwheel.qa import MAX_ANSWER_TOKENS, answer_text, prompt_ids
    from pinwheel.tokenizer import load_tokenizer

    tok = load_tokenizer("data/tok8192/tokenizer.json")
    t0 = time.perf_counter()
    llm = llama(gguf_file, threads)
    t1 = time.perf_counter()
    prompt = prompt_ids(tok, " ".join(context.split()), question)
    answer = answer_text(tok, llama_greedy(llm, prompt, MAX_ANSWER_TOKENS, tok.token_to_id("<|end|>")))
    t2 = time.perf_counter()
    print(answer)
    print(f"({len(prompt)} prompt tokens; load {1000 * (t1 - t0):.0f} ms, answer {1000 * (t2 - t1):.0f} ms, "
          f"{threads} threads)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("export", "check", "speed", "ask"))
    p.add_argument("ckpt", help="a checkpoint, or for ask a .gguf file")
    p.add_argument("--types", nargs="+", default=list(TYPES))
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--data_dir", default="data/tok8192/fineweb-edu", help="check: its val.bin")
    p.add_argument("--windows", type=int, default=8, help="check: val windows of max_seq_len tokens")
    p.add_argument("--set", help="check / speed: also greedy answers on this QA set")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--context", help="ask: a file with the passage")
    p.add_argument("--question", help="ask: the question")
    p.add_argument("--name", help="export: the model name in the GGUF metadata")
    p.add_argument("--license", help="export: the license in the GGUF metadata, e.g. cc-by-sa-4.0")
    p.add_argument("--prompt_len", type=int, default=512)
    p.add_argument("--new_tokens", type=int, default=128)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    if args.command == "export":
        export(args.ckpt, args.types, args.name, args.license)
    elif args.command == "check":
        check(args.ckpt, args.types, args.data_dir, args.windows, args.set, args.limit, args.threads)
    elif args.command == "speed":
        speed(args.ckpt, args.types, args.prompt_len, args.new_tokens, args.threads, args.reps, args.set, args.limit)
    else:
        ask(args.ckpt, Path(args.context).read_text(), args.question, args.threads)


if __name__ == "__main__":
    main()
