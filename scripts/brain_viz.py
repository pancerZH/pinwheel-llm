"""Brain view (prototype): a quantized GGUF run on the CPU in numpy, recording every block's output and every MLP
neuron for each token, shown as a glowing 3D brain (scripts/brain_template.html -> runs/brain/).

    uv run --group cpu python scripts/brain_viz.py check runs/gguf/5f-base-q4_0.gguf   # numpy against llama.cpp
    uv run --group cpu python scripts/brain_viz.py build runs/gguf/5f-base-q4_0.gguf   # runs/brain/index.html

The numpy forward uses the GGUF's own rounded weights, so it is the quantized model; llama.cpp also rounds the
activations to 8 bits, so the two agree closely but not exactly. Causal models only (not the prefix-LM ones).

Each unit's brightness is its z-score against calibration tokens from the validation set: the residual stream as
what each block writes into it (block output minus input; the embedding for the innermost shell), so the huge
channels and the growth of the stream with depth do not drown everything else, and each MLP neuron's
silu(gate) * up. Layout: a residual channel keeps one direction in every layer (a radial column from the core to the
surface), and units that light up together sit close (a force layout on the sphere over the correlations of |z|).
On 5f-base that groups the MLP neurons a little (those lit on the same token sit 81 degrees apart on average, against
90 placed at random); the residual channels do not group at all, so their layer only comes out evenly spread.
"""

import argparse
import base64
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # the GPUs and most cores stay with the experiments

import numpy as np

from pinwheel.tokenizer import load_tokenizer

PROMPTS = [
    "The human brain is made of billions of nerve cells called neurons. Each neuron",
    "Photosynthesis is the process by which plants use sunlight to make food. In photosynthesis, plants use",
    "Once upon a time, there was a little girl named Lily. One day, she",
]
Z_SCALE = 8  # z-scores go into the page as int8 at this many steps per unit (|z| up to 15.9)


def load(path):
    import gguf
    from gguf.quants import dequantize

    r = gguf.GGUFReader(str(path))
    val = lambda k: r.fields[k].parts[r.fields[k].data[0]][0]  # noqa: E731
    if "qwen3.attention.causal" in r.fields and not val("qwen3.attention.causal"):
        raise ValueError("a prefix LM: this forward is causal only")
    cfg = {"d": int(val("qwen3.embedding_length")), "L": int(val("qwen3.block_count")),
           "ff": int(val("qwen3.feed_forward_length")), "H": int(val("qwen3.attention.head_count")),
           "KV": int(val("qwen3.attention.head_count_kv")), "base": float(val("qwen3.rope.freq_base"))}
    W = {t.name: np.asarray(dequantize(t.data, t.tensor_type), np.float32).reshape(tuple(reversed(t.shape.tolist())))
         for t in r.tensors}
    return cfg, W


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def rope(x, cos, sin):
    a, b = np.split(x, 2, -1)
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


def forward(cfg, W, ids):
    """Logits (T, V), the residual stream after the embedding and each block (T, L + 1, d), MLP neurons (T, L, ff)."""
    T, d, H, KV = len(ids), cfg["d"], cfg["H"], cfg["KV"]
    hd = d // H
    ang = np.outer(np.arange(T), 1.0 / cfg["base"] ** (np.arange(0, hd, 2) / hd))
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
    x = W["token_embd.weight"][ids]
    res, mlp = [x], []
    for i in range(cfg["L"]):
        w = lambda n: W[f"blk.{i}.{n}.weight"]  # noqa: E731
        h = rms(x, w("attn_norm"))
        q = (h @ w("attn_q").T).reshape(T, H, hd).transpose(1, 0, 2)
        k = (h @ w("attn_k").T).reshape(T, KV, hd).transpose(1, 0, 2)
        v = (h @ w("attn_v").T).reshape(T, KV, hd).transpose(1, 0, 2)
        q, k = rope(rms(q, w("attn_q_norm")), cos, sin), rope(rms(k, w("attn_k_norm")), cos, sin)
        k, v = np.repeat(k, H // KV, 0), np.repeat(v, H // KV, 0)  # query head j reads key head j // (H / KV)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask
        a = np.exp(s - s.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(1, 0, 2).reshape(T, d) @ w("attn_output").T
        h = rms(x, w("ffn_norm"))
        g, u = h @ w("ffn_gate").T, h @ w("ffn_up").T
        m = g / (1 + np.exp(-g)) * u
        x = x + m @ w("ffn_down").T
        res.append(x)
        mlp.append(m)
    return rms(x, W["output_norm.weight"]) @ W["token_embd.weight"].T, np.stack(res, 1), np.stack(mlp, 1)


def shells(res):
    """What each shell shows: the embedding, then what every block wrote into the residual stream."""
    return np.concatenate([res[:, :1], np.diff(res, axis=1)], 1)


def val_windows(n, length, seed=0):
    tokens = np.memmap("data/tok8192/fineweb-edu/val.bin", dtype=np.uint16, mode="r")
    starts = np.random.default_rng(seed).choice(len(tokens) - length, n, replace=False)
    return [np.asarray(tokens[s : s + length], np.int64) for s in sorted(starts)]


def check(gguf_file, n, length, threads):
    from llama_cpp import Llama

    cfg, W = load(gguf_file)
    llm = Llama(model_path=str(gguf_file), n_ctx=length, n_batch=length, n_ubatch=length, n_threads=threads,
                n_threads_batch=threads, logits_all=True, verbose=False)
    for ids in val_windows(n, length, seed=1):
        ours = forward(cfg, W, ids)[0]
        llm.reset()
        llm.eval(ids.tolist())
        ref = np.array(llm.scores[:length], np.float32)
        ce = lambda z: float(np.mean(np.log(np.exp(z[:-1] - z[:-1].max(-1, keepdims=True)).sum(-1))  # noqa: E731
                                     + z[:-1].max(-1) - z[np.arange(length - 1), ids[1:]]))
        print(f"top-1 same {np.mean(ours.argmax(-1) == ref.argmax(-1)):.3f}  max |logit diff| "
              f"{np.abs(ours - ref).max():.3f}  loss numpy {ce(ours):.4f}  llama.cpp {ce(ref):.4f}")


def sphere_layout(C, seed, k=10, steps=300, pull=1.0):
    """Unit vectors for units with correlation matrix C: each is pulled toward its k most correlated units (by |r|)
    and all push each other apart, so correlated units sit close and the whole sphere is covered evenly. Starts
    from the spectral embedding of that k-nearest graph, which keeps the large-scale structure. A stronger pull
    leaves holes and gathers no more of the units lit together."""
    n = len(C)
    A = np.abs(C)
    np.fill_diagonal(A, 0)
    nb = np.argsort(-A, 1)[:, :k]
    G = np.zeros((n, n))
    G[np.arange(n)[:, None], nb] = 1
    G = np.maximum(G, G.T)
    deg = G.sum(1)
    vec = np.linalg.eigh(np.eye(n) - G / np.sqrt(deg[:, None] * deg[None]))[1]
    P = vec[:, 1:4] / np.sqrt(deg)[:, None]
    P = (P - P.mean(0)) / P.std(0) + 0.05 * np.random.default_rng(seed).standard_normal((n, 3))
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    for s in range(steps):
        w = 1 / (2 - 2 * P @ P.T + 1e-3)  # 1 / squared distance
        np.fill_diagonal(w, 0)
        push = (P * w.sum(1, keepdims=True) - w @ P) / n
        P = P + (0.2 * (1 - s / steps) + 0.01) * (push + pull * (P[nb].mean(1) - P))
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    return P


def knn_spread(P, C, k=10):
    """Mean angle (degrees) to each unit's k most correlated units, and to k random ones."""
    A = np.abs(C)
    np.fill_diagonal(A, 0)
    nb = np.argsort(-A, 1)[:, :k]
    ang = lambda j: np.degrees(np.arccos(np.clip((P[:, None] * P[j]).sum(-1), -1, 1))).mean()  # noqa: E731
    return ang(nb), ang(np.random.default_rng(0).integers(0, len(P), nb.shape))


def generate(cfg, W, ids, n, rng, temperature=0.7, top_k=40, stop=()):
    ids = list(ids)
    for _ in range(n):
        z = forward(cfg, W, np.array(ids))[0][-1] / temperature
        top = np.argsort(-z)[:top_k]
        p = np.exp(z[top] - z[top].max())
        t = int(rng.choice(top, p=p / p.sum()))
        ids.append(t)
        if t in stop:
            break
    return ids


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def build(gguf_file, out, n_windows, length, new_tokens, seed):
    cfg, W = load(gguf_file)
    tok = load_tokenizer("data/tok8192/tokenizer.json")
    bos, end = tok.token_to_id("<|bos|>"), tok.token_to_id("<|end|>")

    # Calibration: the mean and spread of every unit, and which units move together. The first positions of a
    # window and BOS tokens become attention sinks with huge activations, so they stay out.
    S, M = [], []
    for ids in val_windows(n_windows, length):
        _, res, mlp = forward(cfg, W, ids)
        keep = (np.arange(length) >= 8) & (ids != bos)
        S.append(shells(res)[keep])
        M.append(mlp[keep])
    S, M = np.concatenate(S), np.concatenate(M)  # (N, L + 1, d), (N, L, ff)
    s_mu, s_sd, m_mu, m_sd = S.mean(0), S.std(0) + 1e-6, M.mean(0), M.std(0) + 1e-6
    S, M = (S - s_mu) / s_sd, (M - m_mu) / m_sd
    print(f"calibration: {len(S)} tokens from {n_windows} validation windows of {length}")

    # One direction per residual channel, so correlate over all shells; |z|, as brightness is |z|.
    C = np.corrcoef(np.abs(S).reshape(-1, cfg["d"]).T)
    dirs = [sphere_layout(C, seed)]
    near, far = knn_spread(dirs[0], C)
    print(f"residual layout: {near:.0f} deg to its 10 most correlated channels, {far:.0f} to random ones")
    for i in range(cfg["L"]):
        C = np.corrcoef(np.abs(M[:, i]).T)
        dirs.append(sphere_layout(C, seed + 1 + i))
        near, far = knn_spread(dirs[-1], C)
        print(f"MLP {i + 1} layout: {near:.0f} deg to its 10 most correlated neurons, {far:.0f} to random ones")

    rng = np.random.default_rng(seed)
    seqs = []
    for prompt in PROMPTS:
        p = [bos] + tok.encode(prompt).ids
        ids = np.array(generate(cfg, W, p, new_tokens, rng, stop=(bos, end)))
        logits, res, mlp = forward(cfg, W, ids)
        z = np.concatenate([((shells(res) - s_mu) / s_sd).reshape(len(ids), -1),
                            ((mlp - m_mu) / m_sd).reshape(len(ids), -1)], 1)[1:]  # BOS is not shown
        q = np.exp(logits - logits.max(-1, keepdims=True))
        q /= q.sum(-1, keepdims=True)
        preds = [[[tok.decode([int(t)]), round(float(q[i, t]), 4)] for t in np.argsort(-q[i])[:5]]
                 for i in range(1, len(ids))]
        seqs.append({"tokens": [tok.decode([int(t)]) for t in ids[1:]], "prompt": len(p) - 1, "preds": preds,
                     "vals": b64(np.clip(np.round(z * Z_SCALE), -127, 127).astype(np.int8))})
        print(f"{len(ids) - 1} tokens: {tok.decode(ids[1:].tolist())!r}")

    payload = {"model": Path(gguf_file).stem, "L": cfg["L"], "d": cfg["d"], "ff": cfg["ff"], "scale": Z_SCALE,
               "calib": len(S), "dirs": b64(np.round(np.concatenate(dirs) * 32767).astype(np.int16)), "seqs": seqs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "brain-data.js").write_text("window.BRAIN=" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                                       + ";\n", encoding="utf-8")
    shutil.copy(Path(__file__).with_name("brain_template.html"), out / "index.html")
    print(f"{out / 'index.html'} (+ brain-data.js, {(out / 'brain-data.js').stat().st_size / 1e6:.1f} MB)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("check", "build"))
    p.add_argument("gguf", help="a causal model's GGUF, e.g. runs/gguf/5f-base-q4_0.gguf")
    p.add_argument("--out", type=Path, default=Path("runs/brain"))
    p.add_argument("--windows", type=int, default=16, help="validation windows for calibration (check: compared)")
    p.add_argument("--length", type=int, default=256, help="tokens per window")
    p.add_argument("--new_tokens", type=int, default=40, help="sampled after each prompt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4, help="check: llama.cpp threads")
    args = p.parse_args()
    if args.command == "check":
        check(args.gguf, min(args.windows, 4), args.length, args.threads)
    else:
        build(args.gguf, args.out, args.windows, args.length, args.new_tokens, args.seed)


if __name__ == "__main__":
    main()
