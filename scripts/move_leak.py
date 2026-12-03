"""Do the 2048 move words leak into a model's ordinary English? (stage 7l)

    uv run python scripts/move_leak.py ckpt/4b-anneal-m2-10b.pt ckpt/<run>.pt [...] [--samples 256] [--show 3]

Plain English uses "up", "down", "left" and "right" too, so each number is compared with the base model's:
- on held-out text (fineweb-edu val, teacher-forced): the mean probability given to the four move tokens
  (" up", " down", " left", " right"), and how often one of them is the top prediction;
- in free text: continuations of val prefixes (temperature 0.8, top-k 50, the same seed for every model), the move
  tokens per 1000 generated tokens, and the longest run of move tokens in a row (a 2048 habit would show as
  " left left up ...").
"""

import argparse
import re

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import tiles
from pinwheel.data import TokenData
from pinwheel.sample import load_checkpoint


@torch.no_grad()
def teacher_forced(model, data, moves, n_tokens):
    mass, top, n = 0.0, 0, 0
    for x, _, _ in data.val_batches(16, 1024, n_tokens, "cuda"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = F.softmax(model(x).float(), -1)
        mass += p[..., moves].sum().item()
        top += torch.isin(p.argmax(-1), moves).sum().item()
        n += x.numel()
    return mass / n, top / n


@torch.no_grad()
def free_text(model, data, samples, prefix, new):
    val = data._tokens("val")
    g = torch.Generator(device="cuda").manual_seed(0)
    starts = torch.linspace(0, len(val) - prefix - 1, samples).long().tolist()
    x = torch.from_numpy(np.stack([val[s : s + prefix] for s in starts]).astype("int64")).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = torch.stack(list(model.generate(x, new, temperature=0.8, top_k=50, generator=g)), 1)
    return x, out


def token_runs(out, moves):
    hit = torch.isin(out, moves)
    longest = 0
    for row in hit.tolist():
        run = 0
        for h in row:
            run = run + 1 if h else 0
            longest = max(longest, run)
    return 1000 * hit.float().mean().item(), longest


# Count complete coordinates; runs continue across whitespace within one continuation.
COORD = re.compile(r"\b[a-i][1-9]\b")


def coordinate_runs(texts):
    count = longest = 0
    for text in texts:
        end, run = 0, 0
        for match in COORD.finditer(text):
            run = run + 1 if text[end:match.start()].isspace() else 1
            end = match.end()
            count += 1
            longest = max(longest, run)
    return count, longest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--eval_tokens", type=int, default=1 << 20)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--prefix", type=int, default=64)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--show", type=int, default=3, help="continuations to print per model")
    ap.add_argument("--cube", action="store_true", help="also measure Rubik's cube face-token ( U/R/F/D/L/B) leakage")
    ap.add_argument("--mines", action="store_true", help="also measure Minesweeper coordinates and '#' tokens")
    ap.add_argument("--othello", action="store_true", help="also measure Othello board-cell tokens (+ X O *)")
    args = ap.parse_args()
    data = TokenData(args.data_dir)
    for path in args.ckpts:
        model, tok = load_checkpoint(path)
        moves = torch.tensor([tok.encode(" " + m).ids[0] for m in tiles.MOVES], device="cuda")
        mass, top = teacher_forced(model, data, moves, args.eval_tokens)
        x, out = free_text(model, data, args.samples, args.prefix, args.new)
        per_k, longest = token_runs(out, moves)
        print(f"{path}\tmove-token prob {100 * mass:.3f}%\ttop-1 {100 * top:.3f}%\t"
              f"free text {per_k:.2f} per 1000 tokens\tlongest run {longest}", flush=True)
        if args.cube:
            from pinwheel import cube

            c_toks = torch.tensor([tok.encode(" " + f).ids[0] for f in cube.FACES], device="cuda")
            cmass, ctop = teacher_forced(model, data, c_toks, args.eval_tokens)
            c_per_k, c_long = token_runs(out, c_toks)
            print(f"{path}\tcube-face  prob {100 * cmass:.3f}%\ttop-1 {100 * ctop:.3f}%\t"
                  f"free text {c_per_k:.2f} per 1000 tokens\tlongest run {c_long}", flush=True)
        if args.mines:
            m_toks = torch.tensor([tok.encode("#").ids[0]], device="cuda")
            mmass, mtop = teacher_forced(model, data, m_toks, args.eval_tokens)
            m_per_k, m_long = token_runs(out, m_toks)
            print(f"{path}\tmines-#    prob {100 * mmass:.3f}%\ttop-1 {100 * mtop:.3f}%\t"
                  f"free text {m_per_k:.2f} per 1000 tokens\tlongest run {m_long}", flush=True)
            # Use the same visible text as the printed continuations. Hidden end tokens
            # between moves otherwise break coordinate runs such as "a1 b2 c3".
            texts = tok.decode_batch(out.tolist(), skip_special_tokens=True)
            coords, longest = coordinate_runs(texts)
            print(f"{path}\tmines-coord\tfree text {1000*coords/out.numel():.2f} per 1000 tokens\t"
                  f"longest run {longest}", flush=True)
        if args.othello:
            o_toks = torch.tensor([tok.encode(ch).ids[0] for ch in "+XO*"], device="cuda")
            omass, otop = teacher_forced(model, data, o_toks, args.eval_tokens)
            o_per_k, o_long = token_runs(out, o_toks)
            print(f"{path}\tothello-cell prob {100 * omass:.3f}%\ttop-1 {100 * otop:.3f}%\t"
                  f"free text {o_per_k:.2f} per 1000 tokens\tlongest run {o_long}", flush=True)
        for i in range(args.show):
            print(f"  [{tok.decode(x[i, -24:].tolist())!r}] -> {tok.decode(out[i].tolist())!r}")


if __name__ == "__main__":
    main()
