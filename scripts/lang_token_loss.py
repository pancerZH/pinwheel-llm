"""Where did the games cost language? Per-token loss on held-out text, base against the game-trained models.

Every model scores the same fineweb-edu val windows; each target token is put in a lexical class (digits, a single
letter, punctuation, whitespace, the start or the rest of a word) and marked if it occurs in the games' prompts or
answers. Per class: the share of tokens, each model's mean loss, the excess over the base and the class's share of
the total excess; then the excess by the position in the window, and the tokens that cost the most in total.

    uv run python scripts/lang_token_loss.py ckpt/4b-anneal-m2-10b.pt ckpt/9c-quad-fresh.pt ckpt/10e-quint-canon-120k.pt \
        ckpt/10c-othello-canon.pt --out runs/interp/lang-token-loss.json
"""

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt
from pinwheel.data import TokenData
from pinwheel.qa import iter_set, prompt_ids

GAME_SETS = ("tiles-dev-after", "cube8-dev", "mines-dev", "othello-canon-dev")
POS_BUCKETS = ((0, 64), (64, 256), (256, 1024))


def lexical(t: str) -> str:
    s = t[1:] if t.startswith("Ġ") else t
    if t in ("Ċ", "ĊĊ") or (s and set(s) <= {"Ġ", "Ċ", "ĉ"}) or s == "":
        return "whitespace"
    if s.isdigit():
        return "digits"
    if len(s) == 1 and s.isalpha():
        return "single letter"
    if not any(ch.isalnum() for ch in s):
        return "punctuation"
    if t.startswith("Ġ"):
        return "word start"
    return "word rest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="the base first")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--eval_tokens", type=int, default=2_097_152)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = TokenData(args.lang_dir)
    losses, ys = {}, None
    for path in args.ckpts:
        model, _, tok = load_ckpt(path, args.device)
        out, tgt = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            for x, y, _ in data.val_batches(args.batch, args.seq_len, args.eval_tokens, args.device):
                out.append(model(x, y, reduction="none").float().view(y.shape).cpu())
                tgt.append(y.cpu())
        losses[Path(path).stem] = torch.cat(out)
        ys = torch.cat(tgt)
        del model
        torch.cuda.empty_cache()
    names = list(losses)
    base = names[0]

    vocab = tok.get_vocab_size()
    cls_names = ["digits", "single letter", "punctuation", "whitespace", "word start", "word rest"]
    cls_of = torch.tensor([cls_names.index(lexical(tok.id_to_token(i) or "")) for i in range(vocab)])
    game_tok = Counter()
    for s in GAME_SETS:
        for it in itertools.islice(iter_set(s), 3000):
            game_tok.update(prompt_ids(tok, it["context"], it["question"]))
            game_tok.update(tok.encode(" " + it["answers"][0]).ids)
    in_game = torch.zeros(vocab, dtype=torch.bool)
    in_game[[t for t, c in game_tok.items() if c >= 20]] = True

    flat_y = ys.flatten()
    report = {"ckpts": args.ckpts, "n_tokens": len(flat_y), "classes": {}, "game_vocab": {}, "position": {}, "top": {}}
    mean = {n: losses[n].flatten() for n in names}
    excess = {n: mean[n] - mean[base] for n in names[1:]}
    print(f"--- {len(flat_y)} held-out tokens; mean loss (nats) per class, and excess over {base} with the class's share"
          " of the total excess ---")
    head = "  class           share  " + "".join(f"{n[:16]:>17s}" for n in names)
    print(head)

    def row(label, m):
        r = {"share": m.float().mean().item(), **{n: mean[n][m].mean().item() for n in names}}
        r["excess_share"] = {n: (excess[n][m].sum() / excess[n].sum()).item() for n in names[1:]}
        cells = f"{mean[base][m].mean():17.3f}" + "".join(
            f"{mean[n][m].mean():8.3f} ({100 * r['excess_share'][n]:4.1f}%)" for n in names[1:])
        print(f"  {label:14s} {100 * r['share']:5.1f}%  {cells}", flush=True)
        return r

    c = cls_of[flat_y]
    for k, cname in enumerate(cls_names):
        report["classes"][cname] = row(cname, c == k)
    g = in_game[flat_y]
    report["game_vocab"]["in game prompts"] = row("in games", g)
    report["game_vocab"]["not in games"] = row("not in games", ~g)
    pos = torch.arange(ys.size(1)).repeat(ys.size(0))
    print("--- by position in the window ---")
    for lo, hi in POS_BUCKETS:
        report["position"][f"{lo}-{hi}"] = row(f"pos {lo}-{hi}", (pos >= lo) & (pos < hi))
    for n in names[1:]:
        tot = torch.zeros(vocab).index_add_(0, flat_y, excess[n])
        cnt = torch.bincount(flat_y, minlength=vocab)
        top = tot.topk(20).indices.tolist()
        report["top"][n] = [{"token": tok.id_to_token(i), "count": int(cnt[i]), "excess_share": (tot[i] / excess[n].sum()).item(),
                             "mean_excess": (tot[i] / cnt[i]).item()} for i in top]
        print(f"--- {n}: the 20 tokens with the largest total excess (share of all excess, count, mean excess) ---")
        print("  " + ", ".join(f"{r['token']!r} {100 * r['excess_share']:.1f}% ({r['count']}, {r['mean_excess']:+.2f})"
                               for r in report["top"][n]))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
