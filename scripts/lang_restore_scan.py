"""Which part of the game-trained model costs language? Swapping parts between it and the base, both ways.

For each layer and module group (attention Q/K, attention V/O, FFN, the two norms), each whole layer, each group across
all layers, the embedding and the final norm:
  - restore: the game-trained model with that part put back to the base: language loss on held-out text, the share
    of the language gap (model - base) that comes back, and every game's teacher-forced exact match;
  - transplant: the base with that part taken from the game-trained model: the share of the gap it brings along.
And how far each part moved: the relative weight change |W - W_base| / |W_base|. If the cost sat in one part,
restoring it would bring the gap back and transplanting it would carry the gap over. Last, the straight line between
the two models, W_base + a (W - W_base): is there a point that keeps the games and gives language back?

    uv run python scripts/lang_restore_scan.py ckpt/10e-quint-canon-120k.pt --base ckpt/4b-anneal-m2-10b.pt \
        --out runs/interp/lang-restore-10e.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacity_map import load_ckpt, sft_eval, split_game_examples
from pinwheel.data import TokenData
from pinwheel.qa import load_set
from pinwheel.sft import encode

DEV_SETS = {"tiles": "tiles-dev-after", "cube": "cube8-dev", "mines": "mines-dev", "othello": "othello-canon-dev"}
GROUPS = {"qk": ("attn.wq", "attn.wk", "attn.q_norm", "attn.k_norm"), "vo": ("attn.wv", "attn.wo"),
          "ffn": ("mlp.w_gate", "mlp.w_up", "mlp.w_down"), "norm": ("attn_norm", "mlp_norm")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--base", default="ckpt/4b-anneal-m2-10b.pt")
    ap.add_argument("--lang_dir", default="data/tok8192/fineweb-edu")
    ap.add_argument("--n_lang_seqs", type=int, default=256)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--n_eval", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, cfg, tok = load_ckpt(args.ckpt, args.device)
    base_sd = torch.load(args.base, map_location=args.device, weights_only=True)["model"]
    own_sd = {k: v.clone() for k, v in model.state_dict().items()}
    pad = tok.token_to_id("<|pad|>")
    lang = [(x, y) for x, y, _ in TokenData(args.lang_dir).val_batches(8, args.seq_len, args.n_lang_seqs * args.seq_len, args.device)]
    games = {g: encode(tok, split_game_examples(load_set(s), 0, args.n_eval)[1]) for g, s in DEV_SETS.items()}

    @torch.no_grad()
    def measure():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
            ll = sum(model(x, y).item() for x, y in lang) / len(lang)
        out = {"lang": ll}
        for g, ex in games.items():
            out[g], out[f"{g}_em"] = sft_eval(model, ex, pad, args.micro_batch, args.device)
        return out

    def mixed(names, inside, outside):
        model.load_state_dict({k: (inside[k] if k in names else outside[k]) for k in own_sd})
        r = measure()
        model.load_state_dict(own_sd)
        return r

    own = measure()
    model.load_state_dict({k: base_sd[k] for k in own_sd})
    base = measure()
    model.load_state_dict(own_sd)
    gap = own["lang"] - base["lang"]
    configs = {}
    for l in range(cfg.n_layer):
        for gname, parts in GROUPS.items():
            configs[f"L{l} {gname}"] = {f"blocks.{l}.{p}.weight" for p in parts}
        configs[f"L{l} all"] = {k for k in own_sd if k.startswith(f"blocks.{l}.")}
    for gname, parts in GROUPS.items():
        configs[f"all {gname}"] = {f"blocks.{l}.{p}.weight" for l in range(cfg.n_layer) for p in parts}
    configs["embedding"] = {"tok_emb.weight"}
    configs["final norm"] = {"norm.weight"}
    report = {"ckpt": args.ckpt, "base_ckpt": args.base, "own": own, "base": base, "configs": {}}
    em = lambda r: "  ".join(f"{g} {100 * r[g + '_em']:5.1f}" for g in games)
    print(f"--- language loss {own['lang']:.4f} (base {base['lang']:.4f}, gap {gap:+.4f}); game exact match: {em(own)}"
          f" (base: {em(base)}) ---")
    print("  part                params  moved   restore: lang  gap back  game exact match"
          "                          transplant: gap carried")
    for name, keys in configs.items():
        r = mixed(keys, base_sd, own_sd)
        t = mixed(keys, own_sd, base_sd)
        n = sum(own_sd[k].numel() for k in keys)
        moved = (sum((own_sd[k].float() - base_sd[k].float()).pow(2).sum() for k in keys)
                 / sum(base_sd[k].float().pow(2).sum() for k in keys)).sqrt().item()
        r |= {"params": n, "moved": moved, "gap_back": (own["lang"] - r["lang"]) / gap,
              "transplant": t, "gap_carried": (t["lang"] - base["lang"]) / gap}
        report["configs"][name] = r
        print(f"  {name:16s} {n / 1e6:6.2f}M  {moved:5.2f}   {r['lang']:.4f} {100 * r['gap_back']:+8.1f}%  {em(r)}"
              f"   {100 * r['gap_carried']:+8.1f}%", flush=True)
    print("--- interpolating the whole model from the base (a = 0) to it (a = 1) ---")
    report["interpolation"] = {}
    for a in (0.25, 0.5, 0.75, 0.9, 0.95):
        model.load_state_dict({k: base_sd[k] + a * (own_sd[k] - base_sd[k]) for k in own_sd})
        r = measure()
        model.load_state_dict(own_sd)
        report["interpolation"][a] = r
        print(f"  a {a:4.2f}   lang {r['lang']:.4f} ({100 * (own['lang'] - r['lang']) / gap:+6.1f}% of the gap back)   {em(r)}",
              flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
