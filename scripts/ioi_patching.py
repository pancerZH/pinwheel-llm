"""Validate pinwheel.patching end to end: reproduce Zhang & Nanda (ICLR 2024) on GPT-2 small IOI.

Head patching (each head's output at all positions, clean into corrupted, 500 prompts from the IOI templates of
Wang et al. 2023, mixed ABBA/BABA), with STR and GN corruption of S2 (their Table 5) and of S1 + IO (their
Table 4), scored by logit difference, probability and KL; a head is detected at 2 SD from the mean effect.
Prints our detections next to the paper's and the run baselines next to their Appendix B numbers, how often each
detection holds over resampled prompts, and whether its effect differs from zero at all (the 2-SD rule picks
outliers among the heads even when none matters).

    uv run --group interp python scripts/ioi_patching.py [--n 500] [--device cpu]
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

from pinwheel.patching import Patcher, Run, bootstrap, detect, gaussian_noise, heads, significance, sweep

# Wang et al. (2023), Appendix A: the BABA templates; ABBA swaps the first two names.
TEMPLATES = [
    "Then, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Then, [B] and [A] had a lot of fun at the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Then, [B] and [A] were working at the [PLACE]. [B] decided to give a [OBJECT] to [A]",
    "Then, [B] and [A] were thinking about going to the [PLACE]. [B] wanted to give a [OBJECT] to [A]",
    "Then, [B] and [A] had a long argument, and afterwards [B] said to [A]",
    "After [B] and [A] went to the [PLACE], [B] gave a [OBJECT] to [A]",
    "When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give it to [A]",
    "When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give the [OBJECT] to [A]",
    "While [B] and [A] were working at the [PLACE], [B] gave a [OBJECT] to [A]",
    "While [B] and [A] were commuting to the [PLACE], [B] gave a [OBJECT] to [A]",
    "After the lunch, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Afterwards, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]",
    "Then, [B] and [A] had a long argument. Afterwards [B] said to [A]",
    "The [PLACE] [B] and [A] went to had a [OBJECT]. [B] gave it to [A]",
    "Friends [B] and [A] found a [OBJECT] at the [PLACE]. [B] gave it to [A]",
]
NAMES = ("Aaron Adam Alan Alex Alice Amy Anderson Andre Andrew Andy Anna Anthony Arthur Austin Blake Brandon Brian "
         "Carl Charles Charlie Christian Christopher Clark Cole Collins Connor Crew Crystal Daniel David Dean Edward "
         "Elizabeth Emily Eric Eva Ford Frank George Georgia Graham Grant Henry Ian Jack Jacob Jake James Jane "
         "Jay Jennifer Jeremy Jessica John Jonathan Jordan Joseph Joshua Justin Kate Kelly Kevin Kyle Laura Leon "
         "Lewis Lisa Louis Luke Madison Marco Marcus Maria Mark Martin Mary Matthew Max Michael Michelle Morgan "
         "Patrick Paul Peter Prince Rachel Richard River Robert Roman Rose Ruby Russell Ryan Sarah Scott Sean "
         "Simon Stephen Steven Sullivan Taylor Thomas Tyler Victoria Warren William").split()
PLACES = "store garden restaurant school hospital office house station".split()
OBJECTS = "ring kiss bone basketball computer necklace drink snack".split()

# Zhang & Nanda (2024), Tables 5 (S2 corrupted) and 4 (S1 and IO corrupted): (positive, negative) heads.
PAPER = {
    ("S2", "STR", "ld"): ("5.5 7.9 8.6 8.10 9.9", "10.7 11.10"),
    ("S2", "STR", "prob"): ("5.5 7.9 8.6 8.10 9.9", "10.7"),
    ("S2", "STR", "kl"): ("5.5 7.9 8.6 8.10 9.9", "10.7 11.10"),
    ("S2", "GN", "ld"): ("3.0 5.5 7.9 8.6 8.10 9.9", "10.7 11.10"),
    ("S2", "GN", "prob"): ("3.0 5.5 7.9 8.6", "0.10 10.7 11.10"),
    ("S2", "GN", "kl"): ("5.5 7.9 8.6", "0.10 10.7 11.10"),
    ("S1+IO", "STR", "ld"): ("9.6 9.9 10.0", "10.7 11.10"),
    ("S1+IO", "STR", "prob"): ("9.9", ""),
    ("S1+IO", "STR", "kl"): ("9.6 9.9 10.0", "10.7 11.10"),
    ("S1+IO", "GN", "ld"): ("9.6 9.9 10.0", "10.7 11.10"),
    ("S1+IO", "GN", "prob"): ("9.6 9.9 10.0", ""),
    ("S1+IO", "GN", "kl"): ("9.6 9.9 10.0", "10.7 11.10"),
}
# Appendix B and Section 4.2: P(IO) on clean prompts and with S2 corrupted.
PAPER_PROB = {"clean": 0.481, ("S2", "GN"): 0.129, ("S2", "STR"): 0.03}


def single_tokens(tok, words):
    return [w for w in words if len(tok.encode(" " + w).ids) == 1]


def make_prompts(tok, n, seed):
    rng = random.Random(seed)
    names = single_tokens(tok, NAMES)
    places, objects = single_tokens(tok, PLACES), single_tokens(tok, OBJECTS)
    prompts = []
    for i in range(n):
        t = rng.choice(TEMPLATES)
        if i % 2:  # ABBA: the first mention order is IO, S
            t = t.replace("[B]", "[X]", 1).replace("[A]", "[B]", 1).replace("[X]", "[A]", 1)
        io, s = rng.sample(names, 2)
        text = t.replace("[PLACE]", rng.choice(places)).replace("[OBJECT]", rng.choice(objects))
        text = text.replace("[A]", io).replace("[B]", s)
        assert text.endswith(" " + io)
        prompts.append({"text": text[: -len(io) - 1], "io": io, "s": s})
    return prompts, names


def encode(tok, prompts, names, rng):
    """Clean tokens plus the STR corruptions, padded on the right, and the S1, S2 and IO positions."""
    rows = [tok.encode(p["text"]).ids for p in prompts]
    T = max(map(len, rows))
    clean = torch.zeros(len(rows), T, dtype=torch.long)
    pos = {k: torch.zeros(len(rows), dtype=torch.long) for k in ("s1", "s2", "io")}
    io_ids, s_ids = [], []
    for i, (ids, p) in enumerate(zip(rows, prompts)):
        clean[i, : len(ids)] = torch.tensor(ids)
        io, s = tok.encode(" " + p["io"]).ids[0], tok.encode(" " + p["s"]).ids[0]
        s_at = [j for j, t in enumerate(ids) if t == s]
        io_at = [j for j, t in enumerate(ids) if t == io]
        assert len(s_at) == 2 and len(io_at) == 1, p
        pos["s1"][i], pos["s2"][i], pos["io"][i] = s_at[0], s_at[1], io_at[0]
        io_ids.append(io)
        s_ids.append(s)
    end = torch.tensor([len(ids) - 1 for ids in rows])
    r, r2 = torch.tensor(io_ids), torch.tensor(s_ids)
    rows_ = torch.arange(len(rows))
    s2_str = clean.clone()
    s2_str[rows_, pos["s2"]] = r  # S2 -> IO: still a valid IOI prompt, whose answer is S
    s1io_str = clean.clone()
    name_ids = [tok.encode(" " + n).ids[0] for n in names]
    for i in range(len(rows)):  # S1 and IO -> two unrelated names; S2 stays
        a, b = rng.sample([t for t in name_ids if t not in (io_ids[i], s_ids[i])], 2)
        s1io_str[i, pos["s1"][i]], s1io_str[i, pos["io"][i]] = a, b
    return clean, end, r, r2, pos, {"S2": s2_str, "S1+IO": s1io_str}


def label(i, n_head):
    return f"{i // n_head}.{i % n_head}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="runs/interp/ioi-gpt2-small.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    tok = Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(args.device).float()
    p = Patcher(model)
    prompts, names = make_prompts(tok, args.n, args.seed)
    clean, end, r, r2, pos, str_corrupt = encode(tok, prompts, names, random.Random(args.seed + 1))
    dev = lambda x: x.to(args.device)
    std = 3 * p.embedding_std(clean)
    print(f"{args.n} prompts, {len(names)} single-token names, T={clean.size(1)}, GN std {std:.4f} (3 sigma)")

    T, D = clean.shape[1], model.config.n_embd
    g = torch.Generator().manual_seed(args.seed + 2)
    masks = {}
    for target, keys in (("S2", ["s2"]), ("S1+IO", ["s1", "io"])):
        m = torch.zeros(args.n, T, dtype=torch.bool)
        for k in keys:
            m[torch.arange(args.n), pos[k]] = True
        masks[target] = m

    clean_run = Run(dev(clean), dev(end))
    comps = heads(p.n_layer, p.n_head)
    results, report = {}, []
    for target in ("S2", "S1+IO"):
        for method in ("STR", "GN"):
            if method == "STR":
                base = Run(dev(str_corrupt[target]), dev(end))
            else:
                base = Run(dev(clean), dev(end), dev(gaussian_noise((args.n, T, D), masks[target], std, g)))
            t0 = time.time()
            res = sweep(p, base, clean_run, comps, dev(r), dev(r2), args.batch_size)
            cl, co = res["clean"], res["corrupt"]
            line = (f"[{target} {method}] clean P(IO) {cl['prob'].mean():.3f} LD {cl['ld'].mean():.3f} | "
                    f"corrupt P(IO) {co['prob'].mean():.3f} LD {co['ld'].mean():.3f} KL {co['kl'].mean():.3f}"
                    f"   ({time.time() - t0:.0f}s)")
            print(line, flush=True)
            report.append(line)
            cell = {"clean": {k: v.mean().item() for k, v in cl.items()},
                    "corrupt": {k: v.mean().item() for k, v in co.items()},
                    "effects": res["effects"], "detected": {}}
            boot, sig = bootstrap(res), significance(res)
            cell["bootstrap"], cell["significance"] = boot, sig
            index = {label(i, p.n_head): i for i in range(len(comps))}
            for metric in ("ld", "prob", "kl"):
                if all(v is None for v in res["effects"][metric]):
                    line = f"    {metric}: undefined (zero clean-corrupt gap)"
                    cell["detected"][metric] = None
                    report.append(line)
                    print(line, flush=True)
                    continue
                pos_i, neg_i = detect(res["effects"][metric])
                ours = ({label(i, p.n_head) for i in pos_i}, {label(i, p.n_head) for i in neg_i})
                paper = tuple(set(s.split()) for s in PAPER[(target, method, metric)])
                cell["detected"][metric] = {"positive": sorted(ours[0]), "negative": sorted(ours[1])}
                agree = "same" if ours == paper else "DIFF"
                # How often each head named by us or the paper is detected with that sign over 1000 resamples.
                rate = lambda side, key: " ".join(
                    f"{h}:{boot[metric][key][index[h]]:.2f}" for h in sorted(ours[side] | paper[side], key=index.get))
                line = (f"    {metric:4s} {agree:4s} ours +{sorted(ours[0], key=index.get)} "
                        f"-{sorted(ours[1], key=index.get)}"
                        + ("" if agree == "same" else f"   paper +{sorted(paper[0], key=index.get)} "
                                                      f"-{sorted(paper[1], key=index.get)}")
                        + f"\n         detected in resamples: + {rate(0, 'above')} | - {rate(1, 'below')}")
                weak = sorted((h for h in ours[0] | ours[1] if not sig[metric]["significant"][index[h]]), key=index.get)
                line += ("\n         every detection differs from 0 (sign-flip test, Bonferroni)" if not weak else
                         f"\n         NOT different from 0 (sign-flip test, Bonferroni): {weak}")
                print(line, flush=True)
                report.append(line)
            results[f"{target} {method}"] = cell
    print(f"paper: clean P(IO) {PAPER_PROB['clean']}, S2 corrupted P(IO) GN {PAPER_PROB[('S2', 'GN')]}, "
          f"STR ~{PAPER_PROB[('S2', 'STR')]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "gn_std": std, "results": results}, indent=1))
    Path(args.out).with_suffix(".txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
