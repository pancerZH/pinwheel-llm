"""An LLM judge for one-sentence summaries (stage 5e), called through the agy CLI (Antigravity).

    uv run python -m pinwheel.judge --runs 5e-sft-xsum 5e-grpo-judge --set xsum-test --limit 200 \\
        --model gemini-4-neon-high --name neon

score_groups() has the judge score the summaries of one article together, 1-10 each, in one agy call per article
with many calls at a time; pinwheel.grpo --reward judge uses it as the reward. The CLI scores several runs' greedy
summaries (runs/qa/<run>/<set>.jsonl, from pinwheel.qa) and the human reference blind, in a shuffled order, and
writes runs/judge/<name>-<set>.jsonl. Every call is logged with its scores, time and tokens.
"""

import argparse
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pinwheel.bench import paired_diff_test
from pinwheel.qa import load_set

RUBRIC = """You are grading one-sentence summaries of a news article. Score each summary from 1 to 10 for how well \
it tells a reader what the article is about:
10 = accurate, states the article's main point, one fluent sentence;
5 = partly right: a side detail instead of the main point, or the main point with an error;
1 = unrelated to the article, false, not a sentence, or repetitive.
A claim that the article does not support counts against the summary. Grade each summary on its own; do not reward \
length. Do not use any tools. Answer only with the JSON object."""
SCHEMA = json.dumps({"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "integer"}}},
                     "required": ["scores"]})
WORKDIR = Path("runs/agy-judge")  # agy's workspace: empty, the judge needs no files


def judge_prompt(article, summaries):
    lines = "\n".join(f"{i}. {s if s.strip() else '(empty)'}" for i, s in enumerate(summaries, start=1))
    return f"{RUBRIC}\n\nArticle:\n{article}\n\nSummaries:\n{lines}\n"


def call_agy(prompt, model, timeout=600):
    """One print-mode agy turn; its JSON output. The MindSlice plugin is isolated so the judge sees no memory."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTIGRAVITY_", "MINDSLICE_", "PLUGIN_"))}
    env["MINDSLICE_PLUGIN_ISOLATE"] = "1"
    WORKDIR.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["agy", "-p", prompt, "--model", model, "--output-format", "json", "--json-schema", SCHEMA,
                        "--disable-slash-commands"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=timeout, env=env, cwd=WORKDIR)
    return json.loads(r.stdout)


def parse_scores(out, n):
    """The n scores in an agy reply, or None if they are missing, the wrong number or outside 1-10."""
    scores = (out or {}).get("structured_output", {}).get("scores") if isinstance(out, dict) else None
    if not isinstance(scores, list) or len(scores) != n:
        return None
    if not all(isinstance(s, int) and 1 <= s <= 10 for s in scores):
        return None
    return scores


def score_one(article, summaries, model, tries=3, call=call_agy, wait=10):
    """(scores, info) for the summaries of one article; scores is None if every try failed."""
    info = {"tries": 0, "errors": []}
    t0 = time.time()
    for k in range(tries):
        info["tries"] = k + 1
        try:
            out = call(judge_prompt(article, summaries), model)
        except Exception as e:  # timeout, a crash, output that is not JSON
            out, err = None, f"{type(e).__name__}: {str(e)[:200]}"
        else:
            err = None if parse_scores(out, len(summaries)) else f"bad reply: {str(out)[:200]}"
        if err is None:
            info.update(seconds=round(time.time() - t0, 1), usage=out.get("usage"))
            return parse_scores(out, len(summaries)), info
        info["errors"].append(err)
        if k + 1 < tries:
            time.sleep(min(60, wait * 2**k))
    info["seconds"] = round(time.time() - t0, 1)
    return None, info


def score_groups(groups, model, workers=16, log=None, extra=None):
    """Scores for each (article, summaries) pair, judged in parallel; None for a group whose calls all failed."""
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda g: score_one(g[0], g[1], model), groups))
    if log is not None:
        for k, ((_, summaries), (scores, info)) in enumerate(zip(groups, results)):
            log.write(json.dumps({**(extra[k] if extra else {}), "summaries": summaries, "scores": scores,
                                  **info}) + "\n")
        log.flush()
    return [scores for scores, _ in results]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="runs whose greedy summaries are in runs/qa/<run>/")
    p.add_argument("--set", default="xsum-test")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--model", default="gemini-4-neon-high")
    p.add_argument("--name", required=True, help="output: runs/judge/<name>-<set>.jsonl")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    items = load_set(args.set, args.limit)
    preds = {run: {r["id"]: r["pred"] for r in map(json.loads, open(Path("runs/qa") / run / f"{args.set}.jsonl"))}
             for run in args.runs}
    names = [*args.runs, "reference"]
    groups, orders = [], []
    for it in items:
        texts = {**{run: preds[run][it["id"]] for run in args.runs}, "reference": it["answers"][0]}
        order = names[:]
        random.Random(it["id"]).shuffle(order)  # the same blind order for every judge
        groups.append((it["context"], [texts[n] for n in order]))
        orders.append(order)
    out = Path("runs/judge")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / f"{args.name}-{args.set}.calls.jsonl", "w") as log:
        scored = score_groups(groups, args.model, args.workers, log,
                              extra=[{"id": it["id"], "order": o} for it, o in zip(items, orders)])
    rows = [{"id": it["id"], "scores": dict(zip(o, s))} for it, o, s in zip(items, orders, scored) if s is not None]
    with open(out / f"{args.name}-{args.set}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{args.model} on {args.set}: {len(rows)} of {len(items)} articles scored ({time.time() - t0:.0f} s)")
    for n in names:
        s = [r["scores"][n] for r in rows]
        print(f"  {n:28s} mean {sum(s) / len(s):.2f}")
    for n in names[1:]:
        d, se, pv = paired_diff_test([r["scores"][names[0]] for r in rows], [r["scores"][n] for r in rows])
        print(f"  {n} - {names[0]}: {d:+.2f} ± {1.96 * se:.2f}  p {pv:.3g}")


if __name__ == "__main__":
    main()
