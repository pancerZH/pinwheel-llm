"""Reinforcement learning for reading QA (stage 5d): GRPO with a rule-based reward, F1 against the gold answer.

    uv run python -m pinwheel.grpo --base ckpt/5d-sft-a-s0.pt --run 5d-grpo-s0 --lr 3e-5

Each step takes `prompts` questions and samples `group` answers to each at temperature 1 from the current model. An
answer's advantage is its reward minus its group's mean, divided by the group's std (DeepSeekMath's GRPO): answers
better than their group's average are made more likely, worse ones less likely, and a group whose answers all score
the same gives no gradient. The loss is the clipped policy-gradient objective averaged over each answer's tokens, plus
`beta` times a KL estimate against the frozen starting model. With updates 1 each batch of samples is used for one
step, so the probability ratio is 1 and the clipping never acts: REINFORCE with the group mean as baseline. The model
sees only the rewards, never the gold answers. Saves ckpt/<run>.pt and a row of runs/grpo.tsv like pinwheel.sft.

With --curriculum (stage 6) the problems are generated as it goes (pinwheel.tasks), each task on its own ladder of
levels, starting one level above the SFT data: a task's problems are at its top level half the time (--stretch), else
at the two levels below, and the top level moves up once `promote` of the samples there were right over the last
`window` groups. It runs --steps steps; nothing but the checker's verdict ever reaches the model.

With --reward judge (stage 5e, summaries) an LLM scores each question's group of answers together, 1-10 each
(pinwheel.judge); a group the judge failed on gets no gradient, and every call goes to runs/<run>/judge.jsonl.
"""

import argparse
import copy
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel import tasks
from pinwheel.judge import score_groups
from pinwheel.model import GPT, GPTConfig
from pinwheel.qa import answer_text, answer_tokens, evaluate, load_set, normalize, prompt_ids, score_item, summarize
from pinwheel.sft import collate
from pinwheel.tokenizer import load_tokenizer
from pinwheel.train import git_sha, make_optimizers


@dataclass
class GRPOConfig:
    base: str = ""  # usually an SFT checkpoint
    run: str = ""
    note: str = ""
    seed: int = 0  # question order and sampling
    train_set: str = "squad-train-b"
    dev_set: str = "squad-dev"
    epochs: float = 1.0  # passes over the training questions
    prompts: int = 64  # questions per step
    group: int = 8  # answers sampled per question
    reward: str = "f1"  # f1, em, recall (flawed on purpose: an answer that holds the whole passage scores 1), judge
    judge_model: str = "gemini-4-neon-high"  # with reward judge: the agy model that scores
    judge_workers: int = 16  # agy calls at a time
    adv_std: bool = True  # divide the advantage by the group's std
    beta: float = 0.04  # weight of the KL to the starting model
    updates: int = 1  # optimizer steps on each batch of samples
    clip: float = 0.2
    optimizer: str = "adamw"
    lr: float = 3e-5
    muon_lr: float = 0.0  # unused with adamw; make_optimizers reads it
    weight_decay: float = 0.0
    warmup_steps: int = 10
    grad_clip: float = 1.0
    micro_tokens: int = 16384  # padded tokens per forward pass (16 full-length passages fit in 16 GB, uncompiled)
    max_new_tokens: int = 32
    eval_every: int = 100  # steps between greedy dev F1 (and a checkpoint)
    curriculum: str = ""  # generate problems of these tasks as it goes, e.g. track,mult,count (see the docstring)
    start: str = "track:7,mult:5,count:5"  # with curriculum: each task's first top level
    steps: int = 0  # with curriculum: how many steps
    stretch: float = 0.5
    promote: float = 0.7
    window: int = 64


def parse_args():
    p = argparse.ArgumentParser()
    for f in fields(GRPOConfig):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        p.add_argument(f"--{f.name}", type=kind, default=f.default)
    return GRPOConfig(**vars(p.parse_args()))


def recall(pred, gold):
    """Share of the gold answer's words that the prediction contains, however long the prediction."""
    p, g = normalize(pred).split(), normalize(gold).split()
    return sum((Counter(p) & Counter(g)).values()) / len(g) if g else float(not p)


REWARDS = {  # (prediction, item) -> reward; on a reasoning item (pinwheel.tasks) f1 and em are both 1 if it is solved
    "f1": lambda pred, it: score_item(it, pred)[1],
    "em": lambda pred, it: score_item(it, pred)[0],
    "recall": lambda pred, it: max(recall(pred, a) for a in it["answers"]),
}


class Curriculum:
    """Problems of several tasks at rising levels; see the module docstring. A mult level L is an n x m product with
    max(n, m) = L; track and count levels are pinwheel.tasks's d and k."""

    TOP = {"track": 13, "mult": 9, "count": 8}  # track: 2d letters out of 26

    def __init__(self, cfg, seed):
        self.cfg, self.rng = cfg, random.Random(seed)
        start = dict(kv.split(":") for kv in cfg.start.split(","))
        self.top = {t: int(start[t]) for t in cfg.curriculum.split(",")}
        self.recent = {t: [] for t in self.top}  # solved share of each recent group at the top level

    def level(self, task):
        top = self.top[task]
        L = top if self.rng.random() < self.cfg.stretch else self.rng.choice([top - 2, top - 1])
        if task != "mult":
            return L
        return self.rng.choice([(L, m) for m in range(1, L + 1)] + [(n, L) for n in range(1, L)])

    def draw(self, n):
        out = []
        for k in range(n):
            task = list(self.top)[k % len(self.top)]
            it = tasks.make(task, self.level(task), self.rng)
            out.append({"id": f"cur-{it['subset']}", **it})
        return out

    def update(self, items, rewards):
        """rewards: one row of group rewards per item. Returns the tasks that moved up."""
        moved = []
        for it, r in zip(items, rewards):
            t = it["task"]
            level = max(int(x) for x in re.findall(r"\d+", it["subset"]))
            if level != self.top[t]:
                continue
            self.recent[t] = (self.recent[t] + [sum(r) / len(r)])[-self.cfg.window :]
            if (len(self.recent[t]) == self.cfg.window and sum(self.recent[t]) / self.cfg.window >= self.cfg.promote
                    and self.top[t] < self.TOP[t]):
                self.top[t] += 1
                self.recent[t] = []
                moved.append(t)
        return moved

    def solved(self):
        return {t: round(sum(r) / len(r), 3) if r else None for t, r in self.recent.items()}


def advantages(rewards, group, std=True):
    """Each reward minus its group's mean (rewards come in consecutive groups), over the group's std if std."""
    r = torch.tensor(rewards, dtype=torch.float32).view(-1, group)
    a = r - r.mean(1, keepdim=True)
    if std:
        a = a / (r.std(1, correction=0, keepdim=True) + 1e-4)
    return a.flatten()


def token_logprobs(model, x, y):
    """Log-probability of every kept target (y != -100), in row-major order, and the row each one belongs to."""
    keep = y != -100
    logits = F.linear(model.hidden(x)[keep], model.tok_emb.weight).float()
    return -F.cross_entropy(logits, y[keep], reduction="none"), keep.nonzero()[:, 0]


def policy_loss(logp, old, ref, adv, rows, n_tokens, cfg):
    """Summed per-answer mean of -(clipped ratio * advantage - beta * KL), for the answers in one forward pass.

    logp, old, ref: per answer token; adv, n_tokens: per answer, indexed by rows. KL is the k3 estimate
    exp(ref - logp) - (ref - logp) - 1, which is never negative.
    """
    a = adv[rows]
    ratio = torch.exp(logp - old)
    pg = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
    per_token = -pg
    if cfg.beta:
        d = ref - logp
        per_token = per_token + cfg.beta * (torch.exp(d) - d - 1)
    return (per_token / n_tokens[rows]).sum()


def main():
    cfg = parse_args()
    assert cfg.reward in REWARDS or cfg.reward == "judge", cfg.reward
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    base = torch.load(cfg.base, map_location=device, weights_only=True)
    mcfg = GPTConfig(**base["model_config"])
    model = GPT(mcfg).to(device)
    model.load_state_dict(base["model"])
    ref = copy.deepcopy(model).eval().requires_grad_(False) if cfg.beta else None
    tok = load_tokenizer(Path(base["train_config"]["data_dir"]).parent / "tokenizer.json")
    pad = tok.token_to_id("<|pad|>")
    dev_items = load_set(cfg.dev_set)
    if cfg.curriculum:
        ladder = Curriculum(cfg, cfg.seed)
        n_items, max_steps = cfg.steps * cfg.prompts, cfg.steps
    else:
        items = load_set(cfg.train_set)
        n_items, max_steps = len(items), math.ceil(cfg.epochs * len(items) / cfg.prompts)
        order = np.concatenate([rng.permutation(len(items)) for _ in range(math.ceil(cfg.epochs) + 1)])
    params = list(model.parameters())
    optimizers = make_optimizers(model, cfg)

    run = cfg.run or time.strftime("grpo-%Y%m%d-%H%M%S")
    out = Path("runs") / run
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(
        {"grpo": asdict(cfg), "model": asdict(mcfg), "base_train": base["train_config"], "git": git_sha()}, indent=2))
    log = open(out / "log.jsonl", "a")
    judge_log = open(out / "judge.jsonl", "a") if cfg.reward == "judge" else None
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    print(f"run {run}: {n_items} questions, {max_steps} steps of {cfg.prompts} x {cfg.group} answers")

    def record(**r):
        log.write(json.dumps(r) + "\n")
        log.flush()
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)

    def dev_f1():
        with autocast:
            rows = evaluate(model, tok, dev_items, max_new_tokens=cfg.max_new_tokens)
        return rows, summarize(rows)

    def save(step):  # also midway, so a long judged run that dies keeps its last checkpoint
        Path("ckpt").mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "model_config": asdict(mcfg), "train_config": base["train_config"],
                    "grpo_config": asdict(cfg), "step": step}, Path("ckpt") / f"{run}.pt")

    t_start = time.time()
    record(step=0, dev_f1=dev_f1()[1]["f1"])
    for step in range(max_steps):
        frac = min(1.0, (step + 1) / cfg.warmup_steps)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * frac
        t0 = time.time()
        if cfg.curriculum:
            batch = ladder.draw(cfg.prompts)
        else:
            batch = [items[i] for i in order[step * cfg.prompts : (step + 1) * cfg.prompts]]
        prompts = [prompt_ids(tok, it["context"], it["question"]) for it in batch]
        with autocast:
            answers = answer_tokens(model, tok, [p for p in prompts for _ in range(cfg.group)],
                                    max_new_tokens=cfg.max_new_tokens, temperature=1.0, generator=gen)
        t_judge, judge_fail = time.time(), 0
        if cfg.reward == "judge":
            texts = [answer_text(tok, a) for a in answers]
            groups = [(it["context"], texts[k * cfg.group : (k + 1) * cfg.group]) for k, it in enumerate(batch)]
            scored = score_groups(groups, cfg.judge_model, cfg.judge_workers, judge_log,
                                  extra=[{"step": step, "id": it["id"]} for it in batch])
            judge_fail = sum(s is None for s in scored)
            rewards = [float(x) for s in scored for x in (s if s is not None else [0] * cfg.group)]
        else:
            rewards = [REWARDS[cfg.reward](answer_text(tok, a), it)
                       for it, a in zip((it for it in batch for _ in range(cfg.group)), answers)]
        t_judge = time.time() - t_judge
        if cfg.curriculum:
            for t in ladder.update(batch, torch.tensor(rewards).view(-1, cfg.group).tolist()):
                record(step=step, moved_up=t, top=dict(ladder.top))
        adv = advantages(rewards, cfg.group, cfg.adv_std).to(device)
        examples = [(p + a, len(p)) for p, a in zip((p for p in prompts for _ in range(cfg.group)),
                                                                     answers)]
        n_tokens = torch.tensor([len(a) for a in answers], device=device, dtype=torch.float32)
        chunks, cur = [], []  # forward passes of similar lengths, at most micro_tokens each with padding
        for j in sorted(range(len(examples)), key=lambda j: len(examples[j][0])):
            if cur and (len(cur) + 1) * len(examples[j][0]) > cfg.micro_tokens:
                chunks.append(cur)
                cur = []
            cur.append(j)
        chunks.append(cur)
        t_sample = time.time() - t0

        # The starting model's and the sampling model's log-probs, fixed for all updates on this batch.
        fixed = []
        with torch.no_grad(), autocast:
            for rows in chunks:
                x, y = collate(examples, rows, pad, device)
                old = token_logprobs(model, x, y)[0] if cfg.updates > 1 else None
                r = token_logprobs(ref, x, y)[0] if ref is not None else None
                fixed.append((old, r))
        stats = {"kl": 0.0, "clipped": 0.0, "logp": 0.0}
        for u in range(cfg.updates):
            for rows, (old, r) in zip(chunks, fixed):
                x, y = collate(examples, rows, pad, device)
                idx = torch.tensor(rows, device=device)
                with autocast:
                    logp, seq = token_logprobs(model, x, y)
                    o = logp.detach() if old is None else old
                    loss = policy_loss(logp, o, r, adv[idx], seq, n_tokens[idx], cfg) / len(examples)
                loss.backward()
                if u == 0:
                    d = (r - logp.detach()) if r is not None else torch.zeros_like(logp)
                    stats["kl"] += float(((torch.exp(d) - d - 1) / n_tokens[idx][seq]).sum())
                    stats["logp"] += float((logp.detach() / n_tokens[idx][seq]).sum())
                if u == cfg.updates - 1 and old is not None:
                    stats["clipped"] += float(((logp.detach() - old).exp() - 1).abs().gt(cfg.clip).float().sum())
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            for opt in optimizers:
                opt.step()
                opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            r = torch.tensor(rewards).view(-1, cfg.group)
            record(step=step, reward=r.mean().item(), same=(r.std(1, correction=0) == 0).float().mean().item(),
                   length=n_tokens.mean().item(), no_end=float(np.mean([a[-1] != tok.token_to_id("<|end|>")
                                                                        for a in answers])),
                   kl=stats["kl"] / len(examples), logp=stats["logp"] / len(examples),
                   clipped=stats["clipped"] / n_tokens.sum().item(), grad_norm=grad_norm.item(), lr_frac=frac,
                   sample_s=round(t_sample - t_judge, 2), judge_s=round(t_judge, 1), judge_fail=judge_fail,
                   step_s=round(time.time() - t0, 2), **({"top": dict(ladder.top), "solved": ladder.solved()}
                                                         if cfg.curriculum else {}))
        if (step + 1) % cfg.eval_every == 0 and step + 1 < max_steps:
            record(step=step + 1, dev_f1=dev_f1()[1]["f1"])
            save(step + 1)

    rows, s = dev_f1()
    hours = (time.time() - t_start) / 3600
    record(step=max_steps, dev_em=s["em"], dev_f1=s["f1"], hours=hours)
    with open(out / f"{cfg.dev_set}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    save(max_steps)
    table = Path("runs/grpo.tsv")
    if not table.exists():
        table.write_text("run\tdate\tgit\tbase\treward\tgroup\tbeta\tlr\tsteps\thours\tdev_em\tdev_f1\tnote\n")
    with open(table, "a") as f:
        f.write("\t".join(map(str, [run, time.strftime("%Y-%m-%d"), git_sha(), Path(cfg.base).stem, cfg.reward,
                                    cfg.group, cfg.beta, cfg.lr, max_steps, f"{hours:.2f}", f"{s['em']:.2f}",
                                    f"{s['f1']:.2f}", cfg.note])) + "\n")
    print(f"done in {hours:.2f} h: {cfg.dev_set} EM {s['em']:.2f} F1 {s['f1']:.2f}")


if __name__ == "__main__":
    main()
