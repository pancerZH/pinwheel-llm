"""Pretraining loop. Every TrainConfig field is also a command-line flag:

    uv run python -m pinwheel.train --data_dir data/tok8192/tinystories --max_tokens 5e8 --note "v0 tinystories"

Writes runs/<run>/{config.json,log.jsonl,samples.md}, ckpt/<run>.pt and a line in runs/results.tsv.
"""

import argparse
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pinwheel.bench import append_bench_row, run_benchmarks
from pinwheel.data import TokenData
from pinwheel.eval import evaluate_bpb
from pinwheel.model import GPT, GPTConfig
from pinwheel.muon import Muon
from pinwheel.sample import complete
from pinwheel.tokenizer import load_tokenizer, token_byte_lengths


@dataclass
class TrainConfig:
    data_dir: str = "data/tok8192/tinystories"
    run: str = ""  # run name; defaults to a timestamp
    note: str = ""  # one line for results.tsv: what this run changes
    seed: int = 0
    data_seed: int = -1  # seed of the training-window order; -1 uses seed (seed alone sets the init then)
    sequential: bool = False  # read train.bin once from its start, in order, instead of random windows (stage 5c)
    # model (the defaults are v0, about 50.7M parameters)
    n_layer: int = 10
    n_head: int = 10
    n_kv_head: int = 5
    d_model: int = 640
    d_ff: int = 1728
    arch: str = "llama"  # "llama" or "gpt2" (LayerNorm, learned positions, GELU MLP)
    # stage 2e, adopted together: 1B tokens, two seeds, 1.0619 vs 1.0712 with Muon alone
    qk_norm: bool = True  # RMSNorm on every head's queries and keys
    zero_init: bool = True  # wo and w_down start at 0
    emb_std: float = 0.002  # init std of the tied embedding (0.02 before); with zero_init, 0.02 makes the model copy its input at step 0
    # stage 3 (see pinwheel/model.py)
    n_loop: int = 1  # passes through the middle layers, which share their weights
    n_prelude: int = 1  # with n_loop > 1: layers before the loop, run once
    n_coda: int = 1  # with n_loop > 1: layers after the loop, run once
    loop_min: int = 0  # > 0: every micro-batch runs a random number of passes in [loop_min, n_loop]; eval uses n_loop
    mtp: int = 0  # multi-token prediction modules, used only in training
    mtp_weight: float = 0.3  # weight of the mean MTP loss (DeepSeek-V3: 0.3, later 0.1)
    seq_len: int = 1024
    # optimization
    max_tokens: float = 1e9
    batch_tokens: int = 131072  # tokens per optimizer step, reached by gradient accumulation (stage 2a)
    micro_batch: int = 32  # sequences per forward pass
    lr: float = 2e-3  # v0, batch 128k, WSD, 1B tokens: 1.4e-3 / 2e-3 / 2.8e-3 give 1.0915 / 1.0850 / 1.0849
    optimizer: str = "muon"  # Muon for the 2-D weights in the blocks, AdamW for the rest (stage 2e); or "adamw"
    muon_lr: float = 2e-3  # on AdamW's scale (the update RMS is matched), follows the same schedule as lr
    min_lr_frac: float = 0.0  # final LR as a fraction of lr (stage 1 cosine runs used 0.1)
    warmup_steps: int = 100
    schedule: str = "wsd"  # "wsd" (warmup + constant + (1-sqrt) cooldown, stage 2b) or "cosine"
    cooldown_frac: float = 0.2  # WSD: fraction of steps spent in cooldown
    save_stable_at: float = 0.0  # optional token count to save ckpt/<run>-stable.pt (with optimizer)
    cooldown_from: str = ""  # load model + optimizer from a stable ckpt and run a pure cooldown
    init_from: str = ""  # start from a ckpt's weights (fresh optimizer, usual schedule); new loop_emb / mtp stay at init
    arch_from_init: bool = False  # the model config is init_from's, not the fields above (stage 13: Qwen3 checkpoints)
    ce_chunk: int = 0  # > 0: the loss projects to the vocabulary this many positions at a time (GPTConfig.ce_chunk)
    # Online logit distillation (stage 4c): a frozen teacher with the same tokenizer reads every batch, and the loss
    # becomes (1 - kd_weight) * next-token cross-entropy + kd_weight * KL(teacher || student) at kd_temp.
    teacher: str = ""
    kd_weight: float = 0.5
    kd_temp: float = 1.0
    kd_topk: int = 0  # > 0: the KL only over the teacher's top-k tokens, renormalized (what stored top-k logits allow)
    # Every ckpt_every tokens, save ckpt/<run>-<tokens>M.pt with everything needed to go on: weights, optimizer,
    # step, RNG states (so the data order continues as if never stopped). resume continues the run from one,
    # with the same flags; these checkpoints also serve as cooldown_from branch points.
    ckpt_every: float = 0.0
    resume: str = ""
    snapshot_every: float = 0.0  # > 0: every this many tokens, ckpt/<run>-<tokens>M.pt with the weights only (no resume)
    # Weight averages kept over the last cooldown_frac of the steps (stage 2f), comma-separated: EMA decays
    # such as 0.998, or "uniform" for a plain mean. Each is scored and saved as ckpt/<run>-<name>.pt.
    tail_avg: str = ""
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    compile: bool = True
    # Prefix-LM pretraining (stage 12c): this fraction of each step's micro-batches gives every row a random prefix
    # length P in [1, seq_len): the first P positions attend to each other both ways, and only the targets of
    # positions P - 1 on (the tokens after the prefix) are scored. The rest stay causal; eval is causal.
    prefix_frac: float = 0.0
    overfit_batch: bool = False  # sanity check: train on one fixed batch, loss should fall to ~0
    # evaluation and logging
    eval_every: int = 250
    eval_tokens: int = 2097152
    sample_every: int = 1000
    log_every: int = 10
    peak_tflops: float = 96.0  # measured: 16k x 16k BF16 matmul on the RTX 5070 Ti; only used for MFU


def parse_args():
    p = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        p.add_argument(f"--{f.name}", type=kind, default=f.default)
    return TrainConfig(**vars(p.parse_args()))


def lr_at(step, cfg, max_steps):
    """Cosine or WSD (warmup + constant + (1-sqrt) cooldown). cooldown_from runs a pure cooldown."""
    if cfg.cooldown_from:
        t = min(1.0, step / max(1, max_steps))
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * (1 - math.sqrt(t)))
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.schedule == "wsd":
        decay_steps = max(1, round(max_steps * cfg.cooldown_frac))
        decay_start = max(cfg.warmup_steps, max_steps - decay_steps)
        if step < decay_start:
            return cfg.lr
        t = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
        return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * (1 - math.sqrt(t)))
    if cfg.schedule != "cosine":
        raise ValueError(f"unknown schedule: {cfg.schedule}")
    progress = (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps)
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizers(model, cfg):
    """AdamW for everything trainable, or with optimizer="muon", Muon for the 2-D weights inside the blocks.

    AdamW decays only matrices (the embedding, and the blocks' weights when they are on AdamW);
    norm gains are left alone. Every optimizer group remembers its peak lr as base_lr.
    """
    if cfg.optimizer not in ("adamw", "muon"):
        raise ValueError(f"unknown optimizer: {cfg.optimizer}")
    muon = [p for n, p in model.named_parameters()
            if cfg.optimizer == "muon" and n.startswith(("blocks.", "mtp.")) and p.dim() == 2 and p.requires_grad]
    rest = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in muon)]
    optimizers = [torch.optim.AdamW(
        [{"params": [p for p in rest if p.dim() >= 2], "weight_decay": cfg.weight_decay},
         {"params": [p for p in rest if p.dim() < 2], "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.95), fused=True)]
    if muon:
        optimizers.append(Muon(muon, lr=cfg.muon_lr, weight_decay=cfg.weight_decay))
    for opt in optimizers:
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]
    return optimizers


def tail_averages(spec):
    """'0.99,uniform' -> {"ema0.99": 0.99, "uniform": None}: an EMA decay, or None for a plain mean."""
    names = [s.strip() for s in spec.split(",") if s.strip()]
    return {("uniform" if s == "uniform" else f"ema{s}"): (None if s == "uniform" else float(s)) for s in names}


@torch.no_grad()
def update_averages(averages, params, n):
    """Fold the current weights into every average; n counts the weights folded in so far, these included."""
    for decay, avg in averages.values():
        if n == 1:
            torch._foreach_copy_(avg, params)
        else:
            torch._foreach_lerp_(avg, params, 1.0 / n if decay is None else 1.0 - decay)


def distill_loss(logits, teacher_logits, targets, temp=1.0, topk=0):
    """The next-token cross-entropy and KL(teacher || student), both averaged over positions. Both distributions are
    softened by temp and the KL is scaled by temp^2 (Hinton et al. 2015), so its gradient keeps its size. With topk,
    the teacher keeps only its top-k tokens, renormalized, and the student is scored there with its full softmax."""
    logits = logits.float().flatten(0, 1)
    ce = F.cross_entropy(logits, targets.reshape(-1))
    s = F.log_softmax(logits / temp, dim=-1)
    t = teacher_logits.float().flatten(0, 1) / temp
    if topk:
        t, idx = t.topk(topk, dim=-1)
        s = s.gather(-1, idx)
    t = F.log_softmax(t, dim=-1)
    return ce, (t.exp() * (t - s)).sum(-1).mean() * temp**2


def load_teacher(path, vocab_size, device):
    """A frozen model rebuilt from a checkpoint's own config; its vocabulary must be the student's."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    teacher = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    teacher.load_state_dict(ckpt["model"])
    if teacher.cfg.vocab_size != vocab_size:
        raise ValueError(f"{path} has a vocabulary of {teacher.cfg.vocab_size}, the student {vocab_size}")
    return teacher.eval().requires_grad_(False)


def load_weights(model, path):
    """Load a checkpoint's weights into model; only parameters the checkpoint predates may be missing."""
    state = torch.load(path, map_location=next(model.parameters()).device, weights_only=True)["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    new = [k for k in missing if k == "loop_emb" or k.startswith("mtp.")]
    if unexpected or len(new) < len(missing):
        raise ValueError(f"{path} does not fit this model: missing {missing}, unexpected {unexpected}")
    return new


def prefix_lm_rows(y, rng):
    """For a prefix-LM micro-batch (stage 12c): a random prefix length P in [1, T) per row, and the targets with those
    of positions < P - 1 ignored (inside the prefix every position sees the token it would predict)."""
    T = y.size(1)
    p = torch.tensor([rng.randrange(1, T) for _ in range(len(y))], device=y.device)
    return p, y.masked_fill(torch.arange(T, device=y.device) < p[:, None] - 1, -100)  # cross_entropy's ignore_index


def rng_state(loop_rng):
    np_state = np.random.get_state()
    return {"numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(), "loop": loop_rng.getstate()}


def set_rng_state(state, loop_rng):
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"].cpu())  # torch.load's map_location moves them to the GPU
    torch.cuda.set_rng_state(state["cuda"].cpu())
    loop_rng.setstate(state["loop"])


def trim_logs(out, step):
    """Drop what a stopped run wrote after its checkpoint at `step`: the evals and samples of later
    steps, and the training lines from `step` on (the checkpoint is taken before that step trains)."""
    log = out / "log.jsonl"
    if log.exists():
        keep = [line for line in log.read_text().splitlines()
                if (r := json.loads(line))["step"] < step or (r["step"] == step and "val_bpb" in r)]
        log.write_text("".join(line + "\n" for line in keep))
    samples = out / "samples.md"
    if samples.exists():
        parts = samples.read_text().split("## step ")
        keep = [p for p in parts[1:] if int(p.split("\n", 1)[0]) <= step]
        samples.write_text(parts[0] + "".join("## step " + p for p in keep))


def git_sha():
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    sha = git("rev-parse", "--short", "HEAD") or "none"
    return sha + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def write_samples(path, step, model, tok, prompts):
    g = torch.Generator(device="cuda").manual_seed(0)  # same seed each time, so steps compare
    with open(path, "a") as f:
        f.write(f"## step {step}\n\n")
        for prompt in prompts:
            text = complete(model, tok, prompt, max_new_tokens=100, generator=g)
            f.write(f"- **{prompt}**{text}\n")
        f.write("\n")


def append_result(cfg, run, n_params, tokens, hours, val_bpb, val_bpb_clean, hellaswag):
    path = Path("runs/results.tsv")
    if not path.exists():
        path.write_text("run_id\tdate\tgit_sha\tchange\tparams\ttokens\twall_h\tval_bpb\tval_bpb_clean\t"
                        "hellaswag\tnotes\n")
    clean = f"{val_bpb_clean:.4f}" if val_bpb_clean is not None else ""
    row = [run, time.strftime("%Y-%m-%d"), git_sha(), cfg.note, f"{n_params / 1e6:.1f}M",
           f"{tokens / 1e6:.0f}M", f"{hours:.2f}", f"{val_bpb:.4f}", clean, f"{hellaswag:.4f}", ""]
    with open(path, "a") as f:
        f.write("\t".join(row) + "\n")


def main():
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed if cfg.data_seed < 0 else cfg.data_seed)
    # Its own generator, so the data order depends on neither loop_min nor prefix_frac; it also draws the prefixes.
    loop_rng = random.Random(cfg.seed)
    torch.set_float32_matmul_precision("high")
    device = "cuda"

    data = TokenData(cfg.data_dir)
    tok = load_tokenizer(data.tokenizer_path)
    token_bytes = token_byte_lengths(tok).to(device)
    mcfg = GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=cfg.n_layer, n_head=cfg.n_head,
                     n_kv_head=cfg.n_kv_head, d_model=cfg.d_model, d_ff=cfg.d_ff,
                     max_seq_len=cfg.seq_len, arch=cfg.arch, qk_norm=cfg.qk_norm,
                     zero_init=cfg.zero_init, emb_std=cfg.emb_std, n_loop=cfg.n_loop,
                     n_prelude=cfg.n_prelude, n_coda=cfg.n_coda, mtp=cfg.mtp)
    if cfg.arch_from_init:
        init_cfg = torch.load(cfg.init_from, map_location="cpu", mmap=True, weights_only=True)["model_config"]
        mcfg = replace(GPTConfig(**init_cfg), max_seq_len=max(cfg.seq_len, init_cfg["max_seq_len"]))
    mcfg = replace(mcfg, ce_chunk=cfg.ce_chunk)
    model = GPT(mcfg).to(device)
    n_params, flops_per_token = model.num_params(), model.flops_per_token(cfg.seq_len)
    if cfg.loop_min:  # the mean over the pass counts drawn in training
        loops = range(cfg.loop_min, cfg.n_loop + 1)
        flops_per_token = sum(model.flops_per_token(cfg.seq_len, r) for r in loops) / len(loops)

    assert not (cfg.sequential and cfg.cooldown_from), "a cooldown branch would read train.bin from its start again"
    assert not (cfg.prefix_frac and (cfg.mtp or cfg.teacher)), "prefix_frac combines with neither mtp nor a teacher"
    if cfg.init_from:
        assert not cfg.cooldown_from, "init_from and cooldown_from do not combine"
        new = load_weights(model, cfg.init_from)
        print(f"init_from {cfg.init_from}" + (f" (new: {', '.join(new)})" if new else ""))
    teacher = None
    if cfg.teacher:
        assert not cfg.mtp, "teacher and mtp do not combine"
        teacher = load_teacher(cfg.teacher, mcfg.vocab_size, device)
        print(f"teacher {cfg.teacher} ({teacher.num_params() / 1e6:.1f}M params), kd_weight {cfg.kd_weight}, "
              f"kd_temp {cfg.kd_temp}, kd_topk {cfg.kd_topk or 'all'}")
    params = list(model.parameters())
    optimizers = make_optimizers(model, cfg)
    start, hours_before, resumed = 0, 0.0, None
    if cfg.resume:
        assert not cfg.tail_avg, "resume does not keep the tail averages"
        resumed = torch.load(cfg.resume, map_location=device, weights_only=True)
        if replace(TrainConfig(**resumed["train_config"]), resume="") != replace(cfg, resume=""):
            raise ValueError(f"{cfg.resume} was saved with other flags: resume with the same ones")
        model.load_state_dict(resumed["model"])
        for opt, state in zip(optimizers, resumed["optimizer"], strict=True):
            opt.load_state_dict(state)
        start, hours_before, resumed = resumed["step"], resumed["hours"], resumed["rng"]  # frees the weights
        print(f"resume {cfg.resume} (step {start}, tokens {start * cfg.batch_tokens})")
    branch_rng = None
    if cfg.cooldown_from and not resumed:
        ckpt = torch.load(cfg.cooldown_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        # A --ckpt_every checkpoint carries the RNG states: the cooldown then reads the data the run would
        # have read next, as one run of that length would (unless data_seed asks for another order).
        branch_rng = ckpt.get("rng") if cfg.data_seed < 0 else None
        if "optimizer" in ckpt:
            states = ckpt["optimizer"]
            for opt, state in zip(optimizers, [states] if isinstance(states, dict) else states, strict=True):
                opt.load_state_dict(state)
        print(f"cooldown_from {cfg.cooldown_from} (step {ckpt.get('step', '?')}, tokens {ckpt.get('tokens', '?')})")
    train_model = torch.compile(model) if cfg.compile else model
    if teacher is not None:
        teacher_model = torch.compile(teacher) if cfg.compile else teacher
        distill = torch.compile(distill_loss) if cfg.compile else distill_loss
    averages = {name: (decay, [torch.empty_like(p) for p in params])
                for name, decay in tail_averages(cfg.tail_avg).items()}

    accum, rest = divmod(cfg.batch_tokens, cfg.micro_batch * cfg.seq_len)
    assert accum > 0 and rest == 0, "batch_tokens must be a multiple of micro_batch * seq_len"
    n_prefix = round(accum * cfg.prefix_frac)  # the first n_prefix micro-batches of every step are prefix-LM ones
    max_steps = int(cfg.max_tokens // cfg.batch_tokens)
    tail_start = 0 if cfg.cooldown_from else int(max_steps * (1 - cfg.cooldown_frac))

    run = cfg.run or time.strftime("%Y%m%d-%H%M%S")
    out = Path("runs") / run
    if resumed:
        out.mkdir(parents=True, exist_ok=True)
        trim_logs(out, start)
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(
            {"train": asdict(cfg), "model": asdict(mcfg), "params": n_params, "git": git_sha()}, indent=2))
    log = open(out / "log.jsonl", "a")
    prompts = Path("prompts.txt").read_text().splitlines()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    print(f"run {run}: {n_params / 1e6:.1f}M params, {max_steps} steps x {cfg.batch_tokens} tokens "
          f"(grad accum {accum})")

    def record(**r):
        log.write(json.dumps(r) + "\n")
        log.flush()
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))

    fixed = data.random_batch(cfg.micro_batch, cfg.seq_len, device) if cfg.overfit_batch else None
    t_start, val_bpb, val_bpb_clean = time.time(), float("nan"), None
    saved_stable = cfg.save_stable_at > 0 and start * cfg.batch_tokens >= cfg.save_stable_at
    ckpt_steps = round(cfg.ckpt_every / cfg.batch_tokens) if cfg.ckpt_every > 0 else 0
    snapshot_steps = round(cfg.snapshot_every / cfg.batch_tokens) if cfg.snapshot_every > 0 else 0
    if resumed or branch_rng:
        set_rng_state(resumed or branch_rng, loop_rng)  # last, so nothing above moves the data order
    for step in range(start, max_steps + 1):
        last = step == max_steps
        if (step > start or not resumed) and (step % cfg.eval_every == 0 or last):  # else logged before the stop
            with autocast:
                val_bpb, val_bpb_clean = evaluate_bpb(train_model, data, token_bytes, cfg.micro_batch,
                                                      cfg.seq_len, cfg.eval_tokens)
            clean = {} if val_bpb_clean is None else {"val_bpb_clean": val_bpb_clean}
            record(step=step, tokens=step * cfg.batch_tokens, val_bpb=val_bpb, **clean)
        if step > start and ((step % cfg.sample_every == 0) or last):
            with autocast:
                write_samples(out / "samples.md", step, model, tok, prompts)
        if last:
            break
        if ckpt_steps and step > start and step % ckpt_steps == 0:
            Path("ckpt").mkdir(exist_ok=True)
            path = Path("ckpt") / f"{run}-{step * cfg.batch_tokens / 1e6:.0f}M.pt"
            torch.save({"model": model.state_dict(), "optimizer": [opt.state_dict() for opt in optimizers],
                        "model_config": asdict(mcfg), "train_config": asdict(cfg), "step": step,
                        "tokens": step * cfg.batch_tokens, "rng": rng_state(loop_rng),
                        "hours": hours_before + (time.time() - t_start) / 3600}, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)  # a crash mid-save leaves the last good checkpoint alone
            print(f"saved {path}")
        if snapshot_steps and step > start and step % snapshot_steps == 0:
            Path("ckpt").mkdir(exist_ok=True)
            path = Path("ckpt") / f"{run}-{step * cfg.batch_tokens / 1e6:.0f}M.pt"
            torch.save({"model": model.state_dict(), "model_config": asdict(mcfg), "train_config": asdict(cfg),
                        "step": step, "tokens": step * cfg.batch_tokens}, path)
            print(f"saved {path} (weights only)")

        lr = lr_at(step, cfg, max_steps)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * lr / cfg.lr
        if step % cfg.log_every == 0:
            torch.cuda.synchronize()  # the CPU runs ahead of the GPU: drain earlier steps so only this one is timed
        t0 = time.time()
        loss_sum, mtp_sum, kd_sum = (torch.zeros((), device=device) for _ in range(3))
        for m in range(accum):
            if cfg.sequential:
                x, y = data.sequential_batch(cfg.micro_batch, cfg.seq_len, step * accum + m, device)
            else:
                x, y = fixed or data.random_batch(cfg.micro_batch, cfg.seq_len, device)
            loop = {"n_loop": loop_rng.randint(cfg.loop_min, cfg.n_loop)} if cfg.loop_min else {}
            if m < n_prefix:
                loop["prefix"], y = prefix_lm_rows(y, loop_rng)
            with autocast:
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher_model(x)
                    loss, kd = distill(train_model(x), teacher_logits, y, cfg.kd_temp, cfg.kd_topk)
                    total = (1 - cfg.kd_weight) * loss + cfg.kd_weight * kd
                    kd_sum += kd.detach()
                elif cfg.mtp:
                    loss, *mtp_losses = train_model(x, y, mtp=True, **loop)
                    mtp_loss = sum(mtp_losses) / cfg.mtp
                    total = loss + cfg.mtp_weight * mtp_loss
                    mtp_sum += mtp_loss.detach()
                else:
                    loss = total = train_model(x, y, **loop)
            (total / accum).backward()
            loss_sum += loss.detach()  # the next-token loss alone, comparable with runs without MTP or a teacher
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if averages and step >= tail_start:
            update_averages(averages, params, step - tail_start + 1)
        done_tokens = (step + 1) * cfg.batch_tokens
        if not saved_stable and cfg.save_stable_at > 0 and done_tokens >= cfg.save_stable_at:
            Path("ckpt").mkdir(exist_ok=True)
            stable_path = Path("ckpt") / f"{run}-stable.pt"
            torch.save({"model": model.state_dict(), "optimizer": [opt.state_dict() for opt in optimizers],
                        "model_config": asdict(mcfg), "train_config": asdict(cfg),
                        "step": step + 1, "tokens": done_tokens}, stable_path)
            print(f"saved stable checkpoint to {stable_path} ({done_tokens / 1e6:.1f}M tokens)")
            saved_stable = True

        if step % cfg.log_every == 0:
            torch.cuda.synchronize()
            tok_per_s = cfg.batch_tokens / (time.time() - t0)
            extra = {"mtp_loss": (mtp_sum / accum).item()} if cfg.mtp else {}
            if teacher is not None:
                extra["kd_loss"] = (kd_sum / accum).item()
            record(step=step, tokens=(step + 1) * cfg.batch_tokens, loss=(loss_sum / accum).item(), **extra,
                   lr=lr, grad_norm=grad_norm.item(), tok_per_s=round(tok_per_s),
                   mfu=tok_per_s * flops_per_token / (cfg.peak_tflops * 1e12))

    hours = hours_before + (time.time() - t_start) / 3600
    Path("ckpt").mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": asdict(mcfg),
                "train_config": asdict(cfg), "step": max_steps}, Path("ckpt") / f"{run}.pt")
    bench = run_benchmarks(model, tok, save_items_path=Path("runs/bench") / f"{run}.npz")  # about 30 s for v0
    append_bench_row(run, bench)
    hellaswag = bench["hellaswag"]["acc_norm"]
    append_result(cfg, run, n_params, max_steps * cfg.batch_tokens, hours, val_bpb, val_bpb_clean, hellaswag)
    for name, (_, avg) in averages.items():  # score each average in place of the final weights
        avg_run = f"{run}-{name}"
        with torch.no_grad():
            torch._foreach_copy_(params, avg)
        with autocast:
            bpb, bpb_clean = evaluate_bpb(train_model, data, token_bytes, cfg.micro_batch, cfg.seq_len,
                                          cfg.eval_tokens)
        torch.save({"model": model.state_dict(), "model_config": asdict(mcfg),
                    "train_config": asdict(replace(cfg, run=avg_run)), "step": max_steps},
                   Path("ckpt") / f"{avg_run}.pt")
        avg_bench = run_benchmarks(model, tok, save_items_path=Path("runs/bench") / f"{avg_run}.npz")
        append_bench_row(avg_run, avg_bench)
        note = "; ".join(filter(None, [cfg.note, f"tail average {name} of {run}"]))
        append_result(replace(cfg, note=note), avg_run, n_params,
                      max_steps * cfg.batch_tokens, hours, bpb, bpb_clean, avg_bench["hellaswag"]["acc_norm"])
        print(f"tail average {name}: val_bpb {bpb:.4f} ({bpb - val_bpb:+.4f} vs the final weights)")
    print(f"done in {hours:.2f} h, val_bpb {val_bpb:.4f}, hellaswag {hellaswag:.4f}")


if __name__ == "__main__":
    main()
