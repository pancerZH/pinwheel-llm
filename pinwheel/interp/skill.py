"""Scoring a skill after its weights were changed by hand (stage 14): Othello moves under a mapping of the 64 squares
(identity, or the row / column mirror of stage 14b), language bits per byte with the loss on chosen next tokens, and
each game's teacher-forced answer loss.

A move is two tokens, the column (" a".." h") and then the row ("1".."8"); every Othello prompt has the same length,
so a batch needs no padding. The language text is read causally even by a prefix LM.
"""

import math

import torch
import torch.nn.functional as F

from pinwheel.interp.common import prompts
from pinwheel.interp.othello import boards
from pinwheel.othello import legal_moves
from pinwheel.qa import answer_ids_batch, prompt_ids_batch

COLS, ROWS = "abcdefgh", "12345678"
MAPS = {
    "id": lambda s: s,
    "row": lambda s: (7 - s // 8) * 8 + s % 8,  # rows 1<->8, 2<->7, 3<->6, 4<->5
    "col": lambda s: (s // 8) * 8 + 7 - s % 8,  # columns a<->h, b<->g, c<->f, d<->e
}


def coord_ids(tok):
    """Token ids of the columns (" a".." h") and the rows ("1".."8")."""
    return [tok.token_to_id("Ġ" + c) for c in COLS], [tok.token_to_id(r) for r in ROWS]


class OthelloSet:
    """Held-out Othello positions, encoded once: prompts (N, T), the teacher's square and each position's legal
    squares as a (N, 64) bool mask."""

    def __init__(self, tok, items):
        self.x = prompts(tok, items)
        self.teacher = torch.tensor([8 * ROWS.index(it["answers"][0][1]) + COLS.index(it["answers"][0][0])
                                     for it in items])
        self.legal = torch.tensor([[bool(legal_moves(me, opp) >> s & 1) for s in range(64)]
                                   for me, opp in boards(items)])
        self.col_ids, self.row_ids = coord_ids(tok)


@torch.no_grad()
def othello_scores(model, data: OthelloSet, maps=("id",), batch_size=250, keep_lp=False):
    """Per mapping m: mean log P(m(teacher square)) (column then row), the probability mass on the mapped legal
    squares, and greedy decoding over the whole vocabulary: how often it gives m(teacher), a mapped legal square, the
    target's column, the target's row once the target's column is forced, or a malformed answer. keep_lp: also the
    log-probabilities of the 64 squares themselves (column then row), (N, 64) on the CPU."""
    dev = next(model.parameters()).device
    col_ids, row_ids = torch.tensor(data.col_ids, device=dev), torch.tensor(data.row_ids, device=dev)
    lp_all, greedy_all, row_argmax_all = [], [], []
    for i in range(0, len(data.x), batch_size):
        x = data.x[i : i + batch_size].to(dev)
        B = len(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, last=True)[:, -1].float()
        col_lp = torch.log_softmax(logits, -1)
        lp = torch.zeros(B, 64, device=dev)
        row_argmax = torch.zeros(B, 8, dtype=torch.long, device=dev)  # full-vocabulary argmax after each column
        for c, cid in enumerate(data.col_ids):
            xc = torch.cat([x, torch.full((B, 1), cid, device=dev)], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rl = model(xc, last=True)[:, -1].float()
            row_lp = torch.log_softmax(rl, -1)
            lp[:, [r * 8 + c for r in range(8)]] = col_lp[:, cid : cid + 1] + row_lp[:, row_ids]
            row_argmax[:, c] = rl.argmax(-1)
        g_col = logits.argmax(-1)
        col_idx = (g_col[:, None] == col_ids).float().argmax(-1)
        col_ok = (g_col[:, None] == col_ids).any(-1)
        g_row_tok = row_argmax.gather(1, col_idx[:, None])[:, 0]
        row_idx = (g_row_tok[:, None] == row_ids).float().argmax(-1)
        row_ok = (g_row_tok[:, None] == row_ids).any(-1)
        greedy = torch.where(col_ok & row_ok, row_idx * 8 + col_idx, -1)
        # the row the model gives after each column, as a row index (-1 if not a row token)
        ri = torch.where((row_argmax[..., None] == row_ids).any(-1), (row_argmax[..., None] == row_ids).float().argmax(-1), -1)
        lp_all.append(lp.cpu()), greedy_all.append(greedy.cpu()), row_argmax_all.append(ri.cpu())
    lp, greedy, row_after = torch.cat(lp_all), torch.cat(greedy_all), torch.cat(row_argmax_all)
    out = {}
    n = len(lp)
    for name in maps:
        m = torch.tensor([MAPS[name](s) for s in range(64)])
        target = m[data.teacher]
        legal = torch.zeros_like(data.legal)
        legal[:, m] = data.legal  # square s legal -> m(s) is a legal answer of the variant
        tc, tr = target % 8, target // 8
        out[name] = {
            "logp": lp.gather(1, target[:, None]).mean().item(),
            "legal_mass": (lp.exp() * legal).sum(1).mean().item(),
            "em": (greedy == target).float().mean().item(),
            "legal": legal[torch.arange(n), greedy.clamp(min=0)].logical_and(greedy >= 0).float().mean().item(),
            "col": ((greedy >= 0) & (greedy % 8 == tc)).float().mean().item(),
            "row_given_col": (row_after.gather(1, tc[:, None])[:, 0] == tr).float().mean().item(),
            "malformed": (greedy < 0).float().mean().item(),
        }
    out["_greedy"] = greedy.tolist()  # the greedy squares themselves (-1: malformed), to compare models
    if keep_lp:
        out["_lp"] = lp
    return out


@torch.no_grad()
def text_scores(model, data, token_bytes, n_tokens, watch=(), B=16, T=1024):
    """Language bits per byte on the first n_tokens of the val split, read causally, and the mean loss (nats) at
    the positions whose next token is in each watched id set, with their counts."""
    dev = token_bytes.device
    nats = torch.zeros((), dtype=torch.float64, device=dev)
    nbytes = torch.zeros((), dtype=torch.int64, device=dev)
    w_sum = [torch.zeros((), dtype=torch.float64, device=dev) for _ in watch]
    w_n = [0 for _ in watch]
    watch_t = [torch.tensor(sorted(ids), device=dev) for ids in watch]
    for x, y, _ in data.val_batches(B, T, n_tokens, dev):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, prefix=torch.zeros(len(x), dtype=torch.long, device=dev)).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        b = token_bytes[y.reshape(-1)]
        nats += (loss * (b > 0)).sum()
        nbytes += b.sum()
        for k, ids in enumerate(watch_t):
            hit = torch.isin(y.reshape(-1), ids)
            w_sum[k] += loss[hit].sum()
            w_n[k] += int(hit.sum())
    out = {"bpb": (nats / (math.log(2) * nbytes)).item()}
    for k in range(len(watch)):
        out[f"watch{k}_nll"] = (w_sum[k] / max(w_n[k], 1)).item()
        out[f"watch{k}_n"] = w_n[k]
    return out


@torch.no_grad()
def answer_scores(model, tok, items, batch_size=64):
    """Teacher-forced answers (the item's target, else its first gold answer, then <|end|>): mean loss per answer
    token, and the share of items whose every answer token is the argmax (what greedy decoding would then give).
    Right-padded, so only for causal models."""
    dev = next(model.parameters()).device
    pr = prompt_ids_batch(tok, [(it["context"], it["question"]) for it in items])
    an = answer_ids_batch(tok, [it.get("target", it["answers"][0]) for it in items])
    nll_sum, n_tok, exact = 0.0, 0, 0
    for i in range(0, len(items), batch_size):
        seqs = [p + a for p, a in zip(pr[i : i + batch_size], an[i : i + batch_size])]
        L = max(map(len, seqs))
        x = torch.zeros(len(seqs), L, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, : len(s)] = torch.tensor(s)
        x = x.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = torch.log_softmax(model(x).float(), -1)
        for j, (p, a) in enumerate(zip(pr[i : i + batch_size], an[i : i + batch_size])):
            pos = torch.arange(len(p) - 1, len(p) + len(a) - 1, device=dev)
            tgt = torch.tensor(a, device=dev)
            nll_sum -= lp[j, pos, tgt].sum().item()
            n_tok += len(a)
            exact += int((lp[j, pos].argmax(-1) == tgt).all())
    return {"nll": nll_sum / n_tok, "tf_em": exact / len(items)}
