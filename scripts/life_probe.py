"""Where does a Game of Life model compute a cell's next state (stage 17a)? Linear probes on the residual stream entering
every block, at two places for each cell: its own token in the prompt (the board in) and the answer position that
predicts it (the token before it in the answer, the board out), on the true answer.

Targets: the cell's next state, its count of live neighbours (0-8) and its own state. Scored on held-out boards, on
active cells only (alive, or with a live neighbour): on the others every target is trivially 'dead' / 0.

    uv run python scripts/life_probe.py ckpt/17a-life-bidir-1m.pt --out runs/life/17a-life-bidir-1m-probe.txt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from pinwheel import life
from pinwheel.interp.hooks import resid_stream
from pinwheel.model import GPT, GPTConfig
from pinwheel.probe import train_probe
from pinwheel.qa import answer_ids_batch, prompt_ids_batch
from pinwheel.tokenizer import load_tokenizer

PROBE_SEED_START = 22_000_000


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, load_tokenizer(Path(ck["train_config"]["data_dir"]).parent / "tokenizer.json")


@torch.no_grad()
def activations(model, tok, boards, batch=50):
    """Per layer: (residual at each input cell's token, at the position predicting each output cell), each
    (boards * 100, d_model), on the CPU."""
    cell_ids = {tok.token_to_id(life.DEAD), tok.token_to_id(life.ALIVE)}
    prompts = prompt_ids_batch(tok, [(life.prompt_context(b), life.QUESTION) for b in boards])
    answers = answer_ids_batch(tok, [life.answer_text(life.step(b)) for b in boards])
    ids = [p + a for p, a in zip(prompts, answers)]
    assert len({len(x) for x in ids}) == 1, "every board must give the same token count"
    L = len(prompts[0])
    cells = [i for i, t in enumerate(ids[0]) if t in cell_ids]
    inp, out = cells[: life.SIZE**2], [i - 1 for i in cells[life.SIZE**2 :]]
    assert len(inp) == len(out) == life.SIZE**2 and inp[-1] < L <= out[0] + 1
    x = torch.tensor(ids, device="cuda")
    got_in, got_out = None, None
    for k in range(0, len(ids), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rs = resid_stream(model, x[k : k + batch])
        a = [r[:, inp].float().flatten(0, 1).cpu() for r in rs]
        b = [r[:, out].float().flatten(0, 1).cpu() for r in rs]
        got_in = a if got_in is None else [torch.cat(p) for p in zip(got_in, a)]
        got_out = b if got_out is None else [torch.cat(p) for p in zip(got_out, b)]
    return got_in, got_out


def labels(boards):
    nxt = np.stack([life.step(b) for b in boards]).reshape(-1)
    n = np.stack([life.neighbours(b) for b in boards]).reshape(-1)
    s = np.stack(boards).reshape(-1)
    active = s | (n > 0)
    return {"next": nxt.astype(int), "count": n.astype(int), "self": s.astype(int)}, active


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--train", type=int, default=600)
    p.add_argument("--val", type=int, default=200)
    p.add_argument("--out")
    a = p.parse_args()
    model, tok = load_model(a.ckpt, "cuda")
    rng = lambda i: np.random.default_rng(PROBE_SEED_START + i)
    boards = [life.random_board(rng(i))[2] for i in range(a.train + a.val)]
    acts_in, acts_out = activations(model, tok, boards)
    y, active = labels(boards)
    ntr = a.train * life.SIZE**2
    tr = np.flatnonzero(active[:ntr])
    va = ntr + np.flatnonzero(active[ntr:])
    lines = [f"{a.ckpt}: linear probes on active cells ({len(tr)} train, {len(va)} held out), accuracy per layer"]
    classes = {"next": 2, "count": 9, "self": 2}
    for site, acts in (("input cell token", acts_in), ("answer position", acts_out)):
        lines.append(f"  {site}:")
        for target, nc in classes.items():
            yt = torch.tensor(y[target])[:, None]
            accs = []
            for l, h in enumerate(acts):
                h = h.cuda()
                pr = train_probe(h[tr], yt[tr].cuda(), nc, h[va], yt[va].cuda())
                accs.append((pr.predict(h[va])[:, 0].cpu() == yt[va][:, 0]).float().mean().item())
            lines.append(f"    {target:5s} " + " ".join(f"L{l}:{100 * v:.1f}" for l, v in enumerate(accs)))
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
