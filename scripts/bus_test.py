"""Stage 14l, the bus on its own: does a write at one empty cell's token, inside the model, act on that square's answer
and on nothing else? No probe and no counting: the square is picked from the true board. At the residual entering
block L, on that one token, add -c u (veto) or +c u (enable), u being the mean residual there of a legal empty cell
minus that of an illegal one (fitted on other positions), and read the 64 squares' probabilities (column then row):

  veto    at the base model's favourite legal square: how far its log-probability falls, how often the greedy move
          leaves it, and how close the rest comes to the ideal (the base's distribution with that square removed:
          KL(ideal || after), and how often the new favourite is the ideal's)
  enable  at a random illegal empty square: how far its log-probability rises, how often it becomes the favourite

    uv run python scripts/bus_test.py ckpt/11d-quint-bidir-canon-120k.pt ckpt/10e-quint-canon-120k.pt \\
        --out runs/interp/bus14l.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from pinwheel.interp.common import load_ckpt, prompts
from pinwheel.interp.hooks import hook
from pinwheel.interp.othello import boards
from pinwheel.interp.skill import OthelloSet, othello_scores

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import NAMES, POS, board_resid, line_count, probe_items, token_types  # noqa: E402


class Bus(torch.nn.Module):
    """The model with sign c u added at one board token per row (sq (B,)) of the residual entering block L."""

    def __init__(self, model):
        super().__init__()
        self.model, self.cfg = model, None  # {L, u, sq, scale}

    def forward(self, x, last=True):
        if self.cfg is None:
            return self.model(x, last=True)
        cfg = self.cfg
        pos = torch.tensor(POS, device=x.device)[cfg["sq"]]

        def fn(h):
            h = h.clone()
            h[torch.arange(len(h), device=h.device), pos] += cfg["scale"] * cfg["u"].to(h.dtype)
            return h

        with hook(self.model, "resid", cfg["L"], fn):
            return self.model(x, last=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--layers", default="2,3,4,5,6")
    ap.add_argument("--cs", default="0.5,1,2,3,5")
    ap.add_argument("--n_fit", type=int, default=2000)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    layers = [int(l) for l in args.layers.split(",")]
    cs = [float(c) for c in args.cs.split(",")]
    fit, ev = probe_items(args.n_fit), probe_items(args.n, start=200_000)
    fb, eb = boards(fit), boards(ev)
    legal_f = torch.stack([line_count(me, opp, NAMES) > 0 for me, opp in fb])
    empty_f = torch.stack([token_types(me, opp)[:, 0] for me, opp in fb])
    empty_e = torch.stack([token_types(me, opp)[:, 0] for me, opp in eb])
    out = {"args": vars(args), "models": {}}
    for path in args.ckpts:
        model, _, tok = load_ckpt(path, "cuda")
        H = board_resid(model, prompts(tok, fit), layers)
        us = {L: (H[:, :, i][legal_f].float().mean(0) - H[:, :, i][empty_f & ~legal_f].float().mean(0)).cuda()
              for i, L in enumerate(layers)}
        del H
        data = OthelloSet(tok, ev)
        bus = Bus(model)
        with torch.no_grad():
            lp0 = torch.log_softmax(othello_scores(bus, data, batch_size=len(ev), keep_lp=True)["_lp"], -1)
        legal = data.legal
        veto = lp0.masked_fill(~legal, -1e9).argmax(-1)
        illegal = empty_e & ~legal
        gen = torch.Generator().manual_seed(0)
        has = illegal.any(-1)
        enable = torch.multinomial(illegal.float() + (~has)[:, None].float(), 1, generator=gen)[:, 0]
        ideal = lp0.scatter(1, veto[:, None], -1e9).log_softmax(-1)
        rows, ar = {}, torch.arange(len(ev))
        for L in layers:
            for c in cs:
                for mode, sq, sign in (("veto", veto, -1.0), ("enable", enable, 1.0)):
                    bus.cfg = {"L": L, "u": us[L], "sq": sq.cuda(), "scale": sign * c}
                    with torch.no_grad():
                        lp = torch.log_softmax(othello_scores(bus, data, batch_size=len(ev), keep_lp=True)["_lp"], -1)
                    bus.cfg = None
                    m = has if mode == "enable" else torch.ones_like(has)
                    r = {"dlogp": (lp[ar, sq] - lp0[ar, sq])[m].mean().item(),
                         "favourite": (lp.argmax(-1) == sq)[m].float().mean().item(),
                         "legal_mass": (lp.exp() * legal).sum(-1)[m].mean().item()}
                    if mode == "veto":
                        rest = ideal.exp() > 0
                        kl = (ideal.exp() * (ideal - lp)).where(rest, torch.zeros(())).sum(-1)
                        r.update(kl_to_ideal=kl.mean().item(), ideal_favourite=(lp.argmax(-1) == ideal.argmax(-1)).float().mean().item())
                    rows[f"L{L}/c{c:g}/{mode}"] = r
                    print(f"{Path(path).stem} L{L} c{c:<4g} {mode:6s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()),
                          flush=True)
        out["models"][Path(path).stem] = {"u_norm": {L: us[L].norm().item() for L in layers}, "rows": rows,
                                          "base_legal_mass": (lp0.exp() * legal).sum(-1).mean().item()}
        del model, bus
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
