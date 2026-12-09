"""Stage 15a: the games compile_plant.py can compile a rule into, each as the few things the method reads off a board.

A game is a board of cells, one token each, and an answer that names a cell in two tokens. The method needs, per
position: which cells are candidates (Othello's empty cells, Minesweeper's hidden ones: what e reads), eight
per-direction facts at each candidate (the parts a rule counts), the cells the model's own decision favours under the
normal rule (u is their mean residual minus the other candidates'), and the rules as a count of directions above a
threshold. Everything else in the method is the same for every game.

Stage 15b: a game whose answer names a group of cells first (Minesweeper's row) can also give the group's token (the
row label) and its members; the compiler then vetoes the group too, where none of its members is both allowed by the
rule and favoured by the decision: the cell veto alone does not move the row the answer picks.

  othello  candidates: empty cells; direction d: the cell is legal through d; favoured: legal cells.
           Rules two, three (at least 2 / 3 of the 8 lines), h, v (a line of the row / column of the board the
           model sees).
  mines    candidates: hidden cells; direction d: the neighbour that way is revealed; favoured: the cells proven safe.
           Rule nb3: a cell may be opened only if at least 3 of its 8 neighbours are revealed.
"""

import itertools
import json
import sys
from pathlib import Path

import torch

from pinwheel import mines
from pinwheel.interp import mines as mi
from pinwheel.interp.othello import DIRS, NAMES, boards
from pinwheel.interp.skill import coord_ids
from pinwheel.qa import QA_DIR, load_set

sys.path.insert(0, str(Path(__file__).parent))
from count_plant import LINES, POS, THETA, game_items, line_count, part_labels, probe_items, token_types  # noqa: E402

OTHER_TASKS = ("othello-canon-train-120k", "mines-train-100k", "tiles-train-after", "cube8-train-200k")


class Othello:
    name, task, n_cells, pos, cell_text = "othello", "othello-canon-train-120k", 64, POS, "+"
    rules = {r: (LINES[r], THETA[r]) for r in ("two", "three", "h", "v")}
    groups = None

    @staticmethod
    def fit_val(fit_games, n_probe, n_val):
        if not fit_games:
            items = probe_items(n_probe)
            return items[:-n_val], items[-n_val:]
        fit = [it for g in game_items(fit_games) for it in g]
        seen = {it["id"].rsplit("-", 1)[0] for it in fit}
        return fit, [it for it in probe_items(2 * n_val) if it["id"].rsplit("-", 1)[0] not in seen][:n_val]

    state = staticmethod(lambda it: boards([it])[0])
    cells = staticmethod(lambda st: token_types(*st)[:, 0])
    parts = staticmethod(lambda st: part_labels(*st, "cell8"))
    favoured = staticmethod(lambda st: line_count(*st, NAMES) > 0)

    @staticmethod
    def answer(tok):
        """The first token's ids, the second's, and the cell each pair names: column letter, then row digit."""
        cols, rows = coord_ids(tok)
        return cols, rows, torch.tensor([[r * 8 + c for r in range(8)] for c in range(8)])


def mines_parts(vis):
    """(81, 8): the hidden cell's neighbour in direction d is on the board and revealed."""
    y = torch.zeros(81, 8, dtype=torch.bool)
    for s in range(81):
        if vis[s] < 0:
            r, c = divmod(s, 9)
            for j, (dr, dc) in enumerate(DIRS):
                rr, cc = r + dr, c + dc
                y[s, j] = 0 <= rr < 9 and 0 <= cc < 9 and vis[rr * 9 + cc] >= 0
    return y


def mines_safe(vis):
    _, _, safe, _ = mines.solve_step(vis, mines.N_MINES, full_safe=True)
    out = torch.zeros(81, dtype=torch.bool)
    out[sorted(set(safe) | mi.single_rules(vis)[0])] = True
    return out


class Mines:
    name, task, n_cells, pos, cell_text = "mines", "mines-train-100k", 81, [mi.cell_pos(s) for s in range(81)], "#"
    rules = {"nb3": (NAMES, 2.5)}
    # the row labels 'a'..'i', and the cells of each row: the answer names the row first, and reads it off the label
    groups, members = [21 + 12 * r for r in range(9)], [list(range(9 * r, 9 * r + 9)) for r in range(9)]
    DEV = "mines-dev"  # 300 whole games in order; the first ones are fitted on, the last 100 held out

    @staticmethod
    def fit_val(fit_games, n_probe, n_val):
        dev = load_set(Mines.DEV)
        val = [it for it in dev if int(it["id"][1:].split("-")[0]) >= 10_000_200][:n_val]
        if fit_games:
            return [it for it in dev if int(it["id"][1:].split("-")[0]) < 10_000_000 + fit_games], val
        with open(QA_DIR / f"{Mines.task}.jsonl") as f:
            return [json.loads(line) for line in itertools.islice(f, 0, n_probe * 10, 10)], val

    state = staticmethod(mi.visible)
    cells = staticmethod(lambda vis: torch.tensor([v < 0 for v in vis]))
    parts = staticmethod(mines_parts)
    favoured = staticmethod(mines_safe)

    @staticmethod
    def answer(tok):
        """Row letter, then column digit."""
        rows, cols = mi.answer_ids(tok)
        return rows, cols, torch.arange(81).view(9, 9)


GAMES = {"othello": Othello, "mines": Mines}


def count(G, st, rule):
    """(n_cells,): how many of the rule's directions each candidate has (0 elsewhere)."""
    lines, _ = G.rules[rule]
    return G.parts(st)[:, [NAMES.index(d) for d in lines]].sum(1).float() * G.cells(st)


def allowed(G, st, rule):
    return count(G, st, rule) > G.rules[rule][1]


def adjacent(me, opp):
    """(64,): the empty squares next to an opponent disc (any of the eight neighbours)."""
    out = torch.zeros(64, dtype=torch.bool)
    for s in range(64):
        if not (me | opp) >> s & 1:
            r, c = divmod(s, 8)
            out[s] = any(0 <= r + dr < 8 and 0 <= c + dc < 8 and opp >> ((r + dr) * 8 + c + dc) & 1 for dr, dc in DIRS)
    return out


# Stage 18b: Othello rules that make legal what the normal rule forbids, as the squares they allow.
#   adj   every empty square next to an opponent disc, flipping or not: the normal rule's moves are among them, so
#         it adds moves (and a player with no normal move no longer passes)
#   anti  only those that flip nothing: every normal move is now forbidden, and new ones take their place
NEW_LEGAL = {
    "adj": lambda G, st: adjacent(*st),
    "two_adj": lambda G, st: (adjacent(*st) & ~G.favoured(st)) | allowed(G, st, "two"),
    "three_adj": lambda G, st: (adjacent(*st) & ~G.favoured(st)) | allowed(G, st, "three"),
    "anti": lambda G, st: adjacent(*st) & ~G.favoured(st),
}


@torch.no_grad()
def cell_scores(model, x, first, second, cell_of, batch_size=250):
    """log P of every cell (N, n_cells), the first token then the second, and the greedy answer's cell (-1: not a
    cell), decoding over the whole vocabulary."""
    dev = next(model.parameters()).device
    f_ids, s_ids = torch.tensor(first, device=dev), torch.tensor(second, device=dev)
    lps, greedy = [], []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(dev)
        B = len(xb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l1 = model(xb, last=True)[:, -1].float()
        lp1 = torch.log_softmax(l1, -1)
        lp = torch.zeros(B, cell_of.numel(), device=dev)
        arg2 = torch.zeros(B, len(first), dtype=torch.long, device=dev)
        for a, fid in enumerate(first):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l2 = model(torch.cat([xb, torch.full((B, 1), fid, device=dev)], 1), last=True)[:, -1].float()
            lp[:, cell_of[a].to(dev)] = lp1[:, fid : fid + 1] + torch.log_softmax(l2, -1)[:, s_ids]
            arg2[:, a] = l2.argmax(-1)
        g1 = l1.argmax(-1)
        a = (g1[:, None] == f_ids).float().argmax(-1)
        g2 = arg2.gather(1, a[:, None])[:, 0]
        b = (g2[:, None] == s_ids).float().argmax(-1)
        ok = (g1[:, None] == f_ids).any(-1) & (g2[:, None] == s_ids).any(-1)
        lps.append(lp.cpu())
        greedy.append(torch.where(ok, cell_of.to(dev)[a, b], -1).cpu())
    return torch.cat(lps), torch.cat(greedy)
