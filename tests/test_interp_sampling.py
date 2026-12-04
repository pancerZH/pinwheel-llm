"""Regression checks for the data splits and independent units in the interpretability scripts."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import crosscoder_diff as diff
from pinwheel.data import TokenData


def test_probe_sampling_keeps_whole_games_apart(tmp_path):
    pytest.importorskip("nnsight")
    from othello_probe import bootstrap_weights, game_id, legal_scores, sample_boards

    path = tmp_path / "games.jsonl"
    path.write_text("".join(json.dumps({"id": f"{game}-{move}"}) + "\n"
                            for game in range(12) for move in range(5)))
    fit, val = sample_boards(path, 6, random.Random(0), n_val=3, exclude={"0", "1"})
    groups = [set(map(game_id, items)) for items in (fit, val)]
    assert not (groups[0] & groups[1] or (groups[0] | groups[1]) & {"0", "1"})
    assert list(map(len, groups)) == [6, 3]
    assert (fit, val) == sample_boards(path, 6, random.Random(0), n_val=3, exclude={"0", "1"})
    w = bootstrap_weights(["a", "a", "b"])
    assert torch.equal(w[:, 0], w[:, 1])
    assert torch.all(w[:, 0] + w[:, 2] == 2)
    assert bootstrap_weights(["a", "a"]) is None
    true = torch.tensor([[True], [True], [False]])
    scores = legal_scores(true, true, w)
    assert scores["legal_acc_ci95"] == [1, 1] and scores["legal_f1"] == 1


def test_crosscoder_evaluates_on_validation_text_and_unseen_games(tmp_path, monkeypatch):
    (tmp_path / "meta.json").write_text("{}")
    np.full(2048, 7, dtype=np.uint16).tofile(tmp_path / "val.bin")
    data = diff.Activations.__new__(diff.Activations)
    data.lang, data.device, data.pad = TokenData(tmp_path), "cpu", 0
    data.games = {g: None for g in diff.SOURCES[1:]}
    data.fit_games = {g: {"seen"} for g in data.games}
    monkeypatch.setattr(diff, "iter_set", lambda name: iter([{"id": "seen-9"}, {"id": "held-1"}]))

    def encode(tok, items):
        assert [item["id"] for item in items] == ["held-1"]
        return [[12] * 30]

    monkeypatch.setattr(diff, "encode", encode)
    monkeypatch.setattr(diff, "collate", lambda ex, rows, pad, dev: (torch.tensor([ex[i] for i in rows]), None))
    monkeypatch.setattr(data, "_one", lambda x, source:
                        (x.flatten(), torch.full((x.numel(),), diff.SOURCES.index(source))))
    acts, src = data.held_out(None, 64)
    assert src.bincount().tolist() == [32, 8, 8, 8, 8]
    assert (acts[src == 0] == 7).all() and (acts[src != 0] == 12).all()
