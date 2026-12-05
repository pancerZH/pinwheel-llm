import numpy as np

from scripts import regress
from pinwheel.interp.fisher import split_game_examples
from scripts.move_leak import coordinate_runs


def test_incomplete_comparisons_and_legacy_multi_checkpoint_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert not regress.compare_runs("a", "b", allow_partial=True)
    folder = tmp_path / "runs/mines"
    folder.mkdir(parents=True)
    (folder / "a-leak.txt").write_text(
        "ckpt/b.pt\tmove-token prob 0.1%\tfree text 99.00 per 1000 tokens\tlongest run 9\n"
        "ckpt/a.pt\tmove-token prob 0.1%\tfree text 1.00 per 1000 tokens\tlongest run 1\n"
    )
    assert regress._read_leak("a") == {"move-token": (1, 1)}
    bench = tmp_path / "runs/bench"
    bench.mkdir()
    for name in ("a", "b"):
        np.savez(bench / f"{name}.npz", hellaswag__correct=np.zeros(10042, dtype=bool))
    assert not regress.compare_runs("a", "b")
    assert regress.compare_runs("a", "b", allow_partial=True)
    report = capsys.readouterr().out
    assert "INCOMPLETE" in report and "a: mines-coord" in report and "paired McNemar" in report


def test_coordinate_leakage_counts_runs_within_each_continuation():
    assert coordinate_runs(["g9 e3 i7. b6", "a1 mixh2 a10 h7j i4", ""]) == (6, 3)
    assert coordinate_runs(["g9", "a1 e2"]) == (3, 2)


def test_pruning_fit_and_evaluation_split_by_game():
    items = [{"id": f"c{game}-{stage}"} for game in range(9) for stage in ("Cross-1", "Cross-2", "PLL")]
    fit, held_out = split_game_examples(items, 8, 7)
    games = lambda rows: {r["id"].split("-", 1)[0] for r in rows}
    assert (len(fit), len(held_out)) == (8, 7)
    assert games(fit).isdisjoint(games(held_out))
