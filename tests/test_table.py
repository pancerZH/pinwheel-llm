"""Stage-12 table QA data: every answer recomputed from the rendered text, and the two orders hold the same text."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import table_data as T  # noqa: E402
import table_eval as E  # noqa: E402


def parse(text):
    """The table in an item's text -> (header, {name: {col: value}})."""
    lines = [ln for ln in text.splitlines() if ln.startswith("|") and "---" not in ln]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = {}
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows[cells[0]] = {h: int(v.split("=")[-1]) for h, v in zip(header[1:], cells[1:])}
        assert all(v.split("=")[0] == h for h, v in zip(header[1:], cells[1:]) if "=" in v)
    return header, rows


def solve(header, rows, q):
    """Answer a question from the parsed table, independently of table_data."""
    if m := re.fullmatch(r"What is the (\w+) of (\w+)\?", q):
        return str(rows[m[2]][m[1]])
    if m := re.fullmatch(r"In the row where (\w+) is (\d+), what is the (\w+)\?", q):
        (row,) = [r for r in rows.values() if r[m[1]] == int(m[2])]
        return str(row[m[3]])
    if m := re.fullmatch(r"How many rows have (\w+) greater than (\w+)\?", q):
        return str(sum(r[m[1]] > r[m[2]] for r in rows.values()))
    if m := re.fullmatch(r"How many rows have a larger (\w+) than (\w+)\?", q):
        return str(sum(r[m[1]] > rows[m[2]][m[1]] for r in rows.values()))
    if m := re.fullmatch(r"Among rows with (\w+) above (\d+), which name has the (largest|smallest) (\w+)\?", q):
        names = [n for n, r in rows.items() if r[m[1]] > int(m[2])]
        assert 2 <= len(names) <= T.ROWS - 2
        return (max if m[3] == "largest" else min)(names, key=lambda n: rows[n][m[4]])
    if m := re.fullmatch(r"How many rows have (.+)\?", q):
        conds = [re.fullmatch(r"(\w+) (above|below) (\d+)", c).groups() for c in m[1].split(" and ")]
        ok = lambda r: all(r[c] > int(t) if op == "above" else r[c] < int(t) for c, op, t in conds)
        return str(sum(map(ok, rows.values())))
    if m := re.fullmatch(r"In the row with the (largest|smallest) (\w+), what is the (\w+)\?", q):
        pick = max if m[1] == "largest" else min
        return str(pick(rows.values(), key=lambda r: r[m[2]])[m[3]])
    if m := re.fullmatch(r"Which name has the (largest|smallest) (\w+)\?", q):
        pick = max if m[1] == "largest" else min
        return pick(rows, key=lambda n: rows[n][m[2]])
    raise AssertionError(q)


def question_of(text):
    return re.search(r"Question: (.+?\?)", text)[1]


def test_answers_match_an_independent_solver_and_kinds_match_column_order():
    for split, n in (("eval", 60), ("train", 400)):
        for tid, kind, table, q, a in T.items(split, n):
            it = T.item(tid, kind, table, q, a, "after")
            header, rows = parse(it["question"])
            assert len(rows) == T.ROWS and len(header) == T.NUMS + 1
            assert solve(header, rows, question_of(it["question"])) == a == it["answers"][0]
            if kind.startswith(("lookup2", "argmax2")):
                m = re.fullmatch(r"In the row (?:where (\w+) is \d+|with the \w+ (\w+)), what is the (\w+)\?", q)
                assert (header.index(m[1] or m[2]) < header.index(m[3])) == kind.endswith("-near")
            if kind.startswith("rank"):
                ref = re.fullmatch(r"How many rows have a larger \w+ than (\w+)\?", q)[1]
                assert (list(rows).index(ref) < T.ROWS // 2) == (kind == "rank-early")


def test_eval_has_every_kind_per_table_and_orders_hold_the_same_text():
    rows = T.items("eval", 30)
    by_table = {}
    for tid, kind, *_ in rows:
        by_table.setdefault(tid.split("-")[0], set()).add(kind)
    assert all(k == set(T.KINDS) for k in by_table.values())
    for tid, kind, table, q, a in rows:
        x, y = (T.item(tid, kind, table, q, a, o)["question"] for o in ("after", "before"))
        assert x != y and sorted(x.split("\n")) == sorted(y.split("\n"))
        assert y.startswith("Question: ") and x.endswith(q)


def test_seeds_are_disjoint_across_splits_and_training_mix_has_every_kind():
    ids = {s: {r[0].split("-")[0] for r in T.items(s, 50)} for s in ("train", "dev", "eval")}
    assert not (ids["train"] & ids["dev"]) and not (ids["train"] & ids["eval"]) and not (ids["dev"] & ids["eval"])
    kinds = {r[1] for r in T.items("train", 2000)}
    assert kinds == set(T.KINDS)


def test_compare_of_a_file_with_itself_is_zero_and_gap_pairs_by_table(tmp_path, capsys):
    rows = [{"id": f"t{t}-{k}", "subset": k, "em": float((t + i) % 3 == 0), "miss": 0.1 * i}
            for t in range(20) for i, k in enumerate(("lookup2-near", "lookup2-far"))]
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(map(json.dumps, rows)))
    out = tmp_path / "c.json"
    E.compare(type("A", (), {"a": p, "b": p, "keys": ["em", "miss"], "out": out})())
    res = json.loads(out.read_text())
    assert all(v[k]["diff"] == 0 and v[k]["lo"] == 0 for v in res.values() for k in ("em", "miss"))
    E.gap(type("A", (), {"file": p, "x": "lookup2-near", "y": "lookup2-far", "keys": ["miss"]})())
    assert "n     20  miss 0.0000 +0.1000 [+0.1000, +0.1000]" in capsys.readouterr().out


def test_fixed_width_tables_have_two_digit_cells_and_the_answers_still_check(monkeypatch):
    monkeypatch.setattr(T, "NAMES", T.FIXED_NAMES)
    monkeypatch.setattr(T, "NUM", lambda v: f"{v:02d}")
    for tid, kind, table, q, a in T.items("eval", 40):
        it = T.item(tid, kind, table, q, a, "before")
        lines = [ln for ln in it["question"].splitlines() if ln.startswith("|") and "---" not in ln]
        rows = [ln.strip("|").split("|") for ln in lines[1:]]
        assert len(rows) == T.ROWS
        assert all(c.strip() in T.FIXED_NAMES for c, *_ in rows)
        assert all(len(v.strip()) == 2 for _, *vals in rows for v in vals)
        assert all(len(x) == 2 for x in re.findall(r"\b\d+\b", q))  # values and thresholds in the question too
        assert solve(*parse(it["question"]), question_of(it["question"])).lstrip("0") == a.lstrip("0")


def test_labeled_tables_name_each_cell_by_its_column(monkeypatch):
    monkeypatch.setattr(T, "LABELED", True)
    for tid, kind, table, q, a in T.items("eval", 40):
        it = T.item(tid, kind, table, q, a, "after")
        assert it["question"].count("=") == T.ROWS * T.NUMS
        assert solve(*parse(it["question"]), question_of(it["question"])) == a


def test_more_rows_keep_every_answer_and_the_rank_halves(monkeypatch):
    monkeypatch.setattr(T, "ROWS", 32)
    monkeypatch.setattr(T, "LABELED", True)
    for tid, kind, table, q, a in T.items("eval", 20) + T.items("train", 200):
        it = T.item(tid, kind, table, q, a, "after")
        header, rows = parse(it["question"])
        assert len(rows) == 32
        assert solve(header, rows, question_of(it["question"])) == a
        if kind.startswith("rank"):
            ref = re.fullmatch(r"How many rows have a larger \w+ than (\w+)\?", q)[1]
            assert (list(rows).index(ref) < 16) == (kind == "rank-early")
