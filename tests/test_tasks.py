import re
import random

from pinwheel import tasks
from pinwheel.qa import score_item


def test_solutions_check_and_are_right():
    rng = random.Random(0)
    for _ in range(200):
        for task, level in [("track", rng.randint(1, 12)), ("mult", (rng.randint(1, 6), rng.randint(1, 6))),
                            ("count", rng.randint(3, 6))]:
            it = tasks.make(task, level, rng)
            assert tasks.check(it, it["target"]), it
            if task == "track":  # run the program itself
                env = {}
                exec(it["context"].replace(". ", "\n").rstrip("."), {}, env)
                var = it["question"].removeprefix("What is ").rstrip("?")
                assert str(env[var]) == it["answers"][0]
                assert it["context"].count("=") == 2 * level
                assert it["target"].count(". ") >= level  # the chain is copied back to its number
            if task == "mult":
                a, b = it["question"].removeprefix("What is ").rstrip("?").split(" * ")
                assert (len(a), len(b)) == level and int(a) * int(b) == int(it["answers"][0])


def test_track_and_mult_only_the_answer_counts():
    it = tasks.make("mult", (2, 2), random.Random(1))
    right = it["answers"][0]
    assert tasks.check(it, f"Answer: {right}")
    assert tasks.check(it, f"nonsense. Answer: {right}\n")
    assert not tasks.check(it, f"Answer: {int(right) + 1}")
    assert not tasks.check(it, f"Answer: {right}0")
    assert not tasks.check(it, f"Answer: {right}. More text")
    assert not tasks.check(it, right)
    assert score_item(it, f"Answer: {right}") == (1.0, 1.0)


def test_count_checks_every_step():
    it = {"task": "count", "numbers": [2, 25, 6, 6], "goal": 50, "answers": ["50"]}
    assert tasks.check(it, "6 / 6 = 1. 25 * 2 = 50. 50 * 1 = 50.")
    assert tasks.check(it, " 25 * 2 = 50.  6 / 6 = 1.\n50 * 1 = 50. ")
    assert not tasks.check(it, "25 * 2 = 50.")  # the 6s are left unused
    assert not tasks.check(it, "6 / 6 = 1. 25 * 2 = 50. 50 * 1 = 50. Answer: 50")  # extra text
    assert not tasks.check(it, "6 / 6 = 1. 25 * 2 = 51. 51 - 1 = 50.")  # wrong arithmetic
    assert not tasks.check(it, "6 - 6 = 0. 25 * 2 = 50. 50 + 0 = 50.")  # results must be positive
    assert not tasks.check(it, "25 / 2 = 12. 12 * 6 = 72. 72 - 6 = 66.")  # inexact division
    assert not tasks.check(it, "50 * 1 = 50. 6 / 6 = 1. 25 * 2 = 50.")  # 50 and 1 used before they exist
    assert not tasks.check(it, "6 / 6 = 1. 6 / 6 = 1. 25 * 2 = 50.")  # a number used twice
    assert not tasks.check(it, "")


def test_random_rate_is_a_probability_of_solving():
    it = {"task": "count", "numbers": [3, 5], "goal": 8, "answers": ["8"]}
    # moves from (5, 3): + 8, * 15, - 2: one in three reaches 8
    assert abs(tasks.random_rate(it, n=3000) - 1 / 3) < 0.04


def test_state_format_checks_and_tracks_what_is_left():
    rng = random.Random(2)
    for _ in range(200):
        for task, level in [("track", rng.randint(1, 12)), ("mult", (rng.randint(1, 6), rng.randint(1, 6))),
                            ("count", rng.randint(3, 6))]:
            it = tasks.make(task, level, rng)
            s = tasks.with_state(it)
            assert tasks.check(s, s["target"]), s
            lefts = [x.removeprefix("Left ") for x in s["target"].split(". ") if x.startswith("Left ")]
            if task == "count":
                assert len(lefts) == level - 1 and lefts[-1].rstrip(".") == str(it["goal"])
                assert [len(x.split()) for x in lefts] == list(range(level - 1, 0, -1))
            if task == "mult":
                b = it["question"].rstrip("?").split(" * ")[1]
                assert len(lefts) == sum(d != "0" for d in b) and lefts[-1] == "0"
            if task == "track":
                assert s == it
    it = {"task": "count", "numbers": [2, 25, 6, 6], "goal": 50, "answers": ["50"]}
    assert tasks.check(it, "6 / 6 = 1. Left 2 25 1. 25 * 2 = 50. Left 1 50. 50 * 1 = 50. Left 50.")
    assert not tasks.check(it, "6 / 6 = 1. Left 2 25 1. 25 * 2 = 50. Left 1 50.")  # the 1 is left unused


def test_mult_solution_in_state_and_reversed_formats():
    rng = random.Random(4)
    for _ in range(300):
        it = tasks.make("mult", (rng.randint(1, 7), rng.randint(1, 7)), rng)
        plain = tasks.with_state(it)["target"]
        assert re.sub(r" Left \d+\.", "", plain) == it["target"]  # the usual solution with what is left added
        rev = tasks.with_state(it, reverse=True)
        assert tasks.check(rev, rev["target"]) and rev["target"].count("Left") == plain.count("Left")
        for x, op, y, z in re.findall(r"(\d+) ([*+]) (\d+) = (\d+)\.", rev["target"]):
            if op == "+":
                x, y = x[::-1], y[::-1]  # sums read reversed numbers
            assert int(x) * int(y) == int(z[::-1]) if op == "*" else int(x) + int(y) == int(z[::-1])
    assert tasks.mult_solution(343, 70, reverse=True) == "343 * 70 = 01042. Left 0. Answer: 24010"
