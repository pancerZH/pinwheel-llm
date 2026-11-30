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
