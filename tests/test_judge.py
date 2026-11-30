from pinwheel.judge import judge_prompt, parse_scores, score_one


def reply(scores):
    return {"status": "SUCCESS", "structured_output": {"scores": scores}, "usage": {"total_tokens": 1}}


def test_prompt_numbers_the_summaries_and_marks_empty_ones():
    p = judge_prompt("The council closed the library.", ["The library closed.", "  "])
    assert "Article:\nThe council closed the library." in p
    assert "1. The library closed.\n2. (empty)" in p and "do not reward length" in p


def test_scores_must_be_one_per_summary_and_within_1_to_10():
    assert parse_scores(reply([3, 10]), 2) == [3, 10]
    assert parse_scores(reply([3]), 2) is None and parse_scores(reply([0, 4]), 2) is None
    assert parse_scores(reply([3, 4.5]), 2) is None and parse_scores({"status": "ERROR"}, 2) is None


def test_a_bad_reply_is_retried_and_a_judge_that_keeps_failing_gives_none():
    replies = iter([reply([1]), reply([2, 9])])
    scores, info = score_one("a", ["x", "y"], "m", call=lambda prompt, model: next(replies), wait=0)
    assert scores == [2, 9] and info["tries"] == 2 and len(info["errors"]) == 1

    def broken(prompt, model):
        raise TimeoutError("agy hung")
    scores, info = score_one("a", ["x", "y"], "m", call=broken, wait=0)
    assert scores is None and info["tries"] == 3 and "TimeoutError" in info["errors"][0]
