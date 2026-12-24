import dspy
import pytest

from src.metrics import (
    classify_error, evaluate_prediction, exact_match_metric, is_exact_format,
    metric_with_feedback, parse_integer_answer, summarize_records,
)


@pytest.mark.parametrize(("raw", "expected", "exact"), [
    (42, 42, True),
    ("  042 \n", 42, True),
    (r"\boxed{42}", 42, True),
    (r"$\boxed{ 42 }$.", 42, True),
    (r"\(\boxed{42}\)", 42, True),
    ("$42$", 42, True),
    ("$$-7$$!", -7, True),
    ("42!", 42, True),
    ("-7.", -7, True),
    ("0", 0, True),
    ("+0", 0, True),
    (r"Solving gives \boxed{16}.", 16, False),
    (r"Substitution gives 13, and then \boxed{42}.", 42, False),
    (r"First \boxed{5}, finally \boxed{-7}.", -7, False),
    (r"Therefore \boxed{\text{16}}.", 16, False),
    (r"Therefore \boxed{\mathbf{42}}.", 42, False),
    (r"\boxed{{42}}", 42, False),
    (r"Therefore \boxed{\text{{-7}}}.", -7, False),
    (r"Thus \boxed{ 0 }.", 0, False),
    (r"\boxed{16} followed by answer: 42", 16, False),
    ("the answer is 42", 42, False),
    ("Calculating 7 times 6 gives 42. Final answer is 42.", 42, False),
    ("answer: 42!", 42, False),
    ("answer is **42**.", 42, False),
    ("Final answer: $-7$.", -7, False),
    ("Work.\n2 + 2 = 4.", 4, False),
    ("Work.\nx = 20 + 22 = 42.", 42, False),
    ("Final answer is 0.", 0, False),
    ("42.0", None, False),
    ("41 or 42", None, False),
    ("1,000", None, False),
    ("1/2", None, False),
    ("3.14", None, False),
    ("There are 16 cases and 42 ways.", None, False),
    ("Answer is 3.14.", None, False),
    ("Answer is **1/2**.", None, False),
    ("Answer: 42 or 43.", None, False),
    ("x = 3.14.", None, False),
    ("x = 1/2.", None, False),
    ("x >= 42", None, False),
    ("x = 42\nMore calculation follows.", None, False),
    (r"\boxed{4+2}", None, False),
    (r"\boxed{\text{3.14}}", None, False),
    (r"\boxed{1/2}", None, False),
    (r"\boxed{42} and \boxed{1/2}", None, False),
    (r"\boxed{42", None, False),
    (None, None, False),
    (True, None, False),
    (42.0, None, False),
    ("", None, False),
])
def test_parse_integer_answer(raw, expected, exact):
    assert parse_integer_answer(raw) == expected
    assert is_exact_format(raw) is exact


@pytest.mark.parametrize(("raw", "score", "error", "exact"), [
    ("42", 1.0, "correct", True),
    (r"\boxed{42}", 1.0, "correct", True),
    ("43", 0.0, "wrong_answer", True),
    ("Answer: 42", 1.0, "correct", False),
    ("Answer: 43", 0.0, "wrong_answer", False),
    (None, 0.0, "format_error", False),
])
def test_scoring_and_classification(raw, score, error, exact):
    gold = dspy.Example(answer=42)
    pred = dspy.Prediction(answer=raw)
    assert exact_match_metric(gold, pred) == score
    assert classify_error(gold.answer, raw) == error
    evaluation = evaluate_prediction(gold.answer, raw)
    assert evaluation["score"] == score
    assert evaluation["error_type"] == error
    assert evaluation["exact_format_ok"] is exact


def test_summary_tracks_format_independently():
    records = [evaluate_prediction(42, raw) for raw in ["42", "Answer: 42", "43", "Answer: 43", "unknown"]]
    assert summarize_records(records) == {
        "accuracy": 0.4,
        "exact_format_rate": 0.4,
        "correct": 2,
        "wrong_answers": 2,
        "format_errors": 1,
        "total": 5,
    }


def test_feedback_correct():
    feedback = metric_with_feedback(dspy.Example(answer=42), dspy.Prediction(answer="42"))
    assert feedback.score == 1.0
    assert "Your answer is correct." in feedback.feedback
    assert "42" in feedback.feedback


def test_feedback_wrong_with_solution():
    gold = dspy.Example(answer=42, solution="Multiply six by seven.")
    result = metric_with_feedback(gold, dspy.Prediction(answer="43"), pred_name="predict")
    assert result.score == 0.0
    assert "incorrect" in result.feedback
    assert "42" in result.feedback
    assert gold.solution in result.feedback
    assert "takeaways" in result.feedback


def test_feedback_wrong_without_solution():
    result = metric_with_feedback(dspy.Example(answer=42), dspy.Prediction(answer="43"))
    assert result.score == 0.0
    assert "incorrect" in result.feedback
    assert "42" in result.feedback
    assert "step-by-step solution" not in result.feedback


def test_feedback_nonexact_correct():
    gold = dspy.Example(answer=42, solution="Multiply six by seven.")
    result = metric_with_feedback(gold, dspy.Prediction(answer="Answer: 42"))
    assert result.score == 1.0
    assert "Your answer is correct." in result.feedback
    assert "extracted" in result.feedback
    assert "standalone integer" in result.feedback
    assert "Answer: 42" in result.feedback
    assert gold.solution in result.feedback


def test_feedback_format_error():
    gold = dspy.Example(answer=42, solution="Multiply six by seven.")
    result = metric_with_feedback(gold, dspy.Prediction(answer="Answer: 3.14"))
    assert result.score == 0.0
    assert "valid integer" in result.feedback
    assert "Answer: 3.14" in result.feedback
    assert gold.solution in result.feedback
