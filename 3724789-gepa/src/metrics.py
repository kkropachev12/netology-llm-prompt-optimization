"""AIME integer scoring and solution-aware reflection feedback."""

import re
from numbers import Integral

import dspy

_INTEGER = re.compile(r"[+-]?[0-9]+")
_BOX = re.compile(r"\\boxed\s*\{")
_ANSWER_CUE = re.compile(r"\b(?:final\s+)?answer\s*(?:is\b\s*:?\s*|:\s*)", re.IGNORECASE)


def _standalone_answer(raw_answer) -> int | None:
    if isinstance(raw_answer, Integral) and not isinstance(raw_answer, bool):
        return int(raw_answer)
    if not isinstance(raw_answer, str):
        return None

    answer = raw_answer.strip().rstrip(".,!?;:").strip()
    for opening, closing in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if answer.startswith(opening) and answer.endswith(closing):
            answer = answer[len(opening):-len(closing)].strip()
            break
    boxed = re.fullmatch(r"\\boxed\s*\{\s*([+-]?[0-9]+)\s*\}", answer)
    if boxed:
        answer = boxed.group(1)
    if _INTEGER.fullmatch(answer):
        return int(answer)
    return None


def is_exact_format(raw_answer) -> bool:
    """Check whether the answer field contains only a standalone integer."""
    return _standalone_answer(raw_answer) is not None


def _balanced_box_content(text: str, opening: int) -> str | None:
    depth = 0
    for index in range(opening, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1:index]
    return None


def _parse_box_content(content: str | None) -> int | None:
    if content is None:
        return None
    content = content.strip()
    while match := re.fullmatch(r"(?:\\(?:text|mathbf)\s*)?\{(.*)\}", content, re.DOTALL):
        content = match.group(1).strip()
    return int(content) if _INTEGER.fullmatch(content) else None


def _parse_cued_answer(text: str) -> int | None:
    text = text.strip().rstrip(".,!?;:").strip()
    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    return _standalone_answer(text)


def parse_integer_answer(raw_answer) -> int | None:
    """Extract a standalone integer, the last boxed answer, or a final answer cue."""
    standalone = _standalone_answer(raw_answer)
    if standalone is not None:
        return standalone
    if not isinstance(raw_answer, str):
        return None

    boxes = list(_BOX.finditer(raw_answer))
    if boxes:
        content = _balanced_box_content(raw_answer, boxes[-1].end() - 1)
        return _parse_box_content(content)

    cues = list(_ANSWER_CUE.finditer(raw_answer))
    if cues:
        return _parse_cued_answer(raw_answer[cues[-1].end():])

    final_line = raw_answer.strip().splitlines()[-1] if raw_answer.strip() else ""
    equality = re.search(r"(?<![<>=!])=\s*([^=]*)$", final_line)
    if equality:
        return _parse_cued_answer(equality.group(1))
    return None


def evaluate_prediction(gold_answer, raw_pred_answer) -> dict:
    gold = parse_integer_answer(gold_answer)
    parsed = parse_integer_answer(raw_pred_answer)
    error = "format_error" if parsed is None else "correct" if parsed == gold else "wrong_answer"
    return {
        "gold_answer": gold,
        "pred_answer": raw_pred_answer,
        "parsed_answer": parsed,
        "score": float(error == "correct"),
        "error_type": error,
        "exact_format_ok": is_exact_format(raw_pred_answer),
    }


def classify_error(gold_answer, raw_pred_answer) -> str:
    return evaluate_prediction(gold_answer, raw_pred_answer)["error_type"]


def exact_match_metric(gold, pred, trace=None) -> float:
    return evaluate_prediction(gold.answer, pred.get("answer"))["score"]


def metric_with_feedback(gold, pred, trace=None, pred_name=None, pred_trace=None):
    raw_answer = pred.get("answer")
    evaluation = evaluate_prediction(gold.answer, raw_answer)
    correct_answer = evaluation["gold_answer"]
    error = evaluation["error_type"]
    if error == "format_error":
        feedback = (
            f"The final answer must be a valid integer. You responded with "
            f"{raw_answer!r}, which did not contain an extractable integer answer."
        )
    elif error == "correct":
        feedback = "Your answer is correct."
    else:
        feedback = "Your answer is incorrect."
    if not evaluation["exact_format_ok"]:
        if evaluation["parsed_answer"] is not None:
            feedback += f" The integer {evaluation['parsed_answer']} was extracted from {raw_answer!r}."
        feedback += " Return only the concise standalone integer in the answer field."
    feedback += f" The correct answer is '{correct_answer}'."
    if solution := gold.get("solution"):
        feedback += (
            f" Here's the full step-by-step solution:\n{solution}\n\n"
            "Think about what takeaways you can learn from this solution to improve "
            "your future answers and approach to similar problems."
        )
    return dspy.Prediction(score=evaluation["score"], feedback=feedback)


def summarize_records(records) -> dict:
    counts = {
        kind: sum(record["error_type"] == kind for record in records)
        for kind in ("correct", "wrong_answer", "format_error")
    }
    total = len(records)
    return {
        "accuracy": counts["correct"] / total if total else 0.0,
        "exact_format_rate": sum(record["exact_format_ok"] for record in records) / total if total else 0.0,
        "correct": counts["correct"],
        "wrong_answers": counts["wrong_answer"],
        "format_errors": counts["format_error"],
        "total": total,
    }
