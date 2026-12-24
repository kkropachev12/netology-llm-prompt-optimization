"""DSPy programs, evaluation, optimization, token accounting and prompt analysis."""

import difflib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import dspy
from dspy.utils.exceptions import AdapterParseError

from .budget import entry_cost
from .metrics import evaluate_prediction, metric_with_feedback, parse_integer_answer, summarize_records


class GenerateResponse(dspy.Signature):
    """Solve the problem and provide the answer in the correct format."""

    problem = dspy.InputField()
    answer = dspy.OutputField()


def build_program():
    return dspy.ChainOfThought(GenerateResponse)


def get_instruction(program) -> str:
    predictor = getattr(program, "predict", None)
    signature = getattr(predictor, "signature", None)
    if signature is None:
        named_predictors = dict(program.named_predictors())
        if not named_predictors:
            raise ValueError("Program has no predictor signature.")
        signature = next(iter(named_predictors.values())).signature
    return str(signature.instructions)


@dataclass(frozen=True)
class UsageSnapshot:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    call_count: int
    estimated_cost_usd: float
    provider_reported_cost_usd: float | None
    cost_usd: float


def compute_lm_usage_delta(lm, start_idx: int, model_name: str) -> UsageSnapshot:
    prompt = completion = total = 0
    estimated_cost = effective_cost = 0.0
    reported_cost = None
    history = lm.history[start_idx:]
    for entry in history:
        usage = entry.get("usage") or {}
        inputs = usage.get("prompt_tokens") or 0
        outputs = usage.get("completion_tokens") or 0
        prompt += inputs
        completion += outputs
        total += usage.get("total_tokens") if usage.get("total_tokens") is not None else inputs + outputs
        estimated, reported = entry_cost(entry, model_name)
        estimated_cost += estimated
        effective_cost += max(estimated, reported or 0.0)
        if reported is not None:
            reported_cost = (reported_cost or 0.0) + reported
    return UsageSnapshot(
        prompt, completion, total, len(history), estimated_cost, reported_cost, effective_cost
    )


def evaluate_program(program, dataset, lm, num_threads: int = 8) -> dict:
    start_idx = len(lm.history)
    started = time.perf_counter()

    def evaluate_one(item):
        idx, gold = item
        started_item = time.perf_counter()
        try:
            with dspy.context(lm=lm):
                pred = program(**gold.inputs())
        except AdapterParseError as exc:
            return {
                "problem_idx": idx,
                "gold_answer": parse_integer_answer(gold.answer),
                "pred_answer": exc.lm_response,
                "parsed_answer": None,
                "score": 0.0,
                "error_type": "format_error",
                "exact_format_ok": False,
                "latency_sec": time.perf_counter() - started_item,
                "reasoning_preview": "",
            }
        raw_answer = pred.get("answer")
        return {
            "problem_idx": idx,
            **evaluate_prediction(gold.answer, raw_answer),
            "latency_sec": time.perf_counter() - started_item,
            "reasoning_preview": str(pred.get("reasoning") or "")[:500],
        }

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        try:
            records = list(pool.map(evaluate_one, enumerate(dataset)))
        except Exception:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return {
        **summarize_records(records),
        "elapsed_sec": time.perf_counter() - started,
        "mean_latency_sec": sum(record["latency_sec"] for record in records) / len(records) if records else 0.0,
        "usage": asdict(compute_lm_usage_delta(lm, start_idx, lm.model)),
        "records": records,
    }


def run_gepa_optimization(
    train_set,
    val_set,
    student_lm,
    reflection_lm,
    max_metric_calls: int,
    reflection_minibatch_size: int = 3,
    num_threads: int = 8,
    seed: int = 0,
) -> dict:
    student_start = len(student_lm.history)
    reflection_start = len(reflection_lm.history)
    started = time.perf_counter()
    optimizer = dspy.GEPA(
        metric=metric_with_feedback,
        max_metric_calls=max_metric_calls,
        reflection_minibatch_size=reflection_minibatch_size,
        reflection_lm=reflection_lm,
        num_threads=num_threads,
        track_stats=True,
        add_format_failure_as_feedback=True,
        seed=seed,
    )
    with dspy.context(lm=student_lm):
        program = optimizer.compile(build_program(), trainset=train_set, valset=val_set)
    elapsed = time.perf_counter() - started
    details = program.detailed_results
    return {
        "program": program,
        "elapsed_sec": elapsed,
        "student_usage": asdict(compute_lm_usage_delta(student_lm, student_start, student_lm.model)),
        "reflection_usage": asdict(
            compute_lm_usage_delta(reflection_lm, reflection_start, reflection_lm.model)
        ),
        "stats": {
            "candidate_count": len(details.val_aggregate_scores),
            "val_aggregate_scores": [float(score) for score in details.val_aggregate_scores],
            "best_idx": details.best_idx,
            "total_metric_calls": details.total_metric_calls,
            "num_full_val_evals": details.num_full_val_evals,
            "seed": details.seed,
        },
        "prompt": get_instruction(program),
    }


def save_program(program, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path))


def load_program(path: str | Path):
    program = build_program()
    program.load(str(path))
    return program


def analyze_prompt(prompt_text: str) -> dict:
    features = {
        "step_by_step": r"step[- ]by[- ]step|stepwise|break down|systematic(?:ally)?",
        "format_rules": r"\b(?:format|integer|boxed|output only|final answer)\b",
        "verification": r"\b(?:verify|check|double[- ]check|validate|confirm)\b",
        "edge_cases": r"\b(?:edge cases?|special cases?|boundary|exceptions?|pitfalls?)\b",
        "examples": r"\b(?:examples?|e\.g\.|for instance|such as)\b",
    }
    return {
        "char_count": len(prompt_text),
        "word_count": len(prompt_text.split()),
        "line_count": len(prompt_text.splitlines()),
        "features": {
            name: bool(re.search(pattern, prompt_text, re.IGNORECASE))
            for name, pattern in features.items()
        },
    }


def diff_prompts(before: str, after: str) -> dict:
    return {
        "before": analyze_prompt(before),
        "after": analyze_prompt(after),
        "unified_diff": "\n".join(difflib.unified_diff(
            before.splitlines(), after.splitlines(), fromfile="baseline", tofile="optimized", lineterm=""
        )),
    }
