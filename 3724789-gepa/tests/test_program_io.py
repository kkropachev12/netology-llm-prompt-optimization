import json
import sys
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
from dspy.lm15 import Config, Message, Request
from dspy.utils.exceptions import AdapterParseError, LMProviderError

from src import run_experiments
from src.budget import Budget, BudgetExceeded, BudgetedLM
from src.config import QWEN
from src.pipeline import (
    analyze_prompt,
    build_program,
    compute_lm_usage_delta,
    diff_prompts,
    evaluate_program,
    get_instruction,
    load_program,
    save_program,
)


def test_program_round_trip(tmp_path):
    program = build_program()
    custom = "Find the answer step by step. Verify and return only an integer."
    program.predict.signature = program.predict.signature.with_instructions(custom)
    path = tmp_path / "program.json"
    save_program(program, path)
    restored = load_program(path)
    assert get_instruction(restored) == custom
    assert list(restored.predict.signature.input_fields) == ["problem"]
    assert list(restored.predict.signature.output_fields) == ["reasoning", "answer"]


def test_saved_gepa_program_loads():
    path = (
        Path(__file__).resolve().parents[1]
        / "artifacts" / "programs" / "gepa_medium_qwen.json"
    )
    if not path.is_file():
        pytest.skip("Saved GEPA program artifact is unavailable.")
    saved_instruction = json.loads(path.read_text(encoding="utf-8"))["predict"]["signature"]["instructions"]
    restored = load_program(path)
    assert get_instruction(restored) == saved_instruction
    assert get_instruction(restored) != get_instruction(build_program())
    assert list(restored.predict.signature.input_fields) == ["problem"]
    assert list(restored.predict.signature.output_fields) == ["reasoning", "answer"]


def test_usage_delta():
    lm = SimpleNamespace(history=[
        {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        {"usage": {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000}},
        {"usage": {"prompt_tokens": 2000, "completion_tokens": 1000}, "cost": 0.001},
    ])
    usage = compute_lm_usage_delta(lm, 1, QWEN)
    assert usage.prompt_tokens == 3000
    assert usage.completion_tokens == 3000
    assert usage.total_tokens == 6000
    assert usage.call_count == 2
    assert usage.estimated_cost_usd == pytest.approx(0.000975)
    assert usage.provider_reported_cost_usd == pytest.approx(0.001)
    assert usage.cost_usd == pytest.approx(0.001585)


def test_prompt_analysis_and_diff():
    before = "Solve the problem."
    after = "Solve step by step.\nVerify edge cases. Return only an integer. For example, 42."
    metrics = analyze_prompt(after)
    assert metrics["char_count"] == len(after)
    assert metrics["word_count"] == len(after.split())
    assert metrics["line_count"] == 2
    assert all(metrics["features"].values())
    diff = diff_prompts(before, after)
    assert diff["before"] == analyze_prompt(before)
    assert diff["after"] == metrics
    assert "-Solve the problem." in diff["unified_diff"]
    assert "+Solve step by step." in diff["unified_diff"]


def test_budget_stops_before_overspending():
    budget = Budget(0.01, spent=0.007)
    budget.reserve(0.002)
    budget.settle(0.002, 0.001)
    assert budget.spent == pytest.approx(0.008)
    with pytest.raises(BudgetExceeded):
        budget.reserve(0.003)
    assert budget.reserved == pytest.approx(0)
    assert budget.spent == pytest.approx(0.008)


def test_budget_releases_unused_token_reservation(monkeypatch):
    def fake_call(lm, prompt, **options):
        lm.update_history({"usage": {"prompt_tokens": 100, "completion_tokens": 100}})
        return ["42"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = Budget(0.0012)
    lm = BudgetedLM(f"openai/{QWEN}", budget=budget, max_tokens=1280, cache=False)
    request = Request(model=lm.model, messages=Message.user("Solve the problem."), config=Config(max_tokens=1280))
    assert lm(request) == ["42"]
    assert lm("Solve another problem.") == ["42"]
    assert budget.spent == pytest.approx(0.000065)
    assert budget.reserved == pytest.approx(0)


@pytest.mark.parametrize("status, recorded_usage, expected_cost", [
    (400, False, 0.0),
    (429, False, 0.0),
    (400, True, 0.0000325),
    (408, False, None),
    (500, False, None),
])
def test_budget_settles_failed_requests(monkeypatch, status, recorded_usage, expected_cost):
    def fail_call(lm, prompt, **options):
        if recorded_usage:
            lm.update_history({"usage": {"prompt_tokens": 100, "completion_tokens": 100}})
        raise LMProviderError("Provider rejected request", status=status)

    monkeypatch.setattr(dspy.LM, "__call__", fail_call)
    budget = Budget(0.01)
    lm = BudgetedLM(f"openai/{QWEN}", budget=budget, max_tokens=1280, cache=False)
    with pytest.raises(LMProviderError):
        lm("Solve the problem.")
    assert budget.reserved == pytest.approx(0)
    if expected_cost is None:
        assert budget.spent > 0
    else:
        assert budget.spent == pytest.approx(expected_cost)


def test_experiment_failure_reports_provider_message_without_key(monkeypatch, capsys):
    def fail_run(*args):
        raise LMProviderError("Invalid request (key sk-test-secret and sk-or-test-secret)", status=400)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    monkeypatch.setattr(run_experiments, "run_experiments", fail_run)
    monkeypatch.setattr(sys, "argv", ["run_experiments"])
    assert run_experiments.main() == 1
    error = capsys.readouterr().err
    assert "HTTP status 400" in error
    assert "Invalid request" in error
    assert "[redacted]" in error
    assert "sk-test-secret" not in error
    assert "sk-or-test-secret" not in error


def test_evaluation_adapter_parse_failure():
    class MalformedProgram:
        def __call__(self, **kwargs):
            raise AdapterParseError("test", build_program().predict.signature, "42")

    example = dspy.Example(problem="example", answer=42).with_inputs("problem")
    lm = SimpleNamespace(model=QWEN, history=[])
    result = evaluate_program(MalformedProgram(), [example], lm, num_threads=1)
    assert result["accuracy"] == 0.0
    assert result["records"][0]["error_type"] == "format_error"
    assert result["records"][0]["pred_answer"] == "42"
    assert result["records"][0]["exact_format_ok"] is False
    assert result["exact_format_rate"] == 0.0
