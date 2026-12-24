import json
from dataclasses import asdict

import dspy
import pytest
from dspy.lm15 import Message, Request, Response, Usage

from src import config, run_experiments
from src.analysis import experiment_summary, seed_stability, transfer_summary
from src.config import DEEPSEEK, QWEN, MAX_TOTAL_BUDGET_USD, STUDENT_MAX_TOKENS
from src.cross_model_eval import run_cross_model_eval, select_prompt_sources
from src.pipeline import build_program, compute_lm_usage_delta, get_instruction, load_program


def test_env_prefers_environment_then_shared_then_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-openrouter")
    (repo / ".env").write_text("OPENROUTER_API_KEY=repo-openrouter\n")
    shared = tmp_path / ".env.local"
    shared.write_text("OPENAI_API_KEY=shared-openai\nOPENROUTER_API_KEY=shared-openrouter\n")
    import os

    config.load_env()
    assert os.environ["OPENAI_API_KEY"] == "env-openai"
    assert os.environ["OPENROUTER_API_KEY"] == "env-openrouter"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    config.load_env()
    assert os.environ["OPENROUTER_API_KEY"] == "shared-openrouter"
    shared.unlink()
    monkeypatch.delenv("OPENROUTER_API_KEY")
    config.load_env()
    assert os.environ["OPENAI_API_KEY"] == "env-openai"
    assert os.environ["OPENROUTER_API_KEY"] == "repo-openrouter"


def test_full_suite_and_transfer_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "load_env", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-fake-openrouter")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    splits = tuple(
        [dspy.Example(problem=f"{name} problem {idx}", answer=42).with_inputs("problem") for idx in range(size)]
        for name, size in (("train", 45), ("val", 45), ("test", 30))
    )
    monkeypatch.setattr(run_experiments, "load_aime_datasets", lambda seed: splits)

    paid_calls = []

    def fake_call(lm, prompt, **options):
        paid_calls.append((lm.model, isinstance(prompt, Request)))
        lm.update_history({"usage": {"prompt_tokens": 100, "completion_tokens": 100}})
        if isinstance(prompt, Request):
            return Response(
                id=None, model=lm.model,
                message=Message.assistant("<plan>\nChecked.\n</plan>\n<answer>\n42\n</answer>"),
                finish_reason="stop", usage=Usage(input_tokens=100, output_tokens=100),
            )
        return ["Reflected instruction"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    plans = []
    interrupted = False

    def fake_optimize(train, val, student, reflection, metric_calls, *, num_threads, seed):
        nonlocal interrupted
        assert train == splits[0]
        assert val == splits[1][:20]
        assert student.budget is reflection.budget
        assert student.kwargs["max_tokens"] == STUDENT_MAX_TOKENS[config.canonical_model(student.model)]
        assert student.kwargs["temperature"] == 0.0
        assert reflection.model == student.model
        assert reflection.kwargs["max_tokens"] == 1280
        assert reflection.kwargs["temperature"] == 0.7
        if metric_calls == 80 and not interrupted:
            interrupted = True
            raise RuntimeError("Simulated interruption before optimizing")
        plans.append((student.model, metric_calls, seed))
        student("Practice")
        reflection("Reflect")
        program = build_program()
        instruction = f"Solve and verify; {student.model} / {metric_calls} / seed {seed}."
        program.predict.signature = program.predict.signature.with_instructions(instruction)
        return {
            "program": program,
            "elapsed_sec": 1,
            "student_usage": asdict(compute_lm_usage_delta(student, 0, student.model)),
            "reflection_usage": asdict(compute_lm_usage_delta(reflection, 0, reflection.model)),
            "stats": {"total_metric_calls": metric_calls},
            "prompt": instruction,
        }

    monkeypatch.setattr(run_experiments, "run_gepa_optimization", fake_optimize)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        run_experiments.run_experiments(num_threads=2, directory=tmp_path)
    partial = json.loads((tmp_path / "experiment_results.json").read_text())
    assert [row["id"] for row in partial["experiments"]] == ["baseline_deepseek", "gepa_light_deepseek"]
    assert len(paid_calls) == 192
    with pytest.raises(ValueError, match="eight experiments"):
        run_cross_model_eval(directory=tmp_path)
    assert len(paid_calls) == 192
    checkpoint = run_experiments.run_experiments(num_threads=2, directory=tmp_path)
    assert checkpoint["schema_version"] == "aime-1"
    assert checkpoint["split_sizes"] == {"train": 45, "val": 20, "test": 30}
    assert checkpoint["split_isolation"]["val_size"] == 45
    assert [row["id"] for row in checkpoint["experiments"]] == [
        "baseline_deepseek", "gepa_light_deepseek", "gepa_medium_deepseek",
        "baseline_qwen", "gepa_light_qwen", "gepa_medium_qwen", "gepa_heavy_deepseek",
        "gepa_medium_deepseek_seed42",
    ]
    assert plans == [(f"openai/{DEEPSEEK}", 40, 0), (f"openai/{DEEPSEEK}", 80, 0),
                     (f"openai/{QWEN}", 40, 0), (f"openai/{QWEN}", 80, 0),
                     (f"openai/{DEEPSEEK}", 130, 0),
                     (f"openai/{DEEPSEEK}", 80, 42)]
    assert sum(is_request for _, is_request in paid_calls) == 820
    assert len(paid_calls) == 832
    assert checkpoint["provider_breakdown"]["openrouter"]["calls"] == 832
    assert checkpoint["model_breakdown"][DEEPSEEK]["calls"] == 513
    assert checkpoint["model_breakdown"][QWEN]["calls"] == 319
    assert checkpoint["spent_usd"] <= MAX_TOTAL_BUDGET_USD == 0.90
    assert checkpoint["reserved_usd"] == 0
    assert len(experiment_summary(checkpoint["experiments"])) == 8
    assert seed_stability(checkpoint["experiments"])["same_instruction"] is False
    for row in checkpoint["experiments"]:
        assert row["train_test_gap"] == 0
        assert set(row["evaluation"]) == {"train", "val", "test"}
        for name, size in checkpoint["split_sizes"].items():
            evaluation = row["evaluation"][name]
            assert evaluation["accuracy"] == evaluation["exact_format_rate"] == 1.0
            assert evaluation["correct"] == evaluation["total"] == size
            assert evaluation["format_errors"] == evaluation["wrong_answers"] == 0
            assert len(evaluation["records"]) == size
            assert evaluation["elapsed_sec"] >= 0 and evaluation["mean_latency_sec"] >= 0
            assert all(record["exact_format_ok"] for record in evaluation["records"])

    matrix = checkpoint["transfer_matrix"]
    assert set(matrix) == {QWEN, DEEPSEEK}
    sources = checkpoint["transfer_prompt_sources"]
    assert sources == {"best_qwen": "gepa_light_qwen", "best_deepseek": "gepa_light_deepseek"}
    for model in matrix:
        assert set(matrix[model]) == {"baseline", "best_deepseek", "best_qwen"}
        for cell in matrix[model].values():
            assert cell["total"] == 30
            assert cell["correct"] == 30
            assert cell["exact_format_rate"] == 1.0
            assert [r["problem_idx"] for r in cell["records"]] == list(range(30))
    assert not matrix[QWEN]["best_deepseek"]["reused"]
    assert not matrix[DEEPSEEK]["best_qwen"]["reused"]
    assert sum(row["reused"] for row in transfer_summary(matrix)) == 4
    rows = {row["id"]: row for row in checkpoint["experiments"]}
    for model, name in ((QWEN, "best_deepseek"), (DEEPSEEK, "best_qwen")):
        row = rows[sources[name]]
        assert matrix[model][name]["prompt"] == get_instruction(load_program(tmp_path / row["program_path"]))
        assert row["prompt"] in row["prompt_diff"]["unified_diff"]

    saved = json.loads((tmp_path / "experiment_results.json").read_text())
    report = json.loads((tmp_path / "cross_model_transfer.json").read_text())
    assert saved == checkpoint
    assert report["transfer_matrix"] == matrix
    assert report["provider_breakdown"] == checkpoint["provider_breakdown"]
    errors = json.loads((tmp_path / "error_analysis.json").read_text())
    assert set(errors) == set(rows)
    for experiment in errors.values():
        assert set(experiment["splits"]) == {"train", "val", "test"}
    assert (tmp_path / "prompt_diff.md").read_text() == (tmp_path / "prompt_diffs.md").read_text()
    for filename in ("budget_progression", "seed_stability", "provider_costs", "cross_model_transfer",
                     "accuracy_comparison", "error_breakdown", "cost_time_vs_accuracy"):
        assert (tmp_path / "charts" / f"{filename}.png").is_file()
    assert all("sk-fake" not in path.read_text() for path in tmp_path.rglob("*.json"))
    assert run_cross_model_eval(num_threads=2, directory=tmp_path) == checkpoint
    assert len(paid_calls) == 832


@pytest.mark.parametrize("old_schema", [1, "unknown"])
def test_old_checkpoint_refused_before_any_evaluation(tmp_path, monkeypatch, old_schema):
    path = tmp_path / "experiment_results.json"
    path.write_text(json.dumps({"schema_version": old_schema, "experiments": [], "spent_usd": 0.1}))

    def unexpected_load(*args, **kwargs):
        pytest.fail("Incompatible artifacts must be rejected before loading datasets")

    monkeypatch.setattr(run_experiments, "load_aime_datasets", unexpected_load)
    with pytest.raises(ValueError, match="aime-1 checkpoint"):
        run_experiments.run_experiments(directory=tmp_path)
    assert json.loads(path.read_text())["schema_version"] == old_schema


@pytest.mark.parametrize("deepseek_prompt", ["Baseline DeepSeek", "Evolved DeepSeek"])
def test_transfer_prompt_selection_does_not_use_test_accuracy(deepseek_prompt):
    def row(model, strategy, prompt, val_accuracy, format_rate, test_accuracy):
        return {
            "id": f"{model}/{strategy}/{format_rate}",
            "model": model,
            "strategy": strategy,
            "prompt": prompt,
            "evaluation": {
                "val": {"accuracy": val_accuracy, "exact_format_rate": format_rate},
                "test": {"accuracy": test_accuracy},
            },
        }

    qwen = row(QWEN, "medium", "Evolved Qwen", 0.65, 0.9, 0.2)
    deepseek = row(DEEPSEEK, "light", deepseek_prompt, 0.8, 0.95, 0.3)
    experiments = [
        row(QWEN, "baseline", "Baseline Qwen", 1.0, 1.0, 1.0),
        row(QWEN, "light", "Baseline Qwen", 0.9, 1.0, 0.9),
        qwen,
        row(DEEPSEEK, "baseline", "Baseline DeepSeek", 1.0, 1.0, 1.0),
        row(DEEPSEEK, "medium", deepseek_prompt, 0.8, 0.9, 0.9),
        row(DEEPSEEK, "heavy", deepseek_prompt, 0.7, 1.0, 0.9),
        deepseek,
    ]
    assert select_prompt_sources(experiments) == {"best_qwen": qwen, "best_deepseek": deepseek}


def test_real_gepa_uses_shared_budget_offline(monkeypatch):
    from src.budget import Budget
    from src.pipeline import run_gepa_optimization

    monkeypatch.setattr(config, "load_env", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-fake-openrouter")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    def fake_call(lm, prompt, **options):
        lm.update_history({"usage": {"prompt_tokens": 40, "completion_tokens": 20}})
        if isinstance(prompt, Request):
            answer = "42" if "Verify your arithmetic" in prompt.system else "0"
            return Response(
                id=None, model=lm.model,
                message=Message.assistant(f"<plan>\nChecked.\n</plan>\n<answer>\n{answer}\n</answer>"),
                finish_reason="stop", usage=Usage(input_tokens=40, output_tokens=20),
            )
        return ["Verify your arithmetic and return the final integer answer."]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    train = [dspy.Example(problem=f"train {i}", answer=42).with_inputs("problem") for i in range(45)]
    val = [dspy.Example(problem=f"val {i}", answer=42).with_inputs("problem") for i in range(20)]
    budget = Budget()
    student = config.build_lm(DEEPSEEK, temperature=0.0, budget=budget)
    reflection = config.build_lm(DEEPSEEK, max_tokens=1280, temperature=0.7, budget=budget)
    try:
        result = run_gepa_optimization(train, val, student, reflection, 40, num_threads=2, seed=0)
        assert result["stats"]["total_metric_calls"] >= 20
        assert result["student_usage"]["call_count"] > 0
        assert result["reflection_usage"]["call_count"] > 0
        snapshot = budget.snapshot()
        total_calls = result["student_usage"]["call_count"] + result["reflection_usage"]["call_count"]
        assert snapshot["provider_breakdown"]["openrouter"]["calls"] == total_calls
        assert snapshot["model_breakdown"][DEEPSEEK]["calls"] == total_calls
        assert budget.spent < MAX_TOTAL_BUDGET_USD
        assert budget.reserved == 0
    finally:
        student.close()
        reflection.close()
