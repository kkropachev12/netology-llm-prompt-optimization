"""Versioned artifact reports and offline study summaries."""

import json
from pathlib import Path

from .config import DEEPSEEK, QWEN, SCHEMA_VERSION


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_checkpoint(path):
    checkpoint = json.loads(Path(path).read_text(encoding="utf-8"))
    if checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected an {SCHEMA_VERSION} checkpoint.")
    return checkpoint


def error_counts(records):
    return {
        kind: sum(record["error_type"] == kind for record in records)
        for kind in ("correct", "wrong_answer", "format_error")
    }


def experiment_summary(experiments):
    return [
        {
            "experiment": row["id"],
            "model": row["model"],
            "provider": row["provider"],
            "seed": row["seed"],
            "max_metric_calls": row["max_metric_calls"],
            "metric_calls": row["optimization"]["stats"]["total_metric_calls"] if row["optimization"] else 0,
            "train_accuracy": row["evaluation"]["train"]["accuracy"],
            "val_accuracy": row["evaluation"]["val"]["accuracy"],
            "test_accuracy": row["evaluation"]["test"]["accuracy"],
            "train_test_gap": row["train_test_gap"],
            "test_exact_format_rate": row["evaluation"]["test"]["exact_format_rate"],
            "test_correct": row["evaluation"]["test"]["correct"],
            "training_time_sec": row["training_time_sec"],
            "api_cost_usd": row["api_cost_usd"],
            "cumulative_spent_usd": row["cumulative_spent_usd"],
        }
        for row in experiments
    ]


def seed_stability(experiments):
    rows = {row["id"]: row for row in experiments}
    ids = ("gepa_medium_deepseek", "gepa_medium_deepseek_seed42")
    if not all(key in rows for key in ids):
        return None
    first, second = (rows[key] for key in ids)
    return {
        "seed_0_accuracy": first["evaluation"]["test"]["accuracy"],
        "seed_42_accuracy": second["evaluation"]["test"]["accuracy"],
        "same_instruction": first["prompt"] == second["prompt"],
    }


def transfer_summary(matrix):
    return [
        {"provider": "openrouter", "instruction": prompt, "model": model,
         "accuracy": cell["accuracy"], "correct": cell["correct"], "total": cell["total"],
         "exact_format_rate": cell["exact_format_rate"],
         "format_errors": cell["format_errors"], "wrong_answers": cell["wrong_answers"],
         "reused": cell["reused"]}
        for model, prompts in matrix.items() for prompt, cell in prompts.items()
    ]


def write_reports(checkpoint, directory):
    from .plotting import generate_charts

    results = checkpoint["experiments"]
    sections = [
        "# AIME prompt comparison", "",
        "Evaluation split sizes: " + ", ".join(
            f"{name}={size}" for name, size in checkpoint["split_sizes"].items()
        ),
        checkpoint["validation_selection"], "",
    ]
    errors = {}
    for model in (QWEN, DEEPSEEK):
        sections.extend([f"## {model}", ""])
        for row in (row for row in results if row["model"] == model):
            comparison = row["prompt_diff"]
            sections.extend([
                f"### {row['id']}",
                "", f"Training seed: {row['seed']}", "", "```json",
                json.dumps({"before": comparison["before"], "after": comparison["after"]}, indent=2),
                "```", "", "```diff", comparison["unified_diff"], "```",
                "", "#### Final instructions", "", row["prompt"], "",
            ])
            errors[row["id"]] = {
                "model": row["model"],
                "strategy": row["strategy"],
                "train_test_gap": row["train_test_gap"],
                "splits": {
                    name: {**summary, "counts": error_counts(summary["records"])}
                    for name, summary in row["evaluation"].items()
                },
            }
    prompt_report = "\n".join(line.rstrip() for section in sections for line in section.split("\n"))
    (directory / "prompt_diffs.md").write_text(prompt_report, encoding="utf-8")
    (directory / "prompt_diff.md").write_text(prompt_report, encoding="utf-8")
    write_json(directory / "error_analysis.json", errors)
    write_json(directory / "cross_model_transfer.json", {
        key: checkpoint[key] for key in (
            "schema_version", "dataset_seed", "dataset_fingerprint", "split_isolation", "split_sizes",
            "max_budget_usd", "spent_usd", "total_api_cost_usd", "provider_breakdown", "model_breakdown",
            "transfer_matrix", "transfer_prompt_sources", "transfer_selection",
        ) if key in checkpoint
    })
    generate_charts(results, directory / "charts", checkpoint=checkpoint)
