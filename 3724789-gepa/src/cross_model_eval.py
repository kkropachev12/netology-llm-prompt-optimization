"""Evaluate bidirectional prompt transfer on the full unseen AIME test split."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .config import DEEPSEEK, QWEN, MAX_TOTAL_BUDGET_USD, STUDENT_MAX_TOKENS, build_lm
from .metrics import parse_integer_answer, summarize_records
from .pipeline import build_program, evaluate_program, get_instruction, load_program


MODELS = (QWEN, DEEPSEEK)
PROMPTS = ("baseline", "best_qwen", "best_deepseek")


def select_prompt_sources(experiments):
    """Prefer evolved instructions, then validation accuracy and format rate.

    Stable ties follow the experiment plan order. Test results never participate.
    """
    baselines = {row["model"]: row["prompt"] for row in experiments if row["strategy"] == "baseline"}
    return {
        name: max(
            (row for row in experiments if row["model"] == model and row["strategy"] != "baseline"),
            key=lambda row: (
                row["prompt"] != baselines.get(model),
                row["evaluation"]["val"]["accuracy"],
                row["evaluation"]["val"]["exact_format_rate"],
            ),
        )
        for name, model in zip(PROMPTS[1:], MODELS)
    }


def _cell(evaluation, model, prompt, experiment_id, reused, dataset, reused_experiment_id=None):
    records = evaluation["records"]
    if [(record["problem_idx"], record["gold_answer"]) for record in records] != [
        (idx, parse_integer_answer(example.answer)) for idx, example in enumerate(dataset)
    ]:
        raise ValueError("Transfer evaluation must cover the identical ordered AIME test split.")
    return {
        **evaluation,
        **summarize_records(records),
        "model": model,
        "prompt": prompt,
        "source_experiment_id": experiment_id,
        "reused": reused,
        "reused_experiment_id": reused_experiment_id,
    }


def _matching_experiment(experiments, model, instruction, source_id):
    matches = [
        row for row in experiments
        if row["model"] == model and row["prompt"] == instruction
        and row["student_max_tokens"] == STUDENT_MAX_TOKENS[model]
        and row["student_temperature"] == 0.0
    ]
    return next((row for row in matches if row["id"] == source_id), matches[0] if matches else None)


def evaluate_transfers(checkpoint, dataset, budget, directory, num_threads, persist):
    if len(dataset) != 30:
        raise ValueError("Transfer evaluation requires all 30 unseen test examples.")
    experiments = checkpoint["experiments"]
    selected = select_prompt_sources(experiments)
    sources = {name: row["id"] for name, row in selected.items()}
    if checkpoint.get("transfer_prompt_sources", sources) != sources:
        raise ValueError("Selected prompts differ from the checkpoint.")
    checkpoint["transfer_prompt_sources"] = sources
    checkpoint["transfer_selection"] = (
        "Prefer instructions differing from baseline, then highest validation accuracy, "
        "then validation exact format rate, then plan order"
    )
    instructions = {"baseline": get_instruction(build_program())}
    for name, row in selected.items():
        instructions[name] = get_instruction(load_program(directory / row["program_path"]))
        if instructions[name] != row["prompt"]:
            raise ValueError(f"Program instruction differs from checkpoint for {row['id']}.")

    matrix = checkpoint["transfer_matrix"]
    pending = []
    for model in MODELS:
        for name in PROMPTS:
            instruction = instructions[name]
            source_id = sources.get(name, next(
                row["id"] for row in experiments if row["model"] == model and row["strategy"] == "baseline"
            ))
            if name in matrix[model]:
                cell = matrix[model][name]
                if cell["model"] != model or cell["prompt"] != instruction or cell["source_experiment_id"] != source_id:
                    raise ValueError(f"Saved transfer does not match {model} / {name}.")
                _cell(cell, model, instruction, source_id, cell["reused"], dataset)
                continue

            row = _matching_experiment(experiments, model, instruction, source_id)
            if row is not None:
                matrix[model][name] = _cell(
                    row["evaluation"]["test"], model, instruction, source_id, True, dataset, row["id"]
                )
            else:
                pending.append((model, name, instruction, source_id))
    persist(budget.snapshot())

    for model, name, instruction, source_id in pending:
        if previous := next((cell for cell in matrix[model].values() if cell["prompt"] == instruction), None):
            cell = _cell(previous, model, instruction, source_id, True, dataset, previous["reused_experiment_id"])
        else:
            budget.check()
            program = build_program()
            program.predict.signature = program.predict.signature.with_instructions(instruction)
            lm = build_lm(model, temperature=0.0, max_tokens=STUDENT_MAX_TOKENS[model], budget=budget)
            try:
                print(f"Evaluating transfer {name} -> {model} on 30 test problems", flush=True)
                evaluation = evaluate_program(program, dataset, lm, num_threads=num_threads)
                budget.check()
                cell = _cell(evaluation, model, instruction, source_id, False, dataset)
            finally:
                if hasattr(lm, "close"):
                    lm.close()
        matrix[model][name] = cell
        persist(budget.snapshot())
    return matrix


def run_cross_model_eval(max_budget_usd=MAX_TOTAL_BUDGET_USD, num_threads=8, resume_from=None, directory=None):
    from .run_experiments import run_experiments

    return run_experiments(max_budget_usd, num_threads, resume_from, directory, transfer_only=True)


def main():
    from .run_experiments import main as run_main

    return run_main(transfer_only=True)


if __name__ == "__main__":
    sys.exit(main())
