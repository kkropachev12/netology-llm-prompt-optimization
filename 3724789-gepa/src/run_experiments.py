"""Run the AIME experiments and cross-model transfers with one budget."""

import argparse
import fcntl
import hashlib
import os
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dspy.utils.exceptions import LMError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .analysis import read_checkpoint, write_json, write_reports
from .budget import Budget, BudgetExceeded
from .config import (
    ARTIFACTS_DIR, DEEPSEEK, QWEN, MAX_TOTAL_BUDGET_USD, MODEL_SPECS, REFLECTION_MAX_TOKENS,
    SCHEMA_VERSION, STUDENT_MAX_TOKENS, VAL_OPT_SIZE, build_lm, redact,
)
from .cross_model_eval import evaluate_transfers
from .data import check_split_isolation, load_aime_datasets
from .pipeline import (
    build_program, diff_prompts, evaluate_program, get_instruction, run_gepa_optimization, save_program,
)


@dataclass(frozen=True)
class Experiment:
    id: str
    model: str
    strategy: str
    metric_calls: int = 0
    seed: int = 0
    val_opt_size: int = 0


EXPERIMENTS = (
    Experiment("baseline_deepseek", DEEPSEEK, "baseline"),
    Experiment("gepa_light_deepseek", DEEPSEEK, "light", 40, val_opt_size=VAL_OPT_SIZE),
    Experiment("gepa_medium_deepseek", DEEPSEEK, "medium", 80, val_opt_size=VAL_OPT_SIZE),
    Experiment("baseline_qwen", QWEN, "baseline"),
    Experiment("gepa_light_qwen", QWEN, "light", 40, val_opt_size=VAL_OPT_SIZE),
    Experiment("gepa_medium_qwen", QWEN, "medium", 80, val_opt_size=VAL_OPT_SIZE),
    Experiment("gepa_heavy_deepseek", DEEPSEEK, "heavy", 130, val_opt_size=VAL_OPT_SIZE),
    Experiment("gepa_medium_deepseek_seed42", DEEPSEEK, "medium", 80, 42, VAL_OPT_SIZE),
)


def _run_experiment(spec, splits, budget, num_threads, directory):
    started = time.perf_counter()
    initial_spend = budget.spent
    max_tokens = STUDENT_MAX_TOKENS[spec.model]
    student = build_lm(spec.model, temperature=0.0, max_tokens=max_tokens, budget=budget)
    reflection = None
    try:
        program = build_program()
        before = get_instruction(program)
        optimization = None
        training_time = 0.0
        if spec.metric_calls:
            reflection = build_lm(spec.model, temperature=0.7, max_tokens=REFLECTION_MAX_TOKENS, budget=budget)
            optimization = run_gepa_optimization(
                splits["train"], splits["val"][:spec.val_opt_size], student, reflection, spec.metric_calls,
                num_threads=num_threads, seed=spec.seed,
            )
            budget.check()
            program = optimization.pop("program")
            training_time = optimization["elapsed_sec"]
        program.set_lm(None)
        evaluation = {}
        for name, examples in splits.items():
            evaluation[name] = evaluate_program(program, examples, student, num_threads=num_threads)
            budget.check()
        api_cost = sum(summary["usage"]["cost_usd"] for summary in evaluation.values())
        if optimization is not None:
            api_cost += optimization["student_usage"]["cost_usd"]
            api_cost += optimization["reflection_usage"]["cost_usd"]
        prompt = get_instruction(program)
        program_path = Path("programs") / f"{spec.id}.json"
        save_program(program, directory / program_path)
        return {
            "id": spec.id,
            "model": spec.model,
            "provider": MODEL_SPECS[spec.model].provider,
            "strategy": spec.strategy,
            "seed": spec.seed,
            "max_metric_calls": spec.metric_calls,
            "val_opt_size": spec.val_opt_size,
            "student_max_tokens": max_tokens,
            "student_temperature": 0.0,
            "reflection_model": spec.model if spec.metric_calls else None,
            "reflection_max_tokens": REFLECTION_MAX_TOKENS if spec.metric_calls else None,
            "reflection_temperature": 0.7 if spec.metric_calls else None,
            "program_path": str(program_path),
            "training_time_sec": training_time,
            "elapsed_sec": time.perf_counter() - started,
            "api_cost_usd": api_cost,
            "budget_charged_usd": budget.spent - initial_spend,
            "cumulative_spent_usd": budget.spent,
            "optimization": optimization,
            "evaluation": evaluation,
            "train_test_gap": evaluation["train"]["accuracy"] - evaluation["test"]["accuracy"],
            "prompt": prompt,
            "prompt_diff": diff_prompts(before, prompt),
        }
    finally:
        for lm in (student, reflection):
            if lm is not None and hasattr(lm, "close"):
                lm.close()


def _dataset_fingerprint(splits):
    data = {
        name: [(example.problem, str(example.answer)) for example in examples]
        for name, examples in splits.items()
    }
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode("utf-8")).hexdigest()


def _run_locked(max_budget_usd, num_threads, directory, result_path, transfer_only):
    if result_path.exists():
        checkpoint = read_checkpoint(result_path)
    else:
        checkpoint = {
            "schema_version": SCHEMA_VERSION, "dataset_seed": 0,
            "experiments": [], "transfer_matrix": {model: {} for model in MODEL_SPECS},
        }
    completed = {row["id"]: row for row in checkpoint["experiments"]}
    if transfer_only and not all(spec.id in completed for spec in EXPERIMENTS):
        raise ValueError("Complete the eight experiments before standalone transfer evaluation.")
    for row in completed.values():
        if not (directory / row["program_path"]).is_file():
            raise FileNotFoundError(f"Saved program missing for experiment {row['id']}")

    train, val, test = load_aime_datasets(seed=checkpoint["dataset_seed"])
    checkpoint["split_isolation"] = check_split_isolation(train, val, test)
    if (len(train), len(val), len(test)) != (45, 45, 30) or checkpoint["dataset_seed"] != 0:
        raise ValueError("Expected the original disjoint 45/45/30 AIME splits with dataset seed 0.")
    splits = {"train": train, "val": val, "test": test}
    fingerprint = _dataset_fingerprint(splits)
    if checkpoint.get("dataset_fingerprint", fingerprint) != fingerprint:
        raise ValueError("AIME split differs from the checkpoint.")
    checkpoint["dataset_fingerprint"] = fingerprint
    splits["val"] = val[:VAL_OPT_SIZE]
    checkpoint["split_sizes"] = {name: len(examples) for name, examples in splits.items()}
    checkpoint["validation_selection"] = f"First {VAL_OPT_SIZE} of {len(val)} validation items"

    def persist(state):
        checkpoint.update(state)
        write_json(result_path, checkpoint)

    budget = Budget(max_budget_usd, state=checkpoint if result_path.exists() else None, on_change=persist)
    persist(budget.snapshot())
    try:
        for spec in EXPERIMENTS:
            if spec.id in completed:
                continue
            budget.check()
            print(f"Experiment {spec.id}: {spec.model} / {spec.strategy} (seed {spec.seed})", flush=True)
            row = _run_experiment(spec, splits, budget, num_threads, directory)
            checkpoint["experiments"].append(row)
            persist(budget.snapshot())
            print(
                f"  Test accuracy {row['evaluation']['test']['accuracy']:.1%}; "
                f"cumulative API cost ${budget.spent:.6f}", flush=True
            )
        evaluate_transfers(checkpoint, test, budget, directory, num_threads, persist)
    finally:
        persist(budget.snapshot())
        write_reports(checkpoint, directory)
    return checkpoint


def run_experiments(max_budget_usd=MAX_TOTAL_BUDGET_USD, num_threads=8, resume_from=None, directory=None,
                    *, transfer_only=False):
    if not 0 < max_budget_usd <= MAX_TOTAL_BUDGET_USD or num_threads < 1:
        raise ValueError(f"Budget must be positive and at most ${MAX_TOTAL_BUDGET_USD:.2f}; threads must be positive.")
    resume_from = Path(resume_from) if resume_from is not None else None
    directory = Path(directory or (resume_from.parent if resume_from else ARTIFACTS_DIR))
    result_path = directory / "experiment_results.json"
    if resume_from is not None:
        if resume_from.resolve() != result_path.resolve() or not resume_from.is_file():
            raise ValueError("Resume from the existing experiment_results.json in its artifacts directory.")
    directory.mkdir(parents=True, exist_ok=True)
    # Keep one authoritative ledger even when both entry points are invoked.
    lock = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(max_budget_usd, num_threads, directory, result_path, transfer_only)
    finally:
        os.close(lock)


def main(*, transfer_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-budget-usd", type=float, default=MAX_TOTAL_BUDGET_USD)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--artifacts-dir", type=Path)
    args = parser.parse_args()
    if args.num_threads < 1 or not 0 < args.max_budget_usd <= MAX_TOTAL_BUDGET_USD:
        parser.error(f"Use positive threads and a budget no greater than ${MAX_TOTAL_BUDGET_USD:.2f}.")
    try:
        if transfer_only:
            run_experiments(args.max_budget_usd, args.num_threads, args.resume_from, args.artifacts_dir,
                            transfer_only=True)
        else:
            run_experiments(args.max_budget_usd, args.num_threads, args.resume_from, args.artifacts_dir)
    except BudgetExceeded as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Experiment run interrupted; checkpoint saved.", file=sys.stderr)
        return 130
    except LMError as exc:
        print(
            f"Experiment run failed ({type(exc).__name__}, HTTP status {exc.status}): {redact(str(exc))}",
            file=sys.stderr,
        )
        return 1
    except (ValueError, FileNotFoundError) as exc:
        print(f"Experiment run failed ({type(exc).__name__}): {redact(str(exc))}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Provider exceptions can contain request configuration.
        print(f"Experiment run failed ({type(exc).__name__}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
