"""Load deterministic, disjoint AIME train, validation and test splits."""

import random
from collections.abc import Iterable, Mapping
from pathlib import Path

import dspy


def _problem_key(problem: str) -> str:
    return " ".join(problem.split()).casefold()


def check_split_isolation(train, val, test) -> dict:
    """Report unique problem counts and reject cross-split or within-split overlap."""
    splits = {"train": train, "val": val, "test": test}
    keys = {
        name: {_problem_key(example["problem"]) for example in examples}
        for name, examples in splits.items()
    }
    stats = {
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "train_val_overlap": len(keys["train"] & keys["val"]),
        "train_test_overlap": len(keys["train"] & keys["test"]),
        "val_test_overlap": len(keys["val"] & keys["test"]),
        "within_split_duplicates": {
            name: len(examples) - len(keys[name]) for name, examples in splits.items()
        },
    }
    if any(stats[name] for name in ("train_val_overlap", "train_test_overlap", "val_test_overlap")):
        raise ValueError(f"AIME split leakage: {stats}")
    if any(stats["within_split_duplicates"].values()):
        raise ValueError(f"Duplicate problems in AIME splits: {stats}")
    return stats


def _example(record: Mapping) -> dspy.Example:
    fields = {"problem": record["problem"], "answer": record["answer"]}
    if "solution" in record:
        fields["solution"] = record["solution"]
    return dspy.Example(**fields).with_inputs("problem")


def load_aime_datasets(
    seed: int = 0,
    *,
    cache_dir: str | Path | None = None,
    train_records: Iterable[Mapping] | None = None,
    test_records: Iterable[Mapping] | None = None,
) -> tuple[list[dspy.Example], list[dspy.Example], list[dspy.Example]]:
    """Use Hugging Face's local cache, or supplied records for offline evaluation."""
    from datasets import load_dataset

    if train_records is None:
        train_records = load_dataset(
            "AI-MO/aimo-validation-aime", split="train", cache_dir=cache_dir
        )
    if test_records is None:
        test_records = load_dataset(
            "MathArena/aime_2025", split="train", cache_dir=cache_dir
        )

    development = [_example(record) for record in train_records]
    random.Random(seed).shuffle(development)
    middle = len(development) // 2
    train, val = development[:middle], development[middle:]

    unique_test = {}
    for record in test_records:
        key = _problem_key(record["problem"])
        if key in unique_test:
            if int(unique_test[key].answer) != int(record["answer"]):
                raise ValueError("Conflicting answers for a duplicate test problem.")
        else:
            unique_test[key] = _example(record)
    test = list(unique_test.values())
    check_split_isolation(train, val, test)
    return train, val, test
