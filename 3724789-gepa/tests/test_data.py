import dspy
import pytest

from src.data import check_split_isolation, load_aime_datasets


def test_clean_splits():
    train, val, test = [[dspy.Example(problem=problem)] for problem in ("a", "b", "c")]
    stats = check_split_isolation(train, val, test)
    assert stats["train_val_overlap"] == 0
    assert stats["train_test_overlap"] == 0
    assert stats["val_test_overlap"] == 0


@pytest.mark.parametrize("pair", [(0, 1), (0, 2), (1, 2)])
def test_overlap_detection(pair):
    splits = [[dspy.Example(problem=problem)] for problem in ("a", "b", "c")]
    splits[pair[0]].append(dspy.Example(problem=f" {splits[pair[1]][0].problem.upper()} "))
    with pytest.raises(ValueError, match="leakage"):
        check_split_isolation(*splits)


def test_deterministic_split_sizes_and_unique_test():
    records = [{"problem": f"dev {idx}", "solution": "solution", "answer": idx} for idx in range(90)]
    tests = [{"problem": f"test {idx}", "answer": idx} for idx in range(30)]
    splits = load_aime_datasets(train_records=records, test_records=tests + tests)
    repeated = load_aime_datasets(train_records=records, test_records=tests)
    other_seed = load_aime_datasets(seed=42, train_records=records, test_records=tests)
    assert [len(split) for split in splits] == [45, 45, 30]
    assert [[item.problem for item in split] for split in splits] == [
        [item.problem for item in split] for split in repeated
    ]
    assert [item.problem for item in splits[0]] != [item.problem for item in other_seed[0]]
    assert set(splits[0][0].inputs().keys()) == {"problem"}
    assert "solution" in splits[0][0]
    assert "solution" not in splits[2][0]
