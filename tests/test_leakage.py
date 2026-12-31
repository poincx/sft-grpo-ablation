import pytest

from sft_grpo_ablation.data.leakage import (
    build_index,
    check_and_remove_leakage,
    normalize_text,
)


def _config(
    *,
    extra_pairs: list[list[str]] | None = None,
    audit_sets: list[str] | None = None,
) -> dict:
    return {
        "datasets": {
            "sft_train": {
                "leakage_text": {"type": "user_messages", "column": "messages"}
            },
            "gsm8k_train": {"leakage_text": {"type": "column", "column": "question"}},
            "test_gsm8k": {"leakage_text": {"type": "column", "column": "question"}},
        },
        "gsm8k_split": {
            "source": "gsm8k_train",
            "dev": {"name": "gsm8k_dev"},
            "grpo_train": {"name": "gsm8k_grpo_train"},
        },
        "leakage_check": {
            "train_sets": ["sft_train", "gsm8k_grpo_train"],
            "test_sets": ["test_gsm8k"],
            "extra_pairs": extra_pairs if extra_pairs is not None else [],
            "audit_sets": audit_sets if audit_sets is not None else [],
            "normalization": {
                "unicode_form": "NFKC",
                "strip": True,
                "lowercase": True,
                "collapse_whitespace": True,
            },
            "action": "remove_from_train",
        },
    }


def _sft_record(record_id: str, *user_texts: str) -> dict:
    return {
        "id": record_id,
        "messages": [{"role": "user", "content": text} for text in user_texts],
    }


def _question_record(record_id: str, question: str) -> dict:
    return {"id": record_id, "question": question}


def test_extra_pair_removes_only_from_first_split() -> None:
    config = _config(extra_pairs=[["sft_train", "gsm8k_dev"]])
    splits = {
        "sft_train": [
            _sft_record("sft-hit", "  What   is 2 + 2? "),
            _sft_record("sft-keep", "Unrelated prompt"),
        ],
        "gsm8k_grpo_train": [_question_record("grpo-hit", "what is 2 + 2?")],
        "gsm8k_dev": [_question_record("dev-1", "WHAT IS 2 + 2?")],
        "test_gsm8k": [_question_record("test-1", "different question")],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert [r["id"] for r in cleaned["sft_train"]] == ["sft-keep"]
    assert [r["id"] for r in cleaned["gsm8k_grpo_train"]] == ["grpo-hit"]
    assert [r["id"] for r in splits["sft_train"]] == ["sft-hit", "sft-keep"]

    sft_report = report["train_sets"]["sft_train"]
    assert sft_report["removed_ids"] == ["sft-hit"]
    assert sft_report["compared_sets"] == ["test_gsm8k", "gsm8k_dev"]
    assert sft_report["removed_count_by_test_set"] == {
        "test_gsm8k": 0,
        "gsm8k_dev": 1,
    }
    assert sft_report["matches"] == [
        {
            "train_id": "sft-hit",
            "matched_test_records": [{"test_set": "gsm8k_dev", "test_id": "dev-1"}],
        }
    ]

    grpo_report = report["train_sets"]["gsm8k_grpo_train"]
    assert grpo_report["removed_ids"] == []
    assert grpo_report["compared_sets"] == ["test_gsm8k"]
    assert grpo_report["removed_count_by_test_set"] == {"test_gsm8k": 0}
    assert report["total_removed"] == 1


def test_test_sets_still_checked_when_extra_pairs_present() -> None:
    config = _config(extra_pairs=[["sft_train", "gsm8k_dev"]])
    splits = {
        "sft_train": [_sft_record("sft-hit", "Leaked test prompt")],
        "gsm8k_grpo_train": [_question_record("grpo-hit", "Leaked test prompt")],
        "gsm8k_dev": [],
        "test_gsm8k": [_question_record("test-1", "leaked   TEST prompt")],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert cleaned["sft_train"] == []
    assert cleaned["gsm8k_grpo_train"] == []
    assert report["train_sets"]["sft_train"]["removed_count_by_test_set"] == {
        "test_gsm8k": 1,
        "gsm8k_dev": 0,
    }
    assert report["train_sets"]["gsm8k_grpo_train"]["removed_ids"] == ["grpo-hit"]


@pytest.mark.parametrize(
    "duplicate_text",
    [
        "what is 2 + 2?",  # lowercase
        "Ｗｈａｔ　ｉｓ　２　＋　２？",  # full-width characters and spaces
        "  What \t is   2 + 2? ",  # extra and mixed whitespace
    ],
)
def test_normalized_variants_match_dev(duplicate_text: str) -> None:
    config = _config(extra_pairs=[["sft_train", "gsm8k_dev"]])
    splits = {
        "sft_train": [_sft_record("sft-hit", duplicate_text)],
        "gsm8k_grpo_train": [],
        "gsm8k_dev": [_question_record("dev-1", "What is 2 + 2?")],
        "test_gsm8k": [],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert cleaned["sft_train"] == []
    assert report["train_sets"]["sft_train"]["removed_ids"] == ["sft-hit"]
    assert report["train_sets"]["sft_train"]["removed_count_by_test_set"] == {
        "test_gsm8k": 0,
        "gsm8k_dev": 1,
    }


def test_second_user_message_match_removes_whole_record() -> None:
    config = _config(extra_pairs=[["sft_train", "gsm8k_dev"]])
    record = {
        "id": "sft-multi-turn",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First unrelated user message"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "  ｗｈａｔ　ｉｓ  2 + 2? "},
            {"role": "assistant", "content": "4"},
        ],
    }
    splits = {
        "sft_train": [record],
        "gsm8k_grpo_train": [],
        "gsm8k_dev": [_question_record("dev-1", "What is 2 + 2?")],
        "test_gsm8k": [],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert cleaned["sft_train"] == []
    assert report["train_sets"]["sft_train"]["removed_ids"] == ["sft-multi-turn"]
    assert report["train_sets"]["sft_train"]["matches"][0]["matched_test_records"] == [
        {"test_set": "gsm8k_dev", "test_id": "dev-1"}
    ]


def test_test_sets_and_dev_records_are_never_removed() -> None:
    config = _config(extra_pairs=[["sft_train", "gsm8k_dev"]])
    splits = {
        "sft_train": [_sft_record("sft-hit", "Shared prompt")],
        "gsm8k_grpo_train": [_question_record("grpo-hit", "Shared prompt")],
        "gsm8k_dev": [
            _question_record("dev-1", "Shared prompt"),
            _question_record("dev-2", "Unique dev prompt"),
        ],
        "test_gsm8k": [
            _question_record("test-1", "Shared prompt"),
            _question_record("test-2", "Unique test prompt"),
        ],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert cleaned["gsm8k_dev"] == splits["gsm8k_dev"]
    assert cleaned["test_gsm8k"] == splits["test_gsm8k"]
    assert [r["id"] for r in cleaned["gsm8k_dev"]] == ["dev-1", "dev-2"]
    assert [r["id"] for r in cleaned["test_gsm8k"]] == ["test-1", "test-2"]
    assert report["train_sets"]["sft_train"]["removed_ids"] == ["sft-hit"]
    assert report["train_sets"]["gsm8k_grpo_train"]["removed_ids"] == ["grpo-hit"]


def test_build_index_only_indexes_requested_refs() -> None:
    config = _config()
    splits = {
        "gsm8k_dev": [_question_record("dev-1", "dev text")],
        "test_gsm8k": [_question_record("test-1", "test text")],
    }

    index = build_index(splits, config, ["gsm8k_dev"])

    assert set(index) == {
        normalize_text("dev text", config["leakage_check"]["normalization"])
    }
    assert index[
        normalize_text("dev text", config["leakage_check"]["normalization"])
    ] == [{"test_set": "gsm8k_dev", "test_id": "dev-1"}]


def test_missing_reference_split_raises() -> None:
    config = _config(extra_pairs=[["sft_train", "missing_split"]])
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "test_gsm8k": [],
    }

    with pytest.raises(KeyError, match="Missing test split"):
        check_and_remove_leakage(splits, config)


@pytest.mark.parametrize(
    "extra_pairs",
    ["not-a-pair-list", [["only-one"]], [["sft_train", 1]], [["a", "b", "c"]]],
)
def test_invalid_extra_pairs_raises(extra_pairs: object) -> None:
    config = _config()
    config["leakage_check"]["extra_pairs"] = extra_pairs
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "test_gsm8k": [],
    }

    with pytest.raises((TypeError, ValueError), match="extra_pairs"):
        check_and_remove_leakage(splits, config)


def test_audit_set_matches_against_test_sets_are_reported_without_removal() -> None:
    config = _config(audit_sets=["gsm8k_dev"])
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "gsm8k_dev": [
            _question_record("dev-hit", "  WHAT is 2 + 2? "),
            _question_record("dev-keep", "Unique dev question"),
        ],
        "test_gsm8k": [
            _question_record("test-1", "What is 2 + 2?"),
            _question_record("test-2", "Another test question"),
        ],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert cleaned["gsm8k_dev"] == splits["gsm8k_dev"]
    assert report["total_removed"] == 0
    assert report["audit_sets"]["gsm8k_dev"] == {
        "action": "report_only",
        "compared_sets": ["test_gsm8k"],
        "num_records": 2,
        "num_matches": 1,
        "matched_ids": ["dev-hit"],
        "matched_count_by_test_set": {"test_gsm8k": 1},
        "matches": [
            {
                "record_id": "dev-hit",
                "matched_test_records": [
                    {"test_set": "test_gsm8k", "test_id": "test-1"}
                ],
            }
        ],
    }


def test_audit_set_with_no_matches_is_recorded() -> None:
    config = _config(audit_sets=["gsm8k_dev"])
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "gsm8k_dev": [_question_record("dev-1", "Unique dev question")],
        "test_gsm8k": [_question_record("test-1", "Test question")],
    }

    cleaned, report = check_and_remove_leakage(splits, config)

    assert cleaned["gsm8k_dev"] == splits["gsm8k_dev"]
    audit = report["audit_sets"]["gsm8k_dev"]
    assert audit["num_records"] == 1
    assert audit["num_matches"] == 0
    assert audit["matched_ids"] == []
    assert audit["matches"] == []


def test_missing_audit_split_raises() -> None:
    config = _config(audit_sets=["gsm8k_dev"])
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "test_gsm8k": [],
    }

    with pytest.raises(KeyError, match="Missing audit split"):
        check_and_remove_leakage(splits, config)


@pytest.mark.parametrize(
    "audit_sets",
    ["gsm8k_dev", [1], [""], ["gsm8k_dev", "gsm8k_dev"]],
)
def test_invalid_audit_sets_raises(audit_sets: object) -> None:
    config = _config()
    config["leakage_check"]["audit_sets"] = audit_sets
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "test_gsm8k": [],
    }

    with pytest.raises((TypeError, ValueError), match="audit_sets"):
        check_and_remove_leakage(splits, config)


@pytest.mark.parametrize(
    "bad_names",
    [["sft_train"], ["test_gsm8k"]],
)
def test_audit_set_cannot_overlap_train_or_test_sets(bad_names: list[str]) -> None:
    config = _config(audit_sets=bad_names)
    splits = {
        "sft_train": [],
        "gsm8k_grpo_train": [],
        "test_gsm8k": [],
    }

    with pytest.raises(ValueError, match="audit_sets"):
        check_and_remove_leakage(splits, config)
