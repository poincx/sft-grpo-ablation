import random
from pathlib import Path

import pytest
import yaml

from sft_grpo_ablation.data.gsm8k import (
    build_gsm8k_records,
    split_gsm8k_train,
    strip_calculator_annotations,
)


class TestStripCalculatorAnnotations:
    def test_removes_annotations_and_keeps_final_answer(self) -> None:
        text = "Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 24"

        assert strip_calculator_annotations(text) == (
            "Natalia sold 48/2 = 24 clips.\n#### 24"
        )

    def test_keeps_comparison_symbols_outside_annotations(self) -> None:
        text = "Since 4 < 4.8 < 5 and 50 < 52, answer = <<50>>50.\n#### 50"

        assert strip_calculator_annotations(text) == (
            "Since 4 < 4.8 < 5 and 50 < 52, answer = 50.\n#### 50"
        )

    @pytest.mark.parametrize(
        "text",
        [
            "<<1<2=2>> result\n#### 2",
            "<<1>0=2>> result\n#### 2",
            "<<unclosed result\n#### 2",
            "stray >> delimiter\n#### 2",
        ],
    )
    def test_rejects_unstripped_annotation_delimiters(self, text: str) -> None:
        with pytest.raises(ValueError, match="Unstripped calculator annotation"):
            strip_calculator_annotations(text)


class TestBuildGsm8kRecords:
    def test_enforces_expected_num_examples(self) -> None:
        rows = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
        ]
        cfg = {
            "dataset_id": "openai/gsm8k",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
            "expected_num_examples": 2,
        }

        records = build_gsm8k_records(rows, cfg)

        assert len(records) == 2

        cfg["expected_num_examples"] = 3
        with pytest.raises(ValueError, match="Expected 3 examples"):
            build_gsm8k_records(rows, cfg)

    def test_can_disable_expected_num_examples_check(self) -> None:
        rows = [{"question": "q1", "answer": "a1"}]
        cfg = {
            "dataset_id": "openai/gsm8k",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
            "expected_num_examples": 2,
        }

        assert (
            len(build_gsm8k_records(rows, cfg, fail_on_expected_count_mismatch=False))
            == 1
        )

    def test_duplicate_question_raises(self) -> None:
        rows = [
            {"question": "What is 1 + 1?", "answer": "#### 2"},
            {"question": "What is 1 + 1?", "answer": "#### 2"},
        ]
        cfg = {
            "dataset_id": "openai/gsm8k",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
        }

        with pytest.raises(ValueError, match="Duplicate record ID"):
            build_gsm8k_records(rows, cfg)

    def test_strips_calculator_annotations_from_configured_column(self) -> None:
        rows = [
            {
                "question": "What is 1 + 1?",
                "answer": "1 + 1 = <<1+1=2>>2\n#### 2",
            }
        ]
        cfg = {
            "dataset_id": "openai/gsm8k",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
            "preprocessing": {
                "strip_calculator_annotations": {"column": "answer"}
            },
        }

        records = build_gsm8k_records(rows, cfg)

        assert records[0]["answer"] == "1 + 1 = 2\n#### 2"

    def test_rejects_missing_preprocessing_column(self) -> None:
        rows = [{"question": "What is 1 + 1?"}]
        cfg = {
            "dataset_id": "openai/gsm8k",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
            "preprocessing": {
                "strip_calculator_annotations": {"column": "answer"}
            },
        }

        with pytest.raises(KeyError, match="Preprocessing column 'answer' not found"):
            build_gsm8k_records(rows, cfg)

    def test_rejects_non_string_preprocessing_column(self) -> None:
        rows = [{"question": "What is 1 + 1?", "answer": 2}]
        cfg = {
            "dataset_id": "openai/gsm8k",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
            "preprocessing": {
                "strip_calculator_annotations": {"column": "answer"}
            },
        }

        with pytest.raises(TypeError, match="Expected string in column 'answer'"):
            build_gsm8k_records(rows, cfg)


def test_data_config_declares_train_and_split_counts() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs/data.yaml"
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert config["datasets"]["gsm8k_train"]["expected_num_examples"] == 7473
    assert config["gsm8k_split"]["dev"]["num_samples"] == 500
    assert config["gsm8k_split"]["grpo_train"]["strategy"] == "complement"


def test_split_7473_yields_500_dev_and_6973_grpo_train() -> None:
    rows = [{"id": f"{i:05d}"} for i in range(7473)]
    split_cfg = {
        "rng": "numpy.random.default_rng",
        "seed": 42,
        "dev": {"num_samples": 500},
        "grpo_train": {"strategy": "complement"},
    }

    dev, grpo_train = split_gsm8k_train(rows, split_cfg)

    assert len(dev) == 500
    assert len(grpo_train) == 6973

    dev_ids = {r["id"] for r in dev}
    grpo_ids = {r["id"] for r in grpo_train}
    assert dev_ids.isdisjoint(grpo_ids)
    assert dev_ids | grpo_ids == {r["id"] for r in rows}


def test_split_shuffled_input_yields_same_dev_ids() -> None:
    rows = [{"id": f"{i:05d}"} for i in range(100)]
    split_cfg = {
        "rng": "numpy.random.default_rng",
        "seed": 42,
        "dev": {"num_samples": 20},
        "grpo_train": {"strategy": "complement"},
    }

    dev, _ = split_gsm8k_train(rows, split_cfg)

    shuffled_rows = list(rows)
    random.Random(0).shuffle(shuffled_rows)
    shuffled_dev, _ = split_gsm8k_train(shuffled_rows, split_cfg)

    assert [r["id"] for r in shuffled_dev] == [r["id"] for r in dev]
