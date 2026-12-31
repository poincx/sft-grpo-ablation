import pytest

from sft_grpo_ablation.data.eval_sets import remap_arc_easy_options


def _arc_row(labels: list[str], answer_key: str) -> dict:
    return {
        "id": "row-1",
        "question": "Question?",
        "choices": {
            "label": labels,
            "text": [f"choice {i}" for i in range(len(labels))],
        },
        "answerKey": answer_key,
    }


def test_remaps_numeric_labels_and_answer_key_to_alpha() -> None:
    row = _arc_row(["1", "2", "3", "4"], "3")

    result = remap_arc_easy_options(row)

    assert result["choices"]["label"] == ["A", "B", "C", "D"]
    assert result["answerKey"] == "C"


def test_preserves_existing_alpha_labels_and_answer_key() -> None:
    row = _arc_row(["A", "B", "C", "D"], "B")

    result = remap_arc_easy_options(row)

    assert result == row


def test_rejects_answer_key_missing_from_labels() -> None:
    row = _arc_row(["A", "B", "C", "D"], "E")

    with pytest.raises(ValueError, match="not found in option labels"):
        remap_arc_easy_options(row)
