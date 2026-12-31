import string
from collections.abc import Iterable, Mapping
from typing import Any

from sft_grpo_ablation.data.common import build_records, load_hf_rows


def remap_arc_easy_options(row: Mapping[str, Any]) -> dict[str, Any]:
    """Remap ARC-Easy option labels sequentially to A, B, C, ... and remap answerKey."""
    record = dict(row)
    choices = record.get("choices")
    if not isinstance(choices, Mapping):
        raise TypeError(f"Expected mapping for 'choices', got {type(choices).__name__}")

    labels = choices.get("label")
    texts = choices.get("text")
    if not isinstance(labels, list) or not isinstance(texts, list):
        raise TypeError("Expected 'choices.label' and 'choices.text' to be lists")

    if not labels or len(labels) != len(texts):
        raise ValueError(
            f"Invalid ARC-Easy choices lengths: len(label)={len(labels)}, "
            f"len(text)={len(texts)}"
        )

    if len(labels) > len(string.ascii_uppercase):
        raise ValueError(f"Too many ARC-Easy choices to map to A-Z: {len(labels)}")

    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate ARC-Easy option labels: {labels!r}")

    answer_key = record.get("answerKey")
    if not isinstance(answer_key, str) or not answer_key:
        raise TypeError(f"Invalid ARC-Easy answerKey: {answer_key!r}")

    new_labels = list(string.ascii_uppercase[: len(labels)])
    label_map = dict(zip(labels, new_labels, strict=True))

    if answer_key not in label_map:
        raise ValueError(
            f"ARC-Easy answerKey {answer_key!r} not found in option labels {labels!r}"
        )

    record["choices"] = {**choices, "label": new_labels}
    record["answerKey"] = label_map[answer_key]
    return record


def prepare_eval_sets(
    config: Mapping[str, Any],
    *,
    ifeval_rows: Iterable[Mapping[str, Any]] | None = None,
    arc_easy_rows: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Prepare test_ifeval and test_arc_easy record lists."""
    datasets_cfg = config["datasets"]
    integrity_cfg = config["integrity"]

    fail_dup = integrity_cfg.get("fail_on_duplicate_id", True)
    fail_count = integrity_cfg.get("fail_on_expected_count_mismatch", True)

    ifeval_cfg = datasets_cfg["test_ifeval"]
    arc_easy_cfg = datasets_cfg["test_arc_easy"]

    raw_ifeval = ifeval_rows if ifeval_rows is not None else load_hf_rows(ifeval_cfg)
    raw_arc_easy = (
        arc_easy_rows if arc_easy_rows is not None else load_hf_rows(arc_easy_cfg)
    )
    arc_transform = (
        remap_arc_easy_options
        if arc_easy_cfg.get("normalization", {}).get(
            "remap_option_labels_to_alpha", False
        )
        else None
    )

    return {
        "test_ifeval": build_records(
            raw_ifeval,
            ifeval_cfg,
            fail_on_duplicate_id=fail_dup,
            fail_on_expected_count_mismatch=fail_count,
        ),
        "test_arc_easy": build_records(
            raw_arc_easy,
            arc_easy_cfg,
            transform=arc_transform,
            fail_on_duplicate_id=fail_dup,
            fail_on_expected_count_mismatch=fail_count,
        ),
    }
