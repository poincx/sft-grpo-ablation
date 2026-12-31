import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from sft_grpo_ablation.data.common import build_records, load_hf_rows

_CALCULATOR_ANNOTATION_RE = re.compile(r"<<[^<>]*>>")


def strip_calculator_annotations(text: str) -> str:
    """Remove GSM8K <<...>> calculator annotations while keeping #### <number>."""
    cleaned = _CALCULATOR_ANNOTATION_RE.sub("", text)
    if "<<" in cleaned or ">>" in cleaned:
        raise ValueError(f"Unstripped calculator annotation: {cleaned!r}")
    return cleaned


def _make_strip_annotations_transform(
    dataset_cfg: Mapping[str, Any],
) -> Callable[[Mapping[str, Any]], Mapping[str, Any]] | None:
    strip_cfg = dataset_cfg.get("preprocessing", {}).get("strip_calculator_annotations")
    if strip_cfg is None:
        return None
    strip_column = strip_cfg["column"]

    def transform(record: Mapping[str, Any]) -> Mapping[str, Any]:
        if strip_column not in record:
            raise KeyError(
                f"Preprocessing column {strip_column!r} not found in row keys: "
                f"{list(record.keys())}"
            )
        value = record[strip_column]
        if not isinstance(value, str):
            raise TypeError(
                f"Expected string in column {strip_column!r}, got {type(value).__name__}"
            )
        updated = dict(record)
        updated[strip_column] = strip_calculator_annotations(value)
        return updated

    return transform


def build_gsm8k_records(
    rows: Iterable[Mapping[str, Any]],
    dataset_cfg: Mapping[str, Any],
    *,
    fail_on_duplicate_id: bool = True,
    fail_on_expected_count_mismatch: bool = True,
) -> list[dict[str, Any]]:
    """Attach deterministic IDs and apply configured GSM8K preprocessing."""
    return build_records(
        rows,
        dataset_cfg,
        transform=_make_strip_annotations_transform(dataset_cfg),
        fail_on_duplicate_id=fail_on_duplicate_id,
        fail_on_expected_count_mismatch=fail_on_expected_count_mismatch,
    )


def split_gsm8k_train(
    records: Sequence[Mapping[str, Any]],
    split_cfg: Mapping[str, Any],
    *,
    fail_on_dev_grpo_overlap: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split GSM8K train records into (dev, grpo_train)."""
    if split_cfg.get("rng") != "numpy.random.default_rng":
        raise ValueError(f"Unsupported rng in gsm8k_split: {split_cfg.get('rng')!r}")

    if split_cfg["grpo_train"].get("strategy") != "complement":
        raise ValueError(
            "Unsupported grpo_train strategy: "
            f"{split_cfg['grpo_train'].get('strategy')!r}"
        )

    ordered = [dict(r) for r in records]
    if split_cfg.get("sort_by_id_before_sampling", True):
        ordered.sort(key=lambda r: r["id"])

    num_dev = split_cfg["dev"]["num_samples"]
    total = len(ordered)
    if not (0 < num_dev < total):
        raise ValueError(
            f"Invalid dev num_samples={num_dev} for dataset of size {total}"
        )

    rng = np.random.default_rng(split_cfg["seed"])
    dev_indices = set(rng.choice(total, size=num_dev, replace=False).tolist())

    dev_records = [r for idx, r in enumerate(ordered) if idx in dev_indices]
    grpo_records = [r for idx, r in enumerate(ordered) if idx not in dev_indices]

    if fail_on_dev_grpo_overlap:
        dev_ids = {r["id"] for r in dev_records}
        grpo_ids = {r["id"] for r in grpo_records}
        overlap = dev_ids & grpo_ids
        if overlap:
            raise ValueError(
                f"Found {len(overlap)} overlapping IDs between dev and grpo_train"
            )

    return dev_records, grpo_records


def prepare_gsm8k(
    config: Mapping[str, Any],
    *,
    train_rows: Iterable[Mapping[str, Any]] | None = None,
    test_rows: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Prepare gsm8k_dev, gsm8k_grpo_train, and test_gsm8k record lists."""
    datasets_cfg = config["datasets"]
    split_cfg = config["gsm8k_split"]
    integrity_cfg = config["integrity"]

    fail_dup = integrity_cfg.get("fail_on_duplicate_id", True)
    fail_count = integrity_cfg.get("fail_on_expected_count_mismatch", True)
    fail_overlap = integrity_cfg.get("fail_on_dev_grpo_overlap", True)

    train_source_name = split_cfg["source"]
    train_cfg = datasets_cfg[train_source_name]
    test_cfg = datasets_cfg["test_gsm8k"]

    raw_train = train_rows if train_rows is not None else load_hf_rows(train_cfg)
    raw_test = test_rows if test_rows is not None else load_hf_rows(test_cfg)

    train_records = build_gsm8k_records(
        raw_train,
        train_cfg,
        fail_on_duplicate_id=fail_dup,
        fail_on_expected_count_mismatch=fail_count,
    )
    dev_records, grpo_records = split_gsm8k_train(
        train_records,
        split_cfg,
        fail_on_dev_grpo_overlap=fail_overlap,
    )
    test_records = build_gsm8k_records(
        raw_test,
        test_cfg,
        fail_on_duplicate_id=fail_dup,
        fail_on_expected_count_mismatch=fail_count,
    )

    return {
        split_cfg["dev"]["name"]: dev_records,
        split_cfg["grpo_train"]["name"]: grpo_records,
        "test_gsm8k": test_records,
    }
