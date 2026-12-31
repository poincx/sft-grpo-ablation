import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from sft_grpo_ablation.data.common import resolve_dataset_cfg

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: object, norm_cfg: Mapping[str, Any]) -> str:
    """Normalize text for exact-match leakage checking per protocol §3."""
    if not isinstance(text, str):
        raise TypeError(f"Expected string for normalization, got {type(text).__name__}")

    result = text
    unicode_form = norm_cfg.get("unicode_form")
    if unicode_form is not None:
        result = unicodedata.normalize(unicode_form, result)
    if norm_cfg.get("strip", False):
        result = result.strip()
    if norm_cfg.get("lowercase", False):
        result = result.lower()
    if norm_cfg.get("collapse_whitespace", False):
        result = _WHITESPACE_RE.sub(" ", result)
    return result


def extract_leakage_texts(
    record: Mapping[str, Any],
    leakage_text_cfg: Mapping[str, Any],
) -> list[str]:
    """Extract raw candidate strings from a record according to leakage_text."""
    text_type = leakage_text_cfg["type"]
    column = leakage_text_cfg["column"]

    if column not in record:
        raise KeyError(
            f"Leakage text column {column!r} not found in record keys: {list(record.keys())}"
        )

    value = record[column]

    if text_type == "column":
        if not isinstance(value, str):
            raise TypeError(
                f"Expected string in column {column!r}, got {type(value).__name__}"
            )
        return [value]

    if text_type == "user_messages":
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError(
                f"Expected sequence of messages in column {column!r}, "
                f"got {type(value).__name__}"
            )
        texts: list[str] = []
        for idx, message in enumerate(value):
            if not isinstance(message, Mapping):
                raise TypeError(
                    f"Expected mapping at {column}[{idx}], got {type(message).__name__}"
                )
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                raise TypeError(
                    f"Expected string content at {column}[{idx}], "
                    f"got {type(content).__name__}"
                )
            texts.append(content)
        return texts

    raise ValueError(f"Unsupported leakage_text.type: {text_type!r}")


def build_index(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    config: Mapping[str, Any],
    ref_names: Sequence[str],
) -> dict[str, list[dict[str, str]]]:
    """Map normalized reference texts to matching (ref_set, ref_id) entries."""
    leakage_cfg = config["leakage_check"]
    norm_cfg = leakage_cfg["normalization"]

    index: dict[str, list[dict[str, str]]] = defaultdict(list)
    for ref_name in ref_names:
        if ref_name not in splits:
            raise KeyError(f"Missing test split for leakage check: {ref_name!r}")
        dataset_cfg = resolve_dataset_cfg(config, ref_name)
        leakage_text_cfg = dataset_cfg["leakage_text"]

        for record in splits[ref_name]:
            ref_id = record["id"]
            for raw_text in extract_leakage_texts(record, leakage_text_cfg):
                norm_text = normalize_text(raw_text, norm_cfg)
                if not norm_text:
                    continue
                index[norm_text].append({"test_set": ref_name, "test_id": ref_id})

    for refs in index.values():
        refs.sort(key=lambda ref: (ref["test_set"], ref["test_id"]))

    return dict(index)


def _build_targets(leakage_cfg: Mapping[str, Any]) -> dict[str, list[str]]:
    """Map each train split to the reference splits it must be checked against."""
    test_names = leakage_cfg["test_sets"]
    targets = {train_name: list(test_names) for train_name in leakage_cfg["train_sets"]}

    extra_pairs = leakage_cfg.get("extra_pairs", [])
    if not isinstance(extra_pairs, Sequence) or isinstance(extra_pairs, (str, bytes)):
        raise TypeError("leakage_check.extra_pairs must be a sequence of pairs")
    for idx, pair in enumerate(extra_pairs):
        if (
            not isinstance(pair, Sequence)
            or isinstance(pair, (str, bytes))
            or len(pair) != 2
            or not all(isinstance(name, str) for name in pair)
        ):
            raise ValueError(
                f"leakage_check.extra_pairs[{idx}] must be a pair of split names, "
                f"got {pair!r}"
            )
        train_name, ref_name = pair
        targets.setdefault(train_name, []).append(ref_name)

    return {name: list(dict.fromkeys(ref_names)) for name, ref_names in targets.items()}


def _build_audit_sets(leakage_cfg: Mapping[str, Any]) -> list[str]:
    raw = leakage_cfg.get("audit_sets", [])
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError("leakage_check.audit_sets must be a sequence of split names")
    names: list[str] = []
    for idx, name in enumerate(raw):
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"leakage_check.audit_sets[{idx}] must be a non-empty string, "
                f"got {name!r}"
            )
        if name in names:
            raise ValueError(f"Duplicate split in leakage_check.audit_sets: {name!r}")
        names.append(name)

    overlap = sorted(set(names) & set(leakage_cfg["train_sets"]))
    if overlap:
        raise ValueError(
            "Splits cannot be in both leakage_check.train_sets and "
            f"audit_sets: {overlap}"
        )
    overlap = sorted(set(names) & set(leakage_cfg["test_sets"]))
    if overlap:
        raise ValueError(
            "Splits cannot be in both leakage_check.test_sets and "
            f"audit_sets: {overlap}"
        )
    return names


def _find_record_hits(
    record: Mapping[str, Any],
    leakage_text_cfg: Mapping[str, Any],
    ref_index: Mapping[str, list[dict[str, str]]],
    norm_cfg: Mapping[str, Any],
) -> set[tuple[str, str]]:
    hit_pairs: set[tuple[str, str]] = set()
    for raw_text in extract_leakage_texts(record, leakage_text_cfg):
        norm_text = normalize_text(raw_text, norm_cfg)
        if not norm_text:
            continue
        for ref in ref_index.get(norm_text, ()):
            hit_pairs.add((ref["test_set"], ref["test_id"]))
    return hit_pairs


def _matched_test_records(
    hit_pairs: set[tuple[str, str]],
) -> list[dict[str, str]]:
    return [
        {"test_set": test_name, "test_id": test_id}
        for test_name, test_id in sorted(hit_pairs)
    ]


def check_and_remove_leakage(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    config: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Remove train records matching any compared reference record and build a report."""
    leakage_cfg = config["leakage_check"]
    action = leakage_cfg["action"]
    if action != "remove_from_train":
        raise ValueError(f"Unsupported leakage_check.action: {action!r}")

    norm_cfg = dict(leakage_cfg["normalization"])
    test_names = leakage_cfg["test_sets"]
    targets = _build_targets(leakage_cfg)
    audit_names = _build_audit_sets(leakage_cfg)

    cleaned_splits: dict[str, list[dict[str, Any]]] = {
        name: [dict(record) for record in records] for name, records in splits.items()
    }
    train_reports: dict[str, dict[str, Any]] = {}
    total_removed = 0

    for train_name, ref_names in targets.items():
        if train_name not in splits:
            raise KeyError(f"Missing train split for leakage check: {train_name!r}")
        dataset_cfg = resolve_dataset_cfg(config, train_name)
        leakage_text_cfg = dataset_cfg["leakage_text"]
        ref_index = build_index(splits, config, ref_names)

        kept: list[dict[str, Any]] = []
        removed_ids: list[str] = []
        train_matches: list[dict[str, Any]] = []
        removed_by_test_set: dict[str, set[str]] = defaultdict(set)

        for record in splits[train_name]:
            record_id = record["id"]
            hit_pairs = _find_record_hits(
                record, leakage_text_cfg, ref_index, norm_cfg
            )

            if hit_pairs:
                removed_ids.append(record_id)
                sorted_hits = sorted(hit_pairs)
                for test_name, _test_id in sorted_hits:
                    removed_by_test_set[test_name].add(record_id)
                train_matches.append(
                    {
                        "train_id": record_id,
                        "matched_test_records": _matched_test_records(hit_pairs),
                    }
                )
            else:
                kept.append(dict(record))

        removed_ids.sort()
        train_matches.sort(key=lambda item: item["train_id"])
        total_removed += len(removed_ids)

        cleaned_splits[train_name] = kept
        train_reports[train_name] = {
            "num_before": len(splits[train_name]),
            "num_after": len(kept),
            "num_removed": len(removed_ids),
            "removed_ids": removed_ids,
            "compared_sets": list(ref_names),
            "removed_count_by_test_set": {
                ref_name: len(removed_by_test_set[ref_name]) for ref_name in ref_names
            },
            "matches": train_matches,
        }

    audit_reports: dict[str, dict[str, Any]] = {}
    for audit_name in audit_names:
        if audit_name not in splits:
            raise KeyError(f"Missing audit split for leakage check: {audit_name!r}")
        dataset_cfg = resolve_dataset_cfg(config, audit_name)
        leakage_text_cfg = dataset_cfg["leakage_text"]
        ref_index = build_index(splits, config, test_names)

        matched_ids: list[str] = []
        audit_matches: list[dict[str, Any]] = []
        matched_by_test_set: dict[str, set[str]] = defaultdict(set)

        for record in splits[audit_name]:
            record_id = record["id"]
            hit_pairs = _find_record_hits(
                record, leakage_text_cfg, ref_index, norm_cfg
            )
            if not hit_pairs:
                continue

            matched_ids.append(record_id)
            for test_name, _test_id in sorted(hit_pairs):
                matched_by_test_set[test_name].add(record_id)
            audit_matches.append(
                {
                    "record_id": record_id,
                    "matched_test_records": _matched_test_records(hit_pairs),
                }
            )

        matched_ids.sort()
        audit_matches.sort(key=lambda item: item["record_id"])
        audit_reports[audit_name] = {
            "action": "report_only",
            "compared_sets": list(test_names),
            "num_records": len(splits[audit_name]),
            "num_matches": len(matched_ids),
            "matched_ids": matched_ids,
            "matched_count_by_test_set": {
                ref_name: len(matched_by_test_set[ref_name])
                for ref_name in test_names
            },
            "matches": audit_matches,
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "action": action,
        "normalization": norm_cfg,
        "train_sets": train_reports,
        "audit_sets": audit_reports,
        "test_sets": list(test_names),
        "total_removed": total_removed,
    }
    return cleaned_splits, report
