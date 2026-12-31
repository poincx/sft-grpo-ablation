from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sft_grpo_ablation.data.common import (
    extract_record_id,
    load_hf_rows,
)


def _parse_source_set(raw: Any, *, name: str) -> set[str] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(
        raw, (list, tuple, set, frozenset)
    ):
        raise TypeError(f"{name} must be a list of non-empty strings: {raw!r}")

    sources: set[str] = set()
    for source in raw:
        if not isinstance(source, str) or not source:
            raise TypeError(f"{name} contains invalid source: {source!r}")
        sources.add(source)
    return sources


def filter_sources(
    rows: Iterable[Mapping[str, Any]],
    dataset_cfg: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Filter rows by source allow/deny lists and attach deterministic IDs."""
    sampling_cfg = dataset_cfg["sampling"]
    source_column = sampling_cfg["source_column"]
    allowlist = _parse_source_set(
        sampling_cfg.get("source_allowlist"), name="source_allowlist"
    )
    denylist = (
        _parse_source_set(sampling_cfg.get("source_denylist"), name="source_denylist")
        or set()
    )

    if allowlist is not None and allowlist & denylist:
        overlap = sorted(allowlist & denylist)
        raise ValueError(f"Source allowlist/denylist overlap: {overlap}")

    id_rule = dataset_cfg["id_rule"]
    seen_sources: set[str] = set()
    filtered: list[dict[str, Any]] = []

    for row in rows:
        if source_column not in row:
            raise KeyError(
                f"Source column {source_column!r} not found in row keys: {list(row.keys())}"
            )
        source = row[source_column]
        if not isinstance(source, str) or not source:
            raise TypeError(
                f"Invalid source value in column {source_column!r}: {source!r}"
            )
        seen_sources.add(source)

        if source in denylist:
            continue
        if allowlist is not None and source not in allowlist:
            continue

        record = dict(row)
        record["id"] = extract_record_id(record, id_rule)
        filtered.append(record)

    missing = denylist - seen_sources
    if missing:
        raise ValueError(
            f"Denylisted source(s) not found in column {source_column!r}: {sorted(missing)}"
        )

    return filtered


def check_unique_ids(records: Iterable[Mapping[str, Any]]) -> None:
    """Raise if any filtered record ID occurs more than once."""
    seen: set[str] = set()
    for record in records:
        record_id = record["id"]
        if record_id in seen:
            raise ValueError(f"Duplicate SFT ID: {record_id!r}")
        seen.add(record_id)


def _check_last_assistant_message(record: Mapping[str, Any]) -> str:
    """Check record structure and return the last assistant message content.

    Structural errors are raised rather than treated as filter rejections.
    """
    record_id = record["id"]
    messages = record.get("messages")
    if (
        not isinstance(messages, Sequence)
        or isinstance(messages, (str, bytes))
        or not messages
    ):
        raise ValueError(f"Empty or invalid messages: {record_id}")

    last = messages[-1]
    if not isinstance(last, Mapping):
        raise TypeError(f"Invalid last message: {record_id}")

    if last.get("role") != "assistant":
        raise ValueError(
            f"Last message is not a non-empty assistant reply: {record_id}"
        )

    content = last.get("content")
    if not isinstance(content, str):
        raise TypeError(f"Invalid assistant content: {record_id}")
    return content


def check_messages(record: Mapping[str, Any]) -> None:
    """Verify that an SFT record ends with a non-empty assistant reply."""
    content = _check_last_assistant_message(record)
    if not content.strip():
        raise ValueError(
            f"Last message is not a non-empty assistant reply: {record['id']}"
        )


def make_sft_record_reject_reason(
    tokenizer: Any,
    *,
    chat_template: str,
    max_seq_len: int = 2048,
) -> Callable[[Mapping[str, Any]], str | None]:
    """Build a filter returning why a record is discarded, or None if valid.

    Only empty assistant replies and overlong records are filtered. Structural
    problems in messages are raised directly.
    """
    if (
        not isinstance(max_seq_len, int)
        or isinstance(max_seq_len, bool)
        or max_seq_len <= 0
    ):
        raise ValueError(f"Invalid max_seq_len: {max_seq_len!r}")

    def reject_reason(record: Mapping[str, Any]) -> str | None:
        content = _check_last_assistant_message(record)
        if not content.strip():
            return "empty_reply"

        rendered = tokenizer.apply_chat_template(
            record["messages"],
            chat_template=chat_template,
            tokenize=False,
            add_generation_prompt=False,
        )
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(token_ids) > max_seq_len:
            return "too_long"
        return None

    return reject_reason


def make_sft_record_validator(
    tokenizer: Any,
    *,
    chat_template: str,
    max_seq_len: int = 2048,
) -> Callable[[Mapping[str, Any]], bool]:
    """Build a boolean validator wrapper around the reason-returning filter."""
    reject_reason = make_sft_record_reject_reason(
        tokenizer,
        chat_template=chat_template,
        max_seq_len=max_seq_len,
    )

    def is_valid(record: Mapping[str, Any]) -> bool:
        return reject_reason(record) is None

    return is_valid


def sample_sft_per_source_with_stats(
    records: Sequence[Mapping[str, Any]],
    sampling_cfg: Mapping[str, Any],
    *,
    reject_reason: Callable[[Mapping[str, Any]], str | None] | None = None,
    is_valid: Callable[[Mapping[str, Any]], bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically sample records and report filtering scan statistics."""
    if reject_reason is not None and is_valid is not None:
        raise ValueError("Pass only one of reject_reason or is_valid")

    if sampling_cfg.get("strategy") != "seeded_per_source":
        raise ValueError(
            f"Unsupported SFT sampling strategy: {sampling_cfg.get('strategy')!r}"
        )

    source_column = sampling_cfg["source_column"]
    num_per_source = sampling_cfg["num_per_source"]
    if (
        not isinstance(num_per_source, int)
        or isinstance(num_per_source, bool)
        or num_per_source <= 0
    ):
        raise ValueError(f"Invalid num_per_source: {num_per_source!r}")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if source_column not in row:
            raise KeyError(
                f"Source column {source_column!r} not found in row keys: {list(row.keys())}"
            )
        source = row[source_column]
        if not isinstance(source, str) or not source:
            raise TypeError(
                f"Invalid source value in column {source_column!r}: {source!r}"
            )
        groups[source].append(dict(row))

    rng = np.random.default_rng(sampling_cfg["seed"])
    sampled: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "num_per_source": num_per_source,
        "seed": sampling_cfg["seed"],
        "scanned": 0,
        "selected": 0,
        "empty_reply": 0,
        "too_long": 0,
        "by_source": {},
    }

    for source in sorted(groups):
        group = sorted(groups[source], key=lambda r: r["id"])
        picked: list[dict[str, Any]] = []
        source_stats = {
            "scanned": 0,
            "selected": 0,
            "empty_reply": 0,
            "too_long": 0,
        }
        stats["by_source"][source] = source_stats

        for idx in rng.permutation(len(group)):
            record = group[int(idx)]
            source_stats["scanned"] += 1
            stats["scanned"] += 1

            if reject_reason is not None:
                reason = reject_reason(record)
                if reason is not None:
                    if reason not in ("empty_reply", "too_long"):
                        raise ValueError(f"Unsupported SFT reject reason: {reason!r}")
                    source_stats[reason] += 1
                    stats[reason] += 1
                    continue
            elif is_valid is not None and not is_valid(record):
                continue

            picked.append(record)
            source_stats["selected"] += 1
            stats["selected"] += 1
            if len(picked) == num_per_source:
                break
        sampled.extend(picked)

    sampled.sort(key=lambda r: r["id"])
    return sampled, stats


def sample_sft_per_source(
    records: Sequence[Mapping[str, Any]],
    sampling_cfg: Mapping[str, Any],
    *,
    reject_reason: Callable[[Mapping[str, Any]], str | None] | None = None,
    is_valid: Callable[[Mapping[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically sample up to num_per_source valid records per source."""
    sampled, _stats = sample_sft_per_source_with_stats(
        records,
        sampling_cfg,
        reject_reason=reject_reason,
        is_valid=is_valid,
    )
    return sampled


def resolve_chat_template_path(
    sft_cfg: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve the configured chat template path against the repository root."""
    template_path = Path(sft_cfg["chat_template"])
    if template_path.is_absolute():
        return template_path
    base = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    return base / template_path


def _make_default_sft_reject_reason(
    sft_cfg: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
) -> Callable[[Mapping[str, Any]], str | None]:
    from transformers import AutoTokenizer

    tokenizer_cfg = sft_cfg["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_cfg["name"],
        revision=tokenizer_cfg["revision"],
    )
    template_path = resolve_chat_template_path(sft_cfg, repo_root=repo_root)
    chat_template = template_path.read_text(encoding="utf-8")
    return make_sft_record_reject_reason(
        tokenizer,
        chat_template=chat_template,
        max_seq_len=sft_cfg["max_seq_len"],
    )


def _scan_full_dataset_stats(
    records: Sequence[Mapping[str, Any]],
    source_column: str,
) -> dict[str, Any]:
    by_source: dict[str, dict[str, int]] = {}
    total_empty_reply = 0

    for record in records:
        source = record[source_column]
        source_stats = by_source.setdefault(
            source, {"num_records": 0, "empty_reply": 0}
        )
        source_stats["num_records"] += 1
        if not _check_last_assistant_message(record).strip():
            source_stats["empty_reply"] += 1
            total_empty_reply += 1

    return {
        "num_records": len(records),
        "empty_reply": total_empty_reply,
        "by_source": {source: by_source[source] for source in sorted(by_source)},
    }


def prepare_sft(
    config: Mapping[str, Any],
    *,
    rows: Iterable[Mapping[str, Any]] | None = None,
    is_valid: Callable[[Mapping[str, Any]], bool] | None = None,
    reject_reason: Callable[[Mapping[str, Any]], str | None] | None = None,
    repo_root: str | Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Prepare sampled sft_train records and return them with filter statistics."""
    if is_valid is not None and reject_reason is not None:
        raise ValueError("Pass only one of reject_reason or is_valid")

    sft_cfg = config["datasets"]["sft_train"]
    raw_rows = rows if rows is not None else load_hf_rows(sft_cfg)

    filtered = filter_sources(raw_rows, sft_cfg)
    check_unique_ids(filtered)
    source_column = sft_cfg["sampling"]["source_column"]
    full_dataset_stats = _scan_full_dataset_stats(filtered, source_column)

    if reject_reason is None and is_valid is None:
        reject_reason = _make_default_sft_reject_reason(sft_cfg, repo_root=repo_root)

    sampled, sampling_stats = sample_sft_per_source_with_stats(
        filtered,
        sft_cfg["sampling"],
        reject_reason=reject_reason,
        is_valid=is_valid,
    )
    for record in sampled:
        check_messages(record)

    stats = dict(sampling_stats)
    stats["full_dataset"] = full_dataset_stats

    integrity_cfg = config.get("integrity") or {}
    fail_count = integrity_cfg.get("fail_on_expected_count_mismatch", True)
    if fail_count:
        expected_num_examples = sft_cfg.get("expected_num_examples")
        if (
            expected_num_examples is not None
            and len(sampled) != expected_num_examples
        ):
            raise ValueError(
                f"Expected {expected_num_examples} examples for sft_train, "
                f"got {len(sampled)}"
            )

        expected_num_sources = sft_cfg.get("expected_num_sources")
        if expected_num_sources is not None:
            num_sources = len({record[source_column] for record in sampled})
            if num_sources != expected_num_sources:
                raise ValueError(
                    f"Expected {expected_num_sources} sources for sft_train, "
                    f"got {num_sources}"
                )

    return {"sft_train": sampled}, stats
