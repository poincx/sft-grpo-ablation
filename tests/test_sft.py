import random
from collections.abc import Mapping
from typing import Any

import pytest

from sft_grpo_ablation.data.sft import (
    check_messages,
    check_unique_ids,
    filter_sources,
    make_sft_record_reject_reason,
    make_sft_record_validator,
    prepare_sft,
    sample_sft_per_source,
    sample_sft_per_source_with_stats,
)


def _valid_messages(reply: str = "answer") -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": reply},
    ]


def _sft_cfg(**sampling_overrides: object) -> dict[str, Any]:
    sampling: dict[str, object] = {
        "strategy": "seeded_per_source",
        "source_column": "source",
        "num_per_source": 500,
        "seed": 42,
        "source_allowlist": None,
        "source_denylist": [],
    }
    sampling.update(sampling_overrides)
    return {
        "id_rule": {"type": "column", "column": "id"},
        "sampling": sampling,
    }


def _sampling_cfg(**sampling_overrides: object) -> dict[str, object]:
    return _sft_cfg(**sampling_overrides)["sampling"]


def _row(
    record_id: str,
    source: object = "src-a",
    *,
    messages: object = None,
    **extra: object,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": record_id,
        "source": source,
        "messages": _valid_messages() if messages is None else messages,
    }
    row.update(extra)
    return row


def _accept_all(_record: Mapping[str, Any]) -> bool:
    return True


def _has_valid_messages(record: Mapping[str, Any]) -> bool:
    try:
        check_messages(record)
    except KeyError, TypeError, ValueError:
        return False
    return True


class TestFilterSources:
    def test_returns_copies_with_ids_and_preserves_input(self) -> None:
        rows = [_row("a"), _row("b", source="src-b")]
        cfg = _sft_cfg()

        filtered = filter_sources(rows, cfg)

        assert filtered == rows
        assert filtered[0] is not rows[0]
        assert "id" in rows[0]

    def test_extracts_id_according_to_id_rule(self) -> None:
        cfg = _sft_cfg()
        cfg["id_rule"] = {"type": "column", "column": "key", "cast": "str"}
        rows = [{"key": 7, "source": "src-a", "messages": _valid_messages()}]

        filtered = filter_sources(rows, cfg)

        assert filtered == [
            {
                "id": "7",
                "key": 7,
                "source": "src-a",
                "messages": _valid_messages(),
            }
        ]

    def test_applies_allowlist(self) -> None:
        cfg = _sft_cfg(source_allowlist=["src-a"])
        rows = [_row("a", "src-a"), _row("b", "src-b")]

        filtered = filter_sources(rows, cfg)

        assert [row["id"] for row in filtered] == ["a"]

    def test_excludes_denylisted_source(self) -> None:
        cfg = _sft_cfg(source_denylist=["src-bad"])
        rows = [_row("bad", "src-bad"), _row("good", "src-good")]

        filtered = filter_sources(rows, cfg)

        assert [row["id"] for row in filtered] == ["good"]

    def test_missing_denylisted_source_raises(self) -> None:
        cfg = _sft_cfg(source_denylist=["src-bad"])
        rows = [_row("good", "src-good")]

        with pytest.raises(ValueError, match="Denylisted source"):
            filter_sources(rows, cfg)

    def test_denylisted_source_outside_allowlist_still_counts_as_seen(self) -> None:
        cfg = _sft_cfg(
            source_allowlist=["src-good"],
            source_denylist=["src-bad"],
        )
        rows = [_row("bad", "src-bad"), _row("good", "src-good")]

        filtered = filter_sources(rows, cfg)

        assert [row["id"] for row in filtered] == ["good"]

    def test_allowlist_denylist_overlap_raises(self) -> None:
        cfg = _sft_cfg(
            source_allowlist=["src-a", "src-b"],
            source_denylist=["src-b"],
        )

        with pytest.raises(ValueError, match="overlap"):
            filter_sources([], cfg)

    @pytest.mark.parametrize(
        "raw",
        [
            "src-bad",
            {"src-bad": True},
            [1],
            [""],
            ["src-bad", None],
        ],
    )
    def test_invalid_denylist_config_raises(self, raw: object) -> None:
        cfg = _sft_cfg(source_denylist=raw)

        with pytest.raises(TypeError, match="source_denylist"):
            filter_sources([], cfg)

    @pytest.mark.parametrize("raw", ["src-a", {"src-a": True}, [1], [""]])
    def test_invalid_allowlist_config_raises(self, raw: object) -> None:
        cfg = _sft_cfg(source_allowlist=raw)

        with pytest.raises(TypeError, match="source_allowlist"):
            filter_sources([], cfg)

    def test_missing_source_column_raises(self) -> None:
        rows = [{"id": "a", "messages": _valid_messages()}]

        with pytest.raises(KeyError, match="Source column"):
            filter_sources(rows, _sft_cfg())

    @pytest.mark.parametrize("source", ["", None, 123, True])
    def test_invalid_source_value_raises(self, source: object) -> None:
        rows = [{"id": "a", "source": source, "messages": _valid_messages()}]

        with pytest.raises(TypeError, match="Invalid source value"):
            filter_sources(rows, _sft_cfg())


class TestCheckUniqueIds:
    def test_unique_ids_pass(self) -> None:
        check_unique_ids([{"id": "a"}, {"id": "b"}])

    def test_duplicate_id_raises(self) -> None:
        with pytest.raises(ValueError, match="Duplicate SFT ID"):
            check_unique_ids([{"id": "a"}, {"id": "a"}])

    def test_missing_id_raises(self) -> None:
        with pytest.raises(KeyError, match="id"):
            check_unique_ids([{"text": "no id"}])


class TestCheckMessages:
    def test_valid_record_passes(self) -> None:
        check_messages(_row("a"))

    @pytest.mark.parametrize(
        "messages",
        [None, [], "text", {"role": "assistant", "content": "x"}],
    )
    def test_empty_or_invalid_messages_raises(self, messages: object) -> None:
        record = {"id": "a", "messages": messages}

        with pytest.raises(ValueError, match="Empty or invalid messages"):
            check_messages(record)

    def test_missing_messages_raises(self) -> None:
        with pytest.raises(ValueError, match="Empty or invalid messages"):
            check_messages({"id": "a"})

    @pytest.mark.parametrize("last", ["text", None, ["assistant"]])
    def test_non_mapping_last_message_raises(self, last: object) -> None:
        record = {"id": "a", "messages": [{"role": "user", "content": "q"}, last]}

        with pytest.raises(TypeError, match="Invalid last message"):
            check_messages(record)

    @pytest.mark.parametrize("role", ["user", "system", None, "tool"])
    def test_non_assistant_last_message_raises(self, role: object) -> None:
        record = {
            "id": "a",
            "messages": [{"role": role, "content": "answer"}],
        }

        with pytest.raises(ValueError, match="non-empty assistant reply"):
            check_messages(record)

    @pytest.mark.parametrize("content", ["", "   ", "\n\t"])
    def test_empty_assistant_content_raises(self, content: object) -> None:
        record = {
            "id": "a",
            "messages": [{"role": "assistant", "content": content}],
        }

        with pytest.raises(ValueError, match="non-empty assistant reply"):
            check_messages(record)

    @pytest.mark.parametrize("content", [None, 123, ["x"]])
    def test_invalid_assistant_content_type_raises(self, content: object) -> None:
        record = {
            "id": "a",
            "messages": [{"role": "assistant", "content": content}],
        }

        with pytest.raises(TypeError, match="Invalid assistant content"):
            check_messages(record)


class _FakeTokenizer:
    def __init__(self, token_count: int) -> None:
        self.token_count = token_count
        self.template_calls: list[dict[str, Any]] = []
        self.encode_calls: list[str] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        chat_template: str,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        self.template_calls.append(
            {
                "messages": messages,
                "chat_template": chat_template,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        return "rendered text"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        self.encode_calls.append(text)
        return list(range(self.token_count))


class TestMakeSftRecordValidator:
    def test_accepts_record_at_length_limit(self) -> None:
        tokenizer = _FakeTokenizer(token_count=4)
        validator = make_sft_record_validator(
            tokenizer,
            chat_template="template",
            max_seq_len=4,
        )

        assert validator(_row("a")) is True
        assert tokenizer.template_calls == [
            {
                "messages": _row("a")["messages"],
                "chat_template": "template",
                "tokenize": False,
                "add_generation_prompt": False,
            }
        ]
        assert tokenizer.encode_calls == ["rendered text"]

    def test_rejects_record_over_length_limit(self) -> None:
        tokenizer = _FakeTokenizer(token_count=5)
        validator = make_sft_record_validator(
            tokenizer,
            chat_template="template",
            max_seq_len=4,
        )

        assert validator(_row("a")) is False

    def test_rejects_empty_reply_before_tokenizing(self) -> None:
        tokenizer = _FakeTokenizer(token_count=1)
        validator = make_sft_record_validator(
            tokenizer,
            chat_template="template",
            max_seq_len=2048,
        )

        assert validator(_row("a", messages=_valid_messages("   "))) is False
        assert tokenizer.template_calls == []
        assert tokenizer.encode_calls == []

    @pytest.mark.parametrize(
        "record",
        [
            {"id": "a", "messages": []},
            {"id": "a", "messages": [{"role": "user", "content": "q"}]},
            {"id": "a", "messages": [{"role": "assistant", "content": None}]},
            {"id": "a"},
        ],
    )
    def test_structural_errors_raise_before_tokenizing(
        self, record: dict[str, Any]
    ) -> None:
        tokenizer = _FakeTokenizer(token_count=1)
        validator = make_sft_record_validator(
            tokenizer,
            chat_template="template",
            max_seq_len=2048,
        )

        with pytest.raises((KeyError, TypeError, ValueError)):
            validator(record)
        assert tokenizer.template_calls == []
        assert tokenizer.encode_calls == []

    @pytest.mark.parametrize("value", [0, -1, True, 1.5, "2048"])
    def test_invalid_max_seq_len_raises(self, value: object) -> None:
        with pytest.raises(ValueError, match="Invalid max_seq_len"):
            make_sft_record_validator(
                _FakeTokenizer(token_count=1),
                chat_template="template",
                max_seq_len=value,  # type: ignore[arg-type]
            )


class TestMakeSftRecordRejectReason:
    def test_valid_record_returns_none(self) -> None:
        tokenizer = _FakeTokenizer(token_count=4)
        reject_reason = make_sft_record_reject_reason(
            tokenizer,
            chat_template="template",
            max_seq_len=4,
        )

        assert reject_reason(_row("a")) is None

    def test_returns_empty_reply_before_tokenizing(self) -> None:
        tokenizer = _FakeTokenizer(token_count=1)
        reject_reason = make_sft_record_reject_reason(
            tokenizer,
            chat_template="template",
            max_seq_len=4,
        )

        assert (
            reject_reason(_row("a", messages=_valid_messages(" \t\n")))
            == "empty_reply"
        )
        assert tokenizer.template_calls == []
        assert tokenizer.encode_calls == []

    def test_returns_too_long_over_limit(self) -> None:
        tokenizer = _FakeTokenizer(token_count=5)
        reject_reason = make_sft_record_reject_reason(
            tokenizer,
            chat_template="template",
            max_seq_len=4,
        )

        assert reject_reason(_row("a")) == "too_long"

    def test_structural_error_raises(self) -> None:
        tokenizer = _FakeTokenizer(token_count=1)
        reject_reason = make_sft_record_reject_reason(
            tokenizer,
            chat_template="template",
            max_seq_len=4,
        )

        with pytest.raises(ValueError, match="non-empty assistant reply"):
            reject_reason(_row("a", messages=[{"role": "user", "content": "q"}]))
        assert tokenizer.template_calls == []

    @pytest.mark.parametrize("value", [0, -1, True, 1.5, "2048"])
    def test_invalid_max_seq_len_raises(self, value: object) -> None:
        with pytest.raises(ValueError, match="Invalid max_seq_len"):
            make_sft_record_reject_reason(
                _FakeTokenizer(token_count=1),
                chat_template="template",
                max_seq_len=value,  # type: ignore[arg-type]
            )


class TestSampleSftPerSource:
    def test_samples_deterministically_and_caps_per_source(self) -> None:
        records = [_row(f"a-{i:02d}", "src-a") for i in range(10)]
        records.extend(_row(f"b-{i:02d}", "src-b") for i in range(2))
        cfg = _sampling_cfg(num_per_source=3)

        shuffled = list(records)
        random.Random(0).shuffle(shuffled)

        first = sample_sft_per_source(records, cfg)
        second = sample_sft_per_source(list(reversed(records)), cfg)
        third = sample_sft_per_source(shuffled, cfg)

        assert first == second == third
        assert [row["id"] for row in first] == sorted(row["id"] for row in first)
        assert sum(row["source"] == "src-a" for row in first) == 3
        assert [row["id"] for row in first if row["source"] == "src-b"] == [
            "b-00",
            "b-01",
        ]

    def test_returns_all_rows_when_group_is_smaller_than_limit(self) -> None:
        records = [_row("b", "src-b"), _row("a", "src-a")]
        cfg = _sampling_cfg(num_per_source=5)

        sampled = sample_sft_per_source(records, cfg)

        assert [row["id"] for row in sampled] == ["a", "b"]

    def test_seed_changes_selected_subset(self) -> None:
        records = [_row(f"a-{i:02d}", "src-a") for i in range(20)]

        first = sample_sft_per_source(records, _sampling_cfg(num_per_source=5, seed=0))
        second = sample_sft_per_source(records, _sampling_cfg(num_per_source=5, seed=1))

        assert [row["id"] for row in first] != [row["id"] for row in second]

    def test_refills_from_same_source_and_stops_when_full(self) -> None:
        records = [_row(f"a-{i:02d}", "src-a") for i in range(10)]
        calls: list[str] = []

        def is_valid(record: Mapping[str, Any]) -> bool:
            calls.append(record["id"])
            return record["id"] != "a-00"

        sampled = sample_sft_per_source(
            records,
            _sampling_cfg(num_per_source=3),
            is_valid=is_valid,
        )

        assert len(sampled) == 3
        assert all(row["id"] != "a-00" for row in sampled)
        assert len(calls) <= 4

    def test_returns_all_valid_when_too_few_valid_records(self) -> None:
        records = [_row("a-00", "src-a"), _row("a-01", "src-a")]

        sampled = sample_sft_per_source(
            records,
            _sampling_cfg(num_per_source=2),
            is_valid=lambda row: row["id"] == "a-01",
        )

        assert [row["id"] for row in sampled] == ["a-01"]

    def test_unsupported_strategy_raises(self) -> None:
        cfg = _sampling_cfg(strategy="random")

        with pytest.raises(ValueError, match="Unsupported SFT sampling strategy"):
            sample_sft_per_source([], cfg)

    @pytest.mark.parametrize("value", [0, -1, True, 1.5, "3"])
    def test_invalid_num_per_source_raises(self, value: object) -> None:
        cfg = _sampling_cfg(num_per_source=value)

        with pytest.raises(ValueError, match="Invalid num_per_source"):
            sample_sft_per_source([], cfg)

    def test_missing_source_column_raises(self) -> None:
        records = [{"id": "a"}]

        with pytest.raises(KeyError, match="Source column"):
            sample_sft_per_source(records, _sampling_cfg())

    def test_reports_scanned_and_rejected_counts_by_source(self) -> None:
        records = [_row(f"a-{i:02d}", "src-a") for i in range(4)]
        reasons = {
            "a-00": "empty_reply",
            "a-01": "too_long",
            "a-02": None,
            "a-03": None,
        }

        sampled, stats = sample_sft_per_source_with_stats(
            records,
            _sampling_cfg(num_per_source=3),
            reject_reason=lambda record: reasons[record["id"]],
        )

        assert [record["id"] for record in sampled] == ["a-02", "a-03"]
        assert stats == {
            "num_per_source": 3,
            "seed": 42,
            "scanned": 4,
            "selected": 2,
            "empty_reply": 1,
            "too_long": 1,
            "by_source": {
                "src-a": {
                    "scanned": 4,
                    "selected": 2,
                    "empty_reply": 1,
                    "too_long": 1,
                }
            },
        }


class TestPrepareSft:
    def test_filters_checks_and_samples_end_to_end(self) -> None:
        rows = [
            _row("a-1", "src-a"),
            _row("a-2", "src-a"),
            _row("b-1", "src-b"),
            _row("bad-1", "src-bad", messages=[]),
            _row("bad-1", "src-bad", messages=[]),
        ]
        cfg = {
            "datasets": {
                "sft_train": _sft_cfg(
                    num_per_source=1,
                    source_denylist=["src-bad"],
                )
            }
        }

        splits, stats = prepare_sft(cfg, rows=rows, is_valid=_accept_all)

        sampled = splits["sft_train"]
        assert len(sampled) == 2
        assert {row["source"] for row in sampled} == {"src-a", "src-b"}
        assert all(row["id"] not in {"bad-1"} for row in sampled)
        assert all(row["source"] != "src-bad" for row in sampled)
        check_messages(sampled[0])
        assert stats["full_dataset"] == {
            "num_records": 3,
            "empty_reply": 0,
            "by_source": {
                "src-a": {"num_records": 2, "empty_reply": 0},
                "src-b": {"num_records": 1, "empty_reply": 0},
            },
        }

    def test_duplicate_ids_in_denied_source_are_ignored(self) -> None:
        rows = [
            _row("dup", "src-bad"),
            _row("dup", "src-bad"),
            _row("good", "src-good"),
        ]
        cfg = {"datasets": {"sft_train": _sft_cfg(source_denylist=["src-bad"])}}

        splits, _stats = prepare_sft(cfg, rows=rows, is_valid=_accept_all)

        assert [row["id"] for row in splits["sft_train"]] == ["good"]

    def test_duplicate_ids_in_kept_sources_raise(self) -> None:
        rows = [_row("dup", "src-a"), _row("dup", "src-b")]
        cfg = {"datasets": {"sft_train": _sft_cfg()}}

        with pytest.raises(ValueError, match="Duplicate SFT ID"):
            prepare_sft(cfg, rows=rows, is_valid=_accept_all)

    def test_identical_rows_with_same_id_raise(self) -> None:
        row = _row("dup", "src-a")
        cfg = {"datasets": {"sft_train": _sft_cfg()}}

        with pytest.raises(ValueError, match="Duplicate SFT ID"):
            prepare_sft(cfg, rows=[row, dict(row)], is_valid=_accept_all)

    def test_missing_denylisted_source_raises(self) -> None:
        rows = [_row("good", "src-good")]
        cfg = {"datasets": {"sft_train": _sft_cfg(source_denylist=["src-bad"])}}

        with pytest.raises(ValueError, match="Denylisted source"):
            prepare_sft(cfg, rows=rows, is_valid=_accept_all)

    def test_empty_replies_are_filtered_and_counted(self) -> None:
        rows = [
            _row("bad", "src-a", messages=_valid_messages("   ")),
            _row("good", "src-a"),
        ]
        cfg = {"datasets": {"sft_train": _sft_cfg()}}

        splits, stats = prepare_sft(
            cfg,
            rows=rows,
            reject_reason=lambda record: (
                "empty_reply"
                if not record["messages"][-1]["content"].strip()
                else None
            ),
        )

        assert [record["id"] for record in splits["sft_train"]] == ["good"]
        assert stats["scanned"] == 2
        assert stats["selected"] == 1
        assert stats["empty_reply"] == 1
        assert stats["too_long"] == 0
        assert stats["by_source"]["src-a"]["empty_reply"] == 1
        assert stats["full_dataset"]["empty_reply"] == 1

    def test_structural_errors_are_not_silently_filtered(self) -> None:
        rows = [
            _row("bad", "src-a", messages=[]),
            _row("good", "src-a"),
        ]
        cfg = {"datasets": {"sft_train": _sft_cfg()}}

        with pytest.raises(ValueError, match="Empty or invalid messages"):
            prepare_sft(
                cfg,
                rows=rows,
                reject_reason=lambda _record: None,
            )

    def test_expected_example_and_source_counts_pass(self) -> None:
        sft_cfg = _sft_cfg()
        sft_cfg["expected_num_examples"] = 2
        sft_cfg["expected_num_sources"] = 2
        rows = [_row("a", "src-a"), _row("b", "src-b")]

        splits, _stats = prepare_sft(
            {"datasets": {"sft_train": sft_cfg}},
            rows=rows,
            is_valid=_accept_all,
        )

        assert len(splits["sft_train"]) == 2

    def test_expected_example_count_mismatch_raises(self) -> None:
        sft_cfg = _sft_cfg()
        sft_cfg["expected_num_examples"] = 3
        rows = [_row("a", "src-a"), _row("b", "src-b")]

        with pytest.raises(ValueError, match="Expected 3 examples for sft_train"):
            prepare_sft(
                {"datasets": {"sft_train": sft_cfg}},
                rows=rows,
                is_valid=_accept_all,
            )

    def test_expected_source_count_mismatch_raises(self) -> None:
        sft_cfg = _sft_cfg()
        sft_cfg["expected_num_sources"] = 1
        rows = [_row("a", "src-a"), _row("b", "src-b")]

        with pytest.raises(ValueError, match="Expected 1 sources for sft_train"):
            prepare_sft(
                {"datasets": {"sft_train": sft_cfg}},
                rows=rows,
                is_valid=_accept_all,
            )

    def test_expected_count_mismatch_can_be_disabled(self) -> None:
        sft_cfg = _sft_cfg()
        sft_cfg["expected_num_examples"] = 3
        cfg = {
            "integrity": {"fail_on_expected_count_mismatch": False},
            "datasets": {"sft_train": sft_cfg},
        }

        splits, _stats = prepare_sft(
            cfg,
            rows=[_row("a", "src-a")],
            is_valid=_accept_all,
        )

        assert len(splits["sft_train"]) == 1
