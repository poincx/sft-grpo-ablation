from typing import Any, ClassVar

import pytest

from sft_grpo_ablation.data.special_tokens import (
    check_no_special_tokens,
    collect_special_tokens,
)


class _FakeTokenizer:
    all_special_tokens: ClassVar[list[str]] = ["<|endoftext|>", "<|im_start|>"]
    _added_vocab: ClassVar[dict[str, int]] = {
        "<|im_end|>": 1,
        "<think>": 2,
        "</think>": 3,
        "<tool_call>": 4,
    }

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._added_vocab)


def test_collect_special_tokens_includes_added_vocab() -> None:
    tokens = collect_special_tokens(_FakeTokenizer())

    assert set(tokens) == {
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
    }


def test_collect_special_tokens_tolerates_missing_added_vocab() -> None:
    class _OnlySpecial:
        all_special_tokens: ClassVar[list[str]] = ["<|endoftext|>"]

    assert collect_special_tokens(_OnlySpecial()) == ("<|endoftext|>",)


def test_passes_when_no_forbidden_tokens_present() -> None:
    records = [
        {
            "id": "a",
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "#### 4"},
            ],
        }
    ]

    check_no_special_tokens(records, split_name="sft_train")


@pytest.mark.parametrize(
    ("token", "field"),
    [
        ("<|im_start|>", "messages[0].content"),
        ("<|im_end|>", "messages[1].content"),
        ("<|endoftext|>", "messages[1].content"),
        ("<think>", "messages[0].content"),
        ("<tool_call>", "messages[1].content"),
    ],
)
def test_raises_on_forbidden_token_in_sft_messages(token: str, field: str) -> None:
    index = 1 if field.startswith("messages[1]") else 0
    messages: list[dict[str, str]] = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    messages[index]["content"] = f"prefix {token} suffix"
    records = [{"id": "bad-record", "messages": messages}]
    tokens = collect_special_tokens(_FakeTokenizer()) + (
        "<|endoftext|>",
        "<|im_end|>",
        "<|im_start|>",
        "<think>",
    )
    tokens = tuple(dict.fromkeys(tokens))

    with pytest.raises(
        ValueError,
        match=r"Special token\(s\) found in sft_train record 'bad-record'",
    ) as exc_info:
        check_no_special_tokens(records, split_name="sft_train", tokens=tokens)
    assert field in str(exc_info.value)
    assert token in str(exc_info.value)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_checks_content_for_all_allowed_sft_roles(index: int) -> None:
    records = [
        {
            "id": "r",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
        }
    ]
    records[0]["messages"][index]["content"] = "bad <|im_end|>"

    with pytest.raises(ValueError, match=f"messages\\[{index}\\]\\.content"):
        check_no_special_tokens(
            records,
            split_name="sft_train",
            tokens=("<|im_end|>",),
        )


def test_rejects_unknown_message_key() -> None:
    records = [
        {
            "id": "r",
            "messages": [
                {"role": "user", "content": "q", "name": "extra"},
            ],
        }
    ]

    with pytest.raises(ValueError, match="Invalid keys.*messages\\[0\\]"):
        check_no_special_tokens(records, split_name="sft_train")


def test_rejects_missing_message_key() -> None:
    records = [{"id": "r", "messages": [{"role": "user"}]}]

    with pytest.raises(ValueError, match="Invalid keys.*messages\\[0\\]"):
        check_no_special_tokens(records, split_name="sft_train")


@pytest.mark.parametrize(
    "role",
    ["tool", "assistant<|im_end|>", "", None],
)
def test_rejects_invalid_role(role: object) -> None:
    records = [
        {
            "id": "r",
            "messages": [{"role": role, "content": "q"}],
        }
    ]

    with pytest.raises(ValueError, match="Invalid role.*messages\\[0\\]"):
        check_no_special_tokens(records, split_name="sft_train")


def test_metadata_may_contain_angle_brackets_or_special_tokens() -> None:
    records = [
        {
            "id": "<|im_end|>",
            "source": "<|im_start|> << metadata >>",
            "messages": [
                {"role": "user", "content": "1 < 2 > 0"},
                {"role": "assistant", "content": "#### 2"},
            ],
        }
    ]

    check_no_special_tokens(records, split_name="sft_train")


def test_unknown_split_raises() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        check_no_special_tokens([], split_name="test_gsm8k")
    with pytest.raises(ValueError, match="Unknown split"):
        check_no_special_tokens([], split_name="other_split")


@pytest.mark.parametrize("missing", ["question", "answer"])
def test_gsm8k_requires_question_and_answer(missing: str) -> None:
    record: dict[str, Any] = {"id": "q1", "question": "q", "answer": "a"}
    del record[missing]

    with pytest.raises(KeyError, match=f"Missing required field '{missing}'"):
        check_no_special_tokens([record], split_name="gsm8k_dev")


@pytest.mark.parametrize("field", ["question", "answer"])
def test_raises_on_gsm8k_question_or_answer(field: str) -> None:
    record: dict[str, Any] = {
        "id": "q1",
        "question": "ok",
        "answer": "ok",
    }
    record[field] = "bad <|im_end|>"

    with pytest.raises(ValueError, match="gsm8k_dev") as exc_info:
        check_no_special_tokens(
            [record],
            split_name="gsm8k_dev",
            tokens=("<|im_end|>",),
        )
    message = str(exc_info.value)
    assert "q1" in message
    assert field in message
    assert "<|im_end|>" in message


def test_does_not_flag_ordinary_angle_brackets() -> None:
    sft_records = [
        {
            "id": "a",
            "messages": [
                {"role": "user", "content": "1 < 2 > 0 and <<1+1=2>>"},
                {"role": "assistant", "content": "#### 2"},
            ],
        },
    ]
    gsm8k_records = [
        {"id": "b", "question": "a < b > c << d", "answer": "x > y"},
    ]

    check_no_special_tokens(sft_records, split_name="sft_train")
    check_no_special_tokens(gsm8k_records, split_name="gsm8k_dev")


def test_aggregates_all_hits_in_record() -> None:
    records = [
        {
            "id": "r",
            "messages": [
                {"role": "user", "content": "<|im_start|> x <|im_start|>"},
                {"role": "assistant", "content": "<|endoftext|>"},
            ],
        }
    ]

    with pytest.raises(ValueError) as exc_info:
        check_no_special_tokens(records, split_name="sft_train")
    message = str(exc_info.value)
    assert "messages[0].content" in message
    assert "messages[1].content" in message
    assert "<|im_start|>" in message
    assert "<|endoftext|>" in message
