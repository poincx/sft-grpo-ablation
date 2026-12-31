from collections.abc import Iterable, Mapping, Sequence
from typing import Any

SFT_ALLOWED_MESSAGE_KEYS = frozenset({"role", "content"})
SFT_ALLOWED_ROLES = frozenset({"system", "user", "assistant"})
GSM8K_REQUIRED_FIELDS = ("question", "answer")
SUPPORTED_SPLIT_NAMES = frozenset(
    {"sft_train", "gsm8k_dev", "gsm8k_grpo_train"}
)

# Fallback for callers without a tokenizer instance. The runtime path derives
# the full set from the pinned tokenizer (all_special_tokens + added vocab).
DEFAULT_SPECIAL_TOKENS = (
    "</think>",
    "</tool_call>",
    "</tool_response>",
    "<|box_end|>",
    "<|box_start|>",
    "<|endoftext|>",
    "<|file_sep|>",
    "<|fim_middle|>",
    "<|fim_pad|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|image_pad|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|object_ref_end|>",
    "<|object_ref_start|>",
    "<|quad_end|>",
    "<|quad_start|>",
    "<|repo_name|>",
    "<|video_pad|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|vision_start|>",
    "<think>",
    "<tool_call>",
    "<tool_response>",
)


def collect_special_tokens(tokenizer: Any) -> tuple[str, ...]:
    """Collect all special and added tokens from a tokenizer."""
    tokens: set[str] = set()

    all_special_tokens = getattr(tokenizer, "all_special_tokens", ())
    if all_special_tokens:
        tokens.update(
            token
            for token in all_special_tokens
            if isinstance(token, str) and token
        )

    get_added_vocab = getattr(tokenizer, "get_added_vocab", None)
    if callable(get_added_vocab):
        added_vocab = get_added_vocab()
        if isinstance(added_vocab, Mapping):
            tokens.update(
                token
                for token in added_vocab
                if isinstance(token, str) and token
            )

    return tuple(sorted(tokens))


def load_special_tokens(tokenizer_cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """Load the pinned tokenizer and return its special/added token set."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_cfg["name"],
        revision=tokenizer_cfg["revision"],
    )
    return collect_special_tokens(tokenizer)


def _iter_check_fields(
    record: Mapping[str, Any],
    *,
    split_name: str,
) -> Iterable[tuple[str, str]]:
    record_id = record.get("id", "<unknown>")

    if split_name == "sft_train":
        messages = record.get("messages")
        if (
            not isinstance(messages, Sequence)
            or isinstance(messages, (str, bytes))
            or not messages
        ):
            raise ValueError(f"Empty or invalid messages: {record_id}")

        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise TypeError(f"Invalid message at messages[{index}]: {record_id}")

            keys = set(message.keys())
            if keys != SFT_ALLOWED_MESSAGE_KEYS:
                raise ValueError(
                    f"Invalid keys in sft_train record {record_id!r} at "
                    f"messages[{index}]: expected "
                    f"{sorted(SFT_ALLOWED_MESSAGE_KEYS)}, got {sorted(keys)}"
                )

            role = message["role"]
            if not isinstance(role, str) or role not in SFT_ALLOWED_ROLES:
                raise ValueError(
                    f"Invalid role in sft_train record {record_id!r} at "
                    f"messages[{index}]: {role!r}"
                )

            content = message["content"]
            if not isinstance(content, str):
                raise TypeError(
                    f"Invalid 'content' at messages[{index}]: {record_id}"
                )
            yield f"messages[{index}].content", content
        return

    if split_name in ("gsm8k_dev", "gsm8k_grpo_train"):
        for field in GSM8K_REQUIRED_FIELDS:
            if field not in record:
                raise KeyError(
                    f"Missing required field {field!r} in {split_name} "
                    f"record {record_id!r}"
                )
            value = record[field]
            if not isinstance(value, str):
                raise TypeError(
                    f"Expected string in field {field!r} of record "
                    f"{record_id!r}, got {type(value).__name__}"
                )
            yield field, value
        return

    raise ValueError(f"Unknown split for special token check: {split_name!r}")


def check_no_special_tokens(
    records: Iterable[Mapping[str, Any]],
    *,
    split_name: str,
    tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
) -> None:
    """Fail if checked fields contain special tokens or violate the schema."""
    if split_name not in SUPPORTED_SPLIT_NAMES:
        raise ValueError(f"Unknown split for special token check: {split_name!r}")

    for record in records:
        record_id = record.get("id", "<unknown>")
        hits: list[str] = []
        for field_path, text in _iter_check_fields(record, split_name=split_name):
            for token in tokens:
                count = text.count(token)
                if count:
                    hits.append(f"{field_path} contains {token!r} x{count}")
        if hits:
            details = "; ".join(hits)
            raise ValueError(
                f"Special token(s) found in {split_name} record "
                f"{record_id!r}: {details}"
            )
