from pathlib import Path

from transformers.utils import chat_template_utils

TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "templates" / "chatml.jinja"
)
CHAT_TEMPLATE = TEMPLATE_PATH.read_text(encoding="utf-8")


def test_chatml_rendering_is_unchanged() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]

    rendered, _indices = chat_template_utils.render_jinja_template(
        [messages],
        chat_template=CHAT_TEMPLATE,
        add_generation_prompt=True,
    )

    assert rendered == [
        (
            "<|im_start|>system\nsys<|im_end|>\n"
            "<|im_start|>user\nq1<|im_end|>\n"
            "<|im_start|>assistant\na1<|endoftext|>\n"
            "<|im_start|>user\nq2<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    ]


def test_generation_spans_cover_assistant_content_and_endoftext_only() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]

    rendered, indices = chat_template_utils.render_jinja_template(
        [messages],
        chat_template=CHAT_TEMPLATE,
        return_assistant_tokens_mask=True,
    )
    text = rendered[0]

    assert [
        text[start:end] for start, end in indices[0]
    ] == ["a1<|endoftext|>", "a2<|endoftext|>"]
    assert text == (
        "<|im_start|>system\nsys<|im_end|>\n"
        "<|im_start|>user\nq1<|im_end|>\n"
        "<|im_start|>assistant\na1<|endoftext|>\n"
        "<|im_start|>user\nq2<|im_end|>\n"
        "<|im_start|>assistant\na2<|endoftext|>"
    )
