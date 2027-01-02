"""Shared image and tool-result message fixtures for OpenAI image-detail tests."""

from __future__ import annotations

from typing import Any


def image_and_tool_messages(
    *,
    sample_png: bytes = b"\x89PNG\r\n\x1a\ntest-image",
    tool_use_id: str = "call_img_1",
    tool_name: str = "take_screenshot",
    user_text: str = "Inspect this image",
) -> list[dict[str, Any]]:
    """Build a user + tool-use + tool-result message sequence with unset and explicit image details."""

    return [
        {
            "role": "user",
            "content": [
                {"text": user_text},
                {"image": {"format": "png", "source": {"bytes": sample_png}}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": None}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "low"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": tool_use_id,
                        "name": tool_name,
                        "input": {},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "status": "success",
                        "content": [
                            {"text": "captured"},
                            {"image": {"format": "png", "source": {"bytes": sample_png}}},
                            {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "auto"}},
                        ],
                    }
                }
            ],
        },
    ]
