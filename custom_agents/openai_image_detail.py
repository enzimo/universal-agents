"""Default ``detail='high'`` image formatting helpers and thin Strands OpenAI subclasses.

OpenAI vision models default to ``detail='auto'`` (or omit ``detail`` on the
Responses API), which lets high-resolution phone photos expand to ~14,364 input
tokens. Defaulting unset image blocks to ``detail='high'`` keeps photos clearly
readable at ~3,000 tokens while preserving any explicit ``image['detail']``
supplied by a caller.

This module imports Strands' OpenAI model classes and must only be imported
lazily inside OpenAI/LiteLLM builders or adapters so non-OpenAI agent processes
never load the OpenAI SDK. Pure route-detection helpers live in
``custom_agents.litellm_compatibility``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any, cast

from strands.models.openai import OpenAIModel
from strands.models.openai_responses import OpenAIResponsesModel
from strands.types.content import ContentBlock, Messages, Role
from strands.types.tools import ToolResult

DEFAULT_OPENAI_IMAGE_DETAIL = "high"


def has_explicit_image_detail(image: object) -> bool:
    """Return whether an image block already specifies a non-blank detail value."""

    if not isinstance(image, Mapping):
        return False
    detail = image.get("detail")
    return isinstance(detail, str) and bool(detail.strip())


def _tool_result_with_default_detail(tool_result: Mapping[str, Any]) -> tuple[Any, bool]:
    """Return ``(tool_result, changed)`` with default detail applied to unset images."""

    raw_contents = tool_result.get("content")
    if not isinstance(raw_contents, list):
        return tool_result, False

    updated_contents: list[Any] | None = None
    for index, item in enumerate(raw_contents):
        if not isinstance(item, Mapping):
            if updated_contents is not None:
                updated_contents.append(item)
            continue
        image = item.get("image")
        if isinstance(image, Mapping) and not has_explicit_image_detail(image):
            if updated_contents is None:
                updated_contents = list(raw_contents[:index])
            updated_contents.append(
                {**item, "image": {**image, "detail": DEFAULT_OPENAI_IMAGE_DETAIL}}
            )
        elif updated_contents is not None:
            updated_contents.append(item)

    if updated_contents is None:
        return tool_result, False
    return {**tool_result, "content": updated_contents}, True


def _content_block_with_default_detail(block: Any) -> tuple[Any, bool]:
    """Return ``(block, changed)`` with default detail applied to unset images."""

    if not isinstance(block, Mapping):
        return block, False

    image = block.get("image")
    if isinstance(image, Mapping) and not has_explicit_image_detail(image):
        return {**block, "image": {**image, "detail": DEFAULT_OPENAI_IMAGE_DETAIL}}, True

    tool_result = block.get("toolResult")
    if isinstance(tool_result, Mapping):
        updated_tool_result, changed = _tool_result_with_default_detail(tool_result)
        if changed:
            return {**block, "toolResult": updated_tool_result}, True

    return block, False


def with_default_openai_image_detail(messages: Messages) -> Messages:
    """Return messages with unset image details set to ``'high'`` using copy-on-write.

    Caller message/content dicts are never mutated in place, and image bytes
    buffers are referenced without copying.
    """

    updated_messages: list[Any] | None = None
    for msg_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            if updated_messages is not None:
                updated_messages.append(message)
            continue
        raw_contents = message.get("content")
        if not isinstance(raw_contents, list):
            if updated_messages is not None:
                updated_messages.append(message)
            continue

        updated_contents: list[Any] | None = None
        for block_index, block in enumerate(raw_contents):
            updated_block, changed = _content_block_with_default_detail(block)
            if changed:
                if updated_contents is None:
                    updated_contents = list(raw_contents[:block_index])
                updated_contents.append(updated_block)
            elif updated_contents is not None:
                updated_contents.append(block)

        if updated_contents is not None:
            if updated_messages is None:
                updated_messages = list(messages[:msg_index])
            updated_messages.append({**message, "content": updated_contents})
        elif updated_messages is not None:
            updated_messages.append(message)

    if updated_messages is None:
        return messages
    return cast(Messages, updated_messages)


class OpenAIHighDetailChatModel(OpenAIModel):
    """Thin OpenAI Chat Completions adapter that defaults image detail to ``'high'``.

    ``OpenAIModel.format_request_tool_message`` delegates image blocks through
    ``cls.format_request_message_content``, so overriding this single classmethod
    covers both user-message images and tool-result images without mutating
    ``OpenAIModel`` globally.
    """

    @classmethod
    def format_request_message_content(
        cls, content: ContentBlock, **kwargs: Any
    ) -> dict[str, Any]:
        prepared, _ = _content_block_with_default_detail(content)
        return super().format_request_message_content(prepared, **kwargs)


class OpenAIHighDetailResponsesModel(OpenAIResponsesModel):
    """Thin OpenAI Responses adapter that defaults image detail to ``'high'``.

    ``OpenAIResponsesModel._format_request_tool_message`` calls module-level
    ``_format_input_image`` directly instead of ``_format_request_message_content``,
    so both classmethods apply the copy-on-write default before delegating to
    Strands' base implementation.
    """

    @classmethod
    def _format_request_message_content(
        cls, content: ContentBlock, *, role: Role = "user"
    ) -> dict[str, Any]:
        prepared, _ = _content_block_with_default_detail(content)
        return super()._format_request_message_content(prepared, role=role)

    @classmethod
    def _format_request_tool_message(
        cls,
        tool_result: ToolResult,
        skipped_blocks: Counter[str] | None = None,
    ) -> dict[str, Any]:
        prepared, _ = _tool_result_with_default_detail(tool_result)
        return super()._format_request_tool_message(
            prepared, skipped_blocks=skipped_blocks
        )
