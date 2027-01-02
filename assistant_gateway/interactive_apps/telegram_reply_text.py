"""Read the visible text of the Telegram message a person replied to.

Bot API rich messages contain blocks rather than Message.text or caption.
The pinned python-telegram-bot SDK keeps this field in api_kwargs. Normalize
only visible content, never media identifiers, callback data or link targets.
See https://core.telegram.org/bots/api#richmessage and #richtext.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

_MAX_RICH_DEPTH = 32
_SUPPORTED_BLOCK_TYPES = frozenset({
    "paragraph", "heading", "pre", "footer", "divider", "mathematical_expression",
    "anchor", "list", "blockquote", "expandable_blockquote", "pullquote", "collage",
    "slideshow", "table", "details", "map", "buttons", "animation", "audio",
    "document", "photo", "video", "voice_note", "thinking",
})


def replied_message_text(message: Any) -> str:
    """Text, caption or rich-message blocks, in the order the chat displays them."""
    for candidate in (getattr(message, "text", None), getattr(message, "caption", None)):
        if candidate is not None:
            stripped = str(candidate).strip()
            if stripped:
                return stripped
    api_kwargs = getattr(message, "api_kwargs", None)
    if not isinstance(api_kwargs, Mapping):
        return ""
    rich = api_kwargs.get("rich_message")
    if rich is None:
        return ""
    if not isinstance(rich, Mapping) or not isinstance(rich.get("blocks"), (list, tuple)):
        logger.warning(
            "Cannot read Telegram rich reply. event=telegram_reply_rich_message_invalid message_id=%s",
            getattr(message, "message_id", "-"),
        )
        return ""
    return _blocks_text(rich["blocks"], depth=0).strip()


def _rich_text(value: Any, *, depth: int = 0) -> str:
    """RichText is a string, concatenated array, or an inline formatting entity."""
    if depth > _MAX_RICH_DEPTH:
        logger.warning(
            "Stopped reading deeply nested Telegram rich inline text. "
            "event=telegram_reply_rich_depth_exceeded max_depth=%d",
            _MAX_RICH_DEPTH,
        )
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "".join(_rich_text(part, depth=depth + 1) for part in value)
    if not isinstance(value, Mapping):
        return ""
    for field in ("text", "alternative_text", "expression"):
        if field in value:
            return _rich_text(value[field], depth=depth + 1)
    if "button" in value:
        button = value["button"]
        if isinstance(button, Mapping):
            return _rich_text(button.get("text"), depth=depth + 1)
        logger.warning(
            "Cannot read Telegram rich inline button. event=telegram_reply_rich_text_invalid_button"
        )
        return ""
    if value.get("type") not in {None, "anchor"}:
        logger.warning(
            "Cannot read Telegram rich inline text. event=telegram_reply_rich_text_unsupported type=%s",
            value.get("type"),
        )
    return ""


def _blocks_text(blocks: Any, *, depth: int = 0) -> str:
    if depth > _MAX_RICH_DEPTH:
        logger.warning(
            "Stopped reading deeply nested Telegram rich blocks. "
            "event=telegram_reply_rich_depth_exceeded max_depth=%d",
            _MAX_RICH_DEPTH,
        )
        return ""
    if not isinstance(blocks, (list, tuple)):
        logger.warning("Cannot read Telegram rich block list. event=telegram_reply_rich_blocks_invalid")
        return ""
    return "\n".join(text for block in blocks if (text := _block_text(block, depth=depth + 1)))


def _items_text(items: Any, *, depth: int) -> list[str]:
    if items is None:
        return []
    if not isinstance(items, (list, tuple)):
        logger.warning("Cannot read Telegram rich list items. event=telegram_reply_rich_items_invalid")
        return []
    return [text for item in items if (text := _list_item_text(item, depth=depth))]


def _cells_text(cells: Any, *, depth: int) -> list[str]:
    if cells is None:
        return []
    if not isinstance(cells, (list, tuple)):
        logger.warning("Cannot read Telegram rich table cells. event=telegram_reply_rich_cells_invalid")
        return []
    rendered_rows: list[str] = []
    for row in cells:
        if not isinstance(row, (list, tuple)):
            logger.warning("Cannot read Telegram rich table row. event=telegram_reply_rich_row_invalid")
            continue
        rendered_cells = [
            cell_text
            for cell in row
            if isinstance(cell, Mapping)
            and (cell_text := _rich_text(cell.get("text"), depth=depth))
        ]
        if rendered_cells:
            rendered_rows.append(" | ".join(rendered_cells))
    return rendered_rows


def _buttons_text(buttons: Any, *, depth: int) -> str:
    if buttons is None:
        return ""
    if not isinstance(buttons, (list, tuple)):
        logger.warning("Cannot read Telegram rich buttons. event=telegram_reply_rich_buttons_invalid")
        return ""
    rendered = [
        button_text
        for button in buttons
        if isinstance(button, Mapping)
        and (button_text := _rich_text(button.get("text"), depth=depth))
    ]
    return " | ".join(rendered)


def _block_text(block: Any, *, depth: int = 0) -> str:
    if depth > _MAX_RICH_DEPTH:
        logger.warning(
            "Stopped reading deeply nested Telegram rich block. "
            "event=telegram_reply_rich_depth_exceeded max_depth=%d",
            _MAX_RICH_DEPTH,
        )
        return ""
    if not isinstance(block, Mapping):
        logger.warning("Cannot read Telegram rich block. event=telegram_reply_rich_block_invalid")
        return ""
    if block.get("type") not in _SUPPORTED_BLOCK_TYPES:
        logger.warning(
            "Cannot fully read Telegram rich block. event=telegram_reply_rich_block_unsupported type=%s",
            block.get("type"),
        )
    # Structural fields are explicit so unseen media metadata cannot become
    # model context. Each block's caption/credit follows its content.
    parts = [_rich_text(block.get(field), depth=depth) for field in ("summary", "text", "expression")]
    if block.get("blocks") is not None:
        parts.append(_blocks_text(block["blocks"], depth=depth))
    parts.extend(_items_text(block.get("items"), depth=depth))
    parts.extend(_cells_text(block.get("cells"), depth=depth))
    parts.append(_buttons_text(block.get("buttons"), depth=depth))
    parts.append(_rich_text(block.get("credit"), depth=depth))
    caption = block.get("caption")
    parts.append(_rich_text(caption, depth=depth))
    if isinstance(caption, Mapping):
        parts.append(_rich_text(caption.get("credit"), depth=depth))
    return "\n".join(part for part in parts if part)


def _list_item_text(item: Any, *, depth: int = 0) -> str:
    if not isinstance(item, Mapping):
        logger.warning("Cannot read Telegram rich list item. event=telegram_reply_rich_list_item_invalid")
        return ""
    label = str(item.get("label") or "-")
    if item.get("has_checkbox"):
        label += " [x]" if item.get("is_checked") else " [ ]"
    blocks = item.get("blocks")
    body = _blocks_text(blocks, depth=depth) if blocks is not None else ""
    return f"{label} {body}" if body else label
