"""Media token estimation, provider rules, and batched context-image replacement.

Strands' heuristic ``Model.count_tokens`` skips image and document blocks. This
module parses PNG, GIF, WebP, and JPEG headers with bounded stdlib work, applies
documented upper-tier token rules per provider family, counts text documents by
byte length and PDF/binary documents with one small fixed estimate (corrected by
provider-reported usage after the first call), wraps ``model.count_tokens`` in
``build_strands_model`` (skipping when ``use_native_token_count`` is ``True``),
and replaces older already-seen tool-result images in batches with reloadable
text references.

Documented provider rules (highest active tier per family):
- Anthropic/Claude (https://platform.claude.com/docs/en/build-with-claude/vision):
  Fit long edge to 2,576 px, ``ceil(w/28) * ceil(h/28)``, cap 4,784 (Claude 4.7+).
- OpenAI/xAI (https://developers.openai.com/api/docs/guides/images-vision):
  ``max(tile_tokens, patch_tokens)`` for GPT-4o/4.1 tiles and GPT-5.2..GPT-6+
  32x32 patches * 1.2 up to 30,000 patches (detail="auto"/omitted; legacy
  mini/nano higher multipliers at 1,536 patches not special-cased).
- Google Gemini (https://ai.google.dev/gemini-api/docs/image-understanding):
  ``max(1120, tile_tokens)`` for Gemini 3/4 default (1,120) and 2.x 768 px tiles
  (258 for <=384x384, else ``ceil(w/768)*ceil(h/768)*258``).
- Binary documents (PDF and Office files): fixed ``BINARY_DOCUMENT_ESTIMATE_TOKENS``
  (1,600 tokens) without parsing untrusted file bytes; text documents (txt, md,
  csv, html) count as ``max(1, ceil(len(bytes) / 4))``.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from access_catalog.tool_use_unwrap import unwrap_tool_use

logger = logging.getLogger(__name__)

_MEDIA_COUNT_MARKER = "__ua_media_token_counter__"
_MAX_IMAGE_DIMENSION = 100_000
_MAX_JPEG_SEGMENTS, _MAX_JPEG_FILL_BYTES = 256, 64
# SOF markers carrying height/width (excludes DHT=0xC4, JPG=0xC8, DAC=0xCC).
_JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_UNREADABLE_IMAGE_TOKENS = {"anthropic": 4784, "openai": 4916, "gemini": 2322, "unknown": 4916}
# One small fixed estimate for every PDF and other binary document (roughly one
# typical PDF page across providers). Untrusted binary documents are never parsed
# inside the agent process; provider usage updates the running total after call 1.
BINARY_DOCUMENT_ESTIMATE_TOKENS = 1_600

_TEXT_DOCUMENT_FORMATS = frozenset({"txt", "md", "csv", "html"})
_KNOWN_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
_LOCAL_MEDIA_TOOL_NAME = "load_local_media_for_model_context"
_MAX_PATH_CHARS, _MAX_FILENAME_CHARS, _MAX_ID_CHARS = 512, 255, 128
_OMITTED_SIBLING_MESSAGE = "The image from this tool result was omitted to stay within the active image limit."
_OPENAI_MODEL_ID_RE = re.compile(r"(?:^|[/:.])(?:gpt-|chatgpt|o[1-9](?:$|[-.])|grok|openai|xai)")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_SINGLE_VENDOR_CLASS_TO_FAMILY = {"AnthropicModel": "anthropic", "GeminiModel": "gemini"}


@dataclass(frozen=True)
class ImageReplacementSummary:
    replaced_count: int
    kept_count: int
    total_before: int
    limit: int
    batch_size: int
    estimated_tokens_freed: int
    bytes_freed: int


def _validated_dimensions(width: int, height: int) -> Optional[tuple[int, int]]:
    return (width, height) if 0 < width <= _MAX_IMAGE_DIMENSION and 0 < height <= _MAX_IMAGE_DIMENSION else None


def parse_image_dimensions(data: Any) -> Optional[tuple[int, int]]:
    """Return ``(width, height)`` parsed from PNG, GIF, WebP, or JPEG headers, or ``None``."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 10:
        return None
    length = len(data)
    if length >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        return _validated_dimensions(*struct.unpack(">II", data[16:24]))
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return _validated_dimensions(*struct.unpack("<HH", data[6:10]))
    if length >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = bytes(data[12:16])
        if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", data[26:30])
            return _validated_dimensions(w & 0x3FFF, h & 0x3FFF)
        if chunk == b"VP8L" and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            return _validated_dimensions((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        if chunk == b"VP8X":
            return _validated_dimensions(
                int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
            )
        return None
    return _parse_jpeg_dimensions(data) if data[:2] == b"\xff\xd8" else None


def _parse_jpeg_dimensions(data: bytes | bytearray) -> Optional[tuple[int, int]]:
    """Walk JPEG segments by length (bounded by segment count, not a byte prefix)."""
    length, offset, segments = len(data), 2, 0
    while offset < length and segments < _MAX_JPEG_SEGMENTS:
        if data[offset] != 0xFF:
            return None
        fill = 0
        while offset < length and data[offset] == 0xFF:
            offset, fill = offset + 1, fill + 1
            if fill > _MAX_JPEG_FILL_BYTES:
                return None
        if offset >= length:
            return None
        marker, offset = data[offset], offset + 1
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD7:
            segments += 1
            continue
        if marker in (0xD8, 0xD9, 0xDA) or offset + 2 > length:
            return None
        seg_len = struct.unpack(">H", data[offset : offset + 2])[0]
        if seg_len < 2 or offset + seg_len > length:
            return None
        if marker in _JPEG_SOF_MARKERS:
            if seg_len < 7 or offset + 7 > length:
                return None
            height, width = struct.unpack(">HH", data[offset + 3 : offset + 7])
            return _validated_dimensions(width, height)
        offset, segments = offset + seg_len, segments + 1
    return None


def detect_provider_family(model: Any) -> str:
    """Return ``'anthropic'``, ``'openai'``, ``'gemini'``, or ``'unknown'`` for a Strands model."""
    resolved_id = ""
    if model is not None:
        config = getattr(model, "config", None)
        if isinstance(config, Mapping):
            resolved_id = str(config.get("model_id") or "").strip()
        if not resolved_id:
            resolved_id = str(getattr(model, "model_id", "") or "").strip()
    lowered = resolved_id.lower()
    if "claude" in lowered or "anthropic" in lowered:
        return "anthropic"
    if "gemini" in lowered or lowered.startswith("google/"):
        return "gemini"
    if lowered and _OPENAI_MODEL_ID_RE.search(lowered):
        return "openai"
    return _SINGLE_VENDOR_CLASS_TO_FAMILY.get(type(model).__name__, "unknown") if model is not None else "unknown"


def _anthropic_image_tokens(width: int, height: int) -> int:
    if (long_edge := max(width, height)) > 2576:
        scale = 2576 / long_edge
        width, height = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    return min(4784, max(1, math.ceil(width / 28) * math.ceil(height / 28)))


def _openai_image_tokens(width: int, height: int) -> int:
    tw, th = float(width), float(height)
    if max(tw, th) > 2048.0:
        s = 2048.0 / max(tw, th)
        tw, th = tw * s, th * s
    if min(tw, th) > 768.0:
        s = 768.0 / min(tw, th)
        tw, th = tw * s, th * s
    tile_tokens = 85 + 170 * math.ceil(tw / 512.0) * math.ceil(th / 512.0)
    patches = min(30_000, math.ceil(width / 32) * math.ceil(height / 32))
    return max(tile_tokens, math.ceil(patches * 1.2))


def _gemini_image_tokens(width: int, height: int) -> int:
    tile_tokens = 258 if (width <= 384 and height <= 384) else math.ceil(width / 768) * math.ceil(height / 768) * 258
    return max(1120, tile_tokens)


_IMAGE_RULES = {"anthropic": _anthropic_image_tokens, "openai": _openai_image_tokens, "gemini": _gemini_image_tokens}


def estimate_image_tokens(dimensions: Optional[tuple[int, int]], *, family: str = "unknown") -> int:
    """Estimate image input tokens for ``dimensions`` under ``family``."""
    if dimensions is None:
        return _UNREADABLE_IMAGE_TOKENS.get(family, _UNREADABLE_IMAGE_TOKENS["unknown"])
    rule = _IMAGE_RULES.get(family)
    return rule(*dimensions) if rule else max(fn(*dimensions) for fn in _IMAGE_RULES.values())


def estimate_document_tokens(document_block: Mapping[str, Any], *, family: str = "unknown") -> int:
    """Estimate input tokens for a Strands ``document`` content block.

    Text documents are counted by byte length; PDFs and all other binary
    documents use ``BINARY_DOCUMENT_ESTIMATE_TOKENS`` without parsing bytes.
    """
    _ = family
    doc_format = str(document_block.get("format") or "").strip().lower()
    raw = document_block.get("source", {}).get("bytes") if isinstance(document_block.get("source"), Mapping) else None
    if doc_format in _TEXT_DOCUMENT_FORMATS:
        return max(1, math.ceil(len(raw) / 4)) if isinstance(raw, (bytes, bytearray)) and raw else 0
    return BINARY_DOCUMENT_ESTIMATE_TOKENS


def _block_media_tokens(block: Any, *, family: str) -> int:
    if not isinstance(block, Mapping):
        return 0
    total = 0
    if isinstance(image := block.get("image"), Mapping):
        try:
            source = image.get("source")
            raw = source.get("bytes") if isinstance(source, Mapping) else None
            total += estimate_image_tokens(parse_image_dimensions(raw), family=family)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Falling back to default image token estimate after error: %s", exc)
            total += _UNREADABLE_IMAGE_TOKENS.get(family, _UNREADABLE_IMAGE_TOKENS["unknown"])
    if isinstance(document := block.get("document"), Mapping):
        try:
            total += estimate_document_tokens(document, family=family)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Falling back to default document token estimate after error: %s", exc)
            total += BINARY_DOCUMENT_ESTIMATE_TOKENS
    if isinstance(tr := block.get("toolResult"), Mapping):
        nested = tr.get("content")
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray)):
            total += sum(_block_media_tokens(item, family=family) for item in nested)
    return total


def estimate_messages_media_tokens(messages: Any, *, model: Any = None) -> int:
    """Return total estimated tokens for all image and document blocks in ``messages``."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        return 0
    family = detect_provider_family(model)
    return sum(
        _block_media_tokens(block, family=family)
        for msg in messages
        if isinstance(msg, Mapping)
        and isinstance(content := msg.get("content"), Sequence)
        and not isinstance(content, (str, bytes, bytearray))
        for block in content
    )


def install_media_token_counting(model: Any) -> Any:
    """Wrap ``model.count_tokens`` on one Strands model instance to count media blocks."""
    original = getattr(model, "count_tokens", None) if model is not None else None
    if not callable(original) or getattr(original, _MEDIA_COUNT_MARKER, False):
        return model

    @functools.wraps(original)
    async def count_tokens(*args: Any, **kwargs: Any) -> int:
        messages = args[0] if args else kwargs.get("messages")
        result = original(*args, **kwargs)
        base = max(0, int((await result if inspect.isawaitable(result) else result) or 0))
        config = getattr(model, "config", None)
        if isinstance(config, Mapping) and config.get("use_native_token_count") is True:
            return base
        return base + estimate_messages_media_tokens(messages, model=model)

    setattr(count_tokens, _MEDIA_COUNT_MARKER, True)
    model.count_tokens = count_tokens
    return model


def rebind_media_token_counting(model: Any) -> Any:
    """Rebind the media token counter onto a shallow-cloned Strands model."""
    if model is not None and getattr(model.__dict__.get("count_tokens"), _MEDIA_COUNT_MARKER, False):
        del model.__dict__["count_tokens"]
        return install_media_token_counting(model)
    return model


def _raw_nonblank(value: Any) -> str:
    return _CONTROL_CHARS_RE.sub("", value).strip() if isinstance(value, str) else ""


def _clean_text(value: Any, *, max_chars: Optional[int] = None) -> str:
    cleaned = _raw_nonblank(value)
    if not cleaned or (max_chars is not None and len(cleaned) > max_chars):
        return ""
    try:
        cleaned.encode("utf-8")
    except UnicodeEncodeError:
        return ""
    return cleaned


def _tool_uses_by_id(messages: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, Mapping[str, Any]]]:
    found: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for message in messages:
        for block in (message.get("content") if isinstance(message, Mapping) else None) or ():
            tu = block.get("toolUse") if isinstance(block, Mapping) else None
            if isinstance(tu, Mapping) and (tid := _clean_text(tu.get("toolUseId"))):
                try:
                    unwrapped = unwrap_tool_use(tu)
                    name = _clean_text(unwrapped.name or tu.get("name"), max_chars=_MAX_ID_CHARS)
                    inputs = unwrapped.inputs if isinstance(unwrapped.inputs, Mapping) else {}
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Skipping malformed toolUse during image replacement: %s", exc)
                    name, inputs = _clean_text(tu.get("name"), max_chars=_MAX_ID_CHARS), {}
                found[tid] = (name, inputs)
    return found


def _generic_image_replacement_text(image_block: Mapping[str, Any], tool_name: str) -> str:
    fmt = _clean_text(image_block.get("format"), max_chars=32) or "image"
    source = _clean_text(tool_name, max_chars=_MAX_ID_CHARS) or "the tool"
    return (
        "This image is no longer included in the conversation. "
        f"Earlier {fmt} image from {source} omitted to stay within the active image limit. "
        f"Re-run {source} if you need to view it again."
    )


def _image_replacement_text(
    tool_result: Mapping[str, Any],
    image_block: Mapping[str, Any],
    tool_uses: Mapping[str, tuple[str, Mapping[str, Any]]],
) -> str:
    tool_name, tool_inputs = tool_uses.get(_clean_text(tool_result.get("toolUseId")), ("", {}))
    if tool_name != _LOCAL_MEDIA_TOOL_NAME:
        return _generic_image_replacement_text(image_block, tool_name)
    try:
        raw_att = raw_fn = raw_path = raw_ct = ""
        for sibling in tool_result.get("content") or ():
            if isinstance(sibling, Mapping) and isinstance(sibling.get("text"), str):
                try:
                    parsed = json.loads(sibling["text"])
                except (TypeError, ValueError, RecursionError):
                    continue
                if isinstance(parsed, Mapping):
                    raw_att = raw_att or _raw_nonblank(parsed.get("attachment_id"))
                    raw_fn = raw_fn or _raw_nonblank(parsed.get("filename"))
                    raw_path = raw_path or _raw_nonblank(parsed.get("path"))
                    raw_ct = raw_ct or _raw_nonblank(parsed.get("content_type"))
        raw_att = raw_att or _raw_nonblank(tool_inputs.get("attachment_id"))
        raw_path = raw_path or _raw_nonblank(tool_inputs.get("path"))
        raw_ct = raw_ct or _raw_nonblank(tool_inputs.get("content_type"))
        if raw_att:
            # Uploads are named by attachment_id and basename only, never by storage path.
            attachment_id = _clean_text(raw_att, max_chars=_MAX_ID_CHARS)
            if not attachment_id or len(raw_fn) > _MAX_FILENAME_CHARS:
                return _generic_image_replacement_text(image_block, tool_name)
            base_name = _clean_text(Path(raw_fn).name, max_chars=_MAX_FILENAME_CHARS) if raw_fn else ""
            file_part = f" ({json.dumps(base_name)})" if base_name else ""
            q_id = json.dumps(attachment_id)
            return (
                f"This image is no longer included in the conversation{file_part}. "
                f"Earlier image omitted to stay within the active image limit (attachment_id={q_id}). "
                f"Call {_LOCAL_MEDIA_TOOL_NAME}(attachment_id={q_id}) to load it again."
            )
        if raw_path:
            path = _clean_text(raw_path, max_chars=_MAX_PATH_CHARS)
            if not path:
                return _generic_image_replacement_text(image_block, tool_name)
            content_type = _clean_text(raw_ct, max_chars=_MAX_ID_CHARS).lower()
            q_path = json.dumps(path)
            extra = (
                f", content_type={json.dumps(content_type)}"
                if Path(path).suffix.lower() not in _KNOWN_IMAGE_SUFFIXES and content_type
                else ""
            )
            return (
                "This image is no longer included in the conversation. "
                f"Earlier image omitted to stay within the active image limit (path={q_path}). "
                f"Call {_LOCAL_MEDIA_TOOL_NAME}(path={q_path}{extra}) to load it again."
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Falling back to generic image replacement text after error: %s", exc)
    return _generic_image_replacement_text(image_block, tool_name)


def _mark_omitted_sibling_labels(tool_result: Mapping[str, Any], tool_uses: Mapping[str, tuple[str, Mapping[str, Any]]]) -> int:
    if tool_uses.get(_clean_text(tool_result.get("toolUseId")), ("", {}))[0] != _LOCAL_MEDIA_TOOL_NAME:
        return 0
    content = tool_result.get("content")
    if not isinstance(content, list) or any(isinstance(b, Mapping) and ("image" in b or "document" in b) for b in content):
        return 0
    delta = 0
    for item in content:
        if not (isinstance(item, dict) and isinstance(item.get("text"), str)):
            continue
        try:
            parsed = json.loads(item["text"])
            if not (isinstance(parsed, dict) and parsed.get("loaded_into_model_context") is True):
                continue
            if not all(v is None or isinstance(v, (bool, int, float, str)) for v in parsed.values()):
                continue
            before_tok = max(1, math.ceil(len(item["text"]) / 4))
            parsed["loaded_into_model_context"] = False
            if "message" in parsed:
                parsed["message"] = _OMITTED_SIBLING_MESSAGE
            updated = json.dumps(parsed, indent=2, sort_keys=True)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping omitted sibling label update after error: %s", exc)
            continue
        item["text"] = updated
        delta += before_tok - max(1, math.ceil(len(updated) / 4))
    return delta


def replace_old_context_images(
    messages: Any,
    *,
    max_images: Optional[int],
    model: Any = None,
    force_to_limit: bool = False,
    overflow_free_tokens: int = 0,
) -> ImageReplacementSummary:
    """Replace oldest already-seen tool-result images in batches.

    The limit, trigger, and replacement count apply only to images loaded in
    tool results; direct images in the person's own messages are never counted
    toward the limit and are never replaced. When ``overflow_free_tokens > 0``
    (after a real provider overflow), already-seen tool images may be replaced
    below ``max_images`` oldest-first until that many tokens are freed.
    """
    if not isinstance(messages, list) or max_images is None or isinstance(max_images, bool) or max_images <= 0:
        return ImageReplacementSummary(0, 0, 0, 0, 0, 0, 0)
    batch_size = max(1, max_images // 2)
    last_assistant = max(
        (i for i, m in enumerate(messages) if isinstance(m, Mapping) and str(m.get("role") or "").lower() == "assistant"),
        default=-1,
    )
    total_live, eligible = 0, []
    for msg_idx, msg in enumerate(messages):
        for block in (msg.get("content") if isinstance(msg, Mapping) and isinstance(msg.get("content"), list) else ()):
            if not isinstance(block, Mapping):
                continue
            if isinstance(tr := block.get("toolResult"), dict) and isinstance(tr.get("content"), list):
                for item_idx, item in enumerate(tr["content"]):
                    if isinstance(item, dict) and isinstance(item.get("image"), Mapping):
                        total_live += 1
                        if msg_idx < last_assistant:
                            eligible.append((tr, item_idx, item))
    if not eligible or (overflow_free_tokens <= 0 and total_live <= (max_images if force_to_limit else max_images + batch_size)):
        return ImageReplacementSummary(0, total_live, total_live, max_images, batch_size, 0, 0)
    limit_count = len(eligible) if overflow_free_tokens > 0 else min(len(eligible), total_live - max_images)
    tool_uses, family = _tool_uses_by_id(messages), detect_provider_family(model)
    replaced = tokens_freed = bytes_freed = 0
    touched: dict[int, dict[str, Any]] = {}
    for tr, item_idx, item in eligible[:limit_count]:
        image_block = item["image"]
        raw = image_block.get("source", {}).get("bytes") if isinstance(image_block.get("source"), Mapping) else None
        bytes_freed += len(raw) if isinstance(raw, (bytes, bytearray)) else 0
        replacement = _image_replacement_text(tr, image_block, tool_uses)
        tokens_freed += _block_media_tokens(item, family=family) - max(1, math.ceil(len(replacement) / 4))
        tr["content"][item_idx] = {"text": replacement}
        touched[id(tr)] = tr
        replaced += 1
        if overflow_free_tokens > 0:
            tokens_freed += _mark_omitted_sibling_labels(tr, tool_uses)
            if tokens_freed >= overflow_free_tokens:
                break
    if overflow_free_tokens <= 0:
        tokens_freed += sum(_mark_omitted_sibling_labels(tr, tool_uses) for tr in touched.values())
    return ImageReplacementSummary(
        replaced, total_live - replaced, total_live, max_images, batch_size, tokens_freed, bytes_freed
    )
