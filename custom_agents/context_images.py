"""Media token estimation and provider rules for images and documents in model context.

Strands' heuristic ``Model.count_tokens`` skips image and document blocks. This
module parses PNG, GIF, WebP, and JPEG headers with bounded stdlib work, applies
documented upper-tier token rules per provider family, and wraps
``model.count_tokens`` in ``build_strands_model`` (skipping estimation when
``use_native_token_count`` is ``True`` so provider-reported counts are never
added twice).

Documented provider rules (highest active tier per family):
- Anthropic/Claude (https://platform.claude.com/docs/en/build-with-claude/vision,
  https://platform.claude.com/docs/en/build-with-claude/pdf-support):
  Fit long edge to 2,576 px, ``ceil(w/28) * ceil(h/28)``, cap 4,784 (Claude 4.7+);
  PDF 4,600 tokens/page (up to 1,568 image + 1,500-3,000 text tokens).
- OpenAI/xAI (https://developers.openai.com/api/docs/guides/images-vision,
  https://developers.openai.com/api/docs/guides/pdf-files):
  ``max(tile_tokens, patch_tokens)`` for GPT-4o/4.1 tiles and GPT-5.2..GPT-6+
  32x32 patches * 1.2 up to 30,000 patches (detail="auto"/omitted; legacy
  mini/nano higher multipliers at 1,536 patches not special-cased); PDF 2,500/page.
- Google Gemini (https://ai.google.dev/gemini-api/docs/image-understanding,
  https://ai.google.dev/gemini-api/docs/document-processing):
  ``max(1120, tile_tokens)`` for Gemini 3/4 default (1,120) and 2.x 768 px tiles
  (258 for <=384x384, else ``ceil(w/768)*ceil(h/768)*258``); PDF 1,120/page
  (high-res upper value; default medium is 560).
"""

from __future__ import annotations

import functools
import inspect
import math
import re
import struct
from collections.abc import Mapping, Sequence
from typing import Any, Optional

_MEDIA_COUNT_MARKER = "__ua_media_token_counter__"
_MAX_IMAGE_DIMENSION = 100_000
_MAX_JPEG_SEGMENTS = 256
_MAX_JPEG_FILL_BYTES = 64
# SOF markers carrying height/width (excludes DHT=0xC4, JPG=0xC8, DAC=0xCC).
_JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_UNREADABLE_IMAGE_TOKENS = {"anthropic": 4784, "openai": 4916, "gemini": 2322, "unknown": 4916}
_PDF_TOKENS_PER_PAGE = {"anthropic": 4600, "openai": 2500, "gemini": 1120, "unknown": 4600}

# Fallback for PDF 1.5+ files whose page tree lives in compressed /ObjStm streams.
PDF_FALLBACK_BYTES_PER_PAGE = 32_768
PDF_FALLBACK_MAX_PAGES = 500
_PDF_HEAD_SCAN_BYTES = 256 * 1024
_PDF_TAIL_SCAN_BYTES = 64 * 1024
_PDF_MAX_DECLARED_PAGES = 10_000

_PDF_PAGES_TYPE_RE = re.compile(rb"/Type\s*/Pages(?![A-Za-z0-9_])")
_PDF_PAGE_TYPE_RE = re.compile(rb"/Type\s*/Page(?![sA-Za-z0-9_])")
_PDF_COUNT_RE = re.compile(rb"/Count\s+(\d+)")
_TEXT_DOCUMENT_FORMATS = frozenset({"txt", "md", "csv", "html"})
_OPENAI_MODEL_ID_RE = re.compile(r"(?:^|[/:.])(?:gpt-|chatgpt|o[1-9](?:$|[-.])|grok|openai|xai)")
_PROVIDER_TO_FAMILY = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openai-codex": "openai",
    "xai": "openai",
    "xai-oauth": "openai",
    "gemini": "gemini",
    "google": "gemini",
}
_MODEL_CLASS_TO_FAMILY = {
    "AnthropicModel": "anthropic",
    "GeminiModel": "gemini",
    "OpenAIModel": "openai",
    "OpenAIResponsesModel": "openai",
    "OpenAIReasoningResponsesModel": "openai",
}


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
            raw_w, raw_h = struct.unpack("<HH", data[26:30])
            return _validated_dimensions(raw_w & 0x3FFF, raw_h & 0x3FFF)
        if chunk == b"VP8L" and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            return _validated_dimensions((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        if chunk == b"VP8X":
            return _validated_dimensions(
                int.from_bytes(data[24:27], "little") + 1,
                int.from_bytes(data[27:30], "little") + 1,
            )
        return None
    if data[:2] == b"\xff\xd8":
        return _parse_jpeg_dimensions(data)
    return None


def _parse_jpeg_dimensions(data: bytes | bytearray) -> Optional[tuple[int, int]]:
    """Walk JPEG segments by length (bounded by segment count, not a byte prefix)."""
    length, offset, segments = len(data), 2, 0
    while offset < length and segments < _MAX_JPEG_SEGMENTS:
        if data[offset] != 0xFF:
            return None
        fill = 0
        while offset < length and data[offset] == 0xFF:
            offset += 1
            fill += 1
            if fill > _MAX_JPEG_FILL_BYTES:
                return None
        if offset >= length:
            return None
        marker = data[offset]
        offset += 1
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
        offset += seg_len
        segments += 1
    return None


def detect_provider_family(
    model: Any = None,
    *,
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
) -> str:
    """Return one of ``'anthropic'``, ``'openai'``, ``'gemini'``, or ``'unknown'``."""
    resolved_id = str(model_id or "").strip()
    if not resolved_id and model is not None:
        config = getattr(model, "config", None)
        if isinstance(config, Mapping):
            resolved_id = str(config.get("model_id") or "").strip()
        if not resolved_id:
            resolved_id = str(getattr(model, "model_id", "") or "").strip()

    normalized_provider = str(provider or "").strip().lower()
    if normalized_provider:
        return _PROVIDER_TO_FAMILY.get(normalized_provider) or _family_from_model_id(resolved_id)
    if model is not None and (by_cls := _MODEL_CLASS_TO_FAMILY.get(type(model).__name__)):
        return by_cls
    return _family_from_model_id(resolved_id)


def _family_from_model_id(model_id: str) -> str:
    lowered = str(model_id or "").strip().lower()
    if not lowered:
        return "unknown"
    if "claude" in lowered or "anthropic" in lowered:
        return "anthropic"
    if "gemini" in lowered or lowered.startswith("google/"):
        return "gemini"
    return "openai" if _OPENAI_MODEL_ID_RE.search(lowered) else "unknown"


def _anthropic_image_tokens(width: int, height: int) -> int:
    long_edge = max(width, height)
    if long_edge > 2576:
        scale = 2576 / long_edge
        width, height = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    return min(4784, max(1, math.ceil(width / 28) * math.ceil(height / 28)))


def _openai_image_tokens(width: int, height: int) -> int:
    tile_w, tile_h = float(width), float(height)
    if max(tile_w, tile_h) > 2048.0:
        scale = 2048.0 / max(tile_w, tile_h)
        tile_w, tile_h = tile_w * scale, tile_h * scale
    if min(tile_w, tile_h) > 768.0:
        scale = 768.0 / min(tile_w, tile_h)
        tile_w, tile_h = tile_w * scale, tile_h * scale
    tile_tokens = 85 + 170 * math.ceil(tile_w / 512.0) * math.ceil(tile_h / 512.0)
    patches = min(30_000, math.ceil(width / 32) * math.ceil(height / 32))
    return max(tile_tokens, math.ceil(patches * 1.2))


def _gemini_image_tokens(width: int, height: int) -> int:
    tile_tokens = 258 if (width <= 384 and height <= 384) else math.ceil(width / 768) * math.ceil(height / 768) * 258
    return max(1120, tile_tokens)


def estimate_image_tokens(dimensions: Optional[tuple[int, int]], *, family: str = "unknown") -> int:
    """Estimate image input tokens for ``dimensions`` under ``family``."""
    if dimensions is None:
        return _UNREADABLE_IMAGE_TOKENS.get(family, _UNREADABLE_IMAGE_TOKENS["unknown"])
    width, height = dimensions
    if family == "anthropic":
        return _anthropic_image_tokens(width, height)
    if family == "openai":
        return _openai_image_tokens(width, height)
    if family == "gemini":
        return _gemini_image_tokens(width, height)
    return max(
        _anthropic_image_tokens(width, height),
        _openai_image_tokens(width, height),
        _gemini_image_tokens(width, height),
    )


def _top_level_pdf_dict_slice(sample: bytes, match_start: int, match_end: int) -> Optional[bytes]:
    """Return top-level bytes of the PDF ``<< ... >>`` dictionary enclosing ``match_start``."""
    depth, dict_start, pos = 0, None, match_start - 1
    min_pos = max(0, match_start - 2048)
    while pos >= min_pos:
        two = sample[pos - 1 : pos + 1] if pos >= 1 else b""
        if two == b">>":
            depth += 1
            pos -= 2
        elif two == b"<<":
            if depth == 0:
                dict_start = pos - 1
                break
            depth -= 1
            pos -= 2
        else:
            pos -= 1
    if dict_start is None:
        return None

    parts: list[bytes] = []
    depth, seg_start, pos = 0, dict_start + 2, dict_start + 2
    max_pos = min(len(sample), match_end + 4096)
    while pos < max_pos:
        two = sample[pos : pos + 2]
        if two == b"<<":
            if depth == 0:
                parts.append(sample[seg_start:pos])
            depth += 1
            pos += 2
        elif two == b">>":
            if depth == 0:
                parts.append(sample[seg_start:pos])
                return b" ".join(parts)
            depth -= 1
            pos += 2
            if depth == 0:
                seg_start = pos
        else:
            pos += 1
    return None


def estimate_pdf_page_count(data: Any) -> int:
    """Estimate PDF page count from ``/Type /Pages /Count``, ``/Type /Page``, or byte length."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        return 1
    total_len = len(data)
    if total_len <= _PDF_HEAD_SCAN_BYTES + _PDF_TAIL_SCAN_BYTES:
        sample = bytes(data)
    else:
        sample = bytes(data[:_PDF_HEAD_SCAN_BYTES]) + b"\n" + bytes(data[-_PDF_TAIL_SCAN_BYTES:])

    best = 0
    for idx, match in enumerate(_PDF_PAGES_TYPE_RE.finditer(sample)):
        if idx >= 256:
            break
        dict_body = _top_level_pdf_dict_slice(sample, match.start(), match.end())
        if dict_body and (found := _PDF_COUNT_RE.search(dict_body)):
            best = max(best, min(_PDF_MAX_DECLARED_PAGES, int(found.group(1))))
    if best > 0:
        return best
    if page_matches := _PDF_PAGE_TYPE_RE.findall(sample):
        return min(_PDF_MAX_DECLARED_PAGES, len(page_matches))
    return max(1, min(PDF_FALLBACK_MAX_PAGES, math.ceil(total_len / PDF_FALLBACK_BYTES_PER_PAGE)))


def estimate_document_tokens(document_block: Mapping[str, Any], *, family: str = "unknown") -> int:
    """Estimate input tokens for a Strands ``document`` content block."""
    doc_format = str(document_block.get("format") or "").strip().lower()
    source = document_block.get("source")
    raw_bytes = source.get("bytes") if isinstance(source, Mapping) else None
    if doc_format in _TEXT_DOCUMENT_FORMATS:
        return max(1, math.ceil(len(raw_bytes) / 4)) if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes else 0
    if doc_format == "pdf":
        return estimate_pdf_page_count(raw_bytes) * _PDF_TOKENS_PER_PAGE.get(
            family, _PDF_TOKENS_PER_PAGE["unknown"]
        )
    return 0


def _block_media_tokens(block: Any, *, family: str) -> int:
    if not isinstance(block, Mapping):
        return 0
    total = 0
    if isinstance(image := block.get("image"), Mapping):
        source = image.get("source")
        raw = source.get("bytes") if isinstance(source, Mapping) else None
        total += estimate_image_tokens(parse_image_dimensions(raw), family=family)
    if isinstance(document := block.get("document"), Mapping):
        total += estimate_document_tokens(document, family=family)
    if isinstance(tool_result := block.get("toolResult"), Mapping):
        nested = tool_result.get("content")
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray)):
            total += sum(_block_media_tokens(item, family=family) for item in nested)
    return total


def estimate_messages_media_tokens(
    messages: Any,
    *,
    model: Any = None,
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
) -> int:
    """Return total estimated tokens for all image and document blocks in ``messages``."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        return 0
    family = detect_provider_family(model, provider=provider, model_id=model_id)
    total = 0
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            total += sum(_block_media_tokens(block, family=family) for block in content)
    return total


def _add_media_tokens_if_needed(model: Any, messages: Any, base_tokens: Any) -> int:
    total = max(0, int(base_tokens or 0))
    config = getattr(model, "config", None)
    if isinstance(config, Mapping) and config.get("use_native_token_count") is True:
        return total
    return total + estimate_messages_media_tokens(messages, model=model)


def install_media_token_counting(model: Any) -> Any:
    """Wrap ``model.count_tokens`` on one Strands model instance to count media blocks."""
    original = getattr(model, "count_tokens", None) if model is not None else None
    if not callable(original) or getattr(original, _MEDIA_COUNT_MARKER, False):
        return model
    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def count_tokens(*args: Any, **kwargs: Any) -> int:
            messages = args[0] if args else kwargs.get("messages")
            return _add_media_tokens_if_needed(model, messages, await original(*args, **kwargs))

    else:

        @functools.wraps(original)
        def count_tokens(*args: Any, **kwargs: Any) -> Any:
            messages = args[0] if args else kwargs.get("messages")
            result = original(*args, **kwargs)
            if inspect.isawaitable(result):

                async def _await_and_add() -> int:
                    return _add_media_tokens_if_needed(model, messages, await result)

                return _await_and_add()
            return _add_media_tokens_if_needed(model, messages, result)

    setattr(count_tokens, _MEDIA_COUNT_MARKER, True)
    model.count_tokens = count_tokens
    return model


def rebind_media_token_counting(model: Any) -> Any:
    """Rebind the media token counter onto a shallow-cloned Strands model."""
    if model is None:
        return model
    existing = model.__dict__.get("count_tokens")
    if existing is None or not getattr(existing, _MEDIA_COUNT_MARKER, False):
        return model
    del model.__dict__["count_tokens"]
    return install_media_token_counting(model)
