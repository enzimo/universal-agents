"""Media token estimation, provider rules, and batched context-image replacement.

Strands' heuristic ``Model.count_tokens`` skips image and document blocks. This
module parses PNG, GIF, WebP, and JPEG headers and PDF page trees with bounded
stdlib work, applies documented upper-tier token rules per provider family,
wraps ``model.count_tokens`` in ``build_strands_model`` (skipping when
``use_native_token_count`` is ``True``), and replaces older already-seen
tool-result images in batches with reloadable text references.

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
import json
import math
import re
import struct
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from access_catalog.tool_use_unwrap import unwrap_tool_use

_MEDIA_COUNT_MARKER = "__ua_media_token_counter__"
_MAX_IMAGE_DIMENSION = 100_000
_MAX_JPEG_SEGMENTS, _MAX_JPEG_FILL_BYTES = 256, 64
# SOF markers carrying height/width (excludes DHT=0xC4, JPG=0xC8, DAC=0xCC).
_JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_UNREADABLE_IMAGE_TOKENS = {"anthropic": 4784, "openai": 4916, "gemini": 2322, "unknown": 4916}
_PDF_TOKENS_PER_PAGE = {"anthropic": 4600, "openai": 2500, "gemini": 1120, "unknown": 4600}

# Small fixed fallback when neither plain PDF objects nor inflated /ObjStm
# streams yield a page tree (encrypted or damaged files); avoids byte-length
# overestimates on large multi-megabyte scans while slightly overestimating short docs.
PDF_UNREADABLE_FALLBACK_PAGES = 4
_PDF_MAX_DECLARED_PAGES, _PDF_MAX_DICT_SCAN_BYTES, _PDF_MAX_PAGES_MATCHES = 10_000, 65_536, 1024
_PDF_MAX_OBJSTM_STREAMS = 128
_PDF_MAX_OBJSTM_RAW_BYTES = 2 * 1024 * 1024
_PDF_MAX_OBJSTM_STREAM_OUT = 256 * 1024
_PDF_MAX_OBJSTM_TOTAL_OUT = 2 * 1024 * 1024

_PDF_PAGES_TYPE_RE = re.compile(rb"/Type\s*/Pages(?![A-Za-z0-9_])")
_PDF_PAGE_TYPE_RE = re.compile(rb"/Type\s*/Page(?![sA-Za-z0-9_])")
_PDF_OBJSTM_RE = re.compile(rb"/Type\s*/ObjStm(?![A-Za-z0-9_])")
_PDF_COUNT_RE = re.compile(rb"/Count\s+(\d+)")
_PDF_LENGTH_RE = re.compile(rb"/Length\s+(\d+)(?!\s+\d+\s+R)")
_PDF_STREAM_START_RE = re.compile(rb"\s*stream(?:\r\n|\n|\r)")
_PDF_NESTED_DICT_RE = re.compile(rb"<<(?:(?!<<|>>).)*>>", re.DOTALL)
_TEXT_DOCUMENT_FORMATS = frozenset({"txt", "md", "csv", "html"})
_KNOWN_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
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


def _pdf_dict_bounds(data: bytes, start: int, end: int) -> Optional[tuple[bytes, int]]:
    """Return ``(top_level_bytes, close_end_pos)`` for the PDF ``<< ... >>`` enclosing ``start``."""
    min_pos, pos, depth = max(0, start - _PDF_MAX_DICT_SCAN_BYTES), start, 0
    while (prev_open := data.rfind(b"<<", min_pos, pos)) >= 0:
        prev_close = data.rfind(b">>", min_pos, pos)
        if prev_close > prev_open:
            depth, pos = depth + 1, prev_close
        elif depth == 0:
            break
        else:
            depth, pos = depth - 1, prev_open
    else:
        return None
    depth, pos, limit = 1, prev_open + 2, min(len(data), end + _PDF_MAX_DICT_SCAN_BYTES)
    while depth > 0 and pos < limit:
        nxt_open, nxt_close = data.find(b"<<", pos, limit), data.find(b">>", pos, limit)
        if nxt_close < 0:
            return None
        depth, pos = (depth + 1, nxt_open + 2) if 0 <= nxt_open < nxt_close else (depth - 1, nxt_close + 2)
    if depth != 0:
        return None
    body = data[prev_open + 2 : pos - 2]
    for _ in range(4):
        if (stripped := _PDF_NESTED_DICT_RE.sub(b" ", body)) == body:
            break
        body = stripped
    return body, pos


def _max_pages_count(data: bytes) -> int:
    best = 0
    for idx, match in enumerate(_PDF_PAGES_TYPE_RE.finditer(data)):
        if idx >= _PDF_MAX_PAGES_MATCHES:
            break
        if (bounds := _pdf_dict_bounds(data, match.start(), match.end())) and (m := _PDF_COUNT_RE.search(bounds[0])):
            best = max(best, min(_PDF_MAX_DECLARED_PAGES, int(m.group(1))))
    return best


def _iter_inflated_objstm(data: bytes) -> Iterator[bytes]:
    remaining = _PDF_MAX_OBJSTM_TOTAL_OUT
    for idx, match in enumerate(_PDF_OBJSTM_RE.finditer(data)):
        if idx >= _PDF_MAX_OBJSTM_STREAMS or remaining <= 0:
            break
        bounds = _pdf_dict_bounds(data, match.start(), match.end())
        if not bounds or (s_match := _PDF_STREAM_START_RE.match(data, bounds[1])) is None:
            continue
        dict_body, start = bounds[0], s_match.end()
        raw: Optional[bytes] = None
        if (lm := _PDF_LENGTH_RE.search(dict_body)) is not None:
            declared = int(lm.group(1))
            if 0 < declared <= _PDF_MAX_OBJSTM_RAW_BYTES and start + declared <= len(data):
                raw = data[start : start + declared]
        if raw is None:
            end_pos = data.find(b"endstream", start, min(len(data), start + _PDF_MAX_OBJSTM_RAW_BYTES))
            if end_pos <= start:
                continue
            raw = data[start:end_pos]
        max_out = min(remaining, _PDF_MAX_OBJSTM_STREAM_OUT)
        if b"/Filter" in dict_body:
            if b"/FlateDecode" not in dict_body:
                continue
            dec = zlib.decompressobj()
            try:
                out = dec.decompress(raw, max_out)
                if not dec.unconsumed_tail and len(out) < max_out:
                    out += dec.flush(max_out - len(out))
            except zlib.error:
                continue
            remaining -= len(out)
            if dec.unconsumed_tail:
                continue
        else:
            out = raw[:max_out]
            remaining -= len(out)
        if out:
            yield out


def estimate_pdf_page_count(data: Any) -> int:
    """Estimate PDF page count from plain and inflated ``/ObjStm`` page trees, with a fixed fallback."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        return 1
    buf = bytes(data)
    best, inflated = _max_pages_count(buf), []
    if b"/ObjStm" in buf:
        for chunk in _iter_inflated_objstm(buf):
            inflated.append(chunk)
            best = max(best, _max_pages_count(chunk))
    if best > 0:
        return best
    page_count = len(_PDF_PAGE_TYPE_RE.findall(buf)) + sum(len(_PDF_PAGE_TYPE_RE.findall(c)) for c in inflated)
    return min(_PDF_MAX_DECLARED_PAGES, page_count) if page_count > 0 else PDF_UNREADABLE_FALLBACK_PAGES


def estimate_document_tokens(document_block: Mapping[str, Any], *, family: str = "unknown") -> int:
    """Estimate input tokens for a Strands ``document`` content block."""
    doc_format = str(document_block.get("format") or "").strip().lower()
    raw = document_block.get("source", {}).get("bytes") if isinstance(document_block.get("source"), Mapping) else None
    if doc_format in _TEXT_DOCUMENT_FORMATS:
        return max(1, math.ceil(len(raw) / 4)) if isinstance(raw, (bytes, bytearray)) and raw else 0
    if doc_format == "pdf":
        return estimate_pdf_page_count(raw) * _PDF_TOKENS_PER_PAGE.get(family, _PDF_TOKENS_PER_PAGE["unknown"])
    return 0


def _block_media_tokens(block: Any, *, family: str) -> int:
    if not isinstance(block, Mapping):
        return 0
    total = 0
    if isinstance(image := block.get("image"), Mapping):
        raw = image.get("source", {}).get("bytes") if isinstance(image.get("source"), Mapping) else None
        total += estimate_image_tokens(parse_image_dimensions(raw), family=family)
    if isinstance(document := block.get("document"), Mapping):
        total += estimate_document_tokens(document, family=family)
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


def _clean_text(value: Any) -> str:
    return _CONTROL_CHARS_RE.sub("", value).strip() if isinstance(value, str) else ""


def _tool_uses_by_id(messages: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, Mapping[str, Any]]]:
    found: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for message in messages:
        for block in (message.get("content") if isinstance(message, Mapping) else None) or ():
            tu = block.get("toolUse") if isinstance(block, Mapping) else None
            if isinstance(tu, Mapping) and (tid := _clean_text(tu.get("toolUseId"))):
                unwrapped = unwrap_tool_use(tu)
                inputs = unwrapped.inputs if isinstance(unwrapped.inputs, Mapping) else {}
                found[tid] = (_clean_text(unwrapped.name or tu.get("name")), inputs)
    return found


def _image_replacement_text(
    tool_result: Mapping[str, Any],
    image_block: Mapping[str, Any],
    tool_uses: Mapping[str, tuple[str, Mapping[str, Any]]],
) -> str:
    attachment_id = filename = path = content_type = ""
    for sibling in tool_result.get("content") or ():
        if isinstance(sibling, Mapping) and isinstance(sibling.get("text"), str):
            try:
                parsed = json.loads(sibling["text"])
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, Mapping):
                attachment_id = attachment_id or _clean_text(parsed.get("attachment_id"))
                filename = filename or _clean_text(parsed.get("filename"))
                path = path or _clean_text(parsed.get("path"))
                content_type = content_type or _clean_text(parsed.get("content_type")).lower()
    tool_name, tool_inputs = tool_uses.get(_clean_text(tool_result.get("toolUseId")), ("", {}))
    attachment_id = attachment_id or _clean_text(tool_inputs.get("attachment_id"))
    content_type = content_type or _clean_text(tool_inputs.get("content_type")).lower()
    if attachment_id:
        # Uploads are named by attachment_id and basename only, never by storage path.
        file_part = f" ({Path(filename).name})" if filename else ""
        return (
            f"This image is no longer included in the conversation{file_part}. "
            f"Earlier image omitted to stay within the active image limit (attachment_id={attachment_id}). "
            f"Call load_local_media_for_model_context(attachment_id={json.dumps(attachment_id)}) to load it again."
        )
    if path := (path or _clean_text(tool_inputs.get("path"))):
        extra = (
            f", content_type={json.dumps(content_type)}"
            if Path(path).suffix.lower() not in _KNOWN_IMAGE_SUFFIXES and content_type
            else ""
        )
        return (
            f"This image is no longer included in the conversation. "
            f"Earlier image omitted to stay within the active image limit (path={path}). "
            f"Call load_local_media_for_model_context(path={json.dumps(path)}{extra}) to load it again."
        )
    fmt, source = _clean_text(image_block.get("format")) or "image", tool_name or "the tool"
    return (
        f"This image is no longer included in the conversation. "
        f"Earlier {fmt} image from {source} omitted to stay within the active image limit. "
        f"Re-run {source} if you need to view it again."
    )


def replace_old_context_images(
    messages: Any,
    *,
    max_images: Optional[int],
    model: Any = None,
    force_to_limit: bool = False,
) -> ImageReplacementSummary:
    """Replace oldest already-seen tool-result images in batches, leaving recent and user images intact."""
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
            total_live += int(isinstance(block.get("image"), Mapping))
            if isinstance(tr := block.get("toolResult"), dict) and isinstance(tr.get("content"), list):
                for item_idx, item in enumerate(tr["content"]):
                    if isinstance(item, dict) and isinstance(item.get("image"), Mapping):
                        total_live += 1
                        if msg_idx < last_assistant:
                            eligible.append((tr, item_idx, item))
    if total_live <= (max_images if force_to_limit else max_images + batch_size) or not eligible:
        return ImageReplacementSummary(0, total_live, total_live, max_images, batch_size, 0, 0)
    to_replace = min(len(eligible), total_live - max_images)
    tool_uses, family = _tool_uses_by_id(messages), detect_provider_family(model)
    tokens_freed = bytes_freed = 0
    for tr, item_idx, item in eligible[:to_replace]:
        image_block = item["image"]
        raw = image_block.get("source", {}).get("bytes") if isinstance(image_block.get("source"), Mapping) else None
        bytes_freed += len(raw) if isinstance(raw, (bytes, bytearray)) else 0
        replacement = _image_replacement_text(tr, image_block, tool_uses)
        tokens_freed += max(0, _block_media_tokens(item, family=family) - max(1, math.ceil(len(replacement) / 4)))
        tr["content"][item_idx] = {"text": replacement}
    return ImageReplacementSummary(
        to_replace, total_live - to_replace, total_live, max_images, batch_size, tokens_freed, bytes_freed
    )
