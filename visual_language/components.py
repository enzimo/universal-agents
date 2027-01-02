"""Trusted validation, HTML rendering, and cover SVG generation for shared visual components.

Both ``/knowledge`` and generated sites under ``/docs/sites/`` validate and
render the same 10 content components from ``registry.json``. Every output uses
semantic HTML and structural ``data-vl-*`` attributes only—never ``style``,
``class``, ``id``, inline event handlers, scripts, or external image URLs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import re
from typing import Any

from visual_language.design import load_registry
from visual_language.yaml_subset import (
    YamlSubsetError,
    parse_yaml_subset,
    strip_ascii_whitespace,
)

# Reject ASCII control chars, C1 NEL, non-ASCII whitespace, Unicode line
# separators, BOM, and lone surrogates in URL fields so Python and JS agree
# identically (C18).
_DISALLOWED_URL_CHAR_RE = re.compile(
    r"[\x00-\x1f\x7f\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff\ud800-\udfff]"
)
_SCHEME_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*:)")
_ALLOWED_LINK_SCHEMES = frozenset({"http:", "https:", "mailto:"})
_SAFE_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/]+=*$",
    re.IGNORECASE,
)
_SAFE_BLOB_URL_RE = re.compile(
    r"^blob:(?:https?://[^\s]+|null)/[^\s]+$",
    re.IGNORECASE,
)
_PLAIN_INT_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_EXTERNAL_HTTP_RE = re.compile(r"^https?:", re.IGNORECASE)


class ComponentValidationError(ValueError):
    """Raised when a visual-language component payload is invalid or unsafe."""


def escape_html(value: str) -> str:
    """Deterministic HTML text/attribute escaping identical to the JS renderer."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def is_safe_link_href(raw_href: str) -> bool:
    """Return True when ``raw_href`` uses an allowed link scheme or safe relative path.

    Matches ``knowledge_ui/src/markdown/urls.mjs:isSafeLinkHref`` and
    ``knowledge_base/export_html.py:is_safe_export_url``.
    """
    if not isinstance(raw_href, str):
        return False
    candidate = strip_ascii_whitespace(raw_href)
    if not candidate:
        return False
    max_chars = int(load_registry()["limits"]["link_href_max_chars"])
    if len(candidate) > max_chars or _DISALLOWED_URL_CHAR_RE.search(candidate):
        return False
    if candidate.startswith(("//", "/\\", "\\")):
        return False
    match = _SCHEME_PREFIX_RE.match(candidate)
    if not match:
        return True
    return match.group(1).lower() in _ALLOWED_LINK_SCHEMES


def is_external_http_href(raw_href: str) -> bool:
    """Return True when ``raw_href`` starts with ``http:`` or ``https:``."""
    return isinstance(raw_href, str) and bool(
        _EXTERNAL_HTTP_RE.match(strip_ascii_whitespace(raw_href))
    )


def is_safe_image_src(raw_src: str, *, allow_blob: bool = False) -> bool:
    """Return True when ``raw_src`` is a bounded base64 raster ``data:image/`` URL.

    Matches ``knowledge_ui/src/markdown/urls.mjs:isSafeImageSrc`` (C01):
    accepts only base64 png/jpeg/jpg/gif/webp ``data:`` URLs (plus ``blob:``
    when ``allow_blob=True`` in browser-only callers). Refuses ``http:``,
    ``https:``, relative and protocol-relative paths, SVG data URLs,
    ``javascript:``, control/BOM/non-ASCII-space characters, and values above
    ``image_src_max_chars``.
    """
    if not isinstance(raw_src, str):
        return False
    candidate = strip_ascii_whitespace(raw_src)
    if not candidate:
        return False
    max_chars = int(load_registry()["limits"]["image_src_max_chars"])
    if len(candidate) > max_chars or _DISALLOWED_URL_CHAR_RE.search(candidate):
        return False
    if candidate.startswith(("//", "/\\", "\\")):
        return False
    match = _SCHEME_PREFIX_RE.match(candidate)
    if not match:
        return False
    scheme = match.group(1).lower()
    if scheme == "data:":
        return bool(_SAFE_DATA_IMAGE_RE.match(candidate))
    if allow_blob and scheme == "blob:":
        return bool(_SAFE_BLOB_URL_RE.match(candidate))
    return False


def _validate_string_field(
    value: Any,
    *,
    field_path: str,
    min_length: int = 0,
    max_length: int = 4000,
) -> str:
    if not isinstance(value, str):
        raise ComponentValidationError(f"Field '{field_path}' must be a string.")
    if len(value) > max_length:
        raise ComponentValidationError(
            f"Field '{field_path}' exceeds the maximum length of {max_length} characters."
        )
    cleaned = strip_ascii_whitespace(value)
    if len(cleaned) < min_length:
        raise ComponentValidationError(f"Field '{field_path}' must not be empty.")
    return cleaned


def _validate_enum_field(
    value: Any,
    *,
    field_path: str,
    allowed: list[str],
) -> str:
    if not isinstance(value, str):
        raise ComponentValidationError(
            f"Field '{field_path}' must be one of: {', '.join(allowed)}."
        )
    cleaned = strip_ascii_whitespace(value)
    if cleaned not in allowed:
        raise ComponentValidationError(
            f"Invalid value '{cleaned}' for '{field_path}'. Choose one of: {', '.join(allowed)}."
        )
    return cleaned


def _validate_boolean_field(value: Any, *, field_path: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = strip_ascii_whitespace(value)
        if cleaned == "true":
            return True
        if cleaned == "false":
            return False
    raise ComponentValidationError(f"Field '{field_path}' must be true or false.")


def _validate_integer_field(
    value: Any,
    *,
    field_path: str,
    min_val: int | None,
    max_val: int | None,
) -> int:
    if isinstance(value, bool):
        raise ComponentValidationError(f"Field '{field_path}' must be a whole number.")
    if isinstance(value, int):
        num = value
    elif isinstance(value, str) and _PLAIN_INT_RE.match(strip_ascii_whitespace(value)):
        num = int(strip_ascii_whitespace(value))
    else:
        raise ComponentValidationError(f"Field '{field_path}' must be a whole number.")
    if min_val is not None and num < min_val:
        raise ComponentValidationError(
            f"Field '{field_path}' must be at least {min_val}."
        )
    if max_val is not None and num > max_val:
        raise ComponentValidationError(
            f"Field '{field_path}' must be at most {max_val}."
        )
    return num


def _validate_link_url_field(
    value: Any,
    spec: Mapping[str, Any],
    *,
    field_path: str,
) -> str:
    if not isinstance(value, str):
        raise ComponentValidationError(f"Field '{field_path}' must be a URL string.")
    cleaned = strip_ascii_whitespace(value)
    max_len = int(spec.get("max_length", load_registry()["limits"]["link_href_max_chars"]))
    if len(cleaned) > max_len:
        raise ComponentValidationError(
            f"Field '{field_path}' exceeds the maximum length of {max_len} characters."
        )
    if not is_safe_link_href(cleaned):
        raise ComponentValidationError(
            f"Field '{field_path}' must be a safe http, https, mailto, or relative link."
        )
    return cleaned


def _validate_image_src_field(
    value: Any,
    spec: Mapping[str, Any],
    *,
    field_path: str,
) -> str:
    if not isinstance(value, str):
        raise ComponentValidationError(
            f"Field '{field_path}' must be a base64 raster data:image/ URL."
        )
    cleaned = strip_ascii_whitespace(value)
    max_len = int(spec.get("max_length", load_registry()["limits"]["image_src_max_chars"]))
    if len(cleaned) > max_len:
        raise ComponentValidationError(
            f"Field '{field_path}' exceeds the maximum image size of {max_len} characters."
        )
    if not is_safe_image_src(cleaned, allow_blob=False):
        raise ComponentValidationError(
            f"Field '{field_path}' must be a base64 raster data:image/ URL "
            "(png, jpeg, gif, or webp). External, relative, and SVG image sources are not allowed."
        )
    return cleaned


def _validate_list_field(
    value: Any,
    spec: Mapping[str, Any],
    *,
    field_path: str,
    root_normalized: Mapping[str, Any],
) -> list[Any]:
    if not isinstance(value, list):
        raise ComponentValidationError(f"Field '{field_path}' must be a list.")
    match_of = spec.get("match_length_of")
    if match_of and match_of in root_normalized:
        expected_len = len(root_normalized[match_of])
        if len(value) != expected_len:
            raise ComponentValidationError(
                f"Field '{field_path}' must have {expected_len} value(s) to match '{match_of}'."
            )
    min_items = int(spec.get("min_items", 0))
    max_items = int(spec.get("max_items", 100))
    if len(value) < min_items:
        raise ComponentValidationError(
            f"Field '{field_path}' needs at least {min_items} item(s)."
        )
    if len(value) > max_items:
        raise ComponentValidationError(
            f"Field '{field_path}' allows at most {max_items} items."
        )
    item_type = spec["item_type"]
    if item_type == "string":
        item_min = int(spec.get("item_min_length", 0))
        item_max = int(spec.get("item_max_length", 400))
        return [
            _validate_string_field(
                item,
                field_path=f"{field_path}[{idx}]",
                min_length=item_min,
                max_length=item_max,
            )
            for idx, item in enumerate(value)
        ]
    if item_type == "object":
        item_fields = spec["item_fields"]
        return [
            _validate_object_fields(
                item,
                item_fields,
                context_path=f"{field_path}[{idx}]",
                root_normalized=root_normalized,
            )
            for idx, item in enumerate(value)
        ]
    raise ComponentValidationError(f"Unsupported list item type '{item_type}'.")


def _validate_field_value(
    value: Any,
    spec: Mapping[str, Any],
    *,
    field_path: str,
    root_normalized: Mapping[str, Any],
) -> Any:
    field_type = spec["type"]
    if field_type == "string":
        return _validate_string_field(
            value,
            field_path=field_path,
            min_length=int(spec.get("min_length", 0)),
            max_length=int(spec.get("max_length", 4000)),
        )
    if field_type == "enum":
        return _validate_enum_field(value, field_path=field_path, allowed=list(spec["values"]))
    if field_type == "boolean":
        return _validate_boolean_field(value, field_path=field_path)
    if field_type == "integer":
        return _validate_integer_field(
            value,
            field_path=field_path,
            min_val=spec.get("min"),
            max_val=spec.get("max"),
        )
    if field_type == "link_url":
        return _validate_link_url_field(value, spec, field_path=field_path)
    if field_type == "image_src":
        return _validate_image_src_field(value, spec, field_path=field_path)
    if field_type == "list":
        return _validate_list_field(
            value,
            spec,
            field_path=field_path,
            root_normalized=root_normalized,
        )
    raise ComponentValidationError(f"Unsupported field type '{field_type}'.")


def _resolve_missing_field(
    field_name: str,
    field_spec: Mapping[str, Any],
    *,
    context_path: str,
) -> tuple[bool, Any]:
    if field_spec.get("required"):
        raise ComponentValidationError(
            f"Missing required field '{field_name}' in {context_path}."
        )
    if "default" in field_spec:
        return (True, field_spec["default"])
    return (False, None)


def _validate_object_fields(
    raw: Any,
    fields_schema: Mapping[str, Mapping[str, Any]],
    *,
    context_path: str,
    root_normalized: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ComponentValidationError(f"{context_path} must be a key-value mapping.")
    non_string = [k for k in raw.keys() if not isinstance(k, str)]
    if non_string:
        raise ComponentValidationError(f"Field names in {context_path} must be strings.")
    unknown = [k for k in raw.keys() if k not in fields_schema]
    if unknown:
        allowed = ", ".join(fields_schema.keys())
        raise ComponentValidationError(
            f"Unknown field(s) in {context_path}: {', '.join(unknown)}. Allowed fields: {allowed}."
        )

    normalized: dict[str, Any] = {}
    effective_root = normalized if root_normalized is None else root_normalized
    for field_name, field_spec in fields_schema.items():
        raw_val = raw.get(field_name)
        if field_name not in raw or raw_val is None:
            has_default, default_val = _resolve_missing_field(
                field_name, field_spec, context_path=context_path
            )
            if has_default:
                normalized[field_name] = default_val
            continue
        normalized[field_name] = _validate_field_value(
            raw_val,
            field_spec,
            field_path=f"{context_path}.{field_name}",
            root_normalized=effective_root,
        )
    return normalized


def validate_component(kind: str, data: Any) -> dict[str, Any]:
    """Validate and normalize ``data`` for visual-language component ``kind``."""
    registry = load_registry()
    components = registry["components"]
    if not isinstance(kind, str) or kind not in components:
        allowed = ", ".join(sorted(components.keys()))
        raise ComponentValidationError(
            f"Unknown component '{kind}'. Choose one of: {allowed}."
        )
    schema = components[kind]
    return _validate_object_fields(
        data,
        schema["fields"],
        context_path=kind,
    )


def parse_component_yaml(kind: str, raw_yaml: str) -> dict[str, Any]:
    """Parse a fenced ``ua-<kind>`` YAML body under the pinned subset and validate it."""
    registry = load_registry()
    components = registry["components"]
    if not isinstance(kind, str) or kind not in components:
        allowed = ", ".join(sorted(components.keys()))
        raise ComponentValidationError(
            f"Unknown component '{kind}'. Choose one of: {allowed}."
        )
    limits = registry["limits"]
    try:
        parsed = parse_yaml_subset(
            raw_yaml,
            max_bytes=int(limits["component_max_bytes"]),
            max_depth=int(limits["yaml_max_depth"]),
            max_nodes=int(limits["yaml_max_nodes"]),
            require_mapping=True,
            allow_leading_bom=True,
        )
    except YamlSubsetError as exc:
        raise ComponentValidationError(f"Invalid {kind} block: {exc}") from exc
    return validate_component(kind, parsed)


_CALLOUT_TONE_LABELS: dict[str, str] = {
    "note": "Note",
    "info": "Info",
    "tip": "Tip",
    "warning": "Warning",
    "caution": "Caution",
}


def _render_callout(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    tone_raw = str(data["tone"])
    tone = escape_html(tone_raw)
    tone_label = escape_html(_CALLOUT_TONE_LABELS.get(tone_raw, tone_raw.capitalize()))
    if data.get("title"):
        title_html = (
            f'<p data-vl-part="title">'
            f'<span data-vl-part="tone">{tone_label}: </span>'
            f'<strong>{escape_html(data["title"])}</strong>'
            f"</p>"
        )
    else:
        title_html = (
            f'<p data-vl-part="title"><span data-vl-part="tone">{tone_label}</span></p>'
        )
    body_html = f'<p data-vl-part="body">{escape_html(data["body"])}</p>'
    return f'<aside data-vl-component="callout" data-vl-tone="{tone}" role="note">{title_html}{body_html}</aside>'


_INFOBOX_STATUS_LABELS: dict[str, str] = {
    "current": "Current",
    "draft": "Draft",
    "warning": "Warning",
    "archived": "Archived",
}
_TIMELINE_STATUS_LABELS: dict[str, str] = {
    "done": "Done",
    "current": "Current",
    "upcoming": "Upcoming",
}


def _render_infobox(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    rows_parts: list[str] = []
    for row in data["rows"]:
        status = row.get("status")
        status_attr = f' data-vl-status="{escape_html(status)}"' if status else ""
        status_html = (
            f' <span data-vl-part="status">{escape_html(_INFOBOX_STATUS_LABELS.get(status, status))}</span>'
            if status
            else ""
        )
        rows_parts.append(
            f'<dt data-vl-part="label">{escape_html(row["label"])}</dt>'
            f'<dd data-vl-part="value"{status_attr}>{escape_html(row["value"])}{status_html}</dd>'
        )
    return (
        f'<aside data-vl-component="infobox">'
        f'<p data-vl-part="title">{escape_html(data["title"])}</p>'
        f'<dl data-vl-part="rows">{"".join(rows_parts)}</dl>'
        f"</aside>"
    )


def _render_figure(data: Mapping[str, Any], *, offline: bool = False) -> str:
    alt = escape_html(data["alt"])
    caption_html = (
        f'<figcaption data-vl-part="caption">{escape_html(data["caption"])}</figcaption>'
        if data.get("caption")
        else ""
    )
    if offline:
        return (
            f'<figure data-vl-component="figure" data-vl-offline="true">'
            f'<p data-vl-part="placeholder">Image: {alt}</p>'
            f"{caption_html}"
            f"</figure>"
        )
    src = escape_html(data["src"])
    return (
        f'<figure data-vl-component="figure">'
        f'<img src="{src}" alt="{alt}" data-vl-part="image">'
        f"{caption_html}"
        f"</figure>"
    )


def _render_pullquote(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    footer_parts: list[str] = []
    if data.get("attribution"):
        footer_parts.append(
            f'<strong data-vl-part="author">{escape_html(data["attribution"])}</strong>'
        )
    if data.get("role"):
        footer_parts.append(f'<span data-vl-part="role">{escape_html(data["role"])}</span>')
    footer_html = (
        f'<footer data-vl-part="attribution">{"".join(footer_parts)}</footer>'
        if footer_parts
        else ""
    )
    return (
        f'<blockquote data-vl-component="pullquote">'
        f'<p data-vl-part="quote">{escape_html(data["quote"])}</p>'
        f"{footer_html}"
        f"</blockquote>"
    )


def _render_stats(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    cols_attr = f' data-vl-cols="{data["columns"]}"' if data.get("columns") else ""
    parts: list[str] = []
    for item in data["items"]:
        trend_attr = (
            f' data-vl-trend="{escape_html(item["trend"])}"'
            if item.get("trend")
            else ""
        )
        detail_html = (
            f'<span data-vl-part="detail">{escape_html(item["detail"])}</span>'
            if item.get("detail")
            else ""
        )
        parts.append(
            f'<div data-vl-part="item"{trend_attr}>'
            f'<span data-vl-part="label">{escape_html(item["label"])}</span>'
            f'<strong data-vl-part="value">{escape_html(item["value"])}</strong>'
            f"{detail_html}"
            f"</div>"
        )
    return f'<div data-vl-component="stats"{cols_attr}>{"".join(parts)}</div>'


def _render_cards(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    cols_attr = f' data-vl-cols="{data["columns"]}"' if data.get("columns") else ""
    parts: list[str] = []
    for item in data["items"]:
        eyebrow_html = (
            f'<span data-vl-part="eyebrow">{escape_html(item["eyebrow"])}</span>'
            if item.get("eyebrow")
            else ""
        )
        link_html = ""
        if item.get("href"):
            href = item["href"]
            rel_attr = ' rel="noopener noreferrer"' if is_external_http_href(href) else ""
            label = item.get("link_label") or href
            link_html = (
                f'<p data-vl-part="link">'
                f'<a href="{escape_html(href)}"{rel_attr}>{escape_html(label)}</a>'
                f"</p>"
            )
        parts.append(
            f'<section data-vl-part="card">'
            f"{eyebrow_html}"
            f'<p data-vl-part="title">{escape_html(item["title"])}</p>'
            f'<p data-vl-part="body">{escape_html(item["body"])}</p>'
            f"{link_html}"
            f"</section>"
        )
    return f'<div data-vl-component="cards"{cols_attr}>{"".join(parts)}</div>'


def _render_steps(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    title_html = (
        f'<p data-vl-part="title">{escape_html(data["title"])}</p>'
        if data.get("title")
        else ""
    )
    parts: list[str] = []
    for item in data["items"]:
        detail_html = (
            f'<p data-vl-part="step-detail">{escape_html(item["detail"])}</p>'
            if item.get("detail")
            else ""
        )
        parts.append(
            f'<li data-vl-part="step">'
            f'<strong data-vl-part="step-title">{escape_html(item["title"])}</strong>'
            f'<p data-vl-part="step-body">{escape_html(item["body"])}</p>'
            f"{detail_html}"
            f"</li>"
        )
    return f'<section data-vl-component="steps">{title_html}<ol data-vl-part="list">{"".join(parts)}</ol></section>'


def _render_timeline(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    title_html = (
        f'<p data-vl-part="title">{escape_html(data["title"])}</p>'
        if data.get("title")
        else ""
    )
    parts: list[str] = []
    for item in data["items"]:
        status = item.get("status")
        status_attr = f' data-vl-status="{escape_html(status)}"' if status else ""
        status_html = (
            f' <span data-vl-part="status">{escape_html(_TIMELINE_STATUS_LABELS.get(status, status))}</span>'
            if status
            else ""
        )
        body_html = (
            f'<p data-vl-part="entry-body">{escape_html(item["body"])}</p>'
            if item.get("body")
            else ""
        )
        parts.append(
            f'<li data-vl-part="entry"{status_attr}>'
            f'<time data-vl-part="date">{escape_html(item["date"])}</time>{status_html}'
            f'<strong data-vl-part="entry-title">{escape_html(item["title"])}</strong>'
            f"{body_html}"
            f"</li>"
        )
    return f'<section data-vl-component="timeline">{title_html}<ol data-vl-part="list">{"".join(parts)}</ol></section>'


def _render_comparison(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    caption_html = (
        f'<caption data-vl-part="caption">{escape_html(data["caption"])}</caption>'
        if data.get("caption")
        else ""
    )
    col_ths = "".join(
        f'<th scope="col" data-vl-part="column">{escape_html(col)}</th>'
        for col in data["columns"]
    )
    row_parts: list[str] = []
    for row in data["rows"]:
        cells = "".join(
            f'<td data-vl-part="cell">{escape_html(cell)}</td>'
            for cell in row["values"]
        )
        row_parts.append(
            f'<tr><th scope="row" data-vl-part="row-label">{escape_html(row["label"])}</th>{cells}</tr>'
        )
    return (
        f'<div data-vl-component="comparison">'
        f'<table data-vl-part="table">{caption_html}'
        f'<thead><tr><td data-vl-part="corner"></td>{col_ths}</tr></thead>'
        f'<tbody>{"".join(row_parts)}</tbody>'
        f"</table>"
        f"</div>"
    )


def _render_checklist(data: Mapping[str, Any], *, offline: bool = False) -> str:
    del offline
    title_html = (
        f'<p data-vl-part="title">{escape_html(data["title"])}</p>'
        if data.get("title")
        else ""
    )
    parts: list[str] = []
    for item in data["items"]:
        checked = bool(item.get("checked"))
        checked_str = "true" if checked else "false"
        mark = "✓" if checked else "☐"
        state_label = "Done: " if checked else "Not done: "
        note_html = (
            f'<span data-vl-part="note"><span data-vl-part="note-sep"> — </span>{escape_html(item["note"])}</span>'
            if item.get("note")
            else ""
        )
        parts.append(
            f'<li data-vl-part="item" data-vl-checked="{checked_str}">'
            f'<span data-vl-part="box">'
            f'<span data-vl-part="mark" aria-hidden="true">{mark}</span>'
            f'<span data-vl-part="state">{state_label}</span>'
            f"</span>"
            f' <span data-vl-part="text">{escape_html(item["text"])}</span>'
            f"{note_html}"
            f"</li>"
        )
    return f'<section data-vl-component="checklist">{title_html}<ul data-vl-part="list">{"".join(parts)}</ul></section>'


_COMPONENT_RENDERERS: dict[str, Callable[..., str]] = {
    "callout": _render_callout,
    "infobox": _render_infobox,
    "figure": _render_figure,
    "pullquote": _render_pullquote,
    "stats": _render_stats,
    "cards": _render_cards,
    "steps": _render_steps,
    "timeline": _render_timeline,
    "comparison": _render_comparison,
    "checklist": _render_checklist,
}


def render_component_html(kind: str, data: Any, *, offline: bool = False) -> str:
    """Validate ``data`` and render semantic, escaped HTML for component ``kind``."""
    normalized = validate_component(kind, data)
    renderer = _COMPONENT_RENDERERS.get(kind)
    if renderer is None:
        raise ComponentValidationError(f"Unsupported component '{kind}'.")
    return renderer(normalized, offline=offline)


# ---------------------------------------------------------------------------
# Deterministic seeded cover SVG generator (matches src.html line 1040)
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _first_utf16_unit(ch: str) -> int:
    code = ord(ch)
    if code <= 0xFFFF:
        return code
    return 0xD800 + ((code - 0x10000) >> 10)


def _mulberry32(seed: str) -> Callable[[], float]:
    """Deterministic Mulberry32 PRNG matching the demo's ``rng(seed)`` identically (C20)."""
    a = 0
    for ch in str(seed):
        a = (a * 31 + _first_utf16_unit(ch)) & 0xFFFFFFFF

    def _next() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        product = ((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF
        t = (((t + product) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def _hex_to_hsl(hex_color: str) -> tuple[float, float, float]:
    r = int(hex_color[1:3], 16) / 255.0
    g = int(hex_color[3:5], 16) / 255.0
    b = int(hex_color[5:7], 16) / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    hue = 0.0
    sat = 0.0
    lightness = (mx + mn) / 2.0
    if mx != mn:
        delta = mx - mn
        sat = delta / (2.0 - mx - mn) if lightness > 0.5 else delta / (mx + mn)
        if mx == r:
            hue = (g - b) / delta + (6.0 if g < b else 0.0)
        elif mx == g:
            hue = (b - r) / delta + 2.0
        else:
            hue = (r - g) / delta + 4.0
        hue *= 60.0
    return (hue, sat * 100.0, lightness * 100.0)


def _facet_grid_points(
    w: int,
    h: int,
    cols: int,
    rows: int,
    rand: Callable[[], float],
) -> list[list[tuple[float, float]]]:
    cw, rh = w / cols, h / rows
    pts: list[list[tuple[float, float]]] = []
    for y in range(rows + 1):
        row_pts: list[tuple[float, float]] = []
        for x in range(cols + 1):
            edge = x in (0, cols) or y in (0, rows)
            px = x * cw + (0.0 if edge else (rand() - 0.5) * cw * 0.8)
            py = y * rh + (0.0 if edge else (rand() - 0.5) * rh * 0.8)
            row_pts.append((px, py))
        pts.append(row_pts)
    return pts


def _facet_triangle_svg(
    tri: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    *,
    w: int,
    h: int,
    hsl: tuple[float, float, float],
    dark: bool,
    rand: Callable[[], float],
) -> str:
    hue, sat, lit = hsl
    cx = (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0
    cy = (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0
    light = 1.0 - math.hypot(cx / w - 0.28, cy / h - 0.1) * 0.9
    ll = _clamp(
        (lit * 0.55 if dark else lit)
        + light * (26.0 if dark else 30.0)
        - 10.0
        + (rand() - 0.5) * 12.0,
        6.0,
        92.0,
    )
    ss = _clamp(sat * (0.75 + rand() * 0.35), 10.0, 95.0)
    hh = hue + (rand() - 0.5) * 22.0 + (cx / w) * 28.0
    col = f"hsl({hh:.1f} {ss:.1f}% {ll:.1f}%)"
    coords = " ".join(f"{px:.1f},{py:.1f}" for px, py in tri)
    return f'<polygon points="{coords}" fill="{col}" stroke="{col}" stroke-width="0.8"/>'


def _cover_facets(
    *,
    hex_color: str,
    hsl: tuple[float, float, float],
    seed: str,
    dark: bool,
    w: int,
    h: int,
    rand: Callable[[], float],
) -> list[str]:
    del hex_color, seed
    cols, rows = 14, 5
    pts = _facet_grid_points(w, h, cols, rows, rand)
    parts: list[str] = []
    for y in range(rows):
        for x in range(cols):
            a, b, c, d = pts[y][x], pts[y][x + 1], pts[y + 1][x], pts[y + 1][x + 1]
            tris = ((a, b, d), (a, d, c)) if rand() > 0.5 else ((a, b, c), (b, d, c))
            for tri in tris:
                parts.append(
                    _facet_triangle_svg(tri, w=w, h=h, hsl=hsl, dark=dark, rand=rand)
                )
    return parts


def _topo_ring_path(cx: float, cy: float, r0: float, phase: float, ring_idx: int) -> str:
    segs: list[str] = []
    for deg in range(0, 361, 6):
        rad = deg * math.pi / 180.0
        rad_len = r0 * (
            1.0
            + 0.13 * math.sin(3 * rad + phase + ring_idx * 0.15)
            + 0.07 * math.sin(5 * rad - phase)
            + 0.04 * math.sin(9 * rad + ring_idx)
        )
        cmd = "M" if deg == 0 else "L"
        segs.append(
            f"{cmd}{cx + math.cos(rad) * rad_len * 1.6:.1f} {cy + math.sin(rad) * rad_len:.1f}"
        )
    return "".join(segs)


def _cover_topo(
    *,
    hex_color: str,
    hsl: tuple[float, float, float],
    seed: str,
    dark: bool,
    w: int,
    h: int,
    rand: Callable[[], float],
) -> list[str]:
    del hex_color, seed
    hue, sat, lit = hsl
    bg = f"hsl({hue:.1f} {sat * 0.35:.1f}% {11 if dark else 93}%)"
    stroke = f"hsl({hue:.1f} {sat:.1f}% {60.0 if dark else lit * 0.8:.1f}%)"
    parts = [f'<rect width="{w}" height="{h}" fill="{bg}"/>']
    centers = ((w * 0.22, h * 0.55), (w * 0.72, h * 0.3), (w * 0.95, h * 1.0))
    for ci, (cx, cy) in enumerate(centers):
        phase = rand() * 6.0
        for k in range(1, 15):
            r0 = k * (30.0 if ci == 2 else 20.0)
            path_d = _topo_ring_path(cx, cy, r0, phase, k)
            op = "0.7" if k % 5 == 0 else "0.32"
            sw = "1.6" if k % 5 == 0 else "1"
            parts.append(
                f'<path d="{path_d}Z" fill="none" stroke="{stroke}" '
                f'stroke-opacity="{op}" stroke-width="{sw}"/>'
            )
    return parts


def _cover_grid(
    *,
    hex_color: str,
    hsl: tuple[float, float, float],
    seed: str,
    dark: bool,
    w: int,
    h: int,
    rand: Callable[[], float],
) -> list[str]:
    del seed, rand
    hue, _, _ = hsl
    line = f"hsl({hue:.1f} {80 if dark else 70}% {70 if dark else 35}%)"
    bg = f"hsl({hue:.1f} {55 if dark else 60}% {12 if dark else 96}%)"
    parts = [f'<rect width="{w}" height="{h}" fill="{bg}"/>']
    for x in range(0, w + 1, 24):
        op = "0.18" if x % 120 == 0 else "0.07"
        parts.append(
            f'<line x1="{x}" y1="0" x2="{x}" y2="{h}" stroke="{line}" stroke-opacity="{op}"/>'
        )
    for y in range(0, h + 1, 24):
        op = "0.18" if y % 120 == 0 else "0.07"
        parts.append(
            f'<line x1="0" y1="{y}" x2="{w}" y2="{y}" stroke="{line}" stroke-opacity="{op}"/>'
        )
    cx, cy = w * 0.78, h * 0.5
    parts.append(
        f'<g fill="none" stroke="{hex_color}" stroke-width="1.6">'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="84"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="52" stroke-dasharray="4 6"/>'
        f'<path d="M{cx - 130:.1f} {cy:.1f}H{cx + 130:.1f}M{cx:.1f} {cy - 110:.1f}V{cy + 110:.1f}"/>'
        f'<rect x="{w * 0.1:.1f}" y="{h * 0.36:.1f}" width="220" height="96" rx="4"/>'
        f'<path d="M{w * 0.1 + 220:.1f} {h * 0.36 + 48:.1f}H{cx - 84:.1f}" stroke-dasharray="6 6"/>'
        f"</g>"
    )
    return parts


def _cover_shapes(
    *,
    hex_color: str,
    hsl: tuple[float, float, float],
    seed: str,
    dark: bool,
    w: int,
    h: int,
    rand: Callable[[], float],
) -> list[str]:
    del seed
    hue, _, _ = hsl
    ink = "#f4f4f4" if dark else "#0a0a0a"
    bg = "#0b0b0b" if dark else "#f1efe9"
    alt = f"hsl({(hue + 200) % 360:.1f} 45% {55 if dark else 72}%)"
    x0 = w * (0.52 + rand() * 0.1)
    parts = [
        f'<rect width="{w}" height="{h}" fill="{bg}"/>',
        f'<circle cx="{x0:.1f}" cy="{h * 0.62:.1f}" r="{h * 0.62:.1f}" fill="{hex_color}"/>',
        f'<rect x="{x0 + h * 0.3:.1f}" y="-10" width="{w * 0.09:.1f}" height="{h * 0.72:.1f}" fill="{ink}"/>',
        f'<path d="M{w * 0.86:.1f} {h} a{h * 0.36:.1f} {h * 0.36:.1f} 0 0 1 {h * 0.72:.1f} 0z" fill="{alt}"/>',
        f'<rect x="{w * 0.12:.1f}" y="{h * 0.22:.1f}" width="{w * 0.26:.1f}" height="10" fill="{ink}"/>',
        f'<rect x="{w * 0.12:.1f}" y="{h * 0.22 + 22:.1f}" width="{w * 0.17:.1f}" height="10" fill="{ink}"/>',
    ]
    for i in range(9):
        lx = w * 0.12 + i * 18
        parts.append(
            f'<line x1="{lx:.1f}" y1="{h * 0.62:.1f}" x2="{lx:.1f}" y2="{h * 0.9:.1f}" '
            f'stroke="{ink}" stroke-width="2"/>'
        )
    parts.append(
        f'<circle cx="{w * 0.42:.1f}" cy="{h * 0.3:.1f}" r="16" fill="none" stroke="{ink}" stroke-width="3"/>'
    )
    return parts


def _cover_pixels(
    *,
    hex_color: str,
    hsl: tuple[float, float, float],
    seed: str,
    dark: bool,
    w: int,
    h: int,
    rand: Callable[[], float],
) -> list[str]:
    del hsl, seed
    bg = "#0b0d0b" if dark else "#f3f4f0"
    parts = [f'<rect width="{w}" height="{h}" fill="{bg}"/>']
    cell, gap = 15, 4
    step = cell + gap
    cols = math.ceil(w / step)
    rows = math.ceil(h / step)
    for x in range(cols):
        for y in range(rows):
            weight = (
                (rand() ** 2.4)
                * (0.35 + 0.75 * (math.sin(x / 9.0 + y / 7.0) ** 2))
                * (x / (w / step) * 0.8 + 0.3)
            )
            if weight < 0.05:
                continue
            op = min(1.0, weight * 1.2 + 0.06)
            parts.append(
                f'<rect x="{x * step + 6}" y="{y * step + 6}" width="{cell}" height="{cell}" '
                f'rx="3" fill="{hex_color}" fill-opacity="{op:.2f}"/>'
            )
    return parts


def _cover_aurora(
    *,
    hex_color: str,
    hsl: tuple[float, float, float],
    seed: str,
    dark: bool,
    w: int,
    h: int,
    rand: Callable[[], float],
) -> list[str]:
    del hex_color, rand
    hue, sat, lit = hsl
    safe_id = "vlb" + re.sub(r"[^a-zA-Z0-9]", "", str(seed))[:24]
    bg = f"hsl({hue:.1f} {sat * 0.5:.1f}% {12 if dark else 92}%)"
    c1 = f"hsl({hue:.1f} {sat:.1f}% {lit:.1f}%)"
    c2 = f"hsl({(hue + 40) % 360:.1f} {sat:.1f}% {_clamp(lit + 12.0, 0.0, 80.0):.1f}%)"
    c3 = f"hsl({(hue - 50) % 360:.1f} {sat:.1f}% {_clamp(lit + 5.0, 0.0, 80.0):.1f}%)"
    return [
        f'<defs><filter id="{safe_id}" x="-50%" y="-50%" width="200%" height="200%">'
        f'<feGaussianBlur stdDeviation="{h / 7.0:.1f}"/></filter></defs>'
        f'<rect width="100%" height="100%" fill="{bg}"/>'
        f'<g filter="url(#{safe_id})">'
        f'<circle cx="{w * 0.2:.1f}" cy="{h * 0.3:.1f}" r="{h * 0.48:.1f}" fill="{c1}"/>'
        f'<circle cx="{w * 0.55:.1f}" cy="{h * 0.72:.1f}" r="{h * 0.56:.1f}" fill="{c2}"/>'
        f'<circle cx="{w * 0.86:.1f}" cy="{h * 0.2:.1f}" r="{h * 0.5:.1f}" fill="{c3}"/>'
        f"</g>"
    ]


_COVER_RENDERERS: dict[str, Callable[..., list[str]]] = {
    "facets": _cover_facets,
    "topo": _cover_topo,
    "grid": _cover_grid,
    "shapes": _cover_shapes,
    "pixels": _cover_pixels,
    "aurora": _cover_aurora,
}


def render_cover_svg(
    cover: str,
    accent: str,
    seed: str,
    *,
    dark: bool = False,
    width: int = 1200,
    height: int = 300,
) -> str:
    """Render a deterministic decorative cover SVG for validated ``cover`` and ``accent``."""
    registry = load_registry()
    if cover == "none" or cover not in registry["covers"]:
        return ""
    renderer = _COVER_RENDERERS.get(cover)
    if renderer is None:
        return ""
    accents = registry["accents"]
    hex_color = accents[accent]["hex"] if accent in accents else accents["indigo"]["hex"]
    w = max(120, min(2400, int(width)))
    h = max(60, min(800, int(height)))
    parts = renderer(
        hex_color=hex_color,
        hsl=_hex_to_hsl(hex_color),
        seed=seed,
        dark=dark,
        w=w,
        h=h,
        rand=_mulberry32(seed),
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" '
        f'preserveAspectRatio="xMidYMid slice" aria-hidden="true">'
        f"{''.join(parts)}</svg>"
    )
