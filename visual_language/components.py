"""Trusted validation, HTML rendering, and cover SVG generation for shared visual components.

Both ``/knowledge`` and generated sites under ``/docs/sites/`` validate and
render the same 10 content components from ``registry.json``. Every output uses
semantic HTML and structural ``data-vl-*`` attributes only—never ``style``,
``class``, ``id``, inline event handlers, scripts, or external image URLs.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any

from visual_language.design import load_registry
from visual_language.yaml_subset import YamlSubsetError, parse_yaml_subset

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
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
    candidate = raw_href.strip()
    if not candidate:
        return False
    max_chars = int(load_registry()["limits"]["link_href_max_chars"])
    if len(candidate) > max_chars:
        return False
    if _CONTROL_CHAR_RE.search(candidate):
        return False
    if candidate.startswith(("//", "/\\", "\\")):
        return False
    match = _SCHEME_PREFIX_RE.match(candidate)
    if not match:
        return True
    return match.group(1).lower() in _ALLOWED_LINK_SCHEMES


def is_external_http_href(raw_href: str) -> bool:
    """Return True when ``raw_href`` starts with ``http:`` or ``https:``."""
    return isinstance(raw_href, str) and bool(_EXTERNAL_HTTP_RE.match(raw_href.strip()))


def is_safe_image_src(raw_src: str, *, allow_blob: bool = False) -> bool:
    """Return True when ``raw_src`` is a bounded base64 raster ``data:image/`` URL.

    Matches ``knowledge_ui/src/markdown/urls.mjs:isSafeImageSrc`` (C01):
    accepts only base64 png/jpeg/jpg/gif/webp ``data:`` URLs (plus ``blob:``
    when ``allow_blob=True`` in browser-only callers). Refuses ``http:``,
    ``https:``, relative and protocol-relative paths, SVG data URLs,
    ``javascript:``, control characters, and values above ``image_src_max_chars``.
    """
    if not isinstance(raw_src, str):
        return False
    candidate = raw_src.strip()
    if not candidate:
        return False
    max_chars = int(load_registry()["limits"]["image_src_max_chars"])
    if len(candidate) > max_chars:
        return False
    if _CONTROL_CHAR_RE.search(candidate):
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
    cleaned = value.strip()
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
    cleaned = value.strip()
    if cleaned not in allowed:
        raise ComponentValidationError(
            f"Invalid value '{cleaned}' for '{field_path}'. Choose one of: {', '.join(allowed)}."
        )
    return cleaned


def _validate_boolean_field(value: Any, *, field_path: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned == "true":
            return True
        if cleaned == "false":
            return False
    raise ComponentValidationError(
        f"Field '{field_path}' must be true or false."
    )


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
    elif isinstance(value, str) and _PLAIN_INT_RE.match(value.strip()):
        num = int(value.strip())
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
        return _validate_enum_field(
            value,
            field_path=field_path,
            allowed=list(spec["values"]),
        )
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
        if not isinstance(value, str):
            raise ComponentValidationError(f"Field '{field_path}' must be a URL string.")
        max_len = int(spec.get("max_length", load_registry()["limits"]["link_href_max_chars"]))
        if len(value.strip()) > max_len:
            raise ComponentValidationError(
                f"Field '{field_path}' exceeds the maximum length of {max_len} characters."
            )
        if not is_safe_link_href(value):
            raise ComponentValidationError(
                f"Field '{field_path}' must be a safe http, https, mailto, or relative link."
            )
        return value.strip()
    if field_type == "image_src":
        if not isinstance(value, str):
            raise ComponentValidationError(
                f"Field '{field_path}' must be a base64 raster data:image/ URL."
            )
        max_len = int(spec.get("max_length", load_registry()["limits"]["image_src_max_chars"]))
        if len(value.strip()) > max_len:
            raise ComponentValidationError(
                f"Field '{field_path}' exceeds the maximum image size of {max_len} characters."
            )
        if not is_safe_image_src(value, allow_blob=False):
            raise ComponentValidationError(
                f"Field '{field_path}' must be a base64 raster data:image/ URL "
                "(png, jpeg, gif, or webp). External, relative, and SVG image sources are not allowed."
            )
        return value.strip()
    if field_type == "list":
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
    raise ComponentValidationError(f"Unsupported field type '{field_type}'.")


def _validate_object_fields(
    raw: Any,
    fields_schema: Mapping[str, Mapping[str, Any]],
    *,
    context_path: str,
    root_normalized: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ComponentValidationError(f"{context_path} must be a key-value mapping.")
    unknown = [str(k) for k in raw.keys() if str(k) not in fields_schema]
    if unknown:
        allowed = ", ".join(fields_schema.keys())
        raise ComponentValidationError(
            f"Unknown field(s) in {context_path}: {', '.join(unknown)}. Allowed fields: {allowed}."
        )

    normalized: dict[str, Any] = {}
    effective_root = normalized if root_normalized is None else root_normalized
    for field_name, field_spec in fields_schema.items():
        if field_name not in raw:
            if field_spec.get("required"):
                raise ComponentValidationError(
                    f"Missing required field '{field_name}' in {context_path}."
                )
            if "default" in field_spec:
                normalized[field_name] = field_spec["default"]
            continue
        raw_val = raw[field_name]
        if raw_val is None:
            if field_spec.get("required"):
                raise ComponentValidationError(
                    f"Missing required field '{field_name}' in {context_path}."
                )
            if "default" in field_spec:
                normalized[field_name] = field_spec["default"]
            continue
        field_path = f"{context_path}.{field_name}"
        normalized[field_name] = _validate_field_value(
            raw_val,
            field_spec,
            field_path=field_path,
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
        )
    except YamlSubsetError as exc:
        raise ComponentValidationError(f"Invalid {kind} block: {exc}") from exc
    return validate_component(kind, parsed)


def _render_callout(data: Mapping[str, Any]) -> str:
    tone = escape_html(data["tone"])
    title_html = (
        f'<p data-vl-part="title"><strong>{escape_html(data["title"])}</strong></p>'
        if data.get("title")
        else ""
    )
    body_html = f'<p data-vl-part="body">{escape_html(data["body"])}</p>'
    return f'<aside data-vl-component="callout" data-vl-tone="{tone}">{title_html}{body_html}</aside>'


def _render_infobox(data: Mapping[str, Any]) -> str:
    rows_parts: list[str] = []
    for row in data["rows"]:
        status_attr = (
            f' data-vl-status="{escape_html(row["status"])}"'
            if row.get("status")
            else ""
        )
        rows_parts.append(
            f'<dt data-vl-part="label">{escape_html(row["label"])}</dt>'
            f'<dd data-vl-part="value"{status_attr}>{escape_html(row["value"])}</dd>'
        )
    return (
        f'<aside data-vl-component="infobox">'
        f'<h4 data-vl-part="title">{escape_html(data["title"])}</h4>'
        f'<dl data-vl-part="rows">{"".join(rows_parts)}</dl>'
        f"</aside>"
    )


def _render_figure(data: Mapping[str, Any], *, offline: bool) -> str:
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


def _render_pullquote(data: Mapping[str, Any]) -> str:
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


def _render_stats(data: Mapping[str, Any]) -> str:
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


def _render_cards(data: Mapping[str, Any]) -> str:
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
            f'<h4 data-vl-part="title">{escape_html(item["title"])}</h4>'
            f'<p data-vl-part="body">{escape_html(item["body"])}</p>'
            f"{link_html}"
            f"</section>"
        )
    return f'<div data-vl-component="cards"{cols_attr}>{"".join(parts)}</div>'


def _render_steps(data: Mapping[str, Any]) -> str:
    title_html = (
        f'<h4 data-vl-part="title">{escape_html(data["title"])}</h4>'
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


def _render_timeline(data: Mapping[str, Any]) -> str:
    title_html = (
        f'<h4 data-vl-part="title">{escape_html(data["title"])}</h4>'
        if data.get("title")
        else ""
    )
    parts: list[str] = []
    for item in data["items"]:
        status_attr = (
            f' data-vl-status="{escape_html(item["status"])}"'
            if item.get("status")
            else ""
        )
        body_html = (
            f'<p data-vl-part="entry-body">{escape_html(item["body"])}</p>'
            if item.get("body")
            else ""
        )
        parts.append(
            f'<li data-vl-part="entry"{status_attr}>'
            f'<time data-vl-part="date">{escape_html(item["date"])}</time>'
            f'<strong data-vl-part="entry-title">{escape_html(item["title"])}</strong>'
            f"{body_html}"
            f"</li>"
        )
    return f'<section data-vl-component="timeline">{title_html}<ol data-vl-part="list">{"".join(parts)}</ol></section>'


def _render_comparison(data: Mapping[str, Any]) -> str:
    caption_html = (
        f'<caption data-vl-part="caption">{escape_html(data["caption"])}</caption>'
        if data.get("caption")
        else ""
    )
    col_ths = "".join(
        f'<th data-vl-part="column">{escape_html(col)}</th>'
        for col in data["columns"]
    )
    row_parts: list[str] = []
    for row in data["rows"]:
        cells = "".join(
            f'<td data-vl-part="cell">{escape_html(cell)}</td>'
            for cell in row["values"]
        )
        row_parts.append(
            f'<tr><th data-vl-part="row-label">{escape_html(row["label"])}</th>{cells}</tr>'
        )
    return (
        f'<div data-vl-component="comparison">'
        f'<table data-vl-part="table">{caption_html}'
        f'<thead><tr><th data-vl-part="corner"></th>{col_ths}</tr></thead>'
        f'<tbody>{"".join(row_parts)}</tbody>'
        f"</table>"
        f"</div>"
    )


def _render_checklist(data: Mapping[str, Any]) -> str:
    title_html = (
        f'<h4 data-vl-part="title">{escape_html(data["title"])}</h4>'
        if data.get("title")
        else ""
    )
    parts: list[str] = []
    for item in data["items"]:
        checked_str = "true" if item.get("checked") else "false"
        note_html = (
            f'<span data-vl-part="note">{escape_html(item["note"])}</span>'
            if item.get("note")
            else ""
        )
        parts.append(
            f'<li data-vl-part="item" data-vl-checked="{checked_str}">'
            f'<span data-vl-part="box"></span>'
            f'<span data-vl-part="text">{escape_html(item["text"])}</span>'
            f"{note_html}"
            f"</li>"
        )
    return f'<section data-vl-component="checklist">{title_html}<ul data-vl-part="list">{"".join(parts)}</ul></section>'


def render_component_html(kind: str, data: Any, *, offline: bool = False) -> str:
    """Validate ``data`` and render semantic, escaped HTML for component ``kind``."""
    normalized = validate_component(kind, data)
    if kind == "callout":
        return _render_callout(normalized)
    if kind == "infobox":
        return _render_infobox(normalized)
    if kind == "figure":
        return _render_figure(normalized, offline=offline)
    if kind == "pullquote":
        return _render_pullquote(normalized)
    if kind == "stats":
        return _render_stats(normalized)
    if kind == "cards":
        return _render_cards(normalized)
    if kind == "steps":
        return _render_steps(normalized)
    if kind == "timeline":
        return _render_timeline(normalized)
    if kind == "comparison":
        return _render_comparison(normalized)
    if kind == "checklist":
        return _render_checklist(normalized)
    raise ComponentValidationError(f"Unsupported component '{kind}'.")


# ---------------------------------------------------------------------------
# Deterministic seeded cover SVG generator (matches src.html covers)
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _mulberry32(seed: str):
    a = 0
    for ch in str(seed):
        a = (a * 31 + ord(ch)) & 0xFFFFFFFF

    def _next() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        t = (t ^ (t >> 14)) & 0xFFFFFFFF
        return t / 4294967296.0

    return _next


def _hex_to_hsl(hex_color: str) -> tuple[float, float, float]:
    r = int(hex_color[1:3], 16) / 255.0
    g = int(hex_color[3:5], 16) / 255.0
    b = int(hex_color[5:7], 16) / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    h = 0.0
    s = 0.0
    l = (mx + mn) / 2.0
    if mx != mn:
        d = mx - mn
        s = d / (2.0 - mx - mn) if l > 0.5 else d / (mx + mn)
        if mx == r:
            h = (g - b) / d + (6.0 if g < b else 0.0)
        elif mx == g:
            h = (b - r) / d + 2.0
        else:
            h = (r - g) / d + 4.0
        h *= 60.0
    return (h, s * 100.0, l * 100.0)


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
    accents = registry["accents"]
    hex_color = accents[accent]["hex"] if accent in accents else accents["indigo"]["hex"]
    w = max(120, min(2400, int(width)))
    h = max(60, min(800, int(height)))
    hue, sat, lit = _hex_to_hsl(hex_color)
    rand = _mulberry32(seed)
    parts: list[str] = []

    if cover == "facets":
        cols, rows = 14, 5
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
        for y in range(rows):
            for x in range(cols):
                a, b, c, d = pts[y][x], pts[y][x + 1], pts[y + 1][x], pts[y + 1][x + 1]
                tris = ((a, b, d), (a, d, c)) if rand() > 0.5 else ((a, b, c), (b, d, c))
                for tri in tris:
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
                    parts.append(
                        f'<polygon points="{coords}" fill="{col}" stroke="{col}" stroke-width="0.8"/>'
                    )
    elif cover == "topo":
        bg = f"hsl({hue:.1f} {sat * 0.35:.1f}% {11 if dark else 93}%)"
        parts.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')
        stroke = f"hsl({hue:.1f} {sat:.1f}% {60.0 if dark else lit * 0.8:.1f}%)"
        centers = ((w * 0.22, h * 0.55), (w * 0.72, h * 0.3), (w * 0.95, h * 1.0))
        for ci, (cx, cy) in enumerate(centers):
            phase = rand() * 6.0
            for k in range(1, 15):
                r0 = k * (30.0 if ci == 2 else 20.0)
                segs: list[str] = []
                for deg in range(0, 361, 6):
                    rad = deg * math.pi / 180.0
                    rad_len = r0 * (
                        1.0
                        + 0.13 * math.sin(3 * rad + phase + k * 0.15)
                        + 0.07 * math.sin(5 * rad - phase)
                        + 0.04 * math.sin(9 * rad + k)
                    )
                    cmd = "M" if deg == 0 else "L"
                    segs.append(
                        f"{cmd}{cx + math.cos(rad) * rad_len * 1.6:.1f} {cy + math.sin(rad) * rad_len:.1f}"
                    )
                op = "0.7" if k % 5 == 0 else "0.32"
                sw = "1.6" if k % 5 == 0 else "1"
                parts.append(
                    f'<path d="{"".join(segs)}Z" fill="none" stroke="{stroke}" '
                    f'stroke-opacity="{op}" stroke-width="{sw}"/>'
                )
    elif cover == "grid":
        line = f"hsl({hue:.1f} {80 if dark else 70}% {70 if dark else 35}%)"
        bg = f"hsl({hue:.1f} {55 if dark else 60}% {12 if dark else 96}%)"
        parts.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')
        for x in range(0, w + 1, 24):
            op = "0.18" if x % 120 == 0 else "0.07"
            parts.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{h}" stroke="{line}" stroke-opacity="{op}"/>')
        for y in range(0, h + 1, 24):
            op = "0.18" if y % 120 == 0 else "0.07"
            parts.append(f'<line x1="0" y1="{y}" x2="{w}" y2="{y}" stroke="{line}" stroke-opacity="{op}"/>')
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
    elif cover == "shapes":
        ink = "#f4f4f4" if dark else "#0a0a0a"
        bg = "#0b0b0b" if dark else "#f1efe9"
        alt = f"hsl({(hue + 200) % 360:.1f} 45% {55 if dark else 72}%)"
        x0 = w * (0.52 + rand() * 0.1)
        parts.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')
        parts.append(f'<circle cx="{x0:.1f}" cy="{h * 0.62:.1f}" r="{h * 0.62:.1f}" fill="{hex_color}"/>')
        parts.append(
            f'<rect x="{x0 + h * 0.3:.1f}" y="-10" width="{w * 0.09:.1f}" height="{h * 0.72:.1f}" fill="{ink}"/>'
        )
        parts.append(
            f'<path d="M{w * 0.86:.1f} {h} a{h * 0.36:.1f} {h * 0.36:.1f} 0 0 1 {h * 0.72:.1f} 0z" fill="{alt}"/>'
        )
        parts.append(
            f'<rect x="{w * 0.12:.1f}" y="{h * 0.22:.1f}" width="{w * 0.26:.1f}" height="10" fill="{ink}"/>'
        )
        parts.append(
            f'<rect x="{w * 0.12:.1f}" y="{h * 0.22 + 22:.1f}" width="{w * 0.17:.1f}" height="10" fill="{ink}"/>'
        )
        for i in range(9):
            lx = w * 0.12 + i * 18
            parts.append(
                f'<line x1="{lx:.1f}" y1="{h * 0.62:.1f}" x2="{lx:.1f}" y2="{h * 0.9:.1f}" '
                f'stroke="{ink}" stroke-width="2"/>'
            )
        parts.append(
            f'<circle cx="{w * 0.42:.1f}" cy="{h * 0.3:.1f}" r="16" fill="none" stroke="{ink}" stroke-width="3"/>'
        )
    elif cover == "pixels":
        bg = "#0b0d0b" if dark else "#f3f4f0"
        parts.append(f'<rect width="{w}" height="{h}" fill="{bg}"/>')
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
    elif cover == "aurora":
        safe_id = "vlb" + re.sub(r"[^a-zA-Z0-9]", "", str(seed))[:24]
        bg = f"hsl({hue:.1f} {sat * 0.5:.1f}% {12 if dark else 92}%)"
        c1 = f"hsl({hue:.1f} {sat:.1f}% {lit:.1f}%)"
        c2 = f"hsl({(hue + 40) % 360:.1f} {sat:.1f}% {_clamp(lit + 12.0, 0.0, 80.0):.1f}%)"
        c3 = f"hsl({(hue - 50) % 360:.1f} {sat:.1f}% {_clamp(lit + 5.0, 0.0, 80.0):.1f}%)"
        parts.append(
            f'<defs><filter id="{safe_id}" x="-50%" y="-50%" width="200%" height="200%">'
            f'<feGaussianBlur stdDeviation="{h / 7.0:.1f}"/></filter></defs>'
            f'<rect width="100%" height="100%" fill="{bg}"/>'
            f'<g filter="url(#{safe_id})">'
            f'<circle cx="{w * 0.2:.1f}" cy="{h * 0.3:.1f}" r="{h * 0.48:.1f}" fill="{c1}"/>'
            f'<circle cx="{w * 0.55:.1f}" cy="{h * 0.72:.1f}" r="{h * 0.56:.1f}" fill="{c2}"/>'
            f'<circle cx="{w * 0.86:.1f}" cy="{h * 0.2:.1f}" r="{h * 0.5:.1f}" fill="{c3}"/>'
            f"</g>"
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" '
        f'preserveAspectRatio="xMidYMid slice" aria-hidden="true">'
        f"{''.join(parts)}</svg>"
    )
