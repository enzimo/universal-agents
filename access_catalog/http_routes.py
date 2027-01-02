"""Classify requests to web API tools (``http:<name>``) by access level.

The level comes from a named route when one matches, otherwise from the method:
``GET``/``HEAD``/``OPTIONS`` read, ``POST``/``PUT``/``PATCH`` write, and
everything else (``DELETE``, unknown methods) full. Routes match whole path
segments; ``{name}`` matches exactly one non-empty segment.

A path that is not in canonical form (dot segments, empty segments, encoded
slashes or dots, backslashes) always needs ``full``: otherwise a traversal such
as ``/api/public/../admin`` could make a restricted route look like an
unmatched request with a lower default level.
"""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit

from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ClassificationSource,
    HttpRouteV1,
    OperationResolutionV1,
    ToolDefinitionV1,
)


METHOD_DEFAULT_LEVELS: dict[str, AccessLevel] = {
    "GET": AccessLevel.READ,
    "HEAD": AccessLevel.READ,
    "OPTIONS": AccessLevel.READ,
    "POST": AccessLevel.WRITE,
    "PUT": AccessLevel.WRITE,
    "PATCH": AccessLevel.WRITE,
    "DELETE": AccessLevel.FULL,
}
_PLACEHOLDER = re.compile(r"^\{[A-Za-z_][A-Za-z0-9_]*\}$")
_PERCENT_ESCAPE = re.compile(r"%([0-9A-Fa-f]{2})")
# Reject encoded percent (double-encoding), dot, slash, backslash, and DEL
# (plus all ASCII control bytes < 0x20 checked below).
_AMBIGUOUS_PERCENT_BYTES = frozenset({0x25, 0x2E, 0x2F, 0x5C, 0x7F})


def _decode_canonical_segment(segment: str) -> str | None:
    """Decode percent-escapes in one path segment; return ``None`` if ambiguous or unsafe."""

    if "%" not in segment:
        return segment
    idx = 0
    length = len(segment)
    while idx < length:
        pos = segment.find("%", idx)
        if pos == -1:
            break
        match = _PERCENT_ESCAPE.match(segment, pos)
        if match is None:
            return None
        byte = int(match.group(1), 16)
        if byte < 0x20 or byte in _AMBIGUOUS_PERCENT_BYTES:
            return None
        idx = pos + 3
    decoded = unquote(segment)
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in decoded):
        return None
    if "/" in decoded or "\\" in decoded or decoded in {"", ".", ".."}:
        return None
    return decoded


def canonical_path_segments(path: str) -> tuple[str, ...] | None:
    """Segments of an absolute, canonical path; ``None`` if it is ambiguous."""

    if not path.startswith("/") or "\\" in path:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        return None
    segments = path[1:].split("/")
    if segments == [""]:
        return ()
    if segments[-1] == "":
        segments = segments[:-1]  # one trailing slash is harmless
    canonical: list[str] = []
    for segment in segments:
        if segment in {"", ".", ".."}:
            return None
        decoded = _decode_canonical_segment(segment)
        if decoded is None:
            return None
        canonical.append(decoded)
    return tuple(canonical)


def _route_matches(route: HttpRouteV1, method: str, segments: tuple[str, ...]) -> bool:
    if route.method != method:
        return False
    pattern = tuple(route.path[1:].rstrip("/").split("/")) if route.path != "/" else ()
    if len(pattern) != len(segments):
        return False
    return all(
        _PLACEHOLDER.fullmatch(expected) or expected == actual
        for expected, actual in zip(pattern, segments)
    )


def classify_http_request(tool: ToolDefinitionV1, method: str, url_or_path: str) -> OperationResolutionV1:
    """The operation and level one request to ``tool`` needs."""

    normalized_method = str(method or "").strip().upper()
    raw_target = str(url_or_path or "")
    if "://" in raw_target:
        try:
            parts = urlsplit(raw_target)
        except ValueError:
            return OperationResolutionV1(
                tool_id=tool.tool_id,
                operation=f"{normalized_method.lower() or 'request'}:unrecognized_path",
                level=AccessLevel.FULL,
                source=ClassificationSource.UNREVIEWED,
                detail="The request URL is not valid.",
            )
        if not parts.netloc:
            return OperationResolutionV1(
                tool_id=tool.tool_id,
                operation=f"{normalized_method.lower() or 'request'}:unrecognized_path",
                level=AccessLevel.FULL,
                source=ClassificationSource.UNREVIEWED,
                detail="The request URL is not valid.",
            )
        path = parts.path or "/"
    else:
        path = raw_target.split("#", 1)[0].split("?", 1)[0]
    segments = canonical_path_segments(path)
    if segments is None:
        return OperationResolutionV1(
            tool_id=tool.tool_id,
            operation=f"{normalized_method.lower() or 'request'}:unrecognized_path",
            level=AccessLevel.FULL,
            source=ClassificationSource.UNREVIEWED,
            detail="The request path is not in canonical form.",
        )
    for route in tool.routes:
        if _route_matches(route, normalized_method, segments):
            return OperationResolutionV1(
                tool_id=tool.tool_id,
                operation=f"route:{route.name}",
                level=route.level,
                source=ClassificationSource.TRUSTED,
            )
    default = METHOD_DEFAULT_LEVELS.get(normalized_method)
    if default is None:
        return OperationResolutionV1(
            tool_id=tool.tool_id,
            operation=f"{normalized_method.lower() or 'request'}",
            level=AccessLevel.FULL,
            source=ClassificationSource.UNREVIEWED,
            detail="Unrecognized HTTP method.",
        )
    return OperationResolutionV1(
        tool_id=tool.tool_id,
        operation=normalized_method.lower(),
        level=default,
        source=ClassificationSource.TRUSTED,
    )


__all__ = ["METHOD_DEFAULT_LEVELS", "canonical_path_segments", "classify_http_request"]
