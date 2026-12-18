"""Pinned failsafe YAML subset parser shared by page front matter and components.

Every scalar is decoded strictly as a string (no YAML 1.1 implicit typing of
dates, sexagesimal times like ``12:30``, ``yes``/``no``, octal ``010``, or
underscored integers like ``1_000``). Anchors, aliases, explicit tags,
directives, non-string mapping keys, multiple YAML documents, duplicate keys,
and cross-version line-break or control characters (U+0085, U+2028, U+2029,
non-leading BOM, lone surrogates, and control characters other than tab/CR/LF)
are refused so Python and the browser parser agree identically on every input.
"""

from __future__ import annotations

from collections.abc import Iterator
import re
from typing import Any

import yaml

DEFAULT_MAX_BYTES = 8192
DEFAULT_MAX_DEPTH = 8
DEFAULT_MAX_NODES = 500

_ASCII_WHITESPACE = " \t\r\n"
_DISALLOWED_YAML_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u0085\u2028\u2029\ud800-\udfff]"
)


class YamlSubsetError(ValueError):
    """Raised when YAML violates the pinned failsafe subset rules."""


def strip_ascii_whitespace(value: str) -> str:
    """Trim only ASCII space, tab, CR, and LF so Python and JS match identically."""
    return value.strip(_ASCII_WHITESPACE)


def utf8_byte_length(text: str) -> int:
    """Count UTF-8 bytes without raising ``UnicodeEncodeError`` on lone surrogates."""
    return len(text.encode("utf-8", errors="surrogatepass"))


def _validate_and_normalize_yaml_source(
    source: str,
    *,
    allow_leading_bom: bool,
) -> str:
    text = source
    if allow_leading_bom and text.startswith("\ufeff"):
        text = text[1:]
    if "\ufeff" in text:
        raise YamlSubsetError("YAML block contains a misplaced byte-order mark.")
    match = _DISALLOWED_YAML_CHAR_RE.search(text)
    if match is not None:
        code = ord(match.group(0))
        if 0xD800 <= code <= 0xDFFF:
            raise YamlSubsetError("YAML block contains an invalid Unicode surrogate character.")
        if code in (0x0085, 0x2028, 0x2029):
            raise YamlSubsetError(
                "YAML block contains a non-standard Unicode line-break character."
            )
        raise YamlSubsetError("YAML block contains a disallowed control character.")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _check_event_forbidden(event: yaml.Event) -> None:
    if isinstance(event, yaml.AliasEvent):
        raise YamlSubsetError("YAML anchors and aliases are not allowed.")
    if getattr(event, "anchor", None):
        raise YamlSubsetError("YAML anchors and aliases are not allowed.")
    if getattr(event, "tag", None):
        raise YamlSubsetError("YAML tags are not allowed.")


class _SubsetEventParser:
    """Walks a PyYAML event stream enforcing the pinned failsafe subset."""

    def __init__(
        self,
        events: Iterator[yaml.Event],
        *,
        source_lines: list[str],
        max_depth: int,
        max_nodes: int,
    ) -> None:
        self._events = events
        self._source_lines = source_lines
        self._max_depth = max_depth
        self._max_nodes = max_nodes
        self._nodes = 0

    def _bump_node(self) -> None:
        self._nodes += 1
        if self._nodes > self._max_nodes:
            raise YamlSubsetError(
                f"YAML block exceeds the limit of {self._max_nodes} items."
            )

    @staticmethod
    def _is_valid_flow_continuation_line(
        raw: str,
        *,
        is_end_line: bool,
        parent_block_indent: int,
        allow_closing_delim_at_parent: bool,
        allow_comment_lines: bool,
    ) -> bool:
        stripped = raw.lstrip(" ")
        if not stripped:
            return True
        if allow_comment_lines and stripped.startswith("#"):
            return True
        indent = len(raw) - len(stripped)
        if indent > parent_block_indent:
            return True
        return (
            allow_closing_delim_at_parent
            and is_end_line
            and stripped[0] in ("]", "}")
            and indent >= parent_block_indent
        )

    def _check_flow_continuation_indent(
        self,
        start_event: yaml.Event,
        end_event: yaml.Event,
        *,
        parent_block_indent: int | None,
        allow_closing_delim_at_parent: bool,
        allow_comment_lines: bool,
    ) -> None:
        """Enforce YAML 1.2 flow continuation indentation inside block collections."""
        if parent_block_indent is None:
            return
        start_mark = start_event.start_mark
        end_mark = end_event.end_mark
        if start_mark is None or end_mark is None or end_mark.line <= start_mark.line:
            return
        end_line = end_mark.line
        limit = min(end_line + 1, len(self._source_lines))
        for line_idx in range(start_mark.line + 1, limit):
            if not self._is_valid_flow_continuation_line(
                self._source_lines[line_idx],
                is_end_line=(line_idx == end_line),
                parent_block_indent=parent_block_indent,
                allow_closing_delim_at_parent=allow_closing_delim_at_parent,
                allow_comment_lines=allow_comment_lines,
            ):
                problem_mark = end_mark if isinstance(end_mark, yaml.Mark) else None
                raise yaml.parser.ParserError(
                    problem="flow continuation line must be indented past enclosing block collection",
                    problem_mark=problem_mark,
                )

    def _child_block_indent(
        self,
        event: yaml.MappingStartEvent | yaml.SequenceStartEvent,
        parent_block_indent: int | None,
    ) -> int | None:
        if event.flow_style:
            return parent_block_indent
        return event.start_mark.column if event.start_mark is not None else parent_block_indent

    def _parse_collection(
        self,
        first_event: yaml.MappingStartEvent | yaml.SequenceStartEvent,
        depth: int,
        *,
        parent_block_indent: int | None,
    ) -> Any:
        if depth >= self._max_depth:
            raise YamlSubsetError(
                f"YAML nesting exceeds the limit of {self._max_depth} levels."
            )
        child_indent = self._child_block_indent(first_event, parent_block_indent)
        result: Any
        if isinstance(first_event, yaml.MappingStartEvent):
            result, end_event = self._parse_mapping(depth + 1, child_indent)
        else:
            result, end_event = self._parse_sequence(depth + 1, child_indent)
        if first_event.flow_style:
            self._check_flow_continuation_indent(
                first_event,
                end_event,
                parent_block_indent=parent_block_indent,
                allow_closing_delim_at_parent=True,
                allow_comment_lines=True,
            )
        return result

    def parse_value(
        self,
        first_event: yaml.Event,
        depth: int,
        *,
        parent_block_indent: int | None = None,
    ) -> Any:
        _check_event_forbidden(first_event)
        self._bump_node()
        if isinstance(first_event, yaml.ScalarEvent):
            if first_event.style in ('"', "'"):
                self._check_flow_continuation_indent(
                    first_event,
                    first_event,
                    parent_block_indent=parent_block_indent,
                    allow_closing_delim_at_parent=False,
                    allow_comment_lines=False,
                )
            return str(first_event.value)
        if isinstance(first_event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
            return self._parse_collection(
                first_event,
                depth,
                parent_block_indent=parent_block_indent,
            )
        raise YamlSubsetError("Unsupported YAML structure.")

    def _parse_mapping(
        self,
        depth: int,
        block_indent: int | None,
    ) -> tuple[dict[str, Any], yaml.Event]:
        result: dict[str, Any] = {}
        while True:
            key_event = next(self._events)
            if isinstance(key_event, yaml.MappingEndEvent):
                return result, key_event
            _check_event_forbidden(key_event)
            if not isinstance(key_event, yaml.ScalarEvent):
                raise YamlSubsetError("YAML mapping keys must be strings.")
            if key_event.style in ('"', "'"):
                self._check_flow_continuation_indent(
                    key_event,
                    key_event,
                    parent_block_indent=block_indent,
                    allow_closing_delim_at_parent=False,
                    allow_comment_lines=False,
                )
            self._bump_node()
            key = str(key_event.value)
            if not key:
                raise YamlSubsetError("YAML mapping keys must not be empty.")
            if key in result:
                raise YamlSubsetError(f"Duplicate YAML key '{key}' is not allowed.")
            value_event = next(self._events)
            result[key] = self.parse_value(
                value_event,
                depth,
                parent_block_indent=block_indent,
            )

    def _parse_sequence(
        self,
        depth: int,
        block_indent: int | None,
    ) -> tuple[list[Any], yaml.Event]:
        items: list[Any] = []
        while True:
            item_event = next(self._events)
            if isinstance(item_event, yaml.SequenceEndEvent):
                return items, item_event
            items.append(
                self.parse_value(
                    item_event,
                    depth,
                    parent_block_indent=block_indent,
                )
            )


def _read_root_event(
    events: Iterator[yaml.Event],
    *,
    require_mapping: bool,
    syntax_error_returns_none: bool,
) -> yaml.Event | None:
    first = next(events)
    if not isinstance(first, yaml.StreamStartEvent):
        return None
    doc_start = next(events)
    if isinstance(doc_start, yaml.StreamEndEvent) or not isinstance(
        doc_start, yaml.DocumentStartEvent
    ):
        return None
    if doc_start.version is not None or doc_start.tags:
        raise YamlSubsetError("YAML directives are not allowed.")
    root_event = next(events)
    if isinstance(root_event, yaml.DocumentEndEvent):
        return None
    if require_mapping and not isinstance(root_event, yaml.MappingStartEvent):
        if syntax_error_returns_none:
            return None
        raise YamlSubsetError("YAML block must be a key-value mapping.")
    return root_event


def _format_yaml_error(exc: yaml.YAMLError) -> str:
    if isinstance(exc, yaml.MarkedYAMLError) and exc.problem_mark is not None:
        line = exc.problem_mark.line + 1
        problem = exc.problem or str(exc)
        return f"Invalid YAML syntax on line {line}: {problem}"
    return f"Invalid YAML syntax: {exc}"


def _parse_single_document(
    source: str,
    *,
    max_bytes: int,
    max_depth: int,
    max_nodes: int,
    require_mapping: bool,
    syntax_error_returns_none: bool,
    disallowed_char_returns_none: bool,
    allow_leading_bom: bool,
) -> tuple[bool, Any]:
    if not isinstance(source, str):
        raise YamlSubsetError("YAML input must be a string.")
    if utf8_byte_length(source) > max_bytes:
        raise YamlSubsetError(
            f"YAML block exceeds the maximum size of {max_bytes} bytes."
        )

    try:
        normalized = _validate_and_normalize_yaml_source(
            source,
            allow_leading_bom=allow_leading_bom,
        )
    except YamlSubsetError:
        if disallowed_char_returns_none:
            return (False, None)
        raise
    try:
        events = iter(yaml.parse(normalized, Loader=yaml.BaseLoader))
        root_event = _read_root_event(
            events,
            require_mapping=require_mapping,
            syntax_error_returns_none=syntax_error_returns_none,
        )
        if root_event is None:
            return (False, None)

        parser = _SubsetEventParser(
            events,
            source_lines=normalized.splitlines(),
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        value = parser.parse_value(root_event, 0)

        doc_end = next(events)
        if not isinstance(doc_end, yaml.DocumentEndEvent):
            raise YamlSubsetError("Unexpected trailing content in YAML block.")
        stream_end = next(events)
        if not isinstance(stream_end, yaml.StreamEndEvent):
            raise YamlSubsetError("Multiple YAML documents are not allowed.")
        return (True, value)
    except yaml.YAMLError as exc:
        if syntax_error_returns_none:
            return (False, None)
        raise YamlSubsetError(_format_yaml_error(exc)) from exc


def parse_yaml_subset(
    source: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
    require_mapping: bool = True,
    allow_leading_bom: bool = True,
) -> Any:
    """Parse ``source`` under the pinned failsafe YAML subset.

    Raises ``YamlSubsetError`` on syntax errors, empty input, non-mapping roots
    (when ``require_mapping=True``), anchors, aliases, tags, directives,
    duplicate keys, disallowed control/line-break characters, or exceeded
    size/depth/node limits.
    """
    ok, value = _parse_single_document(
        source,
        max_bytes=max_bytes,
        max_depth=max_depth,
        max_nodes=max_nodes,
        require_mapping=require_mapping,
        syntax_error_returns_none=False,
        disallowed_char_returns_none=False,
        allow_leading_bom=allow_leading_bom,
    )
    if not ok:
        raise YamlSubsetError("YAML block must be a non-empty mapping.")
    return value


def parse_yaml_mapping_or_none(
    source: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
    allow_leading_bom: bool = False,
) -> tuple[bool, dict[str, Any] | None]:
    """Parse a potential front-matter block as a failsafe YAML mapping.

    Returns ``(False, None)`` when ``source`` is empty, contains a disallowed
    control/line-break/BOM/surrogate character (C23), is a scalar or sequence,
    or is ordinary text that does not parse as a YAML mapping (for example a
    page opening with a horizontal rule ``---``).

    Raises ``YamlSubsetError`` only when the root IS a YAML mapping that uses
    forbidden features (anchors, aliases, tags, directives, duplicate keys,
    multiple documents, or exceeded depth/item bounds).
    """
    ok, value = _parse_single_document(
        source,
        max_bytes=max_bytes,
        max_depth=max_depth,
        max_nodes=max_nodes,
        require_mapping=True,
        syntax_error_returns_none=True,
        disallowed_char_returns_none=True,
        allow_leading_bom=allow_leading_bom,
    )
    if not ok:
        return (False, None)
    assert isinstance(value, dict)
    return (True, value)
