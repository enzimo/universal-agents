"""Bounded inspection tools for offloaded tool-result artifacts.

Saved tool results are deleted after the team's retention period
(``tool_policy.output_retention_days``, ``custom_agents.saved_output_retention``).
A result folder's name starts with the UTC time it was written, so a request
for a result whose folder is gone and was written before the period gets a
plain answer that it was deleted under the retention policy, with
``retryable: false``, rather than "not found". A file missing from a folder
that still exists is an ordinary "not found".
"""

from __future__ import annotations

from access_control.ownership import (
    PRIVATE_READ,
    RESOURCE_TASK,
    private_access,
)

import json
import os
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

from strands import tool

from custom_agents.saved_output_retention import (
    DELETED_OUTPUT_REASON,
    deleted_by_retention,
    deleted_output_note,
    retention_days_of,
    written_at_from_name,
)
from custom_agents.tool_result_json import (
    MAX_JSON_PARSE_BYTES,
    build_json_outline,
    json_value_type,
    parse_json_path,
    parse_json_text,
    resolve_json_path,
    serialize_json_field_value,
)
from custom_tools.runtime_context import get_agent_ref
from custom_tools.workspace_scope import runtime_layout
from storage.artifact_repository import (
    STATE_ACTIVE,
    STATE_HELD,
    STATE_PURGED,
    STATE_SOFT_DELETED,
)

DEFAULT_MAX_CHARS = 6000
HARD_MAX_CHARS = 12000
DEFAULT_MAX_LINES = 80
HARD_MAX_LINES = 200
HARD_CONTEXT_LINES = 10
_MAX_START_CHAR = 100_000_000
_READ_CHUNK_CHARS = 65536
_STAT_OUTLINE_MAX_ENTRIES = 40
_JSON_OUTLINE_MAX_ENTRIES = 100
_GREP_LONG_LINE_SNIPPET_MIN = 200
_GREP_LONG_LINE_SNIPPET_TARGET = 1200


def _owns_artifact(manifest: Dict[str, Any], manifest_path: Optional[Path] = None) -> bool:
    """Check runtime identity and task ownership, including archived own tasks and active owned artifacts."""
    from custom_tools.runtime_context import active_task_context

    agent = get_agent_ref()
    if agent is None or manifest.get("agent_id") != agent.id or manifest.get("team_id") != agent.team_id:
        return False
    task_id = manifest.get("task_id")
    current_task_id, _meta = active_task_context(agent)
    if not task_id or not current_task_id:
        return False
    if task_id == current_task_id:
        return True
    from custom_agents.access_runtime import verified_person_id

    owner = verified_person_id(agent)  # the signed context's person, never a message field
    if not owner:
        return False
    manager = agent.task_manager
    info = manager.get_task_info(task_id)
    if info is not None:
        target_owner = info.owner_person_id  # recorded at admission, like the archived row's
    else:
        archived = manager.task_archive_repository.get_archived_task(
            task_id, owner_agent_id=agent.id, include_all_agents=False,
            owner_canonical_user_id=owner,
        )
        target_owner = archived.owner_canonical_user_id if archived else None
        if target_owner is None and manifest_path is not None:
            stores = getattr(agent, "stores", None)
            repo = getattr(stores, "artifact_repository", None) if stores is not None else None
            if repo is not None:
                row = repo.get_artifact_by_path(
                    str(manifest_path),
                    team_id=str(getattr(agent, "team_id", "") or "") or None,
                    verified_person_id=owner,
                    include_soft_deleted=True,
                    include_held=True,
                    include_purged=True,
                )
                if row is not None and row.owner_agent_id == agent.id:
                    target_owner = row.owner_canonical_user_id
    return private_access(
        person_id=owner, owner_id=target_owner,
        resource_type=RESOURCE_TASK, resource_id=task_id, action=PRIVATE_READ,
        team_id=agent.team_id,
    ).allowed


def _json_result(status: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": status, "content": [{"text": json.dumps(payload, indent=2, sort_keys=True)}]}


def _deleted_under_retention(result_folder: Path) -> Optional[Dict[str, Any]]:
    """The answer for a result the cleanup deleted, else None.

    Only when the result folder's dated name is past the retention period and
    the folder itself is gone: the cleanup deletes a result as a whole. A file
    missing from a folder that still exists is an ordinary "not found".
    """

    days = retention_days_of(get_agent_ref())
    if os.path.lexists(result_folder) or not deleted_by_retention(written_at_from_name(result_folder.name), days):
        return None
    return _json_result(
        "error",
        {
            "status": "failed",
            "failure_stage": "artifact_read",
            "failure_reason": DELETED_OUTPUT_REASON,
            "message": deleted_output_note(days),
            "retryable": False,
        },
    )


def _artifact_repo_status_error(
    manifest: Path,
    *,
    already_authorized: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return a non-retryable unavailable/deleted error when the artifact repository marks this output inactive."""
    agent = get_agent_ref()
    stores = getattr(agent, "stores", None) if agent is not None else None
    repo = getattr(stores, "artifact_repository", None)
    if repo is None:
        return None
    owner: Optional[str] = None
    if not already_authorized:
        from custom_agents.access_runtime import verified_person_id

        owner = verified_person_id(agent)
    row = repo.get_artifact_by_path(
        str(manifest),
        team_id=str(getattr(agent, "team_id", "") or "") or None,
        verified_person_id=owner,
        include_soft_deleted=True,
        include_held=True,
        include_purged=True,
        system_override=already_authorized,
    )
    if row is None or row.state == STATE_ACTIVE:
        return None
    if row.state == STATE_SOFT_DELETED:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "artifact_read",
                "failure_reason": DELETED_OUTPUT_REASON,
                "message": (
                    "The saved output was deleted and is pending permanent removal. "
                    "Only its summary remains. Run the tool again if you need the content."
                ),
                "retryable": False,
            },
        )
    if row.state == STATE_HELD:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "artifact_read",
                "failure_reason": "artifact_unavailable",
                "message": "This saved output is currently held and unavailable for inspection.",
                "retryable": False,
            },
        )
    if row.state == STATE_PURGED:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "artifact_read",
                "failure_reason": DELETED_OUTPUT_REASON,
                "message": deleted_output_note(retention_days_of(agent)),
                "retryable": False,
            },
        )
    return None


def _missing_manifest(manifest: Path) -> Dict[str, Any]:
    repo_error = _artifact_repo_status_error(manifest)
    if repo_error is not None:
        return repo_error
    deleted = _deleted_under_retention(manifest.parent)
    if deleted is not None:
        return deleted
    return _json_result("error", {"status": "failed", "failure_stage": "input_validation", "failure_reason": "file_not_found", "message": f"Manifest not found: {manifest}", "retryable": True})


def _block_path_failure(manifest: Path, error: str) -> Dict[str, Any]:
    # A block lost with its whole folder since the manifest was read: the cleanup deleted the result meanwhile.
    repo_error = _artifact_repo_status_error(manifest, already_authorized=True)
    if repo_error is not None:
        return repo_error
    deleted = _deleted_under_retention(manifest.parent)
    if deleted is not None:
        return deleted
    return _json_result("error", {"status": "failed", "failure_stage": "input_validation", "failure_reason": "block_path_invalid", "message": error, "retryable": True})


def _safe_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _artifact_root() -> Path:
    """state/tool_results; this tool is the only agent-facing way to read it."""

    return runtime_layout().tool_results_dir


def _resolve_manifest(path: str) -> tuple[Optional[Path], Optional[str]]:
    raw = Path(path).expanduser()
    resolved = raw.resolve()
    # A folder, or a result folder that no longer exists (deleted under retention).
    if resolved.is_dir() or (not resolved.exists() and resolved.name != "manifest.json"):
        resolved = (resolved / "manifest.json").resolve()
    root = _artifact_root()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None, f"Path must be under {root}: {resolved}"
    if resolved.name != "manifest.json":
        return None, "Provide a manifest.json path or its containing artifact directory."
    return resolved, None


def _load_manifest(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The artifact manifest must be a JSON object.")
    return data


def _provenance_fields(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Return recorded provenance metadata fields from a manifest when present."""
    fields: Dict[str, Any] = {}
    if manifest.get("artifact_kind"):
        fields["artifact_kind"] = str(manifest["artifact_kind"])
    if "external_content_tainted" in manifest:
        fields["external_content_tainted"] = bool(manifest["external_content_tainted"])
    if "provenance_recorded_clean" in manifest:
        fields["provenance_recorded_clean"] = bool(manifest["provenance_recorded_clean"])
    if isinstance(manifest.get("taint_sources"), list):
        fields["taint_sources"] = [str(item) for item in manifest["taint_sources"] if str(item or "").strip()]
    return fields


def _manifest_summary(manifest: Dict[str, Any]) -> Dict[str, Any]:
    blocks = [
        {
            "index": block.get("index"),
            "content_type": block.get("content_type"),
            "path": block.get("path"),
            "bytes": block.get("bytes"),
            "chars": block.get("chars"),
        }
        for block in list(manifest.get("blocks") or [])[:80]
        if isinstance(block, dict)
    ]
    return {
        "manifest_version": manifest.get("manifest_version"),
        "created_at": manifest.get("created_at"),
        "reason": manifest.get("reason"),
        "task_id": manifest.get("task_id"),
        "conversation_id": manifest.get("conversation_id"),
        "tool_name": manifest.get("tool_name"),
        "tool_use_id": manifest.get("tool_use_id"),
        "original_tokens": manifest.get("original_tokens"),
        "original_chars": manifest.get("original_chars"),
        "max_tool_result_tokens_per_call": manifest.get("max_tool_result_tokens_per_call"),
        "blocks": blocks,
        "truncated_blocks": len(manifest.get("blocks") or []) > 80,
        **_provenance_fields(manifest),
    }


def _select_block(manifest: Dict[str, Any], block_index: Optional[int]) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    blocks = [block for block in manifest.get("blocks") or [] if isinstance(block, dict)]
    if not blocks:
        return None, "Manifest does not contain inspectable blocks."
    index = 0 if block_index is None else block_index
    for block in blocks:
        if int(block.get("index") or 0) == index:
            return block, None
    return None, f"Block index {index} not found."


def _resolve_block_path(block: Dict[str, Any]) -> tuple[Optional[Path], Optional[str]]:
    raw_path = block.get("path")
    if not raw_path:
        return None, "Selected block does not include a path."
    resolved = Path(str(raw_path)).expanduser().resolve()
    try:
        resolved.relative_to(_artifact_root())
    except ValueError:
        return None, f"Block path is outside tool-result artifacts: {resolved}"
    if not resolved.exists():
        return None, f"Block file not found: {resolved}"
    return resolved, None


def _is_binary_block(block: Dict[str, Any]) -> bool:
    content_type = str(block.get("content_type") or "")
    return not (content_type.startswith("text/") or content_type == "application/json")


def _text_stats(path: Path) -> tuple[int, int]:
    """Return ``(line_count, char_count)`` in one streaming UTF-8 pass."""

    lines = 0
    chars = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            lines += 1
            chars += len(line)
    return lines, chars


def _line_count(path: Path) -> int:
    return _text_stats(path)[0]


def _bounded_chars(
    path: Path,
    *,
    start_char: int,
    max_chars: int,
    total_chars: Optional[int] = None,
) -> Dict[str, Any]:
    """Read up to ``max_chars`` characters starting at 0-based ``start_char``."""

    resolved_total = _text_stats(path)[1] if total_chars is None else total_chars
    if start_char >= resolved_total:
        return {
            "start_char": start_char,
            "returned_chars": 0,
            "max_chars": max_chars,
            "total_chars": resolved_total,
            "next_char": None,
            "truncated": False,
            "text": "",
        }
    parts: list[str] = []
    remaining_skip = start_char
    remaining_read = max_chars
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while remaining_skip > 0:
            chunk = handle.read(min(_READ_CHUNK_CHARS, remaining_skip))
            if not chunk:
                break
            remaining_skip -= len(chunk)
        while remaining_read > 0:
            chunk = handle.read(min(_READ_CHUNK_CHARS, remaining_read))
            if not chunk:
                break
            parts.append(chunk)
            remaining_read -= len(chunk)
    text = "".join(parts)
    end_char = start_char + len(text)
    has_more = end_char < resolved_total
    return {
        "start_char": start_char,
        "returned_chars": len(text),
        "max_chars": max_chars,
        "total_chars": resolved_total,
        "next_char": end_char if has_more else None,
        "truncated": has_more,
        "text": text,
    }


def _bounded_lines(
    path: Path,
    *,
    start_line: int,
    max_lines: int,
    max_chars: int,
    total_chars: Optional[int] = None,
) -> Dict[str, Any]:
    lines: list[Dict[str, Any]] = []
    chars = 0
    char_pos = 0
    next_line: Optional[int] = None
    next_char: Optional[int] = None
    truncated = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            line_start_char = char_pos
            char_pos += len(line)
            if line_number < start_line:
                continue
            if len(lines) >= max_lines or chars >= max_chars:
                next_line = line_number
                next_char = line_start_char
                truncated = True
                break
            body = line.rstrip("\n")
            remaining = max_chars - chars
            if len(body) > remaining:
                chunk = body[:remaining]
                lines.append(
                    {
                        "line": line_number,
                        "text": chunk,
                        "char_offset": line_start_char,
                        "truncated": True,
                    }
                )
                chars += len(chunk)
                next_char = line_start_char + len(chunk)
                truncated = True
                break
            lines.append({"line": line_number, "text": body})
            chars += min(len(line), remaining)
    resolved_total = char_pos if (not truncated and total_chars is None) else total_chars
    result: Dict[str, Any] = {
        "start_line": start_line,
        "line_count_returned": len(lines),
        "returned_chars": chars,
        "max_lines": max_lines,
        "max_chars": max_chars,
        "next_line": next_line,
        "next_char": next_char,
        "truncated": truncated,
        "lines": lines,
    }
    if resolved_total is not None:
        result["total_chars"] = resolved_total
    return result


def _tail_lines(
    path: Path,
    *,
    line_count: int,
    total_chars: int,
    max_lines: int,
    max_chars: int,
) -> Dict[str, Any]:
    start_line = max(1, line_count - max_lines + 1)
    tail_chars = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line_number >= start_line:
                tail_chars += len(line)
    if tail_chars <= max_chars:
        return _bounded_lines(
            path,
            start_line=start_line,
            max_lines=max_lines,
            max_chars=max_chars,
            total_chars=total_chars,
        )

    start_char = max(0, total_chars - max_chars)
    page = _bounded_chars(path, start_char=start_char, max_chars=max_chars, total_chars=total_chars)
    prefix_newlines = 0
    remaining_prefix = start_char
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while remaining_prefix > 0:
            chunk = handle.read(min(_READ_CHUNK_CHARS, remaining_prefix))
            if not chunk:
                break
            prefix_newlines += chunk.count("\n")
            remaining_prefix -= len(chunk)
    first_line_num = prefix_newlines + 1
    raw_lines = page["text"].splitlines() or [""]
    lines: list[Dict[str, Any]] = []
    offset = start_char
    for idx, text in enumerate(raw_lines):
        entry: Dict[str, Any] = {"line": first_line_num + idx, "text": text}
        if idx == 0 and start_char > 0:
            entry["char_offset"] = offset
            entry["truncated"] = True
        lines.append(entry)
        offset += len(text) + 1
    return {
        "start_line": first_line_num,
        "start_char": start_char,
        "line_count_returned": len(lines),
        "returned_chars": page["returned_chars"],
        "total_chars": total_chars,
        "max_lines": max_lines,
        "max_chars": max_chars,
        "next_line": None,
        "next_char": None,
        "truncated": start_char > 0,
        "lines": lines,
    }


def _long_line_match_snippets(
    line: str,
    *,
    line_number: int,
    line_start_char: int,
    query_lower: str,
    max_entries: int,
    max_chars: int,
) -> tuple[list[Dict[str, Any]], int, bool]:
    """Extract bounded match-centered snippets from a single very long line."""

    snippets: list[Dict[str, Any]] = []
    chars_used = 0
    truncated = False
    line_lower = line.lower()
    query_len = len(query_lower)
    pos = 0
    line_len = len(line)

    while pos < line_len:
        match_pos = line_lower.find(query_lower, pos)
        if match_pos == -1:
            break
        remaining = max_chars - chars_used
        if len(snippets) >= max_entries or remaining <= 0:
            truncated = True
            break
        window = min(remaining, max(_GREP_LONG_LINE_SNIPPET_MIN, min(_GREP_LONG_LINE_SNIPPET_TARGET, max_chars)))
        window = max(window, min(remaining, query_len + 120))
        half_context = max(0, (window - query_len) // 2)
        start = max(0, match_pos - half_context)
        end = min(line_len, start + window)
        if end - start < window and start > 0:
            start = max(0, end - window)
        snippet_text = line[start:end]
        snippets.append(
            {
                "line": line_number,
                "text": snippet_text,
                "match": True,
                "line_char_offset": start,
                "char_offset": line_start_char + start,
                "line_truncated": True,
            }
        )
        chars_used += len(snippet_text)
        truncated = True
        pos = max(end, match_pos + query_len)
    return snippets, chars_used, truncated


def _append_grep_row(
    selected: list[Dict[str, Any]],
    *,
    row_line: int,
    row_text: str,
    row_match: bool,
    row_char_offset: int,
    query_lower: str,
    max_lines: int,
    max_chars: int,
    chars: int,
) -> tuple[int, bool, bool]:
    """Append one grep line (or match snippets for long lines). Returns ``(chars, truncated, stop)``."""

    if selected and selected[-1]["line"] == row_line and not selected[-1].get("line_truncated"):
        if row_match:
            selected[-1]["match"] = True
        return chars, False, False
    if len(selected) >= max_lines or chars >= max_chars:
        return chars, True, True
    remaining = max_chars - chars
    if row_match and len(row_text) > remaining:
        snippets, used, line_truncated = _long_line_match_snippets(
            row_text,
            line_number=row_line,
            line_start_char=row_char_offset,
            query_lower=query_lower,
            max_entries=max_lines - len(selected),
            max_chars=remaining,
        )
        selected.extend(snippets)
        chars += used
        return chars, line_truncated, (len(selected) >= max_lines or chars >= max_chars)
    if len(row_text) > remaining:
        selected.append(
            {
                "line": row_line,
                "text": row_text[:remaining],
                "match": row_match,
                "char_offset": row_char_offset,
                "line_truncated": True,
            }
        )
        return chars + remaining, True, True
    selected.append({"line": row_line, "text": row_text, "match": row_match})
    return chars + len(row_text), False, False


def _grep(path: Path, *, query: str, max_lines: int, max_chars: int, context_lines: int) -> Dict[str, Any]:
    if not query:
        return {"matches": [], "truncated": False, "message": "query is required for grep"}
    selected: list[Dict[str, Any]] = []
    chars = 0
    truncated = False
    stop = False
    query_lower = query.lower()
    before: deque[tuple[int, str, int]] = deque(maxlen=context_lines)
    after_remaining = 0
    char_pos = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line_start_char = char_pos
            char_pos += len(raw_line)
            line = raw_line.rstrip("\n")
            is_match = query_lower in line.lower()
            if stop:
                if is_match:
                    truncated = True
                    break
                continue
            rows: list[tuple[int, str, bool, int]] = []
            if is_match:
                rows.extend((b_line, b_text, False, b_off) for b_line, b_text, b_off in before)
                rows.append((line_number, line, True, line_start_char))
                after_remaining = context_lines
            elif after_remaining > 0:
                rows.append((line_number, line, False, line_start_char))
                after_remaining -= 1
            for row_line, row_text, row_match, row_off in rows:
                chars, row_truncated, row_stop = _append_grep_row(
                    selected,
                    row_line=row_line,
                    row_text=row_text,
                    row_match=row_match,
                    row_char_offset=row_off,
                    query_lower=query_lower,
                    max_lines=max_lines,
                    max_chars=max_chars,
                    chars=chars,
                )
                truncated = truncated or row_truncated
                if row_stop:
                    stop = True
                    break
            before.append((line_number, line, line_start_char))
    matched_lines = {item["line"] for item in selected if item["match"]}
    return {
        "query": query,
        "matches": selected,
        "match_line_count": len(matched_lines),
        "match_count": sum(1 for item in selected if item["match"]),
        "truncated": truncated,
    }


def _looks_like_json_file(path: Path) -> bool:
    if path.stat().st_size > MAX_JSON_PARSE_BYTES:
        return False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        sample = handle.read(256).lstrip()
    return bool(sample and sample[0] in "{[")


def _load_block_json(path: Path) -> tuple[bool, Any, Optional[Dict[str, Any]]]:
    if path.stat().st_size > MAX_JSON_PARSE_BYTES:
        return False, None, {
            "status": "failed",
            "failure_stage": "artifact_read",
            "failure_reason": "json_too_large",
            "message": f"JSON block exceeds the {MAX_JSON_PARSE_BYTES // (1024 * 1024)} MB parse limit; use read_chars or grep instead.",
            "retryable": False,
        }
    text = path.read_text(encoding="utf-8", errors="replace")
    ok, parsed = parse_json_text(text)
    if not ok:
        return False, None, {
            "status": "failed",
            "failure_stage": "input_validation",
            "failure_reason": "not_json",
            "message": "Selected block is not a valid JSON object or array. Use head, read_chars, or grep instead.",
            "retryable": False,
        }
    return True, parsed, None


def _json_outline_action(
    block_path: Path,
    *,
    json_path: str,
    stat: Dict[str, Any],
) -> Dict[str, Any]:
    ok, parsed, error_payload = _load_block_json(block_path)
    if not ok:
        assert error_payload is not None
        return _json_result("error", error_payload)
    _, path_error = parse_json_path(json_path)
    if path_error is not None:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "input_validation",
                "failure_reason": "invalid_json_path",
                "message": path_error,
                "retryable": True,
            },
        )
    found, target, resolve_error = resolve_json_path(parsed, json_path)
    if not found:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "input_validation",
                "failure_reason": "json_path_not_found",
                "message": resolve_error or "json_path not found.",
                "retryable": True,
            },
        )
    outline, truncated = build_json_outline(target, max_entries=_JSON_OUTLINE_MAX_ENTRIES)
    return _json_result(
        "success",
        {
            "status": "success",
            "action": "json_outline",
            **stat,
            "json_path": json_path or "$",
            "value_type": json_value_type(target),
            "json_outline": outline,
            "json_outline_truncated": truncated,
            "truncated": truncated,
        },
    )


def _read_json_action(
    block_path: Path,
    *,
    json_path: str,
    start_char: int,
    max_chars: int,
    stat: Dict[str, Any],
) -> Dict[str, Any]:
    ok, parsed, error_payload = _load_block_json(block_path)
    if not ok:
        assert error_payload is not None
        return _json_result("error", error_payload)
    _, path_error = parse_json_path(json_path)
    if path_error is not None:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "input_validation",
                "failure_reason": "invalid_json_path",
                "message": path_error,
                "retryable": True,
            },
        )
    found, target, resolve_error = resolve_json_path(parsed, json_path)
    if not found:
        return _json_result(
            "error",
            {
                "status": "failed",
                "failure_stage": "input_validation",
                "failure_reason": "json_path_not_found",
                "message": resolve_error or "json_path not found.",
                "retryable": True,
            },
        )
    rendered = serialize_json_field_value(target)
    total_chars = len(rendered)
    slice_text = rendered[start_char : start_char + max_chars] if start_char < total_chars else ""
    end_char = start_char + len(slice_text)
    has_more = end_char < total_chars
    payload: Dict[str, Any] = {
        "status": "success",
        "action": "read_json",
        **stat,
        "json_path": json_path or "$",
        "value_type": json_value_type(target),
        "start_char": start_char,
        "returned_chars": len(slice_text),
        "total_chars": total_chars,
        "max_chars": max_chars,
        "next_char": end_char if has_more else None,
        "truncated": has_more,
        "text": slice_text,
    }
    if isinstance(target, (dict, list)) and start_char == 0:
        outline, outline_truncated = build_json_outline(target, max_entries=_STAT_OUTLINE_MAX_ENTRIES)
        payload["json_outline"] = outline
        payload["json_outline_truncated"] = outline_truncated
    return _json_result("success", payload)


def _stat_action(block_path: Path, *, stat: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": "success", "action": "stat", **stat, "truncated": False}
    if _looks_like_json_file(block_path):
        ok, parsed = parse_json_text(block_path.read_text(encoding="utf-8", errors="replace"))
        if ok:
            outline, outline_truncated = build_json_outline(parsed, max_entries=_STAT_OUTLINE_MAX_ENTRIES)
            payload["is_json"] = True
            payload["json_outline"] = outline
            payload["json_outline_truncated"] = outline_truncated
            return _json_result("success", payload)
    payload["is_json"] = False
    return _json_result("success", payload)


@tool
def inspect_tool_result_artifact(
    manifest_path: str,
    block_index: Optional[int] = None,
    action: str = "manifest",
    start_line: int = 1,
    max_lines: int = DEFAULT_MAX_LINES,
    max_chars: int = DEFAULT_MAX_CHARS,
    query: str = "",
    context_lines: int = 3,
    start_char: int = 0,
    json_path: str = "",
) -> Dict[str, Any]:
    """
    Safely inspect an offloaded tool-result artifact using bounded reads.

    Actions:
    - ``manifest``: summary of the saved artifact and its blocks.
    - ``stat``: block byte, line, and character counts (plus ``json_outline`` for JSON blocks).
    - ``head`` / ``tail`` / ``read_range``: bounded line reads (reporting ``next_char`` whenever a long line is clipped).
    - ``read_chars``: bounded character-offset reads starting at 0-based ``start_char``.
    - ``grep``: case-insensitive search with match-centered snippets even inside very long single-line files.
    - ``json_outline``: list JSON field paths, types, and sizes (optionally under ``json_path``).
    - ``read_json``: read one JSON field at ``json_path`` (for example ``results[0].markdown.raw_markdown``), decoded verbatim when it is a string, paginated with ``start_char`` and ``max_chars``.

    This tool never returns binary block content and enforces hard line and
    character limits (up to 12,000 characters per call). Saved results are
    deleted after the team's retention period; for one deleted that way the
    answer says so (``failure_reason="deleted_by_retention"``, not retryable):
    run the original tool again if you still need the content.
    """
    manifest, error = _resolve_manifest(manifest_path)
    if error:
        return _json_result("error", {"status": "failed", "failure_stage": "input_validation", "failure_reason": "path_outside_artifacts", "message": error, "retryable": False})
    assert manifest is not None
    if not manifest.exists():
        return _missing_manifest(manifest)

    action = (action or "manifest").strip().lower()
    max_lines = _safe_int(max_lines, default=DEFAULT_MAX_LINES, minimum=1, maximum=HARD_MAX_LINES)
    max_chars = _safe_int(max_chars, default=DEFAULT_MAX_CHARS, minimum=200, maximum=HARD_MAX_CHARS)
    start_line = _safe_int(start_line, default=1, minimum=1, maximum=10_000_000)
    start_char = _safe_int(start_char, default=0, minimum=0, maximum=_MAX_START_CHAR)
    context_lines = _safe_int(context_lines, default=3, minimum=0, maximum=HARD_CONTEXT_LINES)

    try:
        data = _load_manifest(manifest)
    except Exception as exc:
        return _json_result("error", {"status": "failed", "failure_stage": "manifest_read", "failure_reason": "invalid_manifest", "message": str(exc), "retryable": False})

    if not _owns_artifact(data, manifest):
        return _json_result("error", {"status": "failed", "failure_reason": "artifact_owner_required", "message": "Only this agent's tool results for the current task owner are available.", "retryable": False})

    repo_status_error = _artifact_repo_status_error(manifest, already_authorized=True)
    if repo_status_error is not None:
        return repo_status_error

    origin_tool_name = str(data.get("tool_name") or "").strip()

    if action == "manifest":
        return _json_result("success", {"status": "success", "action": action, "manifest_path": str(manifest), **_manifest_summary(data)})

    block, error = _select_block(data, block_index)
    if error:
        return _json_result("error", {"status": "failed", "failure_stage": "input_validation", "failure_reason": "block_not_found", "message": error, "retryable": True})
    assert block is not None
    block_path, error = _resolve_block_path(block)
    if error:
        return _block_path_failure(manifest, error)
    assert block_path is not None
    if not block_path.is_relative_to(manifest.parent):
        return _json_result("error", {"status": "failed", "failure_reason": "block_path_invalid", "message": "Artifact blocks must remain in their manifest directory.", "retryable": False})

    stat = {
        "tool_name": origin_tool_name,
        "block_index": block.get("index"),
        "content_type": block.get("content_type"),
        "path": str(block_path),
        "file_bytes": block_path.stat().st_size,
        "is_binary": _is_binary_block(block),
        **_provenance_fields(data),
    }
    if _is_binary_block(block):
        return _json_result("success", {"status": "success", "action": action, **stat, "message": "Binary block content is not returned inline."})
    line_count, char_count = _text_stats(block_path)
    stat["line_count"] = line_count
    stat["char_count"] = char_count

    return _dispatch_text_action(
        action=action,
        block_path=block_path,
        stat=stat,
        line_count=line_count,
        char_count=char_count,
        start_line=start_line,
        start_char=start_char,
        max_lines=max_lines,
        max_chars=max_chars,
        query=query,
        context_lines=context_lines,
        json_path=json_path,
    )


def _dispatch_text_action(
    *,
    action: str,
    block_path: Path,
    stat: Dict[str, Any],
    line_count: int,
    char_count: int,
    start_line: int,
    start_char: int,
    max_lines: int,
    max_chars: int,
    query: str,
    context_lines: int,
    json_path: str,
) -> Dict[str, Any]:
    if action == "stat":
        return _stat_action(block_path, stat=stat)
    if action == "head":
        payload = {"status": "success", "action": action, **stat, **_bounded_lines(block_path, start_line=1, max_lines=max_lines, max_chars=max_chars, total_chars=char_count)}
        return _json_result("success", payload)
    if action == "tail":
        payload = {"status": "success", "action": action, **stat, **_tail_lines(block_path, line_count=line_count, total_chars=char_count, max_lines=max_lines, max_chars=max_chars)}
        return _json_result("success", payload)
    if action == "read_range":
        if start_char > 0 and start_line > 1:
            return _json_result(
                "error",
                {
                    "status": "failed",
                    "failure_stage": "input_validation",
                    "failure_reason": "conflicting_offsets",
                    "message": "Pass either start_line (for line reads) or start_char (or action='read_chars') for character-offset reads, not both.",
                    "retryable": True,
                },
            )
        if start_char > 0:
            payload = {"status": "success", "action": action, **stat, **_bounded_chars(block_path, start_char=start_char, max_chars=max_chars, total_chars=char_count)}
            return _json_result("success", payload)
        payload = {"status": "success", "action": action, **stat, **_bounded_lines(block_path, start_line=start_line, max_lines=max_lines, max_chars=max_chars, total_chars=char_count)}
        return _json_result("success", payload)
    if action == "read_chars":
        payload = {"status": "success", "action": action, **stat, **_bounded_chars(block_path, start_char=start_char, max_chars=max_chars, total_chars=char_count)}
        return _json_result("success", payload)
    if action == "grep":
        payload = {"status": "success", "action": action, **stat, **_grep(block_path, query=query, max_lines=max_lines, max_chars=max_chars, context_lines=context_lines)}
        return _json_result("success", payload)
    if action == "json_outline":
        return _json_outline_action(block_path, json_path=json_path, stat=stat)
    if action == "read_json":
        return _read_json_action(block_path, json_path=json_path, start_char=start_char, max_chars=max_chars, stat=stat)
    return _json_result(
        "error",
        {
            "status": "failed",
            "failure_stage": "input_validation",
            "failure_reason": "unsupported_action",
            "message": "action must be one of: manifest, stat, head, tail, read_range, read_chars, grep, json_outline, read_json",
            "retryable": True,
        },
    )
