"""
Project-local file tools with direct, non-interactive behavior.

The stock Strands file helpers are exposed through module-style tool specs and
some include approval-oriented wording that makes agent behavior less
deterministic in live automation. These wrappers read and write UTF-8 text
files through the agent file library (``custom_tools.file_access``), which
checks the path for the task and never follows a link.
"""

import difflib
import json
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Dict
from urllib.parse import quote

from strands import tool

from ua_kernel import safe_open
from ua_kernel.agent_constants import AGENT_ROLE_SYSTEM
from access_control.ownership import RESOURCE_FILE_PATH, WORKSPACE_FILE_READ, private_access
from ua_kernel.safe_open import UnsafePath
from access_control.sensitive_paths import SENSITIVE_PATH_DENIED, is_sensitive_path
from custom_tools import file_access
from custom_tools.file_change_ledger import (
    checked_move_file,
    checked_write_text,
    file_refusal_result,
)
from ua_kernel.ports.folder_sandbox import PathPolicyError
from storage.change_ledger import ChangeRefused
from custom_tools.runtime_context import get_agent_ref
from runtime_settings.network import website_base_url
from custom_tools.workspace_scope import current_workspace_scope
from ua_kernel.instance_layout import (
    AGENTS_DIRNAME,
    TEAM_DIRNAME,
    USERS_DIRNAME,
    WorkspaceScope,
    is_hidden_workspace_tooling_path,
    workspace_download_content_type,
)

logger = logging.getLogger(__name__)

_SAFE_OPEN_REASON_CODES = {
    safe_open.REASON_LINK: file_access.LINK_NOT_FOLLOWED,
    safe_open.REASON_SEVERAL_LINKS: file_access.SEVERAL_HARD_LINKS,
    safe_open.REASON_NOT_REGULAR_FILE: file_access.NOT_A_REGULAR_FILE,
    safe_open.REASON_NOT_DIRECTORY: file_access.NOT_A_FOLDER,
}


class _WorkspaceLinkRefused(RuntimeError):
    """Refusal specific to workspace download-link eligibility."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


def _tool_result(status: str, text: str) -> Dict[str, Any]:
    return {
        "status": status,
        "content": [{"text": text}],
    }


def _path_policy_result(requested_path: str, exc: PathPolicyError) -> Dict[str, Any]:
    """Report a path-policy denial with its reason code."""

    logger.warning(
        "File tool path denied. event=file_tool_path_denied reason_code=%s path=%s",
        exc.reason_code,
        requested_path,
    )
    result = _tool_result("error", f"Access to {requested_path} is not allowed: {exc}")
    result["reason_code"] = exc.reason_code
    return result


_EDIT_MATCH_LIMIT = 100
_CLOSEST_REGION_CANDIDATES = 15
_CLOSEST_REGION_MAX_DISPLAY_LINES = 30
_EDIT_TOKEN_RE = re.compile(r"\w+")

_FILE_EDIT_INPUT_SCHEMA: Dict[str, Any] = {
    "json": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the existing UTF-8 text file to edit.",
            },
            "edits": {
                "type": "array",
                "description": "Ordered list of exact replacements, each with old_text and new_text.",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text to replace (must match once).",
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text.",
                        },
                    },
                    "required": ["old_text", "new_text"],
                    "additionalProperties": False,
                },
            },
            "old_text": {
                "type": "string",
                "description": "Exact existing text to replace (shorthand for one edit).",
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text (used with old_text).",
            },
        },
        "required": ["path"],
    }
}


class _FileEditFailed(ValueError):
    """Raised when one edit in ``file_edit`` cannot be applied unambiguously."""


def _validate_line_bound(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= 1 (got {value!r}).")
    if value < 1:
        raise ValueError(f"{name} must be >= 1 (got {value}).")
    return value


def _normalize_shorthand_edit(old_text: str | None, new_text: str | None) -> list[tuple[str, str]]:
    if old_text is None or new_text is None:
        raise _FileEditFailed("Provide edits or both old_text and new_text.")
    if not isinstance(old_text, str) or not isinstance(new_text, str):
        raise _FileEditFailed("old_text and new_text must be strings.")
    if not old_text:
        raise _FileEditFailed("old_text must be non-empty.")
    return [(old_text, new_text)]


def _normalize_edit_entry(index: int, entry: Any) -> tuple[str, str]:
    if not isinstance(entry, Mapping):
        raise _FileEditFailed(f"Edit {index} must be an object with old_text and new_text.")
    entry_old = entry.get("old_text")
    entry_new = entry.get("new_text")
    if not isinstance(entry_old, str) or not isinstance(entry_new, str):
        raise _FileEditFailed(f"Edit {index} must provide string old_text and new_text.")
    if not entry_old:
        raise _FileEditFailed(f"Edit {index} has empty old_text; old_text must be non-empty.")
    return entry_old, entry_new


def _normalize_file_edits(
    edits: list[dict[str, str]] | dict[str, str] | None,
    old_text: str | None,
    new_text: str | None,
) -> list[tuple[str, str]]:
    if edits is not None and (old_text is not None or new_text is not None):
        raise _FileEditFailed("Pass either edits or old_text/new_text, not both.")
    if edits is None:
        return _normalize_shorthand_edit(old_text, new_text)
    if isinstance(edits, Mapping):
        raw_entries: list[Any] = [edits]
    elif isinstance(edits, list):
        raw_entries = edits
    else:
        raise _FileEditFailed("edits must be a list of {old_text, new_text} objects.")
    if not raw_entries:
        raise _FileEditFailed("edits must contain at least one {old_text, new_text} object.")
    return [_normalize_edit_entry(index, entry) for index, entry in enumerate(raw_entries, start=1)]


def _find_overlapping_positions(
    haystack: str, needle: str, *, limit: int = _EDIT_MATCH_LIMIT
) -> tuple[list[int], bool]:
    """Find overlapping start offsets of ``needle`` in ``haystack`` up to ``limit``."""

    positions: list[int] = []
    search_from = 0
    while True:
        found = haystack.find(needle, search_from)
        if found == -1:
            return positions, False
        positions.append(found)
        if len(positions) > limit:
            return positions[:limit], True
        search_from = found + 1


def _region_uses_crlf(content: str, start: int, end: int) -> bool:
    """Whether the matched span or its enclosing line uses CRLF endings."""

    if "\r\n" in content[start:end]:
        return True
    next_nl = content.find("\n", end)
    if next_nl != -1:
        return next_nl > 0 and content[next_nl - 1] == "\r"
    prev_nl = content.rfind("\n", 0, start)
    return prev_nl > 0 and content[prev_nl - 1] == "\r"


def _score_line(line: str, needle_stripped: set[str], needle_tokens: set[str]) -> float:
    stripped = line.strip().lower()
    if not stripped:
        return 0.0
    score = 3.0 if stripped in needle_stripped else 0.0
    if not needle_tokens:
        return score
    tokens = set(_EDIT_TOKEN_RE.findall(stripped))
    if not tokens:
        return score
    return score + (len(tokens & needle_tokens) / len(tokens))


def _pick_spaced_starts(scored_starts: list[tuple[float, int]], window_len: int) -> list[int]:
    min_gap = max(1, window_len // 2)
    chosen: list[int] = []
    for score, start in scored_starts:
        if score <= 0 and chosen:
            break
        if any(abs(start - prev) < min_gap for prev in chosen):
            continue
        chosen.append(start)
        if len(chosen) >= _CLOSEST_REGION_CANDIDATES:
            break
    return chosen or [0]


def _candidate_window_starts(
    doc_lines: list[str], needle_lines: list[str], window_len: int
) -> list[int]:
    """Pick top candidate window start indices in O(N) via line and token overlap."""

    needle_stripped = {line.strip().lower() for line in needle_lines if line.strip()}
    needle_tokens = set(_EDIT_TOKEN_RE.findall(" ".join(needle_lines).lower()))
    line_scores = [_score_line(line, needle_stripped, needle_tokens) for line in doc_lines]

    window_count = max(1, len(doc_lines) - window_len + 1)
    running = sum(line_scores[:window_len])
    scored_starts: list[tuple[float, int]] = [(running, 0)]
    for start in range(1, window_count):
        running += line_scores[start + window_len - 1] - line_scores[start - 1]
        scored_starts.append((running, start))

    scored_starts.sort(key=lambda item: (-item[0], item[1]))
    return _pick_spaced_starts(scored_starts, window_len)


def _format_closest_region(content: str, old_text: str) -> str:
    """Return a bounded numbered snippet around the closest matching lines for a missed edit."""

    doc_lines = content.splitlines()
    if not doc_lines:
        return " (file is empty)"
    needle_lines = old_text.splitlines() or [old_text]
    window_len = max(1, min(len(needle_lines), len(doc_lines)))
    needle_raw = "\n".join(needle_lines)
    needle_norm = "\n".join(line.strip() for line in needle_lines)

    best_start = 0
    best_score = -1.0
    for start in _candidate_window_starts(doc_lines, needle_lines, window_len):
        window = doc_lines[start : start + window_len]
        raw_ratio = difflib.SequenceMatcher(None, needle_raw, "\n".join(window)).ratio()
        norm_ratio = difflib.SequenceMatcher(
            None, needle_norm, "\n".join(line.strip() for line in window)
        ).ratio()
        score = max(raw_ratio, norm_ratio)
        if score > best_score:
            best_score = score
            best_start = start

    if best_score <= 0.0:
        return ""
    max_body = max(1, _CLOSEST_REGION_MAX_DISPLAY_LINES - 4)
    ctx_start = max(0, best_start - 2)
    ctx_end = min(len(doc_lines), best_start + min(window_len, max_body) + 2)
    numbered = "\n".join(f"{idx + 1}: {doc_lines[idx]}" for idx in range(ctx_start, ctx_end))
    return f"\nClosest region (lines {ctx_start + 1}-{ctx_end}):\n{numbered}"


def _apply_single_edit(
    content: str,
    old_text: str,
    new_text: str,
    *,
    edit_index: int,
    path_display: str,
) -> tuple[str, int]:
    """Apply one exact replacement, preserving untouched line endings and CRLF where matched."""

    positions, capped = _find_overlapping_positions(content, old_text)
    matched_needle = old_text
    used_crlf_fallback = False
    if not positions and "\r\n" in content and "\n" in old_text and "\r\n" not in old_text:
        crlf_old = old_text.replace("\n", "\r\n")
        positions, capped = _find_overlapping_positions(content, crlf_old)
        if positions:
            matched_needle = crlf_old
            used_crlf_fallback = True

    if not positions:
        hint = _format_closest_region(content, old_text)
        raise _FileEditFailed(f"Edit {edit_index} failed: old_text not found in {path_display}.{hint}")
    if len(positions) > 1:
        count_label = f"more than {_EDIT_MATCH_LIMIT}" if capped else str(len(positions))
        sample_lines = ", ".join(str(content.count("\n", 0, pos) + 1) for pos in positions[:5])
        if len(positions) > 5 or capped:
            sample_lines = f"{sample_lines}, ..."
        raise _FileEditFailed(
            f"Edit {edit_index} failed: old_text matched {count_label} times in {path_display} "
            f"(lines {sample_lines}); include more surrounding context so it matches once."
        )

    pos = positions[0]
    end = pos + len(matched_needle)
    line_no = content.count("\n", 0, pos) + 1
    if used_crlf_fallback:
        replacement = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
    elif "\n" in new_text and "\r\n" not in new_text and _region_uses_crlf(content, pos, end):
        replacement = new_text.replace("\n", "\r\n")
    else:
        replacement = new_text
    return f"{content[:pos]}{replacement}{content[end:]}", line_no


def _format_paged_read(page: file_access.TextLineRange, effective_start: int) -> str:
    if page.total_lines == 0:
        return f"Path: {page.location.path}\nlines 0-0 of 0 (file is empty)"
    if not page.lines:
        return (
            f"Path: {page.location.path}\nlines none (requested start_line={effective_start}; "
            f"file has {page.total_lines} lines)"
        )
    first_line = page.lines[0][0]
    last_line = page.lines[-1][0]
    numbered = "\n".join(f"{line_no}: {line}" for line_no, line in page.lines)
    if last_line < page.total_lines:
        header = (
            f"Path: {page.location.path}\n"
            f"lines {first_line}-{last_line} of {page.total_lines}; "
            f"pass start_line={last_line + 1} to continue"
        )
    else:
        header = f"Path: {page.location.path}\nlines {first_line}-{last_line} of {page.total_lines}"
    return f"{header}\n\n{numbered}"


def _read_paged_file(path: str, start_line: int | None, end_line: int | None) -> Dict[str, Any]:
    try:
        validated_start = _validate_line_bound("start_line", start_line)
        validated_end = _validate_line_bound("end_line", end_line)
    except ValueError as exc:
        return _tool_result("error", str(exc))

    effective_start = 1 if validated_start is None else validated_start
    if validated_end is not None and validated_end < effective_start:
        return _tool_result(
            "error",
            f"end_line ({validated_end}) must be >= start_line ({effective_start}).",
        )

    try:
        page = file_access.read_text_lines(
            path,
            start_line=effective_start,
            end_line=validated_end,
        )
    except PathPolicyError as exc:
        return _path_policy_result(path, exc)
    except FileNotFoundError:
        return _tool_result("error", f"File not found: {path}")
    except Exception as exc:
        return _tool_result("error", f"Failed to read {path}: {exc}")
    return _tool_result("success", _format_paged_read(page, effective_start))


@tool
def file_read(
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> Dict[str, Any]:
    """
    Read a UTF-8 text file (whole file or a 1-indexed inclusive line range).

    Use this to inspect source files, templates, configs, or generated output.
    Pass start_line and/or end_line (1-indexed, inclusive) to read a numbered
    line range without loading a large file all at once.
    """
    if start_line is not None or end_line is not None:
        return _read_paged_file(path, start_line, end_line)
    try:
        location, content = file_access.read_text(path)
    except PathPolicyError as exc:
        return _path_policy_result(path, exc)
    except FileNotFoundError:
        return _tool_result("error", f"File not found: {path}")
    except Exception as exc:
        return _tool_result("error", f"Failed to read {path}: {exc}")
    return _tool_result("success", f"Path: {location.path}\n\n{content}")


@tool(inputSchema=_FILE_EDIT_INPUT_SCHEMA)
def file_edit(
    path: str,
    edits: list[dict[str, str]] | dict[str, str] | None = None,
    old_text: str | None = None,
    new_text: str | None = None,
) -> Dict[str, Any]:
    """
    Apply targeted exact text replacements to an existing UTF-8 file atomically.

    Prefer this over file_write when changing parts of an existing file. Pass
    edits=[{"old_text": ..., "new_text": ...}] for one or more ordered edits, or
    old_text and new_text for a single replacement. Every old_text must match
    exactly once; if any edit fails, the file is left unchanged.
    """
    try:
        edit_pairs = _normalize_file_edits(edits, old_text, new_text)
    except _FileEditFailed as exc:
        return _tool_result("error", str(exc))

    try:
        location, content = file_access.read_text(path, for_write=True)
    except PathPolicyError as exc:
        return _path_policy_result(path, exc)
    except FileNotFoundError:
        return _tool_result("error", f"File not found: {path}")
    except Exception as exc:
        return _tool_result("error", f"Failed to read {path}: {exc}")

    working = content
    matched_lines: list[int] = []
    try:
        for index, (target_old, target_new) in enumerate(edit_pairs, start=1):
            working, line_no = _apply_single_edit(
                working,
                target_old,
                target_new,
                edit_index=index,
                path_display=str(location.path),
            )
            matched_lines.append(line_no)
    except _FileEditFailed as exc:
        return _tool_result("error", str(exc))

    try:
        written_location = checked_write_text(path, working, create_directories=False)
    except ChangeRefused as refusal:
        return file_refusal_result(refusal)
    except PathPolicyError as exc:
        return _path_policy_result(path, exc)
    except Exception as exc:
        return _tool_result("error", f"Failed to write {path}: {exc}")

    bytes_written = len(working.encode("utf-8"))
    lines_summary = ", ".join(str(line_no) for line_no in matched_lines)
    return _tool_result(
        "success",
        f"Applied {len(edit_pairs)} edit(s) to {written_location.path} "
        f"(lines {lines_summary}; {bytes_written} bytes)",
    )


@tool
def file_write(path: str, content: str, create_directories: bool = True) -> Dict[str, Any]:
    """
    Create or overwrite a UTF-8 text file without interactive confirmation.

    Use this for source code, templates, configs, and README files. Prefer this
    over shell redirection when you need to create or update file contents.
    """
    try:
        location = checked_write_text(path, content, create_directories=create_directories)
    except ChangeRefused as refusal:
        return file_refusal_result(refusal)
    except PathPolicyError as exc:
        return _path_policy_result(path, exc)
    except Exception as exc:
        return _tool_result("error", f"Failed to write {path}: {exc}")

    bytes_written = len(content.encode("utf-8"))
    return _tool_result("success", f"Wrote {bytes_written} bytes to {location.path}")


@tool
def file_move(source: str, destination: str, keep_original: bool = False) -> Dict[str, Any]:
    """
    Move (or with keep_original=True, copy) one file to another folder you may write.

    Use it to hand a finished file to the shared team/ folder, or to put a file
    into a folder someone shared with the person you work for. destination is
    the new file's full path; an existing file there is never overwritten.
    Moving to another person's own folder needs them to share a folder with
    the person you work for (or the person sends it with /send in chat).
    """
    try:
        origin, target = checked_move_file(source, destination, keep_original=keep_original)
    except ChangeRefused as refusal:
        return file_refusal_result(refusal)
    except PathPolicyError as exc:
        return _path_policy_result(f"{source} -> {destination}", exc)
    except FileNotFoundError:
        return _tool_result("error", f"File not found: {source}")
    except Exception as exc:
        return _tool_result("error", f"Failed to move {source} to {destination}: {exc}")
    action = "Copied" if keep_original else "Moved"
    return _tool_result("success", f"{action} {origin.path} to {target.path}")


def _verified_task_identity(agent: Any) -> tuple[bool, Any, Any]:
    """Return ``(verified, agent_principal, person_principal)`` for the active task."""

    if agent is None:
        return False, None, None
    from access_control.identity import IdentityRejected
    from custom_agents.access_runtime import runtime_access, task_access

    try:
        principal, person, _task_id = task_access(agent, runtime_access(agent))
    except (IdentityRejected, RuntimeError) as exc:
        logger.warning(
            "Workspace file link task identity could not be verified. "
            "event=workspace_file_link_identity_unverified agent_id=%s error=%s",
            getattr(agent, "id", None),
            exc,
        )
        return False, None, None
    return True, principal, person


def _enter_workspaces(
    candidate: Path, real_workspaces: Path, raw: str
) -> tuple[Path, tuple[str, ...]]:
    """Find the first prefix of an absolute path that lands on ``real_workspaces``."""

    acc = Path(candidate.anchor)
    parts = candidate.parts[1:]
    if Path(os.path.realpath(acc)) == real_workspaces and not acc.is_symlink():
        return real_workspaces, parts
    for index, part in enumerate(parts):
        acc = acc / part
        if Path(os.path.realpath(acc)) != real_workspaces:
            continue
        if acc.is_symlink():
            break
        return real_workspaces, parts[index + 1 :]
    raise PathPolicyError(
        f"Symbolic links cannot be shared as workspace download links: {raw}",
        reason_code=file_access.LINK_NOT_FOLLOWED,
    )


def _check_no_workspace_symlink(
    raw: str, scope: WorkspaceScope, real_workspaces: Path
) -> None:
    """Refuse any symbolic link traversed inside (or entering) ``workspaces/``."""

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        current = scope.home
        rel_parts = candidate.parts
    else:
        current, rel_parts = _enter_workspaces(candidate, real_workspaces, raw)
    for part in rel_parts:
        if part == ".":
            continue
        if part == "..":
            if current.is_symlink():
                raise PathPolicyError(
                    f"Symbolic links cannot be shared as workspace download links: {raw}",
                    reason_code=file_access.LINK_NOT_FOLLOWED,
                )
            current = current.parent
            continue
        current = current / part
        if current.is_symlink():
            raise PathPolicyError(
                f"Symbolic links cannot be shared as workspace download links: {raw}",
                reason_code=file_access.LINK_NOT_FOLLOWED,
            )


def _check_no_person_area(top: str, *, verified: bool, principal: Any) -> None:
    """Enforce area eligibility when the task has no verified person."""

    if top == TEAM_DIRNAME:
        return
    if not verified:
        raise _WorkspaceLinkRefused(
            "not_downloadable_location",
            "Download links for personal folders or agents/ require a verified task identity.",
        )
    if top == AGENTS_DIRNAME and getattr(principal, "role", None) == AGENT_ROLE_SYSTEM:
        return
    logger.warning(
        "Workspace file link refused for task without a verified person. "
        "event=workspace_file_link_unverified_person agent_role=%s area=%s",
        getattr(principal, "role", None),
        top,
    )
    raise _WorkspaceLinkRefused(
        "not_downloadable_location",
        "Only verified system tasks can create agents/ download links without a person; "
        "personal folder links require a task running for that person.",
    )


def _check_downloadable_area(
    workspace_parts: tuple[str, ...],
    workspace_path: str,
    agent: Any,
) -> None:
    """Confirm the gateway download endpoint will serve ``workspace_path`` to the task's person."""

    top = workspace_parts[0]
    min_depth = 3 if top == USERS_DIRNAME else 2
    if top not in {USERS_DIRNAME, TEAM_DIRNAME, AGENTS_DIRNAME} or len(workspace_parts) < min_depth:
        raise _WorkspaceLinkRefused(
            "not_downloadable_location",
            "Only files inside your own folder, team/, or agents/ can have workspace download links.",
        )
    verified, principal, person = _verified_task_identity(agent)
    if person is None:
        _check_no_person_area(top, verified=verified, principal=principal)
        return
    decision = private_access(
        person_id=person.person_id,
        owner_id=None,
        resource_type=RESOURCE_FILE_PATH,
        resource_id=f"workspace/{workspace_path}",
        action=WORKSPACE_FILE_READ,
        team_id=person.team_id,
        roles=person.roles,
    )
    if not decision.allowed:
        if top == AGENTS_DIRNAME:
            raise _WorkspaceLinkRefused(
                "not_downloadable_location",
                "Files in agents/ can only be downloaded by administrators. "
                "Copy the file to the person's folder or team/ to share a download link.",
            )
        raise _WorkspaceLinkRefused(
            "not_downloadable_location",
            "Download links are only available for files in the person's own folder, team/, "
            "or (for administrators) agents/. Files in another person's folder cannot be "
            "downloaded through workspace links yet.",
        )


def _reopen_in_workspace(
    real_workspaces: Path,
    workspace_parts: tuple[str, ...],
    expected_stat: os.stat_result,
) -> os.stat_result:
    """Re-verify link-safety from ``workspaces/`` down through ``workspace_parts``."""

    try:
        with safe_open.opened_file(real_workspaces, workspace_parts) as (_fd, opened_stat):
            if (
                opened_stat.st_dev != expected_stat.st_dev
                or opened_stat.st_ino != expected_stat.st_ino
            ):
                raise PathPolicyError(
                    "The target file changed while verifying its download link.",
                    reason_code=file_access.UNSAFE_PATH,
                )
            return opened_stat
    except UnsafePath as exc:
        if exc.reason == safe_open.REASON_NOT_FOUND:
            raise FileNotFoundError(f"Not found: {'/'.join(workspace_parts)}") from exc
        raise PathPolicyError(
            str(exc),
            reason_code=_SAFE_OPEN_REASON_CODES.get(exc.reason, file_access.UNSAFE_PATH),
        ) from exc


def _resolve_download_target(
    raw_path: str,
    *,
    agent: Any,
) -> tuple[tuple[str, ...], os.stat_result]:
    """Validate ``raw_path`` through ``file_access`` and gateway download rules."""

    location, file_stat = file_access.inspect_regular_file(raw_path, agent=agent)
    scope = current_workspace_scope(agent)
    real_workspaces = Path(os.path.realpath(scope.workspaces_dir))
    try:
        workspace_parts = location.path.relative_to(real_workspaces).parts
    except ValueError as exc:
        raise _WorkspaceLinkRefused(
            "not_downloadable_location",
            "Only files inside the workspace (the person's folder, team/, or agents/) can "
            "have download links. Host data folders and skill folders are not served by the "
            "workspace download endpoint.",
        ) from exc
    if not workspace_parts:
        raise _WorkspaceLinkRefused(
            "not_downloadable_location",
            "Name a file inside the workspace, not the workspace root folder.",
        )
    if any("\\" in part for part in workspace_parts):
        raise _WorkspaceLinkRefused(
            "unsafe_workspace_path",
            "Workspace file names containing backslashes cannot be downloaded through workspace links.",
        )
    _check_no_workspace_symlink(raw_path, scope, real_workspaces)
    if is_hidden_workspace_tooling_path(workspace_parts):
        raise _WorkspaceLinkRefused(
            "hidden_workspace_path",
            "Files inside hidden tooling folders (.git, .hg, .svn, .venv, __pycache__, "
            "node_modules) cannot be shared as workspace download links.",
        )
    if is_sensitive_path(PurePosixPath(*workspace_parts)):
        raise PathPolicyError(
            f"Sensitive path is blocked: {'/'.join(workspace_parts)}",
            reason_code=SENSITIVE_PATH_DENIED,
        )
    workspace_path = "/".join(workspace_parts)
    _check_downloadable_area(workspace_parts, workspace_path, agent)
    verified_stat = _reopen_in_workspace(real_workspaces, workspace_parts, file_stat)
    return workspace_parts, verified_stat


@tool
def workspace_file_link(path: str) -> Dict[str, Any]:
    """
    Build authenticated download and Workspace Files view links for a workspace file.

    Use this whenever the person asks for a link to a file you saved or downloaded
    in their workspace, or when a file is large (for example audio, video, archives,
    or multi-megabyte documents) instead of attaching the whole file in chat.

    Relative paths resolve against the current task's working folder (the person's
    private folder); pass the full path for files in team/ or (for administrators)
    agents/. Returns JSON with download_url, view_url, workspace_path, filename,
    size_bytes, and content_type.
    """
    cleaned_path = str(path or "").strip()
    if not cleaned_path or "\x00" in cleaned_path:
        logger.warning(
            "Workspace file link refused. event=workspace_file_link_refused "
            "reason_code=invalid_path path=%r",
            path,
        )
        result = _tool_result("error", "Provide a valid path to a file inside the workspace.")
        result["reason_code"] = "invalid_path"
        return result

    agent = get_agent_ref()
    try:
        workspace_parts, verified_stat = _resolve_download_target(cleaned_path, agent=agent)
    except PathPolicyError as exc:
        logger.warning(
            "Workspace file link refused. event=workspace_file_link_refused "
            "reason_code=%s path=%s",
            exc.reason_code,
            cleaned_path,
        )
        return _path_policy_result(cleaned_path, exc)
    except _WorkspaceLinkRefused as exc:
        logger.warning(
            "Workspace file link refused. event=workspace_file_link_refused "
            "reason_code=%s path=%s",
            exc.reason_code,
            cleaned_path,
        )
        result = _tool_result("error", str(exc))
        result["reason_code"] = exc.reason_code
        return result
    except FileNotFoundError:
        logger.warning(
            "Workspace file link refused. event=workspace_file_link_refused "
            "reason_code=not_found path=%s",
            cleaned_path,
        )
        result = _tool_result("error", f"File not found: {cleaned_path}")
        result["reason_code"] = "not_found"
        return result
    except Exception as exc:
        logger.warning(
            "Workspace file link failed. event=workspace_file_link_failed path=%s error=%s",
            cleaned_path,
            exc,
        )
        return _tool_result("error", f"Could not build a download link for {cleaned_path}: {exc}")

    workspace_path = "/".join(workspace_parts)
    filename = workspace_parts[-1]
    encoded_path = quote(workspace_path, safe="-_.~")
    base_url = website_base_url()
    payload = {
        "content_type": workspace_download_content_type(filename),
        "download_url": f"{base_url}/api/web-chat/workspace/download?path={encoded_path}",
        "filename": filename,
        "size_bytes": verified_stat.st_size,
        "view_url": f"{base_url}/webchat?view=files&path={encoded_path}",
        "workspace_path": workspace_path,
    }
    return _tool_result("success", json.dumps(payload, indent=2, sort_keys=True))
