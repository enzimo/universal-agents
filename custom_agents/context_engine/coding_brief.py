"""Deterministic, pure-Python Layer-4 coding workspace and verification brief.

Builds a bounded snapshot of workspace/git state and recent verification
outcomes for coding turns without spawning any OS subprocesses:
- Git branch, short HEAD commit, and bounded v2/v3 ``.git/index`` stat scan
  delegated to ``custom_agents.context_engine._git_workspace`` strictly within
  the verified ``WorkspaceScope``.
- Changed files collected primarily from the current task's recorded file
  writes/moves in ``task.execution_history`` (``turn_work_before_wait`` tool
  calls for ``file_write``, ``file_edit``, ``file_move``, and ``python_env`` writes).
- Recent verification command and result extracted from ``turn_work_before_wait``
  ``shell`` / ``python_env`` tool call records or structured
  ``verification_command`` history details, redacted defensively before render
  and prioritized ahead of long file lists within the token budget.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any, Optional

from custom_agents.context_engine._git_workspace import (
    MAX_CHANGED_FILES,
    discover_repo_root,
    is_within_roots,
    read_git_head,
    read_index_modified_files,
    resolve_git_dirs,
)
from custom_agents.context_engine.layer2_snapshot import neutralize_context_delta_tags
from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_work_notes import (
    TURN_WORK_EVENT,
    VERIFICATION_TOOLS as _VERIFICATION_TOOLS,
    classify_python_env_path,
    is_verification_command,
    redact_coding_text,
)
from custom_agents.verified_sender import render_fenced_message_content, sanitize_single_line_metadata
from ua_kernel.instance_layout import WorkspaceScope

_LOGGER = logging.getLogger(__name__)

DEFAULT_CODING_BRIEF_MAX_TOKENS = 240
MAX_VERIFICATION_ITEMS = 2

_FILE_MUTATION_TOOLS = frozenset({"file_write", "file_edit", "file_move", "python_env"})
_PATH_FIELD_RE = re.compile(
    r"""["'](?:path|file_path|destination|dest|target_path)["']\s*:\s*["']([^"'\n]{1,240})["']"""
)


@dataclass(frozen=True)
class VerificationSummary:
    """Most recent verification/test command and outcome recorded on the task."""

    tool: str
    command: str
    status: str
    result_preview: str = ""


@dataclass(frozen=True)
class CodingWorkspaceState:
    """Bounded deterministic snapshot of git/workspace and verification state."""

    branch: Optional[str] = None
    head_sha: Optional[str] = None
    repo_rel_path: Optional[str] = None
    task_changed_files: tuple[str, ...] = ()
    task_changed_overflow: int = 0
    python_env_changed_files: tuple[str, ...] = ()
    python_env_changed_overflow: int = 0
    index_modified_files: tuple[str, ...] = ()
    index_modified_overflow: int = 0
    index_entries_scanned: int = 0
    index_entries_total: int = 0
    verifications: tuple[VerificationSummary, ...] = ()
    git_skipped_reason: Optional[str] = None

    @property
    def has_content(self) -> bool:
        return bool(
            self.branch
            or self.head_sha
            or self.task_changed_files
            or self.python_env_changed_files
            or self.index_modified_files
            or (self.index_entries_total > self.index_entries_scanned)
            or self.verifications
        )


def _normalize_task_file_path(raw: str, *, scope: WorkspaceScope) -> Optional[str]:
    cleaned = str(raw or "").strip()
    if not cleaned or "\x00" in cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute():
        if not is_within_roots(p, scope.roots):
            return None
        try:
            return str(p.resolve().relative_to(scope.home.resolve()))
        except ValueError:
            return p.name
    if ".." in p.parts:
        return None
    return cleaned


def _extract_path_from_input_preview(input_preview: str) -> list[str]:
    found: list[str] = []
    text = str(input_preview or "").strip()
    if not text:
        return found
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            for key in ("path", "file_path", "destination", "dest", "target_path"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    found.append(val.strip())
            if found:
                return found
    for match in _PATH_FIELD_RE.finditer(text):
        val = match.group(1).strip()
        if val and val not in found:
            found.append(val)
    return found


def _extract_commands_from_call(call: Mapping[str, Any]) -> list[str]:
    """Return redacted verification-candidate command strings from structured call fields or legacy preview."""
    raw_commands = call.get("commands")
    if isinstance(raw_commands, list):
        found = [
            sanitize_single_line_metadata(redact_coding_text(item), max_chars=140)
            for item in raw_commands
            if isinstance(item, str) and item.strip()
        ]
        if found:
            return found

    input_preview = str(call.get("input") or "").strip()
    if not input_preview:
        return []
    if input_preview.startswith("{"):
        try:
            parsed = json.loads(input_preview)
        except (json.JSONDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            cmd_val = parsed.get("command")
            if isinstance(cmd_val, list):
                out: list[str] = []
                for entry in cmd_val:
                    if isinstance(entry, str) and entry.strip():
                        out.append(sanitize_single_line_metadata(redact_coding_text(entry), max_chars=140))
                    elif isinstance(entry, Mapping) and isinstance(entry.get("command"), str):
                        out.append(
                            sanitize_single_line_metadata(redact_coding_text(entry["command"]), max_chars=140)
                        )
                if out:
                    return out
            for key in ("command", "cmd", "code", "script"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return [sanitize_single_line_metadata(redact_coding_text(val), max_chars=140)]
    return [sanitize_single_line_metadata(redact_coding_text(input_preview), max_chars=140)]


def _extract_call_paths(call: Mapping[str, Any]) -> list[str]:
    raw_paths = call.get("paths")
    if isinstance(raw_paths, list):
        found = [str(p).strip() for p in raw_paths if isinstance(p, str) and str(p).strip()]
        if found:
            return found
    return _extract_path_from_input_preview(str(call.get("input") or ""))


def _record_python_env_writes(
    call: Mapping[str, Any],
    *,
    input_preview: str,
    changed_ordered: list[str],
    changed_seen: set[str],
    py_env_ordered: list[str],
    py_env_seen: set[str],
) -> None:
    py_action = str(call.get("action") or "").strip().lower()
    is_py_write = py_action == "write_file" or (not py_action and "write_file" in input_preview)
    if not is_py_write:
        return
    env_name = str(call.get("env_name") or "").strip()
    for raw_path in _extract_call_paths(call):
        ws_path, env_path = classify_python_env_path(raw_path, env_name=env_name)
        if ws_path and ws_path not in changed_seen:
            changed_seen.add(ws_path)
            changed_ordered.append(ws_path)
        elif env_path and env_path not in py_env_seen:
            py_env_seen.add(env_path)
            py_env_ordered.append(env_path)


def _record_call_into_summary(
    call: Mapping[str, Any],
    *,
    scope: WorkspaceScope,
    changed_ordered: list[str],
    changed_seen: set[str],
    py_env_ordered: list[str],
    py_env_seen: set[str],
    verifications: list[VerificationSummary],
    candidate_dirs: list[str],
) -> None:
    tool_name = sanitize_single_line_metadata(str(call.get("tool") or "").strip(), max_chars=32)
    input_preview = str(call.get("input") or "")
    status = str(call.get("status") or "unknown").strip()
    result_preview = sanitize_single_line_metadata(
        redact_coding_text(str(call.get("result_preview") or "")),
        max_chars=140,
    )

    if tool_name != "python_env":
        for wd in call.get("work_dirs") or ():
            if isinstance(wd, str) and wd.strip():
                candidate_dirs.append(wd.strip())

    if tool_name in _FILE_MUTATION_TOOLS and status != "error":
        if tool_name == "python_env":
            _record_python_env_writes(
                call,
                input_preview=input_preview,
                changed_ordered=changed_ordered,
                changed_seen=changed_seen,
                py_env_ordered=py_env_ordered,
                py_env_seen=py_env_seen,
            )
        else:
            for raw_path in _extract_call_paths(call):
                norm = _normalize_task_file_path(raw_path, scope=scope)
                if norm:
                    candidate_dirs.append(raw_path)
                    if norm not in changed_seen:
                        changed_seen.add(norm)
                        changed_ordered.append(norm)

    if tool_name in _VERIFICATION_TOOLS:
        for cmd in _extract_commands_from_call(call):
            if is_verification_command(cmd):
                verifications.append(
                    VerificationSummary(
                        tool=tool_name,
                        command=cmd,
                        status=sanitize_single_line_metadata(status, max_chars=32),
                        result_preview=result_preview,
                    )
                )


def _record_turn_work_details(
    details: Mapping[str, Any],
    *,
    scope: WorkspaceScope,
    changed_ordered: list[str],
    changed_seen: set[str],
    py_env_ordered: list[str],
    py_env_seen: set[str],
    verifications: list[VerificationSummary],
    candidate_dirs: list[str],
) -> None:
    for call in details.get("tool_calls") or ():
        if isinstance(call, Mapping):
            _record_call_into_summary(
                call,
                scope=scope,
                changed_ordered=changed_ordered,
                changed_seen=changed_seen,
                py_env_ordered=py_env_ordered,
                py_env_seen=py_env_seen,
                verifications=verifications,
                candidate_dirs=candidate_dirs,
            )
    for raw_path in details.get("trailing_edited_paths") or ():
        if isinstance(raw_path, str) and raw_path.strip():
            norm = _normalize_task_file_path(raw_path, scope=scope)
            if norm:
                if not norm.startswith("python_envs/"):
                    candidate_dirs.append(raw_path)
                if norm not in changed_seen:
                    changed_seen.add(norm)
                    changed_ordered.append(norm)
    for raw_py_path in details.get("trailing_python_env_paths") or ():
        if isinstance(raw_py_path, str) and raw_py_path.strip():
            _, safe_py = classify_python_env_path(raw_py_path)
            if safe_py and safe_py not in py_env_seen:
                py_env_seen.add(safe_py)
                py_env_ordered.append(safe_py)
    for wd in details.get("trailing_work_dirs") or ():
        if isinstance(wd, str) and wd.strip():
            candidate_dirs.append(wd.strip())
    for call in details.get("recent_verifications") or ():
        if isinstance(call, Mapping):
            _record_call_into_summary(
                call,
                scope=scope,
                changed_ordered=changed_ordered,
                changed_seen=changed_seen,
                py_env_ordered=py_env_ordered,
                py_env_seen=py_env_seen,
                verifications=verifications,
                candidate_dirs=candidate_dirs,
            )


def _record_generic_history_details(
    entry: Any,
    details: Mapping[str, Any],
    *,
    scope: WorkspaceScope,
    changed_ordered: list[str],
    changed_seen: set[str],
    verifications: list[VerificationSummary],
    candidate_dirs: list[str],
) -> None:
    raw_wd = details.get("work_dir")
    if isinstance(raw_wd, str) and raw_wd.strip():
        candidate_dirs.append(raw_wd.strip())
    raw_ver_cmd = details.get("verification_command")
    if isinstance(raw_ver_cmd, str) and raw_ver_cmd.strip():
        verifications.append(
            VerificationSummary(
                tool=sanitize_single_line_metadata(
                    str(details.get("tool") or "verification"),
                    max_chars=32,
                )
                or "verification",
                command=sanitize_single_line_metadata(redact_coding_text(raw_ver_cmd), max_chars=140),
                status=sanitize_single_line_metadata(
                    str(details.get("verification_status") or details.get("status") or "recorded"),
                    max_chars=32,
                ),
                result_preview=sanitize_single_line_metadata(
                    redact_coding_text(str(details.get("verification_result") or getattr(entry, "summary", "") or "")),
                    max_chars=140,
                ),
            )
        )
    for key in ("file_path", "path"):
        val = details.get(key)
        if isinstance(val, str) and val.strip():
            norm = _normalize_task_file_path(val, scope=scope)
            if norm:
                candidate_dirs.append(val)
                if norm not in changed_seen:
                    changed_seen.add(norm)
                    changed_ordered.append(norm)


def _extract_task_changes_and_verifications(
    task: Any,
    *,
    scope: WorkspaceScope,
) -> tuple[tuple[str, ...], int, tuple[str, ...], int, tuple[VerificationSummary, ...], tuple[str, ...]]:
    """Extract deterministic changed files, recent verifications, and candidate repo hints from task history."""
    history = getattr(task, "execution_history", None) or ()
    changed_ordered: list[str] = []
    changed_seen: set[str] = set()
    py_env_ordered: list[str] = []
    py_env_seen: set[str] = set()
    verifications: list[VerificationSummary] = []
    candidate_dirs: list[str] = []

    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        if details.get("event") == TURN_WORK_EVENT:
            _record_turn_work_details(
                details,
                scope=scope,
                changed_ordered=changed_ordered,
                changed_seen=changed_seen,
                py_env_ordered=py_env_ordered,
                py_env_seen=py_env_seen,
                verifications=verifications,
                candidate_dirs=candidate_dirs,
            )
        else:
            _record_generic_history_details(
                entry,
                details,
                scope=scope,
                changed_ordered=changed_ordered,
                changed_seen=changed_seen,
                verifications=verifications,
                candidate_dirs=candidate_dirs,
            )

    kept_changed = tuple(changed_ordered[-MAX_CHANGED_FILES:])
    overflow = max(0, len(changed_ordered) - len(kept_changed))
    kept_py_env = tuple(py_env_ordered[-MAX_CHANGED_FILES:])
    py_env_overflow = max(0, len(py_env_ordered) - len(kept_py_env))
    recent_verifications = tuple(verifications[-MAX_VERIFICATION_ITEMS:])
    return kept_changed, overflow, kept_py_env, py_env_overflow, recent_verifications, tuple(candidate_dirs)


def build_coding_workspace_state(
    *,
    scope: WorkspaceScope,
    task: Any = None,
    logger: Optional[logging.Logger] = None,
) -> CodingWorkspaceState:
    """Inspect workspace git metadata and current-task history deterministically with zero subprocesses."""
    log = logger or _LOGGER
    branch: Optional[str] = None
    head_sha: Optional[str] = None
    repo_rel_path: Optional[str] = None
    index_modified: tuple[str, ...] = ()
    index_overflow = 0
    index_scanned = 0
    index_total = 0
    git_skipped_reason: Optional[str] = None

    task_changed: tuple[str, ...] = ()
    task_overflow = 0
    py_env_changed: tuple[str, ...] = ()
    py_env_overflow = 0
    verifications: tuple[VerificationSummary, ...] = ()
    candidate_hints: tuple[str, ...] = ()
    if task is not None:
        (
            task_changed,
            task_overflow,
            py_env_changed,
            py_env_overflow,
            verifications,
            candidate_hints,
        ) = _extract_task_changes_and_verifications(
            task,
            scope=scope,
        )

    repo_root = discover_repo_root(scope=scope, candidate_hints=candidate_hints)
    git_dir, common_dir, git_skipped_reason = resolve_git_dirs(
        repo_root,
        allowed_roots=scope.roots,
        logger=log,
    )
    if git_dir is not None and common_dir is not None:
        try:
            rel = repo_root.resolve().relative_to(scope.home.expanduser().resolve())
            repo_rel_path = None if str(rel) in ("", ".") else str(rel)
        except ValueError:
            repo_rel_path = repo_root.name
        branch, head_sha = read_git_head(
            git_dir=git_dir,
            common_dir=common_dir,
            allowed_roots=scope.roots,
            logger=log,
        )
        index_modified, index_overflow, index_scanned, index_total = read_index_modified_files(
            repo_root=repo_root,
            git_dir=git_dir,
            common_dir=common_dir,
            allowed_roots=scope.roots,
            logger=log,
        )

    return CodingWorkspaceState(
        branch=branch,
        head_sha=head_sha,
        repo_rel_path=repo_rel_path,
        task_changed_files=task_changed,
        task_changed_overflow=task_overflow,
        python_env_changed_files=py_env_changed,
        python_env_changed_overflow=py_env_overflow,
        index_modified_files=index_modified,
        index_modified_overflow=index_overflow,
        index_entries_scanned=index_scanned,
        index_entries_total=index_total,
        verifications=verifications,
        git_skipped_reason=git_skipped_reason,
    )


def _format_verification_line(ver: VerificationSummary) -> str:
    safe_tool = sanitize_single_line_metadata(ver.tool, max_chars=32) or "verification"
    safe_status = sanitize_single_line_metadata(ver.status, max_chars=32) or "unknown"
    safe_cmd = sanitize_single_line_metadata(redact_coding_text(ver.command), max_chars=140)
    safe_preview = sanitize_single_line_metadata(redact_coding_text(ver.result_preview), max_chars=140)
    detail = f" — {safe_preview}" if safe_preview else ""
    return f"- [{safe_tool}: {safe_status}] {safe_cmd}{detail}"


def _fit_path_list_line(
    prefix: str,
    paths: Sequence[str],
    *,
    existing_overflow: int,
    trailing_note: str,
    try_add: Callable[[Sequence[str]], bool],
) -> bool:
    """Fit as many most-recent paths as possible within remaining budget, appending (+N more)."""
    sanitized = [sanitize_single_line_metadata(p, max_chars=80) for p in paths if str(p or "").strip()]
    if not sanitized:
        return False
    for keep_count in range(len(sanitized), 0, -1):
        omitted = existing_overflow + (len(sanitized) - keep_count)
        suffix = f" (+{omitted} more)" if omitted else ""
        rendered_paths = ", ".join(sanitized[-keep_count:])
        if try_add([f"{prefix}: {rendered_paths}{suffix}{trailing_note}"]):
            return True
    return False


def render_coding_workspace_brief(
    state: CodingWorkspaceState,
    *,
    max_tokens: int = DEFAULT_CODING_BRIEF_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = estimate_tokens,
) -> tuple[str, int]:
    """Render a compact, content-fenced coding workspace state block within ``max_tokens``.

    Prioritizes Git identity and Recent verification ahead of file lists, and
    progressively caps rendered paths with ``(+N more)`` so long path lists
    never drop recent test/verification results or index status.
    """
    if not state.has_content:
        return "", 0
    budget = max(60, int(max_tokens or DEFAULT_CODING_BRIEF_MAX_TOKENS))

    body_lines: list[str] = []

    def _fenced(lines: Sequence[str]) -> str:
        safe_body = neutralize_context_delta_tags("\n".join(lines))
        return render_fenced_message_content(
            safe_body,
            label="CODING WORKSPACE STATE",
            empty_placeholder="",
        )

    def _try_add(candidate_lines: Sequence[str]) -> bool:
        trial = [*body_lines, *candidate_lines]
        if estimate_tokens_fn(_fenced(trial)) <= budget:
            body_lines.extend(candidate_lines)
            return True
        return False

    if state.branch or state.head_sha:
        branch_label = sanitize_single_line_metadata(state.branch or "unknown", max_chars=80)
        head_part = f" @ {sanitize_single_line_metadata(state.head_sha, max_chars=16)}" if state.head_sha else ""
        repo_part = (
            f" ({sanitize_single_line_metadata(state.repo_rel_path, max_chars=60)})"
            if state.repo_rel_path
            else ""
        )
        _try_add([f"Git{repo_part}: {branch_label}{head_part}"])

    if state.verifications:
        ver_lines = [_format_verification_line(ver) for ver in state.verifications]
        if ver_lines and not _try_add(["Recent verification:", *ver_lines]):
            _try_add(["Recent verification:", ver_lines[-1]])

    if state.task_changed_files:
        _fit_path_list_line(
            "Task edited files",
            state.task_changed_files,
            existing_overflow=state.task_changed_overflow,
            trailing_note="",
            try_add=_try_add,
        )

    if state.python_env_changed_files:
        _fit_path_list_line(
            "Python env files (request default env)",
            state.python_env_changed_files,
            existing_overflow=state.python_env_changed_overflow,
            trailing_note="",
            try_add=_try_add,
        )

    partial_index_note = (
        f" (index checked for {state.index_entries_scanned} of {state.index_entries_total} files)"
        if state.index_entries_total > state.index_entries_scanned > 0
        else ""
    )
    index_scope_label = (
        f" (in {sanitize_single_line_metadata(state.repo_rel_path, max_chars=60)})"
        if state.repo_rel_path
        else ""
    )
    if state.index_modified_files:
        _fit_path_list_line(
            f"Modified since last index{index_scope_label}",
            state.index_modified_files,
            existing_overflow=state.index_modified_overflow,
            trailing_note=partial_index_note,
            try_add=_try_add,
        )
    elif partial_index_note:
        _try_add([f"Modified since last index{index_scope_label}: none detected{partial_index_note}"])

    if not body_lines:
        return "", 0
    rendered = _fenced(body_lines)
    return rendered, estimate_tokens_fn(rendered)


__all__ = [
    "CodingWorkspaceState",
    "DEFAULT_CODING_BRIEF_MAX_TOKENS",
    "VerificationSummary",
    "build_coding_workspace_state",
    "render_coding_workspace_brief",
]
