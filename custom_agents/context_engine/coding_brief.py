"""Deterministic, pure-Python Layer-4 coding workspace and verification brief.

Builds a bounded snapshot of workspace/git state and recent verification
outcomes for coding turns without spawning any OS subprocesses:
- Git branch and short HEAD commit read directly from ``.git/HEAD``, loose refs,
  and ``packed-refs`` strictly inside the verified ``WorkspaceScope`` (handling
  both normal repositories and worktree ``.git`` pointer files when ``gitdir``
  and ``commondir`` stay inside the allowed workspace roots).
- Changed files collected primarily from the current task's recorded file
  writes/moves in ``task.execution_history`` (``turn_work_before_wait`` tool
  calls for ``file_write``, ``file_move``, and ``python_env`` write/delete),
  supplemented optionally by a capped stat comparison of ``.git/index`` v2/v3
  entries labelled ``Modified since last index``. Unsupported index versions
  (such as v4) and gitdirs outside the verified workspace scope are skipped
  with a structured log event.
- Recent verification command and result extracted from ``turn_work_before_wait``
  ``shell`` / ``python_env`` tool call records (``tool``, ``input``, ``status``,
  and ``result_preview``) or structured ``verification_command`` history details.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import struct
from typing import Any, Optional

from custom_agents.context_engine.layer2_snapshot import neutralize_context_delta_tags
from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_work_notes import (
    TURN_WORK_EVENT,
    VERIFICATION_TOOLS as _VERIFICATION_TOOLS,
    is_verification_command,
)
from custom_agents.verified_sender import render_fenced_message_content, sanitize_single_line_metadata
from ua_kernel.instance_layout import WorkspaceScope

_LOGGER = logging.getLogger(__name__)

DEFAULT_CODING_BRIEF_MAX_TOKENS = 240
MAX_CHANGED_FILES = 12
MAX_INDEX_ENTRIES = 2000
MAX_INDEX_BYTES = 8 * 1024 * 1024
MAX_PACKED_REFS_BYTES = 256 * 1024
MAX_HEAD_BYTES = 4096
MAX_VERIFICATION_ITEMS = 2

_FILE_MUTATION_TOOLS = frozenset({"file_write", "file_move", "python_env"})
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


def _is_within_roots(candidate: Path, roots: Sequence[Path]) -> bool:
    try:
        resolved = candidate.expanduser().resolve()
    except OSError:
        return False
    for root in roots:
        try:
            resolved.relative_to(root.expanduser().resolve())
            return True
        except ValueError:
            continue
    return False


def _resolve_git_dirs(
    repo_root: Path,
    *,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> tuple[Optional[Path], Optional[Path], Optional[str]]:
    """Resolve ``(git_dir, common_dir, skipped_reason)`` strictly inside ``allowed_roots``."""
    dot_git = repo_root / ".git"
    if not dot_git.exists():
        return None, None, None
    if dot_git.is_dir():
        git_dir = dot_git.resolve()
        if not _is_within_roots(git_dir, allowed_roots):
            logger.warning(
                "Skipping git state in coding working brief because gitdir is outside workspace scope. "
                "event=coding_brief_gitdir_outside_scope path=%s",
                git_dir,
            )
            return None, None, "gitdir_outside_scope"
        return git_dir, git_dir, None

    if dot_git.is_file():
        try:
            raw = dot_git.read_bytes()[:MAX_HEAD_BYTES].decode("utf-8", errors="replace").strip()
        except OSError as exc:
            logger.warning(
                "Failed to read .git pointer file while building coding brief. "
                "event=coding_brief_git_pointer_read_failed path=%s error=%s",
                dot_git,
                exc,
            )
            return None, None, "git_pointer_unreadable"
        if not raw.lower().startswith("gitdir:"):
            return None, None, "git_pointer_invalid"
        raw_target = raw.split(":", 1)[1].strip()
        target_path = Path(raw_target)
        git_dir = (target_path if target_path.is_absolute() else (repo_root / target_path)).resolve()
        if not _is_within_roots(git_dir, allowed_roots) or not git_dir.is_dir():
            logger.warning(
                "Skipping git state in coding working brief because worktree gitdir is outside workspace scope. "
                "event=coding_brief_gitdir_outside_scope gitdir=%s",
                git_dir,
            )
            return None, None, "gitdir_outside_scope"
        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.is_file():
            try:
                raw_common = commondir_file.read_bytes()[:MAX_HEAD_BYTES].decode("utf-8", errors="replace").strip()
                if raw_common:
                    cpath = Path(raw_common)
                    resolved_common = (cpath if cpath.is_absolute() else (git_dir / cpath)).resolve()
                    if not _is_within_roots(resolved_common, allowed_roots):
                        logger.warning(
                            "Skipping git state in coding working brief because worktree commondir is outside workspace scope. "
                            "event=coding_brief_gitdir_outside_scope commondir=%s",
                            resolved_common,
                        )
                        return None, None, "gitdir_outside_scope"
                    common_dir = resolved_common
            except OSError as exc:
                logger.warning(
                    "Failed to read git commondir while building coding brief. "
                    "event=coding_brief_commondir_read_failed path=%s error=%s",
                    commondir_file,
                    exc,
                )
        return git_dir, common_dir, None

    return None, None, None


def _resolve_ref_sha(
    ref_name: str,
    *,
    git_dir: Path,
    common_dir: Path,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> Optional[str]:
    clean_ref = ref_name.strip().lstrip("/")
    if not clean_ref or ".." in Path(clean_ref).parts:
        return None
    for base in (git_dir, common_dir):
        ref_file = (base / clean_ref).resolve()
        if _is_within_roots(ref_file, allowed_roots) and ref_file.is_file():
            try:
                val = ref_file.read_bytes()[:MAX_HEAD_BYTES].decode("utf-8", errors="replace").strip()
                if re.fullmatch(r"[0-9a-fA-F]{7,64}", val):
                    return val[:12].lower()
            except OSError as exc:
                logger.warning(
                    "Failed to read git ref file while building coding brief. "
                    "event=coding_brief_ref_read_failed path=%s error=%s",
                    ref_file,
                    exc,
                )
    packed_refs = (common_dir / "packed-refs").resolve()
    if _is_within_roots(packed_refs, allowed_roots) and packed_refs.is_file():
        try:
            with packed_refs.open("rb") as fh:
                raw_packed = fh.read(MAX_PACKED_REFS_BYTES).decode("utf-8", errors="replace")
            for line in raw_packed.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "^")):
                    continue
                parts = stripped.split(None, 1)
                if len(parts) == 2 and parts[1].strip() == clean_ref:
                    sha = parts[0].strip()
                    if re.fullmatch(r"[0-9a-fA-F]{7,64}", sha):
                        return sha[:12].lower()
        except OSError as exc:
            logger.warning(
                "Failed to read git packed-refs while building coding brief. "
                "event=coding_brief_packed_refs_read_failed path=%s error=%s",
                packed_refs,
                exc,
            )
    return None


def _read_git_head(
    *,
    git_dir: Path,
    common_dir: Path,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> tuple[Optional[str], Optional[str]]:
    head_file = (git_dir / "HEAD").resolve()
    if not _is_within_roots(head_file, allowed_roots) or not head_file.is_file():
        return None, None
    try:
        raw_head = head_file.read_bytes()[:MAX_HEAD_BYTES].decode("utf-8", errors="replace").strip()
    except OSError as exc:
        logger.warning(
            "Failed to read git HEAD while building coding brief. "
            "event=coding_brief_head_read_failed path=%s error=%s",
            head_file,
            exc,
        )
        return None, None
    if not raw_head:
        return None, None
    if raw_head.startswith("ref:"):
        ref_name = raw_head[4:].strip()
        branch = ref_name[len("refs/heads/") :] if ref_name.startswith("refs/heads/") else ref_name
        sha = _resolve_ref_sha(
            ref_name,
            git_dir=git_dir,
            common_dir=common_dir,
            allowed_roots=allowed_roots,
            logger=logger,
        )
        return branch or None, sha
    if re.fullmatch(r"[0-9a-fA-F]{7,64}", raw_head):
        return "detached", raw_head[:12].lower()
    return None, None


def _read_index_modified_files(
    *,
    repo_root: Path,
    git_dir: Path,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> tuple[tuple[str, ...], int, int, int]:
    """Compare v2/v3 ``.git/index`` entries against working-tree stat metadata (bounded).

    Returns ``(modified_paths, overflow_count, scanned_entries, total_entries)``.
    Skips submodule gitlinks (mode 160000), v3 skip-worktree/intent-to-add
    entries, and absolute or parent-escaping paths.
    """
    index_path = (git_dir / "index").resolve()
    if not _is_within_roots(index_path, allowed_roots) or not index_path.is_file():
        return (), 0, 0, 0
    try:
        size = index_path.stat().st_size
        if size < 12 or size > MAX_INDEX_BYTES:
            logger.info(
                "Skipping git index scan in coding brief because index size is outside bounds. "
                "event=coding_brief_git_index_size_skipped size_bytes=%s",
                size,
            )
            return (), 0, 0, 0
        data = index_path.read_bytes()
    except OSError as exc:
        logger.warning(
            "Failed to read git index while building coding brief. "
            "event=coding_brief_git_index_read_failed path=%s error=%s",
            index_path,
            exc,
        )
        return (), 0, 0, 0

    sig, version, entry_count = struct.unpack(">4sII", data[:12])
    if sig != b"DIRC":
        logger.warning(
            "Skipping unrecognized git index signature in coding brief. "
            "event=coding_brief_git_index_invalid_signature path=%s",
            index_path,
        )
        return (), 0, 0, 0
    if version not in (2, 3):
        logger.info(
            "Skipping git index scan in coding brief for unsupported index version. "
            "event=coding_brief_git_index_unsupported_version version=%s path=%s",
            version,
            index_path,
        )
        return (), 0, 0, 0

    offset = 12
    modified: list[str] = []
    overflow = 0
    scan_limit = min(entry_count, MAX_INDEX_ENTRIES)
    scanned = 0
    data_len = len(data)
    resolved_repo_root = repo_root.expanduser().resolve()
    for _ in range(scan_limit):
        if offset + 62 > data_len:
            break
        # Index v2/v3 entry header: 10 big-endian uint32 + 20-byte sha1 + uint16 flags = 62 bytes.
        _cs, _cn, mtime_sec, _mn, _dev, _ino, mode, _uid, _gid, file_size = struct.unpack(
            ">10I", data[offset : offset + 40]
        )
        flags = struct.unpack(">H", data[offset + 60 : offset + 62])[0]
        entry_start = offset
        offset += 62
        ext_flags = 0
        if version == 3 and (flags & 0x4000):
            if offset + 2 > data_len:
                break
            ext_flags = struct.unpack(">H", data[offset : offset + 2])[0]
            offset += 2
        nul = data.find(b"\x00", offset)
        if nul == -1:
            break
        raw_rel = data[offset:nul].decode("utf-8", errors="replace")
        # Pad entry length to a multiple of 8 bytes (at least 1 NUL terminator).
        entry_len = (nul - entry_start) + 1
        pad = (8 - (entry_len % 8)) % 8
        offset = nul + 1 + pad
        scanned += 1

        # Skip submodule gitlinks (mode 160000) and v3 skip-worktree (0x4000) / intent-to-add (0x2000).
        if (mode & 0o170000) == 0o160000:
            continue
        if ext_flags & (0x4000 | 0x2000):
            continue
        if not raw_rel or raw_rel.startswith("/") or Path(raw_rel).is_absolute() or ".." in Path(raw_rel).parts:
            continue
        full_path = resolved_repo_root / raw_rel
        try:
            st = full_path.lstat()
        except FileNotFoundError:
            is_changed = True
        except OSError:
            continue
        else:
            is_changed = (int(st.st_size) != int(file_size)) or (int(st.st_mtime) != int(mtime_sec))
        if is_changed:
            if len(modified) < MAX_CHANGED_FILES:
                modified.append(raw_rel)
            else:
                overflow += 1
    return tuple(modified), overflow, scanned, entry_count


def _normalize_task_file_path(raw: str, *, scope: WorkspaceScope) -> Optional[str]:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute():
        if not _is_within_roots(p, scope.roots):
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
    """Return verification-candidate command strings from structured call fields or legacy preview."""
    raw_commands = call.get("commands")
    if isinstance(raw_commands, list):
        found = [
            sanitize_single_line_metadata(item, max_chars=140)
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
                        out.append(sanitize_single_line_metadata(entry, max_chars=140))
                    elif isinstance(entry, Mapping) and isinstance(entry.get("command"), str):
                        out.append(sanitize_single_line_metadata(entry["command"], max_chars=140))
                if out:
                    return out
            for key in ("command", "cmd", "code", "script"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return [sanitize_single_line_metadata(val, max_chars=140)]
    return [sanitize_single_line_metadata(input_preview, max_chars=140)]


def _extract_call_paths(call: Mapping[str, Any]) -> list[str]:
    raw_paths = call.get("paths")
    if isinstance(raw_paths, list):
        found = [str(p).strip() for p in raw_paths if isinstance(p, str) and str(p).strip()]
        if found:
            return found
    return _extract_path_from_input_preview(str(call.get("input") or ""))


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
    tool_name = str(call.get("tool") or "").strip()
    input_preview = str(call.get("input") or "")
    status = str(call.get("status") or "unknown").strip()
    result_preview = sanitize_single_line_metadata(str(call.get("result_preview") or ""), max_chars=140)

    if tool_name != "python_env":
        for wd in call.get("work_dirs") or ():
            if isinstance(wd, str) and wd.strip():
                candidate_dirs.append(wd.strip())

    if tool_name in _FILE_MUTATION_TOOLS and status != "error":
        if tool_name == "python_env":
            py_action = str(call.get("action") or "").strip().lower()
            is_py_write = (
                py_action == "write_file"
                or (not py_action and "write_file" in input_preview)
            )
            if is_py_write:
                env_name = str(call.get("env_name") or "").strip()
                safe_env = (
                    env_name
                    if env_name and "/" not in env_name and "\\" not in env_name and ".." not in env_name
                    else ""
                )
                for raw_path in _extract_call_paths(call):
                    cleaned = str(raw_path or "").strip()
                    if not cleaned or ".." in Path(cleaned).parts:
                        continue
                    if safe_env and not Path(cleaned).is_absolute():
                        prefixed = f"python_envs/{safe_env}/{cleaned.lstrip('/')}"
                        if prefixed not in changed_seen:
                            changed_seen.add(prefixed)
                            changed_ordered.append(prefixed)
                    elif cleaned not in py_env_seen:
                        py_env_seen.add(cleaned)
                        py_env_ordered.append(cleaned)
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
                    cleaned = raw_py_path.strip()
                    if ".." not in Path(cleaned).parts and cleaned not in py_env_seen:
                        py_env_seen.add(cleaned)
                        py_env_ordered.append(cleaned)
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
        else:
            raw_wd = details.get("work_dir")
            if isinstance(raw_wd, str) and raw_wd.strip():
                candidate_dirs.append(raw_wd.strip())
            raw_ver_cmd = details.get("verification_command")
            if isinstance(raw_ver_cmd, str) and raw_ver_cmd.strip():
                verifications.append(
                    VerificationSummary(
                        tool=str(details.get("tool") or "verification"),
                        command=sanitize_single_line_metadata(raw_ver_cmd, max_chars=140),
                        status=sanitize_single_line_metadata(
                            str(details.get("verification_status") or details.get("status") or "recorded"),
                            max_chars=32,
                        ),
                        result_preview=sanitize_single_line_metadata(
                            str(details.get("verification_result") or getattr(entry, "summary", "") or ""),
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

    kept_changed = tuple(changed_ordered[-MAX_CHANGED_FILES:])
    overflow = max(0, len(changed_ordered) - len(kept_changed))
    kept_py_env = tuple(py_env_ordered[-MAX_CHANGED_FILES:])
    py_env_overflow = max(0, len(py_env_ordered) - len(kept_py_env))
    recent_verifications = tuple(verifications[-MAX_VERIFICATION_ITEMS:])
    return kept_changed, overflow, kept_py_env, py_env_overflow, recent_verifications, tuple(candidate_dirs)


def _discover_repo_root(
    *,
    scope: WorkspaceScope,
    candidate_hints: Sequence[str],
    max_walk_depth: int = 8,
) -> Path:
    """Walk upward from the most recent in-scope task work_dir/path to find the nearest ``.git``, falling back to ``scope.home``."""
    resolved_home = scope.home.expanduser().resolve()
    seen_starts: set[Path] = set()
    for raw in reversed(candidate_hints):
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        raw_path = Path(cleaned)
        if not raw_path.is_absolute():
            if ".." in raw_path.parts:
                continue
            candidate = (resolved_home / raw_path).resolve()
        else:
            candidate = raw_path.expanduser().resolve()
        if not _is_within_roots(candidate, scope.roots):
            continue
        start_dir = candidate if candidate.is_dir() else candidate.parent
        if start_dir in seen_starts:
            continue
        seen_starts.add(start_dir)
        current = start_dir
        for _ in range(max_walk_depth + 1):
            if not _is_within_roots(current, scope.roots):
                break
            if (current / ".git").exists():
                return current
            if current == resolved_home or current.parent == current:
                break
            current = current.parent
    return resolved_home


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

    repo_root = _discover_repo_root(scope=scope, candidate_hints=candidate_hints)
    git_dir, common_dir, git_skipped_reason = _resolve_git_dirs(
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
        branch, head_sha = _read_git_head(
            git_dir=git_dir,
            common_dir=common_dir,
            allowed_roots=scope.roots,
            logger=log,
        )
        index_modified, index_overflow, index_scanned, index_total = _read_index_modified_files(
            repo_root=repo_root,
            git_dir=git_dir,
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


def render_coding_workspace_brief(
    state: CodingWorkspaceState,
    *,
    max_tokens: int = DEFAULT_CODING_BRIEF_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = estimate_tokens,
) -> tuple[str, int]:
    """Render a compact, content-fenced coding workspace state block within ``max_tokens``."""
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

    if state.task_changed_files:
        suffix = f" (+{state.task_changed_overflow} more)" if state.task_changed_overflow else ""
        rendered_files = ", ".join(
            sanitize_single_line_metadata(path, max_chars=80) for path in state.task_changed_files
        )
        _try_add([f"Task edited files: {rendered_files}{suffix}"])

    if state.python_env_changed_files:
        suffix = f" (+{state.python_env_changed_overflow} more)" if state.python_env_changed_overflow else ""
        rendered_py = ", ".join(
            sanitize_single_line_metadata(path, max_chars=80) for path in state.python_env_changed_files
        )
        _try_add([f"Python env files (request default env): {rendered_py}{suffix}"])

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
        suffix = f" (+{state.index_modified_overflow} more)" if state.index_modified_overflow else ""
        rendered_idx = ", ".join(
            sanitize_single_line_metadata(path, max_chars=80) for path in state.index_modified_files
        )
        _try_add([f"Modified since last index{index_scope_label}: {rendered_idx}{suffix}{partial_index_note}"])
    elif partial_index_note:
        _try_add([f"Modified since last index{index_scope_label}: none detected{partial_index_note}"])

    if state.verifications:
        ver_lines: list[str] = []
        for ver in state.verifications:
            detail = f" — {ver.result_preview}" if ver.result_preview else ""
            ver_lines.append(f"- [{ver.tool}: {ver.status}] {ver.command}{detail}")
        if ver_lines:
            if not _try_add(["Recent verification:", *ver_lines]):
                _try_add(["Recent verification:", ver_lines[-1]])

    if not body_lines:
        return "", 0
    rendered = _fenced(body_lines)
    return rendered, estimate_tokens_fn(rendered)


__all__ = [
    "CodingWorkspaceState",
    "DEFAULT_CODING_BRIEF_MAX_TOKENS",
    "MAX_CHANGED_FILES",
    "MAX_INDEX_ENTRIES",
    "VerificationSummary",
    "build_coding_workspace_state",
    "render_coding_workspace_brief",
]
