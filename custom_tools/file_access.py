"""The one way agent tools open files (access plan, Phase 5).

Every tool that reads or writes a file for an agent (file tools, attachments,
local media, Python environments, research and web artifacts, settings and
skill drafts) goes through this module. For a requested path it:

1. makes a relative path absolute against the task's default folder;
2. resolves links once, to find where the path really points;
3. judges that real location with the folder rules
   (``custom_tools.path_policy``): the task's folders, the read-only skill
   folders, and never control files, runtime records, another person's folder
   or a sensitive name;
4. with authorization on, asks the access service whether the agent (and
   the person its task works for) may read or write that folder
   (``custom_agents.folder_access``; folder ids from ``access_control.folders``);
5. opens the real location from the folder it belongs to through
   ``ua_kernel.safe_open``, one component at a time without following
   links. A write replaces a file in one rename, so readers and other writers
   never see it half written.

So a link inside the person's folder that points at their own files works, a
link that points anywhere else is judged by where it points, and a link
swapped in between the check and the open makes the open fail. Sandboxed code
may create links in the folders it can write; trusted code never follows them.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import stat
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from ua_kernel import safe_open
from access_control.folders import (
    FOLDER_ROOT_DATA,
    PATH_SPELLING_MISMATCH,
    PATH_SPELLING_UNVERIFIABLE,
    DataFolder,
    FolderRoots,
    PathSpellingError,
    check_spelling_below,
)
from ua_kernel.safe_open import UnsafePath
from custom_tools.path_policy import ensure_allowed_path, readable_skill_dir
from ua_kernel.ports.folder_sandbox import PathPolicyError
from custom_tools.path_rules import collect_folder_checks, is_same_or_child, lazy_data_folders
from custom_tools._ports import TOOLS_TURN_CONTEXT_PORT
from custom_tools.workspace_scope import current_workspace_scope
from ua_kernel.instance_layout import USERS_DIRNAME, WorkspaceScope

logger = logging.getLogger(__name__)

LINK_NOT_FOLLOWED = "link_not_followed"
SEVERAL_HARD_LINKS = "several_hard_links"
NOT_A_REGULAR_FILE = "not_a_regular_file"
NOT_A_FOLDER = "not_a_folder"
FILE_TOO_LARGE = "file_too_large"
UNSAFE_PATH = "unsafe_path"
ACCESS_DENIED = "access_denied"
_REASON_CODES = {
    safe_open.REASON_LINK: LINK_NOT_FOLLOWED,
    safe_open.REASON_SEVERAL_LINKS: SEVERAL_HARD_LINKS,
    safe_open.REASON_NOT_REGULAR_FILE: NOT_A_REGULAR_FILE,
    safe_open.REASON_NOT_DIRECTORY: NOT_A_FOLDER,
    safe_open.REASON_TOO_LARGE: FILE_TOO_LARGE,
}
@dataclass(frozen=True)
class FileLocation:
    """A checked file or folder: the trusted folder it is in, and the path below it.

    ``task_folder`` marks one of the task's own folders (the person's folder,
    ``team/``, ``agents/``), which trusted code creates on first write.
    """

    root: Path
    parts: tuple[str, ...]
    task_folder: bool = False

    @property
    def path(self) -> Path:
        return self.root.joinpath(*self.parts)


DEFAULT_PAGED_READ_LINES = 200


@dataclass(frozen=True)
class TextLineRange:
    """One streamed 1-indexed inclusive line window from a UTF-8 text file."""

    location: FileLocation
    start_line: int
    end_line: int
    total_lines: int
    lines: tuple[tuple[int, str], ...]


def _real_roots(scope: WorkspaceScope) -> tuple[Path, ...]:
    return tuple(Path(os.path.realpath(root)) for root in scope.roots)


def _root_of(
    real: Path,
    scope: WorkspaceScope,
    agent: Any,
    load_data_folders: Callable[[], tuple[DataFolder, ...]],
) -> tuple[Path, bool]:
    """The trusted folder holding ``real``, and whether it is one of the task's own."""

    skill_dir = readable_skill_dir(real, agent)
    if skill_dir is not None:
        return Path(os.path.realpath(skill_dir)), False
    for root in _real_roots(scope):
        if real == root or root in real.parents:
            return root, True
    users = Path(os.path.realpath(scope.workspaces_dir)) / USERS_DIRNAME
    if users in real.parents:
        # Another person's folder, reached only through what they shared with
        # the task's person; the access service decides (decision D15).
        return users / real.relative_to(users).parts[0], False
    for folder in load_data_folders():
        root = Path(os.path.realpath(folder.path))
        if real == root or root in real.parents:
            return root, False
    # ensure_allowed_path refuses every other path first.
    raise PathPolicyError(f"No registered folder holds {real}.", reason_code=UNSAFE_PATH)


def _resolve_location(
    raw: str | Path,
    *,
    for_write: bool,
    scope: WorkspaceScope,
    agent: Any,
    load_data_folders: Callable[[], tuple[DataFolder, ...]],
) -> tuple[Path, FileLocation, FolderRoots, tuple[DataFolder, ...]]:
    real = ensure_allowed_path(
        str(raw), for_write=for_write, agent=agent, data_folders=load_data_folders
    )
    root, task_folder = _root_of(real, scope, agent, load_data_folders)
    real_workspaces = Path(os.path.realpath(scope.workspaces_dir))
    data_folders = () if is_same_or_child(real, real_workspaces) else load_data_folders()
    roots = FolderRoots(real_workspaces, data_folders)
    rel_parts = real.relative_to(root).parts
    return real, FileLocation(root, rel_parts, task_folder), roots, data_folders


def locate(
    raw: str | Path, *, for_write: bool = False, agent: Any = None, is_file: bool | None = True
) -> FileLocation:
    """Check ``raw`` for the agent's current task; raises ``PathPolicyError`` when refused.

    ``agent`` defaults to the agent running the current tool call. ``is_file``
    says whether the path is used as a file or a folder (None: look).
    """

    agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    scope = current_workspace_scope(agent)
    load_data_folders = lazy_data_folders(agent)
    real, location, roots, data_folders = _resolve_location(
        raw, for_write=for_write, scope=scope, agent=agent, load_data_folders=load_data_folders
    )
    checks, _checked_paths = collect_folder_checks(
        ((real, for_write, is_file),), scope=scope, data_folders=data_folders
    )
    check = checks[0] if checks else None
    target_id = check.target_id if check is not None else None
    # Decide authority first so unauthorized callers never learn whether a file
    # exists or its on-disk spelling; then always verify exact on-disk spelling
    # so kept-answer cache hits cannot bypass it.
    _decide(real, check, agent=agent)
    if target_id is not None:
        _check_spelling(roots, location.root, location.parts, target_id)
    return location


def _check_spelling(
    roots: FolderRoots,
    root: Path,
    rel_parts: tuple[str, ...],
    target_id: str,
) -> None:
    display_prefix = (
        "/".join(target_id.split("/", 2)[:2])
        if target_id.startswith(f"{FOLDER_ROOT_DATA}/")
        else None
    )
    try:
        check_spelling_below(roots.workspaces_dir, root, rel_parts, display_prefix=display_prefix)
    except PathSpellingError as exc:
        logger.warning(
            "A file path was refused because its on-disk spelling did not match or could not be verified. "
            "event=file_access_spelling_refused reason_code=%s target_id=%s disk_spelling=%s",
            exc.reason_code,
            target_id,
            exc.disk or None,
        )
        raise PathPolicyError(str(exc), reason_code=exc.reason_code) from exc


def _run_folder_decisions(
    items: Sequence[tuple[Path, Any]], *, agent: Any, consume: bool = True
) -> tuple[Any, ...] | None:
    """Evaluate one or more folder checks through ``folder_access``.

    Routes single consuming checks through ``decide_folder_use`` so callers and
    spies observing single-path checks stay aligned; batches multi-path or
    non-consuming checks through ``decide_folders_use``.
    """

    if not items or agent is None:
        return None
    from custom_agents.folder_access import decide_folder_use, decide_folders_use

    try:
        if consume and len(items) == 1:
            only_check = items[0][1]
            single = decide_folder_use(
                agent,
                only_check.target_id,
                is_file=only_check.is_file,
                level=only_check.level,
            )
            return None if single is None else (single,)
        return decide_folders_use(agent, [check for _, check in items], consume=consume)
    except RuntimeError as exc:
        raise PathPolicyError(
            f"The access check for {items[0][0]} could not run: {exc}", reason_code=ACCESS_DENIED
        ) from exc


def _decide(real: Path, check: Any | None, *, agent: Any) -> None:
    """Ask the access service about a path in a registered folder root.

    The read-only skill folders are judged by the folder rules alone.
    """

    if check is None or agent is None:
        return
    _decide_checks(((real, check),), agent=agent)


def _for_writing(raw: str | Path, agent: Any, *, is_file: bool = True) -> FileLocation:
    """Check ``raw`` for a write; a missing task folder is created first (a person's on first use)."""

    location = locate(raw, for_write=True, agent=agent, is_file=is_file)
    if location.task_folder:
        location.root.mkdir(parents=True, exist_ok=True)
    return location


def _translated(exc: UnsafePath, location: FileLocation) -> OSError:
    """A missing file stays ``FileNotFoundError``; every other refusal is a policy error."""

    if exc.reason == safe_open.REASON_NOT_FOUND:
        return FileNotFoundError(f"Not found: {location.path}")
    reason_code = _REASON_CODES.get(exc.reason, UNSAFE_PATH)
    logger.warning(
        "A file was not opened because it could not be opened safely. event=file_access_refused "
        "reason_code=%s path=%s",
        reason_code,
        location.path,
    )
    return PathPolicyError(str(exc), reason_code=reason_code)


@contextmanager
def _safely(location: FileLocation) -> Iterator[None]:
    try:
        yield
    except UnsafePath as exc:
        raise _translated(exc, location) from exc


def read_bytes(
    raw: str | Path,
    *,
    max_bytes: int | None = None,
    for_write: bool = False,
    agent: Any = None,
) -> tuple[FileLocation, bytes]:
    location = locate(raw, for_write=for_write, agent=agent)
    with _safely(location):
        return location, safe_open.read_bytes(location.root, location.parts, max_bytes=max_bytes)


def read_text(
    raw: str | Path,
    *,
    max_bytes: int | None = None,
    errors: str = "strict",
    for_write: bool = False,
    agent: Any = None,
) -> tuple[FileLocation, str]:
    location, data = read_bytes(raw, max_bytes=max_bytes, for_write=for_write, agent=agent)
    return location, data.decode("utf-8", errors=errors)


def _validated_line_window(start_line: int, end_line: int | None, default_window: int) -> int:
    if isinstance(start_line, bool) or start_line < 1:
        raise ValueError(f"start_line must be >= 1 (got {start_line!r}).")
    if isinstance(default_window, bool) or default_window < 1:
        raise ValueError(f"default_window must be >= 1 (got {default_window!r}).")
    if end_line is None:
        return start_line + default_window - 1
    if isinstance(end_line, bool) or end_line < 1:
        raise ValueError(f"end_line must be >= 1 (got {end_line!r}).")
    if end_line < start_line:
        raise ValueError(f"end_line ({end_line}) must be >= start_line ({start_line}).")
    return end_line


def _stream_line_window(
    text_reader: io.TextIOWrapper,
    *,
    start_line: int,
    effective_end: int,
) -> tuple[list[tuple[int, str]], int]:
    collected: list[tuple[int, str]] = []
    total_lines = 0
    for line_no, raw_line in enumerate(text_reader, start=1):
        total_lines = line_no
        if line_no < start_line:
            continue
        if line_no <= effective_end:
            line_text = raw_line[:-1] if raw_line.endswith("\n") else raw_line
            collected.append((line_no, line_text))
            continue
        total_lines += sum(1 for _ in text_reader)
        break
    return collected, total_lines


def read_text_lines(
    raw: str | Path,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    default_window: int = DEFAULT_PAGED_READ_LINES,
    errors: str = "strict",
    agent: Any = None,
) -> TextLineRange:
    """Stream a 1-indexed inclusive line range from a UTF-8 file without materializing the whole file."""

    effective_end = _validated_line_window(start_line, end_line, default_window)
    location = locate(raw, agent=agent)
    with _safely(location):
        with safe_open.opened_file(location.root, location.parts) as (fd, _info):
            with os.fdopen(os.dup(fd), "rb") as raw_reader:
                with io.TextIOWrapper(
                    raw_reader, encoding="utf-8", errors=errors, newline=None
                ) as text_reader:
                    collected, total_lines = _stream_line_window(
                        text_reader, start_line=start_line, effective_end=effective_end
                    )
    actual_end = collected[-1][0] if collected else 0
    return TextLineRange(
        location=location,
        start_line=start_line,
        end_line=actual_end,
        total_lines=total_lines,
        lines=tuple(collected),
    )


@contextmanager
def writable(
    raw: str | Path, *, create_directories: bool = True, agent: Any = None
) -> Iterator[tuple[FileLocation, BinaryIO]]:
    """A binary writer for a file in the task's folders, new or replaced.

    The content replaces the file in one rename when the block ends
    (``ua_kernel.safe_open.writable_file``): readers see the old content
    or the new, never a mix, and a block that raises leaves the file as it was.
    """

    location = _for_writing(raw, agent)
    with _safely(location):
        with safe_open.writable_file(location.root, location.parts, create_directories=create_directories) as writer:
            yield location, writer


def write_bytes(
    raw: str | Path, data: bytes, *, create_directories: bool = True, agent: Any = None
) -> FileLocation:
    with writable(raw, create_directories=create_directories, agent=agent) as (location, writer):
        writer.write(data)
    return location


def write_text(
    raw: str | Path, text: str, *, create_directories: bool = True, errors: str = "strict", agent: Any = None
) -> FileLocation:
    return write_bytes(
        raw, text.encode("utf-8", errors=errors), create_directories=create_directories, agent=agent
    )


def make_directories(raw: str | Path, *, agent: Any = None) -> FileLocation:
    """Create a folder (and missing parents) in the task's folders, never through a link."""

    location = _for_writing(raw, agent, is_file=False)
    with _safely(location):
        os.close(safe_open.open_directory(location.root, location.parts, create=True))
    return location


def remove_tree(raw: str | Path, *, agent: Any = None) -> FileLocation:
    """Delete a folder (or file) in the task's folders; missing is fine.

    The parent is opened without following links and the removal runs relative
    to it (``shutil.rmtree`` with ``dir_fd`` never follows links inside), so a
    link swapped in anywhere on the path cannot redirect the deletion.
    """

    location = locate(raw, for_write=True, agent=agent, is_file=None)
    if not location.parts:
        raise PathPolicyError(f"A task folder itself cannot be removed: {location.path}", reason_code=UNSAFE_PATH)
    with _safely(location):
        parent = safe_open.open_directory(location.root, location.parts[:-1])
    try:
        name = location.parts[-1]
        try:
            entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return location
        if stat.S_ISDIR(entry.st_mode):
            shutil.rmtree(name, dir_fd=parent)
        else:
            os.unlink(name, dir_fd=parent)
    finally:
        os.close(parent)
    return location


def status(raw: str | Path, *, agent: Any = None) -> tuple[FileLocation, os.stat_result | None]:
    """The checked location and its own status (a link is not followed); None when missing."""

    location = locate(raw, agent=agent, is_file=None)
    with _safely(location):
        return location, safe_open.entry_status(location.root, location.parts)


def inspect_regular_file(
    raw: str | Path, *, agent: Any = None
) -> tuple[FileLocation, os.stat_result]:
    """Verify ``raw`` is an accessible regular single-link file and return its stat without reading bytes."""

    location = locate(raw, agent=agent, is_file=True)
    with _safely(location):
        with safe_open.opened_file(location.root, location.parts) as (_fd, file_stat):
            return location, file_stat


def copy_to(
    raw: str | Path, destination: Path, *, max_bytes: int | None = None, agent: Any = None
) -> FileLocation:
    """Copy a checked file to a new file at ``destination``, a path trusted code chose."""

    location = locate(raw, agent=agent)
    with _safely(location):
        safe_open.copy_file(location.root, location.parts, destination, max_bytes=max_bytes)
    return location


MAX_MOVE_BYTES = 256 * 1024 * 1024


def _decide_checks(
    items: Sequence[tuple[Path, Any]], *, agent: Any
) -> None:
    """Ask the access service about one or more registered folder paths atomically."""

    decisions = _run_folder_decisions(items, agent=agent, consume=True)
    if decisions is None:
        return
    denied = next((decision for decision in decisions if not decision.allowed), None)
    if denied is not None:
        raise PathPolicyError(f"{denied.reason} {denied.next_step}".strip(), reason_code=ACCESS_DENIED)


def check_readable_paths(
    paths: Sequence[str | Path], *, agent: Any = None, consume: bool = True
) -> list[tuple[int, PathPolicyError]]:
    """Verify every path can be read together without burning one-time grants on refusal.

    Resolves all paths against folder policy first, then evaluates every
    registered folder path in one all-or-nothing access decision. When
    ``consume`` is False or any path already failed folder policy, access is
    still decided for the resolvable paths with ``consume=False`` so blocked
    paths are refused before callers touch the filesystem while leaving
    one-time grants unspent and uncached.
    """

    if not paths:
        return []
    resolved_agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    scope = current_workspace_scope(resolved_agent)
    load_data_folders = lazy_data_folders(resolved_agent)
    resolved: list[tuple[int, Path, FileLocation, FolderRoots, Any | None]] = []
    policy_errors: list[tuple[int, PathPolicyError]] = []
    for index, raw in enumerate(paths):
        try:
            real, location, roots, data_folders = _resolve_location(
                raw, for_write=False, scope=scope, agent=resolved_agent, load_data_folders=load_data_folders
            )
        except PathPolicyError as exc:
            policy_errors.append((index, exc))
            continue
        checks, _checked_paths = collect_folder_checks(
            ((real, False, None),), scope=scope, data_folders=data_folders
        )
        resolved.append((index, real, location, roots, checks[0] if checks else None))
    indexed_checks = [(index, real, check) for index, real, _loc, _roots, check in resolved if check is not None]
    if indexed_checks and resolved_agent is not None:
        try:
            decisions = _run_folder_decisions(
                [(real, check) for _, real, check in indexed_checks],
                agent=resolved_agent,
                consume=consume and not policy_errors,
            )
        except PathPolicyError as exc:
            return [*policy_errors, (indexed_checks[0][0], exc)]
        if decisions is not None:
            denied = next((decision for decision in decisions if not decision.allowed), None)
            if denied is not None:
                denied_index = next(
                    (
                        idx
                        for idx, _real, check in indexed_checks
                        if denied.folder_id == check.target_id
                    ),
                    indexed_checks[0][0],
                )
                return [
                    *policy_errors,
                    (
                        denied_index,
                        PathPolicyError(
                            f"{denied.reason} {denied.next_step}".strip(), reason_code=ACCESS_DENIED
                        ),
                    ),
                ]
    if policy_errors or not consume:
        spelling_errors: list[tuple[int, PathPolicyError]] = []
        for index, _real, location, roots, check in resolved:
            if check is None:
                continue
            try:
                _check_spelling(roots, location.root, location.parts, check.target_id)
            except PathPolicyError as exc:
                spelling_errors.append((index, exc))
        return [*policy_errors, *spelling_errors]
    status_errors: list[tuple[int, PathPolicyError]] = []
    for index, _real, location, roots, check in resolved:
        try:
            if check is not None:
                _check_spelling(roots, location.root, location.parts, check.target_id)
            with _safely(location):
                safe_open.entry_status(location.root, location.parts)
        except PathPolicyError as exc:
            status_errors.append((index, exc))
    return status_errors


def move_file(
    source: str | Path, destination: str | Path, *, keep_original: bool = False, agent: Any = None
) -> tuple[FileLocation, FileLocation]:
    """Copy or move one file between folders the agent may use; never overwrites.

    A move needs write access where the file is (it is removed there) and
    where it goes; a copy needs read access to the source. Both paths are
    checked together before any one-time grant is used, so a move within one
    folder uses that folder's one-time grant once, a move across two folders
    uses each needed one-time grant together, and a refused destination leaves
    the source grant unused. The content is read once without following links
    and written as a new file, so a file that already exists at the destination
    is left alone.
    """

    resolved_agent = agent if agent is not None else TOOLS_TURN_CONTEXT_PORT.require().get_agent_ref()
    scope = current_workspace_scope(resolved_agent)
    load_data_folders = lazy_data_folders(resolved_agent)
    source_write = not keep_original
    real_origin, origin, origin_roots, origin_data = _resolve_location(
        source, for_write=source_write, scope=scope, agent=resolved_agent, load_data_folders=load_data_folders
    )
    real_target, target, target_roots, target_data = _resolve_location(
        destination, for_write=True, scope=scope, agent=resolved_agent, load_data_folders=load_data_folders
    )
    origin_checks, _ = collect_folder_checks(
        ((real_origin, source_write, True),), scope=scope, data_folders=origin_data
    )
    target_checks, _ = collect_folder_checks(
        ((real_target, True, True),), scope=scope, data_folders=target_data
    )
    origin_check = origin_checks[0] if origin_checks else None
    target_check = target_checks[0] if target_checks else None
    check_items = [
        (real, check)
        for real, check in ((real_origin, origin_check), (real_target, target_check))
        if check is not None
    ]
    _decide_checks(check_items, agent=resolved_agent)
    if origin_check is not None:
        _check_spelling(origin_roots, origin.root, origin.parts, origin_check.target_id)
    if target_check is not None:
        _check_spelling(target_roots, target.root, target.parts, target_check.target_id)
    if target.task_folder:
        target.root.mkdir(parents=True, exist_ok=True)
    with _safely(origin):
        data = safe_open.read_bytes(origin.root, origin.parts, max_bytes=MAX_MOVE_BYTES)
    with _safely(target):
        with safe_open.writable_file(target.root, target.parts, create_directories=True, exclusive=True) as writer:
            writer.write(data)
    if not keep_original:
        with _safely(origin):
            safe_open.remove_file(origin.root, origin.parts)
    return origin, target


def list_directory(
    raw: str | Path, *, agent: Any = None
) -> tuple[FileLocation, list[tuple[str, os.stat_result]]]:
    location = locate(raw, agent=agent, is_file=False)
    with _safely(location):
        return location, safe_open.list_directory(location.root, location.parts)


__all__ = [
    "ACCESS_DENIED",
    "DEFAULT_PAGED_READ_LINES",
    "FILE_TOO_LARGE",
    "FileLocation",
    "LINK_NOT_FOLLOWED",
    "NOT_A_FOLDER",
    "NOT_A_REGULAR_FILE",
    "PATH_SPELLING_MISMATCH",
    "PATH_SPELLING_UNVERIFIABLE",
    "SEVERAL_HARD_LINKS",
    "TextLineRange",
    "UNSAFE_PATH",
    "check_readable_paths",
    "copy_to",
    "inspect_regular_file",
    "list_directory",
    "move_file",
    "locate",
    "make_directories",
    "remove_tree",
    "read_bytes",
    "read_text",
    "read_text_lines",
    "status",
    "writable",
    "write_bytes",
    "write_text",
]
