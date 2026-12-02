"""Local files for broker-run CLIs, limited to the requesting person's folders and access decisions.

Some Google commands read or write local files (``drive upload``,
``--attach``, ``--out``). The broker runs outside the code sandbox and holds
the credentials, so an agent must never make it open an arbitrary path: that
would let it upload ``team.env`` to Drive or overwrite the instance
configuration with an attachment.

Paths are limited to the folders of the person the request is for (their
folder under ``workspaces/users`` plus the shared ``team/`` and ``agents/``;
see ``runtime_settings.instance_layout``). Credential file names (``.env``,
``.ssh``, key files; ``access_control.sensitive_paths``) are refused by name
first, as the agent's own file tools refuse them, so no folder grant lets a
command upload or overwrite one. Every other input and output is decided by the access service (``BrokerAccessGate.decide_folder_for_context``)
for the verified agent and person before anything is copied in or out. Files
are opened one path component at a time without following symbolic links
(``access_control.safe_open``), and never handed to the CLI directly: inputs
are copied into a private temporary folder before the CLI runs, and outputs
are written by the CLI into that folder and copied out afterwards. The CLI
therefore never opens a path the agent controls, which also closes
check-then-use races with symlinks the agent could swap.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Protocol

from access_control import safe_open
from access_control.decisions import REASON_ACCESS_DENIED
from access_control.folders import FolderRoots, PathSpellingError, check_spelling_below
from access_control.safe_open import UnsafePath
from access_control.sensitive_paths import SENSITIVE_PATH_DENIED, sensitive_reason
from custom_messages.contracts.access_v2 import AccessDecisionV1, AccessLevel
from runtime_settings.instance_layout import InstanceLayout, WorkspaceScope

logger = logging.getLogger(__name__)


MAX_STAGED_FILE_BYTES = 50 * 1024 * 1024
MAX_STAGED_OUTPUT_FILES = 200


class FolderDecider(Protocol):
    """Decide one file or folder use (returns ``None`` when authorization is off)."""

    def __call__(
        self,
        target_id: str,
        *,
        is_file: bool,
        level: AccessLevel,
        consume: bool = True,
    ) -> AccessDecisionV1 | None: ...


class TaskFileRejected(ValueError):
    """A local path is outside the task's folders, denied by access control, or cannot be opened safely."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "",
        next_step: str = "",
        folder_id: str = "",
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.next_step = next_step
        self.folder_id = folder_id
        # Display paths ``publish`` had already written when a later write failed.
        self.files_written: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocatedTaskFile:
    root: Path  # one of the scope roots
    parts: tuple[str, ...]  # components below the root
    display: Path
    # Folder id derived from the normalized path text (the exact-spelling check
    # reads directory entries but resolves nothing). It names the real file only
    # once opened through access_control.safe_open,
    # so callers must decide folder access first and open only via safe_open,
    # never via display.
    folder_id: str


@dataclass(frozen=True)
class _PendingOutput:
    source: Path
    located: LocatedTaskFile
    parts: tuple[str, ...]
    folder_id: str
    display: Path


def _task_scope(*, instance_root: str | None, person_id: str | None) -> WorkspaceScope:
    root = str(instance_root or "").strip()
    if not root:
        raise TaskFileRejected(
            "Local files are not available through the broker here: the instance root is unknown."
        )
    return InstanceLayout.at(root).scope_for(person_id)


def _require_file(located: LocatedTaskFile) -> LocatedTaskFile:
    if not located.parts:
        raise TaskFileRejected(f"A task folder is not a file: {located.folder_id}")
    return located


def _resolve_in_scope(raw: str, scope: WorkspaceScope) -> LocatedTaskFile:
    """Resolve ``raw`` to a scope root and folder id purely from its normalized path text (no disk I/O)."""

    text = str(raw or "").strip()
    if not text:
        raise TaskFileRejected("A local file path is empty.")
    if "\x00" in text:
        raise TaskFileRejected("A local file path cannot contain NUL bytes.")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = scope.home / candidate
    normalized = Path(os.path.normpath(candidate))
    folder_roots = FolderRoots(scope.workspaces_dir)
    for root in scope.roots:
        if normalized == root or root in normalized.parents:
            parts = normalized.relative_to(root).parts
            folder_id = folder_roots.folder_id_of(normalized)
            if folder_id is None:
                break
            return LocatedTaskFile(root, parts, normalized, folder_id)
    raise TaskFileRejected(
        "Local files must be inside this task's folders (the person's workspace folder "
        "or the shared team/ and agents/ folders)."
    )


def _refuse_sensitive(folder_id: str) -> None:
    """Refuse a credential file or folder name, before any access decision or disk access.

    Checked on the folder id (the path below ``workspaces/``) so the instance's
    own host path never matters, the same parts the workspace file checks use.
    """

    reason = sensitive_reason(PurePosixPath(folder_id))
    if reason is None:
        return
    logger.warning(
        "Broker task file names a credential; refusing path. event=broker_task_file_sensitive_refused "
        "folder_id=%s reason=%s",
        folder_id,
        reason,
    )
    raise TaskFileRejected(
        f"Sensitive {reason} is blocked: {folder_id}",
        reason_code=SENSITIVE_PATH_DENIED,
        next_step="Use a file that is not a credential file (such as .env, .ssh or a key file).",
        folder_id=folder_id,
    )


def _check_spelling_parts(workspaces_dir: Path, root: Path, parts: tuple[str, ...]) -> None:
    try:
        check_spelling_below(workspaces_dir, root, parts)
    except PathSpellingError as exc:
        raise TaskFileRejected(str(exc)) from exc


def _locate(raw: str, scope: WorkspaceScope) -> LocatedTaskFile:
    located = _resolve_in_scope(raw, scope)
    _check_spelling_parts(scope.workspaces_dir, located.root, located.parts)
    return located


def locate_task_file(
    raw: str,
    *,
    instance_root: str | None,
    person_id: str | None,
) -> LocatedTaskFile:
    """Resolve one file path inside the task person's folders from its text.

    Only the exact-spelling check reads the disk (directory entries of the
    components that exist, without following links): ``folder_id`` names the real file only when
    the caller enforces any folder decision on it and then opens or deletes the
    file exclusively through ``access_control.safe_open`` using ``root`` and
    ``parts`` (never ``display``).
    """

    scope = _task_scope(instance_root=instance_root, person_id=person_id)
    return _require_file(_locate(raw, scope))


@contextmanager
def _rejected_when_unsafe() -> Iterator[None]:
    try:
        yield
    except UnsafePath as exc:
        raise TaskFileRejected(str(exc)) from exc


def _require_folder(located: LocatedTaskFile, parts: tuple[str, ...]) -> None:
    """The folder ``root/parts`` must exist now and be reached without links."""

    with _rejected_when_unsafe():
        os.close(safe_open.open_directory(located.root, parts))


def _is_existing_directory(located: LocatedTaskFile) -> bool:
    """Whether ``located`` is an existing non-symlink directory.

    Call only after folder access for ``located`` has been authorized so disk
    probes never leak directory existence to unauthorized callers. Unsafe paths
    return False so the caller's normal file-staging checks reject them.
    """

    try:
        info = safe_open.entry_status(located.root, located.parts)
    except UnsafePath:
        return False
    return info is not None and stat.S_ISDIR(info.st_mode)


@dataclass
class TaskFileStage:
    """A private temporary folder for one CLI run."""

    scope: WorkspaceScope
    temp_dir: Path
    decide_folder: FolderDecider
    _inputs: list[str] = field(default_factory=list)
    _inputs_consumed: bool = False
    _outputs: list[tuple[Path, LocatedTaskFile, bool]] = field(default_factory=list)
    _counter: int = 0

    @classmethod
    def create(
        cls,
        *,
        instance_root: str | None,
        person_id: str | None,
        decide_folder: FolderDecider,
    ) -> "TaskFileStage":
        scope = _task_scope(instance_root=instance_root, person_id=person_id)
        temp_dir = Path(tempfile.mkdtemp(prefix="ua-broker-files-"))
        os.chmod(temp_dir, 0o700)
        return cls(scope=scope, temp_dir=temp_dir, decide_folder=decide_folder)

    def _slot(self) -> Path:
        self._counter += 1
        slot = self.temp_dir / f"{self._counter:03d}"
        slot.mkdir(mode=0o700)
        return slot

    def _locate_staged(self, raw: str) -> LocatedTaskFile:
        """Resolve ``raw`` inside the task's folders and refuse credential names."""

        located = _resolve_in_scope(raw, self.scope)
        _refuse_sensitive(located.folder_id)
        return located

    def _decide(self, target_id: str, *, is_file: bool, level: AccessLevel, consume: bool = True) -> None:
        try:
            decision = self.decide_folder(target_id, is_file=is_file, level=level, consume=consume)
        except TaskFileRejected:
            raise
        except Exception as exc:  # noqa: BLE001 - access check fails closed on any error (FolderIdError included)
            logger.warning(
                "Broker task file access check failed; refusing path. event=broker_task_file_access_check_failed "
                "target_id=%s is_file=%s level=%s error_type=%s",
                target_id,
                is_file,
                level.value,
                type(exc).__name__,
            )
            raise TaskFileRejected(
                "Could not verify file access for this command; the file was not opened.",
                reason_code=REASON_ACCESS_DENIED,
                folder_id=target_id,
            ) from exc
        if decision is None:
            return
        if not decision.allowed:
            folder_id = decision.folder_id or target_id
            logger.warning(
                "Broker task file access denied. event=broker_task_file_access_denied "
                "target_id=%s folder_id=%s is_file=%s level=%s blocking_policy_ids=%s",
                target_id,
                folder_id,
                is_file,
                level.value,
                decision.blocking_policy_ids,
            )
            message = f"{decision.reason} {decision.next_step}".strip() or "File access was denied."
            raise TaskFileRejected(
                message,
                reason_code=REASON_ACCESS_DENIED,
                next_step=decision.next_step,
                folder_id=folder_id,
            )

    def input_file(self, raw: str) -> str:
        """Copy a file from the task's folders; returns the private copy's path.

        Checks access without consuming one-time grants; the broker calls
        ``consume_inputs`` right before the command starts, so any refusal
        before that (a later flag, a missing sign-in) spends no input grant.
        """

        located = _require_file(self._locate_staged(raw))
        self._decide(located.folder_id, is_file=True, level=AccessLevel.READ, consume=False)
        _check_spelling_parts(self.scope.workspaces_dir, located.root, located.parts)
        target = self._slot() / located.parts[-1]
        with _rejected_when_unsafe():
            safe_open.copy_file(located.root, located.parts, target, max_bytes=MAX_STAGED_FILE_BYTES)
        self._inputs.append(located.folder_id)
        return str(target)

    def consume_inputs(self) -> None:
        """Spend one-time READ grants for the staged inputs; call right before the command starts.

        Each distinct input folder id is decided again with ``consume=True``.
        Uses of different one-time grants are spent one at a time, not in one
        store transaction: if a later decision is refused (for example, a
        parallel call in the same task spent its grant first), uses spent by
        the earlier ones stay spent although the command does not run.
        """

        if self._inputs_consumed or not self._inputs:
            return
        for folder_id in dict.fromkeys(self._inputs):
            self._decide(folder_id, is_file=True, level=AccessLevel.READ, consume=True)
        self._inputs_consumed = True

    def _stage_output_file(self, located: LocatedTaskFile, *, already_decided: bool = False) -> str:
        if not located.parts:
            raise TaskFileRejected(f"Give a file name inside the task folder: {located.folder_id}")
        if not already_decided:
            self._decide(located.folder_id, is_file=True, level=AccessLevel.WRITE, consume=False)
        _check_spelling_parts(self.scope.workspaces_dir, located.root, located.parts)
        _require_folder(located, located.parts[:-1])
        target = self._slot() / located.parts[-1]
        self._outputs.append((target, located, False))
        return str(target)

    def _stage_output_directory(self, located: LocatedTaskFile, *, already_decided: bool = False) -> str:
        if not already_decided:
            self._decide(located.folder_id, is_file=False, level=AccessLevel.WRITE, consume=False)
        _check_spelling_parts(self.scope.workspaces_dir, located.root, located.parts)
        _require_folder(located, located.parts)
        target = self._slot()
        self._outputs.append((target, located, True))
        return str(target)

    def output_file(self, raw: str) -> str:
        """A private path for the CLI to write; copied to ``raw`` by ``publish``."""

        return self._stage_output_file(self._locate_staged(raw))

    def output_path(self, raw: str) -> str:
        """An output that may name an existing folder or a file inside one.

        Authorizes the target before probing whether it is an existing directory
        on disk so unauthorized callers cannot distinguish an existing directory
        from a file or missing path inside an unreadable folder.
        """

        located = self._locate_staged(raw)
        if not located.parts:
            return self._stage_output_directory(located)
        try:
            self._decide(located.folder_id, is_file=True, level=AccessLevel.WRITE, consume=False)
        except TaskFileRejected as file_denied:
            # The caller cannot write a file in the parent folder, but may still
            # hold WRITE access to ``located.folder_id`` itself as a subfolder.
            try:
                self._decide(located.folder_id, is_file=False, level=AccessLevel.WRITE, consume=False)
            except TaskFileRejected:
                raise file_denied from None
            if _is_existing_directory(located):
                return self._stage_output_directory(located, already_decided=True)
            raise file_denied from None
        if _is_existing_directory(located):
            return self._stage_output_directory(located)
        return self._stage_output_file(located, already_decided=True)

    def output_directory(self, raw: str) -> str:
        """A private folder for the CLI to write; its files are copied by ``publish``."""

        return self._stage_output_directory(self._locate_staged(raw))

    def _collect_pending_outputs(self) -> list[_PendingOutput]:
        pending: list[_PendingOutput] = []
        for private, located, is_directory in self._outputs:
            if is_directory:
                names = sorted(entry.name for entry in os.scandir(private) if entry.is_file(follow_symlinks=False))
                for name in names[:MAX_STAGED_OUTPUT_FILES]:
                    pending.append(
                        _PendingOutput(
                            source=private / name,
                            located=located,
                            parts=(*located.parts, name),
                            folder_id=f"{located.folder_id}/{name}",
                            display=located.display / name,
                        )
                    )
            elif private.is_file() and not private.is_symlink():
                pending.append(
                    _PendingOutput(
                        source=private,
                        located=located,
                        parts=located.parts,
                        folder_id=located.folder_id,
                        display=located.display,
                    )
                )
        return pending

    def publish(self) -> list[str]:
        """Copy what the CLI wrote into the task's folders; returns the paths written.

        Runs a non-consuming pass across every pending file (credential names,
        access, spelling) before spending one-time grants or writing anything,
        so a credential name, access refusal or misspelling on any file,
        including one the CLI wrote below an output folder, rejects the whole
        publish before anything is written. Uses of different one-time grants
        are then spent one at a time (see ``consume_inputs``). Files are written
        one by one, so a failure while writing (for example, a target that is
        now a hard-linked file or a folder) leaves the earlier files written;
        the raised ``TaskFileRejected`` lists them in ``files_written``.
        """

        pending = self._collect_pending_outputs()
        if not pending:
            return []
        for item in pending:
            _refuse_sensitive(item.folder_id)
            self._decide(item.folder_id, is_file=True, level=AccessLevel.WRITE, consume=False)
            _check_spelling_parts(self.scope.workspaces_dir, item.located.root, item.parts)
        for item in pending:
            self._decide(item.folder_id, is_file=True, level=AccessLevel.WRITE, consume=True)
        written: list[str] = []
        for item in pending:
            try:
                self._write_into(item.located, item.parts, item.source)
            except TaskFileRejected as exc:
                exc.files_written = tuple(written)
                raise
            written.append(str(item.display))
        return written

    @staticmethod
    def _write_into(located: LocatedTaskFile, parts: tuple[str, ...], source: Path) -> None:
        """Write a new file, or replace a one-link regular file in one rename; never through a link."""

        with _rejected_when_unsafe():
            with safe_open.writable_file(located.root, parts) as writer, open(source, "rb") as reader:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)

    def cleanup(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)


__all__ = [
    "FolderDecider",
    "LocatedTaskFile",
    "MAX_STAGED_FILE_BYTES",
    "TaskFileRejected",
    "TaskFileStage",
    "locate_task_file",
]
