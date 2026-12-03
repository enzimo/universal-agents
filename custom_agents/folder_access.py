"""Folder decisions for agent file use (access plan, Phase 5).

The agent file library (``custom_tools.file_access``) asks here before it
opens a file or folder in a registered root. The answer comes from the access
service (``AccessService.decide_folder`` / ``decide_folders``): the agent side,
with the task's person in the context so the agent may use that person's own
folder, then the person side. With authorization off there is no decision
(decision D8); the folder rules and the file library still apply.

A crawl or a Python environment writes many files into one folder in a single
tool call, so lasting allowed answers are kept for a few seconds, keyed by the
folder the file is in (or the exact file path whenever any active file-level
grant, share, or block exists in that folder), the agent, the task, the person
and the access store's version. Every grant, revocation or block changes that
version, so a change applies to the next file; a grant that ends by time is
seen within the few seconds. An answer that used a one-time grant on either
side is never kept in that cache, and refusals are never kept.

A one-time folder grant allows one tool call, however many files that call
checks in the folder (for example ``status`` followed by ``read_bytes`` on a
local media file, or writing multiple files into a one-time folder). While a
tool call runs, this module remembers in memory the folders allowed with a
one-time grant for ``(task_id, tool_call_id)`` (scoped to the agent and person)
and answers repeat checks of the same folder, or an unblocked path inside it,
at the same or a lower level without deciding again. That memory is dropped as
soon as the tool call ends (success or error) and is never shared with another
call, task or person. Checks at a higher level or on another folder decide
normally.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from access_control.decisions import FILES_TOOL_ID, AccessService, FolderCheck
from access_control.entities import AgentPrincipal, PersonPrincipal
from access_control.folders import covers, folder_chain, folder_owner, is_person_folder
from access_control.identity import IdentityRejected
from custom_agents.access_runtime import authorization_enabled, runtime_access, task_access
from custom_messages.contracts.access_v2 import AccessDecisionV1, AccessLevel, GrantStatus, TargetKind
from custom_tools.runtime_context import (
    _tool_call_folder_allows,
    _tool_call_state_lock,
    active_tool_call,
    begin_tool_call,
    clear_all_tool_call_folder_allows,
    end_tool_call,
    forget_task_tool_calls,
    tool_call_scope,
)

logger = logging.getLogger(__name__)

ALLOWED_ANSWER_SECONDS = 10.0
_MAX_KEPT_ANSWERS = 4096
_MAX_FILE_SCOPED_CACHE = 64
_kept: dict[tuple[Any, ...], float] = {}
_file_scoped_folders_cache: dict[tuple[Any, ...], frozenset[str]] = {}
_kept_lock = threading.Lock()


@dataclass(frozen=True)
class _PreparedCheck:
    check: FolderCheck
    operation: str
    folder_key: str
    scope_key: str
    exact_only: bool
    cache_key: tuple[Any, ...]


def _kept_answer(key: tuple[Any, ...]) -> bool:
    with _kept_lock:
        expires = _kept.get(key)
        if expires is None:
            return False
        if expires <= time.monotonic():
            del _kept[key]
            return False
        return True


def _keep(key: tuple[Any, ...]) -> None:
    with _kept_lock:
        if len(_kept) >= _MAX_KEPT_ANSWERS:
            _kept.clear()
        _kept[key] = time.monotonic() + ALLOWED_ANSWER_SECONDS


def forget_kept_answers() -> None:
    """Drop every kept answer and tool-call allow (tests, and after the access store is replaced)."""

    with _kept_lock:
        _kept.clear()
        _file_scoped_folders_cache.clear()
    clear_all_tool_call_folder_allows()


def _file_scoped_folders(service: AccessService, team_id: str, version: int) -> frozenset[str]:
    """Folders holding any active file-level grant, share, or block at ``version``.

    Files inside these folders cannot share a folder-keyed allow cache entry
    because sibling files may have different access (a single-file share or a
    single-file block). Cached per ``(store, team_id, version)`` so the steady
    path stays an in-memory dictionary lookup.
    """

    store = service.store
    cache_id = (id(store), getattr(store, "settings", None), team_id, version)
    with _kept_lock:
        cached = _file_scoped_folders_cache.get(cache_id)
    if cached is not None:
        return cached
    parents: set[str] = set()
    for grant in store.for_status(team_id, (GrantStatus.ACTIVE,)):
        if grant.target.kind is not TargetKind.FILE:
            continue
        try:
            chain = folder_chain(grant.target.id)
        except ValueError:
            continue
        parents.add(chain[1] if len(chain) > 1 else chain[0])
    result = frozenset(parents)
    if store.version(team_id) == version:
        with _kept_lock:
            if len(_file_scoped_folders_cache) >= _MAX_FILE_SCOPED_CACHE:
                _file_scoped_folders_cache.clear()
            _file_scoped_folders_cache[cache_id] = result
    return result


def _identity_key(
    *,
    team_id: str,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
) -> tuple[Any, ...]:
    return (
        team_id,
        principal.agent_id,
        principal.agent_type,
        principal.role,
        principal.work_id,
        person.person_id if person else None,
        tuple(sorted(person.roles)) if person else (),
    )


def _active_call_key(task_id: str | None) -> tuple[str | None, str] | None:
    active = active_tool_call()
    if active is None or active[0] != task_id or not active[1]:
        return None
    return active


def _cache_key(
    *,
    team_id: str,
    version: int,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
    task_id: str | None,
    folder_key: str,
    level: AccessLevel,
) -> tuple[Any, ...]:
    return (
        team_id,
        version,
        principal.agent_id,
        principal.agent_type,
        principal.role,
        task_id,
        person.person_id if person else None,
        tuple(sorted(person.roles)) if person else (),
        folder_key,
        level,
    )


def _prepare_checks(
    checks: Sequence[FolderCheck],
    *,
    team_id: str,
    version: int,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
    task_id: str | None,
    file_scoped_folders: frozenset[str],
) -> list[_PreparedCheck]:
    person_id = person.person_id if person is not None else None
    prepared: list[_PreparedCheck] = []
    for check in checks:
        chain = folder_chain(check.target_id)
        folder_key = chain[1] if check.is_file and len(chain) > 1 else chain[0]
        # Key by exact file path whenever any active file-level grant, share,
        # or block exists in this folder, so a single-file share never opens
        # sibling files and a sibling allow never bypasses a single-file block.
        cache_target = chain[0] if check.is_file and folder_key in file_scoped_folders else folder_key
        other_person = is_person_folder(chain[0]) and folder_owner(chain[0], person_id) != person_id
        # Another person's shared file is remembered only as that exact file so
        # a single-file share never covers sibling files in their folder.
        scope_key = chain[0] if other_person else folder_key
        exact_only = other_person and check.is_file
        key = _cache_key(
            team_id=team_id,
            version=version,
            principal=principal,
            person=person,
            task_id=task_id,
            folder_key=cache_target,
            level=check.level,
        )
        normalized = FolderCheck(
            target_id=chain[0],
            is_file=check.is_file,
            level=check.level,
            hand_on_for_task=True,
        )
        prepared.append(
            _PreparedCheck(
                check=normalized,
                operation=f"{'file' if check.is_file else 'folder'}.{check.level.value}",
                folder_key=folder_key,
                scope_key=scope_key,
                exact_only=exact_only,
                cache_key=key,
            )
        )
    return prepared


def _match_remembered_scope(
    snapshot: tuple[tuple[str, tuple[AccessLevel, bool]], ...],
    item: _PreparedCheck,
) -> str:
    """Return 'exact', 'ancestor', or '' for how ``snapshot`` covers ``item``."""

    ancestor = False
    for scope_folder, (allowed_level, exact_only) in snapshot:
        if item.check.level.rank > allowed_level.rank:
            continue
        if item.scope_key == scope_folder:
            return "exact"
        if not exact_only and covers(scope_folder, item.scope_key):
            ancestor = True
    return "ancestor" if ancestor else ""


def _tool_call_covers(
    call_key: tuple[str | None, str] | None,
    identity_key: tuple[Any, ...],
    item: _PreparedCheck,
    *,
    service: AccessService,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
) -> bool:
    if call_key is None:
        return False
    with _tool_call_state_lock:
        remembered = _tool_call_folder_allows.get(call_key, {}).get(identity_key)
        if not remembered:
            return False
        snapshot = tuple(remembered.items())
    match = _match_remembered_scope(snapshot, item)
    if match == "exact":
        return True
    if match != "ancestor":
        return False
    # A subfolder inside a remembered folder may carry its own block; never
    # bypass Cedar when an active block covers this narrower path.
    return not service.has_folder_block(
        agent=principal,
        person=person,
        folder_id=item.folder_key,
        target_id=item.check.target_id,
        task_id=principal.work_id,
    )


def _keep_cacheable(
    decisions: tuple[AccessDecisionV1, ...],
    prepared: Sequence[_PreparedCheck],
    *,
    version_before: int,
    version_after: int,
) -> None:
    if len(decisions) != len(prepared) or not all(decision.allowed for decision in decisions):
        return
    consumed_any = any(decision.consumed_grant_ids for decision in decisions)
    if consumed_any:
        # Our own consume_all bumped the team's store version by +1; if any
        # other write also bumped it concurrently, skip caching fail-closed.
        if version_after != version_before + 1:
            return
        cache_version = version_after
    else:
        if version_after != version_before:
            return
        cache_version = version_before
    for decision, item in zip(decisions, prepared):
        if not decision.consumed_grant_ids:
            key = (item.cache_key[0], cache_version, *item.cache_key[2:])
            _keep(key)


def _remember_tool_call_allows(
    call_key: tuple[str | None, str] | None,
    identity_key: tuple[Any, ...],
    decisions: tuple[AccessDecisionV1, ...],
    prepared: Sequence[_PreparedCheck],
) -> None:
    if call_key is None or len(decisions) != len(prepared) or not all(d.allowed for d in decisions):
        return
    to_store = [
        (item.scope_key, item.check.level, item.exact_only)
        for decision, item in zip(decisions, prepared)
        if decision.consumed_grant_ids
    ]
    if not to_store:
        return
    with _tool_call_state_lock:
        if len(_tool_call_folder_allows) >= _MAX_KEPT_ANSWERS and call_key not in _tool_call_folder_allows:
            _tool_call_folder_allows.clear()
        entries = _tool_call_folder_allows.setdefault(call_key, {}).setdefault(identity_key, {})
        for scope_folder, level, exact_only in to_store:
            existing = entries.get(scope_folder)
            if existing is None or level.rank > existing[0].rank:
                entries[scope_folder] = (level, exact_only)
            elif not exact_only and existing[1]:
                entries[scope_folder] = (existing[0], False)


def _allowed_from_memory(item: _PreparedCheck) -> AccessDecisionV1:
    return AccessDecisionV1(
        allowed=True,
        tool_id=FILES_TOOL_ID,
        operation=item.operation,
        level=item.check.level,
        folder_id=item.check.target_id,
        reason="allowed",
    )


def decide_folders_use(agent: Any, checks: Sequence[FolderCheck]) -> tuple[AccessDecisionV1, ...] | None:
    """Decide one or more file/folder uses for one tool call, or None with authorization off.

    Every uncovered check is evaluated before any one-time grant is used; needed
    one-time grants across all uncovered checks and both sides are deduplicated
    and consumed in one all-or-nothing store write. An answer that used a
    one-time grant on either side is never cached in the lasting cache, and is
    remembered only in memory for the active tool call.
    """

    if not checks:
        return ()
    # The switch is read first: with authorization off nothing else is needed.
    if not authorization_enabled(getattr(agent, "authorization_config", None)):
        return None
    access = runtime_access(agent)
    assert access.service is not None
    try:
        principal, person, task_id = task_access(agent, access)
    except (IdentityRejected, ValueError) as exc:
        first = checks[0]
        operation = f"{'file' if first.is_file else 'folder'}.{first.level.value}"
        return (
            AccessDecisionV1(
                allowed=False,
                tool_id=FILES_TOOL_ID,
                operation=operation,
                level=first.level,
                folder_id=first.target_id,
                reason=f"Nobody verifiably asked for this task ({exc}).",
                next_step="Tell the person; their request needs to come through the gateway again.",
            ),
        )
    version_before = access.service.store.version(access.team_id)
    file_scoped_folders = _file_scoped_folders(access.service, access.team_id, version_before)
    prepared = _prepare_checks(
        checks,
        team_id=access.team_id,
        version=version_before,
        principal=principal,
        person=person,
        task_id=task_id,
        file_scoped_folders=file_scoped_folders,
    )
    call_key = _active_call_key(task_id)
    identity_key = _identity_key(team_id=access.team_id, principal=principal, person=person)
    uncovered_indices = [
        idx
        for idx, item in enumerate(prepared)
        if not _kept_answer(item.cache_key)
        and not _tool_call_covers(
            call_key, identity_key, item, service=access.service, principal=principal, person=person
        )
    ]
    if not uncovered_indices:
        return tuple(_allowed_from_memory(item) for item in prepared)
    uncovered = [prepared[idx] for idx in uncovered_indices]
    decisions = access.service.decide_folders(
        agent=principal,
        person=person,
        checks=tuple(item.check for item in uncovered),
        # Access for one task is bound to the request the task works on.
        task_id=principal.work_id,
    )
    if len(decisions) != len(uncovered) or not all(decision.allowed for decision in decisions):
        return decisions
    version_after = access.service.store.version(access.team_id)
    _keep_cacheable(decisions, uncovered, version_before=version_before, version_after=version_after)
    _remember_tool_call_allows(call_key, identity_key, decisions, uncovered)
    if len(uncovered) == len(prepared):
        return decisions
    merged = [_allowed_from_memory(item) for item in prepared]
    for idx, decision in zip(uncovered_indices, decisions):
        merged[idx] = decision
    return tuple(merged)


def decide_folder_use(agent: Any, target_id: str, *, is_file: bool, level: AccessLevel) -> AccessDecisionV1 | None:
    """The decision for one file or folder use, or None with authorization off."""

    decisions = decide_folders_use(agent, (FolderCheck(target_id=target_id, is_file=is_file, level=level),))
    if decisions is None:
        return None
    return decisions[0]


__all__ = [
    "ALLOWED_ANSWER_SECONDS",
    "FolderCheck",
    "begin_tool_call",
    "decide_folder_use",
    "decide_folders_use",
    "end_tool_call",
    "forget_kept_answers",
    "forget_task_tool_calls",
    "tool_call_scope",
]
