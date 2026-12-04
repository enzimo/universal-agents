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
seen within the few seconds. An answer that relied on a one-time grant on
either side is never kept in that cache, and refusals are never kept.

A one-time folder grant allows one tool call, however many files that call
checks in the folder (for example ``status`` followed by ``read_bytes`` on a
local media file, or reading multiple files in a shared folder). While a tool
call runs, this module remembers in memory only the one-time grant ids spent by
the call's hook-minted scope token (scoped to the task, agent and person) and
passes them into ``AccessService.decide_folders(..., reusable_grant_ids=...)``.
Every repeat check still goes through the real Cedar decision — blocks,
revocations, levels, and file-vs-folder scope are evaluated fresh — without
consuming those remembered grants again. That memory is dropped as soon as the
tool call ends (success or error) and is never shared with another call, task
or person.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from access_control.decisions import FILES_TOOL_ID, AccessService, FolderCheck, underlying_grant_id
from access_control.entities import AgentPrincipal, PersonPrincipal
from access_control.folders import folder_chain
from access_control.identity import IdentityRejected
from custom_agents.access_runtime import authorization_enabled, runtime_access, task_access
from custom_messages.contracts.access_v2 import AccessDecisionV1, AccessLevel, GrantStatus, TargetKind
from custom_tools.runtime_context import (
    active_tool_call,
    begin_tool_call,
    clear_all_tool_call_grants,
    end_tool_call,
    forget_task_tool_calls,
    remember_tool_call_grants,
    tool_call_grants,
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
    """Drop every kept answer and tool-call grant memory (tests, and after the access store is replaced)."""

    with _kept_lock:
        _kept.clear()
        _file_scoped_folders_cache.clear()
    clear_all_tool_call_grants()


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


def _active_call_token(task_id: str | None) -> str | None:
    active = active_tool_call()
    if active is None or active.task_id != task_id:
        return None
    return active.call_token


def _cache_key(
    *,
    team_id: str,
    version: int,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
    task_id: str | None,
    cache_scope: str,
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
        cache_scope,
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
    prepared: list[_PreparedCheck] = []
    for check in checks:
        chain = folder_chain(check.target_id)
        folder_key = chain[1] if check.is_file and len(chain) > 1 else chain[0]
        # Key by exact file path (with cache_scope="file") whenever any active
        # file-level grant, share, or block exists in this folder, so a
        # single-file share never opens sibling files, a folder check or
        # child-file write at the same path cannot reuse an exact-file entry,
        # and a sibling allow or folder listing never bypasses a file block.
        exact_file = check.is_file and folder_key in file_scoped_folders
        cache_scope = "file" if exact_file else "folder"
        cache_target = chain[0] if exact_file else folder_key
        key = _cache_key(
            team_id=team_id,
            version=version,
            principal=principal,
            person=person,
            task_id=task_id,
            cache_scope=cache_scope,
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
                cache_key=key,
            )
        )
    return prepared


def _used_one_time_grant(decision: AccessDecisionV1, reusable_grant_ids: frozenset[str]) -> bool:
    """Whether ``decision`` consumed a one-time grant or relied on one remembered for this call."""

    if decision.consumed_grant_ids:
        return True
    if not reusable_grant_ids:
        return False
    return any(
        underlying_grant_id(grant_id) in reusable_grant_ids
        for grant_id in (*decision.agent_grant_ids, *decision.person_grant_ids)
    )


def _keep_cacheable(
    decisions: tuple[AccessDecisionV1, ...],
    prepared: Sequence[_PreparedCheck],
    *,
    version_before: int,
    version_after: int,
    reusable_grant_ids: frozenset[str],
) -> None:
    if len(decisions) != len(prepared) or not all(decision.allowed for decision in decisions):
        return
    consumed_in_batch = frozenset(
        grant_id for decision in decisions for grant_id in decision.consumed_grant_ids
    )
    if consumed_in_batch:
        # Our own consume_all bumped the team's store version by +1; if any
        # other write also bumped it concurrently, skip caching fail-closed.
        if version_after != version_before + 1:
            return
        cache_version = version_after
    else:
        if version_after != version_before:
            return
        cache_version = version_before
    # Include grants consumed by an earlier check in this same batch (since
    # _record_allowed attributes each consumed id once) so a later check on
    # the same one-time grant is never cached.
    one_time_ids = reusable_grant_ids | consumed_in_batch
    for decision, item in zip(decisions, prepared):
        if not _used_one_time_grant(decision, one_time_ids):
            key = (item.cache_key[0], cache_version, *item.cache_key[2:])
            _keep(key)


def _allowed_from_cache(item: _PreparedCheck) -> AccessDecisionV1:
    return AccessDecisionV1(
        allowed=True,
        tool_id=FILES_TOOL_ID,
        operation=item.operation,
        level=item.check.level,
        folder_id=item.check.target_id,
        reason="allowed",
    )


def _identity_refusal(first: FolderCheck, exc: Exception) -> tuple[AccessDecisionV1]:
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


def _remember_consumed(
    call_token: str | None,
    identity_key: tuple[Any, ...],
    decisions: tuple[AccessDecisionV1, ...],
) -> None:
    if call_token is None:
        return
    consumed = tuple(dict.fromkeys(gid for decision in decisions for gid in decision.consumed_grant_ids))
    if consumed:
        remember_tool_call_grants(call_token, identity_key, consumed)


def _merge_decisions(
    prepared: Sequence[_PreparedCheck],
    uncovered_indices: Sequence[int],
    decisions: tuple[AccessDecisionV1, ...],
) -> tuple[AccessDecisionV1, ...]:
    if len(uncovered_indices) == len(prepared):
        return decisions
    merged = [_allowed_from_cache(item) for item in prepared]
    for idx, decision in zip(uncovered_indices, decisions):
        merged[idx] = decision
    return tuple(merged)


def decide_folders_use(agent: Any, checks: Sequence[FolderCheck]) -> tuple[AccessDecisionV1, ...] | None:
    """Decide one or more file/folder uses for one tool call, or None with authorization off.

    Every check not answered by the short-lived lasting allow cache goes
    through ``AccessService.decide_folders`` so Cedar evaluates blocks,
    revocations, levels, and file-vs-folder scope fresh. One-time grants
    already spent by this tool call are passed in ``reusable_grant_ids`` so
    this call can keep relying on them without consuming them again, while
    never caching any one-time-dependent allow in the lasting cache.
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
        return _identity_refusal(checks[0], exc)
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
    uncovered_indices = [idx for idx, item in enumerate(prepared) if not _kept_answer(item.cache_key)]
    if not uncovered_indices:
        return tuple(_allowed_from_cache(item) for item in prepared)
    call_token = _active_call_token(task_id)
    identity_key = _identity_key(team_id=access.team_id, principal=principal, person=person)
    reusable = tool_call_grants(call_token, identity_key) if call_token is not None else frozenset()
    uncovered = [prepared[idx] for idx in uncovered_indices]
    decisions = access.service.decide_folders(
        agent=principal,
        person=person,
        checks=tuple(item.check for item in uncovered),
        # Access for one task is bound to the request the task works on.
        task_id=principal.work_id,
        reusable_grant_ids=reusable,
    )
    if len(decisions) != len(uncovered) or not all(decision.allowed for decision in decisions):
        return decisions
    version_after = access.service.store.version(access.team_id)
    _keep_cacheable(
        decisions,
        uncovered,
        version_before=version_before,
        version_after=version_after,
        reusable_grant_ids=reusable,
    )
    _remember_consumed(call_token, identity_key, decisions)
    return _merge_decisions(prepared, uncovered_indices, decisions)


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
