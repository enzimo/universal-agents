"""Folder decisions for agent file use (access plan, Phase 5).

The agent file library (``custom_tools.file_access``) asks here before it
opens a file or folder in a registered root. The answer comes from the access
service (``AccessService.decide_folder``): the agent side, with the task's
person in the context so the agent may use that person's own folder, then the
person side. With authorization off there is no decision (decision D8); the
folder rules and the file library still apply.

A crawl or a Python environment writes many files into one folder in a single
tool call, so allowed answers are kept for a few seconds, keyed by the
folder the file is in, the agent, the task, the person and the access store's
version. Every grant, revocation or block changes that version, so a change
applies to the next file; a grant that ends by time is seen within the
few seconds. An answer that used a one-time grant on either side is never kept,
and refusals are never kept.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

from access_control.decisions import FILES_TOOL_ID, FolderCheck
from access_control.entities import AgentPrincipal, PersonPrincipal
from access_control.folders import folder_chain
from access_control.identity import IdentityRejected
from custom_agents.access_runtime import authorization_enabled, runtime_access, task_access
from custom_messages.contracts.access_v2 import AccessDecisionV1, AccessLevel

logger = logging.getLogger(__name__)

ALLOWED_ANSWER_SECONDS = 10.0
_MAX_KEPT_ANSWERS = 4096
_kept: dict[tuple[Any, ...], float] = {}
_kept_lock = threading.Lock()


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
    """Drop every kept answer (tests, and after the access store is replaced)."""

    with _kept_lock:
        _kept.clear()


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
) -> list[tuple[FolderCheck, str, tuple[Any, ...]]]:
    prepared: list[tuple[FolderCheck, str, tuple[Any, ...]]] = []
    for check in checks:
        chain = folder_chain(check.target_id)
        # Files directly in one folder always get the same answer: grants and
        # blocks name folders, never single files.
        folder_key = chain[1] if check.is_file and len(chain) > 1 else chain[0]
        key = _cache_key(
            team_id=team_id,
            version=version,
            principal=principal,
            person=person,
            task_id=task_id,
            folder_key=folder_key,
            level=check.level,
        )
        normalized = FolderCheck(
            target_id=chain[0],
            is_file=check.is_file,
            level=check.level,
            hand_on_for_task=True,
        )
        prepared.append((normalized, f"{'file' if check.is_file else 'folder'}.{check.level.value}", key))
    return prepared


def _keep_cacheable(
    decisions: tuple[AccessDecisionV1, ...],
    prepared: Sequence[tuple[FolderCheck, str, tuple[Any, ...]]],
) -> None:
    if len(decisions) != len(prepared) or not all(decision.allowed for decision in decisions):
        return
    for decision, (_check, _op, key) in zip(decisions, prepared):
        if not decision.consumed_grant_ids:
            _keep(key)


def decide_folders_use(agent: Any, checks: Sequence[FolderCheck]) -> tuple[AccessDecisionV1, ...] | None:
    """Decide one or more file/folder uses for one tool call, or None with authorization off.

    Every check is evaluated before any one-time grant is used; needed one-time
    grants across all checks and both sides are deduplicated and consumed in one
    all-or-nothing store write. An answer that used a one-time grant on either
    side is never cached.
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
    prepared = _prepare_checks(
        checks,
        team_id=access.team_id,
        version=access.service.store.version(access.team_id),
        principal=principal,
        person=person,
        task_id=task_id,
    )
    if all(_kept_answer(key) for _check, _op, key in prepared):
        return tuple(
            AccessDecisionV1(
                allowed=True,
                tool_id=FILES_TOOL_ID,
                operation=op,
                level=check.level,
                folder_id=check.target_id,
                reason="allowed",
            )
            for check, op, _key in prepared
        )
    decisions = access.service.decide_folders(
        agent=principal,
        person=person,
        checks=tuple(check for check, _op, _key in prepared),
        # Access for one task is bound to the request the task works on.
        task_id=principal.work_id,
    )
    _keep_cacheable(decisions, prepared)
    return decisions


def decide_folder_use(agent: Any, target_id: str, *, is_file: bool, level: AccessLevel) -> AccessDecisionV1 | None:
    """The decision for one file or folder use, or None with authorization off."""

    decisions = decide_folders_use(agent, (FolderCheck(target_id=target_id, is_file=is_file, level=level),))
    if decisions is None:
        return None
    return decisions[0]


__all__ = ["ALLOWED_ANSWER_SECONDS", "FolderCheck", "decide_folder_use", "decide_folders_use", "forget_kept_answers"]
