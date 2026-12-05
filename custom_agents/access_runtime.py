"""One access decision point for every function tool an agent calls.

A Strands ``BeforeToolCallEvent`` hook, installed for every agent and run last
(so an earlier cancellation cannot use up a one-time grant), resolves each call
through the tool catalog and asks the access service (``access_control``):

- calls another enforcement point decides are skipped: ``secure_cli`` (the
  broker's access gate) and brokered MCP operations (the broker's MCP runtime);
- who the task works for comes only from its signed task context or its
  schedule run identity, checked in this process
  (``access_control.task_identity``); work with no person runs only for
  built-in system agents, on their duties;
- the agent's role comes from its own settings: the team lead, a built-in
  system agent (``access_role: system``), or a worker;
- with authorization off, every catalog tool is allowed (decision D8: trusted
  single-person mode); the broker, the sandbox and path rules still apply;
- one-time grants are consumed atomically inside ``AccessService.decide_all``
  when the call runs (bundling secondary operation checks from
  ``custom_agents.call_access_checks`` and lazy folder checks whenever any
  primary check would spend a one-time grant, then recording the spent grant
  ids on the call's ``ToolCallScope`` so in-tool Cedar re-checks reuse them
  without consuming again), except for functions in
  ``DEFERRED_CONSUME_FUNCTIONS`` (``apply_change``), which check access without
  consuming in the hook so an approval-waiting call preserves its one-time
  grant across the durable wait and restarts, and then atomically consume
  immediately before applying — via ``decide_held_change`` (consuming
  ``fn:changes`` and the change target together on ``held_access``) or
  ``decide_call_and_claim_change`` (consuming ``fn:changes`` and claiming the
  Inbox approval in one store transaction).

A refusal cancels the call with the tool, operation, level, the reason and the
exact next step; there are no denial receipts.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Any, cast

from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from access_catalog.catalog import CatalogSource, ToolCatalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused, OperationCheck
from access_control.entities import (
    AGENT_ROLE_SYSTEM,
    AGENT_ROLE_TEAM_LEAD,
    AGENT_ROLE_WORKER,
    AgentPrincipal,
    PersonPrincipal,
    agent_role_resolver,
)
from access_control.identity import DEFAULT_CONTEXT_LIFETIME, ContextVerifier, IdentityRejected
from access_control.inbox import StoredAccessInbox
from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, AccessRequests
from access_control.task_identity import ScheduleRunLookup, job_schedule_id, resolve_task_identity
from custom_agents.call_access_checks import (
    extra_operation_checks,
    folder_checks_for_call,
    has_folder_checks,
)
from custom_messages.contracts.access_v2 import (
    AccessDecisionV1,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestV1,
    OperationResolutionV1,
    TaskContextV1,
    ToolKind,
)
from id_generation import new_id
from custom_messages.enums import ProgressState
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from storage.access_repository import AccessRepository
from storage.config import StorageSettings

logger = logging.getLogger(__name__)

ACCESS_HOOK_ORDER = float("inf")
BROKER_DISPATCH = "broker"
REASON_ACCESS_DENIED = "access_denied"


class AuthorizationOff(RuntimeError):
    """Access requests and hand-downs do not exist with authorization off (D8)."""


@dataclass
class RuntimeAccess:
    """Access decisions for one team in this process (shared by its agents)."""

    team_id: str
    enabled: bool
    catalogs: CatalogSource
    verifier: ContextVerifier
    service: AccessService | None
    # Live checks of scheduled runs that carry a schedule permit (task_identity).
    schedule_runs: ScheduleRunLookup | None = None

    @property
    def catalog(self) -> ToolCatalog:
        catalog = self.catalogs.current()
        if self.service is not None and self.service.catalog is not catalog:
            self.service.catalog = catalog
        return catalog


@lru_cache(maxsize=8)
def _runtime_access(
    team_id: str,
    enabled: bool,
    instance_root: str | None,
    storage: StorageSettings,
    cedar_binary: str | None,
) -> RuntimeAccess:
    catalogs = CatalogSource(instance_root)
    service = None
    if enabled:
        service = AccessService(
            store=AccessRepository(storage),
            catalog=catalogs.current(),
            cedar=CedarAccessClient(binary=cedar_binary),
            team_id=team_id,
            agent_role_of=agent_role_resolver(TEAM_ARCHITECT_AGENT_TYPE),
            lead_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
        )
    return RuntimeAccess(
        team_id, enabled, catalogs, ContextVerifier.from_env(), service, ScheduleRunLookup.from_storage(storage)
    )


_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})


def authorization_enabled(config: Mapping[str, Any] | None) -> bool:
    """Whether authorization is on (``authorization.enabled``; on by default).

    The one reader of the switch for agents, their tools, team construction
    and schedule checks, so they cannot disagree. Off is trusted single-person
    mode (decision D8). A value that is not a yes/no word is refused rather
    than guessed, because guessing "on" or "off" would silently change who
    may do what.
    """

    value = dict(config or {}).get("enabled", True)
    if isinstance(value, bool):
        return value
    word = str(value).strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise ValueError(f"authorization.enabled must be true or false, not {value!r}")


def runtime_access(agent: Any) -> RuntimeAccess:
    config = dict(getattr(agent, "authorization_config", {}) or {})
    storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    if storage is None:
        raise RuntimeError("The agent has no task storage, so its access cannot be decided.")
    return _runtime_access(
        str(getattr(agent, "team_id", "") or ""),
        authorization_enabled(config),
        str(getattr(agent, "instance_root", "") or "") or None,
        storage,
        str(config.get("cedar_binary_path") or "") or None,
    )


def agent_principal(agent: Any) -> AgentPrincipal:
    if bool(getattr(agent, "is_team_lead", False)):
        role = AGENT_ROLE_TEAM_LEAD
    elif str(getattr(agent, "access_role", "") or "") == AGENT_ROLE_SYSTEM:
        role = AGENT_ROLE_SYSTEM
    else:
        role = AGENT_ROLE_WORKER
    return AgentPrincipal(
        str(getattr(agent, "id", "") or ""),
        str(getattr(agent, "named_agent_type", "") or ""),
        role,
        str(getattr(agent, "team_id", "") or ""),
    )


def _active_identity(agent: Any, access: RuntimeAccess) -> TaskContextV1:
    """Who the active task works for (``access_control.task_identity``); raises when nothing proves it."""

    from custom_tools.runtime_context import active_schedule_run, active_signed_task_context

    return resolve_task_identity(
        verifier=access.verifier,
        team_id=access.team_id,
        task_context=active_signed_task_context(agent),
        schedule_run=active_schedule_run(agent),
        schedule_runs=access.schedule_runs,
    )


def task_access(agent: Any, access: RuntimeAccess) -> tuple[AgentPrincipal, PersonPrincipal | None, str | None]:
    """Who acts in the active task: the agent (with the scheduled job its task
    is a run of, ``task_identity.job_schedule_id``, and the request it works
    on as ``work_id``), the person it
    works for (None for system work), and the agent's own task id. Access for
    one task is matched on ``work_id``; the task id only pauses and resumes.

    Everything comes from the task's verified identity (``_active_identity``),
    never from message fields, so grants tied to a person or a schedule count
    only in that person's work and that schedule's runs. Raises
    ``IdentityRejected`` when the task has no valid signed context or
    schedule run identity.
    """

    from custom_tools.runtime_context import active_task_context

    task_id, _meta = active_task_context(agent)
    context = _active_identity(agent, access)
    schedule_id = job_schedule_id(context, access.schedule_runs, lead_agent_type=TEAM_ARCHITECT_AGENT_TYPE)
    principal = replace(agent_principal(agent), schedule_id=schedule_id, work_id=context.context_id)
    if context.person_id is None:
        return principal, None, task_id
    return principal, PersonPrincipal(context.person_id, context.team_id, context.person_roles), task_id


def task_person(agent: Any, access: RuntimeAccess) -> tuple[PersonPrincipal | None, str | None]:
    """The person the active task works for (None for system work) and its task id (see ``task_access``)."""

    _principal, person, task_id = task_access(agent, access)
    return person, task_id


def _claimed_person_id(meta: Any) -> str | None:
    """The person a message's gateway context names (``canonical_user_id``): a claim, never proof."""

    claimed = getattr(getattr(meta, "gateway_context", None), "canonical_user_id", None)
    return str(claimed or "").strip() or None


def _report_person_claim(
    agent: Any,
    meta: Any,
    *,
    verified_person_id: str | None,
    unverified_reason: object | None = None,
    context_id: str | None = None,
) -> None:
    """Log when the person a message names is not the one its task verifiably works for.

    The verified person (or nobody) is always the one used; this only makes the
    difference visible. ``unverified_reason`` is set when nothing valid proves
    whom the task works for. Nothing is logged when the message names nobody.
    """

    claimed = _claimed_person_id(meta)
    if claimed is None:
        return
    if unverified_reason is not None:
        logger.warning(
            "A task names a person without a valid signed context; treating it as work for nobody. "
            "event=unverified_person_ignored agent_id=%s claimed_person_id=%s reason=%s",
            getattr(agent, "id", None),
            claimed,
            unverified_reason,
        )
    elif claimed != verified_person_id:
        logger.warning(
            "A task names a different person than its verified identity; using the verified one. "
            "event=claimed_person_mismatch agent_id=%s claimed_person_id=%s verified_person_id=%s context_id=%s",
            getattr(agent, "id", None),
            claimed,
            verified_person_id,
            context_id,
        )


def report_verified_person_claim(
    agent: Any,
    meta: Any,
    *,
    verified_person_id: str | None,
    unverified_reason: object | None = None,
    context_id: str | None = None,
) -> None:
    """Log when the person a message names differs from its verified identity."""

    _report_person_claim(
        agent,
        meta,
        verified_person_id=verified_person_id,
        unverified_reason=unverified_reason,
        context_id=context_id,
    )


def verified_person_id(agent: Any) -> str | None:
    """The person the active task works for, taken from its signed context only.

    None for system work and when the task has no valid signed context, so
    private data and a person's folders stay out of reach rather than trusting
    a person id carried in message fields. When such a field names someone
    that the signed context does not, the mismatch is logged.
    """

    from custom_tools.runtime_context import active_task_context

    try:
        principal, person, _task_id = task_access(agent, runtime_access(agent))
    except (IdentityRejected, RuntimeError) as exc:
        _task_id, meta = active_task_context(agent)
        _report_person_claim(agent, meta, verified_person_id=None, unverified_reason=exc)
        return None
    person_id = person.person_id if person is not None else None
    _task_id, meta = active_task_context(agent)
    _report_person_claim(agent, meta, verified_person_id=person_id, context_id=principal.work_id)
    return person_id


def verified_meta_person_id(agent: Any, meta: Any) -> str | None:
    """The person a task with this message meta works for, from its verified identity only.

    For trusted code that reads a task's message outside a tool call, such as
    context assembly and after-turn memory upkeep (``custom_agents.memory_plugins``).
    It checks the meta like ``resolve_meta_identity`` (the signed task context
    or the schedule run identity, ``access_control.task_identity``), so it gives
    the same person ``verified_person_id`` gives the task's tools, in both
    authorization modes. None for system work and when nothing valid proves
    whom the task works for. The ``canonical_user_id`` in the message's gateway
    context is never used; when it names someone else, or nobody is verified,
    that is logged.
    """

    try:
        identity = _resolve_meta(runtime_access(agent), meta)
    except (IdentityRejected, ValueError, RuntimeError) as exc:
        _report_person_claim(agent, meta, verified_person_id=None, unverified_reason=exc)
        return None
    _report_person_claim(agent, meta, verified_person_id=identity.person_id, context_id=identity.context_id)
    return identity.person_id


@dataclass(frozen=True)
class ActingAgent:
    """Who is acting in a trusted service call: the agent and its verified person."""

    agent: AgentPrincipal
    person: PersonPrincipal | None
    task_id: str | None

    @property
    def person_id(self) -> str | None:
        return self.person.person_id if self.person else None


def acting_agent(agent: Any) -> ActingAgent:
    """The agent and the person its active task works for (from the signed context).

    Raises ``IdentityRejected`` when the task carries no valid signed context,
    in both authorization modes: services bind their plans to this person.
    """

    principal, person, task_id = task_access(agent, runtime_access(agent))
    return ActingAgent(principal, person, task_id)


def decided_elsewhere(catalog: ToolCatalog, function: str, resolution: OperationResolutionV1) -> bool:
    """Calls the broker decides: its dispatcher and brokered MCP operations."""

    if catalog.function_dispatchers.get(function) == BROKER_DISPATCH:
        return True
    tool = catalog.tools.get(resolution.tool_id)
    return tool is not None and tool.kind is ToolKind.MCP


# Functions whose pre-tool hook checks access without consuming a one-time
# grant, because their first call may only submit an Inbox approval request and
# pause on a durable wait. Trusted code inside each listed function consumes
# any one-time grant atomically right before applying its effect — via
# ``decide_held_change`` (``held_access``: ``fn:changes`` + change target
# together) or ``decide_call_and_claim_change`` (Inbox-approved: ``fn:changes``
# + approval claim in one transaction). Keyed by function name (not tool id) so
# any new function added to ``fn:changes`` later still consumes on entry by
# default.
DEFERRED_CONSUME_FUNCTIONS = frozenset({"apply_change"})


def tool_call_identity_key(
    *,
    team_id: str,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
) -> tuple[Any, ...]:
    """Bind per-call one-time grant memory to the exact team, agent, work, and person."""

    return (
        team_id,
        principal.agent_id,
        principal.agent_type,
        principal.role,
        principal.work_id,
        person.person_id if person else None,
        tuple(sorted(person.roles)) if person else (),
    )


def active_call_token(task_id: str | None) -> str | None:
    """Return the active ``ToolCallScope`` token when it belongs to ``task_id``."""

    from custom_tools.runtime_context import active_tool_call

    active = active_tool_call()
    if active is None or active.task_id != task_id:
        return None
    return active.call_token


def active_call_reusable_grants(
    task_id: str | None,
    identity_key: tuple[Any, ...],
) -> tuple[str | None, frozenset[str]]:
    """Return ``(call_token, reusable_grant_ids)`` for the active tool call."""

    call_token = active_call_token(task_id)
    if call_token is None:
        return None, frozenset()
    from custom_tools.runtime_context import tool_call_grants

    return call_token, tool_call_grants(call_token, identity_key)


def _consumed_ids_of(decisions: Sequence[AccessDecisionV1]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(gid for decision in decisions for gid in decision.consumed_grant_ids)
    )


def _unplanned_decision(
    decisions: Sequence[AccessDecisionV1],
) -> tuple[str, AccessDecisionV1] | None:
    for decision in decisions:
        if not decision.allowed:
            return "refused", decision
    for decision in decisions:
        if decision.consumed_grant_ids:
            return "consumed", decision
    return None


def remember_call_decisions(
    call_token: str | None,
    identity_key: tuple[Any, ...],
    decisions: Sequence[AccessDecisionV1],
) -> None:
    """Remember any one-time grant ids spent by ``decisions`` for the rest of ``call_token``."""

    if call_token is None:
        return
    consumed = _consumed_ids_of(decisions)
    if not consumed:
        return
    from custom_tools.runtime_context import remember_tool_call_grants

    remember_tool_call_grants(call_token, identity_key, consumed)


def observe_in_tool_decisions(
    *,
    task_id: str | None,
    reusable_grant_ids: frozenset[str],
    decisions: Sequence[AccessDecisionV1],
) -> None:
    """Warn if an in-tool decision refuses or spends another one-time grant after the call already spent one.

    A call whose pre-tool hook bundled every required check reuses the spent
    grant ids on in-tool Cedar re-checks (allowed, empty ``consumed_grant_ids``).
    A refusal or an additional one-time consumption inside such a call indicates
    either a mid-call block/revocation or an unplanned secondary decision.
    """

    if not reusable_grant_ids or not decisions:
        return
    from custom_tools.runtime_context import active_tool_call

    active = active_tool_call()
    if active is None or active.task_id != task_id:
        return
    flagged = _unplanned_decision(decisions)
    if flagged is None:
        return
    outcome, target = flagged
    newly_consumed = _consumed_ids_of(decisions)
    logger.warning(
        "An in-tool access decision %s after this tool call already spent a one-time grant. "
        "event=unplanned_in_tool_decision function=%s tool_id=%s folder_id=%s operation=%s "
        "outcome=%s call_spent=%s consumed=%s",
        outcome,
        active.function_name or "-",
        target.tool_id,
        target.folder_id or "-",
        target.operation,
        outcome,
        ",".join(sorted(reusable_grant_ids)),
        ",".join(newly_consumed) or "-",
    )


@dataclass(frozen=True)
class _CallDecisionOutcome:
    decision: AccessDecisionV1
    task_id: str | None
    identity_key: tuple[Any, ...] | None
    consumed_grant_ids: tuple[str, ...] = ()


def _task_access_or_denied(
    agent: Any,
    access: RuntimeAccess,
    resolution: OperationResolutionV1,
) -> tuple[AgentPrincipal, PersonPrincipal | None, str | None] | AccessDecisionV1:
    try:
        return task_access(agent, access)
    except (IdentityRejected, ValueError) as exc:
        return AccessDecisionV1(
            allowed=False,
            tool_id=resolution.tool_id,
            operation=resolution.operation,
            level=resolution.level,
            reason=f"Nobody verifiably asked for this task ({exc}).",
            next_step="Tell the person; their request needs to come through the gateway again.",
        )


def _decide_call_outcome(
    agent: Any,
    function: str,
    arguments: Mapping[str, Any] | None,
) -> _CallDecisionOutcome | None:
    access = runtime_access(agent)
    catalog = access.catalog
    resolution = catalog.resolve_function(function, arguments)
    if not access.enabled or decided_elsewhere(catalog, function, resolution):
        return None
    assert access.service is not None
    identity = _task_access_or_denied(agent, access, resolution)
    if isinstance(identity, AccessDecisionV1):
        return _CallDecisionOutcome(decision=identity, task_id=None, identity_key=None)
    principal, person, task_id = identity
    consume = function not in DEFERRED_CONSUME_FUNCTIONS
    identity_key = tool_call_identity_key(
        team_id=access.team_id,
        principal=principal,
        person=person,
    )
    call_token, reusable = active_call_reusable_grants(task_id, identity_key)
    primary = OperationCheck(resolution=resolution, hand_on_for_task=True)
    person_id = person.person_id if person is not None else None
    extra_ops = (
        extra_operation_checks(
            catalog,
            function,
            arguments,
            agent=agent,
            person_id=person_id,
            context_id=principal.work_id,
        )
        if consume
        else ()
    )
    extra_folders = (
        partial(
            folder_checks_for_call,
            agent,
            person_id,
            function,
            arguments,
            context_id=principal.work_id,
        )
        if consume and has_folder_checks(function)
        else None
    )
    # A worker's task gets what the team lead may hand on at once ("access follows the work").
    decisions = access.service.decide_all(
        agent=principal,
        person=person,
        checks=(primary, *extra_ops),
        task_id=principal.work_id,
        consume=consume,
        reusable_grant_ids=reusable,
        extra_checks_if_consuming=extra_folders,
    )
    if call_token is not None:
        observe_in_tool_decisions(
            task_id=task_id,
            reusable_grant_ids=reusable,
            decisions=decisions,
        )
    denied = next((decision for decision in decisions if not decision.allowed), None)
    if denied is not None:
        return _CallDecisionOutcome(decision=denied, task_id=task_id, identity_key=identity_key)
    consumed = _consumed_ids_of(decisions)
    if call_token is not None and consumed:
        remember_call_decisions(call_token, identity_key, decisions)
    return _CallDecisionOutcome(
        decision=decisions[0],
        task_id=task_id,
        identity_key=identity_key,
        consumed_grant_ids=consumed,
    )


def decide_call(
    agent: Any,
    function: str,
    arguments: Mapping[str, Any] | None,
) -> AccessDecisionV1 | None:
    """The decision for one function call, or None when this point does not decide it.

    Multi-decision calls bundle their primary check with secondary operation
    checks (and lazy folder checks when a primary one-time grant would be
    spent) in one ``AccessService.decide_all`` call so one-time grant
    consumption is all-or-nothing. Nested in-tool calls (such as
    ``save_review_lesson``) reuse the active call's spent grant ids while still
    evaluating Cedar fresh.

    Functions in ``DEFERRED_CONSUME_FUNCTIONS`` are checked with
    ``consume=False`` in the pre-tool hook and decided a second time inside
    trusted tool code immediately before the effect runs
    (``decide_held_change`` or ``decide_call_and_claim_change``). That
    intentional second decision record captures the exact moment any one-time
    grant is spent (after approval and digest checks).
    """

    outcome = _decide_call_outcome(agent, function, arguments)
    return outcome.decision if outcome is not None else None


def decide_held_change(
    agent: Any,
    *,
    change_id: str,
    change_kind: str,
) -> AccessDecisionV1 | None:
    """Decide and consume ``apply_change`` and the change kind's target together for ``held_access``.

    Uses the exact ``catalog.resolve_change(change_kind)`` operation that
    ``AccessRequests.submit_change`` checked non-consumingly via ``holds()``,
    and consumes any needed one-time grants across both checks and both sides
    in one all-or-nothing store transaction right before ``adapter.apply``.
    """

    access = runtime_access(agent)
    catalog = access.catalog
    changes_resolution = catalog.resolve_function("apply_change", {"change_id": change_id})
    if not access.enabled or decided_elsewhere(catalog, "apply_change", changes_resolution):
        return None
    target_resolution = catalog.resolve_change(change_kind)
    if target_resolution is None:
        raise HandDownRefused(f"{change_kind} is not a kind of change in the tool catalog.")
    assert access.service is not None
    identity = _task_access_or_denied(agent, access, target_resolution)
    if isinstance(identity, AccessDecisionV1):
        return identity
    principal, person, _task_id = identity
    decisions = access.service.decide_all(
        agent=principal,
        person=person,
        checks=(
            OperationCheck(resolution=changes_resolution, hand_on_for_task=True),
            OperationCheck(resolution=target_resolution, hand_on_for_task=False),
        ),
        task_id=principal.work_id,
        consume=True,
    )
    for decision in decisions:
        if not decision.allowed:
            return decision
    return decisions[-1]


def decide_call_and_claim_change(
    agent: Any,
    *,
    change_id: str,
    request_id: str,
) -> tuple[AccessDecisionV1 | None, AccessRequestV1 | None]:
    """Decide ``apply_change``, consume any one-time ``fn:changes`` grant, and claim ``request_id`` in one transaction.

    Used by ``_apply_approved`` so a crash or conflict between spending the
    deferred ``fn:changes`` grant and claiming the approved change rolls back
    both tables atomically.
    """

    access = runtime_access(agent)
    catalog = access.catalog
    resolution = catalog.resolve_function("apply_change", {"change_id": change_id})
    if not access.enabled or decided_elsewhere(catalog, "apply_change", resolution):
        return None, None
    assert access.service is not None
    identity = _task_access_or_denied(agent, access, resolution)
    if isinstance(identity, AccessDecisionV1):
        return identity, None
    principal, person, _task_id = identity
    return access.service.decide_and_claim_change(
        agent=principal,
        person=person,
        resolution=resolution,
        task_id=principal.work_id,
        request_id=request_id,
        hand_on_for_task=True,
    )


def verified_task_context(agent: Any, access: RuntimeAccess | None = None) -> TaskContextV1 | None:
    """Who the active task works for, checked (signed context or schedule run identity), or None."""

    access = access or runtime_access(agent)
    try:
        return _active_identity(agent, access)
    except (IdentityRejected, ValueError):
        return None


@dataclass(frozen=True)
class ResolvedMetaIdentity:
    """Verified identity carried by a message meta, plus whether it came from a schedule permit."""

    context: TaskContextV1
    from_permit: bool


def meta_has_signed_identity(meta: Any) -> bool:
    """Whether ``meta.gateway_context`` carries a signed task context or a schedule run identity."""

    gateway_context = getattr(meta, "gateway_context", None)
    return (
        getattr(gateway_context, "task_context", None) is not None
        or getattr(gateway_context, "schedule_run", None) is not None
    )


def resolve_meta_identity_strict(agent: Any, meta: Any) -> ResolvedMetaIdentity | None:
    """Strictly verify the signed context or schedule run identity carried by ``meta``.

    Returns ``None`` only when ``meta`` carries neither ``task_context`` nor
    ``schedule_run`` (skipping ``runtime_access`` for unsigned tasks). When
    either field is present, verifies it via ``resolve_task_identity`` and
    derives ``from_permit`` directly from ``gateway_context.schedule_run is not None``
    so no caller picks the permit flag by hand. Raises ``IdentityRejected`` or
    ``ValueError`` when the carried identity is forged, expired, malformed, or
    fails live schedule/owner checks; storage and ``RuntimeError`` infrastructure
    failures propagate so transport redelivery can retry them.
    """

    if not meta_has_signed_identity(meta):
        return None
    gateway_context = getattr(meta, "gateway_context", None)
    schedule_run = getattr(gateway_context, "schedule_run", None)
    context = _resolve_meta(runtime_access(agent), meta)
    # resolve_task_identity refuses a message carrying both task_context and schedule_run.
    return ResolvedMetaIdentity(context=context, from_permit=schedule_run is not None)


def resolve_meta_identity(agent: Any, meta: Any) -> TaskContextV1 | None:
    """Who a task with this message meta works for, checked like the active task's, or None.

    For trusted code that handles a message before it becomes the active task
    (``task_context_runtime.sign_system_escalation``).
    """

    try:
        access = runtime_access(agent)
    except RuntimeError as exc:  # no task storage: nothing can be checked here
        logger.warning("Could not check whom a message's task works for. event=task_identity_unchecked reason=%s", exc)
        return None
    try:
        return _resolve_meta(access, meta)
    except (IdentityRejected, ValueError):
        return None


def _resolve_meta(access: RuntimeAccess, meta: Any) -> TaskContextV1:
    """Who a task with this message meta works for (``resolve_task_identity``); raises when nothing proves it."""

    gateway_context = getattr(meta, "gateway_context", None)
    return resolve_task_identity(
        verifier=access.verifier,
        team_id=access.team_id,
        task_context=getattr(gateway_context, "task_context", None),
        schedule_run=getattr(gateway_context, "schedule_run", None),
        schedule_runs=access.schedule_runs,
    )


def verified_context_id(agent: Any, access: RuntimeAccess | None = None) -> str | None:
    """The active task's verified signed context id, or None when it has none.

    Delegated tasks carry their root task's signed context unchanged, so the
    id ties a worker's task to the person's request it serves.
    """

    context = verified_task_context(agent, access)
    return context.context_id if context is not None else None


def runtime_requests(agent: Any) -> AccessRequests:
    """Access requests for the agent's team; needs authorization on.

    Requests are shown on the task's access workflow as they are made
    (``custom_agents.access_workflows.WorkflowRequestWatcher``).
    """

    from custom_agents.access_workflows import WorkflowRequestWatcher, workflow_service_for

    access = runtime_access(agent)
    if access.service is None:
        raise AuthorizationOff("Authorization is off, so every tool is available without asking.")
    # Reading the catalog reloads it when instance tools or MCP servers changed
    # (an install, a discovery), so requests and hand-downs name current tools.
    _ = access.catalog
    return AccessRequests(
        service=access.service,
        inbox=StoredAccessInbox(access.service.store),
        lead_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
        watcher=WorkflowRequestWatcher(
            lambda: workflow_service_for(agent),
            lambda: verified_context_id(agent, access),
        ),
    )


def send_access_notice(
    agent: Any,
    *,
    kind: AccessNoticeKind,
    title: str,
    summary: str,
    person_id: str | None = None,
    roles: tuple[str, ...] = (),
) -> None:
    """Store a silent Inbox notice (decision D3); nothing with authorization off.

    A notice informs and grants nothing, so a failure to store it is logged
    and never stops the change it reports.
    """

    try:
        requests = runtime_requests(agent)
        requests.inbox.send_notice(
            AccessNoticeV1(
                notice_id=new_id("access_notice"),
                team_id=requests.service.team_id,
                kind=kind,
                recipient_person_id=person_id,
                recipient_roles=roles,
                title=title[:400],
                summary=summary[:4000],
                created_at_utc=requests.service.clock(),
            )
        )
    except AuthorizationOff:
        return
    except Exception:  # noqa: BLE001 - see docstring
        logger.exception("Could not store an access notice. event=access_notice_failed kind=%s", kind.value)


def send_runtime_notice_once(
    agent: Any,
    *,
    notice_id: str,
    kind: AccessNoticeKind,
    title: str,
    summary: str,
    person_id: str | None = None,
    roles: tuple[str, ...] = (),
    raise_on_error: bool = False,
) -> bool:
    """Store an Inbox notice from trusted runtime code once per ``notice_id``, in both authorization modes.

    For reports about the runtime itself (an MCP server that stopped answering,
    schedules to review), which people need whether or not access control is
    on; the Inbox shows notices in both modes. Unlike ``send_access_notice``,
    the caller derives ``notice_id`` from what it reports, so the same report
    from several agents or from every maintenance run reaches people once.
    Returns True for a newly stored notice, False if it already exists. A
    storage failure is logged and returns False unless ``raise_on_error``:
    use that when subsequent work requires the notice to have been stored.
    """

    from datetime import datetime, timezone

    try:
        stored = AccessRepository(_storage_of(agent)).create_notice_if_absent(
            AccessNoticeV1(
                notice_id=notice_id[:120],
                team_id=str(getattr(agent, "team_id", "") or ""),
                kind=kind,
                recipient_person_id=person_id,
                recipient_roles=roles,
                title=title[:400],
                summary=summary[:4000],
                created_at_utc=datetime.now(timezone.utc),
            )
        )
    except Exception:  # noqa: BLE001 - best effort unless the caller requires durable notification
        logger.exception(
            "Could not store a runtime notice. event=runtime_notice_failed kind=%s notice_id=%s", kind.value, notice_id
        )
        if raise_on_error:
            raise
        return False
    if stored:
        logger.info("Stored a runtime notice. event=runtime_notice_stored kind=%s notice_id=%s", kind.value, notice_id)
    return stored


def _storage_of(agent: Any) -> StorageSettings:
    storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    if storage is None:
        raise RuntimeError("The agent has no task storage.")
    return cast(StorageSettings, storage)


def refusal_text(decision: AccessDecisionV1) -> str:
    return json.dumps(
        {
            "status": "access_denied",
            "reason_code": REASON_ACCESS_DENIED,
            "tool_id": decision.tool_id,
            "operation": decision.operation,
            "level": decision.level.value,
            "reason": decision.reason,
            "next_step": decision.next_step
            or f"Call request_access with tool_id={decision.tool_id!r} and level={decision.level.value!r}, "
            "and say why you need it.",
        },
        sort_keys=True,
    )


def _ended_request_id(agent: Any, task_id: str) -> str | None:
    """The request (signed context id) a request's first task works on, or None for other tasks.

    Access for one task is bound to the request, which every task of it
    carries; it ends when the request's first task ends: the team lead's task
    for a person's message, or a scheduled run's task, the ones no other task
    handed on (``parent_task_id`` is empty). The id is read without checking
    the signature again: ending access takes nothing a person gave beyond the
    request, and a context that expired meanwhile must still end its access.
    """

    info = agent.task_manager.get_task_info(task_id)
    if info is None or getattr(info.task, "parent_task_id", None):
        return None
    return request_id_of(getattr(info, "meta", None))


def request_id_of(meta: Any) -> str | None:
    """The request a stored task belongs to: its signed context id, or its schedule run's; None without one.

    Every task of a request carries the request's context unchanged, so the
    id ties a worker's task, or a plan step, to the person's request. It is
    read without checking the signature again: the runtime checked the
    context when it admitted the task, and callers only compare it with the
    verified id of the active task (``verified_context_id``) or end what the
    request was given, which must work after the context expired too.
    """

    gateway_context = getattr(meta, "gateway_context", None)
    signed = getattr(gateway_context, "task_context", None)  # SignedTaskContextV1
    if signed is not None:
        return str(signed.context.context_id)
    run = getattr(gateway_context, "schedule_run", None)  # ScheduleRunIdentityV1
    return str(run.context_id) if run is not None else None


def _clean_up_ended_task(agent: Any, task_id: str, state: ProgressState) -> None:
    """When a task ends: withdraw the access requests it waited on; when it is a request's first task, end the
    access bound to the request (``_ended_request_id``).

    Runs in the task transaction. A failure is logged and the task still ends;
    its reviews stay until decided, and its grants are ended by the next
    startup check (``end_grants_of_finished_tasks``).
    """

    from custom_tools.runtime_context import forget_task_tool_calls

    forget_task_tool_calls(task_id)
    agent_type = str(getattr(agent, "named_agent_type", "") or "").strip() or None
    requests = withdraw_waiting_requests(
        agent,
        task_id,
        why=f"The task ended ({state.value}) first.",
        agent_type=agent_type,
    )
    if requests is None:
        return
    try:
        request_id = _ended_request_id(agent, task_id)
        if request_id:
            requests.service.end_task_grants([request_id])
    except Exception:  # noqa: BLE001 - see above
        logger.exception("Could not end the access of an ended task. event=task_grants_end_failed task_id=%s", task_id)


def _clean_up_released_task(agent: Any, task_id: str) -> None:
    """When another agent took the task over: withdraw the access requests this agent's run of it waited on.

    The task-release callback (``TaskManager.add_task_release_callback``,
    2026-10-17). The task goes on with its new holder, which asks again for
    itself, so the person is not asked twice. The access bound to the request
    stays: the task, and the request it belongs to, have not ended.
    """

    from custom_tools.runtime_context import forget_task_tool_calls

    forget_task_tool_calls(task_id)
    withdraw_waiting_requests(agent, task_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON)


def withdraw_waiting_requests(
    agent: Any,
    task_id: str,
    *,
    why: str,
    agent_type: str | None = None,
) -> Any:
    """Withdraw waiting access requests for ``task_id`` (by ``agent_type`` when given, else this agent's id).

    Returns the request service, or ``None`` without one (authorization off, missing storage/team, or lookup error).
    """

    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if not team_id:
        return None
    try:
        requests = runtime_requests(agent)
        if agent_type is not None:
            waiting = requests.service.store.waiting_for_task(team_id, task_id, agent_type=agent_type)
        else:
            waiting = requests.service.store.waiting_for_task(team_id, task_id, agent_id=agent.id)
    except AuthorizationOff:
        return None
    except Exception:  # noqa: BLE001 - the task still ends or moves; its reviews stay until decided
        logger.exception("Could not look up access requests of an ended task. event=access_request_lookup_failed task_id=%s", task_id)
        return None
    for request in waiting:
        try:
            if agent_type is None:
                requests.withdraw(request.request_id, why=why, expected_requester_agent_id=agent.id)
            else:
                requests.withdraw(request.request_id, why=why)
        except HandDownRefused as exc:
            logger.info(
                "Skipped withdrawing access request. event=access_request_withdraw_skipped "
                "request_id=%s task_id=%s reason=%s",
                request.request_id,
                task_id,
                exc,
            )
            continue  # decided or rebound to another agent meanwhile
        except Exception:  # noqa: BLE001 - see above
            logger.exception(
                "Could not withdraw the access request of an ended task. event=access_request_withdraw_failed "
                "request_id=%s",
                request.request_id,
            )
    return requests


def end_grants_of_finished_tasks(service: AccessService, archive: Any) -> list[str]:
    """End access for one task whose request can no longer run (the team lead's startup check).

    The task-end callback normally ends it when the request's first task ends
    (``_clean_up_ended_task``). This catches what it missed: a process that
    stopped before the callback, grants bound to one agent task (before access
    for one task covered the whole request) whose task the archive has as
    finished, and access older than a signed task context lives
    (``DEFAULT_CONTEXT_LIFETIME``), which no task can use any more. Each one is
    logged as a warning, because a missed callback is an anomaly worth seeing.
    """

    oldest = service.clock() - DEFAULT_CONTEXT_LIFETIME
    finished: list[str] = []
    for grant in service.store.task_grants(service.team_id):
        if grant.created_at_utc <= oldest:
            why, status = "older_than_any_task_context", None
        else:
            record = archive.get_archived_task(str(grant.task_id), owner_agent_id=None, include_all_agents=True)
            if record is None:
                continue  # still running, or a request that is not over
            why, status = "task_finished", getattr(record, "status", None)
        logger.warning(
            "Access for one task outlived its task; ending it now. event=task_grant_outlived_task grant_id=%s "
            "task_id=%s why=%s task_status=%s subject=%s:%s target=%s",
            grant.grant_id,
            grant.task_id,
            why,
            status,
            grant.subject.kind.value,
            grant.subject.id,
            grant.target.id,
        )
        finished.append(str(grant.task_id))
    return service.end_task_grants(finished) if finished else []


def register_task_access_cleanup(agent: Any) -> None:
    """Clean up after each ending or released task (once per agent); the team lead also checks finished tasks once."""

    callback = getattr(agent, "_task_access_terminal_callback", None)
    if callback is None:

        def callback(task_id: str, state: ProgressState, _timestamp: str) -> None:
            _clean_up_ended_task(agent, task_id, state)

        agent._task_access_terminal_callback = callback
    agent.task_manager.add_task_terminal_callback(callback)
    released = getattr(agent, "_task_access_release_callback", None)
    if released is None:
        released = partial(_clean_up_released_task, agent)
        agent._task_access_release_callback = released
    agent.task_manager.add_task_release_callback(released)
    if bool(getattr(agent, "is_team_lead", False)) and not getattr(agent, "_finished_task_grants_checked", False):
        agent._finished_task_grants_checked = True
        try:
            service = runtime_access(agent).service
            if service is not None:
                end_grants_of_finished_tasks(service, agent.task_manager.task_archive_repository)
                runtime_requests(agent).close_requests_saved_before_work_ids()
        except Exception:  # noqa: BLE001 - startup continues; the grants stay listed until the next check
            logger.exception("Could not check task-bound access of finished tasks. event=task_grants_check_failed")


def _is_turn_output(event: BeforeToolCallEvent) -> bool:
    """Whether this call is how the model hands back its answer, not an action.

    Strands delivers a structured-output model's answer (the runtime's turn
    decision, ``ModelAgentTurnDecision`` and its variants) as a call to its own
    ``StructuredOutputTool``. It does nothing and has no catalog entry, so
    deciding it like a function tool refused every turn. Checked on the tool
    object Strands selected, never on the name the model sent.
    """

    return isinstance(getattr(event, "selected_tool", None), StructuredOutputTool)


class AccessDecisionHook:
    """Strands hook that decides every function tool call (see module docstring)."""

    name = "access_decision"

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        if getattr(agent, "task_manager", None) is not None:
            register_task_access_cleanup(agent)

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call, order=ACCESS_HOOK_ORDER)
        registry.add_callback(AfterToolCallEvent, self.after_tool_call, order=-ACCESS_HOOK_ORDER)

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        from custom_tools.runtime_context import (
            begin_tool_call,
            bound_task_id,
            drop_active_tool_call,
            remember_tool_call_grants,
        )

        # Always drop any stale per-call scope from an earlier call that unwound
        # without AfterToolCallEvent before evaluating, skipping, or cancelling.
        drop_active_tool_call()
        if event.cancel_tool or _is_turn_output(event):
            return
        if event.selected_tool is None:
            # The agent has no tool by this name, so nothing can run: Strands
            # answers "Unknown tool: <name>" (this hook runs last, so no later
            # hook can route the call to a real tool). Refusing it as access
            # would tell the model a missing tool needs access; a TeamLead that
            # called its delegate_task action as a tool concluded that
            # delegation itself was broken.
            logger.info(
                "The model called a tool this agent does not have. event=unknown_tool_called agent_id=%s tool=%s",
                getattr(self.agent, "id", None),
                event.tool_use.get("name"),
            )
            return
        function = str(event.tool_use.get("name") or "").strip()
        arguments = event.tool_use.get("input")
        try:
            outcome = await asyncio.to_thread(
                _decide_call_outcome,
                self.agent,
                function,
                arguments if isinstance(arguments, Mapping) else None,
            )
        except Exception:  # noqa: BLE001 - a decision that cannot run denies
            logger.exception(
                "Access decision failed; refusing the tool call. event=access_decision_failed agent_id=%s tool=%s",
                getattr(self.agent, "id", None),
                function,
            )
            event.cancel_tool = json.dumps(
                {"status": "access_denied", "reason_code": "access_decision_failed",
                 "reason": "The access check could not run, so the call was refused."}
            )
            return
        if outcome is not None and not outcome.decision.allowed:
            event.cancel_tool = refusal_text(outcome.decision)
            return
        scope_task_id = outcome.task_id if outcome is not None else bound_task_id()
        scope = begin_tool_call(scope_task_id, function_name=function)
        if outcome is not None and outcome.identity_key is not None and outcome.consumed_grant_ids:
            remember_tool_call_grants(
                scope.call_token, outcome.identity_key, outcome.consumed_grant_ids
            )

    def after_tool_call(self, event: AfterToolCallEvent) -> None:
        del event
        from custom_tools.runtime_context import end_tool_call

        end_tool_call()


__all__ = [
    "ACCESS_HOOK_ORDER",
    "ActingAgent",
    "acting_agent",
    "AccessDecisionHook",
    "active_call_reusable_grants",
    "active_call_token",
    "authorization_enabled",
    "AuthorizationOff",
    "DEFERRED_CONSUME_FUNCTIONS",
    "ResolvedMetaIdentity",
    "RuntimeAccess",
    "agent_principal",
    "decide_call",
    "decide_call_and_claim_change",
    "decide_held_change",
    "decided_elsewhere",
    "meta_has_signed_identity",
    "observe_in_tool_decisions",
    "refusal_text",
    "register_task_access_cleanup",
    "remember_call_decisions",
    "report_verified_person_claim",
    "request_id_of",
    "resolve_meta_identity",
    "resolve_meta_identity_strict",
    "runtime_access",
    "runtime_requests",
    "send_access_notice",
    "send_runtime_notice_once",
    "task_access",
    "task_person",
    "tool_call_identity_key",
    "verified_context_id",
    "verified_meta_person_id",
    "verified_task_context",
    "withdraw_waiting_requests",
]
