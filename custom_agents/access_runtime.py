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
- each call is decided with its own stable id (``call_operation_id``). A tool
  that waits for a person inside itself pauses with a Strands interrupt, and
  Strands runs the call again from its start when it resumes, this hook
  included; the id lets the access service see that the call already took
  its one-time use, so the resumed call keeps it, and no other call gets it;
- when one tool call runs more than one access decision (such as
  ``code:unconfined``, ``knowledge_write``, execution/SSH held-access checks,
  or in-tool folder checks), this hook bundles the primary check with every
  secondary check from ``custom_agents.call_access_checks`` into one
  ``AccessService.decide_all`` call under that same ``operation_id`` so
  one-time grant consumption is all-or-nothing, then propagates the active
  ``operation_id`` via ``custom_tools.runtime_context`` so in-tool checks
  evaluate Cedar fresh without spending a second use;
- functions in ``DEFERRED_CONSUME_FUNCTIONS`` (``apply_change``) check access
  without consuming in the hook so an approval-waiting call preserves its
  one-time grant across Inbox waits and restarts, then atomically consume
  immediately before applying — via ``decide_held_change`` (consuming
  ``fn:changes`` and the change target together on ``held_access``) or
  ``decide_call_and_claim_change`` (consuming ``fn:changes`` and claiming the
  Inbox approval in one store transaction).

A refusal cancels the call with the tool, operation, level, the reason and the
exact next step; there are no denial receipts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from typing import Any, cast

from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from access_catalog.catalog import CatalogSource, ToolCatalog
from access_control.cedar import CedarAccessClient
from access_control.data_folders import folder_roots_provider
from access_control.decisions import AccessService, HandDownRefused, OperationCheck
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
from ua_kernel.agent_constants import AGENT_ROLE_SYSTEM, AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from access_control.authority_verifier import AuthorityTokenVerifier, get_process_verifier
from ua_kernel.ports.identity import IdentityRejected
from access_control.inbox import StoredAccessInbox
from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, AccessRequests
from custom_agents._ports import (
    AGENT_REQUESTS_PORT,
    TASK_CUSTODY_PORT,
    TOOL_TELEMETRY_CAPTURE_PORT,
    WORKER_STEERING_HOLD_PORT,
)
from storage.team_custody_fsm import TERMINAL_CUSTODY_STATES
from storage.team_custody_rules import (
    ARCHIVE_CLEANUP_NONE,
    ARCHIVE_CLEANUP_TASK_ENDED,
    ARCHIVE_CLEANUP_TASK_MOVED,
    archived_task_request_cleanup_mode,
)
from ua_kernel.tool_action_keys import tool_call_action_key
from custom_agents._ports import TASK_HUMAN_BLOCKERS_PORT
from runtime_settings.task_blocker_rules import (
    ACCESS_REQUEST_BLOCKER,
    SETUP_RUN_BLOCKER,
    blocker_request_ids,
)
from storage.task_manager_ports import (
    CUSTODY_MOVED_REASSIGNED,
    add_task_archive_callback,
    add_task_custody_confirmed_callback,
)
from access_control.task_identity import (
    DEFAULT_RUN_LIFETIME,
    ScheduleRunLookup,
    job_schedule_id,
    resolve_task_identity,
    resolve_task_identity_async,
)
from custom_agents.call_access_checks import execution_guard_check_for_call, extra_operation_checks, folder_check_plan_for_call, has_execution_guard_check, has_folder_checks
from access_catalog.tool_use_unwrap import original_tool_use_for
from custom_messages.contracts.access_v2 import (
    AccessDecisionV1,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestStatus,
    AccessRequestV1,
    GrantLifetime,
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


def _default_agent_trust_source() -> Any:
    """Resolve the active ``AgentProcessHost`` dynamically so cached ``RuntimeAccess`` picks up host startup.

    Ignores messaging-only process host doubles that do not expose a trust store
    (``trust_state()`` or ``host_certificate``), so an explicit process verifier can supply trust.
    """

    host = AGENT_REQUESTS_PORT.require().process_host()
    if host is None:
        return None
    if callable(getattr(host, "trust_state", None)) or hasattr(host, "host_certificate"):
        return host
    return None


_MAX_REFUSED_ACTIONS = 256


@dataclass(frozen=True)
class RefusedActionBinding:
    """Trusted-code record of the latest refused call for ``(task_id, tool_id)`` (C02, C27)."""

    tool_id: str
    operation: str
    level: str
    action_digest: str
    summary: str


@dataclass
class RuntimeAccess:
    """Access decisions for one team in this process (shared by its agents)."""

    team_id: str
    enabled: bool
    catalogs: CatalogSource
    verifier: AuthorityTokenVerifier
    service: AccessService | None
    # Live checks of scheduled runs that carry a schedule permit (task_identity).
    schedule_runs: ScheduleRunLookup | None = None
    # Trusted-code refused-action bindings keyed by (task_id, tool_id) for one-time requests (C02, C27, C42).
    _refused_actions: dict[tuple[str, str], RefusedActionBinding] = field(default_factory=dict)
    _refused_actions_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def catalog(self) -> ToolCatalog:
        catalog = self.catalogs.current()
        if self.service is not None and self.service.catalog is not catalog:
            self.service.catalog = catalog
        return catalog


def record_refused_action(
    access: RuntimeAccess,
    *,
    task_id: str,
    tool_id: str,
    operation: str,
    level: str,
    action_digest: str,
    summary: str,
) -> RefusedActionBinding:
    """Record a refused tool call's trusted-code digest + safe summary for ``(task_id, tool_id)`` (C27, C42)."""

    key = (str(task_id).strip(), str(tool_id).strip())
    binding = RefusedActionBinding(
        tool_id=key[1],
        operation=str(operation).strip(),
        level=str(level).strip().lower(),
        action_digest=action_digest,
        summary=summary,
    )
    with access._refused_actions_lock:
        access._refused_actions.pop(key, None)
        access._refused_actions[key] = binding
        while len(access._refused_actions) > _MAX_REFUSED_ACTIONS:
            oldest = next(iter(access._refused_actions))
            access._refused_actions.pop(oldest, None)
    return binding


def record_broker_access_refusal(
    payload: Mapping[str, Any],
    *,
    agent: Any = None,
    task_id: str | None = None,
    arguments: Mapping[str, Any] | None = None,
    http_status: int | None = None,
) -> RefusedActionBinding | None:
    """Record a trusted broker HTTP 403 ``access_denied`` refusal for ``(task_id, tool_id)`` (F1, C47).

    Called strictly from trusted broker client 403 handlers (``broker_web_requests``,
    ``secure_cli_tool``, ``BrokeredMCPClient``, ``broker_execution_ssh``) — never by
    parsing untrusted tool output. Uses the broker's canonical ``action_digest`` so
    ``request_access(..., lifetime="one_time")`` binds to the exact broker action.
    """

    if http_status is not None and http_status != 403:
        return None
    if not isinstance(payload, Mapping):
        return None
    if str(payload.get("reason_code") or "").strip() != REASON_ACCESS_DENIED:
        return None
    tool_id = str(payload.get("tool_id") or "").strip()
    operation = str(payload.get("operation") or "").strip()
    level = str(payload.get("level") or "").strip().lower()
    if not tool_id or not operation or not level:
        return None
    try:
        from access_control.action_binding import (
            compute_action_digest,
            summarize_refused_action,
            validate_action_digest,
        )
        from custom_agents._ports import TURN_CONTEXT_PORT

        resolved_agent = agent if agent is not None else TURN_CONTEXT_PORT.require().get_agent_ref()
        if resolved_agent is None:
            return None
        resolved_tid = str(task_id or "").strip()
        if not resolved_tid:
            active_tid, _ = TURN_CONTEXT_PORT.require().active_task_context(resolved_agent)
            resolved_tid = str(active_tid or "").strip()
        if not resolved_tid:
            resolved_tid = str(getattr(resolved_agent, "current_task_id", None) or "").strip()
        if not resolved_tid:
            return None
        access = runtime_access(resolved_agent)
        if access is None:
            return None
        digest: str | None = None
        if payload.get("action_digest"):
            try:
                digest = validate_action_digest(payload.get("action_digest"))
            except ValueError:
                digest = None
        if not digest:
            if arguments is None:
                return None
            digest = compute_action_digest(
                tool_id=tool_id,
                operation=operation,
                level=level,
                arguments=arguments,
            )
        return record_refused_action(
            access,
            task_id=resolved_tid,
            tool_id=tool_id,
            operation=operation,
            level=level,
            action_digest=digest,
            summary=summarize_refused_action(
                tool_id=tool_id,
                operation=operation,
                level=level,
                arguments=arguments,
            ),
        )
    except Exception:  # noqa: BLE001 - refusal tracking must never break broker error reporting
        logger.debug("Could not record broker access refusal for %s.", tool_id, exc_info=True)
        return None


def latest_refused_action(agent: Any, task_id: str | None, tool_id: str | None) -> RefusedActionBinding | None:
    """Return the trusted-code refused action binding for ``(task_id, tool_id)``, if any (C27, C42)."""

    tid = str(task_id or "").strip()
    tool = str(tool_id or "").strip()
    if not tid or not tool:
        return None
    try:
        access = runtime_access(agent)
    except Exception as exc:
        logger.debug("runtime_access unavailable while reading refused action for task=%s: %s", tid, exc)
        return None
    with access._refused_actions_lock:
        return access._refused_actions.get((tid, tool))


def clear_refused_actions_for_task(agent: Any, task_id: str | None) -> None:
    """Drop all recorded refused-action bindings for an ended or released task (C27, C42)."""

    tid = str(task_id or "").strip()
    if not tid:
        return
    try:
        access = runtime_access(agent)
    except Exception as exc:
        logger.debug("runtime_access unavailable while clearing refused actions for task=%s: %s", tid, exc)
        return
    with access._refused_actions_lock:
        stale = [key for key in list(access._refused_actions) if key[0] == tid]
        for key in stale:
            access._refused_actions.pop(key, None)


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
        store = AccessRepository(storage)
        service = AccessService(
            store=store,
            catalog=catalogs.current(),
            cedar=CedarAccessClient(binary=cedar_binary),
            team_id=team_id,
            agent_role_of=agent_role_resolver(TEAM_ARCHITECT_AGENT_TYPE),
            lead_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
            folder_roots=folder_roots_provider(instance_root, store, team_id),
        )
    schedule_runs = ScheduleRunLookup.from_storage(storage)
    verifier = AuthorityTokenVerifier(_default_agent_trust_source, people=schedule_runs.people)
    return RuntimeAccess(team_id, enabled, catalogs, verifier, service, schedule_runs)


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
    access = _runtime_access(
        str(getattr(agent, "team_id", "") or ""),
        authorization_enabled(config),
        str(getattr(agent, "instance_root", "") or "") or None,
        storage,
        str(config.get("cedar_binary_path") or "") or None,
    )
    override = get_process_verifier()
    if _default_agent_trust_source() is not None:
        return access
    if override is not None:
        return replace(access, verifier=override)
    return access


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

    from custom_agents._ports import TURN_CONTEXT_PORT

    return resolve_task_identity(
        verifier=access.verifier,
        team_id=access.team_id,
        task_context=TURN_CONTEXT_PORT.require().active_signed_task_context(agent),
        schedule_run=TURN_CONTEXT_PORT.require().active_schedule_run(agent),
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

    from custom_agents._ports import TURN_CONTEXT_PORT

    task_id, _meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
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


def verified_person_id(agent: Any) -> str | None:
    """The person the active task works for, taken from its signed context only.

    None for system work and when the task has no valid signed context, so
    private data and a person's folders stay out of reach rather than trusting
    a person id carried in message fields. When such a field names someone
    that the signed context does not, the mismatch is logged.
    """

    from custom_agents._ports import TURN_CONTEXT_PORT

    try:
        principal, person, _task_id = task_access(agent, runtime_access(agent))
    except (IdentityRejected, RuntimeError) as exc:
        _task_id, meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
        _report_person_claim(agent, meta, verified_person_id=None, unverified_reason=exc)
        return None
    person_id = person.person_id if person is not None else None
    _task_id, meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
    _report_person_claim(agent, meta, verified_person_id=person_id, context_id=principal.work_id)
    return person_id


def verified_meta_person_id(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> str | None:
    """The person a task with this message meta works for, from its verified identity only.

    For trusted code that reads a task's message outside a tool call, such as
    context assembly and after-turn memory upkeep (``custom_agents.memory_plugins``).
    It checks the meta like ``resolve_meta_identity`` (the authority token
    or the schedule run identity, ``access_control.task_identity``), so it gives
    the same person ``verified_person_id`` gives the task's tools, in both
    authorization modes. None for system work and when nothing valid proves
    whom the task works for. The ``canonical_user_id`` in the message's gateway
    context is never used; when it names someone else, or nobody is verified,
    that is logged.
    """

    try:
        identity = _resolve_meta(runtime_access(agent), meta, valid_at=valid_at, reached_at=reached_at)
    except (IdentityRejected, ValueError, RuntimeError) as exc:
        _report_person_claim(agent, meta, verified_person_id=None, unverified_reason=exc)
        return None
    _report_person_claim(agent, meta, verified_person_id=identity.person_id, context_id=identity.context_id)
    return identity.person_id


def verified_meta_team_view_scope(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> tuple[str | None, str | None]:
    """Return ``(person_ref, request_id)`` from ``meta``'s verified authority token only (C03).

    Returns ``(None, None)`` when ``meta`` carries no valid signed authority token, and
    ``(None, request_id)`` for verified system work. Unverified message fields such as
    ``canonical_user_id`` or ``chat_id`` are never consulted.
    """

    try:
        access = runtime_access(agent)
        identity = _resolve_meta(access, meta, valid_at=valid_at, reached_at=reached_at)
    except (IdentityRejected, ValueError, RuntimeError):
        return None, None

    request_id = identity.context_id or None
    if not identity.person_id:
        return None, request_id

    person_ref: str | None = None
    people_store = getattr(access.verifier, "_people", None) or (
        getattr(access.service, "store", None) if access.service is not None else None
    )
    team_person_fn = getattr(people_store, "team_person", None)
    if callable(team_person_fn):
        try:
            person_record = team_person_fn(access.team_id, identity.person_id)
            raw_ref = getattr(person_record, "person_ref", None)
            if isinstance(raw_ref, str) and raw_ref.strip():
                person_ref = raw_ref.strip()
        except Exception:
            person_ref = None

    if person_ref is None:
        gateway_context = getattr(meta, "gateway_context", None)
        schedule_run = getattr(gateway_context, "schedule_run", None) if gateway_context is not None else None
        permit_token = (
            schedule_run.get("permit")
            if isinstance(schedule_run, Mapping)
            else getattr(schedule_run, "permit", None)
        )
        raw_token = (
            (getattr(gateway_context, "task_context", None) if gateway_context is not None else None)
            or permit_token
        )
        if isinstance(raw_token, Mapping):
            raw_person = raw_token.get("person")
            if isinstance(raw_person, str) and raw_person.strip():
                person_ref = raw_person.strip()
        elif raw_token is not None:
            raw_person = getattr(raw_token, "person", None)
            if isinstance(raw_person, str) and raw_person.strip():
                person_ref = raw_person.strip()

    return person_ref, request_id


async def ensure_meta_issuer_known(agent: Any, meta: Any) -> bool:
    """Fetch any missing issuer certificate or stale revocations for ``meta``'s token/permit before sync checks (C12)."""

    gateway_context = getattr(meta, "gateway_context", None)
    if gateway_context is None:
        return False
    raw = getattr(gateway_context, "schedule_run", None) or getattr(gateway_context, "task_context", None)
    if raw is None:
        return False
    try:
        access = runtime_access(agent)
    except RuntimeError:
        return False
    return await access.verifier.ensure_issuer_known(raw)


def resolve_meta_identity_strict(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> TaskContextV1 | None:
    """Strictly verify a message's signed identity without downgrading invalid tokens to ownerless work.

    Returns ``None`` only when ``meta.gateway_context`` carries neither
    ``task_context`` nor ``schedule_run``. When either is present, verifies it
    through ``resolve_task_identity`` (preserving ``valid_at`` / ``reached_at``
    so JetStream redelivery after expiry still checks against ``stored_at``)
    and propagates ``IdentityRejected`` / ``ValueError`` / ``RuntimeError``.
    """

    gateway_context = getattr(meta, "gateway_context", None)
    if gateway_context is None or (
        getattr(gateway_context, "task_context", None) is None
        and getattr(gateway_context, "schedule_run", None) is None
    ):
        _report_person_claim(agent, meta, verified_person_id=None, unverified_reason="missing_context")
        return None
    identity = _resolve_meta(runtime_access(agent), meta, valid_at=valid_at, reached_at=reached_at)
    _report_person_claim(agent, meta, verified_person_id=identity.person_id, context_id=identity.context_id)
    return identity


async def resolve_meta_identity_strict_async(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> TaskContextV1 | None:
    """Async strict admission helper: fetches missing issuer trust records once, then verifies strictly."""

    await ensure_meta_issuer_known(agent, meta)
    return await asyncio.to_thread(
        resolve_meta_identity_strict,
        agent,
        meta,
        valid_at=valid_at,
        reached_at=reached_at,
    )


async def verified_meta_person_id_async(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> str | None:
    """Async admission helper: fetches missing issuer trust records once, then resolves the verified person (C12)."""

    await ensure_meta_issuer_known(agent, meta)
    return await asyncio.to_thread(verified_meta_person_id, agent, meta, valid_at=valid_at, reached_at=reached_at)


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


def tool_call_identity_key(
    *,
    team_id: str,
    principal: AgentPrincipal,
    person: PersonPrincipal | None,
) -> tuple[Any, ...]:
    """Bind per-call ``operation_id`` propagation to the exact team, agent, work, schedule, and person."""

    return (
        team_id,
        principal.agent_id,
        principal.agent_type,
        principal.role,
        principal.work_id,
        principal.schedule_id,
        person.person_id if person else None,
        tuple(sorted(person.roles)) if person else (),
    )


def active_call_for(
    task_id: str | None,
    identity_key: tuple[Any, ...],
) -> Any | None:
    """Return the active ``ActiveToolCall`` when it belongs to ``task_id`` and ``identity_key``."""

    from custom_agents._ports import TOOL_CALL_SCOPE_PORT

    active = TOOL_CALL_SCOPE_PORT.require().active_tool_call()
    if (
        active is None
        or active.operation_id is None
        or active.task_id != task_id
        or active.identity_key != identity_key
    ):
        return None
    return active


def active_call_operation_id(agent: Any) -> str | None:
    """Return the active hook-decided call's ``operation_id`` when its task and verified identity match ``agent``."""

    from custom_agents._ports import TOOL_CALL_SCOPE_PORT

    active = TOOL_CALL_SCOPE_PORT.require().active_tool_call()
    if active is None or active.operation_id is None:
        return None
    try:
        access = runtime_access(agent)
        principal, person, task_id = task_access(agent, access)
    except (IdentityRejected, ValueError, RuntimeError):
        return None
    identity_key = tool_call_identity_key(
        team_id=access.team_id,
        principal=principal,
        person=person,
    )
    matched = active_call_for(task_id, identity_key)
    return matched.operation_id if matched is not None else None


def _consumed_ids_of(decisions: Sequence[AccessDecisionV1]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(gid for decision in decisions for gid in decision.consumed_grant_ids))


def observe_in_tool_decisions(
    *,
    active: Any | None,
    decisions: Sequence[AccessDecisionV1],
) -> None:
    """Warn if an in-tool decision refuses or newly spends a grant after the hook already spent a one-time grant.

    When the pre-tool hook bundled every required check under ``operation_id``,
    in-tool Cedar re-checks reuse those held grant ids (allowed, every id in
    ``active.hook_consumed_grant_ids``). A refusal or a grant outside
    ``active.hook_consumed_grant_ids`` indicates either a mid-call
    block/revocation or an unplanned secondary decision.
    """

    if active is None or not active.hook_consumed_grant_ids or not decisions:
        return
    flagged: tuple[str, AccessDecisionV1, tuple[str, ...]] | None = None
    for decision in decisions:
        if not decision.allowed:
            flagged = ("refused", decision, ())
            break
    if flagged is None:
        for decision in decisions:
            unplanned = tuple(
                gid for gid in decision.consumed_grant_ids if gid not in active.hook_consumed_grant_ids
            )
            if unplanned:
                flagged = ("consumed", decision, unplanned)
                break
    if flagged is None:
        return
    outcome, target, unplanned_ids = flagged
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
        ",".join(sorted(active.hook_consumed_grant_ids)),
        ",".join(unplanned_ids) or "-",
    )


# Functions whose pre-tool hook checks access without consuming a one-time
# grant, because their first call may only submit an Inbox approval request and
# pause for a person. Trusted code inside each listed function consumes any
# one-time grant atomically right before applying its effect — via
# ``decide_held_change`` (``held_access``: ``fn:changes`` + change target
# together) or ``decide_call_and_claim_change`` (Inbox-approved: ``fn:changes``
# + approval claim in one store transaction). Keyed by function name (not tool
# id) so any new function added to ``fn:changes`` later still consumes on entry
# by default.
DEFERRED_CONSUME_FUNCTIONS = frozenset({"apply_change"})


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


def _one_time_binding_refusal(
    agent: Any,
    access: RuntimeAccess,
    task_id: str | None,
    resolution: OperationResolutionV1,
    arguments: Mapping[str, Any] | None,
    pending: frozenset[str],
    *,
    extra_resolutions: Sequence[OperationResolutionV1] = (),
) -> AccessDecisionV1 | None:
    """Verify C02 ``action_digest`` and ``custody_token`` binding on pending one-time grants."""

    if not pending:
        return None
    from access_control.action_binding import (
        compute_action_digest,
        verify_one_time_grant_binding,
    )

    by_tool = {res.tool_id: res for res in (resolution, *extra_resolutions)}
    digest_cache: dict[str, str] = {}
    live_token: int | None = None
    token_checked = False
    assert access.service is not None
    for grant_id in sorted(pending):
        grant = access.service.store.get(grant_id)
        if grant is None or grant.lifetime is not GrantLifetime.ONE_TIME:
            continue
        matched = by_tool.get(grant.target.id, resolution)
        expected_digest: str | None = None
        if grant.action_digest:
            expected_digest = digest_cache.get(matched.tool_id)
            if expected_digest is None:
                expected_digest = compute_action_digest(
                    tool_id=matched.tool_id,
                    operation=matched.operation,
                    level=matched.level.value,
                    arguments=arguments,
                )
                digest_cache[matched.tool_id] = expected_digest
        if grant.custody_token is not None and not token_checked:
            token_checked = True
            live_token = live_custody_token_for_task(agent, task_id)
        binding_refusal = verify_one_time_grant_binding(
            grant,
            expected_action_digest=expected_digest,
            live_custody_token=live_token,
        )
        if binding_refusal is not None:
            logger.warning(
                "Refused one-time grant use due to action_digest/custody_token mismatch (C02). "
                "event=access_one_time_binding_refused agent_id=%s task_id=%s grant_id=%s "
                "tool_id=%s operation=%s",
                getattr(agent, "id", "-"),
                task_id or "-",
                grant_id,
                matched.tool_id,
                matched.operation,
            )
            return AccessDecisionV1(
                allowed=False,
                tool_id=matched.tool_id,
                operation=matched.operation,
                level=matched.level,
                reason=binding_refusal,
                next_step=(
                    f"Call request_access(tool_id={matched.tool_id!r}, "
                    f"level={matched.level.value!r}, reason=...) for this exact action."
                ),
                blocking_policy_ids=(grant_id,),
            )
    return None


@dataclass(frozen=True)
class _CallDecisionOutcome:
    decision: AccessDecisionV1
    task_id: str | None
    identity_key: tuple[Any, ...] | None
    operation_id: str | None = None
    consumed_grant_ids: tuple[str, ...] = ()
    refusal_reason_code: str | None = None


def _decide_call_outcome(
    agent: Any,
    function: str,
    arguments: Mapping[str, Any] | None,
    *,
    operation_id: str | None = None,
    from_hook: bool = False,
    selected_tool: Any = None,
    tool_use_id: str | None = None,
    consume: bool | None = None,
) -> _CallDecisionOutcome | None:
    access = runtime_access(agent)
    catalog = access.catalog
    resolution = catalog.resolve_function(function, arguments)
    if not access.enabled or decided_elsewhere(catalog, function, resolution):
        return None
    window_guard = getattr(agent, "_custody_window_guard", None)
    if window_guard is not None:
        from custom_agents._ports import TURN_CONTEXT_PORT

        guarded_task_id, _guarded_meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
        if guarded_task_id:
            tool_def = catalog.tools.get(resolution.tool_id)
            window_check = window_guard.check_action(
                guarded_task_id,
                tool_id=resolution.tool_id,
                fresh_check=bool(tool_def.fresh_check) if tool_def is not None else False,
            )
            if not window_check.allowed:
                return _CallDecisionOutcome(
                    decision=AccessDecisionV1(
                        allowed=False,
                        tool_id=resolution.tool_id,
                        operation=resolution.operation,
                        level=resolution.level,
                        reason=window_check.reason,
                        next_step=(
                            "Wait until team services send a renewed custody confirmation."
                            if window_check.hold_until_renewed
                            else "Stop work on this task because custody has moved."
                        ),
                    ),
                    task_id=guarded_task_id,
                    identity_key=None,
                    operation_id=operation_id,
                    refusal_reason_code=window_check.code,
                )
    remote_decider = getattr(agent, "_remote_access_decider", None)
    if remote_decider is not None:
        from access_control.action_binding import compute_action_digest
        from custom_agents._ports import TURN_CONTEXT_PORT

        task_id, _task_meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
        task_list = remote_decider.current_task_list(task_id) if task_id else None
        root_task_id = task_list.root_task_id if task_list is not None else (task_id or "")
        person_ref = task_list.person if task_list is not None else None
        agent_id = str(getattr(agent, "id", "") or "")
        agent_type = str(getattr(agent, "agent_type", "") or getattr(agent, "name", "") or "")
        action_digest = compute_action_digest(
            tool_id=resolution.tool_id,
            operation=resolution.operation,
            level=resolution.level.value,
            arguments=arguments,
        )
        should_consume = (function not in DEFERRED_CONSUME_FUNCTIONS) if consume is None else consume
        remote_result = remote_decider.decide(
            task_id=task_id or "",
            root_task_id=root_task_id,
            agent_id=agent_id,
            agent_type=agent_type,
            person_ref=person_ref,
            schedule_id=None,
            tool_id=resolution.tool_id,
            operation=resolution.operation,
            level=resolution.level,
            action_digest=action_digest,
            call_operation_id=operation_id or "",
            consume_one_time=should_consume,
        )
        next_step = (
            "Wait until the host reconnects and receives a fresh block list."
            if remote_result.wait_for_fresh_block_list
            else (
                "Stop this task because the person's standing no longer allows work."
                if remote_result.stop_task_person_standing
                else "Ask for access with request_access if this task requires it."
            )
        )
        return _CallDecisionOutcome(
            decision=AccessDecisionV1(
                allowed=remote_result.allowed,
                tool_id=resolution.tool_id,
                operation=resolution.operation,
                level=resolution.level,
                reason=remote_result.reason,
                next_step=next_step,
            ),
            task_id=task_id,
            identity_key=None,
            operation_id=operation_id,
            consumed_grant_ids=(
                (remote_result.consumed_approval_id,) if remote_result.consumed_approval_id else ()
            ),
            refusal_reason_code=None if remote_result.allowed else remote_result.code,
        )
    assert access.service is not None
    identity = _task_access_or_denied(agent, access, resolution)
    if isinstance(identity, AccessDecisionV1):
        return _CallDecisionOutcome(
            decision=identity,
            task_id=None,
            identity_key=None,
            operation_id=operation_id,
        )
    principal, person, task_id = identity
    identity_key = tool_call_identity_key(
        team_id=access.team_id,
        principal=principal,
        person=person,
    )
    active = None if (from_hook or operation_id is not None) else active_call_for(task_id, identity_key)
    effective_op_id = active.operation_id if active is not None else operation_id
    person_id = person.person_id if person is not None else None
    team_id = person.team_id if person is not None else access.team_id
    primary = OperationCheck(resolution=resolution, hand_on_for_task=True)
    extra_ops = extra_operation_checks(
        catalog,
        function,
        arguments,
        agent=agent,
        person_id=person_id,
        team_id=team_id,
        context_id=principal.work_id,
        task_id=task_id,
        selected_tool=selected_tool,
        tool_use_id=tool_use_id,
    )
    from ua_kernel.ports.folder_sandbox import PlannedFolderChecksView

    folder_plan_box: list[PlannedFolderChecksView] = []
    invalid_path_reason_code: list[str | None] = []

    def _plan_folders() -> tuple[Any, ...]:
        plan = folder_check_plan_for_call(
            agent,
            person_id,
            function,
            arguments,
            context_id=principal.work_id,
        )
        folder_plan_box.append(plan)
        return plan.checks

    extra_folders = _plan_folders if has_folder_checks(function) else None
    guard_check = (
        partial(
            execution_guard_check_for_call,
            agent=agent,
            access=access,
            principal=principal,
            person=person,
            task_id=task_id,
            function=function,
            resolution=resolution,
            arguments=arguments,
        )
        if has_execution_guard_check(function)
        else None
    )

    def _before_consume(pending: frozenset[str]) -> AccessDecisionV1 | None:
        if folder_plan_box and folder_plan_box[-1].invalid_reason is not None:
            plan = folder_plan_box[-1]
            invalid_path_reason_code.append(plan.invalid_reason_code)
            return AccessDecisionV1(
                allowed=False,
                tool_id=resolution.tool_id,
                operation=resolution.operation,
                level=resolution.level,
                reason=plan.invalid_reason,
                next_step=(
                    "Use a path inside this person's folder, the shared team/ and agents/ folders, "
                    "or an allowed registered data folder."
                ),
            )
        binding_refusal = _one_time_binding_refusal(
            agent, access, task_id, resolution, arguments, pending
        )
        if binding_refusal is not None:
            return binding_refusal
        if guard_check is not None:
            return guard_check(pending_grant_ids=pending)
        return None

    before_consume = _before_consume
    should_consume = (function not in DEFERRED_CONSUME_FUNCTIONS) if consume is None else consume
    # A worker's task gets what the team lead may hand on at once ("access follows the work").
    decisions = access.service.decide_all(
        agent=principal,
        person=person,
        checks=(primary, *extra_ops),
        task_id=principal.work_id,
        consume=should_consume,
        operation_id=effective_op_id,
        extra_checks_if_consuming=extra_folders,
        before_consume=before_consume,
    )
    if active is not None:
        observe_in_tool_decisions(active=active, decisions=decisions)
    denied = next((decision for decision in decisions if not decision.allowed), None)
    if denied is not None:
        refusal_code = invalid_path_reason_code[-1] if invalid_path_reason_code else None
        if task_id and refusal_code is None and denied.tool_id == resolution.tool_id:
            from access_control.action_binding import (
                compute_action_digest,
                summarize_refused_action,
            )

            record_refused_action(
                access,
                task_id=task_id,
                tool_id=resolution.tool_id,
                operation=resolution.operation,
                level=resolution.level.value,
                action_digest=compute_action_digest(
                    tool_id=resolution.tool_id,
                    operation=resolution.operation,
                    level=resolution.level.value,
                    arguments=arguments,
                ),
                summary=summarize_refused_action(
                    tool_id=resolution.tool_id,
                    operation=resolution.operation,
                    level=resolution.level.value,
                    arguments=arguments,
                ),
            )
        return _CallDecisionOutcome(
            decision=denied,
            task_id=task_id,
            identity_key=identity_key,
            operation_id=effective_op_id,
            refusal_reason_code=refusal_code,
        )
    return _CallDecisionOutcome(
        decision=decisions[0],
        task_id=task_id,
        identity_key=identity_key,
        operation_id=effective_op_id,
        consumed_grant_ids=_consumed_ids_of(decisions),
    )


def live_custody_token_for_task(agent: Any, task_id: str | None) -> int | None:
    """Return the active task's live protocol 1 custody_token via real custody APIs, else ``None`` (C02, C27, F4).

    When ``team_custody_repo`` holds a row for ``task_id``, it is authoritative: returns a
    token ONLY while ``row.state == STATE_CLAIMED`` and ``row.holder_agent_id == agent.id``,
    never falling back to a stale cached token on the coordinator.
    """

    from storage.team_custody_fsm import STATE_CLAIMED

    tid = str(task_id or "").strip()
    if not tid:
        return None
    bridge = agent.protocol1.work_bridge
    custody_repo = getattr(bridge, "team_custody_repo", None) if bridge is not None else None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or "").strip()
    if custody_repo is not None and team_id and callable(getattr(custody_repo, "get", None)):
        row = custody_repo.get(team_id, tid)
        if row is not None:
            if (
                getattr(row, "state", None) != STATE_CLAIMED
                or str(getattr(row, "holder_agent_id", "") or "").strip() != agent_id
            ):
                return None
            row_token = getattr(row, "custody_token", None)
            if isinstance(row_token, int) and not isinstance(row_token, bool) and row_token >= 1:
                return row_token
            return None
    coord = getattr(bridge, "_custody_coordinator", None) if bridge is not None else None
    if coord is None:
        coord = agent.protocol1.custody_coordinator
    if coord is not None:
        last_token = getattr(coord, "last_custody_token", None)
        if callable(last_token):
            raw = last_token(tid)
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
                return raw
    return None


def decide_call(
    agent: Any, function: str, arguments: Mapping[str, Any] | None, *, operation_id: str | None = None
) -> AccessDecisionV1 | None:
    """The decision for one function call, or None when this point does not decide it.

    ``operation_id`` is the call's id (``call_operation_id``); a one-time use
    the decision takes is bound to it. Multi-decision calls bundle secondary
    operation checks (and lazy folder checks when a one-time grant is in play)
    into one ``AccessService.decide_all`` call so one-time grant consumption is
    all-or-nothing. Nested in-tool calls (such as ``save_review_lesson``) that
    pass ``operation_id=None`` inherit the active tool call's ``operation_id``
    so Cedar still evaluates fresh without spending a second use.
    """

    outcome = _decide_call_outcome(
        agent, function, arguments, operation_id=operation_id, from_hook=False
    )
    return outcome.decision if outcome is not None else None


def decide_held_change(
    agent: Any,
    *,
    change_id: str,
    change_kind: str,
    arguments: Mapping[str, Any] | None = None,
) -> AccessDecisionV1 | None:
    """Decide and consume ``apply_change`` and the change kind's target together for ``held_access``.

    Uses the exact ``catalog.resolve_change(change_kind)`` operation that
    ``AccessRequests.submit_change`` checked non-consumingly via ``holds()``,
    and consumes any needed one-time grants across both checks and both sides
    in one all-or-nothing store transaction right before ``adapter.apply``.
    """

    access = runtime_access(agent)
    catalog = access.catalog
    call_args: Mapping[str, Any] = arguments if arguments is not None else {"change_id": change_id}
    changes_resolution = catalog.resolve_function("apply_change", call_args)
    if not access.enabled or decided_elsewhere(catalog, "apply_change", changes_resolution):
        return None
    target_resolution = catalog.resolve_change(change_kind)
    if target_resolution is None:
        raise HandDownRefused(f"{change_kind} is not a kind of change in the tool catalog.")
    assert access.service is not None
    identity = _task_access_or_denied(agent, access, target_resolution)
    if isinstance(identity, AccessDecisionV1):
        return identity
    principal, person, task_id = identity
    identity_key = tool_call_identity_key(
        team_id=access.team_id,
        principal=principal,
        person=person,
    )
    active = active_call_for(task_id, identity_key)
    effective_op_id = active.operation_id if active is not None else None
    decisions = access.service.decide_all(
        agent=principal,
        person=person,
        checks=(
            OperationCheck(resolution=changes_resolution, hand_on_for_task=True),
            OperationCheck(resolution=target_resolution, hand_on_for_task=False),
        ),
        task_id=principal.work_id,
        consume=True,
        operation_id=effective_op_id,
        before_consume=lambda pending: _one_time_binding_refusal(
            agent,
            access,
            task_id,
            changes_resolution,
            call_args,
            pending,
            extra_resolutions=(target_resolution,),
        ),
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
    arguments: Mapping[str, Any] | None = None,
) -> tuple[AccessDecisionV1 | None, AccessRequestV1 | None]:
    """Decide ``apply_change``, consume any one-time ``fn:changes`` grant, and claim ``request_id`` in one transaction.

    Used by ``_apply_approved`` so a crash or conflict between spending the
    deferred ``fn:changes`` grant and claiming the approved change rolls back
    both tables atomically.
    """

    access = runtime_access(agent)
    catalog = access.catalog
    call_args: Mapping[str, Any] = arguments if arguments is not None else {"change_id": change_id}
    resolution = catalog.resolve_function("apply_change", call_args)
    if not access.enabled or decided_elsewhere(catalog, "apply_change", resolution):
        return None, None
    assert access.service is not None
    identity = _task_access_or_denied(agent, access, resolution)
    if isinstance(identity, AccessDecisionV1):
        return identity, None
    principal, person, task_id = identity
    identity_key = tool_call_identity_key(
        team_id=access.team_id,
        principal=principal,
        person=person,
    )
    active = active_call_for(task_id, identity_key)
    effective_op_id = active.operation_id if active is not None else None
    return access.service.decide_and_claim_change(
        agent=principal,
        person=person,
        resolution=resolution,
        task_id=principal.work_id,
        request_id=request_id,
        hand_on_for_task=True,
        operation_id=effective_op_id,
        before_consume=lambda pending: _one_time_binding_refusal(
            agent, access, task_id, resolution, call_args, pending
        ),
    )


# Prefix of the ids call_operation_id makes, so a reader of the store knows what they name.
TOOL_CALL_OPERATION_PREFIX = "tool_call:"
# Prefix for non-resumable single-call ids used when no model step exists in message history.
TOOL_CALL_EPHEMERAL_PREFIX = "tool_call_ephemeral:"


def _ephemeral_call_operation_id() -> str:
    return f"{TOOL_CALL_EPHEMERAL_PREFIX}{new_id('op')}"


def _hook_call_key(event: Any) -> str:
    tool_use = getattr(event, "tool_use", None)
    if isinstance(tool_use, Mapping):
        tool_use_id = str(tool_use.get("toolUseId") or "").strip()
        if tool_use_id:
            return f"use:{tool_use_id}:{id(tool_use)}"
    return f"obj:{id(tool_use)}"


def _message_tool_use_matches(
    message: Mapping[str, Any],
    tool_use_id: str,
) -> list[tuple[int, Mapping[str, Any]]]:
    matches: list[tuple[int, Mapping[str, Any]]] = []
    for idx, block in enumerate(message.get("content") or ()):
        if not isinstance(block, Mapping):
            continue
        use = block.get("toolUse")
        if isinstance(use, Mapping) and use.get("toolUseId") == tool_use_id:
            matches.append((idx, use))
    return matches


def _disambiguate_block_index(
    matches: Sequence[tuple[int, Mapping[str, Any]]],
    tool_use: Any,
) -> int | None:
    if tool_use is None:
        return matches[0][0] if len(matches) == 1 else None
    exact = next((idx for idx, use in matches if use is tool_use), None)
    if exact is not None:
        return exact
    tool_input = tool_use.get("input") if isinstance(tool_use, Mapping) else None
    if isinstance(tool_input, Mapping):
        input_matches = [idx for idx, use in matches if use.get("input") is tool_input]
        if len(input_matches) == 1:
            return input_matches[0]
    return matches[0][0] if len(matches) == 1 else None


def _step_block_location(
    messages: Any,
    tool_use_id: str,
    *,
    tool_use: Any = None,
) -> tuple[str, int] | None:
    """Return ``(tracking_id, block_index)`` for the model step that requested this tool use.

    Matches the exact ``tool_use`` dict object in ``message["content"]`` first,
    then falls back to unique object identity on ``tool_use["input"]`` (Strands
    passes tools a shallow copy ``dict(tool_use)`` whose ``input`` mapping is
    shared by reference), so two sibling calls in one step that repeat
    ``toolUseId`` get distinct block indices both in hooks and inside tools.
    Falls back to the sole matching block when ``tool_use`` is omitted; returns
    ``None`` if duplicate ``toolUseId`` blocks in the same step cannot be
    disambiguated.
    """

    for message in reversed(list(messages or ())):
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        matches = _message_tool_use_matches(message, tool_use_id)
        if not matches:
            continue
        tracking_id = str(message.get("tracking_id") or "")
        if not tracking_id:
            return None
        block_idx = _disambiguate_block_index(matches, tool_use)
        return (tracking_id, block_idx) if block_idx is not None else None
    return None


def step_tool_call_id(
    agent: Any,
    strands_agent: Any,
    tool_use_id: str,
    *,
    tool_name: str | None = None,
    tool_use: Any = None,
    invocation_state: Any = None,
) -> str | None:
    """Stable id of one model-driven tool call: agent id + step tracking_id + block position + toolUseId (hashed).

    Strands assigns every message a UUID ``tracking_id`` and keeps the exact
    message blocks across an interrupt/resume replay, so a paused call finds
    the same id when it runs again, while two sibling calls in the same step
    that repeat a model-supplied ``toolUseId`` (or a top-level call whose
    model-supplied id mimics ``<id>#script:<n>``) always get distinct ids.
    Returns None (and logs) when no unambiguous model step in
    ``strands_agent.messages`` asked for the call.
    """

    from custom_agents._ports import TOOL_CALL_SCOPE_PORT

    messages = getattr(strands_agent, "messages", None)
    loc: tuple[str, int] | None = None
    slot: str | None = None
    if TOOL_CALL_SCOPE_PORT.require().in_tool_script():
        parent_id = TOOL_CALL_SCOPE_PORT.require().script_parent_tool_use_id()
        if parent_id and tool_use_id:
            # Inner tool-script calls derive their step location from the outer
            # run_tool_script call, using a distinct ``script:`` namespace so a
            # model-chosen top-level toolUseId like ``<id>#script:0`` can never
            # collide with an inner script call.
            parent_use = original_tool_use_for(TOOL_CALL_SCOPE_PORT.require().script_parent_tool_use(), invocation_state)
            loc = _step_block_location(messages, parent_id, tool_use=parent_use)
            if loc is not None:
                slot = f"script:{loc[1]}"
    elif tool_use_id:
        resolved_use = original_tool_use_for(tool_use, invocation_state)
        loc = _step_block_location(messages, tool_use_id, tool_use=resolved_use)
        if loc is not None:
            slot = f"block:{loc[1]}"
    if loc is None or slot is None:
        logger.warning(
            "A tool call is not in the agent's model history, so it has no step-bound call id. "
            "event=tool_call_without_model_step agent_id=%s tool=%s tool_use_id=%s",
            getattr(agent, "id", None),
            tool_name,
            tool_use_id or None,
        )
        return None
    step, _idx = loc
    parts = "\n".join((str(getattr(agent, "id", "") or ""), step, slot, tool_use_id))
    return TOOL_CALL_OPERATION_PREFIX + hashlib.sha256(parts.encode("utf-8")).hexdigest()


def call_operation_id(agent: Any, event: BeforeToolCallEvent) -> str | None:
    """The stable id of one tool call, which a one-time use it takes is bound to.

    Strands runs a call that paused inside its tool again from its start when
    it resumes, and this hook decides it again; the same id lets the access
    service recognize the use the call already took
    (``AccessRepository.consume``). It covers the agent, the model step that
    asked for the call (the step message's ``tracking_id``: a UUID Strands
    gives every message and keeps with it, also in the paused call it
    replays), the block's position within that step (or ``script:<parent_idx>``
    for inner ``run_tool_script`` calls), and the call's tool use id. Including
    the block position guarantees that two sibling calls in the same step get
    distinct ids even if a model server repeats ``toolUseId``. The parts are
    hashed to a fixed length, because tool use ids can be long. Sibling calls
    of one step and calls of later steps get other ids, so they never pass on
    that use. An agent's id is new each time it starts, so a call's id never
    outlives its process; neither does a paused call (no Strands session is
    stored: after a restart the task continues with a fresh model turn).

    None when no unambiguous model step in the agent's history asked for the
    call: it cannot be resumed, so its use is bound to no call (the hook uses
    a fresh ephemeral id). That is logged, because every normal model-driven
    call has a unique step block.
    """

    tool_use_id = str(event.tool_use.get("toolUseId") or "")
    return step_tool_call_id(
        agent,
        getattr(event, "agent", None),
        tool_use_id,
        tool_name=event.tool_use.get("name"),
        tool_use=event.tool_use,
        invocation_state=getattr(event, "invocation_state", None),
    )


def verified_task_context(agent: Any, access: RuntimeAccess | None = None) -> TaskContextV1 | None:
    """Who the active task works for, checked (signed context or schedule run identity), or None."""

    access = access or runtime_access(agent)
    try:
        return _active_identity(agent, access)
    except (IdentityRejected, ValueError):
        return None


def resolve_meta_identity(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> TaskContextV1 | None:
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
        return _resolve_meta(access, meta, valid_at=valid_at, reached_at=reached_at)
    except (IdentityRejected, ValueError):
        return None


async def resolve_meta_identity_async(
    agent: Any,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> TaskContextV1 | None:
    """Async variant of ``resolve_meta_identity`` that fetches missing issuer trust records once first (C12)."""

    try:
        access = runtime_access(agent)
    except RuntimeError as exc:
        logger.warning("Could not check whom a message's task works for. event=task_identity_unchecked reason=%s", exc)
        return None
    gateway_context = getattr(meta, "gateway_context", None)
    try:
        return await resolve_task_identity_async(
            verifier=access.verifier,
            team_id=access.team_id,
            task_context=getattr(gateway_context, "task_context", None),
            schedule_run=getattr(gateway_context, "schedule_run", None),
            schedule_runs=access.schedule_runs,
            valid_at=valid_at,
            reached_at=reached_at,
        )
    except (IdentityRejected, ValueError):
        return None


def _resolve_meta(
    access: RuntimeAccess,
    meta: Any,
    *,
    valid_at: Any = None,
    reached_at: Any = None,
) -> TaskContextV1:
    """Who a task with this message meta works for (``resolve_task_identity``); raises when nothing proves it."""

    gateway_context = getattr(meta, "gateway_context", None)
    return resolve_task_identity(
        verifier=access.verifier,
        team_id=access.team_id,
        task_context=getattr(gateway_context, "task_context", None),
        schedule_run=getattr(gateway_context, "schedule_run", None),
        schedule_runs=access.schedule_runs,
        valid_at=valid_at,
        reached_at=reached_at,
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


def refusal_text(decision: AccessDecisionV1, *, reason_code: str | None = None) -> str:
    return json.dumps(
        {
            "status": "access_denied",
            "reason_code": reason_code or REASON_ACCESS_DENIED,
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
    """The request a stored task belongs to: its authority token's request id, or its schedule run's; None without one.

    Every task of a request carries the request's token unchanged, so the
    id ties a worker's task, or a plan step, to the person's request. It is
    read without checking the signature again: the runtime checked the
    token when it admitted the task, and callers only compare it with the
    verified id of the active task (``verified_context_id``) or end what the
    request was given, which must work after the token expired too.
    """

    gateway_context = getattr(meta, "gateway_context", None)
    token = getattr(gateway_context, "task_context", None)
    if token is not None:
        if isinstance(token, Mapping):
            bound = token.get("bound_to")
            if isinstance(bound, Mapping):
                req_id = bound.get("request_id") or bound.get("id")
                return str(req_id) if req_id else None
        else:
            bound = getattr(token, "bound_to", None)
            req_id = getattr(bound, "request_id", None) or getattr(bound, "id", None)
            if req_id:
                return str(req_id)
    run = getattr(gateway_context, "schedule_run", None)  # ScheduleRunIdentityV1
    return str(run.context_id) if run is not None else None


def _clean_up_ended_task(agent: Any, task_id: str, state: ProgressState) -> None:
    """When a task ends: withdraw the access requests it waited on; when it is a request's first task, end the
    access bound to the request (``_ended_request_id``).

    Runs in the task transaction. A failure is logged and the task still ends;
    its reviews stay until decided, and its grants are ended by the next
    startup check (``end_grants_of_finished_tasks``).
    """

    from custom_agents.change_review_runtime import withdraw_task_change_reviews

    withdraw_task_change_reviews(
        agent,
        task_id,
        expected_requester_agent_id=agent.id,
        by="task_ended",
    )
    requests = _withdraw_waiting_requests(
        agent,
        task_id,
        why=f"The task ended ({state.value}) first.",
        expected_requester_agent_id=agent.id,
    )
    if requests is None:
        return
    try:
        request_id = _ended_request_id(agent, task_id)
        if request_id:
            requests.service.end_task_grants([request_id])
    except Exception:  # noqa: BLE001 - see above
        logger.exception("Could not end the access of an ended task. event=task_grants_end_failed task_id=%s", task_id)


def rebind_waiting_task_requests(
    agent: Any, task_id: str, request_ids: Sequence[str]
) -> tuple[AccessRepository | None, list[str]]:
    """Rebind ``request_ids`` of ``task_id`` to ``agent`` while it still holds custody of ``task_id``.

    Shared by ``_on_custody_confirmed_task_requests`` (on ``custody.confirmed``),
    ``access_request_runtime._settle_requests``, and
    ``tool_setup_run_runtime._reconcile_recovered_run`` so every path
    applies the same custody check and task-scoped ``rebind_requests`` call.
    """

    if not request_ids or not TASK_CUSTODY_PORT.require().holds_task_custody(agent, task_id):
        return None, []
    agent_type = getattr(agent, "named_agent_type", None)
    if not agent_type:
        return None, []
    store = runtime_requests(agent).service.store
    moved = store.rebind_requests(
        agent.team_id,
        list(request_ids),
        agent_type=agent_type,
        to_agent_id=agent.id,
        task_id=task_id,
    )
    return store, moved


def _adopted_task_request_ids(agent: Any, task_id: str) -> tuple[list[str], bool]:
    """Request ids this agent's adopted blocker still waits on, and whether lookup succeeded.

    Supports both ``ACCESS_REQUEST_BLOCKER`` and ``SETUP_RUN_BLOCKER`` (reading
    the waiting ``PIECE_ACCESS`` request ids from the stored setup run). When a
    setup-run blocker cannot be resolved safely, returns ``([], False)`` so
    confirm-time predecessor cleanup fails closed instead of withdrawing a live
    adopted request.
    """

    blocker = TASK_HUMAN_BLOCKERS_PORT.require().get_human_interaction_blocker(agent.task_manager, task_id)
    if blocker is None:
        return [], True
    kind = blocker.get("kind")
    if kind == ACCESS_REQUEST_BLOCKER:
        return blocker_request_ids(blocker), True
    if kind == SETUP_RUN_BLOCKER:
        run_id = str(blocker.get("run_id") or "")
        if not run_id:
            return [], False
        try:
            from custom_messages.records.tool_setup_runs import PIECE_ACCESS, WAITING
            from storage.tool_setup_run_repository import ToolSetupRunRepository

            storage = getattr(agent.task_manager, "storage_settings", None)
            if storage is None:
                return [], False
            run = ToolSetupRunRepository(storage).get(run_id)
        except Exception as exc:  # noqa: BLE001 - fail closed on predecessor cleanup
            logger.warning(
                "Could not load adopted setup run on custody confirmation; skipping rebind and predecessor cleanup. "
                "event=setup_run_confirm_lookup_failed task_id=%s agent_id=%s run_id=%s error_type=%s",
                task_id,
                agent.id,
                run_id,
                type(exc).__name__,
                exc_info=exc,
            )
            return [], False
        team_id = str(getattr(agent, "team_id", "") or "")
        if run is None or run.task_id != task_id or (team_id and run.team_id != team_id):
            return [], False
        request_ids = [
            piece.request_id
            for piece in run.pieces
            if piece.kind == PIECE_ACCESS and piece.status == WAITING and piece.request_id
        ]
        return request_ids, True
    return [], True


def complete_setup_access_steps(agent: Any, run: Any) -> int:
    """Complete each workflow access step of ``run`` whose pieces are all settled (logged on failure)."""

    from custom_agents.access_workflows import workflow_service_for
    from custom_messages.records.tool_setup_runs import ACCESS_APPROVED_CODE, settled_access_steps
    from custom_messages.contracts.access_workflow_v2 import CLOSED_STEP_STATES, WorkflowProgressV2

    if not run.workflow_id:
        return 0
    service = workflow_service_for(agent)
    completed = 0
    for step_id in settled_access_steps(run):
        try:
            record = service.repository.get(run.workflow_id)
            step = record.step(step_id) if record is not None else None
            if record is None or step is None or step.state in CLOSED_STEP_STATES or step.blocked_by_person:
                continue
            service.trusted_progress(
                record,
                WorkflowProgressV2(step_id=step_id, state="complete", summary="Access approved."),
                code=ACCESS_APPROVED_CODE,
            )
            completed += 1
        except Exception as exc:  # noqa: BLE001 - the page shows the requests' own status meanwhile
            logger.warning(
                "Could not complete a workflow access step. event=tool_setup_access_step_failed run_id=%s "
                "step_id=%s error=%s",
                run.run_id,
                step_id,
                type(exc).__name__,
            )
    return completed


def complete_open_setup_access_steps_for_task(
    agent: Any, task_id: str, *, work_ids: Sequence[str] = ()
) -> int:
    """Retry completing settled ``set_up_tools`` access steps for ``task_id`` and its context workflows."""

    task_manager = getattr(agent, "task_manager", None)
    storage = getattr(task_manager, "storage_settings", None)
    team_id = str(getattr(agent, "team_id", "") or "")
    if storage is None or not team_id or not task_id:
        return 0
    from custom_agents.access_workflows import workflow_service_for
    from custom_messages.records.tool_setup_runs import settled_access_steps
    from storage.tool_setup_run_repository import ToolSetupRunRepository

    candidate_task_ids: set[str] = {task_id}
    cleaned_work_ids = tuple(dict.fromkeys(str(item) for item in work_ids if item))
    if cleaned_work_ids:
        wf_repo = workflow_service_for(agent).repository
        for work_id in cleaned_work_ids:
            for record in wf_repo.for_context(context_id=work_id, team_id=team_id):
                if record.source_task_id:
                    candidate_task_ids.add(record.source_task_id)
    repo = ToolSetupRunRepository(storage)
    completed = 0
    for candidate_task_id in sorted(candidate_task_ids):
        for run in repo.for_task(team_id=team_id, task_id=candidate_task_id):
            if run.workflow_id and settled_access_steps(run):
                completed += complete_setup_access_steps(agent, run)
    return completed


def _retry_setup_access_steps(agent: Any, task_id: str, *, work_ids: Sequence[str] = ()) -> None:
    """Retry completing settled ``set_up_tools`` access steps after a task-moved withdrawal."""

    try:
        complete_open_setup_access_steps_for_task(agent, task_id, work_ids=work_ids)
    except Exception as exc:  # noqa: BLE001 - withdrawal succeeded; recovery can still retry
        logger.warning(
            "Could not retry setup access step completion after task-moved withdrawal. "
            "event=tool_setup_access_step_retry_failed task_id=%s error_type=%s",
            task_id,
            type(exc).__name__,
            exc_info=exc,
        )


def _withdraw_request_items(
    agent: Any,
    requests: AccessRequests,
    task_id: str,
    items: Sequence[Any],
    *,
    trigger: str,
    why: str,
) -> tuple[int, list[str]]:
    """Withdraw each waiting request in ``items`` guarded by its own ``requester_agent_id``."""

    withdrawn_work_ids: list[str] = []
    withdrawn_count = 0
    for request in items:
        try:
            requests.withdraw(
                request.request_id,
                why=why,
                expected_requester_agent_id=request.requester_agent_id,
            )
            withdrawn_count += 1
            work_id = getattr(request, "work_id", None)
            if work_id:
                withdrawn_work_ids.append(str(work_id))
        except HandDownRefused as exc:
            logger.info(
                "Skipped withdrawing an access request that was already decided or moved. "
                "event=access_request_withdraw_skipped task_id=%s agent_id=%s request_id=%s trigger=%s detail=%s",
                task_id,
                agent.id,
                request.request_id,
                trigger,
                exc,
            )
        except Exception:  # noqa: BLE001 - continue cleaning up remaining requests
            logger.exception(
                "Could not withdraw an access request during %s cleanup. "
                "event=access_request_withdraw_failed task_id=%s request_id=%s trigger=%s",
                trigger,
                task_id,
                request.request_id,
                trigger,
            )
    return withdrawn_count, withdrawn_work_ids


def _withdraw_predecessor_waiting_requests(
    agent: Any,
    task_id: str,
    *,
    keep_request_ids: frozenset[str],
    trigger: str = "confirm",
    why: str = CUSTODY_MOVE_WITHDRAWAL_REASON,
) -> int:
    """Withdraw waiting requests still owned by a previous holder while ``agent`` holds custody.

    Runs only when ``team_services_task_custody`` explicitly names ``agent`` as
    the active ``STATE_CLAIMED`` holder. Never touches this agent's own
    requests or any request id named by an adopted blocker or setup run, and
    guards every withdrawal with the predecessor's ``expected_requester_agent_id``.
    """

    if not TASK_CUSTODY_PORT.require().authoritatively_holds_custody(agent, task_id):
        return 0
    try:
        requests = runtime_requests(agent)
        store = requests.service.store
        waiting_by_task = getattr(store, "waiting_for_task_id", None)
        if not callable(waiting_by_task):
            logger.warning(
                "Access store does not implement waiting_for_task_id; skipping predecessor request cleanup. "
                "event=access_request_predecessor_lookup_unsupported task_id=%s agent_id=%s store_type=%s",
                task_id,
                agent.id,
                type(store).__name__,
            )
            return 0
        waiting = waiting_by_task(agent.team_id, task_id)
    except AuthorizationOff:
        return 0
    except Exception:  # noqa: BLE001 - custody stays confirmed
        logger.exception(
            "Could not look up predecessor access requests during %s cleanup. "
            "event=access_request_lookup_failed task_id=%s agent_id=%s trigger=%s",
            trigger,
            task_id,
            agent.id,
            trigger,
        )
        return 0
    stale = [
        request
        for request in waiting
        if request.requester_agent_id
        and request.requester_agent_id != agent.id
        and request.request_id not in keep_request_ids
    ]
    withdrawn_count, withdrawn_work_ids = _withdraw_request_items(
        agent,
        requests,
        task_id,
        stale,
        trigger=trigger,
        why=why,
    )
    if withdrawn_count:
        logger.info(
            "Withdrew stale predecessor access requests for an authoritatively held task. "
            "event=access_requests_predecessor_withdrawn trigger=%s task_id=%s agent_id=%s count=%s",
            trigger,
            task_id,
            agent.id,
            withdrawn_count,
        )
        if why == CUSTODY_MOVE_WITHDRAWAL_REASON:
            _retry_setup_access_steps(agent, task_id, work_ids=withdrawn_work_ids)
    return withdrawn_count


def _waiting_setup_runs_for_archived_task(agent: Any, task_id: str) -> tuple[Any, list[Any]]:
    """Return ``(repository, waiting_runs)`` for ``task_id`` during archive cleanup."""

    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return None, []
    try:
        from custom_messages.records.tool_setup_runs import RUN_WAITING
        from storage.tool_setup_run_repository import run_repository_for_agent

        repo = run_repository_for_agent(agent, optional=True)
        if repo is None:
            return None, []
        readable, unreadable = repo.for_task_partitioned(team_id=team_id, task_id=task_id)
        for err in unreadable:
            logger.warning(
                "Skipping unreadable setup run during archived-task cleanup. "
                "event=tool_setup_run_unreadable team_id=%s run_id=%s task_id=%s",
                team_id,
                getattr(err, "run_id", None) or "-",
                getattr(err, "task_id", None) or task_id,
            )
        runs = [run for run in readable if run.status == RUN_WAITING]
        return repo, runs
    except Exception:  # noqa: BLE001 - archive already committed; finished-task recovery retries
        logger.exception(
            "Could not look up waiting setup runs for archived task. "
            "event=tool_setup_run_archive_lookup_failed task_id=%s agent_id=%s",
            task_id,
            agent.id,
        )
        return None, []


def _stop_archived_setup_runs(
    agent: Any,
    repo: Any,
    runs: Sequence[Any],
    *,
    task_id: str,
    status_label: str,
    custody_row: Any,
    custody_lookup_failed: bool,
) -> int:
    """Stop waiting setup runs on an archived task when custody authorizes cleanup."""

    if repo is None or not runs:
        return 0
    from custom_messages.records.tool_setup_runs import TASK_ENDED_STOP_REASON

    stopped = 0
    for run in runs:
        mode = archived_task_request_cleanup_mode(
            custody_row,
            archiving_agent_id=agent.id,
            requester_agent_id=getattr(run, "agent_id", None),
            custody_lookup_failed=custody_lookup_failed,
        )
        if mode == ARCHIVE_CLEANUP_NONE:
            continue
        try:
            if repo.stop_waiting(run.run_id, stop_reason=TASK_ENDED_STOP_REASON):
                stopped += 1
                logger.info(
                    "Stopped a waiting setup run for an archived task. "
                    "event=tool_setup_run_task_ended run_id=%s task_id=%s agent_id=%s status=%s",
                    run.run_id,
                    task_id,
                    agent.id,
                    status_label,
                )
        except Exception:  # noqa: BLE001 - continue stopping remaining runs; sweep retries
            logger.exception(
                "Could not stop a waiting setup run for an archived task. "
                "event=tool_setup_run_archive_stop_failed run_id=%s task_id=%s agent_id=%s",
                run.run_id,
                task_id,
                agent.id,
            )
    return stopped


def _clean_up_archived_task(agent: Any, task_id: str, status_label: str) -> None:
    """After a task is archived: withdraw eligible waiting requests and stop waiting setup runs.

    Reads waiting requests and waiting setup runs for ``task_id`` before
    consulting ``team_services_task_custody`` so archives with nothing waiting
    skip the extra custody query. Both own and foreign waits consult
    ``archived_task_request_cleanup_mode``: ``stop_requested`` and terminal
    custody withdraw with task-ended wording; an archiving holder without
    ``stop_requested`` withdraws its own waits with task-ended wording and a
    predecessor's leftover waits with non-blocking
    ``CUSTODY_MOVE_WITHDRAWAL_REASON``; live foreign holders and store errors
    fail closed for both own and foreign waits.
    """

    requests: AccessRequests | None = None
    waiting: list[Any] = []
    try:
        requests = runtime_requests(agent)
        waiting = list(requests.service.store.waiting_for_task_id(agent.team_id, task_id))
    except AuthorizationOff:
        requests = None
        waiting = []
    except Exception:  # noqa: BLE001 - archive already committed; finished-task recovery retries
        logger.exception(
            "Could not look up waiting access requests for archived task. "
            "event=access_request_archive_lookup_failed task_id=%s agent_id=%s status=%s",
            task_id,
            agent.id,
            status_label,
        )
        requests = None
        waiting = []
    setup_repo, waiting_runs = _waiting_setup_runs_for_archived_task(agent, task_id)
    if not waiting and not waiting_runs:
        return
    custody_row, custody_lookup_failed = TASK_CUSTODY_PORT.require().load_archived_task_custody_row(agent, task_id)
    if requests is not None and waiting:
        task_ended_why = f"The task ended ({status_label}) first."
        own_ended: list[Any] = []
        foreign_ended: list[Any] = []
        foreign_moved: list[Any] = []
        for request in waiting:
            mode = archived_task_request_cleanup_mode(
                custody_row,
                archiving_agent_id=agent.id,
                requester_agent_id=request.requester_agent_id,
                custody_lookup_failed=custody_lookup_failed,
            )
            if mode == ARCHIVE_CLEANUP_NONE:
                continue
            if request.requester_agent_id == agent.id:
                own_ended.append(request)
            elif mode == ARCHIVE_CLEANUP_TASK_MOVED:
                foreign_moved.append(request)
            else:
                foreign_ended.append(request)
        if own_ended:
            _withdraw_request_items(agent, requests, task_id, own_ended, trigger="archive_own", why=task_ended_why)
        foreign_withdrawn = 0
        if foreign_ended:
            count, _work_ids = _withdraw_request_items(
                agent, requests, task_id, foreign_ended, trigger="archive_foreign", why=task_ended_why
            )
            foreign_withdrawn += count
        if foreign_moved:
            count, _work_ids = _withdraw_request_items(
                agent,
                requests,
                task_id,
                foreign_moved,
                trigger="archive_foreign_moved",
                why=CUSTODY_MOVE_WITHDRAWAL_REASON,
            )
            foreign_withdrawn += count
        if foreign_withdrawn:
            logger.info(
                "Withdrew foreign waiting access requests for an archived task. "
                "event=access_requests_archived_foreign_withdrawn task_id=%s agent_id=%s status=%s count=%s",
                task_id,
                agent.id,
                status_label,
                foreign_withdrawn,
            )
    _stop_archived_setup_runs(
        agent,
        setup_repo,
        waiting_runs,
        task_id=task_id,
        status_label=status_label,
        custody_row=custody_row,
        custody_lookup_failed=custody_lookup_failed,
    )


def withdraw_predecessor_waiting_requests_for_task(
    agent: Any, task_id: str, *, trigger: str = "recovery"
) -> int:
    """Withdraw waiting requests still owned by another holder on ``task_id`` while ``agent`` holds custody.

    Fails closed when ``agent`` does not authoritatively hold custody or when an
    adopted blocker or setup run cannot be resolved cleanly, so live adopted
    waits are never withdrawn. Called both on first custody confirmation and
    from periodic access-wait recovery so a late request submitted by a stale
    holder after confirmation is still withdrawn.
    """

    adopted_ids, blocker_ok = _adopted_task_request_ids(agent, task_id)
    if not blocker_ok:
        return 0
    return _withdraw_predecessor_waiting_requests(
        agent,
        task_id,
        keep_request_ids=frozenset(adopted_ids),
        trigger=trigger,
    )


def _on_custody_confirmed_task_requests(agent: Any, task_id: str) -> None:
    """On first custody confirmation: rebind adopted wait requests and withdraw stale predecessor waits.

    Registered with ``TaskManager.add_task_custody_confirmed_callback`` and
    invoked once when ``awaiting_custody`` transitions from True to False.
    When ``task_id`` is already terminal, skips rebind and withdraws remaining
    waiting requests with the task-ended wording so workflow steps keep
    blocking as withdrawn. Otherwise, adopted ``ACCESS_REQUEST_BLOCKER`` and
    ``SETUP_RUN_BLOCKER`` requests are rebound to this agent, and any other
    waiting requests still bound to a previous holder on ``task_id`` are
    withdrawn as ``CUSTODY_MOVE_WITHDRAWAL_REASON`` once
    ``team_services_task_custody`` names this agent as holder.
    """

    info = agent.task_manager.get_task_info(task_id)
    if info is not None and agent.task_manager.is_terminal_state(info.state):
        from custom_agents.change_review_runtime import withdraw_task_change_reviews

        withdraw_task_change_reviews(
            agent,
            task_id,
            expected_requester_agent_id=agent.id,
            by="task_ended",
        )
        why = f"The task ended ({info.state.value}) first."
        _withdraw_waiting_requests(
            agent,
            task_id,
            why=why,
            expected_requester_agent_id=agent.id,
        )
        _withdraw_predecessor_waiting_requests(
            agent,
            task_id,
            keep_request_ids=frozenset(),
            trigger="confirm_terminal",
            why=why,
        )
        return
    adopted_ids, blocker_ok = _adopted_task_request_ids(agent, task_id)
    if adopted_ids:
        try:
            _store, moved = rebind_waiting_task_requests(agent, task_id, adopted_ids)
        except AuthorizationOff:
            return
        except Exception:  # noqa: BLE001 - custody stays confirmed; periodic recovery retries
            logger.exception(
                "Could not rebind adopted task's waiting access requests on custody confirmation. "
                "event=access_request_confirm_rebind_failed task_id=%s agent_id=%s request_ids=%s",
                task_id,
                agent.id,
                ",".join(adopted_ids),
            )
        else:
            if moved:
                logger.info(
                    "Rebound adopted task's waiting access requests on custody confirmation. "
                    "event=access_requests_rebound_on_confirm task_id=%s agent_id=%s request_ids=%s",
                    task_id,
                    agent.id,
                    ",".join(moved),
                )
    if blocker_ok:
        _withdraw_predecessor_waiting_requests(
            agent,
            task_id,
            keep_request_ids=frozenset(adopted_ids),
            trigger="confirm",
        )
    try:
        from custom_agents.change_review_runtime import rebind_change_reviews_for_task

        rebind_change_reviews_for_task(agent, task_id)
    except Exception:  # noqa: BLE001 - custody stays confirmed; periodic recovery retries
        logger.exception(
            "Could not rebind adopted task's waiting change reviews on custody confirmation. "
            "event=change_review_confirm_rebind_failed task_id=%s agent_id=%s",
            task_id,
            agent.id,
        )


def _clean_up_released_task(agent: Any, task_id: str, reason: str | None = None) -> None:
    """When a confirmed task is released: withdraw only the access requests this agent owns.

    The task-release callback (``TaskManager.add_task_release_callback``).
    Only an explicit move to another agent (``custody.moved`` ``reassigned``)
    records ``CUSTODY_MOVE_WITHDRAWAL_REASON`` so access workflow steps treat
    it as non-blocking while the new holder asks again. Task stops
    (``cancelled``, ``withdrawn``) and unspecified release reasons record a
    task-ended note so their workflow steps keep blocking as withdrawn.
    A departing holder never withdraws requests owned by another agent; stale
    predecessor requests are cleaned up by the verified current holder on
    ``custody.confirmed``.
    """

    if reason == CUSTODY_MOVED_REASSIGNED:
        why = CUSTODY_MOVE_WITHDRAWAL_REASON
    elif reason is None or not str(reason).strip():
        logger.warning(
            "Task released without a custody reason; withdrawing waiting access requests as task-ended. "
            "event=task_release_missing_reason task_id=%s agent_id=%s",
            task_id,
            agent.id,
        )
        why = "The task ended first."
    else:
        why = f"The task ended ({reason}) first."
    _withdraw_waiting_requests(
        agent,
        task_id,
        why=why,
        expected_requester_agent_id=agent.id,
    )
    if reason != CUSTODY_MOVED_REASSIGNED:
        from custom_agents.change_review_runtime import withdraw_task_change_reviews

        withdraw_task_change_reviews(
            agent,
            task_id,
            expected_requester_agent_id=agent.id,
            by="task_ended",
        )
    clear_refused_actions_for_task(agent, task_id)


def withdraw_waiting_requests_for_agent_type(
    agent: Any,
    task_id: str,
    *,
    why: str,
    agent_type: str,
) -> Any:
    """Withdraw waiting requests of ``task_id`` created by ``agent_type`` (including pre-upgrade agent ids).

    Called only after custody-confirmed failure of an unreadable wait record
    (``paused_wait_resume.fail_unreadable_wait_task``) so waiting Inbox cards
    from an earlier process of the same agent type are cleaned up too.
    """

    try:
        requests = runtime_requests(agent)
        store = requests.service.store
        waiting = store.waiting_for_task_id(agent.team_id, task_id, agent_type=agent_type)
    except AuthorizationOff:
        return None
    except Exception:  # noqa: BLE001 - the task is already FAILED
        logger.exception(
            "Could not look up access requests for an unreadable-wait failed task. "
            "event=access_request_lookup_failed task_id=%s",
            task_id,
        )
        return None
    _withdraw_request_items(
        agent,
        requests,
        task_id,
        waiting,
        trigger="unreadable_wait",
        why=why,
    )
    return requests


def _withdraw_waiting_requests(
    agent: Any,
    task_id: str,
    *,
    why: str,
    expected_requester_agent_id: str,
) -> Any:
    """Withdraw this agent's access requests waiting for the task; the request service, or None without one."""

    try:
        requests = runtime_requests(agent)
        store = requests.service.store
        waiting = store.waiting_for_task(agent.team_id, agent.id, task_id)
    except AuthorizationOff:
        return None
    except Exception:  # noqa: BLE001 - the task still ends or moves; its reviews stay until decided
        logger.exception("Could not look up access requests of an ended task. event=access_request_lookup_failed task_id=%s", task_id)
        return None
    withdrawn_work_ids: list[str] = []
    withdrawn_count = 0
    for request in waiting:
        request_id = request.request_id
        try:
            requests.withdraw(
                request_id,
                why=why,
                expected_requester_agent_id=expected_requester_agent_id,
            )
            withdrawn_count += 1
            work_id = getattr(request, "work_id", None)
            if work_id:
                withdrawn_work_ids.append(str(work_id))
        except HandDownRefused as exc:
            logger.info(
                "Skipped withdrawing an access request that was already decided or moved to another agent. "
                "event=access_request_withdraw_skipped task_id=%s agent_id=%s request_id=%s detail=%s",
                task_id,
                agent.id,
                request_id,
                exc,
            )
            continue
        except Exception:  # noqa: BLE001 - see above
            logger.exception(
                "Could not withdraw the access request of an ended task. event=access_request_withdraw_failed "
                "request_id=%s",
                request_id,
            )
    if withdrawn_count and why == CUSTODY_MOVE_WITHDRAWAL_REASON:
        _retry_setup_access_steps(agent, task_id, work_ids=withdrawn_work_ids)
    return requests


def end_grants_of_finished_tasks(service: AccessService, archive: Any) -> list[str]:
    """End access for one task whose request can no longer run (the team lead's startup check).

    The task-end callback normally ends it when the request's first task ends
    (``_clean_up_ended_task``). This catches what it missed: a process that
    stopped before the callback, grants bound to one agent task (before access
    for one task covered the whole request) whose task the archive has as
    finished, and access older than an authority token lives
    (``DEFAULT_RUN_LIFETIME``), which no task can use any more. Each one is
    logged as a warning, because a missed callback is an anomaly worth seeing.
    """

    oldest = service.clock() - DEFAULT_RUN_LIFETIME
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


def _warned_no_custody_request_ids(agent: Any) -> set[str]:
    """Per-agent set of un-cleanable request ids already warned about (pruned each sweep)."""

    seen = getattr(agent, "_warned_no_custody_request_ids", None)
    if not isinstance(seen, set):
        seen = set()
        agent._warned_no_custody_request_ids = seen
    return seen


def _archived_tasks_for_task_ids(archive: Any, team_id: str, task_ids: Sequence[str]) -> dict[str, Any]:
    """Return archived task records for unique ``task_ids`` belonging to ``team_id``."""

    if archive is None:
        return {}
    archived_by_task: dict[str, Any] = {}
    for task_id in task_ids:
        record = archive.get_archived_task(task_id, owner_agent_id=None, include_all_agents=True)
        if record is not None and (not getattr(record, "team_id", None) or record.team_id == team_id):
            archived_by_task[task_id] = record
    return archived_by_task


def _load_custody_states_for_recovery(
    runtime_state_store: Any, team_id: str, task_ids: Sequence[str]
) -> dict[str, Any] | None:
    """Batch-load custody rows for finished-task recovery; returns None on store error (fail closed)."""

    get_states = getattr(runtime_state_store, "get_team_custody_states", None)
    if not callable(get_states):
        return {}
    try:
        return dict(get_states(team_id, sorted(task_ids)))
    except Exception as exc:  # noqa: BLE001 - fail closed; retry on next recovery pass
        logger.warning(
            "Could not verify task custody while sweeping finished-task waiting requests. "
            "event=finished_task_requests_custody_check_failed team_id=%s count=%s error_type=%s",
            team_id,
            len(task_ids),
            type(exc).__name__,
            exc_info=exc,
        )
        return None


def _withdraw_outlived_request(
    requests: AccessRequests,
    request: Any,
    *,
    task_id: str,
    status_label: str,
    why: str,
) -> bool:
    """Log and withdraw one waiting request whose task is already finished."""

    logger.warning(
        "A waiting access request outlived its finished task; withdrawing it now. "
        "event=task_request_outlived_task request_id=%s task_id=%s requester_agent_id=%s task_status=%s",
        request.request_id,
        task_id,
        request.requester_agent_id,
        status_label,
    )
    try:
        requests.withdraw(
            request.request_id,
            why=why,
            expected_requester_agent_id=request.requester_agent_id,
        )
        return True
    except HandDownRefused as exc:
        logger.info(
            "Skipped recovering an access request that was already decided or moved. "
            "event=access_request_withdraw_skipped task_id=%s request_id=%s trigger=finished_recovery detail=%s",
            task_id,
            request.request_id,
            exc,
        )
        return False
    except Exception:  # noqa: BLE001 - continue sweeping remaining requests
        logger.exception(
            "Could not withdraw an outlived access request during finished-task recovery. "
            "event=access_request_withdraw_failed task_id=%s request_id=%s trigger=finished_recovery",
            task_id,
            request.request_id,
        )
        return False


def _warn_missing_custody_once(
    *,
    request_id: str | None,
    task_id: str,
    requester_agent_id: str,
    archived_owner: Any,
    warned_no_custody_request_ids: set[str] | None,
) -> None:
    if request_id is None or requester_agent_id == archived_owner:
        return
    if warned_no_custody_request_ids is not None and request_id in warned_no_custody_request_ids:
        return
    logger.warning(
        "Skipped finished-task recovery for another agent's waiting request because no custody row exists. "
        "event=finished_task_request_no_custody_row request_id=%s task_id=%s requester_agent_id=%s "
        "archived_owner_agent_id=%s",
        request_id,
        task_id,
        requester_agent_id,
        archived_owner,
    )
    if warned_no_custody_request_ids is not None:
        warned_no_custody_request_ids.add(request_id)


def _recovery_cleanup_decision(
    *,
    task_id: str,
    requester_agent_id: str,
    archived_by_task: Mapping[str, Any],
    custody_states: Mapping[str, Any] | None,
    request_id: str | None = None,
    warned_no_custody_request_ids: set[str] | None = None,
) -> tuple[str, str]:
    """Return ``(cleanup_mode, status_label)`` for one waiting request or setup run during recovery."""

    record = archived_by_task.get(task_id)
    row = None if custody_states is None else custody_states.get(task_id)
    if record is not None:
        archived_owner = getattr(record, "owner_agent_id", None)
        mode = archived_task_request_cleanup_mode(
            row,
            archiving_agent_id=archived_owner,
            requester_agent_id=requester_agent_id,
            custody_lookup_failed=custody_states is None,
        )
        if mode == ARCHIVE_CLEANUP_NONE:
            if custody_states is not None and row is None:
                _warn_missing_custody_once(
                    request_id=request_id,
                    task_id=task_id,
                    requester_agent_id=requester_agent_id,
                    archived_owner=archived_owner,
                    warned_no_custody_request_ids=warned_no_custody_request_ids,
                )
            return ARCHIVE_CLEANUP_NONE, ""
        return mode, str(getattr(record, "status", None) or "ended")
    if row is not None and row.state in TERMINAL_CUSTODY_STATES:
        return ARCHIVE_CLEANUP_TASK_ENDED, str(row.state)
    return ARCHIVE_CLEANUP_NONE, ""


def _waiting_setup_runs_for_recovery(setup_run_repository: Any, team_id: str) -> list[Any]:
    if setup_run_repository is None:
        return []
    list_partitioned = getattr(setup_run_repository, "list_waiting_partitioned", None)
    if callable(list_partitioned):
        try:
            readable, unreadable = list_partitioned(team_id=team_id)
        except Exception:  # noqa: BLE001 - request sweep continues; next pass retries
            logger.exception(
                "Could not list waiting setup runs during finished-task recovery. "
                "event=finished_task_setup_runs_lookup_failed team_id=%s",
                team_id,
            )
            return []
        for err in unreadable:
            logger.warning(
                "Skipping unreadable WAITING setup run during finished-task recovery. "
                "event=tool_setup_run_unreadable team_id=%s run_id=%s task_id=%s",
                team_id,
                getattr(err, "run_id", None) or "-",
                getattr(err, "task_id", None) or "-",
            )
        return list(readable)
    list_waiting = getattr(setup_run_repository, "list_waiting", None)
    if not callable(list_waiting):
        return []
    try:
        return list(list_waiting(team_id=team_id))
    except Exception:  # noqa: BLE001 - request sweep continues; next pass retries
        logger.exception(
            "Could not list waiting setup runs during finished-task recovery. "
            "event=finished_task_setup_runs_lookup_failed team_id=%s",
            team_id,
        )
        return []


def _stop_outlived_setup_runs(
    setup_run_repository: Any,
    waiting_runs: Sequence[Any],
    *,
    archived_by_task: Mapping[str, Any],
    custody_states: Mapping[str, Any] | None,
) -> int:
    if setup_run_repository is None or not waiting_runs:
        return 0
    from custom_messages.records.tool_setup_runs import TASK_ENDED_STOP_REASON

    stopped = 0
    for run in waiting_runs:
        task_id = str(getattr(run, "task_id", "") or "")
        requester_agent_id = str(getattr(run, "agent_id", "") or "")
        if not task_id or not requester_agent_id:
            continue
        mode, status_label = _recovery_cleanup_decision(
            task_id=task_id,
            requester_agent_id=requester_agent_id,
            archived_by_task=archived_by_task,
            custody_states=custody_states,
        )
        if mode == ARCHIVE_CLEANUP_NONE:
            continue
        try:
            if setup_run_repository.stop_waiting(run.run_id, stop_reason=TASK_ENDED_STOP_REASON):
                stopped += 1
                logger.warning(
                    "A waiting setup run outlived its finished task; stopping it now. "
                    "event=tool_setup_run_outlived_task run_id=%s task_id=%s agent_id=%s task_status=%s",
                    run.run_id,
                    task_id,
                    requester_agent_id,
                    status_label,
                )
        except Exception:  # noqa: BLE001 - continue stopping remaining runs
            logger.exception(
                "Could not stop an outlived setup run during finished-task recovery. "
                "event=tool_setup_run_stop_failed run_id=%s task_id=%s",
                run.run_id,
                task_id,
            )
    return stopped


def _recovery_task_ids(waiting: Sequence[Any], waiting_runs: Sequence[Any]) -> list[str]:
    task_id_set = {
        str(request.task_id)
        for request in waiting
        if request.task_id and request.requester_agent_id
    }
    task_id_set.update(
        str(getattr(run, "task_id", ""))
        for run in waiting_runs
        if getattr(run, "task_id", None) and getattr(run, "agent_id", None)
    )
    return sorted(task_id_set)


def _withdraw_outlived_requests(
    requests: AccessRequests | None,
    waiting: Sequence[Any],
    *,
    archived_by_task: Mapping[str, Any],
    custody_states: Mapping[str, Any] | None,
    warned_no_custody_request_ids: set[str] | None,
) -> list[str]:
    if requests is None or not waiting:
        return []
    withdrawn: list[str] = []
    for request in waiting:
        task_id = str(request.task_id or "")
        if not task_id or not request.requester_agent_id:
            continue
        mode, status_label = _recovery_cleanup_decision(
            task_id=task_id,
            requester_agent_id=request.requester_agent_id,
            archived_by_task=archived_by_task,
            custody_states=custody_states,
            request_id=request.request_id,
            warned_no_custody_request_ids=warned_no_custody_request_ids,
        )
        if mode == ARCHIVE_CLEANUP_NONE:
            continue
        why = (
            CUSTODY_MOVE_WITHDRAWAL_REASON
            if mode == ARCHIVE_CLEANUP_TASK_MOVED
            else f"The task ended ({status_label}) first."
        )
        if _withdraw_outlived_request(requests, request, task_id=task_id, status_label=status_label, why=why):
            withdrawn.append(request.request_id)
    return withdrawn


def withdraw_requests_of_finished_tasks(
    requests: AccessRequests | None,
    archive: Any,
    *,
    team_id: str | None = None,
    runtime_state_store: Any = None,
    setup_run_repository: Any = None,
    warned_no_custody_request_ids: set[str] | None = None,
) -> list[str]:
    """Withdraw waiting access requests (and stop waiting setup runs) whose task already ended.

    Paired with ``end_grants_of_finished_tasks``: the archive callback
    (``_clean_up_archived_task``) normally cleans up when a task is archived,
    and this catches what a crash, transient store error, or dead-holder
    custody closure (``close_dead_holder_stop_requested`` without an archive
    row) left behind. Accepts ``requests=None`` with ``team_id`` so setup-run
    recovery still runs when authorization is off. Uses
    ``archived_task_request_cleanup_mode`` for archived tasks (consulting
    ``team_services_task_custody`` for own and foreign waits alike so a stale
    predecessor's archive never withdraws a live holder's adopted wait, and
    using non-blocking ``CUSTODY_MOVE_WITHDRAWAL_REASON`` for predecessor waits
    when no stop was requested) and also closes waits on unarchived tasks whose
    custody row is already in ``TERMINAL_CUSTODY_STATES``. Guards every
    withdrawal with ``expected_requester_agent_id`` and logs un-cleanable
    missing-custody requests once per request id when
    ``warned_no_custody_request_ids`` is supplied.
    """

    resolved_team_id = requests.service.team_id if requests is not None else str(team_id or "").strip()
    if not resolved_team_id:
        return []
    waiting: list[Any] = []
    if requests is not None:
        waiting = list(requests.service.store.list_requests(resolved_team_id, status=AccessRequestStatus.WAITING))
        if warned_no_custody_request_ids is not None:
            warned_no_custody_request_ids.intersection_update({request.request_id for request in waiting})
    waiting_runs = _waiting_setup_runs_for_recovery(setup_run_repository, resolved_team_id)
    unique_task_ids = _recovery_task_ids(waiting, waiting_runs)
    if not unique_task_ids:
        return []
    custody_states = _load_custody_states_for_recovery(runtime_state_store, resolved_team_id, unique_task_ids)
    archived_by_task = _archived_tasks_for_task_ids(archive, resolved_team_id, unique_task_ids)
    withdrawn = _withdraw_outlived_requests(
        requests,
        waiting,
        archived_by_task=archived_by_task,
        custody_states=custody_states,
        warned_no_custody_request_ids=warned_no_custody_request_ids,
    )
    _stop_outlived_setup_runs(
        setup_run_repository,
        waiting_runs,
        archived_by_task=archived_by_task,
        custody_states=custody_states,
    )
    return withdrawn


def _run_startup_finished_task_cleanup(agent: Any) -> None:
    """Team lead startup pass: end task-bound grants, withdraw outlived requests, and stop outlived setup runs."""

    try:
        from storage.tool_setup_run_repository import run_repository_for_agent

        archive = getattr(agent.task_manager, "task_archive_repository", None)
        runtime_state_store = getattr(agent.task_manager, "runtime_state_store", None)
        setup_repo = run_repository_for_agent(agent, optional=True)
        service = runtime_access(agent).service
        requests: AccessRequests | None = None
        if service is not None:
            if archive is not None:
                end_grants_of_finished_tasks(service, archive)
            requests = runtime_requests(agent)
            requests.close_requests_saved_before_work_ids()
        team_id = service.team_id if service is not None else str(getattr(agent, "team_id", "") or "")
        if requests is not None or (setup_repo is not None and team_id):
            withdraw_requests_of_finished_tasks(
                requests,
                archive,
                team_id=team_id,
                runtime_state_store=runtime_state_store,
                setup_run_repository=setup_repo,
                warned_no_custody_request_ids=_warned_no_custody_request_ids(agent),
            )
    except Exception:  # noqa: BLE001 - startup continues; the grants stay listed until the next check
        logger.exception("Could not check task-bound access of finished tasks. event=task_grants_check_failed")


def register_task_access_cleanup(agent: Any) -> None:
    """Clean up after each ending, released, or archived task (once per agent); the team lead also checks finished tasks once."""

    callback = getattr(agent, "_task_access_terminal_callback", None)
    if callback is None:

        def callback(task_id: str, state: ProgressState, _timestamp: str) -> None:
            _clean_up_ended_task(agent, task_id, state)
            try:
                clear_refused_actions_for_task(agent, task_id)
            except Exception:
                logger.exception(
                    "Failed to clear refused-action bindings after task end. "
                    "event=clear_refused_actions_failed task_id=%s",
                    task_id,
                )

        agent._task_access_terminal_callback = callback
    agent.task_manager.add_task_terminal_callback(callback)
    released = getattr(agent, "_task_access_release_callback", None)
    if released is None:
        released = partial(_clean_up_released_task, agent)
        agent._task_access_release_callback = released
    agent.task_manager.add_task_release_callback(released)
    confirmed = getattr(agent, "_task_access_custody_confirmed_callback", None)
    if confirmed is None:
        confirmed = partial(_on_custody_confirmed_task_requests, agent)
        agent._task_access_custody_confirmed_callback = confirmed
    add_task_custody_confirmed_callback(agent.task_manager, confirmed)
    archived = getattr(agent, "_task_access_archive_callback", None)
    if archived is None:
        archived = partial(_clean_up_archived_task, agent)
        agent._task_access_archive_callback = archived
    add_task_archive_callback(agent.task_manager, archived)
    if bool(getattr(agent, "is_team_lead", False)) and not getattr(agent, "_finished_task_grants_checked", False):
        agent._finished_task_grants_checked = True
        _run_startup_finished_task_cleanup(agent)


def _is_turn_output(event: BeforeToolCallEvent) -> bool:
    """Whether this call is how the model hands back its answer, not an action.

    Strands delivers a structured-output model's answer (the runtime's turn
    decision, ``ModelAgentTurnDecision`` and its variants) as a call to its own
    ``StructuredOutputTool``. It does nothing and has no catalog entry, so
    deciding it like a function tool refused every turn. Checked on the tool
    object Strands selected, never on the name the model sent.
    """

    return isinstance(getattr(event, "selected_tool", None), StructuredOutputTool)


# Registered as turn-scoped by ``custom_agents.pending_work_runtime`` (DP4) and
# ``runtime_wiring`` so ``runtime_hosting.turn_context.detached_context()``
# always clears active action telemetry without an upward DP5 -> DP7s import.
_active_action_telemetry_ctx: ContextVar[tuple[tuple[str, dict[str, Any]], ...]] = ContextVar(
    "active_action_telemetry_ctx",
    default=(),
)
ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR = _active_action_telemetry_ctx


def _clear_active_action_telemetry() -> None:
    if _active_action_telemetry_ctx.get():
        _active_action_telemetry_ctx.set(())


def _push_active_action_telemetry(
    call_key: str, entry: dict[str, Any], *, nested: bool
) -> None:
    if nested:
        _active_action_telemetry_ctx.set((*_active_action_telemetry_ctx.get(), (call_key, entry)))
    else:
        _active_action_telemetry_ctx.set(((call_key, entry),))


def _pop_active_action_telemetry(call_key: str) -> dict[str, Any] | None:
    stack = _active_action_telemetry_ctx.get()
    if not stack:
        return None
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx][0] == call_key:
            entry = stack[idx][1]
            _active_action_telemetry_ctx.set(stack[:idx] + stack[idx + 1 :])
            return entry
    return None


class AccessDecisionHook:
    """Strands hook that decides every function tool call (see module docstring)."""

    name = "access_decision"

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self._action_attempts: OrderedDict[tuple[str, str], int] = OrderedDict()
        if getattr(agent, "task_manager", None) is not None:
            register_task_access_cleanup(agent)

    def _next_action_attempt(self, task_id: str | None, action_id: str) -> int:
        key = (str(task_id or ""), action_id)
        attempt = self._action_attempts.get(key, 0) + 1
        self._action_attempts[key] = attempt
        self._action_attempts.move_to_end(key)
        # Evict only the oldest entries when bounded capacity is exceeded (C91).
        while len(self._action_attempts) > 2048:
            self._action_attempts.popitem(last=False)
        return attempt

    def _emit_action(self, **kwargs: Any) -> None:
        TOOL_TELEMETRY_CAPTURE_PORT.require().emit_tool_action_safe(self.agent, **kwargs)

    def _safe_resolve_telemetry_context(
        self,
        *,
        task_id: str | None,
        tool_name: str,
    ) -> Any:
        """Resolve ``TelemetryContext`` with a fail-closed ``private_unowned`` fallback (C122)."""
        # Resolve telemetry context through the DP2t port.
        from ua_kernel.telemetry_context import TelemetryContext

        fallback = TelemetryContext(
            visibility_scope="private_unowned",
            owner_canonical_user_id=None,
            team_id=getattr(self.agent, "team_id", None),
            conversation_id=None,
            top_level_task_id=task_id,
            task_id=task_id,
            parent_task_id=None,
            objective_id=None,
            agent_id=getattr(self.agent, "agent_id", None) or getattr(self.agent, "id", None),
            agent_name=getattr(self.agent, "name", None),
            named_agent_type=getattr(self.agent, "named_agent_type", None),
        )
        try:
            resolved = TOOL_TELEMETRY_CAPTURE_PORT.require().resolve_telemetry_context(self.agent, task_id=task_id)
            if isinstance(resolved, TelemetryContext):
                return resolved
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Telemetry context resolution failed in access hook; continuing with private_unowned fallback. "
                "event=access_hook_telemetry_prep_failed tool=%s error=%s",
                tool_name,
                exc,
            )
        return fallback

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call, order=ACCESS_HOOK_ORDER)
        registry.add_callback(AfterToolCallEvent, self.after_tool_call, order=-ACCESS_HOOK_ORDER)

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        telemetry = TOOL_TELEMETRY_CAPTURE_PORT.require()
        from custom_agents._ports import TOOL_CALL_SCOPE_PORT, TURN_CONTEXT_PORT
        from ua_kernel.ports.turn_context import ActiveToolCall

        nested = TOOL_CALL_SCOPE_PORT.require().in_tool_script()
        if not nested:
            # Drop any stale frame and telemetry entry in THIS task context left by a
            # previous call that paused or unwound without AfterToolCallEvent (C91, C92).
            # Because both are ContextVars, sibling ConcurrentToolExecutor tasks are isolated.
            TOOL_CALL_SCOPE_PORT.require().drop_active_tool_calls()
            _clear_active_action_telemetry()
        function = str(event.tool_use.get("name") or "").strip()
        call_key = _hook_call_key(event)

        def _push_undecided_frame() -> None:
            # Push a frame with operation_id=None so nested undecided calls
            # (such as decided_elsewhere tools inside run_tool_script) do not
            # inherit an outer frame's operation_id; after_tool_call pops it.
            TOOL_CALL_SCOPE_PORT.require().begin_active_tool_call(
                ActiveToolCall(
                    task_id=None,
                    identity_key=None,
                    operation_id=None,
                    call_key=call_key,
                    function_name=function,
                ),
                nested=nested,
            )

        if _is_turn_output(event):
            if not event.cancel_tool:
                _push_undecided_frame()
            return

        arguments = event.tool_use.get("input")
        # When no model step exists in message history, call_operation_id logs
        # event=tool_call_without_model_step and returns None; an ephemeral
        # random id stays non-resumable while still letting this call's hook
        # and in-tool checks share one id.
        op_id = call_operation_id(self.agent, event) or _ephemeral_call_operation_id()
        tool_use_id = str(event.tool_use.get("toolUseId") or "") or None
        initial_task_id = TURN_CONTEXT_PORT.require().bound_task_id()
        attempt_number = self._next_action_attempt(initial_task_id, op_id)
        # C121(5), C122: Guard telemetry prep so a capture fault can never block a tool access
        # decision or raise after spending a one-time grant. Always keep a valid TelemetryContext.
        telemetry_ctx = self._safe_resolve_telemetry_context(
            task_id=initial_task_id,
            tool_name=function,
        )
        try:
            input_fp = telemetry.compute_input_fingerprint(function, arguments)
            capture_settings = telemetry.get_agent_capture_settings(self.agent)
            prepared_input = (
                telemetry.prepare_preview(arguments, capture_settings=capture_settings)
                if arguments is not None
                else None
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Telemetry capture preparation failed in access hook; continuing without preview. "
                "event=access_hook_telemetry_prep_failed tool=%s error=%s",
                function,
                exc,
            )
            input_fp = None
            prepared_input = None
        # Emit 'proposed' here where op_id and the complete tool input are known (C85).
        self._emit_action(
            action_id=op_id,
            tool_name=function,
            phase="proposed",
            raw_tool_use_id=tool_use_id,
            precomputed_input=prepared_input,
            input_fingerprint=input_fp,
            task_id=initial_task_id,
            telemetry_ctx=telemetry_ctx,
            status="proposed",
            attempt_number=attempt_number,
        )

        if event.cancel_tool:
            cancel_reason = (
                event.cancel_tool
                if isinstance(event.cancel_tool, str)
                else "tool cancelled by an earlier hook"
            )
            self._emit_action(
                action_id=op_id,
                tool_name=function,
                phase="failed",
                raw_tool_use_id=tool_use_id,
                precomputed_input=prepared_input,
                input_fingerprint=input_fp,
                task_id=initial_task_id,
                telemetry_ctx=telemetry_ctx,
                status="cancelled",
                error_kind="cancelled_by_hook",
                denial_reason=cancel_reason,
                attempt_number=attempt_number,
            )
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
            _push_undecided_frame()
            _push_active_action_telemetry(
                call_key,
                {
                    "action_id": op_id,
                    "raw_tool_use_id": tool_use_id,
                    "tool_name": function,
                    "catalog_tool_id": None,
                    "operation_name": None,
                    "input_fingerprint": input_fp,
                    "started_at": time.monotonic(),
                    "attempt_number": attempt_number,
                    "task_id": initial_task_id,
                    "telemetry_ctx": telemetry_ctx,
                    "unknown_tool": True,
                },
                nested=nested,
            )
            return
        try:
            outcome = await asyncio.to_thread(
                partial(
                    _decide_call_outcome,
                    operation_id=op_id,
                    from_hook=True,
                    selected_tool=event.selected_tool,
                    tool_use_id=tool_use_id,
                ),
                self.agent,
                function,
                arguments if isinstance(arguments, Mapping) else None,
            )
        except Exception as exc:  # noqa: BLE001 - a decision that cannot run denies
            logger.exception(
                "Access decision failed; refusing the tool call. event=access_decision_failed agent_id=%s tool=%s",
                getattr(self.agent, "id", None),
                function,
            )
            self._emit_action(
                action_id=op_id,
                tool_name=function,
                phase="denied",
                raw_tool_use_id=tool_use_id,
                precomputed_input=prepared_input,
                input_fingerprint=input_fp,
                task_id=initial_task_id,
                telemetry_ctx=telemetry_ctx,
                status="denied",
                error_kind=type(exc).__name__,
                denial_reason="The access check could not run, so the call was refused.",
                attempt_number=attempt_number,
            )
            event.cancel_tool = json.dumps(
                {"status": "access_denied", "reason_code": "access_decision_failed",
                 "reason": "The access check could not run, so the call was refused."}
            )
            return
        if outcome is None:
            _push_undecided_frame()
            self._record_post_access_outward_begin(event, function, arguments)
            _push_active_action_telemetry(
                call_key,
                {
                    "action_id": op_id,
                    "raw_tool_use_id": tool_use_id,
                    "tool_name": function,
                    "catalog_tool_id": None,
                    "operation_name": None,
                    "input_fingerprint": input_fp,
                    "started_at": time.monotonic(),
                    "attempt_number": attempt_number,
                    "task_id": initial_task_id,
                    "telemetry_ctx": telemetry_ctx,
                },
                nested=nested,
            )
            self._emit_action(
                action_id=op_id,
                tool_name=function,
                phase="started",
                raw_tool_use_id=tool_use_id,
                precomputed_input=prepared_input,
                input_fingerprint=input_fp,
                task_id=initial_task_id,
                telemetry_ctx=telemetry_ctx,
                status="running",
                attempt_number=attempt_number,
            )
            return
        catalog_tool_id = getattr(outcome.decision, "tool_id", None)
        operation_name = getattr(outcome.decision, "operation", None)
        resolved_task_id = outcome.task_id or initial_task_id
        if resolved_task_id and resolved_task_id != telemetry_ctx.task_id:
            telemetry_ctx = self._safe_resolve_telemetry_context(
                task_id=resolved_task_id,
                tool_name=function,
            )
        if not outcome.decision.allowed:
            self._emit_action(
                action_id=op_id,
                tool_name=function,
                phase="denied",
                raw_tool_use_id=tool_use_id,
                precomputed_input=prepared_input,
                input_fingerprint=input_fp,
                task_id=resolved_task_id,
                telemetry_ctx=telemetry_ctx,
                catalog_tool_id=catalog_tool_id,
                operation_name=operation_name,
                status="denied",
                denial_reason=getattr(outcome.decision, "reason", None)
                or outcome.refusal_reason_code,
                attempt_number=attempt_number,
            )
            event.cancel_tool = refusal_text(outcome.decision, reason_code=outcome.refusal_reason_code)
            return
        self._emit_action(
            action_id=op_id,
            tool_name=function,
            phase="allowed",
            raw_tool_use_id=tool_use_id,
            precomputed_input=prepared_input,
            input_fingerprint=input_fp,
            task_id=resolved_task_id,
            telemetry_ctx=telemetry_ctx,
            catalog_tool_id=catalog_tool_id,
            operation_name=operation_name,
            status="allowed",
            attempt_number=attempt_number,
        )
        if outcome.identity_key is not None:
            TOOL_CALL_SCOPE_PORT.require().begin_active_tool_call(
                ActiveToolCall(
                    task_id=outcome.task_id,
                    identity_key=outcome.identity_key,
                    operation_id=op_id,
                    call_key=call_key,
                    function_name=function,
                    hook_consumed_grant_ids=frozenset(outcome.consumed_grant_ids),
                ),
                nested=nested,
            )
        self._record_post_access_outward_begin(event, function, arguments, task_id=outcome.task_id)
        _push_active_action_telemetry(
            call_key,
            {
                "action_id": op_id,
                "raw_tool_use_id": tool_use_id,
                "tool_name": function,
                "catalog_tool_id": catalog_tool_id,
                "operation_name": operation_name,
                "input_fingerprint": input_fp,
                "started_at": time.monotonic(),
                "attempt_number": attempt_number,
                "task_id": resolved_task_id,
                "telemetry_ctx": telemetry_ctx,
            },
            nested=nested,
        )
        self._emit_action(
            action_id=op_id,
            tool_name=function,
            phase="started",
            raw_tool_use_id=tool_use_id,
            input_fingerprint=input_fp,
            task_id=resolved_task_id,
            telemetry_ctx=telemetry_ctx,
            catalog_tool_id=catalog_tool_id,
            operation_name=operation_name,
            status="running",
            attempt_number=attempt_number,
        )

    def _record_post_access_outward_begin(
        self,
        event: BeforeToolCallEvent,
        function: str,
        arguments: Any,
        *,
        task_id: str | None = None,
    ) -> None:
        """Persist the single post-access in-flight outward marker once access passes (C06)."""

        from custom_agents._ports import TURN_CONTEXT_PORT

        resolved_task_id = task_id or TURN_CONTEXT_PORT.require().bound_task_id()
        if not resolved_task_id:
            return
        hold_port = WORKER_STEERING_HOLD_PORT.require()
        hold_port.record_post_access_tool_begin(
            self.agent,
            task_id=resolved_task_id,
            call_key=tool_call_action_key(event),
            tool_name=function,
            arguments=arguments if isinstance(arguments, Mapping) else None,
            selected_tool=event.selected_tool,
        )

    def after_tool_call(self, event: AfterToolCallEvent) -> None:
        from custom_agents._ports import TOOL_CALL_SCOPE_PORT, TURN_CONTEXT_PORT

        hold_port = WORKER_STEERING_HOLD_PORT.require()

        call_key = _hook_call_key(event)
        TOOL_CALL_SCOPE_PORT.require().end_active_tool_call(call_key)
        resolved_task_id = TURN_CONTEXT_PORT.require().bound_task_id()
        result = getattr(event, "result", None)
        exc = getattr(event, "exception", None)
        in_tool_denied = False
        is_error_result = False
        if isinstance(result, Mapping) and result.get("status") == "error":
            is_error_result = True
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, Mapping) and '"access_denied"' in str(block.get("text") or ""):
                        in_tool_denied = True
                        break
        if resolved_task_id:
            hold_port.record_post_access_tool_end(
                self.agent,
                task_id=resolved_task_id,
                call_key=tool_call_action_key(event),
                succeeded=(exc is None),
                cancelled=bool(getattr(event, "cancel_tool", False) or in_tool_denied),
            )
        active = _pop_active_action_telemetry(call_key)
        if active is not None:
            elapsed_ms = max(0, int(round((time.monotonic() - active["started_at"]) * 1000.0)))
            unknown_tool = bool(active.get("unknown_tool"))
            failed = (
                unknown_tool
                or exc is not None
                or is_error_result
                or bool(getattr(event, "cancel_tool", False))
            )
            phase = "denied" if in_tool_denied else ("failed" if failed else "completed")
            error_kind = (
                "unknown_tool"
                if unknown_tool
                else (
                    type(exc).__name__
                    if exc is not None
                    else (
                        "access_denied"
                        if in_tool_denied
                        else ("tool_error" if is_error_result else None)
                    )
                )
            )
            self._emit_action(
                action_id=active["action_id"],
                tool_name=active["tool_name"],
                phase=phase,
                raw_tool_use_id=active["raw_tool_use_id"],
                tool_output=result,
                input_fingerprint=active["input_fingerprint"],
                task_id=resolved_task_id or active["task_id"],
                telemetry_ctx=active.get("telemetry_ctx"),
                catalog_tool_id=active["catalog_tool_id"],
                operation_name=active["operation_name"],
                status="denied" if in_tool_denied else ("error" if failed else "success"),
                duration_ms=elapsed_ms,
                error_kind=error_kind,
                attempt_number=active["attempt_number"],
            )


__all__ = [
    "ACCESS_HOOK_ORDER",
    "ActingAgent",
    "acting_agent",
    "AccessDecisionHook",
    "active_call_for",
    "active_call_operation_id",
    "authorization_enabled",
    "AuthorizationOff",
    "DEFERRED_CONSUME_FUNCTIONS",
    "RuntimeAccess",
    "TOOL_CALL_EPHEMERAL_PREFIX",
    "TOOL_CALL_OPERATION_PREFIX",
    "agent_principal",
    "call_operation_id",
    "decide_call",
    "decide_call_and_claim_change",
    "decide_held_change",
    "decided_elsewhere",
    "observe_in_tool_decisions",
    "refusal_text",
    "register_task_access_cleanup",
    "request_id_of",
    "runtime_access",
    "runtime_requests",
    "send_access_notice",
    "send_runtime_notice_once",
    "resolve_meta_identity",
    "resolve_meta_identity_strict",
    "resolve_meta_identity_strict_async",
    "step_tool_call_id",
    "task_access",
    "task_person",
    "tool_call_identity_key",
    "verified_context_id",
    "verified_meta_person_id",
    "verified_task_context",
    "withdraw_predecessor_waiting_requests_for_task",
    "withdraw_requests_of_finished_tasks",
]
