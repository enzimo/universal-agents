"""Delegation helpers: target checks, subtask registration and status probes.

Delegated tasks for a worker type are published to the type's shared queue and
wait there until a free worker takes one (ADR-019); ``delegated_work_runtime``
tracks them after publication.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from custom_agents._ports import TURN_CONTEXT_PORT
from datetime import datetime, timezone
from functools import partial
from typing import Any, Optional

from ua_kernel.agent_request_errors import AgentUnreachable
from custom_agents.context_engine.context_profile import resolve_domain_profile
from custom_agents.context_engine.worker_handoff import (
    WorkerHandoffAssemblyError,
    assemble_worker_handoff_packet,
    resolve_delegation_lineage,
)
from custom_agents.conversation_attachments import (
    AttachmentSelectionError,
    TaskAttachments,
    delegated_files,
    step_request,
)
from custom_messages.contracts.worker_handoff_v1 import (
    HandoffInheritedTaintV1,
    WorkerHandoffPacketV1,
)
from ua_kernel.instance_layout import workspace_scope
from runtime_settings.message_routing import construct_header
from storage.task_records import TaskInfo
from custom_agents.task_transport import (
    task_request_transport_copy,
    task_response_history_transport_copy,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.envelope_v1 import CommsMessage
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)
from id_generation import new_id

def resolve_request_intent_for_agent(
    agent: Any,
    *,
    root_task_id: str,
    parent_task_id: Optional[str] = None,
    work_ledger: Any = None,
    team_custody_repo: Any = None,
    fail_on_ledger_error: bool = False,
) -> tuple[Optional[int], Optional[str]]:
    """Single shared authoritative intent resolver for both wire ``work.intent`` and ``WorkerHandoffPacketV1``.

    Priority:
    1. ``team_custody_repo.get_request_intent(team_id, root_task_id)``
    2. ``work_ledger.get_task(...)`` (checking ``root_task_id`` and ``parent_task_id``)
    3. Root task's ``problem_statement`` in ``agent.task_manager`` (at version 0)
    """

    from custom_messages.contracts.routing_v1 import normalize_intent_text

    clean_root = str(root_task_id or "").strip()
    if not clean_root:
        return None, None
    log = getattr(agent, "logger", None)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    stores = getattr(agent, "stores", None)
    bridge = getattr(getattr(agent, "protocol1", None), "work_bridge", None)
    custody_repo = (
        team_custody_repo
        or getattr(bridge, "team_custody_repo", None)
        or (getattr(stores, "team_custody_repository", None) if stores is not None else None)
    )

    intent_version: Optional[int] = None
    intent_text: Optional[str] = None

    if custody_repo is not None and team_id and hasattr(custody_repo, "get_request_intent"):
        try:
            intent_rec = custody_repo.get_request_intent(team_id, clean_root)
            if intent_rec is not None:
                intent_version = max(0, int(intent_rec.version))
                intent_text = normalize_intent_text(intent_rec.text)
        except Exception as exc:  # noqa: BLE001
            if log is not None:
                log.warning(
                    "Failed to read custody request intent; falling back to WorkLedger. "
                    "event=request_intent_custody_read_failed root_task_id=%s error=%s",
                    clean_root,
                    exc,
                )

    if intent_text is None:
        ledger = work_ledger
        if ledger is None and bridge is not None and hasattr(bridge, "_work_ledger"):
            ledger = bridge._work_ledger()
        if ledger is None:
            from custom_agents.label_intent import work_ledger_for_agent

            ledger = work_ledger_for_agent(agent)
        if ledger is not None and callable(getattr(ledger, "get_task", None)):
            lookup_ids = tuple(dict.fromkeys([clean_root, *( [str(parent_task_id).strip()] if parent_task_id and str(parent_task_id).strip() else [] )]))
            for tid in lookup_ids:
                last_exc: Optional[Exception] = None
                row = None
                for attempt in range(2):
                    try:
                        row = ledger.get_task(tid)
                        last_exc = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        if attempt == 0:
                            continue
                if last_exc is not None:
                    if log is not None:
                        log.warning(
                            "Failed to read WorkLedger intent row. "
                            "event=worker_handoff_ledger_intent_read_failed store=work_ledger task_id=%s error=%s",
                            tid,
                            last_exc,
                        )
                    if fail_on_ledger_error:
                        raise WorkerHandoffAssemblyError(
                            f"Failed to read WorkLedger task row for {tid}: {last_exc}"
                        ) from last_exc
                    continue
                if row is not None:
                    row_ver = max(0, int(getattr(row, "intent_version", 0) or 0))
                    row_text = normalize_intent_text(getattr(row, "intent_text", None) or "")
                    if row_text and (intent_version is None or row_ver > intent_version or (row_ver == intent_version and intent_text is None)):
                        intent_version = row_ver
                        intent_text = row_text

    if intent_text is None:
        tm = getattr(agent, "task_manager", None)
        get_info = getattr(tm, "get_task_info", None) if tm is not None else None
        root_info = get_info(clean_root) if callable(get_info) else None
        root_stmt = getattr(getattr(root_info, "task", None), "problem_statement", None)
        if isinstance(root_stmt, str) and root_stmt.strip():
            intent_version = intent_version if intent_version is not None else 0
            intent_text = normalize_intent_text(root_stmt)

    return intent_version, intent_text


def assemble_handoff_packet_for_agent(
    agent: Any,
    *,
    task: Task,
    meta: Optional[MessageMeta] = None,
    parent_task_info: Optional[TaskInfo] = None,
    target_named_agent_type: Optional[str] = None,
    prior_handoff_packet: Optional[WorkerHandoffPacketV1] = None,
    prior_inherited_taint: Optional[HandoffInheritedTaintV1] = None,
    resolved_root_task_id: Optional[str] = None,
    resolved_parent_task_id: Optional[str] = None,
    resolved_intent_version: Optional[int] = None,
    resolved_intent_text: Optional[str] = None,
) -> WorkerHandoffPacketV1:
    """Assemble and lineage-validate a ``WorkerHandoffPacketV1`` from ``agent``'s authoritative stores."""

    from custom_agents.access_runtime import verified_meta_person_id
    from custom_agents.label_intent import work_ledger_for_agent

    tm = getattr(agent, "task_manager", None)
    effective_meta = meta or (getattr(parent_task_info, "meta", None) if parent_task_info is not None else None)
    if resolved_root_task_id and resolved_parent_task_id:
        root_tid, parent_tid = resolved_root_task_id, resolved_parent_task_id
    else:
        root_tid, parent_tid = resolve_delegation_lineage(
            parent_task_info=parent_task_info,
            parent_task_id=task.parent_task_id,
            task=task,
            meta=effective_meta,
            task_manager=tm,
            fail_on_resolver_error=True,
        )

    parent_task = getattr(parent_task_info, "task", None) if parent_task_info is not None else None
    parent_packet = getattr(parent_task, "worker_handoff_packet", None) if parent_task is not None else None
    # Derive verified_person strictly from the verified authority token or schedule run identity
    # (never trusting unverified gateway_context.canonical_user_id).
    verified_person = verified_meta_person_id(agent, effective_meta)
    fallback_packet = parent_packet or prior_handoff_packet
    objective_id = (
        getattr(effective_meta, "objective_id", None)
        or (getattr(parent_task_info.meta, "objective_id", None) if parent_task_info is not None and parent_task_info.meta is not None else None)
        or (fallback_packet.objective_id if fallback_packet is not None else None)
    )
    target_type = (
        target_named_agent_type
        or (getattr(effective_meta, "to_named_agent_type", None) if effective_meta is not None else None)
    )
    domain_profile = resolve_domain_profile(
        None,
        named_agent_type=target_type,
        is_team_lead=False,
        handoff_domain_profile=fallback_packet.domain_profile if fallback_packet is not None else None,
        objective_id=objective_id,
    ).value

    stores = getattr(agent, "stores", None)
    durable_scope_fn = getattr(tm, "durable_manager_scope_id", None) if tm is not None else None
    owner_agent_id = (
        str(durable_scope_fn() or "").strip()
        if callable(durable_scope_fn)
        else ""
    ) or str(getattr(agent, "id", "") or "").strip() or None

    ledger = work_ledger_for_agent(agent)
    eff_intent_ver, eff_intent_text = resolved_intent_version, resolved_intent_text
    if eff_intent_text is None:
        eff_intent_ver, eff_intent_text = resolve_request_intent_for_agent(
            agent,
            root_task_id=root_tid,
            parent_task_id=parent_tid,
            work_ledger=ledger,
            fail_on_ledger_error=True,
        )

    ws_dir = getattr(agent, "workspace_dir", None)
    scope = None
    if isinstance(ws_dir, str) and ws_dir.strip() and verified_person:
        try:
            scope = workspace_scope(ws_dir, verified_person)
        except Exception as exc:  # noqa: BLE001
            log = getattr(agent, "logger", None)
            if log is not None:
                log.warning(
                    "Could not build WorkspaceScope while assembling worker handoff packet. "
                    "event=worker_handoff_workspace_scope_failed task_id=%s error=%s",
                    task.task_id,
                    exc,
                )

    packet = assemble_worker_handoff_packet(
        root_task_id=root_tid,
        parent_task_id=parent_tid,
        instructions=str(task.problem_statement or ""),
        domain_profile=domain_profile,
        team_id=getattr(agent, "team_id", None),
        owner_agent_id=owner_agent_id,
        verified_person=verified_person,
        objective_id=objective_id,
        parent_task=parent_task,
        parent_handoff_packet=parent_packet,
        prior_handoff_packet=prior_handoff_packet,
        prior_inherited_taint=prior_inherited_taint,
        resolved_intent_version=eff_intent_ver,
        resolved_intent_text=eff_intent_text,
        work_ledger=ledger,
        objective_repository=getattr(tm, "objective_repository", None) if tm is not None else None,
        plan_repository=getattr(tm, "plan_repository", None) if tm is not None else None,
        artifact_repository=getattr(stores, "artifact_repository", None) if stores is not None else None,
        conversation_store=getattr(stores, "conversation_store", None) if stores is not None else None,
        workspace_scope=scope,
        subtask_attachments=task.attachments or (),
        logger=getattr(agent, "logger", None),
    )
    if packet.root_task_id != root_tid or packet.parent_task_id != parent_tid:
        raise WorkerHandoffAssemblyError(
            f"Assembled WorkerHandoffPacketV1 lineage ({packet.root_task_id}, {packet.parent_task_id}) "
            f"did not match expected ({root_tid}, {parent_tid})."
        )
    return packet


def _resolve_manager_identity(self) -> tuple[Optional[str], Optional[str]]:
    if self.is_team_lead:
        return self.id, self.name
    for status in self.known_agents.agent_map.values():
        if status.team_id == self.team_id and status.is_team_lead:
            return status.self_id, status.name
    return None, None


# A delegation by name refused because the requester itself cannot ask yet (``exact_delegation_route``).
REQUESTER_CANNOT_ASK = "requester_cannot_ask"


def requester_cannot_ask_detail(error: Exception) -> str:
    """What the requester is told when it cannot ask a named worker: its own reason, not the worker's.

    Whether trying again can help depends on whether the reason clears by itself
    (``AgentUnreachable.clears``): a session still opening does; a process that drains or
    runs without a message host does not.
    """

    if getattr(error, "clears", True):
        return (f"This agent cannot send requests yet ({error}); the named worker was not checked. "
                "Try again shortly.")
    return (f"This agent cannot send requests ({error}); the named worker was not checked. That will not change "
            "while this process runs: delegate by type, do it another way, or tell the person.")


async def _record_delegation_subtask_abort(
    self,
    *,
    failure_phase: str,
    parent_task_id: Optional[str],
    candidate_task_id: Optional[str],
    target_named_agent_type: Optional[str],
    target_agent_name: Optional[str],
    detail: Optional[str] = None,
) -> None:
    self.logger.error(
        "[%s] event=delegation_subtask_registration_aborted final_failure_phase=%s "
        "parent_task_id=%s candidate_task_id=%s target_named_agent_type=%s "
        "target_agent_name=%s detail=%s",
        self.id,
        failure_phase,
        parent_task_id,
        candidate_task_id,
        target_named_agent_type,
        target_agent_name,
        detail,
    )

    if (
        parent_task_id
        and await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, parent_task_id
        )
        is not None
    ):
        target_label = target_named_agent_type or target_agent_name or "unknown target"
        summary = (
            "Delegated subtask dispatch aborted before transport publish: "
            f"{failure_phase.replace('_', ' ')} for {target_label}."
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            parent_task_id,
            summary,
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=datetime.now(timezone.utc).isoformat(),
            agent_name=self.name,
            agent_id=self.id,
            related_task_id=candidate_task_id,
            details={
                "event": "delegation_subtask_registration_aborted",
                "final_failure_phase": failure_phase,
                "candidate_task_id": candidate_task_id,
                "target_named_agent_type": target_named_agent_type,
                "target_agent_name": target_agent_name,
                "detail": detail,
            },
        )


async def probe_live_named_agent_type(
    agent: Any,
    named_agent_type: Optional[str],
    target_agent_name: Optional[str] = None,
) -> Optional[AgentStatus]:
    """Public entry point for probing a live named agent type or target agent name (C46)."""

    if target_agent_name is None:
        return await _probe_live_named_agent_type(agent, named_agent_type)
    return await _probe_live_named_agent_type(agent, named_agent_type, target_agent_name)


async def _probe_live_named_agent_type(
    self: Any,
    named_agent_type: Optional[str],
    target_agent_name: Optional[str] = None,
) -> Optional[AgentStatus]:
    """A live agent of the type (or with the name) that accepts work, or None.

    By type, the team's agent records answer at once (``custom_agents.team_directory``):
    nothing is sent and nothing waits, because work for a type waits in the type's queue.
    By name, the agent must take the task from its own mailbox, so the lookup waits a
    bounded time for a just-started agent to appear and then asks it for its status: one
    that does not answer is refused at once (``team_directory.live_named_agent``). By name,
    ``AgentUnreachable`` is raised when this agent itself cannot ask yet.
    """

    from custom_agents.team_directory import live_agent_status, live_named_agent

    if not self.team_id or not (named_agent_type or target_agent_name):
        return None
    if target_agent_name:
        status = await live_named_agent(self, named_agent_type, target_agent_name)
    else:
        status = live_agent_status(self, named_agent_type)
    self.logger.debug(
        "[%s] event=agent_liveness_lookup target_named_agent_type=%s target_agent_name=%s found_agent_id=%s",
        self.id,
        named_agent_type,
        target_agent_name,
        status.self_id if status is not None else None,
    )
    return status


def _delegation_type_is_registered(self, named_agent_type: str) -> bool:
    """Whether a worker type exists in the team's current definition catalog.

    Read live (``LocalAgentTeamRuntime.agent_types``) because TeamArchitect can
    create a specialist type while the team runs
    (``custom_agents.generated_agent_provisioning``) and delegate to it at once.
    A newly seen type is added to this agent's route map so every later lookup
    agrees.
    """

    if named_agent_type in (self.named_agent_type_queue_map or {}):
        return True
    runtime = self.protocol1.local_team_runtime
    if runtime is None or named_agent_type not in runtime.agent_types():
        return False
    self.named_agent_type_queue_map[named_agent_type] = f"{self.team_id}_{named_agent_type}"
    return True


async def exact_delegation_route(
    self,
    named_agent_type: Optional[str],
    target_agent_name: str,
) -> Optional[str]:
    """The private mailbox (agent id) of one named worker, or None when it is not live.

    The team lead finds the worker by name in the team's agent records, waiting a
    bounded time for one just started, and asks it for its status; it uses the id
    of the worker that answered, so a restarted worker is reached under its new id
    and no other worker is substituted, and a worker that does not answer is refused
    at once. With ``named_agent_type`` the worker must also be of that type. Other
    agents get the same bounded wait and the records' checks (it takes work, it is
    of that type) without asking: the contract lets only the lead's host, the team
    services and the gateway ask for a status. Raises ``AgentUnreachable`` when the team lead
    itself cannot ask yet (``team_directory.live_named_agent``): the worker was not checked.
    """

    if not self.is_team_lead:
        from custom_agents.team_directory import live_named_agent

        found = await live_named_agent(self, named_agent_type, target_agent_name, ask=False)
        if found is None:
            self.logger.error(
                "[%s] Exact delegation target %s (%s) is not live or takes no work; refusing to "
                "substitute a different worker. event=exact_delegation_target_unavailable",
                self.id,
                target_agent_name,
                named_agent_type,
            )
            return None
        return str(found.self_id)
    verified_status = await _probe_live_named_agent_type(self, named_agent_type, target_agent_name)
    if verified_status is None:
        self.logger.error(
            "[%s] Exact delegation target %s (%s) is not live; refusing to "
            "substitute a different worker. event=exact_delegation_target_unavailable",
            self.id,
            target_agent_name,
            named_agent_type,
        )
        return None
    return str(verified_status.self_id)


async def _verify_delegation_target(
    self,
    named_agent_type: Optional[str],
    target_agent_name: Optional[str] = None,
) -> bool:
    """Whether a delegated task may be published to this target.

    A worker type needs only to exist in the team's catalog: the task waits in
    the type's shared queue until a free worker takes it, and the worker pool
    controller starts workers while tasks wait (ADR-019). Nothing is probed or
    started here; before 2026-10-04 this probed for a live worker and started
    one, and a later check failed tasks that were only waiting in a busy
    worker's inbox. An exact agent (``target_agent_name``) is reached at its own
    mailbox, so for the team lead it must be in the team's records and answer its
    status (``exact_delegation_route``).
    """

    if target_agent_name:
        try:
            return await exact_delegation_route(self, named_agent_type, target_agent_name) is not None
        except AgentUnreachable:
            return False  # this agent cannot ask yet; logged with its reason (team_directory.live_named_agent)
    if not named_agent_type or not self.is_team_lead:
        return True
    if _delegation_type_is_registered(self, str(named_agent_type)):
        return True
    self.logger.error(
        "[%s] Delegation target type %s is not a registered agent type; the task was "
        "not published. event=delegation_target_type_unknown",
        self.id,
        named_agent_type,
    )
    return False


async def _create_subtask_request(
    self,
    llm_comms_message: CommsMessage,
    *,
    attachment_ids: Optional[Sequence[str]] = None,
) -> Optional[TaskInfo]:
    """
    Creates a new subtask based on LLM output (formatted as CommsMessage).

    Args:
        llm_comms_message (CommsMessage): CommsMessage from the LLM.
        attachment_ids: The files the model chose for the subtask
            (``DelegateTaskAction.attachment_ids``): None for the parent's own
            files, empty for none (``_subtask_files``).

    Returns:
        Optional[TaskInfo]: The created TaskInfo object for the subtask, or None on failure.

    Raises:
        AttachmentSelectionError: an id is not a file the parent may use. The
            abort is recorded first and no subtask exists; the outbox's model
            recovery shows the message, which lists the ids it may use.
    """
    parent_task_id = TURN_CONTEXT_PORT.require().bound_task_id()
    if not parent_task_id:
        self.logger.error(
            f"[{self.id}] Cannot create subtask: No current parent task in progress."
        )
        await _record_delegation_subtask_abort(
            self,
            failure_phase="missing_current_parent",
            parent_task_id=None,
            candidate_task_id=None,
            target_named_agent_type=None,
            target_agent_name=None,
            detail="No current parent task in progress.",
        )
        return None

    parent_task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    )
    if not parent_task_info:
        self.logger.error(
            f"[{self.id}] Cannot create subtask: Parent task info not found."
        )
        await _record_delegation_subtask_abort(
            self,
            failure_phase="parent_task_missing",
            parent_task_id=parent_task_id,
            candidate_task_id=None,
            target_named_agent_type=None,
            target_agent_name=None,
            detail="Parent task info was not found in the local TaskManager.",
        )
        return None

    if not isinstance(llm_comms_message.msg_content, Task):
        self.logger.error(
            f"[{self.id}] LLM output for subtask creation is not a Task object."
        )
        await _record_delegation_subtask_abort(
            self,
            failure_phase="invalid_llm_subtask_content",
            parent_task_id=parent_task_id,
            candidate_task_id=None,
            target_named_agent_type=getattr(
                llm_comms_message.msg_meta, "to_named_agent_type", None
            ),
            target_agent_name=getattr(
                llm_comms_message.msg_meta, "to_agent_name", None
            ),
            detail=f"Expected Task content, got {type(llm_comms_message.msg_content).__name__}.",
        )
        return None

    sub_task_to_create: Task = llm_comms_message.msg_content
    llm_meta: Optional[MessageMeta] = llm_comms_message.msg_meta
    if (
        not sub_task_to_create.task_id
        or await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, sub_task_to_create.task_id
        )
        is not None
    ):
        original_task_id = sub_task_to_create.task_id or "(missing)"
        index = 1
        while True:
            candidate_task_id = f"{parent_task_id}_sub_{index}"
            if (
                await self.task_manager.operations_runtime.run(
                    self.task_manager.get_task_info, candidate_task_id
                )
                is None
            ):
                break
            index += 1
        self.logger.warning(
            "[%s] Runtime corrected delegated Task request task_id from '%s' to '%s' "
            "to avoid local task-id collision with parent task '%s'.",
            self.id,
            original_task_id,
            candidate_task_id,
            parent_task_id,
        )
        sub_task_to_create.task_id = candidate_task_id

    # Populate subtask fields
    sub_task_to_create.parent_task_id = parent_task_id
    sub_task_to_create.task_type = MessageMetaType.REQUEST
    sub_task_to_create.answer = None
    sub_task_to_create.errors = None
    sub_task_to_create.completion_check_outcomes = None
    try:
        sub_task_to_create.attachments = await _subtask_files(
            self, parent_task_info, attachment_ids, subtask_id=sub_task_to_create.task_id
        )
    except AttachmentSelectionError as exc:
        await _record_delegation_subtask_abort(
            self,
            failure_phase="attachment_selection_failed",
            parent_task_id=parent_task_id,
            candidate_task_id=sub_task_to_create.task_id,
            target_named_agent_type=getattr(llm_meta, "to_named_agent_type", None),
            target_agent_name=getattr(llm_meta, "to_agent_name", None),
            detail=str(exc),
        )
        raise

    # Determine target agent
    target_agent_name = None
    to_named_agent_type_from_llm = None
    if llm_meta:
        target_agent_name = llm_meta.to_agent_name
        to_named_agent_type_from_llm = llm_meta.to_named_agent_type
    # A named worker is reached at its own mailbox, even when a type is also
    # given (the type then only checks that the worker is of that type); a
    # type alone goes to the type's shared queue. Before 2026-10-05 a type
    # always won, so a task meant for one worker went to the shared queue.
    exact_route: Optional[str] = None
    if target_agent_name:
        try:
            exact_route = await exact_delegation_route(
                self, to_named_agent_type_from_llm, target_agent_name
            )
        except AgentUnreachable as error:
            # It is this agent that cannot ask yet, not the worker that is gone.
            await _record_delegation_subtask_abort(
                self,
                failure_phase=REQUESTER_CANNOT_ASK,
                parent_task_id=parent_task_id,
                candidate_task_id=sub_task_to_create.task_id,
                target_named_agent_type=to_named_agent_type_from_llm,
                target_agent_name=target_agent_name,
                detail=requester_cannot_ask_detail(error),
            )
            return None
        target_ok = exact_route is not None
    else:
        target_ok = await _verify_delegation_target(self, to_named_agent_type_from_llm, None)
    if not target_ok:
        await _record_delegation_subtask_abort(
            self,
            failure_phase="availability_verification_failed",
            parent_task_id=parent_task_id,
            candidate_task_id=sub_task_to_create.task_id,
            target_named_agent_type=to_named_agent_type_from_llm,
            target_agent_name=target_agent_name,
            detail="The target is not a registered agent type, or the exact target agent is not live.",
        )
        return None

    # Create header and meta for subtask
    subtask_header = await construct_header(
        comms_message=llm_comms_message,
        explicit_to_path=exact_route,
        route_response_to_self=True,
        agent_id=self.id,
        team_id=self.team_id,
        named_agent_type_queue_map=self.named_agent_type_queue_map,
        agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
        logger=self.logger,
    )
    try:
        self._validate_outbound_request_routing(
            content=sub_task_to_create,
            header=subtask_header,
            meta=llm_meta,
        )
    except RuntimeError as exc:
        self.logger.error(f"[{self.id}] Cannot create subtask: {exc}")
        await _record_delegation_subtask_abort(
            self,
            failure_phase="routing_validation_failed",
            parent_task_id=parent_task_id,
            candidate_task_id=sub_task_to_create.task_id,
            target_named_agent_type=to_named_agent_type_from_llm,
            target_agent_name=target_agent_name,
            detail=str(exc),
        )
        return None

    correlation_id = None
    if parent_task_info.meta and parent_task_info.meta.msg_correlation_id:
        correlation_id = parent_task_info.meta.msg_correlation_id
    elif parent_task_info.header:
        correlation_id = parent_task_info.header.message_id
    else:
        correlation_id = new_id("corr_id")

    subtask_meta = MessageMeta(
        from_agent_name=self.name,
        to_agent_name=target_agent_name,
        msg_correlation_id=correlation_id,
        conversation_id=getattr(parent_task_info.meta, "conversation_id", None),
        objective_id=getattr(parent_task_info.meta, "objective_id", None),
        request_timezone=getattr(parent_task_info.meta, "request_timezone", None),
        gateway_context=(
            parent_task_info.meta.gateway_context.model_copy(deep=True)
            if parent_task_info.meta
            and parent_task_info.meta.gateway_context is not None
            else None
        ),
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=True,
        to_named_agent_type=to_named_agent_type_from_llm,
        manager_escalation=getattr(llm_meta, "manager_escalation", None)
        if llm_meta
        else None,
    )

    if subtask_meta.manager_escalation is None:
        try:
            sub_task_to_create.worker_handoff_packet = await asyncio.to_thread(
                assemble_handoff_packet_for_agent,
                self,
                task=sub_task_to_create,
                meta=subtask_meta,
                parent_task_info=parent_task_info,
                target_named_agent_type=to_named_agent_type_from_llm,
            )
        except (WorkerHandoffAssemblyError, ValueError) as exc:
            self.logger.error(
                "[%s] Failed to assemble WorkerHandoffPacketV1 for delegated subtask %s: %s",
                self.id,
                sub_task_to_create.task_id,
                exc,
            )
            await _record_delegation_subtask_abort(
                self,
                failure_phase="handoff_packet_assembly_failed",
                parent_task_id=parent_task_id,
                candidate_task_id=sub_task_to_create.task_id,
                target_named_agent_type=to_named_agent_type_from_llm,
                target_agent_name=target_agent_name,
                detail=str(exc),
            )
            return None

    # Add subtask to TaskManager
    task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.add_subtask,
        parent_task_id,
        sub_task_to_create,
        subtask_header,
        subtask_meta,
    )
    if task_info:
        return task_info
    else:
        self.logger.error(f"[{self.id}] Failed to add subtask to TaskManager.")
        await _record_delegation_subtask_abort(
            self,
            failure_phase="task_manager_registration_failed",
            parent_task_id=parent_task_id,
            candidate_task_id=sub_task_to_create.task_id,
            target_named_agent_type=to_named_agent_type_from_llm,
            target_agent_name=target_agent_name,
            detail="TaskManager.add_subtask returned None.",
        )
        return None


async def _subtask_files(
    self: Any,
    parent_task_info: TaskInfo,
    attachment_ids: Optional[Sequence[str]],
    *,
    subtask_id: Optional[str],
) -> list[UserTaskAttachment]:
    """The files a new subtask of ``parent_task_info`` gets (``conversation_attachments.delegated_files``).

    A plan step or recovery task finds its request (``step_request``, on the
    task manager's operation lane): its own files include the request's, so
    left out it sends them as a delegation from the request does. Left out,
    only these records are read, from the task records already in hand. Ids
    are looked up among them, then in the parent's conversation or its
    request's: the whole choice (loading the scope, looking the ids up and,
    for an unknown id, listing the choices) runs in a thread, because each
    lookup reads the conversation store. An empty list reads nothing.
    ``AttachmentSelectionError`` propagates. Logs which case applied.
    """

    request_info = None
    if attachment_ids is None or attachment_ids:
        task_manager = self.task_manager
        # Bound into the operation: the lane copies an operation's arguments.
        find = partial(step_request, task_manager, is_team_lead=bool(getattr(self, "is_team_lead", False)))
        request_info = await task_manager.operations_runtime.run(find, parent_task_info)
    if attachment_ids:
        files = await asyncio.to_thread(
            _named_files,
            parent_task_info,
            self.stores.conversation_store,
            request_info,
            list(attachment_ids),
            self,
        )
    else:
        files = delegated_files(TaskAttachments.load(parent_task_info, None, request_info=request_info), attachment_ids)
    self.logger.info(
        "A delegated task gets its files. event=delegated_task_files choice=%s parent_task_id=%s subtask_id=%s "
        "attachment_ids=%s",
        "parent_files" if attachment_ids is None else ("named" if attachment_ids else "none"),
        parent_task_info.task.task_id,
        subtask_id or "-",
        ",".join(attachment.attachment_id for attachment in files) or "-",
    )
    return files


def _ledger_wire_attachments_for_task(
    agent: Any,
    task_id: str,
) -> dict[str, UserTaskAttachment]:
    """Load wire-backed ``A<n>`` attachments (e.g. subtask artifacts) from ``WorkLedger`` for selective delegation (A2)."""

    from custom_agents.label_intent import work_ledger_for_agent
    from custom_agents.work_ledger import LABEL_KIND_ATTACHMENT
    from custom_transport.protocol1.work_blobs import decode_protocol1_attachments

    ledger = work_ledger_for_agent(agent) if agent is not None else None
    if ledger is None or not task_id:
        return {}
    by_id: dict[str, UserTaskAttachment] = {}
    for row in ledger.list_labels(task_id=task_id, label_kind=LABEL_KIND_ATTACHMENT, open_only=False):
        raw_wire = (row.metadata or {}).get("wire_attachment")
        if not isinstance(raw_wire, dict):
            continue
        decoded = decode_protocol1_attachments([raw_wire])
        for item in decoded:
            by_id[item.attachment_id] = item
    return by_id


def _named_files(
    parent_task_info: TaskInfo,
    conversation_store: Any,
    request_info: Any,
    attachment_ids: Sequence[str],
    agent: Any = None,
) -> list[UserTaskAttachment]:
    """The files ``attachment_ids`` name for a subtask of ``parent_task_info``; blocking, so run in a thread."""

    scope = TaskAttachments.load(parent_task_info, conversation_store, request_info=request_info)
    ledger_attachments = _ledger_wire_attachments_for_task(agent, parent_task_info.task.task_id)
    if ledger_attachments:
        # Resolve in requested order: prefer parent/conversation scope, falling back to WorkLedger A<n> wire artifacts.
        own_ids = {item.attachment_id for item in scope.own}
        selected: list[UserTaskAttachment] = []
        remaining_ids: list[str] = []
        for aid in attachment_ids:
            if aid in ledger_attachments and aid not in own_ids:
                selected.append(ledger_attachments[aid])
            else:
                remaining_ids.append(aid)
        if not remaining_ids:
            return selected
        scope_selected = delegated_files(scope, remaining_ids)
        by_aid = {a.attachment_id: a for a in [*scope_selected, *selected]}
        return [by_aid[aid] for aid in attachment_ids if aid in by_aid]
    return delegated_files(scope, attachment_ids)


@staticmethod
def _task_request_transport_copy(task: Task) -> Task:
    return task_request_transport_copy(task)


@staticmethod
def _task_response_history_transport_copy(task: Task) -> list:
    return task_response_history_transport_copy(task)
