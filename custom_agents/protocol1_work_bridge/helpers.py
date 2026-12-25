"""Pure shared helpers for the decomposed agent Protocol 1 work bridge (DP3)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any, Optional

from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import VerifiedFrame

_LOGGER = logging.getLogger(__name__)


def verified_sender_gateway_info(verified: VerifiedFrame) -> tuple[bool, Optional[str]]:
    """Return ``(sender_is_gateway, issuer_agent)`` from a verified protocol 1 frame (F3/C73)."""

    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    raw_issuer_agent = verified.frame.issuer.agent
    issuer_agent = (
        raw_issuer_agent.strip()
        if isinstance(raw_issuer_agent, str) and raw_issuer_agent.strip()
        else None
    )
    sender_is_gateway = "gateway" in cert_roles and issuer_agent is None
    return sender_is_gateway, issuer_agent


async def run_task_manager_op(
    task_manager: Any,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute one ``TaskManager`` operation through ``operations_runtime`` (``BlockingIOLane``) when available (F7 / CON-2)."""

    ops_runtime = getattr(task_manager, "operations_runtime", None)
    run_op = getattr(ops_runtime, "run", None)
    if callable(run_op):
        return await run_op(fn, *args, **kwargs)
    return fn(*args, **kwargs)


async def root_already_forwarded_by_decision_ahead(
    bridge: Any,
    root_task_id: str,
) -> bool:
    """Return True when ``decisions_ahead`` already forwarded and closed ``root_task_id``."""

    if not root_task_id:
        return False
    custody_repo = getattr(bridge, "team_custody_repo", None)
    team_id = str(getattr(bridge, "team_id", "") or "")
    if custody_repo is not None and team_id:
        root_row = await asyncio.to_thread(custody_repo.get, team_id, root_task_id)
        if root_row is not None and bool(getattr(root_row, "decision_ahead_result_forwarded", False)):
            return True
    work_ledger_fn = getattr(bridge, "_work_ledger", None)
    ledger = work_ledger_fn() if callable(work_ledger_fn) else None
    if ledger is not None:
        from custom_agents.work_ledger import LABEL_KIND_SUBTASK

        labels = await asyncio.to_thread(ledger.list_labels, task_id=root_task_id)
        forward_decision_ids: set[str] = set()
        for lbl in labels:
            if getattr(lbl, "label_kind", None) != LABEL_KIND_SUBTASK:
                continue
            raw_da = (getattr(lbl, "metadata", None) or {}).get("decisions_ahead")
            if isinstance(raw_da, list):
                for entry in raw_da:
                    if isinstance(entry, Mapping) and entry.get("kind") == "forward_result_to_person":
                        did = str(entry.get("decision_id") or "").strip()
                        if did:
                            forward_decision_ids.add(did)
        if forward_decision_ids:
            # C14/C19/C21: Page task-scoped events in ascending event_seq order so neither
            # unrelated-task ledger growth nor >50 post-fact events on a busy root task
            # can push this root task's decision_ahead_used fact out of reach. Log a
            # warning if the page cap is exhausted without reaching the end of the stream.
            cursor = 0
            hit_page_cap = True
            for _ in range(20):
                page = await asyncio.to_thread(
                    ledger.query_events_since,
                    after_seq=cursor,
                    limit=200,
                    task_id=root_task_id,
                    newest_first=False,
                )
                if not page.events:
                    hit_page_cap = False
                    break
                for ev in page.events:
                    if getattr(ev, "task_id", None) != root_task_id:
                        continue
                    ev_details = getattr(ev, "details", None)
                    if not isinstance(ev_details, Mapping):
                        continue
                    if ev_details.get("fact_type") != "decision_ahead_used":
                        continue
                    did = str(ev_details.get("decision_id") or "").strip()
                    if did in forward_decision_ids:
                        return True
                next_cursor = max((int(getattr(ev, "event_seq", 0) or 0) for ev in page.events), default=cursor)
                if len(page.events) < 200 or next_cursor <= cursor:
                    hit_page_cap = False
                    break
                cursor = next_cursor
            if hit_page_cap:
                _LOGGER.warning(
                    "Stopped scanning WorkLedger for decision_ahead_used after reaching the 20-page cap. "
                    "event=decision_ahead_lookup_page_cap root_task_id=%s cursor=%s",
                    root_task_id,
                    cursor,
                )
    return False


def derive_escalation_provenance_meta(
    agent: Any,
    *,
    team_id: str,
    worker_task_id: str,
    provenance: Any,
    team_custody_repo: Any,
    person_resolver: Callable[[str], Optional[str]],
    base_meta: MessageMeta,
) -> MessageMeta:
    """Populate verified ``GatewayContext`` / schedule provenance on a lead turn for a worker report or question (C03)."""

    meta = base_meta.model_copy(deep=True)
    task_manager = getattr(agent, "task_manager", None)

    # 1. Prefer the lead's own live parent/subtask TaskInfo when it holds the work locally.
    candidate_ids: list[str] = [worker_task_id]
    if getattr(provenance, "parent_task_id", None):
        candidate_ids.append(str(provenance.parent_task_id))
    if getattr(provenance, "root_task_id", None):
        candidate_ids.append(str(provenance.root_task_id))
    if task_manager is not None:
        parent_id = task_manager.get_parent_task_id(worker_task_id)
        if parent_id:
            candidate_ids.insert(0, parent_id)
        for cid in candidate_ids:
            info = task_manager.get_task_info(cid)
            if info is None:
                continue
            src_meta = info.meta
            if getattr(src_meta, "gateway_context", None) is not None:
                from ua_kernel.context_profile_constants import WORKER_CONVERSATION_PREFIX

                meta.gateway_context = src_meta.gateway_context.model_copy(deep=True)
                src_conv = getattr(src_meta, "conversation_id", None)
                if (
                    (not meta.conversation_id or str(meta.conversation_id).startswith(WORKER_CONVERSATION_PREFIX))
                    and src_conv
                    and not str(src_conv).startswith(WORKER_CONVERSATION_PREFIX)
                ):
                    meta.conversation_id = src_conv
                if not meta.objective_id:
                    meta.objective_id = getattr(src_meta, "objective_id", None)
                if not meta.request_timezone:
                    meta.request_timezone = getattr(src_meta, "request_timezone", None)
                return meta

    # 2. Fall back to team_services_task_custody provenance (including terminal rows after scrubbing).
    from ua_kernel.context_profile_constants import WORKER_CONVERSATION_PREFIX

    gw_ctx = meta.gateway_context.model_copy(deep=True) if meta.gateway_context is not None else GatewayContext()
    custody_row = team_custody_repo.get(team_id, worker_task_id)
    root_tid = (
        getattr(provenance, "root_task_id", None)
        or (getattr(custody_row, "root_task_id", None) if custody_row is not None else None)
    )
    root_row = (
        team_custody_repo.get(team_id, str(root_tid))
        if root_tid and str(root_tid) != worker_task_id
        else None
    )
    if custody_row is not None or root_row is not None:
        preferred_conv = (
            (root_row.conversation_id if root_row is not None else None)
            or (
                custody_row.conversation_id
                if custody_row is not None
                and custody_row.conversation_id
                and not str(custody_row.conversation_id).startswith(WORKER_CONVERSATION_PREFIX)
                else None
            )
        )
        if (
            (not meta.conversation_id or str(meta.conversation_id).startswith(WORKER_CONVERSATION_PREFIX))
            and preferred_conv
        ):
            meta.conversation_id = preferred_conv
    if custody_row is not None:
        if not meta.objective_id and custody_row.objective_id:
            meta.objective_id = custody_row.objective_id
        if custody_row.delivery_ref and not gw_ctx.delivery_ref:
            gw_ctx.delivery_ref = custody_row.delivery_ref
        if custody_row.schedule_id and not gw_ctx.scheduled_job_id:
            gw_ctx.scheduled_job_id = custody_row.schedule_id
        if custody_row.person_ref and not gw_ctx.canonical_user_id:
            gw_ctx.canonical_user_id = person_resolver(custody_row.person_ref)
        if custody_row.authority_token_json and gw_ctx.task_context is None:
            try:
                gw_ctx.task_context = AuthorityTokenRecord.model_validate_json(custody_row.authority_token_json)
            except Exception as exc:  # noqa: BLE001 - preserve broad catch; fall through to schedule permit (C05)
                error_count_fn = getattr(exc, "error_count", None)
                error_count = error_count_fn() if callable(error_count_fn) else None
                _LOGGER.warning(
                    "Could not parse authority_token_json from custody row while deriving escalation provenance; "
                    "falling back to schedule permit. event=protocol1_escalation_authority_parse_failed "
                    "team_id=%s worker_task_id=%s error_type=%s error_count=%s",
                    team_id,
                    worker_task_id,
                    type(exc).__name__,
                    error_count,
                )

    # 3. For scheduled runs (including local permit-backed worker schedules or scrubbed terminal
    #    schedule custody rows), attach the schedule's standing permit so sign_system_escalation
    #    or person identity verification succeeds on lead admission.
    sched_id = str(getattr(provenance, "schedule_id", "") or gw_ctx.scheduled_job_id or "").strip()
    if sched_id:
        gw_ctx.scheduled_job_id = sched_id
        meta.gateway_context = gw_ctx
        schedule_store = agent.stores.schedule_store
        schedule = schedule_store.get_scheduled_message(sched_id) if schedule_store is not None else None
        if schedule is not None and gw_ctx.task_context is None and gw_ctx.schedule_run is None:
            from custom_agents._ports import SCHEDULE_PERMITS_RUNTIME_PORT
            from custom_messages.contracts.routing_v1 import PERSON_GATEWAY_FIELDS

            stored_ctx = getattr(getattr(schedule, "payload_meta", None), "gateway_context", None)
            origin = str(getattr(provenance, "origin", "") or "")
            is_system = origin == "system_work" or not gw_ctx.canonical_user_id
            if not is_system and stored_ctx is not None:
                for field_name in PERSON_GATEWAY_FIELDS:
                    if getattr(gw_ctx, field_name, None) is None:
                        setattr(gw_ctx, field_name, getattr(stored_ctx, field_name, None))
            SCHEDULE_PERMITS_RUNTIME_PORT.require().attach_run_permit(
                agent,
                meta,
                schedule_id=sched_id,
                person_id=None if is_system else gw_ctx.canonical_user_id,
            )
    else:
        meta.gateway_context = gw_ctx
    return meta


__all__ = [
    "derive_escalation_provenance_meta",
    "root_already_forwarded_by_decision_ahead",
    "run_task_manager_op",
    "verified_sender_gateway_info",
]
