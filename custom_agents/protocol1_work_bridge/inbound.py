"""Inbound task admission, delegated result/claim/handback/report/progress/account handler (DP3)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Optional

from custom_agents.contract_drain_state import is_contract_draining
from custom_agents.protocol1_control_work import (
    apply_protocol1_task_steer,
    send_compensating_cancelled_result,
)
from custom_agents.protocol1_custody_runtime import (
    CONFIRMATION_TIMEOUT_REASON,
    verify_report_or_question_holder,
    verify_requester_task_claimed,
    verify_requester_task_handback_details,
    verify_requester_task_result_holder,
)
from custom_agents.protocol1_delegation import (
    DecodedDelegatedTaskResult,
    DecodedTaskAccount,
    DecodedTaskClaimed,
    DecodedTaskHandback,
    DecodedTaskProgress,
    DecodedTaskReport,
)
from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
from custom_agents.protocol1_work_bridge.helpers import (
    derive_escalation_provenance_meta,
    root_already_forwarded_by_decision_ahead,
    run_task_manager_op,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageHeader, MessageMeta
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.contracts.task_v1 import AfterActionReport, Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_messages.wire.frame import VerifiedFrame
from custom_transport.protocol1.live import utc_now
from runtime_settings.cutoff_waiting_rules import resolve_cutoff_waiting_settings
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus

_DECISION_AHEAD_DEFER_DELAY_SECONDS = 0.5
_DECISION_AHEAD_MAX_DEFER_ATTEMPTS = 12
_DECISION_AHEAD_MAX_DEFER_SECONDS = 10.0
_DECISION_AHEAD_DEFERRAL_CACHE_LIMIT = 1024


class AgentBridgeInboundWorkHandler:
    """Single owner of deferred pool root task tracking and inbound work admission/report handlers."""

    def __init__(
        self,
        context: AgentBridgeHostContext,
        *,
        control_coordinator: Any,
        custody_coordinator: Any,
        on_admitted: Callable[[], None],
        emit_claim_on_admit: bool = True,
    ) -> None:
        self._ctx = context
        self._control_coordinator = control_coordinator
        self._custody_coordinator = custody_coordinator
        self._on_admitted = on_admitted
        self._emit_claim_on_admit = bool(emit_claim_on_admit)
        self._deferred_pool_root_tasks: set[str] = set()
        self._decision_ahead_deferrals: dict[str, tuple[int, datetime]] = {}

    def has_deferred_pool_root_task(self, task_id: str) -> bool:
        """Return whether ``task_id`` is awaiting pool root finalization on custody confirmation."""

        return task_id in self._deferred_pool_root_tasks

    def discard_deferred_pool_root_task(self, task_id: str) -> None:
        """Clear ``task_id`` from pending pool root finalization tracking."""

        self._deferred_pool_root_tasks.discard(task_id)

    async def admit_request(
        self,
        decoded: Any,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        """Admit protocol 1 ``task.request`` directly into ``TaskManager`` (C41 / Step 7a)."""

        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        agent_logger = self._ctx.logger
        replay_ledger = self._ctx.replay_ledger
        storage_settings = self._ctx.storage_settings
        team_custody_repo = self._ctx.team_custody_repo

        envelope = decoded.envelope
        task_request = envelope.msg_content
        assert isinstance(task_request, Task)
        msg_meta = envelope.msg_meta or MessageMeta()
        source_queue = f"protocol1:{'pool' if decoded.from_pool else (decoded.reply_edge or 'inbox')}"
        admit_ledger = (
            replay_ledger
            if replay_admission.receiver_scope == replay_ledger.receiver_scope
            else Protocol1ReplayLedger(storage_settings, receiver_scope=replay_admission.receiver_scope)
        )
        # CON-2 / CON-4: Serialize request admission with task.stop, task.steer, and custody
        # registration on the ONE shared per-task lock so early steers/stops cannot race admission.
        async with self._ctx.shared_task_locks.lock(task_request.task_id):
            # CON-3 / FA-5: Refuse admitting new tasks on a draining or winding-down non-lead worker
            # so in-flight PullRunner deliveries NAK back to JetStream instead of hanging drain.
            if not getattr(agent, "is_team_lead", False) and (
                is_contract_draining(agent) or agent.protocol1.lease_loss_wind_down is not None
            ):
                raise DeferDelivery(
                    delay_seconds=1.0,
                    reason="agent_draining_or_winding_down",
                )
            early_stop = self._control_coordinator.consume_early_stop(task_request.task_id)
            if early_stop is not None or self._control_coordinator.is_task_stopped(task_request.task_id):
                sent = self._control_coordinator.has_sent_stop_response(task_request.task_id)
                if not sent:
                    row = await asyncio.to_thread(team_custody_repo.get, team_id, task_request.task_id)
                    sent = await send_compensating_cancelled_result(
                        agent,
                        row=row,
                        task_id=task_request.task_id,
                        reason=(
                            early_stop.reason
                            if early_stop is not None and early_stop.reason
                            else "Task stopped by requester."
                        ),
                        agent_id=agent_id,
                        logger=agent_logger,
                    )
                self._control_coordinator.record_task_stopped(task_request.task_id, response_sent=sent)
                agent_logger.info(
                    "Dropped protocol 1 task.request because an early task.stop already arrived for it. "
                    "event=protocol1_task_request_dropped_by_early_stop agent_id=%s task_id=%s stop_id=%s",
                    agent_id,
                    task_request.task_id,
                    early_stop.stop_id if early_stop is not None else "-",
                )
                return await asyncio.to_thread(admit_ledger.record_standalone, replay_admission)
            # Only pass Step 7a kwargs when handle_task_request supports them (lightweight test fakes may not).
            handle_req = agent.handle_task_request
            req_kwargs: dict[str, Any] = {
                "task_request": task_request,
                "msg_header": envelope.msg_header,
                "msg_meta": msg_meta,
                "message_handled_at": utc_now().isoformat(),
                "source_queue_name": source_queue,
                "message_stored_at": decoded.stored_at,
                "replay_admission": replay_admission,
                "replay_ledger": admit_ledger,
            }
            try:
                sig = inspect.signature(handle_req)
                param_names = frozenset(sig.parameters.keys())
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            except (TypeError, ValueError):
                param_names = frozenset()
                accepts_var_kw = True
            if accepts_var_kw or "protocol1_custody" in param_names:
                req_kwargs.update(
                    {
                        "protocol1_custody": True,
                        "awaiting_custody": self._emit_claim_on_admit,
                        "protocol1_root_task_id": decoded.root_task_id,
                        "protocol1_origin": decoded.origin,
                        "from_pool": decoded.from_pool,
                    }
                )
            if (accepts_var_kw or "thread_record" in param_names) and decoded.thread_record is not None:
                req_kwargs["thread_record"] = decoded.thread_record
            if (accepts_var_kw or "request_intent_text" in param_names) and decoded.intent_text:
                req_kwargs["request_intent_text"] = decoded.intent_text
            if (accepts_var_kw or "request_deadline_at" in param_names) and decoded.deadline_at:
                req_kwargs["request_deadline_at"] = decoded.deadline_at
            if (accepts_var_kw or "request_deadline_rule" in param_names) and decoded.deadline_rule:
                req_kwargs["request_deadline_rule"] = decoded.deadline_rule
            status = await handle_req(**req_kwargs)
            refresh = getattr(agent, "refresh_self_agent_state", None)
            if callable(refresh):
                should_exit = agent.should_exit
                await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)
            if not isinstance(status, ReplayStatus):
                raise TypeError(
                    "Protocol 1 task.request admission did not return a ReplayStatus "
                    f"(task_id={task_request.task_id!r}, message_id={replay_admission.message_id!r}, "
                    f"got={status!r})"
                )
            if status is ReplayStatus.NEW:
                gw_ctx = getattr(msg_meta, "gateway_context", None)
                if (
                    self._emit_claim_on_admit
                    and decoded.from_pool
                    and task_request.parent_task_id is None
                    and decoded.origin != "system_work"
                    and getattr(gw_ctx, "task_context", None) is None
                ):
                    self._deferred_pool_root_tasks.add(task_request.task_id)
                early_steers = self._control_coordinator.consume_early_steers(task_request.task_id)
                if early_steers:
                    admitted_info = await run_task_manager_op(
                        agent.task_manager, agent.task_manager.get_task_info, task_request.task_id
                    )
                    if admitted_info is not None:
                        # Unlike runtime_recovery's C41 catch-all, unexpected replay exceptions propagate here (A1).
                        for buffered_steer in early_steers:
                            try:
                                await apply_protocol1_task_steer(
                                    agent,
                                    task_info=admitted_info,
                                    decoded=buffered_steer,
                                    blob_store=self._ctx.blob_store,
                                    logger=agent_logger,
                                )
                            except DeliveryRefused as exc:
                                agent_logger.warning(
                                    "Early buffered task.steer was refused on task admission. "
                                    "event=protocol1_admit_early_steer_refused agent_id=%s task_id=%s steer_id=%s reason=%s",
                                    agent.id,
                                    task_request.task_id,
                                    getattr(buffered_steer, "steer_id", "-"),
                                    exc,
                                )
                            except DeferDelivery as exc:
                                agent_logger.warning(
                                    "Early buffered task.steer deferred during task admission; keeping task admitted. "
                                    "event=protocol1_admit_early_steer_deferred agent_id=%s task_id=%s steer_id=%s reason=%s",
                                    agent.id,
                                    task_request.task_id,
                                    getattr(buffered_steer, "steer_id", "-"),
                                    exc,
                                )
                if not self._emit_claim_on_admit:
                    self._on_admitted()
            return status

    async def admit_delegated_result(
        self,
        decoded: DecodedDelegatedTaskResult,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        is_lead = self._ctx.is_lead
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        delegated_repo = self._ctx.delegated_repo
        replay_ledger = self._ctx.replay_ledger
        clock = self._ctx.clock

        is_cancelled_result = decoded.outcome_state == "cancelled"
        sender_is_ts = bool(
            verified.certificate is not None
            and "team_services" in verified.certificate.roles
            and not (isinstance(verified.frame.issuer.agent, str) and verified.frame.issuer.agent.strip())
        )
        try:
            verified_holder = await asyncio.to_thread(
                verify_requester_task_result_holder,
                team_custody_repo,
                delegated_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                custody_token=decoded.custody_token,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                allow_cancelled_terminal=is_cancelled_result,
                sender_is_team_services=sender_is_ts,
                logger=agent_logger,
            )
        except DeliveryRefused:
            from custom_agents.protocol1_late_work import handle_requester_late_work_arrival

            late_decision = await asyncio.to_thread(
                handle_requester_late_work_arrival,
                work_ledger=self._ctx.bridge._work_ledger() if self._ctx.bridge is not None else None,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                kind="task.result",
                verified=verified,
                custody_token=decoded.custody_token,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                now=clock(),
                unreachable_overdue_seconds=resolve_cutoff_waiting_settings(agent)[0],
                logger=agent_logger,
            )
            if late_decision.action == "refuse_not_holder":
                raise
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        # C16(2): requester closes its local delegated subtask on stop and treats any later
        # cancelled task.result as optional/idempotent without failing or dead-lettering.
        if is_cancelled_result:
            local_info = await run_task_manager_op(
                agent.task_manager, agent.task_manager.get_task_info, decoded.task_id
            )
            local_cancelled = await run_task_manager_op(
                agent.task_manager, agent.task_manager.is_execution_cancelled, decoded.task_id
            )
            from custom_messages.enums import is_subtask_terminal_state

            if local_info is None or local_cancelled or is_subtask_terminal_state(local_info.state):
                return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        envelope = decoded.envelope
        if sender_is_ts and verified_holder and verified_holder != "team_services":
            # C37: Preserve the adopted former holder's identity on the admitted response envelope.
            env_updates: dict[str, Any] = {
                "msg_header": envelope.msg_header.model_copy(
                    update={"from_agent_id": verified_holder}
                )
            }
            if envelope.msg_meta is not None:
                env_updates["msg_meta"] = envelope.msg_meta.model_copy(
                    update={"from_agent_name": verified_holder}
                )
            envelope = envelope.model_copy(update=env_updates)
        custody_rec = None
        parent_task_id: Optional[str] = (
            str(envelope.msg_content.parent_task_id)
            if isinstance(envelope.msg_content, Task) and envelope.msg_content.parent_task_id
            else None
        )
        root_task_id: Optional[str] = None
        if not parent_task_id:
            parent_task_id = await run_task_manager_op(
                agent.task_manager, agent.task_manager.get_parent_task_id, decoded.task_id
            )
        if not parent_task_id and delegated_repo is not None:
            delegated_rec = await asyncio.to_thread(delegated_repo.get, team_id, decoded.task_id)
            if delegated_rec is not None and delegated_rec.parent_task_id:
                parent_task_id = delegated_rec.parent_task_id
        if team_custody_repo is not None:
            custody_rec = await asyncio.to_thread(team_custody_repo.get, team_id, decoded.task_id)
            if custody_rec is not None:
                if not parent_task_id and custody_rec.parent_task_id:
                    parent_task_id = custody_rec.parent_task_id
                if custody_rec.root_task_id:
                    root_task_id = custody_rec.root_task_id
        # C43: Keep protocol 1 task.result durable in JetStream while the task or its parent/root
        # has a pending pre-adoption takeover instead of acknowledging into an in-memory buffer.
        if (
            self._custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id)
            or (parent_task_id and self._custody_coordinator.has_pending_pre_adoption_takeover(parent_task_id))
            or (root_task_id and self._custody_coordinator.has_pending_pre_adoption_takeover(root_task_id))
        ):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # A3 / C01 / C23: When this subtask carries forward_result_to_person, team_services'
        # verdict on work.team is the single authority. If the lead receives the worker's
        # primary task.result before team_services has closed the subtask copy, defer delivery
        # cleanly (bounded) BEFORE any WorkLedger/relay/inbox side effects so the lead never
        # starts a model turn while team_services is still forwarding the result.
        owner_root_tid = root_task_id or parent_task_id
        has_forward_decision = False
        if owner_root_tid and decoded.outcome_state in ("completed", "partial"):
            has_forward_decision = bool(
                custody_rec is not None
                and any(d.get("kind") == "forward_result_to_person" for d in custody_rec.decisions_ahead)
            )
            if not has_forward_decision and self._ctx.bridge is not None and parent_task_id:
                ledger = self._ctx.bridge._work_ledger()
                if ledger is not None:
                    sub_lbl = await asyncio.to_thread(
                        ledger.get_label_by_record_id,
                        label_kind="subtask",
                        record_id=decoded.task_id,
                        task_id=parent_task_id,
                    )
                    raw_da = (sub_lbl.metadata or {}).get("decisions_ahead") if sub_lbl is not None else None
                    if isinstance(raw_da, list):
                        has_forward_decision = any(
                            isinstance(d, Mapping) and d.get("kind") == "forward_result_to_person"
                            for d in raw_da
                        )
        root_already_closed_by_da = False
        if has_forward_decision and owner_root_tid:
            now_dt = clock()
            subtask_still_open_in_custody = False
            if team_custody_repo is not None:
                if custody_rec is not None and custody_rec.is_open:
                    subtask_still_open_in_custody = True
                else:
                    # F3: Trust ONLY the explicit atomic decision_ahead_result_forwarded marker
                    # written by team_services when forward_specs were actually enqueued, never
                    # inferring forwarding from terminal state alone (a lead-reporting schedule_run
                    # whose forward declined still marks state='completed' and MUST be admitted).
                    root_custody = await asyncio.to_thread(team_custody_repo.get, team_id, owner_root_tid)
                    if (
                        (custody_rec is not None and bool(getattr(custody_rec, "decision_ahead_result_forwarded", False)))
                        or (
                            root_custody is not None
                            and bool(getattr(root_custody, "decision_ahead_result_forwarded", False))
                        )
                    ):
                        root_already_closed_by_da = True
            else:
                local_root_info = await run_task_manager_op(
                    agent.task_manager, agent.task_manager.get_task_info, owner_root_tid
                )
                if local_root_info is not None and agent.task_manager.is_terminal_state(local_root_info.state):
                    root_already_closed_by_da = True
                else:
                    subtask_still_open_in_custody = True
            if subtask_still_open_in_custody:
                attempts, first_at = self._decision_ahead_deferrals.get(decoded.task_id, (0, now_dt))
                elapsed_s = max(0.0, (now_dt - first_at).total_seconds())
                if attempts < _DECISION_AHEAD_MAX_DEFER_ATTEMPTS and elapsed_s < _DECISION_AHEAD_MAX_DEFER_SECONDS:
                    if (
                        len(self._decision_ahead_deferrals) >= _DECISION_AHEAD_DEFERRAL_CACHE_LIMIT
                        and decoded.task_id not in self._decision_ahead_deferrals
                    ):
                        oldest_key = next(iter(self._decision_ahead_deferrals))
                        self._decision_ahead_deferrals.pop(oldest_key, None)
                    self._decision_ahead_deferrals[decoded.task_id] = (attempts + 1, first_at)
                    raise DeferDelivery(
                        delay_seconds=_DECISION_AHEAD_DEFER_DELAY_SECONDS,
                        reason="awaiting_decision_ahead_verdict",
                    )
                self._decision_ahead_deferrals.pop(decoded.task_id, None)
                if self._ctx.bridge is not None and await root_already_forwarded_by_decision_ahead(
                    self._ctx.bridge, owner_root_tid
                ):
                    root_already_closed_by_da = True
                else:
                    agent_logger.warning(
                        "Timed out waiting for team_services decisions_ahead verdict on subtask result; "
                        "admitting to lead normally (C23). event=protocol1_decision_ahead_verdict_timeout "
                        "team_id=%s task_id=%s root_task_id=%s attempts=%d elapsed_s=%.2f",
                        team_id,
                        decoded.task_id,
                        owner_root_tid,
                        attempts,
                        elapsed_s,
                    )
            else:
                self._decision_ahead_deferrals.pop(decoded.task_id, None)
        if self._ctx.bridge is not None:
            await self._ctx.bridge._apply_registry_ledger_effect(
                "task.result",
                verified,
                event_id=f"task.result:{decoded.task_id}:{verified.frame.message_id}",
                task_id=parent_task_id,
            )
            from custom_agents.worker_mediation import (
                close_open_relays_for_subtask,
                deliver_coordination_waits_for_subtask,
            )

            await close_open_relays_for_subtask(
                bridge=self._ctx.bridge,
                subtask_id=decoded.task_id,
                reason="request_ended",
            )
            await deliver_coordination_waits_for_subtask(
                bridge=self._ctx.bridge,
                subtask_id=decoded.task_id,
                outcome_state=decoded.outcome_state,
                verified=verified,
                custody_repo=team_custody_repo,
            )
        if root_already_closed_by_da and owner_root_tid:
            from custom_agents._ports import TASK_TERMINALIZATION_PORT

            await TASK_TERMINALIZATION_PORT.require().silent_complete_root_for_decision_ahead(
                agent,
                root_task_id=owner_root_tid,
                now_iso=clock().isoformat(),
                logger=agent_logger,
            )
            agent_logger.info(
                "Skipped deferred_inbox admission for subtask result already forwarded by decisions_ahead. "
                "event=protocol1_delegated_result_closed_by_decision_ahead team_id=%s task_id=%s root_task_id=%s",
                team_id,
                decoded.task_id,
                owner_root_tid,
            )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        if isinstance(envelope.msg_content, Task) and not envelope.msg_content.parent_task_id:
            if parent_task_id:
                envelope = envelope.model_copy(
                    update={
                        "msg_content": envelope.msg_content.model_copy(
                            update={"parent_task_id": parent_task_id}
                        )
                    }
                )
            elif (
                custody_rec is not None
                and custody_rec.parent_task_id is None
                and custody_rec.origin in {"schedule_run", "system_work"}
                and (
                    (custody_rec.target_kind == "pool" and custody_rec.target_id == MEM_REVIEW_AGENT_TYPE)
                    or custody_rec.holder_agent_type == MEM_REVIEW_AGENT_TYPE
                )
            ):
                agent_logger.debug(
                    "Accepted protocol 1 completion result for fire-and-forget memory review task. "
                    "event=protocol1_memory_review_result_closed team_id=%s task_id=%s sender=%s state=%s",
                    team_id,
                    decoded.task_id,
                    decoded.sender_agent_id,
                    decoded.outcome_state,
                )
                return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
            envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            self._on_admitted()
        return status

    async def handle_task_claimed(
        self,
        decoded: DecodedTaskClaimed,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        _ = verified
        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        delegated_repo = self._ctx.delegated_repo
        replay_ledger = self._ctx.replay_ledger

        outcome = await asyncio.to_thread(
            verify_requester_task_claimed,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            decoded=decoded,
            logger=agent_logger,
        )
        if outcome is not None and outcome.moved:
            agent_logger.info(
                "Delegated task moved to a new authoritative holder. "
                "event=protocol1_delegated_task_holder_moved team_id=%s task_id=%s "
                "new_holder=%s handed_over=%s",
                team_id,
                decoded.task_id,
                decoded.claimant_agent_id,
                outcome.handed_over,
            )
        # C16: Update delegation holder ONLY when team_services custody confirmed this claimant
        # as the active holder (non-None outcome with open record), taking the holder from outcome.record.
        authoritative_holder = (
            outcome.record.holder_agent_id
            if outcome is not None and outcome.record is not None and not outcome.already_closed
            else None
        )
        runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
        # C18: Deliver pending mediation answers BEFORE committing the claim replay so a
        # transient publish failure lets JetStream redelivery retry instead of losing the answer.
        if authoritative_holder and self._ctx.bridge is not None:
            from custom_agents.worker_mediation import deliver_pending_mediation_answers_for_subtask

            await deliver_pending_mediation_answers_for_subtask(
                bridge=self._ctx.bridge,
                subtask_id=decoded.task_id,
                holder_agent_id=authoritative_holder,
            )
        if (
            authoritative_holder
            and runtime_store is not None
            and hasattr(runtime_store, "commit_protocol1_replay_with_thread_changes")
        ):
            from storage.thread_record_sql import ThreadDelegationHolderUpdate, ThreadRecordChanges

            status: ReplayStatus = await asyncio.to_thread(
                runtime_store.commit_protocol1_replay_with_thread_changes,
                team_id=team_id,
                owner_agent_id=agent_id,
                replay_admission=replay_admission,
                thread_changes=ThreadRecordChanges(
                    holder_updates=(
                        ThreadDelegationHolderUpdate(
                            child_task_id=decoded.task_id,
                            holder_agent_id=authoritative_holder,
                        ),
                    )
                ),
            )
            return status
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def handle_task_handback(
        self,
        decoded: DecodedTaskHandback,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        _ = verified
        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        delegated_repo = self._ctx.delegated_repo
        replay_ledger = self._ctx.replay_ledger

        # GEN-2: Defer handbacks whose task/parent/root is pending pre-adoption custody takeover
        # BEFORE verify_requester_task_handback_details mutates delegated_repo or closes custody.
        related_ids = [decoded.task_id]
        row_hint, del_hint = await asyncio.to_thread(
            lambda: (
                team_custody_repo.get(team_id, decoded.task_id),
                delegated_repo.get(team_id, decoded.task_id) if delegated_repo is not None else None,
            )
        )
        for candidate in (
            getattr(row_hint, "parent_task_id", None),
            getattr(row_hint, "root_task_id", None),
            getattr(del_hint, "parent_task_id", None),
        ):
            if isinstance(candidate, str) and candidate and candidate not in related_ids:
                related_ids.append(candidate)
        if any(self._custody_coordinator.has_pending_pre_adoption_takeover(cid) for cid in related_ids):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # C16(3): check local stop state before redispatching and drop handbacks for stopped tasks.
        local_cancelled = await run_task_manager_op(
            agent.task_manager, agent.task_manager.is_execution_cancelled, decoded.task_id
        )
        if local_cancelled:
            agent_logger.info(
                "Dropped task.handback because this requester already stopped the task locally. "
                "event=protocol1_handback_dropped_for_stopped_task team_id=%s task_id=%s handback_id=%s",
                team_id,
                decoded.task_id,
                decoded.handback_id,
            )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        decision = await asyncio.to_thread(
            verify_requester_task_handback_details,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            decoded=decoded,
            schedule_store=agent.stores.schedule_store,
            logger=agent_logger,
        )
        if decision.should_process:
            from custom_agents._ports import PROTOCOL1_WORK_HOOKS_PORT

            parent_id = await run_task_manager_op(
                agent.task_manager, agent.task_manager.get_parent_task_id, decoded.task_id
            )
            if (
                decoded.disposition == "not_started"
                and decoded.reason == CONFIRMATION_TIMEOUT_REASON
                and parent_id is not None
            ):
                await PROTOCOL1_WORK_HOOKS_PORT.require().handle_confirmation_timeout_handback(
                    agent,
                    task_id=decoded.task_id,
                    handback_id=decoded.handback_id,
                    prior_holder_agent_id=decoded.sender_agent_id,
                    reason=decoded.reason,
                    already_requeued=decision.delegated_requeued,
                )
            else:
                await PROTOCOL1_WORK_HOOKS_PORT.require().handle_protocol1_task_handback(
                    agent,
                    decoded=decoded,
                    custody_row=decision.custody_row,
                    delegated_already_requeued=decision.delegated_requeued,
                )
        # C16: Clear delegation holder ONLY when the handback is authoritative (should_process or
        # delegated_requeued) AND only if the current holder matches the handback's sender.
        runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
        if (
            (decision.should_process or decision.delegated_requeued)
            and runtime_store is not None
            and hasattr(runtime_store, "commit_protocol1_replay_with_thread_changes")
        ):
            from storage.thread_record_sql import ThreadDelegationHolderUpdate, ThreadRecordChanges

            status: ReplayStatus = await asyncio.to_thread(
                runtime_store.commit_protocol1_replay_with_thread_changes,
                team_id=team_id,
                owner_agent_id=agent_id,
                replay_admission=replay_admission,
                thread_changes=ThreadRecordChanges(
                    holder_updates=(
                        ThreadDelegationHolderUpdate(
                            child_task_id=decoded.task_id,
                            holder_agent_id=None,
                            expected_holder_agent_id=decoded.sender_agent_id,
                        ),
                    )
                ),
            )
            return status
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def handle_task_report(
        self,
        decoded: DecodedTaskReport,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        is_lead = self._ctx.is_lead
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        delegated_repo = self._ctx.delegated_repo
        replay_ledger = self._ctx.replay_ledger
        clock = self._ctx.clock

        is_lessons_report = decoded.kind_type == "lessons" and decoded.lessons_envelope is not None
        require_lead = not is_lessons_report
        try:
            provenance = await asyncio.to_thread(
                verify_report_or_question_holder,
                team_custody_repo,
                agent.stores.schedule_store,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                require_lead_receiver=require_lead,
                logger=agent_logger,
            )
        except DeliveryRefused:
            if require_lead and not is_lead:
                raise
            from custom_agents.protocol1_late_work import handle_requester_late_work_arrival

            late_decision = await asyncio.to_thread(
                handle_requester_late_work_arrival,
                work_ledger=self._ctx.bridge._work_ledger() if self._ctx.bridge is not None else None,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                kind="task.report",
                verified=verified,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                now=clock(),
                unreachable_overdue_seconds=resolve_cutoff_waiting_settings(agent)[0],
                logger=agent_logger,
            )
            if late_decision.action == "refuse_not_holder":
                raise
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        if is_lessons_report and decoded.lessons_envelope is not None:
            handler = getattr(agent, "handle_after_action_report", None)
            lessons_content = decoded.lessons_envelope.msg_content
            if callable(handler) and isinstance(lessons_content, AfterActionReport):
                if not lessons_content.parent_task_id:
                    parent_id = await run_task_manager_op(
                        agent.task_manager, agent.task_manager.get_parent_task_id, decoded.task_id
                    )
                    if not parent_id and getattr(provenance, "parent_task_id", None):
                        parent_id = str(provenance.parent_task_id)
                    if not parent_id and delegated_repo is not None:
                        delegated_rec = await asyncio.to_thread(delegated_repo.get, team_id, decoded.task_id)
                        if delegated_rec is not None and delegated_rec.parent_task_id:
                            parent_id = delegated_rec.parent_task_id
                    if parent_id:
                        lessons_content = lessons_content.model_copy(
                            update={"parent_task_id": parent_id}
                        )
                if (
                    lessons_content.parent_task_id
                    and self._custody_coordinator.has_pending_pre_adoption_takeover(lessons_content.parent_task_id)
                ):
                    raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
                enriched_lessons_meta = derive_escalation_provenance_meta(
                    agent,
                    team_id=team_id,
                    worker_task_id=decoded.task_id,
                    provenance=provenance,
                    team_custody_repo=team_custody_repo,
                    person_resolver=self._ctx.person_resolver,
                    base_meta=decoded.lessons_envelope.msg_meta or MessageMeta(),
                )
                res = handler(
                    report=lessons_content,
                    msg_header=decoded.lessons_envelope.msg_header,
                    msg_meta=enriched_lessons_meta,
                )
                if inspect.isawaitable(res):
                    await res
            if self._ctx.bridge is not None:
                await self._ctx.bridge._apply_registry_ledger_effect(
                    "task.report",
                    verified,
                    event_id=f"task.report:{decoded.report_id}",
                    task_id=decoded.task_id,
                )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

        # worker_result escalation: admit a no-reply lead review turn carrying verified provenance.
        report_task = Task(
            task_id=decoded.report_id,
            parent_task_id=decoded.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=decoded.worker_result_text or decoded.summary,
            attachments=list(decoded.decoded_attachments or ()),
        )
        esc_ctx = ManagerEscalationContext(
            escalation_id=decoded.report_id,
            escalation_type="worker_result",
            source_task_id=decoded.task_id,
            source_schedule_id=provenance.schedule_id,
            source_agent_id=decoded.sender_agent_id,
            source_agent_name=decoded.sender_agent_id,
            source_named_agent_type=decoded.sender_agent_type,
            original_requester="worker_schedule" if provenance.schedule_id else "worker_task",
            for_person=decoded.for_person,
            notice_urgency=(
                "urgent"
                if decoded.notice_urgency == "urgent"
                else ("normal" if decoded.notice_urgency == "normal" else None)
            ),
        )
        base_meta = MessageMeta(
            from_agent_name=decoded.sender_agent_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            manager_escalation=esc_ctx,
        )
        enriched_meta = derive_escalation_provenance_meta(
            agent,
            team_id=team_id,
            worker_task_id=decoded.task_id,
            provenance=provenance,
            team_custody_repo=team_custody_repo,
            person_resolver=self._ctx.person_resolver,
            base_meta=base_meta,
        )
        report_envelope = MessageEnvelope(
            msg_content=report_task,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=decoded.sender_agent_id,
                to_routing_path=agent_id,
                response_routing_key=decoded.sender_agent_id,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=enriched_meta,
        )
        if self._ctx.bridge is not None:
            await self._ctx.bridge._apply_registry_ledger_effect(
                "task.report",
                verified,
                event_id=f"task.report:{decoded.report_id}",
                task_id=decoded.task_id,
            )
        status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
            report_envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            self._on_admitted()
        return status

    async def handle_task_progress(
        self,
        decoded: DecodedTaskProgress,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        is_lead = self._ctx.is_lead
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        delegated_repo = self._ctx.delegated_repo
        replay_ledger = self._ctx.replay_ledger

        await asyncio.to_thread(
            verify_requester_task_result_holder,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            task_id=decoded.task_id,
            sender_agent_id=decoded.sender_agent_id,
            custody_token=decoded.custody_token,
            receiver_agent_id=agent_id,
            receiver_is_lead=is_lead,
            logger=agent_logger,
        )
        if self._ctx.bridge is not None:
            await self._ctx.bridge._apply_registry_ledger_effect(
                "task.progress",
                verified,
                event_id=f"task.progress:{decoded.task_id}:{decoded.custody_token}:{decoded.sequence}",
                task_id=decoded.task_id,
            )
        agent_logger.debug(
            "Recorded protocol 1 task.progress update from authoritative holder. "
            "event=protocol1_task_progress_received team_id=%s task_id=%s sender=%s state=%s",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id,
            decoded.state,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def handle_task_account(
        self,
        decoded: DecodedTaskAccount,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        is_lead = self._ctx.is_lead
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        delegated_repo = self._ctx.delegated_repo
        replay_ledger = self._ctx.replay_ledger

        await asyncio.to_thread(
            verify_requester_task_result_holder,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            task_id=decoded.task_id,
            sender_agent_id=decoded.sender_agent_id,
            custody_token=None,
            receiver_agent_id=agent_id,
            receiver_is_lead=is_lead,
            logger=agent_logger,
        )
        if self._ctx.bridge is not None:
            await self._ctx.bridge._apply_registry_ledger_effect(
                "task.account",
                verified,
                event_id=f"task.account:{decoded.task_id}:{verified.frame.message_id}",
                task_id=decoded.task_id,
            )
        agent_logger.debug(
            "Recorded protocol 1 task.account update from authoritative holder. "
            "event=protocol1_task_account_received team_id=%s task_id=%s sender=%s",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)


__all__ = ["AgentBridgeInboundWorkHandler"]
