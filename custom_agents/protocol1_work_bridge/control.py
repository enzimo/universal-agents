"""Control, steering, cancellation, ledger-fact, and custody lifecycle handler for the agent Protocol 1 work bridge (DP3)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Optional

from custom_agents.contract_drain_state import is_contract_draining
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    DecodedLedgerFact,
    DecodedTaskSteer,
    DecodedTaskStop,
    DecodedWaitEnded,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_custody_runtime import (
    CUSTODY_MOVED_RELEASE_REASONS,
    Protocol1CustodyCoordinator,
    _reply_target_from_task_info,
)
from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
from custom_agents.protocol1_work_bridge.helpers import run_task_manager_op
from custom_agents.protocol1_work_bridge.inbound import AgentBridgeInboundWorkHandler
from custom_agents.protocol1_work_bridge.outbound import AgentBridgeOutboundCoordinator
from custom_agents.protocol1_work_bridge.setup_escalation import AgentBridgeSetupAndEscalationHandler
from custom_messages.enums import ProgressState
from custom_messages.wire.frame import VerifiedFrame
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus


class AgentBridgeControlHandler:
    """Single owner of ``Protocol1ControlCoordinator``, ``Protocol1CustodyCoordinator``, and control/custody callbacks."""

    def __init__(
        self,
        context: AgentBridgeHostContext,
        *,
        outbound: AgentBridgeOutboundCoordinator,
        on_admitted: Callable[[], None],
    ) -> None:
        self._ctx = context
        self._outbound = outbound
        self._on_admitted = on_admitted
        self._inbound: Optional[AgentBridgeInboundWorkHandler] = None
        self._setup_escalation: Optional[AgentBridgeSetupAndEscalationHandler] = None

        self.control_coordinator = Protocol1ControlCoordinator(
            agent_id=context.agent_id,
            task_lock_registry=context.shared_task_locks,
            clock=context.clock,
            logger=context.logger,
        )
        self.custody_coordinator = Protocol1CustodyCoordinator(
            agent_id=context.agent_id,
            task_manager=context.agent.task_manager,
            on_timeout_handback=outbound.send_timeout_handback,
            on_compensating_handback=outbound.send_compensating_handback,
            on_before_confirm=self.on_before_custody_confirmed,
            on_confirmed=self.on_custody_confirmed,
            on_dropped=self.on_custody_dropped,
            on_confirmed_released=self.on_confirmed_custody_released,
            is_draining=lambda: is_contract_draining(context.agent),
            is_task_stopped=self.control_coordinator.is_task_stopped,
            task_lock_registry=context.shared_task_locks,
            on_takeover_settled=self.on_takeover_settled,
            on_adopted_task_gone=self.on_adopted_task_gone,
            on_adopted_task_draining=self.on_adopted_task_draining,
            on_terminal_custody_lost=self.on_terminal_custody_lost,
            on_late_terminal_custody_confirmed=self.on_late_terminal_custody_confirmed,
            custody_row_lookup=context.lookup_custody_row,
            ack_wait_seconds=context.ack_wait_seconds,
            clock=context.clock,
            logger=context.logger,
        )

    def attach_collaborators(
        self,
        *,
        inbound: AgentBridgeInboundWorkHandler,
        setup_escalation: AgentBridgeSetupAndEscalationHandler,
    ) -> None:
        """Bind sibling bridge handlers once constructed with this handler's coordinators."""

        self._inbound = inbound
        self._setup_escalation = setup_escalation

    def _require_inbound(self) -> AgentBridgeInboundWorkHandler:
        if self._inbound is None:
            raise RuntimeError("AgentBridgeControlHandler.attach_collaborators was not called")
        return self._inbound

    def _require_setup_escalation(self) -> AgentBridgeSetupAndEscalationHandler:
        if self._setup_escalation is None:
            raise RuntimeError("AgentBridgeControlHandler.attach_collaborators was not called")
        return self._setup_escalation

    async def on_before_custody_confirmed(self, tid: str) -> bool:
        """Finalize Decision 43 pool root tasks while ``awaiting_custody`` is still True (F22 / CON-8)."""

        inbound = self._require_inbound()
        agent = self._ctx.agent
        needs_root_finalize = inbound.has_deferred_pool_root_task(tid)
        if not needs_root_finalize:
            info = await run_task_manager_op(agent.task_manager, agent.task_manager.get_task_info, tid)
            if (
                info is not None
                and not agent.task_manager.is_terminal_state(info.state)
                and info.task.parent_task_id is None
                and info.protocol1_origin != "system_work"
                and agent.stores.conversation_store is not None
            ):
                get_turn = getattr(agent.stores.conversation_store, "get_turn_by_task_id", None)
                if callable(get_turn):
                    existing = await run_task_manager_op(agent.task_manager, get_turn, tid)
                    if existing is None:
                        needs_root_finalize = True
        from custom_agents._ports import PROTOCOL1_WORK_HOOKS_PORT

        if needs_root_finalize:
            ok = await PROTOCOL1_WORK_HOOKS_PORT.require().finalize_pool_root_task(agent, tid)
            inbound.discard_deferred_pool_root_task(tid)
            if not ok:
                return False
        # FA-6: Apply deferred schedule_occurrences takeover only once custody is confirmed so
        # claim-race losers never mutate schedule_occurrences.agent_id before custody.confirmed.
        if not await PROTOCOL1_WORK_HOOKS_PORT.require().apply_confirmed_redispatch_takeover(agent, tid):
            return False
        return True

    async def on_custody_confirmed(self, tid: str) -> None:
        from custom_agents._ports import PROTOCOL1_RECOVERY_HOOKS_PORT, TASK_TERMINALIZATION_PORT

        inbound = self._require_inbound()
        agent = self._ctx.agent
        inbound.discard_deferred_pool_root_task(tid)
        finished_terminal = await TASK_TERMINALIZATION_PORT.require().finish_terminal_task_after_custody_confirmed(
            agent, tid
        )
        failed_stale = (
            False
            if finished_terminal
            else await PROTOCOL1_RECOVERY_HOOKS_PORT.require().fail_stale_after_confirm(agent, tid)
        )
        refresh = getattr(agent, "refresh_self_agent_state", None)
        if callable(refresh):
            should_exit = agent.should_exit
            await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)
        if not finished_terminal and not failed_stale:
            self._on_admitted()

    async def on_terminal_custody_lost(self, tid: str, outcome: str) -> bool:
        from custom_agents._ports import TASK_TERMINALIZATION_PORT

        return bool(
            await TASK_TERMINALIZATION_PORT.require().finish_terminal_task_without_reply(
                self._ctx.agent, tid, outcome=outcome
            )
        )

    async def on_late_terminal_custody_confirmed(
        self,
        task: Any,
        header: Any,
        meta: Any,
        reason: str,
        terminal_state: Any,
        custody_token: int,
    ) -> None:
        agent = self._ctx.agent
        if terminal_state == ProgressState.CANCELLED:
            from custom_agents._ports import TASK_FAILURE_REPLY_PORT
            from custom_agents.control_runtime import send_task_cancel_response

            await send_task_cancel_response(
                agent, task, header, meta, reason, custody_token=custody_token
            )
            self.control_coordinator.record_task_stopped(task.task_id, response_sent=True)
            await TASK_FAILURE_REPLY_PORT.require().mark_requester_notified_best_effort(
                agent,
                agent.task_manager,
                task.task_id,
                finish_archive=True,
                clear_awaiting_custody=True,
            )
            return
        if terminal_state == ProgressState.FAILED and callable(
            getattr(agent, "send_task_error_response", None)
        ):
            await agent.send_task_error_response(
                task, header, meta, reason, custody_token=custody_token
            )
            return
        reply_target, reply_id = _reply_target_from_task_info(
            SimpleNamespace(task=task, header=header, meta=meta)
        )
        if reply_target:
            await self._outbound.send_compensating_handback(task.task_id, reply_target, reply_id, custody_token)

    async def on_terminal_result_task_closed(self, tid: str, refused_message_id: Optional[str]) -> bool:
        from custom_agents._ports import TASK_TERMINALIZATION_PORT

        return bool(
            await TASK_TERMINALIZATION_PORT.require().handle_terminal_reply_task_closed(
                self._ctx.agent, tid, refused_message_id=refused_message_id
            )
        )

    async def on_confirmed_custody_released(self, tid: str, reason: str) -> None:
        agent = self._ctx.agent
        if reason in CUSTODY_MOVED_RELEASE_REASONS and agent.protocol1.custody_release is not None:
            from custom_agents.custody_loss import release_tasks

            release_tasks(agent, (tid,))

    async def on_custody_dropped(self, tid: str, reason: str) -> None:
        inbound = self._require_inbound()
        agent = self._ctx.agent
        inbound.discard_deferred_pool_root_task(tid)
        # Decision 51 / C39: Drop held outward actions on this holder's WorkLedger as soon as
        # custody moves away so at most one outward effect can occur.
        from custom_agents._ports import PENDING_REPORT_RUNTIME_PORT

        PENDING_REPORT_RUNTIME_PORT.require().drop_held_actions_for_custody_loss(agent, tid, reason=reason)
        refresh = getattr(agent, "refresh_self_agent_state", None)
        if callable(refresh):
            should_exit = agent.should_exit
            await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)

    async def on_takeover_settled(self, takeover: Any, outcome: str) -> None:
        from custom_agents._ports import PROTOCOL1_RECOVERY_HOOKS_PORT

        await PROTOCOL1_RECOVERY_HOOKS_PORT.require().on_takeover_settled(self._ctx.agent, takeover, outcome)

    async def on_adopted_task_gone(self, takeover: Any, new_custody_token: int) -> None:
        from custom_agents._ports import PROTOCOL1_RECOVERY_HOOKS_PORT

        await PROTOCOL1_RECOVERY_HOOKS_PORT.require().on_adopted_task_gone(
            self._ctx.agent, takeover, new_custody_token
        )

    async def on_adopted_task_draining(self, takeover: Any, new_custody_token: int) -> str:
        from custom_agents._ports import PROTOCOL1_RECOVERY_HOOKS_PORT

        return str(
            await PROTOCOL1_RECOVERY_HOOKS_PORT.require().on_adopted_task_draining(
                self._ctx.agent, takeover, new_custody_token
            )
        )

    async def handle_task_stop(
        self,
        decoded: DecodedTaskStop,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        setup_escalation = self._require_setup_escalation()
        # C21: Capture open inbound worker questions BEFORE handle_task_stop clears thread rows,
        # and emit question.closed(request_ended) only when this agent is an allowed sender (lead).
        open_inbound = (
            await setup_escalation.read_open_inbound_questions_for_task(decoded.task_id)
            if self._ctx.is_lead
            else []
        )
        await self.control_coordinator.handle_task_stop(
            decoded,
            verified,
            agent=self._ctx.agent,
            team_custody_repo=self._ctx.team_custody_repo,
            team_id=self._ctx.team_id,
        )
        await setup_escalation.emit_question_closed_for_rows(open_inbound, reason="request_ended")
        return await asyncio.to_thread(self._ctx.replay_ledger.record_standalone, replay_admission)

    async def handle_task_steer(
        self,
        decoded: DecodedTaskSteer,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        await self.control_coordinator.handle_task_steer(
            decoded,
            verified,
            agent=self._ctx.agent,
            team_custody_repo=self._ctx.team_custody_repo,
            team_id=self._ctx.team_id,
            blob_store=self._ctx.blob_store,
        )
        return await asyncio.to_thread(self._ctx.replay_ledger.record_standalone, replay_admission)

    async def handle_access_decision(
        self,
        decoded: DecodedAccessDecision,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        await self.control_coordinator.handle_access_decision(
            decoded,
            verified,
            agent=self._ctx.agent,
            team_id=self._ctx.team_id,
            team_custody_repo=self._ctx.team_custody_repo,
            taken_over_from_agent_id=taken_over_from_agent_id,
        )
        return await asyncio.to_thread(self._ctx.replay_ledger.record_standalone, replay_admission)

    async def handle_ledger_fact(
        self,
        decoded: DecodedLedgerFact,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        from custom_agents._ports import TASK_TERMINALIZATION_PORT

        status: ReplayStatus = await self.control_coordinator.handle_ledger_fact(
            self._ctx.agent,
            decoded=decoded,
            verified=verified,
            replay_admission=replay_admission,
            taken_over_from_agent_id=taken_over_from_agent_id,
            on_decision_ahead_root_closed=lambda root_tid: TASK_TERMINALIZATION_PORT.require().silent_complete_root_for_decision_ahead(
                self._ctx.agent,
                root_task_id=root_tid,
                now_iso=self._ctx.clock().isoformat(),
                logger=self._ctx.logger,
            ),
        )
        return status

    async def handle_wait_ended(
        self,
        decoded: DecodedWaitEnded,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        await self.control_coordinator.handle_wait_ended(
            decoded,
            verified,
            agent=self._ctx.agent,
            team_id=self._ctx.team_id,
            taken_over_from_agent_id=taken_over_from_agent_id,
        )
        return await asyncio.to_thread(self._ctx.replay_ledger.record_standalone, replay_admission)

    async def adopt_approved_takeover(
        self,
        takeover: Any,
        new_custody_token: int,
        already_ours: bool,
        send_recovered_claim: Any,
        *,
        allow_while_draining: bool = False,
    ) -> str:
        from custom_agents._ports import PROTOCOL1_RECOVERY_HOOKS_PORT

        return str(
            await PROTOCOL1_RECOVERY_HOOKS_PORT.require().adopt_approved_takeover(
                self._ctx.agent,
                source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
                task_id=str(takeover.task_id),
                from_holder_agent_id=str(takeover.from_holder_agent_id),
                custody_token=int(new_custody_token),
                already_ours=bool(already_ours),
                send_recovered_claim=send_recovered_claim,
                allow_while_draining=allow_while_draining,
            )
        )


__all__ = ["AgentBridgeControlHandler"]
