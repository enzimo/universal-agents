"""DPc lazy-delegating singleton adapters for relocated Protocol 1 control/work/recovery hooks (A2, C07, CP5)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from custom_agents._ports import (
    PROTOCOL1_ACCESS_DECISION_PORT,
    PROTOCOL1_RECOVERY_HOOKS_PORT,
    PROTOCOL1_TASK_STEERING_PORT,
    PROTOCOL1_TASK_STOP_PORT,
    PROTOCOL1_TOOL_SETUP_EXPIRY_PORT,
    PROTOCOL1_WORK_HOOKS_PORT,
)
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind


class _Protocol1TaskStopAdapter:
    """Lazy-delegating DPc adapter for ``Protocol1TaskStopPort`` (DP9s ``custom_agents.control_runtime``)."""

    def stop_task_execution(
        self,
        agent: Any,
        *,
        task_info: Any,
        reason: str,
        cascade_to_subtasks: bool,
        canonical_user_id: str | None = None,
        command_id: str | None = None,
        send_response: bool = True,
    ) -> Awaitable[dict[str, Any]]:
        from custom_agents.control_runtime import stop_task_execution

        return stop_task_execution(
            agent,
            task_info=task_info,
            reason=reason,
            cascade_to_subtasks=cascade_to_subtasks,
            canonical_user_id=canonical_user_id,
            command_id=command_id,
            send_response=send_response,
        )


class _Protocol1AccessDecisionAdapter:
    """Lazy-delegating DPc adapter for ``Protocol1AccessDecisionPort`` (DP5 ``custom_agents.access_request_runtime``)."""

    def handle_access_decision(
        self,
        agent: Any,
        *,
        decision: Any,
        pending_takeover_from_holder: str | None = None,
    ) -> Awaitable[str]:
        from custom_agents.access_request_runtime import handle_access_decision

        return handle_access_decision(
            agent,
            decision=decision,
            pending_takeover_from_holder=pending_takeover_from_holder,
        )


class _Protocol1TaskSteeringAdapter:
    """Lazy-delegating DPc adapter for ``Protocol1TaskSteeringPort`` (DP3 ``custom_agents.task_steering_runtime``)."""

    def record_guidance_history(
        self,
        agent: Any,
        task_id: str,
        steering: Any,
        *,
        applied: bool = False,
    ) -> Awaitable[bool]:
        from custom_agents.task_steering_runtime import record_guidance_history

        return record_guidance_history(agent, task_id, steering, applied=applied)

    def saved_proactive_guidance(
        self,
        task_info: Any,
        batch_exists: Callable[[str], bool] = lambda _batch_id: False,
    ) -> tuple[Mapping[str, Any], set[str]]:
        from custom_agents.task_steering_runtime import saved_proactive_guidance

        return saved_proactive_guidance(task_info, batch_exists=batch_exists)

    def mid_turn_steering_enabled(self, agent: Any) -> bool:
        from custom_agents.task_steering_runtime import mid_turn_steering_enabled

        return bool(mid_turn_steering_enabled(agent))

    def apply_person_task_steer(
        self,
        agent: Any,
        *,
        task_info: Any,
        decoded: Any,
        keep_files: Any,
    ) -> Awaitable[str]:
        from custom_agents.task_steering_runtime import apply_person_task_steer

        return apply_person_task_steer(
            agent,
            task_info=task_info,
            decoded=decoded,
            keep_files=keep_files,
        )


class _Protocol1ToolSetupExpiryAdapter:
    """Lazy-delegating DPc adapter for ``Protocol1ToolSetupExpiryPort`` (DP7a ``custom_agents.tool_setup_run_runtime``)."""

    def fail_unpublished_tool_setup_request(
        self,
        owner_agent: Any,
        expired_result: Any,
        task_id: str,
    ) -> Awaitable[None]:
        from custom_agents.tool_setup_run_runtime import advance_expired_tool_setup_run

        return advance_expired_tool_setup_run(owner_agent, expired_result, task_id)


class _Protocol1WorkHooksAdapter:
    """Lazy-delegating DPc adapter for ``Protocol1WorkHooksPort`` (DP3 work/intake/handback/host modules)."""

    def end_unpublished_delegation(
        self,
        agent: Any,
        *,
        subtask_id: str,
        parent_task_id: str,
        error: str,
    ) -> Any:
        from custom_agents.delegated_work_runtime import end_unpublished_delegation

        return end_unpublished_delegation(
            agent,
            subtask_id=subtask_id,
            parent_task_id=parent_task_id,
            error=error,
        )

    def finalize_pool_root_task(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[bool]:
        from custom_agents.task_message_runtime import finalize_confirmed_pool_root_task

        return finalize_confirmed_pool_root_task(agent, task_id)

    def handle_confirmation_timeout_handback(
        self,
        agent: Any,
        *,
        task_id: str,
        handback_id: str,
        prior_holder_agent_id: str,
        reason: str,
        already_requeued: bool = False,
    ) -> Awaitable[str]:
        from custom_agents.worker_handback_runtime import (
            handle_protocol1_confirmation_timeout_handback,
        )

        return handle_protocol1_confirmation_timeout_handback(
            agent,
            task_id=task_id,
            handback_id=handback_id,
            prior_holder_agent_id=prior_holder_agent_id,
            reason=reason,
            already_requeued=already_requeued,
        )

    def handle_protocol1_task_handback(
        self,
        agent: Any,
        *,
        decoded: Any,
        custody_row: Any = None,
        delegated_already_requeued: bool = False,
    ) -> Awaitable[bool]:
        from custom_agents.worker_handback_runtime import handle_protocol1_task_handback

        return handle_protocol1_task_handback(
            agent,
            decoded=decoded,
            custody_row=custody_row,
            delegated_already_requeued=delegated_already_requeued,
        )

    def apply_confirmed_redispatch_takeover(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[bool]:
        from custom_agents.worker_handback_runtime import apply_confirmed_redispatch_takeover

        return apply_confirmed_redispatch_takeover(agent, task_id)

    def may_take_pool_task(self, agent: Any) -> bool:
        from custom_agents.pool_intake import may_take_pool_task

        return bool(may_take_pool_task(agent))

    def report_restored_work(self, agent: Any) -> asyncio.Task[None] | None:
        from custom_agents.agent_host import report_restored_work

        return report_restored_work(agent)


class _Protocol1RecoveryHooksAdapter:
    """Lazy-delegating DPc adapter for ``Protocol1RecoveryHooksPort`` (DP4 ``custom_agents.runtime_recovery``)."""

    def fail_stale_after_confirm(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[bool]:
        from custom_agents.runtime_recovery import fail_stale_task_after_custody_confirmed

        return fail_stale_task_after_custody_confirmed(agent, task_id)

    def adopt_approved_takeover(
        self,
        agent: Any,
        *,
        source_owner_agent_id: str,
        task_id: str,
        from_holder_agent_id: str,
        custody_token: int,
        already_ours: bool = False,
        send_recovered_claim: Any = None,
        allow_while_draining: bool = False,
    ) -> Awaitable[str]:
        from custom_agents.runtime_recovery import adopt_approved_protocol1_task

        return adopt_approved_protocol1_task(
            agent,
            source_owner_agent_id=source_owner_agent_id,
            task_id=task_id,
            from_holder_agent_id=from_holder_agent_id,
            custody_token=custody_token,
            already_ours=already_ours,
            send_recovered_claim=send_recovered_claim,
            allow_while_draining=allow_while_draining,
        )

    def on_takeover_settled(
        self,
        agent: Any,
        takeover: Any,
        outcome: str,
    ) -> Awaitable[None]:
        from custom_agents.runtime_recovery import handle_takeover_settled

        return handle_takeover_settled(agent, takeover, outcome)

    def on_adopted_task_gone(
        self,
        agent: Any,
        takeover: Any,
        new_custody_token: int,
    ) -> Awaitable[None]:
        from custom_agents.runtime_recovery import handle_adopted_task_gone

        return handle_adopted_task_gone(agent, takeover, new_custody_token)

    def on_adopted_task_draining(
        self,
        agent: Any,
        takeover: Any,
        new_custody_token: int,
    ) -> Awaitable[str]:
        from custom_agents.runtime_recovery import handle_adopted_task_draining

        return handle_adopted_task_draining(agent, takeover, new_custody_token)


_PROTOCOL1_TASK_STOP_ADAPTER = _Protocol1TaskStopAdapter()
_PROTOCOL1_ACCESS_DECISION_ADAPTER = _Protocol1AccessDecisionAdapter()
_PROTOCOL1_TASK_STEERING_ADAPTER = _Protocol1TaskSteeringAdapter()
_PROTOCOL1_TOOL_SETUP_EXPIRY_ADAPTER = _Protocol1ToolSetupExpiryAdapter()
_PROTOCOL1_WORK_HOOKS_ADAPTER = _Protocol1WorkHooksAdapter()
_PROTOCOL1_RECOVERY_HOOKS_ADAPTER = _Protocol1RecoveryHooksAdapter()

_PROTOCOL1_HOOK_BINDINGS: tuple[tuple[PortSlot[Any], Any], ...] = (
    (PROTOCOL1_TASK_STOP_PORT, _PROTOCOL1_TASK_STOP_ADAPTER),
    (PROTOCOL1_ACCESS_DECISION_PORT, _PROTOCOL1_ACCESS_DECISION_ADAPTER),
    (PROTOCOL1_TASK_STEERING_PORT, _PROTOCOL1_TASK_STEERING_ADAPTER),
    (PROTOCOL1_TOOL_SETUP_EXPIRY_PORT, _PROTOCOL1_TOOL_SETUP_EXPIRY_ADAPTER),
    (PROTOCOL1_WORK_HOOKS_PORT, _PROTOCOL1_WORK_HOOKS_ADAPTER),
    (PROTOCOL1_RECOVERY_HOOKS_PORT, _PROTOCOL1_RECOVERY_HOOKS_ADAPTER),
)

PROTOCOL1_HOOK_PORT_SLOTS: tuple[PortSlot[Any], ...] = tuple(
    slot for slot, _ in _PROTOCOL1_HOOK_BINDINGS
)


def wire_protocol1_hook_ports(kind: ProcessKind | None = None) -> None:
    """Bind relocated Protocol 1 hook PortSlots required for ``kind`` (A2, C07, CP5)."""
    for slot, adapter in _PROTOCOL1_HOOK_BINDINGS:
        if kind is None or kind in slot.required_for:
            slot.bind(adapter)


__all__ = [
    "PROTOCOL1_HOOK_PORT_SLOTS",
    "wire_protocol1_hook_ports",
]
