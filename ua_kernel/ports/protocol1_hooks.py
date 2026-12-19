"""Single-DP cross-layer Protocols relocating Protocol 1 control/work/recovery hooks out of globals (A2, C07, CP5)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol


class Protocol1TaskStopPort(Protocol):
    """Port implemented by ``custom_agents.control_runtime`` (DP9s) for ``task.stop`` execution."""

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
    ) -> Awaitable[dict[str, Any]]: ...


class Protocol1AccessDecisionPort(Protocol):
    """Port implemented by ``custom_agents.access_request_runtime`` (DP5) for ``access.decision`` frames."""

    def handle_access_decision(
        self,
        agent: Any,
        *,
        decision: Any,
        pending_takeover_from_holder: str | None = None,
    ) -> Awaitable[str]: ...


class Protocol1TaskSteeringPort(Protocol):
    """Port implemented by ``custom_agents.task_steering_runtime`` (DP3) for ``task.steer`` frames."""

    def record_guidance_history(
        self,
        agent: Any,
        task_id: str,
        steering: Any,
        *,
        applied: bool = False,
    ) -> Awaitable[bool]: ...

    def saved_proactive_guidance(
        self,
        task_info: Any,
        batch_exists: Callable[[str], bool] = ...,
    ) -> tuple[Mapping[str, Any], set[str]]: ...

    def mid_turn_steering_enabled(self, agent: Any) -> bool: ...

    def apply_person_task_steer(
        self,
        agent: Any,
        *,
        task_info: Any,
        decoded: Any,
        keep_files: Any,
    ) -> Awaitable[str]: ...


class Protocol1ToolSetupExpiryPort(Protocol):
    """Port implemented by ``custom_agents.tool_setup_run_runtime`` (DP7a) for expired ``tool.setup.request`` outbox entries."""

    def fail_unpublished_tool_setup_request(
        self,
        owner_agent: Any,
        expired_result: Any,
        task_id: str,
    ) -> Awaitable[None]: ...


class Protocol1WorkHooksPort(Protocol):
    """Port implemented by DP3 work/intake/handback/host modules for ``protocol1_work`` and ``runtime_recovery``."""

    def end_unpublished_delegation(
        self,
        agent: Any,
        *,
        subtask_id: str,
        parent_task_id: str,
        error: str,
    ) -> Any: ...

    def finalize_pool_root_task(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[bool]: ...

    def handle_confirmation_timeout_handback(
        self,
        agent: Any,
        *,
        task_id: str,
        handback_id: str,
        prior_holder_agent_id: str,
        reason: str,
        already_requeued: bool = False,
    ) -> Awaitable[str]: ...

    def handle_protocol1_task_handback(
        self,
        agent: Any,
        *,
        decoded: Any,
        custody_row: Any = None,
        delegated_already_requeued: bool = False,
    ) -> Awaitable[bool]: ...

    def apply_confirmed_redispatch_takeover(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[bool]: ...

    def may_take_pool_task(self, agent: Any) -> bool: ...

    def report_restored_work(self, agent: Any) -> asyncio.Task[None] | None: ...


class Protocol1RecoveryHooksPort(Protocol):
    """Port implemented by ``custom_agents.runtime_recovery`` (DP4) for custody confirmation and takeover hooks."""

    def fail_stale_after_confirm(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[bool]: ...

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
    ) -> Awaitable[str]: ...

    def on_takeover_settled(
        self,
        agent: Any,
        takeover: Any,
        outcome: str,
    ) -> Awaitable[None]: ...

    def on_adopted_task_gone(
        self,
        agent: Any,
        takeover: Any,
        new_custody_token: int,
    ) -> Awaitable[None]: ...

    def on_adopted_task_draining(
        self,
        agent: Any,
        takeover: Any,
        new_custody_token: int,
    ) -> Awaitable[str]: ...


__all__ = [
    "Protocol1AccessDecisionPort",
    "Protocol1RecoveryHooksPort",
    "Protocol1TaskSteeringPort",
    "Protocol1TaskStopPort",
    "Protocol1ToolSetupExpiryPort",
    "Protocol1WorkHooksPort",
]
