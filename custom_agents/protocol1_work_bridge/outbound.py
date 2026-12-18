"""Outbound attachment loading, handback/custody/access sends, and outbox expiry routing (DP3)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Optional

from custom_agents.agent_requests import ask_team
from custom_agents.protocol1_custody_runtime import CONFIRMATION_TIMEOUT_REASON
from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.protocol1_durable_repository import DurableOutboxEntry


class AgentBridgeOutboundCoordinator:
    """Single owner of the bridge's outbox handle, attachment loader, and outbound team/handback senders."""

    def __init__(
        self,
        context: AgentBridgeHostContext,
        *,
        expired_handler: Callable[..., Awaitable[None]],
    ) -> None:
        self._ctx = context
        self._expired_handler = expired_handler
        self._outbox: Optional[Protocol1DurableOutbox] = None
        self.shared_host_outbox: Optional[Protocol1DurableOutbox] = None
        self.owns_drainer: bool = True

        ensure_work_outbox = getattr(context.host, "ensure_work_outbox", None)
        if callable(ensure_work_outbox):
            shared = ensure_work_outbox(context.storage_settings, on_expired=self.on_expired)
            self.shared_host_outbox = shared
            self.owns_drainer = False
            if shared is not None:
                self._outbox = shared

    @property
    def outbox(self) -> Optional[Protocol1DurableOutbox]:
        """Current durable outbox handle (shared host outbox or attached bridge outbox)."""

        return self._outbox

    def attach_outbox(self, outbox: Protocol1DurableOutbox) -> None:
        """Bind the bridge's own outbox when the host did not supply a shared outbox."""

        if self._outbox is None:
            self._outbox = outbox

    def load_outgoing_attachment(
        self,
        item: UserNotificationAttachment,
        person_id: Optional[str],
    ) -> tuple[bytes, str, str, str]:
        """Read outgoing attachment bytes via ``GATEWAY_ATTACHMENT_READER_PORT``."""

        from custom_agents._ports import GATEWAY_ATTACHMENT_READER_PORT

        config_path = getattr(self._ctx.agent, "instance_config_path", None)
        if not config_path:
            raise RuntimeError(
                "Cannot load outgoing attachment bytes without instance_config_path on this agent."
            )
        config = GatewayInstanceConfig.load_for_process(config_path)
        return GATEWAY_ATTACHMENT_READER_PORT.require().read_outgoing_attachment_bytes(
            item,
            config=config,
            person_id=person_id,
        )

    async def send_timeout_handback(self, tid: str, r_target: str, r_id: str) -> None:
        """Emit an unconfirmed confirmation-timeout ``task.handback`` through the attached bridge."""

        bridge = self._ctx.bridge
        if bridge is not None:
            await bridge.send_task_handback(
                task_id=tid,
                disposition="not_started",
                reason=CONFIRMATION_TIMEOUT_REASON,
                reply_target=r_target,
                reply_id=r_id,
                launch_id=getattr(self._ctx.agent.protocol1.worker_launch, "launch_id", None),
            )

    async def send_compensating_handback(
        self,
        tid: str,
        r_target: str,
        r_id: str,
        token: int,
    ) -> None:
        """Emit a token-bearing compensating ``task.handback`` through the attached bridge."""

        bridge = self._ctx.bridge
        if bridge is not None:
            await bridge.send_task_handback(
                task_id=tid,
                disposition="not_started",
                reason=CONFIRMATION_TIMEOUT_REASON,
                reply_target=r_target,
                reply_id=r_id,
                custody_token=token,
                launch_id=getattr(self._ctx.agent.protocol1.worker_launch, "launch_id", None),
            )

    async def send_custody_decide_body(
        self,
        body: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        """Send a signed ``custody.decide`` request to team services via host or fallback."""

        host_ask_team = getattr(self._ctx.host, "ask_team", None)
        if callable(host_ask_team):
            return dict(
                await host_ask_team(
                    "custody.decide",
                    body,
                    sender_agent=self._ctx.agent_id,
                    timeout=timeout,
                )
            )
        inner_host = getattr(self._ctx.host, "host", None)
        inner_ask_team = getattr(inner_host, "ask_team", None)
        if callable(inner_ask_team):
            return dict(
                await inner_ask_team(
                    "custody.decide",
                    body,
                    sender_agent=self._ctx.agent_id,
                    timeout=timeout,
                )
            )
        return dict(await ask_team(self._ctx.agent, "custody.decide", body, timeout=timeout))

    async def send_access_withdraw_body(
        self,
        body: dict[str, Any],
        authority: Optional[Mapping[str, Any]],
        timeout: float,
    ) -> dict[str, Any]:
        """Send a signed ``access.withdraw`` request to team services via host or fallback."""

        host_ask_team = getattr(self._ctx.host, "ask_team", None)
        if callable(host_ask_team):
            return dict(
                await host_ask_team(
                    "access.withdraw",
                    body,
                    sender_agent=self._ctx.agent_id,
                    authority=authority,
                    timeout=timeout,
                )
            )
        inner_host = getattr(self._ctx.host, "host", None)
        inner_ask_team = getattr(inner_host, "ask_team", None)
        if callable(inner_ask_team):
            return dict(
                await inner_ask_team(
                    "access.withdraw",
                    body,
                    sender_agent=self._ctx.agent_id,
                    authority=authority,
                    timeout=timeout,
                )
            )
        return dict(
            await ask_team(
                self._ctx.agent,
                "access.withdraw",
                body,
                authority=authority,
                timeout=timeout,
            )
        )

    async def on_expired(self, entry: DurableOutboxEntry) -> None:
        """Delegate an expired outbox entry to the injected ``handle_agent_outbox_expired`` handler."""

        await self._expired_handler(
            entry,
            team_id=self._ctx.team_id,
            outbox_provider=lambda: self._outbox,
            agent_lookup=self._ctx.lookup_live_agent,
            logger=self._ctx.logger,
        )


__all__ = ["AgentBridgeOutboundCoordinator"]
