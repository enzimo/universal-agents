"""Host environment, repository, lock, and read-only blob context for the agent Protocol 1 work bridge (DP3)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, Optional

from custom_agents.agent_requests import agent_blob_store, blob_store_for_host, process_host, team_view
from custom_agents.contract_drain_state import is_contract_draining
from custom_agents.protocol1_custody_runtime import PerTaskLockRegistry
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_transport.protocol1.identity import HostIdentity
from protocol1_durable.durable_outbox import jetstream_for_host
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from storage.team_custody_repository import TeamCustodyRepository

_LOGGER = logging.getLogger(__name__)


def _load_configured_allowed_topologies(
    agent: Any,
    *,
    agent_id: str,
    logger: logging.Logger,
) -> tuple[str, ...]:
    """Load ``agent.allowed_topologies`` once at bridge build time with clear warning fallback (C19)."""

    configured: tuple[str, ...] = ("hub_and_spoke",)
    config_path = getattr(agent, "instance_config_path", None)
    if not config_path:
        return configured
    try:
        cfg = GatewayInstanceConfig.load_for_process(config_path)
        raw_topos = getattr(getattr(cfg, "agent", None), "allowed_topologies", None)
        if raw_topos:
            parsed = tuple(dict.fromkeys(str(t).strip() for t in raw_topos if str(t).strip()))
            if parsed:
                return parsed
    except Exception as exc:  # noqa: BLE001 - preserve broad catch from build_agent_protocol1_work_bridge (C05)
        logger.warning(
            "Could not load agent.allowed_topologies from instance config; falling back to ['hub_and_spoke'] (C19). "
            "event=protocol1_allowed_topologies_config_fallback agent_id=%s config_path=%s error=%s",
            agent_id,
            config_path,
            exc,
        )
    return configured


class AgentBridgeHostContext:
    """Single owner of shared host environment, repositories, locks, read-only blob store, and bridge reference."""

    def __init__(
        self,
        *,
        agent: Any,
        host: Any,
        clock: Callable[[], datetime],
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.agent = agent
        self.host = host
        self.team_id: str = str(getattr(agent, "team_id", "") or host.team)
        self.agent_id: str = str(agent.id)
        self.is_lead: bool = bool(getattr(agent, "is_team_lead", False))
        self.storage_settings: Any = agent.task_manager.storage_settings
        self.access_repo = AccessRepository(self.storage_settings)
        self.team_custody_repo = TeamCustodyRepository(self.storage_settings)
        self.delegated_repo = DelegatedTaskRepository(self.storage_settings)
        # F8 (FA-2 / DI-3): Team leads share durable role scope lead:<team> across restarts/drains.
        self.replay_scope: str = (
            f"lead:{self.team_id}" if self.is_lead else f"agent:{self.team_id}:{self.agent_id}"
        )
        self.replay_ledger = Protocol1ReplayLedger(self.storage_settings, receiver_scope=self.replay_scope)
        self.runtime_name: str = (
            str(getattr(getattr(host, "profile", None), "runtime", "") or "").strip() or self.agent_id
        )
        self.outbox_scope: str = f"host:{self.team_id}:{self.runtime_name}"
        self.logger: logging.Logger = logger or getattr(agent, "logger", None) or _LOGGER
        self.clock = clock
        self.shared_task_locks = PerTaskLockRegistry()
        self.ack_wait_seconds: float = float(
            getattr(getattr(agent, "team_comms", None), "nats_ack_wait_seconds", 60.0) or 60.0
        )

        resolved_blob_store = blob_store_for_host(host, team=self.team_id)
        if resolved_blob_store is None:
            resolved_blob_store = agent_blob_store(agent)
        self._blob_store: Optional[Any] = resolved_blob_store

        self.configured_allowed_topologies: tuple[str, ...] = _load_configured_allowed_topologies(
            agent,
            agent_id=self.agent_id,
            logger=self.logger,
        )

        worker_pool_type: Optional[str] = None
        pool_ready_fn: Optional[Callable[[], bool]] = None
        if not self.is_lead:
            raw_pool_type = str(getattr(agent, "named_agent_type", "") or "").strip()
            if raw_pool_type:
                worker_pool_type = raw_pool_type
                pool_ready_fn = self._pool_ready
        self.worker_pool_type: Optional[str] = worker_pool_type
        self.pool_ready_fn: Optional[Callable[[], bool]] = pool_ready_fn

        self._bridge: Optional[Any] = None

    @property
    def blob_store(self) -> Optional[Any]:
        """Read-only blob store handle resolved for this agent's host or fallback."""

        return self._blob_store

    @property
    def bridge(self) -> Optional[Any]:
        """Attached ``AgentProtocol1WorkBridge`` instance once constructed by the factory."""

        return self._bridge

    def attach_bridge(self, bridge: Any) -> None:
        """Bind the constructed ``AgentProtocol1WorkBridge`` once (replaces ``bridge_holder`` list)."""

        self._bridge = bridge

    def _pool_ready(self) -> bool:
        if is_contract_draining(self.agent):
            return False
        from custom_agents._ports import PROTOCOL1_WORK_HOOKS_PORT

        return bool(PROTOCOL1_WORK_HOOKS_PORT.require().may_take_pool_task(self.agent))

    def identity_provider(self) -> HostIdentity:
        """Return the joined ``HostIdentity`` from the underlying message host."""

        msg_host = getattr(self.host, "host", None)
        if msg_host is None or (hasattr(msg_host, "live") and msg_host.live is None):
            raise RuntimeError(f"Agent process host {self.host.profile.runtime!r} has not joined yet.")
        identity = getattr(msg_host, "identity", None)
        if not isinstance(identity, HostIdentity):
            raise RuntimeError(f"Agent process host {self.host.profile.runtime!r} has not joined yet.")
        return identity

    def js_provider(self) -> Any:
        """Return the JetStream handle for the joined host, or ``None`` if disconnected."""

        msg_host = getattr(self.host, "host", None)
        if msg_host is None or getattr(msg_host, "nc", None) is None:
            return None
        return jetstream_for_host(msg_host)

    def person_resolver(self, person_ref: str) -> Optional[str]:
        """Resolve a team-scoped ``person_ref`` to its canonical ``person_id``."""

        person = self.access_repo.team_person_by_ref(self.team_id, person_ref)
        return person.person_id if person is not None else None

    def lookup_custody_row(self, task_id: str) -> Optional[Any]:
        """Read the authoritative custody row for ``task_id`` from ``TeamCustodyRepository``."""

        return self.team_custody_repo.get(self.team_id, task_id)

    def lookup_live_agent(self, target_id: Optional[str]) -> Any:
        """Look up a live hosted agent by ``target_id`` (falling back to lead or self)."""

        hosted_map = getattr(self.host, "agents", None)
        if isinstance(hosted_map, Mapping):
            if target_id and target_id in hosted_map:
                return getattr(hosted_map[target_id], "agent", None)
            for item in hosted_map.values():
                candidate = getattr(item, "agent", None)
                if getattr(candidate, "is_team_lead", False):
                    return candidate
            return None
        return self.agent

    def resolve_allowed_topologies(self) -> Sequence[str]:
        """Resolve live allowed team topologies from ``UA1_TEAM_VIEW`` or configured defaults."""

        reader = getattr(self.host, "team_view_reader", None)
        if reader is None and self._bridge is not None:
            getter = getattr(self._bridge, "current_team_view_reader", None)
            if callable(getter):
                reader = getter()
        if reader is None:
            active_host = process_host()
            reader = getattr(active_host, "team_view_reader", None) if active_host is not None else None
        if reader is not None:
            snap = reader.snapshot()
            topo_entry = getattr(snap, "topologies", None)
            if topo_entry is not None and getattr(topo_entry, "allowed", None):
                return tuple(topo_entry.allowed)
        return self.configured_allowed_topologies

    def resolve_team_view_reader(self) -> Any:
        """Return the process-global team view reader."""

        return team_view()

    def resolve_team_lead_id(self) -> Optional[str]:
        """Resolve the current team lead agent ID from known agents or live host roster."""

        known = getattr(getattr(self.agent, "known_agents", None), "agent_map", None)
        if isinstance(known, Mapping):
            for candidate_id, entry in sorted(known.items()):
                if (
                    getattr(entry, "is_team_lead", False)
                    or getattr(entry, "named_agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE
                ):
                    cleaned = str(candidate_id).strip()
                    if cleaned:
                        return cleaned
        team_agents = getattr(self.host, "team_agents", None)
        if team_agents is not None and hasattr(team_agents, "live"):
            try:
                for item_id, item in sorted(team_agents.live().items()):
                    if (
                        getattr(item, "is_lead", False)
                        or getattr(item, "agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE
                    ):
                        cleaned = str(item_id).strip()
                        if cleaned:
                            return cleaned
            except Exception as exc:  # noqa: BLE001 - preserve broad catch from build_agent_protocol1_work_bridge (C05)
                _LOGGER.warning(
                    "[%s] Failed to read live team agents while resolving team lead id. "
                    "event=protocol1_team_lead_id_lookup_failed source=team_agents error=%s",
                    self.agent_id,
                    exc,
                )
        return None


__all__ = ["AgentBridgeHostContext"]
