"""Persisted stable ``agent_id`` management for configured agents (11A.6, B7).

Configured agents (TeamLead and configured startup workers) persist a stable
``agent_id`` in host storage (``agent_stable_identities`` in
``storage.runtime_state_repository``) within an owned partition so restarts keep
the exact same ``agent_id`` while ``team_services.sessions`` mints a fresh
``session_id`` on every launch.

Remaining takeover paths and why they stay (C10):
- **One-time upgrade:** existing instances upgrading from random per-launch IDs
  have no persisted stable identity row yet. When a prior persisted snapshot
  owner ID is contract-valid and already falls in an owned usable partition, it
  is seeded once; otherwise a new stable ID is persisted once and legacy
  gone-lead / same-role recovery adopts the last random ID's work.
- **Partition-loss reassignment (C01):** if another live host takes ``owned``
  ownership of a persisted ID's partition while this host was away, this module
  atomically retires the old identity row, stores a newly drawn ID in an owned
  usable partition, and records the old ID in ``_recovered_previous_agent_ids``
  so saved work and inbox drains transfer through the existing takeover path.
  Transient states (owned by this host awaiting credential renewal, unowned, or
  ``released``) never trigger reassignment: the host waits boundedly and keeps
  the persisted ID so ``sessions.open`` retries cleanly.
- **Ephemeral workers and retired configured slots:** dynamically launched pool,
  scheduled, and replacement workers (``_worker_launch is not None``) keep
  launch-time IDs, and configured slots removed from config are retired at
  startup so ``orphaned_work_takeover`` replaces permanently retired/gone agents.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Optional

from custom_messages.wire.partitions import OWNED, agent_partition
from custom_transport.protocol1.host_partitions import AGENT_ID_PATTERN
from storage.runtime_state_repository import (
    STABLE_IDENTITY_ACTIVE,
    StableAgentIdentityRow,
)

_LOGGER = logging.getLogger(__name__)
ROLE_LEAD = "lead"
ROLE_WORKER = "worker"
_DEFAULT_POLL_INTERVAL_SECONDS = 0.05
_NOT_IN_TOKEN = re.compile(r"[^A-Za-z0-9_-]")


def agent_host_runtime(label: str) -> str:
    """A startup agent process's host id, from its label (``Type`` or ``Type#<n>``): ``agent-Type-<hash>``."""

    # Labels use '#' for replicas; replacing it with '-' collided with real type names.
    digest = hashlib.sha256(label.encode()).hexdigest()[:16]
    readable = _NOT_IN_TOKEN.sub("_", label)[:40]
    return f"agent-{readable}-{digest}"


@dataclass(frozen=True)
class StableAgentIdResolution:
    """Outcome of resolving or persisting a configured agent's stable ``agent_id``."""

    agent_id: str
    identity_slot: str
    role: str
    action: str  # "reused" | "assigned" | "reassigned" | "kept_pending_partition"
    previous_agent_id: Optional[str] = None
    partition: Optional[int] = None


def lead_identity_slot(host_runtime: str) -> str:
    """Canonical stable-identity slot for a team's configured lead."""

    return f"{ROLE_LEAD}:{host_runtime}"


def worker_identity_slot(host_runtime: str, agent_type: str) -> str:
    """Canonical stable-identity slot for one configured startup worker."""

    return f"{ROLE_WORKER}:{host_runtime}:{agent_type}"


def stable_identity_slot(
    agent: Any,
    *,
    host_runtime: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Return ``(identity_slot, role)`` for a configured agent, or ``None`` if ephemeral/pinned."""

    if "id" in getattr(agent, "model_fields_set", set()):
        return None
    if getattr(agent, "_worker_launch", None) is not None:
        return None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_type = str(getattr(agent, "named_agent_type", "") or "").strip()
    if not team_id or not agent_type:
        return None
    runtime = str(host_runtime or "").strip()
    if getattr(agent, "is_team_lead", False):
        return lead_identity_slot(runtime or "team-lead"), ROLE_LEAD
    if not runtime:
        return None
    return worker_identity_slot(runtime, agent_type), ROLE_WORKER


def _runtime_state_store(agent: Any) -> Any:
    tm = getattr(agent, "task_manager", None)
    return getattr(tm, "runtime_state_store", None) if tm is not None else None


def _is_valid_agent_id(candidate: str) -> bool:
    return bool(candidate) and bool(AGENT_ID_PATTERN.fullmatch(candidate))


def _record_previous_agent_id(agent: Any, old_agent_id: str) -> None:
    if not old_agent_id:
        return
    existing = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    if old_agent_id not in existing:
        agent._recovered_previous_agent_ids = (*existing, old_agent_id)


def _partition_status(
    tracker: Any,
    partition: int,
    host_runtime: str,
) -> tuple[str, Optional[str]]:
    """Classify ``partition`` as ``usable``, ``lost`` (owned by another live host), or ``pending`` (C01)."""

    if partition in tracker.usable_partitions:
        return "usable", host_runtime
    get_record = getattr(tracker, "partition_record", None)
    record = get_record(partition) if callable(get_record) else None
    if record is not None and record.state == OWNED and record.host != host_runtime:
        return "lost", str(record.host)
    return "pending", None if record is None else str(record.host)


def _known_team_agent_ids(store: Any, team_id: str) -> set[str]:
    list_fn = getattr(store, "list_stable_agent_identities", None)
    if not callable(list_fn):
        return set()
    return {row.agent_id for row in list_fn(team_id=team_id)}


def _seed_prior_agent_id_for_upgrade(
    store: Any,
    *,
    team_id: str,
    named_agent_type: str,
    usable: Collection[int],
    partition_count: int,
    used_ids: set[str],
) -> Optional[str]:
    """Reuse a unique prior runtime owner ID during one-time upgrade when valid in an owned partition (C10)."""

    peek_fn = getattr(store, "peek_task_runtime_by_role", None)
    if not callable(peek_fn):
        return None
    try:
        rows = peek_fn(team_id, named_agent_type)
    except Exception:
        return None
    candidates: list[str] = []
    for row in rows or ():
        owner_id = str(getattr(row, "owner_agent_id", "") or "").strip()
        if not _is_valid_agent_id(owner_id) or owner_id in used_ids:
            continue
        if usable and agent_partition(team_id, owner_id, partition_count) not in usable:
            continue
        if owner_id not in candidates:
            candidates.append(owner_id)
    return candidates[0] if len(candidates) == 1 else None


def _draw_unused_agent_id(host: Any, *, exclude_ids: set[str]) -> str:
    tracker = getattr(host, "partitions", None)
    draw_fn = getattr(host, "draw_agent_id", None)
    if callable(draw_fn):
        for _ in range(32):
            candidate = str(draw_fn(prefix="agent"))
            if candidate not in exclude_ids:
                return candidate
    if tracker is not None and callable(getattr(tracker, "draw_agent_id", None)):
        return str(tracker.draw_agent_id(prefix="agent", exclude_ids=exclude_ids))
    raise RuntimeError("No partition-capable agent ID drawer is available on host.")


def lookup_persisted_stable_agent_id(
    *,
    store: Any,
    team_id: str,
    host_runtime: str,
    named_agent_type: str,
    is_team_lead: bool,
    usable_partitions: Optional[Collection[int]] = None,
    partition_count: Optional[int] = None,
) -> Optional[str]:
    """Synchronously read an existing active stable ``agent_id`` if valid in ``usable_partitions``."""

    if store is None or not team_id or not named_agent_type:
        return None
    slot = (
        lead_identity_slot(host_runtime or "team-lead")
        if is_team_lead
        else (worker_identity_slot(host_runtime, named_agent_type) if host_runtime else None)
    )
    if not slot:
        return None
    get_fn = getattr(store, "get_stable_agent_identity", None)
    if not callable(get_fn):
        return None
    row: Optional[StableAgentIdentityRow] = get_fn(team_id=team_id, identity_slot=slot)
    if row is None or row.status != STABLE_IDENTITY_ACTIVE:
        return None
    if usable_partitions is not None and partition_count is not None:
        if agent_partition(team_id, row.agent_id, partition_count) not in usable_partitions:
            return None
    return row.agent_id


async def _wait_for_persisted_partition(
    tracker: Any,
    *,
    partition: int,
    host_runtime: str,
    timeout: float,
    poll_interval: float,
) -> tuple[str, Optional[str]]:
    """Bounded wait while a persisted ID's partition is pending (owned-not-yet-usable, unowned, or released)."""

    deadline = time.monotonic() + max(0.0, float(timeout))
    status, owner = _partition_status(tracker, partition, host_runtime)
    while status == "pending" and time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        await asyncio.sleep(min(poll_interval, max(0.005, remaining)))
        status, owner = _partition_status(tracker, partition, host_runtime)
    return status, owner


async def resolve_stable_agent_id(
    agent: Any,
    host: Any,
    *,
    wait_timeout: Optional[float] = None,
    poll_interval: float = _DEFAULT_POLL_INTERVAL_SECONDS,
    logger: logging.Logger = _LOGGER,
) -> Optional[StableAgentIdResolution]:
    """Resolve, persist once, or safely reassign a configured agent's stable ``agent_id`` (11A.6, C01, C10)."""

    host_runtime = str(getattr(getattr(host, "profile", None), "runtime", "") or "").strip()
    slot_info = stable_identity_slot(agent, host_runtime=host_runtime)
    if slot_info is None:
        return None
    identity_slot, role = slot_info
    store = _runtime_state_store(agent)
    if store is None:
        return None
    team_id = str(getattr(agent, "team_id", "") or host.team)
    agent_type = str(getattr(agent, "named_agent_type", "") or "")
    tracker = getattr(host, "partitions", None)
    existing: Optional[StableAgentIdentityRow] = await asyncio.to_thread(
        store.get_stable_agent_identity,
        team_id=team_id,
        identity_slot=identity_slot,
    )

    if existing is not None:
        if tracker is None:
            return StableAgentIdResolution(
                agent_id=existing.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="reused",
            )
        count = int(tracker.partition_count_snapshot)
        part = agent_partition(team_id, existing.agent_id, count)
        status, owner_host = _partition_status(tracker, part, host_runtime)
        if status == "pending":
            effective_wait = (
                float(getattr(host, "partition_wait_seconds", 10.0))
                if wait_timeout is None
                else float(wait_timeout)
            )
            logger.info(
                "Persisted stable agent ID's partition is not usable yet; waiting before deciding. "
                "event=stable_agent_id_waiting_partition team=%s slot=%s agent_id=%s partition=%d "
                "owner_host=%s wait_seconds=%.2f",
                team_id,
                identity_slot,
                existing.agent_id,
                part,
                owner_host or "-",
                effective_wait,
            )
            status, owner_host = await _wait_for_persisted_partition(
                tracker,
                partition=part,
                host_runtime=host_runtime,
                timeout=effective_wait,
                poll_interval=poll_interval,
            )
        if status == "usable":
            return StableAgentIdResolution(
                agent_id=existing.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="reused",
                partition=part,
            )
        if status == "lost" and tracker.usable_partitions:
            used_ids = await asyncio.to_thread(_known_team_agent_ids, store, team_id)
            used_ids.add(existing.agent_id)
            new_agent_id = _draw_unused_agent_id(host, exclude_ids=used_ids)
            new_part = agent_partition(team_id, new_agent_id, count)
            now_iso = datetime.now(timezone.utc).isoformat()
            retired_row, new_row = await asyncio.to_thread(
                store.reassign_stable_agent_identity,
                team_id=team_id,
                identity_slot=identity_slot,
                host_runtime=host_runtime,
                named_agent_type=agent_type,
                role=role,
                new_agent_id=new_agent_id,
                now=now_iso,
            )
            old_id = retired_row.agent_id if retired_row is not None else existing.agent_id
            _record_previous_agent_id(agent, old_id)
            logger.warning(
                "Persisted stable agent ID's partition is owned by another live host; retired old ID and assigned new ID. "
                "event=stable_agent_id_reassigned team=%s slot=%s old_agent_id=%s new_agent_id=%s "
                "old_partition=%d new_partition=%d new_owner_host=%s",
                team_id,
                identity_slot,
                old_id,
                new_row.agent_id,
                part,
                new_part,
                owner_host or "-",
            )
            return StableAgentIdResolution(
                agent_id=new_row.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="reassigned",
                previous_agent_id=old_id,
                partition=new_part,
            )
        logger.warning(
            "Keeping persisted stable agent ID while its partition remains pending; sessions.open will retry. "
            "event=stable_agent_id_kept_pending_partition team=%s slot=%s agent_id=%s partition=%d owner_host=%s",
            team_id,
            identity_slot,
            existing.agent_id,
            part,
            owner_host or "-",
        )
        return StableAgentIdResolution(
            agent_id=existing.agent_id,
            identity_slot=identity_slot,
            role=role,
            action="kept_pending_partition",
            partition=part,
        )

    # First-time (one-time) stable ID assignment for new or upgrading instances.
    used_ids = await asyncio.to_thread(_known_team_agent_ids, store, team_id)
    usable = frozenset(tracker.usable_partitions) if tracker is not None else frozenset()
    count = int(tracker.partition_count_snapshot) if tracker is not None else 0
    seeded = (
        await asyncio.to_thread(
            _seed_prior_agent_id_for_upgrade,
            store,
            team_id=team_id,
            named_agent_type=agent_type,
            usable=usable,
            partition_count=count,
            used_ids=used_ids,
        )
        if tracker is not None and usable
        else None
    )
    current_id = str(getattr(agent, "id", "") or "").strip()
    if seeded is not None:
        candidate = seeded
    elif (
        _is_valid_agent_id(current_id)
        and current_id not in used_ids
        and (not usable or agent_partition(team_id, current_id, count) in usable)
    ):
        candidate = current_id
    elif tracker is not None and usable:
        candidate = _draw_unused_agent_id(host, exclude_ids=used_ids)
    else:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    saved: StableAgentIdentityRow = await asyncio.to_thread(
        store.claim_or_get_stable_agent_identity,
        team_id=team_id,
        identity_slot=identity_slot,
        host_runtime=host_runtime,
        named_agent_type=agent_type,
        role=role,
        candidate_agent_id=candidate,
        now=now_iso,
    )
    part_out = agent_partition(team_id, saved.agent_id, count) if tracker is not None and count > 0 else None
    action = "assigned" if saved.agent_id == candidate else "reused"
    logger.info(
        "Resolved configured agent stable ID. event=stable_agent_id_%s team=%s slot=%s "
        "agent_id=%s partition=%s seeded_from_upgrade=%s",
        action,
        team_id,
        identity_slot,
        saved.agent_id,
        part_out if part_out is not None else "-",
        seeded is not None and saved.agent_id == seeded,
    )
    return StableAgentIdResolution(
        agent_id=saved.agent_id,
        identity_slot=identity_slot,
        role=role,
        action=action,
        partition=part_out,
    )


def configured_startup_worker_slots(agent: Any) -> Optional[frozenset[str]]:
    """Compute configured startup worker stable-identity slots from instance config and TEAM_AGENTS.yaml (C10)."""

    raw_config_path = getattr(agent, "instance_config_path", None)
    if not raw_config_path:
        return None
    config_path = Path(str(raw_config_path)).expanduser()
    if not config_path.exists():
        return None
    try:
        from assistant_gateway.config import GatewayInstanceConfig
        from custom_agents.team_composition import load_team_composition

        instance_config = GatewayInstanceConfig.load_for_process(config_path)
    except Exception:
        _LOGGER.debug(
            "Could not load instance config for startup worker slot reconciliation. "
            "event=stable_agent_id_slot_config_unreadable path=%s",
            config_path,
            exc_info=True,
        )
        return None

    lead_type = str(instance_config.manager.named_agent_type or "")
    entries: dict[str, tuple[int, bool]] = {
        item.named_agent_type: (int(item.count), bool(item.enabled))
        for item in (instance_config.gateway.startup_agents or ())
    }
    comp_path = instance_config.layout.team_composition_path
    if comp_path.exists():
        try:
            comp = load_team_composition(comp_path)
            if comp.startup_agents.agents:
                if comp.startup_agents.mode == "replace":
                    entries = {}
                for item in comp.startup_agents.agents:
                    entries[item.named_agent_type] = (int(item.count), bool(item.enabled))
        except Exception:
            _LOGGER.debug(
                "Could not read TEAM_AGENTS.yaml for startup worker slot reconciliation. "
                "event=stable_agent_id_composition_unreadable path=%s",
                comp_path,
                exc_info=True,
            )

    slots: set[str] = set()
    for agent_type, (count, enabled) in entries.items():
        if not enabled or agent_type == lead_type:
            continue
        for index in range(1, max(1, count) + 1):
            label = f"{agent_type}#{index}" if count > 1 else agent_type
            slots.add(worker_identity_slot(agent_host_runtime(label), agent_type))
    return frozenset(slots)


def retire_removed_configured_slots(
    agent: Any,
    *,
    active_slots: Optional[Collection[str]] = None,
    now: Optional[str] = None,
    logger: logging.Logger = _LOGGER,
) -> list[StableAgentIdentityRow]:
    """Retire persisted worker identity slots no longer present in configuration (C10)."""

    store = _runtime_state_store(agent)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if store is None or not team_id:
        return []
    resolved_slots = (
        frozenset(active_slots)
        if active_slots is not None
        else configured_startup_worker_slots(agent)
    )
    if resolved_slots is None:
        return []
    retire_fn = getattr(store, "retire_unconfigured_stable_agent_identities", None)
    if not callable(retire_fn):
        return []
    retired = list(
        retire_fn(
            team_id=team_id,
            active_slots=sorted(resolved_slots),
            role=ROLE_WORKER,
            now=now,
        )
    )
    for row in retired:
        logger.info(
            "Retired stable agent identity for removed configured worker slot. "
            "event=stable_agent_id_retired_unconfigured team=%s slot=%s agent_id=%s agent_type=%s",
            team_id,
            row.identity_slot,
            row.agent_id,
            row.named_agent_type,
        )
    return retired


__all__ = [
    "ROLE_LEAD",
    "ROLE_WORKER",
    "StableAgentIdResolution",
    "agent_host_runtime",
    "configured_startup_worker_slots",
    "lead_identity_slot",
    "lookup_persisted_stable_agent_id",
    "resolve_stable_agent_id",
    "retire_removed_configured_slots",
    "stable_identity_slot",
    "worker_identity_slot",
]
