"""Comprehensive tests for Phase 3 Step 7b A5:
- Protocol 1 pool/work drain on both pool workers and startup workers (leaving zero stranded custody)
- Bounded protocol 1 durable outbox drain before closing sessions and finish_drain() (C08)
- Partial give-ups on another contract in InstallationAuthority and AgentProcessHost (C05)
- 7b legacy wrapper removal and refusal while keeping Step 8 (.operational / gateway replies / ScheduledMessage)
  and Step 9 (AccessRequestResolvedV1) intact.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from custom_agents import contract_drain, lease_loss_wind_down, turn_registry
from custom_agents.agent_host import AgentProcessHost, _HostedAgent
from custom_agents.contract_drain import drain_agent, holds_work
from custom_agents.contract_drain_state import is_contract_draining
from custom_agents.lease_loss_wind_down import may_start_next_task
from custom_agents.strands_agent import _is_legacy_moved_gateway_delivery
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import AccessRequestResolvedV1
from custom_messages.contracts.control_v1 import ControlInstruction, Instruction
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT
from custom_messages.enums import (
    ControlType,
    MessageMetaType,
    ProgressState,
    RequesterType,
    TaskSteeringType,
)
from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.frame import expected_idempotency_key
from custom_messages.wire.kinds import KINDS
from custom_messages.wire.refusals import FrameRefused
from custom_transport.base import TransportPublishOptions
from custom_transport.nats_adapter import (
    NAMED_WORKER_CONSUMER_ROLE,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME, HostProfile
from custom_transport.protocol1.nats_jwt import NatsSigningKey
from custom_transport.protocol1.trust_state import PersistentTrustStore
from custom_transport.subjects import NatsSubjectMapper
from installation_authority.service import InstallationAuthority
from runtime_settings.instance_layout import InstanceLayout
from tests.test_installation_authority_rules import authority_at, certificate

TEAM = "team_a5"
NOW = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)
OTHER_CONTRACT = "0" * 64


class _SpyAdapter:
    def __init__(self) -> None:
        self.left: list[str] = []

    async def unsubscribe_consumer_role(self, role: str) -> int:
        self.left.append(role)
        return 1


def _make_drain_agent(
    *,
    agent_id: str = "worker_startup_1",
    is_team_lead: bool = False,
    pool_worker: bool = False,
    with_p1_bridge: bool = True,
    infos: tuple[Any, ...] = (),
    queue: tuple[str, ...] = (),
    inbox: tuple[Any, ...] = (),
) -> SimpleNamespace:
    adapter = _SpyAdapter()

    async def run(fn: Any, *args: Any) -> Any:
        return fn(*args)

    by_id = {info.task.task_id: info for info in infos}
    task_manager = SimpleNamespace(
        operations_runtime=SimpleNamespace(run=run),
        list_task_infos=lambda: list(infos),
        task_state=SimpleNamespace(
            subtask_to_parent_map={},
            task_queue=list(queue),
        ),
        is_terminal_state=TaskManager.is_terminal_state,
        is_executing_state=TaskManager.is_executing_state,
        get_task_info=by_id.get,
    )
    pool_stops: list[bool] = []

    async def _stop_pool() -> bool:
        pool_stops.append(True)
        return True

    bridge = (
        SimpleNamespace(
            stop_pool_receiver=_stop_pool,
            send_task_handback=AsyncMock(),
            custody_coordinator=SimpleNamespace(
                cancel_pending_takeovers=lambda *, reason="contract_drain": 0,
                has_pending_takeovers=lambda: False,
            ),
            pool_stops=pool_stops,
        )
        if with_p1_bridge
        else None
    )
    agent = SimpleNamespace(
        id=agent_id,
        team_id=TEAM,
        is_team_lead=is_team_lead,
        _logger=logging.getLogger(f"test.a5.{agent_id}"),
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        task_manager=task_manager,
        adapter=adapter,
        deferred_inbox=SimpleNamespace(messages=list(inbox)),
        _worker_ready=True,
        _protocol1_work_bridge=bridge,
        exit_agent=AsyncMock(),
    )
    agent._ensure_nats_transport_adapter = lambda: adapter
    if pool_worker:
        agent._worker_launch = SimpleNamespace(launch_id="launch-pool-1")
    return agent


def _task_info(task_id: str, state: ProgressState, *, awaiting_custody: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        task=SimpleNamespace(task_id=task_id, task_state=[(state.value, NOW.isoformat())]),
        state=state,
        awaiting_custody=awaiting_custody,
    )


@pytest.mark.asyncio
async def test_a5_drain_agent_stops_p1_pool_and_hands_back_on_both_pool_and_startup_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A5: drain_agent immediately stops protocol 1 pool pulling, lets running turns finish,
    and hands back unstarted/queued/awaiting-custody tasks via protocol 1 task.handback on BOTH
    pool workers (exit_on_complete=True) AND startup workers (exit_on_complete=False), while
    TeamLead keeps and finishes already-admitted edge-bound person requests (C08)."""

    running: set[str] = {"t_running"}
    wind_downs: list[tuple[str, str, str, bool]] = []
    monkeypatch.setattr(contract_drain, "TURN_POLL_SECONDS", 0.01)
    monkeypatch.setattr(turn_registry, "executing_task_ids", lambda _ag: set(running))

    def _spy_start(agent: Any, *, reason: str, cause: str, exit_on_complete: bool = True) -> None:
        wind_downs.append((agent.id, reason, cause, exit_on_complete))

    monkeypatch.setattr(lease_loss_wind_down, "start_lease_loss_wind_down", _spy_start)

    # 1. Non-lead startup worker with protocol 1 bridge:
    startup_worker = _make_drain_agent(
        agent_id="worker_startup_1",
        is_team_lead=False,
        pool_worker=False,
        with_p1_bridge=True,
        infos=(_task_info("t_queued", ProgressState.ACCEPTED, awaiting_custody=True),),
        queue=("t_queued",),
    )
    await drain_agent(startup_worker, "other contract")
    assert is_contract_draining(startup_worker)
    assert startup_worker._protocol1_work_bridge.pool_stops == [True]
    assert startup_worker.adapter.left == [NAMED_WORKER_CONSUMER_ROLE]
    assert startup_worker._contract_drain.holds_back_unstarted is True
    assert await may_start_next_task(startup_worker) is False

    # Running turn finishes first; wind-down waits until running is empty.
    await asyncio.sleep(0.03)
    assert wind_downs == []
    running.clear()
    await asyncio.wait_for(startup_worker._contract_drain.task, timeout=5)
    assert wind_downs == [("worker_startup_1", "other contract", WIND_DOWN_OTHER_CONTRACT, False)]

    # 2. Pool worker: exits on completion (exit_on_complete=True).
    wind_downs.clear()
    pool_worker = _make_drain_agent(
        agent_id="worker_pool_1",
        is_team_lead=False,
        pool_worker=True,
        with_p1_bridge=True,
    )
    await drain_agent(pool_worker, "other contract")
    assert pool_worker._protocol1_work_bridge.pool_stops == [True]
    await asyncio.wait_for(pool_worker._contract_drain.task, timeout=5)
    assert wind_downs == [("worker_pool_1", "other contract", WIND_DOWN_OTHER_CONTRACT, True)]

    # 3. TeamLead (C08): stops taking new work, cancels pending takeovers, does NOT hand back edge-bound requests!
    wind_downs.clear()
    lead = _make_drain_agent(
        agent_id="lead_1",
        is_team_lead=True,
        pool_worker=False,
        with_p1_bridge=True,
        infos=(_task_info("t_person_1", ProgressState.ACCEPTED),),
        queue=("t_person_1",),
    )
    await drain_agent(lead, "other contract")
    assert lead._contract_drain.holds_back_unstarted is False
    assert lead._contract_drain.task is None
    assert await may_start_next_task(lead) is True
    assert wind_downs == []


@pytest.mark.asyncio
async def test_a5_holds_work_waits_for_active_wind_down_and_in_flight_takeovers() -> None:
    """A5 / C44: holds_work stays True while a wind-down task or an in-flight custody takeover is running."""

    agent = _make_drain_agent(agent_id="worker_hold_1", infos=())
    assert await holds_work(agent) is False

    # In-flight takeover keeps holds_work True.
    agent._protocol1_work_bridge.custody_coordinator.has_pending_takeovers = lambda: True
    assert await holds_work(agent) is True
    agent._protocol1_work_bridge.custody_coordinator.has_pending_takeovers = lambda: False
    assert await holds_work(agent) is False

    # Active wind-down task keeps holds_work True until finished.
    gate = asyncio.Event()
    wd_task = asyncio.create_task(gate.wait())
    agent._lease_loss_wind_down = SimpleNamespace(task=wd_task)
    assert await holds_work(agent) is True
    gate.set()
    await wd_task
    assert await holds_work(agent) is False


@pytest.mark.asyncio
async def test_a5_agent_process_host_drains_protocol1_outbox_with_retries_before_finish_drain() -> None:
    """A5 / C08: Before closing sessions and calling host.finish_drain(), AgentProcessHost drains
    its protocol 1 durable outbox in a bounded retry loop until pending_backlog().count == 0."""

    events: list[str] = []

    class _FlakyOutbox:
        def __init__(self) -> None:
            self.attempts = 0
            self.remaining = 2

        async def drain_once(self) -> int:
            self.attempts += 1
            events.append(f"drain_once:{self.attempts}")
            if self.attempts == 1:
                raise RuntimeError("transient NATS publish timeout")
            if self.remaining > 0:
                self.remaining -= 1
                return 1
            return 0

        async def wait_in_flight(self, *, timeout: float = 5.0) -> None:
            _ = timeout
            events.append(f"wait_in_flight:{self.attempts}")

        def pending_backlog(self) -> SimpleNamespace:
            return SimpleNamespace(count=self.remaining)

    outbox = _FlakyOutbox()
    fake_host = SimpleNamespace(
        live=SimpleNamespace(),
        contract_sha256="a" * 64,
        installation_contract="b" * 64,
        drain=AsyncMock(side_effect=lambda: events.append("host.drain")),
        finish_drain=AsyncMock(side_effect=lambda: events.append("host.finish_drain")),
    )
    profile = HostProfile("worker-host-1", (TEAM,), ("worker_host",), ("Researcher",), 4, "connected")
    process_host = AgentProcessHost(
        profile=profile,
        team=TEAM,
        layout=InstanceLayout(Path("/tmp/ua-a5-outbox-test")),
        drain_poll_seconds=0.01,
        drain_agent=AsyncMock(side_effect=lambda _ag, _r, *, cause="other_message_contract": events.append("drain_agent")),
        holds_work=AsyncMock(return_value=False),
    )
    process_host.host = fake_host  # type: ignore[assignment]
    process_host._stop = asyncio.Event()
    process_host._work_outbox = outbox
    agent_stub = SimpleNamespace(id="worker_1", _runtime_loop=None, _should_exit=asyncio.Event())
    process_host.agents["worker_1"] = _HostedAgent(
        agent=agent_stub,
        agent_type="Researcher",
        definition=None,
        session="sess-1",
    )
    process_host._close = AsyncMock(side_effect=lambda aid, reason: events.append(f"close:{aid}:{reason}"))  # type: ignore[method-assign]

    await process_host._drain("b" * 64)

    assert outbox.remaining == 0
    assert outbox.attempts == 3  # 1 transient failure + 2 successful drains -> 0 remaining
    assert "host.finish_drain" in events
    # Every outbox drain attempt happened BEFORE session close and finish_drain!
    last_outbox_idx = max(i for i, e in enumerate(events) if e.startswith("wait_in_flight:"))
    close_idx = events.index("close:worker_1:exited")
    finish_idx = events.index("host.finish_drain")
    assert last_outbox_idx < close_idx < finish_idx


def _make_authority_env(tmp_path: Path) -> tuple[InstallationAuthority, Any, Any, list[tuple[str, int]]]:
    """Build an in-memory InstallationAuthority for fast other-contract partial/full give-up tests."""

    authority = authority_at(tmp_path / "inst")
    authority._teams = (TEAM,)
    authority._revocations = {"issued_at": format_timestamp(NOW), "body": {"revocation_epoch": 1}}
    bundle = BootstrapBundle(
        authority.installation,
        ((authority.authority.key_id, authority.authority.public_key_text),),
        partitions=authority.partitions,
    )
    write_bundle(authority.layout.trust_bootstrap_path, bundle)
    authority._trust = PersistentTrustStore.open(bundle, authority.layout.host_trust_dir(AUTHORITY_RUNTIME), NOW)
    authority.clock = lambda: NOW

    class _MemBucket:
        def __init__(self) -> None:
            self.values: dict[str, bytes] = {}

        async def put(self, key: str, value: bytes) -> int:
            self.values[key] = value
            return len(self.values)

    mem_bucket = _MemBucket()
    revoked_keys: list[tuple[str, int]] = []

    async def _no_stored(_runtime: str, _now: Any) -> Any:
        return None

    async def _records_bucket() -> Any:
        return mem_bucket

    async def _record_revoke(nats_key: str, *, revoke_until: int, now: Any) -> None:
        _ = now
        revoked_keys.append((nats_key, revoke_until))

    authority._latest_certificate = _no_stored  # type: ignore[method-assign]
    authority._records = _records_bucket  # type: ignore[method-assign]
    authority._revoke_nats_key = _record_revoke  # type: ignore[method-assign]
    authority.live = SimpleNamespace()  # type: ignore[assignment]
    authority._topology = SimpleNamespace(  # type: ignore[assignment]
        ensure_edge_consumers=AsyncMock(),
        ensure_pool_consumers=AsyncMock(),
    )

    host_pub = Ed25519PrivateKey.generate().public_key()
    expected = ExpectedHost(
        runtime="worker-host-1",
        key_id="wh1.key1",
        public_key=b64url(host_pub.public_bytes_raw()),
        roles=frozenset({"worker_host"}),
        teams=frozenset({TEAM}),
        agent_types=frozenset({"Researcher"}),
        session_limit=4,
    )
    write_expected_hosts(authority.layout.trust_expected_hosts_path, {expected.runtime: expected})
    return authority, host_pub, expected, revoked_keys


def _verified_other_contract_renew(cert: Any, body: dict[str, Any]) -> Any:
    raw = {
        "kind": "host.renew",
        "issuer": {"runtime": cert.runtime},
        "audience": {"target": "installation_authority"},
        "body": body,
    }
    idem = expected_idempotency_key(raw, KINDS["host.renew"], False, None)
    return SimpleNamespace(
        certificate=cert,
        frame=SimpleNamespace(
            kind="host.renew",
            issuer=SimpleNamespace(runtime=cert.runtime),
            idempotency_key=idem,
        ),
        raw=raw,
        their_contract_sha256=OTHER_CONTRACT,
    )


@pytest.mark.asyncio
async def test_a5_c05_installation_authority_partial_and_full_give_up_on_other_contract(
    tmp_path: Path,
) -> None:
    """A5 / C05: InstallationAuthority accepts partial give-ups dropping partitions one at a time
    on another contract (keeping agent_types/session_limit, requiring new_nats_public_key and
    revoking old key), works when ledger prev_recorded is None via released_by_team, rejects
    added partitions / no-op renewals / application_key_rotation, and accepts final full give-up."""

    authority, host_pub, _expected, revoked_keys = _make_authority_env(tmp_path)
    k1 = NatsSigningKey.generate("user").public_key
    k2 = NatsSigningKey.generate("user").public_key
    k3 = NatsSigningKey.generate("user").public_key
    k4 = NatsSigningKey.generate("user").public_key

    profile_digest = HostProfile(
        "worker-host-1", (TEAM,), ("worker_host",), ("Researcher",), 4, "connected"
    ).digest()
    cert1 = certificate(
        installation=authority.installation,
        runtime="worker-host-1",
        expires_at=NOW + timedelta(days=30),
        key_id="wh1.key1",
        public_key=host_pub,
        roles=frozenset({"worker_host"}),
        teams=frozenset({TEAM}),
        agent_types=frozenset({"Researcher"}),
        session_limit=4,
        certificate_id="cert.wh1.1",
        membership_epoch=1,
        nats_public_key=k1,
        profile_sha256=profile_digest,
    )
    authority._ledger.record_certificate_partitions("cert.wh1.1", {3: 1, 7: 2})
    # Ownership: partition 3 released for handover, partition 7 and 9 owned.
    owned = {TEAM: {7: 11, 9: 12}}
    released = {TEAM: {3: (1, "handover")}}

    async def _read_ownership(_runtime: str, _teams: Any, _now: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return owned, released

    authority._read_host_partition_ownership = _read_ownership  # type: ignore[method-assign]

    # 1. Rejects adding a newly owned partition (9) on another contract -> protocol_mismatch!
    v_add = _verified_other_contract_renew(
        cert1,
        {
            "renew_id": "r-add",
            "certificate_id": cert1.certificate_id,
            "membership_epoch": cert1.membership_epoch,
            "profile_sha256": cert1.profile_sha256,
            "contract_sha256": OTHER_CONTRACT,
            "partitions": [7, 9],
            "new_nats_public_key": k2,
        },
    )
    res_add = await authority.answer_other_contract(v_add)
    assert res_add["outcome"] == "protocol_mismatch"

    # 2. Rejects application_key_rotation on another contract -> protocol_mismatch!
    rot_pub = b64url(Ed25519PrivateKey.generate().public_key().public_bytes_raw())
    v_rot = _verified_other_contract_renew(
        cert1,
        {
            "renew_id": "r-rot",
            "certificate_id": cert1.certificate_id,
            "membership_epoch": cert1.membership_epoch,
            "profile_sha256": cert1.profile_sha256,
            "contract_sha256": OTHER_CONTRACT,
            "partitions": [7],
            "new_nats_public_key": k2,
            "application_key_rotation": {
                "key": {"key_id": "wh1.key2", "public_key": rot_pub},
                "proof_signature": "AA==",
            },
        },
    )
    res_rot = await authority.answer_other_contract(v_rot)
    assert res_rot["outcome"] == "protocol_mismatch"

    # 3. Partial give-up dropping partition 3 WITHOUT new_nats_public_key -> FrameRefused(invalid_body)!
    v_missing_key = _verified_other_contract_renew(
        cert1,
        {
            "renew_id": "r-no-key",
            "certificate_id": cert1.certificate_id,
            "membership_epoch": cert1.membership_epoch,
            "profile_sha256": cert1.profile_sha256,
            "contract_sha256": OTHER_CONTRACT,
            "partitions": [7],
        },
    )
    with pytest.raises(FrameRefused) as exc_key:
        await authority.answer_other_contract(v_missing_key)
    assert exc_key.value.code == "invalid_body"
    assert exc_key.value.at == "/body/new_nats_public_key"

    # 4. Valid partial give-up dropping partition 3 -> keeping partition 7, keeping agent_types & session_limit!
    deferred_1: list[Any] = []
    v_partial = _verified_other_contract_renew(
        cert1,
        {
            "renew_id": "r-partial-1",
            "certificate_id": cert1.certificate_id,
            "membership_epoch": cert1.membership_epoch,
            "profile_sha256": cert1.profile_sha256,
            "contract_sha256": OTHER_CONTRACT,
            "partitions": [7],
            "new_nats_public_key": k2,
        },
    )
    res_partial = await authority.answer_other_contract(v_partial, deferred=deferred_1)
    assert res_partial["outcome"] == "ok"
    body_p1 = res_partial["certificate"]["body"]
    assert body_p1["agent_types"] == ["Researcher"]
    assert body_p1["session_limit"] == 4
    assert body_p1["nats_public_key"] == k2
    assert authority._ledger.certificate_partitions(body_p1["certificate_id"]) == {7: 11}
    # Run deferred revocation -> old NATS key k1 is revoked!
    for cb in deferred_1:
        await cb()
    assert any(k == k1 for k, _exp in revoked_keys)

    # 5. Partial give-up when prev_recorded is None (after ledger reset) using released_by_team (C05)!
    cert2 = certificate(
        installation=authority.installation,
        runtime="worker-host-1",
        expires_at=NOW + timedelta(days=30),
        key_id="wh1.key1",
        public_key=host_pub,
        roles=frozenset({"worker_host"}),
        teams=frozenset({TEAM}),
        agent_types=frozenset({"Researcher"}),
        session_limit=4,
        certificate_id="cert.wh1.2.unrecorded",
        membership_epoch=2,
        nats_public_key=k2,
        profile_sha256=profile_digest,
    )
    owned = {TEAM: {}}
    released = {TEAM: {7: (2, "handover")}}
    deferred_2: list[Any] = []
    v_partial_none = _verified_other_contract_renew(
        cert2,
        {
            "renew_id": "r-partial-2",
            "certificate_id": cert2.certificate_id,
            "membership_epoch": cert2.membership_epoch,
            "profile_sha256": cert2.profile_sha256,
            "contract_sha256": OTHER_CONTRACT,
            "partitions": [],
            "new_nats_public_key": k3,
        },
    )
    res_partial_none = await authority.answer_other_contract(v_partial_none, deferred=deferred_2)
    assert res_partial_none["outcome"] == "ok"
    assert res_partial_none["certificate"]["body"]["agent_types"] == ["Researcher"]
    for cb in deferred_2:
        await cb()
    assert any(k == k2 for k, _exp in revoked_keys)

    # 6. No-op renewal with no dropped partitions and no released partitions -> protocol_mismatch!
    cert3 = certificate(
        installation=authority.installation,
        runtime="worker-host-1",
        expires_at=NOW + timedelta(days=30),
        key_id="wh1.key1",
        public_key=host_pub,
        roles=frozenset({"worker_host"}),
        teams=frozenset({TEAM}),
        agent_types=frozenset({"Researcher"}),
        session_limit=4,
        certificate_id="cert.wh1.3",
        membership_epoch=3,
        nats_public_key=k3,
        profile_sha256=profile_digest,
    )
    authority._ledger.record_certificate_partitions("cert.wh1.3", {7: 15})
    owned = {TEAM: {7: 15}}
    released = {TEAM: {}}
    v_noop = _verified_other_contract_renew(
        cert3,
        {
            "renew_id": "r-noop",
            "certificate_id": cert3.certificate_id,
            "membership_epoch": cert3.membership_epoch,
            "profile_sha256": cert3.profile_sha256,
            "contract_sha256": OTHER_CONTRACT,
            "partitions": [7],
            "new_nats_public_key": k4,
        },
    )
    res_noop = await authority.answer_other_contract(v_noop)
    assert res_noop["outcome"] == "protocol_mismatch"

    # 7. Final full give-up (giving_up profile, empty partitions, new NATS key) -> agent_types=(), session_limit=0!
    giving_up_digest = HostProfile(
        cert3.runtime, (TEAM,), ("worker_host",), ("Researcher",), 4, cert3.connection_class
    ).giving_up().digest()
    deferred_3: list[Any] = []
    v_full = _verified_other_contract_renew(
        cert3,
        {
            "renew_id": "r-full-giveup",
            "certificate_id": cert3.certificate_id,
            "membership_epoch": cert3.membership_epoch,
            "profile_sha256": giving_up_digest,
            "contract_sha256": OTHER_CONTRACT,
            "new_nats_public_key": k4,
        },
    )
    res_full = await authority.answer_other_contract(v_full, deferred=deferred_3)
    assert res_full["outcome"] == "ok"
    body_full = res_full["certificate"]["body"]
    assert body_full["agent_types"] == []
    assert body_full["session_limit"] == 0
    assert body_full["nats_public_key"] == k4
    for cb in deferred_3:
        await cb()
    assert any(k == k3 for k, _exp in revoked_keys)


@pytest.mark.asyncio
async def test_a5_c05_agent_process_host_sync_partitions_allows_shrink_blocks_add_while_draining() -> None:
    """A5 / C05: While AgentProcessHost._draining is active, _sync_partitions_once renews to
    shrink partitions (partial give-up with key rotation) and never adds new partitions."""

    renew_calls: list[tuple[frozenset[int], bool]] = []
    profile = HostProfile("worker-host-1", (TEAM,), ("worker_host",), ("Researcher",), 4, "connected")
    host = AgentProcessHost(
        profile=profile,
        team=TEAM,
        layout=InstanceLayout(Path("/tmp/ua-a5-part-test")),
    )
    host._stop = asyncio.Event()
    host._draining = asyncio.create_task(asyncio.sleep(0))
    await host._draining
    host.host = SimpleNamespace(
        live=SimpleNamespace(),
        credentials_issued=True,
        credential_partitions=frozenset({3, 7}),
    )  # type: ignore[assignment]
    host.partitions = SimpleNamespace(
        released_by_host={},
        owned_by_host=frozenset({7, 9}),  # 3 dropped, 9 newly gained!
        rejected_partitions=frozenset(),
        refresh_usable=lambda: None,
    )  # type: ignore[assignment]

    async def _spy_renew(desired: frozenset[int], *, rotate_nats_key: bool) -> bool:
        renew_calls.append((desired, rotate_nats_key))
        return True

    host._renew_for_partitions = _spy_renew  # type: ignore[method-assign]

    pending = await host._sync_partitions_once()
    assert pending is False
    # Shrunk to {7} ONLY (dropped 3, did NOT add 9!) and rotated NATS key!
    assert renew_calls == [(frozenset({7}), True)]

    # If only an addition exists while draining (no shrink), no renewal is sent.
    renew_calls.clear()
    host.host.credential_partitions = frozenset({7})
    host.partitions.owned_by_host = frozenset({7, 9})
    pending_add = await host._sync_partitions_once()
    assert pending_add is False
    assert renew_calls == []


@pytest.mark.asyncio
async def test_a5_7b_legacy_wrapper_refusal_and_step8_step9_preservation() -> None:
    """A5: Verify clean 7b/8/9 boundary:
    - WorkerTaskHandbackV1 is completely gone from MessageEnvelope
    - Non-operational ControlInstruction and non-operational agent-to-agent TaskSteering are refused
      on both NatsTransportAdapter.publish and _is_legacy_moved_gateway_delivery
    - Step 8 (.operational ControlInstruction/TaskSteering, lead->gateway TaskSteering STATUS/INTERRUPT_REQUEST
      on .gateway.*.response, ScheduledMessage) and Step 9 (AccessRequestResolvedV1) remain allowed."""

    # 1. WorkerTaskHandbackV1 is completely absent from MessageEnvelope!
    with pytest.raises(Exception):
        MessageEnvelope.model_validate(
            {
                "msg_content": {
                    "message_class": "WorkerTaskHandbackV1",
                    "handback_id": "hb_1",
                    "task_id": "t_1",
                },
                "msg_header": {"from_agent_id": "worker_1", "to_routing_path": "lead_1"},
            }
        )

    mapper = NatsSubjectMapper(team_id=TEAM, subject_prefix=TEAM, user_queue_name=f"{TEAM}_gateway_resp")
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"]),
        mapper=mapper,
    )
    adapter._nc = SimpleNamespace()
    adapter.publish_subject = AsyncMock(return_value=None)  # type: ignore[method-assign]

    # 2. Non-operational ControlInstruction & agent-to-agent TaskSteering refused on publish + delivery!
    stop_ctrl = ControlInstruction(type=ControlType.CONTROL_MSG, instruction=Instruction(instruction="stop"))
    stop_env = MessageEnvelope(
        msg_content=stop_ctrl,
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await adapter.publish(envelope=stop_env, routing_key="worker_1")
    assert _is_legacy_moved_gateway_delivery(
        stop_ctrl, stop_env.msg_meta, stop_env.msg_header, transport_subject=f"{TEAM}.agent.worker_1.work"
    ) is True

    agent_steer = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id="sub_1",
        guidance_text="Legacy agent steering",
    )
    steer_env = MessageEnvelope(
        msg_content=agent_steer,
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    with pytest.raises(RuntimeError, match="moved to protocol 1"):
        await adapter.publish(envelope=steer_env, routing_key="worker_1")
    assert _is_legacy_moved_gateway_delivery(
        agent_steer, steer_env.msg_meta, steer_env.msg_header, transport_subject=f"{TEAM}.agent.worker_1.control"
    ) is True

    # 2b. Moved steering commands (PROACTIVE_GUIDANCE, INTERRUPT_RESPONSE) refused on non-operational
    # legacy subjects, while STATUS and INTERRUPT_REQUEST replies are allowed on any reply route
    # (C48: including custom test/operator response queue names without '.gateway.').
    for moved_type in (TaskSteeringType.PROACTIVE_GUIDANCE, TaskSteeringType.INTERRUPT_RESPONSE):
        moved_env = MessageEnvelope(
            msg_content=TaskSteering(steering_type=moved_type, target_task_id="sub_1"),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        )
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            await adapter.publish(envelope=moved_env, routing_key="worker_1")
    assert adapter.publish_subject.await_count == 0

    custom_reply_status_env = MessageEnvelope(
        msg_content=TaskSteering(steering_type=TaskSteeringType.STATUS, target_task_id="root_1"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_test_responses"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    await adapter.publish(envelope=custom_reply_status_env, routing_key=f"{TEAM}_test_responses")
    assert adapter.publish_subject.await_count == 1
    adapter.publish_subject.reset_mock()

    # 3. Step 8 (.operational TaskSteering) allowed, while ControlInstruction is refused even on .operational (SEC-3)!
    assert _is_legacy_moved_gateway_delivery(
        stop_ctrl, stop_env.msg_meta, stop_env.msg_header, transport_subject=f"{TEAM}.operational"
    ) is True
    assert _is_legacy_moved_gateway_delivery(
        agent_steer, steer_env.msg_meta, steer_env.msg_header, transport_subject=f"{TEAM}.operational"
    ) is False
    with pytest.raises(RuntimeError, match="cannot be published to the legacy operational subject"):
        await adapter.publish(envelope=stop_env, routing_key="lead_1", options=TransportPublishOptions(operational=True))
    await adapter.publish(envelope=steer_env, routing_key="lead_1", options=TransportPublishOptions(operational=True))

    # 4. Step 8 lead->gateway TaskSteering(STATUS / INTERRUPT_REQUEST) on gateway response route allowed!
    gw_status_env = MessageEnvelope(
        msg_content=TaskSteering(steering_type=TaskSteeringType.STATUS, target_task_id="root_1"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_gateway_resp"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    gw_interrupt_env = MessageEnvelope(
        msg_content=TaskSteering(steering_type=TaskSteeringType.INTERRUPT_REQUEST, target_task_id="root_1"),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path=f"{TEAM}_gateway_resp"),
        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
    )
    await adapter.publish(envelope=gw_status_env, routing_key=f"{TEAM}_gateway_resp")
    await adapter.publish(envelope=gw_interrupt_env, routing_key=f"{TEAM}_gateway_resp")

    # 5. Step 8 ScheduledMessage & Step 9 AccessRequestResolvedV1 allowed!
    sched_env = MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id="sched_1",
            payload=Task(task_id="t_sched", task_type=MessageMetaType.REQUEST, problem_statement="run"),
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
    )
    access_env = MessageEnvelope(
        msg_content=AccessRequestResolvedV1(message_id="m_1", request_id="ar_1", team_id=TEAM),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
    )
    assert _is_legacy_moved_gateway_delivery(
        sched_env.msg_content, sched_env.msg_meta, sched_env.msg_header, transport_subject=f"{TEAM}.agent.worker_1.work"
    ) is False
    assert _is_legacy_moved_gateway_delivery(
        access_env.msg_content, access_env.msg_meta, access_env.msg_header, transport_subject=f"{TEAM}.agent.lead_1.work"
    ) is False
    await adapter.publish(envelope=sched_env, routing_key="worker_1")
    await adapter.publish(envelope=access_env, routing_key="lead_1")
    assert adapter.publish_subject.await_count == 5


@pytest.mark.asyncio
async def test_c49_probe_z_partial_give_up_checks_launchers_expected_hosts_while_full_give_up_allows(
    tmp_path: Path,
) -> None:
    """C49 (Probe Z): Partial give-up from another contract retains agent types, session limits,
    and remaining partitions for a new 30-day certificate, so it MUST run _renewal_refusal:
    - Host removed from launcher list -> not_allowed for partial give-up, ok for full give-up.
    - Host with fewer grants listed -> not_allowed for partial give-up, ok for full give-up."""

    from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts

    async def _run_case(case_name: str, expected_override: str) -> tuple[dict[str, Any], dict[str, Any]]:
        authority, host_pub, expected, _revoked = _make_authority_env(tmp_path / case_name)
        k1 = NatsSigningKey.generate("user").public_key
        k_partial = NatsSigningKey.generate("user").public_key
        k_full = NatsSigningKey.generate("user").public_key
        digest = HostProfile("worker-host-1", (TEAM,), ("worker_host",), ("Researcher",), 4, "connected").digest()
        cert = certificate(
            installation=authority.installation,
            runtime="worker-host-1",
            expires_at=NOW + timedelta(days=30),
            key_id="wh1.key1",
            public_key=host_pub,
            roles=frozenset({"worker_host"}),
            teams=frozenset({TEAM}),
            agent_types=frozenset({"Researcher"}),
            session_limit=4,
            certificate_id="cert.wh1.z",
            membership_epoch=1,
            nats_public_key=k1,
            profile_sha256=digest,
        )
        authority._ledger.record_certificate_partitions("cert.wh1.z", {3: 1, 7: 2})

        async def _read_ownership(_runtime: str, _teams: Any, _now: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            return {TEAM: {7: 11}}, {TEAM: {3: (1, "handover")}}

        authority._read_host_partition_ownership = _read_ownership  # type: ignore[method-assign]
        if expected_override == "removed":
            write_expected_hosts(authority.layout.trust_expected_hosts_path, {})
        elif expected_override == "fewer_grants":
            fewer = ExpectedHost(
                runtime=expected.runtime,
                key_id=expected.key_id,
                public_key=expected.public_key,
                roles=frozenset({"worker_host"}),
                teams=frozenset({TEAM}),
                agent_types=frozenset(),
                session_limit=1,
            )
            write_expected_hosts(authority.layout.trust_expected_hosts_path, {fewer.runtime: fewer})

        partial_res = await authority.answer_other_contract(
            _verified_other_contract_renew(
                cert,
                {
                    "renew_id": f"r-partial-{case_name}",
                    "certificate_id": cert.certificate_id,
                    "membership_epoch": cert.membership_epoch,
                    "profile_sha256": cert.profile_sha256,
                    "contract_sha256": OTHER_CONTRACT,
                    "partitions": [7],
                    "new_nats_public_key": k_partial,
                },
            )
        )
        giving_up_digest = HostProfile(
            "worker-host-1", (TEAM,), ("worker_host",), ("Researcher",), 4, "connected"
        ).giving_up().digest()
        full_res = await authority.answer_other_contract(
            _verified_other_contract_renew(
                cert,
                {
                    "renew_id": f"r-full-{case_name}",
                    "certificate_id": cert.certificate_id,
                    "membership_epoch": cert.membership_epoch,
                    "profile_sha256": giving_up_digest,
                    "contract_sha256": OTHER_CONTRACT,
                    "new_nats_public_key": k_full,
                },
            )
        )
        return partial_res, full_res

    partial_removed, full_removed = await _run_case("removed", "removed")
    assert partial_removed["outcome"] == "not_allowed"
    assert "no longer lists" in str(partial_removed.get("message", "")).lower()
    assert full_removed["outcome"] == "ok"
    assert full_removed["certificate"]["body"]["agent_types"] == []
    assert full_removed["certificate"]["body"]["session_limit"] == 0

    partial_fewer, full_fewer = await _run_case("fewer_grants", "fewer_grants")
    assert partial_fewer["outcome"] == "not_allowed"
    assert "fewer grants" in str(partial_fewer.get("message", "")).lower()
    assert full_fewer["outcome"] == "ok"
    assert full_fewer["certificate"]["body"]["agent_types"] == []
    assert full_fewer["certificate"]["body"]["session_limit"] == 0


@pytest.mark.asyncio
async def test_c50_real_startup_worker_wind_down_fresh_handback_ids_retry_past_deadline_and_handover_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C50 (Probes X1, X2 + cleanups 1, 2, 7, 8):
    1. Runs the REAL start_lease_loss_wind_down (no spy!) for a startup worker (launch_id=None):
       sends real protocol 1 task.handback, does not exit, and holds_work becomes False.
    2. A second handback of the same task on the same startup worker produces a FRESH handback_id.
    3. When handback publish fails past the wind-down deadline on a non-exiting startup worker,
       it logs worker_task_handback_retry_past_deadline and keeps retrying until NATS recovers,
       then publishes and releases the task cleanly.
    4. Partition handover drain encodes WIND_DOWN_PARTITION_HANDOVER (distinct from other_message_contract)."""

    import logging
    from custom_agents import contract_drain, lease_loss_wind_down as wind_down, turn_registry
    from custom_messages.contracts.worker_handback_v1 import (
        WIND_DOWN_PARTITION_HANDOVER,
        handback_identity,
        parse_handback_wire_reason,
    )
    from tests.test_lease_loss_wind_down import _add, _worker
    from custom_agents.task_manager import TaskManager

    monkeypatch.setattr(wind_down, "WIND_DOWN_POLL_SECONDS", 0.01)
    monkeypatch.setattr(wind_down, "HANDBACK_PUBLISH_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(contract_drain, "TURN_POLL_SECONDS", 0.01)
    monkeypatch.setattr(turn_registry, "executing_task_ids", lambda _a: set())

    def _make_real_startup_worker(sub: str, *, wait_seconds: float) -> tuple[Any, TaskManager]:
        tm = TaskManager(db_path=str(tmp_path / f"{sub}.sqlite"))
        ag = _worker(tm, wait_seconds=wait_seconds, monkeypatch=monkeypatch)
        ag._worker_launch = None
        ag._worker_ready = True
        ag.is_team_lead = False
        ag._contract_drain = None
        ag._protocol1_work_bridge.stop_pool_receiver = AsyncMock(return_value=False)
        return ag, tm

    # 1. Real wind-down for startup worker on partition handover -> real task.handback, no exit!
    ag1, tm1 = _make_real_startup_worker("x1", wait_seconds=1800.0)
    _add(tm1, "unstarted_x1")
    await drain_agent(
        ag1,
        "Partition(s) [3] are being handed over away from host worker-host-1.",
        cause=WIND_DOWN_PARTITION_HANDOVER,
    )
    await asyncio.wait_for(ag1._contract_drain.task, timeout=5)
    await asyncio.wait_for(ag1._lease_loss_wind_down.task, timeout=5)
    sent1 = ag1._protocol1_work_bridge.handbacks()
    assert len(sent1) == 1
    assert sent1[0]["task_id"] == "unstarted_x1"
    assert sent1[0]["launch_id"] is None
    assert sent1[0]["handback_id"] != handback_identity(
        worker_agent_id=ag1.id, launch_id=None, task_id="unstarted_x1"
    )
    parsed_cause, _parsed_reason = parse_handback_wire_reason(str(sent1[0]["reason"]))
    assert parsed_cause == WIND_DOWN_PARTITION_HANDOVER
    assert ag1.exited is False
    assert await holds_work(ag1) is False
    assert list(tm1.task_state.tasks) == []

    # 2. Second handback of the same task on the startup worker gets a fresh handback_id!
    ag1._contract_drain = None
    ag1._lease_loss_wind_down = None
    await asyncio.sleep(0.01)
    _add(tm1, "unstarted_x1")
    await drain_agent(
        ag1,
        "Partition(s) [3] are being handed over away from host worker-host-1.",
        cause=WIND_DOWN_PARTITION_HANDOVER,
    )
    await asyncio.wait_for(ag1._contract_drain.task, timeout=5)
    await asyncio.wait_for(ag1._lease_loss_wind_down.task, timeout=5)
    sent_all = ag1._protocol1_work_bridge.handbacks()
    assert len(sent_all) == 2
    assert sent_all[0]["handback_id"] != sent_all[1]["handback_id"]

    # 3. Probe X2: Startup worker handback publish fails past deadline -> keeps retrying, never
    # drops silently, and succeeds as soon as NATS recovers!
    ag2, tm2 = _make_real_startup_worker("x2", wait_seconds=0.05)
    ag2._protocol1_work_bridge.failures = 10_000
    _add(tm2, "unstarted_x2")
    with caplog.at_level(logging.WARNING):
        await drain_agent(ag2, "its process runs another contract")
        await asyncio.wait_for(ag2._contract_drain.task, timeout=5)
        # Wait past the 0.05s deadline; task must STILL be retrying (not done, not drained)!
        await asyncio.sleep(0.15)
        assert not ag2._lease_loss_wind_down.task.done()
        assert "event=worker_task_handback_retry_past_deadline" in caplog.text
        assert "event=worker_wind_down_drained" not in caplog.text
        # NATS recovers -> handback publishes immediately and startup worker drains cleanly!
        ag2._protocol1_work_bridge.failures = 0
        await asyncio.wait_for(ag2._lease_loss_wind_down.task, timeout=5)
    assert len(ag2._protocol1_work_bridge.handbacks()) == 1
    assert ag2.exited is False
    assert await holds_work(ag2) is False
    assert list(tm2.task_state.tasks) == []
