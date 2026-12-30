"""Live operator-mode NATS 2.15.3 end-to-end verification for Phase 4 Step 1 (A5).

Verifies against isolated ``nats-server`` v2.15.3 processes running strictly in operator mode
with per-process least-privilege user JWTs and real ``InstallationAuthority`` +
``OperatorModeRevoker`` + ``serve_team`` + ``AgentProcessHost`` + ``GatewayMessageHost``:

1. **Stable Agent IDs across restart + B7 retry continuity (11A.6, B7):**
   - Configured worker starts, joins via operator-mode bootstrap cutover, receives a persisted
     partition-scoped ``agent_id``, and opens a live ``session_1`` through ``team_services``.
   - Worker host stops and restarts against the same SQLite ``RuntimeStateStore``: keeps the
     EXACT same ``agent_id`` (valid in its owned partition) while minting a brand-new
     ``session_2 != session_1``.
   - A provider-overload retry task pinned to ``claim_agent_id=agent_id`` is refused for a
     sibling worker of the same type and claimed cleanly by the restarted worker.

2. **Full 5-entry ``UA1_TEAM_VIEW_<team>`` live watch, agent digest, and gateway offline
   cached status fallback (11A.9, C21, C22):**
   - ``team_services`` writes all five schema-valid signed entry types (``roster``, ``task``,
     ``request``, ``objective``, ``topologies``) into live JetStream KV ``UA1_TEAM_VIEW_<team>``.
   - Agent-side ``TeamViewReader`` (auto-started on ``AgentProcessHost``) watches all five types,
     produces person-scoped digests (retaining standing open work on stateless consecutive turns
     and emitting live deltas on roster availability updates, with zero cross-person or canonical
     user ID leakage).
   - Gateway ``GatewayTeamViewTasks`` watches all five types, records live ``svc.team.*`` reply
     freshness via ``GatewayTeamCommandService(on_reply=...)``, and when ``team_services`` stops
     while operator-mode NATS stays UP, serves person-scoped offline status (task progress,
     inventory, Objectives) with accurate writer-bounded cache age (never ``just now``).

3. **B2 durable ``delivery.receipt`` across transient disconnect & restart on live operator-mode NATS:**
   - Gateway signs and persists a ``delivery.receipt`` offline while disconnected (zero stall),
     survives a bridge restart while disconnected, flushes the exact deterministic ``receipt_id``
     frame to live ``UA1_TEAM_WORK_<team>`` on reconnect, verifies against ``TrustStore``, and
     deduplicates repeat calls without duplicate publishes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest

from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.deferred_delivery import (
    GatewayDeferredDeliveryApplication,
    GatewayDeferredDeliverySettings,
)
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.local_responses import (
    GatewayLocalResponseFactory,
    GatewayLocalResponseSettings,
)
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.operational_control import (
    GatewayOperationalControlApplication,
    GatewayOperationalControlSettings,
    GatewayStopControlRequest,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.task_progress import (
    GatewayTaskProgressRequest,
    GatewayTaskProgressService,
    GatewayTaskProgressSettings,
)
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.delivery_receipts import (
    build_protocol1_delivery_receipt_dispatch,
)
from assistant_gateway.message_host import (
    GATEWAY_RUNTIME,
    GatewayMessageHost,
    gateway_profile,
)
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from assistant_gateway.team_services_client import MessageHostTeamServices
from assistant_gateway.team_view_tasks import GatewayTeamViewTasks
from custom_agents.agent_host import (
    LEAD_HOST_RUNTIME,
    AgentProcessHost,
    lead_host_profile,
    startup_agent_host_profile,
)
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentTurnExecutionState,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.schedule_store import ScheduleStore, schedule_claim_scope_for_agent
from custom_agents.stable_agent_identity import (
    agent_host_runtime,
    resolve_stable_agent_id,
)
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.control_v1 import AgentStatusMap
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveHorizon,
    ObjectivePriority,
    ObjectiveStatus,
    ScheduleManagementClass,
)
from custom_messages.records.objectives import ObjectiveRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_messages.wire.partitions import account_mappings, agent_partition
from custom_messages.wire.queues import QueueLimits
from custom_messages.wire.refusals import FrameRefused
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.host_keys import load_authority_keys, load_host_keys
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.live import utc_now
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    ensure_bundled_nats_operator_keys,
    sign_authority_user_jwt,
    sign_system_user_jwt,
)
from docker import message_hosts
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from installation_authority.service import InstallationAuthority
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from runtime_settings.transport import QueueSettings
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.objective_repository import create_objective_repository
from storage.protocol1_durable_repository import (
    STATUS_PENDING,
    STATUS_PUBLISHED,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.custody import TeamCustodyService
from team_services.process import serve_team
from team_services.profile import team_services_profile
from team_services.team_view import TeamViewWriter
from tests.test_nats_operator_auth_and_rotation import (
    _start_operator_nats,
    _stop_proc,
    needs_nats_server,
)
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

TEAM = "team_p4s1"
PARTITIONS = 8
DEFINITION = "DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0"
ALICE_ID = "person-alice-live-p4"
ALICE_REF = "p-alicelivep400000000001"
BOB_ID = "person-bob-live-p4"
BOB_REF = "p-boblivep40000000000001"


def _queue_limits(partitions: int = PARTITIONS) -> QueueLimits:
    queues = QueueSettings(partitions=partitions)
    return QueueLimits(
        max_bytes=queues.max_bytes.model_dump(),
        max_messages_per_subject=queues.max_messages_per_subject,
        replicas=1,
    )


def _host_adapter(nats_url: str, runtime: str, *, jetstream: bool = True) -> NatsTransportAdapter:
    return NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=[nats_url],
            name=f"p4s1-{runtime}",
            jetstream_enabled=jetstream,
            reply_inbox_runtime=runtime,
            reconnect_time_wait_seconds=0.05,
        ),
        team_id=TEAM,
    )


async def _wait_until(predicate: Callable[[], bool], *, timeout: float = 15.0, desc: str = "condition") -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError(f"Timed out waiting for live Phase 4 condition: {desc}")
        await asyncio.sleep(0.03)


async def _start_authority(
    stack: AsyncExitStack,
    layout: InstanceLayout,
    nats_url: str,
    *,
    installation: str,
    op_keys: Any,
    signing_keys: Any,
    credential_lifetime_seconds: int = 300,
) -> InstallationAuthority:
    authority_keys = load_authority_keys(layout)
    auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
    auth_source = NatsJwtCredentialSource(
        refresh_fn=lambda: (
            sign_authority_user_jwt(
                signing_keys,
                user_public_key=auth_host_keys.nats_public_key,
                installation=installation,
                teams=(TEAM,),
                lifetime_seconds=credential_lifetime_seconds,
            )[0],
            auth_host_keys.nats_signing_key(),
        )
    )
    sys_source = NatsJwtCredentialSource(
        refresh_fn=lambda: (
            sign_system_user_jwt(op_keys, lifetime_seconds=credential_lifetime_seconds)[0],
            op_keys.system_user_key,
        )
    )
    auth_adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=[nats_url],
            name="p4s1-authority",
            jetstream_enabled=False,
            credential_source=auth_source,
            reply_inbox_runtime=AUTHORITY_RUNTIME,
        )
    )
    sys_adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=[nats_url],
            name="p4s1-sys",
            jetstream_enabled=False,
            credential_source=sys_source,
            reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
        )
    )
    await auth_adapter.connect()
    stack.push_async_callback(auth_adapter.close)
    await sys_adapter.connect()
    stack.push_async_callback(sys_adapter.close)
    assert auth_adapter.nats_connection is not None and sys_adapter.nats_connection is not None

    revoker = OperatorModeRevoker(
        op_keys.operator_signing_key,
        AccountBaseClaims(
            account_public_key=signing_keys.account_public_key,
            signing_keys=(signing_keys.signing_public_key,),
            mappings=account_mappings(PARTITIONS),
        ),
        sys_adapter.nats_connection,
    )
    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=PARTITIONS,
        queues=_queue_limits(PARTITIONS),
        nats_account_public_key=signing_keys.account_public_key,
        nats_account_signing_key=signing_keys.signing_key,
        revoker=revoker,
        credential_lifetime_seconds=credential_lifetime_seconds,
    )
    await authority.start(auth_adapter.nats_connection, teams=[TEAM])
    stop_follow = asyncio.Event()
    follow_task = asyncio.create_task(authority.follow_placements(stop_follow))

    async def _stop_follow() -> None:
        stop_follow.set()
        await asyncio.gather(follow_task, return_exceptions=True)

    stack.push_async_callback(_stop_follow)
    return authority


async def _wait_partitions_settled(
    agent_host: AgentProcessHost,
    *,
    timeout: float = 15.0,
) -> frozenset[int]:
    await agent_host.wait_for_usable_partition(timeout=timeout)
    await _wait_until(
        lambda: agent_host.host is not None
        and agent_host.partitions is not None
        and bool(agent_host.usable_partitions())
        and agent_host.host.credential_partitions == agent_host.partitions.owned_by_host,
        timeout=timeout,
        desc="host partition credentials settled",
    )
    # Give PartitionService one brief tick to finish assigning initial partitions before opening sessions.
    await asyncio.sleep(0.5)
    await _wait_until(
        lambda: agent_host.host is not None
        and agent_host.partitions is not None
        and bool(agent_host.usable_partitions())
        and agent_host.host.credential_partitions == agent_host.partitions.owned_by_host,
        timeout=timeout,
        desc="host partition credentials settled (post-tick)",
    )
    return agent_host.usable_partitions()


def _standin_agent(
    store: RuntimeStateStore,
    *,
    agent_id: str,
    agent_type: str,
    is_team_lead: bool = False,
    loop: asyncio.AbstractEventLoop,
) -> SimpleNamespace:
    class _Ops:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    return SimpleNamespace(
        id=agent_id,
        name=agent_type,
        team_id=TEAM,
        named_agent_type=agent_type,
        is_team_lead=is_team_lead,
        model_fields_set=set(),
        protocol1=AgentProtocol1Collaborators(
            worker_launch=None,
            worker_ready=True,
        ),
        _recovered_previous_agent_ids=(),
        turn_execution=AgentTurnExecutionState(runtime_loop=loop),
        known_agents=AgentStatusMap(agent_map={}),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        should_exit=asyncio.Event(),
        paused=False,
        is_executing=False,
        task_manager=SimpleNamespace(
            runtime_state_store=store,
            operations_runtime=_Ops(),
            get_pending_subtasks=list,
        ),
    )


# -- 1. Live stable agent IDs across restart + B7 retry continuity ------------------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_stable_agent_id_restart_and_b7_retry_continuity(
    tmp_path: Path,
) -> None:
    """A5 (11A.6, B7): Restarting a configured worker on live operator-mode NATS 2.15.3 keeps
    the exact persisted agent_id in its owned partition, opens a new session_id, and claims its
    own claim_agent_id provider-overload retry while a sibling worker of the same type is refused."""

    layout = InstanceLayout.at(tmp_path / "instance_b7")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    w1_rt = agent_host_runtime("Researcher#1")
    w2_rt = agent_host_runtime("Researcher#2")
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    w2_profile = startup_agent_host_profile(TEAM, w2_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    gw_profile = gateway_profile(TEAM)

    hosts = {
        w1_rt: message_hosts.expected_host(layout, w1_profile),
        w2_rt: message_hosts.expected_host(layout, w2_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
        GATEWAY_RUNTIME: message_hosts.expected_host(layout, gw_profile, edges={TEAM: (GATEWAY_RUNTIME,)}),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    runtime_settings = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "runtime_b7.db")),
    )
    runtime_store = RuntimeStateStore(storage_settings=runtime_settings)
    schedule_store = ScheduleStore(
        db_path=str(tmp_path / "runtime_b7.db"),
        storage_settings=runtime_settings,
    )

    proc, nats_url, _port = _start_operator_nats(
        tmp_path / "nats_b7",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            await _start_authority(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=op_keys,
                signing_keys=signing_keys,
            )

            ts_adapter = _host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(ts_host, TEAM, stop_ts, credentials_enforced=True)
            )

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host._reported_state == "accepting", desc="team_services ready")

            loop = asyncio.get_running_loop()

            # Start worker-1 (Run 1) and sibling worker-2 on real operator-mode NATS.
            w1_adapter_1 = _host_adapter(nats_url, w1_rt)
            w1_host_1 = AgentProcessHost(layout, w1_profile, TEAM)
            w1_host_1.ensure_started(None, adapter=w1_adapter_1)
            usable_w1_run1 = await _wait_partitions_settled(w1_host_1, timeout=15.0)
            assert usable_w1_run1

            w1_agent_1 = _standin_agent(runtime_store, agent_id="boot_w1_1", agent_type="Researcher", loop=loop)
            res_1 = await resolve_stable_agent_id(w1_agent_1, w1_host_1)
            assert res_1 is not None and res_1.action == "assigned"
            stable_w1_id = res_1.agent_id
            w1_agent_1.id = stable_w1_id
            assert agent_partition(TEAM, stable_w1_id, PARTITIONS) in usable_w1_run1

            w1_host_1.attach(w1_agent_1, agent_type="Researcher", definition=DEFINITION, nc=None)
            await _wait_until(
                lambda: (h := w1_host_1.agents.get(stable_w1_id)) is not None and h.session is not None,
                timeout=20.0,
                desc="worker-1 run 1 session opened",
            )
            hosted_1 = w1_host_1.agents[stable_w1_id]
            assert hosted_1.session is not None
            session_1 = hosted_1.session

            # Restart worker-1 cleanly (stop Run 1 host, boot Run 2 host against same RuntimeStateStore).
            await w1_host_1.stop()

            w1_adapter_2 = _host_adapter(nats_url, w1_rt)
            w1_host_2 = AgentProcessHost(layout, w1_profile, TEAM)
            w1_host_2.ensure_started(None, adapter=w1_adapter_2)
            stack.push_async_callback(w1_host_2.stop)
            usable_w1_run2 = await _wait_partitions_settled(w1_host_2, timeout=15.0)
            assert usable_w1_run2

            w1_agent_2 = _standin_agent(runtime_store, agent_id="boot_w1_2", agent_type="Researcher", loop=loop)
            res_2 = await resolve_stable_agent_id(w1_agent_2, w1_host_2)
            assert res_2 is not None and res_2.action == "reused"
            assert res_2.agent_id == stable_w1_id
            w1_agent_2.id = stable_w1_id
            assert agent_partition(TEAM, stable_w1_id, PARTITIONS) in usable_w1_run2

            w1_host_2.attach(w1_agent_2, agent_type="Researcher", definition=DEFINITION, nc=None)
            await _wait_until(
                lambda: (h := w1_host_2.agents.get(stable_w1_id)) is not None and h.session is not None,
                timeout=20.0,
                desc="worker-1 run 2 session opened",
            )
            hosted_2 = w1_host_2.agents[stable_w1_id]
            assert hosted_2.session is not None
            session_2 = hosted_2.session
            assert session_2 != session_1

            # Start sibling worker-2 of the same Researcher type alongside restarted worker-1.
            w2_adapter = _host_adapter(nats_url, w2_rt)
            w2_host = AgentProcessHost(layout, w2_profile, TEAM)
            w2_host.ensure_started(None, adapter=w2_adapter)
            stack.push_async_callback(w2_host.stop)
            usable_w2 = await _wait_partitions_settled(w2_host, timeout=15.0)
            assert usable_w2
            w2_agent = _standin_agent(runtime_store, agent_id="boot_w2", agent_type="Researcher", loop=loop)
            res_w2 = await resolve_stable_agent_id(w2_agent, w2_host)
            assert res_w2 is not None
            sibling_w2_id = res_w2.agent_id
            assert sibling_w2_id != stable_w1_id
            w2_agent.id = sibling_w2_id
            w2_host.attach(w2_agent, agent_type="Researcher", definition=DEFINITION, nc=None)
            await _wait_until(
                lambda: (h := w2_host.agents.get(sibling_w2_id)) is not None and h.session is not None,
                timeout=20.0,
                desc="sibling worker-2 session opened",
            )

            # B7: Provider-overload retry pinned to claim_agent_id=stable_w1_id:
            # sibling worker-2 is refused; restarted worker-1 (same stable ID, new session) claims it!
            scope = schedule_claim_scope_for_agent(w1_agent_1, task_local=True)
            assert scope["claim_agent_id"] == stable_w1_id
            due_at = utc_now() - timedelta(seconds=5)
            retry_msg = ScheduledMessage(
                schedule_id="retry_live_b7_1",
                payload=Task(
                    task_id="task_live_b7_retry",
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Retry after provider overload",
                ),
                payload_header=MessageHeader(from_agent_id=stable_w1_id, to_agent_id=stable_w1_id),
                payload_meta=MessageMeta(msg_type=MessageMetaType.REQUEST),
                repeat_count=1,
                next_fire_at=due_at.isoformat(),
                management_class=ScheduleManagementClass.SYSTEM,
                claim_team_id=scope["claim_team_id"],
                claim_named_agent_type=scope["claim_named_agent_type"],
                claim_agent_id=scope["claim_agent_id"],
            )
            schedule_store.add(
                retry_msg,
                claim_team_id=scope["claim_team_id"],
                claim_named_agent_type=scope["claim_named_agent_type"],
                claim_agent_id=scope["claim_agent_id"],
            )

            sibling_claim = schedule_store.claim_next_due(
                claimer_agent_id=sibling_w2_id,
                claimer_named_agent_type="Researcher",
                claimer_team_id=TEAM,
            )
            assert sibling_claim is None

            restarted_claim = schedule_store.claim_next_due(
                claimer_agent_id=w1_agent_2.id,
                claimer_named_agent_type="Researcher",
                claimer_team_id=TEAM,
            )
            assert restarted_claim is not None
            assert restarted_claim["schedule_id"] == "retry_live_b7_1"
            assert restarted_claim["claim_agent_id"] == stable_w1_id
    finally:
        _stop_proc(proc)


# -- 2. Full 5-entry UA1_TEAM_VIEW live watch -> TeamViewReader -> Gateway offline --


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_full_team_view_watch_digest_and_gateway_offline_fallback(
    tmp_path: Path,
) -> None:
    """A5 (11A.9, C21, C22): Real team_services writes all 5 signed UA1_TEAM_VIEW_<team> entry
    types over live operator-mode NATS 2.15.3; AgentProcessHost TeamViewReader receives all 5 and
    renders person-scoped digests; stopping team_services while NATS stays up triggers gateway
    offline cached status fallback with accurate writer-bounded cache age."""

    layout = InstanceLayout.at(tmp_path / "instance_tv")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    lead_profile = lead_host_profile(TEAM, ("TeamLead",), 4)
    w_rt = agent_host_runtime("Developer#1")
    w_profile = startup_agent_host_profile(TEAM, w_rt, "Developer")
    ts_profile = team_services_profile(TEAM)
    gw_profile = gateway_profile(TEAM)

    hosts = {
        LEAD_HOST_RUNTIME: message_hosts.expected_host(layout, lead_profile),
        w_rt: message_hosts.expected_host(layout, w_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
        GATEWAY_RUNTIME: message_hosts.expected_host(layout, gw_profile, edges={TEAM: (GATEWAY_RUNTIME,)}),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "team_view_live.db")),
    )
    access_repo = AccessRepository(storage)
    now_init = utc_now()
    access_repo.replace_people(
        TEAM,
        [
            TeamPersonV1(
                team_id=TEAM,
                person_id=ALICE_ID,
                standing=PersonStanding.ACTIVE,
                roles=["member"],
                display_name="Alice",
                person_ref=ALICE_REF,
                changed_at_utc=now_init,
            ),
            TeamPersonV1(
                team_id=TEAM,
                person_id=BOB_ID,
                standing=PersonStanding.ACTIVE,
                roles=["member"],
                display_name="Bob",
                person_ref=BOB_REF,
                changed_at_utc=now_init,
            ),
        ],
        at=now_init,
    )
    people = PeopleDirectory(access_repo, TEAM)
    custody_repo = TeamCustodyRepository(storage)
    objective_repo = create_objective_repository(storage_settings=storage)
    runtime_store = RuntimeStateStore(storage_settings=storage)

    # Seed open Objectives for Alice and Bob.
    for obj_id, owner_id, title in (
        ("obj_live_alice", ALICE_ID, "Alice Live Goal"),
        ("obj_live_bob", BOB_ID, "Bob Secret Goal"),
    ):
        objective_repo.insert_objective(
            ObjectiveRecord(
                objective_id=obj_id,
                owner_agent_id=f"manager_scope:{TEAM}:TeamLead",
                owner_canonical_user_id=owner_id,
                title=title,
                desired_outcome=f"Complete {title}",
                why="Live Phase 4 verification",
                status=ObjectiveStatus.ACTIVE,
                horizon=ObjectiveHorizon.FINITE,
                priority=ObjectivePriority.NORMAL,
                created_at=format_timestamp(now_init),
                updated_at=format_timestamp(now_init),
            )
        )

    proc, nats_url, _port = _start_operator_nats(
        tmp_path / "nats_tv",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            await _start_authority(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=op_keys,
                signing_keys=signing_keys,
            )

            ts_adapter = _host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            team_view_writer = TeamViewWriter(
                team_id=TEAM,
                records_fn=lambda: ts_host.records,
                repository=custody_repo,
                host=ts_host,
                objective_repository=objective_repo,
                people=people,
            )
            custody_service = TeamCustodyService(
                team_id=TEAM,
                repository=custody_repo,
                team_view=team_view_writer,
                outbox_fn=lambda: None,
                installation_fn=lambda: ts_host.live.identity.installation if ts_host.live is not None else None,
                people=people,
            )

            # Minimal read-only command family so GatewayTeamCommandService gets a real svc.team reply.
            from storage.protocol1_durable_types import OperationFamily

            async def _tasks_progress_handler(_verified: Any) -> dict[str, Any]:
                return {"outcome": "ok", "state": "active", "children": []}

            progress_family = OperationFamily(
                handlers={"tasks.progress": _tasks_progress_handler},
            )

            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(
                    ts_host,
                    TEAM,
                    stop_ts,
                    [team_view_writer.family(), progress_family],
                    credentials_enforced=True,
                )
            )
            ts_stopped = False

            async def _cleanup_ts() -> None:
                if not ts_stopped:
                    stop_ts.set()
                    await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_cleanup_ts)
            await _wait_until(lambda: ts_host._reported_state == "accepting", desc="team_services ready")

            # Start lead host (auto-starts TeamViewReader!) and developer host.
            loop = asyncio.get_running_loop()
            lead_adapter = _host_adapter(nats_url, LEAD_HOST_RUNTIME)
            lead_host = AgentProcessHost(layout, lead_profile, TEAM)
            lead_host.ensure_started(None, adapter=lead_adapter)
            stack.push_async_callback(lead_host.stop)
            await _wait_partitions_settled(lead_host, timeout=15.0)

            lead_agent = _standin_agent(
                runtime_store, agent_id="boot_lead", agent_type="TeamLead", is_team_lead=True, loop=loop
            )
            lead_res = await resolve_stable_agent_id(lead_agent, lead_host)
            assert lead_res is not None
            lead_id = lead_res.agent_id
            lead_agent.id = lead_id
            lead_host.attach(lead_agent, agent_type="TeamLead", definition=DEFINITION, nc=None)

            dev_adapter = _host_adapter(nats_url, w_rt)
            dev_host = AgentProcessHost(layout, w_profile, TEAM)
            dev_host.ensure_started(None, adapter=dev_adapter)
            stack.push_async_callback(dev_host.stop)
            await _wait_partitions_settled(dev_host, timeout=15.0)

            dev_agent = _standin_agent(runtime_store, agent_id="boot_dev", agent_type="Developer", loop=loop)
            dev_res = await resolve_stable_agent_id(dev_agent, dev_host)
            assert dev_res is not None
            dev_id = dev_res.agent_id
            dev_agent.id = dev_id
            dev_host.attach(dev_agent, agent_type="Developer", definition=DEFINITION, nc=None)

            await _wait_until(
                lambda: (lh := lead_host.agents.get(lead_id)) is not None
                and lh.session is not None
                and (dh := dev_host.agents.get(dev_id)) is not None
                and dh.session is not None,
                timeout=20.0,
                desc="lead and dev sessions opened",
            )

            # Seed open request/task entries for Alice and Bob and sync them via real TeamViewWriter.
            now_work = utc_now()
            for task_id, req_id, person_ref, obj_id in (
                ("task_live_alice", "req_live_alice", ALICE_REF, "obj_live_alice"),
                ("task_live_bob", "req_live_bob", BOB_REF, "obj_live_bob"),
            ):
                _st, rec, _ch = custody_repo.record_task_request_copy(
                    NewTaskCustodyRequest(
                        team_id=TEAM,
                        task_id=task_id,
                        root_task_id=task_id,
                        parent_task_id=None,
                        request_id=req_id,
                        task_number=1,
                        origin="person_request",
                        requester_id="gateway",
                        requester_target="edge",
                        target_kind="agent",
                        target_id=lead_id,
                        dispatch_message_id=f"01950000-0000-7000-8000-000000009{len(task_id):03d}",
                        authority_token=None,
                        person_ref=person_ref,
                        schedule_id=None,
                        objective_id=obj_id,
                        copy_expires_at=now_work + timedelta(hours=1),
                        now=now_work,
                    )
                )
                assert rec is not None
                await team_view_writer.sync_record(rec, now=now_work)
            await team_view_writer.reconcile_all(now=now_work)
            _ = custody_service

            # Start real GatewayMessageHost with GatewayTeamViewTasks!
            gw_adapter = _host_adapter(nats_url, GATEWAY_RUNTIME)
            gw_cache = GatewayTeamViewTasks(TEAM, liveness_interval_seconds=0.1)
            gw_host = GatewayMessageHost(layout, TEAM, edges={TEAM: (GATEWAY_RUNTIME,)})
            gw_host.observe_team_tasks(gw_cache)
            gw_host.start(None, adapter=gw_adapter)
            stack.push_async_callback(gw_host.close)
            assert await gw_host.wait_until_connected(timeout=15.0)

            # Verify BOTH agent TeamViewReader AND gateway GatewayTeamViewTasks receive all 5 entry types!
            reader = lead_host.team_view_reader
            assert reader is not None
            await _wait_until(
                lambda: reader.ready.is_set()
                and gw_cache.ready.is_set()
                and {lead_id, dev_id} <= set(reader.snapshot().roster)
                and {"task_live_alice", "task_live_bob"} <= set(reader.snapshot().tasks)
                and {"req_live_alice", "req_live_bob"} <= set(reader.snapshot().requests)
                and {"obj_live_alice", "obj_live_bob"} <= set(reader.snapshot().objectives)
                and reader.snapshot().topologies is not None
                and gw_cache.cached_task("task_live_alice") is not None
                and gw_cache.cached_topologies() is not None,
                timeout=15.0,
                desc="all 5 UA1_TEAM_VIEW entry types received by agent and gateway",
            )

            # Verify person-scoped turn digest (A3, C21) on live TeamViewReader.
            alice_t1 = reader.render_turn_digest(
                agent_id=lead_id,
                is_team_lead=True,
                person_ref=ALICE_REF,
                request_id="req_live_alice",
            )
            assert "Team View (current):" in alice_t1
            assert "req_live_alice" in alice_t1
            assert "task_live_alice" in alice_t1
            assert "Alice Live Goal" in alice_t1
            assert "req_live_bob" not in alice_t1
            assert "Bob Secret Goal" not in alice_t1
            assert ALICE_ID not in alice_t1
            assert BOB_ID not in alice_t1

            # Consecutive turn with no changes preserves Alice's standing open work (C21).
            alice_t2 = reader.render_turn_digest(
                agent_id=lead_id,
                is_team_lead=True,
                person_ref=ALICE_REF,
                request_id="req_live_alice",
            )
            assert "Team View (still open):" in alice_t2
            assert "req_live_alice" in alice_t2
            assert "task_live_alice" in alice_t2
            assert "topologies:" not in alice_t2

            # Live roster transition (dev_id -> busy) propagates through team_services -> TeamViewReader!
            dev_agent.is_executing = True
            dev_host.report(dev_id, "busy", True, ("req_live_alice",))
            await _wait_until(
                lambda: (r := reader.roster_agent(dev_id)) is not None and r.availability == "busy",
                timeout=15.0,
                desc="live roster busy transition in TeamViewReader",
            )
            alice_t3 = reader.render_turn_digest(
                agent_id=lead_id,
                is_team_lead=True,
                person_ref=ALICE_REF,
                request_id="req_live_alice",
            )
            assert "Team View Changes:" in alice_t3
            assert dev_id in alice_t3 and "busy" in alice_t3
            assert "Still open:" in alice_t3

            # Wire GatewayTeamCommandService with on_reply=gw_cache.record_team_services_seen (C22)
            # and verify one live svc.team.* reply succeeds before stopping team_services.
            person_refs = {ALICE_ID: ALICE_REF, BOB_ID: BOB_REF}

            class _LiveRefs:
                def person_ref(self, person_id: str) -> Optional[str]:
                    return person_refs.get(person_id)

            cmd_service = GatewayTeamCommandService(
                team_services=MessageHostTeamServices(gw_host, timeout_seconds=1.5),
                references=_LiveRefs(),
                request_ids=lambda: f"req_cmd_{int(utc_now().timestamp() * 1000)}",
                on_reply=gw_cache.record_team_services_seen,
            )
            live_reply = await cmd_service.request(
                "tasks.progress",
                {"conversation_id": "conv_alice"},
                person_id=ALICE_ID,
                attempts=1,
            )
            assert live_reply.get("outcome") == "ok"
            assert gw_cache.team_services_last_seen_at is not None

            # Stop team_services while operator-mode NATS stays UP!
            stop_ts.set()
            await asyncio.gather(ts_task, return_exceptions=True)
            ts_stopped = True
            # Wait 2.2s while NATS watch liveness heartbeat keeps ticking (C22).
            await asyncio.sleep(2.2)

            class _AliceSessions:
                def resolve_session(self, **_kwargs: Any) -> SessionRecord:
                    return SessionRecord(
                        session_key="web:alice",
                        session_alias="alice",
                        conversation_id="conv_alice",
                        last_task_id=None,
                        manager_agent_id=lead_id,
                        channel_name="website",
                        user_id="alice",
                        chat_id="chat_alice",
                        thread_id=None,
                        status="active",
                        created_at=format_timestamp(now_init),
                        updated_at=format_timestamp(now_init),
                        owner_canonical_user_id=ALICE_ID,
                    )

            class _AliceReqCtx:
                users_enabled = True

                def canonical_user_id(self, _route: Any) -> str:
                    return ALICE_ID

                def requester_presentation_for_session(self, _session: Any, _route: Any) -> Any:
                    return SimpleNamespace(canonical_user_id=ALICE_ID)

                def manager_principal(self, _route: Any) -> Any:
                    return SimpleNamespace(canonical_user_id=ALICE_ID)

            class _IdGen:
                def new_correlation_id(self) -> str:
                    return "corr_live_offline"

                def new_message_id(self) -> str:
                    return "msg_live_offline"

            local_responses = GatewayLocalResponseFactory(
                settings=GatewayLocalResponseSettings(instance_name="gw-live", response_route="resp"),
                id_generator=_IdGen(),  # type: ignore[arg-type]
            )
            progress_svc = GatewayTaskProgressService(
                settings=GatewayTaskProgressSettings(
                    default_session_key="web:alice",
                    default_owner_canonical_user_id=ALICE_ID,
                ),
                sessions=_AliceSessions(),  # type: ignore[arg-type]
                request_context=_AliceReqCtx(),  # type: ignore[arg-type]
                manager=SimpleNamespace(manager_id=lead_id),  # type: ignore[arg-type]
                id_generator=_IdGen(),  # type: ignore[arg-type]
                local_responses=local_responses,
                team_commands=cmd_service,
                team_view_cache=gw_cache,
                person_ref_resolver=person_refs.get,
            )
            prog_resp = await progress_svc.request(GatewayTaskProgressRequest(conversation_id="conv_alice"))
            assert "cached status" in prog_resp.text.lower()
            assert "just now" not in prog_resp.text.lower()
            assert "team services last confirmed at" in prog_resp.text.lower()
            assert "req_live_alice" in prog_resp.text
            assert "task_live_alice" in prog_resp.text
            assert "req_live_bob" not in prog_resp.text

            ops_svc = GatewayOperationalControlApplication(
                settings=GatewayOperationalControlSettings(
                    response_route="resp",
                    default_session_key="web:alice",
                    default_owner_canonical_user_id=ALICE_ID,
                ),
                sessions=_AliceSessions(),  # type: ignore[arg-type]
                request_context=_AliceReqCtx(),  # type: ignore[arg-type]
                requests=SimpleNamespace(record=lambda **_k: None, update_status=lambda *_a, **_k: None),  # type: ignore[arg-type]
                manager=SimpleNamespace(manager_id=lead_id),  # type: ignore[arg-type]
                id_generator=_IdGen(),  # type: ignore[arg-type]
                team_commands=cmd_service,
                local_responses=local_responses,
                team_view_cache=gw_cache,
                person_ref_resolver=person_refs.get,
            )
            obj_resp = await ops_svc.stop(
                GatewayStopControlRequest(action="list_objectives", conversation_id="conv_alice")
            )
            assert "cached objectives" in obj_resp.text.lower()
            assert "just now" not in obj_resp.text.lower()
            assert "Alice Live Goal" in obj_resp.text
            assert "Bob Secret Goal" not in obj_resp.text
    finally:
        _stop_proc(proc)


# -- 3. Live operator-mode B2 durable delivery.receipt across disconnect & restart --


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_b2_durable_delivery_receipt_survives_disconnect_and_restart(
    tmp_path: Path,
) -> None:
    """A5 (B2, C11, C27): Gateway signs delivery.receipt offline using its joined operator-mode
    HostIdentity while disconnected (zero publish wait), survives a bridge restart, flushes the
    exact signed frame to live UA1_TEAM_WORK_<team> on reconnect, and deduplicates repeats."""

    layout = InstanceLayout.at(tmp_path / "instance_b2_live")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    ts_profile = team_services_profile(TEAM)
    gw_profile = gateway_profile(TEAM)
    hosts = {
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
        GATEWAY_RUNTIME: message_hosts.expected_host(layout, gw_profile, edges={TEAM: (GATEWAY_RUNTIME,)}),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "gateway_b2_live.db")),
    )
    state_repo = create_gateway_state_repository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    owner_scope = f"gateway:{GATEWAY_RUNTIME}:{TEAM}"

    proc, nats_url, _port = _start_operator_nats(
        tmp_path / "nats_b2_live",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            await _start_authority(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=op_keys,
                signing_keys=signing_keys,
            )

            ts_adapter = _host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(serve_team(ts_host, TEAM, stop_ts, credentials_enforced=True))

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host._reported_state == "accepting", desc="team_services ready")

            gw_adapter = _host_adapter(nats_url, GATEWAY_RUNTIME)
            gw_host = GatewayMessageHost(layout, TEAM, edges={TEAM: (GATEWAY_RUNTIME,)})
            gw_host.start(None, adapter=gw_adapter)
            stack.push_async_callback(gw_host.close)
            assert await gw_host.wait_until_connected(timeout=15.0)
            assert gw_host.host is not None and gw_host.host.live is not None and gw_host.host.nc is not None

            # Toggleable JS provider to simulate transient NATS disconnect with joined identity kept.
            disconnected = True
            live_js = gw_host.host.nc.jetstream()

            def _js_provider() -> Any:
                return None if disconnected else live_js

            def _identity_provider() -> Any:
                assert gw_host.host is not None and gw_host.host.live is not None
                return gw_host.host.live.identity

            class _SimpleGen:
                def new_correlation_id(self) -> str:
                    return "corr_live_b2"

                def new_session_key(self) -> str:
                    return "sess_live_b2"

                def new_conversation_id(self) -> str:
                    return "conv_live_b2"

            class _EmptyAttach:
                def resolve(self, _c: object, *, person_id: str | None) -> tuple[Any, ...]:
                    del person_id
                    return ()

            class _Output:
                def __init__(self) -> None:
                    self.events: list[Any] = []

                async def emit(self, ev: Any) -> None:
                    self.events.append(ev)

            class _Clock:
                def now_utc(self) -> datetime:
                    return datetime.now(timezone.utc)

            def _make_bridge() -> tuple[Protocol1DurableOutbox, GatewayProtocol1WorkBridge]:
                delivery_svc = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
                req_svc = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
                proj = GatewayDeliveryProjection(
                    settings=GatewayDeliveryProjectionSettings(default_session_key="sess_live_b2"),
                    sessions=state_repo,
                    delivery=delivery_svc,
                    presentation=GatewayDeliveryPresentation(),
                    attachments=_EmptyAttach(),
                    delivery_refs=DeliveryRefs(TEAM, b"live-b2-delivery-ref-key-0123456"),
                )
                mgr_client = GatewayManagerClient(
                    settings=GatewayManagerClientSettings(
                        instance_name="gw-live-b2",
                        user_display_name="Tester",
                        team_id=TEAM,
                        manager_named_agent_type="TeamLead",
                        response_route="resp",
                        initial_manager_id="lead",
                    ),
                    id_generator=_SimpleGen(),
                    logger=logging.getLogger("test.live.b2"),
                )
                outbox = Protocol1DurableOutbox(
                    outbox_repo,
                    _js_provider,
                    owner_scope=owner_scope,
                    identity_provider=_identity_provider,
                    partitions=PARTITIONS,
                )
                bridge = GatewayProtocol1WorkBridge(
                    team_id=TEAM,
                    edge_ids=(GATEWAY_RUNTIME,),
                    outbox=outbox,
                    replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=owner_scope),
                    projection=proj,
                    requests=req_svc,
                    manager_client=mgr_client,
                    identity_provider=_identity_provider,
                    admin_targets_resolver=lambda: (),
                )
                return outbox, bridge

            _outbox1, bridge1 = _make_bridge()
            assert bridge1.connected is False

            state_repo.create_session(session_key="sess_live_b2", conversation_id="conv_live_b2", manager_agent_id="lead")
            envelope = MessageEnvelope(
                msg_content=UserNotification(text="Live B2 reminder", source_task_id="task_live_b2"),
                msg_meta=MessageMeta(msg_correlation_id="corr_live_b2", conversation_id="conv_live_b2"),
                msg_header=MessageHeader(
                    from_agent_id="lead",
                    message_id="01950000-0000-7000-8000-00000000b299",
                ),
            )
            expected_dispatch = build_protocol1_delivery_receipt_dispatch(
                envelope=envelope,
                delivery_state="delivered",
                delivery_via="digest",
            )
            assert expected_dispatch is not None

            state_repo.add_deferred_delivery(
                session_key="sess_live_b2",
                origin_kind="notification",
                payload=json.loads(envelope.model_dump_json()),
                rendered_text="Live B2 reminder",
                available_after="2000-01-01T00:00:00+00:00",
            )
            app = GatewayDeferredDeliveryApplication(
                settings=GatewayDeferredDeliverySettings(instance_name="gw-live-b2", response_route="resp"),
                delivery=GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo),
                sessions=state_repo,
                manager=SimpleNamespace(connected=False, manager_id="lead"),  # type: ignore[arg-type]
                event_output=_Output(),
                clock=_Clock(),
                protocol1_work=bridge1,
            )

            # Release while disconnected: signed & persisted immediately without blocking.
            await app.release_due()
            pending = outbox_repo.list_due(owner_scope, now_utc=utc_now() + timedelta(days=1))
            assert len(pending) == 1
            assert pending[0].status == STATUS_PENDING
            saved_msg_id = pending[0].message_id

            # Simulate gateway bridge restart while still disconnected.
            del _outbox1, bridge1
            outbox2, bridge2 = _make_bridge()

            # Reconnect to live operator-mode NATS and drain into real UA1_TEAM_WORK_<team>!
            disconnected = False
            assert bridge2.connected is True
            assert await outbox2.drain_once() == 1
            stored = outbox_repo.get(saved_msg_id)
            assert stored is not None and stored.status == STATUS_PUBLISHED

            # Pull the actual stored message from live JetStream stream UA1_TEAM_WORK_<team>
            # through team_services' least-privilege operator-mode pull consumer and verify signature + receipt_id!
            assert ts_host.nc is not None and ts_host.live is not None
            await ts_host.refresh_trust()
            ts_js = ts_host.nc.jetstream()
            stream_name = f"UA1_TEAM_WORK_{TEAM}"
            psub = await ts_js.pull_subscribe_bind(f"team~{TEAM}", stream=stream_name)
            fetched = await psub.fetch(1, timeout=5.0)
            assert len(fetched) == 1
            raw_msg = fetched[0]
            receiver = Receiver(installation, TEAM, "team_services", TEAM, TEAM_SERVICES_RUNTIME)
            try:
                verified = verify_frame(
                    raw_msg.data,
                    trust=ts_host.live.trust.store,
                    receiver=receiver,
                    arrived_on=raw_msg.subject,
                    replay=lambda _k: None,
                    headers=raw_msg.headers or {},
                    now=utc_now(),
                )
            except FrameRefused as refused:
                if refused.code != "unknown_key":
                    raise
                # Production receivers fetch the issuer's certificate on unknown_key and retry verify_frame
                # (retry unconditionally in case a background watcher added the certificate concurrently).
                await ts_host.fetch_trust(raw_msg.data)
                verified = verify_frame(
                    raw_msg.data,
                    trust=ts_host.live.trust.store,
                    receiver=receiver,
                    arrived_on=raw_msg.subject,
                    replay=lambda _k: None,
                    headers=raw_msg.headers or {},
                    now=utc_now(),
                )
            await raw_msg.ack()
            body = verified.body.model_dump() if hasattr(verified.body, "model_dump") else dict(verified.body)
            assert verified.frame.kind == "delivery.receipt"
            assert verified.frame.message_id == saved_msg_id
            assert body["receipt_id"] == expected_dispatch.receipt_id
            assert body["task_id"] == "task_live_b2"

            # Re-sending the same receipt after reconnect deduplicates cleanly (no second message arrives!).
            repeat = await bridge2.send_delivery_receipt(expected_dispatch)
            assert repeat is not None and repeat.published is True
            assert (await ts_js.stream_info(stream_name)).state.messages == 0
    finally:
        _stop_proc(proc)
