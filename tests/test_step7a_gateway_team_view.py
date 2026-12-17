"""Unit tests for Step 7a Checkpoint 3: Gateway UA1_TEAM_VIEW_<team> task cache and holder checks."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Optional

import pytest
from nats.js.errors import KeyNotFoundError, KeyWrongLastSequenceError

from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.message_host import GatewayMessageHost
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from assistant_gateway.team_view_tasks import GatewayTeamViewTasks
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from protocol1_durable.durable_receiver import (
    DeliveryRefused,
    DurableDelivery,
    Protocol1DurableReceiver,
    DurableConsumerSpec,
)
from custom_transport.protocol1.state_records import StateRecords, rising_sequence
from custom_transport.protocol1.trust_state import PersistentTrustStore
from ua_kernel.instance_layout import InstanceLayout
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.custody import TeamCustodyService
from team_services.team_view import TEAM_VIEW_RECORD, TeamViewTaskWriter, team_view_task_body, team_view_task_key
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
    _FakeClock,
    _FakeJetStreamMsg,
    example_identity,
)
from custom_messages.wire.kinds import PROTOCOL

NOW = FIXTURE_NOW


class _EmptyAttachments:
    def resolve(self, _content: object, *, person_id: str | None) -> tuple[Any, ...]:
        _ = person_id
        return ()


class _SimpleIdGen:
    def __init__(self) -> None:
        self._n = 0

    def next_id(self, prefix: str = "id") -> str:
        self._n += 1
        return f"{prefix}_{self._n}"


class _WatchableKVEntry:
    def __init__(self, key: str, value: bytes, revision: int) -> None:
        self.key = key
        self.value = value
        self.revision = revision


class _WatchableKVBucket:
    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, bytes]] = {}
        self.next_rev = 1
        self._watchers: list[asyncio.Queue[Optional[tuple[str, Optional[bytes]]]]] = []
        self.get_calls = 0

    async def put(self, key: str, value: bytes) -> int:
        rev = self.next_rev
        self.next_rev += 1
        self.entries[key] = (rev, value)
        for q in list(self._watchers):
            await q.put((key, value))
        return rev

    async def get(self, key: str) -> _WatchableKVEntry:
        self.get_calls += 1
        found = self.entries.get(key)
        if found is None:
            raise KeyNotFoundError()
        return _WatchableKVEntry(key, found[1], found[0])

    async def delete(self, key: str, *, last: Optional[int] = None) -> None:
        found = self.entries.get(key)
        if found is None:
            raise KeyNotFoundError()
        if last is not None and found[0] != last:
            raise KeyWrongLastSequenceError()
        del self.entries[key]
        for q in list(self._watchers):
            await q.put((key, None))

    def subscribe(self) -> asyncio.Queue[Optional[tuple[str, Optional[bytes]]]]:
        q: asyncio.Queue[Optional[tuple[str, Optional[bytes]]]] = asyncio.Queue()
        self._watchers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[Optional[tuple[str, Optional[bytes]]]]) -> None:
        if q in self._watchers:
            self._watchers.remove(q)


class _WatchableJetStream:
    def __init__(self) -> None:
        self.buckets: dict[str, _WatchableKVBucket] = {}
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def key_value(self, name: str) -> _WatchableKVBucket:
        return self.buckets.setdefault(name, _WatchableKVBucket())

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout: float = 5.0,
    ) -> Any:
        _ = timeout
        self.published.append((subject, payload, dict(headers or {})))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


class _WatchableStateRecords(StateRecords):
    """In-memory ``StateRecords`` supporting ``keys``, ``read_report``, and ``watch``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.watch_opens = 0
        self.close_next_watch_after_init = False

    async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
        bucket = await self._js.key_value(self._bucket_name(record, team=team))
        return sorted(k for k in bucket.entries if k.startswith(prefix))

    async def watch(
        self,
        record: str,
        keys: str = ">",
        *,
        team: Optional[str] = None,
        caught_up: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[tuple[str, Optional[bytes]]]:
        self.watch_opens += 1
        bucket = await self._js.key_value(self._bucket_name(record, team=team))
        prefix = keys[:-1] if keys.endswith("*") else ("" if keys == ">" else keys)
        q = bucket.subscribe()
        try:
            for key, (_rev, val) in list(bucket.entries.items()):
                if not prefix or key.startswith(prefix):
                    yield key, val
            if caught_up is not None:
                caught_up.set()
            if self.close_next_watch_after_init:
                self.close_next_watch_after_init = False
                return
            while True:
                item = await q.get()
                if item is None:
                    return
                key, val = item
                if not prefix or key.startswith(prefix):
                    yield key, val
        finally:
            bucket.unsubscribe(q)


def _setup_gateway_with_team_view(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    person_map: Optional[dict[str, str]] = None,
    admin_targets_resolver: Any = None,
) -> dict[str, Any]:
    trust, gw_id, lead_id, _nc, gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3)
    # Add second lead session on lead_host for multi-lead takeover tests.
    from custom_messages.wire.trust import sign_state

    lead2_session = sign_state(
        {
            "record": "agent_session",
            "protocol": PROTOCOL,
            "key": f"session.{INSTALLATION}.{TEAM}.s-lead-2",
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": services_id.certificate.runtime,
                "membership_epoch": services_id.certificate.membership_epoch,
                "key_id": services_id.keys.key_id,
            },
            "sequence": 1,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=7)),
            "body": {
                "session": "s-lead-2",
                "installation": INSTALLATION,
                "team": TEAM,
                "agent": "lead_2",
                "agent_type": next(iter(sorted(lead_id.certificate.agent_types))),
                "agent_role": "lead",
                "runtime": lead_id.certificate.runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(clock.now),
                "ends_at": format_timestamp(clock.now + timedelta(days=7)),
            },
        },
        services_id.keys.application_key,
    )
    trust.add(json.dumps(lead2_session, separators=(",", ":")).encode("utf-8"), now=clock.now)
    lead_id = lead_id.with_session("lead_2", "s-lead-2")

    persistent_trust = PersistentTrustStore(trust, tmp_path / "gw-trust.json")
    js = _WatchableJetStream()
    ts_records = _WatchableStateRecords(js, lambda: services_id, persistent_trust)
    gw_records = _WatchableStateRecords(js, lambda: gw_id, persistent_trust)

    db_path = str(tmp_path / "gw_tv.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
    custody_repo = TeamCustodyRepository(settings)
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    delivery_service = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
    request_service = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="default_sess"),
        sessions=state_repo,
        delivery=delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=_EmptyAttachments(),
        delivery_refs=delivery_refs,
    )
    unsolicited: list[Any] = []

    async def on_unsolicited(env: Any) -> None:
        unsolicited.append(env)

    manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="test-gw",
            user_display_name="Tester",
            team_id=TEAM,
            manager_named_agent_type="TeamLead",
            response_route="gateway_response",
            initial_manager_id="lead",
            leftover_attempts=2,
            leftover_retry_seconds=0.01,
        ),
        id_generator=_SimpleIdGen(),
        logger=logging.getLogger("test.gateway.team_view"),
        on_unsolicited=on_unsolicited,
    )
    gw_outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"gateway:{TEAM}:{gw_id.runtime}",
        identity_provider=lambda: gw_id,
        clock=clock,
        partitions=8,
    )
    ts_outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: services_id,
        clock=clock,
        partitions=8,
    )
    writer = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: ts_records,
        repository=custody_repo,
        clock=lambda: clock.now,
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=writer,
        outbox_fn=lambda: ts_outbox,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )
    team_view_tasks = GatewayTeamViewTasks(
        TEAM,
        records_fn=lambda: gw_records,
        trust_fn=lambda: persistent_trust,
        clock=lambda: clock.now,
    )
    resolved_persons = person_map or {"p-alice11111111111111111": "usr_alice"}
    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM,
        edge_ids=("web",),
        outbox=gw_outbox,
        replay_ledger=replay_ledger,
        projection=projection,
        requests=request_service,
        manager_client=manager_client,
        identity_provider=lambda: gw_id,
        admin_targets_resolver=admin_targets_resolver or (lambda: ()),
        person_id_resolver=lambda pref: resolved_persons.get(pref),
        team_view_tasks=team_view_tasks,
        clock=clock,
    )
    return {
        "trust": trust,
        "persistent_trust": persistent_trust,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "worker_id": worker_id,
        "services_id": services_id,
        "gw_live": gw_live,
        "lead_live": lead_live,
        "js": js,
        "ts_records": ts_records,
        "gw_records": gw_records,
        "state_repo": state_repo,
        "request_service": request_service,
        "delivery_service": delivery_service,
        "delivery_refs": delivery_refs,
        "projection": projection,
        "manager_client": manager_client,
        "unsolicited": unsolicited,
        "custody_repo": custody_repo,
        "writer": writer,
        "custody_service": custody_service,
        "team_view_tasks": team_view_tasks,
        "bridge": bridge,
        "gw_outbox": gw_outbox,
        "replay_ledger": replay_ledger,
    }


def _verify_edge_delivery(env: dict[str, Any], signed: Any, clock: _FakeClock) -> DurableDelivery:
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", env["gw_id"].runtime),
        trust=env["trust"],
        now=clock.now,
        replay=lambda _k: None,
        headers=signed.headers,
        stored_at=clock.now,
    )
    admission = ReplayAdmission.from_verified(f"gateway:{TEAM}", verified, now=clock.now)
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=None,
        stored_at=clock.now,
        arrived_on=signed.subject,
    )


def test_gateway_team_view_tasks_watch_verify_refresh_and_reconnect_purge(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """GatewayTeamViewTasks watches signed records, rejects spoofed/mismatched/stale records,
    purges keys deleted while disconnected, and falls back to direct read_report on miss/refresh."""

    clock = _FakeClock(NOW)
    env = _setup_gateway_with_team_view(tmp_path, clock)
    js: _WatchableJetStream = env["js"]
    ts_records: _WatchableStateRecords = env["ts_records"]
    gw_records: _WatchableStateRecords = env["gw_records"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    writer: TeamViewTaskWriter = env["writer"]
    tasks_view: GatewayTeamViewTasks = env["team_view_tasks"]
    bucket_name = f"UA1_TEAM_VIEW_{TEAM}"

    async def _run() -> None:
        # 1. Direct read_report fallback before watch starts.
        _, row1, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_tv_1",
                root_task_id="task_tv_1",
                parent_task_id=None,
                request_id="req_tv_1",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_tv_1",
                authority_token=None,
                person_ref="p-alice11111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
            )
        )
        assert row1 is not None
        assert await writer.sync_record(row1, now=clock.now)

        assert tasks_view.cached_task("task_tv_1") is None
        fetched = await tasks_view.lookup_task("task_tv_1")
        assert fetched is not None
        assert fetched.task_id == "task_tv_1"
        assert fetched.state == "not_started"
        assert fetched.holder is None
        assert tasks_view.cached_task("task_tv_1") == fetched

        # 2. Claim task -> KV updated; stale cache refreshes when refresh=True is requested.
        clock.advance(2)
        claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_tv_1",
            claimant_agent_id="lead",
            claimant_runtime_id=env["lead_id"].runtime,
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert claim.decision == "confirmed" and claim.record is not None
        assert await writer.sync_record(claim.record, now=clock.now)

        # Without refresh, cached snapshot is still old; with refresh=True, direct read_report picks up holder.
        assert tasks_view.cached_task("task_tv_1") is not None
        assert tasks_view.cached_task("task_tv_1").holder is None  # type: ignore[union-attr]
        refreshed = await tasks_view.lookup_task("task_tv_1", refresh=True)
        assert refreshed is not None
        assert refreshed.holder == "lead"
        assert refreshed.custody_token == 1
        assert refreshed.state == "accepted"

        # 3. Spoofed signer (lead_host instead of team_services) and mismatched bucket key are refused.
        bucket = await js.key_value(bucket_name)
        lead_records = _WatchableStateRecords(js, lambda: env["lead_id"], env["persistent_trust"])
        bad_key = team_view_task_key(TEAM, "task_spoof_signer")
        spoof_doc = lead_records.signed(
            TEAM_VIEW_RECORD,
            bad_key,
            {
                "entry": "task",
                "task_id": "task_spoof_signer",
                "request_id": "req_spoof",
                "number": 1,
                "requester": "web",
                "state": "accepted",
                "holder": "lead",
                "custody_token": 1,
                "since": format_timestamp(clock.now),
            },
            sequence=rising_sequence(0, clock.now),
            issued_at=clock.now,
        )
        await bucket.put(bad_key, json.dumps(spoof_doc, separators=(",", ":")).encode("utf-8"))
        with caplog.at_level(logging.WARNING):
            assert await tasks_view.lookup_task("task_spoof_signer") is None
        assert "event=gateway_team_view_task_refused" in caplog.text

        # Valid team_services signature for task_A stored under task_B's key is refused by key-hash check.
        mismatched_key = team_view_task_key(TEAM, "task_target_b")
        mismatched_doc = ts_records.signed(
            TEAM_VIEW_RECORD,
            mismatched_key,
            {
                "entry": "task",
                "task_id": "task_real_a",
                "request_id": "req_a",
                "number": 1,
                "requester": "web",
                "state": "accepted",
                "holder": "lead",
                "custody_token": 1,
                "since": format_timestamp(clock.now),
            },
            sequence=rising_sequence(0, clock.now),
            issued_at=clock.now,
        )
        await bucket.put(mismatched_key, json.dumps(mismatched_doc, separators=(",", ":")).encode("utf-8"))
        assert await tasks_view.lookup_task("task_target_b") is None
        assert tasks_view.cached_task("task_real_a") is None

        # 4. Stale sequence replay cannot overwrite newer cached state.
        stale_doc = ts_records.signed(
            TEAM_VIEW_RECORD,
            team_view_task_key(TEAM, "task_tv_1"),
            team_view_task_body(row1),
            sequence=refreshed.sequence - 1,
            issued_at=clock.now,
        )
        await bucket.put(
            team_view_task_key(TEAM, "task_tv_1"),
            json.dumps(stale_doc, separators=(",", ":")).encode("utf-8"),
        )
        after_stale = await tasks_view.lookup_task("task_tv_1", refresh=True)
        assert after_stale is not None and after_stale.holder == "lead"

        # Restore valid latest entry for task_tv_1 before watch test.
        clock.advance(2)
        assert await writer.sync_record(claim.record, now=clock.now, force=True)

        # 5. Watch loop populates live updates, handles deletes, and purges keys removed while disconnected.
        stop = asyncio.Event()
        fake_host = SimpleNamespace(records=gw_records, trust=env["persistent_trust"], clock=lambda: clock.now)
        gw_records.close_next_watch_after_init = True
        watch_task = asyncio.create_task(tasks_view.run(fake_host, stop))
        await asyncio.wait_for(tasks_view.ready.wait(), timeout=2.0)
        assert tasks_view.cached_task("task_tv_1") is not None

        # Delete task_tv_1 directly from bucket between watch 1 closing and watch 2 opening.
        del bucket.entries[team_view_task_key(TEAM, "task_tv_1")]
        # Wait for watch 2 to reopen and reconcile.
        for _ in range(40):
            if gw_records.watch_opens >= 2 and tasks_view.cached_task("task_tv_1") is None:
                break
            await asyncio.sleep(0.05)
        assert gw_records.watch_opens >= 2
        assert tasks_view.cached_task("task_tv_1") is None

        stop.set()
        await asyncio.wait_for(watch_task, timeout=2.0)

    asyncio.run(_run())


def test_gateway_holder_enforcement_task_result_question_notify_report_and_receipt_cleanup(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Gateway enforces UA1_TEAM_VIEW_<team> holders across task.result, task.question,
    person.notify, and task.report, emits signed delivery.refused frames on mismatch,
    avoids copy-first races until delivery.receipt, and restricts unbacked tasks to scheduled targets."""

    clock = _FakeClock(NOW)
    env = _setup_gateway_with_team_view(tmp_path, clock)
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    writer: TeamViewTaskWriter = env["writer"]
    custody_service: TeamCustodyService = env["custody_service"]
    state_repo = env["state_repo"]
    refs: DeliveryRefs = env["delivery_refs"]
    js: _WatchableJetStream = env["js"]

    # Seed Alice's interactive chat session, gateway request, and one scheduled target.
    state_repo.upsert_session(
        session_key="web:alice",
        channel_name="web",
        user_id="usr_alice",
        chat_id="chat_alice",
        conversation_id="conv_alice",
        last_task_id="task_alice_root",
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    alice_ref = refs.ref("web:alice")
    state_repo.upsert_session(
        session_key="tg:alice_sched",
        channel_name="telegram",
        user_id="usr_alice",
        chat_id="chat_alice_sched",
        conversation_id="conv_alice_sched",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    sched_ref = refs.ref("tg:alice_sched")
    state_repo.upsert_scheduled_target(
        scheduled_job_id="sched_daily_1",
        session_key="tg:alice_sched",
        conversation_id="conv_alice_sched",
        owner_canonical_user_id="usr_alice",
    )
    env["request_service"].record(
        correlation_id="corr_alice_1",
        session_key="web:alice",
        request_kind="interactive",
        request_text="Help me",
        conversation_id="conv_alice",
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id="usr_alice",
        active_task_id="task_alice_root",
        run_state="running",
    )
    alice_sess = SimpleNamespace(session_key="web:alice", conversation_id="conv_alice")
    sched_sess = SimpleNamespace(session_key="tg:alice_sched", conversation_id="conv_alice_sched")

    async def _run() -> None:
        # 1. Seed queued custody row and mirror not_started into UA1_TEAM_VIEW_<team>.
        _, row_q, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_alice_root",
                root_task_id="task_alice_root",
                parent_task_id=None,
                request_id="req_alice_1",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_req_1",
                authority_token=None,
                person_ref="p-alice11111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
                delivery_ref=alice_ref,
                conversation_id=alice_sess.conversation_id,
            )
        )
        assert row_q is not None
        assert await writer.sync_record(row_q, now=clock.now)
        # Prime gateway cache with stale not_started entry (holder=None) to exercise watch-lag refresh.
        stale_cached = await env["team_view_tasks"].lookup_task("task_alice_root")
        assert stale_cached is not None and stale_cached.holder is None

        # Lead claims task -> UA1_TEAM_VIEW_<team> updated to holder='lead', custody_token=1.
        clock.advance(2)
        claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_alice_root",
            claimant_agent_id="lead",
            claimant_runtime_id=env["lead_id"].runtime,
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert claim.decision == "confirmed" and claim.record is not None
        assert await writer.sync_record(claim.record, now=clock.now)

        # 2. Non-holder (lead_2) task.result refused via real Protocol1DurableReceiver -> emits signed delivery.refused!
        wrong_lead_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_root",
                "sequence": 1,
                "delivery_ref": alice_ref,
                "conversation_id": alice_sess.conversation_id,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "spoof"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead_2",
        )
        rx = Protocol1DurableReceiver(
            spec=DurableConsumerSpec(
                name="p1:edge:test",
                stream=f"UA1_EDGE_WORK_{TEAM}",
                consumer=f"edge~{TEAM}~web",
                max_deliver=5,
                ack_wait_seconds=60.0,
            ),
            js=js,
            live=env["gw_live"],
            receiver=Receiver(INSTALLATION, TEAM, "edge", "web", env["gw_id"].runtime),
            handler=bridge.handle_edge_delivery,
            replay_ledger=env["replay_ledger"],
            dead_letter_setter=SimpleNamespace(set_aside=lambda *a, **kw: None),  # type: ignore[arg-type]
            outbox=env["gw_outbox"],
        )
        published_before = len(js.published)
        msg_wrong_lead = _FakeJetStreamMsg(
            subject=wrong_lead_res.subject,
            data=wrong_lead_res.frame_bytes,
            headers=wrong_lead_res.headers,
            stream=rx.spec.stream,
            seq=1,
            timestamp=clock.now,
        )
        with caplog.at_level(logging.WARNING):
            await rx._handle_message(msg_wrong_lead)
        assert msg_wrong_lead.is_acked
        assert "event=gateway_edge_holder_refused" in caplog.text
        assert len(js.published) == published_before + 1
        refused_subject, refused_bytes, _ = js.published[-1]
        refused_doc = json.loads(refused_bytes.decode("utf-8"))
        assert refused_doc["kind"] == "delivery.refused"
        assert refused_doc["audience"]["id"] == "lead_2"
        assert refused_doc["body"]["reason"] == "not_holder"
        assert refused_doc["body"]["task_id"] == "task_alice_root"
        assert refused_doc["body"]["current_custody_token"] == 1
        assert "lead_2" in refused_subject or "control" in refused_subject

        # 3. Holder (lead) with stale custody_token=2 refused with stale_custody!
        stale_tok_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_root",
                "sequence": 2,
                "delivery_ref": alice_ref,
                "conversation_id": alice_sess.conversation_id,
                "outcome": {"state": "completed", "custody_token": 2, "answer": {"form": "text", "text": "stale"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        with pytest.raises(DeliveryRefused) as exc_stale:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, stale_tok_res, clock))
        assert exc_stale.value.reason == "stale_custody"
        assert exc_stale.value.current_custody_token == 1

        # 4. Non-holder task.question, person.notify, and task.report are all refused with not_holder.
        wrong_q = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.question",
            team=TEAM,
            body={
                "question_id": "q_wrong_lead_1",
                "task_id": "task_alice_root",
                "sequence": 1,
                "delivery_ref": alice_ref,
                "text": "Spoofed question",
                "can_answer": "person",
                "purpose": {"type": "input", "allow_free_text": True},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead_2",
        )
        with pytest.raises(DeliveryRefused) as exc_q:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, wrong_q, clock))
        assert exc_q.value.reason == "not_holder"

        wrong_notify = sign_durable_frame(
            identity=env["lead_id"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_wrong_lead_1",
                "task_id": "task_alice_root",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
                "text": "Spoofed notice",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "spoof"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead_2",
        )
        with pytest.raises(DeliveryRefused) as exc_n:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, wrong_notify, clock))
        assert exc_n.value.reason == "not_holder"

        # Non-holder task.report arriving at handle_edge_delivery refuses with not_holder + structured log.
        from custom_messages.wire.frame import ReplayKey, VerifiedFrame
        from custom_messages.wire.models import TaskReportBody

        fake_report_delivery = DurableDelivery(
            verified=VerifiedFrame(
                frame=SimpleNamespace(  # type: ignore[arg-type]
                    kind="task.report",
                    message_id="0193748a-0000-7000-8000-000000000901",
                    issuer=SimpleNamespace(runtime=env["worker_id"].runtime, agent="worker_1"),
                ),
                body=TaskReportBody.model_construct(task_id="task_alice_root", report_id="rep_1"),
                certificate=env["worker_id"].certificate,
                session=SimpleNamespace(agent_role="worker"),  # type: ignore[arg-type]
                authority=None,
                replay_key=ReplayKey(INSTALLATION, env["worker_id"].runtime, 1, "0193748a-0000-7000-8000-000000000901"),
                frame_digest="d",
                raw={"body": {"task_id": "task_alice_root", "report_id": "rep_1"}},
            ),
            admission=None,  # type: ignore[arg-type]
            message=None,
            stored_at=clock.now,
            arrived_on="work.edge.web",
        )
        with pytest.raises(DeliveryRefused) as exc_rep:
            await bridge.handle_edge_delivery(fake_report_delivery)
        assert exc_rep.value.reason == "not_holder"

        # 5. Legitimate holder task.question succeeds (even starting from stale watch cache!).
        ok_q = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.question",
            team=TEAM,
            body={
                "question_id": "q_legit_lead_1",
                "task_id": "task_alice_root",
                "sequence": 1,
                "delivery_ref": alice_ref,
                "text": "Confirm?",
                "can_answer": "person",
                "purpose": {"type": "input", "allow_free_text": True},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_q, clock)) is ReplayStatus.NEW

        # 6. Copy-first terminal task.result: team_services transitions to completed keeping holder+token
        #    until delivery.receipt; gateway verifies holder+token and delivers cleanly!
        clock.advance(2)
        term_res = custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id="task_alice_root",
            sender_agent_id="lead",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=clock.now,
        )
        assert term_res.applied and term_res.record is not None
        assert await writer.sync_record(term_res.record, now=clock.now)

        ok_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_root",
                "sequence": 3,
                "delivery_ref": alice_ref,
                "conversation_id": alice_sess.conversation_id,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Done!"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_res, clock)) is ReplayStatus.NEW

        # 7. delivery.receipt deletes UA1_TEAM_VIEW_<team> entry; subsequent task.result for this
        #    known gateway request is now refused with not_holder!
        clock.advance(1)
        await custody_service.handle_delivery_receipt_cleanup("task_alice_root", now=clock.now)
        assert await env["team_view_tasks"].lookup_task("task_alice_root", refresh=True) is None

        post_receipt_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_root",
                "sequence": 4,
                "delivery_ref": alice_ref,
                "conversation_id": alice_sess.conversation_id,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Late dup"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        with pytest.raises(DeliveryRefused) as exc_post:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, post_receipt_res, clock))
        assert exc_post.value.reason == "not_holder"

        # 8. team_services edge-failure task.result bypasses agent holder check:
        #    (a) For already-completed task_alice_root, it bypasses holder refusal and is
        #        deduplicated cleanly by durable terminal-result tracking without overwriting step 6.
        ts_fail_res = sign_durable_frame(
            identity=env["services_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_root",
                "sequence": 5,
                "delivery_ref": alice_ref,
                "conversation_id": alice_sess.conversation_id,
                "outcome": {
                    "state": "failed",
                    "custody_token": 1,
                    "failure": {"category": "error", "message": "custody timeout"},
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ts_fail_res, clock)) is ReplayStatus.DUPLICATE
        assert env["request_service"].get_terminal_result_message_id(active_task_id="task_alice_root") == ok_res.message_id

        #    (b) For a fresh unanswered gateway request with no UA1_TEAM_VIEW entry, an agent
        #        task.result is refused with not_holder while team_services delivers cleanly.
        env["request_service"].record(
            correlation_id="corr_alice_timeout",
            session_key="web:alice",
            request_kind="interactive",
            request_text="Timed out request",
            conversation_id="conv_alice_timeout",
            followup_to_task_id=None,
            status="pending",
            owner_canonical_user_id="usr_alice",
            active_task_id="task_alice_timeout",
            run_state="running",
        )
        lead_unheld_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_timeout",
                "sequence": 1,
                "delivery_ref": alice_ref,
                "conversation_id": "conv_alice_timeout",
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "No holder"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        with pytest.raises(DeliveryRefused) as exc_unheld:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, lead_unheld_res, clock))
        assert exc_unheld.value.reason == "not_holder"

        ts_timeout_res = sign_durable_frame(
            identity=env["services_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_alice_timeout",
                "sequence": 1,
                "delivery_ref": alice_ref,
                "conversation_id": "conv_alice_timeout",
                "outcome": {
                    "state": "failed",
                    "custody_token": 1,
                    "failure": {"category": "error", "message": "custody timeout"},
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ts_timeout_res, clock)) is ReplayStatus.NEW
        assert (
            env["request_service"].get_terminal_result_message_id(active_task_id="task_alice_timeout")
            == ts_timeout_res.message_id
        )

        # 9. Local permit-backed scheduled task (not in UA1_TEAM_VIEW, not in gateway_requests):
        #    permitted ONLY on gateway_scheduled_targets, refused on interactive chat!
        sched_ok_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_local_sched_1",
                "sequence": 1,
                "delivery_ref": sched_ref,
                "conversation_id": sched_sess.conversation_id,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Cron ok"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, sched_ok_res, clock)) is ReplayStatus.NEW

        unbacked_chat_res = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "task_local_sched_2",
                "sequence": 1,
                "delivery_ref": alice_ref,
                "conversation_id": alice_sess.conversation_id,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "No custody"}},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        with pytest.raises(DeliveryRefused) as exc_unbacked:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, unbacked_chat_res, clock))
        assert exc_unbacked.value.reason == "not_holder"

    asyncio.run(_run())


def test_gateway_holder_enforcement_credential_and_tool_setup_requests(tmp_path: Path) -> None:
    """credential.form.request and tool.setup.request enforce UA1_TEAM_VIEW_<team> root holder
    checks while allowing the holding lead to relay an escalated worker subtask."""

    clock = _FakeClock(NOW)
    env = _setup_gateway_with_team_view(tmp_path, clock)
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    custody_repo: TeamCustodyRepository = env["custody_repo"]
    writer: TeamViewTaskWriter = env["writer"]
    state_repo = env["state_repo"]
    refs: DeliveryRefs = env["delivery_refs"]

    state_repo.upsert_session(
        session_key="web:alice",
        channel_name="web",
        user_id="usr_alice",
        chat_id="chat_alice",
        conversation_id="conv_alice",
        last_task_id="task_form_root",
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    alice_ref = refs.ref("web:alice")
    env["request_service"].record(
        correlation_id="corr_form_1",
        session_key="web:alice",
        request_kind="interactive",
        request_text="Set up tool",
        conversation_id="conv_alice",
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id="usr_alice",
        active_task_id="task_form_root",
        run_state="running",
    )
    alice_auth = root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_form_root",
        request_id="req_form_1",
        issued=clock.now,
    )

    def _setup_body(setup_id: str, task_id: str) -> dict[str, Any]:
        return {
            "setup_request_id": setup_id,
            "task_id": task_id,
            "root_task_id": "task_form_root",
            "delivery_ref": alice_ref,
            "tool_id": "fn:github",
            "reason": "Connect GitHub",
            "setup": {"type": "sign_in", "owner": "person"},
        }

    def _cred_body(form_id: str, task_id: str) -> dict[str, Any]:
        return {
            "form_id": form_id,
            "task_id": task_id,
            "root_task_id": "task_form_root",
            "delivery_ref": alice_ref,
            "continue_task": True,
            "user_approved": True,
            "flow": {
                "type": "collect",
                "service_name": "github",
                "credential_key": "github_api",
                "display_name": "GitHub API Key",
                "purpose": "Access GitHub API",
                "store_target": "sealbox",
                "fields": [
                    {
                        "name": "api_key",
                        "required": True,
                        "kind": "token",
                        "visibility": "secret",
                        "value_source": "user_input",
                        "label": "API Key",
                    }
                ],
            },
        }

    async def _run() -> None:
        # 1. Missing UA1_TEAM_VIEW_<team> entry for known gateway request -> refused with not_holder.
        setup_frame = sign_durable_frame(
            identity=env["lead_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=_setup_body("setup_req_1", "task_form_root"),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=alice_auth,
            issued_at=clock.now,
            agent="lead",
        )
        with pytest.raises(DeliveryRefused) as exc_missing:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, setup_frame, clock))
        assert exc_missing.value.reason == "not_holder"

        # 2. Seed root task held by 'lead' and delegated subtask held by 'worker_1' in UA1_TEAM_VIEW.
        _, root_q, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_form_root",
                root_task_id="task_form_root",
                parent_task_id=None,
                request_id="req_form_1",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_form_root",
                authority_token=alice_auth,
                person_ref="p-alice11111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
            )
        )
        assert root_q is not None
        root_claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_form_root",
            claimant_agent_id="lead",
            claimant_runtime_id=env["lead_id"].runtime,
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert root_claim.record is not None
        assert await writer.sync_record(root_claim.record, now=clock.now)

        _, sub_q, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="subtask_form_1",
                root_task_id="task_form_root",
                parent_task_id="task_form_root",
                request_id="req_form_1",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="agent",
                target_id="worker_1",
                dispatch_message_id="msg_form_sub",
                authority_token=alice_auth,
                person_ref="p-alice11111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
            )
        )
        assert sub_q is not None
        sub_claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="subtask_form_1",
            claimant_agent_id="worker_1",
            claimant_runtime_id=env["worker_id"].runtime,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert sub_claim.record is not None
        assert await writer.sync_record(sub_claim.record, now=clock.now)

        # 3. Non-holder lead_2 sending tool.setup.request or credential.form.request is refused!
        wrong_lead_setup = sign_durable_frame(
            identity=env["lead_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=_setup_body("setup_req_wrong", "subtask_form_1"),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=alice_auth,
            issued_at=clock.now,
            agent="lead_2",
        )
        with pytest.raises(DeliveryRefused) as exc_wrong_setup:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, wrong_lead_setup, clock))
        assert exc_wrong_setup.value.reason == "not_holder"

        wrong_lead_cred = sign_durable_frame(
            identity=env["lead_id"],
            kind="credential.form.request",
            team=TEAM,
            body=_cred_body("cred_req_wrong", "task_form_root"),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=alice_auth,
            issued_at=clock.now,
            agent="lead_2",
        )
        with pytest.raises(DeliveryRefused) as exc_wrong_cred:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, wrong_lead_cred, clock))
        assert exc_wrong_cred.value.reason == "not_holder"

        # 4. Holding lead relaying escalated worker subtask succeeds (root_task_id holder is 'lead'!).
        ok_sub_setup = sign_durable_frame(
            identity=env["lead_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=_setup_body("setup_req_ok", "subtask_form_1"),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=alice_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_sub_setup, clock)) is ReplayStatus.NEW

        ok_cred = sign_durable_frame(
            identity=env["lead_id"],
            kind="credential.form.request",
            team=TEAM,
            body=_cred_body("cred_req_ok", "task_form_root"),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=alice_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_cred, clock)) is ReplayStatus.NEW

    asyncio.run(_run())


def test_gateway_message_host_observe_team_tasks_starts_with_host(tmp_path: Path) -> None:
    """GatewayMessageHost.observe_team_tasks starts team_view_tasks.run alongside keep_up."""

    layout = InstanceLayout(tmp_path / "inst")
    mh = GatewayMessageHost(layout=layout, team=TEAM, edges={TEAM: ("web",)})
    started: list[Any] = []

    class _FakeTasksView:
        async def run(self, host: Any, stop: asyncio.Event) -> None:
            started.append(host)
            await stop.wait()

    class _FakeInnerHost:
        async def start(self, *, report: bool = False) -> None:
            _ = report

        async def publish_liveness(self, state: str) -> None:
            _ = state

        async def keep_up(self, stop: asyncio.Event) -> None:
            await stop.wait()

    mh.observe_team_tasks(_FakeTasksView())
    mh.host = _FakeInnerHost()  # type: ignore[assignment]

    async def _run() -> None:
        task = asyncio.create_task(mh._run())
        await asyncio.wait_for(mh._ready.wait(), timeout=2.0)
        for _ in range(20):
            if started:
                break
            await asyncio.sleep(0.01)
        assert started == [mh.host]
        mh._stop.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(_run())


def test_c17_lead_relayed_escalated_subtask_and_internal_review_notices_and_local_schedule_forms(
    tmp_path: Path,
) -> None:
    """C17: lead person.notify for escalated worker subtasks / internal reviews and local-schedule escalated forms."""

    async def _run() -> None:
        clock = _FakeClock(NOW)
        env = _setup_gateway_with_team_view(tmp_path, clock)
        bridge = env["bridge"]
        custody_repo = env["custody_repo"]
        writer = env["writer"]
        state_repo = env["state_repo"]
        state_repo.upsert_session(
            session_key="web:alice",
            channel_name="web",
            user_id="usr_alice",
            chat_id="chat_alice",
            conversation_id="conv_alice",
            last_task_id="task_c17_root",
            manager_agent_id="lead",
            owner_canonical_user_id="usr_alice",
        )
        alice_sess = SimpleNamespace(session_key="web:alice", conversation_id="conv_alice")
        alice_ref = env["delivery_refs"].ref("web:alice")

        # Interactive root request held by 'lead'.
        env["request_service"].record(
            correlation_id="corr_c17_root",
            session_key=alice_sess.session_key,
            request_kind="interactive",
            request_text="Run C17 task",
            conversation_id=alice_sess.conversation_id,
            followup_to_task_id=None,
            status="pending",
            owner_canonical_user_id="usr_alice",
            active_task_id="task_c17_root",
            run_state="running",
        )
        _, root_q, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_c17_root",
                root_task_id="task_c17_root",
                parent_task_id=None,
                request_id="req_c17_root",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_c17_root",
                authority_token=None,
                person_ref="p-alice11111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
                delivery_ref=alice_ref,
                conversation_id=alice_sess.conversation_id,
            )
        )
        assert root_q is not None
        root_claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_c17_root",
            claimant_agent_id="lead",
            claimant_runtime_id=env["lead_id"].runtime,
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert root_claim.record is not None
        assert await writer.sync_record(root_claim.record, now=clock.now)

        # Escalated worker subtask under task_c17_root: holder is worker_1, requester is lead.
        _, sub_q, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="subtask_c17_1",
                root_task_id="task_c17_root",
                parent_task_id="task_c17_root",
                request_id="req_c17_root",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id="msg_c17_sub_1",
                authority_token=None,
                person_ref="p-alice11111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
            )
        )
        assert sub_q is not None
        sub_claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="subtask_c17_1",
            claimant_agent_id="worker_1",
            claimant_runtime_id=env["worker_id"].runtime,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert sub_claim.record is not None
        assert await writer.sync_record(sub_claim.record, now=clock.now)

        root_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref="p-alice11111111111111111",
            root_task_id="task_c17_root",
            request_id="req_c17_root",
            issued=clock.now,
        )

        # 1a. Holding lead sends person.notify naming escalated worker subtask -> ACCEPTED!
        notify_sub = sign_durable_frame(
            identity=env["lead_id"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_c17_sub",
                "task_id": "subtask_c17_1",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
                "conversation_id": alice_sess.conversation_id,
                "text": "Workflow opened for worker setup.",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "setup_workflow"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=root_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, notify_sub, clock)) is ReplayStatus.NEW

        # 1b. Holding lead sends person.notify from local internal review task absent from UA1_TEAM_VIEW -> ACCEPTED!
        notify_review = sign_durable_frame(
            identity=env["lead_id"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_c17_review",
                "task_id": "interruption_review_abc123",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
                "conversation_id": alice_sess.conversation_id,
                "text": "Worker interruption review complete.",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "manager_review"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=root_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, notify_review, clock)) is ReplayStatus.NEW

        # 1c. Non-holder lead_2 sending person.notify with same root_task authority -> REFUSED not_holder!
        notify_wrong_lead = sign_durable_frame(
            identity=env["lead_id"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_c17_wrong",
                "task_id": "subtask_c17_1",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
                "conversation_id": alice_sess.conversation_id,
                "text": "Spoofed notice.",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "spoof"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=root_auth,
            issued_at=clock.now,
            agent="lead_2",
        )
        with pytest.raises(DeliveryRefused) as exc_wrong_n:
            await bridge.handle_edge_delivery(_verify_edge_delivery(env, notify_wrong_lead, clock))
        assert exc_wrong_n.value.reason == "not_holder"

        # 2. Local scheduled run: root_task_id has NO UA1_TEAM_VIEW entry and NO gateway_requests row,
        # while the escalated worker subtask IS in UA1_TEAM_VIEW (holder=worker_1, requester=lead).
        env["state_repo"].upsert_scheduled_target(
            scheduled_job_id="sched_c17_job",
            session_key=alice_sess.session_key,
            conversation_id=alice_sess.conversation_id,
            owner_canonical_user_id="usr_alice",
        )
        _, sched_sub_q, _ = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="subtask_c17_sched",
                root_task_id="task_c17_local_sched_root",
                parent_task_id="task_c17_local_sched_root",
                request_id="schedule_run_c17",
                task_number=3,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id="msg_c17_sched_sub",
                authority_token=None,
                person_ref="p-alice11111111111111111",
                schedule_id="sched_c17_job",
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
            )
        )
        assert sched_sub_q is not None
        sched_sub_claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="subtask_c17_sched",
            claimant_agent_id="worker_1",
            claimant_runtime_id=env["worker_id"].runtime,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert sched_sub_claim.record is not None
        assert await writer.sync_record(sched_sub_claim.record, now=clock.now)

        sched_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref="p-alice11111111111111111",
            root_task_id="task_c17_local_sched_root",
            request_id="schedule_run_c17",
            issued=clock.now,
        )
        sched_setup_body = {
            "setup_request_id": "setup_c17_sched",
            "task_id": "subtask_c17_sched",
            "root_task_id": "task_c17_local_sched_root",
            "delivery_ref": alice_ref,
            "tool_id": "fn:github",
            "reason": "Connect GitHub",
            "setup": {"type": "sign_in", "owner": "person"},
        }
        sched_cred_body = {
            "form_id": "cred_c17_sched",
            "task_id": "subtask_c17_sched",
            "root_task_id": "task_c17_local_sched_root",
            "delivery_ref": alice_ref,
            "continue_task": True,
            "user_approved": True,
            "flow": {
                "type": "collect",
                "service_name": "github",
                "credential_key": "github_api",
                "display_name": "GitHub API Key",
                "purpose": "Access GitHub API",
                "store_target": "sealbox",
                "fields": [
                    {
                        "name": "api_key",
                        "required": True,
                        "kind": "token",
                        "visibility": "secret",
                        "value_source": "user_input",
                        "label": "API Key",
                    }
                ],
            },
        }

        # Coordinating lead (requester of subtask_c17_sched) succeeds for setup, credential form, and scheduled notify!
        ok_sched_setup = sign_durable_frame(
            identity=env["lead_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=sched_setup_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=sched_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_sched_setup, clock)) is ReplayStatus.NEW

        ok_sched_cred = sign_durable_frame(
            identity=env["lead_id"],
            kind="credential.form.request",
            team=TEAM,
            body=sched_cred_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=sched_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_sched_cred, clock)) is ReplayStatus.NEW

        ok_sched_notify = sign_durable_frame(
            identity=env["lead_id"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "n_c17_sched_ok",
                "task_id": "subtask_c17_sched",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
                "conversation_id": alice_sess.conversation_id,
                "text": "Scheduled worker setup announced.",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "setup_workflow"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            authority=sched_auth,
            issued_at=clock.now,
            agent="lead",
        )
        assert await bridge.handle_edge_delivery(_verify_edge_delivery(env, ok_sched_notify, clock)) is ReplayStatus.NEW

        # Another lead (lead_2, neither holder nor requester) is still refused with not_holder!
        for kind, body in (
            ("tool.setup.request", {**sched_setup_body, "setup_request_id": "setup_c17_bad"}),
            ("credential.form.request", {**sched_cred_body, "form_id": "cred_c17_bad"}),
            (
                "person.notify",
                {
                    "notice_id": "n_c17_sched_bad",
                    "task_id": "subtask_c17_sched",
                    "recipient": {"type": "person", "delivery_ref": alice_ref},
                    "conversation_id": alice_sess.conversation_id,
                    "text": "Spoofed scheduled notice.",
                    "urgency": "normal",
                    "reason": {"source": "agent", "note": "spoof"},
                },
            ),
        ):
            bad_frame = sign_durable_frame(
                identity=env["lead_id"],
                kind=kind,
                team=TEAM,
                body=body,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
                authority=sched_auth,
                issued_at=clock.now,
                agent="lead_2",
            )
            with pytest.raises(DeliveryRefused) as exc_bad:
                await bridge.handle_edge_delivery(_verify_edge_delivery(env, bad_frame, clock))
            assert exc_bad.value.reason == "not_holder", f"Expected not_holder for {kind}"

    asyncio.run(_run())


def test_c18_team_view_sequences_bounded_for_deleted_keys_while_active_keys_protected(tmp_path: Path) -> None:
    """C18: deleted keys stay bounded by max_inactive_sequences while active keys retain monotonic sequence checks."""

    async def _run() -> None:
        clock = _FakeClock(NOW)
        env = _setup_gateway_with_team_view(tmp_path, clock)
        services_records = env["ts_records"]
        gw_records = env["gw_records"]
        trust = env["gw_live"].trust

        cache = GatewayTeamViewTasks(
            TEAM,
            records_fn=lambda: gw_records,
            trust_fn=lambda: trust,
            clock=clock,
            max_inactive_sequences=3,
        )

        def _put_task(task_id: str, seq: int, holder: str = "lead") -> tuple[str, bytes]:
            key = team_view_task_key(TEAM, task_id)
            doc = services_records.signed(
                TEAM_VIEW_RECORD,
                key,
                {
                    "entry": "task",
                    "task_id": task_id,
                    "request_id": f"req_{task_id}",
                    "number": 1,
                    "requester": "web",
                    "state": "accepted",
                    "holder": holder,
                    "custody_token": 1,
                    "custody_window": {"renewed_by": "host_record", "seconds": 300},
                    "since": format_timestamp(clock.now),
                },
                sequence=seq,
                issued_at=clock.now,
            )
            return key, doc

        # Insert 2 active tasks at sequence 5.
        for tid in ("active_1", "active_2"):
            k, doc = _put_task(tid, seq=5)
            await services_records.put(TEAM_VIEW_RECORD, k, doc)
            assert await cache.lookup_task(tid) is not None

        # Churn 10 short-lived tasks (insert then delete).
        bucket = await env["js"].key_value(f"UA1_TEAM_VIEW_{TEAM}")
        for idx in range(10):
            tid = f"churn_{idx}"
            k, doc = _put_task(tid, seq=1)
            await services_records.put(TEAM_VIEW_RECORD, k, doc)
            assert await cache.lookup_task(tid) is not None
            await bucket.delete(k)
            cache._delete_cached_key(k)

        # Inactive history and delete generations are strictly bounded at max_inactive_sequences=3,
        # while the 2 active keys remain intact in _sequences (total <= 2 + 3 = 5).
        assert len(cache._inactive_slots) == 3
        assert len(cache._delete_generations) == 3
        assert len(cache._sequences) == 5
        assert cache.cached_task("active_1") is not None
        assert cache.cached_task("active_2") is not None

        # Active key active_1 still enforces monotonic sequence protection (seq=4 < 5 is refused).
        k_active, stale_doc = _put_task("active_1", seq=4, holder="attacker")
        assert await cache._verify_and_cache_raw(k_active, json.dumps(stale_doc).encode("utf-8")) is None
        cached_active = cache.cached_task("active_1")
        assert cached_active is not None and cached_active.holder == "lead" and cached_active.sequence == 5

    asyncio.run(_run())


def test_c19_concurrent_lookup_task_read_report_cannot_resurrect_watch_deleted_key(tmp_path: Path) -> None:
    """C19: interleaving direct lookup_task read_report with a watch delete never resurrects a deleted key."""

    async def _run() -> None:
        clock = _FakeClock(NOW)
        env = _setup_gateway_with_team_view(tmp_path, clock)
        services_records = env["ts_records"]
        gw_records = env["gw_records"]
        trust = env["gw_live"].trust

        def _make_doc(task_id: str, seq: int, holder: str = "lead") -> tuple[str, bytes]:
            key = team_view_task_key(TEAM, task_id)
            doc = services_records.signed(
                TEAM_VIEW_RECORD,
                key,
                {
                    "entry": "task",
                    "task_id": task_id,
                    "request_id": f"req_{task_id}",
                    "number": 1,
                    "requester": "web",
                    "state": "accepted",
                    "holder": holder,
                    "custody_token": 1,
                    "custody_window": {"renewed_by": "host_record", "seconds": 300},
                    "since": format_timestamp(clock.now),
                },
                sequence=seq,
                issued_at=clock.now,
            )
            return key, doc

        # Case A (cached key) & Case B (cache-miss key): read_report fetches pre-delete record,
        # pauses before returning while watch processes the delete, then resumes.
        bucket = await env["js"].key_value(f"UA1_TEAM_VIEW_{TEAM}")
        for task_id, prime_cache in (("task_c19_cached", True), ("task_c19_miss", False)):
            key, doc_seq1 = _make_doc(task_id, seq=1)
            raw_seq1 = json.dumps(doc_seq1).encode("utf-8")
            await services_records.put(TEAM_VIEW_RECORD, key, doc_seq1)

            read_started = asyncio.Event()
            allow_read_return = asyncio.Event()
            real_read_report = gw_records.read_report

            async def _paused_read_report(record: str, k: str, *, now: Any = None, _k: str = key) -> Any:
                result = await real_read_report(record, k, now=now)
                if k == _k:
                    read_started.set()
                    await allow_read_return.wait()
                return result

            cache = GatewayTeamViewTasks(
                TEAM,
                records_fn=lambda: gw_records,
                trust_fn=lambda: trust,
                clock=clock,
            )
            if prime_cache:
                assert await cache._verify_and_cache_raw(key, raw_seq1) is not None

            # Patch read_report on this instance only for the racing lookup.
            gw_records.read_report = _paused_read_report  # type: ignore[method-assign]
            try:
                lookup_coro = asyncio.create_task(cache.lookup_task(task_id, refresh=prime_cache))
                await asyncio.wait_for(read_started.wait(), timeout=2.0)
                # Concurrently, watch receives KV delete (key, None).
                await bucket.delete(key)
                cache._delete_cached_key(key)
                assert cache.cached_task(task_id) is None

                allow_read_return.set()
                res = await asyncio.wait_for(lookup_coro, timeout=2.0)
                assert res is None
                assert cache.cached_task(task_id) is None
            finally:
                gw_records.read_report = real_read_report  # type: ignore[method-assign]

            # Case C: even a direct _verify_and_cache_raw replay of deleted seq=1 is refused,
            # while a strictly higher seq=2 cleanly repopulates the cache.
            if prime_cache:
                assert await cache._verify_and_cache_raw(key, raw_seq1) is None
                assert cache.cached_task(task_id) is None
                _, doc_seq2 = _make_doc(task_id, seq=2, holder="lead_new")
                repopulated = await cache._verify_and_cache_raw(key, json.dumps(doc_seq2).encode("utf-8"))
                assert repopulated is not None and repopulated.holder == "lead_new" and repopulated.sequence == 2

    asyncio.run(_run())


def test_f9_team_view_catchup_never_tombstones_concurrent_lookup_task(tmp_path: Path) -> None:
    """F9: A live entry cached by lookup_task during _watch_once catch-up must not be evicted or
    tombstoned on caught_up, while genuine KV deletes still tombstone per C19."""

    clock = _FakeClock(NOW)
    env = _setup_gateway_with_team_view(tmp_path, clock)

    async def _run() -> None:
        trust = env["trust"]
        services_records = env["ts_records"]
        gw_records = env["gw_records"]
        key = team_view_task_key(TEAM, "task_f9_live")
        doc = services_records.signed(
            TEAM_VIEW_RECORD,
            key,
            {
                "entry": "task",
                "task_id": "task_f9_live",
                "request_id": "req_f9_live",
                "number": 1,
                "requester": "web",
                "state": "accepted",
                "holder": "lead",
                "custody_token": 1,
                "custody_window": {"renewed_by": "host_record", "seconds": 300},
                "since": format_timestamp(clock.now),
            },
            sequence=1001,
            issued_at=clock.now,
        )
        raw_bytes = json.dumps(doc).encode("utf-8")
        await services_records.put(TEAM_VIEW_RECORD, key, doc)

        watch_entered = asyncio.Event()
        release_caught_up = asyncio.Event()
        deliver_live = asyncio.Event()
        end_watch = asyncio.Event()

        class _ControlledRecords:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def read_report(self, record: str, k: str, *, now: Any = None) -> Any:
                return await self._inner.read_report(record, k, now=now)

            async def watch(self, record: str, pattern: str, *, team: Optional[str] = None, caught_up: Optional[asyncio.Event] = None):
                _ = (record, pattern, team)
                watch_entered.set()
                await release_caught_up.wait()
                if caught_up is not None:
                    caught_up.set()
                await deliver_live.wait()
                yield key, raw_bytes
                await end_watch.wait()

        controlled = _ControlledRecords(gw_records)
        cache = GatewayTeamViewTasks(
            TEAM,
            records_fn=lambda: controlled,  # type: ignore[arg-type,return-value]
            trust_fn=lambda: trust,
            clock=clock,
        )
        stop = asyncio.Event()
        watch_task = asyncio.create_task(cache._watch_once(controlled, stop))  # type: ignore[arg-type]
        try:
            await asyncio.wait_for(watch_entered.wait(), timeout=2.0)
            # Concurrent lookup_task caches live key at seq=1001 while watch is still catching up.
            looked_up = await cache.lookup_task("task_f9_live")
            assert looked_up is not None and looked_up.sequence == 1001 and looked_up.holder == "lead"

            # Now caught_up fires without having seen key in initial snapshot.
            release_caught_up.set()
            await asyncio.wait_for(cache.ready.wait(), timeout=2.0)
            assert cache.cached_task("task_f9_live") is not None

            # Live watch event at seq=1001 and direct refresh both succeed (no FrameRefused('replayed')).
            deliver_live.set()
            await asyncio.sleep(0.05)
            refreshed = await cache.lookup_task("task_f9_live", refresh=True)
            assert refreshed is not None and refreshed.sequence == 1001 and refreshed.holder == "lead"
        finally:
            end_watch.set()
            stop.set()
            await asyncio.wait_for(watch_task, timeout=2.0)

    asyncio.run(_run())


def test_f14_gateway_allows_lead_clarifying_question_during_worker_escalation(tmp_path: Path) -> None:
    """F14: Gateway allows TeamLead's clarifying task.question for a synthetic worker escalation
    turn when TeamLead holds the session's active root task in UA1_TEAM_VIEW, and refuses non-holders."""

    from custom_agents.protocol1_work import build_task_question_body
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import MessageMetaType

    clock = _FakeClock(NOW)
    env = _setup_gateway_with_team_view(
        tmp_path,
        clock,
        person_map={"p-alicef2811111111111111": "usr_alice"},
    )
    alice_ref = env["delivery_refs"].ref("web:alice")
    env["state_repo"].upsert_session(
        session_key="web:alice",
        channel_name="web",
        user_id="usr_alice",
        chat_id="chat_alice",
        conversation_id="conv_alice",
        last_task_id="task_alice_root",
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    env["request_service"].record(
        correlation_id="corr_alice_f14",
        session_key="web:alice",
        request_kind="interactive",
        request_text="Help me",
        conversation_id="conv_alice",
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id="usr_alice",
        active_task_id="task_alice_root",
        run_state="running",
    )

    async def _run() -> None:
        custody_repo = env["custody_repo"]
        writer = env["writer"]
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_alice_root",
                root_task_id="task_alice_root",
                parent_task_id=None,
                request_id="req_alice_f14",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_f14_root",
                authority_token=None,
                person_ref="p-alicef1411111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
                delivery_ref=alice_ref,
                conversation_id="conv_alice",
            )
        )
        claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_alice_root",
            claimant_agent_id="lead",
            claimant_runtime_id=env["lead_id"].runtime,
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset({"TeamArchitect"}),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert claim.record is not None
        assert await writer.sync_record(claim.record, now=clock.now)

        # 1. Holder lead asks a clarifying question on synthetic escalation task_esc_1 -> ALLOWED.
        body = build_task_question_body(
            query=TaskQuery(
                task_query_id="q_f14_ok",
                query_type=MessageMetaType.REQUEST,
                message="Please upload the invoice PDF.",
                parent_task_id="task_esc_1",
            ),
            delivery_ref=alice_ref,
            task_id="task_esc_1",
            conversation_id="conv_alice",
        )
        signed_ok = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.question",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        status = await env["bridge"].handle_edge_delivery(_verify_edge_delivery(env, signed_ok, clock))
        assert status is ReplayStatus.NEW

        # 2. Non-holder lead_2 asks on the same synthetic escalation task -> REFUSED('not_holder').
        body_bad = build_task_question_body(
            query=TaskQuery(
                task_query_id="q_f14_bad",
                query_type=MessageMetaType.REQUEST,
                message="Spoofed clarification",
                parent_task_id="task_esc_1",
            ),
            delivery_ref=alice_ref,
            task_id="task_esc_1",
            conversation_id="conv_alice",
        )
        signed_bad = sign_durable_frame(
            identity=env["lead_id"],
            kind="task.question",
            team=TEAM,
            body=body_bad,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead_2",
        )
        with pytest.raises(DeliveryRefused) as exc_bad:
            await env["bridge"].handle_edge_delivery(_verify_edge_delivery(env, signed_bad, clock))
        assert exc_bad.value.reason == "not_holder"

    asyncio.run(_run())


def test_f28_gateway_notify_fallback_view_entry_and_form_setup_scheduled_only(tmp_path: Path) -> None:
    """F28(GEN-7, SEC-6): _handle_person_notify preserves fallback task_id view_entry, and unlisted
    credential.form.request / tool.setup.request enforce scheduled_targets_only=True."""

    clock = _FakeClock(NOW)
    env = _setup_gateway_with_team_view(
        tmp_path,
        clock,
        person_map={"p-alicef2811111111111111": "usr_alice"},
    )
    alice_ref = env["delivery_refs"].ref("web:alice")
    env["state_repo"].upsert_session(
        session_key="web:alice",
        channel_name="web",
        user_id="usr_alice",
        chat_id="chat_alice",
        conversation_id="conv_alice",
        last_task_id="task_root_unlisted",
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )

    async def _run() -> None:
        # 1. GEN-7: root_task_id is absent from UA1_TEAM_VIEW, while delegated subtask has requester='lead'.
        #    _handle_person_notify must assign fallback view_entry so interactive delivery succeeds.
        custody_repo = env["custody_repo"]
        writer = env["writer"]
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_sub_gen7",
                root_task_id="task_root_unlisted",
                parent_task_id="task_root_unlisted",
                request_id="req_gen7",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="agent",
                target_id="worker_1",
                dispatch_message_id="msg_gen7",
                authority_token=None,
                person_ref="p-alicef2811111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=clock.now,
            )
        )
        claim = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_sub_gen7",
            claimant_agent_id="worker_1",
            claimant_runtime_id=env["worker_id"].runtime,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )
        assert claim.record is not None
        assert await writer.sync_record(claim.record, now=clock.now)

        auth_tok = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="task_root_unlisted",
            request_id="req_gen7",
            person_ref="p-alicef2811111111111111",
            issued=clock.now,
        )
        signed_notify = sign_durable_frame(
            identity=env["lead_id"],
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "nt_gen7_1",
                "task_id": "task_sub_gen7",
                "conversation_id": "conv_alice",
                "urgency": "normal",
                "reason": {"source": "agent", "note": "progress"},
                "text": "Subtask progress update",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
            authority=auth_tok,
        )
        assert await env["bridge"].handle_edge_delivery(_verify_edge_delivery(env, signed_notify, clock)) is ReplayStatus.NEW

        # 2. SEC-6: Unlisted credential.form.request and tool.setup.request (no UA1_TEAM_VIEW entry)
        #    refuse interactive chat delivery_ref with DeliveryRefused('not_holder').
        unlisted_tok = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="task_unlisted_form",
            request_id="req_unlisted_form",
            person_ref="p-alicef2811111111111111",
            issued=clock.now,
        )
        signed_cred = sign_durable_frame(
            identity=env["lead_id"],
            kind="credential.form.request",
            team=TEAM,
            body={
                "form_id": "form_sec6_1",
                "task_id": "task_unlisted_form",
                "root_task_id": "task_unlisted_form",
                "delivery_ref": alice_ref,
                "continue_task": True,
                "user_approved": True,
                "flow": {
                    "type": "collect",
                    "service_name": "github",
                    "credential_key": "github_api",
                    "display_name": "GitHub API Key",
                    "purpose": "Access GitHub API",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "api_key",
                            "required": True,
                            "kind": "token",
                            "visibility": "secret",
                            "value_source": "user_input",
                            "label": "API Key",
                        }
                    ],
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
            authority=unlisted_tok,
        )
        with pytest.raises(DeliveryRefused) as exc_cred:
            await env["bridge"].handle_edge_delivery(_verify_edge_delivery(env, signed_cred, clock))
        assert exc_cred.value.reason == "not_holder"

        signed_setup = sign_durable_frame(
            identity=env["lead_id"],
            kind="tool.setup.request",
            team=TEAM,
            body={
                "setup_request_id": "setup_sec6_1",
                "task_id": "task_unlisted_form",
                "root_task_id": "task_unlisted_form",
                "delivery_ref": alice_ref,
                "tool_id": "fn:github",
                "reason": "Connect GitHub",
                "setup": {"type": "sign_in", "owner": "person"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
            authority=unlisted_tok,
        )
        with pytest.raises(DeliveryRefused) as exc_setup:
            await env["bridge"].handle_edge_delivery(_verify_edge_delivery(env, signed_setup, clock))
        assert exc_setup.value.reason == "not_holder"

    asyncio.run(_run())
