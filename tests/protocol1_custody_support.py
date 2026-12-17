"""Shared Protocol 1 custody, team-view, and control-work test doubles and builders.

Centralizes the in-memory watchable KV store, JetStream withdrawal responder,
in-memory blob store, lightweight task manager, trust/session environment, and
delegation/custody frame helpers previously duplicated and cross-imported across
``test_step7a_*``, ``test_step7b_*``, ``test_step8_*``, ``test_custody_*``, and
``test_phase4_*`` suites.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Mapping, Optional
from unittest.mock import AsyncMock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from nats.js.errors import KeyNotFoundError, KeyWrongLastSequenceError

from access_control.people_directory import PeopleDirectory
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_delegation import (
    DecodedCustodyConfirmed,
    DecodedCustodyMoved,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    build_agent_protocol1_work_bridge,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import (
    Receiver,
    ReplayKey,
    VerifiedFrame,
    sign_frame,
    verify_frame,
)
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, PROTOCOL
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import (
    BlobCorrupted,
    BlobNotFound,
    BlobOwner,
    sha256_unpadded,
)
from custom_transport.protocol1.identity import HostIdentity, HostKeys
from custom_transport.protocol1.live import build_frame
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from protocol1_durable.durable_receiver import DurableDelivery
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.custody import TeamCustodyService
from team_services.custody_operations import CustodyOperations
from team_services.sessions import AGENT_SESSION, PLACEMENT, placement_key, session_key
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.protocol1_receiver_support import INSTALLATION, TEAM, _FakeClock
from tests.team_services_support import make_test_verified_frame

NOW = FIXTURE_NOW
PARTITIONS = DEFAULT_PARTITION_COUNT
DEFINITION_SHA = "a" * 43


class WatchableKVEntry:
    def __init__(self, key: str, value: bytes, revision: int) -> None:
        self.key = key
        self.value = value
        self.revision = revision


class WatchableKVBucket:
    """In-memory NATS KV bucket supporting watchers, revision checks, and opt-in put failure."""

    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, bytes]] = {}
        self.next_rev = 1
        self._watchers: list[asyncio.Queue[Optional[tuple[str, Optional[bytes]]]]] = []
        self.get_calls = 0
        self.fail_puts = False

    async def put(self, key: str, value: bytes) -> int:
        if self.fail_puts:
            raise RuntimeError("simulated transient KV failure")
        rev = self.next_rev
        self.next_rev += 1
        self.entries[key] = (rev, value)
        for q in list(self._watchers):
            await q.put((key, value))
        return rev

    async def get(self, key: str) -> WatchableKVEntry:
        self.get_calls += 1
        found = self.entries.get(key)
        if found is None:
            raise KeyNotFoundError()
        return WatchableKVEntry(key, found[1], found[0])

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


class WatchableJetStream:
    def __init__(self) -> None:
        self.buckets: dict[str, WatchableKVBucket] = {}
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def key_value(self, name: str) -> WatchableKVBucket:
        return self.buckets.setdefault(name, WatchableKVBucket())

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


class WatchableStateRecords(StateRecords):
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


class FakeNatsResponse:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.data = json.dumps(dict(payload)).encode("utf-8")


class FakeStreamNats:
    """In-memory NATS ``$JS.API.STREAM.MSG.GET`` / ``DELETE`` responder for StreamWithdrawalService tests."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[int, str, dict[str, str], bytes]]] = {}
        self.get_requests: list[tuple[str, dict[str, Any]]] = []
        self.delete_requests: list[tuple[str, int]] = []
        self.failing_streams: set[str] = set()

    def add_message(
        self,
        stream: str,
        *,
        seq: int,
        subject: str,
        frame: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        raw = json.dumps(dict(frame), separators=(",", ":")).encode("utf-8")
        hdrs = dict(headers) if headers is not None else {"UA-Kind": str(frame.get("kind", ""))}
        self.streams.setdefault(stream, []).append((seq, subject, hdrs, raw))
        self.streams[stream].sort(key=lambda item: item[0])

    @staticmethod
    def _subject_matches(subject: str, pattern: str) -> bool:
        s_toks = subject.split(".")
        p_toks = pattern.split(".")
        for i, p_tok in enumerate(p_toks):
            if p_tok == ">":
                return True
            if i >= len(s_toks):
                return False
            if p_tok != "*" and p_tok != s_toks[i]:
                return False
        return len(s_toks) == len(p_toks)

    @staticmethod
    def _encode_headers(headers: Mapping[str, str]) -> str:
        lines = ["NATS/1.0"] + [f"{k}: {v}" for k, v in headers.items()] + ["", ""]
        return base64.b64encode("\r\n".join(lines).encode("utf-8")).decode("ascii")

    async def request(self, subject: str, payload: bytes, *, timeout: float = 5.0) -> FakeNatsResponse:
        _ = timeout
        req = json.loads(payload.decode("utf-8"))
        if subject.startswith("$JS.API.STREAM.MSG.GET."):
            stream = subject.removeprefix("$JS.API.STREAM.MSG.GET.")
            self.get_requests.append((stream, req))
            if stream in self.failing_streams:
                raise RuntimeError(f"simulated error on {stream}")
            if stream not in self.streams:
                return FakeNatsResponse({"error": {"code": 404, "err_code": 10059}})
            min_seq = int(req.get("seq", 1))
            filt = req.get("next_by_subj")
            for seq, msg_subj, hdrs, raw in self.streams[stream]:
                if seq < min_seq:
                    continue
                if filt and not self._subject_matches(msg_subj, str(filt)):
                    continue
                return FakeNatsResponse(
                    {
                        "message": {
                            "seq": seq,
                            "subject": msg_subj,
                            "data": base64.b64encode(raw).decode("ascii"),
                            "hdrs": self._encode_headers(hdrs),
                            "time": format_timestamp(NOW),
                        }
                    }
                )
            return FakeNatsResponse({"error": {"code": 404, "err_code": 10037}})

        if subject.startswith("$JS.API.STREAM.MSG.DELETE."):
            stream = subject.removeprefix("$JS.API.STREAM.MSG.DELETE.")
            seq = int(req["seq"])
            self.delete_requests.append((stream, seq))
            entries = self.streams.get(stream)
            if entries is None:
                return FakeNatsResponse({"error": {"code": 404, "err_code": 10059}})
            before = len(entries)
            self.streams[stream] = [item for item in entries if item[0] != seq]
            if len(self.streams[stream]) == before:
                return FakeNatsResponse({"error": {"code": 404, "err_code": 10037}})
            return FakeNatsResponse({"success": True})

        raise AssertionError(f"Unexpected NATS subject: {subject}")


class InMemoryBlobStore:
    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: BlobOwner,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        _ = owner
        digest = sha256_unpadded(data)
        self._blobs[digest] = bytes(data)
        return {
            "sha256": digest,
            "size": len(data),
            "media_type": media_type,
            "name": name or "file.bin",
        }

    async def get(self, ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
        digest = str(ref.get("sha256") or "")
        if digest not in self._blobs:
            raise BlobNotFound(f"missing blob {digest}")
        data = self._blobs[digest]
        if max_bytes is not None and len(data) > max_bytes:
            raise BlobCorrupted("too large")
        return data


class SyncOpsRuntime:
    def __init__(self) -> None:
        self.loop = None

    def inside_operation(self) -> bool:
        return True

    async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)


class MiniTaskManager:
    """Lightweight in-memory TaskManager stub used by Protocol 1 control/steering unit tests."""

    def __init__(self, storage_settings: StorageSettings) -> None:
        self.storage_settings = storage_settings
        self.operations_runtime = SyncOpsRuntime()
        self.identity = SimpleNamespace(team_id=TEAM)
        self.task_state = SimpleNamespace(
            tasks={},
            task_queue=[],
            human_interaction_blockers={},
            active_task_id=None,
        )
        self._cancelled: set[str] = set()
        self._archived: dict[str, Any] = {}
        self._parents: dict[str, str] = {}
        self._logger = logging.getLogger("test.mini_tm")

    def add_task(
        self,
        task_id: str,
        *,
        parent_task_id: Optional[str] = None,
        state: ProgressState = ProgressState.ACCEPTED,
        custody_token: int = 1,
        awaiting_custody: bool = False,
        from_agent_id: str = "lead_1",
        response_routing_key: str = "lead_1",
        to_routing_path: str = "worker_1",
        to_agent_name: Optional[str] = None,
        to_named_agent_type: Optional[str] = "Researcher",
        root_task_id: Optional[str] = None,
        gateway_context: Optional[GatewayContext] = None,
        enqueue: bool = False,
    ) -> Any:
        task = Task(
            task_id=task_id,
            parent_task_id=parent_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="do work",
            task_state=[(state, NOW.isoformat())],
        )
        info = SimpleNamespace(
            task=task,
            state=state,
            custody_token=custody_token,
            awaiting_custody=awaiting_custody,
            protocol1_custody=True,
            protocol1_root_task_id=root_task_id or parent_task_id or task_id,
            header=MessageHeader(
                from_agent_id=from_agent_id,
                to_routing_path=to_routing_path,
                response_routing_key=response_routing_key,
                agent_signature="",
            ),
            meta=MessageMeta(
                conversation_id="conv_1",
                to_agent_name=to_agent_name,
                to_named_agent_type=to_named_agent_type,
                gateway_context=gateway_context,
            ),
        )
        self.task_state.tasks[task_id] = info
        if parent_task_id:
            self._parents[task_id] = parent_task_id
        if enqueue:
            self.task_state.task_queue.append(task_id)
        return info

    def get_task_info(self, task_id: str) -> Any:
        return self.task_state.tasks.get(task_id)

    def get_parent_task_id(self, task_id: str) -> Optional[str]:
        info = self.task_state.tasks.get(task_id)
        if info is not None and info.task.parent_task_id:
            return str(info.task.parent_task_id)
        return self._parents.get(task_id)

    @property
    def runtime_operations_coordinator(self) -> Any:
        return SimpleNamespace(
            resolve_root_task_id=self._resolve_root_task_id,
            get_turn_action_batch=lambda _batch_id: None,
        )

    @property
    def runtime_snapshot_coordinator(self) -> Any:
        return SimpleNamespace(_persist_runtime_state=lambda *_a, **_k: None)

    def _resolve_root_task_id(self, task_id: str) -> str:
        cur = task_id
        while cur in self._parents and self._parents[cur] in self.task_state.tasks:
            cur = self._parents[cur]
        return cur

    def get_execution_graph_task_infos(self, root_task_id: str) -> list[Any]:
        return [
            info
            for tid, info in self.task_state.tasks.items()
            if tid == root_task_id or self._parents.get(tid) == root_task_id
        ]

    def get_pending_subtasks(self, parent_task_id: str) -> list[Any]:
        return [
            info
            for tid, info in self.task_state.tasks.items()
            if self._parents.get(tid) == parent_task_id and not self.is_terminal_state(info.state)
        ]

    def is_terminal_state(self, state: ProgressState) -> bool:
        return state in {
            ProgressState.COMPLETED,
            ProgressState.FAILED,
            ProgressState.CANCELLED,
            ProgressState.PARTIAL,
        }

    def is_runnable_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.ACCEPTED, ProgressState.NOT_STARTED}

    def is_locally_executable_task(self, task_id: str) -> bool:
        return task_id in self.task_state.tasks

    def can_start_new_task(self) -> bool:
        return True

    def get_pending_recoverable_pause(self, task_id: str) -> Any:
        _ = task_id
        return None

    def _check_queue_backlog_warning(self) -> None:
        return None

    def record_execution_graph_cancelled(self, **kwargs: Any) -> None:
        for tid in kwargs.get("task_ids") or ():
            self._cancelled.add(str(tid))

    def is_execution_cancelled(self, task_id: str, *, fail_closed: bool = True) -> bool:
        _ = fail_closed
        return task_id in self._cancelled

    def append_history_entry(self, task_id: str, summary: str, **kwargs: Any) -> Any:
        info = self.task_state.tasks.get(task_id)
        if info is None:
            return None
        entry = TaskHistoryEntry(
            entry_type=kwargs.get("entry_type"),
            summary=summary,
            importance=kwargs.get("importance"),
            timestamp=kwargs.get("timestamp") or NOW.isoformat(),
            details=kwargs.get("details") or {},
        )
        info.task.execution_history.append(entry)
        return entry

    def cancel_task(self, task_id: str, reason: str, timestamp: str, **kwargs: Any) -> bool:
        _ = reason, timestamp, kwargs
        info = self.task_state.tasks.pop(task_id, None)
        if info is None:
            return False
        info.state = ProgressState.CANCELLED
        self._cancelled.add(task_id)
        self._archived[task_id] = info
        return True

    def get_task_from_db(self, task_id: str, **kwargs: Any) -> Any:
        _ = kwargs
        return self._archived.get(task_id)


def make_session_doc(
    ts_id: HostIdentity,
    *,
    sess_id: str,
    agent_id: str,
    agent_type: str,
    agent_role: str,
    runtime: str,
    placement_revision: int,
    started_at: datetime,
    ends_at: datetime,
    issued_at: datetime,
    sequence: int = 1,
) -> dict[str, Any]:
    return sign_state(
        {
            "record": AGENT_SESSION,
            "protocol": PROTOCOL,
            "key": session_key(INSTALLATION, TEAM, sess_id),
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": ts_id.runtime,
                "membership_epoch": ts_id.certificate.membership_epoch,
                "key_id": ts_id.keys.key_id,
            },
            "sequence": sequence,
            "issued_at": format_timestamp(issued_at),
            "body": {
                "installation": INSTALLATION,
                "team": TEAM,
                "session": sess_id,
                "agent": agent_id,
                "agent_type": agent_type,
                "agent_role": agent_role,
                "runtime": runtime,
                "placement_revision": placement_revision,
                "started_at": format_timestamp(started_at),
                "ends_at": format_timestamp(ends_at),
            },
        },
        ts_id.keys.application_key,
    )


def make_full_trust_env(tmp_path: Path, clock: _FakeClock) -> dict[str, Any]:
    """Build a complete self-contained TrustStore + identities + StateRecords + People + Custody stack."""

    auth_priv = Ed25519PrivateKey.generate()
    auth_pub = auth_priv.public_key()
    store = TrustStore(
        INSTALLATION,
        [AuthorityKey(INSTALLATION, "auth-key-1", auth_pub)],
        partition_count=PARTITIONS,
    )

    def _issue_host(
        runtime: str,
        *,
        roles: list[str],
        agent_types: list[str],
        connection_class: str = "connected",
        epoch: int = 1,
        issued_at: Optional[datetime] = None,
        expires_at: Optional[datetime] = None,
        replaces: Optional[str] = None,
        add_to_store: bool = True,
    ) -> tuple[HostIdentity, dict[str, Any]]:
        priv = Ed25519PrivateKey.generate()
        keys = HostKeys(
            runtime=runtime,
            key_id=f"{runtime}-k{epoch}",
            application_key=priv,
            nats_seed=secrets.token_bytes(32),
        )
        issued = issued_at or (clock.now - timedelta(hours=1))
        expires = expires_at or (clock.now + timedelta(days=30))
        key = f"host.{INSTALLATION}.{runtime}.{epoch}"
        body: dict[str, Any] = {
            "certificate_id": f"cert.{runtime}.{epoch}",
            "installation": INSTALLATION,
            "runtime": runtime,
            "membership_epoch": epoch,
            "revocation_epoch": 1,
            "teams": [TEAM],
            "roles": list(roles),
            "agent_types": list(agent_types),
            "session_limit": 8,
            "connection_class": connection_class,
            "protocol": PROTOCOL,
            "deployment": "local",
            "application_key": {"key_id": keys.key_id, "public_key": keys.public_key_text},
            "nats_public_key": keys.nats_public_key,
            "profile_sha256": DEFINITION_SHA,
            "issued_at": format_timestamp(issued),
            "expires_at": format_timestamp(expires),
        }
        if replaces is not None:
            body["replaces"] = replaces
        doc = sign_state(
            {
                "record": "certificate",
                "protocol": PROTOCOL,
                "key": key,
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": epoch,
                "issued_at": format_timestamp(issued),
                "expires_at": format_timestamp(expires),
                "body": body,
            },
            auth_priv,
        )
        raw_doc = json.dumps(doc).encode("utf-8")
        if add_to_store:
            store.add(raw_doc, now=clock.now)
            cert = store.host_certificate(INSTALLATION, runtime, epoch)
        else:
            tmp_store = TrustStore(
                INSTALLATION,
                [AuthorityKey(INSTALLATION, "auth-key-1", auth_pub)],
                partition_count=PARTITIONS,
            )
            tmp_store.add(raw_doc, now=clock.now)
            cert = tmp_store.host_certificate(INSTALLATION, runtime, epoch)
        assert cert is not None
        return HostIdentity(keys, cert), doc

    rev_doc = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": f"revocations.{INSTALLATION}",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
            "sequence": 1,
            "issued_at": format_timestamp(clock.now - timedelta(minutes=5)),
            "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
            "body": {
                "installation": INSTALLATION,
                "revocation_epoch": 1,
                "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                "entries": [],
            },
        },
        auth_priv,
    )
    store.add(json.dumps(rev_doc).encode("utf-8"), now=clock.now)

    ts_id, ts_cert_doc = _issue_host("team-services-1", roles=["team_services", "scheduler"], agent_types=[])
    gw_id, gw_cert_doc = _issue_host("gateway-1", roles=["gateway"], agent_types=[])
    lead_id, lead_cert_doc = _issue_host(
        "lead-host-1", roles=["lead_host"], agent_types=["TeamArchitect", "Researcher"]
    )
    w1_id, w1_cert_doc = _issue_host("worker-host-1", roles=["worker_host"], agent_types=["Researcher"])
    w2_id, w2_cert_doc = _issue_host("worker-host-2", roles=["worker_host"], agent_types=["Researcher"])
    w_int_id, w_int_cert_doc = _issue_host(
        "worker-host-int",
        roles=["worker_host"],
        agent_types=["Researcher"],
        connection_class="intermittent",
    )

    persistent = PersistentTrustStore(store, tmp_path / "trust.json")
    js = WatchableJetStream()

    async def _seed_kv_certs() -> None:
        bucket = await js.key_value("UA1_CERTS")
        await bucket.put(rev_doc["key"], json.dumps(rev_doc).encode("utf-8"))
        for _ident, doc in (
            (ts_id, ts_cert_doc),
            (gw_id, gw_cert_doc),
            (lead_id, lead_cert_doc),
            (w1_id, w1_cert_doc),
            (w2_id, w2_cert_doc),
            (w_int_id, w_int_cert_doc),
        ):
            await bucket.put(doc["key"], json.dumps(doc).encode("utf-8"))

    asyncio.run(_seed_kv_certs())

    records = WatchableStateRecords(js, lambda: ts_id, persistent)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody.db")))
    access_repo = AccessRepository(storage)
    alice_ref = "p-alice7b000000000000001"
    bob_ref = "p-bob7b00000000000000002"
    admin_ref = "p-admin7b000000000000003"
    for pid, pref, roles in (
        ("usr_alice", alice_ref, ()),
        ("usr_bob", bob_ref, ()),
        ("usr_admin", admin_ref, ("admin",)),
    ):
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=pid,
                person_ref=pref,
                standing=PersonStanding.ACTIVE,
                roles=roles,
                changed_at_utc=clock.now,
            )
        )
    people = PeopleDirectory(access_repo, TEAM)
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team~{TEAM}")
    schedule_store = ScheduleStore(storage_settings=storage, default_cron_timezone="UTC")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=lambda: clock.now,
    )
    fake_nc = FakeStreamNats()
    withdrawal = StreamWithdrawalService(
        team_id=TEAM,
        nc_fn=lambda: fake_nc,
        partition_count_fn=lambda: PARTITIONS,
    )
    team_view = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: records,
        repository=custody_repo,
        clock=lambda: clock.now,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        people=people,
        stream_withdrawal=withdrawal,
        schedule_store=schedule_store,
        clock=lambda: clock.now,
    )
    custody_ops = CustodyOperations(
        team_id=TEAM,
        custody_service=custody_svc,
        people=people,
        records_fn=lambda: records,
        trust_fn=lambda: persistent,
        clock=lambda: clock.now,
    )
    work_inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=None,  # type: ignore[arg-type]
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_svc,
        outbox=outbox,
        clock=lambda: clock.now,
    )

    async def place_and_open_session(
        agent_id: str,
        *,
        host_identity: Any,
        agent_type: str = "Researcher",
        agent_role: str = "worker",
        sess_id: str,
        ends_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        placed_at = clock.now
        p_key = placement_key(TEAM, agent_id)
        p_body = {
            "team": TEAM,
            "agent": agent_id,
            "agent_type": agent_type,
            "host": host_identity.runtime,
            "host_epoch": host_identity.certificate.membership_epoch,
            "definition_sha256": DEFINITION_SHA,
            "placed_at": format_timestamp(placed_at),
            "reason": "initial",
        }
        p_doc = records.signed(PLACEMENT, p_key, p_body, sequence=1, issued_at=placed_at)
        rev = await records.put(PLACEMENT, p_key, p_doc)
        s_doc = make_session_doc(
            ts_id,
            sess_id=sess_id,
            agent_id=agent_id,
            agent_type=agent_type,
            agent_role=agent_role,
            runtime=host_identity.runtime,
            placement_revision=rev,
            started_at=placed_at,
            ends_at=ends_at or (clock.now + timedelta(days=7)),
            issued_at=placed_at,
            sequence=1,
        )
        s_bytes = json.dumps(s_doc).encode("utf-8")
        await (await js.key_value("UA1_CERTS")).put(session_key(INSTALLATION, TEAM, sess_id), s_bytes)
        persistent.add(s_bytes, now=clock.now)
        return s_doc

    async def write_host_record(host_identity: Any, *, issued_at: datetime) -> None:
        h_records = WatchableStateRecords(js, lambda: host_identity, persistent)
        cert = host_identity.certificate
        held = store.held_record(
            "certificate",
            f"host.{INSTALLATION}.{host_identity.runtime}.{cert.membership_epoch}",
        )
        assert held is not None
        body = {
            "runtime": host_identity.runtime,
            "certificate": {
                "certificate_id": cert.certificate_id,
                "membership_epoch": cert.membership_epoch,
                "sha256": held[1],
            },
            "session_limit": cert.session_limit,
            "sessions_active": 1,
            "protocol": PROTOCOL,
            "contract_sha256": store.contract_sha256,
            "state": "accepting",
            "health": "healthy",
            "components": [],
            "placement_labels": [],
            "outbox_depth": 0,
            "revocation_epoch_seen": cert.revocation_epoch,
            "started_at": format_timestamp(NOW),
            "heartbeat_at": format_timestamp(issued_at),
        }
        doc = h_records.signed(
            "host",
            host_identity.runtime,
            body,
            sequence=int(issued_at.timestamp() * 1000),
            issued_at=issued_at,
            expires_at=issued_at + timedelta(seconds=30),
        )
        await h_records.put("host", host_identity.runtime, doc)

    def revoke_host(host_identity: Any) -> None:
        rev2 = sign_state(
            {
                "record": "revocations",
                "protocol": PROTOCOL,
                "key": f"revocations.{INSTALLATION}",
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": int(clock.now.timestamp() * 1000) + 100,
                "issued_at": format_timestamp(clock.now),
                "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                "body": {
                    "installation": INSTALLATION,
                    "revocation_epoch": 2,
                    "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                    "entries": [
                        {
                            "certificate_id": host_identity.certificate.certificate_id,
                            "runtime": host_identity.runtime,
                            "key_id": host_identity.keys.key_id,
                            "membership_epoch": host_identity.certificate.membership_epoch,
                            "revoked_at": format_timestamp(clock.now),
                            "key_expires_at": format_timestamp(host_identity.certificate.expires_at),
                            "reason": "decommissioned",
                        }
                    ],
                },
            },
            auth_priv,
        )
        persistent.add(json.dumps(rev2).encode("utf-8"), now=clock.now)

    def _issuer_dict(
        sender_identity: Any,
        *,
        agent: Optional[str] = None,
        session: Optional[str] = None,
    ) -> dict[str, Any]:
        issuer = sender_identity.issuer(TEAM)
        if agent is not None:
            issuer["agent"] = agent
        if session is not None:
            issuer["session"] = session
        return issuer

    def verify_to_team_work(
        sender_identity: Any,
        *,
        kind: str,
        body: Mapping[str, Any],
        agent: Optional[str] = None,
        session: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
    ) -> DurableDelivery:
        subject = f"ua.v1.{TEAM}.{sender_identity.runtime}.work.team"
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
        issuer = _issuer_dict(sender_identity, agent=agent, session=session)
        frame = sign_frame(
            build_frame(
                kind,
                body,
                audience,
                issuer=issuer,
                issued=clock.now,
                subject=subject,
                authority=authority,
            ),
            sender_identity.keys.application_key,
        )
        raw = json.dumps(frame, separators=(",", ":")).encode("utf-8")
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, ts_id.runtime)
        verified = verify_frame(
            raw,
            arrived_on=subject,
            receiver=receiver,
            trust=store,
            now=clock.now,
            replay=lambda _k: None,
            stored_at=clock.now,
        )
        admission = ReplayAdmission.from_verified(f"team~{TEAM}", verified, now=clock.now)
        return DurableDelivery(
            verified=verified,
            admission=admission,
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=subject,
        )

    def verify_svc_team_frame(
        sender_identity: Any,
        *,
        kind: str,
        body: Mapping[str, Any],
        agent: Optional[str] = None,
        session: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        subject = f"ua.v1.{TEAM}.{sender_identity.runtime}.svc.team"
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
        issuer = _issuer_dict(sender_identity, agent=agent, session=session)
        frame = sign_frame(
            build_frame(
                kind,
                body,
                audience,
                issuer=issuer,
                issued=clock.now,
                subject=subject,
                authority=authority,
            ),
            sender_identity.keys.application_key,
        )
        raw = json.dumps(frame, separators=(",", ":")).encode("utf-8")
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, ts_id.runtime)
        return verify_frame(
            raw,
            arrived_on=subject,
            receiver=receiver,
            trust=store,
            now=clock.now,
            replay=lambda _k: None,
        )

    return {
        "auth_priv": auth_priv,
        "auth_pub": auth_pub,
        "issue_host": _issue_host,
        "store": store,
        "persistent": persistent,
        "js": js,
        "records": records,
        "ts_id": ts_id,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "w1_id": w1_id,
        "w2_id": w2_id,
        "w_int_id": w_int_id,
        "alice_ref": alice_ref,
        "bob_ref": bob_ref,
        "admin_ref": admin_ref,
        "people": people,
        "custody_repo": custody_repo,
        "outbox_repo": outbox_repo,
        "outbox": outbox,
        "fake_nc": fake_nc,
        "withdrawal": withdrawal,
        "team_view": team_view,
        "custody_svc": custody_svc,
        "custody_ops": custody_ops,
        "work_inbox": work_inbox,
        "schedule_store": schedule_store,
        "place_and_open_session": place_and_open_session,
        "write_host_record": write_host_record,
        "revoke_host": revoke_host,
        "verify_to_team_work": verify_to_team_work,
        "verify_svc_team_frame": verify_svc_team_frame,
    }


def register_protocol1_test_hooks() -> None:
    """Register idempotent Protocol 1 stop/steering/recovery/handback hooks for unit tests."""

    from custom_agents.control_runtime import register_protocol1_stop_executor_hook
    from custom_agents.runtime_recovery import register_protocol1_recovery_hooks
    from custom_agents.task_message_runtime import register_pool_root_finalizer_hook
    from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
    from custom_agents.worker_handback_runtime import (
        register_confirmation_timeout_handback_hook,
    )

    register_protocol1_stop_executor_hook()
    register_protocol1_steering_hooks()
    register_protocol1_recovery_hooks()
    register_confirmation_timeout_handback_hook()
    register_pool_root_finalizer_hook()


def make_agent(
    *,
    agent_id: str,
    is_lead: bool,
    storage_settings: StorageSettings,
    bridge: Optional[AgentProtocol1WorkBridge] = None,
) -> Any:
    register_protocol1_test_hooks()
    tm = MiniTaskManager(storage_settings)
    return SimpleNamespace(
        id=agent_id,
        name="TeamLead" if is_lead else "Researcher-1",
        team_id=TEAM,
        is_team_lead=is_lead,
        named_agent_type="TeamArchitect" if is_lead else "Researcher",
        task_manager=tm,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            agent_id_by_name={"Researcher-1": "worker_1"},
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        named_agent_type_queue_map={"Researcher": f"{TEAM}_Researcher"},
        logger=logging.getLogger(f"test.{agent_id}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        _guidance_pass_on_failures={},
        paused=False,
        should_exit=asyncio.Event(),
        main_lane_busy=False,
        mid_turn_steering={"enabled": True, "apply_proactive_guidance_before_tools": True},
        finalize_conversation_turn=AsyncMock(),
        continue_pending_work=AsyncMock(return_value=True),
        handle_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        deferred_inbox=SimpleNamespace(admit_with_replay=AsyncMock(return_value=ReplayStatus.NEW)),
    )


def make_real_agent(
    storage_settings: StorageSettings,
    *,
    agent_id: str,
    named_agent_type: str = "Researcher",
    is_team_lead: bool = False,
) -> SimpleNamespace:
    tm = TaskManager(storage_settings=storage_settings)
    tm.set_owner_identity(agent_id, agent_id, TEAM, named_agent_type)
    return SimpleNamespace(
        id=agent_id,
        name=agent_id,
        team_id=TEAM,
        named_agent_type=named_agent_type,
        is_team_lead=is_team_lead,
        same_role_runtime_takeover_enabled=True,
        task_manager=tm,
        logger=logging.getLogger(f"test.a4.{agent_id}"),
        deferred_inbox=SimpleNamespace(
            stored_team_id=AsyncMock(return_value=TEAM),
            restore_role=AsyncMock(return_value=False),
            restore=AsyncMock(return_value=False),
        ),
        recovery_retry_deadline_seconds=lambda: None,
        protocol1=AgentProtocol1Collaborators(work_bridge=None),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        _active_turn_task_id=None,
        _active_turn_handle=None,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        send_task_error_response=AsyncMock(),
        stores=AgentStoreRegistry(
            conversation_store=None,
            schedule_store=None,
        ),
    )


def make_delivery(
    *,
    env: dict[str, Any],
    sender_id: Any,
    sender_agent: Optional[str],
    sender_session: Optional[str],
    receiver_agent: str,
    receiver_runtime: str,
    kind: str,
    body: Mapping[str, Any],
    clock: _FakeClock,
    authority: Optional[Mapping[str, Any]] = None,
    issued_at: Optional[datetime] = None,
    stored_at: Optional[datetime] = None,
    verify_now: Optional[datetime] = None,
    subject_kind: str = "control",
) -> DurableDelivery:
    if subject_kind == "control":
        subj = f"ua.v1.{TEAM}.{sender_id.runtime}.work.control.{receiver_agent}"
    else:
        subj = f"ua.v1.{TEAM}.{sender_id.runtime}.work.agent.{receiver_agent}"
    issuer = dict(sender_id.issuer(TEAM))
    if sender_agent:
        issuer["agent"] = sender_agent
    if sender_session:
        issuer["session"] = sender_session
    frame = build_frame(
        kind,
        dict(body),
        {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": receiver_agent},
        issuer=issuer,
        issued=issued_at or clock.now,
        subject=subj,
        authority=dict(authority) if authority is not None else None,
    )
    signed = sign_frame(frame, sender_id.keys.application_key)
    raw = json.dumps(signed, separators=(",", ":")).encode("utf-8")
    receiver = Receiver(INSTALLATION, TEAM, "agent", receiver_agent, receiver_runtime)
    verified = verify_frame(
        raw,
        arrived_on=subj,
        receiver=receiver,
        trust=env["store"],
        now=verify_now or clock.now,
        replay=lambda _k: None,
        stored_at=stored_at or issued_at or clock.now,
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(
            f"agent:{TEAM}:{receiver_agent}", verified, now=verify_now or clock.now
        ),
        message=SimpleNamespace(is_acked=False),
        stored_at=stored_at or issued_at or clock.now,
        arrived_on=subj,
    )


def delivery_from_raw(
    env: dict[str, Any],
    subj: str,
    raw: bytes,
    *,
    receiver: Receiver,
    scope: str,
    now: datetime,
) -> DurableDelivery:
    verified = verify_frame(
        raw,
        arrived_on=subj,
        receiver=receiver,
        trust=env["store"],
        now=now,
        replay=lambda _k: None,
        stored_at=now,
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(scope, verified, now=now),
        message=SimpleNamespace(is_acked=False),
        stored_at=now,
        arrived_on=subj,
    )


async def open_standard_sessions(
    env: dict[str, Any],
    *,
    lead: bool = True,
    w1: bool = True,
    w2: bool = True,
    w_int: bool = False,
    worker_type: str = "Researcher",
    lead_type: str = "TeamArchitect",
) -> None:
    """Place and open the standard lead/worker sessions in ``env``."""

    if lead:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type=lead_type, agent_role="lead", sess_id="s-lead"
        )
    if w1:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type=worker_type, agent_role="worker", sess_id="s-w1"
        )
    if w2:
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type=worker_type, agent_role="worker", sess_id="s-w2"
        )
    if w_int:
        await env["place_and_open_session"](
            "worker_int", host_identity=env["w_int_id"], agent_type=worker_type, agent_role="worker", sess_id="s-wint"
        )


async def submit_delegated_task(
    env: dict[str, Any],
    task_id: str,
    *,
    root_task_id: str = "root_1",
    parent_task_id: Optional[str] = None,
    target_kind: str = "pool",
    target_id: str = "Researcher",
    reply_to_target: str = "agent",
    reply_to_id: str = "lead_1",
    topology: str = "hub_and_spoke",
    instructions: str = "work",
    sender_key: str = "lead_id",
    sender_agent: str = "lead_1",
    sender_session: str = "s-lead",
    authority: Optional[Mapping[str, Any]] = None,
    extra_work: Optional[Mapping[str, Any]] = None,
    extra_body: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Deliver a signed ``task.request`` delegation copy to ``env['work_inbox']``."""

    work: dict[str, Any] = {
        "origin": "delegation",
        "root_task_id": root_task_id,
        "parent_task_id": parent_task_id if parent_task_id is not None else root_task_id,
        "reply_to": {"target": reply_to_target, "id": reply_to_id},
        "topology": topology,
    }
    if extra_work:
        work.update(extra_work)
    body: dict[str, Any] = {
        "task_id": task_id,
        "target": {"kind": target_kind, "id": target_id},
        "work": work,
        "instructions": instructions,
    }
    if extra_body:
        body.update(extra_body)
    return await env["work_inbox"].handle_delivery(
        env["verify_to_team_work"](
            env[sender_key],
            kind="task.request",
            body=body,
            agent=sender_agent,
            session=sender_session,
            authority=authority,
        )
    )


async def claim_delegated_task(
    env: dict[str, Any],
    task_id: str,
    *,
    claim_id: Optional[str] = None,
    agent: str = "worker_1",
    host_key: str = "w1_id",
    session: str = "s-w1",
    recovered: bool = False,
) -> Any:
    """Deliver a signed ``task.claimed`` notification to ``env['work_inbox']``."""

    return await env["work_inbox"].handle_delivery(
        env["verify_to_team_work"](
            env[host_key],
            kind="task.claimed",
            body={
                "claim_id": claim_id or f"clm_{task_id}_{agent}",
                "task_id": task_id,
                "recovered": recovered,
            },
            agent=agent,
            session=session,
        )
    )


async def send_team_work(
    env: Mapping[str, Any],
    sender_key: str,
    *,
    kind: str,
    body: Mapping[str, Any],
    agent: Optional[str] = None,
    session: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Deliver any signed ``work.team`` frame to ``env['work_inbox']``."""

    sender = env[sender_key] if isinstance(sender_key, str) else sender_key
    return await env["work_inbox"].handle_delivery(
        env["verify_to_team_work"](
            sender,
            kind=kind,
            body=body,
            agent=agent,
            session=session,
            authority=authority,
        )
    )


def make_new_custody_request(
    task_id: str,
    *,
    team_id: str = TEAM,
    root_task_id: str = "root_1",
    parent_task_id: Optional[str] = "root_1",
    request_id: str = "req_1",
    task_number: int = 1,
    origin: str = "delegation",
    requester_id: str = "lead",
    requester_target: str = "agent",
    target_kind: str = "pool",
    target_id: str = "Researcher",
    dispatch_message_id: str = "msg_d1",
    authority_token: Optional[Mapping[str, Any]] = None,
    person_ref: Optional[str] = None,
    schedule_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    copy_expires_at: Optional[datetime] = None,
    now: datetime = NOW,
    **overrides: Any,
) -> NewTaskCustodyRequest:
    """Build a ``NewTaskCustodyRequest`` with sensible Protocol 1 defaults."""

    kwargs: dict[str, Any] = {
        "team_id": team_id,
        "task_id": task_id,
        "root_task_id": root_task_id,
        "parent_task_id": parent_task_id,
        "request_id": request_id,
        "task_number": task_number,
        "origin": origin,
        "requester_id": requester_id,
        "requester_target": requester_target,
        "target_kind": target_kind,
        "target_id": target_id,
        "dispatch_message_id": dispatch_message_id,
        "authority_token": authority_token,
        "person_ref": person_ref,
        "schedule_id": schedule_id,
        "objective_id": objective_id,
        "copy_expires_at": copy_expires_at,
        "now": now,
    }
    kwargs.update(overrides)
    return NewTaskCustodyRequest(**kwargs)


def claim_custody_record(
    repo: TeamCustodyRepository,
    task_id: str,
    claimant_agent_id: str = "worker_a",
    *,
    team_id: str = TEAM,
    claimant_runtime_id: str = "worker-host-1",
    claimant_agent_type: Optional[str] = "researcher",
    claimant_roles: frozenset[str] = frozenset({"worker_host"}),
    claimant_agent_types: Optional[frozenset[str]] = None,
    claimant_session_role: Optional[str] = "worker",
    window_seconds: int = 300,
    now: datetime = NOW,
    **overrides: Any,
) -> Any:
    """Invoke ``TeamCustodyRepository.process_claim`` with standard worker defaults."""

    agent_types = (
        claimant_agent_types
        if claimant_agent_types is not None
        else (frozenset({claimant_agent_type}) if claimant_agent_type else frozenset())
    )
    return repo.process_claim(
        team_id=team_id,
        task_id=task_id,
        claimant_agent_id=claimant_agent_id,
        claimant_runtime_id=claimant_runtime_id,
        claimant_agent_type=claimant_agent_type,
        claimant_roles=claimant_roles,
        claimant_agent_types=agent_types,
        claimant_session_role=claimant_session_role,
        custody_window={"renewed_by": "host_record", "seconds": window_seconds},
        now=now,
        **overrides,
    )


def seed_custody_task(
    custody: TeamCustodyRepository,
    *,
    team_id: str = TEAM,
    task_id: str,
    root_task_id: str,
    now: datetime = NOW,
    holder_agent_id: str = "lead_1",
    person_ref: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    task_number: int = 1,
    origin: str = "gateway_chat",
    requester_id: str = "gateway_1",
    requester_target: str = "gateway",
    target_kind: str = "agent",
    target_id: Optional[str] = None,
    dispatch_message_id: Optional[str] = None,
    authority_token: Optional[Mapping[str, Any]] = None,
    schedule_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    conversation_id: Optional[str] = None,
    copy_expires_at: Optional[datetime] = None,
    copy_expires_hours: Optional[int] = 1,
    decisions_ahead_json: Optional[str] = None,
    claim: bool = True,
    claimant_runtime_id: str = "rt_1",
    claimant_agent_type: str = "TeamArchitect",
    claimant_roles: frozenset[str] = frozenset({"lead_host"}),
    claimant_agent_types: Optional[frozenset[str]] = None,
    claimant_session_role: str = "lead",
    claimant_session_id: Optional[str] = None,
    custody_window: Optional[dict[str, Any]] = None,
    custody_window_minutes: int = 10,
    progress_state: Optional[str] = None,
) -> Any:
    """Canonical ``TeamCustodyRepository`` row seeder (record request copy + optional claim)."""
    expires = (
        copy_expires_at
        if copy_expires_at is not None
        else (now + timedelta(hours=copy_expires_hours) if copy_expires_hours is not None else None)
    )
    req = make_new_custody_request(
        task_id,
        team_id=team_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        request_id=request_id if request_id is not None else f"req_{root_task_id}",
        task_number=task_number,
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id if target_id is not None else holder_agent_id,
        dispatch_message_id=dispatch_message_id if dispatch_message_id is not None else f"msg_{task_id}",
        authority_token=authority_token,
        person_ref=person_ref,
        schedule_id=schedule_id,
        objective_id=objective_id,
        delivery_ref=delivery_ref,
        conversation_id=conversation_id,
        copy_expires_at=expires,
        now=now,
        decisions_ahead_json=decisions_ahead_json,
    )
    record = custody.record_task_request_copy(req)
    if claim:
        claim_overrides: dict[str, Any] = {}
        if claimant_session_id is not None:
            claim_overrides["claimant_session_id"] = claimant_session_id
        window = (
            custody_window
            if custody_window is not None
            else {
                "started_at": now.isoformat(),
                "ends_at": (now + timedelta(minutes=custody_window_minutes)).isoformat(),
            }
        )
        record = custody.process_claim(
            team_id=team_id,
            task_id=task_id,
            claimant_agent_id=holder_agent_id,
            claimant_runtime_id=claimant_runtime_id,
            claimant_agent_type=claimant_agent_type,
            claimant_roles=claimant_roles,
            claimant_agent_types=(
                claimant_agent_types if claimant_agent_types is not None else frozenset({claimant_agent_type})
            ),
            claimant_session_role=claimant_session_role,
            custody_window=window,
            now=now,
            **claim_overrides,
        )
    if progress_state is not None:
        with custody._connect() as conn:
            conn.begin_write()
            conn.execute(
                "UPDATE team_services_task_custody SET progress_state = ? WHERE team_id = ? AND task_id = ?",
                (progress_state, team_id, task_id),
            )
            conn.commit()
    return record


async def confirm_custody(
    coord: Any,
    task_id: str,
    *,
    custody_token: int = 1,
    sequence: int = 1,
    reason: str = "claimed",
    window_seconds: int = 300,
    authority: Any = None,
    authority_token: Any = None,
    authority_token_record: Any = None,
    authority_person_ref: Optional[str] = None,
    authority_root_task_id: Optional[str] = None,
    access_list: Optional[dict[str, Any]] = None,
    host_connection_class: str = "connected",
) -> Any:
    """Deliver a ``DecodedCustodyConfirmed`` event to a ``Protocol1CustodyCoordinator``."""

    return await coord.handle_custody_confirmed(
        make_decoded_custody_confirmed(
            task_id=task_id,
            custody_token=custody_token,
            sequence=sequence,
            reason=reason,
            window_seconds=window_seconds,
            authority_token=authority_token,
            authority_token_record=authority_token_record,
            authority_person_ref=authority_person_ref,
            authority_root_task_id=authority_root_task_id,
            access_list=access_list,
        ),
        SimpleNamespace(authority=authority),
        host_connection_class=host_connection_class,
    )


async def move_custody(
    coord: Any,
    task_id: str,
    *,
    custody_token: int = 1,
    sequence: int = 2,
    reason: str = "reassigned",
) -> Any:
    """Deliver a ``DecodedCustodyMoved`` event to a ``Protocol1CustodyCoordinator``."""

    return await coord.handle_custody_moved(
        make_decoded_custody_moved(
            task_id=task_id,
            custody_token=custody_token,
            sequence=sequence,
            reason=reason,
        )
    )


def make_custody_confirmed_body(
    task_id: str,
    *,
    custody_token: int = 1,
    sequence: int = 1,
    reason: str = "claimed",
    window_seconds: int = 300,
    authority_token: Any = None,
    authority_token_record: Any = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a standard ``custody.confirmed`` body dict."""

    body: dict[str, Any] = {
        "task_id": task_id,
        "custody_token": custody_token,
        "sequence": sequence,
        "reason": reason,
        "custody_window": {"renewed_by": "host_record", "seconds": window_seconds},
        "authority_token": authority_token,
        "authority_token_record": authority_token_record,
    }
    body.update(extra)
    return body


def make_work_bridge(
    env: dict[str, Any],
    agent: Any,
    identity: Any,
    *,
    clock: _FakeClock,
    agent_role: str = "worker",
    storage_settings: Optional[StorageSettings] = None,
    **overrides: Any,
) -> AgentProtocol1WorkBridge:
    """Build an ``AgentProtocol1WorkBridge`` wired to ``env`` with minimal boilerplate."""

    ss = storage_settings or env["custody_repo"].settings
    host = SimpleNamespace(
        identity=identity,
        nc=SimpleNamespace(jetstream=lambda: env["js"]),
        js=env["js"],
        profile=SimpleNamespace(runtime=identity.runtime),
        trust=env["persistent"],
        records=env["records"],
    )
    kwargs: dict[str, Any] = {
        "agent": agent,
        "team": TEAM,
        "agent_id": agent.id,
        "agent_role": agent_role,
        "host": host,
        "outbox_repository": Protocol1DurableOutboxRepository(ss),
        "clock": lambda: clock.now,
    }
    kwargs.update(overrides)
    return build_agent_protocol1_work_bridge(**kwargs)


def make_decoded_custody_confirmed(
    task_id: str,
    *,
    custody_token: int = 1,
    sequence: int = 1,
    reason: str = "claimed",
    window_seconds: int = 300,
    authority_token: Any = None,
    authority_token_record: Any = None,
    authority_person_ref: Optional[str] = None,
    authority_root_task_id: Optional[str] = None,
    access_list: Optional[dict[str, Any]] = None,
) -> DecodedCustodyConfirmed:
    """Build a ``DecodedCustodyConfirmed`` with standard host_record window defaults."""

    return DecodedCustodyConfirmed(
        task_id=task_id,
        custody_token=custody_token,
        sequence=sequence,
        reason=reason,
        custody_window={"renewed_by": "host_record", "seconds": window_seconds},
        authority_token=authority_token,
        authority_token_record=authority_token_record,
        authority_person_ref=authority_person_ref,
        authority_root_task_id=authority_root_task_id,
        access_list=access_list,
    )


def make_decoded_custody_moved(
    task_id: str,
    *,
    custody_token: int = 1,
    sequence: int = 2,
    reason: str = "reassigned",
) -> DecodedCustodyMoved:
    """Build a ``DecodedCustodyMoved`` with standard defaults."""

    return DecodedCustodyMoved(
        task_id=task_id,
        custody_token=custody_token,
        sequence=sequence,
        reason=reason,
    )


def make_root_token(
    env: Mapping[str, Any],
    root_task_id: str,
    *,
    clock: _FakeClock,
    request_id: Optional[str] = None,
    person_ref: Optional[str] = None,
    lifetime_seconds: int = 600,
    sender_key: str = "gw_id",
) -> dict[str, Any]:
    """Sign a ``root_task_token`` using ``env`` defaults."""

    return root_task_token(
        env[sender_key],
        team=TEAM,
        root_task_id=root_task_id,
        request_id=request_id or f"req_{root_task_id}",
        issued=clock.now,
        person_ref=person_ref if person_ref is not None else env["alice_ref"],
        lifetime_seconds=lifetime_seconds,
    )


async def call_custody_decide(
    env: Mapping[str, Any],
    sender_key: str,
    *,
    agent: Optional[str] = None,
    session: Optional[str] = None,
    body: Mapping[str, Any],
    authority: Optional[Mapping[str, Any]] = None,
    ops: Any = None,
) -> Any:
    """Invoke ``CustodyOperations.handle`` with a signed ``custody.decide`` frame."""

    sender = env[sender_key] if isinstance(sender_key, str) else sender_key
    target_ops = ops if ops is not None else env["custody_ops"]
    return await target_ops.handle(
        env["verify_svc_team_frame"](
            sender,
            kind="custody.decide",
            body=dict(body),
            agent=agent,
            session=session,
            authority=authority,
        )
    )


def make_verified_frame_stub(
    *,
    kind: str,
    message_id: str,
    idempotency_key: str,
    issued_at: str,
    expires_at: str,
    runtime: str,
    membership_epoch: int = 1,
    agent: Optional[str] = None,
    frame_digest: Optional[str] = None,
    certificate: Any = None,
    session: Any = None,
    authority: Any = None,
    raw: Optional[dict[str, Any]] = None,
    body: Optional[dict[str, Any]] = None,
    team: str = TEAM,
    installation: str = INSTALLATION,
) -> VerifiedFrame:
    """Build a ``VerifiedFrame`` with a typed ``WireModel`` body for unit tests."""

    raw_doc = raw if raw is not None else {}
    body_dict = (
        dict(body)
        if body is not None
        else (dict(raw_doc["body"]) if isinstance(raw_doc.get("body"), dict) else {})
    )
    frame_ns = SimpleNamespace(
        kind=kind,
        team=team,
        message_id=message_id,
        idempotency_key=idempotency_key,
        issued_at=issued_at,
        expires_at=expires_at,
        issuer=SimpleNamespace(
            installation=installation,
            team=team,
            runtime=runtime,
            membership_epoch=membership_epoch,
            agent=agent,
        ),
    )
    return make_test_verified_frame(
        kind,
        body_dict,
        frame=frame_ns,
        certificate=certificate,
        session=session,
        authority=authority,
        raw=raw_doc,
        replay_key=ReplayKey(
            installation=installation,
            runtime=runtime,
            membership_epoch=membership_epoch,
            message_id=message_id,
        ),
        frame_digest=frame_digest or f"dig_{message_id}",
        strict=False,
    )


def make_signed_delivery_stub(
    *,
    identity: Any,
    kind: str,
    body: dict[str, Any],
    now: datetime,
    cert_roles: tuple[str, ...] = (),
    cert_agent_types: tuple[str, ...] = (),
    agent: Optional[str] = None,
    session_role: Optional[str] = None,
    session_agent_type: Optional[str] = None,
    authority: Optional[dict[str, Any]] = None,
    auth_roles: Optional[tuple[str, ...]] = ("gateway",),
    runtime_override: Optional[str] = None,
    frame_digest: Optional[str] = None,
    audience: Optional[dict[str, Any]] = None,
) -> DurableDelivery:
    """Sign a durable frame and wrap it in a verified-frame ``DurableDelivery``."""

    signed = sign_durable_frame(
        identity=identity,
        kind=kind,
        team=TEAM,
        body=body,
        audience=audience or {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        issued_at=now,
        agent=agent,
        authority=authority,
    )
    auth_ns = None
    if authority is not None:
        bound = authority["bound_to"]
        auth_kwargs: dict[str, Any] = {
            "token": SimpleNamespace(
                person=authority.get("person"),
                schedule_id=authority.get("schedule_id"),
                bound_to=SimpleNamespace(
                    type=bound.get("type", "root_task"),
                    id=bound["id"],
                    request_id=bound.get("request_id"),
                ),
            ),
        }
        if auth_roles is not None:
            auth_kwargs["certificate"] = SimpleNamespace(roles=auth_roles)
        auth_ns = SimpleNamespace(**auth_kwargs)
    rt = runtime_override or getattr(identity, "runtime", identity.certificate.runtime)
    verified = make_verified_frame_stub(
        kind=kind,
        message_id=signed.message_id,
        idempotency_key=signed.idempotency_key,
        issued_at=format_timestamp(now),
        expires_at=format_timestamp(signed.expires_at_utc),
        runtime=rt,
        membership_epoch=identity.certificate.membership_epoch,
        agent=agent,
        frame_digest=frame_digest or f"dig_{signed.message_id}",
        certificate=SimpleNamespace(
            roles=cert_roles,
            agent_types=cert_agent_types,
            connection_class="connected",
        ),
        session=(
            SimpleNamespace(agent_role=session_role, agent_type=session_agent_type)
            if session_role is not None
            else None
        ),
        authority=auth_ns,
        raw=json.loads(signed.frame_text),
        body=body,
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", verified, now=now),
        message=SimpleNamespace(is_acked=False),
        stored_at=now,
        arrived_on="test.subject",
    )


def make_task_request_body(
    task_id: str,
    *,
    target_id: str = "worker_1",
    target_kind: str = "agent",
    origin: str = "delegation",
    root_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    reply_to_target: Optional[str] = None,
    reply_to_id: Optional[str] = None,
    topology: str = "hub_and_spoke",
    instructions: str = "work",
    extra: Optional[dict[str, Any]] = None,
    work_extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a standard ``task.request`` body dictionary."""

    if reply_to_target is None:
        reply_to_target = "edge" if origin == "person_request" else "agent"
    if reply_to_id is None:
        reply_to_id = "web" if reply_to_target == "edge" else "lead_1"
    work: dict[str, Any] = {
        "origin": origin,
        "root_task_id": root_task_id or task_id,
        "reply_to": {"target": reply_to_target, "id": reply_to_id},
        "topology": topology,
    }
    if parent_task_id is not None:
        work["parent_task_id"] = parent_task_id
    elif origin == "delegation" and root_task_id is not None:
        work["parent_task_id"] = root_task_id
    if work_extra:
        work.update(work_extra)
    body: dict[str, Any] = {
        "task_id": task_id,
        "target": {"kind": target_kind, "id": target_id},
        "work": work,
        "instructions": instructions,
    }
    if extra:
        body.update(extra)
    return body


def lead_to_worker_delivery(
    env: Mapping[str, Any],
    clock: _FakeClock,
    kind: str,
    body: dict[str, Any],
    *,
    sender_key: str = "lead_id",
    sender_agent: Optional[str] = "lead_1",
    sender_session: Optional[str] = "s-lead",
    receiver_agent: str = "worker_1",
    receiver_host_key: str = "w1_id",
    authority: Optional[dict[str, Any]] = None,
    issued_at: Optional[datetime] = None,
    stored_at: Optional[datetime] = None,
    verify_now: Optional[datetime] = None,
    subject_kind: str = "control",
) -> DurableDelivery:
    """Build a verified ``DurableDelivery`` from a team sender (default lead) to a worker."""

    return make_delivery(
        env=env,
        sender_id=env[sender_key],
        sender_agent=sender_agent,
        sender_session=sender_session,
        receiver_agent=receiver_agent,
        receiver_runtime=env[receiver_host_key].runtime,
        kind=kind,
        body=body,
        clock=clock,
        authority=authority,
        issued_at=issued_at,
        stored_at=stored_at,
        verify_now=verify_now,
        subject_kind=subject_kind,
    )
