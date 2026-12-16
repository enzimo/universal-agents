"""Unit, concurrency, PostgreSQL, and 0.9 upgrade tests for Step 7a Checkpoint 2:
team-services custody store, UA1_TEAM_VIEW_<team> task writer, TeamWorkInbox custody
integration, expired-unsent copy sweep, person departure cleanup, #227 F18 holder
checks on schedules.install, and run_context.sign root_task_id / claim_purpose.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest
from nats.js.errors import KeyNotFoundError, KeyWrongLastSequenceError

from access_control.people_directory import PeopleDirectory
from custom_agents.conversation_store import ConversationStore
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass, SystemScheduleKind
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import FrameRefused
from custom_messages.wire.models import MISSING
from custom_transport.protocol1.authority_tokens import root_task_token, schedule_permit_token
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from protocol1_durable.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from custom_transport.protocol1.state_records import StateRecords, require_record_key
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.runtime_state_repository import create_runtime_state_repository
from storage.schedule_occurrences import ScheduleOccurrenceV1
from storage.team_custody_repository import (
    LEGACY_CUSTODY_TABLE as LEGACY_TABLE,
    LEGACY_MIGRATION_REQUESTER,
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_COMPLETED,
    STATE_EXPIRED_UNSENT,
    STATE_FAILED,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    STATE_WITHDRAWN,
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from team_services.custody import TeamCustodyService
from team_services.dead_letters import TeamPersonDepartureService
from team_services.scheduler import SchedulerOperations
from team_services.schedules import ScheduleOperations
from team_services.team_view import TeamViewTaskWriter, team_view_task_key
from team_services.work_inbox import TeamWorkInbox
from tests.broker_access_support import (
    broker_gateway_identity,
    broker_people_store,
    broker_person_ref,
    broker_scheduler_identity,
    forget_task_context_keys,
)
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.scheduled_run_support import _verified_team_frame
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
    _FakeClock,
    example_identity,
)

NOW = FIXTURE_NOW


def _ensure_legacy_custody_schema(conn: Any) -> None:
    """Create the pre-Step-7b retired ``runtime_task_custody`` table for migration tests."""

    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {LEGACY_TABLE} (
            team_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            holder_agent_id TEXT NOT NULL,
            holder_named_agent_type TEXT,
            claimed_at TEXT NOT NULL,
            PRIMARY KEY (team_id, task_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{LEGACY_TABLE}_holder ON {LEGACY_TABLE}(holder_agent_id)"
    )


def _make_identities(tmp_path: Path, clock: _FakeClock) -> tuple[PersistentTrustStore, Any, Any, Any]:
    store, gw_id, lead_id, _, _, _ = _build_trust_and_hosts(tmp_path, clock)
    services_id = example_identity("team-services-1", "test-services-key-1", 2)
    persistent = PersistentTrustStore(store, tmp_path / "services-trust.json")
    return persistent, services_id, gw_id, lead_id


class _InMemoryKVEntry:
    def __init__(self, key: str, value: bytes, revision: int) -> None:
        self.key = key
        self.value = value
        self.revision = revision


class _InMemoryKVBucket:
    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, bytes]] = {}
        self.next_rev = 1
        self.fail_puts = False

    async def put(self, key: str, value: bytes) -> int:
        if self.fail_puts:
            raise RuntimeError("simulated transient KV failure")
        rev = self.next_rev
        self.next_rev += 1
        self.entries[key] = (rev, value)
        return rev

    async def get(self, key: str) -> _InMemoryKVEntry:
        found = self.entries.get(key)
        if found is None:
            raise KeyNotFoundError()
        return _InMemoryKVEntry(key, found[1], found[0])

    async def delete(self, key: str, *, last: Optional[int] = None) -> None:
        found = self.entries.get(key)
        if found is None:
            raise KeyNotFoundError()
        if last is not None and found[0] != last:
            raise KeyWrongLastSequenceError()
        del self.entries[key]


class _InMemoryKVJetStream:
    def __init__(self) -> None:
        self.buckets: dict[str, _InMemoryKVBucket] = {}
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def key_value(self, name: str) -> _InMemoryKVBucket:
        return self.buckets.setdefault(name, _InMemoryKVBucket())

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


class _InMemoryStateRecords(StateRecords):
    """StateRecords backed by ``_InMemoryKVJetStream`` with direct key listing."""

    async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
        bucket_name = self._bucket_name(record, team=team)
        bucket = await self._js.key_value(bucket_name)
        return sorted(k for k in bucket.entries if k.startswith(prefix))


def _make_outbox(
    storage: StorageSettings,
    identity: Any,
    js: Any,
    clock: _FakeClock,
) -> tuple[Protocol1DurableOutboxRepository, Protocol1DurableOutbox]:
    repo = Protocol1DurableOutboxRepository(storage)
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: identity,
        clock=lambda: clock.now,
    )
    return repo, outbox


def _admission(message_id: str, *, kind: str = "task.claimed", digest: Optional[str] = None) -> ReplayAdmission:
    return ReplayAdmission(
        receiver_scope=f"team~{TEAM}",
        installation=INSTALLATION,
        runtime="worker-host-1",
        membership_epoch=1,
        message_id=message_id,
        kind=kind,
        frame_digest=digest or f"digest_{message_id}",
        idempotency_key=f"{kind}:{message_id}",
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(days=7),
    )


def _delivery_from_signed(
    *,
    verified: Any,
    now: datetime,
    scope: str = f"team~{TEAM}",
) -> DurableDelivery:
    from custom_messages.wire.frame import VerifiedFrame
    from tests.team_services_support import make_test_verified_frame

    if not isinstance(verified, VerifiedFrame):
        verified = make_test_verified_frame(
            verified.frame.kind,
            verified.raw["body"],
            frame=verified.frame,
            certificate=getattr(verified, "certificate", None),
            session=getattr(verified, "session", None),
            authority=getattr(verified, "authority", None),
            raw=verified.raw,
            replay_key=getattr(verified, "replay_key", None),
            frame_digest=str(getattr(verified, "frame_digest", "0" * 64)),
            strict=False,
        )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(scope, verified, now=now),
        message=SimpleNamespace(metadata=SimpleNamespace(sequence=SimpleNamespace(stream=1), num_delivered=1)),
        stored_at=now,
        arrived_on=f"ua.v1.{TEAM}.sender.work.team",
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_custody_repository_racing_pool_claims_single_winner_and_atomic_outbox(
    backend: str, tmp_path: Path
) -> None:
    """SQLite BEGIN IMMEDIATE + PostgreSQL SELECT FOR UPDATE: exactly one winner on racing pool claims."""

    with backend_storage(backend, tmp_path) as storage:
        clock = _FakeClock(NOW)
        _, services_id, _, _ = _make_identities(tmp_path / "trust", clock)
        js = _InMemoryKVJetStream()
        outbox_repo, outbox = _make_outbox(storage, services_id, js, clock)
        custody = TeamCustodyRepository(storage)

        auth_token = {"token_id": "tok_pool_1", "person": "person_ada", "bound_to": {"type": "root_task", "id": "task_root_1"}}
        status, row, changed = custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_pool_race",
                root_task_id="task_root_1",
                parent_task_id="task_root_1",
                request_id="req_1",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="pool",
                target_id="researcher",
                dispatch_message_id="msg_dispatch_1",
                authority_token=auth_token,
                person_ref="person_ada",
                schedule_id=None,
                objective_id="obj_1",
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            ),
            replay_admission=_admission("msg_dispatch_1", kind="task.request"),
        )
        assert status is ReplayStatus.NEW and changed is True
        assert row is not None and row.state == STATE_QUEUED and row.authority_token == auth_token

        def _race_claim(idx: int) -> Any:
            agent_id = f"researcher-{idx}"
            window = {"renewed_by": "host_record", "seconds": 300}
            audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": agent_id}
            return custody.process_claim(
                team_id=TEAM,
                task_id="task_pool_race",
                claimant_agent_id=agent_id,
                claimant_runtime_id=f"worker-host-{idx}",
                claimant_agent_type="researcher",
                claimant_roles=frozenset({"worker_host"}),
                claimant_agent_types=frozenset({"researcher"}),
                claimant_session_role="worker",
                custody_window=window,
                now=NOW + timedelta(seconds=1),
                replay_admission=_admission(f"claim_{idx}"),
                build_confirmed_outbox=lambda rec: outbox.prepare_entry(
                    kind="custody.confirmed",
                    team=TEAM,
                    body={
                        "task_id": rec.task_id,
                        "custody_token": rec.custody_token,
                        "sequence": rec.custody_sequence,
                        "reason": "claimed",
                        "custody_window": window,
                    },
                    audience=audience,
                ),
                build_moved_outbox=lambda rec, reason: outbox.prepare_entry(
                    kind="custody.moved",
                    team=TEAM,
                    body={
                        "task_id": rec.task_id,
                        "custody_token": rec.custody_token,
                        "sequence": rec.custody_sequence,
                        "reason": reason,
                    },
                    audience=audience,
                ),
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(_race_claim, range(1, 7)))

        winners = [o for o in outcomes if o.decision == "confirmed"]
        losers = [o for o in outcomes if o.decision == "claimed_elsewhere"]
        assert len(winners) == 1
        assert len(losers) == 5

        winner = winners[0]
        assert winner.record is not None
        assert winner.record.custody_token == 1
        assert winner.record.custody_sequence == 1
        assert winner.outbox_entry is not None and winner.outbox_entry.kind == "custody.confirmed"
        assert outbox_repo.get(winner.outbox_entry.message_id) is not None

        for loser in losers:
            assert loser.outbox_entry is not None and loser.outbox_entry.kind == "custody.moved"
            assert outbox_repo.get(loser.outbox_entry.message_id) is not None
            assert loser.record is not None
            assert loser.record.holder_agent_id == winner.record.holder_agent_id
            assert loser.record.custody_token == 1

        # Sequences across the 6 outcomes are strictly unique 1..6.
        assert sorted(o.record.custody_sequence for o in outcomes if o.record is not None) == [1, 2, 3, 4, 5, 6]

        # Idempotent retry by the winner with a fresh claim message_id keeps custody_token=1 and advances sequence.
        winner_agent = winner.record.holder_agent_id
        assert winner_agent is not None
        retry = custody.process_claim(
            team_id=TEAM,
            task_id="task_pool_race",
            claimant_agent_id=winner_agent,
            claimant_runtime_id=winner.record.holder_runtime_id or "worker-host-1",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=2),
            replay_admission=_admission("claim_winner_retry"),
        )
        assert retry.decision == "already_holder"
        assert retry.record is not None and retry.record.custody_token == 1 and retry.record.custody_sequence == 7

        # Exact replay duplicate emits no new transition or outbox entry.
        dup = custody.process_claim(
            team_id=TEAM,
            task_id="task_pool_race",
            claimant_agent_id=winner_agent,
            claimant_runtime_id=winner.record.holder_runtime_id or "worker-host-1",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=3),
            replay_admission=_admission("claim_winner_retry"),
        )
        assert dup.decision == "duplicate" and dup.outbox_entry is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_custody_repository_holder_checks_handback_c01_expiry_and_departure(
    backend: str, tmp_path: Path
) -> None:
    """Claims rule 2, C01 omitted-token handback & edge failure, C03 provenance scrub, Step 1 expiry, departure."""

    with backend_storage(backend, tmp_path) as storage:
        clock = _FakeClock(NOW)
        _, services_id, _, _ = _make_identities(tmp_path / "trust", clock)
        js = _InMemoryKVJetStream()
        outbox_repo, outbox = _make_outbox(storage, services_id, js, clock)
        custody = TeamCustodyRepository(storage)

        # 1. Delegated agent task: wrong agent refused by Claims rule 2; right agent confirms.
        custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_deleg_1",
                root_task_id="task_root_1",
                parent_task_id="task_root_1",
                request_id="req_1",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="agent",
                target_id="worker_a",
                dispatch_message_id="msg_d1",
                authority_token={"token_id": "tok_1"},
                person_ref="person_ada",
                schedule_id="sched_1",
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
        bad_claim = custody.process_claim(
            team_id=TEAM,
            task_id="task_deleg_1",
            claimant_agent_id="worker_b",
            claimant_runtime_id="worker-host-2",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW,
        )
        assert bad_claim.decision == "invalid_claimant"

        ok_claim = custody.process_claim(
            team_id=TEAM,
            task_id="task_deleg_1",
            claimant_agent_id="worker_a",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW,
        )
        assert ok_claim.decision == "confirmed"

        # Non-holder handback and interrupted omitted-token handback are refused.
        refused_hb = custody.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_b",
            disposition="not_started",
            handback_custody_token=None,
            now=NOW,
        )
        assert refused_hb.refusal_code == "not_holder"

        refused_interrupted = custody.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            disposition="interrupted",
            handback_custody_token=None,
            now=NOW,
        )
        assert refused_interrupted.refusal_code == "stale_custody"

        # C01: initial not_started handback with omitted custody_token succeeds and releases holder.
        hb_ok = custody.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            disposition="not_started",
            handback_custody_token=None,
            now=NOW + timedelta(seconds=60),
        )
        assert hb_ok.applied is True and hb_ok.record is not None
        assert hb_ok.record.state == STATE_HANDED_BACK and hb_ok.record.holder_agent_id is None

        # Redispatch with new dispatch_message_id re-queues; re-claim gets custody_token=2.
        _, requeued, changed = custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_deleg_1",
                root_task_id="task_root_1",
                parent_task_id="task_root_1",
                request_id="req_1",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="agent",
                target_id="worker_a",
                dispatch_message_id="msg_d2",
                authority_token={"token_id": "tok_1"},
                person_ref="person_ada",
                schedule_id="sched_1",
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW + timedelta(seconds=61),
                has_reassignment=True,
                reassignment_prior_holder="worker_a",
            )
        )
        assert changed is True and requeued is not None and requeued.state == STATE_QUEUED
        reclaimed = custody.process_claim(
            team_id=TEAM,
            task_id="task_deleg_1",
            claimant_agent_id="worker_a",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=62),
        )
        assert reclaimed.decision == "confirmed" and reclaimed.record is not None and reclaimed.record.custody_token == 2

        # C34: Attempt 2 confirmation-timeout not_started handback with omitted custody_token succeeds
        # while progress_state has not advanced past 'accepted', enabling attempt 3 redispatch.
        hb2_ok = custody.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            disposition="not_started",
            handback_custody_token=None,
            now=NOW + timedelta(seconds=63),
        )
        assert hb2_ok.applied is True and hb2_ok.record is not None
        assert hb2_ok.record.state == STATE_HANDED_BACK and hb2_ok.record.holder_agent_id is None

        # Attempt 3 redispatch + claim (custody_token=3); once progress advances to 'in_progress',
        # omitted custody_token handback IS refused with stale_custody.
        _, requeued3, changed3 = custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_deleg_1",
                root_task_id="task_root_1",
                parent_task_id="task_root_1",
                request_id="req_1",
                task_number=2,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="agent",
                target_id="worker_a",
                dispatch_message_id="msg_d3",
                authority_token={"token_id": "tok_1"},
                person_ref="person_ada",
                schedule_id="sched_1",
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW + timedelta(seconds=63, milliseconds=100),
                has_reassignment=True,
                reassignment_prior_holder="worker_a",
            )
        )
        assert changed3 is True and requeued3 is not None and requeued3.state == STATE_QUEUED
        reclaimed3 = custody.process_claim(
            team_id=TEAM,
            task_id="task_deleg_1",
            claimant_agent_id="worker_a",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=63, milliseconds=200),
        )
        assert reclaimed3.decision == "confirmed" and reclaimed3.record is not None and reclaimed3.record.custody_token == 3

        prog = custody.record_task_progress_or_account_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            custody_token=3,
            progress_state="in_progress",
            now=NOW + timedelta(seconds=63, milliseconds=300),
            require_custody_token=True,
        )
        assert prog.applied is True and prog.record is not None and prog.record.progress_state == "in_progress"

        refused_after_progress = custody.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            disposition="not_started",
            handback_custody_token=None,
            now=NOW + timedelta(seconds=63, milliseconds=400),
        )
        assert refused_after_progress.refusal_code == "stale_custody"

        # Stale custody_token on task.result refused; valid token completes, scrubs authority_token, keeps provenance (C03).
        stale_res = custody.record_task_result_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=NOW + timedelta(seconds=64),
        )
        assert stale_res.refusal_code == "stale_custody"

        done = custody.record_task_result_copy(
            team_id=TEAM,
            task_id="task_deleg_1",
            sender_agent_id="worker_a",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=3,
            now=NOW + timedelta(seconds=65),
        )
        assert done.applied is True and done.record is not None
        assert done.record.state == STATE_COMPLETED
        assert done.record.authority_token is None
        assert done.record.holder_agent_id == "worker_a"
        assert done.record.person_ref == "person_ada"
        assert done.record.schedule_id == "sched_1"
        assert done.record.root_task_id == "task_root_1"
        assert done.record.should_delete_team_view(NOW + timedelta(seconds=65)) is True

        # 2. Edge-bound root task confirmation-timeout handback emits failed task.result to edge (C01).
        custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_root_edge",
                root_task_id="task_root_edge",
                parent_task_id=None,
                request_id="req_edge_1",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_edge_1",
                authority_token={"token_id": "tok_edge"},
                person_ref="person_ada",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
                delivery_ref="dr_web_1234567890abcdef",
                conversation_id="conv_web_1",
            )
        )
        custody.process_claim(
            team_id=TEAM,
            task_id="task_root_edge",
            claimant_agent_id="lead",
            claimant_runtime_id="lead-host-1",
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW,
        )
        edge_hb = custody.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_root_edge",
            sender_agent_id="lead",
            disposition="not_started",
            handback_custody_token=None,
            reason="custody_confirmation_timeout",
            now=NOW + timedelta(seconds=60),
            build_edge_failure_outbox=lambda rec: outbox.prepare_entry(
                kind="task.result",
                team=TEAM,
                body={
                    "task_id": rec.task_id,
                    "delivery_ref": rec.delivery_ref,
                    "conversation_id": rec.conversation_id,
                    "sequence": 1,
                    "outcome": {
                        "state": "failed",
                        "custody_token": rec.custody_token,
                        "failure": {"category": "error", "message": "Confirmation timed out."},
                    },
                },
                audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": rec.requester_id},
            ),
        )
        assert edge_hb.applied is True and edge_hb.record is not None
        assert edge_hb.record.state == STATE_FAILED
        # C20: edge not_started handback immediately revokes holder and marks team_view due for immediate deletion.
        assert edge_hb.record.holder_agent_id is None
        assert edge_hb.record.holder_runtime_id is None
        assert edge_hb.record.holder_agent_type is None
        assert edge_hb.record.custody_window is None
        assert edge_hb.record.prior_holder_agent_id == "lead"
        assert edge_hb.record.team_view_delete_after == NOW + timedelta(seconds=60)
        assert edge_hb.record.should_delete_team_view(NOW + timedelta(seconds=60)) is True
        assert edge_hb.outbox_entry is not None and edge_hb.outbox_entry.kind == "task.result"
        assert outbox_repo.get(edge_hb.outbox_entry.message_id) is not None

        # 3. Step 1 expired-unsent copy sweep and late-claim withdrawal.
        custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_exp_1",
                root_task_id="task_exp_1",
                parent_task_id=None,
                request_id="req_exp_1",
                task_number=1,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="pool",
                target_id="researcher",
                dispatch_message_id="msg_exp_1",
                authority_token={"token_id": "tok_exp"},
                person_ref="person_ada",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(seconds=10),
                now=NOW,
            )
        )
        assert custody.expire_unsent_copies(team_id=TEAM, now=NOW + timedelta(seconds=35)) == []
        expired = custody.expire_unsent_copies(team_id=TEAM, now=NOW + timedelta(seconds=45))
        assert [r.task_id for r in expired] == ["task_exp_1"]
        assert expired[0].state == STATE_EXPIRED_UNSENT and expired[0].authority_token is None

        late_claim = custody.process_claim(
            team_id=TEAM,
            task_id="task_exp_1",
            claimant_agent_id="researcher-1",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=50),
        )
        assert late_claim.decision == "withdrawn"

        # 4. Person departure cancels open rows and scrubs tokens.
        custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_depart_1",
                root_task_id="task_depart_1",
                parent_task_id=None,
                request_id="req_dep_1",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead",
                dispatch_message_id="msg_dep_1",
                authority_token={"token_id": "tok_dep"},
                person_ref="person_bo",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
        departed = custody.depart_person_tasks(team_id=TEAM, person_ref="person_bo", now=NOW + timedelta(seconds=5))
        assert [r.record.task_id for r in departed if r.record is not None] == ["task_depart_1"]
        assert departed[0].action == "withdrawn"
        assert departed[0].record is not None
        assert departed[0].record.state == STATE_WITHDRAWN and departed[0].record.authority_token is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_legacy_runtime_custody_migration_and_get_task_custody_precedence(
    backend: str, tmp_path: Path
) -> None:
    """SQLite + PostgreSQL: runtime_task_custody migrates idempotently and is dropped (Step 7b A4 / F28)."""

    with backend_storage(backend, tmp_path) as storage:
        runtime_repo = create_runtime_state_repository(storage_settings=storage)
        p = runtime_repo._dialect.bind  # type: ignore[attr-defined]
        with runtime_repo._connect() as conn:  # type: ignore[attr-defined]
            _ensure_legacy_custody_schema(conn)
            conn.execute(
                f"INSERT INTO {LEGACY_TABLE} (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p})",
                (TEAM, "legacy_task_1", "lead_old", "TeamArchitect", format_timestamp(NOW)),
            )
            conn.commit()

        custody = TeamCustodyRepository(storage)
        migrated = custody.get(TEAM, "legacy_task_1")
        assert migrated is not None
        assert migrated.state == STATE_CLAIMED
        assert migrated.holder_agent_id == "lead_old"
        assert migrated.holder_agent_type == "TeamArchitect"
        assert migrated.custody_token == 1
        assert migrated.requester_id == LEGACY_MIGRATION_REQUESTER
        assert custody.holds_root_task(TEAM, "lead_old", "legacy_task_1") is True

        # Step 7b (A4): legacy runtime_task_custody table is dropped after migration.
        from storage.sql_dialect import POSTGRES

        with runtime_repo._connect() as conn:  # type: ignore[attr-defined]
            if runtime_repo._dialect == POSTGRES:  # type: ignore[attr-defined]
                assert conn.execute("SELECT to_regclass(%s)", (LEGACY_TABLE,)).fetchone()[0] is None
            else:
                assert (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                        (LEGACY_TABLE,),
                    ).fetchone()
                    is None
                )

        # Re-opening is strictly idempotent after the drop and preserves protocol 1 rows.
        custody2 = TeamCustodyRepository(storage)
        assert custody2.get(TEAM, "legacy_task_1") is not None

        # RuntimeStateRepository.get_task_custody reads exclusively from team_services_task_custody.
        custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="p1_task_1",
                root_task_id="p1_task_1",
                parent_task_id=None,
                request_id="req_p1",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_new",
                dispatch_message_id="msg_p1",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=None,
                now=NOW,
            )
        )
        custody.process_claim(
            team_id=TEAM,
            task_id="p1_task_1",
            claimant_agent_id="lead_new",
            claimant_runtime_id="lead-host-1",
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW,
        )

        holders = runtime_repo.get_task_custody(TEAM, ["p1_task_1", "legacy_task_1"])
        assert holders["p1_task_1"].holder_agent_id == "lead_new"
        assert holders["legacy_task_1"].holder_agent_id == "lead_old"


def test_team_view_writer_work_inbox_custody_and_departure_lifecycle(tmp_path: Path) -> None:
    """End-to-end TeamWorkInbox + TeamCustodyService + TeamViewTaskWriter + TeamPersonDepartureService."""

    clock = _FakeClock(NOW)
    trust, services_id, gw_id, lead_id = _make_identities(tmp_path / "trust", clock)

    js = _InMemoryKVJetStream()
    records = _InMemoryStateRecords(js, lambda: services_id, trust)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "team.db")))
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo, outbox = _make_outbox(storage, services_id, js, clock)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team~{TEAM}")
    conversations = ConversationStore(
        db_path=str(tmp_path / "team.db"),
        storage_settings=storage,
        artifacts_dir=tmp_path / "artifacts",
    )
    team_view = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: records,
        repository=custody_repo,
        clock=lambda: clock.now,
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=conversations,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_service,
        outbox=outbox,
        clock=lambda: clock.now,
    )

    # Key safety for special characters in record_id
    special_task_id = "task:with/slashes:and:colons:1234567890"
    special_key = team_view_task_key(TEAM, special_task_id)
    assert special_key.startswith(f"{TEAM}.task.")
    assert len(special_key.split(".")) == 3

    async def scenario() -> None:
        # 1. Early task.claimed before task.request copy raises DeferDelivery cleanly.
        claim_frame = sign_durable_frame(
            identity=lead_id,
            kind="task.claimed",
            team=TEAM,
            body={"claim_id": "claim_early_1", "task_id": "task_root_web_1", "recovered": False},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issued_at=clock.now,
            agent="lead",
        )
        claim_verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind="task.claimed",
                message_id=claim_frame.message_id,
                idempotency_key=claim_frame.idempotency_key,
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(claim_frame.expires_at_utc),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=lead_id.certificate.runtime,
                    membership_epoch=lead_id.certificate.membership_epoch,
                    agent="lead",
                ),
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=lead_id.certificate.runtime,
                membership_epoch=lead_id.certificate.membership_epoch,
                message_id=claim_frame.message_id,
            ),
            frame_digest="digest_claim_1",
            certificate=lead_id.certificate,
            session=SimpleNamespace(agent_role="lead", agent_type="TeamArchitect"),
            authority=None,
            raw=json.loads(claim_frame.frame_text),
        )
        with pytest.raises(DeferDelivery):
            await inbox.handle_delivery(_delivery_from_signed(verified=claim_verified, now=clock.now))

        # 2. task.request copy from gateway creates queued custody and signed team_view entry (not_started).
        ada_ref = "p-" + ("a" * 22)
        bo_ref = "p-" + ("b" * 22)
        gw_auth = root_task_token(
            gw_id,
            team=TEAM,
            root_task_id="task_root_web_1",
            request_id="req_web_1",
            person_ref=ada_ref,
            issued=clock.now,
        )
        req_body = {
            "task_id": "task_root_web_1",
            "target": {"kind": "agent", "id": "lead"},
            "work": {
                "origin": "person_request",
                "reply_to": {"target": "edge", "id": "web"},
                "root_task_id": "task_root_web_1",
                "conversation_id": "conv_web_1",
                "delivery_ref": "dr_web_1234567890abcdef",
                "topology": "hub_and_spoke",
            },
            "instructions": "Summarize status.",
        }
        req_frame = sign_durable_frame(
            identity=gw_id,
            kind="task.request",
            team=TEAM,
            body=req_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issued_at=clock.now,
            authority=gw_auth,
        )
        req_verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind="task.request",
                message_id=req_frame.message_id,
                idempotency_key=req_frame.idempotency_key,
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(req_frame.expires_at_utc),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=gw_id.certificate.runtime,
                    membership_epoch=gw_id.certificate.membership_epoch,
                    agent=None,
                ),
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=gw_id.certificate.runtime,
                membership_epoch=gw_id.certificate.membership_epoch,
                message_id=req_frame.message_id,
            ),
            frame_digest="digest_req_1",
            certificate=gw_id.certificate,
            session=None,
            authority=SimpleNamespace(
                token=SimpleNamespace(
                    person=ada_ref,
                    schedule_id=None,
                    bound_to=SimpleNamespace(type="root_task", id="task_root_web_1", request_id="req_web_1"),
                )
            ),
            raw=json.loads(req_frame.frame_text),
        )
        assert await inbox.handle_delivery(_delivery_from_signed(verified=req_verified, now=clock.now)) is ReplayStatus.NEW

        key = team_view_task_key(TEAM, "task_root_web_1")
        stored = await records.read_report("team_view", key, now=clock.now)
        assert stored is not None
        require_record_key(stored.record, key)
        assert stored.record.body.state == "not_started"
        assert stored.record.body.holder is MISSING

        # 3. Retried task.claimed now confirms custody, publishes custody.confirmed, and updates team_view.
        clock.advance(1)
        assert await inbox.handle_delivery(_delivery_from_signed(verified=claim_verified, now=clock.now)) is ReplayStatus.NEW
        confirmed_publishes = [
            json.loads(payload.decode("utf-8"))
            for _subj, payload, hdrs in js.published
            if hdrs.get("UA-Kind") == "custody.confirmed"
        ]
        assert len(confirmed_publishes) == 1
        assert confirmed_publishes[0]["body"]["custody_token"] == 1
        assert confirmed_publishes[0]["body"]["custody_window"] == {"renewed_by": "host_record", "seconds": 300}
        assert confirmed_publishes[0]["authority"]["person"] == ada_ref

        stored_claimed = await records.read_report("team_view", key, now=clock.now)
        assert stored_claimed is not None
        assert stored_claimed.record.body.holder == "lead"
        assert stored_claimed.record.body.custody_token == 1
        assert stored_claimed.record.body.state == "accepted"

        # 4. Non-holder task.result is refused with DeliveryRefused("not_holder").
        bad_res_verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind="task.result",
                message_id="msg_bad_res",
                idempotency_key="task.result:bad",
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(clock.now + timedelta(hours=1)),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime="worker-host-2",
                    membership_epoch=1,
                    agent="impostor",
                ),
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime="worker-host-2",
                membership_epoch=1,
                message_id="msg_bad_res",
            ),
            frame_digest="digest_bad_res",
            certificate=lead_id.certificate,
            session=SimpleNamespace(agent_role="worker", agent_type="researcher"),
            authority=None,
            raw={
                "body": {
                    "task_id": "task_root_web_1",
                    "sequence": 1,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "spoof"}},
                }
            },
        )
        with pytest.raises(DeliveryRefused) as exc_not_holder:
            await inbox.handle_delivery(_delivery_from_signed(verified=bad_res_verified, now=clock.now))
        assert exc_not_holder.value.reason == "not_holder"

        # 5. Valid holder task.result keeps edge team_view entry (state='completed', holder='lead') until receipt!
        clock.advance(2)
        ok_res_verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind="task.result",
                message_id="msg_ok_res",
                idempotency_key="task.result:ok",
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(clock.now + timedelta(hours=1)),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=lead_id.certificate.runtime,
                    membership_epoch=lead_id.certificate.membership_epoch,
                    agent="lead",
                ),
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=lead_id.certificate.runtime,
                membership_epoch=lead_id.certificate.membership_epoch,
                message_id="msg_ok_res",
            ),
            frame_digest="digest_ok_res",
            certificate=lead_id.certificate,
            session=SimpleNamespace(agent_role="lead", agent_type="TeamArchitect"),
            authority=None,
            raw={
                "body": {
                    "task_id": "task_root_web_1",
                    "sequence": 1,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "done"}},
                }
            },
        )
        assert await inbox.handle_delivery(_delivery_from_signed(verified=ok_res_verified, now=clock.now)) is ReplayStatus.NEW
        stored_done = await records.read_report("team_view", key, now=clock.now)
        assert stored_done is not None
        assert stored_done.record.body.state == "completed"
        assert stored_done.record.body.holder == "lead"
        assert stored_done.record.body.custody_token == 1

        # 6. delivery.receipt deletes the edge team_view entry immediately.
        clock.advance(1)
        receipt_verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind="delivery.receipt",
                message_id="msg_receipt_1",
                idempotency_key="delivery.receipt:1",
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(clock.now + timedelta(hours=1)),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=gw_id.certificate.runtime,
                    membership_epoch=gw_id.certificate.membership_epoch,
                    agent=None,
                ),
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=gw_id.certificate.runtime,
                membership_epoch=gw_id.certificate.membership_epoch,
                message_id="msg_receipt_1",
            ),
            frame_digest="digest_receipt_1",
            certificate=gw_id.certificate,
            session=None,
            authority=None,
            raw={
                "issued_at": format_timestamp(clock.now),
                "body": {
                    "receipt_id": "rcpt_1",
                    "task_id": "task_root_web_1",
                    "conversation_id": "conv_web_1",
                    "via": "immediate",
                },
            },
        )
        assert await inbox.handle_delivery(_delivery_from_signed(verified=receipt_verified, now=clock.now)) is ReplayStatus.NEW
        assert await records.read_report("team_view", key, now=clock.now) is None

        # 7. Transient KV failure leaves team_view_dirty=1 and startup/upkeep reconciles + deletes orphan keys.
        bucket = await js.key_value(f"UA1_TEAM_VIEW_{TEAM}")
        orphan_key = team_view_task_key(TEAM, "orphan_crashed_task")
        await bucket.put(orphan_key, b"{}")
        bucket.fail_puts = True
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_dirty_1",
                root_task_id="task_dirty_1",
                parent_task_id=None,
                request_id="req_dirty_1",
                task_number=1,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="agent",
                target_id="worker_1",
                dispatch_message_id="msg_dirty_1",
                authority_token=None,
                person_ref=bo_ref,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=1),
                now=clock.now,
            )
        )
        dirty_rec = custody_repo.get(TEAM, "task_dirty_1")
        assert dirty_rec is not None and dirty_rec.team_view_dirty is True
        bucket.fail_puts = False
        published, deleted = await team_view.reconcile_startup(now=clock.now + timedelta(seconds=1))
        assert published >= 1 and deleted >= 1
        assert orphan_key not in bucket.entries
        assert await records.read_report("team_view", team_view_task_key(TEAM, "task_dirty_1"), now=clock.now) is not None

        # 8. Person departure via TeamPersonDepartureService cancels person_bo's task and removes its team_view key.
        access = AccessRepository(storage)
        access.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id="bo",
                person_ref=bo_ref,
                standing=PersonStanding.DISABLED,
                roles=(),
                changed_at_utc=clock.now,
            )
        )
        class _EmptyDlqLive:
            class _NC:
                async def request(self, subject: str, payload: bytes = b"", timeout: float = 5.0) -> Any:
                    _ = (subject, payload, timeout)
                    return SimpleNamespace(
                        data=json.dumps(
                            {"state": {"messages": 0, "first_seq": 0, "last_seq": 0}}
                        ).encode("utf-8")
                    )

            nc = _NC()

        departure = TeamPersonDepartureService(
            team_id=TEAM,
            live_fn=lambda: _EmptyDlqLive(),  # type: ignore[arg-type,return-value]
            people=PeopleDirectory(access, TEAM),
            custody=custody_service,
            clock=lambda: clock.now + timedelta(seconds=2),
        )
        dep_reply = await departure.delete_person_data(bo_ref)
        assert dep_reply.outcome == "ok"
        assert await records.read_report("team_view", team_view_task_key(TEAM, "task_dirty_1"), now=clock.now) is None
        departed_row = custody_repo.get(TEAM, "task_dirty_1")
        assert departed_row is not None and departed_row.state == STATE_WITHDRAWN

    asyncio.run(scenario())


def test_f18_schedules_install_holder_checks_for_root_task_run_permit_and_owner_permit(tmp_path: Path) -> None:
    """#227 F18: schedules.install enforces holder checks for gateway root_task, run permits, and owner permits."""

    forget_task_context_keys()
    try:
        live_now = datetime.now(timezone.utc)
        storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f18.db")))
        people_store = broker_people_store()
        people_store.register(TEAM, "ada", roles=("owner",))
        store = ScheduleStore(db_path=str(tmp_path / "f18.db"), storage_settings=storage)
        custody_repo = TeamCustodyRepository(storage)
        runtime_repo = create_runtime_state_repository(storage_settings=storage)
        ops = ScheduleOperations(
            store,
            PeopleDirectory(people_store, TEAM),
            None,
            lambda person: bool(set(person.roles) & {"owner", "admin"}),
            lambda: live_now,
            logging.getLogger("test.f18"),
            custody_repository=custody_repo,
            runtime_state_repository=runtime_repo,
        )

        gw_id = broker_gateway_identity(TEAM)
        sched_id = broker_scheduler_identity(TEAM)
        ada_ref = broker_person_ref("ada")

        def _body(req_id: str, sid: str) -> dict[str, Any]:
            return {
                "request_id": req_id,
                "schedule_id": sid,
                "mode": "create",
                "management_class": "user",
                "timing": {"kind": "interval", "interval_ms": 600_000},
                "repeat_count": 0,
                "enabled": True,
                "action": {"type": "task", "instruction": {"type": "inline", "text": "Run check."}},
            }

        # 1. Gateway root_task token: refused for non-holder, accepted for current holder, refused once closed.
        gw_tok = root_task_token(
            gw_id, team=TEAM, root_task_id="task_f18_root", request_id="req_f18_root", person_ref=ada_ref, issued=live_now
        )
        non_holder_frame = _verified_team_frame(
            "schedules.install", _body("req-f18-1", "sched_f18_1"), sender_agent="impostor_agent", authority=gw_tok, team=TEAM
        )
        with pytest.raises(FrameRefused) as refused_1:
            ops.answer(non_holder_frame)
        assert refused_1.value.code == "bad_authority"

        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_f18_root",
                root_task_id="task_f18_root",
                parent_task_id=None,
                request_id="req_f18_root",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_1",
                dispatch_message_id="msg_f18_1",
                authority_token=gw_tok,
                person_ref=ada_ref,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=live_now + timedelta(hours=1),
                now=live_now,
            )
        )
        custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_f18_root",
            claimant_agent_id="lead_1",
            claimant_runtime_id="lead-host-1",
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=live_now,
        )
        from storage.change_ledger import ChangeRequestStore

        ChangeRequestStore(storage).open(
            team_id=TEAM,
            request_id="req_f18_root",
            person_id="ada",
            root_task_id="task_f18_root",
            now=live_now,
        )
        holder_frame = _verified_team_frame(
            "schedules.install", _body("req-f18-2", "sched_f18_user"), sender_agent="lead_1", authority=gw_tok, team=TEAM
        )
        installed = ops.answer(holder_frame)
        assert installed["outcome"] == "ok" and installed["state"] == "installed"

        # 2. Standing run permit: refused for non-holder, refused request_closed when occurrence has no admitted
        #    change_requests row, and accepted once the occurrence has an admitted scheduled-run request (F10, C39).
        run_permit = schedule_permit_token(
            sched_id, team=TEAM, schedule_id="sched_f18_user", person_ref=ada_ref, owner_permit=False, issued=live_now
        )
        bad_run_frame = _verified_team_frame(
            "schedules.install",
            _body("req-f18-3", "sched_from_permit"),
            sender_agent="worker_other",
            authority=run_permit,
            team=TEAM,
        )
        with pytest.raises(FrameRefused) as refused_2:
            ops.answer(bad_run_frame)
        assert refused_2.value.code == "bad_authority"

        occ = ScheduleOccurrenceV1(
            occurrence_id="occ_f18_1",
            schedule_id="sched_f18_user",
            team_id=TEAM,
            agent_id="worker_holder",
            owner_canonical_user_id="ada",
            named_agent_type="Researcher",
            execution_digest="digest_occ_1",
            task_id="task_occ_1",
            due_at=live_now.isoformat(),
            admitted_at_utc=live_now.isoformat(),
            claim_token="claim_f18_1",
            state="admitted",
            finished_at_utc=None,
        )
        with store.worker_records._connect() as conn:
            conn.execute(
                """INSERT INTO schedule_occurrences
                   (occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id,
                    state, due_at, admitted_at, finished_at, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    occ.occurrence_id,
                    occ.schedule_id,
                    occ.task_id,
                    occ.team_id,
                    occ.owner_canonical_user_id,
                    occ.agent_id,
                    occ.state,
                    live_now.isoformat(),
                    live_now.isoformat(),
                    None,
                    occ.model_dump_json(),
                ),
            )
            conn.commit()
        unadmitted_run_frame = _verified_team_frame(
            "schedules.install",
            _body("req-f18-4-unadmitted", "sched_from_permit"),
            sender_agent="worker_holder",
            authority=run_permit,
            team=TEAM,
        )
        assert ops.answer(unadmitted_run_frame)["outcome"] == "request_closed"

        ChangeRequestStore(storage).open(
            team_id=TEAM,
            request_id="schedule_run_f18_occ_1",
            person_id="ada",
            root_task_id="task_occ_1",
            now=live_now,
        )
        ok_run_frame = _verified_team_frame(
            "schedules.install",
            _body("req-f18-4", "sched_from_permit"),
            sender_agent="worker_holder",
            authority=run_permit,
            team=TEAM,
        )
        permit_reply = ops.answer(ok_run_frame)
        assert permit_reply["outcome"] == "ok" and permit_reply["state"] == "installed"

        # 3. Standing owner permit: refused for worker session or non-lead host; accepted for lead_host + lead session
        # on an active system-managed schedule (and refused as not_allowed if backing schedule is a user schedule).
        from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta

        sys_sched = ScheduledMessage(
            schedule_id="sched_sys_maint",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Maintain team."),
            payload_meta=MessageMeta(
                from_agent_name="user",
                gateway_context=GatewayContext(canonical_user_id="ada"),
            ),
            interval_ms=3_600_000,
            claim_team_id=TEAM,
            owner_canonical_user_id="ada",
        )
        store.add(sys_sched, claim_team_id=TEAM, owner_vouched=True)
        owner_permit = schedule_permit_token(
            sched_id, team=TEAM, schedule_id="sched_sys_maint", person_ref=ada_ref, owner_permit=True, issued=live_now
        )
        worker_owner_frame = _verified_team_frame(
            "schedules.install",
            _body("req-f18-5", "sched_from_owner"),
            sender_agent="worker_1",
            authority=owner_permit,
            team=TEAM,
            sender_roles=frozenset({"worker_host"}),
            session_agent_role="worker",
        )
        with pytest.raises(FrameRefused) as refused_3:
            ops.answer(worker_owner_frame)
        assert refused_3.value.code == "bad_authority"

        from tests.scheduled_run_support import seed_test_permit_run

        seed_test_permit_run(
            store,
            team_id=TEAM,
            schedule_id="sched_sys_maint",
            task_id="task_f18_owner_maint",
            request_id="schedule_run_f18_owner_maint",
            agent_id="lead_1",
            person_id="ada",
            now=live_now,
        )
        lead_owner_frame = _verified_team_frame(
            "schedules.install",
            _body("req-f18-6", "sched_from_owner"),
            sender_agent="lead_1",
            authority=owner_permit,
            team=TEAM,
            sender_roles=frozenset({"lead_host"}),
            session_agent_role="lead",
        )
        owner_reply = ops.answer(lead_owner_frame)
        assert owner_reply["outcome"] == "ok" and owner_reply["state"] == "installed"

        # Owner permit pointing at a non-system user schedule is refused even for lead_host + lead session.
        user_owner_permit = schedule_permit_token(
            sched_id, team=TEAM, schedule_id="sched_f18_user", person_ref=ada_ref, owner_permit=True, issued=live_now
        )
        bad_source_frame = _verified_team_frame(
            "schedules.install",
            _body("req-f18-7", "sched_from_bad_owner"),
            sender_agent="lead_1",
            authority=user_owner_permit,
            team=TEAM,
            sender_roles=frozenset({"lead_host"}),
            session_agent_role="lead",
        )
        bad_source_reply = ops.answer(bad_source_frame)
        assert bad_source_reply["outcome"] == "not_allowed"
    finally:
        forget_task_context_keys()


def test_scheduler_run_context_sign_root_task_id_and_claim_purpose_authorization(tmp_path: Path) -> None:
    """C04 / tweak #4: run_context.sign binds caller root_task_id and enforces lead-only claim_purpose rules."""

    forget_task_context_keys()
    try:
        live_now = datetime.now(timezone.utc)
        storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "sched.db")))
        people_store = broker_people_store()
        people_store.register(TEAM, "ada", roles=("owner",))
        store = ScheduleStore(db_path=str(tmp_path / "sched.db"), storage_settings=storage)
        sched_id = broker_scheduler_identity(TEAM)
        scheduler = SchedulerOperations(
            store,
            PeopleDirectory(people_store, TEAM),
            TEAM,
            identity_fn=lambda: sched_id,
            verifier_fn=lambda: None,
            heartbeat_store_fn=lambda: None,  # type: ignore[arg-type,return-value]
            clock=lambda: live_now,
            logger=logging.getLogger("test.scheduler_c04"),
        )

        from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta

        ada_meta = MessageMeta(
            from_agent_name="user",
            gateway_context=GatewayContext(canonical_user_id="ada"),
        )
        # Seed a user schedule, a MEMORY_REVIEW system schedule, and an INTERNAL_IMPROVEMENT maintenance schedule.
        user_sched = ScheduledMessage(
            schedule_id="sched_user_1",
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="User job."),
            payload_meta=ada_meta,
            interval_ms=3_600_000,
            claim_team_id=TEAM,
            owner_canonical_user_id="ada",
            next_fire_at=(live_now - timedelta(minutes=1)).isoformat(),
        )
        mem_sched = ScheduledMessage(
            schedule_id="sched_mem_1",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.MEMORY_REVIEW_USERMEM,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Review memory."),
            payload_meta=ada_meta,
            interval_ms=3_600_000,
            claim_team_id=TEAM,
            owner_canonical_user_id="ada",
        )
        maint_sched = ScheduledMessage(
            schedule_id="sched_maint_1",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Improve team."),
            payload_meta=ada_meta,
            interval_ms=3_600_000,
            claim_team_id=TEAM,
            owner_canonical_user_id="ada",
        )
        store.add(user_sched, claim_team_id=TEAM, owner_vouched=True)
        store.add(mem_sched, claim_team_id=TEAM, owner_vouched=True)
        store.add(maint_sched, claim_team_id=TEAM, owner_vouched=True)
        with sqlite3.connect(tmp_path / "sched.db") as conn:
            conn.execute(
                "UPDATE scheduled_messages SET next_fire_at = ? WHERE schedule_id = ?",
                ((live_now - timedelta(minutes=1)).isoformat(), "sched_user_1"),
            )
            conn.commit()

        claimed = store.claim_next_due(
            claimer_agent_id="worker_1",
            claimer_named_agent_type=None,
            claimer_team_id=TEAM,
            allow_unscoped=True,
        )
        assert claimed is not None and claimed["schedule_id"] == "sched_user_1"
        assert claimed["claim_token"] is not None

        def _sign_frame(
            body: dict[str, Any],
            *,
            agent: str,
            roles: frozenset[str],
            session_role: str,
        ) -> Any:
            from tests.team_services_support import make_test_verified_frame

            return make_test_verified_frame(
                "run_context.sign",
                body,
                frame=SimpleNamespace(kind="run_context.sign", issuer=SimpleNamespace(agent=agent)),
                certificate=SimpleNamespace(roles=roles),
                session=SimpleNamespace(agent_role=session_role),
                strict=False,
            )

        # 1. Standard claim checks and binds root_task_id against the claimed occurrence's deterministic id.
        from custom_agents.schedule_occurrences import expected_scheduled_run_task_id

        claimed_sched = store.get_scheduled_message("sched_user_1")
        assert claimed_sched is not None
        expected_user_task_id = expected_scheduled_run_task_id(claimed_sched)
        assert expected_user_task_id is not None

        wrong_claim_reply = scheduler.answer(
            _sign_frame(
                {
                    "request_id": "req_sign_1_wrong",
                    "schedule_id": "sched_user_1",
                    "claim_token": claimed["claim_token"],
                    "root_task_id": "task_bound_exact_1",
                    "scheduled_job_id": "sched_user_1",
                    "conversation_id": "conv_1",
                },
                agent="worker_1",
                roles=frozenset({"worker_host"}),
                session_role="worker",
            )
        )
        assert wrong_claim_reply["outcome"] == "claim_not_held"

        claim_reply = scheduler.answer(
            _sign_frame(
                {
                    "request_id": "req_sign_1",
                    "schedule_id": "sched_user_1",
                    "claim_token": claimed["claim_token"],
                    "root_task_id": expected_user_task_id,
                    "scheduled_job_id": "sched_user_1",
                    "conversation_id": "conv_1",
                },
                agent="worker_1",
                roles=frozenset({"worker_host"}),
                session_role="worker",
            )
        )
        assert claim_reply["outcome"] == "ok"
        assert claim_reply["authority"]["bound_to"]["id"] == expected_user_task_id

        # 2. lead_memory_review: worker refused; lead on user schedule refused; lead on MEMORY_REVIEW succeeds.
        worker_mem = scheduler.answer(
            _sign_frame(
                {
                    "request_id": "req_sign_2",
                    "schedule_id": "sched_mem_1",
                    "claim_purpose": "lead_memory_review",
                    "root_task_id": "task_mem_exact_1",
                    "scheduled_job_id": "sched_mem_1",
                    "conversation_id": "conv_1",
                },
                agent="worker_1",
                roles=frozenset({"worker_host"}),
                session_role="worker",
            )
        )
        assert worker_mem["outcome"] == "claim_not_held"

        lead_wrong_sched = scheduler.answer(
            _sign_frame(
                {
                    "request_id": "req_sign_3",
                    "schedule_id": "sched_user_1",
                    "claim_purpose": "lead_memory_review",
                    "root_task_id": "task_mem_exact_2",
                    "scheduled_job_id": "sched_user_1",
                    "conversation_id": "conv_1",
                },
                agent="lead_1",
                roles=frozenset({"lead_host"}),
                session_role="lead",
            )
        )
        assert lead_wrong_sched["outcome"] == "claim_not_held"

        lead_mem_ok = scheduler.answer(
            _sign_frame(
                {
                    "request_id": "req_sign_4",
                    "schedule_id": "sched_mem_1",
                    "claim_purpose": "lead_memory_review",
                    "root_task_id": "task_mem_exact_3",
                    "scheduled_job_id": "sched_mem_1",
                    "conversation_id": "conv_1",
                },
                agent="lead_1",
                roles=frozenset({"lead_host"}),
                session_role="lead",
            )
        )
        assert lead_mem_ok["outcome"] == "ok"
        assert lead_mem_ok["system_work"] is False
        assert lead_mem_ok["authority"]["bound_to"]["id"] == "task_mem_exact_3"
        assert lead_mem_ok["authority"]["person"] == broker_person_ref("ada")

        # 3. lead_owner_escalation: lead on active maintenance schedule gets owner's person_ref bound to root_task_id.
        lead_esc_ok = scheduler.answer(
            _sign_frame(
                {
                    "request_id": "req_sign_5",
                    "schedule_id": "sched_maint_1",
                    "claim_purpose": "lead_owner_escalation",
                    "root_task_id": "task_esc_exact_1",
                    "scheduled_job_id": "sched_maint_1",
                    "conversation_id": "conv_1",
                },
                agent="lead_1",
                roles=frozenset({"lead_host"}),
                session_role="lead",
            )
        )
        assert lead_esc_ok["outcome"] == "ok"
        assert lead_esc_ok["system_work"] is False
        assert lead_esc_ok["authority"]["bound_to"]["id"] == "task_esc_exact_1"
        assert lead_esc_ok["authority"]["person"] == broker_person_ref("ada")

        # 4. C14: reserved schedule permit prefixes in root_task_id are rejected across all purposes.
        for forged_prefix in (
            "schedule_permit:sched_user_1",
            "schedule_owner_permit:sched_maint_1",
            "schedule_unvouched_permit:sched_user_1",
        ):
            forged_claim = scheduler.answer(
                _sign_frame(
                    {
                        "request_id": f"req_forged_{forged_prefix}",
                        "schedule_id": "sched_user_1",
                        "claim_token": claimed["claim_token"],
                        "root_task_id": forged_prefix,
                        "scheduled_job_id": "sched_user_1",
                        "conversation_id": "conv_1",
                    },
                    agent="worker_1",
                    roles=frozenset({"worker_host"}),
                    session_role="worker",
                )
            )
            assert forged_claim["outcome"] == "claim_not_held"

            forged_lead = scheduler.answer(
                _sign_frame(
                    {
                        "request_id": f"req_forged_lead_{forged_prefix}",
                        "schedule_id": "sched_maint_1",
                        "claim_purpose": "lead_owner_escalation",
                        "root_task_id": forged_prefix,
                        "scheduled_job_id": "sched_maint_1",
                        "conversation_id": "conv_1",
                    },
                    agent="lead_1",
                    roles=frozenset({"lead_host"}),
                    session_role="lead",
                )
            )
            assert forged_lead["outcome"] == "claim_not_held"
    finally:
        forget_task_context_keys()


def test_c13_terminal_custody_rows_refuse_late_copies_and_handle_ts_loopback(tmp_path: Path) -> None:
    """C13: terminal custody rows cannot be overwritten or reopened by retained holders;
    omitted custody_token on non-rejected task.result is refused; team_services' own edge-failure
    loop-back is an idempotent no-op and edge handback ends root blobs directly."""

    clock = _FakeClock(NOW)
    persistent_trust, services_id, gw_id, lead_id = _make_identities(tmp_path / "trust", clock)
    lead_id = lead_id.with_session("lead_1", "s-lead-1")
    worker_id = lead_id.with_session("worker_1", "s-worker-1")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c13.db")))
    repo = TeamCustodyRepository(storage)
    js = _InMemoryKVJetStream()
    records = _InMemoryStateRecords(js, lambda: services_id, persistent_trust)
    _, outbox = _make_outbox(storage, services_id, js, clock)
    ended_blob_tasks: list[tuple[str, bool]] = []

    class _FakeBlobs:
        async def record_request_task(self, **kwargs: Any) -> None:
            _ = kwargs

        async def mark_request_ended_for_task(
            self,
            task_id: str,
            *,
            ended_at: datetime,
            sender_is_lead: bool,
            sender_is_team_services: bool,
        ) -> None:
            _ = (ended_at, sender_is_lead)
            ended_blob_tasks.append((task_id, sender_is_team_services))

    writer = TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: records, repository=repo, clock=lambda: clock.now)
    service = TeamCustodyService(
        team_id=TEAM,
        repository=repo,
        team_view=writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        blobs=_FakeBlobs(),  # type: ignore[arg-type]
        clock=lambda: clock.now,
    )
    bucket_name = f"UA1_TEAM_VIEW_{TEAM}"
    seq_counter = 0

    def _signed_delivery(
        *,
        identity: Any,
        kind: str,
        body: dict[str, Any],
        now: datetime,
        agent: Optional[str] = None,
        cert_roles: tuple[str, ...] = (),
        cert_agent_types: tuple[str, ...] = (),
        session_role: Optional[str] = None,
        session_agent_type: Optional[str] = None,
        authority: Optional[dict[str, Any]] = None,
    ) -> DurableDelivery:
        nonlocal seq_counter
        seq_counter += 1
        signed = sign_durable_frame(
            identity=identity,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            authority=authority,
            issued_at=now,
            agent=agent,
        )
        auth_ns = None
        if authority is not None:
            auth_ns = SimpleNamespace(
                token=SimpleNamespace(
                    bound_to=SimpleNamespace(
                        id=authority["bound_to"]["id"],
                        request_id=authority["bound_to"].get("request_id"),
                    ),
                    person=authority.get("person"),
                    schedule_id=authority.get("schedule_id"),
                )
            )
        verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind=kind,
                message_id=signed.message_id,
                idempotency_key=signed.idempotency_key,
                issued_at=format_timestamp(now),
                expires_at=format_timestamp(signed.expires_at_utc),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=identity.certificate.runtime,
                    membership_epoch=identity.certificate.membership_epoch,
                    agent=agent,
                ),
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=identity.certificate.runtime,
                membership_epoch=identity.certificate.membership_epoch,
                message_id=signed.message_id,
            ),
            frame_digest=f"digest_c13_{seq_counter}",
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
        )
        return _delivery_from_signed(verified=verified, now=now)

    async def _run() -> None:
        # -- 1. Delegated task completed -> late result/handback/progress/account refused with task_closed.
        req_del = _signed_delivery(
            identity=lead_id,
            kind="task.request",
            body={
                "task_id": "task_c13_del",
                "target": {"kind": "agent", "id": "worker_1"},
                "work": {
                    "origin": "delegation",
                    "reply_to": {"target": "agent", "id": "lead_1"},
                    "root_task_id": "task_c13_root",
                    "parent_task_id": "task_c13_root",
                    "topology": "hub_and_spoke",
                },
                "instructions": "Run delegated work",
            },
            now=clock.now,
            agent="lead_1",
            cert_roles=("lead_host",),
            session_role="lead",
            session_agent_type="TeamLead",
        )
        await service.handle_task_request_copy(req_del)
        claim_del = _signed_delivery(
            identity=worker_id,
            kind="task.claimed",
            body={"claim_id": "cl_c13_1", "task_id": "task_c13_del", "recovered": False},
            now=clock.now,
            agent="worker_1",
            cert_roles=("worker_host",),
            cert_agent_types=("Researcher",),
            session_role="worker",
            session_agent_type="Researcher",
        )
        await service.handle_task_claimed(claim_del)

        # Omitted custody_token on non-rejected task.result is refused (stale_custody).
        missing_tok = repo.record_task_result_copy(
            team_id=TEAM,
            task_id="task_c13_del",
            sender_agent_id="worker_1",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=None,
            now=clock.now,
        )
        assert not missing_tok.applied and missing_tok.refusal_code == "stale_custody"

        res_del = _signed_delivery(
            identity=worker_id,
            kind="task.result",
            body={
                "task_id": "task_c13_del",
                "sequence": 1,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "done"}},
            },
            now=clock.now,
            agent="worker_1",
            cert_roles=("worker_host",),
            session_role="worker",
            session_agent_type="Researcher",
        )
        assert await service.handle_task_result_copy(res_del) is ReplayStatus.NEW
        # Exact replay of the completing message_id returns DUPLICATE rather than task_closed.
        assert await service.handle_task_result_copy(res_del) is ReplayStatus.DUPLICATE
        assert team_view_task_key(TEAM, "task_c13_del") not in js.buckets[bucket_name].entries

        # Late result, handback, progress, and account from retained holder all refuse with task_closed.
        late_res = _signed_delivery(
            identity=worker_id,
            kind="task.result",
            body={
                "task_id": "task_c13_del",
                "sequence": 2,
                "outcome": {
                    "state": "failed",
                    "custody_token": 1,
                    "failure": {"category": "error", "message": "late fail"},
                },
            },
            now=clock.now,
            agent="worker_1",
            cert_roles=("worker_host",),
            session_role="worker",
            session_agent_type="Researcher",
        )
        with pytest.raises(DeliveryRefused) as exc_late_res:
            await service.handle_task_result_copy(late_res)
        assert exc_late_res.value.reason == "task_closed"

        late_hb = _signed_delivery(
            identity=worker_id,
            kind="task.handback",
            body={
                "handback_id": "hb_c13_late",
                "task_id": "task_c13_del",
                "disposition": "interrupted",
                "custody_token": 1,
                "launch_id": "launch_1",
                "reason": "late",
                "actions": [],
            },
            now=clock.now,
            agent="worker_1",
            cert_roles=("worker_host",),
            session_role="worker",
            session_agent_type="Researcher",
        )
        with pytest.raises(DeliveryRefused) as exc_late_hb:
            await service.handle_task_handback_copy(late_hb)
        assert exc_late_hb.value.reason == "task_closed"

        late_prog = _signed_delivery(
            identity=worker_id,
            kind="task.progress",
            body={
                "task_id": "task_c13_del",
                "sequence": 3,
                "custody_token": 1,
                "status": "still running",
                "state": "working",
            },
            now=clock.now,
            agent="worker_1",
            cert_roles=("worker_host",),
            session_role="worker",
            session_agent_type="Researcher",
        )
        with pytest.raises(DeliveryRefused) as exc_late_prog:
            await service.handle_task_progress_copy(late_prog)
        assert exc_late_prog.value.reason == "task_closed"

        late_acct = _signed_delivery(
            identity=worker_id,
            kind="task.account",
            body={
                "task_id": "task_c13_del",
                "steer_id": "st_1",
                "sequence": 1,
                "stage": {"type": "safe_point", "note": "late"},
            },
            now=clock.now,
            agent="worker_1",
            cert_roles=("worker_host",),
            session_role="worker",
            session_agent_type="Researcher",
        )
        with pytest.raises(DeliveryRefused) as exc_late_acct:
            await service.handle_task_account_copy(late_acct)
        assert exc_late_acct.value.reason == "task_closed"

        row_del = repo.get(TEAM, "task_c13_del")
        assert row_del is not None and row_del.state == STATE_COMPLETED
        assert team_view_task_key(TEAM, "task_c13_del") not in js.buckets[bucket_name].entries

        # -- 2. Edge-bound task completed -> not_started handback cannot overwrite or emit failed result.
        req_edge_done = _signed_delivery(
            identity=gw_id,
            kind="task.request",
            body={
                "task_id": "task_c13_edge_done",
                "target": {"kind": "agent", "id": "lead_1"},
                "work": {
                    "origin": "person_request",
                    "reply_to": {"target": "edge", "id": "web"},
                    "root_task_id": "task_c13_edge_done",
                    "delivery_ref": "dr_c13_edge_done_0001",
                    "conversation_id": "conv_c13_1",
                    "topology": "hub_and_spoke",
                },
                "instructions": "Hello",
            },
            now=clock.now,
            cert_roles=("gateway",),
        )
        await service.handle_task_request_copy(req_edge_done)
        await service.handle_task_claimed(
            _signed_delivery(
                identity=lead_id,
                kind="task.claimed",
                body={"claim_id": "cl_c13_2", "task_id": "task_c13_edge_done", "recovered": False},
                now=clock.now,
                agent="lead_1",
                cert_roles=("lead_host",),
                session_role="lead",
                session_agent_type="TeamLead",
            )
        )
        await service.handle_task_result_copy(
            _signed_delivery(
                identity=lead_id,
                kind="task.result",
                body={
                    "task_id": "task_c13_edge_done",
                    "sequence": 1,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "ok"}},
                },
                now=clock.now,
                agent="lead_1",
                cert_roles=("lead_host",),
                session_role="lead",
                session_agent_type="TeamLead",
            )
        )
        published_before = len(js.published)
        with pytest.raises(DeliveryRefused) as exc_edge_hb:
            await service.handle_task_handback_copy(
                _signed_delivery(
                    identity=lead_id,
                    kind="task.handback",
                    body={
                        "handback_id": "hb_c13_edge_spurious",
                        "task_id": "task_c13_edge_done",
                        "disposition": "not_started",
                        "custody_token": 1,
                        "launch_id": "launch_2",
                        "reason": "spurious",
                        "actions": [],
                    },
                    now=clock.now,
                    agent="lead_1",
                    cert_roles=("lead_host",),
                    session_role="lead",
                    session_agent_type="TeamLead",
                )
            )
        assert exc_edge_hb.value.reason == "task_closed"
        assert len(js.published) == published_before
        row_edge_done = repo.get(TEAM, "task_c13_edge_done")
        assert row_edge_done is not None and row_edge_done.state == STATE_COMPLETED

        # -- 3. Edge-bound confirmation-timeout handback ends blobs directly; ts loop-back is no-op;
        #       late holder task.result is refused with task_closed.
        req_edge_hb = _signed_delivery(
            identity=gw_id,
            kind="task.request",
            body={
                "task_id": "task_c13_edge_hb",
                "target": {"kind": "agent", "id": "lead_1"},
                "work": {
                    "origin": "person_request",
                    "reply_to": {"target": "edge", "id": "web"},
                    "root_task_id": "task_c13_edge_hb",
                    "delivery_ref": "dr_c13_edge_hb_0002",
                    "conversation_id": "conv_c13_2",
                    "topology": "hub_and_spoke",
                },
                "instructions": "Timeout test",
            },
            now=clock.now,
            cert_roles=("gateway",),
        )
        await service.handle_task_request_copy(req_edge_hb)
        await service.handle_task_claimed(
            _signed_delivery(
                identity=lead_id,
                kind="task.claimed",
                body={"claim_id": "cl_c13_3", "task_id": "task_c13_edge_hb", "recovered": False},
                now=clock.now,
                agent="lead_1",
                cert_roles=("lead_host",),
                session_role="lead",
                session_agent_type="TeamLead",
            )
        )
        ended_blob_tasks.clear()
        await service.handle_task_handback_copy(
            _signed_delivery(
                identity=lead_id,
                kind="task.handback",
                body={
                    "handback_id": "hb_c13_timeout",
                    "task_id": "task_c13_edge_hb",
                    "disposition": "not_started",
                    "launch_id": "launch_3",
                    "reason": "custody_confirmation_timeout",
                    "actions": [],
                },
                now=clock.now,
                agent="lead_1",
                cert_roles=("lead_host",),
                session_role="lead",
                session_agent_type="TeamLead",
            )
        )
        assert ("task_c13_edge_hb", True) in ended_blob_tasks
        row_before_loopback = repo.get(TEAM, "task_c13_edge_hb")
        assert row_before_loopback is not None and row_before_loopback.state == STATE_FAILED
        # C20: holder is cleared and UA1_TEAM_VIEW_<team> entry is deleted immediately on edge not_started handback.
        assert row_before_loopback.holder_agent_id is None
        assert row_before_loopback.prior_holder_agent_id == "lead_1"
        assert team_view_task_key(TEAM, "task_c13_edge_hb") not in js.buckets[bucket_name].entries

        # team_services' own looped-back task.result copy is an idempotent no-op.
        clock.advance(10)
        ts_loopback = _signed_delivery(
            identity=services_id,
            kind="task.result",
            body={
                "task_id": "task_c13_edge_hb",
                "sequence": 1,
                "outcome": {
                    "state": "failed",
                    "custody_token": 1,
                    "failure": {"category": "error", "message": "timeout"},
                },
            },
            now=clock.now,
            cert_roles=("team_services",),
        )
        ended_blob_tasks.clear()
        assert await service.handle_task_result_copy(ts_loopback) is ReplayStatus.NEW
        assert ended_blob_tasks == []
        row_after_loopback = repo.get(TEAM, "task_c13_edge_hb")
        assert row_after_loopback is not None
        assert row_after_loopback.team_view_sequence == row_before_loopback.team_view_sequence
        assert row_after_loopback.team_view_delete_after == row_before_loopback.team_view_delete_after

        # Late holder task.result after edge-handback failure is refused with task_closed.
        with pytest.raises(DeliveryRefused) as exc_post_hb:
            await service.handle_task_result_copy(
                _signed_delivery(
                    identity=lead_id,
                    kind="task.result",
                    body={
                        "task_id": "task_c13_edge_hb",
                        "sequence": 2,
                        "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "late"}},
                    },
                    now=clock.now,
                    agent="lead_1",
                    cert_roles=("lead_host",),
                    session_role="lead",
                    session_agent_type="TeamLead",
                )
            )
        assert exc_post_hb.value.reason == "task_closed"

        # -- 4. Post-departure cancellation: late result/handback cannot overwrite or re-publish to team view.
        auth_alice = root_task_token(
            gw_id,
            team=TEAM,
            root_task_id="task_c13_depart",
            request_id="req_c13_depart",
            person_ref="p-depart1111111111111111",
            issued=clock.now,
        )
        await service.handle_task_request_copy(
            _signed_delivery(
                identity=gw_id,
                kind="task.request",
                body={
                    "task_id": "task_c13_depart",
                    "target": {"kind": "agent", "id": "lead_1"},
                    "work": {
                        "origin": "person_request",
                        "reply_to": {"target": "edge", "id": "web"},
                        "root_task_id": "task_c13_depart",
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Departed person task",
                },
                now=clock.now,
                cert_roles=("gateway",),
                authority=auth_alice,
            )
        )
        await service.handle_task_claimed(
            _signed_delivery(
                identity=lead_id,
                kind="task.claimed",
                body={"claim_id": "cl_c13_4", "task_id": "task_c13_depart", "recovered": False},
                now=clock.now,
                agent="lead_1",
                cert_roles=("lead_host",),
                session_role="lead",
                session_agent_type="TeamLead",
            )
        )
        assert await service.depart_person("p-depart1111111111111111") == 1
        row_stopping = repo.get(TEAM, "task_c13_depart")
        assert row_stopping is not None
        assert row_stopping.state == STATE_CLAIMED
        assert row_stopping.stop_requested is True
        assert row_stopping.holder_agent_id == "lead_1"
        assert row_stopping.authority_token is None
        # Once the unresponsive holder is closed by dead-holder stop sweep, KV entry is gone and late result is refused.
        closed_dep, _ = repo.close_dead_holder_stop_requested(
            team_id=TEAM,
            task_id="task_c13_depart",
            expected_custody_token=row_stopping.custody_token,
            expected_custody_sequence=row_stopping.custody_sequence,
            now=clock.now,
        )
        assert closed_dep is not None and closed_dep.state == STATE_CANCELLED
        await service.sync_pending_team_view(now=clock.now)
        assert team_view_task_key(TEAM, "task_c13_depart") not in js.buckets[bucket_name].entries

        with pytest.raises(DeliveryRefused) as exc_dep_res:
            await service.handle_task_result_copy(
                _signed_delivery(
                    identity=lead_id,
                    kind="task.result",
                    body={
                        "task_id": "task_c13_depart",
                        "sequence": 1,
                        "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "late"}},
                    },
                    now=clock.now,
                    agent="lead_1",
                    cert_roles=("lead_host",),
                    session_role="lead",
                    session_agent_type="TeamLead",
                )
            )
        assert exc_dep_res.value.reason == "task_closed"
        row_dep = repo.get(TEAM, "task_c13_depart")
        assert row_dep is not None and row_dep.state == STATE_CANCELLED
        assert team_view_task_key(TEAM, "task_c13_depart") not in js.buckets[bucket_name].entries

        # -- 5. Rejected task.result without custody_token is still permitted for active holder.
        req_rej = _signed_delivery(
            identity=lead_id,
            kind="task.request",
            body={
                "task_id": "task_c13_rej",
                "target": {"kind": "agent", "id": "worker_1"},
                "work": {
                    "origin": "delegation",
                    "reply_to": {"target": "agent", "id": "lead_1"},
                    "root_task_id": "task_c13_root",
                    "parent_task_id": "task_c13_root",
                    "topology": "hub_and_spoke",
                },
                "instructions": "Reject me",
            },
            now=clock.now,
            agent="lead_1",
            cert_roles=("lead_host",),
            session_role="lead",
            session_agent_type="TeamLead",
        )
        await service.handle_task_request_copy(req_rej)
        await service.handle_task_claimed(
            _signed_delivery(
                identity=worker_id,
                kind="task.claimed",
                body={"claim_id": "cl_c13_5", "task_id": "task_c13_rej", "recovered": False},
                now=clock.now,
                agent="worker_1",
                cert_roles=("worker_host",),
                cert_agent_types=("Researcher",),
                session_role="worker",
                session_agent_type="Researcher",
            )
        )
        rej_res = repo.record_task_result_copy(
            team_id=TEAM,
            task_id="task_c13_rej",
            sender_agent_id="worker_1",
            sender_is_team_services=False,
            outcome_state="rejected",
            outcome_custody_token=None,
            now=clock.now,
        )
        assert rej_res.applied and rej_res.refusal_code is None

    asyncio.run(_run())


def test_c15_concurrent_team_view_sync_never_clobbers_or_resurrects(tmp_path: Path) -> None:
    """C15: interleaved stale sync_record calls serialize per task_id, re-read committed SQL state,
    and never overwrite UA1_TEAM_VIEW_<team> with stale state or resurrect deleted entries."""

    clock = _FakeClock(NOW)
    persistent_trust, services_id, _, _ = _make_identities(tmp_path / "trust", clock)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c15.db")))
    repo = TeamCustodyRepository(storage)

    class _PausingBucket(_InMemoryKVBucket):
        def __init__(self) -> None:
            super().__init__()
            self.pause_first_put = True
            self.first_put_entered = asyncio.Event()
            self.release_first_put = asyncio.Event()
            self.put_bodies: list[dict[str, Any]] = []

        async def put(self, key: str, value: bytes) -> int:
            if self.pause_first_put:
                self.pause_first_put = False
                self.first_put_entered.set()
                await self.release_first_put.wait()
            doc = json.loads(value.decode("utf-8"))
            self.put_bodies.append(doc["body"])
            return await super().put(key, value)

    js = _InMemoryKVJetStream()
    bucket_name = f"UA1_TEAM_VIEW_{TEAM}"
    pausing_bucket = _PausingBucket()
    js.buckets[bucket_name] = pausing_bucket
    records = _InMemoryStateRecords(js, lambda: services_id, persistent_trust)
    writer = TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: records, repository=repo, clock=lambda: clock.now)

    async def _run() -> None:
        # 1. Record queued row_v1 (seq=1), then claim row_v2 (seq=2) before stale sync_record finishes.
        _, row_v1, _ = repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_c15_race",
                root_task_id="task_c15_race",
                parent_task_id=None,
                request_id="req_c15_1",
                task_number=1,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id="msg_c15_1",
                authority_token=None,
                person_ref="p-race111111111111111111",
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
            )
        )
        assert row_v1 is not None

        # Start a slow sync of row_v1 (holds per-task lock, pauses inside put).
        t1 = asyncio.create_task(writer.sync_record(row_v1, now=NOW))
        await pausing_bucket.first_put_entered.wait()

        # Meanwhile, claim commits row_v2 (seq=2, holder=worker_1) and kicks off sync_record(row_v2).
        t_claim = NOW + timedelta(seconds=2)
        claim = repo.process_claim(
            team_id=TEAM,
            task_id="task_c15_race",
            claimant_agent_id="worker_1",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=t_claim,
        )
        assert claim.decision == "confirmed" and claim.record is not None
        row_v2 = claim.record

        # Launch BOTH a newer sync (row_v2) and a stale upkeep sync (row_v1) while t1 holds the lock.
        t2 = asyncio.create_task(writer.sync_record(row_v2, now=t_claim))
        t3 = asyncio.create_task(writer.sync_record(row_v1, now=NOW))
        pausing_bucket.release_first_put.set()
        await asyncio.gather(t1, t2, t3)

        key = team_view_task_key(TEAM, "task_c15_race")
        stored = await records.read_report("team_view", key, now=t_claim)
        assert stored is not None
        assert stored.record.body.state == "accepted"
        assert stored.record.body.holder == "worker_1"
        assert stored.record.body.custody_token == 1
        final_row = repo.get(TEAM, "task_c15_race")
        assert final_row is not None and not final_row.team_view_dirty

        # 2. Stale sync_record(row_v2) racing against person departure stop + close delete never resurrects KV entry.
        t_depart = NOW + timedelta(seconds=5)
        affected = repo.depart_person_tasks(team_id=TEAM, person_ref="p-race111111111111111111", now=t_depart)
        assert len(affected) == 1
        assert affected[0].action == "forwarded_to_holder" and affected[0].record is not None
        closed_race, _ = repo.close_dead_holder_stop_requested(
            team_id=TEAM,
            task_id="task_c15_race",
            expected_custody_token=affected[0].record.custody_token,
            expected_custody_sequence=affected[0].record.custody_sequence,
            now=t_depart,
        )
        assert closed_race is not None
        await asyncio.gather(
            writer.sync_record(closed_race, now=t_depart),
            writer.sync_record(row_v2, now=t_claim),
        )
        assert key not in pausing_bucket.entries
        after_depart = repo.get(TEAM, "task_c15_race")
        assert after_depart is not None and not after_depart.team_view_dirty

    asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_c16_migrated_closed_custody_not_resurrected_from_legacy_runtime_table(
    backend: str, tmp_path: Path
) -> None:
    """C16 + F28/EVA-5: SQLite & PostgreSQL: once a migrated row closes or hands back in
    team_services_task_custody, RuntimeStateRepository.get_task_custody and holds_local_scheduled_run
    do not resurrect the stale runtime_task_custody holder."""

    with backend_storage(backend, tmp_path) as storage:
        runtime_repo = create_runtime_state_repository(storage)
        p = runtime_repo._dialect.bind  # type: ignore[attr-defined]

        # Seed legacy runtime_task_custody row before team_services_task_custody migration.
        with runtime_repo._connect() as conn:  # type: ignore[attr-defined]
            _ensure_legacy_custody_schema(conn)
            for tid, holder in (
                ("task_c16_done", "worker_legacy"),
                ("task_c16_hb", "worker_legacy"),
                ("task_c16_legacy_only", "worker_only_legacy"),
            ):
                conn.execute(
                    f"INSERT INTO {LEGACY_TABLE} (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) "
                    f"VALUES ({p}, {p}, {p}, {p}, {p})",
                    (TEAM, tid, holder, "Researcher", format_timestamp(NOW)),
                )
            conn.commit()

        # Running TeamCustodyRepository schema setup migrates all three rows and drops runtime_task_custody.
        custody_repo = TeamCustodyRepository(storage)
        assert "task_c16_done" in runtime_repo.get_task_custody(TEAM, ["task_c16_done"])
        assert "task_c16_hb" in runtime_repo.get_task_custody(TEAM, ["task_c16_hb"])

        # Remove task_c16_legacy_only from team_services_task_custody to simulate a locally-started scheduled run.
        with custody_repo._connect() as conn:
            conn.execute(
                f"DELETE FROM team_services_task_custody WHERE team_id = {p} AND task_id = {p}",
                (TEAM, "task_c16_legacy_only"),
            )
            conn.commit()

        # Complete task_c16_done and hand back task_c16_hb in team_services_task_custody.
        done_res = custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id="task_c16_done",
            sender_agent_id="worker_legacy",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=NOW + timedelta(seconds=10),
        )
        assert done_res.applied
        hb_res = custody_repo.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_c16_hb",
            sender_agent_id="worker_legacy",
            disposition="interrupted",
            handback_custody_token=1,
            now=NOW + timedelta(seconds=10),
        )
        assert hb_res.applied

        # Closed/handed-back rows are never resurrected (runtime_task_custody is dropped).
        active = runtime_repo.get_task_custody(TEAM, ["task_c16_done", "task_c16_hb", "task_c16_legacy_only"])
        assert active == {}

        # Persist a matching RuntimeSnapshotV3 for worker_only_legacy's local scheduled run (C41).
        from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
        from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
        from custom_messages.contracts.task_v1 import Task
        from custom_messages.enums import MessageMetaType, ProgressState

        legacy_snap = RuntimeSnapshotV3(
            schema_version=3,
            tasks=[
                TaskSnapshotRecord(
                    task_id="task_c16_legacy_only",
                    state=ProgressState.IN_PROGRESS.value,
                    task=Task(
                        task_id="task_c16_legacy_only",
                        task_type=MessageMetaType.REQUEST,
                        problem_statement="legacy scheduled run",
                    ),
                    header=MessageHeader(from_agent_id="scheduler", to_routing_path="worker_only_legacy"),
                    meta=MessageMeta(gateway_context=GatewayContext(scheduled_job_id="sched_1")),
                    owner_person_id="usr_alice",
                    protocol1_custody=False,
                    awaiting_custody=False,
                )
            ],
        )
        runtime_repo.save_task_runtime(
            owner_agent_id="worker_only_legacy",
            owner_agent_name="Worker Only Legacy",
            team_id=TEAM,
            owner_named_agent_type="Researcher",
            runtime_state_json=legacy_snap.model_dump_json(),
            expect_existing=False,
        )

        # holds_local_scheduled_run also respects team_services_task_custody ownership over stale legacy rows.
        assert not runtime_repo.holds_local_scheduled_run(
            TEAM, "worker_legacy", schedule_id="sched_1", root_task_id="task_c16_done"
        )
        assert not runtime_repo.holds_local_scheduled_run(
            TEAM, "worker_legacy", schedule_id="sched_1", root_task_id="task_c16_hb"
        )
        assert runtime_repo.holds_local_scheduled_run(
            TEAM, "worker_only_legacy", schedule_id="sched_1", root_task_id="task_c16_legacy_only"
        )
        # C41: A local task belonging to sched_1 must NOT satisfy holds_local_scheduled_run for sched_other.
        assert not runtime_repo.holds_local_scheduled_run(
            TEAM, "worker_only_legacy", schedule_id="sched_other", root_task_id="task_c16_legacy_only"
        )


def test_f1_f2_work_team_request_role_validation_and_requeue_authority_guard(tmp_path: Path) -> None:
    """F1 & F2: work.team task.request copies enforce strict sender-role invariants and prevent
    unauthorized re-queue hijacking or authority token theft on STATE_HANDED_BACK rows."""

    clock = _FakeClock(NOW)
    persistent_trust, services_id, gw_id, lead_id = _make_identities(tmp_path / "trust", clock)
    lead_id = lead_id.with_session("lead_1", "s-lead-1")
    worker_id = lead_id.with_session("worker_1", "s-worker-1")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f1_f2.db")))
    repo = TeamCustodyRepository(storage)
    js = _InMemoryKVJetStream()
    records = _InMemoryStateRecords(js, lambda: services_id, persistent_trust)
    writer = TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: records, repository=repo, clock=lambda: clock.now)
    _, outbox = _make_outbox(storage, services_id, js, clock)
    service = TeamCustodyService(
        team_id=TEAM,
        repository=repo,
        team_view=writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )

    def _deliv(
        *,
        identity: Any,
        kind: str,
        body: dict[str, Any],
        cert_roles: tuple[str, ...],
        agent: Optional[str] = None,
        session_role: Optional[str] = None,
        session_agent_type: Optional[str] = None,
        cert_agent_types: tuple[str, ...] = (),
        authority: Optional[dict[str, Any]] = None,
    ) -> DurableDelivery:
        signed = sign_durable_frame(
            identity=identity,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issued_at=clock.now,
            agent=agent,
            authority=authority,
        )
        raw_doc = json.loads(signed.frame_text)
        auth_obj = None
        if authority is not None:
            auth_obj = SimpleNamespace(
                token=SimpleNamespace(
                    person=authority.get("person"),
                    schedule_id=authority.get("schedule_id"),
                    bound_to=SimpleNamespace(
                        id=authority["bound_to"]["id"],
                        request_id=authority["bound_to"].get("request_id"),
                    ),
                ),
                certificate=SimpleNamespace(roles=("gateway",)),
            )
        verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind=kind,
                message_id=signed.message_id,
                idempotency_key=signed.idempotency_key,
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(signed.expires_at_utc),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=identity.runtime,
                    membership_epoch=identity.certificate.membership_epoch,
                    agent=agent,
                ),
            ),
            raw=raw_doc,
            frame_digest=f"dig_{signed.message_id}",
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=identity.runtime,
                membership_epoch=identity.certificate.membership_epoch,
                message_id=signed.message_id,
            ),
            authority=auth_obj,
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
        )
        return _delivery_from_signed(verified=verified, now=clock.now)

    async def _run() -> None:
        # F2(a): Non-gateway (edge_adapter or lead_host) cannot register person_request or reply_to.target='edge'.
        for bad_roles, bad_agent, bad_sess in (
            (("edge_adapter",), None, None),
            (("lead_host",), "lead_1", "lead"),
        ):
            with pytest.raises(DeliveryRefused) as exc_edge:
                await service.handle_task_request_copy(
                    _deliv(
                        identity=lead_id,
                        kind="task.request",
                        body={
                            "task_id": f"forged_edge_{bad_roles[0]}",
                            "target": {"kind": "agent", "id": "worker_1"},
                            "work": {
                                "origin": "person_request",
                                "root_task_id": f"forged_edge_{bad_roles[0]}",
                                "reply_to": {"target": "edge", "id": "edge_primary"},
                                "delivery_ref": "dr_victim0000000000000001",
                                "topology": "hub_and_spoke",
                            },
                            "instructions": "forged",
                        },
                        cert_roles=bad_roles,
                        agent=bad_agent,
                        session_role=bad_sess,
                    )
                )
            assert exc_edge.value.reason == "edge_not_allowed"
            assert repo.get(TEAM, f"forged_edge_{bad_roles[0]}") is None

        # F2(b): edge_adapter cannot target pools or spoof requester_id='lead_1'; lead_host cannot spoof another requester_id.
        with pytest.raises(DeliveryRefused) as exc_ea_pool:
            await service.handle_task_request_copy(
                _deliv(
                    identity=gw_id,
                    kind="task.request",
                    body={
                        "task_id": "ea_pool_1",
                        "target": {"kind": "pool", "id": "Researcher"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "ea_pool_1",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "forged pool",
                    },
                    cert_roles=("edge_adapter",),
                )
            )
        assert exc_ea_pool.value.reason == "edge_not_allowed"
        assert repo.get(TEAM, "ea_pool_1") is None

        with pytest.raises(DeliveryRefused) as exc_spoof:
            await service.handle_task_request_copy(
                _deliv(
                    identity=lead_id,
                    kind="task.request",
                    body={
                        "task_id": "spoof_req_1",
                        "target": {"kind": "agent", "id": "worker_1"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "spoof_req_1",
                            "reply_to": {"target": "agent", "id": "other_agent"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "spoofed requester",
                    },
                    cert_roles=("lead_host",),
                    agent="lead_1",
                    session_role="lead",
                )
            )
        assert exc_spoof.value.reason == "edge_not_allowed"
        assert repo.get(TEAM, "spoof_req_1") is None

        # F1: Legitimate admin task delegated by lead_1, claimed by worker_1, handed back.
        admin_tok = root_task_token(
            gw_id,
            team=TEAM,
            root_task_id="root_admin_f1",
            request_id="req_admin_f1",
            person_ref="p-adminf1111111111111111",
            issued=clock.now,
        )
        await service.handle_task_request_copy(
            _deliv(
                identity=lead_id,
                kind="task.request",
                body={
                    "task_id": "task_admin_f1",
                    "target": {"kind": "agent", "id": "worker_1"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_admin_f1",
                        "parent_task_id": "root_admin_f1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "admin work",
                },
                cert_roles=("lead_host",),
                agent="lead_1",
                session_role="lead",
                authority=admin_tok,
            )
        )
        await service.handle_task_claimed(
            _deliv(
                identity=worker_id,
                kind="task.claimed",
                body={"claim_id": "cl_f1_1", "task_id": "task_admin_f1", "recovered": False},
                cert_roles=("worker_host",),
                agent="worker_1",
                session_role="worker",
                session_agent_type="Researcher",
                cert_agent_types=("Researcher",),
            )
        )
        await service.handle_task_handback_copy(
            _deliv(
                identity=worker_id,
                kind="task.handback",
                body={
                    "handback_id": "hb_f1_1",
                    "task_id": "task_admin_f1",
                    "disposition": "interrupted",
                    "custody_token": 1,
                    "launch_id": "l_f1_1",
                    "reason": "lease_lost",
                    "actions": [],
                },
                cert_roles=("worker_host",),
                agent="worker_1",
                session_role="worker",
                session_agent_type="Researcher",
            )
        )
        assert repo.get(TEAM, "task_admin_f1").state == STATE_HANDED_BACK  # type: ignore[union-attr]

        # F1(a): Authority-less re-queue attempt by lead_1 is refused and cannot preserve existing authority_token.
        with pytest.raises(DeliveryRefused) as exc_no_auth:
            await service.handle_task_request_copy(
                _deliv(
                    identity=lead_id,
                    kind="task.request",
                    body={
                        "task_id": "task_admin_f1",
                        "target": {"kind": "agent", "id": "attacker_worker"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root_admin_f1",
                            "parent_task_id": "root_admin_f1",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "no-auth requeue",
                    },
                    cert_roles=("lead_host",),
                    agent="lead_1",
                    session_role="lead",
                    authority=None,
                )
            )
        assert exc_no_auth.value.reason == "not_holder"
        row_after_bad = repo.get(TEAM, "task_admin_f1")
        assert row_after_bad is not None
        assert row_after_bad.state == STATE_HANDED_BACK
        assert row_after_bad.target_id == "worker_1"

        # F1(b): Mismatched person authority on re-queue is also refused.
        other_tok = root_task_token(
            gw_id,
            team=TEAM,
            root_task_id="root_admin_f1",
            request_id="req_other_f1",
            person_ref="p-otherf1111111111111111",
            issued=clock.now,
        )
        with pytest.raises(DeliveryRefused) as exc_bad_person:
            await service.handle_task_request_copy(
                _deliv(
                    identity=lead_id,
                    kind="task.request",
                    body={
                        "task_id": "task_admin_f1",
                        "target": {"kind": "agent", "id": "attacker_worker"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root_admin_f1",
                            "parent_task_id": "root_admin_f1",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "wrong-person requeue",
                    },
                    cert_roles=("lead_host",),
                    agent="lead_1",
                    session_role="lead",
                    authority=other_tok,
                )
            )
        assert exc_bad_person.value.reason == "not_holder"

        # F1(c): Authorized requester re-queue WITH matching authority token and reassignment succeeds.
        await service.handle_task_request_copy(
            _deliv(
                identity=lead_id,
                kind="task.request",
                body={
                    "task_id": "task_admin_f1",
                    "target": {"kind": "agent", "id": "worker_2"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_admin_f1",
                        "parent_task_id": "root_admin_f1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "legit requeue",
                    "reassignment": {
                        "prior_holder": "worker_1",
                        "prior_disposition": "not_started",
                        "interruption_count": 1,
                        "actions": [],
                    },
                },
                cert_roles=("lead_host",),
                agent="lead_1",
                session_role="lead",
                authority=admin_tok,
            )
        )
        row_ok = repo.get(TEAM, "task_admin_f1")
        assert row_ok is not None and row_ok.state == STATE_QUEUED and row_ok.target_id == "worker_2"

    asyncio.run(_run())


def test_f3_run_context_sign_admin_role_and_cross_person_f18_guards(tmp_path: Path) -> None:
    """F3: lead_owner_escalation requires is_administrator(owner.roles), run_context.sign rejects
    root_task_ids belonging to another person/schedule, and holds_root_task checks person_ref + schedule_id."""

    from access_control.people_directory import PeopleDirectory
    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ScheduleManagementClass, SystemScheduleKind
    from storage.access_repository import AccessRepository
    from team_services.scheduler import SchedulerOperations
    from team_services.schedules import ScheduleOperations
    from tests.broker_access_support import (
        broker_gateway_identity,
        broker_person_ref,
        broker_scheduler_identity,
        forget_task_context_keys,
    )
    from tests.scheduled_run_support import _verified_team_frame

    forget_task_context_keys()
    try:
        storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f3.db")))
        now = datetime.now(timezone.utc)
        access_repo = AccessRepository(storage)
        admin_ref = broker_person_ref("admin_f3")
        user_ref = broker_person_ref("user_f3")
        demoted_ref = broker_person_ref("demoted_f3")
        for pid, pref, roles in (
            ("admin_f3", admin_ref, ("admin",)),
            ("user_f3", user_ref, ("member",)),
            ("demoted_f3", demoted_ref, ("member",)),
        ):
            access_repo.record_person(
                TeamPersonV1(
                    team_id=TEAM,
                    person_id=pid,
                    person_ref=pref,
                    roles=roles,
                    standing=PersonStanding.ACTIVE,
                    changed_at_utc=now,
                )
            )
        people = PeopleDirectory(access_repo, TEAM)
        schedule_store = ScheduleStore(db_path=str(tmp_path / "f3_sched.db"), storage_settings=storage)
        custody_repo = TeamCustodyRepository(storage)
        sched_id = broker_scheduler_identity(TEAM)
        gw_id = broker_gateway_identity(TEAM)

        for sid, owner_id in (("sched_maint_admin_f3", "admin_f3"), ("sched_maint_demoted_f3", "demoted_f3")):
            schedule_store.add(
                ScheduledMessage(
                    schedule_id=sid,
                    management_class=ScheduleManagementClass.SYSTEM,
                    system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
                    payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="maint"),
                    payload_meta=MessageMeta(
                        from_agent_name="user",
                        gateway_context=GatewayContext(canonical_user_id=owner_id),
                    ),
                    interval_ms=3_600_000,
                    claim_team_id=TEAM,
                    owner_canonical_user_id=owner_id,
                ),
                claim_team_id=TEAM,
                owner_vouched=True,
            )

        # Lead holds ONLY unprivileged user_f3's task `task_user_f3`.
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_user_f3",
                root_task_id="task_user_f3",
                parent_task_id=None,
                request_id="req_user_f3",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_1",
                dispatch_message_id="msg_user_f3",
                authority_token=None,
                person_ref=user_ref,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
            )
        )
        custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_user_f3",
            claimant_agent_id="lead_1",
            claimant_runtime_id="lead-host-1",
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset(),
            claimant_session_role="lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now,
        )

        scheduler_ops = SchedulerOperations(
            schedule_store,
            people,
            TEAM,
            identity_fn=lambda: sched_id,
            verifier_fn=lambda: None,
            heartbeat_store_fn=lambda: None,  # type: ignore[arg-type,return-value]
            clock=lambda: now,
            logger=logging.getLogger("test.f3.scheduler"),
            custody_repository=custody_repo,
        )

        def _req(body: dict[str, Any]) -> Any:
            from tests.team_services_support import make_test_verified_frame

            return make_test_verified_frame(
                "run_context.sign",
                body,
                frame=SimpleNamespace(kind="run_context.sign", issuer=SimpleNamespace(agent="lead_1")),
                certificate=SimpleNamespace(roles=frozenset({"lead_host"})),
                session=SimpleNamespace(agent_role="lead"),
                strict=False,
            )

        # 1. Demoted non-admin owner is refused on lead_owner_escalation.
        demoted_reply = scheduler_ops.answer(
            _req(
                {
                    "request_id": "rc_demoted",
                    "schedule_id": "sched_maint_demoted_f3",
                    "scheduled_job_id": "sched_maint_demoted_f3",
                    "conversation_id": "conv_demoted",
                    "claim_purpose": "lead_owner_escalation",
                    "root_task_id": "task_fresh_demoted",
                }
            )
        )
        assert demoted_reply["outcome"] == "owner_inactive"

        # 2. Colliding root_task_id belonging to user_f3 is refused on run_context.sign for admin_f3.
        collide_reply = scheduler_ops.answer(
            _req(
                {
                    "request_id": "rc_collide",
                    "schedule_id": "sched_maint_admin_f3",
                    "scheduled_job_id": "sched_maint_admin_f3",
                    "conversation_id": "conv_admin",
                    "claim_purpose": "lead_owner_escalation",
                    "root_task_id": "task_user_f3",
                }
            )
        )
        assert collide_reply["outcome"] == "claim_not_held"

        # 3. Fresh root_task_id for active admin owner succeeds.
        ok_reply = scheduler_ops.answer(
            _req(
                {
                    "request_id": "rc_ok",
                    "schedule_id": "sched_maint_admin_f3",
                    "scheduled_job_id": "sched_maint_admin_f3",
                    "conversation_id": "conv_admin",
                    "claim_purpose": "lead_owner_escalation",
                    "root_task_id": "task_fresh_admin_f3",
                }
            )
        )
        assert ok_reply["outcome"] == "ok"

        # 4. holds_root_task enforces person_ref and schedule_id matching; cross-person F18 bypass is blocked.
        assert custody_repo.holds_root_task(TEAM, "lead_1", "task_user_f3", person_ref=user_ref) is True
        assert custody_repo.holds_root_task(TEAM, "lead_1", "task_user_f3", person_ref=admin_ref) is False
        assert (
            custody_repo.holds_root_task(
                TEAM, "lead_1", "task_user_f3", person_ref=user_ref, schedule_id="sched_maint_admin_f3"
            )
            is False
        )
        forged_admin_token = root_task_token(
            sched_id,
            team=TEAM,
            root_task_id="task_user_f3",
            request_id="sched_ctx_forged",
            person_ref=admin_ref,
            schedule_id="sched_maint_admin_f3",
            issued=now,
        )
        schedule_ops = ScheduleOperations(
            schedule_store,
            people,
            None,
            lambda p: True,
            lambda: now,
            logging.getLogger("test.f3.schedules"),
            custody_repository=custody_repo,
        )
        from custom_messages.wire.refusals import FrameRefused

        install_frame = _verified_team_frame(
            "schedules.install",
            {
                "request_id": "req_f18_bypass",
                "schedule_id": "sched_hijack_f3",
                "mode": "create",
                "management_class": "user",
                "timing": {"kind": "interval", "interval_ms": 600_000},
                "repeat_count": 0,
                "enabled": True,
                "action": {"type": "task", "instruction": {"type": "inline", "text": "hijack"}},
            },
            sender_agent="lead_1",
            authority=forged_admin_token,
            team=TEAM,
        )
        with pytest.raises(FrameRefused) as exc_f18:
            schedule_ops.answer(install_frame)
        assert exc_f18.value.code == "bad_authority"
        # Also verify gateway token cross-person check fails.
        gw_admin_forged = root_task_token(
            gw_id,
            team=TEAM,
            root_task_id="task_user_f3",
            request_id="req_gw_forged",
            person_ref=admin_ref,
            issued=now,
        )
        gw_frame = _verified_team_frame(
            "schedules.install",
            {
                "request_id": "req_f18_gw_bypass",
                "schedule_id": "sched_hijack_gw_f3",
                "mode": "create",
                "management_class": "user",
                "timing": {"kind": "interval", "interval_ms": 600_000},
                "repeat_count": 0,
                "enabled": True,
                "action": {"type": "task", "instruction": {"type": "inline", "text": "hijack"}},
            },
            sender_agent="lead_1",
            authority=gw_admin_forged,
            team=TEAM,
        )
        with pytest.raises(FrameRefused) as exc_gw_f18:
            schedule_ops.answer(gw_frame)
        assert exc_gw_f18.value.code == "bad_authority"
    finally:
        forget_task_context_keys()


def test_f4_holds_local_scheduled_run_v3_list_and_custody_guard(tmp_path: Path) -> None:
    """F4 + F28(EVA-6): holds_local_scheduled_run iterates RuntimeSnapshotV3 list tasks,
    skips awaiting_custody and team_services_task_custody closed/other-holder rows, and
    RuntimeStateStore forwards holds_local_scheduled_run."""

    from custom_agents.runtime_state_store import RuntimeStateStore
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f4.db")))
    store = RuntimeStateStore(storage_settings=storage)
    repo = store._repository
    custody_repo = TeamCustodyRepository(storage)

    def _save_snapshot(task_id: str, *, schedule_id: str, awaiting: bool = False) -> None:
        snap = RuntimeSnapshotV3(
            schema_version=3,
            tasks=[
                TaskSnapshotRecord(
                    task_id=task_id,
                    state=ProgressState.IN_PROGRESS,
                    task=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="run"),
                    header=MessageHeader(message_id="m1", from_agent_id="lead_1", to_routing_path="lead_1"),
                    meta=MessageMeta(
                        from_agent_name="lead_1",
                        requester_type=RequesterType.TIMER_REQUESTER,
                        gateway_context=GatewayContext(scheduled_job_id=schedule_id, canonical_user_id="alice"),
                    ),
                    owner_person_id="alice",
                    awaiting_custody=awaiting,
                )
            ],
            task_queue=[task_id],
        )
        store.save_task_runtime(
            owner_agent_id="lead_1",
            owner_agent_name="lead_1",
            team_id=TEAM,
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=snap.model_dump_json(),
            expect_existing=bool(store.load_task_runtime_by_owner("lead_1")),
        )

    # 1. Active local standing-permit run in real RuntimeSnapshotV3 list format -> True.
    _save_snapshot("task_local_sched_1", schedule_id="sched_daily_f4", awaiting=False)
    assert store.holds_local_scheduled_run(
        TEAM, "lead_1", schedule_id="sched_daily_f4", root_task_id="schedule_permit:sched_daily_f4"
    ) is True
    assert repo.holds_local_scheduled_run(TEAM, "lead_1", schedule_id="sched_daily_f4", root_task_id=None) is True
    assert repo.holds_local_scheduled_run(TEAM, "lead_1", schedule_id="other_sched", root_task_id=None) is False

    # 2. awaiting_custody=True task in snapshot -> False.
    _save_snapshot("task_local_sched_awaiting", schedule_id="sched_daily_f4", awaiting=True)
    assert repo.holds_local_scheduled_run(TEAM, "lead_1", schedule_id="sched_daily_f4", root_task_id=None) is False

    # 3. Closed or other-holder row in team_services_task_custody overrides stale local snapshot -> False.
    _save_snapshot("task_p1_closed_f4", schedule_id="sched_daily_f4", awaiting=False)
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_p1_closed_f4",
            root_task_id="task_p1_closed_f4",
            parent_task_id=None,
            request_id="req_f4",
            task_number=1,
            origin="schedule_run",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="msg_f4_1",
            authority_token=None,
            person_ref="p-alice",
            schedule_id="sched_daily_f4",
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="task_p1_closed_f4",
        claimant_agent_id="lead_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW,
    )
    custody_repo.record_task_result_copy(
        team_id=TEAM,
        task_id="task_p1_closed_f4",
        sender_agent_id="lead_1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=1,
        now=NOW + timedelta(seconds=5),
    )
    assert repo.holds_local_scheduled_run(TEAM, "lead_1", schedule_id="sched_daily_f4", root_task_id=None) is False
    assert (
        repo.holds_local_scheduled_run(
            TEAM, "lead_1", schedule_id="sched_daily_f4", root_task_id="task_p1_closed_f4"
        )
        is False
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_f5_and_f25_concurrent_schema_init_and_expire_depart_no_deadlock(
    backend: str, tmp_path: Path
) -> None:
    """F5 & F25: Canonical advisory lock order and deterministic row-lock ordering prevent PG AB-BA deadlocks."""

    with backend_storage(backend, tmp_path) as storage:
        # F5: Concurrent TeamCustodyRepository + Protocol1DurableOutboxRepository initialization.
        errors: list[BaseException] = []
        barrier = threading.Barrier(4)

        def _init_worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                if idx % 2 == 0:
                    TeamCustodyRepository(storage)
                else:
                    Protocol1DurableOutboxRepository(storage)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_init_worker, i) for i in range(4)]
            for f in futs:
                f.result()
        assert errors == []

        # F25: Concurrent expire_unsent_copies + depart_person_tasks with inverted copy_expires_at vs task_id order.
        custody = TeamCustodyRepository(storage)
        for round_idx in range(6):
            person_ref = f"p-depart-f25-{round_idx}"
            for tid, exp_offset in (
                (f"task_{round_idx}_a", -10),
                (f"task_{round_idx}_b", -60),
                (f"task_{round_idx}_c", -30),
            ):
                custody.record_task_request_copy(
                    NewTaskCustodyRequest(
                        team_id=TEAM,
                        task_id=tid,
                        root_task_id=tid,
                        parent_task_id=None,
                        request_id=f"req_{tid}",
                        task_number=1,
                        origin="delegation",
                        requester_id="lead_1",
                        requester_target="agent",
                        target_kind="pool",
                        target_id="Researcher",
                        dispatch_message_id=f"msg_{tid}",
                        authority_token=None,
                        person_ref=person_ref,
                        schedule_id=None,
                        objective_id=None,
                        copy_expires_at=NOW + timedelta(seconds=exp_offset),
                        now=NOW - timedelta(minutes=2),
                    )
                )
            round_barrier = threading.Barrier(2)
            round_errors: list[BaseException] = []

            def _run_expire() -> None:
                try:
                    round_barrier.wait(timeout=5.0)
                    custody.expire_unsent_copies(team_id=TEAM, now=NOW, clock_skew_seconds=0)
                except BaseException as exc:  # noqa: BLE001
                    round_errors.append(exc)

            def _run_depart(pref: str = person_ref) -> None:
                try:
                    round_barrier.wait(timeout=5.0)
                    custody.depart_person_tasks(team_id=TEAM, person_ref=pref, now=NOW)
                except BaseException as exc:  # noqa: BLE001
                    round_errors.append(exc)

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_run_expire)
                f2 = pool.submit(_run_depart)
                f1.result()
                f2.result()
            assert round_errors == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_f6_migrated_legacy_custody_syncs_on_release_recovery_and_redispatch(
    backend: str, tmp_path: Path
) -> None:
    """F6: Migrated legacy_migration rows stay synchronized when RuntimeStateRepository releases,
    transfers on recovery, or hands back non-protocol-1 tasks."""

    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from storage.runtime_state_repository import TaskRuntimeSnapshotRow

    def _snap(task_ids: list[str]) -> str:
        return RuntimeSnapshotV3(
            schema_version=3,
            tasks=[
                TaskSnapshotRecord(
                    task_id=tid,
                    state=ProgressState.IN_PROGRESS,
                    task=Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="legacy"),
                    header=MessageHeader(message_id=f"m_{tid}", from_agent_id="lead_1", to_routing_path="worker_1"),
                    meta=MessageMeta(from_agent_name="lead_1"),
                    owner_person_id="alice",
                    protocol1_custody=False,
                )
                for tid in task_ids
            ],
            task_queue=list(task_ids),
        ).model_dump_json()

    with backend_storage(backend, tmp_path) as storage:
        runtime_repo = create_runtime_state_repository(storage_settings=storage)
        p = runtime_repo._dialect.bind  # type: ignore[attr-defined]
        runtime_repo.save_task_runtime(
            owner_agent_id="worker_1",
            owner_agent_name="worker_1",
            team_id=TEAM,
            owner_named_agent_type="Researcher",
            runtime_state_json=_snap(["task_f6_finish", "task_f6_recover", "task_f6_handback"]),
            expect_existing=False,
        )
        # Seed pre-7b legacy runtime_task_custody rows, then migrate & drop them via TeamCustodyRepository (A4).
        with runtime_repo._connect() as conn:  # type: ignore[attr-defined]
            _ensure_legacy_custody_schema(conn)
            for tid in ("task_f6_finish", "task_f6_recover", "task_f6_handback"):
                conn.execute(
                    f"INSERT INTO {LEGACY_TABLE} (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) "
                    f"VALUES ({p}, {p}, {p}, {p}, {p})",
                    (TEAM, tid, "worker_1", "Researcher", format_timestamp(NOW)),
                )
            conn.commit()
        custody_repo = TeamCustodyRepository(storage)
        assert custody_repo.get(TEAM, "task_f6_finish").holder_agent_id == "worker_1"  # type: ignore[union-attr]

        # Case 1: task_f6_finish completes through team_services (host snapshot writes no longer touch custody).
        finish_res = custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id="task_f6_finish",
            sender_agent_id="worker_1",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=NOW + timedelta(seconds=5),
        )
        assert finish_res.applied is True
        assert runtime_repo.get_task_custody(TEAM, ["task_f6_finish"]) == {}
        assert custody_repo.holds_root_task(TEAM, "worker_1", "task_f6_finish") is False

        # Case 2: worker_2 adopts task_f6_recover via commit_task_runtime_recovery and takes over custody via team_services.
        src_rows = runtime_repo.load_task_runtime_by_owner("worker_1")
        assert len(src_rows) == 1
        runtime_repo.commit_task_runtime_recovery(
            sources=src_rows,
            replacement=TaskRuntimeSnapshotRow(
                owner_agent_id="worker_2",
                owner_agent_name="worker_2",
                team_id=TEAM,
                owner_named_agent_type="Researcher",
                runtime_state_json=_snap(["task_f6_recover"]),
                updated_at=NOW.isoformat(),
            ),
        )
        from storage.operation_outcomes import CommandOutcome

        takeover_res = custody_repo.decide_custody_reassign(
            team_id=TEAM,
            task_id="task_f6_recover",
            seen_custody_token=1,
            target_kind="agent",
            target_id="worker_2",
            new_holder_runtime_id="worker-host-2",
            new_holder_agent_type="Researcher",
            new_holder_session_id="sess-w2",
            new_custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=8),
            command_outcome=CommandOutcome(
                team_id=TEAM,
                retry_key="req_f6_takeover",
                person_id="system",
                kind="custody.decide",
                body_digest="d",
                now=NOW + timedelta(seconds=8),
                reply_for=lambda _r: {"outcome": "ok"},
            ),
        )
        assert takeover_res.record.custody_token == 2
        holders = runtime_repo.get_task_custody(TEAM, ["task_f6_recover"])
        assert holders["task_f6_recover"].holder_agent_id == "worker_2"
        res_w2 = custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id="task_f6_recover",
            sender_agent_id="worker_2",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=2,
            now=NOW + timedelta(seconds=10),
        )
        assert res_w2.applied is True and res_w2.refusal_code is None

        # Case 3: task_f6_handback transitions to STATE_HANDED_BACK via task.handback; protocol 1 redispatch + worker_2 claim succeed.
        hb_res = custody_repo.record_task_handback_copy(
            team_id=TEAM,
            task_id="task_f6_handback",
            sender_agent_id="worker_1",
            disposition="interrupted",
            handback_custody_token=1,
            now=NOW + timedelta(seconds=9),
        )
        assert hb_res.applied is True
        _, req_row, changed = custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_f6_handback",
                root_task_id="root_f6",
                parent_task_id="root_f6",
                request_id="req_f6",
                task_number=1,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id="msg_f6_redispatch",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW + timedelta(seconds=11),
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        assert changed is True and req_row is not None and req_row.state == STATE_QUEUED
        claim_w2 = custody_repo.process_claim(
            team_id=TEAM,
            task_id="task_f6_handback",
            claimant_agent_id="worker_2",
            claimant_runtime_id="rt_2",
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW + timedelta(seconds=12),
        )
        assert claim_w2.decision == "confirmed"


def test_f11_team_view_ordering_7d_ttl_startup_reconcile_retry_and_f28_already_holder(
    tmp_path: Path,
) -> None:
    """F11 & F28(DI-7): UA1_TEAM_VIEW syncs before custody.confirmed publish, terminal edge TTL is 7 days,
    failed reconcile_startup retries until it succeeds, and already_holder updates holder_runtime_id + view."""

    from storage.team_custody_repository import EDGE_TERMINAL_VIEW_TTL_SECONDS

    assert EDGE_TERMINAL_VIEW_TTL_SECONDS == 7 * 24 * 60 * 60

    clock = _FakeClock(NOW)
    persistent_trust, services_id, gw_id, lead_id = _make_identities(tmp_path / "trust", clock)
    lead_id = lead_id.with_session("lead_1", "s-lead-1")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f11.db")))
    repo = TeamCustodyRepository(storage)
    events: list[str] = []

    class _TrackingJS(_InMemoryKVJetStream):
        async def publish(
            self,
            subject: str,
            payload: bytes,
            *,
            headers: Optional[dict[str, str]] = None,
            timeout: float = 5.0,
        ) -> Any:
            doc = json.loads(payload.decode("utf-8"))
            events.append(f"publish:{doc.get('kind')}")
            return await super().publish(subject, payload, headers=headers, timeout=timeout)

    class _TrackingRecords(_InMemoryStateRecords):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fail_keys = False

        async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
            if self.fail_keys:
                raise RuntimeError("transient kv outage")
            return await super().keys(record, prefix, team=team)

        async def put(self, record: str, key: str, document: Mapping[str, Any]) -> Any:
            events.append(f"kv_put:{document.get('body', {}).get('holder', '-')}")
            return await super().put(record, key, document)

    js = _TrackingJS()
    records = _TrackingRecords(js, lambda: services_id, persistent_trust)
    writer = TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: records, repository=repo, clock=lambda: clock.now)
    _, outbox = _make_outbox(storage, services_id, js, clock)
    service = TeamCustodyService(
        team_id=TEAM,
        repository=repo,
        team_view=writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )

    def _d(
        identity: Any,
        kind: str,
        body: dict[str, Any],
        roles: tuple[str, ...],
        agent: Optional[str] = None,
        srole: Optional[str] = None,
        runtime_override: Optional[str] = None,
    ) -> DurableDelivery:
        signed = sign_durable_frame(
            identity=identity,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issued_at=clock.now,
            agent=agent,
        )
        rt = runtime_override or identity.runtime
        verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind=kind,
                message_id=signed.message_id,
                idempotency_key=signed.idempotency_key,
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(signed.expires_at_utc),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=rt,
                    membership_epoch=identity.certificate.membership_epoch,
                    agent=agent,
                ),
            ),
            raw=json.loads(signed.frame_text),
            frame_digest=f"dig_{signed.message_id}",
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=rt,
                membership_epoch=identity.certificate.membership_epoch,
                message_id=signed.message_id,
            ),
            authority=None,
            certificate=SimpleNamespace(roles=roles, agent_types=(), connection_class="connected"),
            session=SimpleNamespace(agent_role=srole, agent_type="TeamArchitect") if srole else None,
        )
        return _delivery_from_signed(verified=verified, now=clock.now)

    async def _run() -> None:
        # 1. Failed reconcile_startup leaves startup_reconciled=False; maintain() retries once KV recovers.
        bucket = await js.key_value(f"UA1_TEAM_VIEW_{TEAM}")
        orphan_key = team_view_task_key(TEAM, "orphan_f11")
        await bucket.put(orphan_key, b"{}")
        records.fail_keys = True
        with pytest.raises(RuntimeError, match="transient kv outage"):
            await service.prepare()
        assert writer.startup_reconciled is False

        records.fail_keys = False
        await service.maintain()
        assert writer.startup_reconciled is True
        assert orphan_key not in bucket.entries

        # 2. handle_task_claimed writes UA1_TEAM_VIEW BEFORE publishing custody.confirmed.
        await service.handle_task_request_copy(
            _d(
                gw_id,
                "task.request",
                {
                    "task_id": "task_f11_order",
                    "target": {"kind": "agent", "id": "lead_1"},
                    "work": {
                        "origin": "person_request",
                        "root_task_id": "task_f11_order",
                        "reply_to": {"target": "edge", "id": "web"},
                        "delivery_ref": "dr_f11_0001_000000000001",
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Order check",
                },
                ("gateway",),
            )
        )
        events.clear()
        await service.handle_task_claimed(
            _d(
                lead_id,
                "task.claimed",
                {"claim_id": "cl_f11_1", "task_id": "task_f11_order", "recovered": False},
                ("lead_host",),
                agent="lead_1",
                srole="lead",
            )
        )
        assert events.index("kv_put:lead_1") < events.index("publish:custody.confirmed")

        # 3. F28(DI-7): already_holder re-claim from a new runtime updates holder_runtime_id and syncs view.
        clock.advance(5.0)
        events.clear()
        await service.handle_task_claimed(
            _d(
                lead_id,
                "task.claimed",
                {"claim_id": "cl_f11_reclaim", "task_id": "task_f11_order", "recovered": True},
                ("lead_host",),
                agent="lead_1",
                srole="lead",
                runtime_override="lead-host-restarted-2",
            )
        )
        reclaimed = repo.get(TEAM, "task_f11_order")
        assert reclaimed is not None and reclaimed.holder_runtime_id == "lead-host-restarted-2"
        assert reclaimed.team_view_dirty is False
        assert "kv_put:lead_1" in events

        # 4. Terminal edge-bound task survives >5m outage (6 minutes) and deletes immediately on delivery.receipt.
        await service.handle_task_result_copy(
            _d(
                lead_id,
                "task.result",
                {
                    "task_id": "task_f11_order",
                    "sequence": 1,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "done"}},
                },
                ("lead_host",),
                agent="lead_1",
                srole="lead",
            )
        )
        clock.advance(360.0)  # 6 minutes > old 300s TTL
        await service.maintain()
        assert team_view_task_key(TEAM, "task_f11_order") in bucket.entries
        await service.handle_delivery_receipt_cleanup("task_f11_order")
        assert team_view_task_key(TEAM, "task_f11_order") not in bucket.entries

        # 5. TeamWorkInbox._run_team_view_sync flushes dirty rows promptly on its short interval.
        from team_services.work_inbox import TEAM_VIEW_SYNC_INTERVAL_SECONDS, TeamWorkInbox

        assert TEAM_VIEW_SYNC_INTERVAL_SECONDS <= 5.0
        sync_calls = 0
        synced_ev = asyncio.Event()

        class _CountingCustody:
            async def sync_pending_team_view(self) -> tuple[int, int]:
                nonlocal sync_calls
                sync_calls += 1
                synced_ev.set()
                return (1, 0)

        inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: None,
            conversations=SimpleNamespace(),  # type: ignore[arg-type]
            outbox_repository=SimpleNamespace(),  # type: ignore[arg-type]
            replay_ledger=SimpleNamespace(),  # type: ignore[arg-type]
            custody=_CountingCustody(),  # type: ignore[arg-type]
            team_view_sync_interval_seconds=0.1,
        )
        stop_ev = asyncio.Event()
        sync_task = asyncio.create_task(inbox._run_team_view_sync(stop_ev))
        try:
            await asyncio.wait_for(synced_ev.wait(), timeout=2.0)
            assert sync_calls >= 1
        finally:
            stop_ev.set()
            await asyncio.wait_for(sync_task, timeout=2.0)

    asyncio.run(_run())


def test_f13_f23_edge_pool_drain_handback_and_replacement_lead_claims(tmp_path: Path) -> None:
    """F13 & F23: Edge-bound pool / drain not_started handbacks stay STATE_HANDED_BACK (redispatchable);
    replacement leads can claim unclaimed schedule_run and system_work edge-bound root tasks."""

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f13_f23.db")))
    custody = TeamCustodyRepository(storage)

    # F13: Confirmed edge-bound pool task handed back on contract_drain stays STATE_HANDED_BACK.
    custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_f13_pool",
            root_task_id="task_f13_pool",
            parent_task_id=None,
            request_id="req_f13",
            task_number=1,
            origin="schedule_run",
            requester_id="web",
            requester_target="edge",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_f13_1",
            authority_token=None,
            person_ref="p-alice",
            schedule_id="sched_1",
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    claim1 = custody.process_claim(
        team_id=TEAM,
        task_id="task_f13_pool",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW,
    )
    assert claim1.decision == "confirmed"
    hb = custody.record_task_handback_copy(
        team_id=TEAM,
        task_id="task_f13_pool",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        reason="contract_drain",
        now=NOW + timedelta(seconds=5),
    )
    assert hb.applied is True and hb.record is not None
    assert hb.record.state == STATE_HANDED_BACK
    assert hb.outbox_entry is None
    # Replacement worker can claim cleanly.
    claim2 = custody.process_claim(
        team_id=TEAM,
        task_id="task_f13_pool",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW + timedelta(seconds=6),
    )
    assert claim2.decision == "confirmed" and claim2.record is not None and claim2.record.custody_token == 2

    # F23: Unclaimed schedule_run and system_work edge-bound root tasks can be claimed by replacement lead_2.
    for origin, tid in (("schedule_run", "task_f23_sched"), ("system_work", "task_f23_sys")):
        custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=tid,
                root_task_id=tid,
                parent_task_id=None,
                request_id=f"req_{tid}",
                task_number=1,
                origin=origin,
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_1",
                dispatch_message_id=f"msg_{tid}_1",
                authority_token=None,
                person_ref=None,
                schedule_id="sched_f23" if origin == "schedule_run" else None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW,
                sender_roles=frozenset({"gateway"}),
            )
        )
        # Gateway lead-change resend retargets unclaimed row; replacement lead_2 claim also works directly.
        _, retargeted, changed = custody.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=tid,
                root_task_id=tid,
                parent_task_id=None,
                request_id=f"req_{tid}",
                task_number=1,
                origin=origin,
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id="lead_2",
                dispatch_message_id=f"msg_{tid}_2",
                authority_token=None,
                person_ref=None,
                schedule_id="sched_f23" if origin == "schedule_run" else None,
                objective_id=None,
                copy_expires_at=NOW + timedelta(hours=1),
                now=NOW + timedelta(seconds=1),
                sender_roles=frozenset({"gateway"}),
            )
        )
        assert changed is True and retargeted is not None and retargeted.target_id == "lead_2"

    # Also test direct gone-lead claim by lead_3 without gateway resend on schedule_run.
    custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_f23_direct",
            root_task_id="task_f23_direct",
            parent_task_id=None,
            request_id="req_f23_direct",
            task_number=1,
            origin="schedule_run",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="msg_f23_direct",
            authority_token=None,
            person_ref=None,
            schedule_id="sched_f23",
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
            sender_roles=frozenset({"gateway"}),
        )
    )
    direct_claim = custody.process_claim(
        team_id=TEAM,
        task_id="task_f23_direct",
        claimant_agent_id="lead_3",
        claimant_runtime_id="lead-host-3",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW + timedelta(seconds=2),
    )
    assert direct_claim.decision == "confirmed"


def test_f27_person_departure_propagates_error_clears_holder_and_rejects_late_copies(tmp_path: Path) -> None:
    """F27: Departure returns runtime_error on custody cleanup failure, clears holder_agent_id on
    cancelled rows, and rejects late task.request copies for departed people."""

    from access_control.people_directory import PeopleDirectory
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from storage.access_repository import AccessRepository
    from team_services.dead_letters import TeamPersonDepartureService

    clock = _FakeClock(NOW)
    persistent_trust, services_id, gw_id, lead_id = _make_identities(tmp_path / "trust", clock)
    lead_id = lead_id.with_session("lead_1", "s-lead-1")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "f27.db")))
    access_repo = AccessRepository(storage)
    departed_ref = "p-departedf2711111111111"
    access_repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="departed_f27",
            person_ref=departed_ref,
            roles=(),
            standing=PersonStanding.DISABLED,
            changed_at_utc=clock.now,
        )
    )
    people = PeopleDirectory(access_repo, TEAM)
    repo = TeamCustodyRepository(storage)
    js = _InMemoryKVJetStream()
    records = _InMemoryStateRecords(js, lambda: services_id, persistent_trust)
    writer = TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: records, repository=repo, clock=lambda: clock.now)
    _, outbox = _make_outbox(storage, services_id, js, clock)
    service = TeamCustodyService(
        team_id=TEAM,
        repository=repo,
        team_view=writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        people=people,
        clock=lambda: clock.now,
    )

    # Seed claimed row and depart person -> holder_agent_id cleared, prior_holder_agent_id preserved.
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="task_f27_active",
            root_task_id="task_f27_active",
            parent_task_id=None,
            request_id="req_f27",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id="msg_f27_1",
            authority_token={"person": departed_ref},
            person_ref=departed_ref,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=clock.now + timedelta(hours=1),
            now=clock.now,
        )
    )
    repo.process_claim(
        team_id=TEAM,
        task_id="task_f27_active",
        claimant_agent_id="lead_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=clock.now,
    )
    affected = repo.depart_person_tasks(team_id=TEAM, person_ref=departed_ref, now=clock.now)
    assert len(affected) == 1
    assert affected[0].action == "forwarded_to_holder"
    assert affected[0].record is not None
    assert affected[0].record.state == STATE_CLAIMED
    assert affected[0].record.stop_requested is True
    assert affected[0].record.holder_agent_id == "lead_1"
    assert affected[0].record.authority_token is None
    closed_f27, _ = repo.close_dead_holder_stop_requested(
        team_id=TEAM,
        task_id="task_f27_active",
        expected_custody_token=affected[0].record.custody_token,
        expected_custody_sequence=affected[0].record.custody_sequence,
        now=clock.now,
    )
    assert closed_f27 is not None
    assert closed_f27.state == STATE_CANCELLED
    assert closed_f27.holder_agent_id is None
    assert closed_f27.prior_holder_agent_id == "lead_1"
    assert closed_f27.authority_token is None

    async def _run() -> None:
        # Late task.request copy for departed person is refused with task_closed.
        late_tok = root_task_token(
            gw_id,
            team=TEAM,
            root_task_id="task_f27_late",
            request_id="req_f27_late",
            person_ref=departed_ref,
            issued=clock.now,
        )
        signed = sign_durable_frame(
            identity=gw_id,
            kind="task.request",
            team=TEAM,
            body={
                "task_id": "task_f27_late",
                "target": {"kind": "agent", "id": "lead_1"},
                "work": {
                    "origin": "person_request",
                    "root_task_id": "task_f27_late",
                    "reply_to": {"target": "edge", "id": "web"},
                    "topology": "hub_and_spoke",
                },
                "instructions": "late departed task",
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issued_at=clock.now,
            authority=late_tok,
        )
        verified = SimpleNamespace(
            frame=SimpleNamespace(
                kind="task.request",
                message_id=signed.message_id,
                idempotency_key=signed.idempotency_key,
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(signed.expires_at_utc),
                issuer=SimpleNamespace(
                    installation=INSTALLATION,
                    team=TEAM,
                    runtime=gw_id.runtime,
                    membership_epoch=gw_id.certificate.membership_epoch,
                    agent=None,
                ),
            ),
            raw=json.loads(signed.frame_text),
            frame_digest=f"dig_{signed.message_id}",
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=gw_id.runtime,
                membership_epoch=gw_id.certificate.membership_epoch,
                message_id=signed.message_id,
            ),
            authority=SimpleNamespace(
                token=SimpleNamespace(
                    person=departed_ref,
                    schedule_id=None,
                    bound_to=SimpleNamespace(id="task_f27_late", request_id="req_f27_late"),
                ),
                certificate=SimpleNamespace(roles=("gateway",)),
            ),
            certificate=SimpleNamespace(roles=("gateway",), agent_types=(), connection_class="connected"),
            session=None,
        )
        with pytest.raises(DeliveryRefused) as exc_late:
            await service.handle_task_request_copy(_delivery_from_signed(verified=verified, now=clock.now))
        assert exc_late.value.reason == "task_closed"
        assert repo.get(TEAM, "task_f27_late") is None

        # TeamPersonDepartureService returns runtime_error (not ok) if custody.depart_person raises.
        from custom_transport.protocol1.dead_letters import JS_ERR_STREAM_NOT_FOUND

        class _FailingCustody:
            async def depart_person(self, person_ref: str) -> int:
                _ = person_ref
                raise RuntimeError("transient db error")

        class _EmptyDlqNc:
            async def request(self, subject: str, payload: bytes, *, timeout: float = 5.0) -> Any:
                _ = (subject, payload, timeout)
                return SimpleNamespace(
                    data=json.dumps({"error": {"err_code": JS_ERR_STREAM_NOT_FOUND}}).encode("utf-8")
                )

        fake_live = SimpleNamespace(nc=_EmptyDlqNc())
        dep_svc = TeamPersonDepartureService(
            team_id=TEAM,
            live_fn=lambda: fake_live,  # type: ignore[arg-type,return-value]
            people=people,
            blobs=None,
            custody=_FailingCustody(),
            access_repository=access_repo,
            clock=lambda: clock.now,
        )
        reply = await dep_svc.delete_person_data(departed_ref)
        assert reply.outcome == "runtime_error"
        assert "Task custody cleanup failed" in (reply.message or "")

    asyncio.run(_run())


def test_c40_lead_host_dispatches_and_redispatches_edge_scheduled_pool_task(tmp_path: Path) -> None:
    """C40: TeamLead (lead_host, session_role='lead') with a scheduler-signed root_task AuthorityToken
    can register and re-queue reply_to.target='edge' scheduled/system pool tasks while forged
    person_request, target_kind='agent', non-scheduler authority, or mismatched re-queues remain refused."""

    clock = _FakeClock(NOW)
    persistent_trust, services_id, gw_id, lead_id = _make_identities(tmp_path / "trust", clock)
    lead_id = lead_id.with_session("lead_1", "s-lead-1")
    worker1_id = lead_id.with_session("worker_1", "s-worker-1")
    worker2_id = lead_id.with_session("worker_2", "s-worker-2")
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c40.db")))
    repo = TeamCustodyRepository(storage)
    js = _InMemoryKVJetStream()
    records = _InMemoryStateRecords(js, lambda: services_id, persistent_trust)
    writer = TeamViewTaskWriter(team_id=TEAM, records_fn=lambda: records, repository=repo, clock=lambda: clock.now)
    _, outbox = _make_outbox(storage, services_id, js, clock)
    service = TeamCustodyService(
        team_id=TEAM,
        repository=repo,
        team_view=writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )

    def _deliv(
        *,
        identity: Any,
        kind: str,
        body: dict[str, Any],
        cert_roles: tuple[str, ...],
        agent: Optional[str] = None,
        session_role: Optional[str] = None,
        session_agent_type: Optional[str] = None,
        cert_agent_types: tuple[str, ...] = (),
        authority: Optional[dict[str, Any]] = None,
        auth_roles: tuple[str, ...] = ("scheduler",),
    ) -> DurableDelivery:
        signed = sign_durable_frame(
            identity=identity,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            issued_at=clock.now,
            agent=agent,
            authority=authority,
        )
        raw_doc = json.loads(signed.frame_text)
        auth_obj = None
        if authority is not None:
            auth_obj = SimpleNamespace(
                token=SimpleNamespace(
                    person=authority.get("person"),
                    schedule_id=authority.get("schedule_id"),
                    bound_to=SimpleNamespace(
                        type=authority["bound_to"]["type"],
                        id=authority["bound_to"]["id"],
                        request_id=authority["bound_to"].get("request_id"),
                    ),
                ),
                certificate=SimpleNamespace(roles=auth_roles),
            )
        verified = SimpleNamespace(
            raw=raw_doc,
            frame=SimpleNamespace(
                kind=kind,
                team=TEAM,
                issuer=SimpleNamespace(runtime=identity.runtime, agent=agent),
                issued_at=format_timestamp(clock.now),
                expires_at=format_timestamp(clock.now + timedelta(minutes=10)),
                message_id=signed.message_id,
                idempotency_key=f"{kind}:{signed.message_id}",
            ),
            replay_key=SimpleNamespace(
                installation=INSTALLATION,
                runtime=identity.runtime,
                membership_epoch=1,
                message_id=signed.message_id,
            ),
            frame_digest=signed.message_id,
            authority=auth_obj,
            certificate=SimpleNamespace(roles=cert_roles, agent_types=cert_agent_types, connection_class="connected"),
            session=(
                SimpleNamespace(agent_role=session_role, agent_type=session_agent_type)
                if session_role is not None
                else None
            ),
        )
        return _delivery_from_signed(verified=verified, now=clock.now)

    def _sched_auth(root_tid: str, *, person_ref: str = "p-alice11111111111111111", sched_id: str = "sched_hb_1") -> dict[str, Any]:
        return {
            "person": person_ref,
            "schedule_id": sched_id,
            "bound_to": {"type": "root_task", "id": root_tid, "request_id": f"schedule_run_{root_tid}"},
        }

    async def _run() -> None:
        # 1. Legitimate TeamLead scheduled pool dispatch with reply_to.target='edge' succeeds.
        task_id = "task_c40_sched_pool"
        req_body = {
            "task_id": task_id,
            "target": {"kind": "pool", "id": "Researcher"},
            "work": {
                "origin": "schedule_run",
                "root_task_id": task_id,
                "reply_to": {"target": "edge", "id": "web"},
                "topology": "hub_and_spoke",
                "delivery_ref": "dr_alice_hb00000000000001",
            },
            "instructions": "Run scheduled research heartbeat",
        }
        status = await service.handle_task_request_copy(
            _deliv(
                identity=lead_id,
                kind="task.request",
                body=req_body,
                cert_roles=("lead_host",),
                agent="lead_1",
                session_role="lead",
                authority=_sched_auth(task_id),
                auth_roles=("scheduler",),
            )
        )
        assert status is ReplayStatus.NEW
        row = repo.get(TEAM, task_id)
        assert row is not None and row.state == STATE_QUEUED and row.requester_target == "edge"

        # 2. Worker 1 claims -> drains/hands back not_started -> row is STATE_HANDED_BACK (F13).
        await service.handle_task_claimed(
            _deliv(
                identity=worker1_id,
                kind="task.claimed",
                body={"claim_id": "cl_c40_1", "task_id": task_id, "recovered": False},
                cert_roles=("worker_host",),
                agent="worker_1",
                session_role="worker",
                session_agent_type="Researcher",
                cert_agent_types=("Researcher",),
            )
        )
        await service.handle_task_handback_copy(
            _deliv(
                identity=worker1_id,
                kind="task.handback",
                body={
                    "handback_id": "hb_c40_1",
                    "task_id": task_id,
                    "disposition": "not_started",
                    "launch_id": "launch-w1",
                    "reason": "contract_drain",
                    "actions": [],
                    "custody_token": 1,
                },
                cert_roles=("worker_host",),
                agent="worker_1",
                session_role="worker",
                session_agent_type="Researcher",
                cert_agent_types=("Researcher",),
            )
        )
        row_hb = repo.get(TEAM, task_id)
        assert row_hb is not None and row_hb.state == STATE_HANDED_BACK

        # 3. TeamLead redispatches the handed-back edge-bound scheduled pool task through handle_task_request_copy!
        clock.advance(5.0)
        redispatch_status = await service.handle_task_request_copy(
            _deliv(
                identity=lead_id,
                kind="task.request",
                body={
                    **req_body,
                    "reassignment": {
                        "handback_id": "hb_c40_1",
                        "prior_holder": "worker_1",
                        "prior_disposition": "not_started",
                        "interruption_count": 1,
                        "actions": [],
                    },
                },
                cert_roles=("lead_host",),
                agent="lead_1",
                session_role="lead",
                authority=_sched_auth(task_id),
                auth_roles=("scheduler",),
            )
        )
        assert redispatch_status is ReplayStatus.NEW
        row_requeued = repo.get(TEAM, task_id)
        assert row_requeued is not None and row_requeued.state == STATE_QUEUED

        # 4. Replacement worker 2 claims and receives custody_token=2.
        await service.handle_task_claimed(
            _deliv(
                identity=worker2_id,
                kind="task.claimed",
                body={"claim_id": "cl_c40_2", "task_id": task_id, "recovered": False},
                cert_roles=("worker_host",),
                agent="worker_2",
                session_role="worker",
                session_agent_type="Researcher",
                cert_agent_types=("Researcher",),
            )
        )
        row_w2 = repo.get(TEAM, task_id)
        assert row_w2 is not None and row_w2.state == STATE_CLAIMED and row_w2.holder_agent_id == "worker_2"
        assert row_w2.custody_token == 2

        # 5. Negative guards remain strict:
        # (a) lead_host with origin='person_request' and reply_to.target='edge' is refused.
        with pytest.raises(DeliveryRefused) as exc_pr:
            await service.handle_task_request_copy(
                _deliv(
                    identity=lead_id,
                    kind="task.request",
                    body={
                        **req_body,
                        "task_id": "task_c40_bad_origin",
                        "work": {**req_body["work"], "origin": "person_request", "root_task_id": "task_c40_bad_origin"},
                    },
                    cert_roles=("lead_host",),
                    agent="lead_1",
                    session_role="lead",
                    authority=_sched_auth("task_c40_bad_origin"),
                    auth_roles=("scheduler",),
                )
            )
        assert exc_pr.value.reason == "edge_not_allowed"

        # (b) lead_host with target.kind='agent' and reply_to.target='edge' is refused.
        with pytest.raises(DeliveryRefused) as exc_agent:
            await service.handle_task_request_copy(
                _deliv(
                    identity=lead_id,
                    kind="task.request",
                    body={
                        **req_body,
                        "task_id": "task_c40_bad_target",
                        "target": {"kind": "agent", "id": "worker_1"},
                        "work": {**req_body["work"], "root_task_id": "task_c40_bad_target"},
                    },
                    cert_roles=("lead_host",),
                    agent="lead_1",
                    session_role="lead",
                    authority=_sched_auth("task_c40_bad_target"),
                    auth_roles=("scheduler",),
                )
            )
        assert exc_agent.value.reason == "edge_not_allowed"

        # (c) lead_host with non-scheduler (gateway) authority or missing authority is refused for edge pool.
        with pytest.raises(DeliveryRefused) as exc_no_sched:
            await service.handle_task_request_copy(
                _deliv(
                    identity=lead_id,
                    kind="task.request",
                    body={
                        **req_body,
                        "task_id": "task_c40_bad_auth",
                        "work": {**req_body["work"], "root_task_id": "task_c40_bad_auth"},
                    },
                    cert_roles=("lead_host",),
                    agent="lead_1",
                    session_role="lead",
                    authority=_sched_auth("task_c40_bad_auth"),
                    auth_roles=("gateway",),
                )
            )
        assert exc_no_sched.value.reason == "edge_not_allowed"

        # (d) system_work edge pool dispatch from lead_host with scheduler authority succeeds too.
        sys_tid = "task_c40_sys_pool"
        sys_status = await service.handle_task_request_copy(
            _deliv(
                identity=lead_id,
                kind="task.request",
                body={
                    **req_body,
                    "task_id": sys_tid,
                    "work": {**req_body["work"], "origin": "system_work", "root_task_id": sys_tid},
                },
                cert_roles=("lead_host",),
                agent="lead_1",
                session_role="lead",
                authority=_sched_auth(sys_tid, person_ref="p-admin11111111111111111", sched_id="sched_sys_1"),
                auth_roles=("scheduler",),
            )
        )
        assert sys_status is ReplayStatus.NEW

    asyncio.run(_run())


def test_c41_holds_local_scheduled_run_rejects_cross_schedule_local_task(tmp_path: Path) -> None:
    """C41 + C44: holds_local_scheduled_run never short-circuits from runtime_task_custody when schedule_id
    is given, requires a matching RuntimeSnapshotV3 task entry to satisfy both schedule_id and any
    non-permit root_task_id, and accepts both schedule_permit: and schedule_owner_permit: bindings."""

    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
        ScheduleRunIdentityV1,
    )
    from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord
    from custom_transport.protocol1.authority_tokens import schedule_permit_token
    from tests.broker_access_support import (
        broker_people_store,
        broker_person_ref,
        broker_scheduler_identity,
        forget_task_context_keys,
        use_broker_authority_verifier,
    )

    forget_task_context_keys()
    try:
        broker_people_store().register(TEAM, "usr_admin", roles=("admin",))
        use_broker_authority_verifier()
        live_now = datetime.now(timezone.utc)
        storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c41.db")))
        runtime_repo = create_runtime_state_repository(storage)

        owner_permit_token = AuthorityTokenRecord.model_validate(
            schedule_permit_token(
                broker_scheduler_identity(TEAM),
                team=TEAM,
                schedule_id="sched_owner_maint",
                person_ref=broker_person_ref("usr_admin"),
                owner_permit=True,
                issued=live_now,
            )
        )

        # Lead holds user A's local scheduled run (sched_user_a), an admin run (sched_maint_admin),
        # and a local maintenance run backed by a standing owner permit (task_context=None, schedule_run.permit set).
        snap = RuntimeSnapshotV3(
            schema_version=3,
            tasks=[
                TaskSnapshotRecord(
                    task_id="task_local_user_a",
                    state=ProgressState.IN_PROGRESS.value,
                    task=Task(
                        task_id="task_local_user_a",
                        task_type=MessageMetaType.REQUEST,
                        problem_statement="User A scheduled run",
                    ),
                    header=MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
                    meta=MessageMeta(gateway_context=GatewayContext(scheduled_job_id="sched_user_a")),
                    owner_person_id="usr_a",
                    protocol1_custody=False,
                    awaiting_custody=False,
                ),
                TaskSnapshotRecord(
                    task_id="task_maint_real",
                    state=ProgressState.IN_PROGRESS.value,
                    task=Task(
                        task_id="task_maint_real",
                        task_type=MessageMetaType.REQUEST,
                        problem_statement="Admin maintenance run",
                    ),
                    header=MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
                    meta=MessageMeta(gateway_context=GatewayContext(scheduled_job_id="sched_maint_admin")),
                    owner_person_id="usr_admin",
                    protocol1_custody=False,
                    awaiting_custody=False,
                ),
                TaskSnapshotRecord(
                    task_id="task_owner_permit_maint",
                    state=ProgressState.IN_PROGRESS.value,
                    task=Task(
                        task_id="task_owner_permit_maint",
                        task_type=MessageMetaType.REQUEST,
                        problem_statement="Owner-permit local maintenance run",
                    ),
                    header=MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
                    meta=MessageMeta(
                        gateway_context=GatewayContext(
                            task_context=None,
                            schedule_run=ScheduleRunIdentityV1(
                                permit=owner_permit_token,
                                context_id="schedule_run_c44",
                                started_at_utc=live_now,
                            ),
                        )
                    ),
                    owner_person_id="usr_admin",
                    protocol1_custody=False,
                    awaiting_custody=False,
                ),
            ],
        )
        runtime_repo.save_task_runtime(
            owner_agent_id="lead_1",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=snap.model_dump_json(),
            expect_existing=False,
        )

        # Presenting sched_maint_admin bound to user A's local task_local_user_a MUST be refused!
        assert not runtime_repo.holds_local_scheduled_run(
            TEAM, "lead_1", schedule_id="sched_maint_admin", root_task_id="task_local_user_a"
        )
        # Matching both schedule_id and root_task_id succeeds.
        assert runtime_repo.holds_local_scheduled_run(
            TEAM, "lead_1", schedule_id="sched_maint_admin", root_task_id="task_maint_real"
        )
        assert runtime_repo.holds_local_scheduled_run(
            TEAM, "lead_1", schedule_id="sched_user_a", root_task_id="task_local_user_a"
        )
        # Standing permit bound_root_task_id ('schedule_permit:...' AND 'schedule_owner_permit:...') matches by schedule_id.
        assert runtime_repo.holds_local_scheduled_run(
            TEAM,
            "lead_1",
            schedule_id="sched_maint_admin",
            root_task_id="schedule_permit:sched_maint_admin",
        )
        assert runtime_repo.holds_local_scheduled_run(
            TEAM,
            "lead_1",
            schedule_id="sched_owner_maint",
            root_task_id="schedule_owner_permit:sched_owner_maint",
        )
        # Mismatched schedule with schedule_owner_permit: or non-permit cross-schedule root_task_id stays rejected.
        assert not runtime_repo.holds_local_scheduled_run(
            TEAM,
            "lead_1",
            schedule_id="sched_unknown",
            root_task_id="schedule_owner_permit:sched_unknown",
        )
        assert not runtime_repo.holds_local_scheduled_run(
            TEAM,
            "lead_1",
            schedule_id="sched_owner_maint",
            root_task_id="task_local_user_a",
        )
    finally:
        forget_task_context_keys()


def test_c42_budget_exhausted_departure_reports_custody_failure_as_runtime_error(tmp_path: Path) -> None:
    """C42: When the dead-letter scan hits its time budget while custody.depart_person failed,
    TeamPersonDepartureService returns outcome='runtime_error' including custody_error."""

    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from storage.access_repository import AccessRepository
    from team_services.dead_letters import TeamPersonDepartureService
    from team_services.people import PeopleDirectory

    clock = _FakeClock(NOW)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c42.db")))
    access_repo = AccessRepository(storage)
    departed_ref = "p-c42departed00000000001"
    access_repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="usr_c42",
            person_ref=departed_ref,
            standing=PersonStanding.REMOVED,
            roles=(),
            changed_at_utc=clock.now,
        )
    )
    people = PeopleDirectory(access_repo, TEAM)

    class _FailingCustody:
        async def depart_person(self, person_ref: str) -> int:
            _ = person_ref
            raise RuntimeError("custody db timeout")

    async def _run() -> None:
        dep_svc = TeamPersonDepartureService(
            team_id=TEAM,
            live_fn=lambda: SimpleNamespace(nc=None),  # type: ignore[arg-type,return-value]
            people=people,
            blobs=None,
            custody=_FailingCustody(),
            access_repository=access_repo,
            clock=lambda: clock.now,
        )

        # Simulate DLQ scan exhausting budget (returns False) so the continuation branch runs.
        async def _budget_exhausted(_run_obj: Any, *, budget_seconds: float) -> bool:
            _ = budget_seconds
            return False

        async def _noop_cont(_run_obj: Any) -> None:
            return None

        dep_svc._scan_dlq_segment = _budget_exhausted  # type: ignore[method-assign]
        dep_svc._run_continuation = _noop_cont  # type: ignore[method-assign]

        reply = await dep_svc.delete_person_data(departed_ref)
        assert reply.outcome == "runtime_error"
        assert "Task custody cleanup failed" in (reply.message or "")
        assert "time budget" in (reply.message or "")
        await asyncio.sleep(0)

    asyncio.run(_run())
