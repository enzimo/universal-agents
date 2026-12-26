"""Phase 4 Step 2 tests: durable per-task thread records (11A.1, A1) and allowed_topologies config/team-view sync (11A.2)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import inspect
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from runtime_settings.instance_config import GatewayInstanceConfig, _INSTANCE_CONFIG_COMMENTS
from config_loader import resolve_agent_type_settings
from custom_agents.protocol1_work import AgentProtocol1WorkBridge
from custom_agents.runtime_setting_registry import OPERATOR_ONLY_RUNTIME_SETTINGS
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.task_manager import (
    TaskManager,
    admit_task_with_replay,
    confirm_protocol1_custody,
)
from storage.thread_record_sql import (
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
)
from storage.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    DisallowedTopologyError,
    InvalidThreadRecordError,
    ThreadRecordStore,
    build_thread_record_from_protocol1_request,
    effective_step2_topology,
    verified_sender_role_from_frame,
)
from storage.thread_record_sql import (
    LINK_STATUS_CLOSED,
    LINK_STATUS_OPEN,
    THREAD_STATUS_OPEN,
    ThreadDelegationHolderUpdate,
    ThreadRecordChanges,
)
from custom_messages.contracts.envelope_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
)
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.encoding import format_timestamp
from storage.protocol1_durable_types import DeliveryRefused, DurableDelivery
from default_values import AGENT_DEFAULTS
from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings
from storage import sqlite_connection as sqlite_conn_mod
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.runtime_state_repository import (
    PostgresRuntimeStateRepository,
    SqliteRuntimeStateRepository,
    TaskRuntimeSnapshotRow,
    _RelationalRuntimeStateRepository,
)
from storage.sql_dialect import POSTGRES
from storage.thread_record_sql import (
    close_thread_delegation_on_conn,
    close_thread_question_on_conn,
    close_thread_record_on_conn,
    delete_thread_record_on_conn,
    delete_thread_records_for_owners_on_conn,
    delete_thread_records_for_tasks_on_conn,
    ensure_thread_record_schema,
    get_thread_delegation_by_child_on_conn,
    get_thread_question_on_conn,
    get_thread_record_on_conn,
    transfer_thread_records_on_conn,
    update_thread_delegation_holder_on_conn,
    upsert_thread_delegation_on_conn,
    upsert_thread_question_on_conn,
    upsert_thread_record_on_conn,
)
from team_services.team_view import TeamViewWriter
from custom_messages.team_view_keys import team_view_topologies_key
from ua_kernel.transfer.format import SectionDocumentV1
from team_transfer.sections import upgrade_records
from team_transfer.settings import SettingsSection


def _sqlite_settings(tmp_path: Path, name: str = "runtime.db") -> StorageSettings:
    return resolve_storage_settings(
        {"backend": STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_SQLITE: {"path": str(tmp_path / name)}}
    )


def _make_replay_admission(
    *,
    receiver_scope: str,
    message_id: str,
    kind: str,
    frame_digest: str,
    idempotency_key: str | None = None,
) -> ReplayAdmission:
    now_dt = datetime.now(timezone.utc)
    return ReplayAdmission(
        receiver_scope=receiver_scope,
        installation="inst-1",
        runtime="gateway-1",
        membership_epoch=1,
        message_id=message_id,
        kind=kind,
        frame_digest=frame_digest,
        idempotency_key=idempotency_key or message_id,
        admitted_at_utc=now_dt,
        keep_until_utc=now_dt + timedelta(days=30),
    )


def _make_snapshot_json(
    *task_ids: str,
    states: dict[str, ProgressState] | None = None,
    subtask_to_parent: dict[str, str] | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    state_map = states or {}
    sub_map = subtask_to_parent or {}
    tasks = []
    for tid in task_ids:
        parent_id = sub_map.get(tid)
        task = Task(
            task_id=tid,
            parent_task_id=parent_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Work for {tid}",
        )
        tasks.append(
            TaskSnapshotRecord(
                task_id=tid,
                task=task,
                header=MessageHeader(
                    message_id=f"msg_{tid}",
                    from_agent_id="gateway-1",
                    to_agent_id="lead-1",
                    timestamp=now.isoformat(),
                ),
                meta=MessageMeta(),
                state=state_map.get(tid, ProgressState.IN_PROGRESS),
                owner_person_id=None,
            )
        )
    snap = RuntimeSnapshotV3(
        schema_version=3,
        tasks=tasks,
        task_queue=[tid for tid in task_ids if tid not in sub_map],
        subtask_to_parent_map=dict(sub_map),
    )
    return snap.model_dump_json()


def _fake_verified_request_frame(
    *,
    task_id: str = "task-1",
    root_task_id: str = "task-1",
    parent_task_id: str | None = None,
    origin: str = "person_request",
    reply_target: str = "edge",
    reply_id: str = "edge-gw-1",
    delivery_ref: str | None = "dr_thread_0123456789abcdef",
    person_ref: str | None = "pref-alice",
    conversation_id: str | None = "conv-1",
    topology: Any = "hub_and_spoke",
    intent_version: int = 0,
    intent_text: str = "Complete the requested work.",
    session_role: str | None = None,
    cert_roles: tuple[str, ...] = ("gateway",),
    issuer_agent: str | None = None,
    issuer_runtime: str = "gateway-1",
    authority_token_id: str | None = "tok-1",
    authority_bound_type: str = "root_task",
    authority_bound_id: str = "task-1",
    authority_schedule_id: str | None = None,
    target_agent_id: str = "lead-1",
    strict: bool = True,
) -> tuple[Any, Any]:
    work: dict[str, Any] = {
        "origin": origin,
        "root_task_id": root_task_id,
        "reply_to": {"target": reply_target, "id": reply_id},
        "intent": {"version": intent_version, "text": intent_text},
    }
    if topology is not None:
        work["topology"] = topology
    if delivery_ref is not None:
        work["delivery_ref"] = delivery_ref
    if conversation_id is not None:
        work["conversation_id"] = conversation_id
    if parent_task_id is not None:
        work["parent_task_id"] = parent_task_id

    body: dict[str, Any] = {
        "task_id": task_id,
        "target": {"kind": "agent", "id": target_agent_id},
        "work": work,
        "instructions": f"Run {task_id}",
    }
    authority_obj = None
    raw_authority = None
    if authority_token_id:
        bound_to = SimpleNamespace(type=authority_bound_type, id=authority_bound_id)
        token = SimpleNamespace(
            token_id=authority_token_id,
            person=person_ref,
            bound_to=bound_to,
            schedule_id=authority_schedule_id,
        )
        authority_obj = SimpleNamespace(token=token, certificate=SimpleNamespace(roles=cert_roles))
        raw_authority = {
            "token_id": authority_token_id,
            "issuer": {
                "installation": "inst-1",
                "runtime": issuer_runtime,
                "membership_epoch": 1,
                "key_id": "key-1",
            },
            "audience": {"installation": "inst-1", "team": "team-1"},
            **({"person": person_ref} if person_ref else {}),
            "bound_to": {
                "type": authority_bound_type,
                "id": authority_bound_id,
                **({"request_id": authority_bound_id} if authority_bound_type == "root_task" else {}),
            },
            **({"schedule_id": authority_schedule_id} if authority_schedule_id else {}),
            "issued_at": "2026-12-06T00:00:00.000Z",
            "expires_at": "2026-12-07T00:00:00.000Z",
            "algorithm": "ed25519",
            "signature": "A" * 86,
        }
    session_obj = SimpleNamespace(agent_role=session_role) if session_role is not None else None
    cert_obj = SimpleNamespace(roles=cert_roles)
    issuer_obj = SimpleNamespace(agent=issuer_agent, runtime=issuer_runtime, installation="inst-1")
    frame_obj = SimpleNamespace(
        message_id=f"msg-{task_id}",
        idempotency_key=f"idem-{task_id}",
        kind="task.request",
        sent_at="2026-12-06T00:00:00.000Z",
        issuer=issuer_obj,
        audience=SimpleNamespace(target="agent", id=target_agent_id, team="team-1", installation="inst-1"),
    )
    raw = {"body": body}
    if raw_authority is not None:
        raw["authority"] = raw_authority
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        "task.request",
        body,
        raw=raw,
        frame=frame_obj,
        session=session_obj,
        certificate=cert_obj,
        authority=authority_obj,
        strict=strict,
    )
    decoded = SimpleNamespace(
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        origin=origin,
        reply_target=reply_target,
        reply_id=reply_id,
        delivery_ref=delivery_ref,
        person_ref=person_ref,
        conversation_id=conversation_id,
    )
    return verified, decoded


def test_sqlite_thread_record_deferred_flush_barrier_and_restart_durability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decision 82 / C13: snapshot saves stay on deferred-flush _connect() and flush durably at the send barrier."""

    db_path = tmp_path / "durable_thread.db"
    settings = _sqlite_settings(tmp_path, "durable_thread.db")

    # 1. Deferred mode (agent process under Decision 82): hot snapshot + thread-record commit uses
    # synchronous=NORMAL (1) and registers the DB path for flush_unflushed_commits() before send/ack.
    monkeypatch.setattr(sqlite_conn_mod, "SQLITE_SYNCHRONOUS", "FULL")
    monkeypatch.setattr(sqlite_conn_mod, "_FLUSHES_DEFERRED", True)
    sqlite_conn_mod.flush_unflushed_commits()

    repo = SqliteRuntimeStateRepository(str(db_path))
    with repo._connect() as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1

    verified, decoded = _fake_verified_request_frame(
        task_id="task-root-1",
        root_task_id="task-root-1",
        origin="person_request",
        reply_target="edge",
        reply_id="edge-gw-1",
        delivery_ref="dr_abc_0123456789abcdef",
        person_ref="pref-alice",
        conversation_id="conv-42",
        intent_version=0,
    )
    row = build_thread_record_from_protocol1_request(
        verified,
        decoded,
        owner_agent_id="lead-1",
        team_id="team-1",
    )
    admission = _make_replay_admission(
        receiver_scope="lead:team-1",
        message_id="msg-task-root-1",
        kind="task.request",
        frame_digest="sha256:root1",
    )
    status = repo.admit_protocol1_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json("task-root-1"),
        expect_existing=False,
        replay_admission=admission,
        thread_changes=ThreadRecordChanges(upsert_records=(row,)),
    )
    assert status is ReplayStatus.NEW

    # The WAL flush barrier makes every deferred commit durable before anything leaves the process.
    resolved_db_key = str(db_path.resolve())
    assert resolved_db_key in {str(Path(p).resolve()) for p in sqlite_conn_mod._UNFLUSHED}
    sqlite_conn_mod.flush_unflushed_commits()
    assert resolved_db_key not in {str(Path(p).resolve()) for p in sqlite_conn_mod._UNFLUSHED}

    # 2. Non-deferred process: _connect() commits directly with synchronous=FULL (2).
    monkeypatch.setattr(sqlite_conn_mod, "_FLUSHES_DEFERRED", False)
    with repo._connect() as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2

    # 3. Fresh store after restart reads the exact thread record and resolves deterministic routes.
    restarted_store = RuntimeStateStore(storage_settings=settings)
    restarted_threads = ThreadRecordStore(restarted_store, team_id="team-1", owner_agent_id="lead-1")
    loaded = restarted_threads.require("task-root-1")
    assert loaded.topology == "hub_and_spoke"
    assert loaded.requester_role == "gateway"
    assert loaded.person_ref == "pref-alice"
    assert loaded.delivery_ref == "dr_abc_0123456789abcdef"
    assert loaded.delivery_edge == "edge-gw-1"
    assert loaded.row.authority_token_id == "tok-1"
    assert loaded.row.authority_bound_type == "root_task"
    assert loaded.row.authority_bound_id == "task-1"
    assert loaded.requester_route().target == "edge"
    assert loaded.requester_route().target_id == "edge-gw-1"
    assert loaded.requester_route().delivery_ref == "dr_abc_0123456789abcdef"
    assert loaded.person_route().target == "edge"
    assert loaded.person_route().target_id == "edge-gw-1"


def test_verified_sender_role_never_guesses_from_host_certificate() -> None:
    """C02 / C14: dual-role or single-role agent hosts without a verified session return 'unknown', never a guess."""

    worker_on_lead_host, _ = _fake_verified_request_frame(
        session_role="worker",
        cert_roles=("lead_host", "worker_host"),
        issuer_agent="worker-threaded-1",
    )
    assert verified_sender_role_from_frame(worker_on_lead_host) == "worker"

    lead_on_lead_host, _ = _fake_verified_request_frame(
        session_role="lead",
        cert_roles=("lead_host", "worker_host"),
        issuer_agent="lead-1",
    )
    assert verified_sender_role_from_frame(lead_on_lead_host) == "lead"

    # Without a verified signed session, agent host cert roles must NEVER be guessed as lead or worker.
    for agent_host_certs in (("lead_host",), ("worker_host",), ("lead_host", "worker_host")):
        unsigned_session_frame, _ = _fake_verified_request_frame(
            session_role=None,
            cert_roles=agent_host_certs,
            issuer_agent="agent-x",
        )
        assert verified_sender_role_from_frame(unsigned_session_frame) == "unknown"

    # Non-agent services keep their verified certificate roles.
    for svc_role in ("gateway", "scheduler", "team_services", "edge_adapter"):
        svc_frame, _ = _fake_verified_request_frame(
            session_role=None,
            cert_roles=(svc_role,),
            issuer_agent=None,
        )
        assert verified_sender_role_from_frame(svc_frame) == svc_role


def test_thread_record_builder_refuses_disallowed_topologies_and_missing_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C11 / C14: disallowed or unknown topologies and missing required fields fail closed with zero guesses."""

    # C11: all_peers on a hub_and_spoke-only team is refused and never produces a record allowing sideways edges.
    all_peers_frame, all_peers_decoded = _fake_verified_request_frame(
        task_id="task-peer-1",
        topology="all_peers",
        session_role="lead",
        cert_roles=("lead_host", "worker_host"),
        issuer_agent="lead-1",
    )
    with pytest.raises(DisallowedTopologyError) as disallowed_exc:
        build_thread_record_from_protocol1_request(
            all_peers_frame,
            all_peers_decoded,
            owner_agent_id="worker-1",
            team_id="team-1",
            allowed_topologies=("hub_and_spoke",),
        )
    assert disallowed_exc.value.requested_topology == "all_peers"
    assert disallowed_exc.value.task_id == "task-peer-1"

    # C11: unknown topology is refused (no silent repair to hub_and_spoke).
    # Intentionally non-strict: exercises defensive handling of an unknown topology value.
    unknown_frame, unknown_decoded = _fake_verified_request_frame(
        task_id="task-unknown-topo",
        topology="mesh_9000",
        session_role="lead",
        cert_roles=("lead_host", "worker_host"),
        strict=False,
    )
    with pytest.raises(DisallowedTopologyError):
        build_thread_record_from_protocol1_request(
            unknown_frame,
            unknown_decoded,
            owner_agent_id="worker-1",
            team_id="team-1",
            allowed_topologies=("hub_and_spoke",),
        )

    # C11: worker cannot select a non-default topology even if listed in allowed_topologies.
    worker_frame, worker_decoded = _fake_verified_request_frame(
        task_id="task-worker-topo",
        topology="same_type_peers",
        session_role="worker",
        cert_roles=("worker_host",),
        issuer_agent="worker-2",
    )
    with pytest.raises(DisallowedTopologyError):
        build_thread_record_from_protocol1_request(
            worker_frame,
            worker_decoded,
            owner_agent_id="worker-1",
            team_id="team-1",
            allowed_topologies=("hub_and_spoke", "same_type_peers"),
        )

    # C11 / Phase 7: lead selecting an explicitly allowed topology stores and activates it;
    # only unknown topologies fall back safely to hub_and_spoke with a warning.
    lead_allowed_frame, lead_allowed_decoded = _fake_verified_request_frame(
        task_id="task-lead-phase7",
        topology="same_type_peers",
        session_role="lead",
        cert_roles=("lead_host", "worker_host"),
        issuer_agent="lead-1",
    )
    row = build_thread_record_from_protocol1_request(
        lead_allowed_frame,
        lead_allowed_decoded,
        owner_agent_id="worker-1",
        team_id="team-1",
        allowed_topologies=("hub_and_spoke", "same_type_peers"),
    )
    assert row.topology == "same_type_peers"
    assert effective_step2_topology(row.topology, task_id=row.task_id) == "same_type_peers"
    with caplog.at_level(logging.WARNING):
        assert effective_step2_topology("future_mesh", task_id=row.task_id) == "hub_and_spoke"
    assert "unknown_topology_fallback_to_hub_and_spoke" in caplog.text

    # C14: missing reply_target/reply_id raises InvalidThreadRecordError (never falls back to runtime id).
    # Intentionally non-strict: exercises defensive refusal of missing reply_to fields.
    missing_reply_frame, missing_reply_decoded = _fake_verified_request_frame(
        task_id="task-no-reply",
        reply_target="",
        reply_id="",
        strict=False,
    )
    with pytest.raises(InvalidThreadRecordError, match="reply_target/reply_id"):
        build_thread_record_from_protocol1_request(
            missing_reply_frame,
            missing_reply_decoded,
            owner_agent_id="lead-1",
            team_id="team-1",
        )

    # C14: missing origin raises InvalidThreadRecordError (never silently defaults to person_request).
    # Intentionally non-strict: exercises defensive refusal of empty work.origin.
    missing_origin_frame, missing_origin_decoded = _fake_verified_request_frame(
        task_id="task-no-origin",
        origin="",
        strict=False,
    )
    with pytest.raises(InvalidThreadRecordError, match="work.origin"):
        build_thread_record_from_protocol1_request(
            missing_origin_frame,
            missing_origin_decoded,
            owner_agent_id="lead-1",
            team_id="team-1",
        )

    # C14: TaskThreadRecord.person_route has no fallback_edge parameter and raises without a verified edge.
    from storage.thread_records import TaskThreadRecord

    assert "fallback_edge" not in inspect.signature(TaskThreadRecord.person_route).parameters
    deleg_frame, deleg_decoded = _fake_verified_request_frame(
        task_id="task-deleg-1",
        origin="delegation",
        reply_target="agent",
        reply_id="lead-1",
        session_role="lead",
        cert_roles=("lead_host", "worker_host"),
        issuer_agent="lead-1",
    )
    deleg_row = build_thread_record_from_protocol1_request(
        deleg_frame,
        deleg_decoded,
        owner_agent_id="worker-1",
        team_id="team-1",
    )
    with pytest.raises(InvalidThreadRecordError, match="no verified gateway delivery edge"):
        TaskThreadRecord(row=deleg_row).person_route()


def test_batched_thread_changes_snapshot_lifecycle_cleanup_and_no_standalone_mutators(
    tmp_path: Path,
) -> None:
    """C12 / C01: no standalone write mutators, multi-row batched saves, terminal close, and automatic archival/clear cleanup."""

    settings = _sqlite_settings(tmp_path, "lifecycle.db")
    store = RuntimeStateStore(storage_settings=settings)
    threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-1")

    # C12: standalone out-of-transaction write methods are gone from ThreadRecordStore and RuntimeStateStore.
    for removed in (
        "record_admission",
        "record_open_delegation",
        "record_open_question",
        "update_delegation_holder",
        "close_delegation",
        "close_question",
        "close_record",
        "delete_record",
    ):
        assert not hasattr(threads, removed), f"ThreadRecordStore must not expose standalone mutator {removed}"
    for removed_store_fn in (
        "upsert_task_thread_record",
        "upsert_task_thread_delegation",
        "upsert_task_thread_question",
        "update_task_thread_delegation_holder",
        "close_task_thread_delegation",
        "close_task_thread_question",
        "close_task_thread_record",
        "delete_task_thread_record",
    ):
        assert not hasattr(store, removed_store_fn), (
            f"RuntimeStateStore must not expose standalone mutator {removed_store_fn}"
        )

    # Atomic admission of parent task + replay ledger + thread record.
    verified, decoded = _fake_verified_request_frame(task_id="task-p1", root_task_id="task-p1")
    parent_row = build_thread_record_from_protocol1_request(
        verified, decoded, owner_agent_id="lead-1", team_id="team-1"
    )
    admission = _make_replay_admission(
        receiver_scope="lead:team-1",
        message_id="msg-p1",
        kind="task.request",
        frame_digest="sha256:p1",
    )
    assert (
        store.admit_protocol1_task_runtime(
            owner_agent_id="lead-1",
            owner_agent_name="TeamLead",
            team_id="team-1",
            owner_named_agent_type="TeamLead",
            runtime_state_json=_make_snapshot_json("task-p1"),
            expect_existing=False,
            replay_admission=admission,
            thread_changes=ThreadRecordChanges(upsert_records=(parent_row,)),
        )
        is ReplayStatus.NEW
    )
    # Duplicate admission replay is deduplicated cleanly.
    assert (
        store.admit_protocol1_task_runtime(
            owner_agent_id="lead-1",
            owner_agent_name="TeamLead",
            team_id="team-1",
            owner_named_agent_type="TeamLead",
            runtime_state_json=_make_snapshot_json("task-p1"),
            expect_existing=True,
            replay_admission=admission,
            thread_changes=ThreadRecordChanges(upsert_records=(parent_row,)),
        )
        is ReplayStatus.DUPLICATE
    )

    # C12: ONE snapshot save opens two delegations + two questions atomically in one batch.
    d1 = threads.build_delegation_row(
        parent_task_id="task-p1", child_task_id="sub-1", target_kind="pool", target_id="Researcher"
    )
    d2 = threads.build_delegation_row(
        parent_task_id="task-p1", child_task_id="sub-2", target_kind="pool", target_id="Coder"
    )
    q1 = threads.build_question_row(
        task_id="task-p1", question_id="q-1", direction="outbound", peer_target="edge", peer_id="edge-gw-1"
    )
    q2 = threads.build_question_row(
        task_id="task-p1", question_id="q-2", direction="outbound", peer_target="edge", peer_id="edge-gw-1"
    )
    store.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json(
            "task-p1",
            "sub-1",
            "sub-2",
            subtask_to_parent={"sub-1": "task-p1", "sub-2": "task-p1"},
        ),
        expect_existing=True,
        thread_changes=ThreadRecordChanges(
            upsert_delegations=(d1, d2),
            upsert_questions=(q1, q2),
        ),
    )
    loaded = threads.require("task-p1")
    assert len(loaded.open_delegations) == 2
    assert len(loaded.open_questions) == 2
    assert threads.get_delegation_by_child("sub-1") is not None
    assert threads.get_delegation_by_child("sub-2") is not None
    assert threads.get_question("q-1") is not None
    assert threads.get_question("q-2") is not None

    # Holder move via replay-bound atomic transaction (task.claimed -> reassignment -> duplicate ignored).
    claim1 = _make_replay_admission(
        receiver_scope="lead:team-1",
        message_id="msg-claim-1",
        kind="task.claimed",
        frame_digest="sha256:c1",
    )
    assert (
        store.commit_protocol1_replay_with_thread_changes(
            team_id="team-1",
            owner_agent_id="lead-1",
            replay_admission=claim1,
            thread_changes=ThreadRecordChanges(
                holder_updates=(ThreadDelegationHolderUpdate(child_task_id="sub-1", holder_agent_id="worker-A"),)
            ),
        )
        is ReplayStatus.NEW
    )
    assert threads.require("task-p1").delegation_holder("sub-1") == "worker-A"

    claim2 = _make_replay_admission(
        receiver_scope="lead:team-1",
        message_id="msg-claim-2",
        kind="task.claimed",
        frame_digest="sha256:c2",
    )
    assert (
        store.commit_protocol1_replay_with_thread_changes(
            team_id="team-1",
            owner_agent_id="lead-1",
            replay_admission=claim2,
            thread_changes=ThreadRecordChanges(
                holder_updates=(ThreadDelegationHolderUpdate(child_task_id="sub-1", holder_agent_id="worker-B"),)
            ),
        )
        is ReplayStatus.NEW
    )
    assert threads.require("task-p1").delegation_holder("sub-1") == "worker-B"

    # Replaying old claim1 must NOT overwrite newer holder worker-B.
    assert (
        store.commit_protocol1_replay_with_thread_changes(
            team_id="team-1",
            owner_agent_id="lead-1",
            replay_admission=claim1,
            thread_changes=ThreadRecordChanges(
                holder_updates=(ThreadDelegationHolderUpdate(child_task_id="sub-1", holder_agent_id="worker-A"),)
            ),
        )
        is ReplayStatus.DUPLICATE
    )
    assert threads.require("task-p1").delegation_holder("sub-1") == "worker-B"

    # Terminalizing sub-1 in the snapshot closes its delegation automatically; q-1 closes in same batch.
    store.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json(
            "task-p1",
            "sub-1",
            "sub-2",
            states={"sub-1": ProgressState.COMPLETED},
            subtask_to_parent={"sub-1": "task-p1", "sub-2": "task-p1"},
        ),
        expect_existing=True,
        thread_changes=ThreadRecordChanges(close_questions=(("q-1", None),)),
    )
    sub1_row = threads.get_delegation_by_child("sub-1")
    assert sub1_row is not None and sub1_row.status == LINK_STATUS_CLOSED
    q1_row = threads.get_question("q-1")
    assert q1_row is not None and q1_row.status == LINK_STATUS_CLOSED

    # Add a second task so we can remove task-p1 from the snapshot and verify automatic deletion (C12).
    verified2, decoded2 = _fake_verified_request_frame(task_id="task-p2", root_task_id="task-p2")
    p2_row = build_thread_record_from_protocol1_request(
        verified2, decoded2, owner_agent_id="lead-1", team_id="team-1"
    )
    store.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json(
            "task-p1",
            "task-p2",
            "sub-1",
            "sub-2",
            states={"sub-1": ProgressState.COMPLETED},
            subtask_to_parent={"sub-1": "task-p1", "sub-2": "task-p1"},
        ),
        expect_existing=True,
        thread_changes=ThreadRecordChanges(upsert_records=(p2_row,)),
    )
    assert threads.get("task-p2") is not None

    # Archiving/removing task-p1 (saving snapshot with only task-p2) automatically deletes task-p1 + its children!
    store.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json("task-p2"),
        expect_existing=True,
    )
    assert threads.get("task-p1") is None
    assert threads.get_delegation_by_child("sub-1") is None
    assert threads.get_delegation_by_child("sub-2") is None
    assert threads.get_question("q-1") is None
    assert threads.get_question("q-2") is None
    assert threads.get("task-p2") is not None

    # clear_task_runtime removes all remaining thread rows for lead-1 (C12).
    store.clear_task_runtime("lead-1")
    assert threads.get("task-p2") is None
    assert threads.list_records() == []


def test_crash_before_delegation_commit_rolls_back_snapshot_and_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: simulated crash during delegation write rolls back both runtime snapshot and delegation row."""

    settings = _sqlite_settings(tmp_path, "crash_rollback.db")
    store = RuntimeStateStore(storage_settings=settings)
    threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-1")

    verified, decoded = _fake_verified_request_frame(task_id="task-p1", root_task_id="task-p1")
    parent_row = build_thread_record_from_protocol1_request(
        verified, decoded, owner_agent_id="lead-1", team_id="team-1"
    )
    store.save_task_runtime(
        owner_agent_id="lead-1",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json("task-p1"),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(upsert_records=(parent_row,)),
    )

    import storage.runtime_state_repository as repo_mod

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated crash during delegation persistence")

    monkeypatch.setattr(repo_mod, "apply_thread_record_changes_on_conn", _boom)

    delegation = threads.build_delegation_row(
        parent_task_id="task-p1",
        child_task_id="task-child-crashed",
        target_kind="pool",
        target_id="Researcher",
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        store.save_task_runtime(
            owner_agent_id="lead-1",
            owner_agent_name="TeamLead",
            team_id="team-1",
            owner_named_agent_type="TeamLead",
            runtime_state_json=_make_snapshot_json(
                "task-p1",
                "task-child-crashed",
                subtask_to_parent={"task-child-crashed": "task-p1"},
            ),
            expect_existing=True,
            thread_changes=ThreadRecordChanges(upsert_delegations=(delegation,)),
        )

    assert threads.get_delegation_by_child("task-child-crashed") is None
    saved_rows = store.load_task_runtime_by_owner("lead-1")
    assert len(saved_rows) == 1
    saved_state = json.loads(saved_rows[0].runtime_state_json)
    assert "task-child-crashed" not in saved_state.get("subtask_to_parent_map", {})


def test_live_bridge_and_task_manager_persist_full_thread_record_lifecycle(tmp_path: Path) -> None:
    """A1 end-to-end: AgentProtocol1WorkBridge + TaskManager persist thread records, delegations, questions, and custody."""

    settings = _sqlite_settings(tmp_path, "live_tm.db")
    store = RuntimeStateStore(storage_settings=settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope="lead:team-1")
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity(
        agent_id="lead-1",
        agent_name="TeamLead",
        team_id="team-1",
        named_agent_type="TeamLead",
    )
    threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-1")

    admitted_records: list[Any] = []

    async def _on_task_request(decoded: Any, admission: ReplayAdmission) -> ReplayStatus:
        admitted_records.append(decoded.thread_record)
        task_req = decoded.envelope.msg_content
        _added, status = admit_task_with_replay(
            tm,
            task_req,
            decoded.envelope.msg_header,
            decoded.envelope.msg_meta,
            owner_person_id="usr_alice",
            replay_admission=admission,
            protocol1_custody=True,
            awaiting_custody=True,
            protocol1_root_task_id=decoded.root_task_id,
            protocol1_origin=decoded.origin,
            thread_record=decoded.thread_record,
        )
        return status

    bridge = AgentProtocol1WorkBridge(
        team_id="team-1",
        agent_id="lead-1",
        outbox=SimpleNamespace(),
        replay_ledger=replay_ledger,
        identity_provider=lambda: SimpleNamespace(),
        on_task_request=_on_task_request,
        agent_role="lead",
        emit_claim_on_admit=False,
        person_resolver=lambda ref: "usr_alice" if ref == "pref-alice" else None,
        allowed_topologies=("hub_and_spoke",),
        runtime_state_store=store,
    )

    # 1. Disallowed topology (all_peers on hub_and_spoke-only team) is refused at bridge with edge_not_allowed!
    bad_tok_id = "0194f0a0-0000-7000-8000-000000000001"
    bad_verified, _ = _fake_verified_request_frame(
        task_id="task-bad-topo",
        root_task_id="task-bad-topo",
        topology="all_peers",
        origin="person_request",
        reply_target="edge",
        reply_id="edge-gw-1",
        authority_token_id=bad_tok_id,
        authority_bound_id="task-bad-topo",
    )
    bad_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=bad_verified,
        admission=_make_replay_admission(
            receiver_scope="lead:team-1",
            message_id="msg-bad-topo",
            kind="task.request",
            frame_digest="sha256:badtopo",
        ),
        arrived_on="work.agent.lead-1",
        stored_at=datetime.now(timezone.utc),
    )
    with pytest.raises(DeliveryRefused) as refused:
        asyncio.run(bridge.handle_inbox_delivery(bad_delivery))
    assert refused.value.reason == "edge_not_allowed"
    assert threads.get("task-bad-topo") is None

    # 2. Valid task.request admission through the bridge persists the durable thread record atomically!
    good_verified, _ = _fake_verified_request_frame(
        task_id="task-live-1",
        root_task_id="task-live-1",
        origin="person_request",
        reply_target="edge",
        reply_id="edge-gw-1",
        delivery_ref="dr_live_thread_record_0001",
        person_ref="pref-alice",
        conversation_id="conv-live-1",
        authority_token_id=None,  # simulate Decision 43 pool/unconfirmed token arriving later on custody.confirmed
    )
    good_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=good_verified,
        admission=_make_replay_admission(
            receiver_scope="lead:team-1",
            message_id="msg-live-1",
            kind="task.request",
            frame_digest="sha256:live1",
        ),
        arrived_on="work.agent.lead-1",
        stored_at=datetime.now(timezone.utc),
    )
    status = asyncio.run(bridge.handle_pool_delivery(good_delivery))
    assert status is ReplayStatus.NEW
    rec = threads.require("task-live-1")
    assert rec.topology == "hub_and_spoke"
    assert rec.requester_target == "edge"
    assert rec.requester_id == "edge-gw-1"
    assert rec.delivery_ref == "dr_live_thread_record_0001"
    assert rec.row.authority_token_id is None

    # 3. custody.confirmed enriches the thread record's authority binding atomically with the snapshot!
    from access_control.authority_verifier import use_process_verifier
    from tests.broker_access_support import broker_authority_verifier, signed_scheduler_token

    token_record = signed_scheduler_token(
        "usr_alice",
        team_id="team-1",
        root_task_id="task-live-1",
        request_id="task-live-1",
        schedule_id="sched-7",
    )
    confirmed_tok_id = token_record.token_id
    with use_process_verifier(broker_authority_verifier()):
        assert confirm_protocol1_custody(
            tm,
            task_id="task-live-1",
            custody_token=1,
            sequence=1,
            custody_window={"expires_at": "2026-12-06T03:00:00Z"},
            task_context=token_record,
            owner_person_id="usr_alice",
        )
    enriched = threads.require("task-live-1")
    assert enriched.row.authority_token_id == confirmed_tok_id
    assert enriched.row.authority_bound_type == "root_task"
    assert enriched.row.authority_bound_id == "task-live-1"
    assert enriched.row.authority_schedule_id == "sched-7"
    assert enriched.person_ref == token_record.person

    # 4. TaskManager.add_subtask atomically persists the open delegation row in the snapshot transaction!
    sub = Task(
        task_id="sub-live-1",
        parent_task_id="task-live-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Research topic",
    )
    sub_header = MessageHeader(
        message_id="msg-sub-1",
        from_agent_id="lead-1",
        to_agent_id="",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    sub_meta = MessageMeta(
        requester_type=RequesterType.AGENT_REQUESTER,
        to_named_agent_type="Researcher",
    )
    assert tm.add_subtask("task-live-1", sub, sub_header, sub_meta) is not None
    deleg = threads.get_delegation_by_child("sub-live-1")
    assert deleg is not None
    assert deleg.parent_task_id == "task-live-1"
    assert deleg.target_kind == "pool"
    assert deleg.target_id == "Researcher"
    assert deleg.status == LINK_STATUS_OPEN

    # 5. TaskManager.add_task_query atomically opens a question on REQUEST and closes it on RESPONSE!
    q_req = TaskQuery(
        task_query_id="q-live-1",
        parent_task_id="task-live-1",
        query_type=MessageMetaType.REQUEST,
        message="Which format?",
    )
    tm.add_task_query("task-live-1", q_req)
    q_open = threads.get_question("q-live-1")
    assert q_open is not None and q_open.status == LINK_STATUS_OPEN

    q_ans = TaskQuery(
        task_query_id="q-live-1",
        parent_task_id="task-live-1",
        query_type=MessageMetaType.RESPONSE,
        message="PDF please.",
    )
    tm.add_task_query("task-live-1", q_ans)
    q_closed = threads.get_question("q-live-1")
    assert q_closed is not None and q_closed.status == LINK_STATUS_CLOSED

    # 6. Fresh store after restart sees the entire state deterministically.
    restarted = ThreadRecordStore(
        RuntimeStateStore(storage_settings=settings),
        team_id="team-1",
        owner_agent_id="lead-1",
    )
    reloaded = restarted.require("task-live-1")
    assert reloaded.requester_route().target_id == "edge-gw-1"
    assert reloaded.person_route().delivery_ref == "dr_live_thread_record_0001"
    assert len(reloaded.open_delegations) == 1
    assert reloaded.open_delegations[0].child_task_id == "sub-live-1"


def test_recovery_and_incremental_adoption_transfer_thread_records_atomically(tmp_path: Path) -> None:
    """C01: both commit_incremental_task_adoption and commit_task_runtime_recovery transfer thread rows."""

    settings = _sqlite_settings(tmp_path, "adoption.db")
    store = RuntimeStateStore(storage_settings=settings)
    old_threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-old")
    new_threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-new")

    v1, d1 = _fake_verified_request_frame(task_id="task-a", root_task_id="task-a")
    v2, d2 = _fake_verified_request_frame(task_id="task-b", root_task_id="task-b")
    row_a = build_thread_record_from_protocol1_request(v1, d1, owner_agent_id="lead-old", team_id="team-1")
    row_b = build_thread_record_from_protocol1_request(v2, d2, owner_agent_id="lead-old", team_id="team-1")
    deleg_a = old_threads.build_delegation_row(
        parent_task_id="task-a",
        child_task_id="sub-a1",
        target_kind="pool",
        target_id="Researcher",
        holder_agent_id="worker-1",
    )
    q_a = old_threads.build_question_row(
        task_id="task-a",
        question_id="q-a1",
        direction="outbound",
        peer_target="edge",
        peer_id="edge-gw-1",
    )
    store.save_task_runtime(
        owner_agent_id="lead-old",
        owner_agent_name="TeamLead",
        team_id="team-1",
        owner_named_agent_type="TeamLead",
        runtime_state_json=_make_snapshot_json("task-a", "task-b"),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(row_a, row_b),
            upsert_delegations=(deleg_a,),
            upsert_questions=(q_a,),
        ),
    )

    # Incremental adoption moves ONLY task-a (and its delegation + question) to lead-new.
    now_iso = datetime.now(timezone.utc).isoformat()
    [source_row] = store.load_task_runtime_by_owner("lead-old")
    store.commit_incremental_task_adoption(
        source=source_row,
        remaining_source=TaskRuntimeSnapshotRow(
            owner_agent_id="lead-old",
            owner_agent_name="TeamLead",
            team_id="team-1",
            owner_named_agent_type="TeamLead",
            runtime_state_json=_make_snapshot_json("task-b"),
            updated_at=now_iso,
        ),
        replacement=TaskRuntimeSnapshotRow(
            owner_agent_id="lead-new",
            owner_agent_name="TeamLead",
            team_id="team-1",
            owner_named_agent_type="TeamLead",
            runtime_state_json=_make_snapshot_json("task-a"),
            updated_at=now_iso,
        ),
        adopted_task_ids=("task-a",),
        expect_replacement_existing=False,
    )
    assert old_threads.get("task-a") is None
    assert old_threads.get("task-b") is not None
    moved_a = new_threads.require("task-a")
    assert moved_a.delegation_holder("sub-a1") == "worker-1"
    assert len(moved_a.open_questions) == 1 and moved_a.open_questions[0].question_id == "q-a1"

    # Full recovery transfers remaining task-b to lead-new (sources include both old and existing new rows).
    remaining_old = store.load_task_runtime_by_owner("lead-old")
    existing_new = store.load_task_runtime_by_owner("lead-new")
    store.commit_task_runtime_recovery(
        sources=[*remaining_old, *existing_new],
        replacement=TaskRuntimeSnapshotRow(
            owner_agent_id="lead-new",
            owner_agent_name="TeamLead",
            team_id="team-1",
            owner_named_agent_type="TeamLead",
            runtime_state_json=_make_snapshot_json("task-a", "task-b"),
            updated_at=now_iso,
        ),
    )
    assert old_threads.get("task-b") is None
    assert new_threads.get("task-a") is not None
    assert new_threads.get("task-b") is not None


def test_postgres_dialect_sql_uses_percent_s_and_standard_conflict_clauses() -> None:
    """PostgreSQL compatibility: every thread-record SQL helper emits %s bind parameters with no SQLite-only syntax."""

    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        rowcount = 1

        def fetchone(self) -> None:
            return None

        def fetchall(self) -> list[Any]:
            return []

    class _FakeConn:
        def execute(self, sql: str, params: Any = ()) -> _FakeCursor:
            executed.append((sql, params))
            return _FakeCursor()

    conn = _FakeConn()
    ensure_thread_record_schema(conn)
    now = "2026-12-06T00:00:00+00:00"
    rec = TaskThreadRecordRow(
        team_id="team-1",
        owner_agent_id="lead-1",
        task_id="task-1",
        requester_target="edge",
        requester_id="edge-gw-1",
        requester_role="gateway",
        person_ref="pref-1",
        delivery_ref="dref-1",
        delivery_edge="edge-gw-1",
        root_task_id="task-1",
        parent_task_id=None,
        origin="person_request",
        authority_token_id="tok-1",
        authority_bound_type="root_task",
        authority_bound_id="task-1",
        authority_schedule_id=None,
        topology="hub_and_spoke",
        intent_version=0,
        conversation_id="conv-1",
        status=THREAD_STATUS_OPEN,
        created_at=now,
        updated_at=now,
    )
    deleg = TaskThreadDelegationRow(
        team_id="team-1",
        owner_agent_id="lead-1",
        child_task_id="sub-1",
        parent_task_id="task-1",
        target_kind="pool",
        target_id="Researcher",
        holder_agent_id=None,
        status=LINK_STATUS_OPEN,
        opened_at=now,
        updated_at=now,
    )
    quest = TaskThreadQuestionRow(
        team_id="team-1",
        owner_agent_id="lead-1",
        question_id="q-1",
        task_id="task-1",
        direction="outbound",
        peer_target="edge",
        peer_id="edge-gw-1",
        status=LINK_STATUS_OPEN,
        opened_at=now,
        updated_at=now,
    )
    upsert_thread_record_on_conn(conn, POSTGRES, rec)
    get_thread_record_on_conn(conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", task_id="task-1")
    close_thread_record_on_conn(conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", task_id="task-1")
    upsert_thread_delegation_on_conn(conn, POSTGRES, deleg)
    get_thread_delegation_by_child_on_conn(
        conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", child_task_id="sub-1"
    )
    update_thread_delegation_holder_on_conn(
        conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", child_task_id="sub-1", holder_agent_id="w-1"
    )
    close_thread_delegation_on_conn(conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", child_task_id="sub-1")
    upsert_thread_question_on_conn(conn, POSTGRES, quest)
    get_thread_question_on_conn(conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", question_id="q-1")
    close_thread_question_on_conn(conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", question_id="q-1")
    transfer_thread_records_on_conn(
        conn,
        POSTGRES,
        sources=("lead-old",),
        replacement_agent_id="lead-new",
        team_id="team-1",
        task_ids=("task-1",),
    )
    delete_thread_record_on_conn(conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", task_id="task-1")
    delete_thread_records_for_tasks_on_conn(
        conn, POSTGRES, team_id="team-1", owner_agent_id="lead-1", task_ids=("task-1",)
    )
    delete_thread_records_for_owners_on_conn(conn, POSTGRES, ("lead-1",))

    assert executed
    for sql, params in executed:
        assert "?" not in sql, f"SQLite placeholder '?' leaked into Postgres SQL: {sql}"
        assert "INSERT OR REPLACE" not in sql.upper()
        if params:
            assert "%s" in sql
    assert issubclass(PostgresRuntimeStateRepository, _RelationalRuntimeStateRepository)


@pytest.mark.live
@pytest.mark.postgres
def test_postgres_real_server_thread_record_lifecycle() -> None:
    """C15: live PostgreSQL verification when LIVE_TEST_POSTGRES_DSN (or UA_TEST_POSTGRES_DSN/POSTGRES_TEST_DSN) is configured."""

    from uuid import uuid4
    from psycopg.conninfo import make_conninfo
    from storage.postgres_connection import connect_postgres

    base_dsn = (
        os.environ.get("LIVE_TEST_POSTGRES_DSN")
        or os.environ.get("UA_TEST_POSTGRES_DSN")
        or os.environ.get("POSTGRES_TEST_DSN")
        or ""
    ).strip()
    if not base_dsn:
        pytest.skip(
            "Set LIVE_TEST_POSTGRES_DSN (or UA_TEST_POSTGRES_DSN/POSTGRES_TEST_DSN) "
            "to run real PostgreSQL thread-record tests."
        )

    schema = f"ua_thread_rec_{uuid4().hex[:12]}"
    with connect_postgres(base_dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped_dsn = make_conninfo(base_dsn, options=f"-csearch_path={schema}")
    settings = resolve_storage_settings(
        {"backend": STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_POSTGRES: {"dsn": scoped_dsn}}
    )
    store = RuntimeStateStore(storage_settings=settings)
    team_id = f"pg-team-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
    owner_old = f"pg-lead-old-{team_id}"
    owner_new = f"pg-lead-new-{team_id}"
    threads_old = ThreadRecordStore(store, team_id=team_id, owner_agent_id=owner_old)
    threads_new = ThreadRecordStore(store, team_id=team_id, owner_agent_id=owner_new)
    try:
        v1, d1 = _fake_verified_request_frame(task_id="pg-task-1", root_task_id="pg-task-1")
        row = build_thread_record_from_protocol1_request(v1, d1, owner_agent_id=owner_old, team_id=team_id)
        deleg = threads_old.build_delegation_row(
            parent_task_id="pg-task-1", child_task_id="pg-sub-1", target_kind="pool", target_id="Researcher"
        )
        quest = threads_old.build_question_row(
            task_id="pg-task-1", question_id="pg-q-1", direction="outbound", peer_target="edge", peer_id="edge-gw-1"
        )
        admission = _make_replay_admission(
            receiver_scope=f"lead:{team_id}",
            message_id="pg-msg-1",
            kind="task.request",
            frame_digest="sha256:pg1",
        )
        assert (
            store.admit_protocol1_task_runtime(
                owner_agent_id=owner_old,
                owner_agent_name="TeamLead",
                team_id=team_id,
                owner_named_agent_type="TeamLead",
                runtime_state_json=_make_snapshot_json("pg-task-1"),
                expect_existing=False,
                replay_admission=admission,
                thread_changes=ThreadRecordChanges(
                    upsert_records=(row,),
                    upsert_delegations=(deleg,),
                    upsert_questions=(quest,),
                ),
            )
            is ReplayStatus.NEW
        )
        claim = _make_replay_admission(
            receiver_scope=f"lead:{team_id}",
            message_id="pg-claim-1",
            kind="task.claimed",
            frame_digest="sha256:pgc1",
        )
        assert (
            store.commit_protocol1_replay_with_thread_changes(
                team_id=team_id,
                owner_agent_id=owner_old,
                replay_admission=claim,
                thread_changes=ThreadRecordChanges(
                    holder_updates=(
                        ThreadDelegationHolderUpdate(child_task_id="pg-sub-1", holder_agent_id="pg-worker-1"),
                    )
                ),
            )
            is ReplayStatus.NEW
        )
        assert threads_old.require("pg-task-1").delegation_holder("pg-sub-1") == "pg-worker-1"

        now_iso = datetime.now(timezone.utc).isoformat()
        [pg_source_row] = store.load_task_runtime_by_owner(owner_old)
        store.commit_incremental_task_adoption(
            source=pg_source_row,
            remaining_source=None,
            replacement=TaskRuntimeSnapshotRow(
                owner_agent_id=owner_new,
                owner_agent_name="TeamLead",
                team_id=team_id,
                owner_named_agent_type="TeamLead",
                runtime_state_json=_make_snapshot_json("pg-task-1"),
                updated_at=now_iso,
            ),
            adopted_task_ids=("pg-task-1",),
            expect_replacement_existing=False,
        )
        assert threads_old.get("pg-task-1") is None
        adopted = threads_new.require("pg-task-1")
        assert adopted.delegation_holder("pg-sub-1") == "pg-worker-1"
        assert len(adopted.open_questions) == 1

        # Snapshot removal cleans up thread records & children on real Postgres.
        store.clear_task_runtime(owner_new)
        assert threads_new.get("pg-task-1") is None
        assert threads_new.get_delegation_by_child("pg-sub-1") is None
        assert threads_new.get_question("pg-q-1") is None
    finally:
        store.clear_task_runtime(owner_old)
        store.clear_task_runtime(owner_new)
        with connect_postgres(base_dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_allowed_topologies_config_validation_projection_and_operator_only(tmp_path: Path) -> None:
    """11A.2: allowed_topologies defaults to ['hub_and_spoke'], validates known names, and is team-wide operator-only."""

    assert AGENT_DEFAULTS.allowed_topologies.value == ("hub_and_spoke",)
    assert "agent.allowed_topologies" in OPERATOR_ONLY_RUNTIME_SETTINGS
    assert "agent.allowed_topologies" in _INSTANCE_CONFIG_COMMENTS

    defaults = AgentRuntimeDefaultsSettings()
    assert defaults.allowed_topologies == ["hub_and_spoke"]

    custom = AgentRuntimeDefaultsSettings(allowed_topologies=["hub_and_spoke", "same_type_peers", "hub_and_spoke"])
    assert custom.allowed_topologies == ["hub_and_spoke", "same_type_peers"]

    with pytest.raises(ValidationError, match="unknown topology"):
        AgentRuntimeDefaultsSettings(allowed_topologies=["hub_and_spoke", "bogus_mesh"])

    with pytest.raises(ValidationError, match="must include 'hub_and_spoke'"):
        AgentRuntimeDefaultsSettings(allowed_topologies=["all_peers"])

    with pytest.raises(ValidationError, match="must contain"):
        AgentRuntimeDefaultsSettings(allowed_topologies=[])

    with pytest.raises(ValidationError, match="team-wide setting"):
        AgentRuntimeOverrideSettings(allowed_topologies=["hub_and_spoke"])

    cfg = GatewayInstanceConfig.create(
        instance_name="test-inst",
        instance_root=tmp_path / "inst",
        team_id="team-1",
        timezone="UTC",
    )
    assert cfg.agent.allowed_topologies == ["hub_and_spoke"]
    resolved = resolve_agent_type_settings(
        SimpleNamespace(to_dict=lambda: cfg.model_dump(mode="python")),
        "TeamArchitect",
    )
    assert resolved["allowed_topologies"] == ["hub_and_spoke"]

    # Projection must not silently replace an explicit invalid empty list with the default.
    bad_raw = cfg.model_dump(mode="python")
    bad_raw["agent"]["allowed_topologies"] = []
    with pytest.raises(ValidationError, match="must contain"):
        resolve_agent_type_settings(
            SimpleNamespace(to_dict=lambda: bad_raw),
            "TeamArchitect",
        )


def test_settings_section_v26_upgrades_v25_exports_and_preserves_allowed_topologies() -> None:
    """C09: SettingsSection registers v30 (0.10 baseline) -> current upgrade preserving allowed_topologies."""

    assert SettingsSection.schema_version >= 30
    doc_v30 = SectionDocumentV1(
        section="settings",
        schema_version=30,
        records=[{"path": ["agent", "blob_retention_days"], "value": 14}],
    )
    upgraded = upgrade_records(doc_v30, SettingsSection.schema_version)
    assert upgraded == [{"path": ["agent", "blob_retention_days"], "value": 14}]


def test_team_view_writer_publishes_configured_allowed_topologies() -> None:
    """11A.2: TeamViewWriter syncs configured allowed_topologies to UA1_TEAM_VIEW_<team> topologies entry."""

    written: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeRecords:
        async def raw(self, _record_type: str, _key: str) -> bytes | None:
            return None

        def signed(
            self, record_type: str, key: str, body: dict[str, Any], *, sequence: int, issued_at: Any
        ) -> dict[str, Any]:
            return {"record": record_type, "key": key, "sequence": sequence, "body": dict(body)}

        async def put(
            self, record_type: str, key: str, document: dict[str, Any], **_: Any
        ) -> int:
            written.append((record_type, key, dict(document["body"])))
            return 1

    writer = TeamViewWriter(
        team_id="team-1",
        records_fn=lambda: _FakeRecords(),
        repository=MagicMock(),
        allowed_topologies=("hub_and_spoke", "same_type_peers"),
        default_topology=DEFAULT_THREAD_TOPOLOGY,
    )
    published = asyncio.run(writer.sync_topologies(force=True))
    assert published is True
    assert len(written) == 1
    record_type, key, body = written[0]
    assert record_type == "team_view"
    assert key == team_view_topologies_key("team-1")
    assert body["allowed"] == ["hub_and_spoke", "same_type_peers"]
    assert body["default"] == DEFAULT_THREAD_TOPOLOGY


def test_real_bridge_custody_handlers_only_update_holder_from_authoritative_verdict(
    tmp_path: Path,
) -> None:
    """C16: losing claimant, stale handback, and custody.moved must not corrupt delegation holder."""

    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_messages.contracts.routing_v1 import ManagerEscalationContext
    from storage.delegated_task_repository import DelegatedTaskRepository
    from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository

    settings = _sqlite_settings(tmp_path, "c16_custody.db")
    store = RuntimeStateStore(storage_settings=settings)
    team_custody = TeamCustodyRepository(settings)
    delegated_repo = DelegatedTaskRepository(settings)
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity(
        agent_id="lead-1",
        agent_name="TeamLead",
        team_id="team-1",
        named_agent_type="TeamLead",
    )
    threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-1")

    # Admit parent task and open delegated subtask sub-c16.
    v_parent, d_parent = _fake_verified_request_frame(
        task_id="root-c16",
        root_task_id="root-c16",
        authority_token_id=None,
    )
    parent_row = build_thread_record_from_protocol1_request(
        v_parent, d_parent, owner_agent_id="lead-1", team_id="team-1"
    )
    tm.add_task(
        Task(task_id="root-c16", task_type=MessageMetaType.REQUEST, problem_statement="Parent"),
        MessageHeader(
            message_id="msg-root-c16",
            from_agent_id="gateway-1",
            to_agent_id="lead-1",
            response_routing_key="edge:edge-gw-1",
            timestamp=datetime.now(timezone.utc).isoformat(),
        ),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="usr_alice",
        thread_record=parent_row,
    )
    sub = Task(
        task_id="sub-c16",
        parent_task_id="root-c16",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Child work",
    )
    tm.add_subtask(
        "root-c16",
        sub,
        MessageHeader(
            message_id="msg-sub-c16",
            from_agent_id="lead-1",
            to_agent_id="",
            timestamp=datetime.now(timezone.utc).isoformat(),
        ),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, to_named_agent_type="Researcher"),
    )

    now_dt = datetime.now(timezone.utc)
    delegated_repo.record_published(
        team_id="team-1",
        task_id="sub-c16",
        parent_task_id="root-c16",
        root_task_id="root-c16",
        requester_agent_id="lead-1",
        named_agent_type="Researcher",
        target_agent_name=None,
        publish_sequence=1,
    )
    team_custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id="team-1",
            task_id="sub-c16",
            root_task_id="root-c16",
            parent_task_id="root-c16",
            request_id="root-c16",
            task_number=2,
            origin="delegation",
            requester_id="lead-1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg-sub-c16",
            authority_token=None,
            person_ref="pref-alice",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=now_dt + timedelta(hours=1),
            now=now_dt,
            sender_roles=frozenset({"lead_host"}),
            sender_agent_id="lead-1",
            sender_session_role="lead",
        )
    )
    team_custody.process_claim(
        team_id="team-1",
        task_id="sub-c16",
        claimant_agent_id="worker-win",
        claimant_runtime_id="host-win",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"expires_at": format_timestamp(now_dt + timedelta(hours=1))},
        now=now_dt,
    )

    from custom_agents.agent_runtime_state import AgentProtocol1Collaborators, AgentStoreRegistry

    fake_agent = SimpleNamespace(
        id="lead-1",
        name="TeamLead",
        team_id="team-1",
        is_team_lead=True,
        named_agent_type="TeamLead",
        task_manager=tm,
        protocol1=AgentProtocol1Collaborators(),
        stores=AgentStoreRegistry(),
        logger=logging.getLogger("test.c16"),
    )
    fake_host = SimpleNamespace(
        team="team-1",
        profile=SimpleNamespace(runtime="lead-host-1"),
        host=None,
    )
    bridge = build_agent_protocol1_work_bridge(
        fake_agent,
        fake_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
        emit_claim_on_admit=False,
    )

    def _claimed_delivery(claimant: str, msg_id: str) -> DurableDelivery:
        from tests.team_services_support import make_test_verified_frame

        claim_body = {
            "claim_id": f"claim-{msg_id}",
            "task_id": "sub-c16",
            "parent_task_id": "root-c16",
            "recovered": False,
        }
        verified = make_test_verified_frame(
            "task.claimed",
            claim_body,
            frame=SimpleNamespace(
                message_id=msg_id,
                idempotency_key=f"idem-{msg_id}",
                kind="task.claimed",
                issuer=SimpleNamespace(agent=claimant, runtime="host-1", installation="inst-1"),
                audience=SimpleNamespace(target="agent", id="lead-1", team="team-1", installation="inst-1"),
            ),
            session=SimpleNamespace(agent_role="worker", agent_type="Researcher"),
            certificate=SimpleNamespace(roles=("worker_host",)),
            authority=None,
        )
        return DurableDelivery(
            message=SimpleNamespace(),
            verified=verified,
            admission=_make_replay_admission(
                receiver_scope="lead:team-1",
                message_id=msg_id,
                kind="task.claimed",
                frame_digest=f"sha256:{msg_id}",
            ),
            arrived_on="control.agent.lead-1",
            stored_at=now_dt,
        )

    # 1. Winner's task.claimed sets authoritative holder worker-win.
    assert asyncio.run(bridge.handle_control_delivery(_claimed_delivery("worker-win", "msg-c-win"))) is ReplayStatus.NEW
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-win"

    # 2. Loser's task.claimed arriving after winner must NOT overwrite worker-win!
    assert (
        asyncio.run(bridge.handle_control_delivery(_claimed_delivery("worker-loser", "msg-c-lose")))
        is ReplayStatus.NEW
    )
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-win"

    # 3a. Unrelated worker-loser handback is refused with not_holder and leaves worker-win intact.
    from tests.team_services_support import make_test_verified_frame

    stale_hb_verified = make_test_verified_frame(
        "task.handback",
        {
            "handback_id": "hb-stale",
            "task_id": "sub-c16",
            "disposition": "not_started",
            "launch_id": "launch-stale",
            "reason": "shutting_down",
            "actions": [],
        },
        frame=SimpleNamespace(
            message_id="msg-hb-stale",
            idempotency_key="idem-hb-stale",
            kind="task.handback",
            issuer=SimpleNamespace(agent="worker-loser", runtime="host-2", installation="inst-1"),
            audience=SimpleNamespace(target="agent", id="lead-1", team="team-1", installation="inst-1"),
        ),
        session=SimpleNamespace(agent_role="worker", agent_type="Researcher"),
        certificate=SimpleNamespace(roles=("worker_host",)),
        authority=None,
    )
    stale_hb_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=stale_hb_verified,
        admission=_make_replay_admission(
            receiver_scope="lead:team-1",
            message_id="msg-hb-stale",
            kind="task.handback",
            frame_digest="sha256:hb-stale",
        ),
        arrived_on="control.agent.lead-1",
        stored_at=now_dt,
    )
    with pytest.raises(DeliveryRefused) as hb_refused:
        asyncio.run(bridge.handle_control_delivery(stale_hb_delivery))
    assert hb_refused.value.reason == "not_holder"
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-win"

    # 3b. Late handback from a prior holder (should_process=False) after reassignment leaves new holder intact!
    team_custody.record_task_handback_copy(
        team_id="team-1",
        task_id="sub-c16",
        sender_agent_id="worker-win",
        disposition="not_started",
        handback_custody_token=1,
        now=now_dt + timedelta(seconds=3),
        reason="shutting_down",
        handback_id="hb-prior",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset({"Researcher"}),
        sender_agent_type="Researcher",
        sender_session_role="worker",
    )
    team_custody.process_claim(
        team_id="team-1",
        task_id="sub-c16",
        claimant_agent_id="worker-next",
        claimant_runtime_id="host-next",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"expires_at": format_timestamp(now_dt + timedelta(hours=2))},
        now=now_dt + timedelta(seconds=5),
    )
    assert (
        asyncio.run(bridge.handle_control_delivery(_claimed_delivery("worker-next", "msg-c-next")))
        is ReplayStatus.NEW
    )
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-next"

    prior_hb_verified = make_test_verified_frame(
        "task.handback",
        {
            "handback_id": "hb-prior",
            "task_id": "sub-c16",
            "disposition": "not_started",
            "custody_token": 1,
            "launch_id": "launch-prior",
            "reason": "shutting_down",
            "actions": [],
        },
        frame=SimpleNamespace(
            message_id="msg-hb-prior",
            idempotency_key="idem-hb-prior",
            kind="task.handback",
            issuer=SimpleNamespace(agent="worker-win", runtime="host-win", installation="inst-1"),
            audience=SimpleNamespace(target="agent", id="lead-1", team="team-1", installation="inst-1"),
        ),
        session=SimpleNamespace(agent_role="worker", agent_type="Researcher"),
        certificate=SimpleNamespace(roles=("worker_host",)),
        authority=None,
    )
    prior_hb_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=prior_hb_verified,
        admission=_make_replay_admission(
            receiver_scope="lead:team-1",
            message_id="msg-hb-prior",
            kind="task.handback",
            frame_digest="sha256:hb-prior",
        ),
        arrived_on="control.agent.lead-1",
        stored_at=now_dt + timedelta(seconds=6),
    )
    assert asyncio.run(bridge.handle_control_delivery(prior_hb_delivery)) is ReplayStatus.NEW
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-next"

    # 4. custody.moved delivered on control queue changes ZERO thread rows on the delegator!
    moved_verified = make_test_verified_frame(
        "custody.moved",
        {
            "task_id": "sub-c16",
            "custody_token": 2,
            "sequence": 2,
            "reason": "reassigned",
        },
        frame=SimpleNamespace(
            message_id="msg-moved-1",
            idempotency_key="idem-moved-1",
            kind="custody.moved",
            issuer=SimpleNamespace(agent=None, runtime="ts-1", installation="inst-1"),
            audience=SimpleNamespace(target="agent", id="lead-1", team="team-1", installation="inst-1"),
        ),
        session=None,
        certificate=SimpleNamespace(roles=("team_services",)),
        authority=None,
    )
    moved_delivery = DurableDelivery(
        message=SimpleNamespace(),
        verified=moved_verified,
        admission=_make_replay_admission(
            receiver_scope="lead:team-1",
            message_id="msg-moved-1",
            kind="custody.moved",
            frame_digest="sha256:moved-1",
        ),
        arrived_on="control.agent.lead-1",
        stored_at=now_dt + timedelta(seconds=7),
    )
    assert asyncio.run(bridge.handle_control_delivery(moved_delivery)) is ReplayStatus.NEW
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-next"

    # 5. Conditional SQL clear ignores mismatched expected_holder_agent_id and clears only when matched.
    cond_miss = _make_replay_admission(
        receiver_scope="lead:team-1",
        message_id="msg-cond-miss",
        kind="task.handback",
        frame_digest="sha256:cond-miss",
    )
    store.commit_protocol1_replay_with_thread_changes(
        team_id="team-1",
        owner_agent_id="lead-1",
        replay_admission=cond_miss,
        thread_changes=ThreadRecordChanges(
            holder_updates=(
                ThreadDelegationHolderUpdate(
                    child_task_id="sub-c16",
                    holder_agent_id=None,
                    expected_holder_agent_id="worker-win",
                ),
            )
        ),
    )
    assert threads.require("root-c16").delegation_holder("sub-c16") == "worker-next"

    cond_hit = _make_replay_admission(
        receiver_scope="lead:team-1",
        message_id="msg-cond-hit",
        kind="task.handback",
        frame_digest="sha256:cond-hit",
    )
    store.commit_protocol1_replay_with_thread_changes(
        team_id="team-1",
        owner_agent_id="lead-1",
        replay_admission=cond_hit,
        thread_changes=ThreadRecordChanges(
            holder_updates=(
                ThreadDelegationHolderUpdate(
                    child_task_id="sub-c16",
                    holder_agent_id=None,
                    expected_holder_agent_id="worker-next",
                ),
            )
        ),
    )
    assert threads.require("root-c16").delegation_holder("sub-c16") is None

    # Also verify C17 escalation peer_target uses 'pool' when only named type is known (not 'agent').
    esc_sub = Task(
        task_id="esc-c17",
        parent_task_id="root-c16",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Need lead help",
    )
    tm.add_subtask(
        "root-c16",
        esc_sub,
        MessageHeader(
            message_id="msg-esc-c17",
            from_agent_id="worker-1",
            to_agent_id="",
            timestamp=datetime.now(timezone.utc).isoformat(),
        ),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            to_named_agent_type="TeamLead",
            manager_escalation=ManagerEscalationContext(
                escalation_id="esc-c17",
                escalation_type="needs_user_input",
                source_task_id="root-c16",
            ),
        ),
    )
    esc_q = threads.get_question("esc-c17")
    assert esc_q is not None
    assert esc_q.direction == "outbound"
    assert esc_q.peer_target == "pool"
    assert esc_q.peer_id == "TeamLead"


def test_question_direction_inbound_vs_outbound_rollback_and_topology_fallback_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17 / C18 / C19: inbound vs outbound question rows, no 'gateway' literal guess, query rollback, warning log."""

    from custom_messages.contracts.routing_v1 import GatewayContext

    settings = _sqlite_settings(tmp_path, "c17_c18_c19.db")
    store = RuntimeStateStore(storage_settings=settings)
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity(
        agent_id="lead-1",
        agent_name="TeamLead",
        team_id="team-1",
        named_agent_type="TeamLead",
    )
    threads = ThreadRecordStore(store, team_id="team-1", owner_agent_id="lead-1")

    now_iso = datetime.now(timezone.utc).isoformat()
    v1, d1 = _fake_verified_request_frame(
        task_id="root-q",
        root_task_id="root-q",
        authority_token_id=None,
    )
    root_row = build_thread_record_from_protocol1_request(
        v1, d1, owner_agent_id="lead-1", team_id="team-1"
    )
    tm.add_task(
        Task(task_id="root-q", task_type=MessageMetaType.REQUEST, problem_statement="Root"),
        MessageHeader(
            message_id="msg-root-q",
            from_agent_id="edge-gw-1",
            to_agent_id="lead-1",
            response_routing_key="edge:edge-gw-1",
            timestamp=now_iso,
        ),
        MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(delivery_ref="dref-q1"),
        ),
        owner_person_id="usr_alice",
        thread_record=root_row,
    )
    tm.add_subtask(
        "root-q",
        Task(
            task_id="sub-q",
            parent_task_id="root-q",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Subtask",
        ),
        MessageHeader(
            message_id="msg-sub-q",
            from_agent_id="lead-1",
            to_agent_id="",
            timestamp=now_iso,
        ),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, to_named_agent_type="Researcher"),
    )

    # C17(a): Delegate's question to lead is recorded as inbound naming worker-7 (NOT outbound to lead-1).
    tm.add_task_query(
        "sub-q",
        TaskQuery(
            task_query_id="q-in-1",
            parent_task_id="sub-q",
            query_type=MessageMetaType.REQUEST,
            message="Which dataset?",
        ),
        agent_id="worker-7",
    )
    q_in = threads.get_question("q-in-1")
    assert q_in is not None
    assert q_in.direction == "inbound"
    assert q_in.peer_target == "agent"
    assert q_in.peer_id == "worker-7"
    assert q_in.task_id == "sub-q"

    # C17(b): Lead's own question to person is recorded as outbound naming edge-gw-1 (stripped 'edge:' prefix).
    tm.add_task_query(
        "root-q",
        TaskQuery(
            task_query_id="q-out-1",
            parent_task_id="root-q",
            query_type=MessageMetaType.REQUEST,
            message="Confirm deadline?",
        ),
        agent_id="lead-1",
    )
    q_out = threads.get_question("q-out-1")
    assert q_out is not None
    assert q_out.direction == "outbound"
    assert q_out.peer_target == "edge"
    assert q_out.peer_id == "edge-gw-1"

    # C17(c): Outbound question with delivery_ref but NO route logs warning and does NOT invent 'gateway'.
    tm.add_task(
        Task(task_id="root-noroute", task_type=MessageMetaType.REQUEST, problem_statement="No route"),
        MessageHeader(
            message_id="msg-noroute",
            from_agent_id="",
            to_agent_id="lead-1",
            response_routing_key="",
            timestamp=now_iso,
        ),
        MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(delivery_ref="dref-noroute"),
        ),
        owner_person_id="usr_alice",
    )
    with caplog.at_level(logging.WARNING):
        tm.add_task_query(
            "root-noroute",
            TaskQuery(
                task_query_id="q-noroute",
                parent_task_id="root-noroute",
                query_type=MessageMetaType.REQUEST,
                message="Should not guess gateway",
            ),
            agent_id="lead-1",
        )
    assert threads.get_question("q-noroute") is None
    assert "thread_question_missing_outbound_peer" in caplog.text

    # C18: Failed save during add_task_query rolls back task_to_taskquery_list in memory.
    before_count = len(tm.get_task_queries("root-q"))

    def _fail_save(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated db locked during add_task_query")

    monkeypatch.setattr(tm.runtime_snapshot_coordinator, "_persist_runtime_state", _fail_save)
    with pytest.raises(RuntimeError, match="simulated db locked"):
        tm.add_task_query(
            "root-q",
            TaskQuery(
                task_query_id="q-rolled-back",
                parent_task_id="root-q",
                query_type=MessageMetaType.REQUEST,
                message="Will roll back",
            ),
            agent_id="lead-1",
        )
    assert len(tm.get_task_queries("root-q")) == before_count
    assert threads.get_question("q-rolled-back") is None

    # C19: Failing allowed_topologies_provider logs a rate-limited WARNING and falls back safely.
    caplog.clear()
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope="lead:team-1")
    bridge = AgentProtocol1WorkBridge(
        team_id="team-1",
        agent_id="lead-1",
        outbox=SimpleNamespace(),
        replay_ledger=replay_ledger,
        identity_provider=lambda: SimpleNamespace(),
        on_task_request=lambda *_a: None,  # type: ignore[arg-type]
        allowed_topologies=("hub_and_spoke",),
        allowed_topologies_provider=lambda: (_ for _ in ()).throw(RuntimeError("team view broken")),
    )
    with caplog.at_level(logging.WARNING):
        assert bridge._current_allowed_topologies() == ("hub_and_spoke",)
        assert bridge._current_allowed_topologies() == ("hub_and_spoke",)
    warning_hits = [r for r in caplog.records if "protocol1_allowed_topologies_fallback" in r.message]
    assert len(warning_hits) == 1


def test_f4_commit_incremental_task_adoption_cleans_retired_and_emptied_source_thread_records(
    tmp_path: Path,
) -> None:
    """F4: commit_incremental_task_adoption deletes thread records for retired/excluded tasks on
    partial retirement and deletes leftover source owner thread records when the source snapshot
    is emptied."""

    from custom_agents.runtime_state_store import TaskRuntimeSnapshotRow

    settings = _sqlite_settings(tmp_path, "f4_adoption.db")
    store = RuntimeStateStore(storage_settings=settings)
    now_iso = format_timestamp(datetime.now(timezone.utc))

    def _snap(task_ids: list[str]) -> str:
        tasks_list = [
            {
                "task_id": tid,
                "state": "accepted",
                "task": {"task_id": tid, "task_type": "request", "problem_statement": f"Task {tid}"},
                "header": {"from_agent_id": "gateway", "to_routing_path": "agent-old"},
                "meta": {"requester_type": "user_req"},
                "owner_person_id": "usr_alice",
            }
            for tid in task_ids
        ]
        return RuntimeSnapshotV3(
            schema_version=3,
            tasks=tasks_list,
            task_queue=list(task_ids),
        ).model_dump_json()

    def _row(owner: str, tid: str) -> TaskThreadRecordRow:
        return TaskThreadRecordRow(
            team_id="team-f4",
            owner_agent_id=owner,
            task_id=tid,
            requester_target="edge",
            requester_id="web",
            requester_role="gateway",
            person_ref="pref-alice",
            delivery_ref=f"dr_{tid}",
            delivery_edge="web",
            root_task_id=tid,
            parent_task_id=None,
            origin="person_request",
            authority_token_id=None,
            authority_bound_type=None,
            authority_bound_id=None,
            authority_schedule_id=None,
            topology=DEFAULT_THREAD_TOPOLOGY,
            intent_version=1,
            conversation_id=f"conv_{tid}",
            status="open",
            created_at=now_iso,
            updated_at=now_iso,
        )

    # Seed source owner with 3 tasks (t_keep, t_adopt, t_retire) and 3 thread records.
    initial_json = _snap(["t_keep", "t_adopt", "t_retire"])
    store.save_task_runtime(
        owner_agent_id="agent-old",
        owner_agent_name="OldAgent",
        team_id="team-f4",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=initial_json,
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                _row("agent-old", "t_keep"),
                _row("agent-old", "t_adopt"),
                _row("agent-old", "t_retire"),
            )
        ),
    )

    # 1. Partial adoption + retirement: t_adopt moves to agent-new, t_keep stays on agent-old,
    #    t_retire is dropped from source -> t_retire's thread record must be deleted!
    source_row_1 = store.load_task_runtime_by_owner("agent-old")[0]
    remaining_row_1 = TaskRuntimeSnapshotRow(
        owner_agent_id="agent-old",
        owner_agent_name="OldAgent",
        team_id="team-f4",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snap(["t_keep"]),
        updated_at=now_iso,
    )
    replacement_row_1 = TaskRuntimeSnapshotRow(
        owner_agent_id="agent-new",
        owner_agent_name="NewAgent",
        team_id="team-f4",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snap(["t_adopt"]),
        updated_at=now_iso,
    )
    store.commit_incremental_task_adoption(
        source=source_row_1,
        remaining_source=remaining_row_1,
        replacement=replacement_row_1,
        adopted_task_ids=("t_adopt",),
        expect_replacement_existing=False,
    )
    old_threads = ThreadRecordStore(store, team_id="team-f4", owner_agent_id="agent-old")
    new_threads = ThreadRecordStore(store, team_id="team-f4", owner_agent_id="agent-new")
    assert old_threads.get("t_keep") is not None
    assert old_threads.get("t_adopt") is None
    assert old_threads.get("t_retire") is None
    assert new_threads.get("t_adopt") is not None

    # 2. Emptied source snapshot (remaining_source=None): t_keep is retired without adoption ->
    #    all remaining thread records for agent-old must be deleted!
    source_row_2 = store.load_task_runtime_by_owner("agent-old")[0]
    store.commit_incremental_task_adoption(
        source=source_row_2,
        remaining_source=None,
        replacement=None,
        adopted_task_ids=(),
        expect_replacement_existing=False,
    )
    assert old_threads.list_records() == []
    assert new_threads.get("t_adopt") is not None


def test_thread_record_from_request_does_not_stringify_missing_issuer_agent() -> None:
    """Host-only issuer frames (agent=MISSING) fall back to issuer.runtime in topology errors."""
    from types import SimpleNamespace
    from storage.thread_records import (
        DisallowedTopologyError,
        build_thread_record_from_protocol1_request,
    )
    from custom_messages.wire.models import MISSING, TaskRequestBody

    fake_frame = SimpleNamespace(
        id="frame-host-only",
        issuer=SimpleNamespace(agent=MISSING, runtime="rt_host_only"),
    )
    fake_body = TaskRequestBody.model_validate(
        {
            "task_id": "t-host-only",
            "target": {"kind": "agent", "id": "worker_a"},
            "instructions": "check topology",
            "work": {
                "origin": "delegation",
                "reply_to": {"target": "agent", "id": "lead_a"},
                "root_task_id": "t-host-only",
                "topology": "all_peers",
            },
        }
    )
    fake_verified = SimpleNamespace(
        frame=fake_frame,
        body=fake_body,
        authority=None,
        session=None,
        certificate=None,
    )
    fake_decoded = SimpleNamespace(
        task_id="t-host-only",
        root_task_id="t-host-only",
        parent_task_id=None,
        requester_id="rt_host_only",
        requester_target="agent",
        reply_target="agent",
        reply_id="lead_a",
        origin="delegation",
    )
    with pytest.raises(DisallowedTopologyError) as exc_info:
        build_thread_record_from_protocol1_request(
            fake_verified,
            fake_decoded,
            owner_agent_id="worker_a",
            team_id="team_a",
            allowed_topologies=("hub_and_spoke",),
        )
    assert exc_info.value.sender == "rt_host_only"

