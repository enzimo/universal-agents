"""Phase 4 Step 2 (Checkpoint 1): Durable thread records and allowed_topologies config/team_view sync (A1, A2, C01, C09)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from assistant_gateway.config import _INSTANCE_CONFIG_COMMENTS, GatewayInstanceConfig
from config_loader import resolve_agent_type_settings
from custom_agents.runtime_setting_registry import OPERATOR_ONLY_RUNTIME_SETTINGS
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    LINK_STATUS_CLOSED,
    LINK_STATUS_OPEN,
    THREAD_STATUS_OPEN,
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
    ThreadRecordStore,
    build_thread_record_from_protocol1_request,
    verified_sender_role_from_frame,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from default_values import AGENT_DEFAULTS
from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.runtime_state_repository import (
    PostgresRuntimeStateRepository,
    SqliteRuntimeStateRepository,
    TaskRuntimeSnapshotRow,
)
from storage.sql_dialect import POSTGRES
from storage.thread_record_sql import (
    ensure_thread_record_schema,
    transfer_thread_records_on_conn,
    upsert_thread_delegation_on_conn,
    upsert_thread_question_on_conn,
    upsert_thread_record_on_conn,
)
from team_services.team_view import TeamViewWriter, team_view_topologies_key
from team_transfer.sections import SECTION_UPGRADES
from team_transfer.settings import SettingsSection


def _snapshot_json(*task_ids: str) -> str:
    tasks = [
        TaskSnapshotRecord(
            task_id=tid,
            task=Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"Do {tid}"),
            header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", response_routing_key="edge:web"),
            meta=MessageMeta(),
            state=ProgressState.IN_PROGRESS,
            owner_person_id=None,
        )
        for tid in task_ids
    ]
    return RuntimeSnapshotV3(
        schema_version=3,
        tasks=tasks,
        task_queue=list(task_ids),
    ).model_dump_json()


def _fake_verified_request(
    *,
    task_id: str = "task_1",
    root_task_id: str = "task_1",
    parent_task_id: str | None = None,
    origin: str = "person_request",
    reply_target: str = "edge",
    reply_id: str = "web",
    delivery_ref: str | None = "dref_alice_1",
    person_ref: str | None = "p-alice1234567890",
    schedule_id: str | None = None,
    topology: str = "hub_and_spoke",
    intent_version: int = 0,
    cert_roles: tuple[str, ...] = ("gateway",),
    session_role: str | None = None,
    issuer_agent: str | None = None,
    issuer_runtime: str = "gateway-1",
) -> tuple[Any, Any]:
    session = (
        SimpleNamespace(agent=issuer_agent or "agent_1", agent_role=session_role)
        if session_role is not None
        else None
    )
    authority = (
        SimpleNamespace(
            token=SimpleNamespace(
                token_id="tok_abc",
                person=person_ref,
                bound_to=SimpleNamespace(type="root_task", id=root_task_id),
                schedule_id=schedule_id,
            )
        )
        if person_ref or schedule_id
        else None
    )
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            issuer=SimpleNamespace(runtime=issuer_runtime, agent=issuer_agent),
        ),
        certificate=SimpleNamespace(roles=cert_roles),
        session=session,
        authority=authority,
        raw={
            "body": {
                "task_id": task_id,
                "work": {
                    "origin": origin,
                    "reply_to": {"target": reply_target, "id": reply_id},
                    "root_task_id": root_task_id,
                    "parent_task_id": parent_task_id,
                    "delivery_ref": delivery_ref,
                    "topology": topology,
                    "intent": {"version": intent_version, "text": "Current intent"},
                },
            }
        },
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
        conversation_id="conv_1",
    )
    return verified, decoded


def test_sqlite_thread_record_uses_synchronous_full_and_persists_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import storage.sqlite_connection as sqlite_conn_mod

    # conftest sets SQLITE_SYNCHRONOUS="NORMAL" for test speed; restore product FULL +
    # agent deferred-flush mode to prove _connect_durable() always commits synchronous=FULL (2).
    monkeypatch.setattr(sqlite_conn_mod, "SQLITE_SYNCHRONOUS", "FULL")
    monkeypatch.setattr(sqlite_conn_mod, "_FLUSHES_DEFERRED", True)

    db_path = str(tmp_path / "runtime.db")
    repo = SqliteRuntimeStateRepository(db_path)

    with repo._connect_durable() as conn:
        sync_mode = conn.execute("PRAGMA synchronous").fetchone()[0]
    assert sync_mode == 2
    with repo._connect() as conn:
        normal_mode = conn.execute("PRAGMA synchronous").fetchone()[0]
    assert normal_mode == 1

    store = RuntimeStateStore(db_path=db_path)
    threads = ThreadRecordStore(store, team_id="team_alpha", owner_agent_id="lead_1")
    verified, decoded = _fake_verified_request(
        task_id="task_root_1",
        root_task_id="task_root_1",
        delivery_ref="dref_alice_99",
        person_ref="p-alice0001",
        intent_version=2,
    )
    row = build_thread_record_from_protocol1_request(
        verified,
        decoded,
        owner_agent_id="lead_1",
        team_id="team_alpha",
    )
    threads.record_admission(row)

    # Reopen completely fresh RuntimeStateStore simulating process restart.
    reopened_store = RuntimeStateStore(db_path=db_path)
    reopened_threads = ThreadRecordStore(reopened_store, team_id="team_alpha", owner_agent_id="lead_1")
    loaded = reopened_threads.require("task_root_1")
    assert loaded.requester_target == "edge"
    assert loaded.requester_id == "web"
    assert loaded.requester_role == "gateway"
    assert loaded.person_ref == "p-alice0001"
    assert loaded.delivery_ref == "dref_alice_99"
    assert loaded.delivery_edge == "web"
    assert loaded.root_task_id == "task_root_1"
    assert loaded.parent_task_id is None
    assert loaded.origin == "person_request"
    assert loaded.row.authority_token_id == "tok_abc"
    assert loaded.row.authority_bound_type == "root_task"
    assert loaded.row.authority_bound_id == "task_root_1"
    assert loaded.topology == "hub_and_spoke"
    assert loaded.intent_version == 2
    assert loaded.status == THREAD_STATUS_OPEN

    # Deterministic non-named routes resolve directly from the persisted record.
    assert loaded.requester_route().target == "edge"
    assert loaded.requester_route().target_id == "web"
    assert loaded.requester_route().delivery_ref == "dref_alice_99"
    assert loaded.person_route().target == "edge"
    assert loaded.person_route().target_id == "web"
    assert loaded.person_route().delivery_ref == "dref_alice_99"

    # Topology is immutable once persisted for a task.
    mutated = TaskThreadRecordRow(**{**loaded.row.__dict__, "topology": "all_peers"})
    reopened_threads.record_admission(mutated)
    after_reupsert = reopened_threads.require("task_root_1")
    assert after_reupsert.topology == "hub_and_spoke"


def test_verified_sender_role_uses_session_role_not_dual_host_certificate() -> None:
    # Lead host holds both lead_host and worker_host roles and runs threaded workers.
    worker_frame, _ = _fake_verified_request(
        cert_roles=("lead_host", "worker_host"),
        session_role="worker",
        issuer_agent="worker_threaded_1",
        issuer_runtime="lead-host",
    )
    lead_frame, _ = _fake_verified_request(
        cert_roles=("lead_host", "worker_host"),
        session_role="lead",
        issuer_agent="lead_1",
        issuer_runtime="lead-host",
    )
    assert verified_sender_role_from_frame(worker_frame) == "worker"
    assert verified_sender_role_from_frame(lead_frame) == "lead"


def test_atomic_admission_delegation_question_custody_holder_and_archive_cleanup(tmp_path: Path) -> None:
    db_path = str(tmp_path / "atomic.db")
    store = RuntimeStateStore(db_path=db_path)
    threads = ThreadRecordStore(store, team_id="team_alpha", owner_agent_id="lead_1")

    verified, decoded = _fake_verified_request(task_id="task_1", root_task_id="task_1")
    thread_row = build_thread_record_from_protocol1_request(
        verified, decoded, owner_agent_id="lead_1", team_id="team_alpha"
    )
    now_dt = datetime.now(timezone.utc)
    admission = ReplayAdmission(
        receiver_scope="agent:team_alpha:lead_1",
        installation="inst_1",
        runtime="gateway-1",
        membership_epoch=1,
        message_id="msg_1",
        kind="task.request",
        frame_digest="digest_1",
        idempotency_key="idem_task_1",
        admitted_at_utc=now_dt,
        keep_until_utc=now_dt + timedelta(days=30),
    )
    status = store.admit_protocol1_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        team_id="team_alpha",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task_1"),
        expect_existing=False,
        replay_admission=admission,
        thread_record=thread_row,
    )
    assert status is ReplayStatus.NEW
    assert threads.require("task_1").task_id == "task_1"

    # Duplicate replay does not re-apply or alter stored thread record.
    dup = store.admit_protocol1_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        team_id="team_alpha",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task_1"),
        expect_existing=True,
        replay_admission=admission,
        thread_record=TaskThreadRecordRow(**{**thread_row.__dict__, "requester_id": "forged_edge"}),
    )
    assert dup is ReplayStatus.DUPLICATE
    assert threads.require("task_1").requester_id == "web"

    # Open delegation committed atomically with runtime snapshot before publish (C01).
    delegation_row = threads.build_delegation_row(
        parent_task_id="task_1",
        child_task_id="sub_1",
        target_kind="pool",
        target_id="Researcher",
    )
    question_row = threads.build_question_row(
        task_id="task_1",
        question_id="q_1",
        direction="outbound",
        peer_target="edge",
        peer_id="web",
    )
    store.save_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        team_id="team_alpha",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task_1"),
        expect_existing=True,
        thread_delegation=delegation_row,
        thread_question=question_row,
    )

    # O(1) indexed lookups by child_task_id and question_id.
    found_del = threads.get_delegation_by_child("sub_1")
    assert found_del is not None
    assert found_del.parent_task_id == "task_1"
    assert found_del.holder_agent_id is None
    assert found_del.status == LINK_STATUS_OPEN

    found_q = threads.get_question("q_1")
    assert found_q is not None
    assert found_q.task_id == "task_1"
    assert found_q.status == LINK_STATUS_OPEN

    # Custody claim / custody.confirmed / custody.moved updates holder deterministically (C01).
    assert threads.update_delegation_holder("sub_1", "worker_1") is True
    assert threads.require("task_1").delegation_holder("sub_1") == "worker_1"
    assert threads.update_delegation_holder("sub_1", "worker_2") is True
    assert threads.require("task_1").delegation_holder("sub_1") == "worker_2"

    # Closing delegation and question updates status.
    assert threads.close_delegation("sub_1") is True
    assert threads.close_question("q_1") is True
    assert threads.get_delegation_by_child("sub_1").status == LINK_STATUS_CLOSED  # type: ignore[union-attr]
    assert threads.get_question("q_1").status == LINK_STATUS_CLOSED  # type: ignore[union-attr]
    assert threads.require("task_1").open_delegations == ()
    assert threads.require("task_1").open_questions == ()

    # Archival cleanup removes thread record and child delegation/question rows (C01).
    store.save_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        team_id="team_alpha",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json(),
        expect_existing=True,
        delete_thread_task_id="task_1",
    )
    assert threads.get("task_1") is None
    assert threads.get_delegation_by_child("sub_1") is None
    assert threads.get_question("q_1") is None


def test_crash_before_delegation_commit_rolls_back_snapshot_and_delegation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated crash inside save_task_runtime leaves neither snapshot nor delegation partially written (C01)."""

    db_path = str(tmp_path / "crash.db")
    store = RuntimeStateStore(db_path=db_path)
    threads = ThreadRecordStore(store, team_id="team_alpha", owner_agent_id="lead_1")

    verified, decoded = _fake_verified_request(task_id="task_crash", root_task_id="task_crash")
    threads.record_admission(
        build_thread_record_from_protocol1_request(
            verified, decoded, owner_agent_id="lead_1", team_id="team_alpha"
        )
    )
    store.save_task_runtime(
        owner_agent_id="lead_1",
        owner_agent_name="TeamLead",
        team_id="team_alpha",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task_crash"),
        expect_existing=True if store.load_task_runtime_by_owner("lead_1") else False,
    )

    delegation = threads.build_delegation_row(
        parent_task_id="task_crash",
        child_task_id="sub_crash",
        target_kind="pool",
        target_id="Coder",
    )

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated disk crash before commit")

    monkeypatch.setattr("storage.runtime_state_repository.upsert_thread_delegation_on_conn", _boom)
    with pytest.raises(RuntimeError, match="simulated disk crash"):
        store.save_task_runtime(
            owner_agent_id="lead_1",
            owner_agent_name="TeamLead",
            team_id="team_alpha",
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=_snapshot_json("task_crash", "sub_crash"),
            expect_existing=True,
            thread_delegation=delegation,
        )

    # Neither the new snapshot task nor the delegation row committed.
    reopened = RuntimeStateStore(db_path=db_path)
    assert ThreadRecordStore(reopened, team_id="team_alpha", owner_agent_id="lead_1").get_delegation_by_child("sub_crash") is None
    loaded_rows = reopened.load_task_runtime_by_owner("lead_1")
    assert '"sub_crash"' not in loaded_rows[0].runtime_state_json


def test_recovery_and_incremental_adoption_transfer_thread_records_atomically(tmp_path: Path) -> None:
    db_path = str(tmp_path / "recovery.db")
    store = RuntimeStateStore(db_path=db_path)
    old_threads = ThreadRecordStore(store, team_id="team_alpha", owner_agent_id="lead_old")
    new_threads = ThreadRecordStore(store, team_id="team_alpha", owner_agent_id="lead_new")

    for tid in ("task_a", "task_b"):
        verified, decoded = _fake_verified_request(task_id=tid, root_task_id=tid)
        old_threads.record_admission(
            build_thread_record_from_protocol1_request(
                verified, decoded, owner_agent_id="lead_old", team_id="team_alpha"
            )
        )
    old_threads.record_open_delegation(
        parent_task_id="task_a", child_task_id="sub_a", target_kind="agent", target_id="worker_1"
    )
    old_threads.record_open_question(
        task_id="task_a", question_id="q_a", direction="outbound", peer_target="edge", peer_id="web"
    )
    old_threads.record_open_delegation(
        parent_task_id="task_b", child_task_id="sub_b", target_kind="agent", target_id="worker_2"
    )

    store.save_task_runtime(
        owner_agent_id="lead_old",
        owner_agent_name="TeamLead",
        team_id="team_alpha",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=_snapshot_json("task_a", "task_b"),
        expect_existing=False,
    )
    source_row = store.load_task_runtime_by_owner("lead_old")[0]

    # 1. Incremental adoption of task_a only transfers task_a + its delegation/question, leaving task_b on lead_old.
    store.commit_incremental_task_adoption(
        source=source_row,
        remaining_source=TaskRuntimeSnapshotRow(
            owner_agent_id="lead_old",
            owner_agent_name="TeamLead",
            team_id="team_alpha",
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=_snapshot_json("task_b"),
            updated_at=source_row.updated_at,
        ),
        replacement=TaskRuntimeSnapshotRow(
            owner_agent_id="lead_new",
            owner_agent_name="TeamLead",
            team_id="team_alpha",
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=_snapshot_json("task_a"),
            updated_at=source_row.updated_at,
        ),
        adopted_task_ids=("task_a",),
        expect_replacement_existing=False,
    )
    assert new_threads.require("task_a").delegation_holder("sub_a") == "worker_1"
    assert new_threads.get_question("q_a") is not None
    assert old_threads.get("task_a") is None
    assert old_threads.require("task_b").delegation_holder("sub_b") == "worker_2"

    # 2. Full recovery transfers remaining task_b to lead_final.
    remaining_row = store.load_task_runtime_by_owner("lead_old")[0]
    store.commit_task_runtime_recovery(
        sources=(remaining_row,),
        replacement=TaskRuntimeSnapshotRow(
            owner_agent_id="lead_final",
            owner_agent_name="TeamLead",
            team_id="team_alpha",
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=_snapshot_json("task_b"),
            updated_at=remaining_row.updated_at,
        ),
    )
    final_threads = ThreadRecordStore(store, team_id="team_alpha", owner_agent_id="lead_final")
    assert final_threads.require("task_b").delegation_holder("sub_b") == "worker_2"
    assert old_threads.get("task_b") is None


def test_postgres_dialect_sql_uses_percent_s_and_standard_conflict_clauses() -> None:
    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        rowcount = 1

        def fetchone(self) -> None:
            return None

        def fetchall(self) -> list[Any]:
            return []

    class _FakePGConn:
        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            executed.append((sql, params))
            return _FakeCursor()

    conn = _FakePGConn()
    ensure_thread_record_schema(conn)
    now = datetime.now(timezone.utc).isoformat()
    upsert_thread_record_on_conn(
        conn,
        POSTGRES,
        TaskThreadRecordRow(
            team_id="team_pg",
            owner_agent_id="lead_pg",
            task_id="t1",
            requester_target="edge",
            requester_id="web",
            requester_role="gateway",
            person_ref="p-1",
            delivery_ref="dref-1",
            delivery_edge="web",
            root_task_id="t1",
            parent_task_id=None,
            origin="person_request",
            authority_token_id="tok1",
            authority_bound_type="root_task",
            authority_bound_id="t1",
            authority_schedule_id=None,
            topology="hub_and_spoke",
            intent_version=0,
            conversation_id="c1",
            status=THREAD_STATUS_OPEN,
            created_at=now,
            updated_at=now,
        ),
    )
    upsert_thread_delegation_on_conn(
        conn,
        POSTGRES,
        TaskThreadDelegationRow(
            team_id="team_pg",
            owner_agent_id="lead_pg",
            child_task_id="sub1",
            parent_task_id="t1",
            target_kind="pool",
            target_id="Coder",
            holder_agent_id=None,
            status=LINK_STATUS_OPEN,
            opened_at=now,
            updated_at=now,
        ),
    )
    upsert_thread_question_on_conn(
        conn,
        POSTGRES,
        TaskThreadQuestionRow(
            team_id="team_pg",
            owner_agent_id="lead_pg",
            question_id="q1",
            task_id="t1",
            direction="outbound",
            peer_target="edge",
            peer_id="web",
            status=LINK_STATUS_OPEN,
            opened_at=now,
            updated_at=now,
        ),
    )
    transfer_thread_records_on_conn(
        conn,
        POSTGRES,
        sources=("lead_pg",),
        replacement_agent_id="lead_pg_2",
        team_id="team_pg",
        task_ids=("t1",),
    )

    # Every parameterized Postgres statement uses %s and never '?' or SQLite-only PRAGMAs.
    parameterized = [(sql, params) for sql, params in executed if params is not None]
    assert parameterized
    for sql, _params in parameterized:
        assert "%s" in sql
        assert "?" not in sql
        assert "PRAGMA" not in sql.upper()
    assert PostgresRuntimeStateRepository._dialect is POSTGRES


def test_allowed_topologies_config_validation_projection_and_operator_only(tmp_path: Path) -> None:
    assert AGENT_DEFAULTS.allowed_topologies.value == ("hub_and_spoke",)
    assert "agent.allowed_topologies" in OPERATOR_ONLY_RUNTIME_SETTINGS
    assert "agent.allowed_topologies" in _INSTANCE_CONFIG_COMMENTS

    defaults = AgentRuntimeDefaultsSettings()
    assert defaults.allowed_topologies == ["hub_and_spoke"]

    deduped = AgentRuntimeDefaultsSettings(
        allowed_topologies=["hub_and_spoke", "same_type_peers", "hub_and_spoke"]
    )
    assert deduped.allowed_topologies == ["hub_and_spoke", "same_type_peers"]

    with pytest.raises(ValueError, match="unknown topology"):
        AgentRuntimeDefaultsSettings(allowed_topologies=["hub_and_spoke", "mesh_magic"])

    with pytest.raises(ValueError, match="must include 'hub_and_spoke'"):
        AgentRuntimeDefaultsSettings(allowed_topologies=["same_type_peers"])

    with pytest.raises(ValueError, match="1..4"):
        AgentRuntimeDefaultsSettings(allowed_topologies=[])

    # Per-agent-type overrides must be refused in both instance_config and config_loader.
    with pytest.raises(ValueError, match="allowed_topologies is a team-wide setting"):
        AgentRuntimeOverrideSettings.model_validate({"allowed_topologies": ["hub_and_spoke"]})

    with pytest.raises(ValueError, match="allowed_topologies is a team-wide setting"):
        resolve_agent_type_settings(
            SimpleNamespace(
                to_dict=lambda: {
                    "agent": {},
                    "agent_types": {"Coder": {"agent": {"allowed_topologies": ["hub_and_spoke"]}}},
                }
            ),
            "Coder",
        )

    projected = resolve_agent_type_settings(
        SimpleNamespace(
            to_dict=lambda: {"agent": {"allowed_topologies": ["hub_and_spoke", "all_peers"]}}
        ),
        "TeamArchitect",
    )
    assert projected["allowed_topologies"] == ["hub_and_spoke", "all_peers"]

    cfg = GatewayInstanceConfig.create(
        instance_name="test-team",
        instance_root=str(tmp_path / "inst"),
        team_id="team_topo",
        timezone="UTC",
    )
    assert cfg.agent.allowed_topologies == ["hub_and_spoke"]


def test_settings_section_v26_upgrades_v25_exports_and_preserves_allowed_topologies() -> None:
    assert SettingsSection.schema_version == 26
    upgrade_fn = SECTION_UPGRADES.get((SettingsSection.name, 25, 26))
    assert upgrade_fn is not None

    v25_records = [
        {"path": ("agent", "blob_retention_days"), "value": 14},
    ]
    upgraded = upgrade_fn(v25_records)
    assert upgraded == v25_records

    # Default takes ['hub_and_spoke'] when omitted from v25 export.
    rebuilt_default = AgentRuntimeDefaultsSettings()
    assert rebuilt_default.allowed_topologies == [DEFAULT_THREAD_TOPOLOGY]

    # Explicit v26 setting survives through upgrade function untouched.
    explicit = [{"path": ("agent", "allowed_topologies"), "value": ["hub_and_spoke", "same_type_peers"]}]
    assert upgrade_fn(explicit) == explicit


def test_team_view_writer_publishes_configured_allowed_topologies() -> None:
    written: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeRecords:
        async def raw(self, _record_type: str, _key: str) -> None:
            return None

        def signed(self, record_type: str, key: str, body: dict[str, Any], *, sequence: int, issued_at: Any) -> dict[str, Any]:
            return {"record": record_type, "key": key, "sequence": sequence, "body": dict(body)}

        async def put(self, record_type: str, key: str, document: dict[str, Any], **_kwargs: Any) -> int:
            written.append((record_type, key, dict(document["body"])))
            return 1

        async def list_keys(self, _record_type: str, _prefix: str) -> list[str]:
            return []

    writer = TeamViewWriter(
        team_id="team_topo",
        records_fn=lambda: _FakeRecords(),
        repository=MagicMock(),
        allowed_topologies=("hub_and_spoke", "same_type_peers"),
        default_topology="hub_and_spoke",
    )

    published = asyncio.run(writer.sync_topologies(force=True))
    assert published is True
    assert len(written) == 1
    record_type, key, body = written[0]
    assert record_type == "team_view"
    assert key == team_view_topologies_key("team_topo")
    assert body == {
        "entry": "topologies",
        "allowed": ["hub_and_spoke", "same_type_peers"],
        "default": "hub_and_spoke",
    }
