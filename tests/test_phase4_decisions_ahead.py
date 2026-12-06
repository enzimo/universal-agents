"""Deterministic tests for Phase 4 Step 4 (A3): ``decisions_ahead`` validation, persistence, and code-only execution."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any, Optional
import uuid

import pytest
from pydantic import ValidationError

from custom_agents.protocol1_control_work import (
    Protocol1ControlCoordinator,
    decode_ledger_fact,
)
from custom_agents.protocol1_delegation import build_delegated_task_request_body
from custom_agents.protocol1_work import dispatch_agent_protocol1_outbound
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.structured_llm_messages import (
    CompatibleWorkerTurnAction,
    DelegateTaskAction,
    FireworksModelTurnAction,
    ModelDelegateTaskAction,
    ModelTaskRequestPayload,
    ModelWorkerDelegateTaskAction,
    StructuredTaskPayload,
)
from custom_agents.turn_action_outbox_runtime import (
    _comms_message_from_turn_action,
    _validate_manager_mediated_worker_delegation,
)
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.frame import body_model
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import (
    TEAM_CUSTODY_TABLE,
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from team_services.custody import TeamCustodyService
from team_services.decisions_ahead import (
    DECISION_FORWARD_PROGRESS,
    DECISION_FORWARD_RESULT,
    DECISION_FORWARD_STEERING,
    DEFAULT_FORWARDED_RESULT_NOTE,
    DecisionAheadValidationError,
    normalize_model_decisions_ahead,
    parse_decisions_ahead,
    serialize_decisions_ahead,
    validate_decisions_ahead,
)
from tests.test_protocol1_trust_kernel import example_identity

INSTALL_EX = "install_example"
TEAM_EX = "team_example"


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _uuid7_like() -> str:
    raw = uuid.uuid4().hex
    return f"{raw[0:8]}-{raw[8:12]}-7{raw[13:16]}-a{raw[17:20]}-{raw[20:32]}"


def _fake_delivery(
    *,
    kind: str,
    body: dict[str, Any],
    cert_roles: tuple[str, ...],
    issuer_runtime: str = "rt_lead",
    issuer_agent: Optional[str] = "lead_1",
    agent_role: Optional[str] = "lead",
    audience_target: str = "team_services",
    audience_id: str = TEAM_EX,
    authority: Optional[dict[str, Any]] = None,
    causation_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> DurableDelivery:
    moment = now or datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    msg_id = _uuid7_like()
    session = (
        SimpleNamespace(agent_role=agent_role, agent_type="TeamArchitect" if agent_role == "lead" else "Worker")
        if agent_role is not None
        else None
    )
    frame = SimpleNamespace(
        message_id=msg_id,
        kind=kind,
        issuer=SimpleNamespace(runtime=issuer_runtime, agent=issuer_agent, session="sess_1" if issuer_agent else None),
        audience=SimpleNamespace(installation=INSTALL_EX, team=TEAM_EX, target=audience_target, id=audience_id),
        causation_id=causation_id,
        expires_at=None,
    )
    raw: dict[str, Any] = {"kind": kind, "message_id": msg_id, "body": body}
    if authority is not None:
        raw["authority"] = authority
    verified = SimpleNamespace(
        frame=frame,
        raw=raw,
        certificate=SimpleNamespace(roles=cert_roles, agent_types=("Worker",), connection_class="connected"),
        session=session,
        authority=None,
    )
    admission = ReplayAdmission(
        receiver_scope="team_services:work.team",
        installation=INSTALL_EX,
        runtime=issuer_runtime,
        membership_epoch=1,
        message_id=msg_id,
        kind=kind,
        frame_digest=f"digest:{msg_id}",
        idempotency_key=f"{kind}:{msg_id}",
        admitted_at_utc=moment,
        keep_until_utc=moment + timedelta(days=7),
    )
    return DurableDelivery(
        verified=verified,  # type: ignore[arg-type]
        admission=admission,
        message=SimpleNamespace(),
        stored_at=moment,
        arrived_on=f"ua.v1.{INSTALL_EX}.{TEAM_EX}.work.team",
    )


class _DummyTeamView:
    def __init__(self) -> None:
        self.startup_reconciled = True
        self.synced: list[Any] = []

    async def sync_record(self, record: Any, *, now: datetime) -> None:
        self.synced.append((record.task_id, record.state))

    async def reconcile_startup(self, *, now: datetime) -> None:
        self.startup_reconciled = True

    async def flush_dirty_and_expired(self, *, now: datetime) -> None:
        return None


# -- A3.1: Validation, persistence, and lead delegation support ----------------


def test_validate_decisions_ahead_rules_and_bounds() -> None:
    entries = validate_decisions_ahead(
        [
            {"decision_id": "d_res", "kind": DECISION_FORWARD_RESULT},
            {"decision_id": "d_prog", "kind": DECISION_FORWARD_PROGRESS},
            {"decision_id": "d_steer", "kind": DECISION_FORWARD_STEERING},
        ],
        sender_authorized=True,
    )
    assert [e.kind for e in entries] == [
        DECISION_FORWARD_RESULT,
        DECISION_FORWARD_PROGRESS,
        DECISION_FORWARD_STEERING,
    ]
    encoded = serialize_decisions_ahead(entries)
    assert encoded is not None
    assert parse_decisions_ahead(encoded) == entries

    # Bare strings are rejected on the wire unless allow_string_shorthand=True.
    with pytest.raises(DecisionAheadValidationError, match="object with decision_id and kind"):
        validate_decisions_ahead([DECISION_FORWARD_RESULT], sender_authorized=True)

    normalized = normalize_model_decisions_ahead([DECISION_FORWARD_RESULT, DECISION_FORWARD_PROGRESS])
    assert len(normalized) == 2
    assert normalized[0]["kind"] == DECISION_FORWARD_RESULT
    assert normalized[0]["decision_id"].startswith("da_")

    # Unauthorized sender rejected.
    with pytest.raises(DecisionAheadValidationError, match="team lead"):
        validate_decisions_ahead(
            [{"decision_id": "d1", "kind": DECISION_FORWARD_RESULT}],
            sender_authorized=False,
        )

    # Duplicate kind rejected.
    with pytest.raises(DecisionAheadValidationError, match="Duplicate decisions_ahead kind"):
        validate_decisions_ahead(
            [
                {"decision_id": "d1", "kind": DECISION_FORWARD_RESULT},
                {"decision_id": "d2", "kind": DECISION_FORWARD_RESULT},
            ],
            sender_authorized=True,
        )

    # Duplicate decision_id rejected.
    with pytest.raises(DecisionAheadValidationError, match="Duplicate decisions_ahead decision_id"):
        validate_decisions_ahead(
            [
                {"decision_id": "d1", "kind": DECISION_FORWARD_RESULT},
                {"decision_id": "d1", "kind": DECISION_FORWARD_PROGRESS},
            ],
            sender_authorized=True,
        )

    # Unknown kind rejected.
    with pytest.raises(DecisionAheadValidationError, match="Unsupported decisions_ahead kind"):
        validate_decisions_ahead(
            [{"decision_id": "d1", "kind": "launch_missiles"}],
            sender_authorized=True,
        )

    # Exceeding max 8 rejected.
    with pytest.raises(DecisionAheadValidationError, match="at most 8"):
        validate_decisions_ahead(
            [{"decision_id": f"d{i}", "kind": DECISION_FORWARD_RESULT} for i in range(9)],
            sender_authorized=True,
        )


def test_custody_repository_persists_decisions_ahead_and_migrates_old_sqlite(tmp_path: Path) -> None:
    settings = _sqlite_settings(tmp_path, "custody.db")
    repo = TeamCustodyRepository(settings)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    decisions_json = serialize_decisions_ahead(
        [
            {"decision_id": "d_res", "kind": DECISION_FORWARD_RESULT},
            {"decision_id": "d_steer", "kind": DECISION_FORWARD_STEERING},
        ]
    )
    status, rec, changed = repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id="sub_1",
            root_task_id="root_1",
            parent_task_id="root_1",
            request_id="req_1",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id="msg_1",
            authority_token=None,
            person_ref="person_1",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=now,
            decisions_ahead_json=decisions_json,
        )
    )
    assert status is ReplayStatus.NEW
    assert changed is True
    assert rec is not None
    assert rec.decisions_ahead == (
        {"decision_id": "d_res", "kind": DECISION_FORWARD_RESULT},
        {"decision_id": "d_steer", "kind": DECISION_FORWARD_STEERING},
    )

    # Simulate an older SQLite DB lacking the decisions_ahead_json column and confirm schema upgrade.
    old_db = tmp_path / "old_custody.db"
    old_settings = _sqlite_settings(tmp_path, "old_custody.db")
    TeamCustodyRepository(old_settings)
    with sqlite3.connect(old_db) as conn:
        cols = [row[1] for row in conn.execute(f"PRAGMA table_info({TEAM_CUSTODY_TABLE})").fetchall()]
        assert "decisions_ahead_json" in cols
        conn.execute(f"ALTER TABLE {TEAM_CUSTODY_TABLE} DROP COLUMN decisions_ahead_json")
        conn.commit()
    upgraded_repo = TeamCustodyRepository(old_settings)
    with sqlite3.connect(old_db) as conn:
        cols_after = [row[1] for row in conn.execute(f"PRAGMA table_info({TEAM_CUSTODY_TABLE})").fetchall()]
        assert "decisions_ahead_json" in cols_after
    assert upgraded_repo.get(TEAM_EX, "missing") is None


@pytest.mark.asyncio
async def test_custody_service_enforces_lead_only_and_validates_decisions_ahead(tmp_path: Path) -> None:
    repo = TeamCustodyRepository(_sqlite_settings(tmp_path, "svc.db"))
    view = _DummyTeamView()
    svc = TeamCustodyService(
        team_id=TEAM_EX,
        repository=repo,
        team_view=view,  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: INSTALL_EX,
    )

    # Lead delegation with valid decisions_ahead succeeds and persists all entries.
    lead_body = build_delegated_task_request_body(
        task_id="sub_lead_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Summarize the report.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
        decisions_ahead=[
            {"decision_id": "da_res", "kind": DECISION_FORWARD_RESULT},
            {"decision_id": "da_prog", "kind": DECISION_FORWARD_PROGRESS},
            {"decision_id": "da_steer", "kind": DECISION_FORWARD_STEERING},
        ],
    )
    adapter, _ = body_model("task.request")
    adapter.validate_python(lead_body)

    status = await svc.handle_task_request_copy(
        _fake_delivery(
            kind="task.request",
            body=lead_body,
            cert_roles=("lead_host",),
            issuer_agent="lead_1",
            agent_role="lead",
        )
    )
    assert status is ReplayStatus.NEW
    stored = repo.get(TEAM_EX, "sub_lead_1")
    assert stored is not None
    assert [d["kind"] for d in stored.decisions_ahead] == [
        DECISION_FORWARD_RESULT,
        DECISION_FORWARD_PROGRESS,
        DECISION_FORWARD_STEERING,
    ]

    # Worker (even on a host with lead_host cert role, when session role is worker) is refused.
    worker_body = dict(lead_body)
    worker_body["task_id"] = "sub_worker_1"
    worker_body["work"] = dict(lead_body["work"])
    worker_body["work"]["reply_to"] = {"target": "agent", "id": "worker_1"}
    with pytest.raises(DeliveryRefused) as exc_info:
        await svc.handle_task_request_copy(
            _fake_delivery(
                kind="task.request",
                body=worker_body,
                cert_roles=("lead_host", "worker_host"),
                issuer_agent="worker_1",
                agent_role="worker",
            )
        )
    assert exc_info.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_EX, "sub_worker_1") is None

    # Invalid decisions_ahead payload from lead is refused.
    bad_body = dict(lead_body)
    bad_body["task_id"] = "sub_bad_1"
    bad_body["work"] = dict(lead_body["work"])
    bad_body["work"]["decisions_ahead"] = [
        {"decision_id": "da_1", "kind": DECISION_FORWARD_RESULT},
        {"decision_id": "da_2", "kind": DECISION_FORWARD_RESULT},
    ]
    with pytest.raises(DeliveryRefused) as bad_exc:
        await svc.handle_task_request_copy(
            _fake_delivery(
                kind="task.request",
                body=bad_body,
                cert_roles=("lead_host",),
                issuer_agent="lead_1",
                agent_role="lead",
            )
        )
    assert bad_exc.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_EX, "sub_bad_1") is None


def test_model_and_runtime_delegation_decisions_ahead_gating() -> None:
    # Lead model accepts decisions_ahead and converts to wire entries with IDs.
    model_action = ModelDelegateTaskAction(
        task=ModelTaskRequestPayload(problem_statement="Run analysis."),
        target_named_agent_type="Researcher",
        decisions_ahead=[DECISION_FORWARD_RESULT, DECISION_FORWARD_PROGRESS],
    )
    runtime_action = model_action.to_runtime_action()
    assert runtime_action.decisions_ahead is not None
    assert [d["kind"] for d in runtime_action.decisions_ahead] == [
        DECISION_FORWARD_RESULT,
        DECISION_FORWARD_PROGRESS,
    ]
    assert all(d["decision_id"] for d in runtime_action.decisions_ahead)

    # Duplicate kind fails in-turn validation.
    with pytest.raises(ValidationError, match="duplicate"):
        ModelDelegateTaskAction(
            task=ModelTaskRequestPayload(problem_statement="Run analysis."),
            target_named_agent_type="Researcher",
            decisions_ahead=[DECISION_FORWARD_RESULT, DECISION_FORWARD_RESULT],
        )

    # Fireworks wrapper rejects decisions_ahead on non-delegate_task.
    with pytest.raises(ValidationError, match="delegate_task"):
        FireworksModelTurnAction(
            action_type="noop",
            reason="done",
            decisions_ahead=[DECISION_FORWARD_RESULT],
        )

    # Worker schemas hide decisions_ahead and reject non-None values.
    worker_schema = ModelWorkerDelegateTaskAction.model_json_schema()
    assert "decisions_ahead" not in worker_schema.get("properties", {})
    with pytest.raises(ValidationError):
        ModelWorkerDelegateTaskAction(
            task=ModelTaskRequestPayload(problem_statement="Escalate."),
            decisions_ahead=[DECISION_FORWARD_RESULT],
        )
    compat_worker_schema = CompatibleWorkerTurnAction.model_json_schema()
    assert "decisions_ahead" not in compat_worker_schema.get("properties", {})

    # Outbox runtime propagates decisions_ahead onto MessageMeta for TeamLead and refuses for workers.
    fake_lead = SimpleNamespace(
        id="lead_1",
        named_agent_type="TeamArchitect",
        _logger=SimpleNamespace(info=lambda *a, **k: None),
    )
    _validate_manager_mediated_worker_delegation(fake_lead, runtime_action)
    comms = _comms_message_from_turn_action(fake_lead, runtime_action)
    assert comms is not None and comms.msg_meta is not None
    assert comms.msg_meta.decisions_ahead == runtime_action.decisions_ahead

    fake_worker = SimpleNamespace(id="worker_1", named_agent_type="Researcher")
    worker_runtime_action = DelegateTaskAction(
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Help."),
        target_named_agent_type="TeamArchitect",
        decisions_ahead=[{"decision_id": "d1", "kind": DECISION_FORWARD_RESULT}],
    )
    with pytest.raises(RuntimeError, match="Only TeamArchitect"):
        _validate_manager_mediated_worker_delegation(fake_worker, worker_runtime_action)


@pytest.mark.asyncio
async def test_dispatch_agent_protocol1_outbound_forwards_decisions_ahead_for_lead_only() -> None:
    captured: list[dict[str, Any]] = []

    class _FakeBridge:
        agent_id = "lead_1"
        _blob_store = None

        async def send_delegated_task_request(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    task = Task(
        task_id="sub_out_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Do research.",
    )
    meta = MessageMeta(
        to_named_agent_type="Researcher",
        decisions_ahead=[{"decision_id": "da_out", "kind": DECISION_FORWARD_RESULT}],
    )
    env = MessageEnvelope(
        msg_header=MessageHeader(routing_key="pool.Researcher", response_routing_key="lead_1"),
        msg_content=task,
        msg_meta=meta,
    )

    lead_agent = SimpleNamespace(
        id="lead_1",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        _protocol1_work_bridge=_FakeBridge(),
        task_manager=None,
    )
    handled = await dispatch_agent_protocol1_outbound(lead_agent, envelope=env, routing_key="pool.Researcher")
    assert handled is True
    assert len(captured) == 1
    assert captured[0]["decisions_ahead"] == [{"decision_id": "da_out", "kind": DECISION_FORWARD_RESULT}]

    worker_agent = SimpleNamespace(
        id="worker_1",
        is_team_lead=False,
        named_agent_type="Researcher",
        _protocol1_work_bridge=_FakeBridge(),
        task_manager=None,
    )
    with pytest.raises(RuntimeError, match="Only the team lead"):
        await dispatch_agent_protocol1_outbound(worker_agent, envelope=env, routing_key="pool.Researcher")


# -- A3.2: Code-only execution in team_services, C01 atomic guards, 0-turn lead --


def _make_outbox_harness(
    tmp_path: Path,
    name: str,
    now: datetime,
) -> tuple[StorageSettings, TeamCustodyRepository, TeamCustodyService, list[tuple[str, dict[str, Any]]]]:
    settings = _sqlite_settings(tmp_path, name)
    repo = TeamCustodyRepository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    published: list[tuple[str, dict[str, Any]]] = []

    class _CaptureJS:
        async def publish(
            self,
            subject: str,
            payload: bytes,
            *,
            headers: Any = None,
            timeout: Any = None,
        ) -> SimpleNamespace:
            _ = (headers, timeout)
            published.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(stream="UA1_TEST", seq=len(published))

    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=_CaptureJS(),
        identity_provider=lambda: ts_identity,
        owner_scope=f"team_services:{TEAM_EX}",
        clock=lambda: now,
    )
    svc = TeamCustodyService(
        team_id=TEAM_EX,
        repository=repo,
        team_view=_DummyTeamView(),  # type: ignore[arg-type]
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        clock=lambda: now,
    )
    return settings, repo, svc, published


def _seed_root_and_subtask(
    repo: TeamCustodyRepository,
    *,
    now: datetime,
    root_task_id: str = "root_1",
    subtask_id: str = "sub_1",
    decisions: Optional[list[dict[str, str]]] = None,
    delivery_ref: str = "dr_Wm9vbVJvb21XZWJDaGF0",
    conversation_id: str = "conv_1",
) -> None:
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=root_task_id,
            root_task_id=root_task_id,
            parent_task_id=None,
            request_id=f"req_{root_task_id}",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="lead_1",
            dispatch_message_id=f"msg_{root_task_id}",
            authority_token=None,
            person_ref="p_alice",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=now,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
        )
    )
    repo.process_claim(
        team_id=TEAM_EX,
        task_id=root_task_id,
        claimant_agent_id="lead_1",
        claimant_runtime_id="rt_lead",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=subtask_id,
            root_task_id=root_task_id,
            parent_task_id=root_task_id,
            request_id=f"req_{root_task_id}",
            task_number=2,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id=f"msg_{subtask_id}",
            authority_token=None,
            person_ref="p_alice",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=now,
            decisions_ahead_json=serialize_decisions_ahead(decisions or []),
        )
    )
    repo.process_claim(
        team_id=TEAM_EX,
        task_id=subtask_id,
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_worker",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )


@pytest.mark.asyncio
async def test_forward_result_to_person_atomically_closes_root_forwards_verbatim_and_blocks_double_delivery(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    _, repo, svc, published = _make_outbox_harness(tmp_path, "fwd_res.db", now)
    _seed_root_and_subtask(
        repo,
        now=now,
        decisions=[{"decision_id": "da_res_1", "kind": DECISION_FORWARD_RESULT}],
    )

    # 1. Text answer forwarded verbatim with forwarded_from_task_id & note + ledger.fact emitted.
    worker_result_body = {
        "task_id": "sub_1",
        "sequence": 1,
        "outcome": {
            "state": "completed",
            "custody_token": 1,
            "answer": {"form": "text", "text": "Travel 40%, software 30%, other 30%."},
        },
    }
    res_delivery = _fake_delivery(
        kind="task.result",
        body=worker_result_body,
        cert_roles=("worker_host",),
        issuer_runtime="rt_worker",
        issuer_agent="worker_1",
        agent_role="worker",
        now=now,
    )
    status = await svc.handle_task_result_copy(res_delivery)
    assert status is ReplayStatus.NEW

    # Both subtask and root are atomically closed.
    sub_row = repo.get(TEAM_EX, "sub_1")
    root_row = repo.get(TEAM_EX, "root_1")
    assert sub_row is not None and sub_row.state == "completed"
    assert root_row is not None and root_row.state == "completed"
    assert root_row.authority_token_json is None

    # Exactly two primary frames published (plus task.result's work.team loopback copy):
    # task.result -> edge:web and ledger.fact -> agent:lead_1.
    primary_published = [(subj, doc) for subj, doc in published if not subj.endswith(".work.team")]
    assert len(primary_published) == 2
    result_frame = next(doc for _subj, doc in primary_published if doc["kind"] == "task.result")
    fact_frame = next(doc for _subj, doc in primary_published if doc["kind"] == "ledger.fact")

    assert result_frame["audience"]["target"] == "edge"
    assert result_frame["audience"]["id"] == "web"
    assert result_frame["body"]["task_id"] == "root_1"
    assert result_frame["body"]["delivery_ref"] == "dr_Wm9vbVJvb21XZWJDaGF0"
    assert result_frame["body"]["conversation_id"] == "conv_1"
    ans = result_frame["body"]["outcome"]["answer"]
    assert ans["form"] == "text"
    assert ans["text"] == "Travel 40%, software 30%, other 30%."
    assert ans["forwarded_from_task_id"] == "sub_1"
    assert ans["note"] == DEFAULT_FORWARDED_RESULT_NOTE
    body_model("task.result")[0].validate_python(result_frame["body"])

    assert fact_frame["audience"]["target"] == "agent"
    assert fact_frame["audience"]["id"] == "lead_1"
    assert fact_frame["body"]["task_id"] == "root_1"
    assert fact_frame["body"]["fact"] == {
        "type": "decision_ahead_used",
        "decision_id": "da_res_1",
        "produced_message_id": result_frame["message_id"],
    }
    body_model("ledger.fact")[0].validate_python(fact_frame["body"])

    # Duplicate redelivery is idempotent (no second publish).
    count_before_dup = len(published)
    dup_status = await svc.handle_task_result_copy(res_delivery)
    assert dup_status is ReplayStatus.DUPLICATE
    assert len(published) == count_before_dup

    # Concurrent/late lead task.result for root_1 is refused with task_closed (zero double-delivery!).
    with pytest.raises(DeliveryRefused) as lead_exc:
        await svc.handle_task_result_copy(
            _fake_delivery(
                kind="task.result",
                body={
                    "task_id": "root_1",
                    "sequence": 2,
                    "outcome": {
                        "state": "completed",
                        "custody_token": 1,
                        "answer": {"form": "text", "text": "Duplicate lead reply"},
                    },
                },
                cert_roles=("lead_host",),
                issuer_runtime="rt_lead",
                issuer_agent="lead_1",
                agent_role="lead",
                now=now,
            )
        )
    assert lead_exc.value.reason == "task_closed"


@pytest.mark.asyncio
async def test_forward_result_to_person_preserves_file_answer_artifacts_and_partial_missing(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    _, repo, svc, published = _make_outbox_harness(tmp_path, "fwd_file.db", now)
    _seed_root_and_subtask(
        repo,
        now=now,
        root_task_id="root_file",
        subtask_id="sub_file",
        decisions=[{"decision_id": "da_file_1", "kind": DECISION_FORWARD_RESULT}],
    )
    text_blob = {
        "sha256": "A" * 43,
        "size": 50000,
        "media_type": "text/plain",
        "name": "report.txt",
    }
    artifact_blob = {
        "attachment_id": "att_1",
        "kind": "document",
        "blob": {
            "sha256": "B" * 43,
            "size": 1234,
            "media_type": "text/csv",
            "name": "breakdown.csv",
        },
        "caption": "Monthly breakdown",
    }
    await svc.handle_task_result_copy(
        _fake_delivery(
            kind="task.result",
            body={
                "task_id": "sub_file",
                "sequence": 1,
                "outcome": {
                    "state": "partial",
                    "custody_token": 1,
                    "answer": {"form": "file", "text_file": text_blob},
                    "missing": "September invoices are not booked yet.",
                    "artifacts": [artifact_blob],
                },
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            now=now,
        )
    )
    root_row = repo.get(TEAM_EX, "root_file")
    assert root_row is not None and root_row.state == "partial"
    result_frame = next(doc for _subj, doc in published if doc["kind"] == "task.result")
    outcome = result_frame["body"]["outcome"]
    assert outcome["state"] == "partial"
    assert outcome["missing"] == "September invoices are not booked yet."
    assert outcome["answer"]["form"] == "file"
    assert outcome["answer"]["text_file"] == text_blob
    assert outcome["answer"]["forwarded_from_task_id"] == "sub_file"
    assert outcome["artifacts"] == [artifact_blob]
    body_model("task.result")[0].validate_python(result_frame["body"])


@pytest.mark.asyncio
async def test_forward_result_c01_guards_leave_root_open_for_lead_when_sibling_open_stopping_paused_or_closed(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

    # Guard 1: Second sibling subtask still open -> MUST NOT forward; root stays open for lead.
    _, repo1, svc1, pub1 = _make_outbox_harness(tmp_path, "guard_sibling.db", now)
    _seed_root_and_subtask(
        repo1,
        now=now,
        root_task_id="root_s",
        subtask_id="sub_s1",
        decisions=[{"decision_id": "da_s1", "kind": DECISION_FORWARD_RESULT}],
    )
    repo1.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id="sub_s2",
            root_task_id="root_s",
            parent_task_id="root_s",
            request_id="req_root_s",
            task_number=3,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Writer",
            dispatch_message_id="msg_sub_s2",
            authority_token=None,
            person_ref="p_alice",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=now,
        )
    )
    await svc1.handle_task_result_copy(
        _fake_delivery(
            kind="task.result",
            body={
                "task_id": "sub_s1",
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Part 1 done"},
                },
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            now=now,
        )
    )
    assert pub1 == []
    root_s = repo1.get(TEAM_EX, "root_s")
    assert root_s is not None and root_s.is_open

    # Guard 2: Root stop_requested -> MUST NOT forward.
    _, repo2, svc2, pub2 = _make_outbox_harness(tmp_path, "guard_stop.db", now)
    _seed_root_and_subtask(
        repo2,
        now=now,
        root_task_id="root_stop",
        subtask_id="sub_stop",
        decisions=[{"decision_id": "da_stop", "kind": DECISION_FORWARD_RESULT}],
    )
    await svc2.stop_task_from_service("root_stop", stop_id="stop_1", now=now)
    pub2.clear()
    await svc2.handle_task_result_copy(
        _fake_delivery(
            kind="task.result",
            body={
                "task_id": "sub_stop",
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Done"},
                },
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            now=now,
        )
    )
    assert pub2 == []
    root_stop = repo2.get(TEAM_EX, "root_stop")
    assert root_stop is not None and root_stop.is_open

    # Guard 3: Root request_paused -> MUST NOT forward.
    _, repo3, svc3, pub3 = _make_outbox_harness(tmp_path, "guard_pause.db", now)
    _seed_root_and_subtask(
        repo3,
        now=now,
        root_task_id="root_pause",
        subtask_id="sub_pause",
        decisions=[{"decision_id": "da_pause", "kind": DECISION_FORWARD_RESULT}],
    )
    with sqlite3.connect(tmp_path / "guard_pause.db") as conn:
        conn.execute(
            f"UPDATE {TEAM_CUSTODY_TABLE} SET request_paused = 1 WHERE team_id = ? AND task_id = ?",
            (TEAM_EX, "root_pause"),
        )
        conn.commit()
    await svc3.handle_task_result_copy(
        _fake_delivery(
            kind="task.result",
            body={
                "task_id": "sub_pause",
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Done"},
                },
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            now=now,
        )
    )
    assert pub3 == []
    root_pause = repo3.get(TEAM_EX, "root_pause")
    assert root_pause is not None and root_pause.is_open


@pytest.mark.asyncio
async def test_forward_progress_to_person_emits_person_notify_and_skips_when_root_closed(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    _, repo, svc, published = _make_outbox_harness(tmp_path, "fwd_prog.db", now)
    _seed_root_and_subtask(
        repo,
        now=now,
        root_task_id="root_p",
        subtask_id="sub_p",
        decisions=[{"decision_id": "da_prog_1", "kind": DECISION_FORWARD_PROGRESS}],
    )

    # Active root -> emits person.notify(reason.code="delegated_work_progress") + ledger.fact.
    await svc.handle_task_progress_copy(
        _fake_delivery(
            kind="task.progress",
            body={
                "task_id": "sub_p",
                "sequence": 2,
                "custody_token": 1,
                "state": "working",
                "status": "Analyzing 2026 invoices (50%)",
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            now=now,
        )
    )
    assert len(published) == 2
    notify_frame = next(doc for _subj, doc in published if doc["kind"] == "person.notify")
    fact_frame = next(doc for _subj, doc in published if doc["kind"] == "ledger.fact")

    assert notify_frame["audience"]["target"] == "edge"
    assert notify_frame["audience"]["id"] == "web"
    assert notify_frame["body"]["task_id"] == "root_p"
    assert notify_frame["body"]["recipient"] == {"type": "person", "delivery_ref": "dr_Wm9vbVJvb21XZWJDaGF0"}
    assert notify_frame["body"]["text"] == "Analyzing 2026 invoices (50%)"
    assert notify_frame["body"]["reason"] == {"source": "code", "code": "delegated_work_progress"}
    body_model("person.notify")[0].validate_python(notify_frame["body"])

    assert fact_frame["audience"]["id"] == "lead_1"
    assert fact_frame["body"]["fact"] == {
        "type": "decision_ahead_used",
        "decision_id": "da_prog_1",
        "produced_message_id": notify_frame["message_id"],
    }
    body_model("ledger.fact")[0].validate_python(fact_frame["body"])
    root_p = repo.get(TEAM_EX, "root_p")
    assert root_p is not None and root_p.is_open

    # Once root closes, subsequent progress updates do NOT emit person.notify.
    repo.record_task_result_copy(
        team_id=TEAM_EX,
        task_id="root_p",
        sender_agent_id="lead_1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=1,
        now=now,
    )
    published.clear()
    await svc.handle_task_progress_copy(
        _fake_delivery(
            kind="task.progress",
            body={
                "task_id": "sub_p",
                "sequence": 3,
                "custody_token": 1,
                "state": "working",
                "status": "Finishing up",
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            now=now,
        )
    )
    assert published == []


@pytest.mark.asyncio
async def test_lead_handle_ledger_fact_silently_completes_root_on_forward_result_only(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    state_store = RuntimeStateStore(str(tmp_path / "lead_state.db"))
    ledger = WorkLedger(repository=state_store, team_id=TEAM_EX, owner_agent_id="lead_1")
    ledger.apply_changes(
        WorkLedgerChanges(
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_1",
                    summary="Researcher subtask",
                    metadata={
                        "decisions_ahead": [
                            {"decision_id": "da_res_1", "kind": DECISION_FORWARD_RESULT},
                            {"decision_id": "da_prog_1", "kind": DECISION_FORWARD_PROGRESS},
                        ]
                    },
                    now=now.isoformat(),
                ),
            )
        )
    )

    completed_tasks: list[str] = []

    class _FakeTaskManager:
        runtime_state_store = state_store
        operations_runtime = None

        def get_task_info(self, tid: str) -> Any:
            if tid == "root_1":
                state = ProgressState.COMPLETED if tid in completed_tasks else ProgressState.IN_PROGRESS
                return SimpleNamespace(task_id=tid, state=state)
            return None

        def is_terminal_state(self, state: Any) -> bool:
            return bool(state == ProgressState.COMPLETED)

        def complete_task(self, tid: str, _ts: str) -> None:
            completed_tasks.append(tid)

    closed_custody: list[str] = []
    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM_EX,
        task_manager=_FakeTaskManager(),
        _protocol1_work_bridge=SimpleNamespace(
            team_custody_repo=None,
            _custody_coordinator=SimpleNamespace(mark_task_closed=lambda tid: closed_custody.append(tid)),
        ),
    )
    coord = Protocol1ControlCoordinator(agent_id="lead_1", clock=lambda: now)

    def _fact_verified(fact_id: str, decision_id: str) -> tuple[Any, ReplayAdmission]:
        msg_id = _uuid7_like()
        body = {
            "fact_id": fact_id,
            "task_id": "root_1",
            "fact": {
                "type": "decision_ahead_used",
                "decision_id": decision_id,
                "produced_message_id": _uuid7_like(),
            },
        }
        verified = SimpleNamespace(
            frame=SimpleNamespace(
                message_id=msg_id,
                kind="ledger.fact",
                issuer=SimpleNamespace(
                    installation=INSTALL_EX,
                    team=TEAM_EX,
                    runtime="team-services-1",
                    agent=None,
                    session=None,
                ),
                audience=SimpleNamespace(installation=INSTALL_EX, team=TEAM_EX, target="agent", id="lead_1"),
            ),
            raw={"kind": "ledger.fact", "message_id": msg_id, "body": body},
            certificate=SimpleNamespace(installation=INSTALL_EX, roles=("team_services",)),
            session=None,
        )
        admission = ReplayAdmission(
            receiver_scope="agent:lead_1",
            installation=INSTALL_EX,
            runtime="team-services-1",
            membership_epoch=1,
            message_id=msg_id,
            kind="ledger.fact",
            frame_digest=f"digest:{msg_id}",
            idempotency_key=f"ledger.fact:{fact_id}",
            admitted_at_utc=now,
            keep_until_utc=now + timedelta(days=7),
        )
        return verified, admission

    # 1. decision_ahead_used for forward_progress_to_person -> keeps root_1 OPEN (0 turns).
    v_prog, adm_prog = _fact_verified("fact_prog_1", "da_prog_1")
    st_prog = await coord.handle_ledger_fact(
        fake_agent,
        decoded=decode_ledger_fact(v_prog),
        verified=v_prog,
        replay_admission=adm_prog,
    )
    assert st_prog is ReplayStatus.NEW
    assert completed_tasks == []

    # 2. decision_ahead_used for forward_result_to_person -> silently completes root_1 (0 turns)!
    v_res, adm_res = _fact_verified("fact_res_1", "da_res_1")
    st_res = await coord.handle_ledger_fact(
        fake_agent,
        decoded=decode_ledger_fact(v_res),
        verified=v_res,
        replay_admission=adm_res,
    )
    assert st_res is ReplayStatus.NEW
    assert completed_tasks == ["root_1"]
    assert closed_custody == ["root_1"]

