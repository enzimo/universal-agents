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
from custom_agents.protocol1_work import (
    build_agent_protocol1_work_bridge,
    dispatch_agent_protocol1_outbound,
)
from custom_agents.schedule_install_client import schedule_install_body
from custom_agents.schedule_store import ScheduleStore
from custom_agents.structured_llm_messages import (
    CompatibleWorkerTurnAction,
    DelegateTaskAction,
    FireworksModelTurnAction,
    ModelDelegateTaskAction,
    ModelTaskRequestPayload,
    ModelWorkerDelegateTaskAction,
    StructuredTaskPayload,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_terminalization_runtime import silent_complete_root_for_decision_ahead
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
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from protocol1_durable.durable_receiver import DeferDelivery, DeliveryRefused, DurableDelivery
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
from team_services.people import CommandPerson, InstallActorCheck
from team_services.schedules import ScheduleOperations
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
    receiver_scope: str = "team_services:work.team",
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
        idempotency_key=f"{kind}:{msg_id}",
        issued_at=moment,
        expires_at=None,
    )
    raw: dict[str, Any] = {"kind": kind, "message_id": msg_id, "body": body}
    if authority is not None:
        raw["authority"] = authority
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        kind,
        body,
        frame=frame,
        raw=raw,
        certificate=SimpleNamespace(roles=cert_roles, agent_types=("Worker",), connection_class="connected"),
        session=session,
        authority=None,
        strict=False,
    )
    admission = ReplayAdmission(
        receiver_scope=receiver_scope,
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
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=_CaptureJS(),
        identity_provider=lambda: ts_identity,
        owner_scope=f"team_services:{TEAM_EX}",
        clock=lambda: cert_now,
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

    # Concurrent/late matching lead task.result for root_1 is accepted idempotently
    # (zero second publish, zero former-holder rows, holder kept intact; C02).
    count_before_late = len(published)
    late_status = await svc.handle_task_result_copy(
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
    assert late_status is ReplayStatus.NEW
    assert len(published) == count_before_late
    root_after_late = repo.get(TEAM_EX, "root_1")
    assert root_after_late is not None and root_after_late.holder_agent_id == "lead_1"

    # Non-matching custody token on the closed root is still refused with task_closed.
    with pytest.raises(DeliveryRefused) as lead_exc:
        await svc.handle_task_result_copy(
            _fake_delivery(
                kind="task.result",
                body={
                    "task_id": "root_1",
                    "sequence": 3,
                    "outcome": {
                        "state": "completed",
                        "custody_token": 99,
                        "answer": {"form": "text", "text": "Wrong token duplicate"},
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
async def test_lead_handle_ledger_fact_silently_completes_root_via_real_task_manager_and_run_complete_task(
    tmp_path: Path,
) -> None:
    """C24: Production fact-first path uses silent_complete_root_for_decision_ahead -> run_complete_task on a real TaskManager."""

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    db_path = str(tmp_path / "lead_state.db")
    manager = TaskManager(db_path=db_path)
    root_task = Task(
        task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize quarterly expenses.",
    )
    manager.add_task(root_task, MessageHeader(), MessageMeta(), owner_person_id="p_alice")
    manager.update_main_task_state("root_1", ProgressState.IN_PROGRESS, now.isoformat())

    state_store = manager.runtime_state_store
    assert state_store is not None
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

    aar_scheduled: list[Any] = []
    closed_custody: list[str] = []

    async def _schedule_aar(batch: Any) -> None:
        aar_scheduled.append(batch)

    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM_EX,
        task_manager=manager,
        _schedule_after_action_report_batch_review=_schedule_aar,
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
        from tests.team_services_support import make_test_verified_frame

        verified = make_test_verified_frame(
            "ledger.fact",
            body,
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

    def _on_closed(root_tid: str) -> Any:
        return silent_complete_root_for_decision_ahead(
            fake_agent,
            root_task_id=root_tid,
            now_iso=now.isoformat(),
        )

    # 1. Omitting callback never bypasses run_complete_task (C24).
    v_nocb, adm_nocb = _fact_verified("fact_nocb_1", "da_res_1")
    await coord.handle_ledger_fact(
        fake_agent,
        decoded=decode_ledger_fact(v_nocb),
        verified=v_nocb,
        replay_admission=adm_nocb,
        on_decision_ahead_root_closed=None,
    )
    assert manager.get_task_info("root_1") is not None

    # 2. decision_ahead_used for forward_progress_to_person -> keeps root_1 OPEN (0 turns).
    v_prog, adm_prog = _fact_verified("fact_prog_1", "da_prog_1")
    st_prog = await coord.handle_ledger_fact(
        fake_agent,
        decoded=decode_ledger_fact(v_prog),
        verified=v_prog,
        replay_admission=adm_prog,
        on_decision_ahead_root_closed=_on_closed,
    )
    assert st_prog is ReplayStatus.NEW
    assert manager.get_task_info("root_1") is not None
    assert closed_custody == []

    # 3. decision_ahead_used for forward_result_to_person -> silently completes & archives root_1 via run_complete_task.
    v_res, adm_res = _fact_verified("fact_res_1", "da_res_1")
    st_res = await coord.handle_ledger_fact(
        fake_agent,
        decoded=decode_ledger_fact(v_res),
        verified=v_res,
        replay_admission=adm_res,
        on_decision_ahead_root_closed=_on_closed,
    )
    assert st_res is ReplayStatus.NEW
    # Real TaskManager archives completed tasks out of active tasks and persists COMPLETED history.
    assert manager.get_task_info("root_1") is None
    assert closed_custody == ["root_1"]

    # 4. A repeat fact for the already-completed root is an idempotent no-op.
    v_res2, adm_res2 = _fact_verified("fact_res_2", "da_res_1")
    st_res2 = await coord.handle_ledger_fact(
        fake_agent,
        decoded=decode_ledger_fact(v_res2),
        verified=v_res2,
        replay_admission=adm_res2,
        on_decision_ahead_root_closed=_on_closed,
    )
    assert st_res2 is ReplayStatus.NEW
    assert closed_custody == ["root_1"]

    # 5. silent_complete_root_for_decision_ahead refuses if TaskManager lacks operations_runtime (C24).
    no_ops_agent = SimpleNamespace(
        id="lead_1",
        task_manager=SimpleNamespace(operations_runtime=None, get_task_info=lambda _tid: SimpleNamespace(state=ProgressState.IN_PROGRESS)),
    )
    assert await silent_complete_root_for_decision_ahead(
        no_ops_agent,
        root_task_id="root_1",
        now_iso=now.isoformat(),
    ) is False


@pytest.mark.asyncio
async def test_c23_result_first_race_defers_until_team_services_verdict_then_closes_or_admits(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C23: When worker task.result beats team_services work.team copy, lead defers cleanly and follows team_services' verdict."""

    clock_state = [datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)]
    settings, custody_repo, svc, published = _make_outbox_harness(tmp_path, "c23_race.db", clock_state[0])

    def _build_lead_bridge(
        db_name: str,
        root_tid: str,
        sub_tid: str,
    ) -> tuple[Any, TaskManager, list[Any]]:
        _ = (db_name, sub_tid)
        manager = TaskManager(storage_settings=settings)
        manager.add_task(
            Task(task_id=root_tid, task_type=MessageMetaType.REQUEST, problem_statement="Root work"),
            MessageHeader(),
            MessageMeta(),
            owner_person_id="p_alice",
        )
        manager.update_main_task_state(root_tid, ProgressState.IN_PROGRESS, clock_state[0].isoformat())
        admitted: list[Any] = []

        class _FakeInbox:
            async def admit_with_replay(self, env: Any, *, replay_admission: Any) -> ReplayStatus:
                _ = replay_admission
                admitted.append(env)
                return ReplayStatus.NEW

        lead_id = example_identity("team-services-1", "test-services-key-1", 2)
        fake_host = SimpleNamespace(
            identity_provider=lambda: lead_id,
            js=SimpleNamespace(publish=lambda *a, **k: None),
            team_id=TEAM_EX,
            storage_settings=settings,
        )
        agent = SimpleNamespace(
            id="lead_1",
            team_id=TEAM_EX,
            is_team_lead=True,
            named_agent_type="TeamArchitect",
            task_manager=manager,
            deferred_inbox=_FakeInbox(),
        )
        bridge = build_agent_protocol1_work_bridge(
            agent,
            host=fake_host,
            on_admitted=lambda: None,
            inbox_ready=lambda: True,
            clock=lambda: clock_state[0],
        )
        agent._protocol1_work_bridge = bridge
        return bridge, manager, admitted

    def _worker_result_deliveries(sub_tid: str, text: str) -> tuple[DurableDelivery, DurableDelivery]:
        body = {
            "task_id": sub_tid,
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": text},
            },
        }
        lead_d = _fake_delivery(
            kind="task.result",
            body=body,
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            audience_target="agent",
            audience_id="lead_1",
            receiver_scope="agent:lead_1",
            now=clock_state[0],
        )
        team_d = _fake_delivery(
            kind="task.result",
            body=body,
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_1",
            agent_role="worker",
            audience_target="team_services",
            audience_id=TEAM_EX,
            receiver_scope="team_services:work.team",
            now=clock_state[0],
        )
        return lead_d, team_d

    # Case 1: Single subtask with forward_result_to_person — lead sees result BEFORE team_services.
    _seed_root_and_subtask(
        custody_repo,
        now=clock_state[0],
        root_task_id="root_race_1",
        subtask_id="sub_race_1",
        decisions=[{"decision_id": "da_race_1", "kind": DECISION_FORWARD_RESULT}],
    )
    bridge1, mgr1, admitted1 = _build_lead_bridge("lead_race1.db", "root_race_1", "sub_race_1")
    d1_lead, d1_team = _worker_result_deliveries("sub_race_1", "Final answer from worker")

    # Lead handles primary frame FIRST -> MUST defer (not admit to deferred_inbox, 0 turns!).
    with pytest.raises(DeferDelivery) as defer_exc:
        await bridge1._handle_delegated_task_result(d1_lead)
    assert defer_exc.value.reason == "awaiting_decision_ahead_verdict"
    assert admitted1 == []
    assert mgr1.get_task_info("root_race_1") is not None

    # Now team_services handles its work.team copy -> closes subtask & root and forwards to edge.
    await svc.handle_task_result_copy(d1_team)
    assert custody_repo.get(TEAM_EX, "root_race_1").state == "completed"  # type: ignore[union-attr]

    # JetStream redelivers to lead -> lead silently completes local root via run_complete_task and skips inbox (0 turns!).
    status1 = await bridge1._handle_delegated_task_result(d1_lead)
    assert status1 is ReplayStatus.NEW
    assert admitted1 == []
    assert mgr1.get_task_info("root_race_1") is None

    # Case 2: Sibling subtask still open — lead defers first, then admits once team_services skips forwarding.
    _seed_root_and_subtask(
        custody_repo,
        now=clock_state[0],
        root_task_id="root_race_2",
        subtask_id="sub_race_2a",
        decisions=[{"decision_id": "da_race_2", "kind": DECISION_FORWARD_RESULT}],
    )
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id="sub_race_2b",
            root_task_id="root_race_2",
            parent_task_id="root_race_2",
            request_id="req_root_race_2",
            task_number=3,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Writer",
            dispatch_message_id="msg_sub_race_2b",
            authority_token=None,
            person_ref="p_alice",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=clock_state[0],
        )
    )
    bridge2, mgr2, admitted2 = _build_lead_bridge("lead_race2.db", "root_race_2", "sub_race_2a")
    d2_lead, d2_team = _worker_result_deliveries("sub_race_2a", "Part A finished")

    with pytest.raises(DeferDelivery) as defer_exc2:
        await bridge2._handle_delegated_task_result(d2_lead)
    assert defer_exc2.value.reason == "awaiting_decision_ahead_verdict"
    assert admitted2 == []

    # team_services closes sub_race_2a but leaves root_race_2 open because sub_race_2b is still queued.
    published.clear()
    await svc.handle_task_result_copy(d2_team)
    assert published == []
    assert custody_repo.get(TEAM_EX, "root_race_2").is_open  # type: ignore[union-attr]

    # Redelivery to lead -> sees sub_race_2a terminal + root_race_2 open -> admits to deferred_inbox normally!
    status2 = await bridge2._handle_delegated_task_result(d2_lead)
    assert status2 is ReplayStatus.NEW
    assert len(admitted2) == 1
    assert mgr2.get_task_info("root_race_2") is not None

    # Case 3: Bounded deferral timeout admits with warning naming both task_id and root_task_id.
    _seed_root_and_subtask(
        custody_repo,
        now=clock_state[0],
        root_task_id="root_race_3",
        subtask_id="sub_race_3",
        decisions=[{"decision_id": "da_race_3", "kind": DECISION_FORWARD_RESULT}],
    )
    bridge3, _mgr3, admitted3 = _build_lead_bridge("lead_race3.db", "root_race_3", "sub_race_3")
    d3_lead, _ = _worker_result_deliveries("sub_race_3", "Timed out waiting")
    with pytest.raises(DeferDelivery):
        await bridge3._handle_delegated_task_result(d3_lead)
    # Advance clock past the 10-second bound while team_services still hasn't closed sub_race_3.
    clock_state[0] = clock_state[0] + timedelta(seconds=15)
    caplog.clear()
    status3 = await bridge3._handle_delegated_task_result(d3_lead)
    assert status3 is ReplayStatus.NEW
    assert len(admitted3) == 1
    assert any(
        "protocol1_decision_ahead_verdict_timeout" in rec.message
        and "sub_race_3" in rec.message
        and "root_race_3" in rec.message
        for rec in caplog.records
    )


def test_c25_decisions_ahead_on_schedules_install_lead_only_and_ends_on_disable_or_remove(
    tmp_path: Path,
) -> None:
    """C25: schedules.install validates decisions_ahead as lead-only, persists on schedule, and clears on disable/remove."""

    import logging
    from custom_agents.schedule_store import ScheduleInstallRefused

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    store = ScheduleStore(db_path=str(tmp_path / "sched.db"))
    ops = ScheduleOperations(
        store,
        SimpleNamespace(),  # type: ignore[arg-type]
        None,
        lambda _p: False,
        lambda: now,
        logging.getLogger("test.c25"),
    )
    alice = CommandPerson(person_id="p_alice", team_id=TEAM_EX, roles=("member",))
    lead_actor = InstallActorCheck(
        person=alice,
        reason="",
        person_id="p_alice",
        from_agent=True,
        owner_vouched=True,
        agent_id="lead_1",
        is_lead_host=True,
        session_agent_role="lead",
        person_ref="p-alice",
    )
    worker_actor = InstallActorCheck(
        person=alice,
        reason="",
        person_id="p_alice",
        from_agent=True,
        owner_vouched=True,
        agent_id="worker_1",
        is_lead_host=False,
        session_agent_role="worker",
        person_ref="p-alice",
    )
    gw_actor = InstallActorCheck(
        person=alice,
        reason="",
        person_id="p_alice",
        from_gateway=True,
        owner_vouched=True,
        person_ref="p-alice",
    )

    install_body: dict[str, Any] = {
        "request_id": "req_sched_1",
        "schedule_id": "sched_da_1",
        "mode": "create",
        "management_class": "user",
        "timing": {"kind": "interval", "interval_ms": 60_000},
        "repeat_count": 0,
        "enabled": True,
        "action": {"type": "task", "instruction": {"type": "inline", "text": "Check status."}},
        "decisions_ahead": [
            {"decision_id": "da_sched_res", "kind": DECISION_FORWARD_RESULT},
            {"decision_id": "da_sched_prog", "kind": DECISION_FORWARD_PROGRESS},
        ],
        "deliver_to": {"delivery_ref": "dr_Wm9vbVJvb21XZWJDaGF0"},
    }
    install_model = body_model("schedules.install")[0].validate_python(install_body)

    # 1. Team lead installs schedule with decisions_ahead -> validated and persisted.
    sched, _ = ops._build_schedule_from_install(lead_actor, install_model, resolved_instruction="Check status.")
    assert sched.payload_meta is not None
    assert sched.payload_meta.decisions_ahead == [
        {"decision_id": "da_sched_res", "kind": DECISION_FORWARD_RESULT},
        {"decision_id": "da_sched_prog", "kind": DECISION_FORWARD_PROGRESS},
    ]

    # Client round-trip preserves decisions_ahead on schedules.install wire body.
    roundtrip_body = schedule_install_body(
        sched,
        request_id="req_rt_1",
        mode="replace",
        instruction_content={"type": "inline", "text": "Check status."},
        delivery_ref="dr_Wm9vbVJvb21XZWJDaGF0",
    )
    assert roundtrip_body["decisions_ahead"] == sched.payload_meta.decisions_ahead
    body_model("schedules.install")[0].validate_python(roundtrip_body)

    # 2. Worker and gateway actors are refused from setting decisions_ahead on schedules.install.
    for unauthorized in (worker_actor, gw_actor):
        with pytest.raises(ScheduleInstallRefused) as ref_exc:
            ops._build_schedule_from_install(unauthorized, install_model, resolved_instruction="Check status.")
        assert ref_exc.value.outcome == "not_allowed"

    # 3. Duplicate kind from lead is refused as invalid_request.
    bad_body = dict(install_body)
    bad_body["decisions_ahead"] = [
        {"decision_id": "da_1", "kind": DECISION_FORWARD_RESULT},
        {"decision_id": "da_2", "kind": DECISION_FORWARD_RESULT},
    ]
    bad_model = body_model("schedules.install")[0].validate_python(bad_body)
    with pytest.raises(ScheduleInstallRefused) as dup_exc:
        ops._build_schedule_from_install(lead_actor, bad_model, resolved_instruction="Check status.")
    assert dup_exc.value.outcome == "invalid_request"

    # 4. Disabling the schedule atomically clears decisions_ahead; removing drops the schedule.
    store.add(sched)
    loaded = store.get_scheduled_message("sched_da_1")
    assert loaded is not None and loaded.payload_meta is not None
    assert loaded.payload_meta.decisions_ahead == sched.payload_meta.decisions_ahead

    assert store.set_enabled("sched_da_1", False) is True
    disabled = store.get_scheduled_message("sched_da_1")
    assert disabled is not None and disabled.enabled is False
    assert disabled.payload_meta is not None and disabled.payload_meta.decisions_ahead is None

    assert store.remove("sched_da_1") is True
    assert store.get_scheduled_message("sched_da_1") is None


@pytest.mark.asyncio
async def test_c32_schedule_decisions_ahead_lead_action_non_lead_replace_and_run_forwarding(
    tmp_path: Path,
) -> None:
    """C32: Lead ModelScheduleMessageAction sets decisions_ahead, non-lead schedule_install_body omits them,
    and team_services applies forward_progress_to_person + forward_result_to_person on a schedule_run."""

    from custom_agents.structured_llm_messages import (
        ModelScheduleMessageAction,
        ModelScheduledMessagePayload,
    )

    # 1. Lead schedule action sets decisions_ahead cleanly onto ScheduledMessage.payload_meta.
    action = ModelScheduleMessageAction(
        scheduled_message=ModelScheduledMessagePayload(
            payload=ModelTaskRequestPayload(problem_statement="Summarize nightly metrics."),
            interval_ms=3600_000,
            repeat_count=None,
            decisions_ahead=["forward_result_to_person", "forward_progress_to_person"],
        )
    )
    sched = action.to_runtime_action().scheduled_message.to_scheduled_message()
    assert sched.payload_meta is not None
    assert [d["kind"] for d in (sched.payload_meta.decisions_ahead or [])] == [
        DECISION_FORWARD_RESULT,
        DECISION_FORWARD_PROGRESS,
    ]

    # 2. Lead schedule_install_body sends decisions_ahead; non-lead omits them (never gets refused on replace!).
    lead_body = schedule_install_body(
        sched,
        request_id="req_c32_lead",
        mode="replace",
        delivery_ref="dr_Wm9vbVJvb21XZWJDaGF0",
        include_decisions_ahead=True,
    )
    assert "decisions_ahead" in lead_body
    body_model("schedules.install")[0].validate_python(lead_body)

    non_lead_body = schedule_install_body(
        sched,
        request_id="req_c32_worker",
        mode="replace",
        delivery_ref="dr_Wm9vbVJvb21XZWJDaGF0",
        include_decisions_ahead=False,
    )
    assert "decisions_ahead" not in non_lead_body
    body_model("schedules.install")[0].validate_python(non_lead_body)

    # 3. C35: Edge-replying schedule_run (requester_target='edge') already replies straight to the gateway,
    # so team_services MUST NOT emit a duplicate forward; lead-replying schedule_run (requester_target='agent')
    # forwards ONCE to the configured gateway edge and emits ledger.fact(decision_ahead_used) to the team lead!
    storage = _sqlite_settings(tmp_path, "c32_run.db")
    repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    published: list[tuple[str, bytes]] = []

    class _FakeJS:
        async def publish(self, subject: str, payload: bytes, **_kwargs: Any) -> SimpleNamespace:
            published.append((subject, payload))
            return SimpleNamespace(stream="UA1", seq=len(published))

    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _FakeJS(),
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
        clock=lambda: cert_now,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM_EX,
        repository=repo,
        team_view=None,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        edges_fn=lambda: ("edge_main",),
        clock=lambda: now,
    )

    decisions_json = serialize_decisions_ahead(validate_decisions_ahead(sched.payload_meta.decisions_ahead))

    # Case A: Edge-replying schedule_run -> ZERO duplicate forwards from team_services!
    edge_run_id = "sched_run_edge_1"
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=edge_run_id,
            root_task_id=edge_run_id,
            parent_task_id=None,
            request_id="req_sched_edge",
            task_number=1,
            origin="schedule_run",
            requester_id="edge_main",
            requester_target="edge",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id=_uuid7_like(),
            authority_token=None,
            person_ref="pref_alice",
            schedule_id=sched.schedule_id,
            objective_id=None,
            delivery_ref="dr_Wm9vbVJvb21XZWJDaGF0",
            conversation_id="conv_sched_edge",
            copy_expires_at=now + timedelta(days=7),
            now=now,
            decisions_ahead_json=decisions_json,
        )
    )
    repo.process_claim(
        team_id=TEAM_EX,
        task_id=edge_run_id,
        claimant_agent_id="worker_sched_edge",
        claimant_runtime_id="rt_worker",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        claimant_session_id="sess_we",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    await custody_svc.handle_task_progress_copy(
        _fake_delivery(
            kind="task.progress",
            body={"task_id": edge_run_id, "custody_token": 1, "state": "working", "status": "Working", "sequence": 1},
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_sched_edge",
            agent_role="worker",
        )
    )
    await custody_svc.handle_task_result_copy(
        _fake_delivery(
            kind="task.result",
            body={
                "task_id": edge_run_id,
                "outcome": {
                    "state": "completed",
                    "summary": "Direct edge result",
                    "answer": {"form": "text", "text": "Direct edge result"},
                    "custody_token": 1,
                    "sequence": 2,
                },
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_sched_edge",
            agent_role="worker",
        )
    )
    assert published == [], "C35: edge-replying schedule_run must not emit duplicate forwards"

    # Case B: Lead-replying schedule_run (requester_target='agent', requester_id='lead_1') ->
    # forwards progress + result ONCE to edge_main and sends ledger.fact(decision_ahead_used) to lead_1 (NOT worker)!
    lead_run_id = "sched_run_lead_1"
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=lead_run_id,
            root_task_id=lead_run_id,
            parent_task_id=None,
            request_id="req_sched_lead",
            task_number=1,
            origin="schedule_run",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id=_uuid7_like(),
            authority_token=None,
            person_ref="pref_alice",
            schedule_id=sched.schedule_id,
            objective_id=None,
            delivery_ref="dr_Wm9vbVJvb21XZWJDaGF0",
            conversation_id="conv_sched_lead",
            copy_expires_at=now + timedelta(days=7),
            now=now,
            decisions_ahead_json=decisions_json,
        )
    )
    claim = repo.process_claim(
        team_id=TEAM_EX,
        task_id=lead_run_id,
        claimant_agent_id="worker_sched_1",
        claimant_runtime_id="rt_worker",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        claimant_session_id="sess_w1",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    assert claim.record is not None and claim.record.custody_token == 1

    # Progress update -> forwards person.notify to edge_main and ledger.fact to lead_1!
    await custody_svc.handle_task_progress_copy(
        _fake_delivery(
            kind="task.progress",
            body={
                "task_id": lead_run_id,
                "custody_token": 1,
                "state": "working",
                "status": "Collecting nightly metrics",
                "sequence": 1,
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_sched_1",
            agent_role="worker",
        )
    )
    prog_frames = [json.loads(p.decode("utf-8")) for _s, p in published]
    assert any(
        f["kind"] == "person.notify"
        and f["audience"]["target"] == "edge"
        and f["audience"]["id"] == "edge_main"
        and f["body"]["reason"]["code"] == "delegated_work_progress"
        for f in prog_frames
    )
    assert any(
        f["kind"] == "ledger.fact"
        and f["audience"]["target"] == "agent"
        and f["audience"]["id"] == "lead_1"
        and f["body"]["fact"]["type"] == "decision_ahead_used"
        for f in prog_frames
    )
    assert not any(
        f["kind"] == "ledger.fact" and f["audience"]["id"] == "worker_sched_1"
        for f in prog_frames
    )

    # Result -> forwards task.result to edge_main and ledger.fact(decision_ahead_used) to lead_1 (NOT worker)!
    published.clear()
    await custody_svc.handle_task_result_copy(
        _fake_delivery(
            kind="task.result",
            body={
                "task_id": lead_run_id,
                "outcome": {
                    "state": "completed",
                    "summary": "Nightly metrics ready: 99.98% uptime.",
                    "answer": {"form": "text", "text": "Nightly metrics ready: 99.98% uptime."},
                    "custody_token": 1,
                    "sequence": 2,
                },
            },
            cert_roles=("worker_host",),
            issuer_runtime="rt_worker",
            issuer_agent="worker_sched_1",
            agent_role="worker",
        )
    )
    res_frames = [json.loads(p.decode("utf-8")) for _s, p in published]
    forwarded_results = [
        f for f in res_frames
        if f["kind"] == "task.result"
        and f["audience"]["target"] == "edge"
        and f["audience"]["id"] == "edge_main"
        and f["body"]["task_id"] == lead_run_id
    ]
    assert len(forwarded_results) == 1
    lead_facts = [
        f for f in res_frames
        if f["kind"] == "ledger.fact"
        and f["audience"]["target"] == "agent"
        and f["audience"]["id"] == "lead_1"
        and f["body"]["fact"]["type"] == "decision_ahead_used"
    ]
    assert len(lead_facts) == 1
    assert not any(
        f["kind"] == "ledger.fact" and f["audience"]["id"] == "worker_sched_1"
        for f in res_frames
    )


@pytest.mark.asyncio
async def test_c45_lead_reporting_schedule_run_defers_and_takes_zero_lead_turns_after_forward(
    tmp_path: Path,
) -> None:
    """C45: Lead-side result-first deferral on a lead-reporting schedule_run takes 0 lead model turns once team_services forwards."""

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    settings, custody_repo, custody_svc, published = _make_outbox_harness(
        tmp_path,
        "c45_lead_sched_run.db",
        now,
    )
    custody_svc._edges_fn = lambda: ("edge_main",)

    run_id = "sched_run_lead_c45"
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=run_id,
            root_task_id=run_id,
            parent_task_id=None,
            request_id="req_sched_c45",
            task_number=1,
            origin="schedule_run",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id=_uuid7_like(),
            authority_token=None,
            person_ref="pref_alice",
            schedule_id="sched_c45",
            objective_id=None,
            delivery_ref="dr_0123456789abcdef_c45",
            conversation_id="conv_sched_c45",
            copy_expires_at=now + timedelta(days=7),
            now=now,
            decisions_ahead_json=json.dumps([{"decision_id": "da_c45_res", "kind": DECISION_FORWARD_RESULT}]),
        )
    )
    custody_repo.process_claim(
        team_id=TEAM_EX,
        task_id=run_id,
        claimant_agent_id="worker_sched_1",
        claimant_runtime_id="rt_worker",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        claimant_session_id="sess_w1",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )

    manager = TaskManager(storage_settings=settings)
    admitted: list[Any] = []

    class _FakeInbox:
        async def admit_with_replay(self, env: Any, *, replay_admission: Any) -> ReplayStatus:
            _ = replay_admission
            admitted.append(env)
            return ReplayStatus.NEW

    lead_id = example_identity("team-services-1", "test-services-key-1", 2)
    fake_host = SimpleNamespace(
        identity_provider=lambda: lead_id,
        js=SimpleNamespace(publish=lambda *a, **k: None),
        team_id=TEAM_EX,
        storage_settings=settings,
    )
    agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM_EX,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=manager,
        deferred_inbox=_FakeInbox(),
    )
    bridge = build_agent_protocol1_work_bridge(
        agent,
        host=fake_host,
        on_admitted=lambda: None,
        inbox_ready=lambda: True,
        clock=lambda: now,
    )
    agent._protocol1_work_bridge = bridge

    result_body = {
        "task_id": run_id,
        "sequence": 1,
        "outcome": {
            "state": "completed",
            "custody_token": 1,
            "answer": {"form": "text", "text": "Nightly report complete."},
        },
    }
    lead_delivery = _fake_delivery(
        kind="task.result",
        body=result_body,
        cert_roles=("worker_host",),
        issuer_runtime="rt_worker",
        issuer_agent="worker_sched_1",
        agent_role="worker",
        audience_target="agent",
        audience_id="lead_1",
        receiver_scope="agent:lead_1",
        now=now,
    )
    team_delivery = _fake_delivery(
        kind="task.result",
        body=result_body,
        cert_roles=("worker_host",),
        issuer_runtime="rt_worker",
        issuer_agent="worker_sched_1",
        agent_role="worker",
        audience_target="team_services",
        audience_id=TEAM_EX,
        receiver_scope="team_services:work.team",
        now=now,
    )

    # 1) Lead receives worker task.result BEFORE team_services closes the schedule_run -> defers cleanly!
    with pytest.raises(DeferDelivery) as defer_exc:
        await bridge._handle_delegated_task_result(lead_delivery)
    assert defer_exc.value.reason == "awaiting_decision_ahead_verdict"
    assert admitted == []

    # 2) team_services processes work.team copy -> forwards to edge_main and marks run completed + forwarded!
    await custody_svc.handle_task_result_copy(team_delivery)
    rec_after = custody_repo.get(TEAM_EX, run_id)
    assert rec_after is not None and rec_after.state == "completed"
    assert rec_after.decision_ahead_result_forwarded is True
    res_frames = [frame for _s, frame in published]
    assert any(
        f["kind"] == "task.result"
        and f["audience"]["target"] == "edge"
        and f["audience"]["id"] == "edge_main"
        and f["body"]["task_id"] == run_id
        for f in res_frames
    )

    # 3) Redelivery to lead -> skips deferred_inbox (0 lead model turns!).
    st = await bridge._handle_delegated_task_result(lead_delivery)
    assert st is ReplayStatus.NEW
    assert admitted == []


@pytest.mark.asyncio
async def test_f3_declined_lead_reporting_schedule_run_forward_is_still_admitted_to_lead(
    tmp_path: Path,
) -> None:
    """F3: When forward_result_to_person declines forwarding on a lead-reporting schedule_run
    (e.g. missing delivery_ref), decision_ahead_result_forwarded stays False and the lead STILL admits the result."""

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    settings, custody_repo, custody_svc, published = _make_outbox_harness(
        tmp_path,
        "f3_declined_sched.db",
        now,
    )
    custody_svc._edges_fn = lambda: ("edge_main",)

    run_id = "sched_run_declined_f3"
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=run_id,
            root_task_id=run_id,
            parent_task_id=None,
            request_id="req_sched_f3",
            task_number=1,
            origin="schedule_run",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id=_uuid7_like(),
            authority_token=None,
            person_ref="pref_alice",
            schedule_id="sched_f3",
            objective_id=None,
            delivery_ref=None,  # Missing delivery_ref -> team_services MUST decline forwarding!
            conversation_id="conv_sched_f3",
            copy_expires_at=now + timedelta(days=7),
            now=now,
            decisions_ahead_json=json.dumps([{"decision_id": "da_f3_res", "kind": DECISION_FORWARD_RESULT}]),
        )
    )
    custody_repo.process_claim(
        team_id=TEAM_EX,
        task_id=run_id,
        claimant_agent_id="worker_sched_1",
        claimant_runtime_id="rt_worker",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        claimant_session_id="sess_w1",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )

    manager = TaskManager(storage_settings=settings)
    admitted: list[Any] = []

    class _FakeInbox:
        async def admit_with_replay(self, env: Any, *, replay_admission: Any) -> ReplayStatus:
            _ = replay_admission
            admitted.append(env)
            return ReplayStatus.NEW

    lead_id = example_identity("team-services-1", "test-services-key-1", 2)
    fake_host = SimpleNamespace(
        identity_provider=lambda: lead_id,
        js=SimpleNamespace(publish=lambda *a, **k: None),
        team_id=TEAM_EX,
        storage_settings=settings,
    )
    agent = SimpleNamespace(
        id="lead_1",
        team_id=TEAM_EX,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=manager,
        deferred_inbox=_FakeInbox(),
    )
    bridge = build_agent_protocol1_work_bridge(
        agent,
        host=fake_host,
        on_admitted=lambda: None,
        inbox_ready=lambda: True,
        clock=lambda: now,
    )
    agent._protocol1_work_bridge = bridge

    result_body = {
        "task_id": run_id,
        "sequence": 1,
        "outcome": {
            "state": "completed",
            "custody_token": 1,
            "answer": {"form": "text", "text": "Fallback report for lead."},
        },
    }
    team_delivery = _fake_delivery(
        kind="task.result",
        body=result_body,
        cert_roles=("worker_host",),
        issuer_runtime="rt_worker",
        issuer_agent="worker_sched_1",
        agent_role="worker",
        audience_target="team_services",
        audience_id=TEAM_EX,
        receiver_scope="team_services:work.team",
        now=now,
    )
    lead_delivery = _fake_delivery(
        kind="task.result",
        body=result_body,
        cert_roles=("worker_host",),
        issuer_runtime="rt_worker",
        issuer_agent="worker_sched_1",
        agent_role="worker",
        audience_target="agent",
        audience_id="lead_1",
        receiver_scope="agent:lead_1",
        now=now,
    )

    # 1) team_services closes the schedule_run as completed, but declines forwarding (no delivery_ref)!
    await custody_svc.handle_task_result_copy(team_delivery)
    rec_after = custody_repo.get(TEAM_EX, run_id)
    assert rec_after is not None and rec_after.state == "completed"
    assert rec_after.decision_ahead_result_forwarded is False
    assert published == []

    # 2) Lead receives worker task.result -> sees decision_ahead_result_forwarded is False -> ADMITS to inbox!
    st = await bridge._handle_delegated_task_result(lead_delivery)
    assert st is ReplayStatus.NEW
    assert len(admitted) == 1
    assert admitted[0].msg_content.task_id == run_id





