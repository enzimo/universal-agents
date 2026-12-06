"""Deterministic tests for Phase 4 Step 4 (A3): ``decisions_ahead`` validation, persistence, and code-only execution."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any, Optional
import uuid

import pytest
from pydantic import ValidationError

from custom_agents.protocol1_delegation import build_delegated_task_request_body
from custom_agents.protocol1_work import dispatch_agent_protocol1_outbound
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
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.wire.frame import body_model
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from storage.config import SqliteStorageSettings, StorageSettings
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
    DecisionAheadValidationError,
    normalize_model_decisions_ahead,
    parse_decisions_ahead,
    serialize_decisions_ahead,
    validate_decisions_ahead,
)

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
