"""Unit tests for Phase 4 Step 6 waiting-rule team settings, SettingsSection v28, and requester stand-ins (A1)."""

from __future__ import annotations

import contextlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Optional, cast, get_args
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from runtime_settings.instance_config import GatewayInstanceConfig
from config_loader import resolve_agent_type_settings
from custom_agents.protocol1_delegation import (
    build_delegated_task_request_body,
    build_task_progress_body,
    decode_task_progress,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    decode_task_request_envelope,
    dispatch_agent_protocol1_outbound,
)
from custom_agents.runtime_setting_registry import OPERATOR_ONLY_RUNTIME_SETTINGS
from custom_agents.structured_llm_messages import (
    ModelAgentTurnDecision,
    ModelDelegateTaskAction,
    ModelTaskRequestPayload,
)
from custom_agents.subtask_watchdog_runtime import evaluate_subtask_standins
from custom_agents.task_manager import TaskManager
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    MAX_CUTOFF_ABANDON_SECONDS,
    OFFLINE_ROSTER_AVAILABILITIES,
    STANDIN_STATE_ABANDONED,
    STANDIN_STATE_ACTIVE,
    STANDIN_STATE_OFFLINE_AS_EXPECTED,
    STANDIN_STATE_OVERDUE,
    STANDIN_STATE_QUIET,
    STANDIN_STATE_RESOLVED,
    STANDIN_STATE_SUPERSEDED,
    STANDIN_STATE_UNREACHABLE,
    LedgerVisibilityScope,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskUpsert,
    build_admission_work_ledger_changes,
    derive_standin_state,
    resolve_delegation_deadline,
)
from custom_agents.work_ledger_digest import build_work_ledger_digest
from custom_agents.work_ledger_effects import (
    FUTURE_STEP_EFFECT_OWNERS,
    build_ledger_effect_changes,
    verify_ledger_effect_registry_coverage,
)
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.models import WorkContextDeadline
from default_values import (
    AGENT_DEFAULTS,
    MAX_CHECKPOINT_INTERVAL_SECONDS,
    MAX_UNREACHABLE_OVERDUE_SECONDS,
    MIN_CHECKPOINT_INTERVAL_SECONDS,
    MIN_UNREACHABLE_OVERDUE_SECONDS,
    VALID_CUTOFF_DEADLINE_ACTIONS,
)
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes
from runtime_settings.agents import (
    CUTOFF_DEADLINE_RULES,
    AgentRuntimeDefaultsSettings,
    AgentRuntimeOverrideSettings,
)
from storage.config import SqliteStorageSettings, StorageSettings
from storage.runtime_state_repository import create_runtime_state_repository
from team_services.team_view import UNREACHABLE_ROSTER_AVAILABILITIES
from ua_kernel.transfer.format import SectionDocumentV1
from team_transfer.sections import upgrade_records
from team_transfer.settings import SettingsSection
from tests.task_work_support import TurnHost, bind_task
from custom_agents import turn_action_outbox_runtime


def test_cutoff_waiting_rule_defaults_and_projection(tmp_path: Path) -> None:
    """Decision 45 & 63 defaults validate cleanly and project to runtime settings."""

    assert AGENT_DEFAULTS.unreachable_overdue_seconds.value == 86_400
    assert AGENT_DEFAULTS.checkpoint_interval_seconds.value == 300
    assert AGENT_DEFAULTS.cutoff_deadline_action.value == "partial_result"
    assert MAX_UNREACHABLE_OVERDUE_SECONDS == 604_800
    assert MAX_CHECKPOINT_INTERVAL_SECONDS == 300
    assert VALID_CUTOFF_DEADLINE_ACTIONS == ("partial_result", "continue", "stop")

    defaults = AgentRuntimeDefaultsSettings()
    assert defaults.unreachable_overdue_seconds == 86_400
    assert defaults.checkpoint_interval_seconds == 300
    assert defaults.cutoff_deadline_action == "partial_result"

    cfg = GatewayInstanceConfig.create(
        instance_name="cutoff-defaults",
        instance_root=str(tmp_path / "inst"),
        team_id="team-cut",
        timezone="UTC",
    )
    resolved = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: cfg.model_dump(mode="python"))),
        "TeamArchitect",
    )
    assert resolved["unreachable_overdue_seconds"] == 86_400
    assert resolved["checkpoint_interval_seconds"] == 300
    assert resolved["cutoff_deadline_action"] == "partial_result"

    custom_raw = cfg.model_dump(mode="python")
    custom_raw["agent"]["unreachable_overdue_seconds"] = 7_200
    custom_raw["agent"]["checkpoint_interval_seconds"] = 120
    custom_raw["agent"]["cutoff_deadline_action"] = "stop"
    custom_resolved = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: custom_raw)),
        "TeamArchitect",
    )
    assert custom_resolved["unreachable_overdue_seconds"] == 7_200
    assert custom_resolved["checkpoint_interval_seconds"] == 120
    assert custom_resolved["cutoff_deadline_action"] == "stop"


@pytest.mark.parametrize(
    ("overrides", "expected_field", "expected_value"),
    [
        (
            {"unreachable_overdue_seconds": MIN_UNREACHABLE_OVERDUE_SECONDS},
            "unreachable_overdue_seconds",
            MIN_UNREACHABLE_OVERDUE_SECONDS,
        ),
        (
            {"unreachable_overdue_seconds": MAX_UNREACHABLE_OVERDUE_SECONDS},
            "unreachable_overdue_seconds",
            MAX_UNREACHABLE_OVERDUE_SECONDS,
        ),
        (
            {"checkpoint_interval_seconds": MIN_CHECKPOINT_INTERVAL_SECONDS},
            "checkpoint_interval_seconds",
            MIN_CHECKPOINT_INTERVAL_SECONDS,
        ),
        (
            {"checkpoint_interval_seconds": MAX_CHECKPOINT_INTERVAL_SECONDS},
            "checkpoint_interval_seconds",
            MAX_CHECKPOINT_INTERVAL_SECONDS,
        ),
        (
            {"cutoff_deadline_action": "partial_result"},
            "cutoff_deadline_action",
            "partial_result",
        ),
        (
            {"cutoff_deadline_action": "continue"},
            "cutoff_deadline_action",
            "continue",
        ),
        (
            {"cutoff_deadline_action": "stop"},
            "cutoff_deadline_action",
            "stop",
        ),
    ],
)
def test_cutoff_waiting_rule_settings_accept_inclusive_bounds(
    overrides: dict[str, Any],
    expected_field: str,
    expected_value: Any,
) -> None:
    cfg = AgentRuntimeDefaultsSettings(**overrides)
    assert getattr(cfg, expected_field) == expected_value


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("unreachable_overdue_seconds", 0),
        ("unreachable_overdue_seconds", -10),
        ("unreachable_overdue_seconds", MIN_UNREACHABLE_OVERDUE_SECONDS - 1),
        ("unreachable_overdue_seconds", MAX_UNREACHABLE_OVERDUE_SECONDS + 1),
        ("unreachable_overdue_seconds", True),
        ("unreachable_overdue_seconds", 86400.5),
        ("unreachable_overdue_seconds", "24h"),
        ("checkpoint_interval_seconds", 0),
        ("checkpoint_interval_seconds", MIN_CHECKPOINT_INTERVAL_SECONDS - 1),
        ("checkpoint_interval_seconds", MAX_CHECKPOINT_INTERVAL_SECONDS + 1),
        ("checkpoint_interval_seconds", False),
        ("checkpoint_interval_seconds", 60.5),
        ("cutoff_deadline_action", ""),
        ("cutoff_deadline_action", "abandon"),
        ("cutoff_deadline_action", "PARTIAL_RESULT"),
        ("cutoff_deadline_action", 123),
        ("cutoff_deadline_action", None),
    ],
)
def test_cutoff_waiting_rule_settings_reject_invalid_values(
    field_name: str,
    bad_value: Any,
) -> None:
    with pytest.raises(ValidationError):
        AgentRuntimeDefaultsSettings(**{field_name: bad_value})


@pytest.mark.parametrize(
    ("field_name", "sample_value"),
    [
        ("unreachable_overdue_seconds", 3600),
        ("checkpoint_interval_seconds", 60),
        ("cutoff_deadline_action", "stop"),
    ],
)
def test_cutoff_waiting_rule_settings_refused_in_per_type_overrides_and_operator_only(
    tmp_path: Path,
    field_name: str,
    sample_value: Any,
) -> None:
    assert f"agent.{field_name}" in OPERATOR_ONLY_RUNTIME_SETTINGS

    with pytest.raises(ValidationError, match=field_name):
        AgentRuntimeOverrideSettings.model_validate({field_name: sample_value})

    cfg = GatewayInstanceConfig.create(
        instance_name="cutoff-override",
        instance_root=str(tmp_path / "inst"),
        team_id="team-cut",
        timezone="UTC",
    )
    raw = cfg.model_dump(mode="python")
    raw["agent_types"] = {"ResearchWorker": {"agent": {field_name: sample_value}}}
    with pytest.raises(ValueError, match=field_name):
        resolve_agent_type_settings(
            cast(Any, SimpleNamespace(to_dict=lambda: raw)),
            "TeamArchitect",
        )


def test_settings_section_v28_upgrades_v27_and_schema_exports_cutoff_fields() -> None:
    assert SettingsSection.schema_version >= 28  # later versions upgrade v27 the same way
    doc_v27 = SectionDocumentV1(
        section="settings",
        schema_version=27,
        records=[
            {"path": ["agent", "steering_hold_seconds"], "value": 300},
            {"path": ["agent", "unreachable_overdue_seconds"], "value": 43_200},
        ],
    )
    upgraded = upgrade_records(doc_v27, SettingsSection.schema_version)
    assert upgraded == [
        {"path": ["agent", "steering_hold_seconds"], "value": 300},
        {"path": ["agent", "unreachable_overdue_seconds"], "value": 43_200},
    ]

    schema_path = Path("data/schemas/team-transfer/v1/GatewayInstanceConfig.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    agent_props = schema["$defs"]["AgentRuntimeDefaultsSettings"]["properties"]
    assert agent_props["unreachable_overdue_seconds"]["default"] == 86_400
    assert agent_props["checkpoint_interval_seconds"]["default"] == 300
    assert agent_props["cutoff_deadline_action"]["default"] == "partial_result"
    assert sorted(agent_props["cutoff_deadline_action"]["enum"]) == [
        "continue",
        "partial_result",
        "stop",
    ]


def test_cutoff_deadline_action_enum_matches_wire_model_c09() -> None:
    """C09: cutoff_deadline_action rules stay derived from and synced with WorkContextDeadline.rule."""

    wire_rules = set(get_args(WorkContextDeadline.model_fields["rule"].annotation))
    assert wire_rules == {"partial_result", "stop", "continue"}
    assert set(CUTOFF_DEADLINE_RULES) == wire_rules
    assert set(VALID_CUTOFF_DEADLINE_ACTIONS) == wire_rules


def _make_repo(tmp_path: Path, name: str = "runtime.db") -> Any:
    return create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))
    )


def _make_ledger(tmp_path: Path, *, agent_id: str = "lead-1") -> WorkLedger:
    repo = _make_repo(tmp_path)
    return WorkLedger(repository=repo, team_id="team-cut", owner_agent_id=agent_id)


@pytest.mark.parametrize(
    (
        "name",
        "label_state",
        "meta",
        "elapsed_seconds",
        "holder_reachable",
        "overdue_secs",
        "expected_state",
        "expected_wake",
    ),
    [
        (
            "active_recent_progress",
            "open",
            {"last_heard_at": "2026-12-01T10:00:00.000Z"},
            60,
            True,
            86_400,
            STANDIN_STATE_ACTIVE,
            False,
        ),
        (
            "quiet_reachable_host",
            "open",
            {"last_heard_at": "2026-12-01T10:00:00.000Z"},
            600,
            True,
            86_400,
            STANDIN_STATE_QUIET,
            False,
        ),
        (
            "unreachable_no_deadline_under_24h",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "unreachable_since": "2026-12-01T10:42:00.000Z",
            },
            3600 * 5,
            False,
            86_400,
            STANDIN_STATE_UNREACHABLE,
            False,
        ),
        (
            "unreachable_no_deadline_past_24h_overdue",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "unreachable_since": "2026-12-01T10:42:00.000Z",
                "standin_state": STANDIN_STATE_UNREACHABLE,
            },
            3600 * 25,
            False,
            86_400,
            STANDIN_STATE_OVERDUE,
            True,
        ),
        (
            "c04_deadline_3d_unreachable_25h_not_overdue_yet",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "unreachable_since": "2026-12-01T10:00:00.000Z",
                "deadline_at": "2026-12-04T10:00:00.000Z",
                "standin_state": STANDIN_STATE_UNREACHABLE,
            },
            3600 * 25,
            False,
            86_400,
            STANDIN_STATE_UNREACHABLE,
            False,
        ),
        (
            "c04_deadline_3d_past_deadline_is_overdue",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "unreachable_since": "2026-12-01T10:00:00.000Z",
                "deadline_at": "2026-12-04T10:00:00.000Z",
                "standin_state": STANDIN_STATE_UNREACHABLE,
            },
            3600 * 72 + 1,
            False,
            86_400,
            STANDIN_STATE_OVERDUE,
            True,
        ),
        (
            "c04_expected_offline_in_future_no_warning",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "expected_offline_until": "2026-12-01T18:00:00.000Z",
            },
            3600 * 4,
            False,
            86_400,
            STANDIN_STATE_OFFLINE_AS_EXPECTED,
            False,
        ),
        (
            "c04_expected_offline_passed_becomes_unreachable_not_immediately_overdue",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "expected_offline_until": "2026-12-01T18:00:00.000Z",
                "standin_state": STANDIN_STATE_OFFLINE_AS_EXPECTED,
            },
            3600 * 9,
            False,
            86_400,
            STANDIN_STATE_UNREACHABLE,
            False,
        ),
        (
            "c04_expected_offline_passed_plus_waiting_rule_becomes_overdue",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "expected_offline_until": "2026-12-01T18:00:00.000Z",
                "standin_state": STANDIN_STATE_UNREACHABLE,
            },
            3600 * 32 + 5,
            False,
            86_400,
            STANDIN_STATE_OVERDUE,
            True,
        ),
        (
            "c04_abandonment_at_exact_7_days_from_last_heard",
            "open",
            {
                "last_heard_at": "2026-12-01T10:00:00.000Z",
                "standin_state": STANDIN_STATE_OVERDUE,
            },
            MAX_CUTOFF_ABANDON_SECONDS,
            False,
            86_400,
            STANDIN_STATE_ABANDONED,
            True,
        ),
        (
            "terminal_resolved_stays_resolved",
            "resolved",
            {"last_heard_at": "2026-12-01T10:00:00.000Z"},
            MAX_CUTOFF_ABANDON_SECONDS * 2,
            False,
            86_400,
            STANDIN_STATE_RESOLVED,
            False,
        ),
        (
            "terminal_superseded_stays_superseded",
            "superseded",
            {"last_heard_at": "2026-12-01T10:00:00.000Z"},
            MAX_CUTOFF_ABANDON_SECONDS * 2,
            False,
            86_400,
            STANDIN_STATE_SUPERSEDED,
            False,
        ),
    ],
)
def test_derive_standin_state_table_driven_c04(
    name: str,
    label_state: str,
    meta: dict[str, Any],
    elapsed_seconds: int,
    holder_reachable: Optional[bool],
    overdue_secs: int,
    expected_state: str,
    expected_wake: bool,
) -> None:
    base = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    now = base + timedelta(seconds=elapsed_seconds)
    ev = derive_standin_state(
        label_state=label_state,
        metadata=meta,
        now=now,
        holder_reachable=holder_reachable,
        unreachable_overdue_seconds=overdue_secs,
        created_at=base,
    )
    assert ev.state == expected_state, f"case={name} got {ev}"
    assert ev.should_wake_lead is expected_wake, f"case={name} wake mismatch: {ev}"
    if name == "c04_expected_offline_passed_becomes_unreachable_not_immediately_overdue":
        assert ev.unreachable_since == datetime(2026, 12, 1, 18, 0, 0, tzinfo=timezone.utc)


def test_step6_ledger_effects_monotonic_progress_and_late_work(tmp_path: Path) -> None:
    coverage = verify_ledger_effect_registry_coverage()
    assert coverage["task.progress"] == "standin_progress"
    for step6_eff in (
        "standin_holder",
        "standin_progress",
        "standin_returned",
        "custody_confirmed",
        "custody_lost",
        "hold_account",
    ):
        assert step6_eff not in FUTURE_STEP_EFFECT_OWNERS

    ledger = _make_ledger(tmp_path)
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root-1",
                    root_task_id="root-1",
                    person_ref="alice",
                    state="open",
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-1",
                    summary="Draft report",
                    metadata={"holder": "worker-1"},
                ),
            ),
        ),
        durable=True,
    )

    cp_ref = {
        "sha256": "A" * 43,
        "size": 512,
        "media_type": "application/json",
        "name": "checkpoint-1.json",
    }
    prog_v2 = build_task_progress_body(
        task_id="sub-1",
        sequence=2,
        custody_token=1,
        status="Sections 1-3 drafted",
        state="working",
        checkpoint=cp_ref,
        assumptions=[{"assumption_id": "asm_1", "text": "Internal use only", "affects": ["sec_2"]}],
        held_actions=[
            {
                "action_id": "act_1",
                "action_type": "send_email",
                "summary": "Hold publish until custody confirmed",
                "state": "held",
            }
        ],
        expected_finish="2026-12-01T14:00:00.000Z",
        steering_seen="steer-1",
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            prog_v2,
            event_id="prog-2",
            task_id="root-1",
            root_task_id="root-1",
            person_ref="alice",
            sender_agent_id="worker-1",
            now="2026-12-01T11:00:00.000Z",
        ),
        durable=True,
    )

    # Out-of-order older sequence 1 under same custody_token must be ignored.
    prog_v1_late = build_task_progress_body(
        task_id="sub-1",
        sequence=1,
        custody_token=1,
        status="Stale outline",
        state="working",
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            prog_v1_late,
            event_id="prog-1-late",
            task_id="root-1",
            root_task_id="root-1",
            person_ref="alice",
            sender_agent_id="worker-1",
            now="2026-12-01T11:05:00.000Z",
        ),
        durable=True,
    )

    lbl = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-1", task_id="root-1")
    assert lbl is not None
    assert lbl.metadata["progress_sequence"] == 2
    assert lbl.metadata["last_progress_status"] == "Sections 1-3 drafted"
    assert lbl.metadata["checkpoint_ref"] == cp_ref
    assert lbl.metadata["assumptions"][0]["text"] == "Internal use only"
    assert lbl.metadata["held_actions"][0]["state"] == "held"
    assert lbl.metadata["expected_finish"] == "2026-12-01T14:00:00.000Z"

    # ledger.fact(late_work) attaches late_work without closing/auto-adopting the stand-in.
    late_fact = {
        "fact_id": "fact-lw-1",
        "task_id": "sub-1",
        "fact": {
            "type": "late_work",
            "former_holder": "worker-1",
            "message_id": "0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5a6b",
        },
    }
    ledger.apply_changes(
        build_ledger_effect_changes(
            "ledger.fact",
            late_fact,
            event_id="fact-lw-1",
            task_id="root-1",
            root_task_id="root-1",
            person_ref="alice",
            now="2026-12-01T12:00:00.000Z",
        ),
        durable=True,
    )
    # Duplicate record_standin_late_work with same message_id merges cleanly (C05 dedupe).
    lbl_after = ledger.record_standin_late_work(
        parent_task_id="root-1",
        subtask_id="sub-1",
        message_id="0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5a6b",
        former_holder="worker-1",
        summary="Completed draft from worker-1",
        person_ref="alice",
    )
    assert lbl_after is not None
    assert lbl_after.is_open is True
    assert len(lbl_after.metadata["late_work"]) == 1
    assert lbl_after.metadata["late_work"][0]["summary"] == "Completed draft from worker-1"


@pytest.mark.asyncio
async def test_watchdog_standins_digest_and_selective_lead_waking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C10: Stand-in watchdog wakes a real WAITING parent via wake_parent_for_decision, respects busy lanes, and wakes once per transition."""

    manager = TaskManager(db_path=str(tmp_path / "wdog.db"))
    manager.set_owner_identity("lead-1", "lead-1", "team-cut", "TeamArchitect")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    manager.add_task(
        Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Root work"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply"),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="alice",
    )
    manager.update_main_task_state("root-1", ProgressState.IN_PROGRESS, format_timestamp(t0))
    for child_id, stmt in (("sub-offline", "Laptop analysis"), ("sub-overdue", "Urgent audit")):
        manager.add_subtask(
            "root-1",
            Task(task_id=child_id, parent_task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement=stmt),
            MessageHeader(from_agent_id="lead-1", to_routing_path="team-cut_Worker"),
            MessageMeta(to_named_agent_type="Worker"),
        )
    manager.update_main_task_state("root-1", ProgressState.WAITING, format_timestamp(t0))

    ledger = WorkLedger(repository=manager.runtime_state_store, team_id="team-cut", owner_agent_id="lead-1")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root-1",
                    root_task_id="root-1",
                    person_ref="alice",
                    state="open",
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-offline",
                    summary="Laptop analysis",
                    metadata={
                        "holder": "worker-laptop",
                        "delegated_at": format_timestamp(t0),
                        "last_heard_at": format_timestamp(t0),
                        "expected_offline_until": format_timestamp(t0 + timedelta(hours=8)),
                        "last_progress_status": "Sections 1-3 drafted",
                        "expected_finish": format_timestamp(t0 + timedelta(hours=10)),
                        "assumptions": [{"assumption_id": "a1", "text": "Use Q4 data"}],
                        "pending_steering_unreceived": True,
                    },
                ),
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-overdue",
                    summary="Urgent audit",
                    metadata={
                        "holder": "worker-gone",
                        "delegated_at": format_timestamp(t0),
                        "last_heard_at": format_timestamp(t0),
                        "unreachable_since": format_timestamp(t0 + timedelta(minutes=42)),
                    },
                ),
            ),
        ),
        durable=True,
    )

    lanes = AgentExecutionLanes()

    @contextlib.asynccontextmanager
    async def _scope(lane: str = MAIN_LANE) -> AsyncIterator[None]:
        async with lanes.hold(lane):
            yield

    agent = TurnHost(
        id="lead-1",
        name="lead-1",
        team_id="team-cut",
        is_team_lead=True,
        task_manager=manager,
        agent_settings={"unreachable_overdue_seconds": 86_400},
        _logger=logging.getLogger("standin-wake-test"),
    )
    agent._execution_lanes = lanes
    agent._execution_scope = _scope

    resumed_calls: list[tuple[str, str]] = []

    async def _fake_resume(_agent: Any, parent: Any, directive: str) -> None:
        resumed_calls.append((parent.task.task_id, directive))

    monkeypatch.setattr("custom_agents.task_resume_runtime.resume_task_with_directive", _fake_resume)

    class _FakeRoster:
        def cache_age_seconds(self, *, now: Optional[datetime] = None) -> float:
            _ = now
            return 1.0

        def roster_agent(self, agent_id: str) -> Any:
            return SimpleNamespace(agent=agent_id, display_name=agent_id, availability="offline")

    # At +4h: laptop is offline_as_expected, worker-gone is unreachable (<24h) -> zero wakes!
    res1 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(hours=4),
        team_view_reader=_FakeRoster(),
    )
    assert res1.woken_parent_task_ids == ()
    assert res1.overdue_subtask_ids == ()
    assert resumed_calls == []
    parent_info = manager.get_task_info("root-1")
    assert parent_info is not None and parent_info.state == ProgressState.WAITING

    digest = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(verified_person_ref="alice", is_team_lead=True, current_task_id="root-1"),
        execution_task_id="root-1",
        now=t0 + timedelta(hours=4),
    )
    assert "offline as expected until" in digest.text
    assert "unreachable since 2026-12-01T10:42:00.000Z" in digest.text
    assert "Sections 1-3 drafted" in digest.text
    assert "assumptions=1" in digest.text
    assert "steering not yet received" in digest.text

    # At +25h while parent's lane is BUSY: state updates to overdue and wake_owed_reason is saved,
    # but wake is deferred until the lane frees up (never lost!).
    async with lanes.hold(MAIN_LANE):
        res_busy = await evaluate_subtask_standins(
            agent,
            now=t0 + timedelta(hours=25),
            team_view_reader=_FakeRoster(),
        )
    assert res_busy.woken_parent_task_ids == ()
    assert "sub-overdue" in res_busy.overdue_subtask_ids
    assert resumed_calls == []
    overdue_lbl = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-overdue", task_id="root-1")
    assert overdue_lbl is not None and overdue_lbl.metadata.get("wake_owed_reason")

    # Next pass with lane free: parent actually wakes via wake_parent_for_decision, then returns to WAITING.
    res2 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(hours=25, minutes=1),
        team_view_reader=_FakeRoster(),
    )
    assert res2.woken_parent_task_ids == ("root-1",)
    assert len(resumed_calls) == 1
    assert resumed_calls[0][0] == "root-1"
    assert "S2" in resumed_calls[0][1]
    assert "unreachable_past_waiting_rule" in resumed_calls[0][1]
    parent_after = manager.get_task_info("root-1")
    assert parent_after is not None and parent_after.state == ProgressState.WAITING
    overdue_lbl_after = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-overdue", task_id="root-1")
    assert overdue_lbl_after is not None and overdue_lbl_after.metadata.get("wake_owed_reason") is None

    # Re-evaluating at +26h does NOT re-wake lead for the same overdue state.
    res3 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(hours=26),
        team_view_reader=_FakeRoster(),
    )
    assert res3.woken_parent_task_ids == ()
    assert len(resumed_calls) == 1

    # When late work arrives on S1, parent wakes ONCE with late_work directive.
    ledger.record_standin_late_work(
        parent_task_id="root-1",
        subtask_id="sub-offline",
        message_id="0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5a77",
        former_holder="worker-laptop",
        summary="Late laptop draft",
        now=t0 + timedelta(hours=26, minutes=10),
    )
    res_lw = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(hours=26, minutes=15),
        team_view_reader=_FakeRoster(),
    )
    assert res_lw.woken_parent_task_ids == ("root-1",)
    assert len(resumed_calls) == 2
    assert "S1" in resumed_calls[1][1] and "late_work" in resumed_calls[1][1]

    # Repeat pass does not re-wake for the already-notified late work.
    res_lw2 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(hours=26, minutes=20),
        team_view_reader=_FakeRoster(),
    )
    assert res_lw2.woken_parent_task_ids == ()
    assert len(resumed_calls) == 2

    # At +7d: both subtasks reach 7-day abandonment -> wakes lead ONCE even if lane was busy on exact crossing.
    async with lanes.hold(MAIN_LANE):
        res_ab_busy = await evaluate_subtask_standins(
            agent,
            now=t0 + timedelta(days=7),
            team_view_reader=_FakeRoster(),
        )
    assert res_ab_busy.woken_parent_task_ids == ()
    assert set(res_ab_busy.abandoned_subtask_ids) == {"sub-offline", "sub-overdue"}
    assert len(resumed_calls) == 2

    res4 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(days=7, minutes=1),
        team_view_reader=_FakeRoster(),
    )
    assert res4.woken_parent_task_ids == ("root-1",)
    assert len(resumed_calls) == 3
    assert "past_7_day_cutoff" in resumed_calls[2][1]

    # Final repeat pass does not re-wake.
    res5 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(days=7, minutes=2),
        team_view_reader=_FakeRoster(),
    )
    assert res5.woken_parent_task_ids == ()
    assert len(resumed_calls) == 3


def test_delegation_work_deadline_and_expected_offline_round_trip_c03() -> None:
    """C03: Outgoing task.request carries work.deadline {at, rule} and expected_offline_until and decodes back."""

    deadline_dt = datetime(2026, 12, 2, 18, 0, 0, tzinfo=timezone.utc)
    offline_dt = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
    body = build_delegated_task_request_body(
        task_id="sub-dl-1",
        target_kind="agent",
        target_id="worker-laptop",
        instructions="Prepare offline summary",
        root_task_id="root-dl-1",
        parent_task_id="root-dl-1",
        reply_target="agent",
        reply_id="lead-1",
        deadline_at=deadline_dt,
        expected_offline_until=offline_dt,
    )
    assert body["work"]["deadline"] == {
        "at": "2026-12-02T18:00:00.000Z",
        "rule": "partial_result",
    }
    assert body["work"]["expected_offline_until"] == "2026-12-01T20:00:00.000Z"

    from tests.team_services_support import make_test_verified_frame

    fake_verified = make_test_verified_frame(
        "task.request",
        body,
        frame=SimpleNamespace(
            kind="task.request",
            message_id="0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5a6c",
            idempotency_key="task.request:" + "B" * 43,
            issuer=SimpleNamespace(agent="lead-1", runtime="rt-lead"),
        ),
        certificate=SimpleNamespace(roles=("lead_host",)),
        authority=None,
    )
    decoded = decode_task_request_envelope(
        cast(Any, fake_verified),
        receiver_agent_id="worker-laptop",
    )
    assert decoded.deadline_at == "2026-12-02T18:00:00.000Z"
    assert decoded.deadline_rule == "partial_result"
    assert decoded.expected_offline_until == "2026-12-01T20:00:00.000Z"

    # Admission WorkLedger changes persist deadline_at + deadline_rule into WorkLedgerTaskUpsert.
    fake_task_info = SimpleNamespace(
        task=decoded.envelope.msg_content,
        header=decoded.envelope.msg_header,
        meta=decoded.envelope.msg_meta,
        owner_person_id="alice",
        protocol1_root_task_id="root-dl-1",
    )
    changes = build_admission_work_ledger_changes(
        fake_task_info,
        deadline_at=decoded.deadline_at,
        deadline_rule=decoded.deadline_rule,
    )
    assert changes is not None
    assert changes.task_upserts[0].deadline_at == "2026-12-02T18:00:00.000Z"
    assert changes.task_upserts[0].deadline_rule == "partial_result"

    # Also verify decode_task_progress round-trips all Step 6 fields cleanly.
    prog_body = build_task_progress_body(
        task_id="sub-dl-1",
        sequence=3,
        custody_token=2,
        status="Drafting final chart",
        state="holding",
        checkpoint={
            "sha256": "C" * 43,
            "size": 128,
            "media_type": "application/json",
            "name": "cp3.json",
        },
        assumptions=[{"assumption_id": "a1", "text": "Assume USD", "affects": ["totals"]}],
        held_actions=[
            {"action_id": "h1", "action_type": "post_report", "summary": "Held publish", "state": "held"}
        ],
        expected_finish=deadline_dt,
        steering_seen="steer-9",
    )
    prog_verified = make_test_verified_frame(
        "task.progress",
        prog_body,
        frame=SimpleNamespace(kind="task.progress", issuer=SimpleNamespace(agent="worker-laptop", runtime="rt-lap")),
    )
    dec_prog = decode_task_progress(cast(Any, prog_verified))
    assert dec_prog.sequence == 3
    assert dec_prog.custody_token == 2
    assert dec_prog.checkpoint is not None and dec_prog.checkpoint["name"] == "cp3.json"
    assert dec_prog.assumptions[0]["assumption_id"] == "a1"
    assert dec_prog.held_actions[0]["state"] == "held"
    assert dec_prog.expected_finish == "2026-12-02T18:00:00.000Z"
    assert dec_prog.steering_seen == "steer-9"


@pytest.mark.asyncio
async def test_send_delegated_task_request_path_propagates_deadline_and_persists_standin_c03(
    tmp_path: Path,
) -> None:
    """C03: Real dispatch_agent_protocol1_outbound -> send_delegated_task_request emits deadline + offline window."""

    repo = _make_repo(tmp_path, "send.db")
    ledger = WorkLedger(repository=repo, team_id="team-cut", owner_agent_id="lead-1")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root-send-1",
                    root_task_id="root-send-1",
                    person_ref="alice",
                    state="open",
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-send-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-send-1",
                    summary="Offline laptop run",
                    metadata={"holder": "worker-laptop"},
                ),
            ),
        ),
        durable=True,
    )

    captured: list[dict[str, Any]] = []

    async def _fake_enqueue_and_publish(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return SimpleNamespace(
            status="published",
            message_id="0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5a99",
            idempotency_key="task.request:test",
            entry=None,
            error=None,
        )

    bridge = AgentProtocol1WorkBridge(
        team_id="team-cut",
        agent_id="lead-1",
        outbox=cast(Any, SimpleNamespace(enqueue_and_publish=_fake_enqueue_and_publish)),
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=lambda: cast(Any, SimpleNamespace(installation="inst-1")),
        on_task_request=cast(Any, lambda _req: None),
        runtime_state_store=repo,
    )
    bridge._enqueue_and_publish_checked = _fake_enqueue_and_publish  # type: ignore[method-assign]

    task = Task(
        task_id="sub-send-1",
        task_type=MessageMetaType.REQUEST,
        parent_task_id="root-send-1",
        problem_statement="Analyze Q4 data offline",
    )
    meta = MessageMeta(root_task_id="root-send-1")
    envelope = MessageEnvelope(
        msg_header=MessageHeader(sender="lead-1", recipient="worker-laptop"),
        msg_content=task,
        msg_meta=meta,
    )
    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-cut",
        agent_settings={"cutoff_deadline_action": "stop"},
        _protocol1_work_bridge=bridge,
    )

    deadline_dt = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)
    offline_dt = datetime(2026, 12, 2, 6, 0, 0, tzinfo=timezone.utc)
    handled = await dispatch_agent_protocol1_outbound(
        fake_agent,
        envelope=envelope,
        routing_key="agent.worker-laptop",
        deadline_at=deadline_dt,
        expected_offline_until=offline_dt,
    )
    assert handled is True
    assert len(captured) == 1
    wire_work = captured[0]["body"]["work"]
    assert wire_work["deadline"] == {"at": "2026-12-03T12:00:00.000Z", "rule": "stop"}
    assert wire_work["expected_offline_until"] == "2026-12-02T06:00:00.000Z"

    lbl = ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub-send-1",
        task_id="root-send-1",
    )
    assert lbl is not None
    assert lbl.metadata["deadline_at"] == "2026-12-03T12:00:00.000Z"
    assert lbl.metadata["deadline_rule"] == "stop"
    assert lbl.metadata["expected_offline_until"] == "2026-12-02T06:00:00.000Z"


def test_late_work_decision_cannot_revert_to_pending_c12(tmp_path: Path) -> None:
    """C12: Redelivered record_standin_late_work or ledger.fact(late_work) never reverts an already-decided item."""

    ledger = _make_ledger(tmp_path)
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    msg_id = "0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5b01"
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-c12", root_task_id="root-c12", person_ref="alice", state="open"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-c12",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-c12",
                    summary="Report",
                    metadata={"holder": "worker-2"},
                ),
            ),
        ),
        durable=True,
    )

    ledger.record_standin_late_work(
        parent_task_id="root-c12",
        subtask_id="sub-c12",
        message_id=msg_id,
        former_holder="worker-1",
        summary="Draft from worker-1",
        now=t0,
    )
    ledger.resolve_standin_late_work(
        parent_task_id="root-c12",
        subtask_id="sub-c12",
        message_id=msg_id,
        resolution="dropped",
        note="Superseded by worker-2",
        now=t0 + timedelta(minutes=5),
    )

    # Redelivered record_standin_late_work must keep status='dropped'.
    lbl_after_direct = ledger.record_standin_late_work(
        parent_task_id="root-c12",
        subtask_id="sub-c12",
        message_id=msg_id,
        former_holder="worker-1",
        summary="Redelivered draft",
        now=t0 + timedelta(minutes=10),
    )
    assert lbl_after_direct is not None
    assert lbl_after_direct.metadata["late_work"][0]["status"] == "dropped"
    assert lbl_after_direct.metadata["late_work"][0]["resolution_note"] == "Superseded by worker-2"

    # Redelivered ledger.fact(late_work) must also keep status='dropped' and never reappear in digest.
    ledger.apply_changes(
        build_ledger_effect_changes(
            "ledger.fact",
            {
                "fact_id": "fact-lw-redeliv",
                "task_id": "sub-c12",
                "fact": {"type": "late_work", "former_holder": "worker-1", "message_id": msg_id},
            },
            event_id="fact-lw-redeliv",
            task_id="root-c12",
            root_task_id="root-c12",
            person_ref="alice",
            now=format_timestamp(t0 + timedelta(minutes=15)),
        ),
        durable=True,
    )
    lbl_after_fact = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c12", task_id="root-c12")
    assert lbl_after_fact is not None
    assert lbl_after_fact.metadata["late_work"][0]["status"] == "dropped"

    digest = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(verified_person_ref="alice", is_team_lead=True, current_task_id="root-c12"),
        execution_task_id="root-c12",
        now=t0 + timedelta(minutes=20),
    )
    assert "Late work awaiting decision" not in digest.text


def test_reassign_and_claim_reset_progress_sequence_c13(tmp_path: Path) -> None:
    """C13: Reassignment / new holder claim resets progress_sequence so new holder seq=1 is accepted while old token is rejected."""

    ledger = _make_ledger(tmp_path)
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-c13", root_task_id="root-c13", person_ref="alice", state="open"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-c13",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-c13",
                    summary="Long run",
                    metadata={"holder": "worker-1"},
                ),
            ),
        ),
        durable=True,
    )

    # Old holder reaches (token=1, seq=17).
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            build_task_progress_body(task_id="sub-c13", sequence=17, custody_token=1, status="1/17", state="working"),
            event_id="p-1-17",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-1",
            now=format_timestamp(t0),
        ),
        durable=True,
    )
    # Reassign to worker-2 with custody_token=2.
    ledger.mark_standin_superseded(
        parent_task_id="root-c13",
        subtask_id="sub-c13",
        old_holder="worker-1",
        new_holder="worker-2",
        new_custody_token=2,
        now=t0 + timedelta(minutes=5),
    )

    # Stale old-holder progress (1, 18) must still be ignored.
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            build_task_progress_body(task_id="sub-c13", sequence=18, custody_token=1, status="stale 1/18", state="working"),
            event_id="p-1-18",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-1",
            now=format_timestamp(t0 + timedelta(minutes=6)),
        ),
        durable=True,
    )
    lbl_stale = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c13", task_id="root-c13")
    assert lbl_stale is not None
    assert lbl_stale.metadata["custody_token"] == 2
    assert lbl_stale.metadata["progress_sequence"] == 0
    assert lbl_stale.metadata["last_progress_status"] == "1/17"

    # New holder's first progress (2, 1) MUST be applied!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            build_task_progress_body(task_id="sub-c13", sequence=1, custody_token=2, status="2/1 resumed", state="working"),
            event_id="p-2-1",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-2",
            now=format_timestamp(t0 + timedelta(minutes=7)),
        ),
        durable=True,
    )
    lbl_new = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c13", task_id="root-c13")
    assert lbl_new is not None
    assert lbl_new.metadata["custody_token"] == 2
    assert lbl_new.metadata["progress_sequence"] == 1
    assert lbl_new.metadata["last_progress_status"] == "2/1 resumed"

    # C18: Real TaskClaimedBody (claim_id, task_id, parent_task_id, recovered) arrives BEFORE
    # ledger.fact(custody_confirmed). Holder switches to worker-3, progress_sequence stays at 1
    # (not reset without token advance), and former holder's (2, 2) is ignored as non-holder noise.
    from custom_messages.wire.models import TaskClaimedBody

    real_claim = TaskClaimedBody(
        claim_id="clm-3",
        task_id="sub-c13",
        parent_task_id="root-c13",
        recovered=False,
    ).model_dump(mode="json", exclude_none=True)
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.claimed",
            real_claim,
            event_id="claim-3",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-3",
            now=format_timestamp(t0 + timedelta(minutes=8)),
        ),
        durable=True,
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            build_task_progress_body(task_id="sub-c13", sequence=2, custody_token=2, status="stale 2/2", state="working"),
            event_id="p-2-2-former",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-2",
            now=format_timestamp(t0 + timedelta(minutes=8, seconds=10)),
        ),
        durable=True,
    )
    lbl_pre_confirm = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c13", task_id="root-c13")
    assert lbl_pre_confirm is not None
    assert lbl_pre_confirm.metadata["holder"] == "worker-3"
    assert lbl_pre_confirm.metadata["last_progress_status"] == "2/1 resumed"

    # Now ledger.fact(custody_confirmed) advances custody_token=3 -> resets progress_sequence=0 -> (3, 1) applies!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "ledger.fact",
            {
                "fact_id": "fact-cc-3",
                "task_id": "sub-c13",
                "fact": {"type": "custody_confirmed", "holder": "worker-3", "custody_token": 3},
            },
            event_id="fact-cc-3",
            task_id="root-c13",
            root_task_id="root-c13",
            now=format_timestamp(t0 + timedelta(minutes=8, seconds=30)),
        ),
        durable=True,
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            build_task_progress_body(task_id="sub-c13", sequence=1, custody_token=3, status="3/1 fresh", state="working"),
            event_id="p-3-1",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-3",
            now=format_timestamp(t0 + timedelta(minutes=9)),
        ),
        durable=True,
    )
    lbl_third = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c13", task_id="root-c13")
    assert lbl_third is not None
    assert lbl_third.metadata["custody_token"] == 3
    assert lbl_third.metadata["progress_sequence"] == 1
    assert lbl_third.metadata["last_progress_status"] == "3/1 fresh"

    # Reverse arrival order: ledger.fact(custody_confirmed, token=4) arrives BEFORE task.claimed -> (4, 1) applies!
    ledger.apply_changes(
        build_ledger_effect_changes(
            "ledger.fact",
            {
                "fact_id": "fact-cc-4",
                "task_id": "sub-c13",
                "fact": {"type": "custody_confirmed", "holder": "worker-4", "custody_token": 4},
            },
            event_id="fact-cc-4",
            task_id="root-c13",
            root_task_id="root-c13",
            now=format_timestamp(t0 + timedelta(minutes=10)),
        ),
        durable=True,
    )
    real_claim_4 = TaskClaimedBody(
        claim_id="clm-4",
        task_id="sub-c13",
        parent_task_id="root-c13",
        recovered=False,
    ).model_dump(mode="json", exclude_none=True)
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.claimed",
            real_claim_4,
            event_id="claim-4",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-4",
            now=format_timestamp(t0 + timedelta(minutes=10, seconds=5)),
        ),
        durable=True,
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.progress",
            build_task_progress_body(task_id="sub-c13", sequence=1, custody_token=4, status="4/1 reverse", state="working"),
            event_id="p-4-1",
            task_id="root-c13",
            root_task_id="root-c13",
            sender_agent_id="worker-4",
            now=format_timestamp(t0 + timedelta(minutes=10, seconds=10)),
        ),
        durable=True,
    )
    lbl_fourth = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c13", task_id="root-c13")
    assert lbl_fourth is not None
    assert lbl_fourth.metadata["custody_token"] == 4
    assert lbl_fourth.metadata["progress_sequence"] == 1
    assert lbl_fourth.metadata["last_progress_status"] == "4/1 reverse"


@pytest.mark.asyncio
async def test_reachability_uncaught_up_and_missing_roster_and_heartbeat_fallback_c14(tmp_path: Path) -> None:
    """C14: Uncaught-up or missing roster entries never falsely mark unreachable; missing reader falls back to heartbeats."""

    assert OFFLINE_ROSTER_AVAILABILITIES == UNREACHABLE_ROSTER_AVAILABILITIES
    assert UNREACHABLE_ROSTER_AVAILABILITIES == frozenset({"offline", "exiting"})

    repo = _make_repo(tmp_path, "c14.db")
    ledger = WorkLedger(repository=repo, team_id="team-cut", owner_agent_id="lead-1")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-c14", root_task_id="root-c14", person_ref="alice", state="open"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-c14",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-c14",
                    summary="Remote or new worker task",
                    metadata={"holder": "remote-worker", "last_heard_at": format_timestamp(t0)},
                ),
            ),
        ),
        durable=True,
    )
    agent = SimpleNamespace(
        id="lead-1",
        team_id="team-cut",
        is_team_lead=True,
        task_manager=SimpleNamespace(runtime_state_store=repo),
        agent_settings={"unreachable_overdue_seconds": 86_400},
        _logger=logging.getLogger("c14-test"),
    )

    # 1. Uncaught-up TeamViewReader (cache_age_seconds() is None) -> NO false unreachable_since.
    class _UncaughtUpReader:
        def cache_age_seconds(self, *, now: Optional[datetime] = None) -> Optional[float]:
            _ = now
            return None

        def roster_agent(self, _agent_id: str) -> Any:
            return None

    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=10), team_view_reader=_UncaughtUpReader())
    lbl1 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c14", task_id="root-c14")
    assert lbl1 is not None
    assert lbl1.metadata["standin_state"] == STANDIN_STATE_QUIET
    assert lbl1.metadata.get("unreachable_since") is None

    # 2. Caught-up reader missing the entry even after refresh (e.g. remote installation) -> NO false unreachable_since.
    refresh_calls: list[tuple[str, bool]] = []

    class _MissingEntryReader:
        def cache_age_seconds(self, *, now: Optional[datetime] = None) -> float:
            _ = now
            return 2.0

        def roster_agent(self, _agent_id: str) -> Any:
            return None

        async def lookup_roster_agent(self, agent_id: str, *, refresh: bool = False) -> Any:
            refresh_calls.append((agent_id, refresh))
            return None

    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=20), team_view_reader=_MissingEntryReader())
    assert refresh_calls == [("remote-worker", True)]
    lbl2 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c14", task_id="root-c14")
    assert lbl2 is not None
    assert lbl2.metadata["standin_state"] == STANDIN_STATE_QUIET
    assert lbl2.metadata.get("unreachable_since") is None

    # 3. Missing TeamViewReader falls back to local AgentStateStore stale heartbeat -> marks unreachable!
    stale_status = AgentStatus(
        team_id="team-cut",
        named_agent_type="Worker",
        self_id="remote-worker",
        is_paused=False,
        name="remote-worker",
        agent_role="worker",
        status_type=MessageMetaType.RESPONSE,
        is_exiting=False,
        last_seen_at=format_timestamp(t0),
    )
    agent._agent_state_store = SimpleNamespace(get_by_id=lambda aid: stale_status if aid == "remote-worker" else None)
    await evaluate_subtask_standins(agent, now=t0 + timedelta(hours=1), team_view_reader=None)
    lbl3 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-c14", task_id="root-c14")
    assert lbl3 is not None
    assert lbl3.metadata["standin_state"] == STANDIN_STATE_UNREACHABLE
    assert lbl3.metadata.get("unreachable_since") == format_timestamp(t0)


@pytest.mark.asyncio
async def test_turn_action_outbox_delegation_populates_deadline_and_inherits_parent_c11(
    tmp_path: Path,
) -> None:
    """C11: Real turn-action outbox delegation populates work.deadline + expected_offline_until and inherits/clamps parent deadline."""

    from custom_agents.strands_agent import UniversalAgent

    manager = TaskManager(db_path=str(tmp_path / "outbox_c11.db"))
    manager.set_owner_identity("lead-c11", "lead-c11", "team-c11", "TeamArchitect")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    parent_deadline = "2026-12-03T18:00:00.000Z"
    parent_task = Task(
        task_id="parent-c11",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Parent research with deadline",
    )
    parent_header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply")
    parent_meta = MessageMeta(
        from_agent_name="user",
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=True,
        msg_correlation_id="corr-c11",
        conversation_id="conv-c11",
    )
    assert manager.add_task(parent_task, parent_header, parent_meta, owner_person_id="alice")
    assert manager.get_next_task_to_process() == "parent-c11"
    assert manager.update_main_task_state("parent-c11", ProgressState.IN_PROGRESS, format_timestamp(t0))

    # Persist parent task deadline in WorkLedger (as admission does when parent arrived with work.deadline).
    ledger = WorkLedger(repository=manager.runtime_state_store, team_id="team-c11", owner_agent_id="lead-c11")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="parent-c11",
                    root_task_id="parent-c11",
                    person_ref="alice",
                    state="open",
                    deadline_at=parent_deadline,
                    deadline_rule="stop",
                ),
            )
        ),
        durable=True,
    )

    captured_sends: list[dict[str, Any]] = []

    async def _fake_enqueue_and_publish(**kwargs: Any) -> Any:
        captured_sends.append(kwargs)
        return SimpleNamespace(
            status="published",
            message_id=f"0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5c{len(captured_sends):02d}",
            idempotency_key=f"task.request:c11:{len(captured_sends)}",
            entry=None,
            error=None,
        )

    bridge = AgentProtocol1WorkBridge(
        team_id="team-c11",
        agent_id="lead-c11",
        outbox=cast(Any, SimpleNamespace(enqueue_and_publish=_fake_enqueue_and_publish)),
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=lambda: cast(Any, SimpleNamespace(installation="inst-1")),
        on_task_request=cast(Any, lambda _req: None),
        runtime_state_store=manager.runtime_state_store,
    )
    bridge._enqueue_and_publish_checked = _fake_enqueue_and_publish  # type: ignore[method-assign]

    with (
        patch("custom_agents.strands_agent.Agent"),
        patch("custom_agents.strands_agent.UniversalAgent._configure_model", return_value=MagicMock()),
    ):
        agent: Any = UniversalAgent(  # type: ignore[no-untyped-call]
            id="lead-c11",
            role="Manager",
            tools=[],
            team_id="team-c11",
            named_agent_type="TeamArchitect",
            is_team_lead=True,
            task_manager=manager,
            instance_root=str(tmp_path / "inst"),
        )
    agent.named_agent_type_queue_map["WebResearchAgent"] = "team-c11_WebResearchAgent"
    agent.team_comms = SimpleNamespace(send_message=AsyncMock(return_value=1))
    agent._protocol1_work_bridge = bridge

    # Batch with 3 delegations:
    # 1. Explicit deadline earlier than parent + explicit expected_offline_until.
    # 2. No deadline specified -> inherits parent's deadline_at + deadline_rule ('stop').
    # 3. Deadline LATER than parent -> clamped to parent's deadline_at.
    model_decision = ModelAgentTurnDecision(
        actions=[
            ModelDelegateTaskAction(
                task=ModelTaskRequestPayload(problem_statement="Offline laptop task"),
                target_named_agent_type="WebResearchAgent",
                deadline_at="2026-12-02T12:00:00Z",
                deadline_rule="partial_result",
                expected_offline_until="2026-12-02T04:00:00Z",
            ),
            ModelDelegateTaskAction(
                task=ModelTaskRequestPayload(problem_statement="Inherit parent deadline"),
                target_named_agent_type="WebResearchAgent",
            ),
            ModelDelegateTaskAction(
                task=ModelTaskRequestPayload(problem_statement="Clamp late deadline to parent"),
                target_named_agent_type="WebResearchAgent",
                deadline_at="2026-12-10T00:00:00Z",
                deadline_rule="continue",
            ),
        ]
    )
    runtime_decision = turn_action_outbox_runtime._turn_decision_from_structured_output(agent, model_decision)
    assert runtime_decision is not None
    task_info = manager.get_task_info("parent-c11")
    assert task_info is not None

    bind_task("parent-c11")
    await turn_action_outbox_runtime._execute_turn_decision_outbox(
        agent,
        decision=runtime_decision,
        incoming_content=parent_task,
        incoming_header=task_info.header,
        incoming_meta=task_info.meta,
    )

    delegated_frames = [c["body"] for c in captured_sends if c.get("kind") == "task.request"]
    assert len(delegated_frames) == 3

    # 1. Explicit deadline + expected_offline_until
    w1 = delegated_frames[0]["work"]
    assert w1["deadline"] == {"at": "2026-12-02T12:00:00.000Z", "rule": "partial_result"}
    assert w1["expected_offline_until"] == "2026-12-02T04:00:00.000Z"

    # 2. Inherited parent deadline + rule
    w2 = delegated_frames[1]["work"]
    assert w2["deadline"] == {"at": parent_deadline, "rule": "stop"}
    assert "expected_offline_until" not in w2

    # 3. Clamped to parent deadline while keeping requested rule
    w3 = delegated_frames[2]["work"]
    assert w3["deadline"] == {"at": parent_deadline, "rule": "continue"}

    # Stand-in labels durably store the resolved values for outbox replay and watchdog evaluation.
    sub_labels = ledger.list_subtask_standins(task_id="parent-c11", open_only=True)
    assert len(sub_labels) == 3
    by_summary = {lbl.summary: lbl.metadata for lbl in sub_labels}
    assert by_summary["Offline laptop task"]["deadline_at"] == "2026-12-02T12:00:00.000Z"
    assert by_summary["Offline laptop task"]["expected_offline_until"] == "2026-12-02T04:00:00.000Z"
    assert by_summary["Inherit parent deadline"]["deadline_at"] == parent_deadline
    assert by_summary["Inherit parent deadline"]["deadline_rule"] == "stop"
    assert by_summary["Clamp late deadline to parent"]["deadline_at"] == parent_deadline


@pytest.mark.asyncio
async def test_finished_parent_late_work_zero_churn_and_rate_limited_refresh_c15(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C15: Late work under a COMPLETED parent settles once with zero writes on subsequent passes, and missing-holder refresh is rate-limited."""

    manager = TaskManager(db_path=str(tmp_path / "c15.db"))
    manager.set_owner_identity("lead-c15", "lead-c15", "team-c15", "TeamArchitect")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    manager.add_task(
        Task(task_id="root-done", task_type=MessageMetaType.REQUEST, problem_statement="Finished parent"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply"),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="alice",
    )
    manager.update_main_task_state("root-done", ProgressState.IN_PROGRESS, format_timestamp(t0))
    manager.update_main_task_state("root-done", ProgressState.COMPLETED, format_timestamp(t0 + timedelta(minutes=1)))

    ledger = WorkLedger(repository=manager.runtime_state_store, team_id="team-c15", owner_agent_id="lead-c15")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-done", root_task_id="root-done", person_ref="alice", state="completed"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-done",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-done-1",
                    state="resolved",
                    summary="Closed subtask",
                    metadata={"holder": "worker-1", "standin_state": STANDIN_STATE_RESOLVED},
                ),
            ),
        ),
        durable=True,
    )
    ledger.record_standin_late_work(
        parent_task_id="root-done",
        subtask_id="sub-done-1",
        message_id="0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5d01",
        former_holder="worker-1",
        summary="Late work after parent completed",
        now=t0 + timedelta(minutes=2),
    )

    lanes = AgentExecutionLanes()

    @contextlib.asynccontextmanager
    async def _scope(lane: str = MAIN_LANE) -> AsyncIterator[None]:
        async with lanes.hold(lane):
            yield

    agent = TurnHost(
        id="lead-c15",
        name="lead-c15",
        team_id="team-c15",
        is_team_lead=True,
        task_manager=manager,
        agent_settings={"unreachable_overdue_seconds": 86_400},
        _logger=logging.getLogger("c15-test"),
    )
    agent._execution_lanes = lanes
    agent._execution_scope = _scope

    write_calls: list[Any] = []
    orig_apply = manager.runtime_state_store.apply_work_ledger_changes

    def _counting_apply(*args: Any, **kwargs: Any) -> Any:
        write_calls.append((args, kwargs))
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_state_store, "apply_work_ledger_changes", _counting_apply)

    # Pass 1 settles pending late work under the COMPLETED parent as set_aside + notified.
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=5))
    writes_after_pass1 = len(write_calls)
    assert writes_after_pass1 >= 1
    settled = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-done-1", task_id="root-done")
    assert settled is not None
    assert settled.metadata.get("wake_owed_reason") is None
    assert settled.metadata["late_work"][0]["status"] == "set_aside"
    assert "0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5d01" in (settled.metadata.get("late_work_notified_ids") or [])

    # Passes 2, 3, 4 must perform ZERO writes and SQL must not even scan the settled closed row!
    assert ledger.list_subtask_standins(open_only=True, include_closed_with_pending_wakes=True) == []
    for step in (1, 2, 3):
        await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=5, seconds=15 * step))
    assert len(write_calls) == writes_after_pass1

    # Also verify missing-holder KV refresh rate limiting on an open stand-in.
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-open", root_task_id="root-open", person_ref="alice", state="open"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-open",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-remote",
                    summary="Remote team task",
                    metadata={"holder": "remote-team-agent", "last_heard_at": format_timestamp(t0)},
                ),
            ),
        ),
        durable=True,
    )
    refresh_count = 0

    class _CountingMissingReader:
        def cache_age_seconds(self, *, now: Optional[datetime] = None) -> float:
            _ = now
            return 1.0

        def roster_agent(self, _aid: str) -> Any:
            return None

        async def lookup_roster_agent(self, _aid: str, *, refresh: bool = False) -> Any:
            nonlocal refresh_count
            if refresh:
                refresh_count += 1
            return None

    reader = _CountingMissingReader()
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=10), team_view_reader=reader)
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=10, seconds=15), team_view_reader=reader)
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=10, seconds=30), team_view_reader=reader)
    assert refresh_count == 1
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=11, seconds=5), team_view_reader=reader)
    assert refresh_count == 2


@pytest.mark.asyncio
async def test_holder_deleted_after_left_for_good_becomes_unreachable_overdue_and_wakes_c16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C16: A holder deleted from the roster after left_for_good becomes unreachable at departure, then overdue and wakes lead."""

    manager = TaskManager(db_path=str(tmp_path / "c16.db"))
    manager.set_owner_identity("lead-c16", "lead-c16", "team-c16", "TeamArchitect")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    departed_at = t0 + timedelta(minutes=30)
    manager.add_task(
        Task(task_id="root-c16", task_type=MessageMetaType.REQUEST, problem_statement="Parent"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply"),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="alice",
    )
    manager.update_main_task_state("root-c16", ProgressState.IN_PROGRESS, format_timestamp(t0))
    manager.add_subtask(
        "root-c16",
        Task(task_id="sub-left", parent_task_id="root-c16", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        MessageHeader(from_agent_id="lead-c16", to_routing_path="team-c16_Worker"),
        MessageMeta(to_named_agent_type="Worker"),
    )
    manager.update_main_task_state("root-c16", ProgressState.WAITING, format_timestamp(t0))

    ledger = WorkLedger(repository=manager.runtime_state_store, team_id="team-c16", owner_agent_id="lead-c16")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-c16", root_task_id="root-c16", person_ref="alice", state="open"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-c16",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-left",
                    summary="Worker left for good",
                    metadata={"holder": "worker-exited", "last_heard_at": format_timestamp(t0)},
                ),
            ),
        ),
        durable=True,
    )

    lanes = AgentExecutionLanes()

    @contextlib.asynccontextmanager
    async def _scope(lane: str = MAIN_LANE) -> AsyncIterator[None]:
        async with lanes.hold(lane):
            yield

    resumed: list[tuple[str, str]] = []

    async def _fake_resume(_agent: Any, parent: Any, directive: str) -> None:
        resumed.append((parent.task.task_id, directive))

    monkeypatch.setattr("custom_agents.task_resume_runtime.resume_task_with_directive", _fake_resume)

    class _DeletedRosterReader:
        def cache_age_seconds(self, *, now: Optional[datetime] = None) -> float:
            _ = now
            return 1.0

        def roster_agent(self, _aid: str) -> Any:
            return None

    class _FakeTeamAgents:
        def left_for_good(self, agent_id: str) -> bool:
            return agent_id == "worker-exited"

        def departed_agent(self, agent_id: str) -> Any:
            if agent_id == "worker-exited":
                return SimpleNamespace(departed_at=departed_at)
            return None

    agent = TurnHost(
        id="lead-c16",
        name="lead-c16",
        team_id="team-c16",
        is_team_lead=True,
        task_manager=manager,
        agent_settings={"unreachable_overdue_seconds": 3600},
        _logger=logging.getLogger("c16-test"),
    )
    agent._execution_lanes = lanes
    agent._execution_scope = _scope

    # At +40m (10m after departure): becomes unreachable anchored at departed_at (not quiet!).
    res1 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(minutes=40),
        team_view_reader=_DeletedRosterReader(),
        team_agents=_FakeTeamAgents(),
    )
    assert res1.woken_parent_task_ids == ()
    lbl1 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-left", task_id="root-c16")
    assert lbl1 is not None
    assert lbl1.metadata["standin_state"] == STANDIN_STATE_UNREACHABLE
    assert lbl1.metadata["unreachable_since"] == format_timestamp(departed_at)

    # At +95m (>1h after departed_at): becomes overdue and wakes lead via wake_parent_for_decision!
    res2 = await evaluate_subtask_standins(
        agent,
        now=t0 + timedelta(minutes=95),
        team_view_reader=_DeletedRosterReader(),
        team_agents=_FakeTeamAgents(),
    )
    assert res2.woken_parent_task_ids == ("root-c16",)
    assert "sub-left" in res2.overdue_subtask_ids
    assert len(resumed) == 1
    assert "S1" in resumed[0][1]


def test_resolve_delegation_deadline_shared_helper_c17(tmp_path: Path) -> None:
    """C17: Single shared helper resolves explicit, inherited, clamped, and default-rule delegation deadlines."""

    ledger = _make_ledger(tmp_path)
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="parent-c17",
                    root_task_id="parent-c17",
                    person_ref="alice",
                    state="open",
                    deadline_at="2026-12-03T12:00:00.000Z",
                    deadline_rule="stop",
                ),
            )
        ),
        durable=True,
    )
    # Inherits parent deadline & rule when unset.
    dl1, rule1, off1 = resolve_delegation_deadline(
        ledger, parent_task_id="parent-c17", default_deadline_rule="partial_result"
    )
    assert (dl1, rule1, off1) == ("2026-12-03T12:00:00.000Z", "stop", None)

    # Clamps later child deadline to parent's deadline.
    dl2, rule2, off2 = resolve_delegation_deadline(
        ledger,
        parent_task_id="parent-c17",
        deadline_at="2026-12-09T00:00:00Z",
        expected_offline_until="2026-12-02T00:00:00Z",
        default_deadline_rule="partial_result",
    )
    assert (dl2, rule2, off2) == ("2026-12-03T12:00:00.000Z", "partial_result", "2026-12-02T00:00:00.000Z")


@pytest.mark.asyncio
async def test_unreachability_stays_sticky_after_heartbeat_pruned_and_wakes_overdue_c21(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C21: Without any injected team_agents, a holder whose AgentStateStore heartbeat goes stale
    and is then pruned by the lead stays unreachable, crosses overdue, and wakes the WAITING parent."""

    manager = TaskManager(db_path=str(tmp_path / "c21.db"))
    manager.set_owner_identity("lead-c21", "lead-c21", "team-c21", "TeamArchitect")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    manager.add_task(
        Task(task_id="root-c21", task_type=MessageMetaType.REQUEST, problem_statement="Parent"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply"),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="alice",
    )
    manager.update_main_task_state("root-c21", ProgressState.IN_PROGRESS, format_timestamp(t0))
    manager.add_subtask(
        "root-c21",
        Task(task_id="sub-pruned", parent_task_id="root-c21", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        MessageHeader(from_agent_id="lead-c21", to_routing_path="team-c21_Worker"),
        MessageMeta(to_named_agent_type="Worker"),
    )
    manager.update_main_task_state("root-c21", ProgressState.WAITING, format_timestamp(t0))

    ledger = WorkLedger(repository=manager.runtime_state_store, team_id="team-c21", owner_agent_id="lead-c21")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(task_id="root-c21", root_task_id="root-c21", person_ref="alice", state="open"),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-c21",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-pruned",
                    summary="Pruned worker task",
                    metadata={"holder": "worker-pruned", "last_heard_at": format_timestamp(t0)},
                ),
            ),
        ),
        durable=True,
    )

    lanes = AgentExecutionLanes()

    @contextlib.asynccontextmanager
    async def _scope(lane: str = MAIN_LANE) -> AsyncIterator[None]:
        async with lanes.hold(lane):
            yield

    resumed: list[tuple[str, str]] = []

    async def _fake_resume(_agent: Any, parent: Any, directive: str) -> None:
        resumed.append((parent.task.task_id, directive))

    monkeypatch.setattr("custom_agents.task_resume_runtime.resume_task_with_directive", _fake_resume)

    stale_row: dict[str, Optional[AgentStatus]] = {
        "worker-pruned": AgentStatus(
            team_id="team-c21",
            named_agent_type="Worker",
            self_id="worker-pruned",
            is_paused=False,
            name="worker-pruned",
            agent_role="worker",
            status_type=MessageMetaType.RESPONSE,
            is_exiting=False,
            last_seen_at=format_timestamp(t0),
        )
    }

    class _EmptyRosterReader:
        def cache_age_seconds(self, *, now: Optional[datetime] = None) -> float:
            _ = now
            return 1.0

        def roster_agent(self, _aid: str) -> Any:
            return None

    agent = TurnHost(
        id="lead-c21",
        name="lead-c21",
        team_id="team-c21",
        is_team_lead=True,
        task_manager=manager,
        agent_settings={"unreachable_overdue_seconds": 3600},
        _agent_state_store=SimpleNamespace(get_by_id=lambda aid: stale_row.get(aid)),
        _logger=logging.getLogger("c21-test"),
    )
    agent._execution_lanes = lanes
    agent._execution_scope = _scope

    # Pass 1 (+20m, past owner_gone_after): stale heartbeat marks unreachable anchored at t0.
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=20), team_view_reader=_EmptyRosterReader())
    lbl1 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-pruned", task_id="root-c21")
    assert lbl1 is not None
    assert lbl1.metadata["standin_state"] == STANDIN_STATE_UNREACHABLE
    assert lbl1.metadata["unreachable_since"] == format_timestamp(t0)

    # Now lead's prune_departed_agent_rows deletes the status row -> get_by_id returns None!
    stale_row["worker-pruned"] = None

    # Pass 2 (+30m): reachability is None, but unreachability stays STICKY (does NOT flip back to quiet!).
    await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=30), team_view_reader=_EmptyRosterReader())
    lbl2 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub-pruned", task_id="root-c21")
    assert lbl2 is not None
    assert lbl2.metadata["standin_state"] == STANDIN_STATE_UNREACHABLE
    assert lbl2.metadata["unreachable_since"] == format_timestamp(t0)

    # Pass 3 (+65m > 1h waiting rule): crosses overdue and wakes the real WAITING parent!
    res3 = await evaluate_subtask_standins(agent, now=t0 + timedelta(minutes=65), team_view_reader=_EmptyRosterReader())
    assert res3.woken_parent_task_ids == ("root-c21",)
    assert "sub-pruned" in res3.overdue_subtask_ids
    assert len(resumed) == 1
    assert "S1" in resumed[0][1]


def test_r2_1_universal_agent_and_strands_team_wire_cutoff_waiting_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 #1: UniversalAgent declares and strands_team.create_strands_agent forwards
    unreachable_overdue_seconds, checkpoint_interval_seconds, and cutoff_deadline_action
    so both runtimes read configured values."""

    from custom_agents import strands_agent as strands_agent_mod
    from custom_agents import strands_team
    from custom_agents.pending_report_runtime import (
        resolve_checkpoint_interval_seconds,
        resolve_cutoff_deadline_action,
        resolve_cutoff_waiting_settings,
    )
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.subtask_watchdog_runtime import (
        resolve_cutoff_waiting_settings as watchdog_resolve_settings,
    )

    assert "unreachable_overdue_seconds" in UniversalAgent.model_fields
    assert "checkpoint_interval_seconds" in UniversalAgent.model_fields
    assert "cutoff_deadline_action" in UniversalAgent.model_fields
    assert watchdog_resolve_settings is resolve_cutoff_waiting_settings

    cfg = GatewayInstanceConfig.create(
        instance_name="cutoff-r21",
        instance_root=str(tmp_path / "inst"),
        team_id="team_r21",
        timezone="UTC",
    )
    raw_cfg = cfg.model_dump(mode="python")
    raw_cfg["agent"]["unreachable_overdue_seconds"] = 7_200
    raw_cfg["agent"]["checkpoint_interval_seconds"] = 90
    raw_cfg["agent"]["cutoff_deadline_action"] = "stop"
    projected = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: raw_cfg)),
        "TeamArchitect",
    )
    projected["id"] = "worker_r21"
    projected["name"] = "Worker R21"
    projected["named_agent_type"] = "TeamArchitect"
    projected["team_id"] = "team_r21"
    projected["workspace_dir"] = str(tmp_path)
    projected["instance_root"] = str(tmp_path)
    projected["task_history_db_path"] = str(tmp_path / "task_history.db")
    projected["storage_sqlite_path"] = str(tmp_path / "state.db")
    projected["agent_type_config"] = {"prompt_template": "Test"}

    captured_kwargs: dict[str, Any] = {}

    def _fake_universal_agent(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(strands_agent_mod, "UniversalAgent", _fake_universal_agent)
    created = strands_team.create_strands_agent(projected)
    assert captured_kwargs["unreachable_overdue_seconds"] == 7_200
    assert captured_kwargs["checkpoint_interval_seconds"] == 90
    assert captured_kwargs["cutoff_deadline_action"] == "stop"

    assert resolve_cutoff_waiting_settings(created) == (7_200, 90, "stop")
    assert resolve_checkpoint_interval_seconds(created) == 90
    assert resolve_cutoff_deadline_action(created) == "stop"

