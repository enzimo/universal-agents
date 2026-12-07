"""Unit tests for Phase 4 Step 6 waiting-rule team settings, SettingsSection v28, and requester stand-ins (A1)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast, get_args

import pytest
from pydantic import ValidationError

from assistant_gateway.config import GatewayInstanceConfig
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
from custom_agents.subtask_watchdog_runtime import evaluate_subtask_standins
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    MAX_CUTOFF_ABANDON_SECONDS,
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
)
from custom_agents.work_ledger_digest import build_work_ledger_digest
from custom_agents.work_ledger_effects import (
    FUTURE_STEP_EFFECT_OWNERS,
    build_ledger_effect_changes,
    verify_ledger_effect_registry_coverage,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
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
from runtime_settings.agents import (
    CUTOFF_DEADLINE_RULES,
    AgentRuntimeDefaultsSettings,
    AgentRuntimeOverrideSettings,
)
from storage.config import SqliteStorageSettings, StorageSettings
from storage.runtime_state_repository import create_runtime_state_repository
from team_transfer.format import SectionDocumentV1
from team_transfer.sections import upgrade_records
from team_transfer.settings import SettingsSection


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
    assert SettingsSection.schema_version == 28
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
async def test_watchdog_standins_digest_and_selective_lead_waking(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "wdog.db")
    ledger = WorkLedger(repository=repo, team_id="team-cut", owner_agent_id="lead-1")
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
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

    class _FakeRoster:
        def roster_agent(self, agent_id: str) -> Any:
            return SimpleNamespace(agent=agent_id, display_name=agent_id, availability="offline")

    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id="team-cut",
        is_team_lead=True,
        task_manager=SimpleNamespace(runtime_state_store=repo),
        agent_settings={"unreachable_overdue_seconds": 86_400},
    )

    # At +4h: laptop is offline_as_expected, worker-gone is unreachable (<24h) -> zero wakes!
    res1 = await evaluate_subtask_standins(
        fake_agent,
        now=t0 + timedelta(hours=4),
        team_view_reader=_FakeRoster(),
    )
    assert res1.woken_parent_task_ids == ()
    assert res1.overdue_subtask_ids == ()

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

    # At +25h: sub-overdue crosses 24h waiting rule -> wakes lead ONCE.
    res2 = await evaluate_subtask_standins(
        fake_agent,
        now=t0 + timedelta(hours=25),
        team_view_reader=_FakeRoster(),
    )
    assert res2.woken_parent_task_ids == ("root-1",)
    assert "sub-overdue" in res2.overdue_subtask_ids

    # Re-evaluating at +26h does NOT re-wake lead for the same overdue state.
    res3 = await evaluate_subtask_standins(
        fake_agent,
        now=t0 + timedelta(hours=26),
        team_view_reader=_FakeRoster(),
    )
    assert res3.woken_parent_task_ids == ()

    # At +7d: both subtasks reach 7-day abandonment -> wakes lead with abandoned notice.
    res4 = await evaluate_subtask_standins(
        fake_agent,
        now=t0 + timedelta(days=7),
        team_view_reader=_FakeRoster(),
    )
    assert res4.woken_parent_task_ids == ("root-1",)
    assert set(res4.abandoned_subtask_ids) == {"sub-offline", "sub-overdue"}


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

    fake_verified = SimpleNamespace(
        frame=SimpleNamespace(
            message_id="0193a2b4-5c6d-7e8f-9a0b-1c2d3e4f5a6c",
            idempotency_key="task.request:" + "B" * 43,
            issuer=SimpleNamespace(agent="lead-1", runtime="rt-lead"),
        ),
        certificate=SimpleNamespace(roles=("lead_host",)),
        authority=None,
        raw={"body": body},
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
    prog_verified = SimpleNamespace(
        frame=SimpleNamespace(issuer=SimpleNamespace(agent="worker-laptop", runtime="rt-lap")),
        raw={"body": prog_body},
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
