"""Complete 0.9.5 defect regression suite (Group A A1-A7, Group B B1-B13) + PR #295 C31/C32.

Coverage Index (C04 — maps every 0.9.5 defect and PR #295 follow-up to its existing
verified test node ID or ``new`` in this module):

- A1 (worker escalation routed to person, not back to worker):
    ``tests/test_phase4_worker_mediation.py::test_relay_worker_question_to_person_routes_strictly_to_person_and_returns_answer_in_zero_lead_turns``
- A2 (typed escalation purpose/choices/details rendered fenced for lead):
    ``tests/test_phase4_worker_mediation.py::test_decode_and_render_all_typed_worker_question_purposes_fenced``
- A3 (worker task_query text visible on lead turn via Your Work digest):
    ``tests/test_phase4_work_digest_and_intent.py::test_your_work_digest_appears_on_every_turn_type_including_worker_task_query_defect_a3``
- A4 (send_message and model-authored msg_meta removed from tools/catalog/schemas):
    ``tests/test_phase4_routing_defects.py::test_a4_send_message_and_msg_meta_deleted_across_tools_catalog_and_schemas``
- A5 (non-holder task.result refused; former-holder late result isolated for adoption):
    ``tests/test_phase4_late_work_and_custody_decide.py::test_former_holder_late_result_storage_non_holder_refusal_and_adopt_late_work``
- A6 (legacy proactive guidance broadcast removed; targeted steering_decide enforces auth & scope):
    ``tests/test_phase4_lead_steering_turn_and_intent.py::test_a6_legacy_095_proactive_guidance_forwarding_bypass_deleted``
    ``tests/test_phase4_steering_decide_and_intent.py::test_steering_decide_auth_errors_coverage_and_all_four_actions``
- A7 (normal task lifecycle records zero repair anomalies):
    ``tests/test_phase4_routing_defects.py::test_a7_full_lifecycle_records_zero_repair_anomalies``
- B1 (unauthorized tasks.remove / tasks.purge returns immediate not_allowed, 0 exceptions/redeliveries):
    ``new`` -> ``test_b1_relayed_tasks_remove_and_purge_return_not_allowed_on_unauthorized_owner_without_exception``
- B2 (delivery receipts persisted offline, survive restart, deduplicate on reconnect):
    ``tests/test_phase4_foundation_defects.py::test_b2_c11_delivery_receipt_persisted_offline_survives_restart_and_deduplicates_on_reconnect``
- B3 (claim -> handback -> re-claim within 600s emits distinct claim_id and advances custody_token):
    ``new`` -> ``test_b3_reclaim_after_handback_within_window_emits_distinct_claim_id_and_advances_custody_token``
- B4 (accepted steering persisted durably across restart):
    ``tests/test_phase4_lead_steering_controls_and_context.py::test_priority_lead_steering_turn_c10_single_undecided_and_b4_restart_recovery``
- B5 (drained main-lane and parallel-lane turns announce busy before model and idle afterward):
    ``tests/test_phase4_foundation_defects.py::test_b5_drained_main_lane_announces_busy_before_model_and_idle_afterward``
    ``tests/test_phase4_foundation_defects.py::test_b5_parallel_lane_announces_busy_before_model_no_spurious_idle_start_and_idle_afterward``
- B6 (query_agent_state(live=True) without target_agent reads roster state cleanly):
    ``tests/test_phase4_foundation_defects.py::test_b6_query_agent_state_live_without_target_agent_and_roster_availability``
- B7 (restarted worker with stable agent_id claims own retry while sibling cannot):
    ``tests/test_phase4_stable_agent_ids.py::test_b7_restarted_worker_with_stable_id_claims_own_retry_while_sibling_cannot``
- B8 (heartbeat/schedule crash between dispatch and advance reuses deterministic task_id, 0 duplicates):
    ``new`` -> ``test_b8_heartbeat_and_schedule_occurrence_deterministic_task_id_prevents_duplicate_dispatch_on_crash``
- B9 (person schedule named heartbeat:* rejected by is_heartbeat_launcher):
    ``new`` -> ``test_b9_is_heartbeat_launcher_rejects_user_schedule_named_heartbeat_prefix``
- B10 (two gateway starts use ensure + refresh and preserve next_fire_at):
    ``new`` -> ``test_b10_repeated_gateway_start_ensure_then_refresh_preserves_next_fire_at``
- B11 (deduplicated credential/account-setup waiters survive gateway restart and resume together):
    ``tests/test_phase4_account_setup_dedupe.py::test_b11_deduplicated_waiters_survive_gateway_restart_and_resume_together``
- B12 (legacy presence stream removed; UA1_HOSTS uses 30s TTL / 10s liveness interval):
    ``new`` -> ``test_b12_legacy_presence_stream_removed_and_ua1_hosts_uses_30s_ttl_10s_liveness``
- B13 (schedule_message prepare/install records zero repair anomalies for task and fixed_message):
    ``tests/test_phase4_fixed_message_schedules.py::test_b13_prepare_install_records_zero_repair_anomalies_for_task_and_fixed_message``
- C31/C32 (PR #295 follow-up: confirmed task.stop marks requester_notified only after reply + docstring):
    ``tests/test_phase4_step9_stop_and_steering_lanes.py::test_c31_confirmed_stop_keeps_unarchived_on_send_error_and_recovers_after_restart``
    ``tests/test_phase4_step9_stop_and_steering_lanes.py::test_c02_explicit_stop_of_running_confirmed_turn_runs_cleanup_once``
    ``tests/test_phase4_step9_stop_and_steering_lanes.py::test_c03_non_spaced_sweep_blocked_by_in_flight_cancel_reply``
    ``tests/test_phase4_step9_stop_and_steering_lanes.py::test_c03_duplicate_task_stop_compensating_send_marks_notified_and_prevents_sweep_duplicate``
    ``tests/test_phase4_step9_stop_and_steering_lanes.py::test_c07_no_reply_stop_of_running_confirmed_turn_archives_and_sweep_sends_zero_replies``
    ``tests/test_phase4_step9_stop_and_steering_lanes.py::test_c08_duplicate_task_stop_skips_compensating_send_while_other_reply_in_flight``
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.delegated_work_runtime import send_task_claim
from custom_agents.heartbeat_store import is_heartbeat_launcher
from custom_agents.relayed_task_controls import RELAYED_HANDLERS
from custom_agents.schedule_occurrences import expected_scheduled_run_task_id
from custom_agents.schedule_store import SCHEDULE_INSTALLED, SCHEDULE_KEPT, SCHEDULE_REFRESHED, ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.wire.kinds import STATE_RECORDS
from custom_transport.protocol1.host_runtime import LIVENESS_INTERVAL, LIVENESS_LIFETIME
from storage.config import resolve_storage_settings
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from tests.people_directory_support import access_store_at
from tests.team_services_support import checked_reply, relayed_frame

# Re-exported verified Phase 4 defect regression tests (run directly when pytest
# collects this module so `pytest tests/test_phase4_defects_095_regression.py`
# verifies every Group A, Group B, and C31/C32 item in one invocation).
from tests.test_phase4_account_setup_dedupe import (  # noqa: F401
    test_b11_deduplicated_waiters_survive_gateway_restart_and_resume_together,
)
from tests.test_phase4_fixed_message_schedules import (  # noqa: F401
    test_b13_prepare_install_records_zero_repair_anomalies_for_task_and_fixed_message,
)
from tests.test_phase4_foundation_defects import (  # noqa: F401
    test_b2_c11_delivery_receipt_persisted_offline_survives_restart_and_deduplicates_on_reconnect,
    test_b5_drained_main_lane_announces_busy_before_model_and_idle_afterward,
    test_b5_parallel_lane_announces_busy_before_model_no_spurious_idle_start_and_idle_afterward,
    test_b6_query_agent_state_live_without_target_agent_and_roster_availability,
)
from tests.test_phase4_late_work_and_custody_decide import (  # noqa: F401
    test_former_holder_late_result_storage_non_holder_refusal_and_adopt_late_work,
)
from tests.test_phase4_lead_steering_controls_and_context import (  # noqa: F401
    test_priority_lead_steering_turn_c10_single_undecided_and_b4_restart_recovery,
)
from tests.test_phase4_lead_steering_turn_and_intent import (  # noqa: F401
    test_a6_legacy_095_proactive_guidance_forwarding_bypass_deleted,
)
from tests.test_phase4_routing_defects import (  # noqa: F401
    test_a4_send_message_and_msg_meta_deleted_across_tools_catalog_and_schemas,
    test_a7_full_lifecycle_records_zero_repair_anomalies,
)
from tests.test_phase4_stable_agent_ids import (  # noqa: F401
    test_b7_restarted_worker_with_stable_id_claims_own_retry_while_sibling_cannot,
)
from tests.test_phase4_steering_decide_and_intent import (  # noqa: F401
    test_steering_decide_auth_errors_coverage_and_all_four_actions,
)
from tests.test_phase4_step9_stop_and_steering_lanes import (  # noqa: F401
    test_c02_explicit_stop_of_running_confirmed_turn_runs_cleanup_once,
    test_c03_duplicate_task_stop_compensating_send_marks_notified_and_prevents_sweep_duplicate,
    test_c03_non_spaced_sweep_blocked_by_in_flight_cancel_reply,
    test_c07_no_reply_stop_of_running_confirmed_turn_archives_and_sweep_sends_zero_replies,
    test_c08_duplicate_task_stop_skips_compensating_send_while_other_reply_in_flight,
    test_c31_confirmed_stop_keeps_unarchived_on_send_error_and_recovers_after_restart,
)
from tests.test_phase4_work_digest_and_intent import (  # noqa: F401
    test_your_work_digest_appears_on_every_turn_type_including_worker_task_query_defect_a3,
)
from tests.test_phase4_worker_mediation import (  # noqa: F401
    test_decode_and_render_all_typed_worker_question_purposes_fenced,
    test_relay_worker_question_to_person_routes_strictly_to_person_and_returns_answer_in_zero_lead_turns,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEAM_ID = "team_defects_095"
OWNER_REF = "p-OwnerOwnerOwnerOwnerOw"
OTHER_REF = "p-OtherOtherOtherOtherOt"


def _sqlite_settings(tmp_path: Path, name: str) -> Any:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


# ---------------------------------------------------------------------------
# B1: unauthorized tasks.remove / tasks.purge returns immediate not_allowed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b1_relayed_tasks_remove_and_purge_return_not_allowed_on_unauthorized_owner_without_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B1: When _authorize_removal denies removal/purge, relayed_task_controls must
    return an immediate schema-valid ``not_allowed`` reply instead of letting
    ``PermissionError`` escape (which caused 5x redeliveries and gateway timeouts).
    """

    import custom_agents.manager_control_runtime as manager_control_runtime

    access = access_store_at(tmp_path)
    now = datetime.now(timezone.utc)
    access.record_person(
        TeamPersonV1(
            team_id=TEAM_ID,
            person_id="owner",
            person_ref=OWNER_REF,
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=now,
        )
    )
    access.record_person(
        TeamPersonV1(
            team_id=TEAM_ID,
            person_id="other",
            person_ref=OTHER_REF,
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=now,
        )
    )

    manager = TaskManager(storage_settings=access.settings)
    task = Task(
        task_id="task_owned_by_owner",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Private owner task",
    )
    meta = MessageMeta(
        conversation_id="conv_owner",
        gateway_context=GatewayContext(canonical_user_id="owner"),
    )
    manager.add_task(task, header=MessageHeader(), meta=meta, owner_person_id="owner")
    owner_root = manager.get_task_info(task.task_id)
    assert owner_root is not None

    agent = SimpleNamespace(
        id="lead_b1",
        team_id=TEAM_ID,
        is_team_lead=True,
        task_manager=manager,
    )

    # Simulate the candidate inventory exposing a root whose recorded owner is "owner"
    # while "other" submits tasks.remove / tasks.purge so runtime_task_controls._authorize_removal
    # raises PermissionError deterministically.
    async def _list_all_roots(_agent: Any, _canonical_user_id: str) -> list[Any]:
        return [owner_root]

    monkeypatch.setattr(manager_control_runtime, "_runtime_work_roots", _list_all_roots)

    list_frame = relayed_frame(
        TEAM_ID,
        "tasks.list",
        {"agent": agent.id, "offset": 0, "limit": 20},
        person_ref=OTHER_REF,
        request_id="b1-list",
    )
    listed = checked_reply("tasks.list", await RELAYED_HANDLERS["tasks.list"](agent, list_frame))
    assert listed["outcome"] == "ok"
    digest = listed["queue_digest"]

    remove_body = {
        "agent": agent.id,
        "task_id": task.task_id,
        "seen_queue_digest": digest,
        "reason": "unauthorized remove",
    }
    remove_frame = relayed_frame(
        TEAM_ID,
        "tasks.remove",
        remove_body,
        person_ref=OTHER_REF,
        request_id="b1-remove",
    )
    remove_reply = checked_reply("tasks.remove", await RELAYED_HANDLERS["tasks.remove"](agent, remove_frame))
    assert remove_reply["outcome"] == "not_allowed"
    assert "authorization" in remove_reply["message"].lower()

    # Replaying the exact same command returns the persisted idempotent not_allowed reply
    # (no half-admitted receipt / runtime_error, zero redelivery storm).
    remove_replay = checked_reply("tasks.remove", await RELAYED_HANDLERS["tasks.remove"](agent, remove_frame))
    assert remove_replay == remove_reply

    purge_body = {
        "agent": agent.id,
        "seen_queue_digest": digest,
        "reason": "unauthorized purge",
    }
    purge_frame = relayed_frame(
        TEAM_ID,
        "tasks.purge",
        purge_body,
        person_ref=OTHER_REF,
        request_id="b1-purge",
    )
    purge_reply = checked_reply("tasks.purge", await RELAYED_HANDLERS["tasks.purge"](agent, purge_frame))
    assert purge_reply["outcome"] == "not_allowed"
    assert "authorization" in purge_reply["message"].lower()

    # The owner's task remains untouched and non-terminal.
    still_there = manager.get_task_info(task.task_id)
    assert still_there is not None
    assert not manager.is_terminal_state(still_there.state)


# ---------------------------------------------------------------------------
# B3: claim -> handback -> re-claim within 600s emits distinct claim_id & token
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b3_reclaim_after_handback_within_window_emits_distinct_claim_id_and_advances_custody_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3: Re-claiming the same task on the same worker within the 600s JetStream
    duplicate window must emit a fresh ``claim_id`` / ``idempotency_key`` and advance
    the authoritative ``custody_token`` in ``team_services_task_custody``.
    """

    import custom_agents.protocol1_work as protocol1_work

    sent_envelopes: list[Any] = []

    async def _capture_outbound(_agent: Any, *, message: Any, routing_key: str) -> None:
        sent_envelopes.append((routing_key, message))

    monkeypatch.setattr(protocol1_work, "send_agent_outbound", _capture_outbound)

    worker = SimpleNamespace(
        id="worker_b3",
        team_id=TEAM_ID,
        name="ResearchWorker",
        named_agent_type="researcher",
        _logger=logging.getLogger("test_b3"),
    )
    header = MessageHeader(from_agent_id="lead_b3", response_routing_key="lead_b3")
    meta = MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, is_response_requested=True)

    # First claim and second re-claim by the exact same worker on the same task within seconds.
    assert await send_task_claim(worker, task_id="task_b3", parent_task_id="root_b3", header=header, meta=meta)
    assert await send_task_claim(worker, task_id="task_b3", parent_task_id="root_b3", header=header, meta=meta)
    assert len(sent_envelopes) == 2

    first_env = sent_envelopes[0][1]
    second_env = sent_envelopes[1][1]
    assert isinstance(first_env.msg_content, DelegatedTaskClaimedV1)
    assert isinstance(second_env.msg_content, DelegatedTaskClaimedV1)
    assert first_env.msg_content.claim_id != second_env.msg_content.claim_id
    assert first_env.msg_header.idempotency_key != second_env.msg_header.idempotency_key
    assert first_env.msg_header.idempotency_key == first_env.msg_content.claim_id
    assert second_env.msg_header.idempotency_key == second_env.msg_content.claim_id

    # Verify authoritative TeamCustodyRepository advances custody_token across
    # claim -> handback (requeue) -> reassignment -> re-claim within 600s.
    settings = _sqlite_settings(tmp_path, "b3_custody.db")
    repo = TeamCustodyRepository(settings)
    t0 = datetime(2026, 12, 8, 5, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=15)
    t2 = t0 + timedelta(seconds=30)
    t3 = t0 + timedelta(seconds=45)

    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_ID,
            task_id="task_b3",
            root_task_id="root_b3",
            parent_task_id="root_b3",
            request_id="req_b3",
            task_number=1,
            origin="delegation",
            requester_id="lead_b3",
            requester_target="agent",
            target_kind="pool",
            target_id="researcher",
            dispatch_message_id="msg_b3_1",
            authority_token=None,
            person_ref=OWNER_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=t0 + timedelta(hours=1),
            now=t0,
        )
    )
    first_claim = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_b3",
        claimant_agent_id="worker_b3",
        claimant_runtime_id="host_worker",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window={"started_at": t0.isoformat(), "ends_at": (t0 + timedelta(minutes=5)).isoformat()},
        now=t0,
    )
    assert first_claim.decision == "confirmed"
    assert first_claim.record is not None
    assert first_claim.record.custody_token == 1

    handback = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_b3",
        sender_agent_id="worker_b3",
        disposition="requeue",
        handback_custody_token=first_claim.record.custody_token,
        handback_id="hb_b3_1",
        reason="worker_restart",
        now=t1,
    )
    assert handback.applied is True

    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_ID,
            task_id="task_b3",
            root_task_id="root_b3",
            parent_task_id="root_b3",
            request_id="req_b3",
            task_number=1,
            origin="delegation",
            requester_id="lead_b3",
            requester_target="agent",
            target_kind="pool",
            target_id="researcher",
            dispatch_message_id="msg_b3_2",
            authority_token=None,
            person_ref=OWNER_REF,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=t2 + timedelta(hours=1),
            now=t2,
            has_reassignment=True,
            reassignment_prior_holder="worker_b3",
            reassignment_handback_id="hb_b3_1",
        )
    )
    second_claim = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_b3",
        claimant_agent_id="worker_b3",
        claimant_runtime_id="host_worker",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window={"started_at": t3.isoformat(), "ends_at": (t3 + timedelta(minutes=5)).isoformat()},
        now=t3,
    )
    assert second_claim.decision == "confirmed"
    assert second_claim.record is not None
    assert second_claim.record.custody_token == 2
    assert second_claim.record.custody_token > first_claim.record.custody_token


# ---------------------------------------------------------------------------
# B8: heartbeat/schedule crash between dispatch and advance -> deterministic id
# ---------------------------------------------------------------------------


def test_b8_heartbeat_and_schedule_occurrence_deterministic_task_id_prevents_duplicate_dispatch_on_crash(
    tmp_path: Path,
) -> None:
    """B8: A crash between dispatching a heartbeat item and advancing the launcher's
    ``next_fire_at`` must derive the exact same deterministic ``task_id`` on the retry
    pass so ``TaskManager`` refuses duplicate dispatch.
    """

    due_first = "2026-12-08T06:00:00+00:00"
    due_second = "2026-12-08T06:05:00+00:00"

    launcher = ScheduledMessage(
        schedule_id="sched_hb_launcher",
        schedule_name="heartbeat:team-default",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
        interval_ms=300_000,
        next_fire_at=due_first,
        payload=Task(task_id="placeholder", task_type=MessageMetaType.REQUEST, problem_statement="tick"),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(canonical_user_id="owner", heartbeat_source_id="src_default")
        ),
    )

    first_pass_id = expected_scheduled_run_task_id(launcher, heartbeat_item_id="hb_item_1")
    crash_retry_id = expected_scheduled_run_task_id(launcher, heartbeat_item_id="hb_item_1")
    other_item_id = expected_scheduled_run_task_id(launcher, heartbeat_item_id="hb_item_2")

    assert first_pass_id is not None and first_pass_id.startswith("task_")
    assert crash_retry_id == first_pass_id
    assert other_item_id != first_pass_id

    # Advancing next_fire_at produces a new occurrence task_id for the next cycle.
    advanced = launcher.model_copy(update={"next_fire_at": due_second})
    next_cycle_id = expected_scheduled_run_task_id(advanced, heartbeat_item_id="hb_item_1")
    assert next_cycle_id is not None and next_cycle_id != first_pass_id

    # TaskManager deduplicates the crashed retry pass by deterministic task_id.
    settings = _sqlite_settings(tmp_path, "b8_tasks.db")
    manager = TaskManager(storage_settings=settings)
    task_pass_1 = Task(task_id=first_pass_id, task_type=MessageMetaType.REQUEST, problem_statement="check inbox")
    task_pass_2 = Task(task_id=crash_retry_id, task_type=MessageMetaType.REQUEST, problem_statement="check inbox")
    assert manager.add_task(task_pass_1, header=MessageHeader(), meta=MessageMeta(), owner_person_id="owner") is True
    assert manager.add_task(task_pass_2, header=MessageHeader(), meta=MessageMeta(), owner_person_id="owner") is False
    assert len(manager.list_task_infos()) == 1


# ---------------------------------------------------------------------------
# B9: person's schedule named heartbeat:* is never treated as heartbeat launcher
# ---------------------------------------------------------------------------


def test_b9_is_heartbeat_launcher_rejects_user_schedule_named_heartbeat_prefix() -> None:
    """B9: ``is_heartbeat_launcher`` must require SYSTEM management class AND
    ``SystemScheduleKind.HEARTBEAT_LAUNCHER``, rejecting a person's schedule even
    if named ``heartbeat:...`` and carrying a ``heartbeat_source_id``.
    """

    spoofed_user = ScheduledMessage(
        schedule_id="sched_user_spoof",
        schedule_name="heartbeat:evil",
        management_class=ScheduleManagementClass.USER,
        system_schedule_kind=None,
        interval_ms=60_000,
        payload=Task(task_id="t_spoof", task_type=MessageMetaType.REQUEST, problem_statement="spoof"),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(canonical_user_id="alice", heartbeat_source_id="src_spoof")
        ),
    )
    wrong_system_kind = spoofed_user.model_copy(
        update={
            "schedule_id": "sched_wrong_kind",
            "management_class": ScheduleManagementClass.SYSTEM,
            "system_schedule_kind": SystemScheduleKind.INTERNAL_IMPROVEMENT,
        }
    )
    genuine_launcher = spoofed_user.model_copy(
        update={
            "schedule_id": "sched_real_hb",
            "management_class": ScheduleManagementClass.SYSTEM,
            "system_schedule_kind": SystemScheduleKind.HEARTBEAT_LAUNCHER,
        }
    )

    assert is_heartbeat_launcher(spoofed_user) is False
    assert is_heartbeat_launcher(wrong_system_kind) is False
    assert is_heartbeat_launcher(genuine_launcher) is True


# ---------------------------------------------------------------------------
# B10: two gateway starts (ensure + refresh) preserve next_fire_at cadence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b10_repeated_gateway_start_ensure_then_refresh_preserves_next_fire_at(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B10: Repeated gateway starts invoke ``GatewayMaintenanceScheduleApplication.ensure_heartbeat``
    with ``ensure`` then ``refresh`` (never ``replace``), preserving ``next_fire_at`` and
    ``timing_revision`` without resetting the heartbeat cadence.
    """

    from assistant_gateway.application.maintenance_schedules import (
        GatewayHeartbeatScheduleSettings,
        GatewayInternalImprovementScheduleSettings,
        GatewayMaintenanceScheduleApplication,
        GatewayMaintenanceScheduleSettings,
    )

    settings = _sqlite_settings(tmp_path, "b10_schedules.db")
    store = ScheduleStore(storage_settings=settings)
    observed_modes: list[str] = []
    due_times = iter(
        [
            "2026-12-08T07:00:00+00:00",
            "2026-12-08T07:05:00+00:00",
            "2026-12-08T07:10:00+00:00",
            "2026-12-08T07:15:00+00:00",
        ]
    )
    results: list[Any] = []

    app_settings = GatewayMaintenanceScheduleSettings(
        instance_name="b10",
        response_route="gw_route",
        user_display_name="Owner",
        request_timezone="UTC",
        default_owner_canonical_user_id="owner",
        heartbeat=GatewayHeartbeatScheduleSettings(
            enabled=True,
            source_id="src_b10",
            schedule_id="sched_sys_heartbeat_b10",
            interval_seconds=300,
        ),
        specialist_schedules=(),
        internal_improvement=GatewayInternalImprovementScheduleSettings(
            schedule_id="sched_ii_b10",
            schedule_name="internal_improvement:b10",
            interval_seconds=3600,
        ),
    )

    async def _publish_into_store(
        definition: Any,
        _session: Any,
        owner_canonical_user_id: str,
    ) -> bool:
        observed_modes.append(definition.install_mode)
        msg = ScheduledMessage(
            schedule_id=definition.schedule_id,
            schedule_name=definition.schedule_name,
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=definition.system_schedule_kind,
            interval_ms=definition.interval_seconds * 1000,
            next_fire_at=next(due_times),
            payload=Task(task_id="t_hb", task_type=MessageMetaType.REQUEST, problem_statement=definition.instruction),
            payload_meta=MessageMeta(
                conversation_id="conv_hb_1",
                gateway_context=GatewayContext(
                    canonical_user_id=owner_canonical_user_id,
                    heartbeat_source_id="src_b10",
                ),
            ),
        )
        results.append(
            store.install(
                msg,
                mode=definition.install_mode,
                team_id=TEAM_ID,
                owner_id=owner_canonical_user_id,
                owner_vouched=True,
            )
        )
        return True

    def _new_gateway_app() -> GatewayMaintenanceScheduleApplication:
        app = GatewayMaintenanceScheduleApplication(
            settings=app_settings,
            proactive_sessions=SimpleNamespace(resolve=lambda *a, **kw: SimpleNamespace(conversation_id="conv_hb_1")),
            person_sessions=SimpleNamespace(active_person_ids=lambda: ()),  # type: ignore[arg-type]
            request_context=SimpleNamespace(),  # type: ignore[arg-type]
            delivery=SimpleNamespace(),  # type: ignore[arg-type]
            manager=SimpleNamespace(manager_id="lead_b10"),  # type: ignore[arg-type]
            id_generator=SimpleNamespace(),
            team_commands=SimpleNamespace(),  # type: ignore[arg-type]
        )
        monkeypatch.setattr(app, "_team_target", lambda: (SimpleNamespace(conversation_id="conv_hb_1"), "owner"))
        monkeypatch.setattr(app, "_publish", _publish_into_store)
        return app

    # Simulate two consecutive gateway startups inside one heartbeat interval.
    await _new_gateway_app().ensure_heartbeat()
    await _new_gateway_app().ensure_heartbeat()

    assert observed_modes == ["ensure", "refresh", "ensure", "refresh"]
    assert "replace" not in observed_modes
    assert [r.state for r in results] == [SCHEDULE_INSTALLED, SCHEDULE_REFRESHED, SCHEDULE_KEPT, SCHEDULE_REFRESHED]

    initial_next_fire = results[0].next_fire_at
    initial_revision = results[0].timing_revision
    assert all(r.next_fire_at == initial_next_fire for r in results)
    assert all(r.timing_revision == initial_revision for r in results)

    stored = store.get_scheduled_message("sched_sys_heartbeat_b10")
    assert stored is not None
    assert stored.next_fire_at == initial_next_fire
    assert stored.timing_revision == initial_revision


# ---------------------------------------------------------------------------
# B12: legacy presence stream removed; UA1_HOSTS uses 30s TTL / 10s liveness
# ---------------------------------------------------------------------------


def test_b12_legacy_presence_stream_removed_and_ua1_hosts_uses_30s_ttl_10s_liveness() -> None:
    """B12: The legacy presence stream (600s retention / 180s TTL mismatch) is gone;
    host liveness runs on the ``UA1_HOSTS`` state bucket with a 30s TTL and 10s
    write cadence.
    """

    transport = json.loads((REPO_ROOT / "contracts/messages/v1/generated/transport.json").read_text(encoding="utf-8"))
    stream_names = list(transport.get("streams", {}).keys())
    assert stream_names, "Expected generated Protocol 1 streams in transport.json"
    assert not any("presence" in name.lower() for name in stream_names)

    host_state = STATE_RECORDS["host"]
    assert host_state.bucket == "UA1_HOSTS"
    assert host_state.ttl_seconds == 30
    assert LIVENESS_INTERVAL == timedelta(seconds=10)
    assert LIVENESS_LIFETIME == timedelta(seconds=30)
