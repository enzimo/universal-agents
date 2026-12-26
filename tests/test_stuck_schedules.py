"""People are told when a schedule is stuck, and when it works again.

Real SQLite schedule, binding, incident and access (Inbox) stores; the chat
side is the gateway-bound ``UserNotification`` the lead publishes, captured at
``team_comms``. Replaces the removed self-addressed TeamLead review task, whose
answer could reach nobody (2026-10-03: a day of blocked schedules, owner never
told).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import AgentStoreRegistry
from runtime_settings.schedule_repair_guidance import (
    SCHEDULE_EXECUTION_CHANGED,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.stuck_schedules import report_stuck_schedules
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleWorkerBindingV1,
    ScheduleWorkerPolicySpecV1,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass
from storage.access_repository import AccessRepository
from storage.stuck_work_repository import StuckWorkRepository
from ua_kernel.person_roles import PERSON_ROLE_ADMIN

NOW = datetime(2026, 10, 3, 9, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
GATEWAY_ROUTE = "gateway.instance.responses"
JORDAN_DELIVERY_REF = "dr_" + "J" * 43


def make_lead(tmp_path):
    from tests.protocol1_work_support import attach_agent_protocol1_work

    manager = TaskManager(db_path=str(tmp_path / "runtime.db"))
    manager.set_owner_identity(
        agent_id="lead", agent_name="lead", team_id="team", named_agent_type="TeamArchitect"
    )
    lead = SimpleNamespace(
        id="lead",
        name="lead",
        team_id="team",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        instance_config_path=None,
        task_manager=manager,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        logger=logging.getLogger("stuck-schedules-test"),
        schedule_workers={},
        stores=AgentStoreRegistry(schedule_store=ScheduleStore(storage_settings=manager.storage_settings)),
    )
    lead._p1_harness = attach_agent_protocol1_work(lead, tmp_path=tmp_path)
    return lead


def add_schedule(lead, schedule_id="nightly", *, due=NOW - 2 * HOUR, route=True, **changes):
    fields = dict(
        schedule_id=schedule_id,
        schedule_name="crypto-strategy-research-nightly",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Research"),
        payload_header=MessageHeader(response_routing_key=GATEWAY_ROUTE if route else None),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="jordan",
                delivery_ref=JORDAN_DELIVERY_REF,
                scheduled_job_id=schedule_id,
                delivery_mode="scheduled",
            )
        ),
        cron_expression="45 3 * * *",
        repeat_count=None,  # recurring (the model's default, 1, means once)
        next_fire_at=due.isoformat(),
        claim_team_id="team",
        claim_named_agent_type="BackgroundOperationsAgent",
        cron_timezone="America/Chicago",
    )
    fields.update(changes)
    lead.stores.schedule_store.add(ScheduledMessage(**fields))


def notices(lead, *, person_id="jordan", roles=()):
    repository = AccessRepository(lead.task_manager.storage_settings)
    return [notice for notice, _read in repository.notices_for("team", person_id=person_id, roles=roles)]


def chats(lead):
    lead.team_comms.send_message.assert_not_awaited()
    return lead._p1_harness.js.person_notifies()


@pytest.mark.asyncio
async def test_owner_is_told_once_after_the_wait_and_again_when_it_runs(tmp_path):
    lead = make_lead(tmp_path)
    add_schedule(lead, due=NOW - timedelta(minutes=30))
    await report_stuck_schedules(lead, now=NOW)  # stuck for 30 minutes: not yet
    assert not notices(lead) and not chats(lead)

    later = NOW + HOUR
    for minute in range(3):
        await report_stuck_schedules(lead, now=later + timedelta(minutes=minute))
    (notice,) = notices(lead)
    assert notice.title == 'Schedule "crypto-strategy-research-nightly" is not running'
    assert "no worker has picked it up" in notice.summary
    assert "Oct 3, 2026 at 3:30:00 AM CDT" in notice.summary  # the owner's time zone
    (admin_notice,) = notices(lead, person_id="admin-1", roles=(PERSON_ROLE_ADMIN,))
    assert admin_notice.title == notice.title  # only an administrator can fix this one
    (frame,) = chats(lead)
    assert frame.body["reason"] == {"source": "code", "code": "work_stuck"}
    assert frame.body["recipient"] == {"type": "person", "delivery_ref": JORDAN_DELIVERY_REF}
    assert frame.body.get("task_id") is None

    ran = lead.stores.schedule_store.get_scheduled_message("nightly")
    ran.next_fire_at = (NOW + 20 * HOUR).isoformat()  # it ran; the next run is tomorrow
    lead.stores.schedule_store.add(ran)
    await report_stuck_schedules(lead, now=later + timedelta(minutes=5))
    titles = [n.title for n in notices(lead)]
    assert titles == [
        'Schedule "crypto-strategy-research-nightly" is running again',
        'Schedule "crypto-strategy-research-nightly" is not running',
    ]
    assert chats(lead)[-1].body["reason"] == {"source": "code", "code": "work_recovered"}
    assert not StuckWorkRepository(lead.task_manager.storage_settings).open_incidents("team", "schedule")
    await report_stuck_schedules(lead, now=later + timedelta(minutes=6))
    assert len(chats(lead)) == 2


def record_block(lead, schedule_id: str, reason: str) -> None:
    """A saved worker policy with a recorded block, as the controller leaves it."""
    binding = ScheduleWorkerBindingV1(
        schedule_id=schedule_id, team_id="team", owner_canonical_user_id="jordan",
        target_agent_type="BackgroundOperationsAgent", definition_digest="d",
        execution_digest="e", revision=1, policy=ScheduleWorkerPolicySpecV1(),
        actor_principal_id="lead", authority_mode="runtime_default",
    )
    records = lead.stores.schedule_store.worker_records
    with records._connect() as conn:
        conn.execute(
            "INSERT INTO schedule_worker_bindings(schedule_id,team_id,owner_id,revision,payload_json) VALUES (?,?,?,?,?)",
            (schedule_id, "team", "jordan", 1, binding.model_dump_json()),
        )
        conn.commit()
    records.mark_blocked(schedule_id, "team", reason)


@pytest.mark.asyncio
async def test_a_block_the_owner_can_fix_goes_to_the_owner_only(tmp_path):
    from runtime_settings.schedule_repair_guidance import repair_instructions

    lead = make_lead(tmp_path)
    add_schedule(lead)
    record_block(lead, "nightly", SCHEDULE_EXECUTION_CHANGED)
    await report_stuck_schedules(lead, now=NOW + HOUR)
    (notice,) = notices(lead)
    assert "waiting for you to confirm the change" in notice.summary
    assert "execution.changes" in repair_instructions(SCHEDULE_EXECUTION_CHANGED)
    assert not notices(lead, person_id="admin-1", roles=(PERSON_ROLE_ADMIN,))


@pytest.mark.asyncio
async def test_a_failed_chat_send_is_retried_without_a_second_inbox_notice(tmp_path, caplog):
    lead = make_lead(tmp_path)
    add_schedule(lead)
    real_send = lead.protocol1.work_bridge.send_person_notify
    attempts = 0

    async def fail_once(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("NATS down")
        return await real_send(**kwargs)

    lead.protocol1.work_bridge.send_person_notify = AsyncMock(side_effect=fail_once)
    with caplog.at_level(logging.ERROR):
        await report_stuck_schedules(lead, now=NOW + HOUR)
    assert "event=stuck_work_report_failed" in caplog.text
    await report_stuck_schedules(lead, now=NOW + HOUR + timedelta(seconds=5))
    assert attempts == 2
    assert len(chats(lead)) == 1
    assert len(notices(lead)) == 1
    (incident,) = StuckWorkRepository(lead.task_manager.storage_settings).open_incidents("team", "schedule")
    assert incident.notified_at_utc is not None


@pytest.mark.asyncio
async def test_a_missed_one_time_reminder_is_turned_off_and_its_owner_told(tmp_path):
    lead = make_lead(tmp_path)
    add_schedule(
        lead,
        "crew-13",
        schedule_name="crew-13-launch-warning",
        cron_expression=None,
        cron_timezone=None,
        repeat_count=1,
        due=NOW - 2 * HOUR,
    )
    add_schedule(lead, "daily", schedule_name="daily-summary", due=NOW - 2 * HOUR)
    await report_stuck_schedules(lead, now=NOW)
    store = lead.stores.schedule_store
    assert not store.get_scheduled_message("crew-13").enabled
    assert store.get_scheduled_message("daily").enabled  # recurring: reported, not turned off
    titles = {n.title for n in notices(lead)}
    assert 'Schedule "crew-13-launch-warning" was missed' in titles
    assert 'Schedule "daily-summary" is not running' in titles
    missed = next(m for m in chats(lead) if "was missed" in m.body["text"])
    assert missed.body["reason"] == {"source": "code", "code": "schedule_run_missed"}
    assert "turned off so it does not arrive late" in missed.body["text"]


@pytest.mark.asyncio
async def test_a_missed_reminder_a_worker_claims_meanwhile_is_not_turned_off(tmp_path, monkeypatch):
    """The lead read the reminder as missed, then a worker claimed and started it (2026-10-17).

    The turn-off used to apply anyway: the run was delivered, its owner was
    told it was missed, and the row stayed turned off instead of finishing.
    """
    from custom_agents.stuck_schedules import StuckSchedules

    lead = make_lead(tmp_path)
    add_schedule(
        lead, "crew-13", cron_expression=None, cron_timezone=None, repeat_count=1, due=NOW - 2 * HOUR
    )
    read_missed = StuckSchedules.missed_final_runs

    def read_then_worker_claims(source, now, late_after):
        missed = read_missed(source, now, late_after)
        claim = lead.stores.schedule_store.claim_next_due(
            claimer_agent_id="worker", claimer_named_agent_type="BackgroundOperationsAgent", claimer_team_id="team"
        )
        assert claim["schedule_id"] == "crew-13"
        return missed

    monkeypatch.setattr(StuckSchedules, "missed_final_runs", read_then_worker_claims)
    await report_stuck_schedules(lead, now=NOW)

    assert lead.stores.schedule_store.get_scheduled_message("crew-13").enabled
    assert not [n for n in notices(lead) if "was missed" in n.title]
    assert not [m for m in chats(lead) if "was missed" in m.body["text"]]


@pytest.mark.asyncio
async def test_owner_not_vouched_refusal_notifies_owner_and_administrators_c25(tmp_path):
    """When the scheduler refuses permits as owner_not_vouched, both owner and admins are told (C25)."""

    lead = make_lead(tmp_path)
    add_schedule(lead, "unvouched_sched", due=NOW - 2 * HOUR)
    lead.stores.schedule_store.set_run_permit(
        "unvouched_sched",
        permit=None,
        owner_permit=None,
        checked_owner="jordan",
        recheck_at=NOW + HOUR,
        refusal_reason="owner_not_vouched",
    )

    await report_stuck_schedules(lead, now=NOW + HOUR)

    (owner_notice,) = notices(lead)
    assert "owner" in owner_notice.summary.lower()
    assert "vouched" in owner_notice.summary.lower()
    (admin_notice,) = notices(lead, person_id="admin-1", roles=(PERSON_ROLE_ADMIN,))
    assert admin_notice.title == owner_notice.title
    assert admin_notice.summary == owner_notice.summary
    (chat_frame,) = chats(lead)
    assert chat_frame.body["reason"] == {"source": "code", "code": "work_stuck"}
    assert "vouched" in chat_frame.body["text"].lower()


@pytest.mark.asyncio
async def test_c56_stuck_schedule_without_delivery_ref_and_missing_default_ref_skips_protocol1_chat_cleanly(
    tmp_path,
):
    """C56: owner_route_from_config and StuckSchedules.chat_route require a non-empty delivery_ref.

    With AgentProtocol1WorkBridge attached, a schedule lacking delivery_ref when
    runtime/default-delivery-ref.json is absent must skip chat cleanly instead of raising
    ValueError inside build_person_notify_body, so the incident is still marked notified
    and closed cleanly on recovery.
    """
    from custom_agents.instance_delivery_context import owner_route_from_config
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_agents.stuck_schedules import StuckSchedules
    from runtime_settings.instance_config import GatewayInstanceConfig

    config = GatewayInstanceConfig.create(
        instance_name="c56-instance",
        instance_root=str(tmp_path / "inst"),
        team_id="team",
        timezone="UTC",
    )
    config.user.canonical_user_id = "jordan"
    config.manager.response_queue_name = GATEWAY_ROUTE
    config_path = config.save()
    # Deliberately do NOT write runtime/default-delivery-ref.json.
    assert owner_route_from_config(config, "jordan") is None

    lead = make_lead(tmp_path)
    lead.instance_config_path = str(config_path)
    lead.protocol1.default_edge = "web"
    lead.protocol1.work_bridge = build_agent_protocol1_work_bridge(
        lead,
        SimpleNamespace(team="team", profile=SimpleNamespace(runtime="host-c56"), host=None),
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    add_schedule(
        lead,
        "legacy_no_ref",
        due=NOW - 2 * HOUR,
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="jordan",
                delivery_ref=None,
                scheduled_job_id="legacy_no_ref",
                delivery_mode="scheduled",
            )
        ),
    )

    schedule = lead.stores.schedule_store.get_scheduled_message("legacy_no_ref")
    assert StuckSchedules(lead).chat_route(schedule) is None

    # Must not raise ValueError; incident must be marked notified and inbox notice recorded.
    await report_stuck_schedules(lead, now=NOW + HOUR)
    repo = StuckWorkRepository(lead.task_manager.storage_settings)
    open_incidents = repo.open_incidents("team", "schedule")
    assert len(open_incidents) == 1
    assert open_incidents[0].notified_at_utc is not None
    assert len(notices(lead)) == 1
    assert not chats(lead)

    # Recovery must also close the incident cleanly without raising.
    ran = lead.stores.schedule_store.get_scheduled_message("legacy_no_ref")
    ran.next_fire_at = (NOW + 3 * HOUR).isoformat()
    lead.stores.schedule_store.add(ran)
    await report_stuck_schedules(lead, now=NOW + 2 * HOUR)
    assert not repo.open_incidents("team", "schedule")


@pytest.mark.asyncio
async def test_claimed_overdue_blocked_schedule_does_not_flap_and_recovers_on_real_change(
    tmp_path, caplog, monkeypatch
):
    """A live claim on an overdue blocked schedule emits undetermined=True so open incidents do not flap."""
    from custom_agents.stuck_schedules import (
        StuckSchedules,
        not_running,
        overdue_unclaimed,
    )

    now = datetime.now(timezone.utc)
    lead = make_lead(tmp_path)
    add_schedule(lead, "blocked_job", due=now - 2 * HOUR)
    record_block(lead, "blocked_job", SCHEDULE_EXECUTION_CHANGED)

    # Unclaimed and overdue past review_interval -> opens one incident and notifies once.
    await report_stuck_schedules(lead, now=now)
    repo = StuckWorkRepository(lead.task_manager.storage_settings)
    (open_incident,) = repo.open_incidents("team", "schedule")
    assert open_incident.notified_at_utc is not None
    assert len(notices(lead)) == 1
    assert len(chats(lead)) == 1

    # Worker briefly claims the blocked schedule before rejecting and releasing it; next_fire_at is unchanged.
    claim = lead.stores.schedule_store.claim_next_due(
        claimer_agent_id="worker-1",
        claimer_named_agent_type="BackgroundOperationsAgent",
        claimer_team_id="team",
    )
    assert claim is not None and claim["schedule_id"] == "blocked_job"
    row = lead.stores.schedule_store.get_row("blocked_job")
    schedule = lead.stores.schedule_store.get_scheduled_message("blocked_job")
    assert row is not None and schedule is not None

    # UI card helpers keep their unclaimed semantics intact.
    assert overdue_unclaimed(row, team_id="team", now=now) is False
    assert not_running(lead.stores.schedule_store, schedule, now=now) is None

    # Findings emit undetermined=True so the already-open incident stays open without flapping.
    findings = StuckSchedules(lead).findings(now)
    assert len(findings) == 1
    assert findings[0].subject_id == "blocked_job"
    assert findings[0].undetermined is True

    caplog.clear()
    with caplog.at_level(logging.INFO):
        await report_stuck_schedules(lead, now=now + timedelta(seconds=1))
    assert "event=stuck_work_recovered" not in caplog.text
    assert [i.incident_id for i in repo.open_incidents("team", "schedule")] == [open_incident.incident_id]
    assert len(notices(lead)) == 1
    assert len(chats(lead)) == 1

    # Worker releases the claim after rejecting -> next pass keeps the same open incident with no duplicate notice.
    assert lead.stores.schedule_store.release_claim(
        "blocked_job",
        claim_token=str(claim["claim_token"]),
        claimer_agent_id="worker-1",
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        await report_stuck_schedules(lead, now=now + timedelta(seconds=2))
    assert "event=stuck_work_notified" not in caplog.text
    assert [i.incident_id for i in repo.open_incidents("team", "schedule")] == [open_incident.incident_id]
    assert len(notices(lead)) == 1
    assert len(chats(lead)) == 1

    # Genuine recovery 1: advancing next_fire_at closes the incident as recovered.
    ran = lead.stores.schedule_store.get_scheduled_message("blocked_job")
    assert ran is not None
    ran.next_fire_at = (now + 20 * HOUR).isoformat()
    lead.stores.schedule_store.add(ran)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        await report_stuck_schedules(lead, now=now + timedelta(seconds=3))
    assert "event=stuck_work_recovered" in caplog.text
    assert not repo.open_incidents("team", "schedule")
    assert len(notices(lead)) == 2
    assert len(chats(lead)) == 2

    # Genuine recovery 2, 3, 4: finishing (remaining_count=0), disabling, and removing all close open incidents.
    for sched_id, mode, expected_title_part in (
        ("finishing_job", "finish", "ran"),
        ("disabled_job", "disable", "is no longer waiting"),
        ("removed_job", "remove", "is no longer waiting"),
    ):
        add_schedule(lead, sched_id, schedule_name=sched_id, due=now - 2 * HOUR)
        await report_stuck_schedules(lead, now=now)
        assert any(i.subject_id == sched_id for i in repo.open_incidents("team", "schedule"))
        if mode == "finish":
            with lead.stores.schedule_store._repository._connect() as conn:
                conn.execute("UPDATE scheduled_messages SET remaining_count = 0 WHERE schedule_id = ?", (sched_id,))
                conn.commit()
            # Keep the finishing row retained (as when its last admitted run is still in progress).
            with monkeypatch.context() as mp:
                mp.setattr(lead.stores.schedule_store, "prune_expired", lambda **_kw: 0)
                await report_stuck_schedules(lead, now=now + timedelta(seconds=5))
        elif mode == "disable":
            lead.stores.schedule_store.set_enabled(sched_id, enabled=False)
            await report_stuck_schedules(lead, now=now + timedelta(seconds=5))
        else:
            lead.stores.schedule_store.remove(sched_id)
            await report_stuck_schedules(lead, now=now + timedelta(seconds=5))
        assert not any(i.subject_id == sched_id for i in repo.open_incidents("team", "schedule"))
        assert any(sched_id in n.title and expected_title_part in n.title for n in notices(lead))


@pytest.mark.asyncio
async def test_normally_claimed_overdue_schedule_opens_no_incident(tmp_path):
    """An overdue schedule with a live claim and no prior incident never opens or notifies a new incident."""
    now = datetime.now(timezone.utc)
    lead = make_lead(tmp_path)
    add_schedule(lead, "normal_claimed", due=now - 2 * HOUR)

    claim = lead.stores.schedule_store.claim_next_due(
        claimer_agent_id="worker-1",
        claimer_named_agent_type="BackgroundOperationsAgent",
        claimer_team_id="team",
    )
    assert claim is not None and claim["schedule_id"] == "normal_claimed"

    await report_stuck_schedules(lead, now=now)
    repo = StuckWorkRepository(lead.task_manager.storage_settings)
    assert not repo.open_incidents("team", "schedule")
    assert not notices(lead)
    assert not chats(lead)
