"""Tests for pure timed-wait rules, the ``wait`` / ``long_wait`` tools, and A4/A5 checks."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.types.tools import ToolContext

from access_control.identity import ENV_SCHEDULER_SIGNING_KEY, ISSUER_GATEWAY, ISSUER_SCHEDULER, ContextSigner
from custom_agents import timed_waits as timed_waits_rules
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_agents.timed_waits import (
    LONG_WAIT_TOOL_NAME,
    TIMED_WAIT_KIND,
    TIMED_WAIT_STARTED_EVENT,
    WAIT_TOOL_NAME,
    WaitLedger,
)
from custom_messages.contracts.access_v2 import TaskContextV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import BUBBLED_ENTRY_ID_KEY, Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    ScheduleManagementClass,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_tools.providers.timed_waits import wait
from custom_tools.runtime_context import DurableWaitRequest, pending_durable_wait, set_agent_ref, task_work
from runtime_settings.timed_waits import TimedWaitLimits
from tests.broker_access_support import (
    TEST_TEAM,
    context_signer,
    forget_task_context_keys,
    use_scheduler_key,
)

BASE_TIME = datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)
TASK_ID = "task-timed-wait"
AGENT_ID = "agent-worker-1"


def _make_tool_context(
    tool_use_id: str,
    *,
    tool_name_str: str = "wait",
    messages: list[dict[str, Any]] | None = None,
) -> ToolContext:
    msg_list = list(messages) if messages is not None else []
    fake_strands = SimpleNamespace(messages=msg_list)
    return ToolContext(
        tool_use={"toolUseId": tool_use_id, "name": tool_name_str, "input": {}},
        agent=fake_strands,  # type: ignore[arg-type]
        invocation_state={},
    )


def _record_started_wait(
    manager: TaskManager,
    task_id: str,
    *,
    tool_use_id: str,
    minutes: int,
    wait_id: str | None = None,
    tool: str = WAIT_TOOL_NAME,
    requested_at: datetime = BASE_TIME,
    reason: str = "wait for deploy",
) -> None:
    resume_at = requested_at + timedelta(minutes=minutes)
    details: dict[str, Any] = {
        "event": TIMED_WAIT_STARTED_EVENT,
        "tool": tool,
        "tool_use_id": tool_use_id,
        "minutes": minutes,
        "requested_at": requested_at.isoformat(),
        "resume_at": resume_at.isoformat(),
        "reason": reason,
    }
    if wait_id:
        details["wait_id"] = wait_id
    manager.append_history_entry(
        task_id,
        f"Waiting {minutes} minutes.",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details=details,
    )


def _make_manager(db_path: Path, *, task_id: str = TASK_ID, meta: MessageMeta | None = None) -> TaskManager:
    mgr = TaskManager(db_path=str(db_path))
    mgr.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    assert mgr.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="run check"),
        MessageHeader(from_agent_id="gateway"),
        meta or MessageMeta(),
        owner_person_id=None,
    )
    return mgr


def _reload_manager(db_path: Path) -> TaskManager:
    mgr = TaskManager(db_path=str(db_path))
    mgr.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    mgr.restore_runtime_state()
    return mgr


def _make_agent(
    manager: TaskManager,
    *,
    limits: TimedWaitLimits | None = None,
    auth_enabled: bool = True,
    tools: tuple[Any, ...] = (wait,),
    schedule_store: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=AGENT_ID,
        team_id=TEST_TEAM,
        named_agent_type="Worker",
        task_manager=manager,
        timed_wait_limits=limits or TimedWaitLimits(),
        authorization_config={"enabled": auth_enabled},
        tools=list(tools),
        _schedule_store=schedule_store,
    )


# -- Pure rules (Unit 10) -------------------------------------------------------------------


def test_wait_ledger_counts_both_tools_deduplicates_tool_use_id_and_survives_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "manager.db"
    mgr = _make_manager(db_path)
    _record_started_wait(mgr, TASK_ID, tool_use_id="tu-1", minutes=8, tool=WAIT_TOOL_NAME)
    _record_started_wait(mgr, TASK_ID, tool_use_id="tu-1", minutes=8, tool=WAIT_TOOL_NAME)  # duplicate
    _record_started_wait(mgr, TASK_ID, tool_use_id="tu-2", minutes=30, tool=LONG_WAIT_TOOL_NAME)
    mgr.append_history_entry(TASK_ID, "unrelated event", details={"event": "other", "minutes": 999})

    ledger = WaitLedger.from_history(mgr.get_task_info(TASK_ID))
    assert ledger.total_minutes == 38
    assert ledger.has_started("tu-1")
    assert ledger.has_started("tu-2")

    # Reload from SQLite in a brand-new TaskManager (restart).
    restarted = _reload_manager(db_path)
    restarted_ledger = WaitLedger.from_history(restarted.get_task_info(TASK_ID))
    assert restarted_ledger.total_minutes == 38
    assert restarted_ledger.entries_by_wait_id["tu-2"].minutes == 30


# -- Tool tests: pause, resume, A4 budgets, C04 auth-off ------------------------------------


@pytest.mark.asyncio
async def test_wait_requests_durable_wait_and_returns_paused_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])

    mgr = _make_manager(tmp_path / "manager.db")
    agent = _make_agent(mgr)
    ctx = _make_tool_context("tu-pause-1")

    set_agent_ref(agent)  # type: ignore[arg-type]
    try:
        with task_work(TASK_ID, can_pause=True):
            raw = await wait(10, "Portainer redeploy", ctx)
            req = pending_durable_wait()
    finally:
        set_agent_ref(None)

    assert isinstance(req, DurableWaitRequest)
    assert req.kind == TIMED_WAIT_KIND
    assert req.wait_id.startswith("timed_wait_")
    assert req.reason["kind"] == TIMED_WAIT_KIND
    assert req.reason["tool"] == WAIT_TOOL_NAME
    assert req.reason["tool_use_id"] == "tu-pause-1"
    assert req.reason["wait_id"] == req.wait_id
    assert req.reason["minutes"] == 10
    assert req.reason["reason"] == "Portainer redeploy"
    assert req.reason["requested_at"] == BASE_TIME.isoformat()
    assert req.reason["resume_at"] == (BASE_TIME + timedelta(minutes=10)).isoformat()

    result = json.loads(raw)
    assert result["status"] == "waiting"
    assert result["wait_id"] == req.wait_id
    assert result["minutes"] == 10
    assert result["reason"] == "Portainer redeploy"
    assert result["resume_at"] == (BASE_TIME + timedelta(minutes=10)).isoformat()


# -- A5 + C06: recurring schedule next-run check with real ScheduleStore --------------------


def _scheduler_signed_meta(schedule_id: str) -> MessageMeta:
    import os

    now = datetime.now(timezone.utc)
    signer = ContextSigner.from_value(ISSUER_SCHEDULER, os.environ[ENV_SCHEDULER_SIGNING_KEY])
    signed = signer.sign(
        TaskContextV1(
            context_id=f"ctx-sched-{schedule_id}",
            issuer=ISSUER_SCHEDULER,
            team_id=TEST_TEAM,
            person_id="alice",
            person_roles=("member",),
            schedule_id=schedule_id,
            issued_at_utc=now,
            expires_at_utc=now + timedelta(hours=1),
        )
    )
    return MessageMeta(gateway_context=GatewayContext(task_context=signed))


def _gateway_signed_meta(schedule_id: str | None = None) -> MessageMeta:
    now = datetime.now(timezone.utc)
    signed = context_signer().sign(
        TaskContextV1(
            context_id=f"ctx-gw-{schedule_id or 'chat'}",
            issuer=ISSUER_GATEWAY,
            team_id=TEST_TEAM,
            person_id="alice",
            person_roles=("member",),
            schedule_id=schedule_id,
            issued_at_utc=now,
            expires_at_utc=now + timedelta(hours=1),
        )
    )
    return MessageMeta(gateway_context=GatewayContext(task_context=signed))


def _claim_and_advance(store: ScheduleStore, schedule_id: str) -> ScheduledMessage:
    claimed = store.claim_next_due(
        claimer_agent_id=AGENT_ID,
        claimer_named_agent_type="Worker",
        claimer_team_id=TEST_TEAM,
        allow_unscoped=True,
    )
    assert claimed is not None and claimed["schedule_id"] == schedule_id
    outcome = store.update_after_fire(
        schedule_id,
        claim_token=claimed["claim_token"],
        claimer_agent_id=AGENT_ID,
        due_at=claimed["next_fire_at"],
    )
    assert outcome.value in {"advanced", "finished", "finishing"}
    loaded = store.read_scheduled_message(schedule_id)
    assert loaded is not None
    return loaded


@pytest.mark.asyncio
async def test_recurring_interval_and_cron_schedules_refuse_overlapping_wait_via_real_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_scheduler_key(monkeypatch)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now)
    try:
        db_path = tmp_path / "team.db"
        store = ScheduleStore(db_path=str(db_path))

        # 1. Recurring interval schedule (every 10 minutes), claimed and advanced normally.
        interval_sched = ScheduledMessage(
            schedule_id="sched-interval",
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_id="t-int", task_type=MessageMetaType.REQUEST, problem_statement="interval job"),
            interval_ms=10 * 60 * 1000,
            repeat_count=None,
            next_fire_at=(now - timedelta(seconds=5)).isoformat(),
            enabled=True,
        )
        store.add(interval_sched)
        advanced_interval = _claim_and_advance(store, "sched-interval")
        assert advanced_interval.next_fire_at is not None

        mgr = _make_manager(db_path, task_id="task-int", meta=_scheduler_signed_meta("sched-interval"))
        agent = _make_agent(mgr, schedule_store=store)

        set_agent_ref(agent)  # type: ignore[arg-type]
        try:
            with task_work("task-int", can_pause=True):
                # 11 minutes is definitely >= next_fire_at (~10 minutes away).
                refused = json.loads(await wait(11, "too long for interval", _make_tool_context("tu-int-over")))
                assert refused["status"] == "refused"
                assert advanced_interval.next_fire_at in refused["reason"]
                assert "next run" in refused["reason"]

                # 5 minutes fits well before the next fire.
                paused = json.loads(await wait(5, "fits before next interval", _make_tool_context("tu-int-ok")))
                assert paused["status"] == "waiting"
                assert pending_durable_wait() is not None
        finally:
            set_agent_ref(None)

        # 2. Recurring cron schedule (every 15 minutes), claimed and advanced normally.
        cron_sched = ScheduledMessage(
            schedule_id="sched-cron",
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_id="t-cron", task_type=MessageMetaType.REQUEST, problem_statement="cron job"),
            cron_expression="*/15 * * * *",
            cron_timezone="UTC",
            repeat_count=None,
            next_fire_at=(now - timedelta(seconds=5)).isoformat(),
            enabled=True,
        )
        store.add(cron_sched)
        advanced_cron = _claim_and_advance(store, "sched-cron")
        assert advanced_cron.next_fire_at is not None

        mgr.add_task(
            Task(task_id="task-cron", task_type=MessageMetaType.REQUEST, problem_statement="cron"),
            MessageHeader(from_agent_id="scheduler"),
            _scheduler_signed_meta("sched-cron"),
            owner_person_id=None,
        )
        set_agent_ref(agent)  # type: ignore[arg-type]
        try:
            with task_work("task-cron"):
                refused_cron = json.loads(await wait(16, "past next cron fire", _make_tool_context("tu-cron-over")))
                assert refused_cron["status"] == "refused"
                assert advanced_cron.next_fire_at in refused_cron["reason"]
        finally:
            set_agent_ref(None)
    finally:
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_bubbled_child_wait_does_not_count_against_parent_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delegated subtask's bubbled timed_wait_started entry must not consume its parent's wait budget."""

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    mgr = _make_manager(tmp_path / "manager.db", task_id="parent-task")
    subtask = Task(
        task_id="child-task",
        parent_task_id="parent-task",
        task_type=MessageMetaType.REQUEST,
        problem_statement="worker step",
    )
    assert (
        mgr.add_subtask(
            "parent-task",
            subtask,
            MessageHeader(from_agent_id="worker"),
            MessageMeta(),
        )
        is not None
    )
    _record_started_wait(mgr, "child-task", tool_use_id="tu-child", wait_id="wait-child", minutes=15)
    child_info = mgr.get_task_info("child-task")
    assert child_info is not None
    child_info.task.answer = "child done"
    mgr.update_main_task_state("child-task", ProgressState.COMPLETED, BASE_TIME.isoformat())
    mgr.bubble_subtask_result("parent-task", "child-task")

    parent_info = mgr.get_task_info("parent-task")
    assert parent_info is not None
    bubbled_waits = [
        entry
        for entry in parent_info.task.execution_history
        if entry.details
        and entry.details.get("event") == TIMED_WAIT_STARTED_EVENT
        and entry.details.get(BUBBLED_ENTRY_ID_KEY)
    ]
    assert len(bubbled_waits) == 1
    assert WaitLedger.from_history(parent_info).total_minutes == 0

    # Parent still has its full 20-minute without-approval wait budget.
    agent = _make_agent(mgr)
    set_agent_ref(agent)  # type: ignore[arg-type]
    try:
        with task_work("parent-task", can_pause=True):
            res = json.loads(await wait(10, "parent waits after child finished", _make_tool_context("tu-parent-wait")))
            assert res["status"] == "waiting"
    finally:
        set_agent_ref(None)


@pytest.mark.asyncio
async def test_unverifiable_task_identity_refuses_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When signed identity material is present but cannot be verified, refuse the wait fail-safe."""

    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now)

    # 1. Context signed with a key unknown to the runtime verifier (chat task with unverifiable gateway context).
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    unknown_signer = ContextSigner(ISSUER_GATEWAY, "unknown-key", Ed25519PrivateKey.generate())
    bad_signed = unknown_signer.sign(
        TaskContextV1(
            context_id="ctx-bad-sig",
            issuer=ISSUER_GATEWAY,
            team_id=TEST_TEAM,
            person_id="alice",
            person_roles=("member",),
            issued_at_utc=now,
            expires_at_utc=now + timedelta(hours=1),
        )
    )
    bad_meta = MessageMeta(gateway_context=GatewayContext(task_context=bad_signed))
    mgr = _make_manager(tmp_path / "manager.db", task_id="task-bad-id", meta=bad_meta)
    agent = _make_agent(mgr, schedule_store=ScheduleStore(db_path=str(tmp_path / "team.db")))

    use_scheduler_key(monkeypatch)
    try:
        set_agent_ref(agent)  # type: ignore[arg-type]
        try:
            with task_work("task-bad-id"), caplog.at_level(logging.WARNING):
                refused = json.loads(await wait(10, "wait with bad context", _make_tool_context("tu-bad-id")))
            assert refused["status"] == "refused"
            assert "signed identity could not be verified" in refused["reason"].lower()
            assert "schedule identity" not in refused["reason"].lower()
            assert "event=timed_wait_refused" in caplog.text
            assert "reason=identity_unverifiable" in caplog.text

            # 2. Verifier raises RuntimeError while identity material is present.
            from custom_agents import access_runtime

            def broken_verifier(_agent: Any, _access: Any = None) -> Any:
                raise RuntimeError("task storage unavailable")

            monkeypatch.setattr(access_runtime, "verified_task_context", broken_verifier)
            caplog.clear()
            with task_work("task-bad-id"), caplog.at_level(logging.WARNING):
                refused_err = json.loads(await wait(10, "wait with broken verifier", _make_tool_context("tu-err-id")))
            assert refused_err["status"] == "refused"
            assert "signed identity could not be verified" in refused_err["reason"].lower()
            assert "schedule identity" not in refused_err["reason"].lower()
            assert "event=timed_wait_refused" in caplog.text
            assert "reason=identity_unverifiable" in caplog.text
        finally:
            set_agent_ref(None)
    finally:
        forget_task_context_keys()
