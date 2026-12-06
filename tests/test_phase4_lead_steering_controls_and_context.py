"""Phase 4 Step 5 (CP8): Lead steering context, svc.team controls, fn:steering Strands tools, priority scheduling, C10, and B4 recovery."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest

from custom_agents.lead_steering_context import build_lead_steering_context
from custom_agents.lead_steering_controls import (
    decide_steering_session,
    set_request_intent,
)
from custom_agents.lead_steering_runtime import (
    build_turn_steering_instruction,
    get_lead_steering_coordinator,
    handle_post_steering_turn_check,
    request_priority_steering_turn,
)
from custom_agents.runtime_recovery import _transition_recovered_tasks
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.task_queue_safety import next_ready_task
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskUpsert,
)
from custom_messages.contracts.routing_v1 import INTENT_TEXT_MAX_CHARS, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import KINDS
from custom_tools.providers.steering import decide_steering, set_intent
from custom_tools.runtime_context import set_agent_ref, task_work
from storage.config import SqliteStorageSettings, StorageSettings
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import STEERING_STATE_WITH_LEAD
from team_services.steering_decisions import SteeringDecisionService
from team_services.tasks import TaskOperations
from tests import test_phase4_steering_decide_and_intent as _decide_helpers
from tests import test_phase4_steering_hold_service as _hold_helpers
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.test_protocol1_durable_receiver import TEAM


class _LeadMiniTaskManager:
    def __init__(self, task_infos: dict[str, Any], *, storage_settings: Any = None, runtime_store: Any = None) -> None:
        self._tasks = dict(task_infos)
        self.operations_runtime = TaskOperationRuntime()
        self.storage_settings = storage_settings
        self.runtime_state_store = runtime_store
        self.task_state = SimpleNamespace(
            task_queue=deque(),
            human_interaction_blockers={},
        )
        self._logger = logging.getLogger("test.cp8.lead_tm")

    def get_task_info(self, task_id: str) -> Any:
        return self._tasks.get(task_id)

    def get_locally_executable_task_infos(self) -> list[Any]:
        return list(self._tasks.values())

    def resolve_root_task_id(self, task_id: str) -> str:
        info = self._tasks.get(task_id)
        if info is not None and getattr(info.task, "parent_task_id", None):
            return str(info.task.parent_task_id)
        return task_id

    def is_locally_executable_task(self, task_id: str) -> bool:
        return task_id in self._tasks

    def is_runnable_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.ACCEPTED, ProgressState.IN_PROGRESS, ProgressState.RETRYING}

    def is_blocked_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.WAITING, ProgressState.PAUSED}

    def is_executing_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.IN_PROGRESS, ProgressState.RETRYING}

    def is_terminal_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.COMPLETED, ProgressState.CANCELLED, ProgressState.FAILED}

    def can_start_new_task(self) -> bool:
        return True

    def get_pending_recoverable_pause(self, _task_id: str) -> Any:
        return None

    def get_active_runtime_lease(self, _task_id: str) -> Any:
        return None

    def has_pending_subtasks(self, _task_id: str) -> bool:
        return False

    def has_pending_plan_or_recovery_children(self, _task_id: str) -> bool:
        return False

    def is_waiting_on_task_query(self, _task_id: str) -> bool:
        return False

    def is_plan_execution_root_active(self, _task_id: str) -> bool:
        return False

    def is_final_review_pending(self, _task_id: str) -> bool:
        return False

    def update_main_task_state(self, task_id: str, new_state: ProgressState, _ts: str) -> None:
        info = self._tasks.get(task_id)
        if info is not None:
            info.state = new_state

    def enqueue_task(self, task_id: str, *, front: bool = False) -> None:
        q = self.task_state.task_queue
        if task_id in q:
            return
        if front:
            q.appendleft(task_id)
        else:
            q.append(task_id)

    def _persist_runtime_state(self) -> None:
        return None

    def _check_queue_backlog_warning(self) -> None:
        return None

    def append_history_entry(
        self,
        task_id: str,
        summary: str,
        *,
        entry_type: TaskHistoryType = TaskHistoryType.TASK_EVENT,
        importance: TaskHistoryImportance = TaskHistoryImportance.NORMAL,
        details: Optional[dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> Optional[TaskHistoryEntry]:
        info = self._tasks.get(task_id)
        if info is None:
            return None
        entry = TaskHistoryEntry(
            entry_type=entry_type,
            importance=importance,
            summary=summary,
            details=dict(details or {}),
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        )
        info.task.execution_history.append(entry)
        return entry


def _make_root_info(
    task_id: str,
    *,
    state: ProgressState = ProgressState.WAITING,
    person_ref: str = "pref_alice",
    authority: Optional[dict[str, Any]] = None,
    plan: Optional[dict[str, Any]] = None,
) -> Any:
    task = Task(
        task_id=task_id,
        parent_task_id=None,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Prepare Q4 market brief",
        task_state=[(state, "2026-12-06T12:00:00Z")],
    )
    gw = SimpleNamespace(task_context=authority) if authority is not None else None
    meta: Any = (
        SimpleNamespace(conversation_id=f"conv_{task_id}", gateway_context=gw)
        if gw is not None
        else MessageMeta(conversation_id=f"conv_{task_id}")
    )
    return SimpleNamespace(
        task=task,
        state=state,
        header=MessageHeader(from_agent_id="gateway", to_agent_id="lead_1", response_routing_key="edge:edge-1"),
        meta=meta,
        owner_person_id="user_alice",
        person_ref=person_ref,
        execution_plan=plan,
    )


def _authority_token(root_task_id: str, person_ref: str = "pref_alice") -> Any:
    return signed_task_token(person_ref, team_id=TEAM, roles=("admin",), root_task_id=root_task_id)


def _seed_ledger_root_and_subtasks(
    runtime_store: Any,
    *,
    now_iso: str,
    intent_version: int,
    intent_text: str,
    subtasks: tuple[tuple[int, str, str, str], ...],
    person_ref: str = "pref_alice",
) -> WorkLedger:
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id="lead_1")
    labels = tuple(
        WorkLedgerLabelAllocation(
            task_id="root_1",
            label_kind=LABEL_KIND_SUBTASK,
            record_id=sub_id,
            idempotency_key=f"sub:{sub_id}",
            state="claimed",
            summary=summary,
            metadata={"agent_type": agent_type, "instructions": summary},
            explicit_number=num,
            now=now_iso,
        )
        for num, sub_id, agent_type, summary in subtasks
    )
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root_1",
                    root_task_id="root_1",
                    parent_task_id=None,
                    requester_target="edge",
                    requester_id="edge-1",
                    requester_role="person",
                    person_ref=person_ref,
                    state="waiting",
                    intent_version=intent_version,
                    intent_text=intent_text,
                    now=now_iso,
                ),
            ),
            label_allocations=labels,
        )
    )
    return ledger


@pytest.mark.asyncio
async def test_build_lead_steering_context_renders_all_open_sessions_fenced_accounts_unreachable_and_choices(
    tmp_path: Path,
) -> None:
    """CP8: Code-built steering context renders ALL open sessions, fenced untrusted fields, accounts, unreachable markers, intent, plan, and choices."""

    setup_env: Any = getattr(_hold_helpers, "_setup_env")
    verify: Any = getattr(_hold_helpers, "_verify")
    build_stack: Any = getattr(_decide_helpers, "_build_service_stack")
    lead_frame: Any = getattr(_decide_helpers, "_lead_frame")
    seed_req: Any = getattr(_decide_helpers, "_seed_request_with_subtasks")

    ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts.db")))
    env = setup_env(ts_settings, tmp_path)
    clock = env["clock"]
    now = clock.now
    now_iso = format_timestamp(now)
    custody: TeamCustodyRepository = env["custody_repo"]

    seed_req(
        custody,
        person_ref=env["alice_ref"],
        now=now,
        root_id="root_1",
        conversation_id="conv_root_1",
        subtasks=(
            ("sub_1", "worker_1", "Researcher"),
            ("sub_2", "worker_offline", "Analyst"),
        ),
    )

    att_q4 = {
        "attachment_id": "att_q4",
        "kind": "document",
        "blob": {"name": "q4_margins.csv", "media_type": "text/csv", "size": 2048, "sha256": "A" * 43},
    }

    async def _owned(_blob: Any, *, person_ref: str) -> bool:
        return bool(person_ref == env["alice_ref"])

    stack = build_stack(env, offline_agents={"worker_offline"})
    decisions = SteeringDecisionService(
        team_id=TEAM,
        repository=custody,
        custody_service=stack["custody"],
        person_steering=stack["steering"],
        team_view=stack["view"],
        attachment_owned_by=_owned,
        clock=lambda: clock.now,
    )
    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody,
        custody_service=stack["custody"],
        stopper=env["stopper"],
        people=env["people"],
        steering=stack["steering"],
        steering_decisions=decisions,
        team_view=cast(Any, stack["view"]),
        attachment_owned_by=_owned,
        clock=lambda: clock.now,
    )

    # Set request intent v1 via real intent.set handler.
    intent_reply = await ops.handle(
        lead_frame(
            kind="intent.set",
            body={
                "request_id": "req_intent_1",
                "root_task_id": "root_1",
                "seen_version": 0,
                "text": "Produce Q4 US revenue brief only (exclude EMEA).",
            },
            token_root_task_id="root_1",
            person_ref=env["alice_ref"],
        )
    )
    assert intent_reply["outcome"] == "ok" and intent_reply["version"] == 1

    # Start TWO overlapping steering sessions (ps_1 with attachment+replied_message and ps_2).
    r1 = await ops.handle(
        verify(
            env,
            "tasks.steer",
            {
                "steer_id": "ps_1",
                "task_id": "root_1",
                "text": "Drop EMEA and double-check the Q4 US margin table.",
                "attachments": [att_q4],
                "replied_message": {
                    "author": "assistant",
                    "author_name": "TeamLead",
                    "text": "Drafting US + EMEA tables now.",
                    "shortened": False,
                },
            },
            person_ref=env["alice_ref"],
            command_id="ps_1",
        )
    )
    assert r1["outcome"] == "ok" and r1["holds_sent"] == 1

    r2 = await ops.handle(
        verify(
            env,
            "tasks.steer",
            {
                "steer_id": "ps_2",
                "task_id": "root_1",
                "text": "Also highlight gross margin YoY delta.",
            },
            person_ref=env["alice_ref"],
            command_id="ps_2",
        )
    )
    assert r2["outcome"] == "ok" and r2["holds_sent"] == 1

    # Record immediate + safe_point task.account from worker_1 for ps_1.
    with custody._connect() as conn:
        conn.execute(
            """
            UPDATE team_services_steering_targets
               SET immediate_account_json = ?,
                   immediate_account_at = ?,
                   safe_point_account_json = ?,
                   safe_point_account_at = ?
             WHERE team_id = ? AND person_steering_id = ? AND task_id = ?
            """,
            (
                json.dumps(
                    {
                        "stage": {
                            "type": "immediate",
                            "current_step": "Aggregating Q4 US + EMEA rows",
                            "tools_in_progress": ["fn:files"],
                            "held_actions": [
                                {
                                    "action_id": "act_email_1",
                                    "action_type": "send_email",
                                    "state": "held",
                                    "summary": "Held outbound draft email",
                                }
                            ],
                            "assumptions": [{"assumption_id": "a1", "text": "Assumed EMEA included"}],
                        }
                    }
                ),
                now_iso,
                json.dumps({"stage": {"type": "safe_point", "note": "Paused cleanly before writing report."}}),
                format_timestamp(now + timedelta(seconds=3)),
                TEAM,
                "ps_1",
                "sub_1",
            ),
        )
        conn.commit()

    # Seed WorkLedger short labels (S1, S2) on lead's runtime store.
    lead_store_settings = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_state.db"))
    )
    runtime_store = create_runtime_state_repository(storage_settings=lead_store_settings)
    _seed_ledger_root_and_subtasks(
        runtime_store,
        now_iso=now_iso,
        intent_version=1,
        intent_text="Produce Q4 US revenue brief only (exclude EMEA).",
        subtasks=(
            (1, "sub_1", "Researcher", "Compile Q4 US + EMEA table from ledger."),
            (2, "sub_2", "Analyst", "Chart EMEA vs US revenue."),
        ),
    )

    root_info = _make_root_info(
        "root_1",
        plan={"goal": "Deliver Q4 brief", "steps": ["1. Gather figures", "2. Synthesize summary"]},
    )
    tm = _LeadMiniTaskManager({"root_1": root_info}, storage_settings=ts_settings, runtime_store=runtime_store)
    lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tm,
        _team_custody_repository=custody,
    )

    rendered = build_lead_steering_context(lead, root_task_id="root_1", custody_repo=custody)
    assert rendered is not None
    assert "Open Steering Sessions (2)" in rendered
    assert "ps_1" in rendered and "ps_2" in rendered
    assert "Drop EMEA and double-check the Q4 US margin table." in rendered
    assert "Also highlight gross margin YoY delta." in rendered
    assert "<<<" in rendered
    assert "Drafting US + EMEA tables now." in rendered
    assert "q4_margins.csv" in rendered
    assert "current_intent_version: 1" in rendered
    assert "Produce Q4 US revenue brief only (exclude EMEA)." in rendered
    assert "Deliver Q4 brief" in rendered
    assert "S1 (sub_1)" in rendered
    assert "Aggregating Q4 US + EMEA rows" in rendered
    assert "[held] send_email (act_email_1)" in rendered
    assert "Assumed EMEA included" in rendered
    assert "Paused cleanly before writing report." in rendered
    assert "S2 (sub_2)" in rendered
    assert "UNREACHABLE / CUT-OFF" in rendered
    assert "set_intent(seen_version=1" in rendered
    assert "decide_steering" in rendered
    assert "['sub_1']" in rendered


@pytest.mark.asyncio
async def test_lead_steering_controls_and_strands_tools_roundtrip_auth_labels_and_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP8: decide_steering and set_intent enforce lead-only + root_task auth, resolve S1 labels, cap intent text, and handle conflicts."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    now_iso = format_timestamp(datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc))
    lead_store_settings = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_ctrl.db"))
    )
    runtime_store = create_runtime_state_repository(storage_settings=lead_store_settings)
    tok_root_1 = _authority_token("root_1")
    tok_root_2 = _authority_token("root_2")
    _seed_ledger_root_and_subtasks(
        runtime_store,
        now_iso=now_iso,
        intent_version=0,
        intent_text="",
        subtasks=((1, "sub_1", "Researcher", "Subtask 1"),),
        person_ref=str(tok_root_1.person),
    )

    root_info = _make_root_info(
        "root_1",
        state=ProgressState.IN_PROGRESS,
        person_ref=str(tok_root_1.person),
        authority=tok_root_1,
    )
    other_info = _make_root_info(
        "root_2",
        state=ProgressState.WAITING,
        person_ref=str(tok_root_2.person),
        authority=tok_root_2,
    )
    tm = _LeadMiniTaskManager({"root_1": root_info, "root_2": other_info}, runtime_store=runtime_store)
    lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tm,
    )
    worker = SimpleNamespace(
        id="worker_1",
        team_id=TEAM,
        is_team_lead=False,
        task_manager=tm,
    )

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: str(tok_root_1.person))

    sent_calls: list[tuple[str, dict[str, Any], Any]] = []

    async def _fake_ask_team(
        _agent: Any, kind: str, body: dict[str, Any], *, authority: Any = None, timeout: Any = None
    ) -> dict[str, Any]:
        _ = timeout
        KINDS[kind].body_model.validate_python(body)
        sent_calls.append((kind, dict(body), authority))
        if kind == "intent.set" and body.get("seen_version") == 0:
            return {"outcome": "ok", "version": 1, "root_task_id": body["root_task_id"]}
        if kind == "intent.set":
            return {"outcome": "changed_since_read", "current_version": 2}
        return {"outcome": "ok", "state": "decided", "sent": len(body["decision"].get("actions", [])), "unreachable": []}

    monkeypatch.setattr("custom_agents.lead_steering_controls.ask_team", _fake_ask_team)

    # 1. Worker (non-lead) is refused on both controls.
    with pytest.raises(PermissionError, match="only be sent by the team lead"):
        await decide_steering_session(
            worker,
            person_steering_id="ps_1",
            decision={"type": "decided", "actions": [{"task_id": "sub_1", "action": {"type": "release"}}]},
            root_task_id="root_1",
        )
    with pytest.raises(PermissionError, match="only be sent by the team lead"):
        await set_request_intent(worker, seen_version=0, text="Nope", root_task_id="root_1")

    # 2. Lead bound to root_1 cannot target sibling root_2!
    set_agent_ref(cast(Any, lead))
    try:
        with task_work("root_1"):
            cross_reply = json.loads(
                await decide_steering(
                    person_steering_id="ps_1",
                    decision_type="decided",
                    actions=[{"task_id": "sub_1", "action": {"type": "release"}}],
                    root_task_id="root_2",
                )
            )
            assert cross_reply["outcome"] == "refused"

            # 3. decide_steering resolves short label S1 -> sub_1, carries root_1 authority, and records decision for C10!
            dec_reply = json.loads(
                await decide_steering(
                    person_steering_id="ps_1",
                    decision_type="decided",
                    actions=[
                        {"task_id": "S1", "action": {"type": "guidance", "text": "Use US Q4 numbers only."}},
                    ],
                )
            )
            assert dec_reply["outcome"] == "ok"
            assert sent_calls[-1][0] == "steering.decide"
            assert sent_calls[-1][1]["root_task_id"] == "root_1"
            assert sent_calls[-1][1]["decision"]["actions"] == [
                {"task_id": "sub_1", "action": {"type": "guidance", "source": "lead", "text": "Use US Q4 numbers only."}}
            ]
            assert sent_calls[-1][2]["bound_to"]["type"] == "root_task"
            assert sent_calls[-1][2]["bound_to"]["id"] == "root_1"
            assert get_lead_steering_coordinator(lead).was_decided("root_1", "ps_1") is True

            # 4. extend_hold round-trips cleanly.
            ext_reply = json.loads(
                await decide_steering(
                    person_steering_id="ps_2",
                    decision_type="extend_hold",
                    until="2026-12-06T12:10:00.000Z",
                )
            )
            assert ext_reply["outcome"] == "ok"
            assert sent_calls[-1][1]["decision"] == {
                "type": "extend_hold",
                "until": "2026-12-06T12:10:00.000Z",
            }

            # 5. set_intent caps overlong text at 2000 chars (C06) and surfaces changed_since_read conflict!
            long_text = "Focus strictly on Q4 US revenue. " * 200
            ok_intent = json.loads(await set_intent(seen_version=0, text=long_text))
            assert ok_intent["outcome"] == "ok"
            assert ok_intent["version"] == 1
            assert len(sent_calls[-1][1]["text"]) <= INTENT_TEXT_MAX_CHARS

            conflict_intent = json.loads(await set_intent(seen_version=1, text="Stale write"))
            assert conflict_intent["outcome"] == "changed_since_read"
            assert conflict_intent["current_version"] == 2
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_priority_lead_steering_turn_c10_single_undecided_and_b4_restart_recovery(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP8 + C10 + B4: Priority steering turn jumps queue, defers if running, retries undecided at most once, and recovers after restart."""

    caplog.set_level("WARNING")
    wakes: list[str] = []
    monkeypatch.setattr(
        "custom_agents.pending_work_runtime.schedule_pending_work",
        lambda a: wakes.append(str(getattr(a, "id", "-"))),
    )
    monkeypatch.setattr(
        "custom_agents.runtime_recovery.tell_task_about_its_restarts",
        lambda *_a, **_kw: asyncio.sleep(0),
    )

    setup_env: Any = getattr(_hold_helpers, "_setup_env")
    verify: Any = getattr(_hold_helpers, "_verify")
    build_stack: Any = getattr(_decide_helpers, "_build_service_stack")
    seed_req: Any = getattr(_decide_helpers, "_seed_request_with_subtasks")

    ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts_b4.db")))
    env = setup_env(ts_settings, tmp_path)
    clock = env["clock"]
    custody: TeamCustodyRepository = env["custody_repo"]
    seed_req(
        custody,
        person_ref=env["alice_ref"],
        now=clock.now,
        root_id="root_1",
        conversation_id="conv_1",
        subtasks=(("sub_1", "worker_1", "Researcher"),),
    )
    stack = build_stack(env)
    decisions = SteeringDecisionService(
        team_id=TEAM,
        repository=custody,
        custody_service=stack["custody"],
        person_steering=stack["steering"],
        team_view=stack["view"],
        clock=lambda: clock.now,
    )
    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody,
        custody_service=stack["custody"],
        stopper=env["stopper"],
        people=env["people"],
        steering=stack["steering"],
        steering_decisions=decisions,
        team_view=cast(Any, stack["view"]),
        clock=lambda: clock.now,
    )
    reply = await ops.handle(
        verify(
            env,
            "tasks.steer",
            {"steer_id": "ps_b4", "task_id": "root_1", "text": "Switch to US Q4 only."},
            person_ref=env["alice_ref"],
            command_id="ps_b4",
        )
    )
    assert reply["outcome"] == "ok" and reply["holds_sent"] == 1
    # Advance session into with_lead state (as happens after account wait expires).
    with custody._connect() as conn:
        conn.execute(
            "UPDATE team_services_steering_sessions SET state = ? WHERE team_id = ? AND person_steering_id = ?",
            (STEERING_STATE_WITH_LEAD, TEAM, "ps_b4"),
        )
        conn.commit()

    root_1 = _make_root_info("root_1", state=ProgressState.WAITING)
    other_1 = _make_root_info("root_other_1", state=ProgressState.ACCEPTED)
    other_2 = _make_root_info("root_other_2", state=ProgressState.ACCEPTED)
    tm = _LeadMiniTaskManager(
        {"root_1": root_1, "root_other_1": other_1, "root_other_2": other_2},
        storage_settings=ts_settings,
    )
    tm.task_state.task_queue.extend(["root_other_1", "root_other_2"])
    lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tm,
        _team_custody_repository=custody,
        _logger=logging.getLogger("test.cp8.lead"),
    )

    # 1. Priority turn promotes WAITING root_1 to ACCEPTED at the FRONT of the queue ahead of root_other_1!
    assert request_priority_steering_turn(lead, "root_1", reason="steering_accounts_ready") is True
    assert root_1.state == ProgressState.ACCEPTED
    assert next_ready_task(tm) == "root_1"
    assert wakes

    # 2. C10: First steering turn sees open session ps_b4 and finishes WITHOUT deciding -> schedules AT MOST ONE follow-up!
    ctx1 = build_turn_steering_instruction(lead, "root_1", custody_repo=custody)
    assert ctx1 is not None and "ps_b4" in ctx1
    root_1.state = ProgressState.WAITING
    scheduled_1 = handle_post_steering_turn_check(lead, "root_1", custody_repo=custody)
    assert scheduled_1 is True
    assert "steering_turn_undecided" in caplog.text
    assert next_ready_task(tm) == "root_1"

    # Second steering turn ALSO finishes without deciding -> MUST NOT schedule a third turn (no infinite loop)!
    ctx2 = build_turn_steering_instruction(lead, "root_1", custody_repo=custody)
    assert ctx2 is not None
    root_1.state = ProgressState.WAITING
    scheduled_2 = handle_post_steering_turn_check(lead, "root_1", custody_repo=custody)
    assert scheduled_2 is False
    assert "steering_turn_undecided_limit_reached" in caplog.text
    assert next_ready_task(tm) == "root_other_1"

    # 3. B4 restart recovery: fresh lead instance restarts while root_1 is WAITING with open ps_b4 in SQLite!
    root_restarted = _make_root_info("root_1", state=ProgressState.WAITING)
    other_restarted = _make_root_info("root_other_3", state=ProgressState.ACCEPTED)
    tm_restarted = _LeadMiniTaskManager(
        {"root_1": root_restarted, "root_other_3": other_restarted},
        storage_settings=ts_settings,
    )
    lead_restarted = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tm_restarted,
        _team_custody_repository=custody,
        _logger=logging.getLogger("test.cp8.lead_restarted"),
    )
    await _transition_recovered_tasks(lead_restarted)
    # root_1 was promoted to the front of the queue ahead of root_other_3!
    assert next_ready_task(tm_restarted) == "root_1"
