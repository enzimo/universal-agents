"""Regression tests for release/0.10 access leftovers (Gap 1 & Gap 2).

Gap 1: a multi-step ``set_up_tools`` call in a task whose earlier access
workflow completed publishes a fresh workflow instead of being refused and
leaving a waiting setup run behind; refusals leave no waiting setup run,
no waiting access request, and no new open workflow; crash replays preserve
every piece's workflow link; and ``AccessWorkflowRepository`` upgrades the
legacy ``UNIQUE(team_id, owner_id, source_task_id)`` constraint in place to
a partial unique index on open workflows.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from strands.interrupt import InterruptException

from access_control.requests import AccessRequests, HandDownRefused
from custom_agents import access_runtime
from custom_agents.access_workflows import WorkflowRequester, workflow_service_for
from custom_agents.tool_setup_run_runtime import run_repository
from custom_agents.tool_setup_runs import PIECE_ACCESS, RUN_WAITING, TOOL_SETUP_RUN_KIND
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessReviewChoice,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.access_workflow_v2 import (
    WorkflowPhase,
    WorkflowProgressV2,
    WorkflowProposalV2,
    WorkflowStepState,
)
from custom_messages.contracts.credentials_v1 import TOOL_SETUP_SIGN_IN
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.providers.tool_setup import set_up_tools
from storage.access_workflow_repository import (
    WORKFLOW_TABLE,
    AccessWorkflowRepository,
    WorkflowConflict,
)
from storage.config import resolve_storage_settings
from storage.tool_setup_run_repository import ToolSetupRunRepository
from tests.access_workflow_support import TEAM, ToolCall, needs_cedar, run_tool, use_signed_contexts
from tests.task_work_support import bind_task
from tests.tool_setup_run_support import (
    GATEWAY_ROUTE,
    OWNER,
    broker_states,
    decide,
    gateway_result,
    lead_agent,
    pause_turn,
    people_side,
    sent_pages,
    the_run,
)
from tests.upgrade_schemas import is_vector_table, read_schema_statements

pytestmark = needs_cedar

GITHUB = "cli:github"
GOOGLE = "cli:google"
SIGNED_OUT = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
SIGNED_IN = {"sign_in": {"state": "ready"}, "team_sign_in_app": "not_needed"}
SQLITE_09_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "upgrade" / "0.9-sqlite.sql"


@pytest.fixture(autouse=True)
def _signed(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    yield
    access_runtime._runtime_access.cache_clear()


def _call_set_up_tools(agent: Any, tool_ids: list[str], tool_call: ToolCall, **kwargs: Any) -> dict[str, Any]:
    return run_tool(agent, set_up_tools, tool_ids, tool_call, **kwargs)


def _store(agent: Any) -> Any:
    return access_runtime.runtime_access(agent).service.store


def _publish_completed_workflow(
    agent: Any, *, task_id: str = "task-lead", key: str = "earlier-1", cancel: bool = False
) -> Any:
    """Publish a single-step workflow for ``task_id`` and close it (complete or cancelled)."""

    service = workflow_service_for(agent)
    catalog = access_runtime.runtime_access(agent).catalog
    proposal = WorkflowProposalV2.model_validate(
        {
            "title": "Earlier setup",
            "goal": "Finish an earlier step in this task.",
            "target_agent_type": "TeamArchitect",
            "steps": [
                {
                    "step_id": "done_step",
                    "title": "Earlier work",
                    "reason": "Closed before the later set_up_tools call.",
                    "kind": "work",
                    "optional": cancel,
                    "success_criterion": "Done.",
                }
            ],
        }
    )
    record = service.submit(
        proposal,
        requester=WorkflowRequester(
            agent_id=agent.id,
            agent_type=agent.named_agent_type,
            team_id=TEAM,
            person_id=OWNER.person_id,
            context_id=access_runtime.verified_context_id(agent),
        ),
        task_id=task_id,
        idempotency_key=key,
        catalog=catalog,
    )
    if cancel:
        record = service.progress(record, WorkflowProgressV2(step_id="done_step", state="omitted", summary="Skipped."))
        assert record.phase is WorkflowPhase.CANCELLED
    else:
        record = service.progress(record, WorkflowProgressV2(step_id="done_step", state="running", summary="Working."))
        record = service.progress(record, WorkflowProgressV2(step_id="done_step", state="complete", summary="Done."))
        assert record.phase is WorkflowPhase.COMPLETE
    return record


def _publish_workflow_with_denied_google_step(agent: Any, *, task_id: str, context_id: str | None) -> Any:
    """Create an open workflow whose capability step for ``cli:google`` has a denied request."""

    service = workflow_service_for(agent)
    catalog = access_runtime.runtime_access(agent).catalog
    proposal = WorkflowProposalV2.model_validate(
        {
            "title": "Earlier two-tool plan",
            "goal": "Check GitHub and Google.",
            "target_agent_type": "TeamArchitect",
            "steps": [
                {
                    "step_id": "access_github",
                    "title": "Access to GitHub",
                    "reason": "Need read access to GitHub.",
                    "kind": "capability",
                    "tool_access": [{"tool_id": GITHUB, "level": "read"}],
                    "success_criterion": "GitHub approved.",
                },
                {
                    "step_id": "access_google",
                    "title": "Access to Google",
                    "reason": "Need read access to Google.",
                    "kind": "capability",
                    "tool_access": [{"tool_id": GOOGLE, "level": "read"}],
                    "success_criterion": "Google approved.",
                },
                {
                    "step_id": "do_the_work",
                    "title": "Do the work",
                    "reason": "Finish the request.",
                    "kind": "work",
                    "depends_on": ["access_github", "access_google"],
                    "success_criterion": "Done.",
                },
            ],
        }
    )
    record = service.submit(
        proposal,
        requester=WorkflowRequester(
            agent_id=agent.id,
            agent_type=agent.named_agent_type,
            team_id=TEAM,
            person_id=OWNER.person_id,
            context_id=context_id,
        ),
        task_id=task_id,
        idempotency_key=f"denied-plan:{task_id}",
        catalog=catalog,
    )
    record = service.progress(record, WorkflowProgressV2(step_id="access_google", state="running", summary="Asking."))

    # Submit and deny a real Google access request linked to that step.
    bind_task(task_id)
    requests = access_runtime.runtime_requests(agent)
    principal, person, _active_task_id = access_runtime.task_access(agent, access_runtime.runtime_access(agent))
    outcome = requests.submit(
        requester=principal,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=GOOGLE),
        level=AccessLevel.READ,
        reason="Need Google read access.",
        task_id=task_id,
        tool_use_id=f"denied-google:{task_id}",
    )
    assert outcome.request is not None
    people_side(agent).decide(outcome.request.request_id, OWNER, AccessReviewChoice.DENY)
    service.record_denial(record.workflow_id, outcome.request.request_id)
    updated = service.repository.get(record.workflow_id)
    assert updated is not None and updated.phase is WorkflowPhase.FAILED
    assert updated.step("access_google").blocked_by_person is True
    return updated


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["completed_earlier", "cancelled_earlier"])
async def test_gap1_multi_step_set_up_tools_after_closed_workflow_publishes_fresh_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """Gap 1 reproduction: after an earlier workflow closes, multi-step set_up_tools publishes a fresh one."""

    lead = lead_agent(tmp_path)
    earlier = _publish_completed_workflow(lead, cancel=cancel)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    tool_call = ToolCall("tooluse-second-setup", "set_up_tools")
    with pytest.raises(InterruptException) as raised:
        _call_set_up_tools(lead, [GITHUB], tool_call, purpose="list your GitHub repositories")

    assert tool_call.reasons and tool_call.reasons[0]["kind"] == TOOL_SETUP_RUN_KIND
    run = the_run(lead)
    assert run.status == RUN_WAITING
    assert run.workflow_id and run.workflow_id != earlier.workflow_id

    service = workflow_service_for(lead)
    open_workflows = service.repository.for_task(task_id="task-lead", team_id=TEAM)
    assert [wf.workflow_id for wf in open_workflows] == [run.workflow_id]
    assert [step.step_id for step in open_workflows[0].steps] == ["access_github", "sign_in_github", "do_the_work"]

    await pause_turn(lead, raised.value.interrupt)
    [request] = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    [page] = sent_pages(lead)
    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)
    await gateway_result(lead, page, "completed", account_label="octocat")
    steering = lead._pending_interrupt_responses["task-lead"]
    tool_call.response = steering.interrupt_responses[0]["response"]
    result = _call_set_up_tools(lead, [GITHUB], tool_call, purpose="list your GitHub repositories")
    assert result["status"] == "ready"
    assert result["workflow"]["workflow_id"] == run.workflow_id


def test_gap1_second_open_or_failed_workflow_still_conflicts(tmp_path: Path) -> None:
    """Only complete/cancelled workflows free the per-task slot; running and failed workflows still block."""

    lead = lead_agent(tmp_path)
    bind_task("task-lead")
    service = workflow_service_for(lead)
    catalog = access_runtime.runtime_access(lead).catalog
    context_id = access_runtime.verified_context_id(lead)
    failed = _publish_workflow_with_denied_google_step(lead, task_id="task-lead", context_id=context_id)
    assert failed.phase is WorkflowPhase.FAILED

    second = WorkflowProposalV2.model_validate(
        {
            "title": "Second open workflow",
            "goal": "Try to bypass the failed workflow.",
            "target_agent_type": "TeamArchitect",
            "steps": [
                {
                    "step_id": "work",
                    "title": "Work",
                    "reason": "Should conflict.",
                    "kind": "work",
                    "success_criterion": "Done.",
                }
            ],
        }
    )
    with pytest.raises(WorkflowConflict):
        service.submit(
            second,
            requester=WorkflowRequester(
                agent_id=lead.id,
                agent_type=lead.named_agent_type,
                team_id=TEAM,
                person_id=OWNER.person_id,
                context_id=context_id,
            ),
            task_id="task-lead",
            idempotency_key="second-open",
            catalog=catalog,
        )


def test_gap1_c01_attach_path_denied_second_piece_leaves_no_run_or_waiting_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01 (attach path): piece 2's step is denied on the task's workflow -> no setup run and no WAITING request."""

    lead = lead_agent(tmp_path)
    bind_task("task-lead")
    context_id = access_runtime.verified_context_id(lead)
    _publish_workflow_with_denied_google_step(lead, task_id="task-lead", context_id=context_id)
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})

    result = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-c01-attach", "set_up_tools"),
        purpose="check GitHub and Google",
    )

    assert result["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []


def test_gap1_c01_publish_path_sibling_denied_second_piece_leaves_no_run_request_or_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01 (publish path): sibling task in same signed context has denied step 2 -> no run, request, or new workflow."""

    lead = lead_agent(tmp_path)
    bind_task("task-lead")
    shared_ctx = lead.task_manager.get_task_info("task-lead").meta.gateway_context.task_context
    shared_context_id = access_runtime.verified_context_id(lead)
    assert shared_context_id
    sibling_meta = MessageMeta(conversation_id="conv-1", msg_correlation_id="corr-2")
    sibling_meta.gateway_context = GatewayContext(
        task_context=shared_ctx, delivery_ref="dr_" + "B" * 43, canonical_user_id=OWNER.person_id
    )
    lead.task_manager.add_task(
        Task(task_id="task-sibling", task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id=GATEWAY_ROUTE),
        sibling_meta,
        owner_person_id=None,
    )
    sibling_wf = _publish_workflow_with_denied_google_step(
        lead, task_id="task-sibling", context_id=shared_context_id
    )
    bind_task("task-lead")
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})

    result = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-c01-publish", "set_up_tools"),
        purpose="check GitHub and Google",
    )

    assert result["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    assert workflow_service_for(lead).repository.for_task(task_id="task-lead", team_id=TEAM) == []
    assert [
        wf.workflow_id
        for wf in workflow_service_for(lead).repository.for_context(context_id=shared_context_id, team_id=TEAM)
    ] == [sibling_wf.workflow_id]


def test_gap1_c01_invalid_extra_steps_and_mid_submit_refusal_leave_no_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid extra_steps or an unexpected refusal on piece 2 leaves no waiting run or waiting request."""

    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, GOOGLE: SIGNED_IN})

    # Invalid extra_steps refuses before persisting a setup run.
    bad = _call_set_up_tools(
        lead,
        [GITHUB],
        ToolCall("tooluse-bad-extra", "set_up_tools"),
        purpose="check GitHub",
        extra_steps=[{"step_id": "incomplete-step"}],
    )
    assert bad["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []

    # Simulate a concurrent denial racing between pre-check and piece 2's submit.
    original_submit = AccessRequests.submit
    calls = 0

    def _fail_second_submit(self: AccessRequests, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise HandDownRefused("Denied concurrently during setup.")
        return original_submit(self, *args, **kwargs)

    monkeypatch.setattr(AccessRequests, "submit", _fail_second_submit)
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})
    raced = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-race-second", "set_up_tools"),
        purpose="check GitHub and Google",
    )
    assert raced["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    all_requests = _store(lead).list_requests(TEAM)
    assert len(all_requests) == 1
    assert all_requests[0].status is AccessRequestStatus.WITHDRAWN


@pytest.mark.parametrize("fail_at", ["after_submit", "at_run_create"])
def test_gap1_c02_replay_after_crash_between_publish_and_create_matches_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    """C02: replaying the same tool call after a crash keeps workflow_step_id on all pieces (access + sign-in)."""

    # Baseline: uninterrupted run for comparison.
    clean_lead = lead_agent(tmp_path / "clean")
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    with pytest.raises(InterruptException):
        _call_set_up_tools(
            clean_lead,
            [GITHUB],
            ToolCall("tooluse-c02", "set_up_tools"),
            purpose="list your GitHub repositories",
        )
    clean_run = the_run(clean_lead)
    clean_wf = workflow_service_for(clean_lead).repository.get(clean_run.workflow_id)
    assert clean_wf is not None

    # Crashed run: simulate a crash after service.submit or during repository.create.
    crash_lead = lead_agent(tmp_path / "crash")
    service = workflow_service_for(crash_lead)
    orig_submit = service.submit
    orig_create = ToolSetupRunRepository.create
    failed_once = False

    if fail_at == "after_submit":
        def _crash_after_submit(*args: Any, **kwargs: Any) -> Any:
            nonlocal failed_once
            record = orig_submit(*args, **kwargs)
            if not failed_once:
                failed_once = True
                raise SystemError("simulated crash after workflow submit")
            return record

        monkeypatch.setattr(service, "submit", _crash_after_submit)
    else:
        def _crash_at_create(self: ToolSetupRunRepository, run: Any) -> Any:
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                raise SystemError("simulated crash before run create")
            return orig_create(self, run)

        monkeypatch.setattr(ToolSetupRunRepository, "create", _crash_at_create)

    with pytest.raises(SystemError, match="simulated crash"):
        _call_set_up_tools(
            crash_lead,
            [GITHUB],
            ToolCall("tooluse-c02", "set_up_tools"),
            purpose="list your GitHub repositories",
        )
    assert run_repository(crash_lead).for_task(team_id=TEAM, task_id="task-lead") == []

    # Replay the exact same tool call (same tool_use_id).
    with pytest.raises(InterruptException):
        _call_set_up_tools(
            crash_lead,
            [GITHUB],
            ToolCall("tooluse-c02", "set_up_tools"),
            purpose="list your GitHub repositories",
        )

    replayed_run = the_run(crash_lead)
    replayed_wf = workflow_service_for(crash_lead).repository.get(replayed_run.workflow_id)
    assert replayed_wf is not None
    assert replayed_run.workflow_announced == clean_run.workflow_announced
    assert replayed_run.notes == clean_run.notes

    def _piece_shape(run: Any) -> list[tuple[str, str, str | None, str]]:
        return [(p.piece_id, p.kind, p.workflow_step_id, p.status) for p in run.pieces]

    assert _piece_shape(replayed_run) == _piece_shape(clean_run)
    sign_in_piece = next(p for p in replayed_run.pieces if p.kind == TOOL_SETUP_SIGN_IN)
    access_piece = next(p for p in replayed_run.pieces if p.kind == PIECE_ACCESS)
    assert sign_in_piece.workflow_step_id == "sign_in_github"
    assert access_piece.workflow_step_id == "access_github"
    assert [s.state for s in replayed_wf.steps] == [s.state for s in clean_wf.steps]
    assert replayed_wf.step("access_github").state is WorkflowStepState.WAITING


@pytest.mark.own_database
def test_gap1_c05_sqlite_upgrade_matches_fresh_schema_preserves_rows_and_skips_second_rebuild(
    tmp_path: Path,
) -> None:
    """C05: upgraded 0.9 SQLite schema matches fresh, keeps rows + event_sequence, and does no second rebuild."""

    fresh_db = tmp_path / "fresh.db"
    fresh_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(fresh_db)}})
    AccessWorkflowRepository(fresh_settings)

    upgraded_db = tmp_path / "upgraded.db"
    with sqlite3.connect(upgraded_db) as conn:
        for stmt in read_schema_statements(SQLITE_09_FIXTURE):
            if not is_vector_table(stmt):
                conn.execute(stmt)
        # Seed a completed workflow with non-zero event_sequence before upgrade.
        conn.execute(
            f"""INSERT INTO {WORKFLOW_TABLE} (
                workflow_id, owner_id, team_id, idempotency_key, proposal_digest,
                source_task_id, source_context_id, version, record_digest, phase,
                updated_at, payload_json, event_sequence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "wf-old-complete",
                OWNER.person_id,
                TEAM,
                "task-1:old-key",
                "digest-old",
                "task-1",
                "ctx-1",
                3,
                "rec-digest-old",
                WorkflowPhase.COMPLETE.value,
                "2026-01-01T00:00:00+00:00",
                "{}",
                7,
            ),
        )
        conn.commit()

    upgraded_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(upgraded_db)}})
    AccessWorkflowRepository(upgraded_settings)

    def _schema_signature(db_path: Path) -> list[tuple[str, str, str]]:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE tbl_name = ? AND sql IS NOT NULL ORDER BY type, name",
                (WORKFLOW_TABLE,),
            ).fetchall()
        return [(str(t), str(n), " ".join(str(s).split())) for t, n, s in rows]

    assert _schema_signature(upgraded_db) == _schema_signature(fresh_db)

    # Existing row including event_sequence survived, and a new open workflow for the same task is allowed.
    with sqlite3.connect(upgraded_db) as conn:
        row = conn.execute(
            f"SELECT workflow_id, phase, event_sequence FROM {WORKFLOW_TABLE} WHERE workflow_id = ?",
            ("wf-old-complete",),
        ).fetchone()
        assert row == ("wf-old-complete", WorkflowPhase.COMPLETE.value, 7)
        conn.execute(
            f"""INSERT INTO {WORKFLOW_TABLE} (
                workflow_id, owner_id, team_id, idempotency_key, proposal_digest,
                source_task_id, source_context_id, version, record_digest, phase,
                updated_at, payload_json, event_sequence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "wf-new-open",
                OWNER.person_id,
                TEAM,
                "task-1:new-key",
                "digest-new",
                "task-1",
                "ctx-1",
                1,
                "rec-digest-new",
                WorkflowPhase.RUNNING.value,
                "2026-01-02T00:00:00+00:00",
                "{}",
                1,
            ),
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                f"""INSERT INTO {WORKFLOW_TABLE} (
                    workflow_id, owner_id, team_id, idempotency_key, proposal_digest,
                    source_task_id, source_context_id, version, record_digest, phase,
                    updated_at, payload_json, event_sequence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "wf-second-open",
                    OWNER.person_id,
                    TEAM,
                    "task-1:second-open",
                    "digest-2",
                    "task-1",
                    "ctx-1",
                    1,
                    "rec-digest-2",
                    WorkflowPhase.RUNNING.value,
                    "2026-01-03T00:00:00+00:00",
                    "{}",
                    1,
                ),
            )
        conn.commit()

    # Second open must not issue any rebuild DDL.
    traced: list[str] = []
    orig_connect = AccessWorkflowRepository._connect

    def _traced_connect(self: AccessWorkflowRepository) -> Any:
        conn = orig_connect(self)
        conn.set_trace_callback(traced.append)
        return conn

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AccessWorkflowRepository, "_connect", _traced_connect)
        AccessWorkflowRepository(upgraded_settings)

    assert not any("ALTER TABLE" in stmt or "DROP TABLE" in stmt or "_legacy" in stmt for stmt in traced)
