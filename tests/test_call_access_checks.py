"""Focused tests for call_access_checks, argument normalization, parity, warnings, and wiring.

Covers critiques C01-C06 at the wiring layer:
- C01: single-source-of-truth path policy / FolderCheck parity between
  ``call_access_checks.folder_checks_for_call`` and real tool calls spying on
  ``folder_access.decide_folders_use``;
- C02: shared case/whitespace normalization and boolean coercion for ``shell``,
  ``python_env``, and ``resolve_after_action_report_review``;
- C03: one-time ``code:unconfined`` covers one ``shell`` tool call (including
  multiple sequential or parallel commands) and refuses the next call;
- C04: ``event=unplanned_in_tool_decision`` structured warning on post-spend
  in-tool refusal/consumption, plus structural AST check for secondary-decision
  tools;
- C05: input-only guards leave one-time ``fn:knowledge`` unspent when
  ``resolve_after_action_report_review`` fails input validation;
- C06: nested ``decide_call`` inside hook-run ``apply_change`` (consumes
  nothing, remembers nothing) and inside ``resolve_after_action_report_review``
  (reuses hook-spent ``fn:knowledge``, still refuses on mid-call block).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, FolderCheck, OperationCheck
from access_control.entities import PersonPrincipal
from custom_agents import access_runtime, folder_access
from custom_agents.access_runtime import (
    AccessDecisionHook,
    decide_call,
    tool_call_identity_key,
)
from custom_agents.call_access_checks import (
    UNCONFINED_RESOLUTION,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantKind,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import AfterActionReportReviewStatus, MessageMetaType
from custom_tools.non_interactive_shell import shell
from custom_tools.runtime_context import (
    active_tool_call,
    set_agent_ref,
    task_work,
    tool_call_grants,
)
from runtime_settings.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from tests.broker_access_support import context_signer, context_verify_keys
from tests.data_folder_support import store_data_folder

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-call-checks"
OWNER = PersonPrincipal("owner-1", TEAM, ("owner",))
GUEST = PersonPrincipal("guest-1", TEAM, ())
WORKER_TYPE = "WebResearchAgent"
LEAD_TYPE = "TeamArchitect"
WORKER_SUBJECT = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}")
LEAD_SUBJECT = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}")
GUEST_SUBJECT = SubjectRefV1(kind=SubjectKind.USER, id=GUEST.person_id)
NOW = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


def _grant(
    subject: SubjectRefV1,
    target: TargetRefV1,
    level: AccessLevel,
    *,
    kind: GrantKind = GrantKind.ACCESS,
    lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
    task_id: str | None = None,
    uses_remaining: int | None = 1,
    for_person_id: str | None = OWNER.person_id,
    for_agent_type: str | None = None,
) -> GrantV1:
    return GrantV1(
        grant_id="new",
        team_id=TEAM,
        subject=subject,
        target=target,
        kind=kind,
        level=level,
        lifetime=lifetime,
        task_id=task_id,
        uses_remaining=uses_remaining if lifetime is GrantLifetime.ONE_TIME else None,
        for_person_id=for_person_id,
        for_agent_type=for_agent_type,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        created_at_utc=NOW,
    )


def _before_event(function: str, arguments: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        cancel_tool=False,
        selected_tool=object(),
        tool_use={"name": function, "input": arguments},
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))

    data_rw = tmp_path / "data_rw"
    data_ro = tmp_path / "data_ro"
    data_rw.mkdir()
    data_ro.mkdir()

    manager = TaskManager(db_path=str(layout.root / "manager.db"))
    manager.set_owner_identity(f"agent-{WORKER_TYPE}", WORKER_TYPE, TEAM, WORKER_TYPE)
    store_data_folder(manager.storage_settings, "shared_rw", data_rw, writable=True, team_id=TEAM)
    store_data_folder(manager.storage_settings, "shared_ro", data_ro, writable=False, team_id=TEAM)

    repo = AccessRepository(manager.storage_settings)
    cedar = CedarAccessClient(binary=str(BINARY))
    catalog = load_catalog(layout.root)
    service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEAM)

    def make_agent(
        *, lead: bool = False, task_id: str = "task-1", person: PersonPrincipal = OWNER
    ) -> SimpleNamespace:
        agent_type = LEAD_TYPE if lead else WORKER_TYPE
        signed = context_signer().issue(
            team_id=TEAM,
            person_id=person.person_id,
            person_roles=person.roles,
        )
        meta = MessageMeta(conversation_id="conv-1")
        meta.gateway_context = SimpleNamespace(task_context=signed)
        manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(),
            meta,
            owner_person_id=None,
        )
        return SimpleNamespace(
            id=f"agent-{agent_type}",
            name=agent_type,
            named_agent_type=agent_type,
            team_id=TEAM,
            is_team_lead=lead,
            access_role="team_lead" if lead else "worker",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=manager,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            test_task_id=task_id,
            context_id=signed.context.context_id,
        )

    yield SimpleNamespace(
        layout=layout,
        manager=manager,
        repo=repo,
        service=service,
        catalog=catalog,
        data_rw=data_rw,
        data_ro=data_ro,
        make_agent=make_agent,
    )
    cedar.close()
    set_agent_ref(None)
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()


def test_apply_change_nested_decide_call_keeps_deferred_behavior(env) -> None:
    """C06: inside a hook-run apply_change call, nested decide_call consumes nothing and remembers nothing."""

    lead = env.make_agent(lead=True, task_id="task-apply")
    g_changes = env.service.grant_by_person(
        OWNER,
        _grant(
            LEAD_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
            AccessLevel.WRITE,
            task_id=lead.context_id,
        ),
    )
    hook = AccessDecisionHook(lead)
    set_agent_ref(lead)

    async def scenario() -> None:
        with task_work("task-apply"):
            event = _before_event("apply_change", {"change_id": "chg-1"})
            await hook.before_tool_call(event)
            assert not event.cancel_tool
            scope = active_tool_call()
            assert scope is not None and scope.function_name == "apply_change"
            access = access_runtime.runtime_access(lead)
            principal, person, _tid = access_runtime.task_access(lead, access)
            identity_key = tool_call_identity_key(team_id=access.team_id, principal=principal, person=person)
            assert tool_call_grants(scope.call_token, identity_key) == frozenset()
            assert env.repo.get(g_changes.grant_id).uses_remaining == 1

            # Nested in-tool decide_call(agent, "apply_change", ...) still consumes nothing and remembers nothing.
            nested = decide_call(lead, "apply_change", {"change_id": "chg-1"})
            assert nested is not None and nested.allowed and nested.consumed_grant_ids == ()
            assert tool_call_grants(scope.call_token, identity_key) == frozenset()
            assert env.repo.get(g_changes.grant_id).uses_remaining == 1
            hook.after_tool_call(SimpleNamespace())

    asyncio.run(scenario())


def _store_pending_aar_review(
    env,
    lead: SimpleNamespace,
    *,
    review_id: str,
    report_id: str,
    person_id: str | None,
    status: AfterActionReportReviewStatus = AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
):
    from custom_messages.records.reviews import AfterActionReportReviewRecord

    owner_agent_id = env.manager.identity.owner_agent_id or lead.id
    record = AfterActionReportReviewRecord(
        review_id=review_id,
        report_id=report_id,
        owner_agent_id=owner_agent_id,
        team_id=TEAM,
        person_id=person_id,
        identity_verified=True,
        summary="After-action report summary.",
        status=status,
    )
    return env.manager.after_action_report_repository.upsert_review(record)


def test_aar_saved_to_knowledge_input_guard_and_nested_reuse_and_midcall_block(
    env, caplog: pytest.LogCaptureFixture
) -> None:
    """C05 + C06: bad input leaves fn:knowledge unspent; valid call spends once and reuses; mid-call block refuses."""

    # Non-member person holds one-time grants on the person side so fn:conversations and fn:knowledge consume.
    lead = env.make_agent(lead=True, task_id="task-aar", person=GUEST)
    _store_pending_aar_review(env, lead, review_id="rev-1", report_id="rep-1", person_id=GUEST.person_id)
    g_conv = env.service.grant_by_person(
        OWNER,
        _grant(
            GUEST_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="fn:conversations"),
            AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=lead.context_id,
            for_person_id=None,
        ),
    )
    assert g_conv is not None
    g_knowledge = env.service.grant_by_person(
        OWNER,
        _grant(
            GUEST_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="fn:knowledge"),
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.context_id,
            for_person_id=None,
            for_agent_type=LEAD_TYPE,
        ),
    )
    hook = AccessDecisionHook(lead)
    set_agent_ref(lead)

    async def scenario() -> None:
        with task_work("task-aar"):
            # 1. C05: saved_to_knowledge with empty knowledge_body skips knowledge_write -> grant stays unspent.
            bad_event = _before_event(
                "resolve_after_action_report_review",
                {
                    "review_id": "rev-1",
                    "status": "saved_to_knowledge",
                    "decision_summary": "Summary",
                    "knowledge_page": "team/lessons",
                    "knowledge_body": "",
                },
            )
            await hook.before_tool_call(bad_event)
            assert not bad_event.cancel_tool
            assert env.repo.get(g_knowledge.grant_id).uses_remaining == 1
            hook.after_tool_call(SimpleNamespace())

            # 2. C06: valid saved_to_knowledge spends fn:knowledge once in hook, nested decide_call reuses it cleanly.
            good_event = _before_event(
                "resolve_after_action_report_review",
                {
                    "review_id": "rev-1",
                    "status": " Saved_To_Knowledge ",
                    "decision_summary": "Summary",
                    "knowledge_page": "team/lessons",
                    "knowledge_body": "Detailed lesson body.",
                },
            )
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
                await hook.before_tool_call(good_event)
                assert not good_event.cancel_tool
                assert env.repo.get(g_knowledge.grant_id).uses_remaining == 0

                # Nested decide_call inside save_review_lesson reuses the spent grant without warning or re-consuming.
                nested = decide_call(lead, "knowledge_write", {"page": "team/lessons"})
                assert nested is not None and nested.allowed and nested.consumed_grant_ids == ()
                assert env.repo.get(g_knowledge.grant_id).uses_remaining == 0
                assert not any("event=unplanned_in_tool_decision" in r.getMessage() for r in caplog.records)

                # Exactly one grant_consumed audit event was recorded for g_knowledge.
                consumed_events = [
                    ev
                    for ev in env.repo.events(TEAM, grant_id=g_knowledge.grant_id)
                    if ev.kind == "grant_consumed"
                ]
                assert len(consumed_events) == 1

                # Mid-call block added between hook and nested decide_call STILL refuses!
                env.service.grant_by_person(
                    OWNER,
                    _grant(
                        LEAD_SUBJECT,
                        TargetRefV1(kind=TargetKind.TOOL, id="fn:knowledge"),
                        AccessLevel.WRITE,
                        kind=GrantKind.BLOCK,
                        lifetime=GrantLifetime.UNTIL_REVOKED,
                        for_person_id=None,
                    ),
                )
                blocked = decide_call(lead, "knowledge_write", {"page": "team/lessons"})
                assert blocked is not None and not blocked.allowed
                hook.after_tool_call(SimpleNamespace())

    asyncio.run(scenario())


def test_one_time_code_unconfined_covers_one_multi_command_shell_call(env) -> None:
    """C03: one one-time code:unconfined grant covers all commands in one shell call (sequential and parallel), then refuses the next call."""

    worker = env.make_agent(lead=False, task_id="task-unconfined-multi")
    # Grant lasting code:shell so we isolate code:unconfined one-time behavior.
    env.service.grant_by_person(
        OWNER,
        _grant(
            WORKER_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="code:shell"),
            AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=worker.context_id,
        ),
    )
    hook = AccessDecisionHook(worker)
    set_agent_ref(worker)

    async def scenario() -> None:
        with task_work("task-unconfined-multi"):
            for parallel in (False, True):
                g_unconfined = env.service.grant_by_person(
                    OWNER,
                    _grant(
                        WORKER_SUBJECT,
                        TargetRefV1(kind=TargetKind.TOOL, id="code:unconfined"),
                        AccessLevel.FULL,
                        lifetime=GrantLifetime.ONE_TIME,
                        task_id=worker.context_id,
                    ),
                )
                args = {"command": ["echo one", "echo two"], "unconfined": True, "parallel": parallel}
                ev = _before_event("shell", args)
                await hook.before_tool_call(ev)
                assert not ev.cancel_tool
                assert env.repo.get(g_unconfined.grant_id).uses_remaining == 0

                result = await asyncio.to_thread(
                    shell,
                    command=["echo one", "echo two"],
                    tool_context=SimpleNamespace(invocation_state={}),
                    parallel=parallel,
                    unconfined=True,
                )
                assert result["status"] == "success"
                text = "\n".join(item["text"] for item in result["content"])
                assert "one" in text and "two" in text
                hook.after_tool_call(SimpleNamespace())

                # Next unconfined call is refused in the hook.
                next_ev = _before_event("shell", {"command": "echo three", "unconfined": True})
                await hook.before_tool_call(next_ev)
                assert next_ev.cancel_tool
                payload = json.loads(next_ev.cancel_tool)
                assert payload["status"] == "access_denied"
                assert payload["tool_id"] == "code:unconfined"

    asyncio.run(scenario())


def _consumed_event_count(repo: AccessRepository, grant_id: str) -> int:
    return sum(1 for ev in repo.events(TEAM, grant_id=grant_id) if ev.kind == "grant_consumed")


def test_shell_unconfined_double_decision_atomic(env, caplog: pytest.LogCaptureFixture) -> None:
    """A1 (site 1): one-time code:shell stays unspent when code:unconfined is refused; both spend once when allowed."""

    worker = env.make_agent(lead=False, task_id="task-shell-atomic")
    g_shell = env.service.grant_by_person(
        OWNER,
        _grant(
            WORKER_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="code:shell"),
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=worker.context_id,
        ),
    )
    hook = AccessDecisionHook(worker)
    set_agent_ref(worker)

    async def scenario() -> None:
        with task_work("task-shell-atomic"):
            # 1. code:unconfined missing -> hook refuses before tool entry; code:shell stays at 1 use.
            refused = _before_event("shell", {"command": "echo hi", "unconfined": "True"})
            await hook.before_tool_call(refused)
            assert refused.cancel_tool
            payload = json.loads(refused.cancel_tool)
            assert payload["status"] == "access_denied"
            assert payload["tool_id"] == "code:unconfined"
            assert env.repo.get(g_shell.grant_id).uses_remaining == 1
            assert _consumed_event_count(env.repo, g_shell.grant_id) == 0

            # 2. Grant one-time code:unconfined -> hook + real shell run spend each grant exactly once.
            g_unconfined = env.service.grant_by_person(
                OWNER,
                _grant(
                    WORKER_SUBJECT,
                    TargetRefV1(kind=TargetKind.TOOL, id="code:unconfined"),
                    AccessLevel.FULL,
                    lifetime=GrantLifetime.ONE_TIME,
                    task_id=worker.context_id,
                ),
            )
            allowed = _before_event("shell", {"command": ["echo alpha", "echo beta"], "unconfined": True})
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
                await hook.before_tool_call(allowed)
                assert not allowed.cancel_tool
                result = await asyncio.to_thread(
                    shell,
                    command=["echo alpha", "echo beta"],
                    tool_context=SimpleNamespace(invocation_state={}),
                    unconfined=True,
                )
                hook.after_tool_call(SimpleNamespace())

            assert result["status"] == "success"
            text = "\n".join(item["text"] for item in result["content"])
            assert "alpha" in text and "beta" in text
            assert env.repo.get(g_shell.grant_id).uses_remaining == 0
            assert env.repo.get(g_unconfined.grant_id).uses_remaining == 0
            assert _consumed_event_count(env.repo, g_shell.grant_id) == 1
            assert _consumed_event_count(env.repo, g_unconfined.grant_id) == 1
            assert not any("event=unplanned_in_tool_decision" in r.getMessage() for r in caplog.records)

            # 3. Second call is refused.
            second = _before_event("shell", {"command": "echo gamma", "unconfined": True})
            await hook.before_tool_call(second)
            assert second.cancel_tool

    asyncio.run(scenario())


def test_concurrent_multi_decision_race_is_all_or_nothing(env) -> None:
    """A1/A2 concurrency: two concurrent bundled calls racing on (1 code:shell, 2 code:unconfined) leave exactly 1 winner and 0/1 remaining."""

    worker = env.make_agent(lead=False, task_id="task-race-bundle")
    access = access_runtime.runtime_access(worker)
    set_agent_ref(worker)
    with task_work("task-race-bundle"):
        principal, person, _tid = access_runtime.task_access(worker, access)

    g_shell = env.service.grant_by_person(
        OWNER,
        _grant(
            WORKER_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="code:shell"),
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            uses_remaining=1,
            task_id=worker.context_id,
        ),
    )
    g_unconfined = env.service.grant_by_person(
        OWNER,
        _grant(
            WORKER_SUBJECT,
            TargetRefV1(kind=TargetKind.TOOL, id="code:unconfined"),
            AccessLevel.FULL,
            lifetime=GrantLifetime.ONE_TIME,
            uses_remaining=2,
            task_id=worker.context_id,
        ),
    )
    shell_res = env.catalog.resolve_function("shell", {"command": "id", "unconfined": True})
    checks = (
        OperationCheck(resolution=shell_res, hand_on_for_task=True),
        OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),
    )

    barrier = threading.Barrier(2)

    def worker_call() -> bool:
        barrier.wait()
        decisions = env.service.decide_all(
            agent=principal,
            person=person,
            checks=checks,
            task_id=principal.work_id,
            consume=True,
        )
        return all(d.allowed for d in decisions)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: worker_call(), range(2)))

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1
    assert env.repo.get(g_shell.grant_id).uses_remaining == 0
    # Critical atomic check: loser rolled back its code:unconfined use instead of draining 2 -> 0.
    assert env.repo.get(g_unconfined.grant_id).uses_remaining == 1
    assert _consumed_event_count(env.repo, g_shell.grant_id) == 1
    assert _consumed_event_count(env.repo, g_unconfined.grant_id) == 1


# -- Fix-round regression tests (F1, F2, F3, F5, F6, F7, F8, F9) ----------------------------


@pytest.mark.parametrize("write_first", [True, False])
def test_f7_decide_all_prefers_single_covering_grant_across_distinct_subjects(env, write_first: bool) -> None:
    """F7: overlapping one-time grants on distinct subjects spend only the single grant covering both checks."""

    worker = env.make_agent(lead=False, task_id=f"task-f7-{write_first}")
    access = access_runtime.runtime_access(worker)
    set_agent_ref(worker)
    with task_work(f"task-f7-{write_first}"):
        principal, person, _tid = access_runtime.task_access(worker, access)

    agent_sub = SubjectRefV1(kind=SubjectKind.AGENT, id=worker.id)
    g_write = env.service.grant_by_person(
        OWNER,
        _grant(
            WORKER_SUBJECT,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/shared_rw"),
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=worker.context_id,
        ),
    )
    g_read = env.service.grant_by_person(
        OWNER,
        _grant(
            agent_sub,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/shared_rw/sub"),
            AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=worker.context_id,
        ),
    )
    write_chk = FolderCheck(target_id="data/shared_rw/sub/dest.txt", is_file=True, level=AccessLevel.WRITE)
    read_chk = FolderCheck(target_id="data/shared_rw/sub/src.txt", is_file=True, level=AccessLevel.READ)
    checks = (write_chk, read_chk) if write_first else (read_chk, write_chk)

    decisions = env.service.decide_all(
        agent=principal,
        person=person,
        checks=checks,
        task_id=principal.work_id,
        consume=True,
    )
    assert all(d.allowed for d in decisions)
    assert env.repo.get(g_write.grant_id).uses_remaining == 0
    assert env.repo.get(g_read.grant_id).uses_remaining == 1


# -- C10/C11/C12 regression tests -----------------------------------------------------------
