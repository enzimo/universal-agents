"""End-to-end and unit tests for multi-decision tool access bundling and active-call operation_id propagation.

Covers release/0.10's ``custom_agents.call_access_checks``,
``custom_agents.access_runtime`` (``AccessDecisionHook``, ``decide_call``,
``observe_in_tool_decisions``), ``custom_agents.code_access``,
``custom_agents.folder_access``, ``custom_agents.after_action_report_knowledge``,
and ``custom_tools.runtime_context`` through a real Strands ``Agent``,
``ChangesFirstToolExecutor`` / ``ConcurrentToolExecutor``, real tools, real
Cedar, and SQLite.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.access_decision_support import build_grant, folder_target, grant_by_person, tool_target
from strands import Agent, tool
from strands.models.model import Model
from strands.tools.executors import ConcurrentToolExecutor
from strands.interrupt import Interrupt, InterruptException

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.data_folders import DataFolderRegistry
from access_control.decisions import AccessService, FolderCheck, OperationCheck
from access_control.entities import PersonPrincipal
from custom_agents import access_runtime, call_access_checks, code_access, folder_access
from custom_agents.access_runtime import AccessDecisionHook, active_call_for
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.call_access_checks import (
    UNCONFINED_RESOLUTION,
    _FOLDER_CHECK_PLANNERS,
    extra_operation_checks,
    folder_checks_for_call,
    has_folder_checks,
)
from access_catalog.default_tools import builtin_tool_catalog
from custom_agents.execution_control_service import ExecutionControlService
from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ChangeApprovalMode,
    ChangeApprovalRecordV1,
    GrantKind,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.enums import AfterActionReportReviewStatus
from custom_messages.records.reviews import AfterActionReportReviewRecord
from custom_tools.local_media_context_tool import load_local_media_for_model_context
from custom_tools.non_interactive_file_tools import (
    file_move,
    file_read,
    file_write,
    workspace_file_link,
)
from custom_tools.non_interactive_shell import shell
from custom_tools.path_rules import _data_folder_cache
from custom_tools.providers import _execution_ssh as ssh_tool_mod
from custom_tools.providers import execution_control as exec_tools
from custom_tools.providers.context_memory import resolve_after_action_report_review
from custom_tools.providers.runtime_settings import validate_llm_overrides_yaml
from custom_tools.python_env_tool import python_env
from custom_tools.runtime_context import active_tool_call, drop_active_tool_calls, set_agent_ref
from custom_tools.single_page_site_tools import publish_single_page_site
from custom_tools.tool_script_context import tool_script_call
from custom_tools.user_attachment_tools import inspect_user_attachment
from custom_tools.web_research_artifact_tools import web_artifact_inspect
from id_generation import new_id
from custom_messages.contracts.execution_v1 import (
    AccessHolderV1,
    ActivationRecordV2,
    AutomationScheduleKind,
    AutomationScheduleV1,
    ExecutionActivationKind,
    InteractiveSessionStatus,
    InteractiveSessionV1,
    OwnerScopeKind,
    OwnerScopeV1,
    SSHConnectionTargetV1,
    SSHDelegationBoundsV1,
    ssh_interaction_resource_digest,
)
from ua_kernel.instance_layout import InstanceLayout, workspace_scope
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from storage.execution_control_repository import create_execution_control_repository
from storage.knowledge_repository import create_knowledge_repository
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.execution_access_support import (
    execution_instance,
    host_key_fingerprint,
    kubernetes_profile,
    local_profile,
)
from tests.task_work_support import bind_task
from tests.cedar_test_support import CEDAR_BINARY, needs_cedar

ROOT = Path(__file__).resolve().parents[1]
BINARY = CEDAR_BINARY
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
WORKER_TYPE = "WebResearchAgent"
LEAD_TYPE = "TeamArchitect"

pytestmark = needs_cedar


class _ScriptedModel(Model):
    """Scripted Strands model emitting one or more tool calls with exact JSON inputs."""

    def __init__(self, steps: list[list[tuple[str, str, dict[str, Any]]]]) -> None:
        self.steps = steps
        self.step = 0

    def update_config(self, **config: Any) -> None:
        del config

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        del args, kwargs
        raise AssertionError("No structured output call expected")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        del messages, tool_specs, system_prompt, kwargs
        self.step += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.step <= len(self.steps):
            for function, call_id, arguments in self.steps[self.step - 1]:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": call_id, "name": function}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(arguments)}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def _step_results(agent: Agent) -> list[dict[str, Mapping[str, Any]]]:
    """Tool results seen by the model, one mapping per model step, keyed by toolUseId."""

    steps: list[dict[str, Mapping[str, Any]]] = []
    for message in agent.messages:
        found = {
            block["toolResult"]["toolUseId"]: block["toolResult"]
            for block in message.get("content", ())
            if isinstance(block, Mapping) and "toolResult" in block
        }
        if found:
            steps.append(found)
    return steps


def _result_text(result: Mapping[str, Any]) -> str:
    return "".join(str(block.get("text") or "") for block in result.get("content", ()))


def _run_strands_agent(
    ua_agent: Any,
    tools_list: list[Any],
    steps: list[list[tuple[str, str, dict[str, Any]]]],
    *,
    executor: Any | None = None,
    hooks: list[Any] | None = None,
) -> tuple[Agent, list[dict[str, Mapping[str, Any]]]]:
    """Run a real Strands ``Agent`` with ``AccessDecisionHook`` and ``ChangesFirstToolExecutor``."""

    set_agent_ref(ua_agent)
    strands_agent = Agent(
        model=_ScriptedModel(steps),
        tools=tools_list,
        callback_handler=None,
        hooks=list(hooks) if hooks is not None else [AccessDecisionHook(ua_agent)],
        tool_executor=executor or ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
    )
    strands_agent("run scripted tools")
    return strands_agent, _step_results(strands_agent)


class _HookTestEnv:
    """Real Cedar + SQLite environment with workspace layout and grant/agent helpers."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.layout = InstanceLayout.at(tmp_path / "instance")
        self.layout.workspaces_dir.mkdir(parents=True)
        self.layout.dbs_dir.mkdir(parents=True, exist_ok=True)
        self.storage = resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(self.layout.dbs_dir / "manager.db")}}
        )
        self.repo = AccessRepository(self.storage)
        self.cedar = CedarAccessClient(binary=str(BINARY))
        self.service = AccessService(
            store=self.repo,
            catalog=load_catalog(None),
            cedar=self.cedar,
            team_id=TEAM,
        )
        self.data_dir = tmp_path / "external_data"
        self.data_dir.mkdir()
        self.restricted_dir = tmp_path / "restricted_data"
        self.restricted_dir.mkdir()
        DataFolderRegistry(self.repo, TEAM).register(
            OWNER,
            name="inbox",
            path=str(self.data_dir),
            writable=True,
            reason="test inbox",
            protected=(self.layout.root,),
            now=NOW,
        )
        DataFolderRegistry(self.repo, TEAM).register(
            OWNER,
            name="restricted",
            path=str(self.restricted_dir),
            writable=True,
            reason="test restricted",
            protected=(self.layout.root,),
            now=NOW,
        )

    def close(self) -> None:
        self.cedar.close()

    def make_agent(
        self,
        *,
        agent_type: str = WORKER_TYPE,
        lead: bool = False,
        task_id: str = "task-1",
        person: PersonPrincipal = OWNER,
        reviews: dict[str, Any] | None = None,
        instance_config_path: str | None = None,
        with_knowledge: bool = False,
    ) -> SimpleNamespace:
        signed = signed_task_token(
            person.person_id, team_id=TEAM, roles=person.roles, root_task_id=task_id
        )
        meta = SimpleNamespace(
            gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-1"
        )
        review_map = dict(reviews or {})

        class _SyncRuntime:
            def run_sync(self, fn, *args, **kwargs):
                return fn(*args, **kwargs)

        def _resolve_review(
            review_id: str | None = None,
            *,
            person_id: str | None = None,
            report_id: str | None = None,
            status: AfterActionReportReviewStatus,
            decision_summary: str,
            review_rationale: str | None = None,
            agent_name: str | None = None,
            agent_id: str | None = None,
        ) -> Any:
            del person_id, report_id, agent_name, agent_id
            record = review_map.get(review_id or "")
            if record is None:
                return None
            updated = record.model_copy(
                update={
                    "status": status,
                    "decision_summary": decision_summary,
                    "review_rationale": review_rationale,
                    "resolution_history_entry_id": "hist-1",
                }
            )
            review_map[record.review_id] = updated
            return updated

        task_manager = SimpleNamespace(storage_settings=self.storage, current_task_id=task_id, operations_runtime=_SyncRuntime(), get_task_info=lambda _tid: SimpleNamespace(meta=meta), task_archive_repository=SimpleNamespace(get_archived_task=lambda *_a, **_kw: None), add_task_terminal_callback=lambda _cb: None, add_task_release_callback=lambda _cb: None, after_action_report_coordinator=SimpleNamespace(get_after_action_report_review=lambda rid, person_id=None: review_map.get(rid), get_after_action_report_review_by_report_id=lambda rep, person_id=None: None, resolve_after_action_report_review=_resolve_review))
        bind_task(task_id)
        agent = SimpleNamespace(
            id=f"agent-{agent_type}-{task_id}",
            name=agent_type,
            named_agent_type=agent_type,
            team_id=TEAM,
            is_team_lead=lead,
            access_role="team_lead" if lead else "worker",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=task_manager,
            workspace_dir=str(self.layout.workspaces_dir),
            instance_root=str(self.layout.root),
            instance_config_path=instance_config_path,
            work_id=signed.bound_to.request_id,
            logger=logging.getLogger(f"test.{agent_type}"),
            stores=AgentStoreRegistry(),
            pending_work=AgentPendingWorkState(),
            turn_execution=AgentTurnExecutionState(),
            strands_runtime=AgentStrandsRuntimeState(),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        if with_knowledge:
            agent.knowledge_config = {"enabled": True}
            agent.stores.knowledge_repository = create_knowledge_repository(self.storage)
        return agent

    def grant_tool(
        self,
        agent: SimpleNamespace,
        tool_id: str,
        *,
        level: AccessLevel = AccessLevel.FULL,
        lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
        uses: int | None = 1,
    ) -> GrantV1:
        return self.service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=SubjectRefV1(
                    kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{agent.named_agent_type}"
                ),
                target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
                level=level,
                lifetime=lifetime,
                task_id=agent.work_id
                if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK}
                else None,
                uses_remaining=uses if lifetime is GrantLifetime.ONE_TIME else None,
                for_person_id=OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            ),
        )

    def grant_folder(
        self,
        agent: SimpleNamespace,
        folder_id: str,
        *,
        level: AccessLevel = AccessLevel.WRITE,
        lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
        uses: int | None = 1,
    ) -> GrantV1:
        return self.service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=SubjectRefV1(
                    kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{agent.named_agent_type}"
                ),
                target=TargetRefV1(kind=TargetKind.FOLDER, id=folder_id),
                level=level,
                lifetime=lifetime,
                task_id=agent.work_id
                if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK}
                else None,
                uses_remaining=uses if lifetime is GrantLifetime.ONE_TIME else None,
                for_person_id=OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            ),
        )

    def block_target(
        self,
        agent: SimpleNamespace,
        *,
        kind: TargetKind,
        target_id: str,
        level: AccessLevel = AccessLevel.READ,
    ) -> GrantV1:
        return self.repo.create(
            GrantV1(
                grant_id=new_id("block"),
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(
                    kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{agent.named_agent_type}"
                ),
                target=TargetRefV1(kind=kind, id=target_id),
                level=level,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                for_person_id=None,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            )
        )

    def make_hook_event(
        self,
        function: str,
        arguments: dict[str, Any],
        *,
        tool_use_id: str = "call-1",
        tracking_id: str = "step-1",
    ) -> SimpleNamespace:
        strands_agent = SimpleNamespace(
            messages=[
                {
                    "role": "assistant",
                    "tracking_id": tracking_id,
                    "content": [{"toolUse": {"toolUseId": tool_use_id, "name": function}}],
                }
            ]
        )
        return SimpleNamespace(
            agent=strands_agent,
            selected_tool=object(),
            tool_use={"toolUseId": tool_use_id, "name": function, "input": arguments},
            cancel_tool=False,
        )


@pytest.fixture
def env(tmp_path: Path):
    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()
    _data_folder_cache.clear()
    drop_active_tool_calls()
    fixture = _HookTestEnv(tmp_path)
    try:
        yield fixture
    finally:
        set_agent_ref(None)
        drop_active_tool_calls()
        fixture.close()
        access_runtime._runtime_access.cache_clear()
        folder_access.forget_kept_answers()
        _data_folder_cache.clear()
        forget_task_context_keys()


def _make_exec_env(
    tmp_path: Path, *, person: PersonPrincipal = OWNER
) -> tuple[Any, AccessRepository, CedarAccessClient, AccessService, Any, Any, Any]:
    """Create a real execution_instance with TeamArchitect (lead) and WebResearchAgent (worker) sharing one request."""

    instance = execution_instance(tmp_path, authorization_enabled=True)
    storage = instance.config.resolve_manager_storage_settings()
    signed = signed_task_token(person.person_id, team_id=TEAM, roles=person.roles, root_task_id="task-exec")
    meta = SimpleNamespace(
        gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-exec"
    )
    task_manager = SimpleNamespace(
        storage_settings=storage,
        current_task_id="task-exec",
        get_task_info=lambda _tid: SimpleNamespace(meta=meta),
        add_task_terminal_callback=lambda _cb: None,
        add_task_release_callback=lambda _cb: None,
    )
    bind_task("task-exec")
    workspaces = instance.root / "workspaces"
    workspaces.mkdir(parents=True, exist_ok=True)
    lead = SimpleNamespace(
        id="agent-lead-exec",
        named_agent_type=LEAD_TYPE,
        team_id=TEAM,
        is_team_lead=True,
        access_role="team_lead",
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        workspace_dir=str(workspaces),
        instance_root=str(instance.root),
        instance_config_path=str(instance.config_path),
        work_id=signed.bound_to.request_id,
        logger=logging.getLogger(f"test.{LEAD_TYPE}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    worker = SimpleNamespace(
        id="agent-worker-exec",
        named_agent_type=WORKER_TYPE,
        team_id=TEAM,
        is_team_lead=False,
        access_role="worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        workspace_dir=str(workspaces),
        instance_root=str(instance.root),
        instance_config_path=str(instance.config_path),
        work_id=signed.bound_to.request_id,
        logger=logging.getLogger(f"test.{WORKER_TYPE}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    repo = AccessRepository(storage)
    cedar = CedarAccessClient(binary=str(BINARY))
    service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM)
    exec_repo = create_execution_control_repository(storage)
    return instance, repo, cedar, service, exec_repo, lead, worker


def test_extra_operation_checks_shell_python_env_and_aar(env: _HookTestEnv) -> None:
    catalog = load_catalog(None)
    alice_home = env.layout.workspaces_dir / "users" / OWNER.person_id
    bob_home = env.layout.workspaces_dir / "users" / "other-person"
    alice_home.mkdir(parents=True)
    bob_home.mkdir(parents=True)
    (bob_home / "secret.txt").write_text("x", encoding="utf-8")

    # Shell unconfined normalization and early-refusal guards (including C09 other-person check).
    assert extra_operation_checks(catalog, "shell", {"command": "echo hi", "unconfined": "false"}) == ()
    assert len(extra_operation_checks(catalog, "shell", {"command": "echo hi", "unconfined": "true"})) == 1
    assert extra_operation_checks(catalog, "shell", {"command": "gh pr list", "unconfined": True}) == ()
    assert extra_operation_checks(catalog, "shell", {"command": "curl http://127.0.0.1:8080", "unconfined": True}) == ()
    agent = env.make_agent()
    assert (
        extra_operation_checks(
            catalog,
            "shell",
            {"command": "echo hi", "work_dir": str(bob_home), "unconfined": True},
            agent=agent,
            person_id=OWNER.person_id,
        )
        == ()
    )
    assert (
        extra_operation_checks(
            catalog,
            "shell",
            {"command": f"cat {bob_home / 'secret.txt'}", "unconfined": True},
            agent=agent,
            person_id=OWNER.person_id,
        )
        == ()
    )

    # python_env unconfined checks only apply to install/run with valid early inputs.
    assert extra_operation_checks(catalog, "python_env", {"action": "create", "unconfined": True}) == ()
    assert extra_operation_checks(catalog, "python_env", {"action": "install", "packages": [], "unconfined": True}) == ()
    checks = extra_operation_checks(
        catalog, "python_env", {"action": " INSTALL ", "packages": ["requests"], "unconfined": "true"}
    )
    assert len(checks) == 1 and checks[0].resolution == UNCONFINED_RESOLUTION

    # AAR review extra check respects manager role, status, lesson fields, and person match.
    pending_ok = SimpleNamespace(
        review_id="rev-1",
        report_id="rep-1",
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        person_id=OWNER.person_id,
    )
    pending_other = SimpleNamespace(
        review_id="rev-2",
        report_id="rep-2",
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        person_id="someone-else",
    )
    lead = env.make_agent(
        agent_type=LEAD_TYPE,
        lead=True,
        reviews={"rev-1": pending_ok, "rev-2": pending_other},
    )
    aar_args = {
        "review_id": "rev-1",
        "status": " SAVED_TO_KNOWLEDGE ",
        "decision_summary": "Keep lesson",
        "knowledge_page": "team/lessons",
        "knowledge_body": "Useful lesson",
    }
    aar_checks = extra_operation_checks(
        catalog, "resolve_after_action_report_review", aar_args, agent=lead, person_id=OWNER.person_id
    )
    assert len(aar_checks) == 1 and aar_checks[0].resolution.tool_id == "fn:knowledge"
    assert (
        extra_operation_checks(
            catalog, "resolve_after_action_report_review", aar_args, agent=agent, person_id=OWNER.person_id
        )
        == ()
    )
    assert (
        extra_operation_checks(
            catalog,
            "resolve_after_action_report_review",
            {**aar_args, "review_id": "rev-2"},
            agent=lead,
            person_id=OWNER.person_id,
        )
        == ()
    )


def test_c01_two_decided_tools_in_one_step_see_distinct_operation_ids(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """C01(a): Two decided tools in one step via ChangesFirstToolExecutor and ConcurrentToolExecutor see distinct operation_ids."""

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    doc = env.data_dir / "concurrent.txt"
    doc.write_text("hello", encoding="utf-8")

    # Case 1: ChangesFirstToolExecutor with two non-change decided tools (runs concurrently via ConcurrentToolExecutor).
    g_shell = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL)
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL)
    g_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ)

    observed: dict[str, str | None] = {}
    in_flight = 0
    both_entered = asyncio.Event()

    @tool(name="shell")
    async def spy_shell(command: str, unconfined: bool = False) -> str:
        nonlocal in_flight
        del command
        in_flight += 1
        if in_flight >= 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        frame = active_tool_call()
        observed["shell"] = frame.operation_id if frame is not None else None
        scope = SimpleNamespace(workspaces_dir=env.layout.workspaces_dir, roots=())
        plan = code_access.code_access(agent, scope, tool_id="code:shell", unconfined=unconfined)
        return json.dumps({"unconfined": plan.unconfined})

    @tool(name="file_read")
    async def spy_file_read(path: str) -> str:
        nonlocal in_flight
        in_flight += 1
        if in_flight >= 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        frame = active_tool_call()
        observed["file_read"] = frame.operation_id if frame is not None else None
        decision = folder_access.decide_folder_use(
            agent, "data/inbox/concurrent.txt", is_file=True, level=AccessLevel.READ
        )
        return json.dumps({"allowed": bool(decision and decision.allowed), "path": path})

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, results = _run_strands_agent(
            agent,
            [spy_shell, spy_file_read],
            [
                [
                    ("shell", "call-shell-1", {"command": "echo ok", "unconfined": True}),
                    ("file_read", "call-read-1", {"path": str(doc)}),
                ]
            ],
            executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
        )

    assert len(results) == 1
    assert json.loads(_result_text(results[0]["call-shell-1"]))["unconfined"] is True
    assert json.loads(_result_text(results[0]["call-read-1"]))["allowed"] is True
    assert observed["shell"] is not None
    assert observed["file_read"] is not None
    assert observed["shell"] != observed["file_read"]
    assert env.repo.get(g_shell.grant_id).uses_remaining == 0
    assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
    assert env.repo.get(g_folder.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text
    assert active_tool_call() is None

    # Case 2: Direct ConcurrentToolExecutor also propagates distinct frames per sibling.
    g_shell_2 = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL)
    g_unconf_2 = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL)
    g_folder_2 = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ)
    observed.clear()
    in_flight = 0
    both_entered = asyncio.Event()
    _, results2 = _run_strands_agent(
        agent,
        [spy_shell, spy_file_read],
        [
            [
                ("shell", "call-shell-2", {"command": "echo ok", "unconfined": True}),
                ("file_read", "call-read-2", {"path": str(doc)}),
            ]
        ],
        executor=ConcurrentToolExecutor(),
    )
    assert len(results2) == 1
    assert observed["shell"] is not None and observed["file_read"] is not None
    assert observed["shell"] != observed["file_read"]
    assert env.repo.get(g_shell_2.grant_id).uses_remaining == 0
    assert env.repo.get(g_unconf_2.grant_id).uses_remaining == 0
    assert env.repo.get(g_folder_2.grant_id).uses_remaining == 0


def test_c01_interrupted_change_followed_by_undecided_call_does_not_reuse_operation_id(
    env: _HookTestEnv,
) -> None:
    """C01(b): Interrupted tool leaves no stale frame for a subsequent undecided call running an in-tool folder check."""

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    doc = env.data_dir / "interrupted.txt"
    doc.write_text("secret", encoding="utf-8")

    # One-time folder grant consumed by the interrupted call.
    g_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ)
    # Give worker a one-time fn:publishing grant to trigger hook decision on the first call.
    g_pub = env.grant_tool(agent, "fn:publishing", level=AccessLevel.WRITE)

    undecided_checked: list[dict[str, Any]] = []

    @tool(name="publish_single_page_site")
    def interrupting_publish(site_kind: str, site_spec_path: str) -> str:
        del site_kind, site_spec_path
        # Raise InterruptException so Strands unwinds without AfterToolCallEvent.
        raise InterruptException(Interrupt(id="int-1", name="wait", reason="paused"))

    @tool(name="secure_cli")
    def undecided_broker_tool() -> str:
        # secure_cli is decided_elsewhere, so AccessDecisionHook skips deciding it.
        # An in-tool folder check must NOT inherit the interrupted call's operation_id.
        decision = folder_access.decide_folder_use(
            agent, "data/inbox/interrupted.txt", is_file=True, level=AccessLevel.READ
        )
        frame = active_tool_call()
        undecided_checked.append(
            {
                "frame_op_id": frame.operation_id if frame is not None else None,
                "allowed": bool(decision and decision.allowed),
            }
        )
        return json.dumps(undecided_checked[-1])

    # Run interrupting call inside a real ChangesFirstToolExecutor + Strands Agent.
    # Strands catches InterruptException and returns stop_reason == "interrupt" without AfterToolCallEvent.
    set_agent_ref(agent)
    executor = ChangesFirstToolExecutor(builtin_tool_catalog().record_kind)
    first_agent = Agent(
        model=_ScriptedModel(
            [
                [
                    (
                        "publish_single_page_site",
                        "call-int-1",
                        {"site_kind": "report", "site_spec_path": str(doc)},
                    )
                ]
            ]
        ),
        tools=[interrupting_publish, undecided_broker_tool],
        callback_handler=None,
        hooks=[AccessDecisionHook(agent)],
        tool_executor=executor,
    )
    first_result = first_agent("pause in publish")
    assert first_result.stop_reason == "interrupt"
    assert env.repo.get(g_pub.grant_id).uses_remaining == 0
    assert env.repo.get(g_folder.grant_id).uses_remaining == 0

    # Immediately run an undecided call (secure_cli) in the SAME context/executor.
    # Its BeforeToolCallEvent must clear the stale frame and push an operation_id=None frame.
    _, results2 = _run_strands_agent(
        agent,
        [undecided_broker_tool],
        [[("secure_cli", "call-undecided-2", {})]],
        executor=executor,
    )
    assert len(results2) == 1
    assert len(undecided_checked) == 1
    assert undecided_checked[0]["frame_op_id"] is None
    assert undecided_checked[0]["allowed"] is False


def test_nested_tool_script_preserves_outer_frame_and_isolates_undecided_and_decided_inner_calls(
    env: _HookTestEnv,
) -> None:
    """C01/C14: Nested run_tool_script isolates cancelled, undecided (decided_elsewhere), and decided inner calls."""

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    env.grant_tool(agent, "fn:tool_scripts", level=AccessLevel.WRITE, lifetime=GrantLifetime.TASK, uses=None)
    env.grant_tool(agent, "fn:publishing", level=AccessLevel.WRITE, lifetime=GrantLifetime.ONE_TIME, uses=1)
    hook = AccessDecisionHook(agent)

    outer_ev = env.make_hook_event("run_tool_script", {"script": "x"}, tool_use_id="outer-1", tracking_id="s-script")

    async def _run_nested() -> None:
        await hook.before_tool_call(outer_ev)
        assert not outer_ev.cancel_tool
        outer_frame = active_tool_call()
        assert outer_frame is not None and outer_frame.function_name == "run_tool_script"
        assert outer_frame.identity_key is not None

        with tool_script_call("outer-1"):
            # 1. Cancelled inner call must NOT pop outer_frame.
            bad_inner = env.make_hook_event(
                "publish_single_page_site",
                {"site_kind": "report", "site_spec_path": str(env.restricted_dir / "nope.json")},
                tool_use_id="outer-1#1",
                tracking_id="s-script",
            )
            bad_inner.agent = outer_ev.agent
            await hook.before_tool_call(bad_inner)
            assert bad_inner.cancel_tool
            hook.after_tool_call(bad_inner)
            assert active_tool_call() == outer_frame

            # 2. Undecided inner call (secure_cli -> decided_elsewhere -> outcome None) must push
            #    an operation_id=None frame so in-tool checks cannot inherit outer_frame.operation_id,
            #    and after_tool_call must restore outer_frame.
            undecided_inner = env.make_hook_event(
                "secure_cli",
                {"argv": ["gh", "pr", "list"]},
                tool_use_id="outer-1#undecided",
                tracking_id="s-script",
            )
            undecided_inner.agent = outer_ev.agent
            await hook.before_tool_call(undecided_inner)
            assert not undecided_inner.cancel_tool
            inner_undecided_frame = active_tool_call()
            assert inner_undecided_frame is not None
            assert inner_undecided_frame.operation_id is None
            assert active_call_for(outer_frame.task_id, outer_frame.identity_key) is None
            hook.after_tool_call(undecided_inner)
            assert active_tool_call() == outer_frame

            # 3. Decided inner call gets its own distinct operation_id and restores outer_frame on exit.
            owner_home = workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home
            owner_home.mkdir(parents=True, exist_ok=True)
            good_file = owner_home / "ok.json"
            good_file.write_text("{}", encoding="utf-8")
            good_inner = env.make_hook_event(
                "publish_single_page_site",
                {"site_kind": "report", "site_spec_path": str(good_file)},
                tool_use_id="outer-1#2",
                tracking_id="s-script",
            )
            good_inner.agent = outer_ev.agent
            await hook.before_tool_call(good_inner)
            assert not good_inner.cancel_tool
            inner_frame = active_tool_call()
            assert inner_frame is not None and inner_frame.function_name == "publish_single_page_site"
            assert inner_frame.operation_id != outer_frame.operation_id
            hook.after_tool_call(good_inner)
            assert active_tool_call() == outer_frame

        hook.after_tool_call(outer_ev)
        assert active_tool_call() is None

    asyncio.run(_run_nested())
    assert active_tool_call() is None


def test_e2e_shell_unconfined_multi_command_and_parallel_through_strands_agent(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """C04/A1: Real shell tool (multi-command + parallel unconfined) through Strands Agent + ChangesFirstToolExecutor."""

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)

    # 1. One-time code:shell without code:unconfined -> hook refuses and leaves code:shell unspent.
    g_shell = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL)
    _, denied_steps = _run_strands_agent(
        agent,
        [shell],
        [
            [
                (
                    "shell",
                    "sh-denied-1",
                    {"command": ["echo alpha", "echo beta"], "unconfined": True, "parallel": True},
                )
            ]
        ],
    )
    assert denied_steps[0]["sh-denied-1"]["status"] == "error"
    assert "code:unconfined" in _result_text(denied_steps[0]["sh-denied-1"])
    assert env.repo.get(g_shell.grant_id).uses_remaining == 1

    # 2. Add one-time code:unconfined -> real shell executes both commands in parallel; each grant spent once.
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL)
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, ok_steps = _run_strands_agent(
            agent,
            [shell],
            [
                [
                    (
                        "shell",
                        "sh-ok-1",
                        {"command": ["echo alpha", "echo beta"], "unconfined": True, "parallel": True},
                    )
                ],
                # Step 2: grants are now exhausted, so a follow-up shell call is refused.
                [("shell", "sh-exhausted-2", {"command": "echo gamma", "unconfined": False})],
            ],
        )
    assert ok_steps[0]["sh-ok-1"]["status"] == "success"
    ok_text = _result_text(ok_steps[0]["sh-ok-1"])
    assert "alpha" in ok_text and "beta" in ok_text
    assert env.repo.get(g_shell.grant_id).uses_remaining == 0
    assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text
    assert ok_steps[1]["sh-exhausted-2"]["status"] == "error"
    assert active_tool_call() is None


def test_shell_unconfined_mid_call_block_logs_unplanned_in_tool_decision(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """Mid-call block on code:unconfined denies fresh via Cedar and logs event=unplanned_in_tool_decision."""

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    hook = AccessDecisionHook(agent)
    g_shell = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL)
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL)
    ev = env.make_hook_event(
        "shell", {"command": ["echo 1", "echo 2"], "unconfined": True}, tool_use_id="c-block", tracking_id="s-block"
    )

    async def _run() -> None:
        await hook.before_tool_call(ev)
        assert not ev.cancel_tool
        assert env.repo.get(g_shell.grant_id).uses_remaining == 0
        assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
        scope = SimpleNamespace(workspaces_dir=env.layout.workspaces_dir, roots=())
        assert code_access.code_access(agent, scope, tool_id="code:shell", unconfined=True).unconfined
        env.block_target(agent, kind=TargetKind.TOOL, target_id="code:unconfined", level=AccessLevel.FULL)
        with pytest.raises(code_access.CodeAccessRefused):
            code_access.code_access(agent, scope, tool_id="code:shell", unconfined=True)
        assert "event=unplanned_in_tool_decision" in caplog.text
        hook.after_tool_call(ev)

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        asyncio.run(_run())
    assert active_tool_call() is None


def test_e2e_python_env_unconfined_through_strands_agent(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """C04/A1: Real python_env tool (unconfined run) through Strands Agent + ChangesFirstToolExecutor."""

    agent = env.make_agent()
    owner_home = workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home
    env_dir = owner_home / "python_envs" / "demo"
    (env_dir / "src").mkdir(parents=True)
    (env_dir / ".venv" / "bin").mkdir(parents=True)
    py_wrapper = env_dir / ".venv" / "bin" / "python"
    py_wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    py_wrapper.chmod(0o755)
    (env_dir / "manifest.json").write_text(json.dumps({"name": "demo"}), encoding="utf-8")
    (env_dir / "src" / "main.py").write_text('print("py-unconfined-e2e-ok")\n', encoding="utf-8")

    # 1. One-time code:python without code:unconfined -> refused before spending code:python.
    g_py = env.grant_tool(agent, "code:python", level=AccessLevel.FULL)
    _, denied_steps = _run_strands_agent(
        agent,
        [python_env],
        [
            [
                (
                    "python_env",
                    "py-denied-1",
                    {"action": "run", "env_name": "demo", "path": "src/main.py", "unconfined": True},
                )
            ]
        ],
    )
    assert denied_steps[0]["py-denied-1"]["status"] == "error"
    assert "code:unconfined" in _result_text(denied_steps[0]["py-denied-1"])
    assert env.repo.get(g_py.grant_id).uses_remaining == 1

    # 2. Add one-time code:unconfined -> real python_env runs script and spends each grant once.
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL)
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, ok_steps = _run_strands_agent(
            agent,
            [python_env],
            [
                [
                    (
                        "python_env",
                        "py-ok-1",
                        {"action": "run", "env_name": "demo", "path": "src/main.py", "unconfined": True},
                    )
                ]
            ],
        )
    assert ok_steps[0]["py-ok-1"]["status"] == "success", _result_text(ok_steps[0]["py-ok-1"])
    assert "py-unconfined-e2e-ok" in _result_text(ok_steps[0]["py-ok-1"])
    assert env.repo.get(g_py.grant_id).uses_remaining == 0
    assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text


def test_e2e_aar_saved_to_knowledge_through_strands_agent(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C04/A1: Real resolve_after_action_report_review(saved_to_knowledge) through Strands Agent + ChangesFirstToolExecutor."""

    from access_control import decisions as decisions_mod
    from access_control.standard_grants import standard_grants as real_standard_grants

    # Omit team_lead standard grants so both fn:conversations and fn:knowledge use agent-side one-time grants.
    monkeypatch.setattr(
        decisions_mod,
        "standard_grants",
        lambda team_id: [
            g for g in real_standard_grants(team_id) if g.subject.id != f"{team_id}/team_lead"
        ],
    )
    review = AfterActionReportReviewRecord(
        review_id="rev-e2e-10",
        report_id="rep-e2e-10",
        task_id="task-source-10",
        owner_agent_id=f"agent-{LEAD_TYPE}-task-1",
        owner_agent_name=LEAD_TYPE,
        team_id=TEAM,
        person_id=OWNER.person_id,
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        summary="After-action review summary for E2E test",
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
    )
    lead = env.make_agent(
        agent_type=LEAD_TYPE,
        lead=True,
        reviews={review.review_id: review},
        with_knowledge=True,
    )
    aar_args = {
        "review_id": review.review_id,
        "status": "saved_to_knowledge",
        "decision_summary": "Keep release lesson",
        "knowledge_page": "team/release-lessons",
        "knowledge_title": "Release Lessons",
        "knowledge_body": "Always verify atomic consumption end to end.",
    }

    # 1. Missing fn:knowledge -> hook refuses before spending one-time fn:conversations.
    g_conv = env.grant_tool(lead, "fn:conversations", level=AccessLevel.WRITE)
    _, denied_steps = _run_strands_agent(
        lead,
        [resolve_after_action_report_review],
        [[("resolve_after_action_report_review", "aar-denied-1", aar_args)]],
    )
    assert denied_steps[0]["aar-denied-1"]["status"] == "error"
    assert "fn:knowledge" in _result_text(denied_steps[0]["aar-denied-1"])
    assert env.repo.get(g_conv.grant_id).uses_remaining == 1

    # 2. Add one-time fn:knowledge -> real tool saves the lesson via save_review_lesson and resolves the review.
    g_know = env.grant_tool(lead, "fn:knowledge", level=AccessLevel.WRITE)
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, ok_steps = _run_strands_agent(
            lead,
            [resolve_after_action_report_review],
            [[("resolve_after_action_report_review", "aar-ok-1", aar_args)]],
        )
    assert ok_steps[0]["aar-ok-1"]["status"] == "success"
    payload = json.loads(_result_text(ok_steps[0]["aar-ok-1"]))
    assert payload["review"]["status"] == "saved_to_knowledge"
    assert env.repo.get(g_conv.grant_id).uses_remaining == 0
    assert env.repo.get(g_know.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text


def test_e2e_execution_job_activate_and_enable_through_strands_agent(tmp_path: Path) -> None:
    """C04/C12/A1: Real create_execution_job and set_execution_job_enabled through Strands Agent + ExecutionAccessGuard."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    drop_active_tool_calls()
    cedar: CedarAccessClient | None = None
    try:
        instance, repo, cedar, service, _exec_repo, lead, _worker = _make_exec_env(tmp_path)
        set_agent_ref(lead)
        exec_service = ExecutionControlService(lead, config=instance.config)
        k8s_rev = exec_service.promote_revision(
            source="print('ok')\n",
            source_name="job.py",
            language="python",
            profile_id=kubernetes_profile().profile_id,
        )
        local_rev = exec_service.promote_revision(
            source="print('local')\n",
            source_name="local_job.py",
            language="python",
            profile_id=local_profile().profile_id,
        )
        inactive_job = exec_service.create_job(
            name="inactive-job",
            revision_id=k8s_rev.revision_id,
            schedule=AutomationScheduleV1(
                schedule_kind=AutomationScheduleKind.ONE_SHOT,
                one_shot_at_utc=NOW + timedelta(hours=1),
            ),
            activate=False,
        )

        # 1. TeamArchitect with ONLY one-time fn:execution_control:
        #    create_execution_job(activate=True) and set_execution_job_enabled(enabled=True)
        #    both call ExecutionAccessGuard.require_authority and refuse BEFORE spending.
        g_exec = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.work_id,
            uses_remaining=1,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        _, steps_create = _run_strands_agent(
            lead,
            [exec_tools.create_execution_job, exec_tools.set_execution_job_enabled],
            [
                [
                    (
                        "create_execution_job",
                        "job-create-denied",
                        {"name": "j1", "revision_id": k8s_rev.revision_id, "activate": True},
                    )
                ],
                [
                    (
                        "set_execution_job_enabled",
                        "job-enable-denied",
                        {"job_id": inactive_job.job_id, "enabled": True},
                    )
                ],
            ],
        )
        assert steps_create[0]["job-create-denied"]["status"] == "error"
        assert steps_create[1]["job-enable-denied"]["status"] == "error"
        assert repo.get(g_exec.grant_id).uses_remaining == 1

        # 2. Missing revision: exact inputs cannot be built -> reaches the real tool's own not_found error.
        _, steps_missing = _run_strands_agent(
            lead,
            [exec_tools.create_execution_job],
            [
                [
                    (
                        "create_execution_job",
                        "job-missing-rev",
                        {"name": "j-missing", "revision_id": "no-such-rev", "activate": True},
                    )
                ]
            ],
        )
        assert steps_missing[0]["job-missing-rev"]["status"] == "success"
        missing_payload = json.loads(_result_text(steps_missing[0]["job-missing-rev"]))
        assert missing_payload["error_code"] == "not_found"
        assert repo.get(g_exec.grant_id).uses_remaining == 0

        # 3. C12(b): Even if a scheduled run holds a lasting schedule grant on fn:execution_control,
        #    guard.require_authority evaluates AgentPrincipal(holder, work_id=None, schedule_id=None),
        #    so create_execution_job(activate=True) STILL refuses before spending a one-time grant.
        g_exec_sched = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.work_id,
            uses_remaining=1,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.SCHEDULE, id=f"{TEAM}/sched-1"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        _, steps_sched = _run_strands_agent(
            lead,
            [exec_tools.create_execution_job],
            [
                [
                    (
                        "create_execution_job",
                        "job-sched-denied",
                        {"name": "j-sched", "revision_id": k8s_rev.revision_id, "activate": True},
                    )
                ]
            ],
        )
        assert steps_sched[0]["job-sched-denied"]["status"] == "error"
        assert repo.get(g_exec_sched.grant_id).uses_remaining == 1

        # 4. F7: When lasting fn:execution_control is held, the hook spends nothing
        #    and skips before_consume; the tool's own ExecutionAccessGuard.require_host_execution
        #    refuses the LOCAL profile and leaves one-time code:unconfined unspent.
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        g_unconf = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("code:unconfined"),
            level=AccessLevel.FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.work_id,
            uses_remaining=1,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        _, steps_local = _run_strands_agent(
            lead,
            [exec_tools.create_execution_job],
            [
                [
                    (
                        "create_execution_job",
                        "job-local-denied",
                        {"name": "j-local", "revision_id": local_rev.revision_id, "activate": True},
                    )
                ]
            ],
        )
        local_payload = json.loads(_result_text(steps_local[0]["job-local-denied"]))
        assert local_payload["error_code"] == "execution_access_refused"
        assert "code:unconfined" in local_payload["error"]
        assert repo.get(g_unconf.grant_id).uses_remaining == 1
    finally:
        set_agent_ref(None)
        drop_active_tool_calls()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


def test_e2e_ssh_delegated_worker_revoked_holder_missing_session_and_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C04/C12/A1: Delegated worker allowed & spent once; revoked/blocked holder refused before spend; missing session reaches tool error; upload_execution_ssh_bundle atomic."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()
    _data_folder_cache.clear()
    drop_active_tool_calls()
    cedar: CedarAccessClient | None = None
    try:
        instance, repo, cedar, service, exec_repo, lead, worker = _make_exec_env(tmp_path)
        worker.task_manager.get_task_info("task-exec").meta.gateway_context.canonical_user_id = OWNER.person_id
        owner_scope = OwnerScopeV1(
            scope_kind=OwnerScopeKind.USER, owner_id=OWNER.person_id, team_id=TEAM
        )
        target = SSHConnectionTargetV1(
            host="ops.internal",
            port=22,
            username="automation",
            host_key_algorithm="ssh-ed25519",
            host_key_fingerprint=host_key_fingerprint(),
            credential_binding_id="ssh_binding_primary",
        )
        holder = AccessHolderV1(
            agent_id=lead.id,
            agent_type=LEAD_TYPE,
            person_id=OWNER.person_id,
            person_roles=OWNER.roles,
            task_id=lead.work_id,
        )
        connect_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_CONNECT,
            resource_id="sess-deleg",
            resource_digest=target.calculate_digest(),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#create_execution_ssh_session",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.HELD_ACCESS,
                approved_by=LEAD_TYPE,
                approved_at_utc=NOW,
            ),
            activated_at_utc=NOW,
        )
        session = InteractiveSessionV1(
            session_id="sess-deleg",
            owner=owner_scope,
            target=target,
            target_digest=target.calculate_digest(),
            status=InteractiveSessionStatus.OPEN,
            connect_activation=connect_act,
        )
        exec_repo.create_interactive_session(session)

        bounds = SSHDelegationBoundsV1(
            delegated_agent_type=WORKER_TYPE,
            delegated_task_id=lead.work_id,
            allow_commands=True,
            allow_typing=False,
            allow_workspace_transfer=True,
        )
        interact_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_INTERACT,
            resource_id="sess-deleg",
            resource_digest=ssh_interaction_resource_digest(
                target_digest=session.target_digest, bounds=bounds
            ),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#plan_execution_ssh_interaction",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.PERSON_APPROVAL,
                approved_by=OWNER.person_id,
                approved_at_utc=NOW,
                access_request_id="req-deleg-1",
            ),
            activated_at_utc=NOW,
            expires_at_utc=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        exec_repo.put_ssh_interaction(interact_act, bounds=bounds)

        # Holder (TeamArchitect) holds task-bound write on fn:execution_control.
        g_lead_task = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=lead.work_id,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )

        # Mock only the broker HTTP call so the real SSH tool functions run end-to-end.
        broker_calls: list[tuple[str, dict[str, Any]]] = []

        async def _fake_broker(action: str, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            broker_calls.append((action, dict(payload)))
            return {"status": "ok", "action": action, "session_id": payload.get("session_id")}

        monkeypatch.setattr(ssh_tool_mod, "call_execution_ssh_broker", _fake_broker)

        def _give_worker_one_time() -> GrantV1:
            return grant_by_person(
                service,
                OWNER,
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                target=tool_target("fn:execution_control"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=worker.work_id,
                uses_remaining=1,
                for_person_id=OWNER.person_id,
                created_at_utc=NOW,
            )

        # 1. C12: Delegated worker with ONLY a one-time fn:execution_control grant is ALLOWED
        #    on holder's HELD_ACCESS session and spends its one-time grant ONCE.
        g_w1 = _give_worker_one_time()
        _, steps_deleg = _run_strands_agent(
            worker,
            [exec_tools.read_execution_ssh_session],
            [[("read_execution_ssh_session", "ssh-deleg-read", {"session_id": "sess-deleg"})]],
        )
        assert steps_deleg[0]["ssh-deleg-read"]["status"] == "success"
        assert json.loads(_result_text(steps_deleg[0]["ssh-deleg-read"]))["status"] == "ok"
        assert len(broker_calls) == 1 and broker_calls[-1][0] == "read_execution_ssh_session"
        assert repo.get(g_w1.grant_id).uses_remaining == 0

        # 2. C12: Unapproved capability (write_execution_ssh_session when allow_typing=False)
        #    is refused BEFORE spending worker's one-time grant.
        g_w2 = _give_worker_one_time()
        _, steps_no_type = _run_strands_agent(
            worker,
            [exec_tools.write_execution_ssh_session],
            [
                [
                    (
                        "write_execution_ssh_session",
                        "ssh-no-typing",
                        {"session_id": "sess-deleg", "text": "ls\n"},
                    )
                ]
            ],
        )
        assert steps_no_type[0]["ssh-no-typing"]["status"] == "error"
        assert "allow_typing" in _result_text(steps_no_type[0]["ssh-no-typing"])
        assert repo.get(g_w2.grant_id).uses_remaining == 1

        # 3. C12: Revoked holder -> delegated worker is refused BEFORE spending its one-time grant.
        owner_ref = SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id)
        repo.revoke(g_lead_task.grant_id, actor=owner_ref, at=NOW)
        _, steps_revoked = _run_strands_agent(
            worker,
            [exec_tools.read_execution_ssh_session, exec_tools.run_execution_ssh_command],
            [
                [("read_execution_ssh_session", "ssh-revoked-read", {"session_id": "sess-deleg"})],
                [
                    (
                        "run_execution_ssh_command",
                        "ssh-revoked-cmd",
                        {"session_id": "sess-deleg", "command": "echo hi"},
                    )
                ],
            ],
        )
        assert steps_revoked[0]["ssh-revoked-read"]["status"] == "error"
        assert steps_revoked[1]["ssh-revoked-cmd"]["status"] == "error"
        assert repo.get(g_w2.grant_id).uses_remaining == 1
        assert len(broker_calls) == 1

        # 4. C12: Blocked holder -> delegated worker is refused BEFORE spending its one-time grant.
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=lead.work_id,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        b_lead = repo.create(
            build_grant(
                grant_id=new_id("block"),
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
                target=tool_target("fn:execution_control"),
                level=AccessLevel.WRITE,
                for_person_id=None,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            )
        )
        _, steps_blocked = _run_strands_agent(
            worker,
            [exec_tools.read_execution_ssh_session],
            [[("read_execution_ssh_session", "ssh-blocked-holder", {"session_id": "sess-deleg"})]],
        )
        assert steps_blocked[0]["ssh-blocked-holder"]["status"] == "error"
        assert repo.get(g_w2.grant_id).uses_remaining == 1
        repo.revoke(b_lead.grant_id, actor=owner_ref, at=NOW)

        # 5. C12: Missing session reaches the real tool's own error (not falsely refused as missing access).
        _, steps_missing = _run_strands_agent(
            worker,
            [exec_tools.read_execution_ssh_session],
            [[("read_execution_ssh_session", "ssh-missing-sess", {"session_id": "no-such-session"})]],
        )
        assert steps_missing[0]["ssh-missing-sess"]["status"] == "success"
        missing_payload = json.loads(_result_text(steps_missing[0]["ssh-missing-sess"]))
        assert missing_payload["error_code"] == "not_found"
        assert "not found" in missing_payload["error"].lower()
        assert repo.get(g_w2.grant_id).uses_remaining == 0

        # 6. Holder calling its own HELD_ACCESS session with ONLY a 1-use one-time grant:
        #    _PostConsumeStoreView reflects the post-spend uses_remaining==0, so guard refuses before spend.
        #    (Use a fresh session held by worker itself so no task grant applies.)
        worker_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_CONNECT,
            resource_id="sess-self",
            resource_digest=target.calculate_digest(),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#create_execution_ssh_session",
            holder=AccessHolderV1(
                agent_id=worker.id,
                agent_type=WORKER_TYPE,
                person_id=OWNER.person_id,
                person_roles=OWNER.roles,
                task_id=worker.work_id,
            ),
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.HELD_ACCESS,
                approved_by=WORKER_TYPE,
                approved_at_utc=NOW,
            ),
            activated_at_utc=NOW,
        )
        exec_repo.create_interactive_session(
            InteractiveSessionV1(
                session_id="sess-self",
                owner=owner_scope,
                target=target,
                target_digest=target.calculate_digest(),
                status=InteractiveSessionStatus.PENDING,
                connect_activation=worker_act,
            )
        )
        g_w3 = _give_worker_one_time()
        _, steps_self = _run_strands_agent(
            worker,
            [exec_tools.open_execution_ssh_session],
            [[("open_execution_ssh_session", "ssh-self-onetime", {"session_id": "sess-self"})]],
        )
        assert steps_self[0]["ssh-self-onetime"]["status"] == "error"
        assert repo.get(g_w3.grant_id).uses_remaining == 1

        # 7. upload_execution_ssh_bundle with real tool + folder check (atomic primary + folder + SSH guard).
        data_dir = tmp_path / "bundle_data"
        data_dir.mkdir()
        (data_dir / "deploy.sh").write_text("echo deploy\n", encoding="utf-8")
        restricted_dir = tmp_path / "bundle_restricted"
        restricted_dir.mkdir()
        (restricted_dir / "secret.sh").write_text("echo nope\n", encoding="utf-8")
        DataFolderRegistry(repo, TEAM).register(
            OWNER,
            name="bundlebox",
            path=str(data_dir),
            writable=False,
            reason="bundle test",
            protected=(instance.root,),
            now=NOW,
        )
        DataFolderRegistry(repo, TEAM).register(
            OWNER,
            name="restrictedbox",
            path=str(restricted_dir),
            writable=False,
            reason="restricted bundle test",
            protected=(instance.root,),
            now=NOW,
        )
        # Ungranted folder -> refuses before spending g_w3.
        _, steps_bad_folder = _run_strands_agent(
            worker,
            [exec_tools.upload_execution_ssh_bundle],
            [
                [
                    (
                        "upload_execution_ssh_bundle",
                        "ssh-bundle-denied-folder",
                        {
                            "session_id": "sess-deleg",
                            "paths_json": json.dumps([str(restricted_dir / "secret.sh")]),
                            "remote_destination": "~/out",
                        },
                    )
                ]
            ],
        )
        assert steps_bad_folder[0]["ssh-bundle-denied-folder"]["status"] == "error"
        assert repo.get(g_w3.grant_id).uses_remaining == 1

        # Grant one-time folder on data/bundlebox -> both spent once, real _collect_workspace_bundle_entries succeeds,
        # and predicted folders equal checked folders in both directions.
        g_bundle_folder = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
            target=folder_target("data/bundlebox"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=worker.work_id,
            uses_remaining=1,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        bundle_args = {
            "session_id": "sess-deleg",
            "paths_json": json.dumps([str(data_dir / "deploy.sh")]),
            "remote_destination": "~/out",
        }
        predicted_bundle = {
            (c.target_id, c.is_file, c.level)
            for c in folder_checks_for_call(
                worker, OWNER.person_id, "upload_execution_ssh_bundle", bundle_args
            )
        }
        actual_bundle: set[tuple[str, bool, AccessLevel]] = set()
        real_decide_folder = folder_access.decide_folder_use

        def _spy_bundle_folder(ag: Any, target_id: str, *, is_file: bool, level: AccessLevel):
            actual_bundle.add((target_id, is_file, level))
            return real_decide_folder(ag, target_id, is_file=is_file, level=level)

        monkeypatch.setattr(folder_access, "decide_folder_use", _spy_bundle_folder)
        with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
            _, steps_bundle_ok = _run_strands_agent(
                worker,
                [exec_tools.upload_execution_ssh_bundle],
                [[("upload_execution_ssh_bundle", "ssh-bundle-ok", bundle_args)]],
            )
        assert steps_bundle_ok[0]["ssh-bundle-ok"]["status"] == "success"
        assert json.loads(_result_text(steps_bundle_ok[0]["ssh-bundle-ok"]))["status"] == "ok"
        assert predicted_bundle == actual_bundle
        assert repo.get(g_w3.grant_id).uses_remaining == 0
        assert repo.get(g_bundle_folder.grant_id).uses_remaining == 0
        assert "event=unplanned_in_tool_decision" not in caplog.text

        # 8. C15: Active (OPEN) session whose delegation is revoked: get_execution_ssh_command
        #    with a one-time grant skips the pre-check (broker decides from in-memory command state)
        #    and reaches the broker rather than being falsely refused.
        poll_connect_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_CONNECT,
            resource_id="sess-poll-active",
            resource_digest=target.calculate_digest(),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#create_execution_ssh_session",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.HELD_ACCESS,
                approved_by=LEAD_TYPE,
                approved_at_utc=NOW,
            ),
            activated_at_utc=NOW,
        )
        poll_session = InteractiveSessionV1(
            session_id="sess-poll-active",
            owner=owner_scope,
            target=target,
            target_digest=target.calculate_digest(),
            status=InteractiveSessionStatus.OPEN,
            connect_activation=poll_connect_act,
        )
        exec_repo.create_interactive_session(poll_session)
        poll_interact = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_INTERACT,
            resource_id="sess-poll-active",
            resource_digest=ssh_interaction_resource_digest(
                target_digest=poll_session.target_digest, bounds=bounds
            ),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#plan_execution_ssh_interaction",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.PERSON_APPROVAL,
                approved_by=OWNER.person_id,
                approved_at_utc=NOW,
                access_request_id="req-deleg-poll",
            ),
            activated_at_utc=NOW,
            expires_at_utc=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        exec_repo.put_ssh_interaction(poll_interact, bounds=bounds)
        exec_repo.revoke_ssh_interaction(
            team_id=TEAM,
            session_id="sess-poll-active",
            revoked_by=OWNER.person_id,
            revoked_at_utc=NOW,
        )
        g_w4 = _give_worker_one_time()
        calls_before_poll = len(broker_calls)
        _, steps_poll = _run_strands_agent(
            worker,
            [exec_tools.get_execution_ssh_command],
            [
                [
                    (
                        "get_execution_ssh_command",
                        "ssh-poll-after-revoke",
                        {"session_id": "sess-poll-active", "command_id": "cmd-done-1"},
                    )
                ]
            ],
        )
        assert steps_poll[0]["ssh-poll-after-revoke"]["status"] == "success"
        assert json.loads(_result_text(steps_poll[0]["ssh-poll-after-revoke"]))["status"] == "ok"
        assert len(broker_calls) == calls_before_poll + 1
        assert broker_calls[-1][0] == "get_execution_ssh_command"
        assert repo.get(g_w4.grant_id).uses_remaining == 0
    finally:
        set_agent_ref(None)
        drop_active_tool_calls()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        folder_access.forget_kept_answers()
        _data_folder_cache.clear()
        forget_task_context_keys()


def test_e2e_file_and_publishing_tools_and_bidirectional_folder_parity(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C04/A1: Real file/publishing tools through Strands Agent + bidirectional parity (predicted == checked folders)."""

    agent = env.make_agent()
    owner_home = workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home
    owner_home.mkdir(parents=True)
    inbox_file = env.data_dir / "a.txt"
    inbox_file.write_text("inbox-content", encoding="utf-8")
    restricted_file = env.restricted_dir / "b.txt"
    restricted_file.write_text("secret", encoding="utf-8")

    # 1. Real publish_single_page_site: one-time fn:publishing + ungranted folder -> refused, primary unspent.
    g_pub = env.grant_tool(agent, "fn:publishing", level=AccessLevel.WRITE)
    _, denied_pub = _run_strands_agent(
        agent,
        [publish_single_page_site],
        [
            [
                (
                    "publish_single_page_site",
                    "pub-denied",
                    {"site_kind": "report", "site_spec_path": str(restricted_file)},
                )
            ]
        ],
    )
    assert denied_pub[0]["pub-denied"]["status"] == "error"
    assert env.repo.get(g_pub.grant_id).uses_remaining == 1

    # 1b. Real publish_single_page_site with one-time fn:publishing + one-time folder grant:
    #     both spent once, in-tool file_access.read_text reuses operation_id with no unplanned warning.
    g_pub_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ)
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, allowed_pub = _run_strands_agent(
            agent,
            [publish_single_page_site],
            [
                [
                    (
                        "publish_single_page_site",
                        "pub-allowed",
                        {"site_kind": "report", "site_spec_path": str(inbox_file)},
                    )
                ]
            ],
        )
    assert "access_denied" not in _result_text(allowed_pub[0]["pub-allowed"])
    assert env.repo.get(g_pub.grant_id).uses_remaining == 0
    assert env.repo.get(g_pub_folder.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text

    # 2. Real file_move: standard fn:files + active one-time folder grant + ungranted sibling -> folder grant unspent.
    g_move_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.WRITE)
    _, denied_move = _run_strands_agent(
        agent,
        [file_move],
        [
            [
                (
                    "file_move",
                    "move-denied",
                    {
                        "source": str(inbox_file),
                        "destination": str(restricted_file),
                        "keep_original": True,
                    },
                )
            ]
        ],
    )
    assert denied_move[0]["move-denied"]["status"] == "error"
    assert env.repo.get(g_move_folder.grant_id).uses_remaining == 1

    # 3. Real file_read with one-time folder grant: allowed, spent once, content read cleanly.
    # Revoke g_move_folder BEFORE granting g_read_folder (one entry per folder per holder).
    env.repo.revoke(
        g_move_folder.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW
    )
    g_read_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ)
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, ok_read = _run_strands_agent(
            agent,
            [file_read],
            [[("file_read", "read-ok", {"path": str(inbox_file)})]],
        )
    assert ok_read[0]["read-ok"]["status"] == "success"
    assert "inbox-content" in _result_text(ok_read[0]["read-ok"])
    assert env.repo.get(g_read_folder.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text

    # 4. Bidirectional folder parity (predicted == checked) across real file-using tools.
    # Grant task-bound WRITE on data/inbox so all real tools execute cleanly while we spy on decide_folder_use.
    env.grant_folder(
        agent, "data/inbox", level=AccessLevel.WRITE, lifetime=GrantLifetime.TASK, uses=None
    )

    checked: list[tuple[str, bool, AccessLevel]] = []
    real_decide_folder = folder_access.decide_folder_use

    def _spy_decide_folder(ag: Any, target_id: str, *, is_file: bool, level: AccessLevel):
        checked.append((target_id, is_file, level))
        return real_decide_folder(ag, target_id, is_file=is_file, level=level)

    monkeypatch.setattr(folder_access, "decide_folder_use", _spy_decide_folder)
    set_agent_ref(agent)

    from runtime_settings.instance_config import GatewayInstanceConfig

    cfg = GatewayInstanceConfig.create(
        instance_name="parity-test",
        instance_root=str(env.layout.root),
        team_id=TEAM,
        timezone="UTC",
        manager_storage_sqlite_path=str(env.layout.dbs_dir / "manager.db"),
    )
    agent.instance_config_path = str(cfg.save(env.layout.root / "instance_config.yaml"))

    yaml_file = env.data_dir / "overrides.yaml"
    yaml_file.write_text("models: {}\n", encoding="utf-8")
    report_file = env.data_dir / "stats.json"
    report_file.write_text("{}", encoding="utf-8")
    png_file = env.data_dir / "pic.png"
    png_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    art_dir = owner_home / "research" / "run1"
    art_dir.mkdir(parents=True)
    (art_dir / "manifest.json").write_text('{"kind": "test"}', encoding="utf-8")

    parity_cases: list[tuple[str, Any, dict[str, Any]]] = [
        ("file_read", file_read, {"path": str(inbox_file)}),
        ("file_write", file_write, {"path": str(env.data_dir / "written.txt"), "content": "ok"}),
        (
            "file_move",
            file_move,
            {
                "source": str(env.data_dir / "written.txt"),
                "destination": str(env.data_dir / "copied.txt"),
                "keep_original": True,
            },
        ),
        (
            "file_move",
            file_move,
            {
                "source": str(env.data_dir / "copied.txt"),
                "destination": str(env.data_dir / "moved.txt"),
                "keep_original": False,
            },
        ),
        ("workspace_file_link", workspace_file_link, {"path": str(inbox_file)}),
        ("validate_llm_overrides_yaml", validate_llm_overrides_yaml, {"path": str(yaml_file)}),
        (
            "load_local_media_for_model_context",
            load_local_media_for_model_context,
            {"path": str(png_file)},
        ),
        ("inspect_user_attachment", inspect_user_attachment, {"path": str(inbox_file)}),
        (
            "web_artifact_inspect",
            web_artifact_inspect,
            {"path": str(art_dir), "action": "manifest"},
        ),
        (
            "publish_single_page_site",
            publish_single_page_site,
            {"site_kind": "report", "site_spec_path": str(report_file)},
        ),
    ]

    for fn_name, tool_obj, kwargs in parity_cases:
        folder_access.forget_kept_answers()
        checked.clear()
        predicted = {
            (c.target_id, c.is_file, c.level)
            for c in folder_checks_for_call(agent, OWNER.person_id, fn_name, kwargs)
        }
        tool_obj._tool_func(**kwargs)
        actual = set(checked)
        assert predicted == actual, f"Folder parity mismatch for {fn_name}({kwargs}): predicted={predicted} actual={actual}"


def test_folder_checks_for_call_covers_file_tools_and_ssh_bundle(env: _HookTestEnv) -> None:
    agent = env.make_agent()
    alice_home = env.layout.workspaces_dir / "users" / OWNER.person_id
    alice_home.mkdir(parents=True)
    doc = env.data_dir / "doc.txt"
    doc.write_text("hi", encoding="utf-8")
    bundle_file = alice_home / "deploy.sh"
    bundle_file.write_text("echo ok\n", encoding="utf-8")

    assert has_folder_checks("file_read")
    assert has_folder_checks("upload_execution_ssh_bundle")

    bundle_checks = folder_checks_for_call(
        agent,
        OWNER.person_id,
        "upload_execution_ssh_bundle",
        {"session_id": "sess-1", "paths_json": json.dumps([str(bundle_file), str(doc)])},
    )
    assert bundle_checks == (
        FolderCheck(
            target_id=f"users/{OWNER.person_id}/deploy.sh",
            is_file=True,
            level=AccessLevel.READ,
            hand_on_for_task=True,
        ),
        FolderCheck(
            target_id="data/inbox/doc.txt",
            is_file=True,
            level=AccessLevel.READ,
            hand_on_for_task=True,
        ),
    )
    assert (
        folder_checks_for_call(
            agent,
            OWNER.person_id,
            "upload_execution_ssh_bundle",
            {"session_id": "sess-1", "paths_json": "not-json"},
        )
        == ()
    )


def test_structural_folder_planners_and_c12_c13_invariants() -> None:
    import ast

    expected_file_tools = {
        "brave_llm_context_artifact",
        "brave_web_search_artifact",
        "capture_web_screenshot",
        "file_move",
        "file_read",
        "file_write",
        "inspect_user_attachment",
        "load_local_media_for_model_context",
        "notify_user",
        "plan_skill_installation",
        "plan_team_skill_change",
        "publish_single_page_site",
        "python_env",
        "searxng",
        "upload_execution_ssh_bundle",
        "validate_llm_overrides_yaml",
        "web_artifact_inspect",
        "workspace_file_link",
    }
    assert expected_file_tools <= set(_FOLDER_CHECK_PLANNERS)

    # C12: OperationCheck carries no flags that change allow/deny decisions
    # (lasting_only, allow_one_time, task_id_override). broker_claimable is
    # allowed because it only chooses which (tool_id, operation) is recorded on
    # the access_grant_uses row for broker handoff and never changes allow/deny.
    op_check_fields = {f.name for f in dataclasses.fields(OperationCheck)}
    assert op_check_fields == {"resolution", "hand_on_for_task", "broker_claimable"}
    assert op_check_fields.isdisjoint({"lasting_only", "allow_one_time", "task_id_override"})

    # C13: No module-level execution repository cache in call_access_checks.
    assert not hasattr(call_access_checks, "_EXECUTION_REPO_CACHE")
    assert not hasattr(call_access_checks, "_cached_execution_repository")

    # C15: get_execution_ssh_command is excluded from the pre-check (in-memory command state).
    assert not call_access_checks.has_execution_guard_check("get_execution_ssh_command")
    assert call_access_checks.has_execution_guard_check("run_execution_ssh_command")

    # F7: _check_execution_job_guard does not carry an unreachable require_host_execution branch.
    job_guard_src = ast.parse((ROOT / "custom_agents/call_access_checks.py").read_text(encoding="utf-8"))
    job_guard_fn = next(
        node
        for node in ast.walk(job_guard_src)
        if isinstance(node, ast.FunctionDef) and node.name == "_check_execution_job_guard"
    )
    called_attrs = {
        node.func.attr
        for node in ast.walk(job_guard_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "require_host_execution" not in called_attrs

    # F5: permissions.md plainly states that held-access SSH tools (including get_execution_ssh_command)
    # require lasting access rather than one-time approvals.
    permissions_doc = (ROOT / "user_docs_source/permissions.md").read_text(encoding="utf-8")
    assert "get_execution_ssh_command" in permissions_doc
    assert "require lasting access" in permissions_doc

    # C16: shared validate_sudo_call_args is used by both broker and planner; no private import.
    from custom_messages.contracts.execution_v1 import SSHSecretRecipe
    from access_control.call_arg_rules.ssh_sudo import validate_sudo_call_args

    assert not hasattr(call_access_checks, "_RECIPE_REQUIRED_FIELD")
    validated_cmd = validate_sudo_call_args(command="systemctl status foo")
    assert validated_cmd.command == "systemctl status foo"
    assert validated_cmd.secret_recipe is None
    validated_recipe = validate_sudo_call_args(
        secret_recipe="tailscale_up",
        recipe_params={"hostname": "box-1", "ssh": True},
        extra_secret_field="tailscale_auth_key",
    )
    assert validated_recipe.secret_recipe is SSHSecretRecipe.TAILSCALE_UP
    with pytest.raises(PermissionError, match="permanently forbidden"):
        validate_sudo_call_args(
            secret_recipe="tailscale_up",
            extra_secret_field="admin_password",
        )
    with pytest.raises(ValueError, match="requires field"):
        validate_sudo_call_args(
            secret_recipe="tailscale_up",
            extra_secret_field="wrong_field",
        )
    with pytest.raises(ValueError, match="Do not pass free command text"):
        validate_sudo_call_args(command="id", secret_recipe="tailscale_up")
    assert call_access_checks._parse_sudo_recipe_if_valid(
        {
            "secret_recipe": "tailscale_up",
            "recipe_params_json": '{"hostname": "box-1"}',
            "extra_secret_field": "tailscale_auth_key",
        }
    ) == (True, SSHSecretRecipe.TAILSCALE_UP)
    assert call_access_checks._parse_sudo_recipe_if_valid(
        {
            "secret_recipe": "tailscale_up",
            "extra_secret_field": "wrong_field",
        }
    ) == (False, None)

    # context_memory must never import call_access_checks (preserves acyclic import graph).
    tree = ast.parse((ROOT / "custom_tools/providers/context_memory.py").read_text(encoding="utf-8"))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "custom_agents.call_access_checks" not in imported


# -- F1 (SEC-1): duplicate model-supplied toolUseId within one step -----------


def test_f1_duplicate_tool_use_id_in_one_step_spends_one_time_unconfined_only_once(
    env: _HookTestEnv,
) -> None:
    """F1: Two sibling shell(unconfined=True) calls repeating toolUseId get distinct operation_ids."""

    agent = env.make_agent()
    workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home.mkdir(parents=True)
    g_shell = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL, uses=2)
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL, uses=1)

    sa, _ = _run_strands_agent(
        agent,
        [shell],
        [
            [
                ("shell", "dupu-1", {"command": "echo first-unconf", "unconfined": True}),
                ("shell", "dupu-1", {"command": "echo second-unconf", "unconfined": True}),
            ]
        ],
    )
    tool_results = [
        block["toolResult"]
        for message in sa.messages
        for block in (message.get("content") or ())
        if isinstance(block, Mapping) and "toolResult" in block
    ]
    assert len(tool_results) == 2
    statuses = [res["status"] for res in tool_results]
    assert statuses.count("success") == 1, tool_results
    assert statuses.count("error") == 1, tool_results
    assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
    # The refused second call must also leave the second code:shell use untouched.
    assert env.repo.get(g_shell.grant_id).uses_remaining == 1

    # Also verify confined sibling calls with identical toolUseId and 1 use only run once.
    env.repo.revoke(g_shell.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
    g_shell_single = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL, uses=1)
    sa2, _ = _run_strands_agent(
        agent,
        [shell],
        [
            [
                ("shell", "dup-1", {"command": "echo one"}),
                ("shell", "dup-1", {"command": "echo two"}),
            ]
        ],
    )
    tool_results2 = [
        block["toolResult"]
        for message in sa2.messages
        for block in (message.get("content") or ())
        if isinstance(block, Mapping) and "toolResult" in block
    ]
    assert [res["status"] for res in tool_results2].count("success") == 1
    assert [res["status"] for res in tool_results2].count("error") == 1
    assert env.repo.get(g_shell_single.grant_id).uses_remaining == 0


def _expected_step_op_id(agent_id: str, tracking_id: str, slot: str, tool_use_id: str) -> str:
    import hashlib

    parts = "\n".join((agent_id, tracking_id, slot, tool_use_id))
    return access_runtime.TOOL_CALL_OPERATION_PREFIX + hashlib.sha256(parts.encode("utf-8")).hexdigest()


def _first_assistant_tracking_id(strands_agent: Agent) -> str:
    for message in strands_agent.messages:
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            tracking_id = str(message.get("tracking_id") or "")
            if tracking_id:
                return tracking_id
    raise AssertionError("No assistant message with tracking_id found")


def test_f1_duplicate_run_tool_script_and_spoofed_top_level_id_through_real_strands_agent(
    env: _HookTestEnv,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C18/F1: Real Strands Agent runs two run_tool_script siblings sharing a toolUseId (direct and via call_tool)
    plus a spoofed '<id>#script:1' top-level sibling; Strands' shallow copy of tool_use still resolves exact
    script:<parent_idx> / block:<idx> slots with zero warnings and spends one-time grants once."""

    from strands.hooks import BeforeToolCallEvent

    from custom_agents.tool_calling import CallToolHook
    from custom_tools import tool_lookup
    from custom_tools.providers.tool_loading import call_tool
    from custom_tools.tool_scripts import run_tool_script
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX_AND_SCRIPTS

    base_tools = dict(tool_lookup.trusted_tools())
    monkeypatch.setattr(
        tool_lookup,
        "trusted_tools",
        lambda: {**base_tools, "file_read": file_read, "run_tool_script": run_tool_script},
    )

    agent = env.make_agent()
    agent.tool_presentation = TOOL_PRESENTATION_INDEX_AND_SCRIPTS
    agent.tools = [run_tool_script, file_read, call_tool]
    workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home.mkdir(parents=True)
    secret_file = env.data_dir / "secret.txt"
    secret_file.write_text("script-secret", encoding="utf-8")

    # 1. Direct run_tool_script siblings with identical toolUseId + top-level spoofed '<id>#script:1'.
    g_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ, uses=1)

    observed: list[tuple[str, str, str | None]] = []
    orig_before = AccessDecisionHook.before_tool_call

    async def _recording_before(self: AccessDecisionHook, event: BeforeToolCallEvent) -> None:
        name = str(event.tool_use.get("name") or "")
        tuid = str(event.tool_use.get("toolUseId") or "")
        observed.append((name, tuid, access_runtime.call_operation_id(self.agent, event)))
        await orig_before(self, event)

    monkeypatch.setattr(AccessDecisionHook, "before_tool_call", _recording_before)

    script_code = f"return tools.file_read(path={str(secret_file)!r})"
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        sa, _ = _run_strands_agent(
            agent,
            [run_tool_script, file_read],
            [
                [
                    ("run_tool_script", "dup-script", {"code": script_code}),
                    ("run_tool_script", "dup-script", {"code": script_code}),
                    ("file_read", "dup-script#script:1", {"path": str(secret_file)}),
                ]
            ],
            hooks=[AccessDecisionHook(agent)],
        )

    assert "event=tool_call_without_model_step" not in caplog.text
    tracking_id = _first_assistant_tracking_id(sa)
    file_read_ops = {op_id for name, tuid, op_id in observed if name == "file_read" and tuid == "dup-script#script:1"}
    expected_script_0 = _expected_step_op_id(agent.id, tracking_id, "script:0", "dup-script#script:1")
    expected_script_1 = _expected_step_op_id(agent.id, tracking_id, "script:1", "dup-script#script:1")
    expected_block_2 = _expected_step_op_id(agent.id, tracking_id, "block:2", "dup-script#script:1")
    assert file_read_ops == {expected_script_0, expected_script_1, expected_block_2}
    assert len({expected_script_0, expected_script_1, expected_block_2}) == 3

    tool_results = [
        block["toolResult"]
        for message in sa.messages
        for block in (message.get("content") or ())
        if isinstance(block, Mapping) and "toolResult" in block
    ]
    assert len(tool_results) == 3
    # Count how many of the 3 file_read calls (2 inner script calls + 1 direct spoofed call) actually read the file.
    succeeded_reads = 0
    for res in tool_results:
        text = _result_text(res)
        if res["status"] == "success" and "script-secret" in text:
            succeeded_reads += 1
    assert succeeded_reads == 1, tool_results
    assert env.repo.get(g_folder.grant_id).uses_remaining == 0

    # 2. call_tool-rewritten run_tool_script siblings with identical toolUseId and identical inputs.
    observed.clear()
    caplog.clear()
    g_folder_ct = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ, uses=1)

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        sa_ct, _ = _run_strands_agent(
            agent,
            [call_tool, run_tool_script, file_read],
            [
                [
                    ("call_tool", "dup-ct-script", {"name": "run_tool_script", "inputs": {"code": script_code}}),
                    ("call_tool", "dup-ct-script", {"name": "run_tool_script", "inputs": {"code": script_code}}),
                ]
            ],
            hooks=[CallToolHook(agent), AccessDecisionHook(agent)],
        )

    assert "event=tool_call_without_model_step" not in caplog.text
    ct_tracking_id = _first_assistant_tracking_id(sa_ct)
    ct_file_read_ops = {
        op_id for name, tuid, op_id in observed if name == "file_read" and tuid == "dup-ct-script#script:1"
    }
    assert ct_file_read_ops == {
        _expected_step_op_id(agent.id, ct_tracking_id, "script:0", "dup-ct-script#script:1"),
        _expected_step_op_id(agent.id, ct_tracking_id, "script:1", "dup-ct-script#script:1"),
    }
    ct_results = [
        block["toolResult"]
        for message in sa_ct.messages
        for block in (message.get("content") or ())
        if isinstance(block, Mapping) and "toolResult" in block
    ]
    assert len(ct_results) == 2
    assert sum(1 for res in ct_results if res["status"] == "success" and "script-secret" in _result_text(res)) == 1
    assert env.repo.get(g_folder_ct.grant_id).uses_remaining == 0


def test_f1_duplicate_call_tool_shell_and_timed_waits_through_real_strands_agent(
    env: _HookTestEnv,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C18/F1: Real Strands Agent runs duplicate-toolUseId call_tool->shell(unconfined=True) and
    duplicate-toolUseId wait (direct and via call_tool), proving block:<idx> disambiguation works
    across Strands' shallow copy of tool_use and CallToolHook rewrites."""

    from strands.hooks import BeforeToolCallEvent

    from custom_agents.tool_calling import CallToolHook
    from custom_tools import tool_lookup
    from custom_tools.providers import timed_waits as timed_waits_mod
    from custom_tools.providers.timed_waits import wait as timed_wait_tool
    from custom_tools.providers.tool_loading import call_tool
    from custom_tools.runtime_context import task_work
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX

    base_tools = dict(tool_lookup.trusted_tools())
    monkeypatch.setattr(
        tool_lookup,
        "trusted_tools",
        lambda: {**base_tools, "shell": shell, "wait": timed_wait_tool},
    )

    agent = env.make_agent()
    agent.tool_presentation = TOOL_PRESENTATION_INDEX
    agent.tools = [call_tool, shell, timed_wait_tool]
    workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home.mkdir(parents=True)

    # 1. Duplicate toolUseId through call_tool -> shell(unconfined=True).
    g_shell = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL, uses=2)
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL, uses=1)

    observed: list[tuple[str, str, str | None]] = []
    orig_before = AccessDecisionHook.before_tool_call

    async def _recording_before(self: AccessDecisionHook, event: BeforeToolCallEvent) -> None:
        observed.append(
            (
                str(event.tool_use.get("name") or ""),
                str(event.tool_use.get("toolUseId") or ""),
                access_runtime.call_operation_id(self.agent, event),
            )
        )
        await orig_before(self, event)

    monkeypatch.setattr(AccessDecisionHook, "before_tool_call", _recording_before)

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        sa_shell, _ = _run_strands_agent(
            agent,
            [call_tool, shell],
            [
                [
                    ("call_tool", "dup-ct-shell", {"name": "shell", "inputs": {"command": "echo one", "unconfined": True}}),
                    ("call_tool", "dup-ct-shell", {"name": "shell", "inputs": {"command": "echo two", "unconfined": True}}),
                ]
            ],
            hooks=[CallToolHook(agent), AccessDecisionHook(agent)],
        )

    assert "event=tool_call_without_model_step" not in caplog.text
    shell_tracking = _first_assistant_tracking_id(sa_shell)
    shell_ops = {op_id for name, tuid, op_id in observed if name == "shell" and tuid == "dup-ct-shell"}
    assert shell_ops == {
        _expected_step_op_id(agent.id, shell_tracking, "block:0", "dup-ct-shell"),
        _expected_step_op_id(agent.id, shell_tracking, "block:1", "dup-ct-shell"),
    }
    shell_results = [
        block["toolResult"]
        for message in sa_shell.messages
        for block in (message.get("content") or ())
        if isinstance(block, Mapping) and "toolResult" in block
    ]
    assert [res["status"] for res in shell_results].count("success") == 1, shell_results
    assert [res["status"] for res in shell_results].count("error") == 1, shell_results
    assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
    assert env.repo.get(g_shell.grant_id).uses_remaining == 1

    # 2. Duplicate toolUseId on direct wait AND call_tool->wait: WaitLedger call_ids must be distinct block:<idx> ids.
    orig_get_task_info = agent.task_manager.get_task_info

    class _SyncOpsRuntime:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    agent.task_manager.operations_runtime = _SyncOpsRuntime()
    agent.task_manager.get_task_info = lambda tid: SimpleNamespace(
        meta=orig_get_task_info(tid).meta,
        history=[],
    )

    orig_wait_call_id = timed_waits_mod._call_id
    observed_wait_call_ids: list[str] = []

    def _recording_wait_call_id(*args: Any, **kwargs: Any) -> str:
        cid = orig_wait_call_id(*args, **kwargs)
        observed_wait_call_ids.append(cid)
        return cid

    monkeypatch.setattr(timed_waits_mod, "_call_id", _recording_wait_call_id)

    for label, tools_list, step_calls, hooks in (
        (
            "direct",
            [timed_wait_tool],
            [
                ("wait", "dup-wait", {"minutes": 5, "reason": "first pause"}),
                ("wait", "dup-wait", {"minutes": 5, "reason": "second pause"}),
            ],
            [AccessDecisionHook(agent)],
        ),
        (
            "call_tool",
            [call_tool, timed_wait_tool],
            [
                ("call_tool", "dup-wait", {"name": "wait", "inputs": {"minutes": 5, "reason": "first pause"}}),
                ("call_tool", "dup-wait", {"name": "wait", "inputs": {"minutes": 5, "reason": "second pause"}}),
            ],
            [CallToolHook(agent), AccessDecisionHook(agent)],
        ),
    ):
        caplog.clear()
        observed_wait_call_ids.clear()
        set_agent_ref(agent)
        sa_wait = Agent(
            model=_ScriptedModel([step_calls]),
            tools=tools_list,
            callback_handler=None,
            hooks=hooks,
            tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
        )
        with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"), task_work("task-1"):
            wait_result = sa_wait("pause twice")
        assert "event=tool_call_without_model_step" not in caplog.text, label
        assert wait_result.stop_reason == "interrupt", label
        wait_tracking = _first_assistant_tracking_id(sa_wait)
        assert len(observed_wait_call_ids) == 2, (label, observed_wait_call_ids)
        assert set(observed_wait_call_ids) == {
            _expected_step_op_id(agent.id, wait_tracking, "block:0", "dup-wait"),
            _expected_step_op_id(agent.id, wait_tracking, "block:1", "dup-wait"),
        }, (label, observed_wait_call_ids)

    # 3. Ambiguous shared-input duplicate blocks refuse to guess (return None) rather than picking a wrong block.
    shared_input: dict[str, Any] = {"command": "echo same"}
    ambiguous_messages = [
        {
            "role": "assistant",
            "tracking_id": "track-ambig",
            "content": [
                {"toolUse": {"toolUseId": "dup-ambig", "name": "shell", "input": shared_input}},
                {"toolUse": {"toolUseId": "dup-ambig", "name": "shell", "input": shared_input}},
            ],
        }
    ]
    shallow_copy = {"toolUseId": "dup-ambig", "name": "shell", "input": shared_input}
    assert access_runtime._step_block_location(ambiguous_messages, "dup-ambig", tool_use=shallow_copy) is None


# -- F3 (FA-02) & F4 (FA-03): notify_user attachment parsing & invalid siblings


def _configure_routable_notify_agent(env: _HookTestEnv, agent: SimpleNamespace) -> list[Any]:
    """Attach an instance config, interactive gateway context, and capture sink so notify_user runs end-to-end."""

    from runtime_settings.instance_config import GatewayInstanceConfig
    from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE, GatewayContext

    cfg = GatewayInstanceConfig.create(
        instance_name="notify-test",
        instance_root=str(env.layout.root),
        team_id=TEAM,
        timezone="UTC",
        manager_storage_sqlite_path=str(env.layout.dbs_dir / "manager.db"),
    )
    agent.instance_config_path = str(cfg.save(env.layout.root / "instance_config.yaml"))
    signed = agent.task_manager.get_task_info("task-1").meta.gateway_context.task_context
    routable_ctx = GatewayContext(
        gateway_instance_name="notify-test",
        canonical_user_id=OWNER.person_id,
        delivery_ref="route-user-1",
        delivery_mode=DELIVERY_MODE_INTERACTIVE,
        task_context=signed,
    )
    routable_meta = SimpleNamespace(gateway_context=routable_ctx, conversation_id="conv-1")
    agent.task_manager.get_task_info = lambda _tid: SimpleNamespace(meta=routable_meta)
    sent: list[Any] = []
    agent.send_message_to_queue = lambda *args, **kwargs: sent.append((args, kwargs))
    return sent


def test_f3_notify_user_json_string_mapping_and_sparse_attachments_leave_one_time_unspent(
    env: _HookTestEnv,
) -> None:
    """F3: notify_user planner parses JSON-string, mapping, bare-string, and sparse lists identically to notify_user."""

    from custom_tools.providers.communication import notify_user

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    _configure_routable_notify_agent(env, agent)

    ok_dir = env.tmp_path / "data_ok"
    denied_dir = env.tmp_path / "data_denied"
    ok_dir.mkdir()
    denied_dir.mkdir()
    ok_file = ok_dir / "a.txt"
    denied_file = denied_dir / "b.txt"
    ok_file.write_text("ok", encoding="utf-8")
    denied_file.write_text("denied", encoding="utf-8")
    registry = DataFolderRegistry(env.repo, TEAM)
    registry.register(OWNER, name="ok", path=str(ok_dir), writable=False, reason="test", protected=(), now=NOW)
    registry.register(OWNER, name="denied", path=str(denied_dir), writable=False, reason="test", protected=(), now=NOW)

    g_ok = env.grant_folder(agent, "data/ok", level=AccessLevel.READ, uses=1)

    # 1. JSON-string attachments with ok + denied -> hook refuses before spending data/ok.
    raw_json = json.dumps([{"path": str(ok_file)}, {"path": str(denied_file)}])
    planned_json = folder_checks_for_call(
        agent, OWNER.person_id, "notify_user", {"message": "hi", "attachments": raw_json}
    )
    assert {c.target_id for c in planned_json} == {"data/ok/a.txt", "data/denied/b.txt"}
    _, steps_json = _run_strands_agent(
        agent,
        [notify_user],
        [[("notify_user", "nu-json", {"message": "hi", "attachments": raw_json})]],
    )
    assert steps_json[0]["nu-json"]["status"] == "error"
    assert "data/denied" in _result_text(steps_json[0]["nu-json"])
    assert env.repo.get(g_ok.grant_id).uses_remaining == 1

    # 2. Sparse list with empty-path item between ok and denied -> hook refuses before spending data/ok.
    sparse_list = [{"path": str(ok_file)}, {"path": ""}, {"path": str(denied_file)}]
    _, steps_sparse = _run_strands_agent(
        agent,
        [notify_user],
        [[("notify_user", "nu-sparse", {"message": "hi", "attachments": sparse_list})]],
    )
    assert steps_sparse[0]["nu-sparse"]["status"] == "error"
    assert "data/denied" in _result_text(steps_sparse[0]["nu-sparse"])
    assert env.repo.get(g_ok.grant_id).uses_remaining == 1

    # 3. Single mapping and bare string inputs are also predicted.
    assert {
        c.target_id
        for c in folder_checks_for_call(
            agent, OWNER.person_id, "notify_user", {"message": "hi", "attachments": {"path": str(denied_file)}}
        )
    } == {"data/denied/b.txt"}
    assert {
        c.target_id
        for c in folder_checks_for_call(
            agent, OWNER.person_id, "notify_user", {"message": "hi", "attachments": str(denied_file)}
        )
    } == {"data/denied/b.txt"}


def test_f4_invalid_sibling_path_refuses_before_spending_multi_path_tools(env: _HookTestEnv) -> None:
    """F4: file_move to team/.env and mixed valid/denied/invalid lists in notify_user and SSH bundle leave one-time grants unspent."""

    from custom_tools import file_access
    from custom_tools.non_interactive_file_tools import file_move
    from custom_tools.providers._execution_ssh import _collect_workspace_bundle_entries
    from custom_tools.providers.communication import notify_user
    from custom_tools.runtime_context import task_work

    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    _configure_routable_notify_agent(env, agent)

    ok_dir = env.tmp_path / "f4_ok"
    denied_dir = env.tmp_path / "f4_denied"
    ok_dir.mkdir()
    denied_dir.mkdir()
    ok_file = ok_dir / "a.txt"
    denied_file = denied_dir / "b.txt"
    ok_file.write_text("ok", encoding="utf-8")
    denied_file.write_text("denied", encoding="utf-8")
    registry = DataFolderRegistry(env.repo, TEAM)
    registry.register(OWNER, name="ok", path=str(ok_dir), writable=True, reason="test", protected=(), now=NOW)
    registry.register(OWNER, name="denied", path=str(denied_dir), writable=False, reason="test", protected=(), now=NOW)

    # 1. file_move(source=ok/a.txt, destination=team/.env): hook refuses before spending one-time folder & fn:files.
    g_files = env.grant_tool(agent, "fn:files", level=AccessLevel.WRITE, uses=1)
    g_ok_w = env.grant_folder(agent, "data/ok", level=AccessLevel.WRITE, uses=1)
    _, steps_mv = _run_strands_agent(
        agent,
        [file_move],
        [
            [
                (
                    "file_move",
                    "mv-env",
                    {"source": str(ok_file), "destination": "team/.env", "keep_original": False},
                )
            ]
        ],
    )
    assert steps_mv[0]["mv-env"]["status"] == "error"
    mv_payload = json.loads(_result_text(steps_mv[0]["mv-env"]))
    assert mv_payload["reason_code"] == "sensitive_path_denied"
    assert env.repo.get(g_ok_w.grant_id).uses_remaining == 1
    assert env.repo.get(g_files.grant_id).uses_remaining == 1

    # Direct file_access.move_file (without hook) also refuses before spending data/ok.
    with task_work("task-1"):
        set_agent_ref(agent)
        try:
            with pytest.raises(file_access.PathPolicyError) as exc_info:
                file_access.move_file(str(ok_file), "team/.env", keep_original=False, agent=agent)
            assert exc_info.value.reason_code == "sensitive_path_denied"
        finally:
            set_agent_ref(None)
    assert env.repo.get(g_ok_w.grant_id).uses_remaining == 1

    # 2. notify_user mixed list [valid one-time, Cedar-denied, /etc/passwd] -> Cedar refuses data/denied, ok unspent.
    g_ok_r = env.grant_folder(agent, "data/ok", level=AccessLevel.READ, uses=1)
    mixed_nu = [{"path": str(ok_file)}, {"path": str(denied_file)}, {"path": "/etc/passwd"}]
    _, steps_nu_mix = _run_strands_agent(
        agent,
        [notify_user],
        [[("notify_user", "nu-mix", {"message": "hi", "attachments": mixed_nu})]],
    )
    assert steps_nu_mix[0]["nu-mix"]["status"] == "error"
    assert "data/denied" in _result_text(steps_nu_mix[0]["nu-mix"])
    assert env.repo.get(g_ok_r.grant_id).uses_remaining == 1

    # 3. notify_user [valid one-time, /etc/passwd] -> hook refuses invalid path before spending data/ok.
    invalid_nu = [{"path": str(ok_file)}, {"path": "/etc/passwd"}]
    _, steps_nu_inv = _run_strands_agent(
        agent,
        [notify_user],
        [[("notify_user", "nu-inv", {"message": "hi", "attachments": invalid_nu})]],
    )
    assert steps_nu_inv[0]["nu-inv"]["status"] == "error"
    inv_payload = json.loads(_result_text(steps_nu_inv[0]["nu-inv"]))
    assert inv_payload["reason_code"] == "workspace_path_denied"
    assert env.repo.get(g_ok_r.grant_id).uses_remaining == 1

    # 4. upload_execution_ssh_bundle with mixed [ok, denied, /etc/passwd] and [ok, ""] via decide_call & direct helper.
    g_exec = env.grant_tool(agent, "fn:execution_control", level=AccessLevel.WRITE, uses=1)
    with task_work("task-1"):
        set_agent_ref(agent)
        try:
            dec_mix = access_runtime.decide_call(
                agent,
                "upload_execution_ssh_bundle",
                {
                    "session_id": "s1",
                    "paths_json": json.dumps([str(ok_file), str(denied_file), "/etc/passwd"]),
                    "remote_destination": "~/dst",
                },
                operation_id="tool_call:f4-ssh-mix",
            )
            assert dec_mix is not None and not dec_mix.allowed and "data/denied" in dec_mix.reason
            assert env.repo.get(g_ok_r.grant_id).uses_remaining == 1
            assert env.repo.get(g_exec.grant_id).uses_remaining == 1

            dec_blank = access_runtime.decide_call(
                agent,
                "upload_execution_ssh_bundle",
                {
                    "session_id": "s1",
                    "paths_json": json.dumps([str(ok_file), ""]),
                    "remote_destination": "~/dst",
                },
                operation_id="tool_call:f4-ssh-blank",
            )
            assert dec_blank is not None and not dec_blank.allowed
            assert "non-empty" in dec_blank.reason
            assert env.repo.get(g_ok_r.grant_id).uses_remaining == 1
            assert env.repo.get(g_exec.grant_id).uses_remaining == 1

            # Direct helper without hook also pre-validates before calling file_access.status on item 0.
            with pytest.raises(file_access.PathPolicyError):
                _collect_workspace_bundle_entries(agent, [str(ok_file), str(denied_file), "/etc/passwd"])
            assert env.repo.get(g_ok_r.grant_id).uses_remaining == 1
        finally:
            set_agent_ref(None)


# -- F6 (EA-1): extended parity & uses_remaining for python_env, notify_user, skills, research


def test_f6_extended_folder_parity_python_env_notify_skills_and_research(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F6: Extend folder parity and one-time coverage to python_env (incl. command mode), notify_user, skills, and research tools."""

    from custom_tools.providers.capabilities import plan_skill_installation, plan_team_skill_change
    from custom_tools.providers.communication import notify_user
    from custom_tools.runtime_context import task_work
    from custom_tools.web_service_tools import searxng

    agent = env.make_agent()
    owner_home = workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home
    owner_folder = owner_home.name
    owner_home.mkdir(parents=True)
    _configure_routable_notify_agent(env, agent)

    # 1. python_env: tightened non-list prediction drops redundant (python_envs, False, WRITE)
    #    and every actual in-tool check is either predicted or strictly below a predicted enclosing folder.
    env_dir = owner_home / "python_envs" / "demo"
    (env_dir / "src").mkdir(parents=True)
    (env_dir / ".venv" / "bin").mkdir(parents=True)
    py_wrapper = env_dir / ".venv" / "bin" / "python"
    py_wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    py_wrapper.chmod(0o755)
    (env_dir / "manifest.json").write_text(json.dumps({"name": "demo"}), encoding="utf-8")
    (env_dir / "src" / "main.py").write_text('import sys\nprint("cmd-ok", sys.argv[1:])\n', encoding="utf-8")

    # Verify non-list _plan_python_env does NOT over-predict (python_envs, False, WRITE).
    run_pred = {
        (c.target_id, c.is_file, c.level)
        for c in folder_checks_for_call(
            agent, OWNER.person_id, "python_env", {"action": "run", "env_name": "demo", "path": "src/main.py"}
        )
    }
    assert (f"users/{owner_folder}/python_envs", False, AccessLevel.WRITE) not in run_pred
    assert run_pred == {
        (f"users/{owner_folder}/python_envs", True, AccessLevel.WRITE),
        (f"users/{owner_folder}/python_envs/demo", True, AccessLevel.WRITE),
        (f"users/{owner_folder}/python_envs/demo", False, AccessLevel.WRITE),
    }

    # Spy on folder_access.decide_folder_use across python_env actions (list/create/inspect/run).
    checked: list[tuple[str, bool, AccessLevel]] = []
    real_decide = folder_access.decide_folder_use

    def _spy(ag: Any, target_id: str, *, is_file: bool, level: AccessLevel) -> Any:
        checked.append((target_id, is_file, level))
        return real_decide(ag, target_id, is_file=is_file, level=level)

    monkeypatch.setattr(folder_access, "decide_folder_use", _spy)
    g_py_task = env.grant_tool(agent, "code:python", level=AccessLevel.FULL, lifetime=GrantLifetime.TASK, uses=None)

    with task_work("task-1"):
        set_agent_ref(agent)
        try:
            for py_args, enclosing_prefix in (
                ({"action": "list"}, f"users/{owner_folder}/python_envs"),
                ({"action": "create", "env_name": "demo"}, f"users/{owner_folder}/python_envs/demo"),
                ({"action": "inspect", "env_name": "demo"}, f"users/{owner_folder}/python_envs/demo"),
                (
                    {"action": "run", "env_name": "demo", "path": "src/main.py"},
                    f"users/{owner_folder}/python_envs/demo",
                ),
            ):
                folder_access.forget_kept_answers()
                checked.clear()
                pred = {
                    (c.target_id, c.is_file, c.level)
                    for c in folder_checks_for_call(agent, OWNER.person_id, "python_env", py_args)
                }
                python_env._tool_func(
                    **py_args,
                    tool_context=SimpleNamespace(tool_use={"toolUseId": "t-py"}, agent=None, invocation_state={}),
                )
                actual = set(checked)
                assert actual, f"expected real file_access calls for python_env({py_args})"
                # Every actual check is either explicitly predicted, dominated by a predicted
                # WRITE check on the same target, or strictly inside the predicted enclosing folder.
                for target_id, is_file, level in actual:
                    covered = (
                        (target_id, is_file, level) in pred
                        or (level is AccessLevel.READ and (target_id, is_file, AccessLevel.WRITE) in pred)
                        or target_id.startswith(f"{enclosing_prefix}/")
                    )
                    assert covered, f"unpredicted python_env check {(target_id, is_file, level)} not under {enclosing_prefix}"
        finally:
            set_agent_ref(None)

    # Revoke task-lifetime code:python and verify python_env command mode ("python3 -u src/main.py --flag x")
    # with one-time code:python + code:unconfined refuses before spending, then spends each once.
    env.repo.revoke(g_py_task.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
    g_py_ot = env.grant_tool(agent, "code:python", level=AccessLevel.FULL, uses=1)
    cmd_args = {"action": "run", "env_name": "demo", "command": "python3 -u src/main.py --flag x", "unconfined": True}
    _, cmd_denied = _run_strands_agent(agent, [python_env], [[("python_env", "py-cmd-deny", cmd_args)]])
    assert cmd_denied[0]["py-cmd-deny"]["status"] == "error"
    assert env.repo.get(g_py_ot.grant_id).uses_remaining == 1
    g_unc_ot = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL, uses=1)
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, cmd_ok = _run_strands_agent(agent, [python_env], [[("python_env", "py-cmd-ok", cmd_args)]])
    assert cmd_ok[0]["py-cmd-ok"]["status"] == "success", _result_text(cmd_ok[0]["py-cmd-ok"])
    assert "cmd-ok" in _result_text(cmd_ok[0]["py-cmd-ok"])
    assert env.repo.get(g_py_ot.grant_id).uses_remaining == 0
    assert env.repo.get(g_unc_ot.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text

    # 2. notify_user with a routable chat target: exact parity AND one-time folder uses_remaining.
    pic = env.data_dir / "pic.png"
    pic.write_bytes(b"\x89PNG\r\n\x1a\n")
    g_inbox = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ, uses=1)
    folder_access.forget_kept_answers()
    checked.clear()
    nu_args = {"message": "chart ready", "attachments": [{"path": str(pic)}]}
    nu_pred = {(c.target_id, c.is_file, c.level) for c in folder_checks_for_call(agent, OWNER.person_id, "notify_user", nu_args)}
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, nu_ok = _run_strands_agent(agent, [notify_user], [[("notify_user", "nu-real-ok", nu_args)]])
    assert nu_ok[0]["nu-real-ok"]["status"] == "success", _result_text(nu_ok[0]["nu-real-ok"])
    assert nu_pred == set(checked)
    assert env.repo.get(g_inbox.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" not in caplog.text

    # 3. inspect_user_attachment(attachment_id, copy_to_workspace=True) predicts uploads/ WRITE.
    assert folder_checks_for_call(
        agent,
        OWNER.person_id,
        "inspect_user_attachment",
        {"attachment_id": "att-1", "copy_to_workspace": True},
    ) == (
        FolderCheck(
            target_id=f"users/{owner_folder}/uploads",
            is_file=False,
            level=AccessLevel.WRITE,
            hand_on_for_task=True,
        ),
    )

    # 4. Skill planners (plan_team_skill_change, plan_skill_installation): blocked skill_scans refuses before spending.
    lead = env.make_agent(agent_type=LEAD_TYPE, lead=True)
    draft_dir = env.data_dir / "draft_skill"
    draft_dir.mkdir(exist_ok=True)
    (draft_dir / "SKILL.md").write_text("---\nname: demo\ndescription: demo\n---\n# Demo\n", encoding="utf-8")
    assert {
        (c.target_id, c.is_file, c.level)
        for c in folder_checks_for_call(
            lead, OWNER.person_id, "plan_team_skill_change", {"draft_path": str(draft_dir)}
        )
    } == {
        ("data/inbox/draft_skill", False, AccessLevel.READ),
        (f"users/{owner_folder}/skill_scans", False, AccessLevel.WRITE),
    }
    assert folder_checks_for_call(
        lead,
        OWNER.person_id,
        "plan_skill_installation",
        {"repository_url": "https://github.com/example/skills"},
    ) == (
        FolderCheck(
            target_id=f"users/{owner_folder}/skill_scans",
            is_file=False,
            level=AccessLevel.WRITE,
            hand_on_for_task=True,
        ),
    )
    # Block users/<owner>/skill_scans and give worker a one-time fn:skills grant: both tools refuse before spending.
    env.block_target(agent, kind=TargetKind.FOLDER, target_id=f"users/{owner_folder}/skill_scans", level=AccessLevel.WRITE)
    g_skills = env.grant_tool(agent, "fn:skills", level=AccessLevel.WRITE, uses=1)
    _, sk_steps = _run_strands_agent(
        agent,
        [plan_team_skill_change, plan_skill_installation],
        [
            [("plan_team_skill_change", "sk-draft", {"draft_path": str(draft_dir)})],
            [("plan_skill_installation", "sk-inst", {"repository_url": "https://github.com/example/skills"})],
        ],
    )
    assert sk_steps[0]["sk-draft"]["status"] == "error"
    assert sk_steps[1]["sk-inst"]["status"] == "error"
    assert env.repo.get(g_skills.grant_id).uses_remaining == 1

    # 5. Research-artifact planners (brave_llm_context_artifact, brave_web_search_artifact, searxng, capture_web_screenshot):
    #    predict users/<owner>/research WRITE and refuse before spending when users/<owner>/research is blocked.
    for fn_name in (
        "brave_llm_context_artifact",
        "brave_web_search_artifact",
        "searxng",
        "capture_web_screenshot",
    ):
        assert folder_checks_for_call(agent, OWNER.person_id, fn_name, {"query": "test"}) == (
            FolderCheck(
                target_id=f"users/{owner_folder}/research",
                is_file=False,
                level=AccessLevel.WRITE,
                hand_on_for_task=True,
            ),
        )
    env.block_target(agent, kind=TargetKind.FOLDER, target_id=f"users/{owner_folder}/research", level=AccessLevel.WRITE)
    g_web = env.grant_tool(agent, "fn:web_research", level=AccessLevel.READ, uses=1)
    _, res_steps = _run_strands_agent(
        agent,
        [searxng],
        [[("searxng", "res-blocked", {"query": "test"})]],
    )
    assert res_steps[0]["res-blocked"]["status"] == "error"
    assert env.repo.get(g_web.grant_id).uses_remaining == 1


# -- F8 (EA-3): TEAM-owned SSH session & real SSHSessionBroker.authorize_capability


def test_f8_team_owned_ssh_session_and_real_broker_authorize_capability(tmp_path: Path) -> None:
    """F8: Hook pre-checks TEAM-owned SSH sessions like the broker, and real SSHSessionBroker.authorize_capability agrees after hook spend."""

    from access_catalog.catalog import CatalogSource
    from custom_tools.providers import execution_control as exec_tools
    from custom_tools.runtime_context import task_work
    from access_control.execution_authorization import (
        ExecutionAccessGuard,
        ExecutionAuthorizationDenied,
        SSHCallerContext,
        SSHCapability,
    )
    from runtime_hosting.ssh import SSHSessionBroker

    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()
    _data_folder_cache.clear()
    drop_active_tool_calls()

    cedar: CedarAccessClient | None = None
    try:
        _instance, repo, cedar, service, exec_repo, lead, worker = _make_exec_env(tmp_path)
        target = SSHConnectionTargetV1(
            host="ops.internal",
            port=22,
            username="automation",
            host_key_algorithm="ssh-ed25519",
            host_key_fingerprint=host_key_fingerprint(),
            credential_binding_id="ssh_binding_primary",
        )
        team_owner = OwnerScopeV1(scope_kind=OwnerScopeKind.TEAM, owner_id=TEAM, team_id=TEAM)
        team_holder = AccessHolderV1(
            agent_id=worker.id,
            agent_type=WORKER_TYPE,
            person_id=OWNER.person_id,
            person_roles=OWNER.roles,
            task_id=worker.work_id,
        )
        team_session = InteractiveSessionV1(
            session_id="sess-team-held",
            owner=team_owner,
            target=target,
            target_digest=target.calculate_digest(),
            status=InteractiveSessionStatus.OPEN,
            connect_activation=ActivationRecordV2.build(
                kind=ExecutionActivationKind.SSH_CONNECT,
                resource_id="sess-team-held",
                resource_digest=target.calculate_digest(),
                generation=1,
                owner=team_owner,
                operation="fn:execution_control#create_execution_ssh_session",
                holder=team_holder,
                approval=ChangeApprovalRecordV1(
                    mode=ChangeApprovalMode.HELD_ACCESS,
                    approved_by=WORKER_TYPE,
                    approved_at_utc=NOW,
                ),
                activated_at_utc=NOW,
            ),
        )
        exec_repo.create_interactive_session(team_session)

        # 1. TEAM-owned HELD_ACCESS session with only one-time fn:execution_control -> hook MUST pre-check and refuse before spending!
        g_team_ot = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=worker.work_id,
            uses_remaining=1,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        _, team_steps = _run_strands_agent(
            worker,
            [exec_tools.read_execution_ssh_session],
            [[("read_execution_ssh_session", "ssh-team-denied", {"session_id": "sess-team-held"})]],
        )
        assert team_steps[0]["ssh-team-denied"]["status"] == "error"
        assert repo.get(g_team_ot.grant_id).uses_remaining == 1

        # 2. Real SSHSessionBroker.authorize_capability against the SAME repository after hook spends:
        #    Give TeamLead lasting access + person-approved delegation for worker on a USER session.
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        user_owner = OwnerScopeV1(scope_kind=OwnerScopeKind.USER, owner_id=OWNER.person_id, team_id=TEAM)
        lead_holder = AccessHolderV1(
            agent_id=lead.id,
            agent_type=LEAD_TYPE,
            person_id=OWNER.person_id,
            person_roles=OWNER.roles,
            task_id=lead.work_id,
        )
        deleg_session = InteractiveSessionV1(
            session_id="sess-real-broker",
            owner=user_owner,
            target=target,
            target_digest=target.calculate_digest(),
            status=InteractiveSessionStatus.OPEN,
            connect_activation=ActivationRecordV2.build(
                kind=ExecutionActivationKind.SSH_CONNECT,
                resource_id="sess-real-broker",
                resource_digest=target.calculate_digest(),
                generation=1,
                owner=user_owner,
                operation="fn:execution_control#create_execution_ssh_session",
                holder=lead_holder,
                approval=ChangeApprovalRecordV1(
                    mode=ChangeApprovalMode.HELD_ACCESS,
                    approved_by=LEAD_TYPE,
                    approved_at_utc=NOW,
                ),
                activated_at_utc=NOW,
            ),
        )
        exec_repo.create_interactive_session(deleg_session)
        bounds = SSHDelegationBoundsV1(
            delegated_agent_type=WORKER_TYPE,
            delegated_task_id=worker.work_id,
            allow_typing=False,
            allow_commands=True,
            allow_workspace_transfer=False,
        )
        exec_repo.put_ssh_interaction(
            ActivationRecordV2.build(
                kind=ExecutionActivationKind.SSH_INTERACT,
                resource_id="sess-real-broker",
                resource_digest=ssh_interaction_resource_digest(
                    target_digest=deleg_session.target_digest, bounds=bounds
                ),
                generation=1,
                owner=user_owner,
                operation="fn:execution_control#plan_execution_ssh_interaction",
                holder=lead_holder,
                approval=ChangeApprovalRecordV1(
                    mode=ChangeApprovalMode.PERSON_APPROVAL,
                    approved_by=OWNER.person_id,
                    approved_at_utc=NOW,
                    access_request_id="req-f8-deleg",
                ),
                activated_at_utc=NOW,
                expires_at_utc=datetime.now(timezone.utc) + timedelta(hours=1),
            ),
            bounds=bounds,
        )
        broker = SSHSessionBroker(
            repository=exec_repo,
            authorization_guard=ExecutionAccessGuard(
                authorization_enabled=True,
                access=service,
                catalogs=CatalogSource(None),
            ),
            material_provider=SimpleNamespace(),  # type: ignore[arg-type]
            artifact_store=SimpleNamespace(),  # type: ignore[arg-type]
            team_id=TEAM,
            broker_id="broker-f8",
        )
        caller = SSHCallerContext(agent_type=WORKER_TYPE, task_id=worker.work_id, person_id=OWNER.person_id)

        # Hook spends g_team_ot for read_execution_ssh_session (CONNECT), then real broker.authorize_capability
        # runs against the exact same repository (uses_remaining == 0) and ALSO allows CONNECT while refusing TYPING.
        with task_work(worker.task_manager.current_task_id):
            set_agent_ref(worker)
            try:
                hook_dec = access_runtime.decide_call(
                    worker,
                    "read_execution_ssh_session",
                    {"session_id": "sess-real-broker"},
                    operation_id="tool_call:f8-broker-1",
                )
            finally:
                set_agent_ref(None)
        assert hook_dec is not None and hook_dec.allowed is True
        assert repo.get(g_team_ot.grant_id).uses_remaining == 0

        _enrolled_out, interaction_out = broker.authorize_capability(
            session_id="sess-real-broker",
            capability=SSHCapability.CONNECT,
            caller=caller,
        )
        assert interaction_out is not None
        with pytest.raises(ExecutionAuthorizationDenied):
            broker.authorize_capability(
                session_id="sess-real-broker",
                capability=SSHCapability.TYPING,
                caller=caller,
            )
    finally:
        set_agent_ref(None)
        drop_active_tool_calls()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        folder_access.forget_kept_answers()
        _data_folder_cache.clear()
        forget_task_context_keys()


# -- F9 (EA-4): observe_in_tool_decisions 'consumed' warning & mid-call AAR fn:knowledge block


def test_f9_observe_in_tool_decisions_logs_consumed_warning(caplog: pytest.LogCaptureFixture) -> None:
    """F9: observe_in_tool_decisions warns with outcome=consumed when an in-tool decision spends a grant the hook did not."""

    from custom_messages.contracts.access_v2 import AccessDecisionV1
    from ua_kernel.ports.turn_context import ActiveToolCall

    active = ActiveToolCall(
        task_id="task-1",
        identity_key=("team-1",),
        operation_id="tool_call:op-f9",
        call_key="use:f9",
        function_name="shell",
        hook_consumed_grant_ids=frozenset({"grant-hook-1"}),
    )
    in_tool_decision = AccessDecisionV1(
        allowed=True,
        tool_id="code:unconfined",
        operation="code:unconfined#run",
        level=AccessLevel.FULL,
        reason="allowed",
        consumed_grant_ids=("grant-unplanned-2",),
    )
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        access_runtime.observe_in_tool_decisions(active=active, decisions=(in_tool_decision,))
    assert "event=unplanned_in_tool_decision" in caplog.text
    assert "outcome=consumed" in caplog.text
    assert "call_spent=grant-hook-1" in caplog.text
    assert "consumed=grant-unplanned-2" in caplog.text


def test_f9_e2e_aar_mid_call_knowledge_block_refuses_lesson_and_logs_unplanned(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F9: A mid-call fn:knowledge block after the hook spends one-time grants refuses save_review_lesson (line 83) and logs unplanned_in_tool_decision."""

    from access_control import decisions as decisions_mod
    from access_control.standard_grants import standard_grants as real_standard_grants
    from custom_agents import after_action_report_knowledge as aar_know_mod

    monkeypatch.setattr(
        decisions_mod,
        "standard_grants",
        lambda team_id: [
            g for g in real_standard_grants(team_id) if g.subject.id != f"{team_id}/team_lead"
        ],
    )
    review = AfterActionReportReviewRecord(
        review_id="rev-f9-midblock",
        report_id="rep-f9-midblock",
        task_id="task-source-f9",
        owner_agent_id=f"agent-{LEAD_TYPE}-task-1",
        owner_agent_name=LEAD_TYPE,
        team_id=TEAM,
        person_id=OWNER.person_id,
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        summary="After-action review summary for mid-call block test",
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
    )
    lead = env.make_agent(
        agent_type=LEAD_TYPE,
        lead=True,
        reviews={review.review_id: review},
        with_knowledge=True,
    )
    g_conv = env.grant_tool(lead, "fn:conversations", level=AccessLevel.WRITE)
    g_know = env.grant_tool(lead, "fn:knowledge", level=AccessLevel.WRITE)

    real_decide = aar_know_mod.decide_call
    blocked_once = {"done": False}

    def _decide_with_mid_call_block(agent: Any, function: str, arguments: Any, **kwargs: Any) -> Any:
        if function == "knowledge_write" and not blocked_once["done"]:
            blocked_once["done"] = True
            env.block_target(lead, kind=TargetKind.TOOL, target_id="fn:knowledge", level=AccessLevel.WRITE)
        return real_decide(agent, function, arguments, **kwargs)

    monkeypatch.setattr(aar_know_mod, "decide_call", _decide_with_mid_call_block)

    aar_args = {
        "review_id": review.review_id,
        "status": "saved_to_knowledge",
        "decision_summary": "Keep release lesson",
        "knowledge_page": "team/mid-block-lesson",
        "knowledge_title": "Mid Block Lesson",
        "knowledge_body": "Must not be saved once fn:knowledge is blocked mid-call.",
    }
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, steps = _run_strands_agent(
            lead,
            [resolve_after_action_report_review],
            [[("resolve_after_action_report_review", "aar-mid-block", aar_args)]],
        )
    assert blocked_once["done"] is True
    payload = json.loads(_result_text(steps[0]["aar-mid-block"]))
    assert payload.get("status") == "access_denied" or "fn:knowledge" in json.dumps(payload)
    assert env.repo.get(g_conv.grant_id).uses_remaining == 0
    assert env.repo.get(g_know.grant_id).uses_remaining == 0
    assert "event=unplanned_in_tool_decision" in caplog.text
    assert "outcome=refused" in caplog.text


@pytest.mark.asyncio
async def test_f2_e2e_strands_ssh_tools_through_real_broker_http_spend_one_time_grant_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 end-to-end: Strands Agent + AccessDecisionHook + real broker_execution_ssh HTTP + real BrokerAccessGate."""

    from aiohttp.test_utils import TestServer

    from access_catalog.catalog import CatalogSource
    from access_control.caller_tokens import CALLER_MANAGER, derive_caller_token
    from custom_tools import broker_web_requests
    from custom_tools.runtime_context import task_work
    from custom_tools.secure_cli_tool import trusted_broker_context
    from secure_tool_broker import service as broker_service_mod
    from secure_tool_broker.access_gate import BrokerAccessGate
    from secure_tool_broker.service import SecureToolBrokerService

    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()
    _data_folder_cache.clear()
    drop_active_tool_calls()
    cedar: CedarAccessClient | None = None
    broker_cedar: CedarAccessClient | None = None
    server: TestServer | None = None
    try:
        instance, repo, cedar, service, exec_repo, lead, worker = _make_exec_env(tmp_path)
        worker.task_manager.get_task_info("task-exec").meta.gateway_context.canonical_user_id = OWNER.person_id
        owner_scope = OwnerScopeV1(
            scope_kind=OwnerScopeKind.USER, owner_id=OWNER.person_id, team_id=TEAM
        )
        target = SSHConnectionTargetV1(
            host="ops.internal",
            port=22,
            username="automation",
            host_key_algorithm="ssh-ed25519",
            host_key_fingerprint=host_key_fingerprint(),
            credential_binding_id="ssh_binding_primary",
        )
        holder = AccessHolderV1(
            agent_id=lead.id,
            agent_type=LEAD_TYPE,
            person_id=OWNER.person_id,
            person_roles=OWNER.roles,
            task_id=lead.work_id,
        )
        connect_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_CONNECT,
            resource_id="sess-f2-http",
            resource_digest=target.calculate_digest(),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#create_execution_ssh_session",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.HELD_ACCESS,
                approved_by=LEAD_TYPE,
                approved_at_utc=NOW,
            ),
            activated_at_utc=NOW,
        )
        session = InteractiveSessionV1(
            session_id="sess-f2-http",
            owner=owner_scope,
            target=target,
            target_digest=target.calculate_digest(),
            status=InteractiveSessionStatus.OPEN,
            connect_activation=connect_act,
        )
        exec_repo.create_interactive_session(session)
        bounds = SSHDelegationBoundsV1(
            delegated_agent_type=WORKER_TYPE,
            delegated_task_id=lead.work_id,
            allow_commands=True,
            allow_typing=False,
            allow_workspace_transfer=True,
        )
        interact_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_INTERACT,
            resource_id="sess-f2-http",
            resource_digest=ssh_interaction_resource_digest(
                target_digest=session.target_digest, bounds=bounds
            ),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#plan_execution_ssh_interaction",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.PERSON_APPROVAL,
                approved_by=OWNER.person_id,
                approved_at_utc=NOW,
                access_request_id="req-f2-http",
            ),
            activated_at_utc=NOW,
            expires_at_utc=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        exec_repo.put_ssh_interaction(interact_act, bounds=bounds)

        # Lead holds task-bound write on fn:execution_control (needed by connect_activation).
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=lead.work_id,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )

        # Start a real SecureToolBrokerService with a real BrokerAccessGate sharing the store.
        broker_cedar = CedarAccessClient(binary=str(BINARY))
        broker_access = AccessService(
            store=repo, catalog=load_catalog(None), cedar=broker_cedar, team_id=TEAM
        )
        gate = BrokerAccessGate(
            catalogs=CatalogSource(None),
            verifier=verifier,
            team_id=TEAM,
            access=broker_access,
            links=repo,
        )
        root_token = "f2-e2e-broker-root"
        broker_svc = SecureToolBrokerService(
            token=root_token,
            access_gate=gate,
        )
        executed_actions: list[tuple[str, dict[str, Any]]] = []

        async def _fake_exec_ssh(_runtime: Any, validated: Any, _context: Any) -> dict[str, Any]:
            executed_actions.append((validated.action, dict(validated.params)))
            return {
                "status": "success",
                "content": {"status": "ok", "action": validated.action, "session_id": validated.params.get("session_id")},
            }

        monkeypatch.setattr(broker_service_mod, "execute_ssh_broker_action", _fake_exec_ssh)
        server = TestServer(broker_svc.build_app())
        await server.start_server()
        base_url = str(server.make_url("/")).rstrip("/")
        monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", base_url)
        monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", derive_caller_token(root_token, CALLER_MANAGER))

        def _give_worker_exec(uses: int) -> GrantV1:
            return grant_by_person(
                service,
                OWNER,
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                target=tool_target("fn:execution_control"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=worker.work_id,
                uses_remaining=uses,
                for_person_id=OWNER.person_id,
                created_at_utc=NOW,
            )

        async def _run_async(tools_list: list[Any], steps_spec: list[list[tuple[str, str, dict[str, Any]]]]):
            with task_work(worker.task_manager.current_task_id):
                set_agent_ref(worker)
                try:
                    agent = Agent(
                        model=_ScriptedModel(steps_spec),
                        tools=tools_list,
                        callback_handler=None,
                        hooks=[AccessDecisionHook(worker)],
                        tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
                    )
                    await agent.invoke_async("run")
                    return _step_results(agent)
                finally:
                    set_agent_ref(None)

        # 1. 1-use grant + open_execution_ssh_session -> spends once and succeeds over real HTTP.
        g_open = _give_worker_exec(1)
        steps_open = await _run_async(
            [exec_tools.open_execution_ssh_session],
            [[("open_execution_ssh_session", "f2-open-1", {"session_id": "sess-f2-http"})]],
        )
        assert steps_open[0]["f2-open-1"]["status"] == "success"
        assert json.loads(_result_text(steps_open[0]["f2-open-1"]))["action"] == "open_execution_ssh_session"
        assert repo.get(g_open.grant_id).uses_remaining == 0
        assert len([e for e in repo.events(TEAM, grant_id=g_open.grant_id) if e.kind == "grant_consumed"]) == 1

        # 2. 2-use grant + read_execution_ssh_session then run_execution_ssh_command -> 1 use per call.
        g_two = _give_worker_exec(2)
        steps_read = await _run_async(
            [exec_tools.read_execution_ssh_session],
            [[("read_execution_ssh_session", "f2-read-1", {"session_id": "sess-f2-http"})]],
        )
        assert steps_read[0]["f2-read-1"]["status"] == "success"
        assert repo.get(g_two.grant_id).uses_remaining == 1
        assert len([e for e in repo.events(TEAM, grant_id=g_two.grant_id) if e.kind == "grant_consumed"]) == 1

        steps_run = await _run_async(
            [exec_tools.run_execution_ssh_command],
            [[("run_execution_ssh_command", "f2-run-1", {"session_id": "sess-f2-http", "command": "echo hi"})]],
        )
        assert steps_run[0]["f2-run-1"]["status"] == "success"
        assert repo.get(g_two.grant_id).uses_remaining == 0
        assert len([e for e in repo.events(TEAM, grant_id=g_two.grant_id) if e.kind == "grant_consumed"]) == 2

        # 3. Exhausted grant -> next call is refused at the hook before hitting the broker.
        count_before_refused = len(executed_actions)
        steps_denied = await _run_async(
            [exec_tools.open_execution_ssh_session],
            [[("open_execution_ssh_session", "f2-denied-1", {"session_id": "sess-f2-http"})]],
        )
        assert steps_denied[0]["f2-denied-1"]["status"] == "error"
        assert "access_denied" in _result_text(steps_denied[0]["f2-denied-1"])
        assert len(executed_actions) == count_before_refused

        # 4. upload_execution_ssh_bundle with 1-use fn:execution_control + 1-use data/bundle -> spends each once and succeeds.
        bundle_dir = tmp_path / "data_f2_bundle"
        bundle_dir.mkdir()
        (bundle_dir / "deploy.sh").write_text("echo ok\n", encoding="utf-8")
        DataFolderRegistry(repo, TEAM).register(
            OWNER,
            name="f2bundle",
            path=str(bundle_dir),
            writable=False,
            reason="f2 test",
            protected=(),
            now=NOW,
        )
        g_up_exec = _give_worker_exec(1)
        g_up_folder = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
            target=folder_target("data/f2bundle"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=worker.work_id,
            uses_remaining=1,
            for_person_id=OWNER.person_id,
            created_at_utc=NOW,
        )
        steps_upload = await _run_async(
            [exec_tools.upload_execution_ssh_bundle],
            [
                [
                    (
                        "upload_execution_ssh_bundle",
                        "f2-upload-1",
                        {
                            "session_id": "sess-f2-http",
                            "paths_json": json.dumps([str(bundle_dir / "deploy.sh")]),
                            "remote_destination": "~/deploy",
                        },
                    )
                ]
            ],
        )
        assert steps_upload[0]["f2-upload-1"]["status"] == "success", _result_text(steps_upload[0]["f2-upload-1"])
        assert json.loads(_result_text(steps_upload[0]["f2-upload-1"]))["action"] == "upload_execution_ssh_bundle"
        assert repo.get(g_up_exec.grant_id).uses_remaining == 0
        assert repo.get(g_up_folder.grant_id).uses_remaining == 0
        assert len([e for e in repo.events(TEAM, grant_id=g_up_exec.grant_id) if e.kind == "grant_consumed"]) == 1
        assert len([e for e in repo.events(TEAM, grant_id=g_up_folder.grant_id) if e.kind == "grant_consumed"]) == 1

        # 5. Outside an active ToolCallScope, broker context builders omit call_operation_id;
        #    trusted_broker_context itself never attaches it.
        with task_work(worker.task_manager.current_task_id):
            set_agent_ref(worker)
            try:
                assert "call_operation_id" not in (trusted_broker_context() or {})
                assert "call_operation_id" not in broker_web_requests._task_context()
            finally:
                set_agent_ref(None)
    finally:
        if server is not None:
            await server.close()
        set_agent_ref(None)
        drop_active_tool_calls()
        if broker_cedar is not None:
            broker_cedar.close()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


def test_c02_held_access_job_and_ssh_refused_with_person_one_time_grant_unspent(tmp_path: Path) -> None:
    """C02/A2: held_access job activation and SSH session resting only on a person one-time grant refuse with nothing spent."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    drop_active_tool_calls()
    member = PersonPrincipal("user-2", TEAM, ("member",))
    cedar: CedarAccessClient | None = None
    try:
        instance, repo, cedar, service, exec_repo, lead, _worker = _make_exec_env(tmp_path, person=member)
        lead.task_manager.get_task_info("task-exec").meta.gateway_context.canonical_user_id = member.person_id
        set_agent_ref(lead)
        exec_service = ExecutionControlService(lead, config=instance.config)
        k8s_rev = exec_service.promote_revision(
            source="print('ok')\n",
            source_name="job.py",
            language="python",
            profile_id=kubernetes_profile().profile_id,
        )
        inactive_job = exec_service.create_job(
            name="member-inactive-job",
            revision_id=k8s_rev.revision_id,
            schedule=AutomationScheduleV1(
                schedule_kind=AutomationScheduleKind.ONE_SHOT,
                one_shot_at_utc=NOW + timedelta(hours=1),
            ),
            activate=False,
        )
        owner_scope = OwnerScopeV1(scope_kind=OwnerScopeKind.USER, owner_id=member.person_id, team_id=TEAM)
        target = SSHConnectionTargetV1(
            host="ops.internal",
            port=22,
            username="automation",
            host_key_algorithm="ssh-ed25519",
            host_key_fingerprint=host_key_fingerprint(),
            credential_binding_id="ssh_binding_member",
        )
        holder = AccessHolderV1(
            agent_id=lead.id,
            agent_type=LEAD_TYPE,
            person_id=member.person_id,
            person_roles=member.roles,
            task_id=lead.work_id,
        )
        connect_act = ActivationRecordV2.build(
            kind=ExecutionActivationKind.SSH_CONNECT,
            resource_id="sess-member-held",
            resource_digest=target.calculate_digest(),
            generation=1,
            owner=owner_scope,
            operation="fn:execution_control#create_execution_ssh_session",
            holder=holder,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.HELD_ACCESS,
                approved_by=LEAD_TYPE,
                approved_at_utc=NOW,
            ),
            activated_at_utc=NOW,
        )
        exec_repo.create_interactive_session(
            InteractiveSessionV1(
                session_id="sess-member-held",
                owner=owner_scope,
                target=target,
                target_digest=target.calculate_digest(),
                status=InteractiveSessionStatus.OPEN,
                connect_activation=connect_act,
            )
        )

        # 1. Lead holds lasting access, but MEMBER holds only a ONE_TIME grant on fn:execution_control.
        #    _PostConsumeStoreView projects the pending person one-time grant as spent, so
        #    ExecutionAccessGuard refuses before consumption and leaves MEMBER's grant unspent.
        g_lead_lasting = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            for_person_id=member.person_id,
            created_at_utc=NOW,
        )
        g_member_once = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.work_id,
            uses_remaining=1,
            created_at_utc=NOW,
        )
        _, steps_lasting_lead = _run_strands_agent(
            lead,
            [
                exec_tools.create_execution_job,
                exec_tools.set_execution_job_enabled,
                exec_tools.read_execution_ssh_session,
            ],
            [
                [
                    (
                        "create_execution_job",
                        "job-member-once",
                        {"name": "j-member", "revision_id": k8s_rev.revision_id, "activate": True},
                    )
                ],
                [
                    (
                        "set_execution_job_enabled",
                        "enable-member-once",
                        {"job_id": inactive_job.job_id, "enabled": True},
                    )
                ],
                [("read_execution_ssh_session", "ssh-member-once", {"session_id": "sess-member-held"})],
            ],
        )
        for idx, tool_use_id in (
            (0, "job-member-once"),
            (1, "enable-member-once"),
            (2, "ssh-member-once"),
        ):
            res = steps_lasting_lead[idx][tool_use_id]
            assert res["status"] == "error", res
            body = json.loads(_result_text(res))
            assert body.get("reason_code") == "access_denied", body
            assert "The person this task works for does not have" in body.get("reason", ""), body
        assert repo.get(g_member_once.grant_id).uses_remaining == 1
        assert [e for e in repo.events(TEAM, grant_id=g_member_once.grant_id) if e.kind == "grant_consumed"] == []

        # 1b (F6). Adding a SECOND concurrent person ONE_TIME grant on fn:execution_control
        #          still refuses SSH held_access (both via hook and ExecutionAccessGuard.held_access)
        #          with zero uses spent on either grant.
        g_member_once_2 = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.work_id,
            uses_remaining=1,
            created_at_utc=NOW + timedelta(seconds=1),
        )
        from access_control.execution_authorization import ExecutionAccessGuard

        direct_guard = ExecutionAccessGuard(
            authorization_enabled=True,
            access=service,
            catalogs=access_runtime.runtime_access(lead).catalogs,
        )
        direct_held = direct_guard.held_access(connect_act)
        assert not direct_held.allowed
        assert "The person this task works for does not have" in direct_held.reason
        _, steps_two_person_once = _run_strands_agent(
            lead,
            [exec_tools.read_execution_ssh_session],
            [
                [("read_execution_ssh_session", "ssh-two-once-1", {"session_id": "sess-member-held"})],
                [("read_execution_ssh_session", "ssh-two-once-2", {"session_id": "sess-member-held"})],
            ],
        )
        for idx, tool_use_id in ((0, "ssh-two-once-1"), (1, "ssh-two-once-2")):
            res = steps_two_person_once[idx][tool_use_id]
            assert res["status"] == "error", res
            body = json.loads(_result_text(res))
            assert body.get("reason_code") == "access_denied", body
            assert "The person this task works for does not have" in body.get("reason", ""), body
        assert repo.get(g_member_once.grant_id).uses_remaining == 1
        assert repo.get(g_member_once_2.grant_id).uses_remaining == 1
        repo.revoke(g_member_once_2.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)

        # 2. Both lead and MEMBER hold ONE_TIME grants: still refused before spending, leaving BOTH unspent.
        repo.revoke(g_lead_lasting.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
        g_lead_once = grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=lead.work_id,
            uses_remaining=1,
            for_person_id=member.person_id,
            created_at_utc=NOW,
        )
        _, steps_both_once = _run_strands_agent(
            lead,
            [exec_tools.create_execution_job, exec_tools.read_execution_ssh_session],
            [
                [
                    (
                        "create_execution_job",
                        "job-both-once",
                        {"name": "j-both", "revision_id": k8s_rev.revision_id, "activate": True},
                    )
                ],
                [("read_execution_ssh_session", "ssh-both-once", {"session_id": "sess-member-held"})],
            ],
        )
        assert steps_both_once[0]["job-both-once"]["status"] == "error"
        assert json.loads(_result_text(steps_both_once[0]["job-both-once"])).get("reason_code") == "access_denied"
        assert steps_both_once[1]["ssh-both-once"]["status"] == "error"
        assert json.loads(_result_text(steps_both_once[1]["ssh-both-once"])).get("reason_code") == "access_denied"
        assert repo.get(g_lead_once.grant_id).uses_remaining == 1
        assert repo.get(g_member_once.grant_id).uses_remaining == 1
        assert [e for e in repo.events(TEAM, grant_id=g_lead_once.grant_id) if e.kind == "grant_consumed"] == []
        assert [e for e in repo.events(TEAM, grant_id=g_member_once.grant_id) if e.kind == "grant_consumed"] == []
    finally:
        set_agent_ref(None)
        drop_active_tool_calls()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


def test_c03b_d15_person_one_time_share_through_hook_and_file_read(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """C03b/A1: D15 one-time person file share spends once at hook, stays valid in-tool on same op_id, refuses next call."""

    from access_control.folders import person_folder_id

    member = PersonPrincipal("user-2", TEAM, ("member",))
    owner_home = workspace_scope(env.layout.workspaces_dir, OWNER.person_id).home
    owner_home.mkdir(parents=True, exist_ok=True)
    member_home = workspace_scope(env.layout.workspaces_dir, member.person_id).home
    member_home.mkdir(parents=True, exist_ok=True)
    shared_file = owner_home / "shared_note.txt"
    shared_file.write_text("secret-d15-content", encoding="utf-8")

    agent = env.make_agent(person=member)
    # D15 share: OWNER shares one of OWNER's files with MEMBER for one use (no agent grant).
    share = grant_by_person(
        env.service,
        OWNER,
        team_id=TEAM,
        subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
        target=TargetRefV1(kind=TargetKind.FILE, id=f"{person_folder_id(OWNER.person_id)}/shared_note.txt"),
        level=AccessLevel.READ,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=agent.work_id,
        uses_remaining=1,
        created_at_utc=NOW,
    )

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        _, steps = _run_strands_agent(
            agent,
            [file_read],
            [
                [("file_read", "d15-read-1", {"path": str(shared_file)})],
                [("file_read", "d15-read-2", {"path": str(shared_file)})],
            ],
        )

    assert steps[0]["d15-read-1"]["status"] == "success", _result_text(steps[0]["d15-read-1"])
    assert "secret-d15-content" in _result_text(steps[0]["d15-read-1"])
    assert steps[1]["d15-read-2"]["status"] == "error", _result_text(steps[1]["d15-read-2"])
    assert steps[1]["d15-read-2"].get("reason_code") == "access_denied", steps[1]["d15-read-2"]
    assert env.repo.get(share.grant_id).uses_remaining == 0
    assert len([e for e in env.repo.events(TEAM, grant_id=share.grant_id) if e.kind == "grant_consumed"]) == 1
    assert "event=unplanned_in_tool_decision" not in caplog.text


def test_f5_person_one_time_folder_grant_bundled_at_hook_unspent_when_move_refused(env: _HookTestEnv) -> None:
    """F5/EA-01: a person-side one-time folder grant triggers hook bundling so a refused file_move spends nothing."""

    member = PersonPrincipal("user-2", TEAM, ("member",))
    workspace_scope(env.layout.workspaces_dir, member.person_id).home.mkdir(parents=True, exist_ok=True)
    agent = env.make_agent(person=member)
    worker = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{agent.named_agent_type}")
    person = SubjectRefV1(kind=SubjectKind.USER, id=member.person_id)

    for folder_id in ("data/inbox", "data/restricted"):
        grant_by_person(
            env.service,
            OWNER,
            team_id=TEAM,
            subject=worker,
            target=folder_target(folder_id),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=agent.work_id,
            for_person_id=member.person_id,
            created_at_utc=NOW,
        )
    person_once = grant_by_person(
        env.service,
        OWNER,
        team_id=TEAM,
        subject=person,
        target=folder_target("data/inbox"),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=agent.work_id,
        uses_remaining=1,
        created_at_utc=NOW,
    )

    src = env.data_dir / "bundle_src.txt"
    src.write_text("payload", encoding="utf-8")
    _, steps = _run_strands_agent(
        agent,
        [file_move],
        [
            [
                (
                    "file_move",
                    "mv-person-bundle",
                    {"source": str(src), "destination": str(env.restricted_dir / "dst.txt"), "keep_original": True},
                )
            ]
        ],
    )
    res = steps[0]["mv-person-bundle"]
    assert res["status"] == "error", res
    body = json.loads(_result_text(res))
    assert body.get("reason_code") == "access_denied", body
    assert "data/restricted" in body.get("reason", ""), body
    assert env.repo.get(person_once.grant_id).uses_remaining == 1
    assert [e for e in env.repo.events(TEAM, grant_id=person_once.grant_id) if e.kind == "grant_consumed"] == []


def test_web_research_and_tool_setup_extra_operation_checks_and_parity(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backing broker predictions for fn:web_research / fn:tool_setup, C03 path-prefixed Crawl4AI, and C04 parity."""

    from access_catalog.http_routes import classify_http_request
    from custom_tools import exa_tools, tool_setup_check, web_research_artifact_tools, web_service_tools
    from custom_tools.providers.tool_setup import set_up_tools

    catalog = env.service.catalog
    lead = env.make_agent(agent_type=LEAD_TYPE, lead=True, task_id="task-lead")
    worker = env.make_agent(agent_type=WORKER_TYPE, lead=False, task_id="task-worker")

    # 1. Valid calls predict exact broker_claimable backing checks.
    from config_loader import Config

    monkeypatch.setattr("config_loader._config", Config({}))
    monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)
    expected_valid = [
        ("exa_search", {"query": "strands agents", "num_results": 5}, worker, "http:exa", "route:search", AccessLevel.READ),
        ("exa_get_contents", {"urls": ["https://example.com"]}, worker, "http:exa", "route:contents", AccessLevel.READ),
        ("brave_web_search_artifact", {"query": "strands agents"}, worker, "http:brave-search", "get", AccessLevel.READ),
        ("brave_llm_context_artifact", {"query": "strands agents"}, worker, "http:brave-search", "get", AccessLevel.READ),
        ("capture_web_screenshot", {"url": "https://example.com"}, worker, "http:crawl4ai", "route:crawl", AccessLevel.READ),
        ("set_up_tools", {"tool_ids": ["cli:github"], "level": "read"}, lead, "procedure:tool_setup", "status", AccessLevel.READ),
    ]
    for fn_name, args, agent, exp_tool, exp_op, exp_level in expected_valid:
        checks = extra_operation_checks(
            catalog,
            fn_name,
            args,
            agent=agent,
            person_id=OWNER.person_id,
            context_id=agent.work_id,
            task_id=agent.task_manager.current_task_id,
        )
        assert len(checks) == 1, fn_name
        check = checks[0]
        assert check.hand_on_for_task is True
        assert check.broker_claimable is True
        assert check.resolution.tool_id == exp_tool
        assert check.resolution.operation == exp_op
        assert check.resolution.level is exp_level

    # 2. C03: Path-prefixed CRAWL4AI_BASE_URL matches the broker's full-URL classification (post / WRITE).
    monkeypatch.setenv("CRAWL4AI_BASE_URL", "http://crawl4ai:11235/api")
    prefixed_checks = extra_operation_checks(
        catalog,
        "capture_web_screenshot",
        {"url": "https://example.com"},
        agent=worker,
        person_id=OWNER.person_id,
        context_id=worker.work_id,
        task_id=worker.task_manager.current_task_id,
    )
    assert len(prefixed_checks) == 1
    broker_resolution = classify_http_request(
        catalog.tools["http:crawl4ai"], "POST", "http://crawl4ai:11235/api/crawl"
    )
    assert prefixed_checks[0].resolution == broker_resolution
    assert prefixed_checks[0].resolution.operation == "post"
    assert prefixed_checks[0].resolution.level is AccessLevel.WRITE
    assert prefixed_checks[0].broker_claimable is True

    # Malformed CRAWL4AI_BASE_URL fails before send_web_request -> planner skips backing check.
    monkeypatch.setenv("CRAWL4AI_BASE_URL", "not-a-valid-url")
    assert (
        extra_operation_checks(
            catalog,
            "capture_web_screenshot",
            {"url": "https://example.com"},
            agent=worker,
            person_id=OWNER.person_id,
            context_id=worker.work_id,
            task_id=worker.task_manager.current_task_id,
        )
        == ()
    )
    monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)

    # 3. C04: Planner/tool parity on invalid inputs — neither plans a broker check nor calls the broker.
    def _forbid_broker(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Broker must not be called for invalid input.")

    monkeypatch.setattr(exa_tools, "send_web_request", _forbid_broker)
    monkeypatch.setattr(web_research_artifact_tools, "send_web_request", _forbid_broker)
    monkeypatch.setattr(web_service_tools, "send_web_request", _forbid_broker)
    monkeypatch.setattr(tool_setup_check, "_broker_status", _forbid_broker)

    # Artifact tools write failure manifests locally, so run them with authorization disabled on the test agent.
    open_worker = env.make_agent(agent_type=WORKER_TYPE, lead=False, task_id="task-parity")
    open_worker.authorization_config = {"enabled": False}
    set_agent_ref(open_worker)

    for invalid_args in (
        {"query": "   "},
        {"query": "ok", "num_results": 0},
        {"query": "ok", "num_results": 101},
    ):
        assert extra_operation_checks(catalog, "exa_search", invalid_args, agent=worker) == ()
        result = exa_tools.exa_search(**invalid_args)
        assert result["status"] == "error"

    for invalid_args in ({"urls": []}, {"urls": ["   "]}):
        assert extra_operation_checks(catalog, "exa_get_contents", invalid_args, agent=worker) == ()
        result = exa_tools.exa_get_contents(**invalid_args)
        assert result["status"] == "error"

    for invalid_args in ({"query": "  "}, {"query": "ok", "safesearch": "bogus"}):
        assert extra_operation_checks(catalog, "brave_web_search_artifact", invalid_args, agent=worker) == ()
        result = web_research_artifact_tools.brave_web_search_artifact(**invalid_args)
        assert result["status"] == "error"

    for invalid_args in ({"query": ""}, {"query": "ok", "context_threshold_mode": "bogus"}):
        assert extra_operation_checks(catalog, "brave_llm_context_artifact", invalid_args, agent=worker) == ()
        result = web_research_artifact_tools.brave_llm_context_artifact(**invalid_args)
        assert result["status"] == "error"

    for invalid_args in (
        {"url": "ftp://example.com"},
        {"url": "https://user:pass@example.com"},
        {"url": "https://example.com", "width_px": 0},
        {"url": "https://example.com", "height_px": 4001},
        {"url": "https://example.com", "width_px": True},
        {"url": "https://example.com", "wait_seconds": -1.0},
        {"url": "https://example.com", "wait_seconds": 61.0},
        {"url": "https://example.com", "wait_seconds": True},
        {"url": "https://example.com", "wait_for_images": "yes"},
    ):
        assert extra_operation_checks(catalog, "capture_web_screenshot", invalid_args, agent=worker) == ()
        result = web_service_tools.capture_web_screenshot(**invalid_args)
        assert result["status"] == "error"

    # set_up_tools parity across role, identity, level, empty, and >12 tools.
    fake_ctx = SimpleNamespace(tool_use={"toolUseId": "tu-parity-1"})
    too_many_tools = [f"cli:tool-{idx}" for idx in range(13)]
    for agent, person_id, task_id, invalid_args in (
        (worker, OWNER.person_id, worker.task_manager.current_task_id, {"tool_ids": ["cli:github"]}),
        (lead, None, lead.task_manager.current_task_id, {"tool_ids": ["cli:github"]}),
        (lead, OWNER.person_id, None, {"tool_ids": ["cli:github"]}),
        (lead, OWNER.person_id, lead.task_manager.current_task_id, {"tool_ids": ["cli:github"], "level": "admin"}),
        (lead, OWNER.person_id, lead.task_manager.current_task_id, {"tool_ids": []}),
        (lead, OWNER.person_id, lead.task_manager.current_task_id, {"tool_ids": too_many_tools}),
    ):
        assert (
            extra_operation_checks(
                catalog,
                "set_up_tools",
                invalid_args,
                agent=agent,
                person_id=person_id,
                context_id=agent.work_id,
                task_id=task_id,
            )
            == ()
        )
        if person_id is not None and task_id is not None:
            set_agent_ref(agent)
            payload = json.loads(set_up_tools(tool_context=fake_ctx, **invalid_args))
            assert payload["status"] == "refused"


def test_blocked_backing_broker_tool_refuses_in_hook_upfront(env: _HookTestEnv) -> None:
    """C02: blocking procedure:tool_setup or http:* refuses set_up_tools / web research upfront in the hook."""

    lead = env.make_agent(agent_type=LEAD_TYPE, lead=True, task_id="task-lead-blk")
    worker = env.make_agent(agent_type=WORKER_TYPE, lead=False, task_id="task-worker-blk")

    env.block_target(lead, kind=TargetKind.TOOL, target_id="procedure:tool_setup", level=AccessLevel.READ)
    decision = access_runtime.decide_call(
        lead,
        "set_up_tools",
        {"tool_ids": ["cli:github"], "level": "read"},
        operation_id="tool_call:lead-blocked-setup",
    )
    assert decision is not None and not decision.allowed
    assert decision.tool_id == "procedure:tool_setup"

    for fn_name, args, backing_tool in (
        ("exa_search", {"query": "test"}, "http:exa"),
        ("exa_get_contents", {"urls": ["https://example.com"]}, "http:exa"),
        ("brave_web_search_artifact", {"query": "test"}, "http:brave-search"),
        ("brave_llm_context_artifact", {"query": "test"}, "http:brave-search"),
        ("capture_web_screenshot", {"url": "https://example.com"}, "http:crawl4ai"),
    ):
        env.block_target(worker, kind=TargetKind.TOOL, target_id=backing_tool, level=AccessLevel.READ)
        res = access_runtime.decide_call(
            worker,
            fn_name,
            args,
            operation_id=f"tool_call:blk-{fn_name}",
        )
        assert res is not None and not res.allowed
        assert res.tool_id == backing_tool


def test_attach_active_call_operation_id_for_ssh_web_and_tool_setup_only(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active tool-call frame attaches call_operation_id to SSH, web, and tool_setup requests, never trusted_broker_context."""

    from custom_tools import broker_execution_ssh, broker_web_requests, tool_setup_check
    from custom_tools.runtime_context import (
        begin_active_tool_call,
        end_active_tool_call,
        task_work,
    )
    from custom_tools.secure_cli_tool import trusted_broker_context
    from ua_kernel.ports.turn_context import ActiveToolCall

    lead = env.make_agent(agent_type=LEAD_TYPE, lead=True, task_id="task-ctx-1")
    # Set canonical_user_id on gateway_context so trusted_broker_context(allow_system_work=False) succeeds.
    lead.task_manager.get_task_info("task-ctx-1").meta.gateway_context.canonical_user_id = OWNER.person_id
    access = access_runtime.runtime_access(lead)
    principal, person, task_id = access_runtime.task_access(lead, access)
    identity_key = access_runtime.tool_call_identity_key(
        team_id=access.team_id,
        principal=principal,
        person=person,
    )
    captured_bodies: list[dict[str, Any]] = []

    class _FakeResponse:
        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"status": "success", "content": {"tools": []}}).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResponse:
        del timeout
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse()

    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", "http://127.0.0.1:9999")
    monkeypatch.setattr(tool_setup_check, "urlopen", _fake_urlopen)

    with task_work(task_id):
        set_agent_ref(lead)
        # Outside active tool call -> no call_operation_id anywhere.
        assert "call_operation_id" not in (trusted_broker_context(allow_system_work=True) or {})
        assert "call_operation_id" not in broker_execution_ssh._trusted_context()
        assert "call_operation_id" not in broker_web_requests._task_context()
        tool_setup_check._broker_status(["cli:github"])
        assert "call_operation_id" not in captured_bodies[-1]["context"]

        # Inside active tool call -> SSH, web, and tool_setup attach it; trusted_broker_context does not.
        op_id = "tool_call:ctx-attach-1"
        begin_active_tool_call(
            ActiveToolCall(
                task_id=task_id,
                identity_key=identity_key,
                operation_id=op_id,
                call_key="use:ctx-1",
                function_name="exa_search",
            )
        )
        try:
            assert "call_operation_id" not in (trusted_broker_context(allow_system_work=True) or {})
            assert broker_execution_ssh._trusted_context()["call_operation_id"] == op_id
            assert broker_web_requests._task_context()["call_operation_id"] == op_id
            tool_setup_check._broker_status(["cli:github"])
            assert captured_bodies[-1]["context"]["call_operation_id"] == op_id
        finally:
            end_active_tool_call("use:ctx-1")


def _stream_tool_sync(tool_obj: Any, tool_use_id: str, raw_input: dict[str, Any], *, tool_context: Any = None) -> Any:
    """Invoke a Strands DecoratedFunctionTool via ``stream`` (running Pydantic ``validate_input``)."""

    async def _collect() -> Any:
        last_result: Any = None
        kwargs: dict[str, Any] = {}
        if tool_context is not None:
            kwargs["_tool_context"] = tool_context
        async for event in tool_obj.stream(
            {"toolUseId": tool_use_id, "name": tool_obj.tool_name, "input": raw_input},
            {},
            **kwargs,
        ):
            result = getattr(event, "tool_result", None)
            if result is not None:
                last_result = result
        return last_result

    return asyncio.run(_collect())


def _fake_png_bytes(width: int, height: int) -> bytes:
    """Minimal PNG header bytes accepted by ``web_service_tools._png_dimensions``."""

    import struct

    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"


def _make_linked_account(
    store: AccessRepository,
    catalog: Any,
    *,
    link_id: str,
    tool_id: str,
    owner_kind: str = "team",
    owner_id: str = TEAM,
) -> Any:
    from custom_messages.contracts.access_v2 import AccountLinkV1, LinkOwnerKind, LinkPurpose
    from secure_tool_broker.credential_catalog import CatalogCredential
    from secure_tool_broker.credential_catalog_store import (
        CredentialCatalogStore,
        resolve_catalog_db_path,
    )
    from ua_kernel.credential_scopes import CredentialOwnerScope

    credential_key = f"key_{link_id}"
    scope = (
        CredentialOwnerScope.team(owner_id)
        if LinkOwnerKind(owner_kind) is LinkOwnerKind.TEAM
        else CredentialOwnerScope.user(owner_id)
    )
    CredentialCatalogStore(resolve_catalog_db_path()).put_credential(
        scope,
        credential_key,
        CatalogCredential(display_name=credential_key, purpose="test link").model_dump(
            mode="json", exclude_none=True
        ),
    )
    return store.create_link(
        AccountLinkV1(
            link_id=link_id,
            team_id=TEAM,
            tool_id=tool_id,
            owner_kind=LinkOwnerKind(owner_kind),
            owner_id=owner_id,
            purpose=LinkPurpose.ACCOUNT,
            credential_key=credential_key,
            injections=catalog.tools[tool_id].credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
        )
    )


def _grant_use_rows(repo: AccessRepository, grant_id: str) -> list[dict[str, Any]]:
    with repo._connect() as conn:
        rows = conn.execute(
            "SELECT operation_id, tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id = ?",
            (grant_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _consumed_event_count(repo: AccessRepository, grant_id: str) -> int:
    return sum(1 for event in repo.events(TEAM, grant_id=grant_id) if event.kind == "grant_consumed")


def test_web_research_and_tool_setup_strands_coercion_and_recorded_url_parity(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C08 + C09: Planner uses Strands validate_input and predicts the exact catalog resolution of the URL each tool sends."""

    import base64

    from access_catalog.catalog import UNLISTED_WEB_TOOL
    from config_loader import Config
    from custom_tools import exa_tools, tool_setup_check, web_research_artifact_tools, web_service_tools
    from custom_tools.broker_web_requests import BrokerWebResponse
    from custom_tools.providers.tool_setup import set_up_tools
    from custom_tools.runtime_context import task_work
    from runtime_settings.services import WebServicesSettings, web_service_urls

    catalog = env.service.catalog
    open_worker = env.make_agent(agent_type=WORKER_TYPE, lead=False, task_id="task-url-worker")
    open_worker.authorization_config = {"enabled": False}
    open_lead = env.make_agent(agent_type=LEAD_TYPE, lead=True, task_id="task-url-lead")
    open_lead.authorization_config = {"enabled": False}
    open_lead.task_manager.get_task_info("task-url-lead").meta.gateway_context.canonical_user_id = OWNER.person_id

    recorded_web: list[tuple[str, str]] = []
    recorded_setup: list[dict[str, Any]] = []

    def _recording_send_web_request(method: str, url: str, **_kwargs: Any) -> BrokerWebResponse:
        recorded_web.append((method, url))
        if "/crawl" in url:
            shot = base64.b64encode(_fake_png_bytes(800, 600)).decode("ascii")
            body = {"success": True, "results": [{"success": True, "url": "https://example.com", "screenshot": shot}]}
        else:
            body = {"results": [], "web": {"results": []}, "sources": {}, "grounding": {}}
        return BrokerWebResponse(http_status=200, content_type="application/json", json=body, text=json.dumps(body))

    class _FakeSetupResp:
        def __enter__(self) -> "_FakeSetupResp":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"status": "success", "content": {"tools": []}}).encode("utf-8")

    def _recording_urlopen(req: Any, timeout: float = 0.0) -> _FakeSetupResp:
        del timeout
        recorded_setup.append(json.loads(req.data.decode("utf-8")))
        return _FakeSetupResp()

    monkeypatch.setattr(exa_tools, "send_web_request", _recording_send_web_request)
    monkeypatch.setattr(web_research_artifact_tools, "send_web_request", _recording_send_web_request)
    monkeypatch.setattr(web_service_tools, "send_web_request", _recording_send_web_request)
    monkeypatch.setattr(tool_setup_check, "urlopen", _recording_urlopen)
    web_services_cfg: dict[str, Any] = {}
    monkeypatch.setattr("config_loader._config", Config({"web_services": web_services_cfg}))
    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", "http://127.0.0.1:9999")
    monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)
    broker_catalog = load_catalog(
        None, service_urls=web_service_urls(WebServicesSettings.model_validate(web_services_cfg))
    )

    # 1. Valid calls (including C08 string-coerced numbers/booleans): recorded broker request matches planner resolution.
    web_cases: list[tuple[Any, str, dict[str, Any]]] = [
        (exa_tools.exa_search, "http:exa", {"query": "strands", "num_results": 5}),
        (exa_tools.exa_search, "http:exa", {"query": "strands", "num_results": "5"}),
        (exa_tools.exa_get_contents, "http:exa", {"urls": ["https://example.com"]}),
        (web_research_artifact_tools.brave_web_search_artifact, "http:brave-search", {"query": "strands", "count": "5", "include_raw_response": "false"}),
        (web_research_artifact_tools.brave_llm_context_artifact, "http:brave-search", {"query": "strands", "count": "5", "enable_source_metadata": "false"}),
        (web_service_tools.capture_web_screenshot, "http:crawl4ai", {"url": "https://example.com", "width_px": 800, "height_px": 600}),
        (web_service_tools.capture_web_screenshot, "http:crawl4ai", {"url": "https://example.com", "width_px": "800", "height_px": "600", "wait_seconds": "1.5", "wait_for_images": "true"}),
        (web_service_tools.capture_web_screenshot, "http:crawl4ai", {"url": "https://example.com", "width_px": "800", "height_px": "600", "wait_for_images": "false"}),
    ]
    with task_work(open_worker.task_manager.current_task_id):
        set_agent_ref(open_worker)
        try:
            for idx, (tool_obj, backing_tool_id, raw_args) in enumerate(web_cases):
                recorded_web.clear()
                checks = extra_operation_checks(
                    catalog,
                    tool_obj.tool_name,
                    raw_args,
                    agent=open_worker,
                    person_id=OWNER.person_id,
                    context_id=open_worker.work_id,
                    task_id=open_worker.task_manager.current_task_id,
                    selected_tool=tool_obj,
                )
                assert len(checks) == 1, (tool_obj.tool_name, raw_args)
                _stream_tool_sync(tool_obj, f"tu-valid-{idx}", raw_args)
                assert len(recorded_web) == 1, (tool_obj.tool_name, raw_args)
                method, url = recorded_web[0]
                recorded_res = broker_catalog.resolve_http(method, url)
                assert recorded_res.tool_id == backing_tool_id, (tool_obj.tool_name, raw_args, method, url, recorded_res)
                assert checks[0].resolution.tool_id == recorded_res.tool_id
                assert checks[0].resolution.operation == recorded_res.operation
                assert checks[0].resolution == recorded_res, (tool_obj.tool_name, raw_args, method, url)

            # Config-provided Crawl4AI URL (with trailing slash): broker's WebServicesSettings/web_service_urls
            # and the agent/planner's configured_crawl4ai_base_url normalize to the same http:crawl4ai resolution.
            configured_web_services = {"crawl4ai": {"base_url": "http://crawl4ai.internal:11235/v1/"}}
            monkeypatch.setattr("config_loader._config", Config({"web_services": configured_web_services}))
            configured_broker_catalog = load_catalog(
                None,
                service_urls=web_service_urls(WebServicesSettings.model_validate(configured_web_services)),
            )
            recorded_web.clear()
            configured_args = {"url": "https://example.com", "width_px": "800", "height_px": "600"}
            configured_checks = extra_operation_checks(
                catalog,
                "capture_web_screenshot",
                configured_args,
                agent=open_worker,
                person_id=OWNER.person_id,
                context_id=open_worker.work_id,
                task_id=open_worker.task_manager.current_task_id,
                selected_tool=web_service_tools.capture_web_screenshot,
            )
            _stream_tool_sync(web_service_tools.capture_web_screenshot, "tu-crawl-cfg", configured_args)
            assert len(configured_checks) == 1 and len(recorded_web) == 1
            assert recorded_web[0] == ("POST", "http://crawl4ai.internal:11235/v1/crawl")
            configured_res = configured_broker_catalog.resolve_http(*recorded_web[0])
            assert configured_res.tool_id == "http:crawl4ai" and configured_res.operation == "post"
            assert configured_checks[0].resolution == configured_res

            # Path-prefixed CRAWL4AI_BASE_URL env override: broker's web_service_urls matches planner resolution.
            monkeypatch.setattr("config_loader._config", Config({"web_services": web_services_cfg}))
            monkeypatch.setenv("CRAWL4AI_BASE_URL", "http://crawl4ai:11235/api")
            prefixed_broker_catalog = load_catalog(
                None,
                service_urls=web_service_urls(WebServicesSettings.model_validate(web_services_cfg)),
            )
            recorded_web.clear()
            prefixed_args = {"url": "https://example.com", "width_px": "800", "height_px": "600"}
            prefixed_checks = extra_operation_checks(
                catalog,
                "capture_web_screenshot",
                prefixed_args,
                agent=open_worker,
                person_id=OWNER.person_id,
                context_id=open_worker.work_id,
                task_id=open_worker.task_manager.current_task_id,
                selected_tool=web_service_tools.capture_web_screenshot,
            )
            _stream_tool_sync(web_service_tools.capture_web_screenshot, "tu-crawl-prefix", prefixed_args)
            assert len(prefixed_checks) == 1 and len(recorded_web) == 1
            assert recorded_web[0] == ("POST", "http://crawl4ai:11235/api/crawl")
            prefixed_res = prefixed_broker_catalog.resolve_http(*recorded_web[0])
            assert prefixed_res.tool_id == "http:crawl4ai" and prefixed_res.operation == "post"
            assert prefixed_checks[0].resolution == prefixed_res

            # F6: When the agent and broker disagree on Crawl4AI's address, resolve_http detects the mismatch.
            mismatched_broker_catalog = load_catalog(
                None,
                service_urls=web_service_urls(
                    WebServicesSettings.model_validate({"crawl4ai": {"base_url": "http://other-crawl4ai:11235"}}),
                    env={},
                ),
            )
            mismatched_res = mismatched_broker_catalog.resolve_http(*recorded_web[0])
            assert mismatched_res.tool_id == UNLISTED_WEB_TOOL
            assert prefixed_checks[0].resolution.tool_id != mismatched_res.tool_id
            monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)
        finally:
            set_agent_ref(None)

    # Valid set_up_tools call: recorded broker action matches planner resolution.
    with task_work(open_lead.task_manager.current_task_id):
        set_agent_ref(open_lead)
        try:
            recorded_setup.clear()
            setup_args = {"tool_ids": ["http:exa"], "level": "read"}
            setup_checks = extra_operation_checks(
                catalog,
                "set_up_tools",
                setup_args,
                agent=open_lead,
                person_id=OWNER.person_id,
                context_id=open_lead.work_id,
                task_id=open_lead.task_manager.current_task_id,
                selected_tool=set_up_tools,
            )
            assert len(setup_checks) == 1
            fake_ctx = SimpleNamespace(tool_use={"toolUseId": "tu-setup-valid"})
            _stream_tool_sync(set_up_tools, "tu-setup-valid", setup_args, tool_context=fake_ctx)
            assert len(recorded_setup) == 1
            body = recorded_setup[0]
            assert setup_checks[0].resolution == catalog.resolve_broker_action(
                body["provider"], body["action"], body["params"]
            )
        finally:
            set_agent_ref(None)

    # 2. C08 Pydantic-rejected calls (fractional ints, bad literals, bad bools, non-list tool_ids):
    #    planner returns () AND tool.stream fails validation without calling the broker.
    rejected_cases: list[tuple[Any, Any, dict[str, Any]]] = [
        (exa_tools.exa_search, open_worker, {"query": "strands", "num_results": 5.5}),
        (exa_tools.exa_search, open_worker, {"query": "strands", "type": "invalid"}),
        (web_research_artifact_tools.brave_web_search_artifact, open_worker, {"query": "strands", "count": 5.5}),
        (web_service_tools.capture_web_screenshot, open_worker, {"url": "https://example.com", "width_px": 800.5}),
        (web_service_tools.capture_web_screenshot, open_worker, {"url": "https://example.com", "wait_for_images": "bogus"}),
        (set_up_tools, open_lead, {"tool_ids": "http:exa"}),
        (set_up_tools, open_lead, {}),
    ]
    for idx, (tool_obj, agent, bad_args) in enumerate(rejected_cases):
        recorded_web.clear()
        recorded_setup.clear()
        assert (
            extra_operation_checks(
                catalog,
                tool_obj.tool_name,
                bad_args,
                agent=agent,
                person_id=OWNER.person_id,
                context_id=agent.work_id,
                task_id=agent.task_manager.current_task_id,
                selected_tool=tool_obj,
            )
            == ()
        ), (tool_obj.tool_name, bad_args)
        with task_work(agent.task_manager.current_task_id):
            set_agent_ref(agent)
            try:
                fake_ctx = SimpleNamespace(tool_use={"toolUseId": f"tu-bad-{idx}"}) if tool_obj is set_up_tools else None
                res = _stream_tool_sync(tool_obj, f"tu-bad-{idx}", bad_args, tool_context=fake_ctx)
            finally:
                set_agent_ref(None)
        assert res["status"] == "error", (tool_obj.tool_name, bad_args, res)
        assert recorded_web == [] and recorded_setup == [], (tool_obj.tool_name, bad_args)


@pytest.mark.asyncio
async def test_e2e_strands_web_research_through_real_broker_http_spend_one_time_grant_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1 + C01 + C08: All five fn:web_research tools spend a 2-use grant once across hook and real HTTP broker, and zero on refusal."""

    import base64

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from access_catalog.catalog import CatalogSource
    from access_control.caller_tokens import CALLER_MANAGER, derive_caller_token
    from access_control.standard_grants import standard_grants as real_standard_grants
    from ua_kernel.agent_constants import INTERNET_SET
    from custom_tools import exa_tools, web_research_artifact_tools, web_service_tools
    from custom_tools.runtime_context import task_work
    from secure_tool_broker import service as broker_service_mod
    from secure_tool_broker.access_gate import BrokerAccessGate
    from secure_tool_broker.service import SecureToolBrokerService
    from secure_tools.providers import ToolResult

    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()
    _data_folder_cache.clear()
    drop_active_tool_calls()
    from config_loader import Config

    monkeypatch.setattr("config_loader._config", Config({}))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)
    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id == INTERNET_SET)
        ],
    )

    cedar: CedarAccessClient | None = None
    broker_cedar: CedarAccessClient | None = None
    server: TestServer | None = None
    try:
        instance = tmp_path / "instance"
        (instance / "workspaces" / "team").mkdir(parents=True)
        (instance / "workspaces" / "agents").mkdir(parents=True)
        (instance / "workspaces" / "users" / OWNER.person_id).mkdir(parents=True)
        storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
        repo = AccessRepository(storage)
        catalog = load_catalog(None)
        cedar = CedarAccessClient(binary=str(BINARY))
        service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEAM)

        for link_id, tool_id in (
            ("link_exa", "http:exa"),
            ("link_brave", "http:brave-search"),
            ("link_crawl4ai", "http:crawl4ai"),
        ):
            _make_linked_account(repo, catalog, link_id=link_id, tool_id=tool_id, owner_kind="team", owner_id=TEAM)

        signed = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-web-e2e")
        meta = SimpleNamespace(
            gateway_context=SimpleNamespace(task_context=signed, canonical_user_id=OWNER.person_id),
            conversation_id="conv-web-e2e",
        )
        task_manager = SimpleNamespace(
            storage_settings=storage,
            current_task_id="task-web-e2e",
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            add_task_terminal_callback=lambda _cb: None,
            add_task_release_callback=lambda _cb: None,
        )
        worker = SimpleNamespace(
            id=f"agent-{WORKER_TYPE}",
            named_agent_type=WORKER_TYPE,
            team_id=TEAM,
            is_team_lead=False,
            access_role="worker",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=task_manager,
            instance_root=instance,
            workspace_dir=str(instance / "workspaces"),
            work_id=signed.bound_to.request_id,
            logger=logging.getLogger(f"test.{WORKER_TYPE}"),
            stores=AgentStoreRegistry(),
            pending_work=AgentPendingWorkState(),
            turn_execution=AgentTurnExecutionState(),
            strands_runtime=AgentStrandsRuntimeState(),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )

        broker_cedar = CedarAccessClient(binary=str(BINARY))
        broker_access = AccessService(store=repo, catalog=load_catalog(None), cedar=broker_cedar, team_id=TEAM)
        gate = BrokerAccessGate(
            catalogs=CatalogSource(None),
            verifier=verifier,
            team_id=TEAM,
            access=broker_access,
            links=repo,
        )
        root_token = "a1-web-broker-root"
        broker_svc = SecureToolBrokerService(token=root_token, access_gate=gate)
        http_responses: list[tuple[str, int]] = []

        @web.middleware
        async def _record_http(request: web.Request, handler: Any) -> web.StreamResponse:
            try:
                resp = await handler(request)
                http_responses.append((request.path, resp.status))
                return resp
            except web.HTTPException as exc:
                http_responses.append((request.path, exc.status))
                raise

        def _fake_execute_validated(validated: Any, _context: Any, **_kwargs: Any) -> ToolResult:
            url = str(validated.params.get("url") or "")
            if "/crawl" in url:
                payload = validated.params.get("json") or {}
                bparams = ((payload.get("browser_config") or {}).get("params") or {})
                w = int(bparams.get("viewport_width") or 1280)
                h = int(bparams.get("viewport_height") or 720)
                shot = base64.b64encode(_fake_png_bytes(w, h)).decode("ascii")
                body = {"success": True, "results": [{"success": True, "url": "https://example.com", "screenshot": shot}]}
            elif "api.exa.ai" in url:
                body = {"results": [{"title": "Example", "url": "https://example.com"}]}
            else:
                body = {"web": {"results": [{"title": "Example", "url": "https://example.com"}]}, "sources": {}, "grounding": {}}
            return ToolResult(
                status="success",
                content={"http_status": 200, "content_type": "application/json", "json": body, "text": json.dumps(body)},
            )

        monkeypatch.setattr(broker_service_mod, "execute_validated_action", _fake_execute_validated)
        app = broker_svc.build_app()
        app.middlewares.insert(0, _record_http)
        server = TestServer(app)
        await server.start_server()
        monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", str(server.make_url("/")).rstrip("/"))
        monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", derive_caller_token(root_token, CALLER_MANAGER))

        def _give_worker(kind: TargetKind, target_id: str, uses: int, *, level: AccessLevel = AccessLevel.READ) -> GrantV1:
            return grant_by_person(
                service,
                OWNER,
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                target=TargetRefV1(kind=kind, id=target_id),
                level=level,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=worker.work_id,
                uses_remaining=uses,
                for_person_id=OWNER.person_id,
                created_at_utc=NOW,
            )

        def _revoke_all_worker_grants() -> None:
            subj = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}")
            for g in repo.for_subjects(TEAM, [subj]):
                if g.status.value == "active":
                    repo.revoke(g.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)

        async def _run_web(tool_obj: Any, call_id: str, raw_args: dict[str, Any]) -> Mapping[str, Any]:
            with task_work(worker.task_manager.current_task_id):
                set_agent_ref(worker)
                try:
                    agent = Agent(
                        model=_ScriptedModel([[(tool_obj.tool_name, call_id, raw_args)]]),
                        tools=[tool_obj],
                        callback_handler=None,
                        hooks=[AccessDecisionHook(worker)],
                        tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
                    )
                    await agent.invoke_async("run")
                    return _step_results(agent)[0][call_id]
                finally:
                    set_agent_ref(None)

        # 1. All 5 fn:web_research tools + C08 coerced inputs with a 2-use tool_set:internet grant ->
        #    remaining == 1, 1 grant_consumed event, broker_claimed_at stamped on backing (tool_id, operation), HTTP 200.
        all_cases = [
            (exa_tools.exa_search, {"query": "strands", "num_results": 5}, "http:exa", "route:search"),
            (exa_tools.exa_search, {"query": "coerced", "num_results": "5"}, "http:exa", "route:search"),
            (exa_tools.exa_get_contents, {"urls": ["https://example.com"]}, "http:exa", "route:contents"),
            (web_research_artifact_tools.brave_web_search_artifact, {"query": "strands"}, "http:brave-search", "get"),
            (web_research_artifact_tools.brave_llm_context_artifact, {"query": "strands"}, "http:brave-search", "get"),
            (web_service_tools.capture_web_screenshot, {"url": "https://example.com", "width_px": 800, "height_px": 600}, "http:crawl4ai", "route:crawl"),
            (web_service_tools.capture_web_screenshot, {"url": "https://example.com", "width_px": "800", "height_px": "600", "wait_for_images": "true"}, "http:crawl4ai", "route:crawl"),
        ]
        for idx, (tool_obj, raw_args, exp_tool, exp_op) in enumerate(all_cases):
            _revoke_all_worker_grants()
            http_responses.clear()
            g_set = _give_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=2)
            res = await _run_web(tool_obj, f"a1-set-{idx}", raw_args)
            assert res["status"] == "success", (tool_obj.tool_name, raw_args, _result_text(res))
            assert http_responses == [("/v1/tools/secure_requests", 200)], (tool_obj.tool_name, http_responses)
            assert repo.get(g_set.grant_id).uses_remaining == 1
            assert _consumed_event_count(repo, g_set.grant_id) == 1
            rows = _grant_use_rows(repo, g_set.grant_id)
            assert len(rows) == 1
            assert (rows[0]["tool_id"], rows[0]["operation"]) == (exp_tool, exp_op)
            assert rows[0]["broker_claimed_at"] is not None

        # 2. Separate 2-use fn:web_research + 2-use http:exa grants -> each spent once, backing row claimed.
        _revoke_all_worker_grants()
        http_responses.clear()
        g_fn = _give_worker(TargetKind.TOOL, "fn:web_research", uses=2)
        g_exa = _give_worker(TargetKind.TOOL, "http:exa", uses=2)
        res_sep = await _run_web(exa_tools.exa_search, "a1-sep-1", {"query": "separate"})
        assert res_sep["status"] == "success"
        assert http_responses == [("/v1/tools/secure_requests", 200)]
        assert repo.get(g_fn.grant_id).uses_remaining == 1
        assert repo.get(g_exa.grant_id).uses_remaining == 1
        assert _consumed_event_count(repo, g_fn.grant_id) == 1
        assert _consumed_event_count(repo, g_exa.grant_id) == 1
        exa_rows = _grant_use_rows(repo, g_exa.grant_id)
        assert len(exa_rows) == 1 and (exa_rows[0]["tool_id"], exa_rows[0]["operation"]) == ("http:exa", "route:search")
        assert exa_rows[0]["broker_claimed_at"] is not None

        # 3. C08 fractional num_results=5.5 rejected by Strands -> backing http:exa grant NOT spent, 0 broker calls.
        _revoke_all_worker_grants()
        http_responses.clear()
        g_fn_frac = _give_worker(TargetKind.TOOL, "fn:web_research", uses=2)
        g_exa_frac = _give_worker(TargetKind.TOOL, "http:exa", uses=2)
        res_frac = await _run_web(exa_tools.exa_search, "a1-frac-1", {"query": "frac", "num_results": 5.5})
        assert res_frac["status"] == "error"
        assert http_responses == []
        assert repo.get(g_exa_frac.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_exa_frac.grant_id) == 0
        assert repo.get(g_fn_frac.grant_id).uses_remaining == 1

        # 4. Path-prefixed CRAWL4AI_BASE_URL (requires WRITE / post): READ refuses with zero spend; WRITE spends once.
        monkeypatch.setenv("CRAWL4AI_BASE_URL", "http://127.0.0.1:11235/api")
        _revoke_all_worker_grants()
        http_responses.clear()
        g_read_only = _give_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=2, level=AccessLevel.READ)
        res_denied_prefix = await _run_web(
            web_service_tools.capture_web_screenshot, "a1-prefix-deny", {"url": "https://example.com"}
        )
        assert res_denied_prefix["status"] == "error" and "access_denied" in _result_text(res_denied_prefix)
        assert http_responses == []
        assert repo.get(g_read_only.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_read_only.grant_id) == 0

        _revoke_all_worker_grants()
        g_fn_pw = _give_worker(TargetKind.TOOL, "fn:web_research", uses=2, level=AccessLevel.READ)
        g_c4_pw = _give_worker(TargetKind.TOOL, "http:crawl4ai", uses=2, level=AccessLevel.WRITE)
        res_ok_prefix = await _run_web(
            web_service_tools.capture_web_screenshot,
            "a1-prefix-ok",
            {"url": "https://example.com", "width_px": 800, "height_px": 600},
        )
        assert res_ok_prefix["status"] == "success", _result_text(res_ok_prefix)
        assert http_responses == [("/v1/tools/secure_requests", 200)]
        assert repo.get(g_fn_pw.grant_id).uses_remaining == 1
        assert repo.get(g_c4_pw.grant_id).uses_remaining == 1
        c4_rows = _grant_use_rows(repo, g_c4_pw.grant_id)
        assert len(c4_rows) == 1 and (c4_rows[0]["tool_id"], c4_rows[0]["operation"]) == ("http:crawl4ai", "post")
        assert c4_rows[0]["broker_claimed_at"] is not None
        monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)

        # 5. Zero waste on refusal: missing backing grant, blocked backing tool, or missing primary grant.
        _revoke_all_worker_grants()
        http_responses.clear()
        g_fn_only = _give_worker(TargetKind.TOOL, "fn:web_research", uses=2)
        res_no_back = await _run_web(exa_tools.exa_search, "a1-noback", {"query": "no-back"})
        assert res_no_back["status"] == "error" and "access_denied" in _result_text(res_no_back)
        assert http_responses == []
        assert repo.get(g_fn_only.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_fn_only.grant_id) == 0

        _revoke_all_worker_grants()
        g_set_blk = _give_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=2)
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
            target=tool_target("http:brave-search"),
            level=AccessLevel.READ,
            created_at_utc=NOW,
        )
        res_blk = await _run_web(web_research_artifact_tools.brave_web_search_artifact, "a1-blk", {"query": "blocked"})
        assert res_blk["status"] == "error" and "access_denied" in _result_text(res_blk)
        assert http_responses == []
        assert repo.get(g_set_blk.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_set_blk.grant_id) == 0

        _revoke_all_worker_grants()
        g_back_only = _give_worker(TargetKind.TOOL, "http:exa", uses=2)
        res_no_prim = await _run_web(exa_tools.exa_search, "a1-noprim", {"query": "no-primary"})
        assert res_no_prim["status"] == "error" and "access_denied" in _result_text(res_no_prim)
        assert http_responses == []
        assert repo.get(g_back_only.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_back_only.grant_id) == 0

        # 6. F2: Malformed bracketed-IPv6 URL in capture_web_screenshot skips backing check instead of
        #    raising ValueError/access_decision_failed in the hook; tool reports invalid URL and http:crawl4ai is unspent.
        _revoke_all_worker_grants()
        http_responses.clear()
        g_fn_ipv6 = _give_worker(TargetKind.TOOL, "fn:web_research", uses=2)
        g_c4_ipv6 = _give_worker(TargetKind.TOOL, "http:crawl4ai", uses=2)
        res_ipv6 = await _run_web(web_service_tools.capture_web_screenshot, "a1-ipv6", {"url": "http://[::1"})
        assert res_ipv6["status"] == "error"
        assert "access_decision_failed" not in _result_text(res_ipv6)
        assert "Invalid IPv6 URL" in _result_text(res_ipv6)
        assert http_responses == []
        assert repo.get(g_c4_ipv6.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_c4_ipv6.grant_id) == 0
        assert repo.get(g_fn_ipv6.grant_id).uses_remaining == 1
    finally:
        if server is not None:
            await server.close()
        set_agent_ref(None)
        drop_active_tool_calls()
        if broker_cedar is not None:
            broker_cedar.close()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_e2e_strands_set_up_tools_through_real_broker_http_and_resume_spend_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1 + C01 + C02 + C10: set_up_tools spends once across hook, HTTP broker, and Strands interrupt/resume; zero on refusal."""

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from access_catalog.catalog import CatalogSource
    from access_control.caller_tokens import CALLER_MANAGER, derive_caller_token
    from access_control.standard_grants import standard_grants as real_standard_grants
    from ua_kernel.agent_constants import TEAM_LEAD_RUNTIME_SET
    from ua_kernel.agent_constants import INTERNET_SET
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.records.tool_setup_runs import DONE, settle
    from custom_tools.providers.tool_setup import set_up_tools
    from custom_tools.runtime_context import task_work
    from secure_tool_broker.access_gate import BrokerAccessGate
    from secure_tool_broker.service import SecureToolBrokerService

    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    folder_access.forget_kept_answers()
    _data_folder_cache.clear()
    drop_active_tool_calls()
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id in {TEAM_LEAD_RUNTIME_SET, INTERNET_SET})
        ],
    )

    cedar: CedarAccessClient | None = None
    broker_cedar: CedarAccessClient | None = None
    server: TestServer | None = None
    try:
        instance = tmp_path / "instance"
        (instance / "workspaces" / "team").mkdir(parents=True)
        (instance / "workspaces" / "agents").mkdir(parents=True)
        (instance / "workspaces" / "users" / OWNER.person_id).mkdir(parents=True)
        storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
        repo = AccessRepository(storage)
        catalog = load_catalog(None)
        cedar = CedarAccessClient(binary=str(BINARY))
        clock_now = [NOW]

        def _clock() -> datetime:
            return clock_now[0]

        service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEAM, clock=_clock)

        _make_linked_account(repo, catalog, link_id="link_setup_exa", tool_id="http:exa", owner_kind="team", owner_id=TEAM)

        signed = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-setup-e2e")
        meta = SimpleNamespace(
            gateway_context=SimpleNamespace(task_context=signed, canonical_user_id=OWNER.person_id),
            conversation_id="conv-setup-e2e",
        )
        task_manager = SimpleNamespace(
            storage_settings=storage,
            current_task_id="task-setup-e2e",
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            add_task_terminal_callback=lambda _cb: None,
            add_task_release_callback=lambda _cb: None,
        )
        lead = SimpleNamespace(
            id=f"agent-{LEAD_TYPE}",
            named_agent_type=LEAD_TYPE,
            team_id=TEAM,
            is_team_lead=True,
            access_role="team_lead",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=task_manager,
            instance_root=instance,
            workspace_dir=str(instance / "workspaces"),
            work_id=signed.bound_to.request_id,
            logger=logging.getLogger(f"test.{LEAD_TYPE}"),
            stores=AgentStoreRegistry(),
            pending_work=AgentPendingWorkState(),
            turn_execution=AgentTurnExecutionState(),
            strands_runtime=AgentStrandsRuntimeState(),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        access_runtime.runtime_access(lead).service.clock = _clock

        broker_cedar = CedarAccessClient(binary=str(BINARY))
        broker_access = AccessService(
            store=repo, catalog=load_catalog(None), cedar=broker_cedar, team_id=TEAM, clock=_clock
        )
        gate = BrokerAccessGate(
            catalogs=CatalogSource(None),
            verifier=verifier,
            team_id=TEAM,
            access=broker_access,
            links=repo,
        )
        root_token = "a1-setup-broker-root"
        broker_svc = SecureToolBrokerService(token=root_token, access_gate=gate)
        http_responses: list[tuple[str, int]] = []

        @web.middleware
        async def _record_http(request: web.Request, handler: Any) -> web.StreamResponse:
            try:
                resp = await handler(request)
                http_responses.append((request.path, resp.status))
                return resp
            except web.HTTPException as exc:
                http_responses.append((request.path, exc.status))
                raise

        app = broker_svc.build_app()
        app.middlewares.insert(0, _record_http)
        server = TestServer(app)
        await server.start_server()
        monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", str(server.make_url("/")).rstrip("/"))
        monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", derive_caller_token(root_token, CALLER_MANAGER))

        def _give_lead(
            kind: TargetKind,
            target_id: str,
            *,
            level: AccessLevel,
            lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
            uses: int | None = 2,
            expires: datetime | None = None,
        ) -> GrantV1:
            return grant_by_person(
                service,
                OWNER,
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
                target=TargetRefV1(kind=kind, id=target_id),
                level=level,
                lifetime=lifetime,
                task_id=lead.work_id if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK} else None,
                uses_remaining=uses if lifetime is GrantLifetime.ONE_TIME else None,
                expires_at_utc=expires,
                for_person_id=OWNER.person_id,
                created_at_utc=_clock(),
            )

        def _revoke_all_lead_grants() -> None:
            subj = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}")
            for g in repo.for_subjects(TEAM, [subj]):
                if g.status.value == "active":
                    repo.revoke(g.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)

        def _make_agent(steps_spec: list[list[tuple[str, str, dict[str, Any]]]]) -> Agent:
            return Agent(
                model=_ScriptedModel(steps_spec),
                tools=[set_up_tools],
                callback_handler=None,
                hooks=[AccessDecisionHook(lead)],
                tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
            )

        # 1. 2-use tool_set:team_lead_runtime grant on ready http:exa -> 1 spend, broker HTTP 200, claimed row.
        _revoke_all_lead_grants()
        http_responses.clear()
        _give_lead(TargetKind.TOOL, "http:exa", level=AccessLevel.READ, lifetime=GrantLifetime.TASK, uses=None)
        g_set = _give_lead(TargetKind.TOOL_SET, TEAM_LEAD_RUNTIME_SET, level=AccessLevel.WRITE, uses=2)
        with task_work(lead.task_manager.current_task_id):
            set_agent_ref(lead)
            try:
                agent = _make_agent([[("set_up_tools", "su-ready-1", {"tool_ids": ["http:exa"], "level": "read"})]])
                await agent.invoke_async("run")
                res = _step_results(agent)[0]["su-ready-1"]
            finally:
                set_agent_ref(None)
        assert res["status"] == "success"
        payload = json.loads(_result_text(res))
        assert payload["status"] == "ready" and payload["tools"][0]["tool_id"] == "http:exa"
        assert http_responses == [("/v1/tools/tool_setup", 200)]
        assert repo.get(g_set.grant_id).uses_remaining == 1
        assert _consumed_event_count(repo, g_set.grant_id) == 1
        rows = _grant_use_rows(repo, g_set.grant_id)
        assert len(rows) == 1 and (rows[0]["tool_id"], rows[0]["operation"]) == ("procedure:tool_setup", "status")
        assert rows[0]["broker_claimed_at"] is not None

        # 2. Separate 2-use fn:tool_setup + 2-use procedure:tool_setup grants -> each spent once, broker HTTP 200.
        _revoke_all_lead_grants()
        http_responses.clear()
        _give_lead(TargetKind.TOOL, "http:exa", level=AccessLevel.READ, lifetime=GrantLifetime.TASK, uses=None)
        g_fn = _give_lead(TargetKind.TOOL, "fn:tool_setup", level=AccessLevel.WRITE, uses=2)
        g_proc = _give_lead(TargetKind.TOOL, "procedure:tool_setup", level=AccessLevel.READ, uses=2)
        with task_work(lead.task_manager.current_task_id):
            set_agent_ref(lead)
            try:
                agent = _make_agent([[("set_up_tools", "su-sep-1", {"tool_ids": ["http:exa"], "level": "read"})]])
                await agent.invoke_async("run")
                res = _step_results(agent)[0]["su-sep-1"]
            finally:
                set_agent_ref(None)
        assert res["status"] == "success" and json.loads(_result_text(res))["status"] == "ready"
        assert http_responses == [("/v1/tools/tool_setup", 200)]
        assert repo.get(g_fn.grant_id).uses_remaining == 1
        assert repo.get(g_proc.grant_id).uses_remaining == 1
        assert _consumed_event_count(repo, g_fn.grant_id) == 1
        assert _consumed_event_count(repo, g_proc.grant_id) == 1
        proc_rows = _grant_use_rows(repo, g_proc.grant_id)
        assert len(proc_rows) == 1 and (proc_rows[0]["tool_id"], proc_rows[0]["operation"]) == ("procedure:tool_setup", "status")
        assert proc_rows[0]["broker_claimed_at"] is not None

        # 3. Blocked procedure:tool_setup refuses in hook before spending fn:tool_setup (zero waste, 0 broker calls).
        _revoke_all_lead_grants()
        http_responses.clear()
        g_fn_blk = _give_lead(TargetKind.TOOL, "fn:tool_setup", level=AccessLevel.WRITE, uses=2)
        _give_lead(TargetKind.TOOL, "procedure:tool_setup", level=AccessLevel.READ, uses=2)
        grant_by_person(
            service,
            OWNER,
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
            target=tool_target("procedure:tool_setup"),
            level=AccessLevel.READ,
            created_at_utc=NOW,
        )
        with task_work(lead.task_manager.current_task_id):
            set_agent_ref(lead)
            try:
                agent = _make_agent([[("set_up_tools", "su-blk-1", {"tool_ids": ["http:exa"], "level": "read"})]])
                await agent.invoke_async("run")
                res_blk = _step_results(agent)[0]["su-blk-1"]
            finally:
                set_agent_ref(None)
        assert res_blk["status"] == "error" and "access_denied" in _result_text(res_blk)
        assert http_responses == []
        assert repo.get(g_fn_blk.grant_id).uses_remaining == 2
        assert _consumed_event_count(repo, g_fn_blk.grant_id) == 0

        # 4. C10: Paused and resumed set_up_tools call under the same toolUseId spends ONCE across
        #    first hook decision, broker claim, and resumed hook decision.
        _revoke_all_lead_grants()
        http_responses.clear()
        # No http:exa grant -> set_up_tools checks broker (HTTP 200), creates an access piece, and interrupts.
        g_resume = _give_lead(TargetKind.TOOL_SET, TEAM_LEAD_RUNTIME_SET, level=AccessLevel.WRITE, uses=2)
        with task_work(lead.task_manager.current_task_id):
            set_agent_ref(lead)
            try:
                resume_agent = _make_agent(
                    [[("set_up_tools", "su-resume-1", {"tool_ids": ["http:exa"], "level": "read"})]]
                )
                paused = await resume_agent.invoke_async("run")
                assert paused.stop_reason == "interrupt" and len(paused.interrupts) == 1
                assert http_responses == [("/v1/tools/tool_setup", 200)]
                assert repo.get(g_resume.grant_id).uses_remaining == 1
                assert _consumed_event_count(repo, g_resume.grant_id) == 1
                resume_rows = _grant_use_rows(repo, g_resume.grant_id)
                assert len(resume_rows) == 1
                assert (resume_rows[0]["tool_id"], resume_rows[0]["operation"]) == ("procedure:tool_setup", "status")
                assert resume_rows[0]["broker_claimed_at"] is not None

                # Settle the stored ToolSetupRunV1 so the resumed call completes without re-calling the broker.
                run_repo = run_repository(lead)
                stored_runs = run_repo.for_task(team_id=TEAM, task_id=lead.task_manager.current_task_id)
                assert len(stored_runs) == 1
                settled = settle(
                    stored_runs[0].model_copy(
                        update={"pieces": tuple(p.model_copy(update={"status": DONE}) for p in stored_runs[0].pieces)}
                    )
                )
                run_repo.save(settled)

                [interrupt] = paused.interrupts
                await resume_agent.invoke_async(
                    [{"interruptResponse": {"interruptId": interrupt.id, "response": "approved"}}]
                )
                resumed_result = _step_results(resume_agent)[0]["su-resume-1"]
            finally:
                set_agent_ref(None)
        assert resumed_result["status"] == "success", _result_text(resumed_result)
        assert json.loads(_result_text(resumed_result))["status"] == "ready"
        assert http_responses == [("/v1/tools/tool_setup", 200)], "resumed call must not re-call broker"
        assert repo.get(g_resume.grant_id).uses_remaining == 1
        assert _consumed_event_count(repo, g_resume.grant_id) == 1

        # 5. F1 Case 1A: Stored run skips procedure:tool_setup#status on resume, so after the initial
        #    one-time procedure:tool_setup grant expires and a fresh replacement grant is issued, resume
        #    succeeds without touching the replacement grant.
        _revoke_all_lead_grants()
        http_responses.clear()
        clock_now[0] = NOW
        _give_lead(TargetKind.TOOL, "fn:tool_setup", level=AccessLevel.WRITE, lifetime=GrantLifetime.TASK, uses=None)
        g_exp1 = _give_lead(
            TargetKind.TOOL,
            "procedure:tool_setup",
            level=AccessLevel.READ,
            uses=1,
            expires=NOW + timedelta(minutes=5),
        )
        with task_work(lead.task_manager.current_task_id):
            set_agent_ref(lead)
            try:
                agent_1a = _make_agent(
                    [[("set_up_tools", "su-f1-1a", {"tool_ids": ["http:exa"], "level": "read"})]]
                )
                paused_1a = await agent_1a.invoke_async("run")
                assert paused_1a.stop_reason == "interrupt" and len(paused_1a.interrupts) == 1
                assert http_responses == [("/v1/tools/tool_setup", 200)]
                assert repo.get(g_exp1.grant_id).uses_remaining == 0

                clock_now[0] = NOW + timedelta(minutes=10)
                g_replacement = _give_lead(
                    TargetKind.TOOL,
                    "procedure:tool_setup",
                    level=AccessLevel.READ,
                    uses=1,
                    expires=NOW + timedelta(hours=2),
                )
                run_repo = run_repository(lead)
                for stored_run in run_repo.for_task(team_id=TEAM, task_id=lead.task_manager.current_task_id):
                    if stored_run.status == "waiting":
                        run_repo.save(
                            settle(
                                stored_run.model_copy(
                                    update={"pieces": tuple(p.model_copy(update={"status": DONE}) for p in stored_run.pieces)}
                                )
                            )
                        )
                [interrupt_1a] = paused_1a.interrupts
                await agent_1a.invoke_async(
                    [{"interruptResponse": {"interruptId": interrupt_1a.id, "response": "approved"}}]
                )
                res_1a = _step_results(agent_1a)[0]["su-f1-1a"]
            finally:
                set_agent_ref(None)
        assert res_1a["status"] == "success", _result_text(res_1a)
        assert json.loads(_result_text(res_1a))["status"] == "ready"
        assert http_responses == [("/v1/tools/tool_setup", 200)]
        assert repo.get(g_replacement.grant_id).uses_remaining == 1
        assert _grant_use_rows(repo, g_replacement.grant_id) == []
        assert _consumed_event_count(repo, g_replacement.grant_id) == 0

        # 6. F1 Case 1B: Initial procedure:tool_setup grant expires with no replacement (and a block added);
        #    resume still completes because the stored run never calls the broker again.
        _revoke_all_lead_grants()
        http_responses.clear()
        clock_now[0] = NOW
        _give_lead(TargetKind.TOOL, "fn:tool_setup", level=AccessLevel.WRITE, lifetime=GrantLifetime.TASK, uses=None)
        g_exp2 = _give_lead(
            TargetKind.TOOL,
            "procedure:tool_setup",
            level=AccessLevel.READ,
            uses=1,
            expires=NOW + timedelta(minutes=5),
        )
        with task_work(lead.task_manager.current_task_id):
            set_agent_ref(lead)
            try:
                agent_1b = _make_agent(
                    [[("set_up_tools", "su-f1-1b", {"tool_ids": ["http:exa"], "level": "read"})]]
                )
                paused_1b = await agent_1b.invoke_async("run")
                assert paused_1b.stop_reason == "interrupt" and len(paused_1b.interrupts) == 1
                assert http_responses == [("/v1/tools/tool_setup", 200)]
                assert repo.get(g_exp2.grant_id).uses_remaining == 0

                clock_now[0] = NOW + timedelta(minutes=10)
                grant_by_person(
                    service,
                    OWNER,
                    team_id=TEAM,
                    kind=GrantKind.BLOCK,
                    subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD_TYPE}"),
                    target=tool_target("procedure:tool_setup"),
                    level=AccessLevel.READ,
                    created_at_utc=_clock(),
                )
                run_repo = run_repository(lead)
                for stored_run in run_repo.for_task(team_id=TEAM, task_id=lead.task_manager.current_task_id):
                    if stored_run.status == "waiting":
                        run_repo.save(
                            settle(
                                stored_run.model_copy(
                                    update={"pieces": tuple(p.model_copy(update={"status": DONE}) for p in stored_run.pieces)}
                                )
                            )
                        )
                [interrupt_1b] = paused_1b.interrupts
                await agent_1b.invoke_async(
                    [{"interruptResponse": {"interruptId": interrupt_1b.id, "response": "approved"}}]
                )
                res_1b = _step_results(agent_1b)[0]["su-f1-1b"]
            finally:
                set_agent_ref(None)
        assert res_1b["status"] == "success", _result_text(res_1b)
        assert json.loads(_result_text(res_1b))["status"] == "ready"
        assert http_responses == [("/v1/tools/tool_setup", 200)]
    finally:
        if server is not None:
            await server.close()
        set_agent_ref(None)
        drop_active_tool_calls()
        if broker_cedar is not None:
            broker_cedar.close()
        if cedar is not None:
            cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


def test_validate_selected_tool_args_logs_unvalidated_fallback_and_pins_strands_metadata(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """C11: Pin Strands _metadata.validate_input on planned tools and warn on unvalidated non-None selected_tool."""

    import logging
    from types import SimpleNamespace

    from custom_tools import exa_tools, web_research_artifact_tools, web_service_tools
    from custom_tools.providers.tool_setup import set_up_tools

    # 1. Pin Strands' _metadata.validate_input contract on all six backing-checked Strands tools.
    for tool_obj in (
        exa_tools.exa_search,
        exa_tools.exa_get_contents,
        web_research_artifact_tools.brave_web_search_artifact,
        web_research_artifact_tools.brave_llm_context_artifact,
        web_service_tools.capture_web_screenshot,
        set_up_tools,
    ):
        metadata = getattr(tool_obj, "_metadata", None)
        assert callable(getattr(metadata, "validate_input", None)), (
            f"{getattr(tool_obj, 'tool_name', tool_obj)} must expose _metadata.validate_input"
        )

    catalog = env.service.catalog
    agent = env.make_agent(task_id="task-c12")

    # 2. selected_tool=None (direct/unit callers) falls back quietly without warning.
    with caplog.at_level(logging.WARNING, logger="custom_agents.call_access_checks"):
        checks_none = extra_operation_checks(
            catalog,
            "exa_search",
            {"query": "strands", "num_results": 5},
            agent=agent,
            selected_tool=None,
        )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in checks_none] == [("http:exa", "route:search")]
    assert not [r for r in caplog.records if "backing_check_input_unvalidated" in r.getMessage()]

    # 3. Non-None selected_tool missing _metadata.validate_input logs a warning and falls back to raw args.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.call_access_checks"):
        checks_missing = extra_operation_checks(
            catalog,
            "exa_search",
            {"query": "strands", "num_results": 5},
            agent=agent,
            selected_tool=object(),
        )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in checks_missing] == [("http:exa", "route:search")]
    missing_warnings = [r.getMessage() for r in caplog.records if "backing_check_input_unvalidated" in r.getMessage()]
    assert len(missing_warnings) == 1
    assert "function=exa_search" in missing_warnings[0]
    assert f"agent_id={agent.id}" in missing_warnings[0]
    assert "reason=missing_validator" in missing_warnings[0]

    # 4. Non-None selected_tool whose validator returns a non-Mapping logs a warning and falls back to raw args.
    caplog.clear()
    bad_tool = SimpleNamespace(_metadata=SimpleNamespace(validate_input=lambda _raw: ["not", "a", "mapping"]))
    with caplog.at_level(logging.WARNING, logger="custom_agents.call_access_checks"):
        checks_non_mapping = extra_operation_checks(
            catalog,
            "exa_search",
            {"query": "strands", "num_results": 5},
            agent=agent,
            selected_tool=bad_tool,
        )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in checks_non_mapping] == [("http:exa", "route:search")]
    non_map_warnings = [r.getMessage() for r in caplog.records if "backing_check_input_unvalidated" in r.getMessage()]
    assert len(non_map_warnings) == 1
    assert "function=exa_search" in non_map_warnings[0]
    assert f"agent_id={agent.id}" in non_map_warnings[0]
    assert "reason=non_mapping_result" in non_map_warnings[0]


def test_f2_f4_shared_backing_definitions_and_malformed_ipv6_screenshot_url(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 + F4: Malformed IPv6 screenshot URLs return False cleanly; backing mapping and Crawl4AI URL are shared."""

    from access_catalog.catalog import (
        BROKER_HOOK_HANDOFF_TOOL_IDS,
        EXECUTION_CONTROL_TOOL_ID,
        FUNCTION_BACKING_BROKER_TOOLS,
    )
    from config_loader import Config
    from custom_tools import web_service_tools
    from access_control.call_arg_rules.tool_setup import (
        TOOL_SETUP_BROKER_ACTION,
        TOOL_SETUP_BROKER_PROVIDER,
    )
    from access_control.call_arg_rules.web_research import screenshot_reaches_broker
    from runtime_settings.services import configured_crawl4ai_base_url
    from secure_tool_broker import access_gate as gate_mod

    # F2: Malformed bracketed-IPv6 URL returns False instead of raising ValueError.
    assert screenshot_reaches_broker(url="http://[::1") is False
    assert (
        extra_operation_checks(
            env.service.catalog,
            "capture_web_screenshot",
            {"url": "http://[::1"},
            selected_tool=web_service_tools.capture_web_screenshot,
        )
        == ()
    )

    # F4: Single shared function->backing-tool mapping and gate allowlist.
    assert BROKER_HOOK_HANDOFF_TOOL_IDS == frozenset(
        {EXECUTION_CONTROL_TOOL_ID, *FUNCTION_BACKING_BROKER_TOOLS.values()}
    )
    assert gate_mod._BROKER_HOOK_HANDOFF_TOOL_IDS is BROKER_HOOK_HANDOFF_TOOL_IDS
    setup_res = env.service.catalog.resolve_broker_action(
        TOOL_SETUP_BROKER_PROVIDER, TOOL_SETUP_BROKER_ACTION, {}
    )
    assert FUNCTION_BACKING_BROKER_TOOLS["set_up_tools"] == setup_res.tool_id

    # F4: Shared configured_crawl4ai_base_url drives both web_service_tools and call_access_checks.
    monkeypatch.delenv("CRAWL4AI_BASE_URL", raising=False)
    cfg = Config({"web_services": {"crawl4ai": {"base_url": "http://crawl4ai.internal:11235/v2/"}}})
    monkeypatch.setattr("config_loader._config", cfg)
    assert configured_crawl4ai_base_url(cfg) == "http://crawl4ai.internal:11235/v2"
    assert web_service_tools._crawl4ai_settings()["base_url"] == "http://crawl4ai.internal:11235/v2"
    checks = extra_operation_checks(
        env.service.catalog,
        "capture_web_screenshot",
        {"url": "https://example.com"},
        selected_tool=web_service_tools.capture_web_screenshot,
    )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in checks] == [("http:crawl4ai", "post")]
    assert configured_crawl4ai_base_url(Config({"web_services": {"crawl4ai": "not-a-mapping"}})).startswith("http")
    monkeypatch.setenv("CRAWL4AI_BASE_URL", "http://env-crawl4ai:11235")
    assert configured_crawl4ai_base_url(cfg) == "http://env-crawl4ai:11235"
    assert web_service_tools._crawl4ai_settings()["base_url"] == "http://env-crawl4ai:11235"


def test_f1_set_up_tools_planner_skips_broker_check_only_for_stored_run_and_fails_closed(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    """F1: Planner skips procedure:tool_setup#status only when (team, task, tool_use_id) is stored; fails closed on lookup error."""

    import logging
    from types import SimpleNamespace

    from custom_messages.records.tool_setup_runs import ToolSetupRunV1, run_id_for
    from custom_tools.providers.tool_setup import set_up_tools
    from storage.tool_setup_run_repository import ToolSetupRunRepository

    lead = env.make_agent(agent_type=LEAD_TYPE, lead=True, task_id="task-f1-unit")
    catalog = env.service.catalog
    args = {"tool_ids": ["http:exa"], "level": "read"}

    # No stored run yet -> plans procedure:tool_setup#status.
    before = extra_operation_checks(
        catalog,
        "set_up_tools",
        args,
        agent=lead,
        person_id=OWNER.person_id,
        team_id=TEAM,
        context_id=lead.work_id,
        task_id="task-f1-unit",
        selected_tool=set_up_tools,
        tool_use_id="tu-stored-1",
    )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in before] == [("procedure:tool_setup", "status")]

    # Store a run for (TEAM, task-f1-unit, tu-stored-1) -> matching tool_use_id skips broker check;
    # a different tool_use_id still plans it.
    run_repo = ToolSetupRunRepository(lead.task_manager.storage_settings)
    lead._tool_setup_run_repository = run_repo
    run_repo.create(
        ToolSetupRunV1(
            run_id=run_id_for(TEAM, "task-f1-unit", "tu-stored-1"),
            team_id=TEAM,
            person_id=OWNER.person_id,
            task_id="task-f1-unit",
            agent_id=lead.id,
            agent_type=LEAD_TYPE,
            tool_ids=("http:exa",),
        )
    )
    resumed = extra_operation_checks(
        catalog,
        "set_up_tools",
        args,
        agent=lead,
        person_id=OWNER.person_id,
        team_id=TEAM,
        context_id=lead.work_id,
        task_id="task-f1-unit",
        selected_tool=set_up_tools,
        tool_use_id="tu-stored-1",
    )
    assert resumed == ()
    # C14: planner reuses the agent's cached run_repository without replacing it.
    assert lead._tool_setup_run_repository is run_repo

    # C14: planner keys on the verified team_id rather than agent.team_id.
    original_team_id = lead.team_id
    lead.team_id = "other-team"
    try:
        resumed_verified_team = extra_operation_checks(
            catalog,
            "set_up_tools",
            args,
            agent=lead,
            person_id=OWNER.person_id,
            team_id=TEAM,
            context_id=lead.work_id,
            task_id="task-f1-unit",
            selected_tool=set_up_tools,
            tool_use_id="tu-stored-1",
        )
    finally:
        lead.team_id = original_team_id
    assert resumed_verified_team == ()

    other_call = extra_operation_checks(
        catalog,
        "set_up_tools",
        args,
        agent=lead,
        person_id=OWNER.person_id,
        team_id=TEAM,
        context_id=lead.work_id,
        task_id="task-f1-unit",
        selected_tool=set_up_tools,
        tool_use_id="tu-other-2",
    )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in other_call] == [("procedure:tool_setup", "status")]

    # Lookup error fails closed (keeps broker check and emits tool_setup_run_lookup_failed warning).
    broken_lead = SimpleNamespace(
        id="agent-broken-lead",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=SimpleNamespace(storage_settings=SimpleNamespace(postgres_dsn="", sqlite_path="")),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.call_access_checks"):
        fallback = extra_operation_checks(
            catalog,
            "set_up_tools",
            args,
            agent=broken_lead,
            person_id=OWNER.person_id,
            team_id=TEAM,
            context_id="ctx-broken",
            task_id="task-f1-unit",
            selected_tool=set_up_tools,
            tool_use_id="tu-stored-1",
        )
    assert [(c.resolution.tool_id, c.resolution.operation) for c in fallback] == [("procedure:tool_setup", "status")]
    warnings = [r.getMessage() for r in caplog.records if "tool_setup_run_lookup_failed" in r.getMessage()]
    assert len(warnings) == 1
    assert "agent_id=agent-broken-lead" in warnings[0]
    assert "tool_use_id=tu-stored-1" in warnings[0]


def test_inspect_user_attachment_invalid_start_char_preserves_one_time_folder_grant(
    env: _HookTestEnv,
) -> None:
    """Invalid start_char and copy_to_workspace without attachment_id fail identically without spending a grant."""

    agent = env.make_agent()
    alice_home = env.layout.workspaces_dir / "users" / OWNER.person_id
    alice_home.mkdir(parents=True, exist_ok=True)
    inbox_file = env.data_dir / "paged_notes.txt"
    inbox_file.write_text("alpha line\nbeta line\n", encoding="utf-8")

    # Planner returns () for every invalid start_char (including bool/str/float) and
    # for copy_to_workspace=True without a non-blank attachment_id.
    for bad_start in (-5, True, False, "0", 0.0):
        assert (
            folder_checks_for_call(
                agent,
                OWNER.person_id,
                "inspect_user_attachment",
                {"attachment_id": "att-1", "copy_to_workspace": True, "start_char": bad_start},
            )
            == ()
        )
        assert (
            folder_checks_for_call(
                agent,
                OWNER.person_id,
                "inspect_user_attachment",
                {"path": str(inbox_file), "start_char": bad_start},
            )
            == ()
        )
    for blank_att in ("", "   "):
        assert (
            folder_checks_for_call(
                agent,
                OWNER.person_id,
                "inspect_user_attachment",
                {"attachment_id": blank_att, "path": str(inbox_file), "copy_to_workspace": True},
            )
            == ()
        )

    g_inbox = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ, uses=1)
    folder_access.forget_kept_answers()

    # Every invalid start_char (including True/False/"0"/0.0 that Pydantic int would coerce)
    # must fail through a real Strands Agent without spending the 1-use grant.
    for idx, bad_start in enumerate((-5, True, False, "0", 0.0)):
        tool_use_id = f"insp-bad-start-{idx}"
        _, bad_steps = _run_strands_agent(
            agent,
            [inspect_user_attachment],
            [[("inspect_user_attachment", tool_use_id, {"path": str(inbox_file), "start_char": bad_start})]],
        )
        assert bad_steps[0][tool_use_id]["status"] == "error", (bad_start, bad_steps[0][tool_use_id])
        bad_text = _result_text(bad_steps[0][tool_use_id])
        assert "start_char must be a non-negative integer." in bad_text
        assert env.repo.get(g_inbox.grant_id).uses_remaining == 1

    # copy_to_workspace=True without a real attachment_id must also fail before touching file_access.
    for idx, blank_att in enumerate(("", "   ")):
        tool_use_id = f"insp-bad-copy-{idx}"
        _, copy_steps = _run_strands_agent(
            agent,
            [inspect_user_attachment],
            [
                [
                    (
                        "inspect_user_attachment",
                        tool_use_id,
                        {"attachment_id": blank_att, "path": str(inbox_file), "copy_to_workspace": True},
                    )
                ]
            ],
        )
        assert copy_steps[0][tool_use_id]["status"] == "error", copy_steps[0][tool_use_id]
        assert "copy_to_workspace needs an attachment_id." in _result_text(copy_steps[0][tool_use_id])
        assert env.repo.get(g_inbox.grant_id).uses_remaining == 1

    # Corrected call with start_char=0 succeeds and spends the still-available one-time grant.
    _, ok_steps = _run_strands_agent(
        agent,
        [inspect_user_attachment],
        [[("inspect_user_attachment", "insp-good-start", {"path": str(inbox_file), "start_char": 0})]],
    )
    assert ok_steps[0]["insp-good-start"]["status"] == "success", _result_text(ok_steps[0]["insp-good-start"])
    assert "alpha line" in _result_text(ok_steps[0]["insp-good-start"])
    assert env.repo.get(g_inbox.grant_id).uses_remaining == 0
