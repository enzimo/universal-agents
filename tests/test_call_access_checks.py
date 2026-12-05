"""Tests for pre-tool multi-decision access bundling and active-call operation_id propagation.

Covers release/0.10's ``custom_agents.call_access_checks``,
``custom_agents.access_runtime`` (``AccessDecisionHook``, ``decide_call``,
``observe_in_tool_decisions``), ``custom_agents.code_access``,
``custom_agents.folder_access``, ``custom_agents.after_action_report_knowledge``,
and ``custom_tools.runtime_context`` with real Cedar and SQLite.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.data_folders import DataFolderRegistry
from access_control.decisions import AccessService, FolderCheck
from access_control.entities import PersonPrincipal
from custom_agents import access_runtime, code_access, folder_access
from custom_agents.access_runtime import AccessDecisionHook, decide_call
from custom_agents.call_access_checks import (
    UNCONFINED_RESOLUTION,
    _FOLDER_CHECK_PLANNERS,
    _SSH_CONNECT_FUNCTIONS,
    extra_operation_checks,
    folder_checks_for_call,
    has_folder_checks,
)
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
from custom_tools.path_rules import _data_folder_cache
from custom_tools.runtime_context import active_tool_call, drop_active_tool_calls, set_agent_ref
from custom_tools.tool_script_context import tool_script_call
from id_generation import new_id
from runtime_hosting.execution_contracts import (
    AccessHolderV1,
    ActivationRecordV2,
    ExecutionActivationKind,
    InteractiveSessionStatus,
    InteractiveSessionV1,
    OwnerScopeKind,
    OwnerScopeV1,
    SSHConnectionTargetV1,
)
from runtime_settings.instance_layout import InstanceLayout, workspace_scope
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from storage.execution_control_repository import create_execution_control_repository
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.execution_access_support import (
    execution_instance,
    host_key_fingerprint,
)
from tests.task_work_support import bind_task

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
WORKER_TYPE = "WebResearchAgent"
LEAD_TYPE = "TeamArchitect"

pytestmark = pytest.mark.skipif(
    not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)"
)


class _HookTestEnv:
    """Real Cedar + SQLite environment with a workspace layout and helper grant/hook runners."""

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

        task_manager = SimpleNamespace(
            storage_settings=self.storage,
            current_task_id=task_id,
            operations_runtime=_SyncRuntime(),
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            get_after_action_report_review=lambda rid, person_id=None: review_map.get(rid),
            get_after_action_report_review_by_report_id=lambda rep, person_id=None: None,
            task_archive_repository=SimpleNamespace(get_archived_task=lambda *_a, **_kw: None),
            add_task_terminal_callback=lambda _cb: None,
            add_task_release_callback=lambda _cb: None,
        )
        bind_task(task_id)
        return SimpleNamespace(
            id=f"agent-{agent_type}-{task_id}",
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
        )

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
                task_id=agent.work_id if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK} else None,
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
                task_id=agent.work_id if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK} else None,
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
    # Non-manager worker and person-mismatched review both skip fn:knowledge.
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


def test_folder_checks_for_call_covers_file_tools_and_ssh_bundle(env: _HookTestEnv) -> None:
    agent = env.make_agent()
    alice_home = env.layout.workspaces_dir / "users" / OWNER.person_id
    alice_home.mkdir(parents=True)
    doc = env.data_dir / "doc.txt"
    doc.write_text("hi", encoding="utf-8")
    bundle_file = alice_home / "deploy.sh"
    bundle_file.write_text("echo ok\n", encoding="utf-8")
    artifact_dir = alice_home / "research" / "run1"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "manifest.json").write_text("{}", encoding="utf-8")

    assert has_folder_checks("file_read")
    assert has_folder_checks("upload_execution_ssh_bundle")

    read_checks = folder_checks_for_call(agent, OWNER.person_id, "file_read", {"path": str(doc)})
    assert read_checks == (
        FolderCheck(target_id="data/inbox/doc.txt", is_file=True, level=AccessLevel.READ, hand_on_for_task=True),
    )

    move_checks = folder_checks_for_call(
        agent,
        OWNER.person_id,
        "file_move",
        {"source": str(doc), "destination": str(alice_home / "copied.txt"), "keep_original": True},
    )
    assert [c.level for c in move_checks] == [AccessLevel.READ, AccessLevel.WRITE]

    manifest_checks = folder_checks_for_call(
        agent,
        OWNER.person_id,
        "web_artifact_inspect",
        {"path": str(artifact_dir), "action": "manifest"},
    )
    assert any(c.target_id.endswith("/manifest.json") for c in manifest_checks)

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


def test_shell_unconfined_hook_and_in_tool_atomic_and_multi_command(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    hook = AccessDecisionHook(agent)

    # 1. One-time code:shell without code:unconfined -> hook refuses and leaves code:shell unspent.
    g_shell = env.grant_tool(agent, "code:shell", level=AccessLevel.FULL)
    event1 = env.make_hook_event(
        "shell", {"command": ["echo 1", "echo 2"], "unconfined": True}, tool_use_id="c1", tracking_id="s1"
    )
    asyncio.run(hook.before_tool_call(event1))
    assert event1.cancel_tool
    assert json.loads(event1.cancel_tool)["tool_id"] == "code:unconfined"
    assert env.repo.get(g_shell.grant_id).uses_remaining == 1
    assert active_tool_call() is None

    # 2. Add one-time code:unconfined -> hook spends both once, multi-command in-tool checks reuse op_id.
    g_unconf = env.grant_tool(agent, "code:unconfined", level=AccessLevel.FULL)
    event2 = env.make_hook_event(
        "shell", {"command": ["echo 1", "echo 2"], "unconfined": True}, tool_use_id="c2", tracking_id="s2"
    )

    async def _run_call_2() -> None:
        await hook.before_tool_call(event2)
        assert not event2.cancel_tool
        assert env.repo.get(g_shell.grant_id).uses_remaining == 0
        assert env.repo.get(g_unconf.grant_id).uses_remaining == 0
        assert active_tool_call() is not None

        scope = SimpleNamespace(workspaces_dir=env.layout.workspaces_dir, roots=())
        first = code_access.code_access(agent, scope, tool_id="code:shell", unconfined=True)
        second = code_access.code_access(agent, scope, tool_id="code:shell", unconfined=True)
        assert first.unconfined and second.unconfined
        assert "event=unplanned_in_tool_decision" not in caplog.text

        # 3. Mid-call block on code:unconfined still denies fresh via Cedar and logs unplanned_in_tool_decision.
        env.block_target(agent, kind=TargetKind.TOOL, target_id="code:unconfined", level=AccessLevel.FULL)
        with pytest.raises(code_access.CodeAccessRefused):
            code_access.code_access(agent, scope, tool_id="code:shell", unconfined=True)
        assert "event=unplanned_in_tool_decision" in caplog.text
        hook.after_tool_call(event2)
        assert active_tool_call() is None

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        asyncio.run(_run_call_2())
    assert active_tool_call() is None

    # 4. A later tool call with a new id cannot reuse the spent one-time grants.
    event3 = env.make_hook_event(
        "shell", {"command": "echo 3", "unconfined": False}, tool_use_id="c3", tracking_id="s3"
    )
    asyncio.run(hook.before_tool_call(event3))
    assert event3.cancel_tool


def test_file_tools_one_time_primary_and_folder_atomic(
    env: _HookTestEnv, caplog: pytest.LogCaptureFixture
) -> None:
    agent = env.make_agent()
    (env.layout.workspaces_dir / "users" / OWNER.person_id).mkdir(parents=True)
    inbox_file = env.data_dir / "a.txt"
    inbox_file.write_text("inbox", encoding="utf-8")
    restricted_file = env.restricted_dir / "b.txt"
    restricted_file.write_text("secret", encoding="utf-8")
    hook = AccessDecisionHook(agent)

    # 1. One-time fn:publishing (non-standard primary) with ungranted folder -> refused with primary unspent.
    g_pub = env.grant_tool(agent, "fn:publishing", level=AccessLevel.WRITE)
    ev_denied = env.make_hook_event(
        "publish_single_page_site",
        {"site_kind": "report", "site_spec_path": str(restricted_file)},
        tool_use_id="f1",
        tracking_id="fs1",
    )
    asyncio.run(hook.before_tool_call(ev_denied))
    assert ev_denied.cancel_tool
    assert env.repo.get(g_pub.grant_id).uses_remaining == 1

    # 2. One-time fn:publishing + one-time folder grant -> spent once; two in-tool folder checks succeed cleanly.
    g_folder = env.grant_folder(agent, "data/inbox", level=AccessLevel.READ)
    ev_ok = env.make_hook_event(
        "publish_single_page_site",
        {"site_kind": "report", "site_spec_path": str(inbox_file)},
        tool_use_id="f2",
        tracking_id="fs2",
    )

    async def _run_file_ok() -> None:
        await hook.before_tool_call(ev_ok)
        assert not ev_ok.cancel_tool
        assert env.repo.get(g_pub.grant_id).uses_remaining == 0
        assert env.repo.get(g_folder.grant_id).uses_remaining == 0

        d1 = folder_access.decide_folder_use(
            agent, "data/inbox/a.txt", is_file=True, level=AccessLevel.READ
        )
        d2 = folder_access.decide_folder_use(
            agent, "data/inbox/a.txt", is_file=True, level=AccessLevel.READ
        )
        assert d1 is not None and d1.allowed
        assert d2 is not None and d2.allowed
        assert "event=unplanned_in_tool_decision" not in caplog.text
        hook.after_tool_call(ev_ok)

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        asyncio.run(_run_file_ok())

    # 3. Outside the call, the one-time folder grant is exhausted.
    d3 = folder_access.decide_folder_use(
        agent, "data/inbox/a.txt", is_file=True, level=AccessLevel.READ
    )
    assert d3 is not None and not d3.allowed

    # 4. Standard primary fn:files + active one-time folder grant + ungranted sibling -> folder grant stays unspent.
    g_folder2 = env.grant_folder(agent, "data/inbox", level=AccessLevel.WRITE)
    ev_move = env.make_hook_event(
        "file_move",
        {"source": str(inbox_file), "destination": str(restricted_file), "keep_original": True},
        tool_use_id="f3",
        tracking_id="fs3",
    )
    asyncio.run(hook.before_tool_call(ev_move))
    assert ev_move.cancel_tool
    assert env.repo.get(g_folder2.grant_id).uses_remaining == 1


def test_aar_saved_to_knowledge_hook_and_nested_decide_call(
    env: _HookTestEnv, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from access_control import decisions as decisions_mod
    from access_control.standard_grants import standard_grants as real_standard_grants

    # Omit team_lead standard grants so both fn:conversations and fn:knowledge
    # rely on agent-side one-time grants in this test.
    monkeypatch.setattr(
        decisions_mod,
        "standard_grants",
        lambda team_id: [
            g for g in real_standard_grants(team_id) if g.subject.id != f"{team_id}/team_lead"
        ],
    )
    review = SimpleNamespace(
        review_id="rev-10",
        report_id="rep-10",
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        person_id=OWNER.person_id,
    )
    lead = env.make_agent(agent_type=LEAD_TYPE, lead=True, reviews={"rev-10": review})
    hook = AccessDecisionHook(lead)
    args = {
        "review_id": "rev-10",
        "status": "saved_to_knowledge",
        "decision_summary": "Save it",
        "knowledge_page": "team/lessons",
        "knowledge_body": "Body text",
    }

    # 1. Missing fn:knowledge -> hook refuses before spending one-time fn:conversations.
    g_conv = env.grant_tool(lead, "fn:conversations", level=AccessLevel.WRITE)
    ev1 = env.make_hook_event(
        "resolve_after_action_report_review", args, tool_use_id="a1", tracking_id="as1"
    )
    asyncio.run(hook.before_tool_call(ev1))
    assert ev1.cancel_tool
    assert json.loads(ev1.cancel_tool)["tool_id"] == "fn:knowledge"
    assert env.repo.get(g_conv.grant_id).uses_remaining == 1

    # 2. Grant one-time fn:knowledge -> hook spends both once, nested decide_call reuses op_id,
    # and a mid-call block still denies fresh and logs event=unplanned_in_tool_decision.
    g_know = env.grant_tool(lead, "fn:knowledge", level=AccessLevel.WRITE)
    ev2 = env.make_hook_event(
        "resolve_after_action_report_review", args, tool_use_id="a2", tracking_id="as2"
    )

    async def _run_aar() -> None:
        await hook.before_tool_call(ev2)
        assert not ev2.cancel_tool
        assert env.repo.get(g_conv.grant_id).uses_remaining == 0
        assert env.repo.get(g_know.grant_id).uses_remaining == 0
        # Nested in-tool decide_call for knowledge_write inherits active op_id and reuses it.
        nested = decide_call(lead, "knowledge_write", {"page": "team/lessons"})
        assert nested is not None and nested.allowed
        assert env.repo.get(g_know.grant_id).uses_remaining == 0
        assert "event=unplanned_in_tool_decision" not in caplog.text

        # Mid-call block causes nested decide_call to refuse and log unplanned_in_tool_decision.
        env.block_target(lead, kind=TargetKind.TOOL, target_id="fn:knowledge", level=AccessLevel.WRITE)
        nested_blocked = decide_call(lead, "knowledge_write", {"page": "team/lessons"})
        assert nested_blocked is not None and not nested_blocked.allowed
        assert "event=unplanned_in_tool_decision" in caplog.text
        hook.after_tool_call(ev2)

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        asyncio.run(_run_aar())


def test_execution_job_and_ssh_held_access_refused_before_spending_one_time(tmp_path: Path) -> None:
    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    drop_active_tool_calls()
    try:
        instance = execution_instance(tmp_path, authorization_enabled=True)
        config_path = instance.config_path
        storage = instance.config.resolve_manager_storage_settings()
        signed = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-exec")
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
        worker = SimpleNamespace(
            id="agent-exec",
            named_agent_type=WORKER_TYPE,
            team_id=TEAM,
            is_team_lead=False,
            access_role="worker",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=task_manager,
            instance_root=str(tmp_path),
            instance_config_path=str(config_path),
            work_id=signed.bound_to.request_id,
        )
        repo = AccessRepository(storage)
        cedar = CedarAccessClient(binary=str(BINARY))
        try:
            service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM)
            g_exec = service.grant_by_person(
                OWNER,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                    target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
                    level=AccessLevel.WRITE,
                    lifetime=GrantLifetime.ONE_TIME,
                    task_id=worker.work_id,
                    uses_remaining=1,
                    for_person_id=OWNER.person_id,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    created_at_utc=NOW,
                ),
            )
            # 1. create_execution_job(activate=True) refuses without spending one-time fn:execution_control.
            decision = decide_call(
                worker,
                "create_execution_job",
                {"revision_id": "rev-1", "activate": True},
                operation_id="tool_call:exec1",
            )
            assert decision is not None and not decision.allowed
            assert repo.get(g_exec.grant_id).uses_remaining == 1

            # 2. Seed a HELD_ACCESS SSH session in the execution store.
            exec_repo = create_execution_control_repository(storage)
            owner_scope = OwnerScopeV1(
                scope_kind=OwnerScopeKind.USER, owner_id=OWNER.person_id, team_id=TEAM
            )
            target = SSHConnectionTargetV1(
                host="10.0.0.5",
                port=22,
                username="deploy",
                host_key_algorithm="ssh-ed25519",
                host_key_fingerprint=host_key_fingerprint(),
                credential_binding_id="cred-1",
            )
            held_act = ActivationRecordV2.build(
                kind=ExecutionActivationKind.SSH_CONNECT,
                resource_id="sess-held",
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
            held_session = InteractiveSessionV1(
                session_id="sess-held",
                owner=owner_scope,
                target=target,
                target_digest=target.calculate_digest(),
                status=InteractiveSessionStatus.PENDING,
                connect_activation=held_act,
            )
            exec_repo.create_interactive_session(held_session)

            # HELD_ACCESS refuses before spending the one-time grant across all 9 SSH connect functions.
            for fn in sorted(_SSH_CONNECT_FUNCTIONS):
                refused = decide_call(
                    worker, fn, {"session_id": "sess-held"}, operation_id=f"tool_call:held-{fn}"
                )
                assert refused is not None and not refused.allowed, fn
            assert repo.get(g_exec.grant_id).uses_remaining == 1

            # Adding a task-bound (non-one-time) grant matching holder.task_id satisfies held access
            # without spending the one-time grant.
            service.grant_by_person(
                OWNER,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                    target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
                    level=AccessLevel.WRITE,
                    lifetime=GrantLifetime.TASK,
                    task_id=worker.work_id,
                    for_person_id=OWNER.person_id,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    created_at_utc=NOW,
                ),
            )
            allowed = decide_call(
                worker,
                "open_execution_ssh_session",
                {"session_id": "sess-held"},
                operation_id="tool_call:held-task-ok",
            )
            assert allowed is not None and allowed.allowed
            assert repo.get(g_exec.grant_id).uses_remaining == 1
        finally:
            cedar.close()
    finally:
        drop_active_tool_calls()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


def test_nested_tool_script_preserves_outer_frame_and_isolates_inner_operation_id(
    env: _HookTestEnv,
) -> None:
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

        with tool_script_call("outer-1"):
            # Cancelled inner call must NOT pop outer_frame.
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

            # Allowed inner call gets its own distinct operation_id and restores outer_frame on after_tool_call.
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


def test_structural_folder_planners_and_context_memory_boundary() -> None:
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

    # context_memory must never import call_access_checks (preserves acyclic import graph).
    tree = ast.parse((ROOT / "custom_tools/providers/context_memory.py").read_text(encoding="utf-8"))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "custom_agents.call_access_checks" not in imported
