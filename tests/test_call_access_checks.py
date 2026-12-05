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

import ast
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
from access_control.decisions import AccessService, FolderCheck, OperationCheck
from access_control.entities import PersonPrincipal
from access_control.folders import covers
from custom_agents import access_runtime, folder_access
from custom_agents.access_runtime import (
    AccessDecisionHook,
    decide_call,
    tool_call_identity_key,
)
from custom_agents.call_access_checks import (
    UNCONFINED_RESOLUTION,
    extra_operation_checks,
    folder_checks_for_call,
    has_folder_checks,
)
from custom_agents.code_access import code_access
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
from custom_messages.enums import MessageMetaType
from custom_tools import file_access, non_interactive_file_tools, single_page_site_tools
from custom_tools.call_arg_rules import parse_bool_arg
from custom_tools.local_media_context_tool import load_local_media_for_model_context
from custom_tools.non_interactive_shell import shell
from custom_tools.providers import runtime_settings as runtime_settings_tools
from custom_tools.python_env_tool import python_env
from custom_tools.runtime_context import (
    active_tool_call,
    set_agent_ref,
    task_work,
    tool_call_grants,
    tool_call_scope,
)
from custom_tools.user_attachment_tools import inspect_user_attachment
from custom_tools.web_research_artifact_tools import web_artifact_inspect
from runtime_settings.instance_layout import InstanceLayout, workspace_scope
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


def test_extra_operation_checks_normalization_and_bool_coercion() -> None:
    """C02 + C05: mixed-case, whitespace, string 'false', and input-only guards match the tools."""

    catalog = load_catalog()

    # Boolean coercion
    assert parse_bool_arg("false") is False
    assert parse_bool_arg(" FALSE ") is False
    assert parse_bool_arg("0") is False
    assert parse_bool_arg("no") is False
    assert parse_bool_arg("off") is False
    assert parse_bool_arg("") is False
    assert parse_bool_arg("true") is True
    assert parse_bool_arg("True") is True
    assert parse_bool_arg("1") is True

    # shell
    assert extra_operation_checks(catalog, "shell", {"command": "id", "unconfined": True}) == (
        OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),
    )
    assert extra_operation_checks(catalog, "shell", {"command": "id", "unconfined": "false"}) == ()
    assert extra_operation_checks(catalog, "shell", {"command": "id", "unconfined": "0"}) == ()
    assert extra_operation_checks(catalog, "shell", {"command": None, "unconfined": True}) == ()

    # python_env mixed-case and whitespace
    assert extra_operation_checks(
        catalog, "python_env", {"action": " Install ", "unconfined": True}
    ) == (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)
    assert extra_operation_checks(
        catalog, "python_env", {"action": "RUN", "unconfined": "true"}
    ) == (OperationCheck(resolution=UNCONFINED_RESOLUTION, hand_on_for_task=True),)
    assert extra_operation_checks(
        catalog, "python_env", {"action": "run", "unconfined": "false"}
    ) == ()
    assert extra_operation_checks(
        catalog, "python_env", {"action": "create", "unconfined": True}
    ) == ()
    assert extra_operation_checks(
        catalog, "python_env", {"action": "run", "env_name": "---", "unconfined": True}
    ) == ()

    # resolve_after_action_report_review mixed-case, whitespace, and input-only guards
    valid_args = {
        "review_id": "rev-1",
        "status": " Saved_To_Knowledge ",
        "decision_summary": "Keep lesson",
        "knowledge_page": "team/release-lessons",
        "knowledge_body": "Always check one-time grants.",
    }
    checks = extra_operation_checks(catalog, "resolve_after_action_report_review", valid_args)
    assert len(checks) == 1
    assert checks[0].resolution.tool_id == "fn:knowledge"
    assert checks[0].resolution.level is AccessLevel.WRITE
    assert checks[0].hand_on_for_task is True

    # Missing knowledge_body, knowledge_page, decision_summary, or review/report id skips extra check
    assert extra_operation_checks(
        catalog, "resolve_after_action_report_review", {**valid_args, "knowledge_body": "  "}
    ) == ()
    assert extra_operation_checks(
        catalog, "resolve_after_action_report_review", {**valid_args, "knowledge_page": ""}
    ) == ()
    assert extra_operation_checks(
        catalog, "resolve_after_action_report_review", {**valid_args, "decision_summary": " "}
    ) == ()
    assert extra_operation_checks(
        catalog, "resolve_after_action_report_review", {**valid_args, "review_id": "", "report_id": ""}
    ) == ()


def test_folder_check_parity_with_real_tools(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """C01: every FolderCheck issued by real file-using tools is predicted by folder_checks_for_call."""

    agent = env.make_agent(task_id="task-parity")
    scope = workspace_scope(env.layout.workspaces_dir, OWNER.person_id)
    scope.home.mkdir(parents=True, exist_ok=True)
    sample_file = scope.home / "notes.txt"
    sample_file.write_text("hello\n", encoding="utf-8")
    move_src = scope.home / "src.txt"
    move_src.write_text("move me\n", encoding="utf-8")
    move_dst = scope.home / "dst.txt"
    yaml_file = scope.home / "overrides.yaml"
    yaml_file.write_text("agent_types: {}\n", encoding="utf-8")
    spec_file = scope.home / "stats.json"
    spec_file.write_text("{}\n", encoding="utf-8")
    research_dir = scope.home / "research" / "run-1"
    research_dir.mkdir(parents=True, exist_ok=True)
    research_file = research_dir / "manifest.json"
    research_file.write_text('{"files": []}\n', encoding="utf-8")

    # Record every FolderCheck passed into decide_folders_use while allowing the tool to run.
    recorded: list[FolderCheck] = []
    real_decide = folder_access.decide_folders_use

    def spy_decide(target_agent: Any, checks: Any):
        recorded.extend(checks)
        return real_decide(target_agent, checks)

    monkeypatch.setattr(folder_access, "decide_folders_use", spy_decide)

    def assert_exact_parity(function: str, arguments: dict[str, Any], runner) -> None:
        recorded.clear()
        assert has_folder_checks(function)
        predicted = folder_checks_for_call(agent, OWNER.person_id, function, arguments)
        assert predicted, f"{function} should predict at least one FolderCheck"
        runner()
        assert recorded, f"{function} should have invoked decide_folders_use"
        for actual in recorded:
            assert actual in predicted, f"{function}: actual {actual} not in predicted {predicted}"

    set_agent_ref(agent)
    with task_work("task-parity"):
        assert_exact_parity(
            "file_read",
            {"path": str(sample_file)},
            lambda: non_interactive_file_tools.file_read(str(sample_file)),
        )
        assert_exact_parity(
            "file_write",
            {"path": str(scope.home / "written.txt"), "content": "ok"},
            lambda: non_interactive_file_tools.file_write(str(scope.home / "written.txt"), "ok"),
        )
        assert_exact_parity(
            "file_move",
            {"source": str(move_src), "destination": str(move_dst), "keep_original": True},
            lambda: non_interactive_file_tools.file_move(str(move_src), str(move_dst), keep_original=True),
        )
        assert_exact_parity(
            "workspace_file_link",
            {"path": str(sample_file)},
            lambda: non_interactive_file_tools.workspace_file_link(str(sample_file)),
        )
        monkeypatch.setattr(runtime_settings_tools, "_runtime_settings_config", lambda _agent: SimpleNamespace())
        monkeypatch.setattr(
            runtime_settings_tools,
            "_control_llm_override_path",
            lambda _agent, _cfg: env.layout.control_dir / "llm_overrides.yaml",
        )
        assert_exact_parity(
            "validate_llm_overrides_yaml",
            {"path": str(yaml_file)},
            lambda: runtime_settings_tools.validate_llm_overrides_yaml(path=str(yaml_file)),
        )
        assert_exact_parity(
            "publish_single_page_site",
            {"site_kind": "report", "site_spec_path": str(spec_file)},
            lambda: single_page_site_tools.publish_single_page_site(
                site_kind="report", site_spec_path=str(spec_file)
            ),
        )
        assert_exact_parity(
            "load_local_media_for_model_context",
            {"path": str(sample_file)},
            lambda: load_local_media_for_model_context(path=str(sample_file)),
        )
        assert_exact_parity(
            "inspect_user_attachment",
            {"path": str(sample_file)},
            lambda: inspect_user_attachment(path=str(sample_file)),
        )
        assert_exact_parity(
            "web_artifact_inspect",
            {"path": str(research_file), "action": "stat"},
            lambda: web_artifact_inspect(path=str(research_file), action="stat"),
        )
        assert_exact_parity(
            "web_artifact_inspect",
            {"path": str(research_dir), "action": "stat"},
            lambda: web_artifact_inspect(path=str(research_dir), action="stat"),
        )

        # notify_user attachment check parity via file_access.check_readable_paths
        recorded.clear()
        notify_args = {"message": "see file", "attachments": [{"path": str(sample_file)}]}
        predicted_notify = folder_checks_for_call(agent, OWNER.person_id, "notify_user", notify_args)
        assert predicted_notify
        file_access.check_readable_paths([str(sample_file)], agent=agent)
        assert recorded and all(actual in predicted_notify for actual in recorded)

        # python_env list parity (root locate + list_directory)
        (scope.home / "python_envs").mkdir(exist_ok=True)
        assert_exact_parity(
            "python_env",
            {"action": "list"},
            lambda: python_env(action="list", tool_context=SimpleNamespace(invocation_state={})),
        )

        # plan_team_skill_change draft_path status + skill_scans write parity
        draft_dir = scope.home / "draft_skill"
        draft_dir.mkdir(exist_ok=True)
        recorded.clear()
        predicted_skill = folder_checks_for_call(
            agent, OWNER.person_id, "plan_team_skill_change", {"draft_path": str(draft_dir)}
        )
        assert len(predicted_skill) == 2
        file_access.status(str(draft_dir), agent=agent)
        assert recorded and all(actual in predicted_skill for actual in recorded)
        assert any(
            check.level is AccessLevel.WRITE
            and check.is_file is False
            and check.hand_on_for_task is True
            and covers(check.target_id, f"{check.target_id}/skill_install_1.json")
            for check in predicted_skill
        )

        # Research artifact writers predict write on home/research covering any child artifact dir
        for fn in (
            "capture_web_screenshot",
            "searxng",
            "brave_web_search_artifact",
            "brave_llm_context_artifact",
        ):
            preds = folder_checks_for_call(agent, OWNER.person_id, fn, {})
            assert len(preds) == 1
            assert preds[0].level is AccessLevel.WRITE
            assert preds[0].is_file is False
            assert preds[0].hand_on_for_task is True
            assert covers(preds[0].target_id, f"{preds[0].target_id}/task-1/artifact-1")

        # Local path-policy rejections return () so bad inputs never spend grants early
        assert folder_checks_for_call(agent, OWNER.person_id, "file_read", {"path": str(scope.home / ".env")}) == ()
        assert folder_checks_for_call(agent, OWNER.person_id, "file_read", {"path": "/etc/passwd"}) == ()
        assert folder_checks_for_call(
            agent, OWNER.person_id, "file_write", {"path": str(env.data_ro / "x.txt")}
        ) == ()
        assert folder_checks_for_call(
            agent,
            OWNER.person_id,
            "file_move",
            {"source": str(sample_file), "destination": str(env.data_ro / "x.txt")},
        ) == ()
        assert folder_checks_for_call(
            agent,
            OWNER.person_id,
            "notify_user",
            {"message": "hi", "attachments": [{"path": str(sample_file)}, {"path": ""}]},
        ) == ()


def test_unplanned_in_tool_decision_logs_structured_warning(env, caplog: pytest.LogCaptureFixture) -> None:
    """C04: a post-spend in-tool refusal or second one-time consumption logs event=unplanned_in_tool_decision."""

    agent = env.make_agent(task_id="task-warn")
    set_agent_ref(agent)
    with task_work("task-warn"):
        access = access_runtime.runtime_access(agent)
        principal, person, task_id = access_runtime.task_access(agent, access)
        identity_key = tool_call_identity_key(
            team_id=access.team_id, principal=principal, person=person
        )
        # Grant one-time data folder access to simulate a second unpredicted consumption,
        # and leave code:unconfined ungranted to simulate an unpredicted refusal.
        g_folder = env.service.grant_by_person(
            OWNER,
            _grant(
                WORKER_SUBJECT,
                TargetRefV1(kind=TargetKind.FOLDER, id="data/shared_rw"),
                AccessLevel.READ,
                task_id=agent.context_id,
            ),
        )
        with tool_call_scope(task_id, function_name="custom_unplanned_tool") as scope:
            from custom_tools.runtime_context import remember_tool_call_grants

            remember_tool_call_grants(scope.call_token, identity_key, ("grant-primary-spent",))
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
                # 1. Unpredicted in-tool folder consumption -> outcome=consumed
                decisions = folder_access.decide_folders_use(
                    agent,
                    (FolderCheck(target_id="data/shared_rw/a.txt", is_file=True, level=AccessLevel.READ),),
                )
                assert decisions is not None and decisions[0].allowed
                # 2. Unpredicted in-tool code:unconfined refusal -> outcome=refused
                with pytest.raises(PermissionError):
                    code_access(
                        agent,
                        workspace_scope(env.layout.workspaces_dir, OWNER.person_id),
                        tool_id="code:shell",
                        unconfined=True,
                    )

    messages = [record.getMessage() for record in caplog.records if "event=unplanned_in_tool_decision" in record.getMessage()]
    assert len(messages) == 2
    assert any(
        "function=custom_unplanned_tool" in msg
        and "outcome=consumed" in msg
        and f"consumed={g_folder.grant_id}" in msg
        and "call_spent=grant-primary-spent" in msg
        for msg in messages
    )
    assert any(
        "function=custom_unplanned_tool" in msg
        and "tool_id=code:unconfined" in msg
        and "outcome=refused" in msg
        and "grant-primary-spent" in msg
        for msg in messages
    )


def test_structural_secondary_operation_tools_are_covered_in_call_access_checks() -> None:
    """C04: every @tool module calling code_access(unconfined=...) or save_review_lesson is covered."""

    catalog = load_catalog()
    sources = {
        "shell": (
            ROOT / "custom_tools/non_interactive_shell.py",
            "code_access",
            {"command": "echo hi", "unconfined": True},
        ),
        "python_env": (
            ROOT / "custom_tools/python_env_tool.py",
            "execute_non_interactive_command",
            {"action": "run", "unconfined": True},
        ),
        "resolve_after_action_report_review": (
            ROOT / "custom_tools/providers/context_memory.py",
            "save_review_lesson",
            {
                "review_id": "rev-1",
                "status": "saved_to_knowledge",
                "decision_summary": "done",
                "knowledge_page": "team/lessons",
                "knowledge_body": "body",
            },
        ),
    }

    # Verify every production file under custom_tools/ calling code_access or save_review_lesson is accounted for.
    expected_files = {
        ROOT / "custom_tools/non_interactive_shell.py",
        ROOT / "custom_tools/providers/context_memory.py",
    }
    found_files: set[Path] = set()
    for py_file in sorted((ROOT / "custom_tools").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
                if name in {"code_access", "save_review_lesson"}:
                    found_files.add(py_file)
    assert found_files == expected_files

    for fn_name, (path, marker, sample_args) in sources.items():
        assert marker in path.read_text(encoding="utf-8")
        assert extra_operation_checks(catalog, fn_name, sample_args), f"{fn_name} missing from extra_operation_checks"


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


def test_aar_saved_to_knowledge_input_guard_and_nested_reuse_and_midcall_block(
    env, caplog: pytest.LogCaptureFixture
) -> None:
    """C05 + C06: bad input leaves fn:knowledge unspent; valid call spends once and reuses; mid-call block refuses."""

    # Non-member person holds one-time grants on the person side so fn:conversations and fn:knowledge consume.
    lead = env.make_agent(lead=True, task_id="task-aar", person=GUEST)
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
