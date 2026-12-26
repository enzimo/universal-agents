"""Unit tests for shared cycle-free argument and path rules (access_control.call_arg_rules, custom_tools.path_rules)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from access_control.decisions import FolderCheck
from access_control.folders import DataFolder
from custom_messages.contracts.access_v2 import AccessLevel
from custom_messages.enums import AfterActionReportReviewStatus
from access_control.call_arg_rules.common import (
    parse_bool_arg,
    parse_json_string_list,
)
from access_control.call_arg_rules.knowledge_aar import (
    KnowledgeLesson,
    aar_review_matches_person,
    is_report_site_kind,
    lesson_problem,
    lookup_pending_aar_review_for_lesson,
    normalize_site_kind,
    parse_after_action_report_review_status,
)
from access_control.call_arg_rules.python_env import resolve_python_env_slug
from custom_tools.path_rules import PERSON_WORKSPACE_DENIED, SENSITIVE_PATH_DENIED, WORKSPACE_PATH_DENIED, collect_folder_checks, ensure_allowed_path_in_scope, plan_folder_checks, plan_folder_checks_detailed
from access_control.decisions import PlannedFolderChecks
from ua_kernel.ports.folder_sandbox import PathPolicyError
from ua_kernel.instance_layout import InstanceLayout, workspace_scope


def test_parse_bool_arg_handles_string_and_numeric_values() -> None:
    assert parse_bool_arg(True) is True
    assert parse_bool_arg(False) is False
    assert parse_bool_arg(None, default=True) is True
    assert parse_bool_arg(None, default=False) is False
    for truthy in ("true", "TRUE", " 1 ", "yes", "on", "t", "y", 1):
        assert parse_bool_arg(truthy) is True
    for falsy in ("false", "FALSE", " 0 ", "no", "off", "f", "n", "", 0):
        assert parse_bool_arg(falsy, default=True) is False
    assert parse_bool_arg("unrecognized", default=False) is False
    assert parse_bool_arg("unrecognized", default=True) is True


def test_resolve_python_env_slug_and_site_kind_and_aar_status() -> None:
    assert resolve_python_env_slug("My Env/1", context_id=None) == "My-Env-1"
    with pytest.raises(ValueError, match="letter or number"):
        resolve_python_env_slug("...", context_id=None)
    with pytest.raises(ValueError, match="verified request"):
        resolve_python_env_slug("", context_id=None)
    assert resolve_python_env_slug("", context_id="ctx-123")

    assert normalize_site_kind(" How-To ") == "how_to"
    assert normalize_site_kind("") == "article"
    assert is_report_site_kind("report") is True
    assert is_report_site_kind(" REPORT ") is True
    assert is_report_site_kind("article") is False

    assert parse_after_action_report_review_status(" Saved_To_Knowledge ") is (
        AfterActionReportReviewStatus.SAVED_TO_KNOWLEDGE
    )
    assert parse_after_action_report_review_status("unknown") is None

    lesson = KnowledgeLesson(page="team/lessons", body="Body text")
    assert lesson_problem(True, lesson) == ""
    assert lesson_problem(False, lesson)
    assert lesson_problem(True, KnowledgeLesson())


def test_lookup_pending_aar_review_for_lesson_checks_status_and_person() -> None:
    class _Runtime:
        def run_sync(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    reviews = {
        "rev-ok": SimpleNamespace(
            status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
            person_id="person-a",
        ),
        "rev-done": SimpleNamespace(
            status=AfterActionReportReviewStatus.SAVED_TO_KNOWLEDGE,
            person_id="person-a",
        ),
        "rev-other": SimpleNamespace(
            status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
            person_id="person-b",
        ),
    }
    tasks = SimpleNamespace(operations_runtime=_Runtime(), after_action_report_coordinator=SimpleNamespace(get_after_action_report_review=lambda rid, person_id=None: reviews.get(rid), get_after_action_report_review_by_report_id=lambda rep, person_id=None: None))
    agent = SimpleNamespace(task_manager=tasks)

    review, err = lookup_pending_aar_review_for_lesson(
        agent, person_id="person-a", review_id="rev-ok", report_id=""
    )
    assert review is reviews["rev-ok"] and err is None

    review, err = lookup_pending_aar_review_for_lesson(
        agent, person_id="person-a", review_id="rev-missing", report_id=""
    )
    assert review is None and err is not None and "not found" in err["error"]

    review, err = lookup_pending_aar_review_for_lesson(
        agent, person_id="person-a", review_id="rev-done", report_id=""
    )
    assert review is None and err is not None and "already resolved" in err["error"]

    # Person matching is a shared predicate so save_review_lesson still logs
    # event=aar_knowledge_person_mismatch on the tool path.
    review, err = lookup_pending_aar_review_for_lesson(
        agent, person_id="person-a", review_id="rev-other", report_id=""
    )
    assert review is reviews["rev-other"] and err is None
    assert aar_review_matches_person(reviews["rev-ok"], "person-a") is True
    assert aar_review_matches_person(reviews["rev-other"], "person-a") is False


def test_plan_folder_checks_matches_collect_and_reports_invalid_sibling(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.workspaces_dir.mkdir(parents=True)
    scope = workspace_scope(layout.workspaces_dir, "person-a")
    scope.home.mkdir(parents=True)
    data_dir = tmp_path / "shared_data"
    data_dir.mkdir()
    data_file = data_dir / "note.txt"
    data_file.write_text("hello", encoding="utf-8")
    data_folders = (DataFolder(name="reports", path=data_dir, writable=True),)

    expected_check = FolderCheck(
        target_id="data/reports/note.txt",
        is_file=True,
        level=AccessLevel.READ,
        hand_on_for_task=True,
    )
    planned = plan_folder_checks(
        ((data_file, False, True),),
        scope=scope,
        layout=layout,
        data_folders=data_folders,
    )
    collected, _paths = collect_folder_checks(
        ((data_file.resolve(), False, True),),
        scope=scope,
        data_folders=data_folders,
    )
    assert planned == (expected_check,)
    assert planned == tuple(collected)

    # F4: An invalid sibling preserves every valid FolderCheck AND records the
    # local path-policy/syntax failure so the hook refuses before spending.
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    outside_plan = plan_folder_checks_detailed(
        ((data_file, False, True), (outside, False, True)),
        scope=scope,
        layout=layout,
        data_folders=data_folders,
    )
    assert isinstance(outside_plan, PlannedFolderChecks)
    assert outside_plan.checks == (expected_check,)
    assert outside_plan.invalid_reason is not None
    assert outside_plan.invalid_reason_code == WORKSPACE_PATH_DENIED

    sensitive_plan = plan_folder_checks_detailed(
        ((data_file, False, True), (layout.workspaces_dir / "team" / ".env", True, True)),
        scope=scope,
        layout=layout,
        data_folders=data_folders,
    )
    assert sensitive_plan.checks == (expected_check,)
    assert sensitive_plan.invalid_reason is not None
    assert sensitive_plan.invalid_reason_code == SENSITIVE_PATH_DENIED

    nul_plan = plan_folder_checks_detailed(
        ((data_file, False, True), ("bad\x00path.txt", False, True)),
        scope=scope,
        layout=layout,
        data_folders=data_folders,
    )
    assert nul_plan.checks == (expected_check,)
    assert nul_plan.invalid_reason is not None

    backslash_plan = plan_folder_checks_detailed(
        ((data_dir / "bad\\name.txt", False, True),),
        scope=scope,
        layout=layout,
        data_folders=data_folders,
    )
    assert backslash_plan.checks == ()
    assert backslash_plan.invalid_reason is not None


def test_shared_attachment_and_ssh_bundle_arg_parsers() -> None:
    from custom_messages.contracts.attachment_paths import extract_attachment_paths

    paths, err = extract_attachment_paths('[{"path": "a.txt"}, {"path": ""}, {"path": "b.txt"}]')
    assert err is None
    assert paths == [(0, "a.txt"), (2, "b.txt")]

    paths_map, err_map = extract_attachment_paths({"path": "single.txt"})
    assert err_map is None
    assert paths_map == [(0, "single.txt")]

    paths_str, err_str = extract_attachment_paths("bare.txt")
    assert err_str is None
    assert paths_str == [(0, "bare.txt")]

    paths_sparse, err_sparse = extract_attachment_paths([{"path": "ok.txt"}, 123, {"path": "  "}, "c.txt"])
    assert err_sparse is None
    assert paths_sparse == [(0, "ok.txt"), (3, "c.txt")]

    paths_bad, err_bad = extract_attachment_paths("[invalid-json")
    assert paths_bad == [] and err_bad is not None

    assert parse_json_string_list('["a.txt", "b.txt"]') == ("a.txt", "b.txt")
    assert parse_json_string_list("") == ()
    with pytest.raises(ValueError, match="paths_json"):
        parse_json_string_list('{"not": "list"}')


def test_shell_and_python_env_refuse_other_person_folder_even_with_authorization_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: shell work_dir/path tokens and python_env paths refuse another person's folder with auth on."""

    from custom_tools import non_interactive_shell, python_env_tool
    from custom_tools.runtime_context import set_agent_ref

    layout = InstanceLayout.at(tmp_path / "instance")
    alice_dir = layout.workspaces_dir / "users" / "alice"
    bob_dir = layout.workspaces_dir / "users" / "bob"
    alice_dir.mkdir(parents=True)
    bob_dir.mkdir(parents=True)
    (bob_dir / "secret.txt").write_text("private", encoding="utf-8")

    agent = SimpleNamespace(
        id="agent-1",
        workspace_dir=str(layout.workspaces_dir),
        instance_root=str(layout.root),
        authorization_config={"enabled": True},
        task_manager=None,
    )
    monkeypatch.setattr("custom_tools.workspace_scope.task_person_id", lambda _a: "alice")
    set_agent_ref(agent)
    try:
        with pytest.raises(PathPolicyError) as work_dir_exc:
            non_interactive_shell._resolve_work_dir(str(alice_dir), str(bob_dir))
        assert work_dir_exc.value.reason_code == PERSON_WORKSPACE_DENIED

        with pytest.raises(PathPolicyError) as token_exc:
            non_interactive_shell._validate_command_path_tokens(
                f"cat {bob_dir / 'secret.txt'}", cwd=str(alice_dir)
            )
        assert token_exc.value.reason_code == PERSON_WORKSPACE_DENIED

        env_dir = alice_dir / "python_envs" / "demo"
        env_dir.mkdir(parents=True)
        with pytest.raises(PathPolicyError) as env_exc:
            python_env_tool._resolve_env_path(env_dir, str(bob_dir / "secret.txt"), default=".")
        assert env_exc.value.reason_code == PERSON_WORKSPACE_DENIED
    finally:
        set_agent_ref(None)


def test_ensure_allowed_path_loads_data_folders_lazily_only_outside_workspace(
    tmp_path: Path,
) -> None:
    """C10: in-workspace paths never invoke the data-folder loader."""

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.workspaces_dir.mkdir(parents=True)
    scope = workspace_scope(layout.workspaces_dir, "person-a")
    scope.home.mkdir(parents=True)
    inside = scope.home / "notes.txt"
    inside.write_text("ok", encoding="utf-8")
    data_dir = tmp_path / "ext_data"
    data_dir.mkdir()
    outside = data_dir / "report.txt"
    outside.write_text("ext", encoding="utf-8")

    calls = 0

    def loader() -> tuple[DataFolder, ...]:
        nonlocal calls
        calls += 1
        return (DataFolder(name="reports", path=data_dir, writable=False),)

    assert ensure_allowed_path_in_scope(
        inside, scope=scope, layout=layout, data_folders=loader, for_write=False
    ) == inside.resolve()
    assert calls == 0

    assert ensure_allowed_path_in_scope(
        outside, scope=scope, layout=layout, data_folders=loader, for_write=False
    ) == outside.resolve()
    assert calls == 1


def test_aar_save_lesson_logs_person_mismatch_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C11: context_memory._save_lesson preserves save_review_lesson's mismatch warning log."""

    from custom_tools.providers import context_memory

    class _Runtime:
        def run_sync(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    review = SimpleNamespace(
        review_id="rev-9",
        report_id="rep-9",
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        person_id="person-b",
    )
    tasks = SimpleNamespace(operations_runtime=_Runtime(), after_action_report_coordinator=SimpleNamespace(get_after_action_report_review=lambda rid, person_id=None: review if rid == "rev-9" else None, get_after_action_report_review_by_report_id=lambda rep, person_id=None: None))
    agent = SimpleNamespace(task_manager=tasks)
    monkeypatch.setattr(context_memory, "_current_private_history_owner", lambda _a: "person-a")
    monkeypatch.setattr(
        "custom_tools.providers.knowledge.knowledge_actor",
        lambda _a: SimpleNamespace(work_person_id="person-a", task_id="task-9"),
    )

    with caplog.at_level(logging.WARNING, logger="custom_agents.after_action_report_knowledge"):
        result = context_memory._save_lesson(
            agent,
            KnowledgeLesson(page="team/lessons", body="Body"),
            review_id="rev-9",
            report_id="rep-9",
        )

    assert result["error_code"] == "review_person_mismatch"
    assert "event=aar_knowledge_person_mismatch" in caplog.text
    assert "review_id=rev-9" in caplog.text
    assert "report_id=rep-9" in caplog.text
    assert "task_id=task-9" in caplog.text


@pytest.mark.parametrize(
    "command",
    [
        "curl [::1]:8080",
        "nc [::1]:8080",
        "curl [::]:8080",
        "curl [0000::1]:8080",
        "curl [::1%lo]:8080",
        "ssh user@[::1]:2222",
        "curl [::ffff:127.0.0.1]:8080",
        "curl http://[::ffff:127.0.0.1]:8080/health",
        "curl http://[::ffff:0.0.0.0]:8080/",
        "curl http://api.localhost:8080/status",
        "curl api.localhost:8080",
    ],
)
def test_loopback_target_blocks_bracketed_ipv6_mapped_and_localhost_subdomains(command: str) -> None:
    from access_control.call_arg_rules.shell import loopback_target

    assert loopback_target(command)


@pytest.mark.parametrize(
    "command",
    [
        "curl [2001:db8::1]:443",
        "curl https://example.com:443/api",
        "echo http://[::1/malformed",
    ],
)
def test_loopback_target_allows_non_loopback_and_handles_malformed_url(command: str) -> None:
    from access_control.call_arg_rules.shell import loopback_target

    assert loopback_target(command) == ""
