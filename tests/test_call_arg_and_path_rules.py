"""Unit tests for shared pure argument and path rules (custom_tools.call_arg_rules, custom_tools.path_rules)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from access_control.decisions import FolderCheck
from access_control.folders import DataFolder
from custom_messages.contracts.access_v2 import AccessLevel
from custom_messages.enums import AfterActionReportReviewStatus
from custom_tools.call_arg_rules import (
    KnowledgeLesson,
    is_report_site_kind,
    lesson_problem,
    lookup_pending_aar_review_for_lesson,
    parse_after_action_report_review_status,
    parse_bool_arg,
    resolve_python_env_slug,
)
from custom_tools.path_rules import (
    collect_folder_checks,
    plan_folder_checks,
)
from runtime_settings.instance_layout import InstanceLayout, workspace_scope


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
    tasks = SimpleNamespace(
        operations_runtime=_Runtime(),
        get_after_action_report_review=lambda rid, person_id=None: reviews.get(rid),
        get_after_action_report_review_by_report_id=lambda rep, person_id=None: None,
    )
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

    review, err = lookup_pending_aar_review_for_lesson(
        agent, person_id="person-a", review_id="rev-other", report_id=""
    )
    assert review is None and err is not None and err["error_code"] == "review_person_mismatch"


def test_plan_folder_checks_matches_collect_and_aborts_on_invalid_sibling(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.workspaces_dir.mkdir(parents=True)
    scope = workspace_scope(layout.workspaces_dir, "person-a")
    scope.home.mkdir(parents=True)
    data_dir = tmp_path / "shared_data"
    data_dir.mkdir()
    data_file = data_dir / "note.txt"
    data_file.write_text("hello", encoding="utf-8")
    data_folders = (DataFolder(name="reports", path=data_dir, writable=True),)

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
    assert planned == (
        FolderCheck(
            target_id="data/reports/note.txt",
            is_file=True,
            level=AccessLevel.READ,
            hand_on_for_task=True,
        ),
    )
    assert planned == tuple(collected)

    # An invalid sibling (outside workspace / NUL byte / backslash in folder id) returns ().
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    assert (
        plan_folder_checks(
            ((data_file, False, True), (outside, False, True)),
            scope=scope,
            layout=layout,
            data_folders=data_folders,
        )
        == ()
    )
    assert (
        plan_folder_checks(
            ((data_file, False, True), ("bad\x00path.txt", False, True)),
            scope=scope,
            layout=layout,
            data_folders=data_folders,
        )
        == ()
    )
    assert (
        plan_folder_checks(
            ((data_dir / "bad\\name.txt", False, True),),
            scope=scope,
            layout=layout,
            data_folders=data_folders,
        )
        == ()
    )
