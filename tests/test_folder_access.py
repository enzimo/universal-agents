"""Folder allow cache and multi-folder tool calls with one-time grants (custom_agents.folder_access, file_access).

Covers:
- folder allow cache never caches an allow that used a one-time grant on either
  the agent side or the person side, while still caching lasting allows;
- C05: ``file_access.move_file`` evaluates source and destination together so a
  move within one folder uses a one-time grant once, a move across two folders
  uses both needed grants in one all-or-nothing write, and a refused
  destination leaves the source grant untouched.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from custom_agents import access_runtime
from custom_agents.folder_access import decide_folder_use, forget_kept_answers
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_tools import file_access
from custom_tools.path_policy import PathPolicyError
from runtime_settings.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import context_signer, context_verify_keys
from tests.data_folder_support import store_data_folder
from tests.task_work_support import bind_task

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-folder-access"
OWNER = PersonPrincipal("owner-1", TEAM, ("owner",))
MEMBER = PersonPrincipal("member-1", TEAM, ("member",))
WORKER_TYPE = "WebResearchAgent"
WORKER_SUBJECT = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}")
MEMBER_SUBJECT = SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id)
NOW = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


def _folder_grant(subject: SubjectRefV1, folder_id: str, level: AccessLevel, **fields: Any) -> GrantV1:
    return GrantV1(
        grant_id="new",
        team_id=TEAM,
        subject=subject,
        target=TargetRefV1(kind=TargetKind.FOLDER, id=folder_id),
        level=level,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        created_at_utc=NOW,
        **fields,
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    forget_kept_answers()

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    reports = tmp_path / "reports"
    archive = tmp_path / "archive"
    locked = tmp_path / "locked"
    reports.mkdir()
    archive.mkdir()
    locked.mkdir()

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    store_data_folder(storage, "reports", reports, writable=True, team_id=TEAM)
    store_data_folder(storage, "archive", archive, writable=True, team_id=TEAM)
    store_data_folder(storage, "locked", locked, writable=True, team_id=TEAM)

    repo = AccessRepository(storage)
    cedar = CedarAccessClient(binary=str(BINARY))
    service = AccessService(store=repo, catalog=load_catalog(layout.root), cedar=cedar, team_id=TEAM)

    def make_agent(*, person: PersonPrincipal, task_id: str = "task-1") -> SimpleNamespace:
        signed_context = context_signer().issue(
            team_id=TEAM, person_id=person.person_id, person_roles=person.roles
        )
        meta = SimpleNamespace(
            gateway_context=SimpleNamespace(task_context=signed_context),
            conversation_id="conv-1",
            canonical_user_id=person.person_id,
        )
        task_manager = SimpleNamespace(
            storage_settings=storage,
            current_task_id=task_id,
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            terminal_callbacks=[],
            release_callbacks=[],
        )
        task_manager.add_task_terminal_callback = task_manager.terminal_callbacks.append
        task_manager.add_task_release_callback = task_manager.release_callbacks.append
        bind_task(task_id)
        return SimpleNamespace(
            id=f"agent-{WORKER_TYPE}",
            named_agent_type=WORKER_TYPE,
            team_id=TEAM,
            is_team_lead=False,
            access_role="worker",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=task_manager,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            work_id=signed_context.context.context_id,
        )

    yield SimpleNamespace(
        layout=layout,
        reports=reports,
        archive=archive,
        locked=locked,
        service=service,
        repo=repo,
        make_agent=make_agent,
    )
    cedar.close()
    access_runtime._runtime_access.cache_clear()
    forget_kept_answers()


def test_folder_allow_cache_never_caches_one_time_grants_on_either_side(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """F14 / A2: lasting folder allows cache, but agent-side and person-side one-time allows never cache."""

    # 1. Lasting grant IS cached.
    agent_owner = env.make_agent(person=OWNER, task_id="task-lasting")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/archive", AccessLevel.READ))
    first_lasting = decide_folder_use(agent_owner, "data/archive/a.txt", is_file=True, level=AccessLevel.READ)
    assert first_lasting is not None and first_lasting.allowed

    runtime_service = access_runtime.runtime_access(agent_owner).service
    assert runtime_service is not None
    with monkeypatch.context() as patch:
        def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("lasting folder allow should have been served from cache")

        patch.setattr(runtime_service, "decide_folders", fail_if_called)
        second_lasting = decide_folder_use(agent_owner, "data/archive/b.txt", is_file=True, level=AccessLevel.READ)
        assert second_lasting is not None and second_lasting.allowed

    # 2. Agent-side one-time grant is NOT cached.
    agent_once = env.make_agent(person=OWNER, task_id="task-agent-once")
    g_agent = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            WORKER_SUBJECT,
            "data/reports",
            AccessLevel.READ,
            for_person_id=OWNER.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_once.work_id,
            uses_remaining=1,
        ),
    )
    d1 = decide_folder_use(agent_once, "data/reports/q1.txt", is_file=True, level=AccessLevel.READ)
    assert d1 is not None and d1.allowed and d1.consumed_grant_ids == (g_agent.grant_id,)
    d2 = decide_folder_use(agent_once, "data/reports/q2.txt", is_file=True, level=AccessLevel.READ)
    assert d2 is not None and not d2.allowed

    # 3. Person-side one-time grant (with lasting agent grant) is NOT cached.
    agent_member = env.make_agent(person=MEMBER, task_id="task-person-once")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.READ))
    g_person = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports",
            AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    p1 = decide_folder_use(agent_member, "data/reports/q1.txt", is_file=True, level=AccessLevel.READ)
    assert p1 is not None and p1.allowed and p1.consumed_grant_ids == (g_person.grant_id,)
    assert env.repo.get(g_person.grant_id).uses_remaining == 0
    p2 = decide_folder_use(agent_member, "data/reports/q2.txt", is_file=True, level=AccessLevel.READ)
    assert p2 is not None and not p2.allowed


def test_move_file_within_one_folder_uses_person_or_agent_one_time_grant_once(env) -> None:
    """C05: move_file inside one folder spends that folder's one-time grant once (person side and agent side)."""

    # Case A: person-side one-time grant + lasting agent grant.
    agent_member = env.make_agent(person=MEMBER, task_id="task-move-person")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.WRITE))
    g_person = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports",
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    src = env.reports / "draft.txt"
    dst = env.reports / "final.txt"
    src.write_text("hello", encoding="utf-8")

    file_access.move_file(src, dst, agent=agent_member)
    assert not src.exists() and dst.read_text(encoding="utf-8") == "hello"
    assert env.repo.get(g_person.grant_id).uses_remaining == 0

    with pytest.raises(PathPolicyError) as exc_info:
        file_access.move_file(dst, env.reports / "again.txt", agent=agent_member)
    assert exc_info.value.reason_code == file_access.ACCESS_DENIED

    # Case B: agent-side one-time grant (admin person).
    agent_owner = env.make_agent(person=OWNER, task_id="task-move-agent")
    g_agent = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            WORKER_SUBJECT,
            "data/archive",
            AccessLevel.WRITE,
            for_person_id=OWNER.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_owner.work_id,
            uses_remaining=1,
        ),
    )
    src2 = env.archive / "old.txt"
    dst2 = env.archive / "new.txt"
    src2.write_text("archived", encoding="utf-8")

    file_access.move_file(src2, dst2, agent=agent_owner)
    assert not src2.exists() and dst2.read_text(encoding="utf-8") == "archived"
    assert env.repo.get(g_agent.grant_id).uses_remaining == 0

    with pytest.raises(PathPolicyError) as exc_info2:
        file_access.read_text(dst2, agent=agent_owner)
    assert exc_info2.value.reason_code == file_access.ACCESS_DENIED


def test_move_file_across_two_folders_is_all_or_nothing_and_spends_both_once(env) -> None:
    """C05: move_file across two folders preserves source grant on refusal and consumes both together on allow."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-move-cross")
    g_src_agent = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            WORKER_SUBJECT,
            "data/reports",
            AccessLevel.WRITE,
            for_person_id=MEMBER.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    g_src_person = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports",
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    src = env.reports / "report.txt"
    src.write_text("cross-folder", encoding="utf-8")

    # Moving to a folder without access refuses and leaves both source one-time grants untouched.
    with pytest.raises(PathPolicyError) as exc_info:
        file_access.move_file(src, env.locked / "report.txt", agent=agent_member)
    assert exc_info.value.reason_code == file_access.ACCESS_DENIED
    assert src.exists()
    assert env.repo.get(g_src_agent.grant_id).uses_remaining == 1
    assert env.repo.get(g_src_person.grant_id).uses_remaining == 1

    # Now grant one-time access to data/archive on both sides; the cross-folder move consumes all four together.
    g_dst_agent = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            WORKER_SUBJECT,
            "data/archive",
            AccessLevel.WRITE,
            for_person_id=MEMBER.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    g_dst_person = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/archive",
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    dst = env.archive / "report.txt"
    file_access.move_file(src, dst, agent=agent_member)

    assert not src.exists() and dst.read_text(encoding="utf-8") == "cross-folder"
    for grant in (g_src_agent, g_src_person, g_dst_agent, g_dst_person):
        assert env.repo.get(grant.grant_id).uses_remaining == 0
