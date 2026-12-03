"""Folder allow cache, tool-call one-time folder memory, and multi-folder tool calls.

Covers:
- folder allow cache never caches an allow that used a one-time grant on either
  the agent side or the person side, while still caching lasting allows (even
  when paired with a one-time folder in a single ``move_file`` call);
- C05: ``file_access.move_file`` evaluates source and destination together so a
  move within one folder uses a one-time grant once, a move across two folders
  uses both needed grants in one all-or-nothing write, and a refused
  destination leaves the source grant untouched;
- C09 / C12 / C15: tool-call-scoped one-time grant memory in
  ``custom_agents.folder_access`` (wired via ``AccessDecisionHook``
  ``BeforeToolCallEvent``/``AfterToolCallEvent``) remembers only the one-time
  grant ids spent by the active tool call and passes them as
  ``reusable_grant_ids`` to ``AccessService.decide_folders`` so repeat checks
  inside the same tool call still go through real Cedar (evaluating blocks,
  revocations, levels, and file-vs-folder scope fresh) without spending the
  same grant twice, drops memory on exit or error, and isolates calls, tasks,
  agents and people.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.models.model import Model

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from access_control.folders import person_folder_id
from custom_agents import access_runtime
from custom_agents.access_runtime import AccessDecisionHook
from custom_agents.folder_access import decide_folder_use, forget_kept_answers, tool_call_scope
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
from custom_tools import file_access
from custom_tools.local_media_context_tool import load_local_media_for_model_context
from custom_tools.path_policy import PathPolicyError
from custom_tools.runtime_context import set_agent_ref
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


def test_folder_allow_cache_single_file_share_does_not_open_sibling_file(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C13: a lasting single-file share caches only that file, never sibling files in the owner's folder."""

    owner_folder = person_folder_id(OWNER.person_id)
    owner_dir = env.layout.workspaces_dir / owner_folder
    owner_dir.mkdir(parents=True, exist_ok=True)
    shared_file = owner_dir / "x.txt"
    private_file = owner_dir / "y.txt"
    shared_file.write_text("shared-with-member", encoding="utf-8")
    private_file.write_text("PRIVATE to owner", encoding="utf-8")

    # Owner shares only x.txt (TargetKind.FILE) with MEMBER.
    env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FILE, id=f"{owner_folder}/x.txt"),
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="share one file",
        ),
    )
    agent_member = env.make_agent(person=MEMBER, task_id="task-c13-share")

    # Before reading x.txt, y.txt is refused.
    with pytest.raises(PathPolicyError) as before_exc:
        file_access.read_text(private_file, agent=agent_member)
    assert before_exc.value.reason_code == file_access.ACCESS_DENIED

    # Reading the shared file x.txt succeeds and caches x.txt alone.
    assert file_access.read_text(shared_file, agent=agent_member)[1] == "shared-with-member"

    # Immediately reading sibling y.txt must still be refused (not answered from x.txt's cache entry).
    with pytest.raises(PathPolicyError) as after_exc:
        file_access.read_text(private_file, agent=agent_member)
    assert after_exc.value.reason_code == file_access.ACCESS_DENIED

    # Repeat read of x.txt itself stays cached.
    runtime_service = access_runtime.runtime_access(agent_member).service
    assert runtime_service is not None
    with monkeypatch.context() as patch:
        def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("repeat read of the exact shared file should use the allow cache")

        patch.setattr(runtime_service, "decide_folders", fail_if_called)
        assert file_access.read_text(shared_file, agent=agent_member)[1] == "shared-with-member"


def test_folder_allow_cache_file_block_is_not_bypassed_by_sibling_read(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C13: reading an allowed sibling file does not let the 10-second cache bypass a single-file block."""

    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.READ))
    env.service.grant_by_person(OWNER, _folder_grant(MEMBER_SUBJECT, "data/reports", AccessLevel.READ))
    env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FILE, id="data/reports/b.txt"),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="block one file",
        ),
    )
    allowed_file = env.reports / "a.txt"
    blocked_file = env.reports / "b.txt"
    allowed_file.write_text("allowed-text", encoding="utf-8")
    blocked_file.write_text("blocked-secret", encoding="utf-8")

    agent_member = env.make_agent(person=MEMBER, task_id="task-c13-block")
    assert file_access.read_text(allowed_file, agent=agent_member)[1] == "allowed-text"

    # Reading the blocked sibling file immediately afterward must be refused by Cedar.
    with pytest.raises(PathPolicyError) as exc_info:
        file_access.read_text(blocked_file, agent=agent_member)
    assert exc_info.value.reason_code == file_access.ACCESS_DENIED
    assert "blocked" in str(exc_info.value)

    # Repeat read of a.txt itself stays cached, while an unrelated unblocked folder keeps folder-level caching.
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/archive", AccessLevel.READ))
    env.service.grant_by_person(OWNER, _folder_grant(MEMBER_SUBJECT, "data/archive", AccessLevel.READ))
    (env.archive / "one.txt").write_text("1", encoding="utf-8")
    (env.archive / "two.txt").write_text("2", encoding="utf-8")
    assert file_access.read_text(allowed_file, agent=agent_member)[1] == "allowed-text"
    assert file_access.read_text(env.archive / "one.txt", agent=agent_member)[1] == "1"

    runtime_service = access_runtime.runtime_access(agent_member).service
    assert runtime_service is not None
    with monkeypatch.context() as patch:
        def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("expected cache hit")

        patch.setattr(runtime_service, "decide_folders", fail_if_called)
        assert file_access.read_text(allowed_file, agent=agent_member)[1] == "allowed-text"
        assert file_access.read_text(env.archive / "two.txt", agent=agent_member)[1] == "2"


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


def test_move_file_from_one_time_to_lasting_folder_caches_only_lasting_folder(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C11: move_file from a one-time folder to a lasting folder caches only the lasting folder."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-move-mixed-cache")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.WRITE))
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/archive", AccessLevel.WRITE))
    env.service.grant_by_person(OWNER, _folder_grant(MEMBER_SUBJECT, "data/archive", AccessLevel.WRITE))
    g_reports = env.service.grant_by_person(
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
    src = env.reports / "mixed.txt"
    dst = env.archive / "mixed.txt"
    src.write_text("moved", encoding="utf-8")

    file_access.move_file(src, dst, agent=agent_member)
    assert not src.exists() and dst.read_text(encoding="utf-8") == "moved"
    assert env.repo.get(g_reports.grant_id).uses_remaining == 0

    runtime_service = access_runtime.runtime_access(agent_member).service
    assert runtime_service is not None
    with monkeypatch.context() as patch:
        def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("lasting destination folder should have been served from cache")

        patch.setattr(runtime_service, "decide_folders", fail_if_called)
        cached_archive = decide_folder_use(agent_member, "data/archive/other.txt", is_file=True, level=AccessLevel.WRITE)
        assert cached_archive is not None and cached_archive.allowed

    # The one-time source folder was NOT cached, so a follow-up check decides again and is refused.
    refused_reports = decide_folder_use(agent_member, "data/reports/other.txt", is_file=True, level=AccessLevel.WRITE)
    assert refused_reports is not None and not refused_reports.allowed


# Minimal valid 1x1 PNG bytes for testing load_local_media_for_model_context.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _ScriptedToolModel(Model):
    """Minimal Strands Model stub that invokes a scripted sequence of tool calls and finishes."""

    def __init__(self, steps: list[list[tuple[str, str, dict[str, Any]]]]) -> None:
        super().__init__()
        self._steps = list(steps)
        self.tool_results: list[dict[str, Any]] = []

    def update_config(self, **kwargs: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {}

    async def structured_output(self, output_model: Any, prompt: Any, system_prompt: Any = None, **kwargs: Any):
        raise NotImplementedError

    async def stream(self, messages: Any, tool_specs: Any = None, system_prompt: Any = None, **kwargs: Any):
        self.tool_results = [
            block["toolResult"]
            for message in messages
            for block in message.get("content", [])
            if isinstance(block, dict) and "toolResult" in block
        ]
        if not self._steps:
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "done"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        calls = self._steps.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        for name, tool_use_id, tool_input in calls:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": tool_use_id}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def test_tool_call_one_time_folder_memory_allows_local_media_once_and_refuses_second_call(env) -> None:
    """C09: load_local_media_for_model_context (status then read_bytes) succeeds once with a
    person-side one-time folder grant through AccessDecisionHook, and a second tool call is refused."""

    from strands import Agent

    agent_member = env.make_agent(person=MEMBER, task_id="task-media-once")
    agent_member.supports_image_input = True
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
    picture = env.reports / "picture.png"
    picture.write_bytes(_TINY_PNG)

    model = _ScriptedToolModel(
        [
            [("load_local_media_for_model_context", "call-media-1", {"path": str(picture)})],
            [("load_local_media_for_model_context", "call-media-2", {"path": str(picture)})],
        ]
    )
    strands_agent = Agent(
        model=model,
        tools=[load_local_media_for_model_context],
        hooks=[AccessDecisionHook(agent_member)],
        callback_handler=None,
    )

    set_agent_ref(agent_member)
    try:
        strands_agent("Load the picture twice.")
    finally:
        set_agent_ref(None)

    by_id = {result["toolUseId"]: result for result in model.tool_results}
    first_result = by_id["call-media-1"]
    second_result = by_id["call-media-2"]
    assert first_result["status"] == "success", first_result
    assert any("image" in block for block in first_result["content"]), first_result
    assert env.repo.get(g_person.grant_id).uses_remaining == 0

    assert second_result["status"] == "error", second_result
    second_text = "".join(block.get("text", "") for block in second_result["content"])
    assert "does not have read access to data/reports" in second_text


def test_tool_call_one_time_folder_memory_levels_subfolders_blocks_and_isolation(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: same/lower level and unblocked subfolders reuse tool-call memory; higher levels,
    blocked subfolders, other folders, other calls, other tasks and other people decide normally."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-scope-1")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.WRITE))
    g_read = env.service.grant_by_person(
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
    (env.reports / "sub").mkdir()
    (env.reports / "secret").mkdir()
    (env.reports / "a.txt").write_text("alpha", encoding="utf-8")
    (env.reports / "sub" / "b.txt").write_text("beta", encoding="utf-8")
    (env.reports / "secret" / "c.txt").write_text("classified", encoding="utf-8")
    # Block only data/reports/secret so subfolder reuse must still honor narrower blocks.
    env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/secret"),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="secret subfolder is blocked",
        ),
    )

    with tool_call_scope("task-scope-1", "call-read-1"):
        # First check (status) consumes the one-time READ grant.
        loc, entry = file_access.status(env.reports / "a.txt", agent=agent_member)
        assert entry is not None and loc.path == (env.reports / "a.txt").resolve()
        assert env.repo.get(g_read.grant_id).uses_remaining == 0

        # Repeat checks in the same tool call STILL go through AccessService.decide_folders
        # (with reusable_grant_ids) so blocks and revocations are evaluated fresh, without consuming again.
        runtime_service = access_runtime.runtime_access(agent_member).service
        assert runtime_service is not None
        seen_calls: list[frozenset[str]] = []
        real_decide_folders = runtime_service.decide_folders

        def spy_decide_folders(*args: Any, **kwargs: Any) -> Any:
            seen_calls.append(kwargs.get("reusable_grant_ids", frozenset()))
            return real_decide_folders(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(runtime_service, "decide_folders", spy_decide_folders)
            assert file_access.read_text(env.reports / "a.txt", agent=agent_member)[1] == "alpha"
            assert file_access.read_text(env.reports / "sub" / "b.txt", agent=agent_member)[1] == "beta"
        assert seen_calls == [frozenset({g_read.grant_id}), frozenset({g_read.grant_id})]

        # Subfolder with a block decides normally and is refused by Cedar.
        with pytest.raises(PathPolicyError) as blocked_exc:
            file_access.read_text(env.reports / "secret" / "c.txt", agent=agent_member)
        assert blocked_exc.value.reason_code == file_access.ACCESS_DENIED
        assert "blocked" in str(blocked_exc.value)

        # Higher level (WRITE > READ) decides normally and is refused.
        with pytest.raises(PathPolicyError) as higher_exc:
            file_access.write_text(env.reports / "a.txt", "overwrite", agent=agent_member)
        assert higher_exc.value.reason_code == file_access.ACCESS_DENIED

        # Another folder decides normally and is refused.
        with pytest.raises(PathPolicyError) as other_folder_exc:
            file_access.status(env.archive / "x.txt", agent=agent_member)
        assert other_folder_exc.value.reason_code == file_access.ACCESS_DENIED

        # Another tool call id, another task, or another person cannot reuse call-read-1's memory.
        with tool_call_scope("task-scope-1", "call-other"):
            refused_call = decide_folder_use(agent_member, "data/reports/a.txt", is_file=True, level=AccessLevel.READ)
            assert refused_call is not None and not refused_call.allowed

        other_person = PersonPrincipal("member-2", TEAM, ("member",))
        agent_other_person = env.make_agent(person=other_person, task_id="task-scope-1")
        refused_person = decide_folder_use(
            agent_other_person, "data/reports/a.txt", is_file=True, level=AccessLevel.READ
        )
        assert refused_person is not None and not refused_person.allowed

        agent_other_task = env.make_agent(person=MEMBER, task_id="task-scope-2")
        refused_task = decide_folder_use(agent_other_task, "data/reports/a.txt", is_file=True, level=AccessLevel.READ)
        assert refused_task is not None and not refused_task.allowed

    # Lower-level check (WRITE remembered -> READ checked) also reuses memory within one tool call.
    agent_write = env.make_agent(person=MEMBER, task_id="task-scope-write")
    g_write = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports",
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_write.work_id,
            uses_remaining=1,
        ),
    )
    with tool_call_scope("task-scope-write", "call-write-1"):
        file_access.write_text(env.reports / "w.txt", "written", agent=agent_write)
        assert env.repo.get(g_write.grant_id).uses_remaining == 0
        assert file_access.read_text(env.reports / "w.txt", agent=agent_write)[1] == "written"


def test_tool_call_one_time_folder_memory_is_dropped_after_tool_error(env) -> None:
    """C09: when a tool fails after checking a one-time folder, memory is dropped on error."""

    from strands import Agent, tool

    agent_member = env.make_agent(person=MEMBER, task_id="task-err-1")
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
    # Give worker + member standard access to a test tool (use file_read's catalog entry).
    target = env.reports / "fail.txt"
    target.write_text("secret", encoding="utf-8")

    # 1. Through real Strands Agent + AccessDecisionHook: tool raises after file_access.status.
    fail_first = True

    @tool(name="file_read")
    def failing_file_read(path: str) -> str:
        nonlocal fail_first
        file_access.status(path)
        if fail_first:
            fail_first = False
            raise RuntimeError("simulated mid-tool crash")
        return file_access.read_text(path)[1]

    model = _ScriptedToolModel(
        [
            [("file_read", "call-err-1", {"path": str(target)})],
            # Even reusing the same toolUseId in a follow-up call must not see dropped memory.
            [("file_read", "call-err-1", {"path": str(target)})],
        ]
    )
    strands_agent = Agent(
        model=model,
        tools=[failing_file_read],
        hooks=[AccessDecisionHook(agent_member)],
        callback_handler=None,
    )
    set_agent_ref(agent_member)
    try:
        strands_agent("Read the file.")
    finally:
        set_agent_ref(None)

    assert len(model.tool_results) == 2
    assert model.tool_results[0]["status"] == "error"
    assert "simulated mid-tool crash" in model.tool_results[0]["content"][0]["text"]
    assert env.repo.get(g_person.grant_id).uses_remaining == 0

    assert model.tool_results[1]["status"] == "error"
    assert "does not have read access to data/reports" in model.tool_results[1]["content"][0]["text"]

    # 2. Directly through tool_call_scope: exception drops memory on exit.
    agent_err2 = env.make_agent(person=MEMBER, task_id="task-err-2")
    g_person2 = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports",
            AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_err2.work_id,
            uses_remaining=1,
        ),
    )
    with pytest.raises(RuntimeError, match="boom"):
        with tool_call_scope("task-err-2", "call-err-scope"):
            file_access.status(target, agent=agent_err2)
            assert env.repo.get(g_person2.grant_id).uses_remaining == 0
            raise RuntimeError("boom")

    with tool_call_scope("task-err-2", "call-err-scope"):
        with pytest.raises(PathPolicyError) as exc_info:
            file_access.read_bytes(target, agent=agent_err2)
        assert exc_info.value.reason_code == file_access.ACCESS_DENIED


def test_tool_call_one_time_memory_refuses_existing_file_block_in_same_folder(env) -> None:
    """C12: an existing single-file block on a sibling file is still refused inside the same tool call."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-c12-existing-block")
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
    env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FILE, id="data/reports/b.txt"),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="block b.txt",
        ),
    )
    (env.reports / "a.txt").write_text("allowed-a", encoding="utf-8")
    (env.reports / "b.txt").write_text("blocked-secret", encoding="utf-8")

    with tool_call_scope("task-c12-existing-block", "call-c12-1"):
        assert file_access.read_text(env.reports / "a.txt", agent=agent_member)[1] == "allowed-a"
        assert env.repo.get(g_person.grant_id).uses_remaining == 0

        # Repeat check of a.txt succeeds, while blocked sibling b.txt is refused by Cedar.
        assert file_access.read_text(env.reports / "a.txt", agent=agent_member)[1] == "allowed-a"
        with pytest.raises(PathPolicyError) as exc_info:
            file_access.read_text(env.reports / "b.txt", agent=agent_member)
        assert exc_info.value.reason_code == file_access.ACCESS_DENIED
        assert "blocked" in str(exc_info.value)


def test_tool_call_one_time_memory_refuses_block_or_revocation_placed_mid_call(env) -> None:
    """C12: a folder block placed (or grant revoked) mid-call immediately refuses the repeat check."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-c12-mid-block")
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
    (env.reports / "a.txt").write_text("alpha", encoding="utf-8")

    with tool_call_scope("task-c12-mid-block", "call-c12-mid"):
        assert file_access.read_text(env.reports / "a.txt", agent=agent_member)[1] == "alpha"
        assert env.repo.get(g_person.grant_id).uses_remaining == 0

        # Administrator places a folder block while the tool call is still running.
        block = env.service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=MEMBER_SUBJECT,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.FULL,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
                reason="mid-call block",
            ),
        )
        with pytest.raises(PathPolicyError) as exc_info:
            file_access.read_text(env.reports / "a.txt", agent=agent_member)
        assert exc_info.value.reason_code == file_access.ACCESS_DENIED
        assert "blocked" in str(exc_info.value)

        # Even if the block is lifted, revoking the one-time grant mid-call also stops reuse.
        env.repo.revoke(block.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
        assert file_access.read_text(env.reports / "a.txt", agent=agent_member)[1] == "alpha"
        env.service.revoke_by_person(OWNER, g_person.grant_id)
        with pytest.raises(PathPolicyError) as revoked_exc:
            file_access.read_text(env.reports / "a.txt", agent=agent_member)
        assert revoked_exc.value.reason_code == file_access.ACCESS_DENIED


def test_tool_call_one_time_memory_follows_shared_folder_and_shared_file_scope(env) -> None:
    """C15: per-call memory relies on Cedar's real target scope — shared folders cover all files in
    the folder for one call, while shared single files cover only that file."""

    owner_folder = person_folder_id(OWNER.person_id)
    shared_dir = env.layout.workspaces_dir / owner_folder / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    (shared_dir / "x.txt").write_text("from-x", encoding="utf-8")
    (shared_dir / "y.txt").write_text("from-y", encoding="utf-8")
    only_file = env.layout.workspaces_dir / owner_folder / "only.txt"
    private_file = env.layout.workspaces_dir / owner_folder / "private.txt"
    only_file.write_text("only-shared", encoding="utf-8")
    private_file.write_text("stay-private", encoding="utf-8")

    # 1. One-time share on a whole folder covers both x.txt and y.txt in one tool call, then refuses call 2.
    agent_dir = env.make_agent(person=MEMBER, task_id="task-c15-shared-dir")
    g_dir = env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FOLDER, id=f"{owner_folder}/shared"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_dir.work_id,
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="one-time shared folder",
        ),
    )
    with tool_call_scope("task-c15-shared-dir", "call-dir-1"):
        assert file_access.read_text(shared_dir / "x.txt", agent=agent_dir)[1] == "from-x"
        assert env.repo.get(g_dir.grant_id).uses_remaining == 0
        assert file_access.read_text(shared_dir / "y.txt", agent=agent_dir)[1] == "from-y"

    with tool_call_scope("task-c15-shared-dir", "call-dir-2"):
        with pytest.raises(PathPolicyError) as exc_dir2:
            file_access.read_text(shared_dir / "x.txt", agent=agent_dir)
        assert exc_dir2.value.reason_code == file_access.ACCESS_DENIED

    # 2. One-time share on a single file covers repeat checks of that file only, never a sibling file.
    agent_file = env.make_agent(person=MEMBER, task_id="task-c15-shared-file")
    g_file = env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FILE, id=f"{owner_folder}/only.txt"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_file.work_id,
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="one-time shared single file",
        ),
    )
    with tool_call_scope("task-c15-shared-file", "call-file-1"):
        assert file_access.status(only_file, agent=agent_file)[1] is not None
        assert env.repo.get(g_file.grant_id).uses_remaining == 0
        assert file_access.read_text(only_file, agent=agent_file)[1] == "only-shared"
        with pytest.raises(PathPolicyError) as exc_priv:
            file_access.read_text(private_file, agent=agent_file)
        assert exc_priv.value.reason_code == file_access.ACCESS_DENIED


def test_parallel_tool_calls_in_one_model_step_share_no_one_time_folder_memory(env) -> None:
    """C14: two tool calls emitted in the same model step keep separate per-call memory so only one succeeds."""

    from strands import Agent

    agent_member = env.make_agent(person=MEMBER, task_id="task-c14-parallel")
    agent_member.supports_image_input = True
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
    pic_a = env.reports / "pic_a.png"
    pic_b = env.reports / "pic_b.png"
    pic_a.write_bytes(_TINY_PNG)
    pic_b.write_bytes(_TINY_PNG)

    model = _ScriptedToolModel(
        [
            [
                ("load_local_media_for_model_context", "call-par-1", {"path": str(pic_a)}),
                ("load_local_media_for_model_context", "call-par-2", {"path": str(pic_b)}),
            ]
        ]
    )
    strands_agent = Agent(
        model=model,
        tools=[load_local_media_for_model_context],
        hooks=[AccessDecisionHook(agent_member)],
        callback_handler=None,
    )
    set_agent_ref(agent_member)
    try:
        strands_agent("Load both pictures in parallel.")
    finally:
        set_agent_ref(None)

    assert len(model.tool_results) == 2
    statuses = sorted(result["status"] for result in model.tool_results)
    assert statuses == ["error", "success"], model.tool_results
    assert env.repo.get(g_person.grant_id).uses_remaining == 0


def test_tool_call_one_time_memory_preserves_second_unused_grant_on_repeat_check(env) -> None:
    """C12: when a second one-time grant also covers the path, a repeat check in the same tool call
    reuses the already-spent grant without burning the second grant."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-c12-two-grants")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.READ))
    (env.reports / "sub").mkdir()
    g_narrow = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports/sub",
            AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    g_broad = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            SubjectRefV1(kind=SubjectKind.TEAM, id=TEAM),
            "data/reports",
            AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent_member.work_id,
            uses_remaining=1,
        ),
    )
    (env.reports / "sub" / "a.txt").write_text("alpha", encoding="utf-8")
    (env.reports / "sub" / "b.txt").write_text("beta", encoding="utf-8")

    with tool_call_scope("task-c12-two-grants", "call-1"):
        assert file_access.read_text(env.reports / "sub" / "a.txt", agent=agent_member)[1] == "alpha"
        assert env.repo.get(g_narrow.grant_id).uses_remaining == 0
        assert env.repo.get(g_broad.grant_id).uses_remaining == 1

        # Repeat READ check in the same tool call relies on g_narrow and leaves g_broad untouched.
        assert file_access.read_text(env.reports / "sub" / "b.txt", agent=agent_member)[1] == "beta"
        assert env.repo.get(g_narrow.grant_id).uses_remaining == 0
        assert env.repo.get(g_broad.grant_id).uses_remaining == 1

    # A second tool call can still spend g_broad once.
    with tool_call_scope("task-c12-two-grants", "call-2"):
        assert file_access.read_text(env.reports / "sub" / "b.txt", agent=agent_member)[1] == "beta"
        assert env.repo.get(g_broad.grant_id).uses_remaining == 0


def test_folder_allow_cache_single_file_write_share_cannot_answer_folder_or_child_write(env) -> None:
    """C16: an exact-file allow cache entry never answers a folder check or child-file write at that path."""

    owner_folder = person_folder_id(OWNER.person_id)
    owner_dir = env.layout.workspaces_dir / owner_folder
    owner_dir.mkdir(parents=True, exist_ok=True)
    shared_file = owner_dir / "x.txt"
    shared_file.write_text("initial", encoding="utf-8")

    env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=MEMBER_SUBJECT,
            target=TargetRefV1(kind=TargetKind.FILE, id=f"{owner_folder}/x.txt"),
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="share one writable file",
        ),
    )
    agent_member = env.make_agent(person=MEMBER, task_id="task-c16-file-vs-folder")

    # Writing and removing the shared file itself is allowed and caches the exact file entry.
    file_access.write_text(shared_file, "updated", agent=agent_member)
    assert shared_file.read_text(encoding="utf-8") == "updated"
    file_access.remove_tree(shared_file, agent=agent_member)
    assert not shared_file.exists()

    # Neither making a folder at the same path nor writing a file beneath it may reuse the file cache entry.
    with pytest.raises(PathPolicyError) as mkdir_exc:
        file_access.make_directories(shared_file, agent=agent_member)
    assert mkdir_exc.value.reason_code == file_access.ACCESS_DENIED

    with pytest.raises(PathPolicyError) as child_exc:
        file_access.write_text(shared_file / "new.txt", "nested", agent=agent_member)
    assert child_exc.value.reason_code == file_access.ACCESS_DENIED
    assert not shared_file.exists()


def test_tool_call_one_time_write_grant_allows_read_then_write_once_and_refuses_second_call(env) -> None:
    """C17: under a one-time WRITE grant, a tool call that reads then writes succeeds once; call 2 is refused."""

    agent_member = env.make_agent(person=MEMBER, task_id="task-c17-read-then-write")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.WRITE))
    g_write = env.service.grant_by_person(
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
    target = env.reports / "doc.txt"
    target.write_text("before", encoding="utf-8")

    with tool_call_scope("task-c17-read-then-write", "call-rw-1"):
        assert file_access.read_text(target, agent=agent_member)[1] == "before"
        assert env.repo.get(g_write.grant_id).uses_remaining == 0
        file_access.write_text(target, "after", agent=agent_member)
        assert target.read_text(encoding="utf-8") == "after"

    with tool_call_scope("task-c17-read-then-write", "call-rw-2"):
        with pytest.raises(PathPolicyError) as exc_info:
            file_access.write_text(target, "second-call", agent=agent_member)
        assert exc_info.value.reason_code == file_access.ACCESS_DENIED
        assert target.read_text(encoding="utf-8") == "after"


@pytest.mark.parametrize("block_subject", [WORKER_SUBJECT, MEMBER_SUBJECT], ids=["agent-block", "person-block"])
def test_folder_allow_cache_listing_and_sibling_read_never_bypass_single_file_block(
    env, block_subject: SubjectRefV1
) -> None:
    """C17: a cached folder listing or sibling read never bypasses a single-file block on either side."""

    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.READ))
    env.service.grant_by_person(OWNER, _folder_grant(MEMBER_SUBJECT, "data/reports", AccessLevel.READ))
    env.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=block_subject,
            target=TargetRefV1(kind=TargetKind.FILE, id="data/reports/b.txt"),
            level=AccessLevel.FULL,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=NOW,
            reason="block one file",
        ),
    )
    allowed_file = env.reports / "a.txt"
    blocked_file = env.reports / "b.txt"
    allowed_file.write_text("allowed", encoding="utf-8")
    blocked_file.write_text("blocked", encoding="utf-8")

    agent_member = env.make_agent(person=MEMBER, task_id=f"task-c17-{block_subject.kind.value}")

    # Listing the folder caches the folder-level check ("folder", "data/reports", READ).
    _loc, entries = file_access.list_directory(env.reports, agent=agent_member)
    assert {name for name, _stat in entries} >= {"a.txt", "b.txt"}
    # Reading the unblocked sibling caches ("file", "data/reports/a.txt", READ).
    assert file_access.read_text(allowed_file, agent=agent_member)[1] == "allowed"

    # Neither cached entry may answer for the blocked file.
    with pytest.raises(PathPolicyError) as exc_info:
        file_access.read_text(blocked_file, agent=agent_member)
    assert exc_info.value.reason_code == file_access.ACCESS_DENIED
    assert "blocked" in str(exc_info.value)


def test_duplicate_concurrent_tool_call_id_never_shares_or_drops_one_time_memory(env) -> None:
    """C21 / F3: concurrent calls with the same model-supplied tool_call_id get isolated per-call tokens."""

    import contextvars

    agent_member = env.make_agent(person=MEMBER, task_id="task-c21-dup")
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
    first_file = env.reports / "one.txt"
    second_file = env.reports / "two.txt"
    first_file.write_text("one", encoding="utf-8")
    second_file.write_text("two", encoding="utf-8")

    # Start Call A in its own copied context (matching ConcurrentToolExecutor) and spend the grant on file 1.
    ctx_a = contextvars.copy_context()
    ctx_b = contextvars.copy_context()

    from custom_agents.folder_access import begin_tool_call, end_tool_call

    def _run_call_b() -> None:
        with tool_call_scope("task-c21-dup", "dup-call-1"):
            with pytest.raises(PathPolicyError) as exc_info:
                file_access.read_text(first_file, agent=agent_member)
            assert exc_info.value.reason_code == file_access.ACCESS_DENIED

    scope_a = ctx_a.run(begin_tool_call, "task-c21-dup", "dup-call-1")
    try:
        assert ctx_a.run(file_access.read_text, first_file, agent=agent_member)[1] == "one"
        assert env.repo.get(g_person.grant_id).uses_remaining == 0

        # Call B starts concurrently in context B with the exact same tool_call_id.
        # Because per-call memory is keyed by a freshly minted per-call token,
        # Call B gets its own empty memory and is refused without disturbing Call A.
        ctx_b.run(_run_call_b)

        # Call B exiting must NOT have dropped Call A's active memory; Call A can still read file 2.
        assert ctx_a.run(file_access.read_text, second_file, agent=agent_member)[1] == "two"
    finally:
        ctx_a.run(end_tool_call, scope_a)

    # After Call A finishes, the same id in a subsequent call starts fresh with no memory and is refused.
    with tool_call_scope("task-c21-dup", "dup-call-1"):
        with pytest.raises(PathPolicyError) as exc_info:
            file_access.read_text(first_file, agent=agent_member)
        assert exc_info.value.reason_code == file_access.ACCESS_DENIED


def test_concurrent_task_work_for_same_task_does_not_wipe_running_tool_call_memory(env) -> None:
    """F2: a second task_work(task_id) ending concurrently leaves an in-flight tool call's memory intact."""

    import contextvars
    from custom_tools import runtime_context as rc

    agent = env.make_agent(person=OWNER, task_id="task-f2")
    grant = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            WORKER_SUBJECT,
            "data/reports",
            AccessLevel.READ,
            for_person_id=OWNER.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent.work_id,
            uses_remaining=1,
        ),
    )

    with rc.task_work("task-f2"):
        with tool_call_scope("task-f2", "call-1"):
            first = decide_folder_use(agent, "data/reports/a.txt", is_file=True, level=AccessLevel.READ)
            assert first is not None and first.allowed and first.consumed_grant_ids == (grant.grant_id,)
            again = decide_folder_use(agent, "data/reports/b.txt", is_file=True, level=AccessLevel.READ)
            assert again is not None and again.allowed

            # A second handling scope for the same task (e.g. subtask response or TaskQuery) starts and exits.
            def _other_handling() -> None:
                with rc.task_work("task-f2"):
                    pass

            contextvars.copy_context().run(_other_handling)

            # The running call's per-call memory must survive the other task_work exiting.
            third = decide_folder_use(agent, "data/reports/c.txt", is_file=True, level=AccessLevel.READ)
            assert third is not None and third.allowed

        # Exiting the call's OWN task_work drops any unwound scope started inside it.
        leaked = rc.begin_tool_call("task-f2", "call-leaked")
        assert leaked.call_token in rc._active_tool_calls

    assert leaked.call_token not in rc._active_tool_calls
    assert rc.active_tool_call() is None

    # Task-end callback (forget_task_tool_calls) still drops scopes for that task_id.
    outside_scope = rc.begin_tool_call("task-f2", "call-outside")
    assert outside_scope.call_token in rc._active_tool_calls
    rc.forget_task_tool_calls("task-f2")
    assert outside_scope.call_token not in rc._active_tool_calls
    assert rc.active_tool_call() is None


def test_stale_tool_call_memory_dropped_on_same_id_empty_id_unknown_tool_none_task_and_nesting(env) -> None:
    """F3: unwound scopes never survive same-id reuse, empty toolUseId, unknown tools, task_id=None, or nesting."""

    import asyncio
    from strands.hooks import BeforeToolCallEvent
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_tools import runtime_context as rc

    agent = env.make_agent(person=OWNER, task_id="task-f3")
    grant = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            WORKER_SUBJECT,
            "data/reports",
            AccessLevel.READ,
            for_person_id=OWNER.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent.work_id,
            uses_remaining=1,
        ),
    )

    with rc.task_work("task-f3"):
        # Call 1 spends the one-time grant and unwinds WITHOUT end_tool_call.
        scope1 = rc.begin_tool_call("task-f3", "call-1")
        d1 = decide_folder_use(agent, "data/reports/a.txt", is_file=True, level=AccessLevel.READ)
        assert d1 is not None and d1.allowed and d1.consumed_grant_ids == (grant.grant_id,)
        assert env.repo.get(grant.grant_id).uses_remaining == 0

        # 1. Next call with the SAME tool_call_id drops scope1 and gets a fresh token -> refused.
        scope2 = rc.begin_tool_call("task-f3", "call-1")
        assert scope2.call_token != scope1.call_token
        assert scope1.call_token not in rc._active_tool_calls
        d2 = decide_folder_use(agent, "data/reports/b.txt", is_file=True, level=AccessLevel.READ)
        assert d2 is not None and not d2.allowed

        # 2. Next call with EMPTY tool_call_id via begin_tool_call drops previous -> refused.
        rc.remember_tool_call_grants(scope2.call_token, ("id",), (grant.grant_id,))
        scope3 = rc.begin_tool_call("task-f3", "")
        assert scope2.call_token not in rc._active_tool_calls
        assert scope3.call_token != scope2.call_token
        d3 = decide_folder_use(agent, "data/reports/b.txt", is_file=True, level=AccessLevel.READ)
        assert d3 is not None and not d3.allowed

        # 3 & 4. AccessDecisionHook.before_tool_call inside the same asyncio turn context:
        # empty toolUseId drops stale scope -> refused; unknown tool (selected_tool=None) clears active scope.
        rc.remember_tool_call_grants(scope3.call_token, ("id",), (grant.grant_id,))
        hook = AccessDecisionHook(agent)

        async def _run_hook_checks() -> None:
            ev_empty = BeforeToolCallEvent(
                agent=agent,
                selected_tool=object(),
                tool_use={"name": "file_read", "toolUseId": "", "input": {"path": "data/reports/b.txt"}},
                invocation_state={},
            )
            await hook.before_tool_call(ev_empty)
            assert not ev_empty.cancel_tool
            assert scope3.call_token not in rc._active_tool_calls
            d4 = decide_folder_use(agent, "data/reports/b.txt", is_file=True, level=AccessLevel.READ)
            assert d4 is not None and not d4.allowed

            # Unknown tool (selected_tool=None) clears any active scope immediately.
            stale_before_unknown = rc.active_tool_call()
            assert stale_before_unknown is not None
            ev_unknown = BeforeToolCallEvent(
                agent=agent,
                selected_tool=None,
                tool_use={"name": "nonexistent_tool", "toolUseId": "call-unknown", "input": {}},
                invocation_state={},
            )
            await hook.before_tool_call(ev_unknown)
            assert rc.active_tool_call() is None
            assert stale_before_unknown.call_token not in rc._active_tool_calls

        asyncio.run(_run_hook_checks())
        assert scope3.call_token not in rc._active_tool_calls

    # 5. task_work(None) cleans up any unwound scope on exit with zero leak.
    rc.clear_all_tool_call_grants()
    with rc.task_work(None):
        no_task_scope = rc.begin_tool_call(None, "call-no-task")
        rc.remember_tool_call_grants(no_task_scope.call_token, ("id",), ("g-leaked",))
        assert no_task_scope.call_token in rc._active_tool_calls
    assert rc._active_tool_calls == {}
    assert rc._tool_call_grants == {}
    assert rc.active_tool_call() is None

    # 6. Nested tool_call_scope is explicitly non-nested (fail-closed): outer dropped, no zombie on exit.
    with tool_call_scope("task-f3", "outer") as outer:
        rc.remember_tool_call_grants(outer.call_token, ("id",), ("g1",))
        with tool_call_scope("task-f3", "inner") as inner:
            assert outer.call_token not in rc._active_tool_calls
            assert rc.active_tool_call() == inner
        assert rc.active_tool_call() is None
        assert outer.call_token not in rc._active_tool_calls
        assert inner.call_token not in rc._active_tool_calls
        assert rc.tool_call_grants(outer.call_token, ("id",)) == frozenset()
    assert rc.active_tool_call() is None


def test_move_file_within_one_time_folder_attributes_grant_once_and_never_caches(env) -> None:
    """F7: move_file within one one-time folder logs one grant_consumed, one decision claiming it, and never caches."""

    agent = env.make_agent(person=MEMBER, task_id="task-f7-audit")
    env.service.grant_by_person(OWNER, _folder_grant(WORKER_SUBJECT, "data/reports", AccessLevel.WRITE))
    g_person = env.service.grant_by_person(
        OWNER,
        _folder_grant(
            MEMBER_SUBJECT,
            "data/reports",
            AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=agent.work_id,
            uses_remaining=1,
        ),
    )
    src = env.reports / "a.txt"
    dst = env.reports / "b.txt"
    src.write_text("payload", encoding="utf-8")

    file_access.move_file(src, dst, agent=agent)

    events = env.repo.events(TEAM)
    consumed_events = [e for e in events if e.kind == "grant_consumed" and e.grant_id == g_person.grant_id]
    decision_events = [
        e
        for e in events
        if e.kind == "decision" and g_person.grant_id in (e.detail.get("consumed_grant_ids") or [])
    ]
    assert len(consumed_events) == 1
    assert len(decision_events) == 1
    assert env.repo.get(g_person.grant_id).uses_remaining == 0

    # Neither check in the move was cached in the lasting allow cache: a subsequent write/read is refused.
    with pytest.raises(PathPolicyError) as exc_info:
        file_access.write_text(env.reports / "c.txt", "blocked", agent=agent)
    assert exc_info.value.reason_code == file_access.ACCESS_DENIED
