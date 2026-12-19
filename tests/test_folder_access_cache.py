"""Folder decision cache isolation and reuse tests (custom_agents.folder_access, AccessService.reusable_folder_allowance).

Verifies against the real Cedar evaluator and SQLite store that:
- single-file read and write shares never open sibling files or parent folder listings (B1, B2), and
  re-reading a singly shared file reuses the answer kept under its own file key (F6);
- folder crawls (direct, worker hand-on, and alongside a blocked sibling) reuse the kept folder answer (B3);
- cached folder/file answers match a fresh AccessService.decide_folder across grant and block setups;
- blocks added or removed while the cache is warm take effect immediately via the store version.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_control.data_folders import DataFolderRegistry, protected_locations
from access_control.entities import PersonPrincipal
from access_control.folders import person_folder_id
from custom_agents import folder_access
from custom_agents.access_runtime import runtime_access, task_access
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_tools import file_access
from custom_tools.non_interactive_file_tools import file_read, file_write
from ua_kernel.ports.folder_sandbox import PathPolicyError
from ua_kernel.instance_layout import InstanceLayout
from tests.task_work_support import set_agent_ref
from tests.test_workspace_scope_policy import TEAM, task_agent
from tests.test_workspace_scope_policy import layout as _scope_layout

layout = _scope_layout
BINARY = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

OWNER = PersonPrincipal("owner-1", TEAM, ("owner",))
ALICE = PersonPrincipal("alice", TEAM, ("member",))
BOB = PersonPrincipal("bob", TEAM, ("member",))


def _text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


_active_services: list[Any] = []


@pytest.fixture(autouse=True)
def _close_cedar_clients() -> Any:
    yield
    while _active_services:
        _active_services.pop().cedar.close()


def _authorized_agent(
    layout: InstanceLayout,
    person: str = "alice",
    *,
    agent_type: str = "WebResearchAgent",
) -> SimpleNamespace:
    agent = task_agent(layout, person)
    agent.authorization_config = {"enabled": True, "cedar_binary_path": str(BINARY)}
    agent.named_agent_type = agent_type
    set_agent_ref(agent)
    folder_access.forget_kept_answers()
    service = runtime_access(agent).service
    if service is not None and service not in _active_services:
        _active_services.append(service)
    return agent


def _grant(
    *,
    subject: SubjectRefV1,
    target: TargetRefV1,
    level: AccessLevel,
    granted_by: str = "owner-1",
    kind: GrantKind = GrantKind.ACCESS,
    lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
    uses_remaining: int | None = None,
    task_id: str | None = None,
    for_person_id: str | None = None,
    delegation_depth: int = 0,
    delegation_mode: DelegationMode = DelegationMode.ASK_OWNER,
) -> GrantV1:
    return GrantV1(
        grant_id="new",
        team_id=TEAM,
        kind=kind,
        subject=subject,
        target=target,
        level=level,
        lifetime=lifetime,
        uses_remaining=uses_remaining,
        task_id=task_id,
        for_person_id=for_person_id,
        delegation_depth=delegation_depth,
        delegation_mode=delegation_mode,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=granted_by),
        reason="Test access setup.",
        created_at_utc=datetime.now(timezone.utc),
    )


def _count_cedar_calls(service: Any, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Wrap ``service.cedar.decide`` and return a mutable 1-element call counter."""

    calls = [0]
    original = service.cedar.decide

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(service.cedar, "decide", counting)
    return calls


def _register_data_folder(layout: InstanceLayout, tmp_path: Path, service: Any, name: str = "reports") -> Path:
    folder = tmp_path / f"data_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    registry = DataFolderRegistry(service.store, TEAM)
    protected = protected_locations(layout.root)
    registry.register(
        OWNER,
        name=name,
        path=str(folder),
        writable=True,
        reason="Test data folder.",
        protected=protected,
        now=datetime.now(timezone.utc),
    )
    return folder


# -- B1: Single-file read share isolation ------------------------------------


def test_single_file_read_share_does_not_open_sibling_file_or_folder_listing(layout: InstanceLayout) -> None:
    agent = _authorized_agent(layout, "alice")
    bob_dir = layout.person_dir("bob")
    (bob_dir / "shared.txt").write_text("shared-content", encoding="utf-8")
    (bob_dir / "secret.txt").write_text("top-secret", encoding="utf-8")

    bob_folder = person_folder_id("bob")
    service = runtime_access(agent).service
    assert service is not None
    service.grant_by_person(
        BOB,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            target=TargetRefV1(kind=TargetKind.FILE, id=f"{bob_folder}/shared.txt"),
            level=AccessLevel.READ,
            granted_by="bob",
        ),
    )

    # Reading the shared file succeeds.
    first = file_read(path=str(bob_dir / "shared.txt"))
    assert first["status"] == "success"
    assert "shared-content" in _text(first)

    # Within the 10-second cache window, a sibling file and the parent folder listing are both refused.
    sibling = file_read(path=str(bob_dir / "secret.txt"))
    assert (sibling["status"], sibling["reason_code"]) == ("error", file_access.ACCESS_DENIED)
    assert "top-secret" not in _text(sibling)

    with pytest.raises(PathPolicyError) as listed:
        file_access.list_directory(bob_dir)
    assert listed.value.reason_code == file_access.ACCESS_DENIED

    # Re-reading the shared file itself still succeeds.
    again = file_read(path=str(bob_dir / "shared.txt"))
    assert again["status"] == "success"
    assert "shared-content" in _text(again)


# -- B2: Single-file write share isolation -----------------------------------


def test_single_file_write_share_does_not_allow_writing_sibling(layout: InstanceLayout) -> None:
    agent = _authorized_agent(layout, "alice")
    bob_dir = layout.person_dir("bob")
    (bob_dir / "shared.txt").write_text("before", encoding="utf-8")
    (bob_dir / "sibling.txt").write_text("untouched", encoding="utf-8")

    bob_folder = person_folder_id("bob")
    service = runtime_access(agent).service
    assert service is not None
    service.grant_by_person(
        BOB,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            target=TargetRefV1(kind=TargetKind.FILE, id=f"{bob_folder}/shared.txt"),
            level=AccessLevel.WRITE,
            granted_by="bob",
        ),
    )

    wrote_shared = file_write(path=str(bob_dir / "shared.txt"), content="updated")
    assert wrote_shared["status"] == "success"
    assert (bob_dir / "shared.txt").read_text(encoding="utf-8") == "updated"

    wrote_sibling = file_write(path=str(bob_dir / "sibling.txt"), content="overwritten")
    assert (wrote_sibling["status"], wrote_sibling["reason_code"]) == ("error", file_access.ACCESS_DENIED)
    assert (bob_dir / "sibling.txt").read_text(encoding="utf-8") == "untouched"


# -- B3: Folder crawls reuse the kept folder answer --------------------------


def test_crawl_writing_many_files_into_allowed_folder_reuses_kept_folder_answer(
    layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _authorized_agent(layout, "alice")
    crawl_dir = layout.team_dir / "crawl"
    crawl_dir.mkdir(parents=True, exist_ok=True)
    service = runtime_access(agent).service
    assert service is not None
    calls = _count_cedar_calls(service, monkeypatch)

    per_file: list[int] = []
    for index in range(20):
        before = calls[0]
        res = file_write(path=str(crawl_dir / f"item_{index}.txt"), content=f"row {index}")
        assert res["status"] == "success"
        per_file.append(calls[0] - before)

    # File 0 pays decide_folder (agent + person) plus reusable_folder_allowance (agent + person).
    assert per_file[0] == 4
    assert all(count == 0 for count in per_file[1:])
    assert calls[0] == 4


def test_worker_crawl_with_lead_hand_on_reuses_kept_folder_answer(
    layout: InstanceLayout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _authorized_agent(layout, "alice", agent_type="WebResearchAgent")
    service = runtime_access(agent).service
    assert service is not None
    reports_dir = _register_data_folder(layout, tmp_path, service, "reports")

    # Alice holds write on data/reports; TeamArchitect holds automatic delegable write for Alice's work.
    service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
            level=AccessLevel.WRITE,
        ),
    )
    service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
            level=AccessLevel.WRITE,
            for_person_id="alice",
            delegation_depth=1,
            delegation_mode=DelegationMode.AUTOMATIC,
        ),
    )

    calls = _count_cedar_calls(service, monkeypatch)
    per_file: list[int] = []
    for index in range(10):
        before = calls[0]
        res = file_write(path=str(reports_dir / f"report_{index}.txt"), content=f"data {index}")
        assert res["status"] == "success"
        per_file.append(calls[0] - before)

    # File 0 triggers hand_on_for_task (agent deny, lead delegate check, agent allow, person allow,
    # then reusable_folder_allowance agent + person) and bumps the store version.
    # File 1 misses the old version, pays decide_folder + reusable_folder_allowance, and caches at the new version.
    # Files 2..N hit the kept folder answer with zero Cedar calls.
    assert per_file[0] == 6
    assert per_file[1] == 4
    assert all(count == 0 for count in per_file[2:])


def test_crawl_beside_blocked_sibling_reuses_folder_answer_and_refuses_blocked_file(
    layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _authorized_agent(layout, "alice")
    crawl_dir = layout.team_dir / "crawl"
    crawl_dir.mkdir(parents=True, exist_ok=True)
    blocked_path = crawl_dir / "blocked.txt"
    blocked_path.write_text("keep-out", encoding="utf-8")

    service = runtime_access(agent).service
    assert service is not None
    service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FILE, id="team/crawl/blocked.txt"),
            level=AccessLevel.FULL,
            kind=GrantKind.BLOCK,
        ),
    )

    calls = _count_cedar_calls(service, monkeypatch)
    per_file: list[int] = []
    for index in range(12):
        before = calls[0]
        res = file_write(path=str(crawl_dir / f"item_{index}.txt"), content=f"row {index}")
        assert res["status"] == "success"
        per_file.append(calls[0] - before)
        if index == 5:
            # Mid-crawl attempt on the blocked sibling is refused and leaves the folder entry intact.
            refused = file_write(path=str(blocked_path), content="clobber")
            assert (refused["status"], refused["reason_code"]) == ("error", file_access.ACCESS_DENIED)
            assert blocked_path.read_text(encoding="utf-8") == "keep-out"

    assert per_file[0] == 4
    assert all(count == 0 for count in per_file[1:])

    # Listing the folder itself (READ level) stays allowed, skips redundant Cedar calls
    # in reusable_folder_allowance (C09), warms the READ folder entry with the same
    # blocked-child exclusion, and subsequent listings / sibling reads hit it with zero Cedar calls.
    before_list = calls[0]
    _loc, entries = file_access.list_directory(crawl_dir)
    assert calls[0] - before_list == 2
    assert any(name == "item_0.txt" for name, _stat in entries)

    before_second = calls[0]
    file_access.list_directory(crawl_dir)
    sibling_read = file_read(path=str(crawl_dir / "item_0.txt"))
    assert sibling_read["status"] == "success"
    assert calls[0] - before_second == 0

    blocked_read = file_read(path=str(blocked_path))
    assert (blocked_read["status"], blocked_read["reason_code"]) == ("error", file_access.ACCESS_DENIED)
    assert "keep-out" not in _text(blocked_read)


# -- C02: Equivalence matrix against fresh AccessService.decide_folder -------


@pytest.mark.parametrize(
    "scenario",
    [
        "folder_grant",
        "single_file_read_share",
        "single_file_write_share",
        "folder_block_on_child_file",
        "file_block_on_child",
        "block_on_child_subfolder",
        "block_on_folder",
        "one_time_grant",
        "person_side_block",
    ],
)
def test_folder_access_cache_matches_fresh_decide_folder(
    layout: InstanceLayout, tmp_path: Path, scenario: str
) -> None:
    agent = _authorized_agent(layout, "alice")
    access = runtime_access(agent)
    service = access.service
    assert service is not None
    principal, person, _task_id = task_access(agent, access)
    bob_folder = person_folder_id("bob")
    worker_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")
    alice_subject = SubjectRefV1(kind=SubjectKind.USER, id="alice")

    level = AccessLevel.READ
    warm_expected = True
    if scenario == "folder_grant":
        _register_data_folder(layout, tmp_path, service, "reports")
        service.grant_by_person(
            OWNER, _grant(subject=alice_subject, target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"), level=AccessLevel.READ)
        )
        service.grant_by_person(
            OWNER,
            _grant(
                subject=worker_subject,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.TASK,
                task_id=principal.work_id,
                for_person_id="alice",
            ),
        )
        warm = ("data/reports/a.txt", True)
        probes = [
            ("data/reports/a.txt", True, True),
            ("data/reports/b.txt", True, True),
            ("data/reports", False, True),
            ("data/reports/sub/c.txt", True, True),
        ]
    elif scenario == "single_file_read_share":
        service.grant_by_person(
            BOB,
            _grant(
                subject=alice_subject,
                target=TargetRefV1(kind=TargetKind.FILE, id=f"{bob_folder}/shared.txt"),
                level=AccessLevel.READ,
                granted_by="bob",
            ),
        )
        warm = (f"{bob_folder}/shared.txt", True)
        probes = [
            (f"{bob_folder}/shared.txt", True, True),
            (f"{bob_folder}/secret.txt", True, False),
            (bob_folder, False, False),
        ]
    elif scenario == "single_file_write_share":
        level = AccessLevel.WRITE
        service.grant_by_person(
            BOB,
            _grant(
                subject=alice_subject,
                target=TargetRefV1(kind=TargetKind.FILE, id=f"{bob_folder}/shared.txt"),
                level=AccessLevel.WRITE,
                granted_by="bob",
            ),
        )
        warm = (f"{bob_folder}/shared.txt", True)
        probes = [
            (f"{bob_folder}/shared.txt", True, True),
            (f"{bob_folder}/sibling.txt", True, False),
            (bob_folder, False, False),
        ]
    elif scenario == "folder_block_on_child_file":
        service.grant_by_person(
            OWNER,
            _grant(
                subject=worker_subject,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="team/work/blocked.txt"),
                level=AccessLevel.FULL,
                kind=GrantKind.BLOCK,
            ),
        )
        warm = ("team/work/allowed.txt", True)
        probes = [
            ("team/work/allowed.txt", True, True),
            ("team/work/other.txt", True, True),
            ("team/work/blocked.txt", True, False),
            ("team/work", False, True),
        ]
    elif scenario == "file_block_on_child":
        service.grant_by_person(
            OWNER,
            _grant(
                subject=worker_subject,
                target=TargetRefV1(kind=TargetKind.FILE, id="team/work/blocked.txt"),
                level=AccessLevel.FULL,
                kind=GrantKind.BLOCK,
            ),
        )
        warm = ("team/work/allowed.txt", True)
        probes = [
            ("team/work/allowed.txt", True, True),
            ("team/work/other.txt", True, True),
            ("team/work/blocked.txt", True, False),
            ("team/work", False, True),
        ]
    elif scenario == "block_on_child_subfolder":
        service.grant_by_person(
            OWNER,
            _grant(
                subject=worker_subject,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="team/work/sub"),
                level=AccessLevel.FULL,
                kind=GrantKind.BLOCK,
            ),
        )
        warm = ("team/work/allowed.txt", True)
        probes = [
            ("team/work/allowed.txt", True, True),
            ("team/work/other.txt", True, True),
            ("team/work", False, True),
            ("team/work/sub", False, False),
            ("team/work/sub/secret.txt", True, False),
        ]
    elif scenario == "block_on_folder":
        service.grant_by_person(
            OWNER,
            _grant(
                subject=worker_subject,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="team/work"),
                level=AccessLevel.FULL,
                kind=GrantKind.BLOCK,
            ),
        )
        warm_expected = False
        warm = ("team/work/a.txt", True)
        probes = [
            ("team/work/a.txt", True, False),
            ("team/work/b.txt", True, False),
            ("team/work", False, False),
        ]
    elif scenario == "one_time_grant":
        _register_data_folder(layout, tmp_path, service, "once")
        service.grant_by_person(
            OWNER, _grant(subject=alice_subject, target=TargetRefV1(kind=TargetKind.FOLDER, id="data/once"), level=AccessLevel.READ)
        )
        service.grant_by_person(
            OWNER,
            _grant(
                subject=worker_subject,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/once"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.ONE_TIME,
                uses_remaining=1,
                task_id=principal.work_id,
                for_person_id="alice",
            ),
        )
        warm = ("data/once/a.txt", True)
        probes = [
            ("data/once/a.txt", True, False),
            ("data/once/b.txt", True, False),
            ("data/once", False, False),
        ]
    elif scenario == "person_side_block":
        service.grant_by_person(
            OWNER,
            _grant(
                subject=alice_subject,
                target=TargetRefV1(kind=TargetKind.FILE, id="team/work/blocked.txt"),
                level=AccessLevel.FULL,
                kind=GrantKind.BLOCK,
            ),
        )
        warm = ("team/work/allowed.txt", True)
        probes = [
            ("team/work/allowed.txt", True, True),
            ("team/work/other.txt", True, True),
            ("team/work/blocked.txt", True, False),
            ("team/work", False, True),
        ]
    else:
        raise AssertionError(f"Unknown scenario: {scenario}")

    # Warm the cache with one call and verify the setup actually produced the expected warm verdict.
    warm_decision = folder_access.decide_folder_use(agent, warm[0], is_file=warm[1], level=level)
    assert warm_decision is not None
    assert warm_decision.allowed is warm_expected, (
        f"scenario={scenario} warm={warm}: expected allowed={warm_expected}, got {warm_decision.allowed}"
    )

    # Every probe through the warm cache must match both the scenario expectation and fresh decide_folder.
    for target_id, is_file, expected_allowed in probes:
        cached = folder_access.decide_folder_use(agent, target_id, is_file=is_file, level=level)
        fresh = service.decide_folder(
            agent=principal,
            person=person,
            target_id=target_id,
            is_file=is_file,
            level=level,
            task_id=principal.work_id,
            consume=False,
            hand_on_for_task=False,
        )
        assert cached is not None
        assert cached.allowed is expected_allowed, (
            f"scenario={scenario} target={target_id} is_file={is_file}: "
            f"cached.allowed={cached.allowed} != expected={expected_allowed}"
        )
        assert cached.allowed == fresh.allowed, (
            f"scenario={scenario} target={target_id} is_file={is_file}: "
            f"cached.allowed={cached.allowed} != fresh.allowed={fresh.allowed}"
        )


# -- C05b: Block added and removed while cache is warm -----------------------


def test_block_added_and_removed_while_cache_is_warm(layout: InstanceLayout) -> None:
    agent = _authorized_agent(layout, "alice")
    service = runtime_access(agent).service
    assert service is not None

    # Warm the cache on team/work/a.txt -> caches folder team/work.
    first = folder_access.decide_folder_use(agent, "team/work/a.txt", is_file=True, level=AccessLevel.READ)
    assert first is not None and first.allowed

    # Add a block on team/work/b.txt within the 10-second window.
    block = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FILE, id="team/work/b.txt"),
            level=AccessLevel.FULL,
            kind=GrantKind.BLOCK,
        ),
    )

    refused = folder_access.decide_folder_use(agent, "team/work/b.txt", is_file=True, level=AccessLevel.READ)
    assert refused is not None and not refused.allowed

    # Sibling still succeeds and warms the folder entry with b.txt excluded.
    sibling = folder_access.decide_folder_use(agent, "team/work/a.txt", is_file=True, level=AccessLevel.READ)
    assert sibling is not None and sibling.allowed
    still_refused = folder_access.decide_folder_use(agent, "team/work/b.txt", is_file=True, level=AccessLevel.READ)
    assert still_refused is not None and not still_refused.allowed

    # Remove the block within the 10-second window -> b.txt is immediately allowed again.
    service.revoke(block.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id))
    allowed_again = folder_access.decide_folder_use(agent, "team/work/b.txt", is_file=True, level=AccessLevel.READ)
    assert allowed_again is not None and allowed_again.allowed


# -- Unit check for reusable_folder_allowance fail-closed edge cases ---------


def test_reusable_folder_allowance_fails_closed_on_invalid_ids(
    layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    agent = _authorized_agent(layout, "alice")
    access = runtime_access(agent)
    service = access.service
    assert service is not None
    principal, person, _task_id = task_access(agent, access)

    assert (
        service.reusable_folder_allowance(
            agent=principal,
            person=person,
            folder_id="../outside",
            level=AccessLevel.READ,
            task_id=principal.work_id,
        )
        is None
    )

    bad_block = _grant(
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.FOLDER, id="../escape"),
        level=AccessLevel.FULL,
        kind=GrantKind.BLOCK,
    )
    original_principal_grants = service._principal_grants
    monkeypatch.setattr(
        service,
        "_principal_grants",
        lambda *args, **kwargs: [*original_principal_grants(*args, **kwargs), bad_block],
    )
    with caplog.at_level(logging.WARNING, logger="access_control.decisions"):
        assert (
            service.reusable_folder_allowance(
                agent=principal,
                person=person,
                folder_id="team/work",
                level=AccessLevel.READ,
                task_id=principal.work_id,
            )
            is None
        )
    assert "event=folder_allowance_invalid_block_target" in caplog.text


def test_folder_listing_with_person_side_one_time_grant_is_not_cached(
    layout: InstanceLayout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: skipping re-evaluation for listings must never cache a person-side one-time grant."""

    agent = _authorized_agent(layout, "alice")
    access = runtime_access(agent)
    service = access.service
    assert service is not None
    principal, _person, _task_id = task_access(agent, access)
    once_dir = _register_data_folder(layout, tmp_path, service, "once_list")
    (once_dir / "note.txt").write_text("hi", encoding="utf-8")

    # Alice holds only a one-time grant on data/once_list; worker holds a normal task grant.
    person_grant = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/once_list"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            uses_remaining=1,
            task_id=principal.work_id,
        ),
    )
    service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/once_list"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.TASK,
            task_id=principal.work_id,
            for_person_id="alice",
        ),
    )

    calls = _count_cedar_calls(service, monkeypatch)
    first = folder_access.decide_folder_use(agent, "data/once_list", is_file=False, level=AccessLevel.READ)
    assert first is not None and first.allowed
    assert first.consumed_grant_ids == (person_grant.grant_id,)
    assert service.store.get(person_grant.grant_id).uses_remaining == 0
    # Consumed one-time person grant skips folder-cache storage (agent + person Cedar calls only).
    assert calls[0] == 2

    before_second = calls[0]
    second = folder_access.decide_folder_use(agent, "data/once_list", is_file=False, level=AccessLevel.READ)
    assert second is not None and not second.allowed
    assert calls[0] - before_second == 2



# -- F6: a singly shared file is kept under its own file key -----------------


def test_rereading_a_singly_shared_file_reuses_its_kept_file_answer(
    layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _authorized_agent(layout, "alice")
    bob_dir = layout.person_dir("bob")
    (bob_dir / "shared.txt").write_text("shared-content", encoding="utf-8")
    service = runtime_access(agent).service
    assert service is not None
    service.grant_by_person(
        BOB,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            target=TargetRefV1(kind=TargetKind.FILE, id=f"{person_folder_id('bob')}/shared.txt"),
            level=AccessLevel.READ,
            granted_by="bob",
        ),
    )
    calls = _count_cedar_calls(service, monkeypatch)

    assert file_read(path=str(bob_dir / "shared.txt"))["status"] == "success"
    first = calls[0]
    assert first > 0
    # Re-reads within the window use the answer kept under the file's own key: no Cedar call.
    for _ in range(3):
        assert file_read(path=str(bob_dir / "shared.txt"))["status"] == "success"
    assert calls[0] == first


def test_decide_folders_use_is_atomic_and_reuses_one_time_grant_within_active_call(
    layout: InstanceLayout, tmp_path: Path
) -> None:
    """PR #257 CP1c: decide_folders_use is all-or-nothing across folders and shares active operation_id."""

    from access_control.decisions import FolderCheck
    from custom_agents.access_runtime import task_access, tool_call_identity_key
    from custom_tools.runtime_context import begin_active_tool_call, drop_active_tool_calls
    from ua_kernel.ports.turn_context import ActiveToolCall

    agent = _authorized_agent(layout, "alice", agent_type="WebResearchAgent")
    access = runtime_access(agent)
    service = access.service
    assert service is not None
    _register_data_folder(layout, tmp_path, service, "src_once")
    _register_data_folder(layout, tmp_path, service, "dst_once")
    principal, person, task_id = task_access(agent, access)

    # Person holds lasting access; worker holds ONE_TIME READ on data/src_once only (no grant on data/dst_once).
    for fid in ("data/src_once", "data/dst_once"):
        service.grant_by_person(
            OWNER,
            _grant(
                subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id=fid),
                level=AccessLevel.READ,
            ),
        )
    src_grant = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/src_once"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=principal.work_id,
            uses_remaining=1,
            for_person_id="alice",
        ),
    )

    # 1. Refusal on data/dst_once leaves data/src_once one-time grant unspent.
    denied_batch = folder_access.decide_folders_use(
        agent,
        (
            FolderCheck(target_id="data/src_once/a.txt", is_file=True, level=AccessLevel.READ),
            FolderCheck(target_id="data/dst_once/b.txt", is_file=True, level=AccessLevel.READ),
        ),
    )
    assert denied_batch is not None and not all(d.allowed for d in denied_batch)
    assert service.store.get(src_grant.grant_id).uses_remaining == 1

    # 2. Grant ONE_TIME on data/dst_once as well; within one active call operation_id,
    #    repeated checks reuse the held uses and a mid-call block still takes effect immediately.
    dst_grant = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/dst_once"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=principal.work_id,
            uses_remaining=1,
            for_person_id="alice",
        ),
    )
    identity_key = tool_call_identity_key(team_id=TEAM, principal=principal, person=person)
    begin_active_tool_call(
        ActiveToolCall(
            task_id=task_id,
            identity_key=identity_key,
            operation_id="tool_call:folder-batch-1",
            call_key="use:fb-1",
            function_name="test_tool",
        )
    )
    try:
        allowed_batch = folder_access.decide_folders_use(
            agent,
            (
                FolderCheck(target_id="data/src_once/a.txt", is_file=True, level=AccessLevel.READ),
                FolderCheck(target_id="data/dst_once/b.txt", is_file=True, level=AccessLevel.READ),
            ),
        )
        assert allowed_batch is not None and len(allowed_batch) == 2 and all(d.allowed for d in allowed_batch)
        assert service.store.get(src_grant.grant_id).uses_remaining == 0
        assert service.store.get(dst_grant.grant_id).uses_remaining == 0

        # Repeat check in the SAME active call reuses the held one-time uses via Cedar.
        repeat_batch = folder_access.decide_folders_use(
            agent,
            (
                FolderCheck(target_id="data/src_once/other.txt", is_file=True, level=AccessLevel.READ),
                FolderCheck(target_id="data/dst_once/other.txt", is_file=True, level=AccessLevel.READ),
            ),
        )
        assert repeat_batch is not None and len(repeat_batch) == 2 and all(d.allowed for d in repeat_batch)

        # Mid-call block takes effect immediately even with held operation_id.
        service.grant_by_person(
            OWNER,
            _grant(
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
                target=TargetRefV1(kind=TargetKind.FILE, id="data/src_once/secret.txt"),
                level=AccessLevel.READ,
            ),
        )
        blocked_mid_call = folder_access.decide_folder_use(
            agent, "data/src_once/secret.txt", is_file=True, level=AccessLevel.READ
        )
        assert blocked_mid_call is not None and not blocked_mid_call.allowed
    finally:
        drop_active_tool_calls()

    # Next tool call (no held operation_id) is refused because both one-time grants are spent.
    next_call = folder_access.decide_folder_use(agent, "data/src_once/a.txt", is_file=True, level=AccessLevel.READ)
    assert next_call is not None and not next_call.allowed


def test_move_file_and_check_readable_paths_are_atomic_with_one_time_grants(
    layout: InstanceLayout, tmp_path: Path
) -> None:
    """PR #257 CP1c: move_file and check_readable_paths decide all paths together before spending one-time grants."""

    from custom_agents.access_runtime import task_access
    from custom_tools import file_access

    agent = _authorized_agent(layout, "alice", agent_type="WebResearchAgent")
    access = runtime_access(agent)
    service = access.service
    assert service is not None
    box_a = _register_data_folder(layout, tmp_path, service, "box_a")
    box_b = _register_data_folder(layout, tmp_path, service, "box_b")
    (box_a / "one.txt").write_text("hello", encoding="utf-8")
    (box_a / "two.txt").write_text("world", encoding="utf-8")
    (box_b / "secret.txt").write_text("nope", encoding="utf-8")
    principal, _person, _task_id = task_access(agent, access)

    for fid in ("data/box_a", "data/box_b"):
        service.grant_by_person(
            OWNER,
            _grant(
                subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id=fid),
                level=AccessLevel.WRITE,
            ),
        )
    grant_a = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/box_a"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=principal.work_id,
            uses_remaining=1,
            for_person_id="alice",
        ),
    )

    # 1. check_readable_paths refuses box_b without spending box_a's one-time grant.
    errs = file_access.check_readable_paths([box_a / "one.txt", box_b / "secret.txt"], agent=agent)
    assert len(errs) == 1 and errs[0][0] == 1 and errs[0][1].reason_code == file_access.ACCESS_DENIED
    assert service.store.get(grant_a.grant_id).uses_remaining == 1

    # 2. move_file from box_a -> box_b refuses destination without spending box_a's one-time grant.
    with pytest.raises(file_access.PathPolicyError) as exc_move:
        file_access.move_file(box_a / "one.txt", box_b / "moved.txt", agent=agent)
    assert exc_move.value.reason_code == file_access.ACCESS_DENIED
    assert service.store.get(grant_a.grant_id).uses_remaining == 1
    assert (box_a / "one.txt").exists() and not (box_b / "moved.txt").exists()

    # 3. move_file WITHIN box_a spends box_a's one-time grant once and succeeds.
    file_access.move_file(box_a / "one.txt", box_a / "renamed.txt", agent=agent)
    assert not (box_a / "one.txt").exists() and (box_a / "renamed.txt").read_text(encoding="utf-8") == "hello"
    assert service.store.get(grant_a.grant_id).uses_remaining == 0

    # 4. move_file ACROSS box_a -> box_b with fresh one-time grants on both spends both atomically.
    grant_a2 = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/box_a"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=principal.work_id,
            uses_remaining=1,
            for_person_id="alice",
        ),
    )
    grant_b2 = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/box_b"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=principal.work_id,
            uses_remaining=1,
            for_person_id="alice",
        ),
    )
    file_access.move_file(box_a / "two.txt", box_b / "two_moved.txt", agent=agent)
    assert not (box_a / "two.txt").exists() and (box_b / "two_moved.txt").read_text(encoding="utf-8") == "world"
    assert service.store.get(grant_a2.grant_id).uses_remaining == 0
    assert service.store.get(grant_b2.grant_id).uses_remaining == 0


def test_decide_folders_use_non_consuming_never_spends_or_caches_one_time_grant(
    layout: InstanceLayout, tmp_path: Path
) -> None:
    """C13: decide_folders_use(consume=False) evaluates one-time grants without spending or caching them."""

    from access_control.decisions import FolderCheck
    from custom_agents.access_runtime import task_access

    agent = _authorized_agent(layout, "alice", agent_type="WebResearchAgent")
    access = runtime_access(agent)
    service = access.service
    assert service is not None
    _register_data_folder(layout, tmp_path, service, "preview_once")
    principal, _person, _task_id = task_access(agent, access)

    service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/preview_once"),
            level=AccessLevel.READ,
        ),
    )
    one_time = service.grant_by_person(
        OWNER,
        _grant(
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/preview_once"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=principal.work_id,
            uses_remaining=1,
            for_person_id="alice",
        ),
    )
    check = FolderCheck(target_id="data/preview_once/a.txt", is_file=True, level=AccessLevel.READ)

    preview = folder_access.decide_folders_use(agent, (check,), consume=False)
    assert preview is not None and len(preview) == 1 and preview[0].allowed
    assert service.store.get(one_time.grant_id).uses_remaining == 1

    # Consuming call must still spend the one-time grant (not hit a cached allow), and a follow-up must be denied.
    spent = folder_access.decide_folder_use(agent, "data/preview_once/a.txt", is_file=True, level=AccessLevel.READ)
    assert spent is not None and spent.allowed
    assert service.store.get(one_time.grant_id).uses_remaining == 0

    after = folder_access.decide_folder_use(agent, "data/preview_once/a.txt", is_file=True, level=AccessLevel.READ)
    assert after is not None and not after.allowed
