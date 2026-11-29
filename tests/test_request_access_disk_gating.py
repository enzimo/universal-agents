"""Tests for request-time folder disk check gating (F10 / R1, R2, R4, C01, C02, C08).

Verifies that ``request_access`` and ``propose_access_change`` probe the disk
(existing-file refusal and exact-spelling check from PR #228) at request time
only when the requester can already read the parent folder of the named path
for this task's person.
"""

from __future__ import annotations

import asyncio
import errno
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.interrupt import InterruptException

from access_control.account_sharing import TeamAccountSharing
from access_control.data_folders import protected_locations
from access_control.decisions import FolderTargetRefused, HandDownRefused
from access_control.entities import (
    AGENT_ROLE_SYSTEM,
    AGENT_ROLE_TEAM_LEAD,
    AGENT_ROLE_WORKER,
    AgentPrincipal,
    PersonPrincipal,
)
from access_control.folders import (
    FolderIdError,
    clear_spelling_cache,
    parent_folder_for_read_check,
    person_folder_id,
)
from access_control.proposals import (
    ACCESS_PROPOSAL_KIND,
    ProposalApplier,
    ProposalCompiler,
    ProposalFolderTargetRefused,
    ProposalRefused,
)
from assistant_gateway.access_inbox import GatewayAccessInboxSettings, GatewayAccessRequestsSource
from custom_agents import access_runtime
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessProposalV1,
    AccessRequestStatus,
    AccessReviewChoice,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    ProposedGrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_tools.providers.access import request_access
from custom_tools.providers.access_proposals import propose_access_change
from runtime_settings.instance_layout import InstanceLayout
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.data_folder_support import store_data_folder
from tests.folder_spelling_support import SimulatedFS, install_simulated_fs
from tests.task_work_support import set_agent_ref

TEAM = "team-disk-gating-test"
ADMIN = PersonPrincipal("admin-1", TEAM, ("admin",))
ALICE = PersonPrincipal("alice", TEAM, ("member",))
BOB = PersonPrincipal("bob", TEAM, ("member",))
BINARY = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class _InterruptContext:
    """Minimal Strands ToolContext stub that records interrupts like a live tool call."""

    def __init__(self, tool_use_id: str) -> None:
        self.tool_use = {"toolUseId": tool_use_id}
        self.raised: list[Any] = []

    def interrupt(self, name: str, *, reason: Any = None) -> None:
        self.raised.append(reason)
        raise InterruptException(SimpleNamespace(id=f"int-{name}", name=name, reason=reason))


@pytest.fixture(autouse=True)
def _reset_state() -> Any:
    forget_task_context_keys()
    use_broker_authority_verifier()
    clear_spelling_cache()
    access_runtime._runtime_access.cache_clear()
    yield
    clear_spelling_cache()
    forget_task_context_keys()
    access_runtime._runtime_access.cache_clear()
    set_agent_ref(None)


def _setup_instance(tmp_path: Path) -> tuple[InstanceLayout, Any, Path]:
    layout = InstanceLayout.at(tmp_path / "inst")
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "team" / "finance").mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "team" / "finance" / "payroll.csv").write_text("alice,100\n", encoding="utf-8")
    (layout.workspaces_dir / "users" / "alice").mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "users" / "bob" / "shared").mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "users" / "bob" / "shared" / "note.txt").write_text("hi\n", encoding="utf-8")
    (layout.workspaces_dir / "users" / "bob" / "private").mkdir(parents=True, exist_ok=True)

    reports_dir = tmp_path / "external_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "q1.csv").write_text("rev,10\n", encoding="utf-8")
    (reports_dir / "sub").mkdir(parents=True, exist_ok=True)
    (reports_dir / "sub" / "item.csv").write_text("item,1\n", encoding="utf-8")

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.root / "manager.db")}})
    store_data_folder(storage, "reports", reports_dir, writable=True, team_id=TEAM)
    return layout, storage, reports_dir


def _people_lookup(person_id: str) -> PersonPrincipal | None:
    return {"admin-1": ADMIN, "alice": ALICE, "bob": BOB}.get(person_id)


def _gateway_source(layout: InstanceLayout, storage: Any) -> GatewayAccessRequestsSource:
    settings = GatewayAccessInboxSettings(
        team_id=TEAM,
        instance_name="test-inst",
        response_route="resp",
        lead_agent_type="TeamArchitect",
        inbox_url="/webchat",
        instance_root=layout.root,
        storage_settings=storage,
        cedar_binary=str(BINARY),
        authorization_enabled=True,
        protected_locations=protected_locations(layout.root),
    )
    source = GatewayAccessRequestsSource(settings)
    source.appliers[ACCESS_PROPOSAL_KIND] = ProposalApplier(
        requests=source.requests,
        instance_root=layout.root,
        catalogs=source.catalogs,
        data_folders=source.data_folders,
        protected=protected_locations(layout.root),
        person=_people_lookup,
    )
    return source


def _make_agent(
    layout: InstanceLayout,
    storage: Any,
    *,
    person: PersonPrincipal = ADMIN,
    agent_type: str = "WebResearchAgent",
    is_team_lead: bool = False,
    task_id: str = "task-1",
) -> SimpleNamespace:
    context = signed_task_token(person.person_id, team_id=TEAM, roles=person.roles)
    meta = SimpleNamespace(
        conversation_id="conv-1",
        gateway_context=SimpleNamespace(canonical_user_id=person.person_id, task_context=context),
    )
    task_manager = SimpleNamespace(
        current_task_id=task_id,
        get_task_info=lambda _tid: SimpleNamespace(meta=meta),
        storage_settings=storage,
    )
    return SimpleNamespace(
        id=f"agent-{agent_type}-{task_id}",
        name=agent_type,
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=is_team_lead,
        access_role="team_lead" if is_team_lead else "worker",
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        test_task_id=task_id,
    )


def _normalize_waiting_message(message: str, request_id: str, path: str) -> str:
    return message.replace(request_id, "<REQ>").replace(path, "<PATH>")


def _decision_row_count(service: Any) -> int:
    return sum(1 for event in service.store.events(TEAM) if event.kind == "decision")


def test_parent_folder_for_read_check() -> None:
    """parent_folder_for_read_check maps children to their parent and roots to themselves."""

    assert parent_folder_for_read_check("data/reports/q1.csv") == "data/reports"
    assert parent_folder_for_read_check("data/reports/sub/item.csv") == "data/reports/sub"
    assert parent_folder_for_read_check("data/reports") == "data/reports"
    assert parent_folder_for_read_check("team/finance/payroll.csv") == "team/finance"
    assert parent_folder_for_read_check("team/Finance") == "team"
    assert parent_folder_for_read_check("team") == "team"
    assert parent_folder_for_read_check("agents/run/log.txt") == "agents/run"
    assert parent_folder_for_read_check("agents") == "agents"
    assert parent_folder_for_read_check("users/alice/notes/report.txt") == "users/alice/notes"
    assert parent_folder_for_read_check("users/alice") == "users/alice"
    with pytest.raises(FolderIdError):
        parent_folder_for_read_check("../outside")
    with pytest.raises(FolderIdError):
        parent_folder_for_read_check("data")


def test_r1_request_access_unreadable_parent_hides_existence_and_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 (F10/C06): request_access on unreadable data/<name> skips disk checks for both agent-lacks and person-lacks."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service

        # Case A: agent lacks READ on data/reports while person (ADMIN) holds it.
        worker = AgentPrincipal("w-r1", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-r1-a")
        sim.stat_calls.clear()
        replies_a: list[tuple[bool, bool, str]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            outcome = requests.submit(
                requester=worker,
                person=ADMIN,
                target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                level=AccessLevel.READ,
                reason="need report",
                task_id=f"t-r1-a-{idx}",
            )
            assert outcome.waiting and outcome.request is not None
            assert outcome.request.status is AccessRequestStatus.WAITING
            assert "Grant the folder" not in outcome.message
            assert "does not match" not in outcome.message
            replies_a.append(
                (
                    outcome.waiting,
                    outcome.already_held,
                    _normalize_waiting_message(outcome.message, outcome.request.request_id, probe),
                )
            )
        assert sim.stat_calls == []
        assert len(set(replies_a)) == 1

        # Case A via the request_access tool itself: existing, missing, and misspelled all pause with identical payload shape.
        agent = _make_agent(layout, storage, person=ADMIN, agent_type="WebResearchAgent", task_id="t-tool-r1")
        set_agent_ref(agent)
        sim.stat_calls.clear()
        interrupt_shapes: list[dict[str, Any]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            ctx = _InterruptContext(f"tu-r1-{idx}")
            with pytest.raises(InterruptException):
                request_access(level="read", reason="need report", tool_context=ctx, folder=probe)
            assert len(ctx.raised) == 1
            reason = dict(ctx.raised[0])
            req_id = reason.pop("access_request_id")
            stored = service.store.get_request(req_id)
            assert stored is not None and stored.status is AccessRequestStatus.WAITING
            reason["summary"] = _normalize_waiting_message(str(reason.get("summary", "")), req_id, probe)
            reason["target"] = "<PATH>"
            interrupt_shapes.append(reason)
        assert sim.stat_calls == []
        assert interrupt_shapes[0] == interrupt_shapes[1] == interrupt_shapes[2]

        # Case B: lead holds team-wide READ on data/reports, but task person (ALICE) lacks READ on data/reports.
        lead = AgentPrincipal("lead-r1", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-r1-b")
        service.grant_by_person(
            ADMIN,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=lead.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                for_person_id=None,
                created_at_utc=service.clock(),
            ),
        )
        sim.stat_calls.clear()
        replies_b: list[tuple[bool, bool, bool, str]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            outcome = requests.submit(
                requester=lead,
                person=ALICE,
                target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                level=AccessLevel.READ,
                reason="need report for alice",
                task_id=f"t-r1-b-{idx}",
            )
            assert outcome.waiting and outcome.request is not None
            assert outcome.request.person_lacks_access is True
            replies_b.append(
                (
                    outcome.waiting,
                    outcome.already_held,
                    outcome.request.person_lacks_access,
                    _normalize_waiting_message(outcome.message, outcome.request.request_id, probe),
                )
            )
        assert sim.stat_calls == []
        assert len(set(replies_b)) == 1
    finally:
        source.close()


def test_r1_propose_access_change_unreadable_parent_hides_existence_and_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 (F10/C08): propose_access_change skips disk checks for grant and block items in unreadable folders."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        lead_agent = _make_agent(
            layout, storage, person=ADMIN, agent_type="TeamArchitect", is_team_lead=True, task_id="t-prop-r1"
        )
        set_agent_ref(lead_agent)

        # Case A: TeamLead lacks READ on data/reports -> proposed grants on existing/missing/case-variant pause identically with 0 stats.
        sim.stat_calls.clear()
        grant_shapes: list[dict[str, Any]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            ctx = _InterruptContext(f"tu-prop-g-{idx}")
            with pytest.raises(InterruptException):
                asyncio.run(
                    propose_access_change(
                        title="Access report",
                        reason="Need report data",
                        grants=[
                            {
                                "agent_type": "TeamArchitect",
                                "target": {"kind": "folder", "id": probe},
                                "level": "read",
                                "reason": "Read report",
                            }
                        ],
                        tool_context=ctx,
                    )
                )
            reason = dict(ctx.raised[0])
            req_id = reason.pop("access_request_id")
            reason.pop("proposal_id", None)
            reason["summary"] = _normalize_waiting_message(str(reason.get("summary", "")), req_id, probe)
            stored = source.requests().service.store.get_request(req_id)
            assert stored is not None and stored.status is AccessRequestStatus.WAITING
            grant_shapes.append(reason)
        assert sim.stat_calls == []
        assert grant_shapes[0] == grant_shapes[1] == grant_shapes[2]

        # Case C (C08): Proposed block item in unreadable data/reports has 0 stats and identical submit replies, then refused at apply when misspelled.
        sim.stat_calls.clear()
        block_shapes: list[dict[str, Any]] = []
        misspelled_block_req_id = ""
        for idx, probe in enumerate(("data/reports/Q1.csv", "data/reports/missing.csv")):
            ctx = _InterruptContext(f"tu-prop-b-{idx}")
            with pytest.raises(InterruptException):
                asyncio.run(
                    propose_access_change(
                        title="Restrict report",
                        reason="Keep report out",
                        blocks=[
                            {
                                "agent_type": "WebResearchAgent",
                                "target": {"kind": "folder", "id": probe},
                                "reason": "Restrict",
                            }
                        ],
                        tool_context=ctx,
                    )
                )
            reason = dict(ctx.raised[0])
            req_id = reason.pop("access_request_id")
            if probe == "data/reports/Q1.csv":
                misspelled_block_req_id = req_id
            reason.pop("proposal_id", None)
            reason["summary"] = _normalize_waiting_message(str(reason.get("summary", "")), req_id, probe)
            block_shapes.append(reason)
        assert sim.stat_calls == []
        assert block_shapes[0] == block_shapes[1]
        # At apply time, ProposalApplier enforces exact spelling on the block item, closes as REFUSED, and stores nothing.
        finished_block = source.requests().decide(misspelled_block_req_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert finished_block.status is AccessRequestStatus.REFUSED
        assert "data/reports/q1.csv" in finished_block.apply_error
        assert not source.requests().service.store.list_team(TEAM)

        # Case B: TeamLead holds team-wide READ on data/reports, but task person (ALICE) lacks READ -> still 0 stats & identical replies.
        service = source.requests().service
        lead = AgentPrincipal("lead-r1", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-prop-alice")
        service.grant_by_person(
            ADMIN,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=lead.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                for_person_id=None,
                created_at_utc=service.clock(),
            ),
        )
        alice_lead_agent = _make_agent(
            layout, storage, person=ALICE, agent_type="TeamArchitect", is_team_lead=True, task_id="t-prop-alice"
        )
        set_agent_ref(alice_lead_agent)
        sim.stat_calls.clear()
        alice_shapes: list[dict[str, Any]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            ctx = _InterruptContext(f"tu-prop-alice-{idx}")
            with pytest.raises(InterruptException):
                asyncio.run(
                    propose_access_change(
                        title="Access report for Alice",
                        reason="Need report",
                        grants=[
                            {
                                "agent_type": "TeamArchitect",
                                "target": {"kind": "folder", "id": probe},
                                "level": "read",
                                "reason": "Read report",
                            }
                        ],
                        tool_context=ctx,
                    )
                )
            reason = dict(ctx.raised[0])
            req_id = reason.pop("access_request_id")
            reason.pop("proposal_id", None)
            reason["summary"] = _normalize_waiting_message(str(reason.get("summary", "")), req_id, probe)
            alice_shapes.append(reason)
        assert sim.stat_calls == []
        assert alice_shapes[0] == alice_shapes[1] == alice_shapes[2]

        # Fail-closed default: ProposalCompiler with can_read_folder=None skips disk checks at submit time.
        sim.stat_calls.clear()
        bare_compiler = ProposalCompiler(
            catalog=service.catalog,
            team_id=TEAM,
            holds=lambda person, target, level: service.holds(person, target, level, task_id=None),
            account_sharing=TeamAccountSharing(service.store, TEAM),
            data_folders=source.data_folders(),
            protected=protected_locations(layout.root),
            grant_exists=service.store.get,
            instance_root=layout.root,
        )
        bare_compiler.compile(
            AccessProposalV1(
                title="Unwired compiler",
                reason="Check fail-closed default",
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                        level=AccessLevel.READ,
                        reason="Read",
                    ),
                ),
            ),
            person=ADMIN,
            task_id="work-bare",
        )
        assert sim.stat_calls == []
    finally:
        source.close()


def test_c01_lead_delegable_parent_grant_no_disk_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: explicit disk mode prevents disk probes across can_read_folder and submit for AUTOMATIC and ASK_OWNER lead grants."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        lead = AgentPrincipal("lead-c01", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-c01")
        worker = AgentPrincipal("w-c01", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-c01")

        # (a) Lead holds an AUTOMATIC delegable READ grant on data/reports (for everyone), while person ALICE lacks READ.
        auto_grant = service.grant_by_person(
            ADMIN,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=lead.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                delegation_depth=1,
                delegation_mode=DelegationMode.AUTOMATIC,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                for_person_id=None,
                created_at_utc=service.clock(),
            ),
        )
        sim.stat_calls.clear()
        assert service.can_read_folder(agent=worker, person=ALICE, folder_id="data/reports", task_id=worker.work_id) is False
        auto_replies: list[tuple[bool, str]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            outcome = requests.submit(
                requester=worker,
                person=ALICE,
                target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                level=AccessLevel.READ,
                reason="need report",
                task_id=f"t-c01-a-{idx}",
            )
            assert outcome.waiting and outcome.request is not None
            auto_replies.append((outcome.waiting, _normalize_waiting_message(outcome.message, outcome.request.request_id, probe)))
        assert sim.stat_calls == []
        assert len(set(auto_replies)) == 1

        # When person ADMIN DOES hold data/reports, can_read_folder returns True via automatic hand-on with 0 disk stats
        # and 0 stored grants: like the real read (F6), it checks only the hand-on's folder, here a data folder's root.
        grants_before = len(service.store.list_team(TEAM))
        sim.stat_calls.clear()
        assert service.can_read_folder(agent=worker, person=ADMIN, folder_id="data/reports", task_id=worker.work_id) is True
        assert sim.stat_calls == []
        assert len(service.store.list_team(TEAM)) == grants_before

        # A failing disk does not change it either: a data folder's root is not checked on disk.
        def _raise_eio(_name: str, _dir_fd: int) -> None:
            raise OSError(errno.EIO, "Input/output error")

        sim_eio = SimulatedFS(case_insensitive=True, on_stat=_raise_eio)
        install_simulated_fs(monkeypatch, sim_eio)
        assert service.can_read_folder(agent=worker, person=ADMIN, folder_id="data/reports", task_id=worker.work_id) is True
        assert sim_eio.stat_calls == []
        install_simulated_fs(monkeypatch, sim, patch_safe_open=True)

        # (b) Replace with an ASK_OWNER delegable READ grant on data/reports for ADMIN (person holds READ, worker lacks READ).
        service.revoke(auto_grant.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id))
        service.grant_by_person(
            ADMIN,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=lead.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                delegation_depth=1,
                delegation_mode=DelegationMode.ASK_OWNER,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                for_person_id=ADMIN.person_id,
                created_at_utc=service.clock(),
            ),
        )
        sim.stat_calls.clear()
        assert service.can_read_folder(agent=worker, person=ADMIN, folder_id="data/reports", task_id=worker.work_id) is False
        ask_replies: list[tuple[bool, int, str]] = []
        for idx, probe in enumerate(("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")):
            outcome = requests.submit(
                requester=worker,
                person=ADMIN,
                target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                level=AccessLevel.READ,
                reason="need report",
                task_id=f"t-c01-b-{idx}",
            )
            assert outcome.waiting and outcome.request is not None
            assert len(outcome.request.grant_ids) == 1
            pending = service.store.get(outcome.request.grant_ids[0])
            assert pending is not None and pending.status is GrantStatus.PENDING
            ask_replies.append(
                (
                    outcome.waiting,
                    len(outcome.request.grant_ids),
                    _normalize_waiting_message(outcome.message, outcome.request.request_id, probe),
                )
            )
        assert sim.stat_calls == []
        assert len(set(ask_replies)) == 1
    finally:
        source.close()


@pytest.mark.parametrize(
    "scenario",
    [
        "standard_access",
        "direct_grant",
        "task_grant",
        "unused_one_time_grant",
        "shared_with",
        "automatic_lead_hand_on",
        "agent_block",
        "person_lacking_access",
        "system_work",
    ],
)
def test_c02_can_read_folder_matches_decide_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """C02: can_read_folder matches decide_folder(is_file=False, level=READ, consume=False, hand_on_for_task=True).allowed with zero side effects."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        service = source.requests().service
        work_id = f"work-c02-{scenario}"
        worker = AgentPrincipal("w-c02", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id=work_id)
        lead = AgentPrincipal("lead-c02", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id=work_id)
        system_agent = AgentPrincipal("sys-c02", "SystemMaintenance", AGENT_ROLE_SYSTEM, TEAM, work_id=work_id)
        bob_shared = f"{person_folder_id('bob')}/shared"
        bob_private = f"{person_folder_id('bob')}/private"

        agent: AgentPrincipal = worker
        person: PersonPrincipal | None = ALICE
        probes: list[tuple[str, bool]] = []
        one_time_grant_id: str | None = None

        if scenario == "standard_access":
            probes = [("team/finance", True), (person_folder_id("alice"), True), ("data/reports", False)]
        elif scenario == "direct_grant":
            agent = lead
            person = ADMIN
            service.grant_by_person(
                ADMIN,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=lead.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.UNTIL_REVOKED,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                    for_person_id=ADMIN.person_id,
                    created_at_utc=service.clock(),
                ),
            )
            probes = [("data/reports", True), ("data/reports/sub", True)]
        elif scenario == "task_grant":
            person = ADMIN
            service.grant_by_person(
                ADMIN,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=worker.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.TASK,
                    task_id=work_id,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                    for_person_id=ADMIN.person_id,
                    created_at_utc=service.clock(),
                ),
            )
            probes = [("data/reports", True), ("data/reports/sub", True)]
        elif scenario == "unused_one_time_grant":
            person = ADMIN
            created = service.grant_by_person(
                ADMIN,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=worker.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.ONE_TIME,
                    task_id=work_id,
                    uses_remaining=1,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                    for_person_id=ADMIN.person_id,
                    created_at_utc=service.clock(),
                ),
            )
            one_time_grant_id = created.grant_id
            probes = [("data/reports", True)]
        elif scenario == "shared_with":
            service.grant_by_person(
                BOB,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id=bob_shared),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.UNTIL_REVOKED,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id),
                    created_at_utc=service.clock(),
                ),
            )
            probes = [(bob_shared, True), (bob_private, False)]
        elif scenario == "automatic_lead_hand_on":
            person = ADMIN
            service.grant_by_person(
                ADMIN,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=lead.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.UNTIL_REVOKED,
                    delegation_depth=1,
                    delegation_mode=DelegationMode.AUTOMATIC,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                    for_person_id=ADMIN.person_id,
                    created_at_utc=service.clock(),
                ),
            )
            probes = [("data/reports", True), ("data/reports/sub", True)]
        elif scenario == "agent_block":
            source.requests().block(
                ADMIN,
                subject=worker.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="team/finance"),
                reason="Blocked from finance",
            )
            probes = [("team/finance", False), ("team", True)]
        elif scenario == "person_lacking_access":
            agent = lead
            person = ALICE
            service.grant_by_person(
                ADMIN,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=lead.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.UNTIL_REVOKED,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                    for_person_id=None,
                    created_at_utc=service.clock(),
                ),
            )
            probes = [("data/reports", False)]
        elif scenario == "system_work":
            agent = system_agent
            person = None
            probes = [("team/finance", True), ("data/reports", False)]

        for folder_id, expected in probes:
            grants_before = len(service.store.list_team(TEAM))
            decisions_before = _decision_row_count(service)
            sim.stat_calls.clear()

            got = service.can_read_folder(agent=agent, person=person, folder_id=folder_id, task_id=work_id)
            assert got is expected
            assert sim.stat_calls == []
            assert len(service.store.list_team(TEAM)) == grants_before
            assert _decision_row_count(service) == decisions_before
            if one_time_grant_id is not None:
                stored_ot = service.store.get(one_time_grant_id)
                assert stored_ot is not None and stored_ot.uses_remaining == 1

            decided = service.decide_folder(
                agent=agent,
                person=person,
                target_id=folder_id,
                is_file=False,
                level=AccessLevel.READ,
                task_id=work_id,
                consume=False,
                hand_on_for_task=True,
            )
            assert got is decided.allowed

        # Invalid folder id and non-system work without a person return False.
        assert service.can_read_folder(agent=worker, person=ADMIN, folder_id="../outside", task_id=work_id) is False
        assert service.can_read_folder(agent=worker, person=None, folder_id="team/finance", task_id=work_id) is False
    finally:
        source.close()


def test_r2_parent_readable_keeps_immediate_file_and_spelling_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: when requester can read the parent folder, request_access and propose_access_change still refuse files and misspellings immediately."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        worker = AgentPrincipal("w-r2", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-r2")
        lead = AgentPrincipal("lead-r2", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-r2")

        # Give TeamLead an AUTOMATIC delegable READ grant on data/reports for ADMIN -> both lead and worker can read data/reports.
        service.grant_by_person(
            ADMIN,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=lead.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                delegation_depth=1,
                delegation_mode=DelegationMode.AUTOMATIC,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                for_person_id=ADMIN.person_id,
                created_at_utc=service.clock(),
            ),
        )

        # Worker (reading data/reports via automatic lead hand-on) gets immediate file & spelling refusals on data/reports/*.
        with pytest.raises(FolderTargetRefused) as file_exc:
            requests.submit(
                requester=worker,
                person=ADMIN,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                level=AccessLevel.WRITE,
                reason="edit q1",
                task_id="t-r2-1",
            )
        assert "Grant the folder 'data/reports' instead." in str(file_exc.value)

        with pytest.raises(FolderTargetRefused) as spell_exc:
            requests.submit(
                requester=worker,
                person=ADMIN,
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/Q1.csv"),
                level=AccessLevel.WRITE,
                reason="edit q1 misspelled",
                task_id="t-r2-2",
            )
        assert "data/reports/q1.csv" in str(spell_exc.value)
        assert not service.store.list_requests(TEAM, status=AccessRequestStatus.WAITING)

        # TeamLead (holding READ on data/reports) gets immediate refusals from propose_access_change for file grants and misspelled blocks.
        lead_agent = _make_agent(
            layout, storage, person=ADMIN, agent_type="TeamArchitect", is_team_lead=True, task_id="t-r2-prop"
        )
        set_agent_ref(lead_agent)

        file_res = json.loads(
            asyncio.run(
                propose_access_change(
                    title="Write q1",
                    reason="Edit report",
                    grants=[
                        {
                            "agent_type": "TeamArchitect",
                            "target": {"kind": "folder", "id": "data/reports/q1.csv"},
                            "level": "write",
                            "reason": "Write q1",
                        }
                    ],
                    tool_context=_InterruptContext("tu-r2-file"),
                )
            )
        )
        assert file_res["status"] == "refused"
        assert "Grant the folder 'data/reports' instead." in file_res["reason"]

        spell_res = json.loads(
            asyncio.run(
                propose_access_change(
                    title="Misspelled block",
                    reason="Restrict report",
                    blocks=[
                        {
                            "agent_type": "WebResearchAgent",
                            "target": {"kind": "folder", "id": "data/reports/Q1.csv"},
                            "reason": "Restrict",
                        }
                    ],
                    tool_context=_InterruptContext("tu-r2-spell"),
                )
            )
        )
        assert spell_res["status"] == "refused"
        assert "data/reports/q1.csv" in spell_res["reason"]
    finally:
        source.close()


def test_r4_blocked_path_refused_before_disk_check_even_when_parent_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4: a block on a path inside a readable folder is still refused before any disk check."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        worker = AgentPrincipal("w-r4", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-r4")

        # Worker can read data/reports, but is blocked on data/reports/sub.
        service.grant_by_person(
            ADMIN,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=worker.type_subject(),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.TASK,
                task_id="work-r4",
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                for_person_id=ADMIN.person_id,
                created_at_utc=service.clock(),
            ),
        )
        requests.block(
            ADMIN,
            subject=worker.type_subject(),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/sub"),
            reason="Subfolder restricted",
        )

        sim.stat_calls.clear()
        for probe in ("data/reports/sub/item.csv", "data/reports/sub/missing.csv", "data/reports/sub/ITEM.csv"):
            with pytest.raises(HandDownRefused) as exc_info:
                requests.submit(
                    requester=worker,
                    person=ADMIN,
                    target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                    level=AccessLevel.READ,
                    reason="check sub",
                    task_id="t-r4",
                )
            assert not isinstance(exc_info.value, FolderTargetRefused)
            assert "is blocked from" in str(exc_info.value)
        assert sim.stat_calls == []
    finally:
        source.close()


def test_check_folder_target_error_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirmed folder defects raise FolderTargetRefused/ProposalFolderTargetRefused; unverifiable I/O and authority stay plain."""

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        service = source.requests().service
        lead = AgentPrincipal("lead-cls", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-cls")

        # 1. Confirmed file-path defect -> FolderTargetRefused.
        with pytest.raises(FolderTargetRefused):
            service.check_folder_target(TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"), for_block=False)

        # 2. Confirmed spelling mismatch -> FolderTargetRefused.
        with pytest.raises(FolderTargetRefused):
            service.check_folder_target(TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/Q1.csv"), for_block=True)

        # 3. grant_by_person: authority refusal stays plain HandDownRefused; file defect raises FolderTargetRefused.
        with pytest.raises(HandDownRefused) as auth_exc:
            service.grant_by_person(
                ALICE,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=lead.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.UNTIL_REVOKED,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
                    for_person_id=ALICE.person_id,
                    created_at_utc=service.clock(),
                ),
            )
        assert not isinstance(auth_exc.value, FolderTargetRefused)

        with pytest.raises(FolderTargetRefused):
            service.grant_by_person(
                ADMIN,
                GrantV1(
                    grant_id="new",
                    team_id=TEAM,
                    kind=GrantKind.ACCESS,
                    subject=lead.type_subject(),
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.UNTIL_REVOKED,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
                    for_person_id=ADMIN.person_id,
                    created_at_utc=service.clock(),
                ),
            )

        # 4. ProposalCompiler: confirmed defect -> ProposalFolderTargetRefused; EIO unverifiable -> plain ProposalRefused.
        compiler = ProposalCompiler(
            catalog=service.catalog,
            team_id=TEAM,
            holds=lambda person, target, level: service.holds(person, target, level, task_id=None),
            account_sharing=TeamAccountSharing(service.store, TEAM),
            data_folders=source.data_folders(),
            protected=protected_locations(layout.root),
            grant_exists=service.store.get,
            instance_root=layout.root,
            can_read_folder=lambda _folder_id: True,
        )
        file_prop = AccessProposalV1(
            title="File grant",
            reason="Test",
            grants=(
                ProposedGrantV1(
                    agent_type="TeamArchitect",
                    target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                    level=AccessLevel.READ,
                    reason="Read",
                ),
            ),
        )
        with pytest.raises(ProposalFolderTargetRefused):
            compiler.compile(file_prop, person=ADMIN, task_id="work-cls")

        def _raise_eio(_name: str, _dir_fd: int) -> None:
            raise OSError(errno.EIO, "Input/output error")

        sim_eio = SimulatedFS(case_insensitive=True, on_stat=_raise_eio)
        install_simulated_fs(monkeypatch, sim_eio)
        clear_spelling_cache()

        with pytest.raises(HandDownRefused) as eio_service_exc:
            service.check_folder_target(TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"), for_block=False)
        assert not isinstance(eio_service_exc.value, FolderTargetRefused)

        with pytest.raises(ProposalRefused) as eio_prop_exc:
            compiler.compile(file_prop, person=ADMIN, task_id="work-cls")
        assert not isinstance(eio_prop_exc.value, ProposalFolderTargetRefused)
    finally:
        source.close()


def _folder_grant(
    service: Any,
    subject: SubjectRefV1,
    folder_id: str,
    *,
    kind: GrantKind = GrantKind.ACCESS,
    for_person_id: str | None = None,
    automatic_hand_on: bool = False,
    task_id: str | None = None,
) -> GrantV1:
    """An administrator's READ grant (or block) on ``folder_id``: lasting, or for ``task_id`` only.

    ``automatic_hand_on`` lets the team lead hand it on without asking.
    """

    extra: dict[str, Any] = (
        {"delegation_depth": 1, "delegation_mode": DelegationMode.AUTOMATIC} if automatic_hand_on else {}
    )
    if task_id is not None:
        extra |= {"lifetime": GrantLifetime.TASK, "task_id": task_id}
    return service.grant_by_person(
        ADMIN,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            kind=kind,
            subject=subject,
            target=TargetRefV1(kind=TargetKind.FOLDER, id=folder_id),
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
            for_person_id=for_person_id,
            created_at_utc=service.clock(),
            **({"lifetime": GrantLifetime.UNTIL_REVOKED} | extra),
        ),
    )


def _submit_replies(
    requests: Any, worker: AgentPrincipal, person: PersonPrincipal, probes: tuple[str, ...], label: str
) -> list[tuple[bool, tuple[str, ...], str]]:
    """Each probe's reply, normalized so only what could depend on the disk is compared."""

    replies = []
    for idx, probe in enumerate(probes):
        outcome = requests.submit(
            requester=worker,
            person=person,
            target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
            level=AccessLevel.READ,
            reason="need report",
            task_id=f"t-{label}-{idx}",
        )
        assert outcome.request is not None
        replies.append(
            (
                outcome.waiting,
                outcome.request.grant_ids,
                _normalize_waiting_message(outcome.message, outcome.request.request_id, probe),
            )
        )
    return replies


def _worker_active_grants(service: Any, worker: AgentPrincipal) -> list[GrantV1]:
    return [
        grant
        for grant in service.store.list_team(TEAM)
        if grant.subject == worker.type_subject() and grant.status is GrantStatus.ACTIVE
    ]


def test_f1_lead_blocked_inside_its_folder_hands_down_nothing_that_depends_on_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 (GEN-1): the worker cannot read data/reports because TeamLead is blocked inside it.

    TeamLead's automatic grant still covers each file, but an automatic
    hand-down would be active at once and would need the disk check, so every
    request goes to a person with the same reply and no disk access.
    """

    layout, storage, _reports = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        lead = AgentPrincipal("lead-f1", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-f1")
        worker = AgentPrincipal("w-f1", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-f1")
        _folder_grant(service, lead.type_subject(), "data/reports", automatic_hand_on=True)
        _folder_grant(service, lead.type_subject(), "data/reports/sub", kind=GrantKind.BLOCK)
        assert service.can_read_folder(agent=worker, person=ADMIN, folder_id="data/reports", task_id=worker.work_id) is False

        sim.stat_calls.clear()
        replies = _submit_replies(
            requests, worker, ADMIN, ("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv"), "f1a"
        )
        assert sim.stat_calls == []
        assert len(set(replies)) == 1
        assert replies[0][0] is True and replies[0][1] == ()
        assert _worker_active_grants(service, worker) == []
    finally:
        source.close()


def test_f1_person_with_only_exact_path_grants_gets_no_hand_down_that_depends_on_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 (SEC-2): the person holds only exact paths inside data/reports, so the worker cannot read the folder.

    One path became a file after its grant was made and the other is still
    missing; both requests wait for a person with the same reply, no disk access
    and no active grant stored without the folder check.
    """

    layout, storage, reports = _setup_instance(tmp_path)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        lead = AgentPrincipal("lead-f1b", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-f1b")
        worker = AgentPrincipal("w-f1b", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-f1b")
        _folder_grant(service, lead.type_subject(), "data/reports", automatic_hand_on=True)
        alice = SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id)
        _folder_grant(service, alice, "data/reports/later_file")
        _folder_grant(service, alice, "data/reports/later_missing")
        (reports / "later_file").write_text("x\n", encoding="utf-8")
        sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
        install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
        assert service.can_read_folder(agent=worker, person=ALICE, folder_id="data/reports", task_id=worker.work_id) is False

        sim.stat_calls.clear()
        replies = _submit_replies(
            requests, worker, ALICE, ("data/reports/later_file", "data/reports/later_missing"), "f1b"
        )
        assert sim.stat_calls == []
        assert len(set(replies)) == 1
        assert replies[0][0] is True and replies[0][1] == ()
        assert _worker_active_grants(service, worker) == []
    finally:
        source.close()


def test_f4_block_on_the_exact_target_in_a_readable_folder_is_refused_before_any_disk_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 (EVID-1) / R4: the worker reads data/reports, so only the block order keeps the disk out.

    Blocks sit on the requested paths themselves (an existing file, a missing
    name and a case variant of an existing file); each request is refused for
    the block with no disk access, so a disk check moved before the block check
    fails this test.
    """

    layout, storage, _reports = _setup_instance(tmp_path)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        worker = AgentPrincipal("w-f4", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-f4")
        _folder_grant(
            service, worker.type_subject(), "data/reports", for_person_id=ADMIN.person_id, task_id=worker.work_id
        )
        probes = ("data/reports/q1.csv", "data/reports/missing.csv", "data/reports/Q1.csv")
        # Made on the real (case-sensitive) disk, where Q1.csv is simply missing.
        for probe in probes:
            requests.block(
                ADMIN, subject=worker.type_subject(), target=TargetRefV1(kind=TargetKind.FOLDER, id=probe), reason="r"
            )
        sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
        install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
        assert service.can_read_folder(agent=worker, person=ADMIN, folder_id="data/reports", task_id=worker.work_id) is True

        sim.stat_calls.clear()
        for idx, probe in enumerate(probes):
            with pytest.raises(HandDownRefused) as exc_info:
                requests.submit(
                    requester=worker,
                    person=ADMIN,
                    target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                    level=AccessLevel.READ,
                    reason="check",
                    task_id=f"t-f4-{idx}",
                )
            assert not isinstance(exc_info.value, FolderTargetRefused)
            assert "is blocked from" in str(exc_info.value)
        assert sim.stat_calls == []
    finally:
        source.close()


def test_f6_parent_read_check_answers_as_a_real_read_when_the_folder_became_a_file(tmp_path: Path) -> None:
    """F6 (SEC-1): TeamLead's automatic grant on data/reports/later was made while it was missing; it became a file.

    The real read refuses (the hand-on checks the folder on disk), so the
    parent-read check says no too, and the request goes to a person exactly
    like one under a path TeamLead holds nothing on.
    """

    layout, storage, reports = _setup_instance(tmp_path)
    source = _gateway_source(layout, storage)
    try:
        requests = source.requests()
        service = requests.service
        lead = AgentPrincipal("lead-f6", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-f6")
        _folder_grant(service, lead.type_subject(), "data/reports/later", automatic_hand_on=True)
        (reports / "later").write_text("x\n", encoding="utf-8")

        replies = []
        for idx, probe in enumerate(("data/reports/later/x", "data/reports/never/x")):
            worker = AgentPrincipal(f"w-f6-{idx}", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id=f"work-f6-{idx}")
            parent = probe.rsplit("/", 1)[0]
            preview = service.can_read_folder(agent=worker, person=ADMIN, folder_id=parent, task_id=worker.work_id)
            real = service.decide_folder(
                agent=worker,
                person=ADMIN,
                target_id=parent,
                is_file=False,
                level=AccessLevel.READ,
                task_id=worker.work_id,
                hand_on_for_task=True,
            )
            assert preview is False and real.allowed is False
            outcome = requests.submit(
                requester=worker,
                person=ADMIN,
                target=TargetRefV1(kind=TargetKind.FOLDER, id=probe),
                level=AccessLevel.READ,
                reason="r",
                task_id=f"t-f6-{idx}",
            )
            assert outcome.waiting and outcome.request is not None
            replies.append(_normalize_waiting_message(outcome.message, outcome.request.request_id, probe))
        assert len(set(replies)) == 1
    finally:
        source.close()
