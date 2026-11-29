"""Tests for apply-time folder target refusals closing requests as REFUSED (F9 / R3 / C05).

Verifies that when a person approves an access request or access proposal whose
folder target fails confirmed on-disk checks (existing file path or wrong
spelling), trusted code stores zero grants/effects, closes the request with
``AccessRequestStatus.REFUSED`` and the reason in ``apply_error``, notifies the
Inbox, and queues ``AccessRequestResolvedV1`` delivery instead of leaving the
request stuck in ``WAITING``.
"""

from __future__ import annotations

import errno
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from access_control import folders
from access_control import proposals as proposals_mod
from access_control import safe_open
from access_control.account_sharing import TeamAccountSharing
from access_control.data_folders import protected_locations
from access_control.decisions import HandDownRefused
from access_control.entities import (
    AGENT_ROLE_TEAM_LEAD,
    AGENT_ROLE_WORKER,
    AgentPrincipal,
    PersonPrincipal,
)
from access_control.folders import (
    FolderTargetUnverifiableError,
    check_folder_target,
    clear_spelling_cache,
)
from access_control.proposals import (
    ACCESS_PROPOSAL_KIND,
    ProposalApplier,
    ProposalCompiler,
)
from access_control.operator_commands import describe_request
from access_control.requests import (
    DECISION_NOT_SAVED,
    CLOSED_REFUSED_EVENT,
    REFUSED_WHEN_APPLIED,
    AccessRequests,
    DecisionRecoveryPending,
)
from assistant_gateway.access_inbox import GatewayAccessInboxSettings, GatewayAccessRequestsSource
from custom_tools.providers.access_proposals import _result as proposal_result
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessProposalV1,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    ChangeProposalV1,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    ProposedDataFolderV1,
    ProposedGrantV1,
    ProposedHttpToolV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from id_generation import new_id
from runtime_settings.instance_layout import InstanceLayout
from storage.config import resolve_storage_settings
from tests.data_folder_support import store_data_folder
from tests.folder_spelling_support import SimulatedFS, install_simulated_fs

TEAM = "team-apply-refusal-test"
ADMIN = PersonPrincipal("admin-1", TEAM, ("admin",))
ALICE = PersonPrincipal("alice", TEAM, ("member",))
BINARY = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class _RecordingInbox:
    """Inbox double that records opened reviews and finished requests."""

    def __init__(self) -> None:
        self.opened: list[AccessRequestV1] = []
        self.finished: list[AccessRequestV1] = []
        self.notices: list[Any] = []

    def open_review(self, request: AccessRequestV1) -> None:
        self.opened.append(request)

    def send_notice(self, notice: Any) -> None:
        self.notices.append(notice)

    def request_finished(self, request: AccessRequestV1) -> None:
        self.finished.append(request)


@pytest.fixture(autouse=True)
def _reset_cache() -> Any:
    clear_spelling_cache()
    yield
    clear_spelling_cache()


def _setup_instance(tmp_path: Path) -> tuple[InstanceLayout, Any, Path]:
    layout = InstanceLayout.at(tmp_path / "inst")
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "team" / "finance").mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "team" / "finance" / "payroll.csv").write_text("alice,100\n", encoding="utf-8")

    reports_dir = tmp_path / "external_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "q1.csv").write_text("rev,10\n", encoding="utf-8")

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.root / "manager.db")}})
    store_data_folder(storage, "reports", reports_dir, writable=True, team_id=TEAM)
    return layout, storage, reports_dir


def _people_lookup(person_id: str) -> PersonPrincipal | None:
    return {"admin-1": ADMIN, "alice": ALICE}.get(person_id)


def _gateway_source(layout: InstanceLayout, storage: Any) -> tuple[GatewayAccessRequestsSource, _RecordingInbox]:
    inbox = _RecordingInbox()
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
    return source, inbox


def _requests_with_inbox(source: GatewayAccessRequestsSource, inbox: _RecordingInbox) -> AccessRequests:
    requests = source.requests()
    requests.inbox = inbox
    return requests


def _claim_ids(layout: InstanceLayout, request_id: str) -> list[str]:
    """Decision claims stored for ``request_id`` (read straight from the SQLite store)."""

    with sqlite3.connect(layout.root / "manager.db") as conn:
        rows = conn.execute("SELECT claim_id FROM access_request_claims WHERE request_id = ?", (request_id,)).fetchall()
    return [row[0] for row in rows]


def _submit_proposal_request(
    source: GatewayAccessRequestsSource,
    inbox: _RecordingInbox,
    layout: InstanceLayout,
    proposal: AccessProposalV1,
    *,
    lead: AgentPrincipal,
    person: PersonPrincipal = ADMIN,
    task_id: str = "task-prop-1",
) -> AccessRequestV1:
    requests = _requests_with_inbox(source, inbox)
    service = requests.service
    compiler = ProposalCompiler(
        catalog=service.catalog,
        team_id=TEAM,
        holds=lambda p, target, level: service.holds(p, target, level, task_id=None),
        account_sharing=TeamAccountSharing(service.store, TEAM),
        data_folders=source.data_folders(),
        protected=protected_locations(layout.root),
        grant_exists=service.store.get,
        instance_root=layout.root,
        can_read_folder=lambda folder_id: service.can_read_folder(
            agent=lead, person=person, folder_id=folder_id, task_id=lead.work_id
        ),
    )
    compiled = compiler.compile(proposal, person=person, task_id=lead.work_id)
    change_id = new_id("proposal")
    service.store.save_plan(
        TEAM,
        change_id,
        ACCESS_PROPOSAL_KIND,
        compiled.digest,
        compiled.proposal.model_dump(mode="json"),
        at=service.clock(),
    )
    outcome = requests.submit_change(
        requester=lead,
        person=person,
        proposal=ChangeProposalV1(
            kind=ACCESS_PROPOSAL_KIND,
            change_id=change_id,
            plan_digest=compiled.digest,
            title=proposal.title,
            summary=f"Access proposal: {proposal.title}",
            effect=tuple(r.text for r in compiled.rows),
            items=compiled.rows,
        ),
        reason=proposal.reason,
        task_id=task_id,
    )
    assert outcome.request is not None
    return outcome.request


def test_r3_regular_request_file_target_refused_at_apply_closes_and_queues_resolution(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """R3/F9: approving a request for an existing file closes it as REFUSED with reason, zero grants, and queued resolution."""

    layout, storage, _reports_dir = _setup_instance(tmp_path)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        worker = AgentPrincipal("w-1", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-f9-1")

        # Worker cannot read data/reports, so submit skips disk check and stores WAITING.
        outcome = requests.submit(
            requester=worker,
            person=ADMIN,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
            level=AccessLevel.READ,
            reason="Read q1",
            task_id="task-f9-1",
        )
        assert outcome.waiting and outcome.request is not None
        req_id = outcome.request.request_id

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="access_control.requests"):
            finished = requests.decide(req_id, ADMIN, AccessReviewChoice.APPROVE)

        assert finished.status is AccessRequestStatus.REFUSED
        assert "Grant the folder 'data/reports' instead." in finished.apply_error
        assert finished.grant_ids == ()
        assert finished.decided_by == SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id)
        assert finished.decided_at_utc is not None

        # Stored state: REFUSED, zero grants, queued for resolution delivery.
        stored = service.store.get_request(req_id)
        assert stored is not None
        assert stored.status is AccessRequestStatus.REFUSED
        assert "Grant the folder 'data/reports' instead." in stored.apply_error
        assert not service.store.list_team(TEAM)
        assert [r.request_id for r in inbox.finished] == [req_id]
        assert inbox.finished[0].status is AccessRequestStatus.REFUSED
        unsent = [r.request_id for r in service.store.unsent_resolutions(TEAM)]
        assert req_id in unsent
        service.store.mark_resolution_sent(req_id)
        assert req_id not in [r.request_id for r in service.store.unsent_resolutions(TEAM)]

        # /access lists it with why applying was refused.
        line = describe_request(requests, stored)
        assert line.startswith(f"{req_id} refused (approve) [{REFUSED_WHEN_APPLIED}: ")
        assert "Grant the folder 'data/reports' instead" in line

        # A second decision on the closed REFUSED request is refused cleanly.
        with pytest.raises(HandDownRefused, match="already refused"):
            requests.decide(req_id, ADMIN, AccessReviewChoice.APPROVE)

        # Logged at WARNING with the closing event (F9: not the still-waiting one), never at ERROR.
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert any(
            f"event={CLOSED_REFUSED_EVENT}" in r.getMessage() and req_id in r.getMessage() for r in warnings
        )
        assert "event=access_decision_folder_target_refused" not in caplog.text
        assert errors == []
        assert "event=access_decision_failed" not in caplog.text
    finally:
        source.close()


def test_r3_pending_hand_down_file_target_refused_at_apply_denies_pending_grant(tmp_path: Path) -> None:
    """R3/F9: approving a PENDING ASK_OWNER hand-down on a file closes as REFUSED and denies the pending grant."""

    layout, storage, _reports_dir = _setup_instance(tmp_path)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        lead = AgentPrincipal("lead-1", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-pend-1")
        worker = AgentPrincipal("w-1", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-pend-1")

        # Team lead holds ASK_OWNER delegable READ on data/reports; worker cannot read parent, so hand-down stays PENDING with no disk probe.
        parent_grant = service.grant_by_person(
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
        outcome = requests.submit(
            requester=worker,
            person=ADMIN,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
            level=AccessLevel.READ,
            reason="Read q1 via ask-owner hand-down",
            task_id="task-pend-1",
        )
        assert outcome.waiting and outcome.request is not None
        assert len(outcome.request.grant_ids) == 1
        pending_id = outcome.request.grant_ids[0]
        pending = service.store.get(pending_id)
        assert pending is not None and pending.status is GrantStatus.PENDING

        finished = requests.decide(outcome.request.request_id, ADMIN, AccessReviewChoice.APPROVE)
        assert finished.status is AccessRequestStatus.REFUSED
        assert "Grant the folder 'data/reports' instead." in finished.apply_error
        # F11: the refused request still links to the hand-down that waited for this approval.
        assert finished.grant_ids == (pending_id,)
        stored_refused = service.store.get_request(outcome.request.request_id)
        assert stored_refused is not None and stored_refused.grant_ids == (pending_id,)

        # Pending hand-down is denied; only the original lead parent grant remains active.
        after = service.store.get(pending_id)
        assert after is not None and after.status is GrantStatus.DENIED
        active_ids = [g.grant_id for g in service.store.list_team(TEAM) if g.status is GrantStatus.ACTIVE]
        assert active_ids == [parent_grant.grant_id]
        assert [r.request_id for r in inbox.finished] == [outcome.request.request_id]
    finally:
        source.close()


def test_r3_regular_request_misspelled_target_refused_at_apply_closes_with_disk_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3/F9: approving a misspelled folder request in an unreadable folder closes as REFUSED naming the disk spelling."""

    layout, storage, _reports_dir = _setup_instance(tmp_path)
    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        worker = AgentPrincipal("w-spell", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-spell-1")

        outcome = requests.submit(
            requester=worker,
            person=ADMIN,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/Q1.csv"),
            level=AccessLevel.READ,
            reason="Read misspelled report",
            task_id="task-spell-1",
        )
        assert outcome.waiting and outcome.request is not None
        finished = requests.decide(outcome.request.request_id, ADMIN, AccessReviewChoice.APPROVE)

        assert finished.status is AccessRequestStatus.REFUSED
        assert "data/reports/q1.csv" in finished.apply_error
        assert not service.store.list_team(TEAM)
        assert outcome.request.request_id in [r.request_id for r in service.store.unsent_resolutions(TEAM)]
    finally:
        source.close()


def test_r3_proposal_compile_and_store_refusals_close_with_full_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3/F9: ProposalApplier closes both compile-time and _store-time folder refusals as REFUSED with zero stored effects."""

    layout, storage, reports_dir = _setup_instance(tmp_path)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        lead = AgentPrincipal("lead-prop", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-prop-1")

        # (a) Compile-time refusal: newly proposed data folder containing an existing file targeted by a grant.
        proposed_ext = tmp_path / "proposed_ext"
        proposed_ext.mkdir()
        (proposed_ext / "secret.csv").write_text("secret\n", encoding="utf-8")
        compile_req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Register ext and grant file",
                reason="Use external data",
                data_folders=(ProposedDataFolderV1(name="newext", path=str(proposed_ext), writable=False),),
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/newext/secret.csv"),
                        level=AccessLevel.READ,
                        reason="Read secret",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-prop-compile",
        )
        finished_compile = requests.decide(compile_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert finished_compile.status is AccessRequestStatus.REFUSED
        assert "Grant the folder 'data/newext' instead." in finished_compile.apply_error
        assert finished_compile.grant_ids == ()
        # propose_access_change's resumed call returns the refusal with its reason.
        told = proposal_result(finished_compile)
        assert told["status"] == "refused" and told["reason"] == finished_compile.apply_error
        assert told["message"].startswith(REFUSED_WHEN_APPLIED) and "Nothing in the proposal was applied" in told["message"]
        assert all(rec.name != "newext" for rec in source.data_folders().records())
        assert not service.store.list_team(TEAM)
        assert compile_req.request_id in [r.request_id for r in service.store.unsent_resolutions(TEAM)]
        assert [r.request_id for r in inbox.finished] == [compile_req.request_id]

        # (b) _store-time refusal AFTER writing an external HTTP tool file: tool file is rolled back, request closes as REFUSED.
        real_write = proposals_mod.write_instance_tool
        soon_file = reports_dir / "soon_file"

        def _write_then_create_file(*args: Any, **kwargs: Any) -> Any:
            result = real_write(*args, **kwargs)
            soon_file.write_text("became a file after compile\n", encoding="utf-8")
            return result

        monkeypatch.setattr(proposals_mod, "write_instance_tool", _write_then_create_file)

        store_req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Add API and soon_file grant",
                reason="Test store-time rollback",
                tools=(
                    ProposedHttpToolV1(
                        tool_id="http:apply_rollback_api",
                        display_name="Rollback API",
                        description="Test API",
                        hosts=("api.example.com",),
                    ),
                ),
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/soon_file"),
                        level=AccessLevel.READ,
                        reason="Read soon_file",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-prop-store",
        )
        finished_store = requests.decide(store_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert finished_store.status is AccessRequestStatus.REFUSED
        assert "Grant the folder 'data/reports' instead." in finished_store.apply_error
        assert finished_store.grant_ids == ()
        # External tool file was rolled back; zero grants, zero recovery rows, zero claims remain.
        assert not (layout.instance_tools_dir / "http_apply_rollback_api.yaml").exists()
        assert not list(layout.instance_tools_dir.glob("*apply_rollback_api*"))
        assert not service.store.list_team(TEAM)
        assert not service.store.decision_recoveries(TEAM)
        assert _claim_ids(layout, compile_req.request_id) == []
        assert _claim_ids(layout, store_req.request_id) == []
        assert [r.request_id for r in inbox.finished] == [compile_req.request_id, store_req.request_id]
        assert store_req.request_id in [r.request_id for r in service.store.unsent_resolutions(TEAM)]
    finally:
        source.close()


def test_c05_transient_unverifiable_and_authority_refusals_keep_request_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C05: transient disk I/O errors (PathSpellingUnverifiableError) and authority refusals keep the request WAITING."""

    layout, storage, _reports_dir = _setup_instance(tmp_path)
    fail_io = {"on": False}

    def _on_stat(_name: str, _dir_fd: int) -> None:
        if fail_io["on"]:
            raise OSError(errno.EIO, "Input/output error")

    sim = SimulatedFS(case_insensitive=True, unicode_normalizing=True, on_stat=_on_stat)
    install_simulated_fs(monkeypatch, sim, patch_safe_open=True)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        worker = AgentPrincipal("w-io", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-io-1")
        lead = AgentPrincipal("lead-io", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-io-1")

        req = requests.submit(
            requester=worker,
            person=ADMIN,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
            level=AccessLevel.READ,
            reason="Read q1",
            task_id="task-io-1",
        ).request
        assert req is not None

        # Authority refusal (ALICE cannot approve ADMIN's request) keeps WAITING.
        with pytest.raises(HandDownRefused):
            requests.decide(req.request_id, ALICE, AccessReviewChoice.APPROVE)
        stored = service.store.get_request(req.request_id)
        assert stored is not None and stored.status is AccessRequestStatus.WAITING

        # Transient EIO on stat at apply time keeps regular request WAITING (not REFUSED).
        fail_io["on"] = True
        clear_spelling_cache()
        with pytest.raises(HandDownRefused) as io_exc:
            requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE)
        assert "Could not verify" in str(io_exc.value)
        stored = service.store.get_request(req.request_id)
        assert stored is not None and stored.status is AccessRequestStatus.WAITING
        assert not inbox.finished

        # Transient EIO at proposal apply time keeps proposal WAITING (not REFUSED).
        prop_req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Grant q1 under EIO",
                reason="Check EIO",
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                        level=AccessLevel.READ,
                        reason="Read q1",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-prop-io",
        )
        with pytest.raises(HandDownRefused) as prop_io_exc:
            requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert "Could not verify" in str(prop_io_exc.value)
        stored_prop = service.store.get_request(prop_req.request_id)
        assert stored_prop is not None and stored_prop.status is AccessRequestStatus.WAITING
        assert not inbox.finished

        # Once the transient I/O error clears, retrying closes both as REFUSED.
        fail_io["on"] = False
        clear_spelling_cache()
        assert requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE).status is AccessRequestStatus.REFUSED
        assert (
            requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL).status
            is AccessRequestStatus.REFUSED
        )
    finally:
        source.close()


def test_c05_closing_transaction_failure_keeps_waiting_and_outcome_stored_despite_recognizes_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C05: failing to store REFUSED returns DECISION_NOT_SAVED and leaves WAITING; commit-then-error is recognized."""

    layout, storage, _reports_dir = _setup_instance(tmp_path)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        worker = AgentPrincipal("w-close", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-close-1")
        lead = AgentPrincipal("lead-close", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-close-1")

        # (a) Regular request: closing decision_transaction raises OperationalError("database is locked").
        req = requests.submit(
            requester=worker,
            person=ADMIN,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
            level=AccessLevel.READ,
            reason="Read q1",
            task_id="task-close-1",
        ).request
        assert req is not None

        real_dt = service.store.decision_transaction
        calls = {"n": 0}

        def _fail_second_dt(request_id: str, *, at: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise sqlite3.OperationalError("database is locked")
            return real_dt(request_id, at=at)

        monkeypatch.setattr(service.store, "decision_transaction", _fail_second_dt)
        with pytest.raises(HandDownRefused) as exc_info:
            requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE)
        assert str(exc_info.value) == DECISION_NOT_SAVED
        stored = service.store.get_request(req.request_id)
        assert stored is not None and stored.status is AccessRequestStatus.WAITING
        assert not service.store.list_team(TEAM)
        assert not inbox.finished

        # Retry succeeds once store is available again.
        monkeypatch.setattr(service.store, "decision_transaction", real_dt)
        retried = requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE)
        assert retried.status is AccessRequestStatus.REFUSED

        # (b) Proposal: finish_request raises OperationalError("database is locked") before committing REFUSED.
        prop_req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Grant file",
                reason="Test finish failure",
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
                        level=AccessLevel.READ,
                        reason="Read q1",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-close-prop",
        )
        real_finish = service.store.finish_request

        def _fail_finish(*_args: Any, **_kwargs: Any) -> Any:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(service.store, "finish_request", _fail_finish)
        with pytest.raises(HandDownRefused) as prop_exc:
            requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert str(prop_exc.value) == DECISION_NOT_SAVED
        stored_prop = service.store.get_request(prop_req.request_id)
        assert stored_prop is not None and stored_prop.status is AccessRequestStatus.WAITING
        assert not service.store.list_team(TEAM)

        # (c) Commit-then-error: finish_request commits REFUSED and then raises OperationalError -> outcome_stored_despite recognizes REFUSED.
        def _commit_then_fail(*args: Any, **kwargs: Any) -> Any:
            real_finish(*args, **kwargs)
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(service.store, "finish_request", _commit_then_fail)
        recovered = requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert recovered.status is AccessRequestStatus.REFUSED
        assert "Grant the folder 'data/reports' instead." in recovered.apply_error
    finally:
        source.close()


def test_c05_proposal_undo_failure_preserves_recovery_and_does_not_close_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C05: if ProposalApplier undo fails after FolderTargetRefused, raise DecisionRecoveryPending and do NOT close as REFUSED."""

    layout, storage, reports_dir = _setup_instance(tmp_path)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        lead = AgentPrincipal("lead-undo", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-undo-1")

        real_write = proposals_mod.write_instance_tool
        soon_file = reports_dir / "undo_target"

        def _write_then_create_file(*args: Any, **kwargs: Any) -> Any:
            result = real_write(*args, **kwargs)
            soon_file.write_text("file appeared\n", encoding="utf-8")
            return result

        def _broken_remove(_path: Path) -> None:
            raise PermissionError("simulated undo failure")

        monkeypatch.setattr(proposals_mod, "write_instance_tool", _write_then_create_file)
        monkeypatch.setattr(proposals_mod, "remove_instance_tool", _broken_remove)

        prop_req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Add API and failing undo",
                reason="Test undo failure preserves recovery",
                tools=(
                    ProposedHttpToolV1(
                        tool_id="http:undo_fail_api",
                        display_name="Undo Fail API",
                        description="Test API",
                        hosts=("api.example.com",),
                    ),
                ),
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/undo_target"),
                        level=AccessLevel.READ,
                        reason="Read undo_target",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-undo-fail",
        )

        with pytest.raises(DecisionRecoveryPending):
            requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)

        # Request is NOT closed as REFUSED; durable recovery record stays in store for Inbox reconciliation.
        stored = service.store.get_request(prop_req.request_id)
        assert stored is not None and stored.status is AccessRequestStatus.WAITING
        assert not inbox.finished
        recoveries = service.store.decision_recoveries(TEAM)
        assert any(rec.claim.request_id == prop_req.request_id for rec in recoveries)
    finally:
        source.close()


def test_c10_data_folder_root_that_cannot_be_opened_keeps_request_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: a data folder root that cannot be opened (I/O error, mount down) is unverifiable, not a defect.

    Approving a grant on ``data/reports`` while its root fails to open keeps the
    request and the proposal WAITING with no grants; once the folder can be
    opened again, a second approval grants it.
    """

    layout, storage, reports_dir = _setup_instance(tmp_path)
    real_entry_status = safe_open.entry_status
    root_down = {"on": False, "reason": safe_open.REASON_ROOT_UNAVAILABLE}

    def _entry_status(root: Path, parts: tuple[str, ...]) -> Any:
        if root_down["on"] and Path(root).resolve() == reports_dir.resolve() and not parts:
            raise safe_open.UnsafePath("The folder is unavailable", reason=root_down["reason"]) from OSError(
                errno.EIO, "Input/output error"
            )
        return real_entry_status(root, parts)

    monkeypatch.setattr(safe_open, "entry_status", _entry_status)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        worker = AgentPrincipal("w-root", "WebResearchAgent", AGENT_ROLE_WORKER, TEAM, work_id="work-root-1")
        lead = AgentPrincipal("lead-root", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-root-1")

        # Both unverifiable reasons raise the unverifiable error, never FolderGrantOnFileError.
        root_down["on"] = True
        roots = service.current_folder_roots()
        assert roots is not None
        for reason in (safe_open.REASON_ROOT_UNAVAILABLE, safe_open.REASON_OPEN_FAILED):
            root_down["reason"] = reason
            with pytest.raises(FolderTargetUnverifiableError, match="could not be checked"):
                check_folder_target(roots, "data/reports")
        root_down["reason"] = safe_open.REASON_ROOT_UNAVAILABLE

        req = requests.submit(
            requester=worker,
            person=ADMIN,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
            level=AccessLevel.READ,
            reason="Read reports",
            task_id="task-root-1",
        ).request
        assert req is not None and req.status is AccessRequestStatus.WAITING
        prop_req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Grant reports while the mount is down",
                reason="Check an unavailable root",
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
                        level=AccessLevel.READ,
                        reason="Read reports",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-root-prop",
        )

        with pytest.raises(HandDownRefused, match="could not be checked"):
            requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE)
        with pytest.raises(HandDownRefused, match="could not be checked"):
            requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        for request_id in (req.request_id, prop_req.request_id):
            stored = service.store.get_request(request_id)
            assert stored is not None and stored.status is AccessRequestStatus.WAITING
            assert _claim_ids(layout, request_id) == []
        assert not service.store.list_team(TEAM)
        assert not inbox.finished

        # The folder can be opened again: a second approval grants it.
        root_down["on"] = False
        clear_spelling_cache()
        granted = requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE)
        assert granted.status is AccessRequestStatus.GRANTED and granted.grant_ids
        granted_prop = requests.decide(prop_req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)
        assert granted_prop.status is AccessRequestStatus.GRANTED and granted_prop.grant_ids
    finally:
        source.close()


def test_c11_refused_close_after_claim_was_taken_over_stores_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C11: when another decision takes the claim before REFUSED is stored, this decision closes nothing.

    The proposal's HTTP tool file is rolled back, the request still waits under
    the other decision's claim, and no REFUSED outcome or resolution is queued.
    """

    layout, storage, reports_dir = _setup_instance(tmp_path)
    source, inbox = _gateway_source(layout, storage)
    try:
        requests = _requests_with_inbox(source, inbox)
        service = requests.service
        lead = AgentPrincipal("lead-lost", "TeamArchitect", AGENT_ROLE_TEAM_LEAD, TEAM, work_id="work-lost-1")

        real_write = proposals_mod.write_instance_tool
        soon_file = reports_dir / "soon_file"

        def _write_then_create_file(*args: Any, **kwargs: Any) -> Any:
            result = real_write(*args, **kwargs)
            soon_file.write_text("became a file after compile\n", encoding="utf-8")
            return result

        monkeypatch.setattr(proposals_mod, "write_instance_tool", _write_then_create_file)

        real_reconcile = AccessRequests.reconcile_decision
        seen: dict[str, Any] = {}

        def _reconcile_then_lose_claim(self: AccessRequests, recovery: Any, *args: Any, **kwargs: Any) -> Any:
            result = real_reconcile(self, recovery, *args, **kwargs)
            seen["release_claim"] = kwargs.get("release_claim", True)
            # Meanwhile this decision stalled, its claim ran out and another decision took the request.
            with sqlite3.connect(layout.root / "manager.db") as conn:
                conn.execute(
                    "UPDATE access_request_claims SET claim_id = 'decision_other' WHERE request_id = ?",
                    (recovery.claim.request_id,),
                )
            return result

        monkeypatch.setattr(AccessRequests, "reconcile_decision", _reconcile_then_lose_claim)

        req = _submit_proposal_request(
            source,
            inbox,
            layout,
            AccessProposalV1(
                title="Add API and soon_file grant",
                reason="Test a lost claim",
                tools=(
                    ProposedHttpToolV1(
                        tool_id="http:lost_claim_api",
                        display_name="Lost claim API",
                        description="Test API",
                        hosts=("api.example.com",),
                    ),
                ),
                grants=(
                    ProposedGrantV1(
                        agent_type="TeamArchitect",
                        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/soon_file"),
                        level=AccessLevel.READ,
                        reason="Read soon_file",
                    ),
                ),
            ),
            lead=lead,
            task_id="task-lost-claim",
        )

        with pytest.raises(HandDownRefused, match="another decision took it"):
            requests.decide(req.request_id, ADMIN, AccessReviewChoice.APPROVE_ALL)

        assert seen["release_claim"] is False
        stored = service.store.get_request(req.request_id)
        assert stored is not None and stored.status is AccessRequestStatus.WAITING
        assert stored.apply_error in (None, "")
        assert _claim_ids(layout, req.request_id) == ["decision_other"]
        assert not list(layout.instance_tools_dir.glob("*lost_claim_api*"))
        assert not service.store.list_team(TEAM)
        assert not inbox.finished
        assert req.request_id not in [r.request_id for r in service.store.unsent_resolutions(TEAM)]
    finally:
        source.close()


def test_c12_startup_scan_reports_unopenable_data_folder_root_as_unverifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C12: a stored grant on a data folder whose root cannot be opened is 'unverifiable', not 'file_target'.

    The startup scan logs it and checks again at the next start; it stores no
    admin notice claiming the grant names a file.
    """

    layout, storage, reports_dir = _setup_instance(tmp_path)
    real_entry_status = safe_open.entry_status

    def _entry_status(root: Path, parts: tuple[str, ...]) -> Any:
        if Path(root).resolve() == reports_dir.resolve() and not parts:
            raise safe_open.UnsafePath(
                "The folder is unavailable", reason=safe_open.REASON_ROOT_UNAVAILABLE
            ) from OSError(errno.EIO, "Input/output error")
        return real_entry_status(root, parts)

    source, inbox = _gateway_source(layout, storage)
    try:
        service = _requests_with_inbox(source, inbox).service
        now = service.clock()
        grant = GrantV1(
            grant_id="grant-reports-root",
            team_id=TEAM,
            kind=GrantKind.ACCESS,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="agent-type/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN.person_id),
            created_at_utc=now,
        )
        service.store.create(grant)
        roots = service.current_folder_roots()
        assert roots is not None

        monkeypatch.setattr(safe_open, "entry_status", _entry_status)
        problems = folders.folder_target_problems(roots, [grant], now=now)
        assert [(p.grant.grant_id, p.problem) for p in problems] == [(grant.grant_id, "unverifiable")]

        with caplog.at_level(logging.WARNING):
            reported = folders.report_folder_target_problems(roots, service.store, TEAM, now=now)
        assert reported == []
        assert "event=folder_target_unverifiable" in caplog.text
        assert "event=ineffective_folder_grant_found" not in caplog.text
        page = service.store.notice_page(
            TEAM, person_id=ADMIN.person_id, roles=("admin",), unread_only=False, offset=0, limit=20
        )
        assert not list(page.notices)

        # With the root readable again, the same grant is fine.
        monkeypatch.setattr(safe_open, "entry_status", real_entry_status)
        clear_spelling_cache()
        assert folders.folder_target_problems(roots, [grant], now=now) == []
    finally:
        source.close()
