"""Regression tests for the defects an audit of ``access_control/`` found.

Each test fails on the code before its fix:

- the shell credential-CLI and loopback rules (``access_control.call_arg_rules.shell``)
  looked only at the first command of a command line, read only ``-c`` as a nested
  shell's flag, let a command with an unmatched quote through, and did not know the old
  numeric spellings of a loopback address;
- the execution re-check (``access_control.execution_authorization``) decided a job's
  or SSH session's person with the roles recorded when it was activated, so a demoted
  administrator kept administrator authority and a disabled or removed person's jobs
  kept running;
- a remote host's block list state (``access_control.remote_access``) reported a
  stopped person once and never again, so a person restored and then disabled a second
  time was not reported;
- approving a hand-down that waits for approval (``AccessService.approve_pending``)
  found the grant by id alone, so one team's administrator could approve another
  team's hand-down in a shared access store.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.call_arg_rules.shell import (
    blocked_credential_command,
    loopback_target,
    shell_command_program,
)
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import PersonPrincipal
from access_control.execution_authorization import ExecutionAccessGuard, ExecutionAuthorizationDenied
from access_control.remote_access import RemoteBlockListState
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ChangeApprovalMode,
    ChangeApprovalRecordV1,
    GrantStatus,
    GrantV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
    new_person_ref,
)
from custom_messages.contracts.execution_v1 import (
    AccessHolderV1,
    ActivationRecordV2,
    ExecutionActivationKind,
    OwnerScopeKind,
    OwnerScopeV1,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.cedar_test_support import CEDAR_BINARY, needs_cedar

TEAM = "team_alpha"
OTHER_TEAM = "team_beta"
PERSON = "user_alice"
EXECUTION_TOOL = "fn:execution_control"
EXECUTION_OPERATION = f"{EXECUTION_TOOL}#create_execution_job"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


# -- shell rules: the credential CLI block --------------------------------------------


@pytest.mark.parametrize(
    ("command", "program"),
    [
        # Every command of a command line is checked, not only the first.
        ("cd repo && gh auth token", "gh"),
        ("true; gh auth token", "gh"),
        ("false || op read op://vault/item/password", "op"),
        ("echo hi | gh api user", "gh"),
        ("sleep 1 & bw list items", "bw"),
        ("echo start\ngh auth token", "gh"),
        ("(gh auth token)", "gh"),
        ("TOKEN=$(gh auth token)", "gh"),
        ("echo `gh auth token`", "gh"),
        ("if gh auth status; then echo ok; fi", "gh"),
        ("{ vault kv get secret/app; }", "vault"),
        # Words that only introduce a command, in any order and with their options.
        ("FOO=1 env gh auth token", "gh"),
        ("env -i gh auth token", "gh"),
        ("/usr/bin/env gh auth token", "gh"),
        ("command -p gh auth token", "gh"),
        ("nohup gh auth token", "gh"),
        ("exec gh auth token", "gh"),
        ("time gh auth token", "gh"),
        # A nested shell takes its command line after -c whatever other flags it has.
        ("bash -lc 'gh auth token'", "gh"),
        ("sh -ec 'op read op://vault/item/password'", "op"),
        ("bash -l -c 'gh auth token'", "gh"),
        ("bash -euo pipefail -c 'gh auth token'", "gh"),
        ("bash -c \"sh -c 'gh auth token'\"", "gh"),
        # An unmatched quote in a comment or a here-document does not let the command through.
        ("gh auth token # it's the token", "gh"),
        ("gh auth token <<EOF\nit's stdin\nEOF", "gh"),
        ("make build 2>&1 | tee log; gh auth token >/dev/null 2>&1", "gh"),
    ],
)
def test_credential_cli_is_blocked_wherever_the_command_line_runs_it(command: str, program: str) -> None:
    assert blocked_credential_command(command) == program


@pytest.mark.parametrize(
    "command",
    [
        "git checkout gh-pages",
        "ls gh",
        "grep -r op src/",
        "cd vault && ls",
        "echo 'run gh; then stop'",
        'git commit -m "say gh; op later | vault"',
        "git commit -m 'see `gh` docs'",
        "command -v gh",
        "command -V gh",
        "printf '%s\\n' gh",
        "bash build.sh -c gh",
        "sh -c '' gh",
        "echo done > gh",
    ],
)
def test_credential_cli_names_as_arguments_or_quoted_text_stay_allowed(command: str) -> None:
    assert blocked_credential_command(command) == ""


def test_shell_command_program_still_names_the_first_command() -> None:
    assert shell_command_program("rtk proxy git status && gh pr list") == "git"
    assert shell_command_program("env FOO=1 /usr/bin/python3 script.py") == "python3"
    assert shell_command_program("") == ""


# -- shell rules: the loopback block ----------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        # Old numeric spellings of 127.0.0.1 and 0.0.0.0 that the system resolver reads.
        "curl http://2130706433:8222/",
        "curl http://0x7f000001/",
        "curl http://0177.0.0.1/",
        "curl http://0x7f.1/healthz",
        "curl http://0/",
        "curl 0:8080",
        "nc 2130706433 4222",
        # Digits and dots that URL libraries fold to ASCII.
        "curl http://\uff11\uff12\uff17.0.0.1/",
        "curl http://127\u30020\u30020\u30021/",
        # A host argument of any command of the line, not only the first.
        "echo ping | nc 127.0.0.1 4222",
        "cd /tmp && nc localhost 4222",
        "true; telnet 127.0.0.1 6379",
        "printf 'a\\n'\nnc 127.0.0.1 4222",
        "exec nc localhost 4222",
        # A redirection in the middle of a command does not end it.
        "nc 2>&1 localhost 4222",
        "nc -z 127.0.0.1 4222 &>/dev/null",
        # A nested shell with flags beside -c.
        "bash -lc 'nc 127.0.0.1 4222'",
        "bash -euo pipefail -c 'nc localhost 4222'",
        # The value of an option or a variable is what connects.
        "curl --proxy=127.0.0.1:3128 https://example.com",
        "wget -e http_proxy=127.0.0.1:8080 https://example.com",
        "http_proxy=localhost:8080 curl https://example.com",
    ],
)
def test_loopback_target_is_found_in_every_spelling_and_command(command: str) -> None:
    assert loopback_target(command)


@pytest.mark.parametrize(
    "command",
    [
        "curl --retry 0 https://example.com",
        "curl -m 0 https://example.com/api",
        "nc -w 5 example.com 80",
        "python3 script.py 0",
        "python3 script.py 0:10",
        "python3 script.py --rows=0:10",
        "ffmpeg -ss 0:30 -i in.mp4 out.mp4",
        "echo 127.0.0.1",
        "grep localhost notes.txt",
        "NO_PROXY=localhost,127.0.0.1 curl https://example.com",
        "curl https://example.com:443/api",
        "curl http://2001:db8::1/",
        "git commit -m 'nc localhost 4222 is refused'",
    ],
)
def test_loopback_target_leaves_counts_ranges_and_other_hosts_alone(command: str) -> None:
    assert loopback_target(command) == ""


# -- the execution re-check reads the person as they stand now --------------------------


class _Catalogs:
    def __init__(self, catalog: Any) -> None:
        self._catalog = catalog

    def current(self) -> Any:
        return self._catalog


def _service(tmp_path: Path, store: AccessRepository, team_id: str) -> AccessService:
    return AccessService(
        store=store,
        catalog=load_catalog(tmp_path / "instance"),
        cedar=CedarAccessClient(binary=str(CEDAR_BINARY)),
        team_id=team_id,
    )


def _store(tmp_path: Path) -> AccessRepository:
    return AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )


def _agent_type(team_id: str, agent_type: str = "TeamArchitect") -> SubjectRefV1:
    return SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team_id}/{agent_type}")


def _execution_grant(team_id: str, *, grant_id: str, **fields: Any) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=team_id,
        subject=_agent_type(team_id),
        target=TargetRefV1(kind=TargetKind.TOOL, id=EXECUTION_TOOL),
        level=AccessLevel.FULL,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=PERSON),
        created_at_utc=NOW,
        **fields,
    )


def _job_activation(*, recorded_roles: tuple[str, ...] = ("owner",)) -> ActivationRecordV2:
    """A job's activation by held access, recorded while its person held ``recorded_roles``."""

    return ActivationRecordV2.build(
        kind=ExecutionActivationKind.RUN,
        resource_id="job_nightly",
        resource_digest="d" * 64,
        generation=1,
        owner=OwnerScopeV1(scope_kind=OwnerScopeKind.TEAM, owner_id=TEAM, team_id=TEAM),
        operation=EXECUTION_OPERATION,
        holder=AccessHolderV1(
            agent_id="agent_team_lead",
            agent_type="TeamArchitect",
            person_id=PERSON,
            person_roles=recorded_roles,
            task_id="task_change",
        ),
        approval=ChangeApprovalRecordV1(
            mode=ChangeApprovalMode.HELD_ACCESS, approved_by="TeamArchitect", approved_at_utc=NOW
        ),
        activated_at_utc=NOW,
    )


def _person_record(standing: PersonStanding, roles: tuple[str, ...], *, person_id: str = PERSON) -> TeamPersonV1:
    return TeamPersonV1(
        team_id=TEAM,
        person_id=person_id,
        person_ref=new_person_ref(),
        standing=standing,
        roles=roles,
        changed_at_utc=NOW,
    )


@pytest.fixture
def job_guard(tmp_path: Path):
    """A job activated by an owner whose own authority is the administrator role, with the agent's grant in place."""

    store = _store(tmp_path)
    service = _service(tmp_path, store, TEAM)
    store.create(_execution_grant(TEAM, grant_id="grant_lead", for_person_id=PERSON))
    guard = ExecutionAccessGuard(authorization_enabled=True, access=service, catalogs=_Catalogs(service.catalog))
    yield guard, store
    service.cedar.close()


@needs_cedar
def test_job_recheck_passes_while_its_person_is_still_an_active_administrator(job_guard) -> None:
    guard, store = job_guard
    store.record_person(_person_record(PersonStanding.ACTIVE, ("admin", "owner")))

    guard.require_authority(_job_activation())


@needs_cedar
def test_job_recheck_refuses_a_demoted_administrator(job_guard) -> None:
    guard, store = job_guard
    store.record_person(_person_record(PersonStanding.ACTIVE, ("member",)))

    with pytest.raises(ExecutionAuthorizationDenied, match="no longer holds"):
        guard.require_authority(_job_activation())


@needs_cedar
@pytest.mark.parametrize("standing", [PersonStanding.DISABLED, PersonStanding.REMOVED])
def test_job_recheck_refuses_a_person_who_is_no_longer_active(job_guard, standing: PersonStanding) -> None:
    guard, store = job_guard
    store.record_person(_person_record(standing, ()))

    with pytest.raises(ExecutionAuthorizationDenied, match=f"not active \\({standing.value}\\)"):
        guard.require_authority(_job_activation())


@needs_cedar
def test_job_recheck_refuses_a_person_the_synced_people_copy_no_longer_knows(job_guard) -> None:
    guard, store = job_guard
    store.replace_people(
        TEAM, [_person_record(PersonStanding.ACTIVE, ("admin", "owner"), person_id="user_bob")], at=NOW
    )

    with pytest.raises(ExecutionAuthorizationDenied, match="no longer in the team"):
        guard.require_authority(_job_activation())


@needs_cedar
def test_job_recheck_gives_an_activation_recorded_without_roles_no_roles_now(job_guard) -> None:
    """An unvouched run recorded no roles; its person being an administrator now must not add any."""

    guard, store = job_guard
    store.record_person(_person_record(PersonStanding.ACTIVE, ("admin", "owner")))

    with pytest.raises(ExecutionAuthorizationDenied, match="no longer holds"):
        guard.require_authority(_job_activation(recorded_roles=()))


@needs_cedar
def test_job_recheck_uses_recorded_roles_and_warns_before_people_were_ever_recorded(
    job_guard, caplog: pytest.LogCaptureFixture
) -> None:
    guard, _store_unused = job_guard

    with caplog.at_level(logging.WARNING, logger="access_control.execution_authorization"):
        guard.require_authority(_job_activation())

    assert "event=execution_holder_standing_unknown" in caplog.text
    assert "resource_id=job_nightly" in caplog.text


# -- a remote host reports a person stopped again after they were restored ---------------


class _BlockLists:
    """Stands in for the trust store: each raw record verifies to the list prepared for it."""

    def __init__(self) -> None:
        self.records: dict[bytes, SimpleNamespace] = {}

    def add(self, raw: bytes, *, sequence: int, people: dict[str, str]) -> bytes:
        self.records[raw] = SimpleNamespace(
            document=SimpleNamespace(sequence=sequence, expires_at="2027-01-01T00:00:00Z"),
            body=SimpleNamespace(
                blocks=(),
                people=tuple(SimpleNamespace(person=ref, standing=standing) for ref, standing in people.items()),
            ),
        )
        return raw

    def verify_block_list(self, raw: bytes, *, team: str, now: datetime) -> SimpleNamespace:
        return self.records[raw]


def test_remote_host_reports_a_person_disabled_again_after_being_restored() -> None:
    lists = _BlockLists()
    stopped: list[tuple[str, str]] = []
    state = RemoteBlockListState(
        team_id=TEAM,
        trust=lists,  # type: ignore[arg-type]
        on_person_stopped=lambda person, standing: stopped.append((person, standing)),
    )

    state.ingest_bytes(lists.add(b"1", sequence=1, people={"p-alice": "disabled"}), now=NOW)
    state.ingest_bytes(lists.add(b"2", sequence=2, people={"p-alice": "disabled"}), now=NOW)
    assert stopped == [("p-alice", "disabled")], "an unchanged list reports nobody twice"

    state.ingest_bytes(lists.add(b"3", sequence=3, people={}), now=NOW)
    state.ingest_bytes(lists.add(b"4", sequence=4, people={"p-alice": "disabled"}), now=NOW)

    assert stopped == [("p-alice", "disabled"), ("p-alice", "disabled")]


# -- approving a waiting hand-down stays inside its team -------------------------------------


@needs_cedar
def test_another_teams_administrator_cannot_approve_a_waiting_hand_down(tmp_path: Path) -> None:
    store = _store(tmp_path)
    own = _service(tmp_path, store, TEAM)
    other = _service(tmp_path, store, OTHER_TEAM)
    waiting = store.create(_execution_grant(OTHER_TEAM, grant_id="grant_waiting", status=GrantStatus.PENDING))
    try:
        with pytest.raises(HandDownRefused, match="not waiting for approval"):
            own.approve_pending(PersonPrincipal("user_mallory", TEAM, ("owner",)), waiting.grant_id)
        stored = store.get(waiting.grant_id)
        assert stored is not None and stored.status is GrantStatus.PENDING

        approved = other.approve_pending(PersonPrincipal(PERSON, OTHER_TEAM, ("owner",)), waiting.grant_id)
        assert approved.status is GrantStatus.ACTIVE
    finally:
        own.cedar.close()
        other.cedar.close()
