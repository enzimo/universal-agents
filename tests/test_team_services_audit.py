"""Regression tests for defects found in an audit of ``team_services``.

Each test fails on the code before its fix, except those named ``test_unchanged_...``, which hold
the behaviour next to a fix in place and pass before and after it:

- **Input JSON cannot read.** Bytes nobody verified reach ``json.loads`` in the dead-letter notice
  watch and in the withdrawal of a stopped task's queued request. A document nested deeper than
  the parser follows raises ``RecursionError`` and a number with more digits than Python converts
  raises a plain ``ValueError``; neither is a ``JSONDecodeError``. One such stored message failed
  every notice batch that held its notice, and ended the withdrawal scan of its stream.
- **The same input in a person's or an agent's command** (memory metadata, a schedule's run notes)
  was answered as an unexpected failure to retry instead of as an invalid request.
- **Scheduled runs signed with the "no roles" marker** were decided with their owner's roles where
  the team services build the person from the custody record: access requests sent over the wire
  and the access list signed for a task's holder.
- **``knowledge.merge`` from an agent** decided such a run's access with its owner's roles too.
- **``custody.decide`` from the gateway** skipped a check every other person's command gets: the
  command token comes from the gateway host that signed it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from access_control.entities import PersonPrincipal
from access_control.people_directory import PersonNow
from custom_agents.schedule_store import ScheduleInstallRefused
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.wire.authority_bindings import SCHEDULE_RUN_CONTEXT_PREFIX, UNVOUCHED_RUN_CONTEXT_PREFIX
from custom_messages.wire.encoding import b64url
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.dead_letters import StoredStreamMessage
from storage.pinned_memory_repository import PinnedMemoryInputError
from storage.protocol1_durable_types import DurableDelivery
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import TeamCustodyRepository
from team_services import dead_letters as dead_letters_module
from team_services import stream_withdrawal as stream_withdrawal_module
from team_services.access_lists import TaskAccessListBuilder
from team_services.access_requests import TeamAccessRequestService
from team_services.custody_operations import CustodyOperations, _sender_context
from team_services.dead_letters import DeadLetterService, _raw_copy_is_admin_notify
from team_services.memory import _service_command
from team_services.schedules import _parse_json_object
from team_services.stream_withdrawal import StreamWithdrawalService
from tests.protocol1_custody_support import claim_custody_record, make_new_custody_request
from tests.shared_work_support import FakePeopleDirectory, sqlite_settings
from tests.team_services_support import make_test_verified_frame

TEAM = "team_example"
INSTALLATION = "install_example"
NOW = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
MESSAGE_ID = "01970000-0000-7000-8000-000000000001"

# Text Python's JSON parser refuses with something other than ``JSONDecodeError``.
NESTED_TOO_DEEPLY = "[" * 100_000
NUMBER_TOO_LONG = '{"n":' + "1" * 5_000 + "}"
UNREADABLE_JSON = pytest.mark.parametrize(
    "text",
    [NESTED_TOO_DEEPLY, NUMBER_TOO_LONG],
    ids=["nested_too_deeply", "number_too_long"],
)


def _stored(seq: int, data: bytes, *, stream: str = "UA1_TEST", headers: Optional[dict[str, str]] = None) -> StoredStreamMessage:
    return StoredStreamMessage(
        stream=stream,
        seq=seq,
        subject="ua.v1.team_example.install_example.work.pool.Researcher",
        data=data,
        stored_at_ns=0,
        stored_at="2026-12-29T12:00:00.000Z",
        headers=headers or {},
    )


# -- Dead-letter notice watch --------------------------------------------------------------------


@UNREADABLE_JSON
def test_raw_copy_json_cannot_read_is_not_an_administrator_notice(text: str) -> None:
    assert _raw_copy_is_admin_notify(text.encode()) is False


def test_unchanged_raw_copy_of_an_administrator_notice_is_recognized() -> None:
    notice = {"kind": "person.notify", "body": {"recipient": {"type": "administrators"}}}
    assert _raw_copy_is_admin_notify(json.dumps(notice).encode()) is True
    assert _raw_copy_is_admin_notify(b'{"kind":"person.notify","body":{"recipient":{"type":"person"}}}') is False
    assert _raw_copy_is_admin_notify(b"\xff\xfe") is False


@UNREADABLE_JSON
def test_notice_watch_reports_a_raw_copy_json_cannot_read(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The watch checks a set-aside message's raw copy; one JSON cannot read is reported like any other.

    Before the fix the error left ``_verify_raw_copy``, the batch holding the notice failed and
    was delivered again, and administrators heard of none of its messages.
    """

    raw = text.encode()

    async def fake_get(_nc: Any, _stream: str, **_kwargs: Any) -> StoredStreamMessage:
        return _stored(7, raw)

    monkeypatch.setattr(dead_letters_module, "get_stream_message", fake_get)
    service = DeadLetterService(
        team_id=TEAM,
        live_fn=lambda: None,
        access_repository=SimpleNamespace(),  # type: ignore[arg-type]
        people=SimpleNamespace(),  # type: ignore[arg-type]
    )

    status, old_envelope, is_admin_notify = asyncio.run(
        service._verify_raw_copy(
            object(),
            issuer_runtime="worker-host-1",
            copy_id="ab" * 32,
            reason="invalid_frame",
            expected_size=len(raw),
            expected_sha256=b64url(hashlib.sha256(raw).digest()),
            departed_refs=frozenset(),
            departed_ids=frozenset(),
        )
    )

    assert (status, old_envelope, is_admin_notify) == ("ok", None, False)


# -- Withdrawing a stopped task's queued request -------------------------------------------------


def test_withdrawal_scans_past_a_stored_message_nested_too_deeply(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stopped task's queued ``task.request`` is deleted although an unreadable message is stored before it.

    A work stream stores what was published before any receiver verifies it. Before the fix
    a deeply nested message ended the scan of its stream, so the request stayed queued.
    """

    wanted = json.dumps({"kind": "task.request", "body": {"task_id": "task-1"}}).encode()
    other = json.dumps({"kind": "task.request", "body": {"task_id": "task-2"}}).encode()
    stored = [
        _stored(1, NESTED_TOO_DEEPLY.encode()),
        _stored(2, NUMBER_TOO_LONG.encode()),
        _stored(3, other),
        _stored(4, wanted),
    ]
    deleted: list[tuple[str, int]] = []

    async def fake_get(_nc: Any, _stream: str, *, seq: int, **_kwargs: Any) -> Optional[StoredStreamMessage]:
        return next((message for message in stored if message.seq >= seq), None)

    async def fake_delete(_nc: Any, stream: str, seq: int, **_kwargs: Any) -> bool:
        deleted.append((stream, seq))
        return True

    monkeypatch.setattr(stream_withdrawal_module, "get_stream_message", fake_get)
    monkeypatch.setattr(stream_withdrawal_module, "delete_stream_message", fake_delete)
    service = StreamWithdrawalService(team_id=TEAM, nc_fn=lambda: object())

    result = asyncio.run(service.withdraw_task("task-1", target_kind="pool", target_id="Researcher"))

    assert result.errors == ()
    assert result.scanned_count == 4
    assert result.deleted_sequences == ((f"UA1_POOL_WORK_{TEAM}", 4),)
    assert deleted == [(f"UA1_POOL_WORK_{TEAM}", 4)]


# -- The same input in a command -----------------------------------------------------------------


# The longest text the contract lets these fields carry (``maxLength`` 16384). Python 3.12 and 3.13,
# which the release image runs, stop following it at the recursion limit; 3.14 reads to its end.
NESTED_WITHIN_FIELD_LIMIT = "[" * 16_384


def test_memory_metadata_nested_too_deeply_is_an_invalid_request() -> None:
    """``PinnedMemoryInputError`` is answered ``invalid_request`` and stored as the change's final refusal.

    Before the fix the ``RecursionError`` was answered ``runtime_error`` ("try again in a moment").
    """

    body = SimpleNamespace(bank="usermem", metadata_json=NESTED_WITHIN_FIELD_LIMIT)

    with pytest.raises(PinnedMemoryInputError):
        _service_command("create", body)


def test_unchanged_memory_metadata_that_is_not_json_is_refused() -> None:
    with pytest.raises(PinnedMemoryInputError, match="must hold JSON text"):
        _service_command("create", SimpleNamespace(bank="usermem", metadata_json=NUMBER_TOO_LONG))
    with pytest.raises(PinnedMemoryInputError, match="must hold a JSON object"):
        _service_command("create", SimpleNamespace(bank="usermem", metadata_json="[]"))


def test_schedule_run_notes_nested_too_deeply_are_an_invalid_request() -> None:
    """Before the fix the ``RecursionError`` was answered as an unexpected failure to retry."""

    with pytest.raises(ScheduleInstallRefused) as refused:
        _parse_json_object(NESTED_WITHIN_FIELD_LIMIT, field_name="run_notes.state.domain_json")

    assert refused.value.outcome == "invalid_request"
    assert _parse_json_object('{"a": 1}', field_name="run_notes.state.domain_json") == {"a": 1}


# -- Runs signed with the "no roles" marker ------------------------------------------------------


def test_work_decision_roles_follow_the_no_roles_marker() -> None:
    from team_services.people import work_decision_roles

    roles = ("admin", "member")
    unvouched = f"{UNVOUCHED_RUN_CONTEXT_PREFIX}0123abcd"
    vouched = f"{SCHEDULE_RUN_CONTEXT_PREFIX}0123abcd"

    assert work_decision_roles(roles, root_task_id="run_1", request_id=unvouched) == ()
    assert work_decision_roles(roles, root_task_id="schedule_unvouched_permit:sched_1", request_id=None) == ()
    assert work_decision_roles(roles, root_task_id="run_1", request_id=vouched) == roles
    assert work_decision_roles(roles, root_task_id=None, request_id=None) == roles


def _owner_directory() -> FakePeopleDirectory:
    owner = PersonNow("user-owner", PersonStanding.ACTIVE, ("admin",), person_ref="pref_owner")
    return FakePeopleDirectory(TEAM, {"pref_owner": owner})


def _claimed_run_task(tmp_path: Path, *, request_id: str) -> TeamCustodyRepository:
    """A person's scheduled run, delegated to the Researcher pool and claimed by ``worker-1``."""

    custody = TeamCustodyRepository(sqlite_settings(tmp_path))
    custody.record_task_request_copy(
        make_new_custody_request(
            "sub-1",
            team_id=TEAM,
            request_id=request_id,
            person_ref="pref_owner",
            schedule_id="sched_1",
            dispatch_message_id=MESSAGE_ID,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    claimed = claim_custody_record(
        custody, "sub-1", "worker-1", team_id=TEAM, claimant_agent_type="Researcher", now=NOW
    )
    assert claimed.decision == "confirmed"
    return custody


def _access_request_delivery() -> DurableDelivery:
    body = {
        "request_id": "ar_1",
        "task_id": "sub-1",
        "reason": "Read the page the schedule names.",
        "what": {
            "type": "access",
            "target": {"kind": "tool", "id": "fn:web_research"},
            "level": "read",
            "lifetime": "task",
            "hand_on": False,
        },
    }
    frame = SimpleNamespace(
        message_id=MESSAGE_ID,
        kind="access.request",
        issuer=SimpleNamespace(
            installation=INSTALLATION, team=TEAM, runtime="worker-host-1", agent="worker-1", session="sess_1"
        ),
        audience=SimpleNamespace(installation=INSTALLATION, team=TEAM, target="team", id=TEAM),
        idempotency_key=f"access.request:{MESSAGE_ID}",
    )
    verified = make_test_verified_frame(
        "access.request",
        body,
        frame=frame,
        raw={"kind": "access.request", "message_id": MESSAGE_ID, "body": body},
        certificate=SimpleNamespace(
            installation=INSTALLATION, runtime="worker-host-1", roles=("worker_host",), agent_types=("Researcher",)
        ),
        session=SimpleNamespace(agent="worker-1", agent_type="Researcher", agent_role="worker"),
        authority=None,
        strict=False,
    )
    admission = ReplayAdmission(
        receiver_scope="team_services:work.team",
        installation=INSTALLATION,
        runtime="worker-host-1",
        membership_epoch=1,
        message_id=MESSAGE_ID,
        kind="access.request",
        frame_digest=f"digest:{MESSAGE_ID}",
        idempotency_key=f"access.request:{MESSAGE_ID}",
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(days=7),
    )
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=SimpleNamespace(),
        stored_at=NOW,
        arrived_on=f"ua.v1.{INSTALLATION}.{TEAM}.work.team",
    )


class _CapturingRequests:
    """Stands in for ``AccessRequests``: keeps who a request was submitted for, then refuses it."""

    def __init__(self) -> None:
        self.submitted: list[dict[str, Any]] = []
        self.service = SimpleNamespace(store=SimpleNamespace(get_request=lambda _request_id: None))

    def submit(self, **kwargs: Any) -> Any:
        self.submitted.append(kwargs)
        raise ValueError("Refused after the test read who the request was for.")


class _RecordingOutbox:
    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []

    async def enqueue_and_publish_with_replay_ledger(self, **kwargs: Any) -> tuple[ReplayStatus, None]:
        self.decisions.append(dict(kwargs["body"]))
        return ReplayStatus.NEW, None


def _submitted_person(tmp_path: Path, *, request_id: str) -> PersonPrincipal:
    requests = _CapturingRequests()
    outbox = _RecordingOutbox()
    service = TeamAccessRequestService(
        team_id=TEAM,
        requests_fn=lambda: requests,  # type: ignore[arg-type,return-value]
        people=_owner_directory(),
        custody_repository=_claimed_run_task(tmp_path, request_id=request_id),
        outbox_fn=lambda: outbox,  # type: ignore[arg-type,return-value]
        installation_fn=lambda: INSTALLATION,
        replay_ledger=SimpleNamespace(),  # type: ignore[arg-type]
        clock=lambda: NOW,
    )

    status = asyncio.run(service.handle_access_request(_access_request_delivery()))

    assert status is ReplayStatus.NEW
    assert [decision["status"]["state"] for decision in outbox.decisions] == ["refused"]
    (submitted,) = requests.submitted
    assert submitted["requester"].work_id == request_id
    person = submitted["person"]
    assert isinstance(person, PersonPrincipal)
    assert person.person_id == "user-owner"
    return person


def test_wire_access_request_of_an_unvouched_run_is_decided_without_its_owners_roles(tmp_path: Path) -> None:
    """An administrator's schedule nobody vouched for asks for access as a person holding no role.

    Before the fix the request was submitted for the owner with their ``admin`` role, so it
    counted the access their role gives, while each tool call of the same run was decided
    without it (``AuthorityTokenVerifier``).
    """

    person = _submitted_person(tmp_path, request_id=f"{UNVOUCHED_RUN_CONTEXT_PREFIX}0123abcd")

    assert person.roles == ()


def test_unchanged_wire_access_request_of_a_vouched_run_keeps_its_owners_roles(tmp_path: Path) -> None:
    person = _submitted_person(tmp_path, request_id=f"{SCHEDULE_RUN_CONTEXT_PREFIX}0123abcd")

    assert tuple(person.roles) == ("admin",)


class _RoleGivenAccess:
    """Stands in for ``AccessService``: a person holds the tool only through the ``admin`` role."""

    def __init__(self) -> None:
        self.catalog = SimpleNamespace(tools={"fn:web_research": SimpleNamespace(fresh_check=False)})
        self.store = SimpleNamespace(list_team=lambda _team_id: [])

    def agent_role_of(self, _agent_type: str) -> str:
        return "worker"

    def holds(self, principal: Any, _target: Any, _level: Any, **_kwargs: Any) -> bool:
        if isinstance(principal, PersonPrincipal):
            return "admin" in principal.roles
        return True

    def may_hand_on_for_task(self, *_args: Any, **_kwargs: Any) -> bool:
        return False


def _access_list_tools(tmp_path: Path, *, request_id: str) -> list[dict[str, Any]]:
    custody = _claimed_run_task(tmp_path, request_id=request_id)
    row = custody.get(TEAM, "sub-1")
    assert row is not None
    access = _RoleGivenAccess()
    builder = TaskAccessListBuilder(
        team_id=TEAM,
        access_service_fn=lambda: access,  # type: ignore[arg-type,return-value]
        people=_owner_directory(),
        trust_fn=lambda: None,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: NOW,
    )
    remote_host = SimpleNamespace(runtime="worker-host-1", tools=("fn:web_research",))

    access_list = builder.build_for_custody_row(row, sequence=1, holder_certificate=remote_host, now=NOW)

    assert access_list is not None
    assert access_list["person"] == "pref_owner"
    return list(access_list["tools"])


def test_access_list_of_an_unvouched_run_leaves_out_what_its_owners_roles_give(tmp_path: Path) -> None:
    """A remote holder decides tool calls from this list, so it must not carry role-given access.

    Before the fix the list of an unvouched run named the tool at ``full``.
    """

    assert _access_list_tools(tmp_path, request_id=f"{UNVOUCHED_RUN_CONTEXT_PREFIX}0123abcd") == []


def test_unchanged_access_list_of_a_vouched_run_names_what_its_owners_roles_give(tmp_path: Path) -> None:
    tools = _access_list_tools(tmp_path, request_id=f"{SCHEDULE_RUN_CONTEXT_PREFIX}0123abcd")

    assert tools == [{"tool_id": "fn:web_research", "level": "full", "fresh_check": False}]


class _MergeAccess:
    """Stands in for ``AccessService``: keeps who ``knowledge.merge`` was decided for and allows it."""

    def __init__(self) -> None:
        self.decided_for: list[Any] = []
        self.catalog = SimpleNamespace(resolve_function=lambda _name, _arguments: SimpleNamespace())

    def agent_role_of(self, _agent_type: str) -> str:
        return "worker"

    def decide(self, **kwargs: Any) -> Any:
        self.decided_for.append(kwargs["person"])
        return SimpleNamespace(allowed=True, reason="")


def _merge_decided_for(*, request_id: str) -> PersonPrincipal:
    from runtime_settings.knowledge import knowledge_settings
    from team_services.knowledge import KnowledgeOperations

    access = _MergeAccess()
    operations = KnowledgeOperations(
        None,
        _owner_directory(),
        knowledge_settings({}),
        lambda: NOW,
        logging.getLogger("test_team_services_audit"),
        access_service=access,  # type: ignore[arg-type]
    )
    verified = SimpleNamespace(
        certificate=SimpleNamespace(roles=frozenset({"worker_host"})),
        session=SimpleNamespace(agent="worker-1", agent_type="Researcher", agent_role="worker"),
        frame=SimpleNamespace(kind="knowledge.merge", idempotency_key="knowledge.merge:1"),
        authority=SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type="root_task", id="run_1", request_id=request_id),
                person="pref_owner",
                schedule_id="sched_1",
            )
        ),
    )

    resolved = operations._resolve_merge_actor(verified)  # type: ignore[arg-type]

    assert resolved.refusal is None
    (person,) = access.decided_for
    assert isinstance(person, PersonPrincipal)
    assert person.person_id == "user-owner"
    return person


def test_knowledge_merge_of_an_unvouched_run_is_decided_without_its_owners_roles() -> None:
    """Before the fix the merge's access was decided for the owner with their ``admin`` role."""

    assert _merge_decided_for(request_id=f"{UNVOUCHED_RUN_CONTEXT_PREFIX}0123abcd").roles == ()


def test_unchanged_knowledge_merge_of_a_vouched_run_keeps_its_owners_roles() -> None:
    assert tuple(_merge_decided_for(request_id=f"{SCHEDULE_RUN_CONTEXT_PREFIX}0123abcd").roles) == ("admin",)


# -- custody.decide from the gateway -------------------------------------------------------------


def _gateway_decide(*, signer_runtime: str = "gateway-1") -> Optional[dict[str, Any]]:
    """What ``custody.decide`` answers a gateway before it looks the task up (``None``: allowed so far)."""

    person = PersonNow("user-admin", PersonStanding.ACTIVE, ("admin",), person_ref="pref_admin")
    operations = CustodyOperations(
        team_id=TEAM,
        custody_service=SimpleNamespace(repository=SimpleNamespace()),  # type: ignore[arg-type]
        people=FakePeopleDirectory(TEAM, {"pref_admin": person}),
        records_fn=lambda: None,
        trust_fn=lambda: None,
        clock=lambda: NOW,
        logger=logging.getLogger("test_team_services_audit"),
    )
    gateway = SimpleNamespace(installation=INSTALLATION, runtime="gateway-1", roles=frozenset({"gateway"}))
    verified = SimpleNamespace(
        certificate=gateway,
        session=None,
        frame=SimpleNamespace(kind="custody.decide", issuer=SimpleNamespace(agent=None, runtime="gateway-1")),
        authority=SimpleNamespace(
            token=SimpleNamespace(bound_to=SimpleNamespace(type="command", id="cmd_1"), person="pref_admin"),
            certificate=SimpleNamespace(
                installation=INSTALLATION, runtime=signer_runtime, roles=frozenset({"gateway"})
            ),
        ),
    )
    return operations._authorize_sender_and_row(
        verified=verified,  # type: ignore[arg-type]
        sender=_sender_context(verified),  # type: ignore[arg-type]
        row=None,
        task_id="task-1",
        decision=SimpleNamespace(),  # type: ignore[arg-type]
        override=None,
    )


def test_unchanged_custody_decide_accepts_a_command_token_from_the_gateway_that_signed_it() -> None:
    assert _gateway_decide() is None


def test_custody_decide_refuses_a_command_token_another_gateway_host_signed() -> None:
    """README "Who may present a token": a command token comes only from the command's sender.

    Before the fix a second gateway host could present the first one's token here, the only
    person's command that did not check it.
    """

    with pytest.raises(FrameRefused) as refused:
        _gateway_decide(signer_runtime="gateway-2")

    assert refused.value.code == "bad_authority"
