"""Which Web Chat threads the sidebar lists, and their fixed names (web_chat_threads).

Owner's report, 2026-10-09: a newly set-up Web Chat listed two empty "New
Chat" rows (the gateway's proactive and memory-review delivery threads), and
a thread's name changed with every message. These run the real store query
and the session application's listing.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from assistant_gateway.application.person_maintenance import person_maintenance_session_key
from assistant_gateway.application.web_chat_threads import (
    InvalidThreadPlacement,
    NeedsYouReason,
    ThreadListState,
    WaitingApproval,
    last_message,
    needs_you_reason,
    snooze_wake_time,
    thread_list_payload,
    thread_list_state,
)
from assistant_gateway.application.website_application import (
    WebChatThreadAction,
    WebChatThreadPlacementResult,
    web_chat_threads_revision,
)
from assistant_gateway.application.website_services import WebsiteSessionApplication
from ua_kernel.gateway_domain.request_state import REQUEST_STATUS_WAITING_FOR_CREDENTIAL
from ua_kernel.gateway_domain.sessions import WebChatThreadRecord
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_SOURCE_ACCESS_REVIEW,
    TranscriptAppendRequest,
    TranscriptAttachmentReference,
)
from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
from assistant_gateway.store import GatewayStateStore

OWNER = "user_alpha"
OTHER_OWNER = "user_beta"
HEARTBEAT = "heartbeat"
THREAD = "website:web-chat:alpha"
NOW = datetime(2026, 11, 19, 15, 0, tzinfo=timezone.utc)
LATER = (NOW + timedelta(hours=1)).isoformat()


class _Clock:
    """A clock the test moves."""

    def __init__(self) -> None:
        self.now = NOW

    def now_utc(self) -> datetime:
        return self.now


class _Threads:
    """The store and the session application's thread listing over it."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        waiting_approvals: Any = None,
        request_agents: Any = None,
    ) -> None:
        self.store = GatewayStateStore(str(tmp_path / "gateway.db"))
        self._messages = 0
        self.clock = _Clock()
        unused = cast(Any, SimpleNamespace())
        self.application = WebsiteSessionApplication(
            sessions=unused,
            session_repository=self.store.session_repository,
            delivery_repository=unused,
            request_context=unused,
            private_authorizer=OwnershipPrivateResourceAuthorizer(),
            manager_agent_id="manager_1",
            team_id="team_1",
            awaiting_reply_session_keys=frozenset,
            proactive_session_key=HEARTBEAT,
            clock=self.clock,
            request_agents=request_agents,
            waiting_approvals=waiting_approvals,
        )

    def session(self, session_key: str, *, owner: str = OWNER, channel: str = "website", chat: str = "web-chat") -> None:
        self.store.session_repository.create_session(
            session_key=session_key,
            conversation_id=f"conversation_{session_key}",
            manager_agent_id="manager_1",
            channel_name=channel,
            user_id=owner,
            chat_id=chat,
            owner_canonical_user_id=owner,
        )

    def message(
        self,
        session_key: str,
        content: str,
        *,
        role: str = "user",
        owner: str = OWNER,
        message_type: str | None = None,
        source_kind: str | None = None,
        source_id: str | None = None,
        attachments: tuple[TranscriptAttachmentReference, ...] = (),
    ) -> None:
        self._messages += 1
        self.store.transcript_repository.append_transcript_message(
            TranscriptAppendRequest(
                message_id=f"message_{self._messages}",
                session_key=session_key,
                conversation_id=f"conversation_{session_key}",
                owner_canonical_user_id=owner,
                channel_name="website",
                chat_id="web-chat",
                role=role,
                content=content,
                message_type=message_type or ("user_message" if role == "user" else "agent_response"),
                message_level="normal",
                correlation_id=None,
                source_kind=source_kind or ("client_request" if role == "user" else "delivery"),
                source_id=source_id or f"source_{self._messages}",
                idempotency_key=f"idempotency_{self._messages}",
                attachment_references=attachments,
            )
        )

    def listed(self, owner: str = OWNER) -> dict[str, str | None]:
        return {thread.session_key: thread.title for thread in self.application.list_web_chat_threads(owner_canonical_user_id=owner)}

    def revision(self) -> str:
        return web_chat_threads_revision(self.application.list_web_chat_threads(owner_canonical_user_id=OWNER))

    def thread(self, session_key: str = THREAD):
        (listed,) = [
            thread
            for thread in self.application.list_web_chat_threads(owner_canonical_user_id=OWNER, include_last_message=True)
            if thread.session_key == session_key
        ]
        return listed

    def place(self, action: WebChatThreadAction, *, owner: str = OWNER, **options: Any) -> WebChatThreadPlacementResult:
        return self.application.set_web_chat_thread_placement(
            session_key=THREAD, action=action, owner_canonical_user_id=owner, **options
        )


def test_delivery_threads_stay_hidden_until_something_arrives(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    maintenance = person_maintenance_session_key(OWNER)
    # What the gateway makes at every start for the first person.
    threads.session(HEARTBEAT)
    threads.session(maintenance)
    assert threads.listed() == {}, "a newly set-up Web Chat lists no empty delivery threads"

    threads.session(THREAD)
    assert threads.listed() == {THREAD: None}, "a thread the person started is listed, unnamed until its first message"

    threads.message(HEARTBEAT, "Nothing urgent today.", role="assistant")
    threads.message(maintenance, "I tidied two memories.", role="assistant")
    assert threads.listed() == {THREAD: None, HEARTBEAT: "Updates", maintenance: "Memory review"}


def test_other_channels_and_other_people_never_crowd_out_or_join_the_list(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    # Many newer threads elsewhere: the list used to read 50 threads of any
    # channel before keeping the Web Chat ones.
    for index in range(60):
        threads.session(f"telegram:chat:{index}", channel="telegram", chat=f"chat_{index}")
    threads.session("website:web-chat:beta", owner=OTHER_OWNER)
    assert threads.listed() == {THREAD: None}
    assert threads.listed(OTHER_OWNER) == {"website:web-chat:beta": None}


# Where a thread sits: derived from the stored baseline at read time.


def _record(**fields: Any) -> WebChatThreadRecord:
    values: dict[str, Any] = {
        "session_key": THREAD,
        "session_alias": None,
        "conversation_id": "conversation",
        "owner_canonical_user_id": OWNER,
        "updated_at": NOW.isoformat(),
        "first_message_text": "Plan my week",
        "first_message_attachments_json": "[]",
        "has_messages": True,
    }
    values.update(fields)
    return WebChatThreadRecord(**values)


def test_a_snooze_wakes_at_its_time() -> None:
    snoozed = _record(hidden_as="snoozed", hidden_until=LATER, hidden_at_sequence=3, last_sequence=3)
    assert thread_list_state(snoozed, now=NOW) is ThreadListState.SNOOZED
    assert thread_list_state(snoozed, now=NOW + timedelta(hours=1)) is ThreadListState.WOKE


def test_a_snooze_wakes_early_when_the_team_posts_but_not_for_the_persons_own_post() -> None:
    person_posted = _record(hidden_as="snoozed", hidden_until=LATER, hidden_at_sequence=3, last_sequence=4)
    assert thread_list_state(person_posted, now=NOW) is ThreadListState.SNOOZED
    team_posted = _record(
        hidden_as="snoozed", hidden_until=LATER, hidden_at_sequence=3, last_sequence=5, team_posted_after_hiding=True
    )
    assert thread_list_state(team_posted, now=NOW) is ThreadListState.WOKE


def test_a_dismissed_thread_returns_when_anything_new_is_posted() -> None:
    dismissed = _record(hidden_as="dismissed", hidden_at_sequence=3, last_sequence=3)
    assert thread_list_state(dismissed, now=NOW) is ThreadListState.DISMISSED
    assert thread_list_state(_record(hidden_as="dismissed", hidden_at_sequence=3, last_sequence=4), now=NOW) is None


def test_an_unreadable_wake_time_shows_the_thread_and_says_why(caplog: pytest.LogCaptureFixture) -> None:
    for stored in ("tomorrow", "2026-11-20T09:00:00", None):
        record = _record(hidden_as="snoozed", hidden_until=stored, hidden_at_sequence=0)
        with caplog.at_level(logging.WARNING):
            assert thread_list_state(record, now=NOW) is ThreadListState.WOKE
    assert caplog.text.count("event=web_chat_thread_snooze_unreadable") == 3


def test_what_a_thread_waits_on_is_checked_in_order() -> None:
    assert needs_you_reason(_record(), now=NOW) is None
    everything = _record(
        has_open_question=True,
        running_request_status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
        has_waiting_setup=True,
        credential_form_expiries=(LATER,),
    )
    assert needs_you_reason(everything, now=NOW) is NeedsYouReason.QUESTION
    own_task_setup = _record(running_request_status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL, has_waiting_setup=True)
    assert needs_you_reason(own_task_setup, now=NOW) is NeedsYouReason.SETUP, "a setup page is labelled as one (C05)"
    assert needs_you_reason(_record(running_request_status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL), now=NOW) is NeedsYouReason.CREDENTIAL
    assert needs_you_reason(_record(credential_form_expiries=(LATER,)), now=NOW) is NeedsYouReason.CREDENTIAL
    assert needs_you_reason(_record(running_request_status="running"), now=NOW) is None


def test_a_credential_form_counts_only_until_it_expires(caplog) -> None:
    """F10: a form that ended while its result could not be delivered no longer keeps the thread in Needs you."""

    earlier = (NOW - timedelta(minutes=1)).isoformat()
    assert needs_you_reason(_record(credential_form_expiries=(earlier,)), now=NOW) is None
    assert needs_you_reason(_record(credential_form_expiries=(NOW.isoformat(),)), now=NOW) is None
    # One form expired and another still open in the same thread.
    assert needs_you_reason(_record(credential_form_expiries=(earlier, LATER)), now=NOW) is NeedsYouReason.CREDENTIAL
    # The broker's "Z" form is read as UTC.
    zulu = (NOW + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert needs_you_reason(_record(credential_form_expiries=(zulu,)), now=NOW) is NeedsYouReason.CREDENTIAL
    # A running request still waiting for a credential keeps the label.
    expired_but_waiting = _record(credential_form_expiries=(earlier,), running_request_status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL)
    assert needs_you_reason(expired_but_waiting, now=NOW) is NeedsYouReason.CREDENTIAL
    with caplog.at_level(logging.WARNING):
        assert needs_you_reason(_record(credential_form_expiries=("soon",)), now=NOW) is NeedsYouReason.CREDENTIAL
    assert "event=web_chat_credential_form_expiry_unreadable" in caplog.text


def test_the_latest_message_is_sent_as_stored_or_named_by_its_file() -> None:
    """The page makes the plain one-line snippet (chat_thread_list.mjs plainSnippet, C15)."""

    assert last_message(_record()) is None
    message = last_message(_record(last_message_role="assistant", last_message_text="**All**\n\n- done", last_message_at=LATER))
    assert message is not None and (message.role, message.text, message.created_at) == ("assistant", "**All**\n\n- done", LATER)
    files = last_message(
        _record(last_message_role="user", last_message_text=" ", last_message_attachments_json='[{"filename": "budget.xlsx"}]')
    )
    assert files is not None and files.text == "budget.xlsx"


def test_a_snooze_time_must_be_a_future_moment_within_a_year() -> None:
    assert snooze_wake_time("2026-11-19T18:00:00+01:00", now=NOW) == "2026-11-19T17:00:00+00:00"
    for refused in ("2026-11-19T18:00:00", "tonight", None, 7, NOW.isoformat(), (NOW + timedelta(days=400)).isoformat()):
        with pytest.raises(InvalidThreadPlacement):
            snooze_wake_time(refused, now=NOW)


# Placement through the session application


def test_pin_snooze_dismiss_and_restore_change_the_list_and_its_revision(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    threads.message(THREAD, "Plan my week")
    revisions = [threads.revision()]

    assert threads.place(WebChatThreadAction.PIN) is WebChatThreadPlacementResult.SAVED
    assert threads.thread().pinned is True
    revisions.append(threads.revision())

    assert threads.place(WebChatThreadAction.SNOOZE, snooze_until=LATER, seen_sequence=1) is WebChatThreadPlacementResult.SAVED
    snoozed = threads.thread()
    assert (snoozed.list_state, snoozed.snoozed_until, snoozed.pinned) == (ThreadListState.SNOOZED, LATER, True)
    revisions.append(threads.revision())

    # Moving the snooze to another time is shown on other open pages too (C09).
    tomorrow = (NOW + timedelta(days=1)).isoformat()
    threads.place(WebChatThreadAction.SNOOZE, snooze_until=tomorrow, seen_sequence=1)
    revisions.append(threads.revision())

    threads.clock.now = NOW + timedelta(days=2)
    assert threads.thread().list_state is ThreadListState.WOKE
    revisions.append(threads.revision())

    assert threads.place(WebChatThreadAction.RESTORE) is WebChatThreadPlacementResult.SAVED
    assert threads.thread().list_state is None
    revisions.append(threads.revision())

    threads.place(WebChatThreadAction.DISMISS, seen_sequence=1)
    assert threads.thread().list_state is ThreadListState.DISMISSED
    revisions.append(threads.revision())
    threads.message(THREAD, "One more thing", role="assistant")
    assert threads.thread().list_state is None, "a new message brings a dismissed thread back"
    revisions.append(threads.revision())
    changed = [before != after for before, after in zip(revisions, revisions[1:])]
    assert all(changed), "every change of place reaches other open pages"


def test_new_messages_change_the_row_but_not_the_revision(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    threads.message(THREAD, "Plan my week")
    before = threads.revision()
    threads.message(THREAD, "Here is your week.", role="assistant")
    thread = threads.thread()
    assert thread.last_message is not None and thread.last_message.text == "Here is your week."
    assert thread.last_sequence == 2 and thread.last_activity_at is not None
    assert threads.revision() == before, "pages update the line from transcript events, not by reloading the list"


def test_a_question_changes_the_revision(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    before = threads.revision()
    threads.store.request_repository.add_pending_query(
        session_key=THREAD,
        correlation_id="request_1",
        task_query_id="query_1",
        parent_task_id="task_1",
        conversation_id=f"conversation_{THREAD}",
        query_text="Which folder?",
        owner_canonical_user_id=OWNER,
    )
    assert threads.thread().needs_you is NeedsYouReason.QUESTION
    assert threads.revision() != before


def test_one_person_cannot_place_another_persons_thread(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    for action, options in (
        (WebChatThreadAction.PIN, {}),
        (WebChatThreadAction.SNOOZE, {"snooze_until": LATER, "seen_sequence": 0}),
        (WebChatThreadAction.DISMISS, {"seen_sequence": 0}),
        (WebChatThreadAction.RESTORE, {}),
    ):
        assert threads.place(action, owner=OTHER_OWNER, **options) is WebChatThreadPlacementResult.NOT_FOUND
    thread = threads.thread()
    assert (thread.pinned, thread.list_state) == (False, None)


def test_threads_on_other_chats_and_archived_threads_cannot_be_placed(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD, channel="telegram", chat="tg-chat")
    assert threads.place(WebChatThreadAction.PIN) is WebChatThreadPlacementResult.NOT_FOUND
    other = _Threads(tmp_path / "archived")
    other.session(THREAD)
    other.store.session_repository.set_session_status(THREAD, "archived")
    assert other.place(WebChatThreadAction.PIN) is WebChatThreadPlacementResult.NOT_FOUND


def test_hiding_needs_the_last_message_the_page_showed_and_a_valid_time(tmp_path: Path) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    with pytest.raises(InvalidThreadPlacement):
        threads.place(WebChatThreadAction.DISMISS)
    with pytest.raises(InvalidThreadPlacement):
        threads.place(WebChatThreadAction.SNOOZE, snooze_until=NOW.isoformat(), seen_sequence=0)
    assert threads.thread().list_state is None


def test_a_sequence_the_store_cannot_keep_is_refused_and_every_refusal_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    threads = _Threads(tmp_path)
    threads.session(THREAD)
    with caplog.at_level(logging.INFO):
        for refused in (2**63, -1, True):
            with pytest.raises(InvalidThreadPlacement):
                threads.place(WebChatThreadAction.DISMISS, seen_sequence=refused)
    assert threads.thread().list_state is None
    refusals = [line for line in caplog.text.splitlines() if "event=web_chat_thread_placement outcome=refused" in line]
    assert len(refusals) == 3 and all(THREAD in line and "action=dismiss" in line for line in refusals)


class _StubWaitingApprovals:
    """In-memory waiting approvals source for session-application unit tests."""

    def __init__(self, items: list[WaitingApproval] | None = None, *, error: Exception | None = None) -> None:
        self.items: list[WaitingApproval] = list(items or [])
        self.error = error
        self.calls: int = 0
        self.matches_returned: int = 0

    def list_waiting_approvals_for_person(
        self,
        person_id: str,
        *,
        conversation_ids=None,
        announced_request_ids=None,
    ) -> tuple[WaitingApproval, ...]:
        del person_id
        self.calls += 1
        if self.error is not None:
            raise self.error
        if not self.items:
            return ()
        convs = conversation_ids or frozenset()
        announced = (
            announced_request_ids([item.request_id for item in self.items if item.request_id])
            if announced_request_ids is not None
            else frozenset()
        )
        matched = [
            item
            for item in self.items
            if (item.conversation_id and item.conversation_id in convs) or item.request_id in announced
        ]
        self.matches_returned += len(matched)
        return tuple(matched)


def test_waiting_approval_matches_conversation_and_updates_announcement_and_revision(tmp_path: Path) -> None:
    approvals = _StubWaitingApprovals()
    catalog_agents = SimpleNamespace(
        working=lambda _tasks: {},
        names=lambda pairs: {
            agent_type: ("Team lead" if lead else "Web Research Agent" if agent_type == "WebResearchAgent" else agent_type)
            for agent_type, lead in pairs
        },
    )
    threads = _Threads(tmp_path, waiting_approvals=approvals, request_agents=catalog_agents)
    threads.session(THREAD)
    threads.session(HEARTBEAT)
    threads.message(HEARTBEAT, "Access request announced", role="system", message_type="access_review",
                    source_kind=TRANSCRIPT_SOURCE_ACCESS_REVIEW, source_id="req_updates")
    rev_idle = threads.revision()

    # Direct conversation match (lead waiting) and Updates transcript match (worker not in trail, C02).
    approvals.items = [
        WaitingApproval(
            request_id="req_direct",
            conversation_id=f"conversation_{THREAD}",
            requester_agent_type="TeamArchitect",
            requester_is_lead=True,
            created_at_utc="2026-11-19T15:00:00+00:00",
        ),
        WaitingApproval(
            request_id="req_updates",
            conversation_id="conversation_someone_else",
            requester_agent_type="WebResearchAgent",
            requester_is_lead=False,
            created_at_utc="2026-11-19T15:01:00+00:00",
        ),
    ]
    direct = threads.thread(THREAD)
    updates = threads.thread(HEARTBEAT)
    assert (direct.needs_you, direct.needs_you_agent_type, direct.needs_you_agent_lead) == (
        NeedsYouReason.APPROVAL, "TeamArchitect", True,
    )
    assert (updates.needs_you, updates.needs_you_agent_type, updates.needs_you_agent_lead) == (
        NeedsYouReason.APPROVAL, "WebResearchAgent", False,
    )
    # C02: catalog name for waiting worker not in trail is populated in agent_names and payload.
    assert updates.agent_names["WebResearchAgent"] == "Web Research Agent"
    updates_payload = thread_list_payload(updates)
    assert updates_payload["needs_you"] == "approval"
    assert updates_payload["needs_you_agent_type"] == "WebResearchAgent"
    assert updates_payload["needs_you_agent_lead"] is False
    assert updates_payload["needs_you_agent_name"] == "Web Research Agent"

    rev_waiting = threads.revision()
    assert rev_waiting != rev_idle

    # Changing waiting agent changes revision; clearing approvals restores idle revision.
    approvals.items[0] = WaitingApproval(
        request_id="req_direct",
        conversation_id=f"conversation_{THREAD}",
        requester_agent_type="WebResearchAgent",
        requester_is_lead=False,
        created_at_utc="2026-11-19T15:00:00+00:00",
    )
    assert threads.revision() != rev_waiting
    approvals.items = []
    assert threads.thread(THREAD).needs_you is None
    assert threads.thread(HEARTBEAT).needs_you is None
    assert threads.revision() == rev_idle


def test_announced_access_review_lookup_is_owner_scoped_and_short_circuits_when_empty(tmp_path: Path, monkeypatch) -> None:
    approvals = _StubWaitingApprovals()
    threads = _Threads(tmp_path, waiting_approvals=approvals)
    threads.session(THREAD)
    threads.session("website:web-chat:other", owner=OTHER_OWNER)
    threads.message(
        "website:web-chat:other",
        "Other owner's card",
        role="system",
        owner=OTHER_OWNER,
        message_type="access_review",
        source_kind=TRANSCRIPT_SOURCE_ACCESS_REVIEW,
        source_id="req_other",
    )

    finder_calls = 0
    original_finder = threads.store.session_repository.find_announced_access_review_sessions

    def spy_finder(**kwargs: Any) -> list[tuple[str, str]]:
        nonlocal finder_calls
        finder_calls += 1
        return original_finder(**kwargs)

    monkeypatch.setattr(threads.store.session_repository, "find_announced_access_review_sessions", spy_finder)

    # Zero waiting approvals: short-circuits with zero transcript lookups.
    assert threads.thread(THREAD).needs_you is None
    assert finder_calls == 0

    # 20 waiting requests matching none of OWNER's threads: one batched lookup, zero matches returned.
    approvals.items = [
        WaitingApproval(request_id=f"req_unrelated_{i}", conversation_id=f"conv_other_{i}")
        for i in range(19)
    ] + [WaitingApproval(request_id="req_other", conversation_id="conv_other_20")]
    assert threads.thread(THREAD).needs_you is None
    assert finder_calls == 1
    assert approvals.matches_returned == 0


def test_waiting_approval_read_failure_degrades_safely_with_rate_limited_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    approvals = _StubWaitingApprovals(error=RuntimeError("access store locked"))
    threads = _Threads(tmp_path, waiting_approvals=approvals)
    threads.session(THREAD)
    threads.store.request_repository.add_pending_query(
        session_key=THREAD,
        correlation_id="request_1",
        task_query_id="query_1",
        parent_task_id="task_1",
        conversation_id=f"conversation_{THREAD}",
        query_text="Which branch?",
        owner_canonical_user_id=OWNER,
    )
    second = "website:web-chat:second"
    threads.session(second)

    with caplog.at_level(logging.WARNING):
        first_list = threads.application.list_web_chat_threads(owner_canonical_user_id=OWNER)
        second_list = threads.application.list_web_chat_threads(owner_canonical_user_id=OWNER)

    by_key = {item.session_key: item for item in first_list}
    assert by_key[THREAD].needs_you is NeedsYouReason.QUESTION
    assert by_key[second].needs_you is None
    assert len(second_list) == 2
    warnings = [line for line in caplog.text.splitlines() if "event=web_chat_thread_approvals_unreadable" in line]
    assert len(warnings) == 1, "rate-limited to one warning per minute per person"


def _make_access_request(
    request_id: str,
    *,
    conversation_id: str | None = None,
    person_id: str | None = OWNER,
    requester_agent_type: str | None = "TeamArchitect",
    person_lacks_access: bool = False,
    proposal: bool = False,
    status: Any = None,
) -> Any:
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        ChangeProposalV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    change = (
        ChangeProposalV1(
            kind="access_proposal",
            change_id=f"chg_{request_id}",
            plan_digest="a" * 64,
            title="Enable GitHub integration",
            summary="Grant read access to GitHub",
            effect=("Grant GitHub read access",),
        )
        if proposal
        else None
    )
    return AccessRequestV1(
        request_id=request_id,
        team_id="team_1",
        kind=AccessRequestKind.CHANGE if proposal else AccessRequestKind.ACCESS,
        change=change,
        requester_agent_id=f"agent_{request_id}" if requester_agent_type else None,
        requester_agent_type=requester_agent_type,
        requested_by_person_id=None if requester_agent_type else OTHER_OWNER,
        person_id=person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=requester_agent_type or "TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE,
        reason="Need approval to proceed.",
        conversation_id=conversation_id,
        person_lacks_access=person_lacks_access,
        status=status or AccessRequestStatus.WAITING,
        created_at_utc=NOW,
    )


def _seed_asked_change_case(
    storage_settings: Any,
    *,
    case_id: str,
    review_request_id: str,
    person_id: str,
    conversation_id: str,
    requester_agent_type: str = "WebResearchAgent",
) -> None:
    from custom_messages.enums import ChangeRecordKind
    from storage.change_cases import ChangeCaseStore
    from storage.change_ledger import CaseState
    from storage.change_ledger_schema import ensure_ledger_tables
    from storage.sql_dialect import SQLITE
    from storage.sqlite_connection import connect_sqlite

    ChangeCaseStore(storage_settings)
    with connect_sqlite(storage_settings.sqlite_path) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        conn.execute(
            """
            INSERT INTO change_cases (
                team_id, request_id, record_kind, record_key, case_id, shown_position,
                person_id, state, opened_at_utc, updated_at_utc, review_request_id,
                question, expires_at_utc, task_id, requester_agent_id, requester_agent_type,
                conversation_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "team_1",
                f"req_{case_id}",
                ChangeRecordKind.FILE.value,
                "team/plan.md",
                case_id,
                1,
                person_id,
                CaseState.ASKED.value,
                NOW.isoformat(),
                NOW.isoformat(),
                review_request_id,
                "plan.md changed since this request started.",
                LATER,
                f"task_{case_id}",
                "agent-1",
                requester_agent_type,
                conversation_id,
            ),
        )
        conn.commit()


def _real_access_inbox(
    tmp_path: Path,
    *,
    roles: dict[str, tuple[str, ...]],
    authorization_enabled: bool = True,
    session_repository: Any = None,
) -> Any:
    from assistant_gateway.access_inbox import GatewayAccessInbox, GatewayAccessInboxSettings
    from storage.config import resolve_storage_settings

    storage_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}}
    )
    memberships = SimpleNamespace(
        roles_of=lambda person_id, team_id: roles.get(person_id) if team_id == "team_1" else None,
        display_name=lambda person_id: person_id,
        team_people=lambda team_id: [],
        user_events=None,
    )

    async def _noop_emit(_event: Any) -> None:
        return None

    return GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id="team_1",
            instance_name="test-team",
            lead_agent_type="TeamArchitect",
            inbox_url="/webchat",
            instance_root=tmp_path,
            storage_settings=storage_settings,
            cedar_binary=None,
            authorization_enabled=authorization_enabled,
        ),
        memberships=cast(Any, memberships),
        session_repository=session_repository,
        proactive_session=lambda: None,
        emit_delivery_event=_noop_emit,
    )


def test_real_access_inbox_narrowing_privacy_change_cases_and_decision_clearing(
    tmp_path: Path, monkeypatch
) -> None:
    """C01, C08, C09: test real GatewayAccessInbox.list_waiting_approvals_for_person against SQLite stores."""

    inbox = _real_access_inbox(
        tmp_path,
        roles={OWNER: ("owner",), OTHER_OWNER: ("member",)},
        authorization_enabled=True,
    )
    threads = _Threads(tmp_path, waiting_approvals=inbox)
    threads.session(THREAD, owner=OWNER)
    threads.session(HEARTBEAT, owner=OWNER)
    threads.session("website:web-chat:member", owner=OTHER_OWNER)

    # Spy on requests(), person(), and _can_decide() to prove zero catalog/Cedar/person work when narrowed out.
    requests_calls = 0
    person_calls = 0
    can_decide_calls = 0
    orig_requests = inbox.requests
    orig_person = inbox.person

    def spy_requests() -> Any:
        nonlocal requests_calls
        requests_calls += 1
        return orig_requests()

    def spy_person(person_id: str) -> Any:
        nonlocal person_calls
        person_calls += 1
        return orig_person(person_id)

    def fake_can_decide(_requests: Any, person: Any, request: Any) -> bool:
        nonlocal can_decide_calls
        can_decide_calls += 1
        # Enforce real multi-user rule: non-admins cannot decide person_lacks_access or proposals.
        if "owner" in person.roles or "admin" in person.roles:
            return True
        if request.change is not None or request.person_lacks_access:
            return False
        return request.person_id == person.person_id

    monkeypatch.setattr(inbox, "requests", spy_requests)
    monkeypatch.setattr(inbox, "person", spy_person)
    monkeypatch.setattr(inbox, "_can_decide", fake_can_decide)

    # 0 waiting requests: zero requests()/catalog scans, zero person(), zero _can_decide().
    assert threads.thread(THREAD).needs_you is None
    assert (requests_calls, person_calls, can_decide_calls) == (0, 0, 0)

    # (a) 20 WAITING requests matching no listed conversation or announcement: 0 requests/person/_can_decide calls.
    access_store = inbox._source.store()
    for i in range(20):
        access_store.create_request(_make_access_request(f"req_unrelated_{i}", conversation_id=f"conv_elsewhere_{i}"))
    assert threads.thread(THREAD).needs_you is None
    assert (requests_calls, person_calls, can_decide_calls) == (0, 0, 0)

    # (b) Matching request that OTHER_OWNER cannot decide (person_lacks_access=True), announced in OWNER's Updates.
    proposal_req = _make_access_request(
        "req_proposal_admin",
        conversation_id="conversation_website:web-chat:member",
        person_id=OTHER_OWNER,
        requester_agent_type="WebResearchAgent",
        person_lacks_access=True,
        proposal=True,
    )
    access_store.create_request(proposal_req)
    threads.message(
        HEARTBEAT,
        "Proposal awaits admin approval",
        role="system",
        owner=OWNER,
        message_type="access_review",
        source_kind=TRANSCRIPT_SOURCE_ACCESS_REVIEW,
        source_id="req_proposal_admin",
    )
    member_threads = threads.application.list_web_chat_threads(owner_canonical_user_id=OTHER_OWNER)
    assert member_threads[0].needs_you is None, "non-decider must never see approval indicator"
    assert can_decide_calls == 1

    owner_updates = threads.thread(HEARTBEAT)
    assert owner_updates.needs_you is NeedsYouReason.APPROVAL
    assert owner_updates.needs_you_agent_type == "WebResearchAgent"
    assert owner_updates.needs_you_agent_lead is False
    assert can_decide_calls == 2

    # (e) Deciding the access request (status -> GRANTED) clears the thread and changes revision.
    from custom_messages.contracts.access_v2 import AccessRequestStatus

    rev_before = threads.revision()
    decided = proposal_req.model_copy(update={"status": AccessRequestStatus.GRANTED, "decided_at_utc": NOW})
    assert access_store.finish_request(decided).status is AccessRequestStatus.GRANTED
    assert threads.thread(HEARTBEAT).needs_you is None
    assert threads.revision() != rev_before

    # (c) ChangeCaseRecord waiting for OWNER, excluded once claimed in _claimed_change_resolutions,
    # and an empty review_request_id still matches safely by conversation_id.
    _seed_asked_change_case(
        inbox._settings.storage_settings,
        case_id="case_1",
        review_request_id="cr_req_1",
        person_id=OWNER,
        conversation_id=f"conversation_{THREAD}",
        requester_agent_type="TeamArchitect",
    )
    rev_before_claim = threads.revision()
    waiting_thread = threads.thread(THREAD)
    assert waiting_thread.needs_you is NeedsYouReason.APPROVAL
    assert waiting_thread.needs_you_agent_type == "TeamArchitect"
    assert waiting_thread.needs_you_agent_lead is True
    # Privacy: OTHER_OWNER cannot see OWNER's change case.
    assert inbox.list_waiting_approvals_for_person(OTHER_OWNER) == ()

    # Claiming resolution immediately clears the thread before team_services updates DB state.
    with inbox._change_resolution_lock:
        inbox._claimed_change_resolutions["cr_req_1"] = "use_change"
    assert threads.thread(THREAD).needs_you is None
    assert threads.revision() != rev_before_claim

    # Empty review_request_id still matches by conversation_id without crashing.
    _seed_asked_change_case(
        inbox._settings.storage_settings,
        case_id="case_empty_req",
        review_request_id="",
        person_id=OWNER,
        conversation_id=f"conversation_{THREAD}",
        requester_agent_type="WebResearchAgent",
    )
    assert threads.thread(THREAD).needs_you is NeedsYouReason.APPROVAL

    # Inactive/unknown person returns empty.
    assert inbox.list_waiting_approvals_for_person("usr_removed") == ()
    # C10 + F2: close() prevents late shutdown polls from opening store() or a new AccessService/Cedar process.
    assert inbox.change_cases() is inbox.change_cases()
    inbox.close()
    with pytest.raises(RuntimeError, match="closed"):
        inbox._source.store()
    with pytest.raises(RuntimeError, match="closed"):
        inbox.requests()
    access_store.create_request(
        _make_access_request("req_after_close", conversation_id=f"conversation_{THREAD}", person_id=OWNER)
    )
    # Degrades safely through WebsiteSessionApplication without raising or spawning Cedar.
    listed_after_close = threads.application.list_web_chat_threads(owner_canonical_user_id=OWNER)
    assert any(item.session_key == THREAD for item in listed_after_close)


def test_real_access_inbox_auth_disabled_skips_access_requests_and_reads_change_cases(
    tmp_path: Path, monkeypatch
) -> None:
    """C08(d): with authorization_enabled=False, only change cases are read and requests()/store() are never called."""

    inbox = _real_access_inbox(tmp_path, roles={OWNER: ("owner",)}, authorization_enabled=False)
    threads = _Threads(tmp_path, waiting_approvals=inbox)
    threads.session(THREAD, owner=OWNER)

    def fail_if_called() -> Any:
        raise AssertionError("requests()/store() must not be called when authorization is disabled")

    monkeypatch.setattr(inbox, "requests", fail_if_called)
    monkeypatch.setattr(inbox._source, "store", fail_if_called)

    assert threads.thread(THREAD).needs_you is None
    _seed_asked_change_case(
        inbox._settings.storage_settings,
        case_id="case_auth_off",
        review_request_id="cr_auth_off",
        person_id=OWNER,
        conversation_id=f"conversation_{THREAD}",
        requester_agent_type="TeamArchitect",
    )
    row = threads.thread(THREAD)
    assert row.needs_you is NeedsYouReason.APPROVAL
    assert row.needs_you_agent_type == "TeamArchitect"
    assert row.needs_you_agent_lead is True
