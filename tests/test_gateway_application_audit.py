"""Targeted regression tests from the assistant_gateway/application audit."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from assistant_gateway.application.broker_sign_in import (
    BrokerSignInPage,
    GatewayBrokerSignIns,
)
from assistant_gateway.application.commands.context import GatewayActorContext
from assistant_gateway.application.commands.identity import (
    IdentityCommandHandler,
    IdentityCommandRequest,
)
from assistant_gateway.application.delivery_projection import (
    DeliveryPersonMismatch,
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.knowledge_pages import GatewayKnowledgePages
from assistant_gateway.application.link_results import (
    GatewayLinkResults,
    LinkResultTarget,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.schedule_management import (
    GatewayScheduleApplication,
    GatewayScheduleSettings,
)
from assistant_gateway.application.session_service import GatewaySessionService
from assistant_gateway.application.transient_presentation import GatewayTransientAction
from custom_messages.contracts.control_v1 import (
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from ua_kernel.gateway_domain.repositories import SessionRepository
from ua_kernel.gateway_domain.request_state import RequestRecord
from ua_kernel.gateway_domain.sessions import SessionRecord


def _session(
    *,
    session_key: str,
    owner: str | None,
    conversation_id: str = "conv_1",
    channel_name: str = "website",
    chat_id: str = "web-chat",
) -> SessionRecord:
    return SessionRecord(
        session_key=session_key,
        session_alias=None,
        conversation_id=conversation_id,
        last_task_id=None,
        manager_agent_id="mgr_1",
        channel_name=channel_name,
        user_id=owner,
        chat_id=chat_id,
        thread_id=None,
        status="active",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
        owner_canonical_user_id=owner,
    )


def _envelope(
    *,
    person_id: str,
    conversation_id: str | None = None,
    scheduled_job_id: str | None = None,
) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=Task(
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Hello",
        ),
        msg_header=MessageHeader(from_agent_id="agent_1"),
        msg_meta=MessageMeta(
            conversation_id=conversation_id,
            gateway_context=GatewayContext(
                canonical_user_id=person_id,
                scheduled_job_id=scheduled_job_id,
            ),
        ),
    )


# --- Delivery projection tenant isolation ------------------------------------


def test_delivery_projection_refuses_conversation_id_fallback_to_other_persons_session() -> None:
    alice_session = _session(
        session_key="session_alice",
        owner="usr_alice",
        conversation_id="conv_alice",
    )
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="session_default"),
        sessions=SimpleNamespace(
            get_session=lambda key: alice_session if key == "session_alice" else None,
            get_session_by_conversation_id=lambda conv_id: (
                alice_session if conv_id == "conv_alice" else None
            ),
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _job_id: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
        ),
        presentation=SimpleNamespace(
            message_type=lambda _content: "task",
            message_level=lambda _content: "normal",
        ),
        attachments=SimpleNamespace(resolve=lambda _content, **_kw: ()),
        logger=logging.getLogger("test.audit.projection"),
    )

    with pytest.raises(DeliveryPersonMismatch):
        projection.project(
            envelope=_envelope(person_id="usr_ben", conversation_id="conv_alice"),
            rendered_text="Ben's private answer",
            request_record=None,
        )


def test_delivery_projection_refuses_request_record_fallback_to_other_persons_session() -> None:
    alice_session = _session(
        session_key="session_alice",
        owner="usr_alice",
        conversation_id="conv_alice",
    )
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="session_default"),
        sessions=SimpleNamespace(
            get_session=lambda key: alice_session if key == "session_alice" else None,
            get_session_by_conversation_id=lambda _conv_id: None,
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _job_id: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
        ),
        presentation=SimpleNamespace(
            message_type=lambda _content: "task",
            message_level=lambda _content: "normal",
        ),
        attachments=SimpleNamespace(resolve=lambda _content, **_kw: ()),
        logger=logging.getLogger("test.audit.projection"),
    )
    request_record = RequestRecord(
        correlation_id="corr_1",
        session_key="session_alice",
        conversation_id="conv_alice",
        request_kind="interactive",
        request_text="hi",
        followup_to_task_id=None,
        status="pending",
        created_at="2026-01-01T00:00:00+00:00",
        owner_canonical_user_id="usr_alice",
    )

    with pytest.raises(DeliveryPersonMismatch):
        projection.project(
            envelope=_envelope(person_id="usr_ben"),
            rendered_text="Ben's private answer",
            request_record=request_record,
        )


def test_delivery_projection_refuses_default_target_redirect_to_other_persons_session(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ben_session = _session(
        session_key="session_ben",
        owner="usr_ben",
        conversation_id="conv_ben",
    )
    alice_default = _session(
        session_key="session_alice_updates",
        owner="usr_alice",
        conversation_id="conv_alice_updates",
    )
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key="session_default",
            default_owner_canonical_user_id=None,
        ),
        sessions=SimpleNamespace(
            get_session=lambda key: ben_session if key == "session_ben" else None,
            get_session_by_conversation_id=lambda conv_id: (
                ben_session if conv_id == "conv_ben" else None
            ),
        ),
        delivery=SimpleNamespace(
            get_scheduled_target=lambda _job_id: None,
            get_scheduled_target_by_conversation_id=lambda _conv_id: None,
            list_scheduled_targets=lambda *, limit=50: [],
        ),
        presentation=SimpleNamespace(
            message_type=lambda _content: "task",
            message_level=lambda _content: "normal",
        ),
        attachments=SimpleNamespace(resolve=lambda _content, **_kw: ()),
        resolve_default_target_session=lambda: alice_default,
        notification_routing_mode=lambda: "default_target",
        logger=logging.getLogger("test.audit.projection"),
    )

    with caplog.at_level(logging.WARNING, logger="test.audit.projection"):
        event = projection.project(
            envelope=_envelope(
                person_id="usr_ben",
                conversation_id="conv_ben",
                scheduled_job_id="sched_ben",
            ),
            rendered_text="Ben's scheduled digest",
            request_record=None,
        )

    assert event.session_key == "session_ben"
    assert "event=gateway_scheduled_delivery_default_target_owner_mismatch" in caplog.text


# --- Session service default-session tenant isolation ------------------------


class _FixedIds:
    def new_correlation_id(self) -> str:
        return "corr_fixed"

    def new_local_correlation_id(self) -> str:
        return "local_corr_fixed"

    def new_scheduled_job_id(self) -> str:
        return "sched_fixed"

    def new_session_key(self) -> str:
        return "session_new"

    def new_conversation_id(self) -> str:
        return "conv_new"


class _StrictOwnerAuthorizer:
    def can_access(
        self,
        *,
        actor_canonical_user_id: str | None,
        owner_canonical_user_id: str | None,
        **_kwargs: object,
    ) -> bool:
        return (
            actor_canonical_user_id is not None
            and actor_canonical_user_id == owner_canonical_user_id
        )


def test_session_service_default_fallback_fails_closed_for_other_owner() -> None:
    repository = Mock(spec=SessionRepository)
    repository.get_session.return_value = _session(
        session_key="session_default",
        owner="usr_alice",
    )
    service = GatewaySessionService(
        repository=repository,
        id_generator=_FixedIds(),
        authorizer=_StrictOwnerAuthorizer(),
        team_id="team_test",
    )

    with pytest.raises(PermissionError, match="Session not found"):
        service.resolve_session(
            requested_session_key=None,
            default_session_key="session_default",
            manager_agent_id="mgr_1",
            owner_canonical_user_id="usr_ben",
            default_owner_canonical_user_id="usr_alice",
            enforce_owner_scope=True,
        )

    repository.create_session.assert_not_called()


def test_session_service_default_fallback_does_not_create_other_owners_default_session() -> None:
    repository = Mock(spec=SessionRepository)
    repository.get_session.return_value = None
    service = GatewaySessionService(
        repository=repository,
        id_generator=_FixedIds(),
        authorizer=_StrictOwnerAuthorizer(),
        team_id="team_test",
    )

    with pytest.raises(PermissionError, match="Session not found"):
        service.resolve_session(
            requested_session_key=None,
            default_session_key="session_default",
            manager_agent_id="mgr_1",
            owner_canonical_user_id="usr_ben",
            default_owner_canonical_user_id="usr_alice",
            enforce_owner_scope=True,
        )

    repository.create_session.assert_not_called()


def test_session_service_default_fallback_allows_matching_owner_and_default_cli() -> None:
    default_session = _session(session_key="session_default", owner="usr_alice")
    repository = Mock(spec=SessionRepository)
    repository.get_session.return_value = default_session
    service = GatewaySessionService(
        repository=repository,
        id_generator=_FixedIds(),
        authorizer=_StrictOwnerAuthorizer(),
        team_id="team_test",
    )

    assert (
        service.resolve_session(
            requested_session_key=None,
            default_session_key="session_default",
            manager_agent_id="mgr_1",
            owner_canonical_user_id="usr_alice",
            default_owner_canonical_user_id="usr_alice",
            enforce_owner_scope=True,
        )
        is default_session
    )
    assert (
        service.resolve_session(
            requested_session_key=None,
            default_session_key="session_default",
            manager_agent_id="mgr_1",
            owner_canonical_user_id=None,
            default_owner_canonical_user_id="usr_alice",
            enforce_owner_scope=True,
        )
        is default_session
    )


# --- Broker sign-in URL validation & watch expiry hardening ------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://user:pass@broker.example/auth/github/v1.tok",
        "https://broker.example/auth/github/v1.tok\r\nX-Injected: 1",
    ],
)
async def test_broker_sign_in_rejects_unsafe_login_urls(bad_url: str) -> None:
    broker = SimpleNamespace(
        auth_unavailable_message="",
        create_auth_session=AsyncMock(
            return_value={
                "login_url": bad_url,
                "method": "web",
                "expires_at": "2030-01-01T00:00:00+00:00",
            }
        ),
        user_form_url=lambda url: url,
    )
    sign_ins = GatewayBrokerSignIns(secure_broker=broker, team_id="team_1")  # type: ignore[arg-type]

    result = await sign_ins.open_page(
        provider="github",
        method="web",
        context={"canonical_user_id": "usr_1", "team_id": "team_1"},
        restart_command="/link cli:github",
    )

    assert isinstance(result, str)
    assert "unusable GitHub sign-in address" in result


@pytest.mark.asyncio
async def test_broker_sign_in_builds_status_url_without_corrupting_query_or_fragment() -> None:
    broker = SimpleNamespace(
        auth_unavailable_message="",
        create_auth_session=AsyncMock(
            return_value={
                "login_url": "https://broker.example/auth/github/v1.signed?next=home#top",
                "method": "web",
                "expires_at": "2030-01-01T00:00:00+00:00",
            }
        ),
        user_form_url=lambda url: url,
    )
    sign_ins = GatewayBrokerSignIns(secure_broker=broker, team_id="team_1")  # type: ignore[arg-type]

    page = await sign_ins.open_page(
        provider="github",
        method="web",
        context={"canonical_user_id": "usr_1", "team_id": "team_1"},
        restart_command="/link cli:github",
    )

    assert isinstance(page, BrokerSignInPage)
    assert page.status_url == "https://broker.example/auth/github/v1.signed/status"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_expiry", ["", "not-a-timestamp", "2030-01-01T00:00:00"])
async def test_link_results_skips_watch_on_missing_invalid_or_naive_expiry(
    bad_expiry: str,
) -> None:
    results = GatewayLinkResults(
        broker=SimpleNamespace(),  # type: ignore[arg-type]
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        event_output=SimpleNamespace(),  # type: ignore[arg-type]
        clock=SimpleNamespace(now_utc=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc)),  # type: ignore[arg-type]
        logger=logging.getLogger("test.audit.link_results"),
    )
    page = BrokerSignInPage(
        action=GatewayTransientAction(
            kind="broker_authentication",
            label="Open",
            description="desc",
            url="https://broker.example/auth/export/v1.signed",
            expires_at_utc=bad_expiry or None,
        ),
        status_url="https://broker.example/auth/export/v1.signed/status",
        expires_at_utc=bad_expiry,
        display_name="Team export",
    )
    target = LinkResultTarget(session_key="sess_1", correlation_id="corr_1", person_id="usr_1")

    results.watch_team_export(page=page, target=target)
    results.watch_sign_in(
        page=page,
        restart_command="/link cli:github",
        target=target,
        tool_id="cli:github",
    )

    assert results.pending_count == 0
    await results.close()


# --- Schedule & Knowledge pagination safety ----------------------------------


def _schedule_row(schedule_id: str) -> dict[str, Any]:
    return {
        "schedule_id": schedule_id,
        "name": f"Schedule {schedule_id}",
        "management_class": "user",
        "enabled": True,
        "seen_version": "v1",
        "worker": {"agent_type": "TeamArchitect"},
    }


def _schedule_app(replies: list[dict[str, Any]]) -> GatewayScheduleApplication:
    queue = list(replies)

    async def fake_request(_kind: str, _body: dict[str, Any], *, person_id: str) -> dict[str, Any]:
        assert person_id == "usr_alice"
        return queue.pop(0)

    return GatewayScheduleApplication(
        settings=GatewayScheduleSettings(
            instance_name="inst",
            response_route="gw",
            user_display_name="Alice",
            request_timezone="UTC",
            default_session_key="session_default",
            default_owner_canonical_user_id="usr_alice",
            manager_unavailable_text="no manager",
            team_id="team_1",
        ),
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        request_context=SimpleNamespace(),  # type: ignore[arg-type]
        delivery=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_id="mgr_1"),  # type: ignore[arg-type]
        team_commands=SimpleNamespace(request=fake_request),  # type: ignore[arg-type]
        id_generator=_FixedIds(),  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_schedule_listing_handles_null_next_offset() -> None:
    app = _schedule_app(
        [{"outcome": "ok", "schedules": [_schedule_row("sched_1")], "next_offset": None}]
    )

    listing = await app._fetch_schedule_listing("usr_alice")

    assert listing.success is True
    assert [item.schedule_id for item in listing.schedules] == ["sched_1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_offset", ["not-an-int", True, 0])
async def test_schedule_listing_rejects_invalid_or_stalled_next_offset(
    bad_offset: Any,
) -> None:
    app = _schedule_app(
        [{"outcome": "ok", "schedules": [_schedule_row("sched_1")], "next_offset": bad_offset}]
    )

    listing = await app._fetch_schedule_listing("usr_alice")

    assert listing.success is False
    assert listing.schedules == ()


def _knowledge_page_summary(slug: str) -> dict[str, Any]:
    return {
        "space": "personal",
        "page": slug,
        "title": slug.title(),
        "page_type": "note",
        "summary": "",
        "tags": [],
        "topic_path": "",
        "seen_version": "1",
        "status": "active",
        "updated_at": "2026-01-01T00:00:00Z",
    }


@pytest.mark.asyncio
async def test_knowledge_pages_handles_null_and_stalled_next_offset_without_looping() -> None:
    calls: list[dict[str, Any]] = []

    async def fake_request(
        _kind: str,
        body: dict[str, Any],
        *,
        person_id: str,
        request_id: str | None = None,
        person_ref: str | None = None,
    ) -> dict[str, Any]:
        del person_id, request_id, person_ref
        calls.append(dict(body))
        if len(calls) == 1:
            return {
                "outcome": "ok",
                "pages": [_knowledge_page_summary("page-one")],
                "total": 2,
                "next_offset": None,
            }
        # Second test run: server stalls with next_offset == offset.
        return {
            "outcome": "ok",
            "pages": [_knowledge_page_summary("page-two")],
            "total": 2,
            "next_offset": 0,
        }

    pages = GatewayKnowledgePages(
        team_commands=SimpleNamespace(request=fake_request),  # type: ignore[arg-type]
        references=SimpleNamespace(person_ref=lambda _pid: "pref_1", person_id=lambda _ref: "usr_alice"),
        display_name=lambda _pid: "Alice",
        enabled=True,
    )
    context = GatewayRouteContextV1(
        session_key="sess_1",
        channel_name="website",
        user_id="usr_alice",
        chat_id="web-chat",
        canonical_user_id="usr_alice",
    )

    first = await pages.run(
        context,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.LIST,
            space="personal",
            offset=0,
            limit=20,
        ),
    )
    assert [p.page for p in first.pages] == ["page-one"]
    assert len(calls) == 1

    second = await pages.run(
        context,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.LIST,
            space="personal",
            offset=0,
            limit=20,
        ),
    )
    assert [p.page for p in second.pages] == ["page-two"]
    # Must stop immediately rather than looping forever on next_offset=0.
    assert len(calls) == 2


# --- Identity command malformed quotes & blank command -----------------------


@pytest.mark.asyncio
async def test_identity_command_handles_unclosed_quote_and_blank_command_cleanly() -> None:
    operations = SimpleNamespace()
    handler = IdentityCommandHandler(operations)  # type: ignore[arg-type]
    actor = GatewayActorContext(
        channel_name="telegram",
        user_id="ext_1",
        chat_id="chat_1",
        canonical_user_id="usr_admin",
    )

    quoted_reply = await handler.execute(
        IdentityCommandRequest(command='/user invite --new "Alice', actor=actor)
    )
    assert "Could not parse /user command" in quoted_reply

    blank_reply = await handler.execute(
        IdentityCommandRequest(command="   ", actor=actor)
    )
    assert "/user" in blank_reply
