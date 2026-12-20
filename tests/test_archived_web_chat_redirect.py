"""Tests for archived Web Chat redirect to Updates, live event filtering, and default_target scheduled routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

from assistant_gateway.application.archived_thread_redirect import (
    append_archived_chat_footer,
    archived_web_chat_url,
    sanitize_archived_chat_label,
)
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.proactive_delivery import is_proactive_session_key
from assistant_gateway.application.transcript_service import GatewayTranscriptService
from assistant_gateway.runtime_ports import UuidGatewayIdGenerator
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, RequesterType
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from tests.test_web_chat_threads import OWNER as THREADS_OWNER, _Threads
from ua_kernel.gateway_domain.transcript import TranscriptAppendRequest

OWNER = "usr_alice"
OTHER_OWNER = "usr_bob"
PROACTIVE_BASE = "heartbeat_main"
MANAGER_ID = "mgr_1"


class _NullAttachmentResolver:
    def resolve(self, _content: Any, *, person_id: str | None = None) -> tuple[Any, ...]:
        del person_id
        return ()


def _refs() -> DeliveryRefs:
    return DeliveryRefs(team="team_test", key=b"test-delivery-ref-secret-key-32b")


def _seed_web_chat_session(
    store: GatewayStateStore,
    *,
    session_key: str,
    owner: str = OWNER,
    status: str = "active",
    alias: str | None = None,
    first_user_text: str | None = None,
) -> Any:
    session = store.session_repository.create_session(
        session_key=session_key,
        session_alias=alias,
        conversation_id=f"conv_{session_key}",
        manager_agent_id=MANAGER_ID,
        channel_name="website",
        user_id=owner,
        chat_id="web-chat",
        status="active",
        owner_canonical_user_id=owner,
    )
    if first_user_text:
        store.transcript_repository.append_transcript_message(
            TranscriptAppendRequest(
                message_id=f"msg_init_{session_key}",
                session_key=session_key,
                conversation_id=session.conversation_id,
                owner_canonical_user_id=owner,
                channel_name="website",
                chat_id="web-chat",
                role="user",
                content=first_user_text,
                message_type="user_message",
                message_level="normal",
                correlation_id=None,
                source_kind="client_request",
                source_id=f"req_{session_key}",
                idempotency_key=f"init:{session_key}",
            )
        )
    if status != "active":
        store.session_repository.set_session_status(session_key, status)
        refreshed = store.session_repository.get_session(session_key)
        assert refreshed is not None
        return refreshed
    return session


def _build_projection(
    store: GatewayStateStore,
    refs: DeliveryRefs,
    *,
    mode: str = "source_thread_or_default",
    default_target_session: Any = None,
    default_target_for_owner: dict[str, Any] | None = None,
) -> GatewayDeliveryProjection:
    delivery = GatewayDeliveryService(
        repository=store.delivery_repository,
        unit_of_work_factory=store,
    )
    owner_targets = dict(default_target_for_owner or {})
    return GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key="default_session",
            default_target_session_key=PROACTIVE_BASE,
            default_owner_canonical_user_id=OWNER,
            proactive_base_session_key=PROACTIVE_BASE,
        ),
        sessions=store.session_repository,
        delivery=delivery,
        presentation=GatewayDeliveryPresentation(),
        attachments=_NullAttachmentResolver(),
        delivery_refs=refs,
        resolve_default_target_session=(
            (lambda: default_target_session) if default_target_session is not None else None
        ),
        resolve_default_target_session_for_owner=(
            (lambda person: owner_targets.get(person)) if owner_targets else None
        ),
        notification_routing_mode=lambda: mode,
        id_generator=UuidGatewayIdGenerator(),
    )


def _transcript_service(store: GatewayStateStore) -> GatewayTranscriptService:
    return GatewayTranscriptService(
        repository=store.transcript_repository,
        unit_of_work_factory=store,
        session_repository=store.session_repository,
        id_generator=UuidGatewayIdGenerator(),
        proactive_base_session_key=PROACTIVE_BASE,
        default_owner_canonical_user_id=OWNER,
    )


def test_list_transcript_events_excludes_archived_and_non_web_chat_sessions_and_advances_cursor(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _seed_web_chat_session(store, session_key="active_web", first_user_text="Active chat")
    _seed_web_chat_session(
        store,
        session_key="archived_web",
        status="archived",
        first_user_text="Old scheduled chat",
    )
    store.session_repository.create_session(
        session_key="telegram_chat",
        conversation_id="conv_tg",
        manager_agent_id=MANAGER_ID,
        channel_name="telegram",
        user_id=OWNER,
        chat_id="tg_12345",
        status="active",
        owner_canonical_user_id=OWNER,
    )
    service = _transcript_service(store)
    cursor_before = service.snapshot_cursor()

    # Write directly to the repository (simulating historical or bypassed rows on archived/telegram sessions).
    store.transcript_repository.append_transcript_message(
        TranscriptAppendRequest(
            message_id="msg_archived_1",
            session_key="archived_web",
            conversation_id="conv_archived_web",
            owner_canonical_user_id=OWNER,
            channel_name="website",
            chat_id="web-chat",
            role="assistant",
            content="Should stay hidden from live stream",
            message_type="assistant_message",
            message_level="normal",
            correlation_id=None,
            source_kind="delivery_event",
            source_id="evt_arch_1",
            idempotency_key="evt:arch_1",
        )
    )
    store.transcript_repository.append_transcript_message(
        TranscriptAppendRequest(
            message_id="msg_tg_1",
            session_key="telegram_chat",
            conversation_id="conv_tg",
            owner_canonical_user_id=OWNER,
            channel_name="website",
            chat_id="web-chat",
            role="assistant",
            content="Should stay hidden from web chat stream",
            message_type="assistant_message",
            message_level="normal",
            correlation_id=None,
            source_kind="delivery_event",
            source_id="evt_tg_1",
            idempotency_key="evt:tg_1",
        )
    )

    page_hidden = service.event_page(
        owner_canonical_user_id=OWNER,
        after_cursor=cursor_before,
    )
    assert page_hidden.messages == ()
    assert page_hidden.next_cursor != cursor_before

    store.transcript_repository.append_transcript_message(
        TranscriptAppendRequest(
            message_id="msg_active_1",
            session_key="active_web",
            conversation_id="conv_active_web",
            owner_canonical_user_id=OWNER,
            channel_name="website",
            chat_id="web-chat",
            role="assistant",
            content="Visible live reply",
            message_type="assistant_message",
            message_level="normal",
            correlation_id=None,
            source_kind="delivery_event",
            source_id="evt_active_1",
            idempotency_key="evt:active_1",
        )
    )
    page_visible = service.event_page(
        owner_canonical_user_id=OWNER,
        after_cursor=page_hidden.next_cursor,
    )
    assert [m.message_id for m in page_visible.messages] == ["msg_active_1"]


def test_archived_web_chat_delivery_redirects_to_updates_with_link_and_preserves_schedule_origin(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    refs = _refs()
    archived = _seed_web_chat_session(
        store,
        session_key="sess_prom_1",
        status="archived",
        first_user_text="Check [Prometheus] *daily* alerts",
    )
    store.delivery_repository.upsert_scheduled_target(
        scheduled_job_id="sched_prom",
        session_key=archived.session_key,
        conversation_id=archived.conversation_id,
        owner_canonical_user_id=OWNER,
    )
    projection = _build_projection(store, refs, mode="source_thread_or_default")

    resolved = projection.resolve_protocol1_delivery(
        delivery_ref=refs.ref(archived.session_key),
        task_id="task_prom_1",
        conversation_id=archived.conversation_id,
        scheduled_job_id="sched_prom",
        person_id=OWNER,
        message_id="p1_msg_1",
        allow_default_target_routing=True,
    )

    assert resolved.session_key == PROACTIVE_BASE
    assert resolved.session.status == "active"
    assert resolved.session.channel_name == "website"
    assert resolved.session.chat_id == "web-chat"
    assert resolved.conversation_id == resolved.session.conversation_id
    assert resolved.conversation_id != archived.conversation_id
    assert resolved.redirected_from_session_key == archived.session_key
    assert resolved.redirected_from_title == "Check [Prometheus] *daily* alerts"

    # Original scheduled target keeps pointing to the archived origin so future runs keep linking to it.
    target = store.delivery_repository.get_scheduled_target("sched_prom")
    assert target is not None
    assert target.session_key == archived.session_key

    event = projection.project_protocol1_result(
        resolved=resolved,
        rendered_text="Prometheus check completed: all targets up.",
        event_id="p1_msg_1",
    )
    expected_url = archived_web_chat_url(archived.session_key)
    assert expected_url in event.text
    assert "From archived chat: [Check Prometheus daily alerts]" in event.text

    # Appending the footer again is idempotent (no duplicate footer).
    assert (
        append_archived_chat_footer(
            event.text,
            archived_session_key=archived.session_key,
            archived_title=resolved.redirected_from_title,
        )
        == event.text
    )
    assert sanitize_archived_chat_label("") == "View archived chat"


def test_transcript_service_redirects_deferred_or_direct_delivery_on_archived_web_chat_and_preserves_telegram_proactive(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    # Owner's base proactive session is on Telegram; redirecting an archived Web Chat must NOT overwrite it.
    store.session_repository.create_session(
        session_key=PROACTIVE_BASE,
        conversation_id="conv_tg_proactive",
        manager_agent_id=MANAGER_ID,
        channel_name="telegram",
        user_id=OWNER,
        chat_id="tg_999",
        status="active",
        owner_canonical_user_id=OWNER,
    )
    archived = _seed_web_chat_session(
        store,
        session_key="sess_gmail_1",
        status="archived",
        alias="Gmail Digest",
    )
    service = _transcript_service(store)
    cursor_before = service.snapshot_cursor()

    event = GatewayDeliveryEvent(
        text="Read-only Gmail check completed.",
        session_key=archived.session_key,
        channel_name="website",
        user_id=OWNER,
        chat_id="web-chat",
        thread_id=None,
        conversation_id=archived.conversation_id,
        scheduled_job_id=None,
        correlation_id=None,
        original_message_id=None,
        event_id="deferred_evt_1",
    )
    stored = service.append_delivery_event(event)
    assert stored is not None
    assert stored.session_key == f"{PROACTIVE_BASE}:web-chat"
    assert is_proactive_session_key(stored.session_key, base_session_key=PROACTIVE_BASE)
    assert f"[Gmail Digest]({archived_web_chat_url(archived.session_key)})" in stored.content

    # Telegram proactive session was not touched.
    tg_proactive = store.session_repository.get_session(PROACTIVE_BASE)
    assert tg_proactive is not None
    assert tg_proactive.channel_name == "telegram"
    assert tg_proactive.chat_id == "tg_999"

    # Live event stream emits the redirected Updates message (active), never the archived session.
    page = service.event_page(owner_canonical_user_id=OWNER, after_cursor=cursor_before)
    assert [m.session_key for m in page.messages] == [f"{PROACTIVE_BASE}:web-chat"]


def test_archived_updates_session_itself_reactivates_without_self_link_and_respects_multi_user_isolation(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _seed_web_chat_session(store, session_key=PROACTIVE_BASE, owner=OWNER, status="archived")
    bob_archived = _seed_web_chat_session(
        store,
        session_key="sess_bob_arch",
        owner=OTHER_OWNER,
        status="archived",
        alias="Bob Cron",
    )
    service = _transcript_service(store)

    # Delivering to archived Updates itself reactivates it with no self-link footer.
    self_event = GatewayDeliveryEvent(
        text="Team heartbeat notice.",
        session_key=PROACTIVE_BASE,
        channel_name="website",
        user_id=OWNER,
        chat_id="web-chat",
        thread_id=None,
        conversation_id=f"conv_{PROACTIVE_BASE}",
        scheduled_job_id=None,
        correlation_id=None,
        original_message_id=None,
        event_id="evt_self_updates",
    )
    stored_self = service.append_delivery_event(self_event)
    assert stored_self is not None
    assert stored_self.session_key == PROACTIVE_BASE
    assert "From archived chat:" not in stored_self.content
    updates_session = store.session_repository.get_session(PROACTIVE_BASE)
    assert updates_session is not None
    assert updates_session.status == "active"

    # Bob's archived thread redirects strictly to Bob's own Updates session, never Alice's.
    bob_event = GatewayDeliveryEvent(
        text="Bob scheduled check done.",
        session_key=bob_archived.session_key,
        channel_name="website",
        user_id=OTHER_OWNER,
        chat_id="web-chat",
        thread_id=None,
        conversation_id=bob_archived.conversation_id,
        scheduled_job_id=None,
        correlation_id=None,
        original_message_id=None,
        event_id="evt_bob_arch",
    )
    stored_bob = service.append_delivery_event(bob_event)
    assert stored_bob is not None
    assert stored_bob.session_key == f"{PROACTIVE_BASE}:{OTHER_OWNER}"
    assert stored_bob.owner_canonical_user_id == OTHER_OWNER
    assert f"[Bob Cron]({archived_web_chat_url(bob_archived.session_key)})" in stored_bob.content


def test_default_target_routing_mode_routes_scheduled_replies_but_keeps_interactive_replies_in_thread(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    refs = _refs()
    active_web = _seed_web_chat_session(
        store,
        session_key="sess_active_web",
        first_user_text="Active conversation",
    )
    archived_web = _seed_web_chat_session(
        store,
        session_key="sess_archived_web",
        status="archived",
        alias="Old Cron",
    )
    tg_default = store.session_repository.create_session(
        session_key=PROACTIVE_BASE,
        conversation_id="conv_tg_default",
        manager_agent_id=MANAGER_ID,
        channel_name="telegram",
        user_id=OWNER,
        chat_id="tg_main_chat",
        status="active",
        owner_canonical_user_id=OWNER,
    )
    store.delivery_repository.upsert_scheduled_target(
        scheduled_job_id="sched_1",
        session_key=active_web.session_key,
        conversation_id=active_web.conversation_id,
        owner_canonical_user_id=OWNER,
    )
    store.delivery_repository.upsert_scheduled_target(
        scheduled_job_id="sched_2",
        session_key=archived_web.session_key,
        conversation_id=archived_web.conversation_id,
        owner_canonical_user_id=OWNER,
    )

    projection = _build_projection(
        store,
        refs,
        mode="default_target",
        default_target_session=tg_default,
    )

    # 1. Scheduled task.result created in an active Web Chat routes to Telegram default_target.
    sched_resolved = projection.resolve_protocol1_delivery(
        delivery_ref=refs.ref(active_web.session_key),
        task_id="task_sched_1",
        conversation_id=active_web.conversation_id,
        scheduled_job_id="sched_1",
        person_id=OWNER,
        message_id="p1_sched_1",
        allow_default_target_routing=True,
    )
    assert sched_resolved.session_key == tg_default.session_key
    assert sched_resolved.session.channel_name == "telegram"
    assert sched_resolved.redirected_from_session_key is None
    # Scheduled target keeps original session so switching mode back works cleanly.
    saved_target = store.delivery_repository.get_scheduled_target("sched_1")
    assert saved_target is not None
    assert saved_target.session_key == active_web.session_key

    # 2. Scheduled task.result from an archived Web Chat routed to Telegram does NOT add a broken /webchat relative link.
    sched_arch_resolved = projection.resolve_protocol1_delivery(
        delivery_ref=refs.ref(archived_web.session_key),
        task_id="task_sched_2",
        conversation_id=archived_web.conversation_id,
        scheduled_job_id="sched_2",
        person_id=OWNER,
        message_id="p1_sched_2",
        allow_default_target_routing=True,
    )
    assert sched_arch_resolved.session_key == tg_default.session_key
    assert sched_arch_resolved.redirected_from_session_key is None

    # 3. Normal interactive user request in active Web Chat is NEVER hijacked by default_target mode.
    store.request_repository.record_request(
        correlation_id="corr_interactive_1",
        session_key=active_web.session_key,
        request_kind="interactive",
        request_text="Hello there",
        conversation_id=active_web.conversation_id,
        followup_to_task_id=None,
        status="submitted",
        owner_canonical_user_id=OWNER,
        active_task_id="task_interactive_1",
    )
    req_record = store.request_repository.get_request("corr_interactive_1")
    interactive_resolved = projection.resolve_protocol1_delivery(
        delivery_ref=refs.ref(active_web.session_key),
        task_id="task_interactive_1",
        conversation_id=active_web.conversation_id,
        request_record=req_record,
        person_id=OWNER,
        message_id="p1_interactive_1",
        allow_default_target_routing=True,
    )
    assert interactive_resolved.session_key == active_web.session_key

    # 4. Envelope projection also routes scheduled Task responses to default_target.
    env = MessageEnvelope(
        msg_content=Task(
            task_id="task_sched_env",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="",
            answer=TaskAnswer(answer="Scheduled check ok."),
        ),
        msg_meta=MessageMeta(
            conversation_id=active_web.conversation_id,
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=GatewayContext(
                delivery_ref=refs.ref(active_web.session_key),
                canonical_user_id=OWNER,
                delivery_mode="cron",
                scheduled_job_id="sched_1",
            ),
        ),
        msg_header=MessageHeader(
            message_id="env_sched_1",
            from_agent_id=MANAGER_ID,
            to_routing_path=active_web.session_key,
            agent_signature="",
        ),
    )
    projected = projection.project(
        envelope=env,
        rendered_text="Scheduled check ok.",
        request_record=None,
    )
    assert projected.session_key == tg_default.session_key
    assert projected.channel_name == "telegram"


@pytest.mark.asyncio
async def test_web_chat_routes_read_archived_history_with_metadata_and_refuse_archived_send(
    tmp_path: Path,
) -> None:
    threads = _Threads(tmp_path / "web")
    archived = _seed_web_chat_session(
        threads.store,
        session_key="sess_arch_view",
        owner=THREADS_OWNER,
        status="archived",
        first_user_text="Monitor Prometheus latency",
    )

    # Build a minimal InternalWebsiteInteractiveApp backed by the real WebsiteGatewayApplication.
    from tests.test_gateway_ask_conversation_routes import _build_ask_stack, _sign_in

    stack = _build_ask_stack(tmp_path / "stack")
    alice_archived = _seed_web_chat_session(
        stack.store,
        session_key="sess_alice_arch",
        owner="alice",
        status="archived",
        first_user_text="Monitor Prometheus latency",
    )
    # Also verify our _Threads fixture had the expected title via WebsiteSessionApplication.
    assert threads.application.get_web_chat_session_title(archived.session_key) == "Monitor Prometheus latency"

    async with TestClient(TestServer(stack.app.build_app())) as client:
        alice_headers = await _sign_in(client, "token_alice")
        resp = await client.get(f"/api/web-chat/sessions/{alice_archived.session_key}/messages")
        assert resp.status == 200
        body = await resp.json()
        assert body["session_status"] == "archived"
        assert body["session_title"] == "Monitor Prometheus latency"
        assert body["conversation_id"] == alice_archived.conversation_id
        assert [m["content"] for m in body["messages"]] == ["Monitor Prometheus latency"]

        # Sending to an archived thread is refused with 409 thread_archived.
        send_resp = await client.post(
            "/api/web-chat/chat",
            headers=alice_headers,
            json={
                "session_key": alice_archived.session_key,
                "conversation_id": alice_archived.conversation_id,
                "client_request_id": "req_archived_send_1",
                "message": "Trying to write to archived chat",
            },
        )
        assert send_resp.status == 409
        send_body = await send_resp.json()
        assert send_body["code"] == "thread_archived"

        # Another person cannot view Alice's archived chat.
        await client.post("/api/web-chat/logout", headers=alice_headers)
        await _sign_in(client, "token_bob")
        bob_resp = await client.get(f"/api/web-chat/sessions/{alice_archived.session_key}/messages")
        assert bob_resp.status == 404
