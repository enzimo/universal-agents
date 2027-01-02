"""Targeted security, reliability, and correctness regression tests for /api/workspace/* and Objective tracking."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
import pytest

from access_control.decisions import HandDownRefused
from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    GatewayAccessInboxSettings,
)
from assistant_gateway.application.gateway_application import (
    GatewayApplicationResponse,
)
from assistant_gateway.application.commands import (
    GatewayActorContext,
    ManagerControlCommandRequest,
)
from assistant_gateway.application.manager_control_command_service import (
    GatewayManagerControlCommandService,
)
from assistant_gateway.application.transcript_service import TranscriptCursorError
from assistant_gateway.application.website_application import WEB_CHAT_CHAT_ID
from assistant_gateway.application.website_services import WebsiteSessionApplication
from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
    DOMAIN_INBOX,
    DOMAIN_OBJECTIVES,
    DOMAIN_TASKS,
    DOMAIN_THREAD_STATUS,
    TRANSCRIPT_PAGE_LIMIT,
    WorkspaceEventBroker,
    format_workspace_cursor,
)
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from storage.config import resolve_storage_settings
from tests.test_access_inbox_gateway import Identity, MembershipRoles
from tests.test_gateway_identity_service import _FixedClock
from tests.test_workspace_api import (
    _build_workspace_http_harness,
    _read_sse_event,
    _register_user,
)


async def _sign_in_bearer(client: TestClient, raw_token: str) -> str:
    resp = await client.post("/api/workspace/auth", json={"token": raw_token})
    assert resp.status == 200
    body = await resp.json()
    return str(body["access_token"])


def _encode_cursor_payload(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


# ---------------------------------------------------------------------------
# Finding #1: Single off-loop standing check on inbox review/decide & non-string auth token
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inbox_review_and_decide_run_standing_check_once_off_loop_and_non_string_auth_token_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]

    loop_thread_id = threading.get_ident()
    standing_calls: list[tuple[int, bool]] = []
    orig_verify = website.workspace_api.auth._verify_standing_sync

    def tracked_verify(*args: object, **kwargs: object) -> bool:
        tid = threading.get_ident()
        standing_calls.append((tid, tid == loop_thread_id))
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(website.workspace_api.auth, "_verify_standing_sync", tracked_verify)

    async with TestClient(TestServer(website.build_app())) as client:
        # Non-string token values on /auth must be rejected with 401 (never stringified).
        for bad_token in (["secret"], {"token": "x"}, 12345, True):
            auth_resp = await client.post("/api/workspace/auth", json={"token": bad_token})
            assert auth_resp.status == 401

        # Unauthenticated requests with invalid query values must return 401 before 400.
        unauth_sessions = await client.get("/api/workspace/sessions?view=bogus")
        assert unauth_sessions.status == 401

        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        standing_calls.clear()
        review_resp = await client.get(
            "/api/workspace/inbox/requests/req_alpha_1", headers=headers
        )
        assert review_resp.status == 200
        assert len(standing_calls) == 1, f"Expected 1 standing check, got {standing_calls}"
        assert standing_calls[0][1] is False, "Standing check ran on the asyncio event loop!"

        standing_calls.clear()
        decide_resp = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            headers=headers,
            json={"choice": "approve", "note": "looks good"},
        )
        assert decide_resp.status == 200
        assert len(standing_calls) == 1, f"Expected 1 standing check, got {standing_calls}"
        assert standing_calls[0][1] is False, "Standing check ran on the asyncio event loop!"


# ---------------------------------------------------------------------------
# Finding #2: Fail-closed orphan conversation rows & private authorizer in resolve_objective_root_thread
# ---------------------------------------------------------------------------


def test_resolve_objective_root_thread_fails_closed_on_unowned_orphan_and_authorizer_denial(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha")

    class _ConfigurablePrivateAuthorizer:
        def __init__(self, allow: bool) -> None:
            self.allow = allow
            self.calls: list[dict[str, object]] = []

        def can_access(self, **kwargs: object) -> bool:
            self.calls.append(dict(kwargs))
            return self.allow

    # Seed two orphan rows in gateway_session_conversations with no active session pointing at them.
    now_iso = _FixedClock().now_utc().isoformat()
    with sqlite3.connect(str(tmp_path / "gateway.db")) as conn:
        conn.execute(
            """
            INSERT INTO gateway_session_conversations (
                conversation_id,
                session_key,
                last_task_id,
                owner_canonical_user_id,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("conv_orphan_unowned", "website:web-chat:deleted_1", None, None, now_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO gateway_session_conversations (
                conversation_id,
                session_key,
                last_task_id,
                owner_canonical_user_id,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("conv_orphan_owned", "website:web-chat:deleted_2", None, "user_alpha", now_iso, now_iso),
        )
        conn.commit()

    allow_auth = _ConfigurablePrivateAuthorizer(allow=True)
    sessions_allow = WebsiteSessionApplication(
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        session_repository=store.session_repository,
        delivery_repository=store.delivery_repository,
        request_repository=store.request_repository,
        request_context=SimpleNamespace(),  # type: ignore[arg-type]
        private_authorizer=allow_auth,
        manager_agent_id=None,
        team_id="team_test",
        awaiting_reply_session_keys=frozenset,
        proactive_session_key="website:proactive",
        clock=_FixedClock(),
    )
    # 1. Unowned orphan conversation row must fail closed (None, None, None).
    assert sessions_allow.resolve_objective_root_thread(
        conversation_id="conv_orphan_unowned",
        owner_canonical_user_id="user_alpha",
    ) == (None, None, None)

    # 2. Owned orphan conversation row must consult private_authorizer and fail closed if denied.
    deny_auth = _ConfigurablePrivateAuthorizer(allow=False)
    sessions_deny = WebsiteSessionApplication(
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        session_repository=store.session_repository,
        delivery_repository=store.delivery_repository,
        request_repository=store.request_repository,
        request_context=SimpleNamespace(),  # type: ignore[arg-type]
        private_authorizer=deny_auth,
        manager_agent_id=None,
        team_id="team_test",
        awaiting_reply_session_keys=frozenset,
        proactive_session_key="website:proactive",
        clock=_FixedClock(),
    )
    assert sessions_deny.resolve_objective_root_thread(
        conversation_id="conv_orphan_owned",
        owner_canonical_user_id="user_alpha",
    ) == (None, None, None)
    assert len(deny_auth.calls) == 1
    assert deny_auth.calls[0]["resource_id"] == "conv_orphan_owned"


# ---------------------------------------------------------------------------
# Finding #3: Thread alias resolution on messages, chat waiting-question routing, & permission context
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_thread_alias_lists_messages_routes_waiting_question_and_canonicalizes_permission_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    gateway = harness["gateway"]
    tok_alpha = harness["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        created = await client.post("/api/workspace/sessions", headers=headers, json={})
        assert created.status in {200, 201}
        canonical_key = (await created.json())["session"]["session_key"]

        renamed = await client.patch(
            f"/api/workspace/sessions/{canonical_key}",
            headers=headers,
            json={"session_alias": "Launch Plan"},
        )
        assert renamed.status == 200

        # Seed a turn so transcript history is non-empty.
        first_chat = await client.post(
            "/api/workspace/chat",
            headers=headers,
            json={
                "session_key": canonical_key,
                "message": "hello launch",
                "client_request_id": "req-alias-seed-1",
            },
        )
        assert first_chat.status == 200

        # 1. GET /api/workspace/sessions/{alias}/messages must return actual messages, not [].
        msgs_resp = await client.get(
            "/api/workspace/sessions/Launch%20Plan/messages?turn_count=1",
            headers=headers,
        )
        assert msgs_resp.status == 200
        msgs_body = await msgs_resp.json()
        assert msgs_body["turn_count"] >= 1
        assert len(msgs_body["messages"]) >= 2

        # 2. POST /api/workspace/chat using the alias while a waiting question is active on
        # the canonical session_key must route to reply_to_pending_query (not send_user_message).
        pending_reply_calls: list[dict[str, object]] = []
        send_calls_before = len(gateway.sent_user_messages)

        async def fake_waiting_question_id(session_key: str) -> str | None:
            return "q_waiting_1" if session_key == canonical_key else None

        async def fake_reply_to_pending_query(**kwargs: object) -> GatewayApplicationResponse:
            pending_reply_calls.append(dict(kwargs))
            return GatewayApplicationResponse(
                text="Got your clarification.",
                conversation_id=harness["store"].get_session(canonical_key).conversation_id,
                correlation_id="corr_q_1",
                message_type="assistant",
            )

        monkeypatch.setattr(
            website.workspace_api.application,
            "waiting_question_id",
            fake_waiting_question_id,
        )
        monkeypatch.setattr(
            website.workspace_api.application,
            "reply_to_pending_query",
            fake_reply_to_pending_query,
        )

        clarify_resp = await client.post(
            "/api/workspace/chat",
            headers=headers,
            json={
                "session_key": "Launch Plan",
                "message": "Yes, ship it",
                "client_request_id": "req-alias-clarify-1",
            },
        )
        assert clarify_resp.status == 200
        assert len(pending_reply_calls) == 1
        assert pending_reply_calls[0]["session_key"] == canonical_key
        assert len(gateway.sent_user_messages) == send_calls_before

        # 3. permission_api_context must canonicalize aliases to the stored session_key.
        web_session = SimpleNamespace(canonical_user_id="user_alpha")
        ctx = website.workspace_api.auth.permission_api_context(
            SimpleNamespace(),  # type: ignore[arg-type]
            web_session,  # type: ignore[arg-type]
            session_key="Launch Plan",
        )
        assert ctx.session_key == canonical_key


# ---------------------------------------------------------------------------
# Finding #4: GatewayAccessInbox with authorization_enabled=False
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_access_inbox_authorization_disabled_marks_notices_read_and_refuses_decide_revoke_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}}
    )
    identity = Identity({"owner-1": "owner"})

    async def emit(_event: object) -> None:
        return None

    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id="team-1",
            instance_name="test",
            lead_agent_type="TeamLead",
            inbox_url="https://ua.example/webchat",
            instance_root=tmp_path,
            storage_settings=storage,
            cedar_binary=str(tmp_path / "missing-cedar-binary"),
            authorization_enabled=False,
        ),
        memberships=MembershipRoles(identity),
        session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _cid: None),
        proactive_session=lambda: None,
        emit_delivery_event=emit,
    )

    def _forbid_requests() -> object:
        raise AssertionError("requests() / Cedar must not be initialized when authorization_enabled=False")

    monkeypatch.setattr(inbox, "requests", _forbid_requests)

    # Seed one unread notice directly in the access store.
    inbox.access_store().create_notice(
        AccessNoticeV1(
            notice_id="notice_disabled_1",
            team_id="team-1",
            kind=AccessNoticeKind.HAND_DOWN,
            recipient_person_id="owner-1",
            title="Saved notice",
            summary="Unread while authorization is off",
            created_at_utc=datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc),
        )
    )

    marked = await inbox.mark_notices_read("owner-1", None)
    assert marked == {"marked": 1, "unread_notices": 0}

    with pytest.raises(HandDownRefused, match="Access control is off"):
        await inbox.decide("owner-1", "req_nonexistent", "approve")

    with pytest.raises(HandDownRefused, match="Access control is off"):
        await inbox.revoke_grant("owner-1", "grant_nonexistent")


# ---------------------------------------------------------------------------
# Findings #5, #6, #7, #8: SSE stream auth revocation during multipage catchup,
# invalid same-stream cursor probe storm, heartbeat starvation, handshake wakeup loss
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_multipage_transcript_catchup_stops_immediately_on_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        created = await client.post("/api/workspace/sessions", headers=headers, json={})
        assert created.status in {200, 201}
        session_key = (await created.json())["session"]["session_key"]

        # Capture cursor BEFORE seeding > TRANSCRIPT_PAGE_LIMIT messages.
        stream_resp = await client.get("/api/workspace/events/stream", headers=headers)
        assert stream_resp.status == 200
        ready_id, ready_type, _ = await _read_sse_event(stream_resp)
        assert ready_type == "ready"
        assert ready_id is not None
        stream_resp.close()

        # Seed 105 durable messages (> 100 per page, forcing at least 2 transcript pages).
        session_row = harness["store"].get_session(session_key)
        for i in range(TRANSCRIPT_PAGE_LIMIT + 5):
            website.workspace_api.application.transcripts.record_local_user_message(
                owner_canonical_user_id="user_alpha",
                session_key=session_key,
                conversation_id=session_row.conversation_id,
                client_request_id=f"req-page-seed-{i}",
                user_text=f"message {i}",
            )

        # Revoke the bearer token right after page 1 is listed so page 2 must NOT be streamed.
        orig_list_events = website.workspace_api.application.transcripts.list_events
        page_fetches = 0

        def list_events_then_revoke(*args: object, **kwargs: object) -> object:
            nonlocal page_fetches
            result = orig_list_events(*args, **kwargs)
            page_fetches += 1
            if page_fetches == 1:
                website.workspace_api.auth.sessions.revoke(bearer)
            return result

        monkeypatch.setattr(
            website.workspace_api.application.transcripts,
            "list_events",
            list_events_then_revoke,
        )

        resume = await client.get(
            f"/api/workspace/events/stream?after={ready_id}",
            headers=headers,
        )
        assert resume.status == 200
        received_messages = 0
        saw_unauthorized = False
        while True:
            try:
                _ev_id, ev_type, _payload = await _read_sse_event(resume)
            except AssertionError:
                break
            if ev_type == "thread.message":
                received_messages += 1
            elif ev_type == "unauthorized":
                saw_unauthorized = True
                break
        resume.close()

        assert saw_unauthorized is True
        assert received_messages <= TRANSCRIPT_PAGE_LIMIT
        assert page_fetches == 1


@pytest.mark.asyncio
async def test_sse_same_stream_invalid_cursor_or_out_of_range_state_seq_skips_backend_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    gateway = harness["gateway"]
    tok_alpha = harness["tok_alpha"]

    probe_hits = 0
    orig_objectives = gateway.list_web_chat_objectives

    async def counted_objectives(**kwargs: object) -> list[dict[str, object]]:
        nonlocal probe_hits
        probe_hits += 1
        return await orig_objectives(**kwargs)

    monkeypatch.setattr(gateway, "list_web_chat_objectives", counted_objectives)

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        # Ensure user has a thread so objectives/tasks probes actually fire when refresh_owner runs.
        created = await client.post("/api/workspace/sessions", headers=headers, json={})
        assert created.status in {200, 201}

        first = await client.get("/api/workspace/events/stream", headers=headers)
        assert first.status == 200
        ready_id, ready_type, ready_payload = await _read_sse_event(first)
        assert ready_type == "ready"
        assert ready_id is not None
        first.close()

        stream_id = str(ready_payload["stream_id"])
        valid_tc = ready_id.split(":", 3)[3]

        # 1. Out-of-range state_seq on the SAME stream_id must emit cursor_reset_required with ZERO probes.
        probe_hits = 0
        bad_seq_cursor = format_workspace_cursor(
            stream_id=stream_id,
            state_seq=99999,
            transcript_cursor=valid_tc,
        )
        r1 = await client.get(
            f"/api/workspace/events/stream?after={bad_seq_cursor}",
            headers=headers,
        )
        assert r1.status == 200
        _, ev_type_1, _ = await _read_sse_event(r1)
        r1.close()
        assert ev_type_1 == "cursor_reset_required"
        assert probe_hits == 0

        # 2. Invalid/replaced transcript cursor on the SAME stream_id must emit cursor_reset_required with ZERO probes.
        probe_hits = 0
        replaced_tc = _encode_cursor_payload(
            {"kind": "events", "stream": "replaced-stream-id", "sequence": 0, "v": 1}
        )
        bad_tc_cursor = format_workspace_cursor(
            stream_id=stream_id,
            state_seq=0,
            transcript_cursor=replaced_tc,
        )
        r2 = await client.get(
            f"/api/workspace/events/stream?after={bad_tc_cursor}",
            headers=headers,
        )
        assert r2.status == 200
        _, ev_type_2, _ = await _read_sse_event(r2)
        r2.close()
        assert ev_type_2 == "cursor_reset_required"
        assert probe_hits == 0


@pytest.mark.asyncio
async def test_sse_heartbeat_not_starved_by_noop_wakeups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]

    broker = website.workspace_api.broker
    broker.heartbeat_seconds = 0.08
    broker.poll_interval_seconds = 0.5
    broker._domain_intervals = {k: 60.0 for k in broker._domain_intervals}

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        resp = await client.get("/api/workspace/events/stream", headers=headers)
        assert resp.status == 200
        _, ready_type, _ = await _read_sse_event(resp)
        assert ready_type == "ready"

        stop_poking = asyncio.Event()

        async def _poke_noop() -> None:
            while not stop_poking.is_set():
                broker.notify("user_alpha", domains=())
                await asyncio.sleep(0.025)

        poker = asyncio.create_task(_poke_noop())
        try:
            async def _wait_for_heartbeat() -> bool:
                while True:
                    line = await resp.content.readline()
                    if not line:
                        return False
                    if line.strip() == b": heartbeat":
                        return True

            got_heartbeat = await asyncio.wait_for(_wait_for_heartbeat(), timeout=0.6)
            assert got_heartbeat is True
        finally:
            stop_poking.set()
            await poker
            resp.close()


@pytest.mark.asyncio
async def test_sse_wakeup_during_initial_handshake_is_not_swallowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]

    broker = website.workspace_api.broker
    broker.poll_interval_seconds = 5.0
    broker.heartbeat_seconds = 30.0

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        orig_refresh = broker.refresh_owner
        revoked_during_handshake = False

        async def refresh_then_revoke_during_write(
            owner: str, *, force_all: bool, baseline_only: bool
        ) -> None:
            nonlocal revoked_during_handshake
            await orig_refresh(owner, force_all=force_all, baseline_only=baseline_only)
            if not revoked_during_handshake:
                revoked_during_handshake = True
                # Simulate a revocation + notify() happening right after state_seq is read
                # during handshake (before the main wait_for_generation loop begins).
                orig_write = website.workspace_api.broker

                async def _revoke_soon() -> None:
                    website.workspace_api.auth.sessions.revoke(bearer)
                    orig_write.notify(owner)

                # Trigger synchronously right after refresh_owner returns (while still inside
                # _initialize_client_stream before `seen_generation = stream.wakeup_generation` would run).
                await _revoke_soon()

        monkeypatch.setattr(broker, "refresh_owner", refresh_then_revoke_during_write)

        resp = await client.get("/api/workspace/events/stream", headers=headers)
        assert resp.status == 200
        try:
            _, ev1_type, _ = await _read_sse_event(resp)
            assert ev1_type == "ready"
            # Must receive unauthorized promptly (well under the 5.0s poll_interval_seconds).
            _, ev2_type, _ = await asyncio.wait_for(_read_sse_event(resp), timeout=0.6)
            assert ev2_type == "unauthorized"
        finally:
            resp.close()


# ---------------------------------------------------------------------------
# Findings #9 & #10: Timed-out probe cleanup, extra_domains inflight safety,
# partial task failure staleness, inbox recovery notices, closed broker 503
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_timed_out_probe_cleans_up_exception_inflight_and_respects_extra_domains(
    tmp_path: Path,
) -> None:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha")

    release_slow_probe = asyncio.Event()
    thread_state_version = [1]

    async def slow_failing_objectives(_ctx: object, **_kw: object) -> object:
        await release_slow_probe.wait()
        raise RuntimeError("late objectives probe crash")

    async def ok_tasks(_req: object) -> object:
        return SimpleNamespace(model_dump=lambda **_kw: {"tasks": [], "inventory_digest": "0" * 64})

    async def ok_inbox(_owner: str, _q: object) -> dict[str, object]:
        return {"reviews": []}

    async def ok_counts(_owner: str) -> dict[str, int]:
        return {"decidable_requests": 0, "unread_notices": 0}

    fake_app = SimpleNamespace(
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [],
            list_saved_ask_session_refs=lambda **_kw: [],
            build_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_dkw: {
                    "sessions": [{"session_key": "s1", "version": thread_state_version[0]}],
                    "coordination": [],
                    "saved_ask_sessions": [],
                }
            ),
        ),
        access_inbox=SimpleNamespace(inbox=ok_inbox, counts=ok_counts),
        operations=SimpleNamespace(
            list_web_chat_objectives=slow_failing_objectives,
            list_web_chat_tasks=ok_tasks,
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_kw: {"members": [{"agent_id": "lead_1", "is_team_lead": True}]}
            ),
        ),
        transcripts=SimpleNamespace(snapshot_cursor=lambda: "tc_0"),
    )
    fake_auth = SimpleNamespace(default_session_key=lambda _owner: "website:web-chat:s1")
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=fake_auth,  # type: ignore[arg-type]
        probe_timeout_seconds=0.05,
    )
    broker._domain_intervals = {
        DOMAIN_THREAD_STATUS: 0.01,
        DOMAIN_INBOX: 60.0,
        DOMAIN_OBJECTIVES: 0.01,
        DOMAIN_TASKS: 60.0,
    }

    loop = asyncio.get_running_loop()
    unhandled_exceptions: list[dict[str, object]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled_exceptions.append(dict(ctx)))
    try:
        # First refresh times out on slow_failing_objectives.
        await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
        stream = broker.stream_for("user_alpha")
        assert DOMAIN_OBJECTIVES in stream._domain_inflight
        failures_after_first = stream._domain_failures.get(DOMAIN_OBJECTIVES, 0)
        assert failures_after_first == 1

        # Mark DOMAIN_OBJECTIVES and DOMAIN_THREAD_STATUS dirty and trigger a thread_status
        # change (extra_domains path) while the previous objectives probe is STILL inflight.
        stream.mark_dirty((DOMAIN_OBJECTIVES, DOMAIN_THREAD_STATUS))
        failures_before_second = stream._domain_failures.get(DOMAIN_OBJECTIVES, 0)
        thread_state_version[0] = 2
        await broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)

        # extra_domains must NOT have cleared the dirty flag or incremented backoff while inflight.
        assert DOMAIN_OBJECTIVES in stream._dirty_domains
        assert stream._domain_failures.get(DOMAIN_OBJECTIVES, 0) == failures_before_second

        # Now release the slow probe so it raises after timeout.
        gen_before_release = stream.wakeup_generation
        release_slow_probe.set()
        await asyncio.sleep(0.05)
        gc.collect()
        await asyncio.sleep(0.02)

        assert DOMAIN_OBJECTIVES not in stream._domain_inflight
        assert stream.wakeup_generation > gen_before_release
        assert unhandled_exceptions == [], f"Captured unhandled task exceptions: {unhandled_exceptions}"
    finally:
        loop.set_exception_handler(prev_handler)
        await broker.close()


@pytest.mark.asyncio
async def test_sse_partial_task_failure_keeps_tasks_stale_inbox_recovery_emits_notices_and_closed_broker_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_bad_should_fail = [True]
    inbox_should_fail = [True]

    async def ok_objectives(_ctx: object, **_kw: object) -> object:
        return SimpleNamespace(model_dump=lambda **_kw: {"objectives": []})

    async def tasks_probe(req: object) -> object:
        if getattr(req, "agent_id", None) == "agent_bad" and agent_bad_should_fail[0]:
            raise RuntimeError("agent_bad unreachable")
        return SimpleNamespace(
            model_dump=lambda **_kw: {"tasks": [], "inventory_digest": "0" * 64}
        )

    async def inbox_probe(_owner: str, _q: object) -> dict[str, object]:
        if inbox_should_fail[0]:
            raise RuntimeError("inbox unavailable")
        return {"reviews": []}

    async def counts_probe(_owner: str) -> dict[str, int]:
        if inbox_should_fail[0]:
            raise RuntimeError("inbox unavailable")
        return {"decidable_requests": 0, "unread_notices": 2}

    fake_app = SimpleNamespace(
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [],
            list_saved_ask_session_refs=lambda **_kw: [],
            build_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_dkw: {
                    "sessions": [],
                    "coordination": [],
                    "saved_ask_sessions": [],
                }
            ),
        ),
        access_inbox=SimpleNamespace(inbox=inbox_probe, counts=counts_probe),
        operations=SimpleNamespace(
            list_web_chat_objectives=ok_objectives,
            list_web_chat_tasks=tasks_probe,
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_kw: {
                    "members": [
                        {"agent_id": "agent_ok", "is_team_lead": True},
                        {"agent_id": "agent_bad", "is_team_lead": False},
                    ]
                }
            ),
        ),
        transcripts=SimpleNamespace(snapshot_cursor=lambda: "tc_0"),
    )
    fake_auth = SimpleNamespace(default_session_key=lambda _owner: "website:web-chat:s1")
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=fake_auth,  # type: ignore[arg-type]
    )

    try:
        # 1. Initial baseline: agent_bad fails (partial tasks failure) and inbox fails completely.
        await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
        stream = broker.stream_for("user_alpha")
        assert DOMAIN_TASKS in stream._stale_domains
        assert "tasks" in stream.resync_payload()["stale_domains"]
        assert DOMAIN_INBOX in stream._stale_domains

        # 2. Recover both inbox (with unread_notices=2) and agent_bad; inbox.notices must emit
        # and tasks staleness must clear.
        inbox_should_fail[0] = False
        agent_bad_should_fail[0] = False
        await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)

        assert DOMAIN_TASKS not in stream._stale_domains
        assert "tasks" not in stream.resync_payload()["stale_domains"]
        events = stream.events_after(0)
        assert any(ev.event_type == "inbox.notices" for ev in events), (
            f"Expected inbox.notices on recovery, got {[ev.event_type for ev in events]}"
        )
    finally:
        await broker.close()

    # 3. Connecting to GET /api/workspace/events/stream after broker.close() must return 503.
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]
    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}
        await website.workspace_api.broker.close()

        closed_resp = await client.get("/api/workspace/events/stream", headers=headers)
        assert closed_resp.status == 503
        body = await closed_resp.json()
        assert body["code"] == "service_unavailable"


# ---------------------------------------------------------------------------
# Finding #11: Huge offsets (> 2**63-1, > 4300 digits) & oversized cursor sequences -> 400 (never 500)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_huge_offsets_and_cursor_sequences_return_400_instead_of_500(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]

    huge_int_str = str(10**25)
    five_thousand_digits = "9" * 5000

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        created = await client.post("/api/workspace/sessions", headers=headers, json={})
        assert created.status in {200, 201}
        session_key = (await created.json())["session"]["session_key"]

        # Huge offsets on inbox and access-map must return 400 (never 500 OverflowError / ValueError).
        for path in (
            f"/api/workspace/inbox?offset={huge_int_str}",
            f"/api/workspace/inbox?offset={five_thousand_digits}",
            f"/api/workspace/access-map?offset={huge_int_str}",
            f"/api/workspace/access-map?offset={five_thousand_digits}",
        ):
            resp = await client.get(path, headers=headers)
            assert resp.status == 400, f"Expected 400 for {path}, got {resp.status}: {await resp.text()}"

        # Huge history cursor sequence must return 400 (never 500 SQLite OverflowError).
        overflow_history_cursor = _encode_cursor_payload(
            {"kind": "history", "session": session_key, "sequence": 10**25, "v": 1}
        )
        msg_resp = await client.get(
            f"/api/workspace/sessions/{session_key}/messages?before={overflow_history_cursor}",
            headers=headers,
        )
        assert msg_resp.status == 400, await msg_resp.text()

    # Direct unit test on GatewayTranscriptService event cursor sequence overflow.
    transcripts = website.workspace_api.application.transcripts._transcript
    stream_state = harness["store"].transcript_repository.get_transcript_stream_state()
    overflow_event_cursor = _encode_cursor_payload(
        {"kind": "events", "stream": stream_state.stream_id, "sequence": 10**25, "v": 1}
    )
    with pytest.raises(TranscriptCursorError):
        transcripts.cursor_sequence(overflow_event_cursor)
    with pytest.raises(TranscriptCursorError):
        transcripts._decode_event_cursor(overflow_event_cursor, stream=stream_state)


# ---------------------------------------------------------------------------
# Finding #12: Invalid objectives & tasks params return 400 (never 200 or 409 Pydantic leak)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tasks_and_objectives_invalid_params_return_400_without_pydantic_leak_or_empty_200(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    tok_alpha = harness["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        # 1. BEFORE any thread exists: invalid query params must still return 400, NOT 200!
        for path in (
            "/api/workspace/tasks?view=bogus",
            "/api/workspace/tasks?offset=-1",
            f"/api/workspace/tasks?offset={10**25}",
            "/api/workspace/tasks?limit=0",
            f"/api/workspace/tasks?agent_id={'a' * 245}",
            "/api/workspace/tasks?agent_id=lead%00bad",
        ):
            r = await client.get(path, headers=headers)
            assert r.status == 400, f"Expected 400 for {path} (no thread), got {r.status}: {await r.text()}"
            assert "pydantic" not in (await r.text()).lower()

        # Create a thread so handlers also exercise the non-empty delegation path.
        created = await client.post("/api/workspace/sessions", headers=headers, json={})
        assert created.status in {200, 201}

        # 2. WITH a thread: invalid tasks query params must return 400 (never 409 Pydantic leak).
        for path in (
            "/api/workspace/tasks?view=bogus",
            f"/api/workspace/tasks?agent_id={'a' * 245}",
            "/api/workspace/tasks?agent_id=lead%00bad",
        ):
            r = await client.get(path, headers=headers)
            text = await r.text()
            assert r.status == 400, f"Expected 400 for {path}, got {r.status}: {text}"
            assert "pydantic" not in text.lower()

        # 3. Objective control with oversized/control-char objective_id or non-string fields -> 400.
        valid_digest = "a" * 64
        for url, body in (
            (
                f"/api/workspace/objectives/{'o' * 245}/control",
                {"action": "pause", "expected_record_digest": valid_digest},
            ),
            (
                "/api/workspace/objectives/obj%00bad/control",
                {"action": "pause", "expected_record_digest": valid_digest},
            ),
            (
                "/api/workspace/objectives/obj_alpha_1/control",
                {"action": ["pause"], "expected_record_digest": valid_digest},
            ),
            (
                "/api/workspace/objectives/obj_alpha_1/control",
                {
                    "action": "pause",
                    "expected_record_digest": valid_digest,
                    "session_key": ["k"],
                },
            ),
        ):
            r = await client.post(url, headers=headers, json=body)
            text = await r.text()
            assert r.status == 400, f"Expected 400 for {url} {body}, got {r.status}: {text}"
            assert "pydantic" not in text.lower()

        # 4. Task control with oversized/control-char task_id/agent_id or non-string fields -> 400.
        for body in (
            {
                "action": "cancel",
                "task_id": "t" * 245,
                "inventory_digest": valid_digest,
            },
            {
                "action": "cancel",
                "task_id": "task\x00bad",
                "inventory_digest": valid_digest,
            },
            {
                "action": "purge",
                "agent_id": "a" * 245,
                "inventory_digest": valid_digest,
            },
            {
                "action": "purge",
                "agent_id": ["lead"],
                "inventory_digest": valid_digest,
            },
            {
                "action": ["purge"],
                "inventory_digest": valid_digest,
            },
        ):
            r = await client.post("/api/workspace/tasks/control", headers=headers, json=body)
            text = await r.text()
            assert r.status == 400, f"Expected 400 for {body}, got {r.status}: {text}"
            assert "pydantic" not in text.lower()


# ---------------------------------------------------------------------------
# Finding #13: Inbox decision type validation & hand_on: null preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inbox_decision_rejects_bad_types_and_preserves_null_hand_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    gateway = harness["gateway"]
    tok_alpha = harness["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        bad_payloads = [
            {"choice": "approve", "kept_item_ids": 123},
            {"choice": "approve", "kept_item_ids": "item_1"},
            {"choice": "approve", "kept_item_ids": [123]},
            {"choice": "approve", "keep": "yes"},
            {"choice": "approve", "keep_hours": True},
            {"choice": "approve", "keep_hours": "24"},
            {"choice": "approve", "hand_on": "yes"},
            {"choice": ["approve"]},
            {"choice": "approve", "note": {"nested": True}},
        ]
        for payload in bad_payloads:
            r = await client.post(
                "/api/workspace/inbox/requests/req_alpha_1/decision",
                headers=headers,
                json=payload,
            )
            assert r.status == 400, f"Expected 400 for {payload}, got {r.status}: {await r.text()}"

        # Explicit hand_on: null must pass hand_on=None (not False).
        ok_resp = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            headers=headers,
            json={"choice": "approve", "hand_on": None},
        )
        assert ok_resp.status == 200
        assert gateway.access_inbox.decide_calls[-1]["hand_on"] is None


# ---------------------------------------------------------------------------
# Finding #14: Chat multipart validation, binary non-filename parts, JSON scalars, temp-file cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_multipart_malformed_binary_field_content_type_json_scalars_and_temp_file_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_workspace_http_harness(tmp_path, monkeypatch)
    website = harness["website"]
    gateway = harness["gateway"]
    tok_alpha = harness["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:
        bearer = await _sign_in_bearer(client, tok_alpha.raw_token)
        headers = {"Authorization": f"Bearer {bearer}"}

        created = await client.post("/api/workspace/sessions", headers=headers, json={})
        assert created.status in {200, 201}
        session_key = (await created.json())["session"]["session_key"]

        # 1. Malformed multipart/form-data (missing Content-Disposition name) -> 400, never 500.
        malformed_body = (
            b"--bound123\r\n"
            b"Content-Disposition: form-data\r\n\r\n"
            b"hello\r\n"
            b"--bound123--\r\n"
        )
        r_malformed = await client.post(
            "/api/workspace/chat",
            headers={**headers, "Content-Type": "multipart/form-data; boundary=bound123"},
            data=malformed_body,
        )
        assert r_malformed.status == 400, await r_malformed.text()

        # 2. Non-form-data multipart/* content type -> 415 unsupported_media_type.
        r_mixed = await client.post(
            "/api/workspace/chat",
            headers={**headers, "Content-Type": "multipart/mixed; boundary=bound123"},
            data=b"--bound123--\r\n",
        )
        assert r_mixed.status == 415, await r_mixed.text()

        # 3. Binary non-filename part for message -> 400 (never sends "bytearray(b'...')").
        binary_msg_body = (
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="session_key"\r\n\r\n'
            + session_key.encode("utf-8")
            + b"\r\n"
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="client_request_id"\r\n\r\n'
            b"req-bin-msg-1\r\n"
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="message"\r\n'
            b"Content-Type: application/octet-stream\r\n\r\n"
            b"binary-bytes\r\n"
            b"--bound123--\r\n"
        )
        sent_before = len(gateway.sent_user_messages)
        r_bin = await client.post(
            "/api/workspace/chat",
            headers={**headers, "Content-Type": "multipart/form-data; boundary=bound123"},
            data=binary_msg_body,
        )
        assert r_bin.status == 400, await r_bin.text()
        assert len(gateway.sent_user_messages) == sent_before

        # 4. application/json non-filename part for referenced_conversation_ids -> succeeds 200.
        json_part_body = (
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="session_key"\r\n\r\n'
            + session_key.encode("utf-8")
            + b"\r\n"
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="client_request_id"\r\n\r\n'
            b"req-json-part-1\r\n"
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="message"\r\n\r\n'
            b"hello json part\r\n"
            b"--bound123\r\n"
            b'Content-Disposition: form-data; name="referenced_conversation_ids"\r\n'
            b"Content-Type: application/json\r\n\r\n"
            b"[]\r\n"
            b"--bound123--\r\n"
        )
        r_json_part = await client.post(
            "/api/workspace/chat",
            headers={**headers, "Content-Type": "multipart/form-data; boundary=bound123"},
            data=json_part_body,
        )
        assert r_json_part.status == 200, await r_json_part.text()

        # 5. Non-string JSON scalar fields (e.g. message: ["hi"]) -> 400 bad_request.
        r_list_msg = await client.post(
            "/api/workspace/chat",
            headers=headers,
            json={
                "session_key": session_key,
                "message": ["hi"],
                "client_request_id": "req-list-msg-1",
            },
        )
        assert r_list_msg.status == 400, await r_list_msg.text()

        # 6. Uploaded FileField.file handles are closed even when request is rejected early (e.g. 403 /user).
        tracked_files: list[object] = []
        orig_handle_msg = website.workspace_api.conversation._handle_web_chat_message

        async def inspect_uploads(req: object) -> object:
            post_data = await req.post()  # type: ignore[attr-defined]
            for _, value in post_data.items():
                if hasattr(value, "file") and hasattr(value, "filename"):
                    tracked_files.append(value.file)
            return await orig_handle_msg(req)

        monkeypatch.setattr(
            website.workspace_api.conversation,
            "_handle_web_chat_message",
            inspect_uploads,
        )

        form = FormData()
        form.add_field("session_key", session_key)
        form.add_field("client_request_id", "req-file-close-1")
        form.add_field("message", "/user list")
        form.add_field("file", b"secret-bytes", filename="note.txt", content_type="text/plain")
        r_rejected = await client.post("/api/workspace/chat", headers=headers, data=form)
        assert r_rejected.status in {400, 403}
        assert len(tracked_files) == 1
        assert getattr(tracked_files[0], "closed", False) is True


# ---------------------------------------------------------------------------
# Finding #15: Unclosed quotes in allowed slash commands return clean error (never 500)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_unclosed_quote_in_allowed_slash_command_returns_clean_error_not_stuck_500() -> None:
    controls = SimpleNamespace()
    service = GatewayManagerControlCommandService(controls)  # type: ignore[arg-type]
    actor = GatewayActorContext(
        canonical_user_id="user_alpha",
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
    )

    for bad_command in (
        "/stop 'unclosed",
        "/pause objective 'unclosed",
        "/schedules pause 'unclosed",
    ):
        result = await service.execute(
            ManagerControlCommandRequest(
                command=bad_command,
                current_session_key="website:web-chat:s1",
                actor=actor,
            )
        )
        assert result.session_key == "website:web-chat:s1"
        assert "quotation" in result.text.lower() or "quote" in result.text.lower()
