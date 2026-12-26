"""End-to-end HTTP route tests for Ask conversation saving, Ask history, and locked threads (A1, A4, C01-C12, C32)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
import pytest

from assistant_gateway.application.knowledge_pages import (
    GatewayKnowledgePages,
    GatewayKnowledgeRefused,
)
from assistant_gateway.application.team_commands import TeamServicesNoAnswer
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.control_v1 import KnowledgeReviewFlagPayload
from custom_messages.records.knowledge import KnowledgeActor
from runtime_settings.knowledge import knowledge_settings
from storage.gateway_state_repository import RUN_STATE_RUNNING
from tests.test_gateway_website_app import (
    InternalWebsiteInteractiveApp,
    _UserTokenStatefulFakeGateway,
    _config,
)
from tests.test_team_knowledge import TEAM, Team
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_ROLE_ASSISTANT,
    TRANSCRIPT_ROLE_USER,
    TranscriptAppendRequest,
    TranscriptKnowledgeViewSummary,
)
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from ua_kernel.knowledge.vocabulary import ActorKind
from visual_language.ask_conversation import (
    ASK_CONVERSATION_TAG,
    validate_ask_conversation_front_matter,
)


class _TwoPersonAskGateway(_UserTokenStatefulFakeGateway):
    """Test gateway supporting two signed-in people (alice and bob) and staged upload tracking."""

    def __init__(self, store: GatewayStateStore, *, knowledge: Any) -> None:
        super().__init__(store)
        self.knowledge = knowledge
        self.access_inbox = SimpleNamespace(person=lambda _person_id: None)
        self.sent_messages: list[dict[str, Any]] = []

    def resolve_web_user_token(self, raw_token: str) -> Any:
        users = {
            "token_alice": ("alice", "Alice"),
            "token_bob": ("bob", "Bob"),
        }
        if raw_token not in users:
            return None
        uid, name = users[raw_token]
        return SimpleNamespace(user=SimpleNamespace(canonical_user_id=uid, display_name=name))


def _build_ask_stack(
    tmp_path: Path,
    *,
    knowledge_config: dict[str, Any] | None = None,
    pass_blocked_patterns_to_gateway: bool = True,
    max_body_chars: int | None = None,
    enabled: bool = True,
) -> SimpleNamespace:
    raw_cfg: dict[str, Any] = dict(knowledge_config or {})
    if max_body_chars is not None:
        raw_cfg["limits"] = {**dict(raw_cfg.get("limits") or {}), "max_body_chars": max_body_chars}
    team = Team(tmp_path / "team_kb", knowledge=raw_cfg, enabled=enabled)
    settings = knowledge_settings({**raw_cfg, "enabled": enabled})
    gw_rules = (
        SensitiveContentRules.from_patterns(
            (p.name, p.pattern) for p in settings.sensitive_content.blocked_patterns
        )
        if pass_blocked_patterns_to_gateway
        else SensitiveContentRules()
    )
    gw_limits = KnowledgeWriteLimits(
        max_body_chars=settings.limits.max_body_chars,
        max_title_chars=settings.limits.max_title_chars,
        max_summary_chars=settings.limits.max_summary_chars,
        max_note_chars=settings.limits.max_note_chars,
    )
    # Build GatewayKnowledgePages with the configured limits and rules (matching gateway.py wiring).
    pages = GatewayKnowledgePages(
        team_commands=team.pages._team_commands,
        references=team.pages._references,
        display_name=team.pages._display_name,
        enabled=enabled,
        blobs=team.client_blobs,
        write_limits=gw_limits,
        sensitive_rules=gw_rules,
        team_id=TEAM,
    )
    gw_dir = tmp_path / "gw"
    gw_dir.mkdir(parents=True, exist_ok=True)
    config = _config(gw_dir)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(gw_dir / "gateway.db"))
    gateway = _TwoPersonAskGateway(store, knowledge=pages)
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    return SimpleNamespace(
        app=app,
        store=store,
        gateway=gateway,
        team=team,
        pages=pages,
        config=config,
    )


async def _sign_in(client: TestClient, token: str) -> dict[str, str]:
    resp = await client.post("/api/web-chat/auth", json={"token": token})
    assert resp.status == 200
    csrf = (await resp.json())["permission_csrf_token"]
    return {
        "Origin": str(client.make_url("/")).rstrip("/"),
        "Sec-Fetch-Site": "same-origin",
        "X-UA-Permission-CSRF": csrf,
    }


def _append_msg(
    store: GatewayStateStore,
    *,
    owner: str,
    session_key: str,
    conversation_id: str,
    role: str,
    content: str,
    created_at_utc: str,
    message_type: str = "chat",
    knowledge_view_summary: TranscriptKnowledgeViewSummary | None = None,
    correlation_id: str | None = None,
    reply_to_message_id: str | None = None,
) -> Any:
    msg_id = f"msg_{uuid4().hex[:10]}"
    src_id = f"src_{uuid4().hex[:10]}"
    return store._repository.append_transcript_message(
        TranscriptAppendRequest(
            message_id=msg_id,
            session_key=session_key,
            conversation_id=conversation_id,
            channel_name="website",
            chat_id="web-chat",
            owner_canonical_user_id=owner,
            role=role,
            content=content,
            message_type=message_type,
            message_level="normal",
            source_kind="client_request" if role == TRANSCRIPT_ROLE_USER else "gateway_response",
            source_id=src_id,
            idempotency_key=f"{owner}:{session_key}:{src_id}",
            correlation_id=correlation_id,
            reply_to_message_id=reply_to_message_id,
            knowledge_view_summary=knowledge_view_summary,
            created_at_utc=created_at_utc,
        )
    )


def _browse_saved(stack: Any) -> tuple[list[Any], int]:
    return stack.team.service.browse(
        _alice_actor(), query="", space="personal", tag=ASK_CONVERSATION_TAG, limit=50
    )


def _read_saved(stack: Any, page_ref: str) -> Any:
    return stack.team.service.read(_alice_actor(), page_ref).page


def _alice_actor() -> KnowledgeActor:
    return KnowledgeActor(team_id=TEAM, kind=ActorKind.PERSON, actor_id="alice", work_person_id="alice")


@pytest.mark.asyncio
async def test_new_ask_conversation_owner_only_csrf_non_ask_and_empty_thread(tmp_path: Path) -> None:
    stack = _build_ask_stack(tmp_path)
    # Create an ordinary non-Ask Web Chat thread for Alice.
    ordinary = stack.store.create_session(
        session_key="website:web-chat:alice-normal",
        conversation_id="conv_alice_normal",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        owner_canonical_user_id="alice",
        session_alias="General chat",
    )

    async with TestClient(TestServer(stack.app.build_app())) as alice_client, TestClient(
        TestServer(stack.app.build_app())
    ) as bob_client:
        # Unauthenticated refused.
        unauth = await alice_client.post("/api/web-chat/knowledge/ask-thread/new", json={})
        assert unauth.status == 401

        alice_hdrs = await _sign_in(alice_client, "token_alice")
        bob_hdrs = await _sign_in(bob_client, "token_bob")

        # Missing CSRF header refused.
        no_csrf = await alice_client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={},
            headers={"Origin": alice_hdrs["Origin"], "Sec-Fetch-Site": "same-origin"},
        )
        assert no_csrf.status == 403

        # Wrong Origin refused.
        bad_origin = await alice_client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={},
            headers={**alice_hdrs, "Origin": "https://evil.example"},
        )
        assert bad_origin.status == 403

        # Pressing New conversation with no Ask thread yet ensures a fresh one without saving.
        first = await alice_client.post(
            "/api/web-chat/knowledge/ask-thread/new", headers=alice_hdrs
        )
        assert first.status == 200
        first_body = await first.json()
        assert first_body["saved"] is False
        assert first_body["saved_page"] is None
        alice_ask_key = first_body["session"]["session_key"]
        alice_ask_conv = first_body["session"]["conversation_id"]

        # Bob cannot save Alice's Ask thread (404 owner isolation).
        bob_attack = await bob_client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": alice_ask_key},
            headers=bob_hdrs,
        )
        assert bob_attack.status == 404

        # Ordinary non-Ask Web Chat thread cannot be saved via this route (400).
        non_ask = await alice_client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ordinary.session_key},
            headers=alice_hdrs,
        )
        assert non_ask.status == 400

        # Empty Ask thread is not saved and stays unlocked.
        empty_press = await alice_client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": alice_ask_key},
            headers=alice_hdrs,
        )
        assert empty_press.status == 200
        empty_body = await empty_press.json()
        assert empty_body["saved"] is False
        assert empty_body["session"]["session_key"] == alice_ask_key

        # Slash-command-only Ask thread has no ordinary messages -> still not saved.
        _append_msg(
            stack.store,
            owner="alice",
            session_key=alice_ask_key,
            conversation_id=alice_ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="/help",
            created_at_utc="2026-12-18T08:00:00Z",
        )
        slash_press = await alice_client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": alice_ask_key},
            headers=alice_hdrs,
        )
        assert slash_press.status == 200
        assert (await slash_press.json())["saved"] is False
        assert stack.store.get_session(alice_ask_key).saved_knowledge_page is None
        hits, total = _browse_saved(stack)
        assert total == 0 and hits == []


@pytest.mark.asyncio
async def test_new_ask_conversation_saves_locks_starts_fresh_moves_schedules_and_enforces_locked_guards(
    tmp_path: Path,
) -> None:
    stack = _build_ask_stack(tmp_path)
    ordinary = stack.store.create_session(
        session_key="website:web-chat:alice-ordinary",
        conversation_id="conv_alice_ordinary",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        owner_canonical_user_id="alice",
        session_alias="Ordinary thread",
    )

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ensure_resp = await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)
        assert ensure_resp.status == 201
        ask_session = (await ensure_resp.json())["session"]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]

        # Add an ordinary exchange with a stored knowledge_view_summary and a scheduled target on this thread.
        u1 = _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="How do we roll back a canary?",
            created_at_utc="2026-12-18T09:00:00Z",
            knowledge_view_summary=TranscriptKnowledgeViewSummary(
                page="team/release-guide",
                revision=4,
                title="Release Guide",
                section_heading="Rollback",
                section_slug="rollback",
            ),
            correlation_id="corr_1",
        )
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Follow [Rollback](#rollback) in the guide.",
            created_at_utc="2026-12-18T09:01:00Z",
            correlation_id="corr_1",
            reply_to_message_id=u1.message_id,
        )
        stack.store.upsert_scheduled_target(
            scheduled_job_id="sched_ask_1",
            session_key=ask_key,
            conversation_id="conv_sched_ask_1",
            owner_canonical_user_id="alice",
        )

        # Save, lock, and start fresh.
        new_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert new_resp.status == 200
        body = await new_resp.json()
        assert body["saved"] is True
        assert body["already_saved"] is False
        assert body["previous_session_key"] == ask_key
        assert body["message_count"] == 2
        assert body["part_count"] == 1
        saved_page = body["saved_page"]
        saved_slug = body["saved_page_slug"]
        saved_url = body["saved_page_url"]
        assert saved_page == f"personal/{saved_slug}"
        assert saved_url == f"/knowledge?space=personal&page={saved_slug}"
        fresh_key = body["session"]["session_key"]
        assert fresh_key != ask_key

        # Verify saved page content and metadata in KnowledgeService.
        stored_page = _read_saved(stack, saved_page)
        meta = validate_ask_conversation_front_matter(stored_page.body)
        assert meta.message_count == 2
        assert meta.last_page is not None
        assert meta.last_page.link == "[[team/release-guide]]"
        assert meta.last_page.revision == 4
        assert "/knowledge?space=team&page=release-guide#rollback" in stored_page.body

        # Verify locked session + migrated scheduled target.
        locked_rec = stack.store.get_session(ask_key)
        assert locked_rec is not None
        assert locked_rec.status == "archived"
        assert locked_rec.saved_knowledge_page == saved_page
        sched = stack.store.get_scheduled_target("sched_ask_1")
        assert sched is not None and sched.session_key == fresh_key

        # A4 + C12: sending plain text, slash command, or attachment upload to locked thread -> 409 thread_saved.
        send_resp = await client.post(
            "/api/web-chat/chat",
            json={
                "session_key": ask_key,
                "message": "Can I keep talking?",
                "client_request_id": "req_locked_1",
            },
        )
        assert send_resp.status == 409
        send_body = await send_resp.json()
        assert send_body["code"] == "thread_saved"
        assert send_body["saved_knowledge_page"] == saved_page
        assert send_body["saved_knowledge_url"] == saved_url

        slash_resp = await client.post(
            "/api/web-chat/chat",
            json={
                "session_key": ask_key,
                "message": "/help",
                "client_request_id": "req_locked_slash",
            },
        )
        assert slash_resp.status == 409
        assert (await slash_resp.json())["code"] == "thread_saved"

        # Upload on a locked thread is refused BEFORE storing any attachment bytes (C04).
        form = FormData()
        form.add_field("session_key", ask_key)
        form.add_field("client_request_id", "req_locked_upload")
        form.add_field("message", "File on locked thread")
        form.add_field(
            "attachments",
            b"secret upload bytes",
            filename="notes.txt",
            content_type="text/plain",
        )
        upload_resp = await client.post("/api/web-chat/chat", data=form)
        assert upload_resp.status == 409
        assert (await upload_resp.json())["code"] == "thread_saved"
        assert not list((tmp_path / "gw").rglob("*notes.txt*"))

        # Locked thread refuses rename, placement (pin/restore), parallel toggle, and archive (all 409).
        rename_resp = await client.patch(
            f"/api/web-chat/sessions/{ask_key}",
            json={"session_alias": "Renamed locked"},
        )
        assert rename_resp.status == 409
        assert (await rename_resp.json())["code"] == "thread_saved"

        pin_resp = await client.patch(
            f"/api/web-chat/sessions/{ask_key}",
            json={"thread_action": "pin"},
        )
        assert pin_resp.status == 409
        assert (await pin_resp.json())["code"] == "thread_saved"

        parallel_resp = await client.patch(
            f"/api/web-chat/sessions/{ask_key}",
            json={"parallel_thread": False, "conversation_id": ask_conv},
        )
        assert parallel_resp.status == 409
        assert (await parallel_resp.json())["code"] == "thread_saved"

        archive_resp = await client.post(f"/api/web-chat/sessions/{ask_key}/archive")
        assert archive_resp.status == 409
        assert (await archive_resp.json())["code"] == "thread_saved"

        # GET /api/web-chat/sessions shows locked thread in archived_sessions with link, NOT in active sessions.
        sessions_resp = await client.get("/api/web-chat/sessions")
        assert sessions_resp.status == 200
        sessions_body = await sessions_resp.json()
        active_keys = {item["session_key"] for item in sessions_body["sessions"]}
        assert fresh_key in active_keys
        assert ordinary.session_key in active_keys
        assert ask_key not in active_keys
        archived = sessions_body["archived_sessions"]
        assert len(archived) == 1
        assert archived[0]["session_key"] == ask_key
        assert archived[0]["saved_knowledge_page"] == saved_page
        assert archived[0]["saved_knowledge_url"] == saved_url
        assert archived[0]["read_only"] is True

        # GET /api/web-chat/events reports saved_ask_sessions and matching threads_revision (C12).
        events_resp = await client.get("/api/web-chat/events")
        assert events_resp.status == 200
        events_body = await events_resp.json()
        assert events_body["threads_revision"] == sessions_body["threads_revision"]
        assert events_body["saved_ask_sessions"] == [
            {
                "schema_version": 1,
                "session_key": ask_key,
                "saved_knowledge_page": saved_page,
                "saved_knowledge_url": saved_url,
            }
        ]

        # Owner can still read messages of the locked thread and sees saved_knowledge_page + url.
        msgs_resp = await client.get(f"/api/web-chat/sessions/{ask_key}/messages")
        assert msgs_resp.status == 200
        msgs_body = await msgs_resp.json()
        assert msgs_body["saved_knowledge_page"] == saved_page
        assert msgs_body["saved_knowledge_url"] == saved_url
        assert len(msgs_body["messages"]) == 2

        # Ordinary Web Chat thread is completely unaffected.
        ord_rename = await client.patch(
            f"/api/web-chat/sessions/{ordinary.session_key}",
            json={"session_alias": "Still editable"},
        )
        assert ord_rename.status == 200
        ord_pin = await client.patch(
            f"/api/web-chat/sessions/{ordinary.session_key}",
            json={"thread_action": "pin"},
        )
        assert ord_pin.status == 200
        ord_archive = await client.post(f"/api/web-chat/sessions/{ordinary.session_key}/archive")
        assert ord_archive.status == 200


@pytest.mark.asyncio
async def test_new_ask_conversation_refuses_busy_thread_and_handles_save_failure_and_retry_without_duplicates(
    tmp_path: Path,
) -> None:
    stack = _build_ask_stack(tmp_path)

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="First question about backups.",
            created_at_utc="2026-12-18T10:00:00Z",
        )

        # 1. Running request -> 409 request_open, nothing saved, thread unlocked.
        stack.store._repository.record_request(
            correlation_id="corr_busy",
            session_key=ask_key,
            request_kind="interactive",
            request_text="Running question",
            conversation_id=ask_conv,
            followup_to_task_id=None,
            active_task_id="task_busy",
            run_state=RUN_STATE_RUNNING,
        )
        busy_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert busy_resp.status == 409
        assert (await busy_resp.json())["error"]["code"] == "request_open"
        assert stack.store.get_session(ask_key).saved_knowledge_page is None
        assert _browse_saved(stack)[1] == 0
        stack.store._repository.finish_request("corr_busy")

        # 2. Pending delivery -> 409 delivery_pending, nothing saved, thread unlocked.
        delivery_id = stack.store._repository.add_deferred_delivery(
            session_key=ask_key,
            origin_kind="scheduled",
            payload={"message": "In-flight reply"},
            rendered_text="In-flight reply",
            available_after="2026-12-18T10:05:00+00:00",
            correlation_id="corr_busy",
            owner_canonical_user_id="alice",
        )
        deliv_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert deliv_resp.status == 409
        assert (await deliv_resp.json())["error"]["code"] == "delivery_pending"
        assert stack.store.get_session(ask_key).saved_knowledge_page is None
        stack.store._repository.mark_delivery_delivered(delivery_id)

        # 3. Save failure (team services timeout) leaves thread unlocked and usable.
        original_run = stack.pages.run

        async def _fail_once(context: Any, payload: Any) -> Any:
            raise TeamServicesNoAnswer("The team services did not answer in time.")

        stack.pages.run = _fail_once  # type: ignore[method-assign]
        fail_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert fail_resp.status == 503
        assert stack.store.get_session(ask_key).saved_knowledge_page is None
        stack.pages.run = original_run  # type: ignore[method-assign]

        # 4. Partial-failure retry (C02): simulate save succeeding then a request starting before lock;
        # person adds one more message to the still-unlocked thread, then retries -> replaces at revision 2 with 0 duplicates.
        injected_race = False

        async def _inject_running_request_after_save(context: Any, payload: Any) -> Any:
            nonlocal injected_race
            result = await original_run(context, payload)
            if not injected_race:
                injected_race = True
                stack.store._repository.record_request(
                    correlation_id="corr_race_lock",
                    session_key=ask_key,
                    request_kind="interactive",
                    request_text="Race question",
                    conversation_id=ask_conv,
                    followup_to_task_id=None,
                    active_task_id="task_race_lock",
                    run_state=RUN_STATE_RUNNING,
                )
            return result

        stack.pages.run = _inject_running_request_after_save  # type: ignore[method-assign]
        race_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        stack.pages.run = original_run  # type: ignore[method-assign]
        assert race_resp.status == 409
        race_body = await race_resp.json()
        assert race_body["error"]["code"] == "request_open"
        # F7: refusal tells the person that a saved copy was kept and will be updated on retry.
        assert "saved copy" in race_body["error"]["message"].lower()
        assert stack.store.get_session(ask_key).saved_knowledge_page is None
        hits_after_first, total_after_first = _browse_saved(stack)
        assert total_after_first == 1
        first_slug = hits_after_first[0].page.slug
        assert hits_after_first[0].page.revision == 1

        # Finish the racing request and add a new message before retrying.
        stack.store._repository.finish_request("corr_race_lock")
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Second message added before retry.",
            created_at_utc="2026-12-18T10:02:00Z",
        )
        retry_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert retry_resp.status == 200
        retry_body = await retry_resp.json()
        assert retry_body["saved_page_slug"] == first_slug
        hits_final, total_final = _browse_saved(stack)
        assert total_final == 1
        assert hits_final[0].page.slug == first_slug
        assert hits_final[0].page.revision == 2
        assert "Second message added before retry." in hits_final[0].page.body


@pytest.mark.asyncio
async def test_new_ask_conversation_concurrency_ask_thread_race_crash_window_and_twelve_consecutive_presses(
    tmp_path: Path,
) -> None:
    stack = _build_ask_stack(tmp_path)

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Concurrent press test question.",
            created_at_utc="2026-12-18T11:00:00Z",
        )

        # Gate inside knowledge.run so two concurrent /new presses AND a concurrent POST /ask-thread overlap.
        save_entered = asyncio.Event()
        release_save = asyncio.Event()
        original_run = stack.pages.run
        save_calls = 0

        async def _gated_run(context: Any, payload: Any) -> Any:
            nonlocal save_calls
            save_calls += 1
            save_entered.set()
            await release_save.wait()
            return await original_run(context, payload)

        stack.pages.run = _gated_run  # type: ignore[method-assign]
        t1 = asyncio.create_task(
            client.post(
                "/api/web-chat/knowledge/ask-thread/new",
                json={"session_key": ask_key},
                headers=hdrs,
            )
        )
        await save_entered.wait()
        t2 = asyncio.create_task(
            client.post(
                "/api/web-chat/knowledge/ask-thread/new",
                json={"session_key": ask_key},
                headers=hdrs,
            )
        )
        t3 = asyncio.create_task(client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs))
        await asyncio.sleep(0.05)
        release_save.set()
        r1, r2, r3 = await asyncio.gather(t1, t2, t3)
        stack.pages.run = original_run  # type: ignore[method-assign]

        assert (r1.status, r2.status) == (200, 200)
        assert r3.status in (200, 201)
        b1, b2, b3 = await r1.json(), await r2.json(), await r3.json()
        assert save_calls == 1
        assert b1["saved"] is True and b1["already_saved"] is False
        assert b2["saved"] is True and b2["already_saved"] is True
        assert b1["saved_page"] == b2["saved_page"]
        assert b1["session"]["session_key"] == b2["session"]["session_key"] == b3["session"]["session_key"]
        assert _browse_saved(stack)[1] == 1

        # Crash window (C01): lock the active Ask thread directly in the store without creating a fresh one,
        # then call POST /api/web-chat/knowledge/ask-thread -> allocates a new unlocked Ask thread.
        current_key = b1["session"]["session_key"]
        lock_only = stack.store.lock_saved_ask_session(
            current_key,
            saved_knowledge_page=b1["saved_page"],
            expected_last_session_sequence=0,
        )
        assert lock_only.outcome.value == "locked"
        recover_resp = await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)
        assert recover_resp.status == 201
        recovered_key = (await recover_resp.json())["session"]["session_key"]
        assert recovered_key != current_key
        assert stack.store.get_session(current_key).saved_knowledge_page == b1["saved_page"]
        assert stack.store.get_session(recovered_key).saved_knowledge_page is None

        # 12 consecutive New conversation presses in a row (past the 10 fixed alias candidates, C01).
        active_key = recovered_key
        active_conv = stack.store.get_session(active_key).conversation_id
        saved_slugs: set[str] = {b1["saved_page_slug"]}
        base_dt = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
        for idx in range(12):
            _append_msg(
                stack.store,
                owner="alice",
                session_key=active_key,
                conversation_id=active_conv,
                role=TRANSCRIPT_ROLE_USER,
                content=f"Consecutive conversation {idx + 1}",
                created_at_utc=(base_dt + timedelta(minutes=idx)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            resp = await client.post(
                "/api/web-chat/knowledge/ask-thread/new",
                json={"session_key": active_key},
                headers=hdrs,
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["saved"] is True
            saved_slugs.add(data["saved_page_slug"])
            next_key = data["session"]["session_key"]
            assert next_key != active_key
            active_key = next_key
            active_conv = data["session"]["conversation_id"]
        assert len(saved_slugs) == 13


@pytest.mark.asyncio
async def test_new_ask_conversation_sequence_advanced_during_save_rebuilds_and_locks(
    tmp_path: Path,
) -> None:
    stack = _build_ask_stack(tmp_path)

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Initial question.",
            created_at_utc="2026-12-18T13:00:00Z",
        )

        # Inject a new message into the transcript right after the first save completes (before lock).
        original_run = stack.pages.run
        injected = False

        async def _append_during_first_save(context: Any, payload: Any) -> Any:
            nonlocal injected
            result = await original_run(context, payload)
            if not injected:
                injected = True
                _append_msg(
                    stack.store,
                    owner="alice",
                    session_key=ask_key,
                    conversation_id=ask_conv,
                    role=TRANSCRIPT_ROLE_ASSISTANT,
                    content="Late message committed during save!",
                    created_at_utc="2026-12-18T13:01:00Z",
                )
            return result

        stack.pages.run = _append_during_first_save  # type: ignore[method-assign]
        resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        stack.pages.run = original_run  # type: ignore[method-assign]
        assert resp.status == 200
        body = await resp.json()
        assert body["saved"] is True
        assert body["message_count"] == 2
        saved = _read_saved(stack, body["saved_page"])
        assert saved.revision == 2
        assert "Late message committed during save!" in saved.body
        assert stack.store.get_session(ask_key).saved_knowledge_page == body["saved_page"]


@pytest.mark.asyncio
async def test_new_ask_conversation_sensitive_content_blocked_patterns_multi_retry_and_metadata_fallback(
    tmp_path: Path,
) -> None:
    # --- Case (c): configured blocked_patterns passed to builder redacts up front in one shot ---
    stack_configured = _build_ask_stack(
        tmp_path / "configured",
        knowledge_config={
            "sensitive_content": {
                "blocked_patterns": [{"name": "codename", "pattern": r"FALCON-\d+"}]
            }
        },
        pass_blocked_patterns_to_gateway=True,
    )
    async with TestClient(TestServer(stack_configured.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        for i in range(7):
            _append_msg(
                stack_configured.store,
                owner="alice",
                session_key=ask_key,
                conversation_id=ask_conv,
                role=TRANSCRIPT_ROLE_USER if i % 2 == 0 else TRANSCRIPT_ROLE_ASSISTANT,
                content=f"Note {i + 1} mentions FALCON-{100 + i}.",
                created_at_utc=f"2026-12-18T14:0{i}:00Z",
            )
        save_calls = 0
        orig_run = stack_configured.pages.run

        async def _count_run(ctx: Any, payload: Any) -> Any:
            nonlocal save_calls
            save_calls += 1
            return await orig_run(ctx, payload)

        stack_configured.pages.run = _count_run  # type: ignore[method-assign]
        resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert resp.status == 200
        body = await resp.json()
        assert save_calls == 1
        assert body["redacted_count"] == 7
        page = _read_saved(stack_configured, body["saved_page"])
        assert "FALCON-" not in page.body and "FALCON-" not in page.title

    # --- Case (a): C32 probe — 7 messages matching a server-only pattern with 5-finding cap ---
    stack_a = _build_ask_stack(
        tmp_path / "probe_a",
        knowledge_config={
            "sensitive_content": {
                "blocked_patterns": [{"name": "codename", "pattern": r"FALCON-\d+"}]
            }
        },
        pass_blocked_patterns_to_gateway=False,
    )
    async with TestClient(TestServer(stack_a.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        for i in range(7):
            _append_msg(
                stack_a.store,
                owner="alice",
                session_key=ask_key,
                conversation_id=ask_conv,
                role=TRANSCRIPT_ROLE_USER if i % 2 == 0 else TRANSCRIPT_ROLE_ASSISTANT,
                content=f"Message {i + 1} contains FALCON-{200 + i} for review.",
                created_at_utc=f"2026-12-18T15:0{i}:00Z",
            )
        # Simulate a 5-finding cap (title takes 1 slot, leaving 4 body messages on attempt 1, then 3 on attempt 2).
        orig_run_a = stack_a.pages.run
        attempts_a = 0

        async def _capped_run(ctx: Any, payload: Any) -> Any:
            nonlocal attempts_a
            attempts_a += 1
            try:
                return await orig_run_a(ctx, payload)
            except GatewayKnowledgeRefused as refused:
                if refused.code == "sensitive_content":
                    raise GatewayKnowledgeRefused(
                        refused.code,
                        refused.message,
                        review_flags=refused.review_flags[:5],
                    ) from refused
                raise

        stack_a.pages.run = _capped_run  # type: ignore[method-assign]
        resp_a = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert resp_a.status == 200
        body_a = await resp_a.json()
        assert attempts_a == 3
        assert body_a["redacted_count"] == 7
        page_a = _read_saved(stack_a, body_a["saved_page"])
        assert "FALCON-" not in page_a.body and "FALCON-" not in page_a.title
        assert stack_a.store.get_session(ask_key).saved_knowledge_page == body_a["saved_page"]

    # --- Case (b): C32 probe — match ONLY in metadata (viewed page title) triggers fixed-metadata rebuild ---
    stack_b = _build_ask_stack(
        tmp_path / "probe_b",
        knowledge_config={
            "sensitive_content": {
                "blocked_patterns": [{"name": "codename", "pattern": r"FALCON-\d+"}]
            }
        },
        pass_blocked_patterns_to_gateway=False,
    )
    async with TestClient(TestServer(stack_b.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        _append_msg(
            stack_b.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Please summarize the rollout checklist.",
            created_at_utc="2026-12-18T16:00:00Z",
            knowledge_view_summary=TranscriptKnowledgeViewSummary(
                page="team/rollout-checklist",
                revision=3,
                title="Project FALCON-999 Rollout",
            ),
        )
        _append_msg(
            stack_b.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Created proposal [FALCON-999 update](kb_contrib_abc1234) on [[team/rollout-checklist]].",
            created_at_utc="2026-12-18T16:01:00Z",
        )
        resp_b = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert resp_b.status == 200
        body_b = await resp_b.json()
        page_b = _read_saved(stack_b, body_b["saved_page"])
        meta_b = validate_ask_conversation_front_matter(page_b.body)
        assert "FALCON-999" not in page_b.body
        assert "FALCON-999" not in page_b.summary
        assert meta_b.last_page is not None
        assert meta_b.last_page.link == "[[team/rollout-checklist]]"
        assert meta_b.last_page.title == "Knowledge page"
        assert meta_b.thread_name == "Ask conversation"
        assert "[[team/rollout-checklist]]" in meta_b.pages

    # --- Unrecoverable refusal stops with reason_code, plain message, and leaves thread unlocked ---
    stack_unrec = _build_ask_stack(tmp_path / "unrecoverable")
    async with TestClient(TestServer(stack_unrec.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        _append_msg(
            stack_unrec.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Ordinary text.",
            created_at_utc="2026-12-18T17:00:00Z",
        )

        async def _always_sensitive(ctx: Any, payload: Any) -> Any:
            raise GatewayKnowledgeRefused(
                "sensitive_content",
                "Blocked pattern matched slug.",
                review_flags=(
                    KnowledgeReviewFlagPayload(kind="custom:slug", label="blocked", field="", line=1, column=1),
                ),
            )

        stack_unrec.pages.run = _always_sensitive  # type: ignore[method-assign]
        resp_u = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert resp_u.status == 422
        body_u = await resp_u.json()
        assert body_u["error"]["code"] == "sensitive_content"
        assert body_u["reason_code"] == "sensitive_content_unrecoverable"
        assert "Nothing was locked" in body_u["error"]["message"]
        assert stack_unrec.store.get_session(ask_key).saved_knowledge_page is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_key", "expected_thread_id"),
    [
        ("session_seed_107559", "ask_a8a4142817261585"),
        ("session_seed_241126", "ask_2436258448294987"),
    ],
    ids=["hex_bounded_card_thread_id", "all_digit_card_thread_id"],
)
async def test_new_ask_conversation_does_not_fail_sensitive_content_on_generated_card_like_thread_ids(
    tmp_path: Path,
    session_key: str,
    expected_thread_id: str,
) -> None:
    from ua_kernel.gateway_domain.transcript import (
        TRANSCRIPT_CHANNEL_WEBSITE,
        TRANSCRIPT_CHAT_WEB,
    )

    stack = _build_ask_stack(tmp_path / expected_thread_id)
    conv_id = "conversation_id_a1b2c3d4e5f6"
    stack.store.create_session(
        session_key=session_key,
        conversation_id=conv_id,
        manager_agent_id="lead_1",
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=TRANSCRIPT_CHAT_WEB,
        owner_canonical_user_id="alice",
        session_alias="Ask · Knowledge",
    )
    _append_msg(
        stack.store,
        owner="alice",
        session_key=session_key,
        conversation_id=conv_id,
        role=TRANSCRIPT_ROLE_USER,
        content="What is our deployment checklist?",
        created_at_utc="2026-12-18T18:00:00Z",
    )
    _append_msg(
        stack.store,
        owner="alice",
        session_key=session_key,
        conversation_id=conv_id,
        role=TRANSCRIPT_ROLE_ASSISTANT,
        content="Check the staging smoke tests before rollout.",
        created_at_utc="2026-12-18T18:01:00Z",
    )

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": session_key},
            headers=hdrs,
        )
        assert resp.status == 200, await resp.text()
        body = await resp.json()
        assert body["saved"] is True
        saved_page = _read_saved(stack, body["saved_page"])
        meta = validate_ask_conversation_front_matter(saved_page.body)
        assert meta.thread_id == expected_thread_id
        assert "Check the staging smoke tests before rollout." in saved_page.body


@pytest.mark.asyncio
async def test_ask_history_returns_newest_25_conversations_not_parts(tmp_path: Path) -> None:
    # Low max_body_chars forces a 3-part conversation while a short conversation stays 1-part (C09).
    stack = _build_ask_stack(tmp_path, max_body_chars=1_000)

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        active_key = ask_session["session_key"]
        active_conv = ask_session["conversation_id"]

        # 1. Multi-part conversation (3+ parts).
        for i in range(6):
            _append_msg(
                stack.store,
                owner="alice",
                session_key=active_key,
                conversation_id=active_conv,
                role=TRANSCRIPT_ROLE_USER if i % 2 == 0 else TRANSCRIPT_ROLE_ASSISTANT,
                content=f"Multipart turn {i + 1}: " + ("alpha beta gamma delta " * 14),
                created_at_utc=f"2026-12-18T01:0{i}:00Z",
            )
        r_multi = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": active_key},
            headers=hdrs,
        )
        assert r_multi.status == 200
        multi_body = await r_multi.json()
        assert multi_body["part_count"] >= 3
        active_key = multi_body["session"]["session_key"]
        active_conv = multi_body["session"]["conversation_id"]

        # 2. Single-part conversation.
        _append_msg(
            stack.store,
            owner="alice",
            session_key=active_key,
            conversation_id=active_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Short single-part question",
            created_at_utc="2026-12-18T02:00:00Z",
        )
        r_single = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": active_key},
            headers=hdrs,
        )
        assert r_single.status == 200
        single_body = await r_single.json()
        assert single_body["part_count"] == 1
        active_key = single_body["session"]["session_key"]
        active_conv = single_body["session"]["conversation_id"]

        # History lists 2 conversations (not 4+ parts!).
        hist_2 = await client.get("/api/web-chat/knowledge/ask-history")
        assert hist_2.status == 200
        hist_2_body = await hist_2.json()
        assert hist_2_body["total"] == 2
        assert len(hist_2_body["items"]) == 2
        by_slug = {item["page"]: item for item in hist_2_body["items"]}
        assert multi_body["saved_page_slug"] in by_slug
        assert single_body["saved_page_slug"] in by_slug
        assert by_slug[multi_body["saved_page_slug"]]["part"] == 1
        assert by_slug[multi_body["saved_page_slug"]]["part_count"] == multi_body["part_count"]
        assert by_slug[multi_body["saved_page_slug"]]["message_count"] == 6
        assert by_slug[single_body["saved_page_slug"]]["message_count"] == 1
        # F9: stored message timestamps flow through into started_at/ended_at and newest-first order.
        assert by_slug[multi_body["saved_page_slug"]]["started_at"].startswith("2026-12-18T01:00:00")
        assert by_slug[multi_body["saved_page_slug"]]["ended_at"].startswith("2026-12-18T01:05:00")
        assert by_slug[single_body["saved_page_slug"]]["started_at"].startswith("2026-12-18T02:00:00")
        assert by_slug[single_body["saved_page_slug"]]["ended_at"].startswith("2026-12-18T02:00:00")
        assert [item["page"] for item in hist_2_body["items"]] == [
            single_body["saved_page_slug"],
            multi_body["saved_page_slug"],
        ]

        # 3. Add 25 more conversations (27 total) -> History returns at most 25, newest first by ended_at.
        base_dt = datetime(2026, 12, 18, 3, 0, tzinfo=timezone.utc)
        saved_slugs: list[str] = []
        for idx in range(25):
            _append_msg(
                stack.store,
                owner="alice",
                session_key=active_key,
                conversation_id=active_conv,
                role=TRANSCRIPT_ROLE_USER,
                content=f"Conversation number {idx + 3}",
                created_at_utc=(base_dt + timedelta(minutes=idx)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            r_next = await client.post(
                "/api/web-chat/knowledge/ask-thread/new",
                json={"session_key": active_key},
                headers=hdrs,
            )
            assert r_next.status == 200
            next_body = await r_next.json()
            saved_slugs.append(next_body["saved_page_slug"])
            active_key = next_body["session"]["session_key"]
            active_conv = next_body["session"]["conversation_id"]

        hist_25 = await client.get("/api/web-chat/knowledge/ask-history")
        assert hist_25.status == 200
        hist_25_body = await hist_25.json()
        assert hist_25_body["total"] == 27
        assert len(hist_25_body["items"]) == 25
        assert [item["page"] for item in hist_25_body["items"]] == list(reversed(saved_slugs))
        assert hist_25_body["items"][0]["ended_at"].startswith("2026-12-18T03:24:00")
        assert hist_25_body["items"][-1]["ended_at"].startswith("2026-12-18T03:00:00")


@pytest.mark.asyncio
async def test_deferred_delivery_refusal_explains_quiet_hours_and_earliest_release_time(
    tmp_path: Path,
) -> None:
    """C33: pending quiet-hours deliveries explain what is waiting and when quiet hours end."""

    stack = _build_ask_stack(tmp_path)
    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        r_ask = await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)
        assert r_ask.status == 201
        ask_session = (await r_ask.json())["session"]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]

        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Remind me about tomorrow's release checklist.",
            created_at_utc="2026-12-17T23:30:00Z",
        )
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Scheduled your release checklist reminder.",
            created_at_utc="2026-12-17T23:30:05Z",
        )

        # Two deferred deliveries held for quiet hours: refusal reports the earliest available_after.
        later_id = stack.store.add_deferred_delivery(
            session_key=ask_key,
            origin_kind="scheduled",
            payload={"message": "Later reminder"},
            rendered_text="Later reminder",
            available_after="2026-12-18T08:30:00+00:00",
            correlation_id="corr_deferred_later",
            owner_canonical_user_id="alice",
        )
        earlier_id = stack.store.add_deferred_delivery(
            session_key=ask_key,
            origin_kind="scheduled",
            payload={"message": "Morning checklist"},
            rendered_text="Morning checklist",
            available_after="2026-12-18T07:00:00+00:00",
            correlation_id="corr_deferred_earlier",
            owner_canonical_user_id="alice",
        )

        refused = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert refused.status == 409
        body = await refused.json()
        assert body["status"] == "refused"
        assert body["error"]["code"] == "delivery_pending"
        assert body["reason_code"] == "delivery_pending"
        assert body["available_after"] == "2026-12-18T07:00:00+00:00"
        assert "quiet hours" in body["error"]["message"].lower()
        assert "2026-12-18 07:00 UTC" in body["error"]["message"]
        # Thread remains unlocked and usable.
        stored_session = stack.store.get_session(ask_key)
        assert stored_session is not None
        assert stored_session.saved_knowledge_page is None

        # Once the held deliveries arrive, starting a new conversation succeeds cleanly.
        stack.store.mark_delivery_delivered(earlier_id)
        stack.store.mark_delivery_delivered(later_id)
        ok = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert ok.status == 200
        ok_body = await ok.json()
        assert ok_body["saved"] is True
        assert ok_body["previous_session_key"] == ask_key


@pytest.mark.asyncio
async def test_archive_and_restore_saved_ask_page_through_real_gateway_route(
    tmp_path: Path,
) -> None:
    """Archiving and restoring a saved Ask page through the real gateway /archive and /save routes keeps body verbatim and read-only (C05, C34)."""

    stack = _build_ask_stack(tmp_path)
    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_resp = await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)
        assert ask_resp.status == 201
        ask_session = (await ask_resp.json())["session"]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]

        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="How do we archive and restore saved conversations?",
            created_at_utc="2026-12-18T02:00:00Z",
        )
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Archive hides it; Restore returns it unchanged and read-only.",
            created_at_utc="2026-12-18T02:00:05Z",
        )

        saved_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={"session_key": ask_key},
            headers=hdrs,
        )
        assert saved_resp.status == 200
        saved_body = await saved_resp.json()
        slug = saved_body["saved_page_slug"]
        fresh_key = saved_body["session"]["session_key"]

        read_resp = await client.get(
            f"/api/web-chat/knowledge/pages/personal/{slug}",
            params={"session_key": fresh_key},
        )
        assert read_resp.status == 200
        original = (await read_resp.json())["page"]
        assert original["status"] == "active"

        archive_resp = await client.post(
            f"/api/web-chat/knowledge/pages/personal/{slug}/archive",
            json={"session_key": fresh_key, "base_revision": original["revision"]},
            headers=hdrs,
        )
        assert archive_resp.status == 200
        archived = (await archive_resp.json())["page"]
        assert archived["status"] == "archived"

        restore_resp = await client.post(
            f"/api/web-chat/knowledge/pages/personal/{slug}/save",
            json={
                "session_key": fresh_key,
                "title": archived["title"],
                "summary": archived["summary"],
                "tags": archived["tags"],
                "body": archived["body"],
                "base_revision": archived["revision"],
            },
            headers=hdrs,
        )
        assert restore_resp.status == 200
        restored = (await restore_resp.json())["page"]
        assert restored["status"] == "active"
        assert restored["body"] == original["body"]
        assert restored["tags"] == original["tags"]
        assert restored["title"] == original["title"]

        # Editing the restored saved Ask page through /save is still refused.
        edit_resp = await client.post(
            f"/api/web-chat/knowledge/pages/personal/{slug}/save",
            json={
                "session_key": fresh_key,
                "title": restored["title"],
                "summary": restored["summary"],
                "tags": restored["tags"],
                "body": restored["body"] + "\n\nAttempted edit.",
                "base_revision": restored["revision"],
            },
            headers=hdrs,
        )
        assert edit_resp.status == 403
        edit_err = await edit_resp.json()
        assert edit_err["error"]["code"] == "authorization_denied"
        assert "read-only" in edit_err["error"]["message"].lower()


@pytest.mark.asyncio
async def test_f6_new_conversation_without_session_key_saves_archived_unsaved_ask_thread_and_never_reopens(
    tmp_path: Path,
) -> None:
    """F6: POST /ask-thread/new with {} saves an archived unlocked Ask thread instead of reopening it."""

    stack = _build_ask_stack(tmp_path)
    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        r_ask = await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)
        assert r_ask.status == 201
        ask_session = (await r_ask.json())["session"]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]

        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_USER,
            content="Archived Ask question before pressing New conversation",
            created_at_utc="2026-12-18T08:00:00Z",
        )
        _append_msg(
            stack.store,
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            role=TRANSCRIPT_ROLE_ASSISTANT,
            content="Answer in the archived Ask thread.",
            created_at_utc="2026-12-18T08:00:10Z",
        )

        # Archive the unlocked Ask thread in Web Chat (still allowed).
        arch = await client.post(
            f"/api/web-chat/sessions/{ask_key}/archive",
            headers=hdrs,
        )
        assert arch.status == 200
        # GET ask-thread sees no active Ask thread.
        get_ask = await client.get("/api/web-chat/knowledge/ask-thread")
        assert get_ask.status == 200
        assert (await get_ask.json())["session"] is None

        # POST /ask-thread/new with an empty body {} MUST save & lock the archived thread and allocate a fresh one.
        new_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={},
            headers=hdrs,
        )
        assert new_resp.status == 200
        new_body = await new_resp.json()
        assert new_body["saved"] is True
        assert new_body["already_saved"] is False
        assert new_body["previous_session_key"] == ask_key
        assert new_body["session"]["session_key"] != ask_key
        old_stored = stack.store.get_session(ask_key)
        assert old_stored.status == "archived"
        assert old_stored.saved_knowledge_page == new_body["saved_page"]

        # Also test an archived EMPTY unlocked Ask thread + POST {} -> allocates a brand-new active thread, never reopens.
        empty_fresh_key = new_body["session"]["session_key"]
        arch_empty = await client.post(
            f"/api/web-chat/sessions/{empty_fresh_key}/archive",
            headers=hdrs,
        )
        assert arch_empty.status == 200
        new_empty_resp = await client.post(
            "/api/web-chat/knowledge/ask-thread/new",
            json={},
            headers=hdrs,
        )
        assert new_empty_resp.status == 200
        new_empty_body = await new_empty_resp.json()
        assert new_empty_body["saved"] is False
        assert new_empty_body["session"]["session_key"] != empty_fresh_key
        assert stack.store.get_session(empty_fresh_key).status == "archived"


@pytest.mark.asyncio
async def test_f10_f20_ask_history_orders_by_conversation_end_time_and_excludes_tag_only_pages(
    tmp_path: Path,
) -> None:
    """F10/F20: restoring an old saved page keeps History sorted by ended_at, and tag-only pages never appear."""

    from knowledge_base.service import DraftInput

    stack = _build_ask_stack(tmp_path)
    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json())[
            "session"
        ]
        active_key = ask_session["session_key"]
        active_conv = ask_session["conversation_id"]

        slugs_by_age: list[str] = []
        for idx, stamp in enumerate(
            ("2026-12-01T10:00:00Z", "2026-12-05T10:00:00Z", "2026-12-10T10:00:00Z")
        ):
            _append_msg(
                stack.store,
                owner="alice",
                session_key=active_key,
                conversation_id=active_conv,
                role=TRANSCRIPT_ROLE_USER,
                content=f"Dated question {idx + 1}",
                created_at_utc=stamp,
            )
            r_save = await client.post(
                "/api/web-chat/knowledge/ask-thread/new",
                json={"session_key": active_key},
                headers=hdrs,
            )
            assert r_save.status == 200
            body = await r_save.json()
            slugs_by_age.append(body["saved_page_slug"])
            active_key = body["session"]["session_key"]
            active_conv = body["session"]["conversation_id"]

        oldest_slug, middle_slug, newest_slug = slugs_by_age

        # Inject a pre-upgrade tag-only personal page (ask-conversation tag, no ask_conversation: block).
        tag_only = stack.team.service.write(
            _alice_actor(),
            "personal/legacy-tagged-note",
            DraftInput(title="Legacy tagged note", body="Not a saved Ask conversation."),
        ).page
        assert tag_only is not None
        with stack.team.service._repository._write() as conn:
            p = stack.team.service._repository._dialect.bind
            conn.execute(
                f"UPDATE knowledge_pages SET tags_json = {p} WHERE page_id = {p}",
                ('["ask-conversation"]', tag_only.page_id),
            )

        # Archive and restore the OLDEST saved conversation (bumping its updated_at_utc to now).
        read_old = await client.get(
            f"/api/web-chat/knowledge/pages/personal/{oldest_slug}",
            params={"session_key": active_key},
        )
        old_page = (await read_old.json())["page"]
        arch = await client.post(
            f"/api/web-chat/knowledge/pages/personal/{oldest_slug}/archive",
            json={"session_key": active_key, "base_revision": old_page["revision"]},
            headers=hdrs,
        )
        assert arch.status == 200
        arch_page = (await arch.json())["page"]
        rest = await client.post(
            f"/api/web-chat/knowledge/pages/personal/{oldest_slug}/save",
            json={
                "session_key": active_key,
                "title": arch_page["title"],
                "summary": arch_page["summary"],
                "tags": arch_page["tags"],
                "body": arch_page["body"],
                "base_revision": arch_page["revision"],
            },
            headers=hdrs,
        )
        assert rest.status == 200

        # History MUST stay sorted by ended_at descending (newest, middle, oldest) and omit tag-only page!
        hist = await client.get("/api/web-chat/knowledge/ask-history")
        assert hist.status == 200
        hist_body = await hist.json()
        assert hist_body["total"] == 3
        assert [item["page"] for item in hist_body["items"]] == [
            newest_slug,
            middle_slug,
            oldest_slug,
        ]


@pytest.mark.asyncio
async def test_new_ask_conversation_racing_reply_write_never_misses_last_answer(
    tmp_path: Path,
) -> None:
    """#373: New conversation running during reply completion never saves a page missing the last answer."""

    from contextlib import asynccontextmanager

    from assistant_gateway.application.interactive_submission import (
        GatewayInteractiveSubmissionRequest,
        GatewayInteractiveSubmissionService,
        GatewayInteractiveSubmissionSettings,
    )
    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.request_context import GatewayRequestRoute

    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.response_coordinator import (
        GatewayResponseCoordinator,
        GatewayResponseCoordinatorSettings,
    )
    from assistant_gateway.application.session_service import GatewaySessionService
    from assistant_gateway.application.transcript_service import GatewayTranscriptService
    from assistant_gateway.runtime_ports import UuidGatewayIdGenerator
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from ua_kernel.gateway_domain.transcript import (
        TRANSCRIPT_CHANNEL_WEBSITE,
        TRANSCRIPT_CHAT_WEB,
    )

    stack = _build_ask_stack(tmp_path)
    store = stack.store
    id_gen = UuidGatewayIdGenerator()
    final_answer_text = "The deployment checklist has three required smoke checks."

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (
            await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json()
        )["session"]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]

        response_queues: dict[tuple[str, str | None], asyncio.Queue[MessageEnvelope]] = {}

        class _FakeManager:
            manager_id = "lead_1"

            @asynccontextmanager
            async def response_channel(self, cid: str, *, task_id: str | None = None) -> Any:
                q: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
                response_queues[(cid, task_id)] = q
                try:
                    yield q
                finally:
                    response_queues.pop((cid, task_id), None)

            def get_response_channel(
                self, cid: str, *, task_id: str | None = None
            ) -> asyncio.Queue[MessageEnvelope]:
                return response_queues[(cid, task_id)]

        race_result: dict[str, Any] = {}

        class _RacingQuestions:
            async def task_finished(self, *, correlation_id: str, task_id: str) -> None:
                del correlation_id, task_id
                # Interleave POST /api/web-chat/knowledge/ask-thread/new at the exact await
                # point between request completion and _append_response.
                resp = await client.post(
                    "/api/web-chat/knowledge/ask-thread/new",
                    json={"session_key": ask_key},
                    headers=hdrs,
                )
                race_result["status"] = resp.status
                race_result["body"] = await resp.json()

        class _AllowAllAuthorizer:
            def can_access(self, **_kwargs: Any) -> bool:
                return True

        class _FakeReqContext:
            users_enabled = True

            def admit_interactive_route(self, *_args: Any, **_kwargs: Any) -> Any:
                return SimpleNamespace(allowed=True, message="")

            def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
                return route.canonical_user_id

            def requester_presentation_for_session(self, *_args: Any, **_kwargs: Any) -> Any:
                return SimpleNamespace(
                    canonical_user_id="alice", display_name="Alice", timezone="UTC"
                )

            async def ensure_signer_ready(self) -> None:
                return None

            def build_gateway_context(self, **_kwargs: Any) -> Any:
                return SimpleNamespace(
                    delivery_ref="dref_alice",
                    task_context=SimpleNamespace(person="pref_alice"),
                )

        class _FakeP1Work:
            async def send_task_request(self, dispatch: Any) -> None:
                q = response_queues[(dispatch.correlation_id, dispatch.task_id)]
                await q.put(
                    MessageEnvelope(
                        msg_content=Task(
                            task_id=dispatch.task_id,
                            task_type=MessageMetaType.RESPONSE,
                            answer=final_answer_text,
                        ),
                        msg_meta=MessageMeta(
                            from_agent_name="lead_1",
                            msg_correlation_id=dispatch.correlation_id,
                            conversation_id=ask_conv,
                        ),
                        msg_header=MessageHeader(
                            from_agent_id="lead_1",
                            to_routing_path="gw",
                        ),
                    )
                )

        requests_svc = GatewayRequestService(
            repository=store.request_repository,
            unit_of_work_factory=store,
        )
        sessions_svc = GatewaySessionService(
            repository=store.session_repository,
            id_generator=id_gen,
            authorizer=_AllowAllAuthorizer(),  # type: ignore[arg-type]
            team_id=TEAM,
        )
        transcript_svc = GatewayTranscriptService(
            repository=store.transcript_repository,
            session_repository=store.session_repository,
            unit_of_work_factory=store,
            id_generator=id_gen,
        )
        responses_coord = GatewayResponseCoordinator(
            settings=GatewayResponseCoordinatorSettings(
                gateway_instance_name="gw_test",
                user_display_name="Alice",
                response_route="gw",
                request_timezone="UTC",
                request_timeout_seconds=5.0,
            ),
            manager_client=_FakeManager(),  # type: ignore[arg-type]
            request_service=requests_svc,
            session_repository=store.session_repository,
            credential_workflow=SimpleNamespace(),  # type: ignore[arg-type]
            credential_handoffs=SimpleNamespace(),  # type: ignore[arg-type]
            questions=_RacingQuestions(),  # type: ignore[arg-type]
            reply_to_task_query=lambda *_a, **_kw: None,  # type: ignore[arg-type]
            render_envelope=lambda env: str(getattr(env.msg_content, "answer", "")),
            resolve_attachments=lambda *_a, **_kw: (),
            manager_unavailable_text=lambda: "unavailable",
        )
        submission = GatewayInteractiveSubmissionService(
            settings=GatewayInteractiveSubmissionSettings(
                response_route="gw",
                default_session_key="web_chat:default",
                default_owner_canonical_user_id="alice",
            ),
            sessions=sessions_svc,
            session_repository=store.session_repository,
            request_context=_FakeReqContext(),  # type: ignore[arg-type]
            requests=requests_svc,
            manager=_FakeManager(),  # type: ignore[arg-type]
            responses=responses_coord,
            guidance=SimpleNamespace(),  # type: ignore[arg-type]
            progress=SimpleNamespace(is_progress_request=lambda *_a, **_kw: False),  # type: ignore[arg-type]
            local_responses=GatewayLocalResponseFactory(
                settings=GatewayLocalResponseSettings(
                    instance_name="gw_test", response_route="gw"
                ),
                id_generator=id_gen,
            ),
            id_generator=id_gen,
            refresh_delivery_preferences=lambda: None,
            transcript=transcript_svc,
            personal_setup=SimpleNamespace(before_request=lambda *_a, **_kw: asyncio.sleep(0, result=None)),  # type: ignore[arg-type]
            protocol1_work=_FakeP1Work(),  # type: ignore[arg-type]
        )

        reply = await submission.submit(
            GatewayInteractiveSubmissionRequest(
                text="How many smoke checks are in our deployment checklist?",
                session_key=ask_key,
                conversation_id=ask_conv,
                route=GatewayRequestRoute(
                    channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
                    user_id="alice",
                    chat_id=TRANSCRIPT_CHAT_WEB,
                    canonical_user_id="alice",
                    original_message_id="cid-race-373",
                ),
            )
        )
        assert reply.text == final_answer_text
        assert race_result["status"] == 200
        assert race_result["body"]["saved"] is True
        saved_page = _read_saved(stack, race_result["body"]["saved_page"])
        assert final_answer_text in saved_page.body
        # Fresh Ask session must NOT receive an orphaned copy of the final answer.
        fresh_key = race_result["body"]["session"]["session_key"]
        fresh_msgs = store.transcript_repository.list_transcript_messages(
            owner_canonical_user_id="alice",
            session_key=fresh_key,
            before_session_sequence=None,
            limit=20,
        )
        assert fresh_msgs == []


@pytest.mark.asyncio
async def test_terminal_reply_commit_retries_transient_db_error_and_finishes_request_on_permanent_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C03: transient DB errors retry; permanent reply-commit failure logs, finishes request, and keeps thread usable."""

    from contextlib import asynccontextmanager
    import logging
    import sqlite3

    from assistant_gateway.application.interactive_submission import (
        GatewayInteractiveSubmissionRequest,
        GatewayInteractiveSubmissionService,
        GatewayInteractiveSubmissionSettings,
    )
    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.request_context import GatewayRequestRoute

    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.response_coordinator import (
        GatewayResponseCoordinator,
        GatewayResponseCoordinatorSettings,
    )
    from assistant_gateway.application.session_service import GatewaySessionService
    from assistant_gateway.application.transcript_service import GatewayTranscriptService
    from assistant_gateway.runtime_ports import UuidGatewayIdGenerator
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from ua_kernel.gateway_domain.transcript import (
        TRANSCRIPT_CHANNEL_WEBSITE,
        TRANSCRIPT_CHAT_WEB,
    )

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    id_gen = UuidGatewayIdGenerator()
    session_key = id_gen.new_session_key()
    conv_id = id_gen.new_conversation_id()
    store.create_session(
        session_key=session_key,
        conversation_id=conv_id,
        manager_agent_id="lead_1",
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=TRANSCRIPT_CHAT_WEB,
        owner_canonical_user_id="alice",
        session_alias="Ask · Knowledge · Alice",
    )

    response_queues: dict[tuple[str, str | None], asyncio.Queue[MessageEnvelope]] = {}

    class _FakeManager:
        manager_id = "lead_1"

        @asynccontextmanager
        async def response_channel(self, cid: str, *, task_id: str | None = None) -> Any:
            q: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
            response_queues[(cid, task_id)] = q
            try:
                yield q
            finally:
                response_queues.pop((cid, task_id), None)

        def get_response_channel(
            self, cid: str, *, task_id: str | None = None
        ) -> asyncio.Queue[MessageEnvelope]:
            return response_queues[(cid, task_id)]

    class _AllowAllAuthorizer:
        def can_access(self, **_kwargs: Any) -> bool:
            return True

    class _FakeReqContext:
        users_enabled = True

        def admit_interactive_route(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(allowed=True, message="")

        def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
            return route.canonical_user_id

        def requester_presentation_for_session(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                canonical_user_id="alice", display_name="Alice", timezone="UTC"
            )

        async def ensure_signer_ready(self) -> None:
            return None

        def build_gateway_context(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                delivery_ref="dref_alice",
                task_context=SimpleNamespace(person="pref_alice"),
            )

    class _FakeP1Work:
        async def send_task_request(self, dispatch: Any) -> None:
            q = response_queues[(dispatch.correlation_id, dispatch.task_id)]
            await q.put(
                MessageEnvelope(
                    msg_content=Task(
                        task_id=dispatch.task_id,
                        task_type=MessageMetaType.RESPONSE,
                        answer=f"Answer to: {dispatch.instructions}",
                    ),
                    msg_meta=MessageMeta(
                        from_agent_name="lead_1",
                        msg_correlation_id=dispatch.correlation_id,
                        conversation_id=conv_id,
                    ),
                    msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
                )
            )

    requests_svc = GatewayRequestService(
        repository=store.request_repository,
        unit_of_work_factory=store,
    )
    sessions_svc = GatewaySessionService(
        repository=store.session_repository,
        id_generator=id_gen,
        authorizer=_AllowAllAuthorizer(),  # type: ignore[arg-type]
        team_id=TEAM,
    )
    transcript_svc = GatewayTranscriptService(
        repository=store.transcript_repository,
        session_repository=store.session_repository,
        unit_of_work_factory=store,
        id_generator=id_gen,
    )
    responses_coord = GatewayResponseCoordinator(
        settings=GatewayResponseCoordinatorSettings(
            gateway_instance_name="gw_test",
            user_display_name="Alice",
            response_route="gw",
            request_timezone="UTC",
            request_timeout_seconds=5.0,
        ),
        manager_client=_FakeManager(),  # type: ignore[arg-type]
        request_service=requests_svc,
        session_repository=store.session_repository,
        credential_workflow=SimpleNamespace(),  # type: ignore[arg-type]
        credential_handoffs=SimpleNamespace(),  # type: ignore[arg-type]
        questions=SimpleNamespace(task_finished=lambda **_kw: asyncio.sleep(0)),  # type: ignore[arg-type]
        reply_to_task_query=lambda *_a, **_kw: None,  # type: ignore[arg-type]
        render_envelope=lambda env: str(getattr(env.msg_content, "answer", "")),
        resolve_attachments=lambda *_a, **_kw: (),
        manager_unavailable_text=lambda: "unavailable",
    )
    submission = GatewayInteractiveSubmissionService(
        settings=GatewayInteractiveSubmissionSettings(
            response_route="gw",
            default_session_key="web_chat:default",
            default_owner_canonical_user_id="alice",
        ),
        sessions=sessions_svc,
        session_repository=store.session_repository,
        request_context=_FakeReqContext(),  # type: ignore[arg-type]
        requests=requests_svc,
        manager=_FakeManager(),  # type: ignore[arg-type]
        responses=responses_coord,
        guidance=SimpleNamespace(),  # type: ignore[arg-type]
        progress=SimpleNamespace(is_progress_request=lambda *_a, **_kw: False),  # type: ignore[arg-type]
        local_responses=GatewayLocalResponseFactory(
            settings=GatewayLocalResponseSettings(instance_name="gw_test", response_route="gw"),
            id_generator=id_gen,
        ),
        id_generator=id_gen,
        refresh_delivery_preferences=lambda: None,
        transcript=transcript_svc,
        personal_setup=SimpleNamespace(before_request=lambda *_a, **_kw: asyncio.sleep(0, result=None)),  # type: ignore[arg-type]
        protocol1_work=_FakeP1Work(),  # type: ignore[arg-type]
    )

    real_append = transcript_svc.append_gateway_response
    mode = {"transient_left": 1, "permanent_fail": False}

    def _flaky_append(*args: Any, **kwargs: Any) -> Any:
        if mode["permanent_fail"]:
            raise RuntimeError("simulated unrecoverable transcript failure")
        if mode["transient_left"] > 0:
            mode["transient_left"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real_append(*args, **kwargs)

    transcript_svc.append_gateway_response = _flaky_append  # type: ignore[method-assign]
    caplog.set_level(logging.WARNING)

    # 1. One transient SQLite lock error retries and succeeds atomically.
    first_reply = await submission.submit(
        GatewayInteractiveSubmissionRequest(
            text="First turn",
            session_key=session_key,
            conversation_id=conv_id,
            route=GatewayRequestRoute(
                channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
                user_id="alice",
                chat_id=TRANSCRIPT_CHAT_WEB,
                canonical_user_id="alice",
                original_message_id="cid-c03-1",
            ),
        )
    )
    assert first_reply.text == "Answer to: First turn"
    assert requests_svc.running_request(session_key=session_key, conversation_id=conv_id) is None
    assert "event=gateway_terminal_response_commit_retry" in caplog.text

    # 2. Permanent failure logs an error, finishes the request in fallback, re-raises,
    # and leaves the thread usable for the next message.
    mode["permanent_fail"] = True
    with pytest.raises(RuntimeError, match="simulated unrecoverable transcript failure"):
        await submission.submit(
            GatewayInteractiveSubmissionRequest(
                text="Second turn",
                session_key=session_key,
                conversation_id=conv_id,
                route=GatewayRequestRoute(
                    channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
                    user_id="alice",
                    chat_id=TRANSCRIPT_CHAT_WEB,
                    canonical_user_id="alice",
                    original_message_id="cid-c03-2",
                ),
            )
        )
    assert "event=gateway_terminal_response_commit_failed" in caplog.text
    assert requests_svc.running_request(session_key=session_key, conversation_id=conv_id) is None

    # 3. Next message starts a fresh interactive request cleanly (not wedged as guidance).
    mode["permanent_fail"] = False
    third_reply = await submission.submit(
        GatewayInteractiveSubmissionRequest(
            text="Third turn",
            session_key=session_key,
            conversation_id=conv_id,
            route=GatewayRequestRoute(
                channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
                user_id="alice",
                chat_id=TRANSCRIPT_CHAT_WEB,
                canonical_user_id="alice",
                original_message_id="cid-c03-3",
            ),
        )
    )
    assert third_reply.text == "Answer to: Third turn"


@pytest.mark.asyncio
async def test_clarification_answer_racing_new_ask_conversation_never_misses_last_answer(
    tmp_path: Path,
) -> None:
    """#373 + ISS-8 sibling path: answering a pending TaskQuery through the real
    WebsiteConversationHandlers._submit_web_chat_turn -> GatewayRuntimeApplication
    -> GatewayClarificationApplication path commits its final answer atomically
    with request completion (dropping commit_terminal_response in conversation.py
    or runtime_application.py fails this test).
    """

    from contextlib import asynccontextmanager

    from assistant_gateway.application.clarification import GatewayClarificationApplication
    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.response_coordinator import (
        GatewayResponseCoordinator,
        GatewayResponseCoordinatorSettings,
    )
    from assistant_gateway.application.runtime_application import (
        GatewayRuntimeApplication,
        GatewayRuntimeApplicationSettings,
    )
    from assistant_gateway.runtime_ports import UuidGatewayIdGenerator
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from ua_kernel.gateway_domain.request_state import PendingQueryRecord, PendingQueryStatus

    stack = _build_ask_stack(tmp_path)
    store = stack.store
    id_gen = UuidGatewayIdGenerator()
    final_answer_text = "Clarification complete: staging smoke tests are required."

    async with TestClient(TestServer(stack.app.build_app())) as client:
        hdrs = await _sign_in(client, "token_alice")
        ask_session = (
            await (await client.post("/api/web-chat/knowledge/ask-thread", headers=hdrs)).json()
        )["session"]
        ask_key = ask_session["session_key"]
        ask_conv = ask_session["conversation_id"]
        corr_id = id_gen.new_correlation_id()
        task_id = "task_clarif_373"
        query_id = "tq_clarif_373"

        # Original request is still running after a TaskQuery was shown to the person.
        store.record_request(
            correlation_id=corr_id,
            session_key=ask_key,
            request_kind="interactive",
            request_text="Which checks are needed?",
            conversation_id=ask_conv,
            followup_to_task_id=None,
            active_task_id=task_id,
            run_state=RUN_STATE_RUNNING,
        )

        response_queues: dict[tuple[str, str | None], asyncio.Queue[MessageEnvelope]] = {}

        class _FakeManager:
            manager_id = "lead_1"

            @asynccontextmanager
            async def response_channel(self, cid: str, *, task_id: str | None = None) -> Any:
                q: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
                response_queues[(cid, task_id)] = q
                try:
                    yield q
                finally:
                    response_queues.pop((cid, task_id), None)

            def get_response_channel(
                self, cid: str, *, task_id: str | None = None
            ) -> asyncio.Queue[MessageEnvelope]:
                return response_queues[(cid, task_id)]

        race_result: dict[str, Any] = {}
        pending = PendingQueryRecord(
            task_query_id=query_id,
            correlation_id=corr_id,
            session_key=ask_key,
            conversation_id=ask_conv,
            parent_task_id=task_id,
            query_text="Which environment?",
            created_at="2026-12-25T00:00:00Z",
            queued_at="2026-12-25T00:00:00Z",
            status=PendingQueryStatus.OPEN,
            shown_at="2026-12-25T00:00:01Z",
            asking_agent_id="lead_1",
            asking_agent_role="lead",
        )

        class _RacingQuestions:
            def get(self, qid: str) -> PendingQueryRecord | None:
                return pending if qid == query_id else None

            def claim_answer(self, qid: str) -> bool:
                return qid == query_id

            async def show_next(self, _sk: str) -> None:
                return None

            async def task_finished(self, *, correlation_id: str, task_id: str) -> None:
                del correlation_id, task_id
                resp = await client.post(
                    "/api/web-chat/knowledge/ask-thread/new",
                    json={"session_key": ask_key},
                    headers=hdrs,
                )
                race_result["status"] = resp.status
                race_result["body"] = await resp.json()

        class _FakeClarificationCore:
            async def reply_to_task_query(self, *_args: Any, **_kwargs: Any) -> tuple[bool, bool]:
                q = response_queues[(corr_id, task_id)]
                await q.put(
                    MessageEnvelope(
                        msg_content=Task(
                            task_id=task_id,
                            task_type=MessageMetaType.RESPONSE,
                            answer=final_answer_text,
                        ),
                        msg_meta=MessageMeta(
                            from_agent_name="lead_1",
                            msg_correlation_id=corr_id,
                            conversation_id=ask_conv,
                        ),
                        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
                    )
                )
                return False, False

        requests_svc = GatewayRequestService(
            repository=store.request_repository,
            unit_of_work_factory=store,
        )
        questions_fake = _RacingQuestions()
        responses_coord = GatewayResponseCoordinator(
            settings=GatewayResponseCoordinatorSettings(
                gateway_instance_name="gw_test",
                user_display_name="Alice",
                response_route="gw",
                request_timezone="UTC",
                request_timeout_seconds=5.0,
            ),
            manager_client=_FakeManager(),  # type: ignore[arg-type]
            request_service=requests_svc,
            session_repository=store.session_repository,
            credential_workflow=SimpleNamespace(),  # type: ignore[arg-type]
            credential_handoffs=SimpleNamespace(),  # type: ignore[arg-type]
            questions=questions_fake,  # type: ignore[arg-type]
            reply_to_task_query=lambda *_a, **_kw: None,  # type: ignore[arg-type]
            render_envelope=lambda env: str(getattr(env.msg_content, "answer", "")),
            resolve_attachments=lambda *_a, **_kw: (),
            manager_unavailable_text=lambda: "unavailable",
        )
        clarification = GatewayClarificationApplication(
            core=_FakeClarificationCore(),  # type: ignore[arg-type]
            questions=questions_fake,  # type: ignore[arg-type]
            manager=_FakeManager(),  # type: ignore[arg-type]
            responses=responses_coord,
            local_responses=GatewayLocalResponseFactory(
                settings=GatewayLocalResponseSettings(instance_name="gw_test", response_route="gw"),
                id_generator=id_gen,
            ),
        )
        runtime_app = GatewayRuntimeApplication(
            settings=GatewayRuntimeApplicationSettings(
                default_session_key="web_chat:default",
                default_owner_canonical_user_id="alice",
            ),
            sessions=SimpleNamespace(),  # type: ignore[arg-type]
            session_repository=store.session_repository,
            delivery_repository=store.delivery_repository,
            request_context=SimpleNamespace(),  # type: ignore[arg-type]
            manager=_FakeManager(),  # type: ignore[arg-type]
            commands=SimpleNamespace(),  # type: ignore[arg-type]
            progress=SimpleNamespace(),  # type: ignore[arg-type]
            clarification=clarification,
            schedules=SimpleNamespace(),  # type: ignore[arg-type]
            deferred_delivery=SimpleNamespace(),  # type: ignore[arg-type]
            submission=SimpleNamespace(),  # type: ignore[arg-type]
            access_reviews=SimpleNamespace(),  # type: ignore[arg-type]
        )
        # Wire the real GatewayRuntimeApplication.reply_to_pending_query underneath
        # WebsiteConversationHandlers._submit_web_chat_turn so the full production
        # conversation.py -> runtime_application.py -> clarification.py chain runs.
        stack.gateway.reply_to_pending_query = runtime_app.reply_to_pending_query

        turn_result = await stack.app.conversation._submit_web_chat_turn(
            owner="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            client_request_id="cid-clarif-373",
            text="Staging environment",
            task_text="Staging environment",
            attachments=[],
            waiting_question_id=query_id,
        )
        assert isinstance(turn_result, tuple)
        reply, messages = turn_result
        assert reply.text == final_answer_text
        assert [m.content for m in messages] == ["Staging environment", final_answer_text]
        assert race_result["status"] == 200
        assert race_result["body"]["saved"] is True
        saved_page = _read_saved(stack, race_result["body"]["saved_page"])
        assert final_answer_text in saved_page.body
        fresh_key = race_result["body"]["session"]["session_key"]
        assert (
            store.transcript_repository.list_transcript_messages(
                owner_canonical_user_id="alice",
                session_key=fresh_key,
                before_session_sequence=None,
                limit=20,
            )
            == []
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_commit_callback", [False, True])
@pytest.mark.parametrize("error_kind", ["os_error", "transient_db_error"])
async def test_terminal_reply_attachment_error_finishes_request_and_runs_cleanup(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    with_commit_callback: bool,
    error_kind: str,
) -> None:
    """C13 + C16 + C17: an error while building the reply (including OSError staging
    attachments OR a transient database error reading request metadata) still finishes
    the request, logs the failure, closes task questions, wakes post-finish callbacks,
    and re-raises the original error on both plain and atomic commit paths.
    """

    import logging
    import sqlite3

    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.response_coordinator import (
        GatewayResponseCoordinator,
        GatewayResponseCoordinatorSettings,
    )
    from assistant_gateway.application.transcript_service import (
        TRANSCRIPT_CHANNEL_WEBSITE,
        TRANSCRIPT_CHAT_WEB,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    stack = _build_ask_stack(tmp_path)
    store = stack.store
    session = store.create_session(
        session_key="sess_c13",
        conversation_id="conv_c13",
        manager_agent_id="lead_1",
        session_alias="Ask",
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=TRANSCRIPT_CHAT_WEB,
        status="active",
        owner_canonical_user_id="alice",
    )
    corr_id = f"corr_c13_{with_commit_callback}_{error_kind}"
    task_id = f"task_c13_{with_commit_callback}_{error_kind}"
    store.record_request(
        correlation_id=corr_id,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Send attachment",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=task_id,
        run_state=RUN_STATE_RUNNING,
    )

    finished_questions: list[tuple[str | None, str | None]] = []
    woke_guidance: list[bool] = []

    class _TrackingQuestions:
        async def task_finished(
            self, *, correlation_id: str | None, task_id: str | None
        ) -> None:
            finished_questions.append((correlation_id, task_id))

    def _failing_resolve_attachments(*_args: Any, **_kwargs: Any) -> tuple[Any, ...]:
        if error_kind == "transient_db_error":
            raise sqlite3.OperationalError("database is locked")
        raise OSError(28, "No space left on device")

    requests_svc = GatewayRequestService(
        repository=store.request_repository,
        unit_of_work_factory=store,
    )
    queue: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    await queue.put(
        MessageEnvelope(
            msg_content=Task(
                task_id=task_id,
                task_type=MessageMetaType.RESPONSE,
                answer="Here is the file.",
            ),
            msg_meta=MessageMeta(
                from_agent_name="lead_1",
                msg_correlation_id=corr_id,
                conversation_id=session.conversation_id,
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
        )
    )

    coordinator = GatewayResponseCoordinator(
        settings=GatewayResponseCoordinatorSettings(
            gateway_instance_name="gw_test",
            user_display_name="Alice",
            response_route="gw",
            request_timezone="UTC",
            request_timeout_seconds=5.0,
        ),
        manager_client=SimpleNamespace(
            manager_id="lead_1",
            get_response_channel=lambda *_a, **_kw: queue,
        ),  # type: ignore[arg-type]
        request_service=requests_svc,
        session_repository=store.session_repository,
        credential_workflow=SimpleNamespace(),  # type: ignore[arg-type]
        credential_handoffs=SimpleNamespace(),  # type: ignore[arg-type]
        questions=_TrackingQuestions(),  # type: ignore[arg-type]
        reply_to_task_query=lambda *_a, **_kw: None,  # type: ignore[arg-type]
        render_envelope=lambda env: str(getattr(env.msg_content, "answer", "")),
        resolve_attachments=_failing_resolve_attachments,
        manager_unavailable_text=lambda: "unavailable",
        on_request_finished=lambda: woke_guidance.append(True),
        logger=logging.getLogger("test.c13_attachment_error"),
    )

    commit_called = False

    def _unused_commit(_resp: Any, _finish: Any) -> None:
        nonlocal commit_called
        commit_called = True

    caplog.set_level(logging.ERROR, logger="test.c13_attachment_error")
    expected_exc: type[Exception] = (
        sqlite3.OperationalError if error_kind == "transient_db_error" else OSError
    )
    expected_match = (
        "database is locked" if error_kind == "transient_db_error" else "No space left on device"
    )
    with pytest.raises(expected_exc, match=expected_match):
        await coordinator.await_terminal_response(
            correlation_id=corr_id,
            session_key=session.session_key,
            query_handler=None,
            response_task_id=task_id,
            commit_terminal_response=_unused_commit if with_commit_callback else None,
        )

    assert commit_called is False
    assert requests_svc.running_request(
        session_key=session.session_key, conversation_id=session.conversation_id
    ) is None
    req_after = store.get_request(corr_id)
    assert req_after is not None and req_after.run_state == "finished"
    assert finished_questions == [(corr_id, task_id)]
    assert woke_guidance == [True]
    assert "event=gateway_terminal_response_commit_failed" in caplog.text


@pytest.mark.asyncio
async def test_terminal_reply_retry_cancellation_and_permanent_failure_close_questions_and_finish(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C16 + ISS-5: cancelling during a transient retry backoff tries one final synchronous
    atomic commit before falling back, logs reply_omitted explicitly when omitted, and on
    both cancellation and permanent failure finishes the request, closes task questions,
    and wakes guidance.
    """

    import sqlite3

    import logging

    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.response_coordinator import (
        GatewayResponseCoordinator,
        GatewayResponseCoordinatorSettings,
    )
    from assistant_gateway.application.transcript_service import (
        TRANSCRIPT_CHANNEL_WEBSITE,
        TRANSCRIPT_CHAT_WEB,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    stack = _build_ask_stack(tmp_path)
    store = stack.store
    session = store.create_session(
        session_key="sess_c16",
        conversation_id="conv_c16",
        manager_agent_id="lead_1",
        session_alias="Ask",
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=TRANSCRIPT_CHAT_WEB,
        status="active",
        owner_canonical_user_id="alice",
    )
    requests_svc = GatewayRequestService(
        repository=store.request_repository,
        unit_of_work_factory=store,
    )

    finished_questions: list[tuple[str | None, str | None]] = []
    woke_guidance: list[bool] = []

    class _TrackingQuestions:
        async def task_finished(
            self, *, correlation_id: str | None, task_id: str | None
        ) -> None:
            finished_questions.append((correlation_id, task_id))

    queues_by_corr: dict[str, asyncio.Queue[MessageEnvelope]] = {}
    coordinator = GatewayResponseCoordinator(
        settings=GatewayResponseCoordinatorSettings(
            gateway_instance_name="gw_test",
            user_display_name="Alice",
            response_route="gw",
            request_timezone="UTC",
            request_timeout_seconds=5.0,
        ),
        manager_client=SimpleNamespace(
            manager_id="lead_1",
            get_response_channel=lambda cid, **_kw: queues_by_corr[cid],
        ),  # type: ignore[arg-type]
        request_service=requests_svc,
        session_repository=store.session_repository,
        credential_workflow=SimpleNamespace(),  # type: ignore[arg-type]
        credential_handoffs=SimpleNamespace(),  # type: ignore[arg-type]
        questions=_TrackingQuestions(),  # type: ignore[arg-type]
        reply_to_task_query=lambda *_a, **_kw: None,  # type: ignore[arg-type]
        render_envelope=lambda env: str(getattr(env.msg_content, "answer", "")),
        resolve_attachments=lambda *_a, **_kw: (),
        manager_unavailable_text=lambda: "unavailable",
        on_request_finished=lambda: woke_guidance.append(True),
        logger=logging.getLogger("test.c16_cancel_and_fail"),
    )

    # 1. Permanent commit failure runs task_finished and on_request_finished.
    corr_perm = "corr_c16_perm"
    task_perm = "task_c16_perm"
    store.record_request(
        correlation_id=corr_perm,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Permanent error",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=task_perm,
        run_state=RUN_STATE_RUNNING,
    )
    q_perm: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    queues_by_corr[corr_perm] = q_perm
    await q_perm.put(
        MessageEnvelope(
            msg_content=Task(
                task_id=task_perm,
                task_type=MessageMetaType.RESPONSE,
                answer="Final answer",
            ),
            msg_meta=MessageMeta(
                from_agent_name="lead_1",
                msg_correlation_id=corr_perm,
                conversation_id=session.conversation_id,
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
        )
    )

    def _permanent_fail(_resp: Any, _finish: Any) -> None:
        raise RuntimeError("permanent disk write error")

    caplog.set_level(logging.WARNING, logger="test.c16_cancel_and_fail")
    with pytest.raises(RuntimeError, match="permanent disk write error"):
        await coordinator.await_terminal_response(
            correlation_id=corr_perm,
            session_key=session.session_key,
            query_handler=None,
            response_task_id=task_perm,
            commit_terminal_response=_permanent_fail,
        )
    req_perm = store.get_request(corr_perm)
    assert req_perm is not None and req_perm.run_state == "finished"
    assert finished_questions == [(corr_perm, task_perm)]
    assert woke_guidance == [True]
    assert "reply_omitted=true" in caplog.text

    # 2. Cancellation during the retry pause tries one final synchronous commit;
    # when that also fails, fallback finishes the request, logs reply_omitted=true,
    # and runs cleanup.
    finished_questions.clear()
    woke_guidance.clear()
    caplog.clear()
    corr_cancel = "corr_c16_cancel"
    task_cancel = "task_c16_cancel"
    store.record_request(
        correlation_id=corr_cancel,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Cancel during retry",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=task_cancel,
        run_state=RUN_STATE_RUNNING,
    )
    q_cancel: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    queues_by_corr[corr_cancel] = q_cancel
    await q_cancel.put(
        MessageEnvelope(
            msg_content=Task(
                task_id=task_cancel,
                task_type=MessageMetaType.RESPONSE,
                answer="Final answer",
            ),
            msg_meta=MessageMeta(
                from_agent_name="lead_1",
                msg_correlation_id=corr_cancel,
                conversation_id=session.conversation_id,
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
        )
    )
    entered_retry = asyncio.Event()
    transient_attempts = 0

    def _transient_fail(_resp: Any, _finish: Any) -> None:
        nonlocal transient_attempts
        transient_attempts += 1
        entered_retry.set()
        raise sqlite3.OperationalError("database is locked")

    waiter = asyncio.create_task(
        coordinator.await_terminal_response(
            correlation_id=corr_cancel,
            session_key=session.session_key,
            query_handler=None,
            response_task_id=task_cancel,
            commit_terminal_response=_transient_fail,
        )
    )
    await asyncio.wait_for(entered_retry.wait(), timeout=2.0)
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert transient_attempts >= 2
    req_cancel = store.get_request(corr_cancel)
    assert req_cancel is not None and req_cancel.run_state == "finished"
    assert finished_questions == [(corr_cancel, task_cancel)]
    assert woke_guidance == [True]
    assert "event=gateway_terminal_response_final_commit_failed" in caplog.text
    assert "reply_omitted=true" in caplog.text

    # 3. Cancellation during the retry pause where the final synchronous commit succeeds:
    # reply is saved atomically with finish, reply_omitted=false, and CancelledError propagates.
    finished_questions.clear()
    woke_guidance.clear()
    caplog.clear()
    corr_cancel_saved = "corr_c16_cancel_saved"
    task_cancel_saved = "task_c16_cancel_saved"
    store.record_request(
        correlation_id=corr_cancel_saved,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Cancel during retry then save",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=task_cancel_saved,
        run_state=RUN_STATE_RUNNING,
    )
    q_cancel_saved: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    queues_by_corr[corr_cancel_saved] = q_cancel_saved
    await q_cancel_saved.put(
        MessageEnvelope(
            msg_content=Task(
                task_id=task_cancel_saved,
                task_type=MessageMetaType.RESPONSE,
                answer="Saved before cancel",
            ),
            msg_meta=MessageMeta(
                from_agent_name="lead_1",
                msg_correlation_id=corr_cancel_saved,
                conversation_id=session.conversation_id,
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
        )
    )
    entered_retry_saved = asyncio.Event()
    saved_answers: list[str] = []

    def _fail_once_then_save(resp: Any, finish: Any) -> None:
        if not entered_retry_saved.is_set():
            entered_retry_saved.set()
            raise sqlite3.OperationalError("database is locked")
        saved_answers.append(resp.text)
        finish()

    waiter_saved = asyncio.create_task(
        coordinator.await_terminal_response(
            correlation_id=corr_cancel_saved,
            session_key=session.session_key,
            query_handler=None,
            response_task_id=task_cancel_saved,
            commit_terminal_response=_fail_once_then_save,
        )
    )
    await asyncio.wait_for(entered_retry_saved.wait(), timeout=2.0)
    await asyncio.sleep(0)
    waiter_saved.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_saved

    assert saved_answers == ["Saved before cancel"]
    req_cancel_saved = store.get_request(corr_cancel_saved)
    assert req_cancel_saved is not None and req_cancel_saved.run_state == "finished"
    assert finished_questions == [(corr_cancel_saved, task_cancel_saved)]
    assert woke_guidance == [True]
    assert "reply_omitted=false" in caplog.text

    # 4. C17: All three backoff retry attempts fail transiently, then the 4th final
    # synchronous commit succeeds without cancellation: returns the reply normally.
    finished_questions.clear()
    woke_guidance.clear()
    caplog.clear()
    corr_exhaust_saved = "corr_c17_exhaust_saved"
    task_exhaust_saved = "task_c17_exhaust_saved"
    store.record_request(
        correlation_id=corr_exhaust_saved,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Exhaust retries then save on final attempt",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=task_exhaust_saved,
        run_state=RUN_STATE_RUNNING,
    )
    q_exhaust_saved: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    queues_by_corr[corr_exhaust_saved] = q_exhaust_saved
    await q_exhaust_saved.put(
        MessageEnvelope(
            msg_content=Task(
                task_id=task_exhaust_saved,
                task_type=MessageMetaType.RESPONSE,
                answer="Recovered on 4th attempt",
            ),
            msg_meta=MessageMeta(
                from_agent_name="lead_1",
                msg_correlation_id=corr_exhaust_saved,
                conversation_id=session.conversation_id,
            ),
            msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gw"),
        )
    )
    exhaust_calls = 0
    exhaust_saved: list[str] = []

    def _fail_three_times_then_save(resp: Any, finish: Any) -> None:
        nonlocal exhaust_calls
        exhaust_calls += 1
        if exhaust_calls <= 3:
            raise sqlite3.OperationalError("database is locked")
        exhaust_saved.append(resp.text)
        finish()

    recovered = await coordinator.await_terminal_response(
        correlation_id=corr_exhaust_saved,
        session_key=session.session_key,
        query_handler=None,
        response_task_id=task_exhaust_saved,
        commit_terminal_response=_fail_three_times_then_save,
    )
    assert exhaust_calls == 4
    assert recovered.text == "Recovered on 4th attempt"
    assert exhaust_saved == ["Recovered on 4th attempt"]
    req_exhaust = store.get_request(corr_exhaust_saved)
    assert req_exhaust is not None and req_exhaust.run_state == "finished"
    assert finished_questions == [(corr_exhaust_saved, task_exhaust_saved)]
    assert woke_guidance == [True]
