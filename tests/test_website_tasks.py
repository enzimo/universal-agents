"""Task controls retain browser identity, CSRF protection and bounded reads."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.website_application import (
    WebTaskListRequestV1,
    WebTaskControlRequestV1,
)
from assistant_gateway.application.website_tasks import QUEUE_CHANGED_TEXT, list_tasks, control_tasks
from assistant_gateway.store import GatewayStateStore
from test_gateway_website_app import (
    _config,
    _UserTokenStatefulFakeGateway,
    InternalWebsiteInteractiveApp,
)


class _TeamCommands:
    """Stands in for the team services: records each command and answers with ``replies[kind]``."""

    def __init__(self, replies: dict) -> None:
        self.replies = replies
        self.sent: list[tuple[str, dict, str]] = []

    async def request(self, kind: str, body: dict, *, person_id: str) -> dict:
        self.sent.append((kind, body, person_id))
        return self.replies[kind]


@pytest.mark.asyncio
async def test_task_service_projects_the_agents_reply_and_forwards_exact_removal():
    context = GatewayRouteContextV1(
        session_key="session",
        canonical_user_id="owner",
        channel_name="website",
        user_id="user",
        chat_id="web-chat",
    )
    team = _TeamCommands({
        "tasks.list": {"outcome": "ok", "tasks": [{"task_id": "root", "state": "in_progress",
                                                    "problem_statement": "Current task", "is_current": True,
                                                    "is_parallel": True}],
                       "total": 1, "queued_count": 0, "current_count": 1, "queue_digest": "a" * 64},
        "tasks.inventory": {"outcome": "ok", "roots": [], "schedules": [], "total": 0},
        "tasks.remove": {"outcome": "ok", "receipts": [{"root_task_id": "root", "cancelled_task_count": 1,
                                                        "stop_signals_sent": 1, "unconfirmed_worker_count": 0,
                                                        "state": "confirmed"}],
                         "removed": 1, "queue_digest": "b" * 64, "all_confirmed": True},
        "tasks.purge": {"outcome": "queue_changed", "current_digest": "c" * 64, "message": "Changed."},
        "tasks.list_finished": {"outcome": "ok", "tasks": [{"task_id": "done", "state": "completed",
                                                             "problem_statement": "Overnight work",
                                                             "owner_agent_id": "stopped", "answer": "Result"}],
                                "total": 1},
    })
    result = await list_tasks(team, WebTaskListRequestV1(context=context, agent_id="worker", offset=20))
    assert result.tasks[0].is_current and result.tasks[0].is_parallel and result.current_count == 1
    assert result.inventory_digest == "a" * 64
    assert team.sent[0] == ("tasks.list", {"agent": "worker", "offset": 20, "limit": 20}, "owner")
    assert team.sent[1][0] == "tasks.inventory"
    removed = await control_tasks(team, WebTaskControlRequestV1(
        context=context, agent_id="worker", action="remove", task_id="root", inventory_digest="a" * 64))
    kind, body, _person = team.sent[-1]
    assert (kind, body["task_id"], body["seen_queue_digest"]) == ("tasks.remove", "root", "a" * 64)
    assert removed.success and removed.cancellation_receipts[0].confirmed is True
    assert removed.message.startswith("Removed 1 task.")
    changed = await control_tasks(team, WebTaskControlRequestV1(
        context=context, agent_id="worker", action="purge", inventory_digest="a" * 64))
    assert (changed.success, changed.message) == (False, QUEUE_CHANGED_TEXT)
    history = await list_tasks(team, WebTaskListRequestV1(context=context, agent_id="worker", view="finished",
                                                          limit=10))
    assert (history.tasks[0].answer, history.tasks[0].owner_agent_id) == ("Result", "stopped")
    assert team.sent[-1][0] == "tasks.list_finished"
    with pytest.raises(ValueError, match="Choose a task"):
        await control_tasks(team, WebTaskControlRequestV1(
            context=context, agent_id="worker", action="remove", inventory_digest="a" * 64))


@pytest.mark.asyncio
async def test_task_http_identity_pagination_csrf_and_exact_inventory(tmp_path, monkeypatch):
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    session = "website:web-chat:tasks"
    store.create_session(
        session_key=session,
        conversation_id="conversation",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    store.create_session(
        session_key="other-session",
        conversation_id="private",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="other",
        chat_id="web-chat",
        owner_canonical_user_id="other",
    )
    reads, writes = [], []

    async def listing(**request):
        reads.append(request)
        return {
            "tasks": [],
            "total": 0,
            "queued_count": 0,
            "current_count": 0,
            "inventory_digest": "a" * 64,
        }

    async def control(**request):
        writes.append(request)
        return {"success": True, "message": "Removed", "cancellation_receipts": []}

    gateway.list_web_chat_tasks = listing
    gateway.control_web_chat_tasks = control
    website = InternalWebsiteInteractiveApp(
        config, gateway=gateway, bridge=SimpleNamespace()
    )
    async with TestClient(TestServer(website.build_app())) as client:
        assert (await client.get("/api/web-chat/tasks")).status == 401
        auth = await client.post("/api/web-chat/auth", json={"token": "ua_user_token"})
        auth_body = await auth.json()
        from tests.loop_storage_support import record_loop_opens

        # The Tasks panel asks every 10 seconds per agent; its database work runs off the loop.
        with record_loop_opens(monkeypatch) as loop_opens:
            read = await client.get(
                "/api/web-chat/tasks",
                params={
                    "session_key": session,
                    "agent_id": "worker",
                    "limit": 999,
                    "offset": 20,
                    "canonical_user_id": "other",
                },
            )
        assert loop_opens.where == [], loop_opens.report()
        assert read.status == 200
        assert reads[0]["canonical_user_id"] == "user_alpha"
        assert reads[0]["limit"] == 20
        assert reads[0]["offset"] == 20
        private = await client.get(
            "/api/web-chat/tasks", params={"session_key": "other-session"}
        )
        assert private.status in {403, 404}
        payload = {
            "session_key": session,
                "agent_id": "worker",
            "action": "purge",
            "inventory_digest": "a" * 64,
        }
        assert (
            await client.post("/api/web-chat/tasks/control", json=payload)
        ).status == 403
        headers = {
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_body["permission_csrf_token"],
        }
        assert (
            await client.post(
                "/api/web-chat/tasks/control",
                headers=headers,
                json={**payload, "inventory_digest": "invalid"},
            )
        ).status == 409
        result = await client.post(
            "/api/web-chat/tasks/control", headers=headers, json=payload
        )
        assert result.status == 200
        assert len(writes) == 1
        assert writes[0]["canonical_user_id"] == "user_alpha"
        assert writes[0]["inventory_digest"] == "a" * 64


@pytest.mark.asyncio
async def test_task_agent_selection_requires_current_team_presence():
    from assistant_gateway.application.website_services import WebsiteOperationsApplication
    from assistant_gateway.application.website_application import WebTeamMemberListV1, WebTeamMemberV1

    member = WebTeamMemberV1(
        agent_id="worker", name="Worker", named_agent_type="Reviewer", is_team_lead=False,
        status={"key": "busy", "label": "Busy", "tone": "warning"}, last_seen_at="2026-09-21T00:00:00Z",
    )
    app = object.__new__(WebsiteOperationsApplication)
    app._team = SimpleNamespace(list_web_chat_team_members=lambda **_kwargs: WebTeamMemberListV1(members=(member,)))
    app._team_commands = SimpleNamespace(request=AsyncMock())
    context = GatewayRouteContextV1(session_key="session", canonical_user_id="owner",
                                         channel_name="website", user_id="owner", chat_id="web-chat")
    with pytest.raises(ValueError, match="no longer available"):
        await app.list_web_chat_tasks(WebTaskListRequestV1(context=context, agent_id="other-team"))
    with pytest.raises(ValueError, match="no longer available"):
        await app.control_web_chat_tasks(WebTaskControlRequestV1(context=context, agent_id="other-team",
                                         action="purge", inventory_digest="a" * 64))
    app._team_commands.request.assert_not_awaited()
    app._require_task_agent("worker")


@pytest.mark.asyncio
async def test_list_tasks_and_thread_coordination_cache_project_inventory_waiting_for_and_claims() -> None:
    """§7.8: Settings -> Tasks and thread status project waiting_for (title + ends_by) and live claims
    from frozen schema-validated tasks.inventory replies."""

    from assistant_gateway.application.operational_control import _render_inventory_text
    from assistant_gateway.application.web_chat_threads import (
        WebChatThread,
        WebChatThreadKind,
        thread_list_payload,
    )
    from assistant_gateway.application.website_tasks import ThreadCoordinationCache
    from custom_messages.wire.frame import body_model

    inventory_adapter = body_model("tasks.inventory.reply")[0]
    valid_inventory = inventory_adapter.validate_python(
        {
            "outcome": "ok",
            "roots": [
                {
                    "root_task_id": "root_wait",
                    "state": "waiting",
                    "conversation_id": "conv_wait",
                    "children": [],
                    "children_total": 0,
                    "waiting_for": {
                        "on": {
                            "type": "request",
                            "root_task_id": "root_other",
                            "title": "Q4 Board Deck",
                        },
                        "ends_by": "2026-12-07T19:45:00.000Z",
                    },
                    "claims": [
                        {
                            "claim_id": "clm_1",
                            "resources": ["file:team/q4.md"],
                            "ends_at": "2026-12-07T19:30:00.000Z",
                            "extensions_left": 2,
                            "reason": "Drafting Q4 summary",
                        }
                    ],
                    "claims_total": 3,
                },
                {
                    "root_task_id": "root_res",
                    "state": "waiting",
                    "conversation_id": "conv_res",
                    "children": [],
                    "children_total": 0,
                    "waiting_for": {
                        "on": {
                            "type": "resource",
                            "resource": "file:team/budget.csv",
                        },
                        "ends_by": "2026-12-07T19:50:00.000Z",
                    },
                },
            ],
            "schedules": [],
            "total": 2,
        }
    ).model_dump(mode="json", exclude_none=True)

    team = _TeamCommands(
        {
            "tasks.list": {
                "outcome": "ok",
                "tasks": [
                    {
                        "task_id": "root_wait",
                        "state": "waiting",
                        "problem_statement": "Update Q4 slides",
                        "is_current": True,
                        "is_parallel": True,
                    },
                    {
                        "task_id": "root_res",
                        "state": "waiting",
                        "problem_statement": "Update budget",
                        "is_current": False,
                    },
                ],
                "total": 2,
                "queued_count": 1,
                "current_count": 1,
                "queue_digest": "a" * 64,
            },
            "tasks.inventory": valid_inventory,
        }
    )
    context = GatewayRouteContextV1(
        session_key="session",
        canonical_user_id="owner",
        channel_name="website",
        user_id="user",
        chat_id="web-chat",
    )

    # 1. Settings -> Tasks enriches active tasks with waiting_for and live claims.
    listed = await list_tasks(team, WebTaskListRequestV1(context=context, agent_id="lead"))  # type: ignore[arg-type]
    by_id = {t.root_task_id: t for t in listed.tasks}
    assert by_id["root_wait"].waiting_for is not None
    assert by_id["root_wait"].waiting_for.type == "request"
    assert by_id["root_wait"].waiting_for.title == "Q4 Board Deck"
    assert by_id["root_wait"].waiting_for.ends_by == "2026-12-07T19:45:00.000Z"
    assert by_id["root_wait"].claims_total == 3
    assert by_id["root_wait"].claims[0].resources == ("file:team/q4.md",)
    assert by_id["root_wait"].claims[0].reason == "Drafting Q4 summary"
    assert by_id["root_res"].waiting_for is not None
    assert by_id["root_res"].waiting_for.type == "resource"
    assert by_id["root_res"].waiting_for.resource == "file:team/budget.csv"

    # 2. ThreadCoordinationCache skips RPCs when idle, caches within TTL, and matches threads.
    now_box = [100.0]
    cache_team = _TeamCommands({"tasks.inventory": valid_inventory})
    cache = ThreadCoordinationCache(cache_team, ttl_seconds=4.0, clock=lambda: now_box[0])  # type: ignore[arg-type]
    await cache.refresh_if_stale("owner", has_active=False)
    assert cache_team.sent == []

    await cache.refresh_if_stale("owner", has_active=True)
    assert len(cache_team.sent) == 1
    now_box[0] = 102.0
    await cache.refresh_if_stale("owner", has_active=True)
    assert len(cache_team.sent) == 1  # fresh within 4s TTL
    now_box[0] = 105.0
    await cache.refresh_if_stale("owner", has_active=True)
    assert len(cache_team.sent) == 2  # refreshed after TTL

    t_wait = WebChatThread(
        session_key="s_wait",
        session_alias=None,
        conversation_id="conv_wait",
        title="Q4 Slides",
        updated_at="2026-12-07T19:00:00Z",
        kind=WebChatThreadKind.CONVERSATION,
        running_task_id="root_wait",
        has_open_request=True,
    )
    t_conv = WebChatThread(
        session_key="s_res",
        session_alias=None,
        conversation_id="conv_res",
        title="Budget",
        updated_at="2026-12-07T19:00:00Z",
        kind=WebChatThreadKind.CONVERSATION,
        running_task_id=None,
        has_open_request=True,
    )
    matched = cache.lookup("owner", [t_wait, t_conv])
    assert set(matched) == {"s_wait", "s_res"}
    payload = thread_list_payload(
        WebChatThread(
            session_key=t_wait.session_key,
            session_alias=None,
            conversation_id=t_wait.conversation_id,
            title=t_wait.title,
            updated_at=t_wait.updated_at,
            kind=t_wait.kind,
            coordination=matched["s_wait"],
        )
    )
    assert payload["waiting_for"] == {
        "type": "request",
        "ends_by": "2026-12-07T19:45:00.000Z",
        "title": "Q4 Board Deck",
        "root_task_id": "root_other",
    }
    assert payload["claims_total"] == 3
    assert payload["claims"][0]["resources"] == ["file:team/q4.md"]  # type: ignore[index]

    # 3. /tasks text renderer includes waiting_for and live claims.
    rendered = _render_inventory_text(valid_inventory["roots"], [])
    assert "Waiting for another request (Q4 Board Deck) until 2026-12-07T19:45:00.000Z" in rendered
    assert "Live claims: file:team/q4.md (until 2026-12-07T19:30:00.000Z) (+2 more)" in rendered


@pytest.mark.asyncio
async def test_c60_hanging_inventory_backs_off_nonblocking_and_list_tasks_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C60: Failed/timed-out coordination refreshes enter cooldown so subsequent reads return at once
    without re-querying, schedule_refresh_if_stale does not block callers, and list_tasks bounds
    inventory enrichment so a hanging team service never stalls Settings -> Tasks."""

    import asyncio
    import time
    from assistant_gateway.application import website_tasks
    from assistant_gateway.application.website_tasks import ThreadCoordinationCache

    calls = 0

    class _HangingInventoryTeam:
        async def request(self, kind: str, body: dict[str, object], *, person_id: str) -> dict[str, object]:
            nonlocal calls
            if kind == "tasks.list":
                return {
                    "outcome": "ok",
                    "tasks": [
                        {
                            "task_id": "root_1",
                            "state": "in_progress",
                            "problem_statement": "Work",
                            "is_current": True,
                        }
                    ],
                    "total": 1,
                    "queued_count": 0,
                    "current_count": 1,
                    "queue_digest": "a" * 64,
                }
            calls += 1
            await asyncio.sleep(30.0)
            return {"outcome": "ok", "roots": [], "schedules": [], "total": 0}

    hanging = _HangingInventoryTeam()
    now_box = [100.0]
    cache = ThreadCoordinationCache(
        hanging,  # type: ignore[arg-type]
        ttl_seconds=4.0,
        timeout_seconds=0.2,
        clock=lambda: now_box[0],
    )

    # 1. schedule_refresh_if_stale starts background task and returns immediately (non-blocking).
    t0 = time.monotonic()
    bg = cache.schedule_refresh_if_stale("owner", has_active=True)
    assert (time.monotonic() - t0) < 0.05
    assert bg is not None
    await bg  # times out in 0.2s and records failure cooldown
    assert calls == 1
    assert cache.is_stale("owner") is False

    # 2. Second call within cooldown returns immediately and sends NO second request!
    t1 = time.monotonic()
    await cache.refresh_if_stale("owner", has_active=True)
    assert (time.monotonic() - t1) < 0.05
    assert calls == 1

    # 3. After cooldown passes, is_stale becomes True again.
    now_box[0] = 105.0
    assert cache.is_stale("owner") is True

    # 4. list_tasks returns tasks.list rows within the bounded timeout even when tasks.inventory hangs!
    monkeypatch.setattr(website_tasks, "COORDINATION_REFRESH_TIMEOUT_SECONDS", 0.2)
    context = GatewayRouteContextV1(
        session_key="session",
        canonical_user_id="owner",
        channel_name="website",
        user_id="user",
        chat_id="web-chat",
    )
    t2 = time.monotonic()
    listed = await list_tasks(hanging, WebTaskListRequestV1(context=context, agent_id="lead"))  # type: ignore[arg-type]
    elapsed = time.monotonic() - t2
    assert elapsed < 1.0
    assert len(listed.tasks) == 1
    assert listed.tasks[0].root_task_id == "root_1"
    assert listed.tasks[0].waiting_for is None
    assert listed.tasks[0].claims == ()
