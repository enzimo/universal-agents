"""Unit and integration tests for Web Chat live-progress gateway endpoint and service (A2)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tests.telemetry_support import RunningTelemetryCollector
from assistant_gateway.application.task_progress import (
    GatewayTaskProgressService,
    GatewayTaskProgressSettings,
    TaskProgressQueryResult,
)
from assistant_gateway.application.team_commands import TeamServicesUnavailable
from assistant_gateway.application.web_chat_live_progress import (
    WebChatLiveProgressService,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.http_activity_source import HttpGatewayActivitySource
from assistant_gateway.runtime_ports import (
    OwnershipPrivateResourceAuthorizer,
    SystemGatewayIdentitySecrets,
)
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from custom_messages.enums import TaskActivityStage, TaskActivityType
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _empty_awaiting_keys() -> frozenset[str]:
    return frozenset()


class _StubCollectorSource:
    def __init__(
        self,
        *,
        enabled: bool = True,
        payload: dict[str, Any] | None = None,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._enabled = enabled
        self.payload = payload
        self.error = error
        self.delay_seconds = delay_seconds
        self.calls: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def fetch_conversation_progress(
        self,
        *,
        top_level_task_id: str,
        conversation_id: str | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "top_level_task_id": top_level_task_id,
                "conversation_id": conversation_id,
                "limit": limit,
            }
        )
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return dict(self.payload or {})


class _StubTaskProgressQuery:
    def __init__(
        self,
        *,
        reply: dict[str, Any] | None = None,
        failure_reason: str | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.reply = reply
        self.failure_reason = failure_reason
        self.delay_seconds = delay_seconds
        self.calls: list[dict[str, Any]] = []

    async def query_conversation_progress(
        self,
        *,
        session_key: str,
        conversation_id: str,
        owner_canonical_user_id: str | None,
    ) -> TaskProgressQueryResult:
        self.calls.append(
            {
                "session_key": session_key,
                "conversation_id": conversation_id,
                "owner_canonical_user_id": owner_canonical_user_id,
            }
        )
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.reply is not None:
            return TaskProgressQueryResult(reply=dict(self.reply), failure_reason=None)
        return TaskProgressQueryResult(
            reply=None,
            failure_reason=self.failure_reason or "TeamServicesUnavailable: offline",
        )


class _FakeWebGateway:
    def __init__(
        self,
        config: GatewayInstanceConfig,
        *,
        activity_source: Any = None,
        task_progress_query: Any = None,
    ) -> None:
        self.state_store = GatewayStateStore(config.state.storage.sqlite.path)
        self.session_repository = self.state_store.session_repository
        self.request_repository = self.state_store.request_repository
        self.delivery_repository = self.state_store.delivery_repository
        self.identity_service = SimpleNamespace(
            resolve_web_token=self._resolve_web_token,
            consume_web_invite=lambda _raw: None,
            is_web_chat_user_active=lambda uid: uid in self._active_users,
            get_web_chat_appearance=lambda _uid: None,
        )
        self._private_authorizer = OwnershipPrivateResourceAuthorizer()
        self._secrets = SystemGatewayIdentitySecrets()
        self._tokens: dict[str, Any] = {}
        self._active_users: set[str] = set()
        self.sessions_awaiting_reply: set[str] = set()
        self.activity_source = activity_source
        self.task_progress_query = task_progress_query

    def register_user(self, canonical_user_id: str, display_name: str, token: str) -> None:
        self._active_users.add(canonical_user_id)
        self._tokens[token] = SimpleNamespace(
            user=SimpleNamespace(
                canonical_user_id=canonical_user_id,
                display_name=display_name,
            )
        )

    def _resolve_web_token(self, raw_token: str) -> Any:
        return self._tokens.get(raw_token)


def _gateway_config(tmp_path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="live-progress-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_live",
        timezone="UTC",
    )
    config.gateway.users.enabled = True
    config.state.storage.sqlite.path = str(tmp_path / "instance" / "gateway_state.db")
    return config


def _create_web_session(
    store: GatewayStateStore,
    *,
    session_key: str,
    conversation_id: str,
    owner: str,
) -> None:
    store.session_repository.create_session(
        session_key=session_key,
        conversation_id=conversation_id,
        manager_agent_id="manager-1",
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id=owner,
        chat_id="web-chat",
        thread_id=None,
        owner_canonical_user_id=owner,
    )


def _start_running_request(
    store: GatewayStateStore,
    *,
    correlation_id: str,
    session_key: str,
    conversation_id: str,
    owner: str,
    active_task_id: str,
) -> None:
    store.request_repository.record_request(
        correlation_id=correlation_id,
        session_key=session_key,
        request_kind="user_message",
        request_text="Investigate release metrics",
        conversation_id=conversation_id,
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id=owner,
        active_task_id=active_task_id,
        run_state="running",
    )


@pytest.mark.asyncio
async def test_live_progress_http_auth_owner_scoping_and_idle_fast_path(tmp_path) -> None:
    config = _gateway_config(tmp_path)
    collector = _StubCollectorSource(
        payload={"steps": [], "delegated_total": 0, "delegated_responded": 0}
    )
    tp = _StubTaskProgressQuery(reply={"outcome": "ok", "state": "idle", "children": []})
    gateway = _FakeWebGateway(config, activity_source=collector, task_progress_query=tp)
    gateway.register_user("user-alice", "Alice", "alice-token")
    gateway.register_user("user-bob", "Bob", "bob-token")
    _create_web_session(
        gateway.state_store,
        session_key="website:web-chat:alice-1",
        conversation_id="conv-alice-1",
        owner="user-alice",
    )
    _create_web_session(
        gateway.state_store,
        session_key="website:web-chat:bob-1",
        conversation_id="conv-bob-1",
        owner="user-bob",
    )
    _start_running_request(
        gateway.state_store,
        correlation_id="corr-bob-1",
        session_key="website:web-chat:bob-1",
        conversation_id="conv-bob-1",
        owner="user-bob",
        active_task_id="task-bob-root",
    )

    website = InternalWebsiteInteractiveApp(config, gateway=gateway)
    server = TestServer(website.build_app())
    client = TestClient(server)
    await client.start_server()
    try:
        # Unauthenticated request is rejected with 401.
        unauth = await client.get("/api/web-chat/sessions/website:web-chat:alice-1/live-progress")
        assert unauth.status == 401

        # Sign in as Alice.
        auth = await client.post("/api/web-chat/auth", json={"token": "alice-token"})
        assert auth.status == 200

        # Cross-owner access to Bob's active thread returns 404 and calls zero backends.
        foreign = await client.get("/api/web-chat/sessions/website:web-chat:bob-1/live-progress")
        assert foreign.status == 404
        missing = await client.get("/api/web-chat/sessions/website:web-chat:nope/live-progress")
        assert missing.status == 404

        # Same-owner non-Web-Chat session (e.g. Telegram) also returns 404 with zero backend calls (F7).
        gateway.state_store.session_repository.create_session(
            session_key="telegram:tg-chat-1:alice",
            conversation_id="conv-alice-tg",
            manager_agent_id="manager-1",
            channel_name="telegram",
            user_id="user-alice",
            chat_id="tg-chat-1",
            thread_id=None,
            owner_canonical_user_id="user-alice",
        )
        _start_running_request(
            gateway.state_store,
            correlation_id="corr-alice-tg",
            session_key="telegram:tg-chat-1:alice",
            conversation_id="conv-alice-tg",
            owner="user-alice",
            active_task_id="task-alice-tg-root",
        )
        non_web = await client.get("/api/web-chat/sessions/telegram:tg-chat-1:alice/live-progress")
        assert non_web.status == 404
        assert collector.calls == []
        assert tp.calls == []

        # Alice's idle thread returns active=False immediately with Cache-Control: no-store and zero backend calls.
        idle_resp = await client.get("/api/web-chat/sessions/website:web-chat:alice-1/live-progress")
        assert idle_resp.status == 200
        assert idle_resp.headers.get("Cache-Control") == "no-store"
        idle_data = await idle_resp.json()
        assert idle_data["status"] == "ok"
        assert idle_data["active"] is False
        assert idle_data["source"] == "idle"
        assert idle_data["steps"] == []
        assert idle_data["delegated_total"] == 0
        assert idle_data["delegated_responded"] == 0
        assert collector.calls == []
        assert tp.calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_live_progress_service_skips_tasks_progress_when_no_delegations_and_tracks_sticky_counts(
    tmp_path,
) -> None:
    config = _gateway_config(tmp_path)
    store = GatewayStateStore(config.state.storage.sqlite.path)
    _create_web_session(
        store,
        session_key="website:web-chat:alice-active",
        conversation_id="conv-active",
        owner="user-alice",
    )
    _start_running_request(
        store,
        correlation_id="corr-1",
        session_key="website:web-chat:alice-active",
        conversation_id="conv-active",
        owner="user-alice",
        active_task_id="root-task-1",
    )

    clock = _FakeClock()
    collector = _StubCollectorSource(
        payload={
            "conversation_id": "conv-active",
            "top_level_task_id": "root-task-1",
            "stage": "running",
            "delegated_total": 0,
            "delegated_responded": 0,
            "steps": [
                {
                    "id": "evt-1",
                    "kind": "thinking",
                    "activity_type": "thinking",
                    "stage": "running",
                    "summary": "Reviewing metrics\x00 before deciding.",
                }
            ],
        }
    )
    tp = _StubTaskProgressQuery(
        reply={
            "outcome": "ok",
            "state": "active",
            "root_task_id": "root-task-1",
            "root_state": "in_progress",
            "children": [
                {"task_id": "c1", "state": "in_progress", "queue_status": "running"},
                {"task_id": "c2", "state": "not_started", "queue_status": "queued"},
                {"task_id": "c3", "state": "not_started", "queue_status": "queued"},
            ],
        }
    )
    service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_empty_awaiting_keys,
        activity_source=collector,
        task_progress=tp,
        cache_ttl_seconds=2.0,
        monotonic=clock,
    )

    # Non-delegated turn: queries collector by top_level_task_id only, zero tasks.progress calls (C02, C03, C04).
    snap0 = await service.get_progress(
        session_key="website:web-chat:alice-active",
        owner_canonical_user_id="user-alice",
    )
    assert snap0 is not None
    assert snap0.active is True
    assert snap0.source == "activity_collector"
    assert snap0.steps[0].summary == "Reviewing metrics before deciding."
    assert snap0.delegated_total == 0
    assert snap0.delegated_responded == 0
    assert collector.calls == [
        {"top_level_task_id": "root-task-1", "conversation_id": "conv-active", "limit": 30}
    ]
    assert tp.calls == []

    # Delegation starts: collector reports delegated_total=3 -> gateway calls tasks.progress (0/3).
    clock.advance(2.5)
    collector.payload["delegated_total"] = 3
    collector.payload["delegated_responded"] = 0
    snap_del0 = await service.get_progress(
        session_key="website:web-chat:alice-active",
        owner_canonical_user_id="user-alice",
    )
    assert snap_del0 is not None
    assert snap_del0.source == "merged"
    assert snap_del0.delegated_total == 3
    assert snap_del0.delegated_responded == 0
    assert len(tp.calls) == 1

    # Progress 1/3 -> 3/3 (including finished, failed, cancelled).
    clock.advance(2.5)
    tp.reply["children"][0]["queue_status"] = "finished"
    snap_del1 = await service.get_progress(
        session_key="website:web-chat:alice-active",
        owner_canonical_user_id="user-alice",
    )
    assert snap_del1 is not None
    assert (snap_del1.delegated_total, snap_del1.delegated_responded) == (3, 1)

    clock.advance(2.5)
    tp.reply["children"][1]["queue_status"] = "failed"
    tp.reply["children"][2]["queue_status"] = "cancelled"
    snap_del3 = await service.get_progress(
        session_key="website:web-chat:alice-active",
        owner_canonical_user_id="user-alice",
    )
    assert snap_del3 is not None
    assert (snap_del3.delegated_total, snap_del3.delegated_responded) == (3, 3)

    # Sticky counts (C03): transient tasks.progress failure keeps earlier (3, 3) instead of flipping to collector (3, 0).
    clock.advance(2.5)
    tp.reply = None
    snap_sticky = await service.get_progress(
        session_key="website:web-chat:alice-active",
        owner_canonical_user_id="user-alice",
    )
    assert snap_sticky is not None
    assert (snap_sticky.delegated_total, snap_sticky.delegated_responded) == (3, 3)


@pytest.mark.asyncio
async def test_live_progress_coalesces_concurrent_polls_within_ttl_and_invalidates_on_idle(
    tmp_path,
) -> None:
    config = _gateway_config(tmp_path)
    store = GatewayStateStore(config.state.storage.sqlite.path)
    _create_web_session(
        store,
        session_key="website:web-chat:alice-multi",
        conversation_id="conv-multi",
        owner="user-alice",
    )
    _start_running_request(
        store,
        correlation_id="corr-multi",
        session_key="website:web-chat:alice-multi",
        conversation_id="conv-multi",
        owner="user-alice",
        active_task_id="root-multi",
    )

    clock = _FakeClock()
    collector = _StubCollectorSource(
        delay_seconds=0.05,
        payload={
            "delegated_total": 2,
            "delegated_responded": 1,
            "stage": "waiting",
            "steps": [
                {
                    "id": "s1",
                    "kind": "delegation",
                    "activity_type": "delegated",
                    "stage": "delegating",
                    "summary": "Delegated to specialist.",
                }
            ],
        },
    )
    tp = _StubTaskProgressQuery(
        delay_seconds=0.05,
        reply={
            "outcome": "ok",
            "state": "active",
            "root_task_id": "root-multi",
            "children": [
                {"task_id": "c1", "state": "completed", "queue_status": "finished"},
                {"task_id": "c2", "state": "in_progress", "queue_status": "running"},
            ],
        },
    )
    service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_empty_awaiting_keys,
        activity_source=collector,
        task_progress=tp,
        cache_ttl_seconds=2.0,
        monotonic=clock,
    )

    # 5 concurrent tabs polling simultaneously share ONE collector call and ONE tasks.progress call (C04).
    results = await asyncio.gather(
        *[
            service.get_progress(
                session_key="website:web-chat:alice-multi",
                owner_canonical_user_id="user-alice",
            )
            for _ in range(5)
        ]
    )
    assert len(collector.calls) == 1
    assert len(tp.calls) == 1
    assert all(r is not None and (r.delegated_total, r.delegated_responded) == (2, 1) for r in results)

    # Another poll inside the 2s TTL hits the cache without extra backend calls.
    clock.advance(1.0)
    cached_result = await service.get_progress(
        session_key="website:web-chat:alice-multi",
        owner_canonical_user_id="user-alice",
    )
    assert cached_result is not None and cached_result.delegated_total == 2
    assert len(collector.calls) == 1
    assert len(tp.calls) == 1

    # Finishing the request immediately returns active=False even within the TTL.
    store.request_repository.finish_request("corr-multi")
    idle = await service.get_progress(
        session_key="website:web-chat:alice-multi",
        owner_canonical_user_id="user-alice",
    )
    assert idle is not None
    assert idle.active is False
    assert idle.source == "idle"


@pytest.mark.asyncio
async def test_live_progress_fallback_when_collector_disabled_or_unreachable(tmp_path) -> None:
    config = _gateway_config(tmp_path)
    store = GatewayStateStore(config.state.storage.sqlite.path)
    _create_web_session(
        store,
        session_key="website:web-chat:alice-fb",
        conversation_id="conv-fb",
        owner="user-alice",
    )
    _start_running_request(
        store,
        correlation_id="corr-fb",
        session_key="website:web-chat:alice-fb",
        conversation_id="conv-fb",
        owner="user-alice",
        active_task_id="root-fb",
    )

    failing_collector = _StubCollectorSource(error=RuntimeError("collector down"))
    tp = _StubTaskProgressQuery(
        reply={
            "outcome": "ok",
            "state": "active",
            "root_task_id": "root-fb",
            "root_state": "in_progress",
            "plan_phase": "Compare benchmark results",
            "last_activity": "Synthesizing findings",
            "children": [
                {"task_id": "c1", "state": "completed", "queue_status": "finished"},
                {"task_id": "c2", "state": "in_progress", "queue_status": "running"},
                {"task_id": "c3", "state": "not_started", "queue_status": "queued"},
            ],
        }
    )
    service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_empty_awaiting_keys,
        activity_source=failing_collector,
        task_progress=tp,
        cache_ttl_seconds=0.0,
    )

    fallback = await service.get_progress(
        session_key="website:web-chat:alice-fb",
        owner_canonical_user_id="user-alice",
    )
    assert fallback is not None
    assert fallback.active is True
    assert fallback.source == "tasks_progress"
    assert fallback.delegated_total == 3
    assert fallback.delegated_responded == 1
    assert [s.summary for s in fallback.steps] == [
        "Compare benchmark results",
        "Synthesizing findings",
    ]

    # When both collector (disabled) and tasks.progress (unavailable) fail, return active=True gracefully.
    disabled_service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_empty_awaiting_keys,
        activity_source=_StubCollectorSource(enabled=False),
        task_progress=_StubTaskProgressQuery(reply=None),
        cache_ttl_seconds=0.0,
    )
    unavailable = await disabled_service.get_progress(
        session_key="website:web-chat:alice-fb",
        owner_canonical_user_id="user-alice",
    )
    assert unavailable is not None
    assert unavailable.active is True
    assert unavailable.source == "unavailable"
    assert unavailable.steps == ()
    assert unavailable.delegated_total == 0


@pytest.mark.asyncio
async def test_http_gateway_activity_source_round_trips_real_activity_collector(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "user-secret")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "ingest-secret")
    config = GatewayInstanceConfig.create(
        instance_name="e2e-collector",
        instance_root=str(tmp_path / "instance"),
        team_id="team_e2e",
        timezone="UTC",
    )
    config.activity_collector.storage.sqlite.path = str(
        tmp_path / "instance" / "collector.db"
    )
    async with RunningTelemetryCollector(config) as collector:
        client = collector.client
        assert client is not None
        source = HttpGatewayActivitySource(
            base_url=collector.base_url,
            token="user-secret",
            connect_timeout_seconds=2.0,
            request_timeout_seconds=5.0,
        )
        try:
            now = datetime.now(timezone.utc).isoformat()
            ingest_resp = await client.post(
                "/api/activity/events",
                headers={"Authorization": "Bearer ingest-secret"},
                json=TaskActivityEvent(
                    activity_event_id="evt-e2e-think",
                    created_at=now,
                    sequence=1,
                    team_id="team_e2e",
                    manager_agent_id="lead-1",
                    manager_name="Lisa",
                    top_level_task_id="root-e2e",
                    task_id="root-e2e",
                    conversation_id="conv-e2e",
                    agent_id="lead-1",
                    agent_name="Lisa",
                    named_agent_type="TeamArchitect",
                    activity_type=TaskActivityType.THINKING,
                    stage=TaskActivityStage.RUNNING,
                    summary="Checking deployment status.",
                    user_visible=False,
                ).model_dump(mode="json"),
            )
            assert ingest_resp.status == 202
            payload = await source.fetch_conversation_progress(
                top_level_task_id="root-e2e",
                conversation_id="conv-e2e",
                limit=20,
            )
            assert payload["top_level_task_id"] == "root-e2e"
            assert len(payload["steps"]) == 1
            assert payload["steps"][0]["summary"] == "Checking deployment status."
            assert payload["steps"][0]["kind"] == "thinking"
        finally:
            await source.close()


@pytest.mark.asyncio
async def test_task_progress_service_query_conversation_progress() -> None:
    calls: list[tuple[str, dict[str, Any], str | None]] = []

    class _TeamCommands:
        def __init__(self, reply: Any = None, error: Exception | None = None) -> None:
            self.reply = reply
            self.error = error

        async def request(self, kind: str, body: dict[str, Any], *, person_id=None, attempts=1):
            calls.append((kind, dict(body), person_id))
            if self.error is not None:
                raise self.error
            return self.reply

    team_commands = _TeamCommands(
        reply={"outcome": "ok", "state": "active", "root_task_id": "r1", "children": []}
    )
    svc = GatewayTaskProgressService(
        settings=GatewayTaskProgressSettings(
            default_session_key="s1",
            default_owner_canonical_user_id="user-alice",
        ),
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        request_context=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_id="mgr"),  # type: ignore[arg-type]
        id_generator=SimpleNamespace(),  # type: ignore[arg-type]
        local_responses=SimpleNamespace(),  # type: ignore[arg-type]
        team_commands=team_commands,  # type: ignore[arg-type]
        delivery_refs=SimpleNamespace(ref=lambda sk: f"ref:{sk}"),
    )
    result = await svc.query_conversation_progress(
        session_key="website:web-chat:s1",
        conversation_id="conv-1",
        owner_canonical_user_id="user-alice",
    )
    assert result == TaskProgressQueryResult(
        reply={"outcome": "ok", "state": "active", "root_task_id": "r1", "children": []},
        failure_reason=None,
    )
    assert calls == [
        (
            "tasks.progress",
            {"conversation_id": "conv-1", "delivery_ref": "ref:website:web-chat:s1"},
            "user-alice",
        )
    ]

    team_commands.error = TeamServicesUnavailable("offline")
    failed = await svc.query_conversation_progress(
        session_key="website:web-chat:s1",
        conversation_id="conv-1",
        owner_canonical_user_id="user-alice",
    )
    assert failed.reply is None
    assert failed.failure_reason == "TeamServicesUnavailable: offline"


@pytest.mark.asyncio
async def test_live_progress_ignores_tasks_progress_reply_for_different_root_task(
    tmp_path,
) -> None:
    """C14: ignore tasks.progress replies for another open root in the same conversation."""

    config = _gateway_config(tmp_path)
    store = GatewayStateStore(config.state.storage.sqlite.path)
    _create_web_session(
        store,
        session_key="website:web-chat:alice-sched",
        conversation_id="conv-sched",
        owner="user-alice",
    )
    _start_running_request(
        store,
        correlation_id="corr-mine",
        session_key="website:web-chat:alice-sched",
        conversation_id="conv-sched",
        owner="user-alice",
        active_task_id="root-mine",
    )

    clock = _FakeClock()
    collector = _StubCollectorSource(
        payload={
            "conversation_id": "conv-sched",
            "top_level_task_id": "root-mine",
            "stage": "waiting",
            "delegated_total": 1,
            "delegated_responded": 0,
            "steps": [
                {
                    "id": "evt-mine",
                    "kind": "delegation",
                    "activity_type": "delegated",
                    "stage": "delegating",
                    "summary": "Delegated to researcher.",
                }
            ],
        }
    )
    other_root_reply = {
        "outcome": "ok",
        "state": "active",
        "root_task_id": "root-OTHER",
        "root_state": "in_progress",
        "plan_phase": "Scheduled digest from another root",
        "children": [
            {"task_id": f"other-{i}", "state": "completed", "queue_status": "finished"}
            for i in range(5)
        ],
    }
    tp = _StubTaskProgressQuery(reply=other_root_reply)
    service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_empty_awaiting_keys,
        activity_source=collector,
        task_progress=tp,
        cache_ttl_seconds=0.0,
        monotonic=clock,
    )

    snap = await service.get_progress(
        session_key="website:web-chat:alice-sched",
        owner_canonical_user_id="user-alice",
    )
    assert snap is not None
    assert snap.top_level_task_id == "root-mine"
    assert snap.source == "activity_collector"
    assert (snap.delegated_total, snap.delegated_responded) == (1, 0)
    assert [s.summary for s in snap.steps] == ["Delegated to researcher."]

    # Once tasks.progress answers for root-mine (2, 1), a subsequent mismatch keeps sticky (2, 1).
    tp.reply = {
        "outcome": "ok",
        "state": "active",
        "root_task_id": "root-mine",
        "root_state": "in_progress",
        "children": [
            {"task_id": "c1", "state": "completed", "queue_status": "finished"},
            {"task_id": "c2", "state": "in_progress", "queue_status": "running"},
        ],
    }
    snap_match = await service.get_progress(
        session_key="website:web-chat:alice-sched",
        owner_canonical_user_id="user-alice",
    )
    assert snap_match is not None
    assert snap_match.source == "merged"
    assert (snap_match.delegated_total, snap_match.delegated_responded) == (2, 1)

    tp.reply = other_root_reply
    snap_after = await service.get_progress(
        session_key="website:web-chat:alice-sched",
        owner_canonical_user_id="user-alice",
    )
    assert snap_after is not None
    assert snap_after.source == "activity_collector"
    assert (snap_after.delegated_total, snap_after.delegated_responded) == (2, 1)

    # Even when collector is unreachable, a mismatched tasks.progress root must not supply fallback steps.
    collector.error = RuntimeError("collector offline")
    snap_down = await service.get_progress(
        session_key="website:web-chat:alice-sched",
        owner_canonical_user_id="user-alice",
    )
    assert snap_down is not None
    assert snap_down.source == "unavailable"
    assert snap_down.steps == ()
    assert (snap_down.delegated_total, snap_down.delegated_responded) == (2, 1)


@pytest.mark.asyncio
async def test_live_progress_throttles_outage_warnings_and_logs_recovery_once(
    tmp_path, caplog
) -> None:
    """C15: throttle repeated outage warnings to once per cooldown and log recovery once at info."""

    config = _gateway_config(tmp_path)
    store = GatewayStateStore(config.state.storage.sqlite.path)
    _create_web_session(
        store,
        session_key="website:web-chat:alice-log",
        conversation_id="conv-log",
        owner="user-alice",
    )
    _start_running_request(
        store,
        correlation_id="corr-log",
        session_key="website:web-chat:alice-log",
        conversation_id="conv-log",
        owner="user-alice",
        active_task_id="root-log",
    )

    clock = _FakeClock()
    collector = _StubCollectorSource(error=RuntimeError("collector down"))
    tp = _StubTaskProgressQuery(reply=None, failure_reason="TeamCommandRefused: access denied")
    logger = logging.getLogger("test.web_chat_live_progress.c15")
    service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_empty_awaiting_keys,
        activity_source=collector,
        task_progress=tp,
        cache_ttl_seconds=0.0,
        monotonic=clock,
        logger=logger,
    )

    with caplog.at_level(logging.DEBUG, logger=logger.name):
        for _ in range(5):
            await service.get_progress(
                session_key="website:web-chat:alice-log",
                owner_canonical_user_id="user-alice",
            )
            clock.advance(2.0)

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        # Only one warning for collector and one warning for tasks.progress across 5 polls,
        # and the tasks.progress warning preserves the real underlying reason (C15, C17).
        assert len(warnings) == 2
        assert any("TeamCommandRefused: access denied" in r.getMessage() for r in warnings)

        # Recover both backends: one info log per backend, then none on subsequent healthy poll.
        collector.error = None
        collector.payload = {
            "delegated_total": 1,
            "delegated_responded": 0,
            "stage": "running",
            "steps": [],
        }
        tp.reply = {
            "outcome": "ok",
            "state": "active",
            "root_task_id": "root-log",
            "children": [{"task_id": "c1", "state": "in_progress", "queue_status": "running"}],
        }
        await service.get_progress(
            session_key="website:web-chat:alice-log",
            owner_canonical_user_id="user-alice",
        )
        await service.get_progress(
            session_key="website:web-chat:alice-log",
            owner_canonical_user_id="user-alice",
        )
        recovered_infos = [
            r
            for r in caplog.records
            if r.levelno == logging.INFO and "recovered" in r.getMessage()
        ]
        assert len(recovered_infos) == 2

    # Non-ok tasks.progress reply logs at DEBUG with outcome.
    tp_logger = logging.getLogger("test.task_progress.c15")

    class _NonOkCommands:
        async def request(self, kind: str, body: dict[str, Any], *, person_id=None, attempts=1):
            return {"outcome": "not_found"}

    svc = GatewayTaskProgressService(
        settings=GatewayTaskProgressSettings(
            default_session_key="s1",
            default_owner_canonical_user_id="user-alice",
        ),
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        request_context=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_id="mgr"),  # type: ignore[arg-type]
        id_generator=SimpleNamespace(),  # type: ignore[arg-type]
        local_responses=SimpleNamespace(),  # type: ignore[arg-type]
        team_commands=_NonOkCommands(),  # type: ignore[arg-type]
        logger=tp_logger,
    )
    with caplog.at_level(logging.DEBUG, logger=tp_logger.name):
        non_ok = await svc.query_conversation_progress(
            session_key="website:web-chat:s1",
            conversation_id="conv-1",
            owner_canonical_user_id="user-alice",
        )
        assert non_ok.reply is None
        assert non_ok.failure_reason == "outcome=not_found"
    assert any(
        r.levelno == logging.DEBUG and "outcome=not_found" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_live_progress_skips_awaiting_lookup_when_running_and_keys_in_flight_by_root(
    tmp_path,
) -> None:
    """F3 & F5: skip awaiting_reply_session_keys when running exists; separate in-flight tasks by root."""

    config = _gateway_config(tmp_path)
    store = GatewayStateStore(config.state.storage.sqlite.path)
    _create_web_session(
        store,
        session_key="website:web-chat:alice-f35",
        conversation_id="conv-f35",
        owner="user-alice",
    )
    _start_running_request(
        store,
        correlation_id="corr-root-1",
        session_key="website:web-chat:alice-f35",
        conversation_id="conv-f35",
        owner="user-alice",
        active_task_id="root-1",
    )

    awaiting_calls = 0

    async def _awaiting_keys() -> frozenset[str]:
        nonlocal awaiting_calls
        awaiting_calls += 1
        return frozenset()

    gate_root_1 = asyncio.Event()
    started_root_1 = asyncio.Event()

    class _RootAwareCollector:
        enabled = True

        def __init__(self) -> None:
            self.roots: list[str] = []

        async def fetch_conversation_progress(
            self,
            *,
            top_level_task_id: str,
            conversation_id: str | None = None,
            limit: int = 30,
        ) -> dict[str, Any]:
            self.roots.append(top_level_task_id)
            if top_level_task_id == "root-1":
                started_root_1.set()
                await gate_root_1.wait()
            return {
                "top_level_task_id": top_level_task_id,
                "stage": "running",
                "delegated_total": 0,
                "delegated_responded": 0,
                "steps": [
                    {
                        "id": f"step-{top_level_task_id}",
                        "kind": "thinking",
                        "activity_type": "thinking",
                        "stage": "running",
                        "summary": f"Working on {top_level_task_id}",
                    }
                ],
            }

    collector = _RootAwareCollector()
    service = WebChatLiveProgressService(
        session_repository=store.session_repository,
        request_repository=store.request_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_live",
        awaiting_reply_session_keys=_awaiting_keys,
        activity_source=collector,
        task_progress=_StubTaskProgressQuery(reply=None),
        cache_ttl_seconds=0.0,
    )

    # Start poll for root-1 while it pauses on gate_root_1.
    poll_1 = asyncio.create_task(
        service.get_progress(
            session_key="website:web-chat:alice-f35",
            owner_canonical_user_id="user-alice",
        )
    )
    await started_root_1.wait()
    assert awaiting_calls == 0, "F3: awaiting_reply_session_keys must not run when a running request exists"

    # Rapid follow-up request root-2 starts while root-1 fetch is still in flight (F5).
    store.request_repository.finish_request("corr-root-1")
    _start_running_request(
        store,
        correlation_id="corr-root-2",
        session_key="website:web-chat:alice-f35",
        conversation_id="conv-f35",
        owner="user-alice",
        active_task_id="root-2",
    )
    snap_2 = await service.get_progress(
        session_key="website:web-chat:alice-f35",
        owner_canonical_user_id="user-alice",
    )
    assert snap_2 is not None
    assert snap_2.top_level_task_id == "root-2"
    assert snap_2.steps[0].summary == "Working on root-2"

    gate_root_1.set()
    snap_1 = await poll_1
    assert snap_1 is not None
    assert snap_1.top_level_task_id == "root-1"
    assert collector.roots == ["root-1", "root-2"]
    assert awaiting_calls == 0

    # Once idle (running is None), awaiting_reply_session_keys IS consulted (off the event loop).
    store.request_repository.finish_request("corr-root-2")
    idle = await service.get_progress(
        session_key="website:web-chat:alice-f35",
        owner_canonical_user_id="user-alice",
    )
    assert idle is not None and idle.active is False
    assert awaiting_calls == 1


def test_parse_collector_steps_collapses_consecutive_waiting_on_agent_before_cap() -> None:
    """Feature 4(d): gateway parser collapses consecutive waiting_on_agent steps keeping earliest created_at."""

    from assistant_gateway.application.web_chat_live_progress import _parse_collector_steps

    raw_steps = [
        {
            "id": f"step-{idx}",
            "kind": "step",
            "activity_type": "tool_phase",
            "stage": "running",
            "summary": f"Step {idx}",
            "created_at": f"2026-12-13T04:00:{idx:02d}+00:00",
        }
        for idx in range(29)
    ] + [
        {
            "id": "wait-earliest",
            "kind": "delegation",
            "activity_type": "waiting_on_agent",
            "stage": "waiting",
            "summary": "Waiting on delegated work to complete.",
            "created_at": "2026-12-13T04:01:00+00:00",
        },
        {
            "id": "wait-duplicate",
            "kind": "delegation",
            "activity_type": "waiting_on_agent",
            "stage": "waiting",
            "summary": "Waiting on delegated work to complete.",
            "created_at": "2026-12-13T04:01:05+00:00",
        },
    ]

    parsed = _parse_collector_steps(raw_steps)
    assert len(parsed) == 30
    assert parsed[0].id == "step-0"
    assert parsed[-1].id == "wait-earliest"
    assert parsed[-1].created_at == "2026-12-13T04:01:00+00:00"


def test_parse_collector_steps_coalesces_consecutive_thinking_chunks_between_tool_steps() -> None:
    """Consecutive thinking chunks merge into one flowing step keeping earliest id/created_at."""

    from assistant_gateway.application.web_chat_live_progress import (
        LIVE_PROGRESS_THINKING_MAX_CHARS,
        _parse_collector_steps,
    )

    raw_steps = [
        {
            "id": "t-1",
            "kind": "thinking",
            "activity_type": "thinking",
            "stage": "running",
            "summary": "I'm",
            "created_at": "2026-12-18T05:00:01+00:00",
        },
        {
            "id": "t-2",
            "kind": "thinking",
            "activity_type": "thinking",
            "stage": "running",
            "summary": "going to save the PNG locally.",
            "created_at": "2026-12-18T05:00:02+00:00",
        },
        {
            "id": "tool-1",
            "kind": "step",
            "activity_type": "tool_phase",
            "stage": "running",
            "summary": "Researching references.",
            "created_at": "2026-12-18T05:00:03+00:00",
        },
        {
            "id": "t-3",
            "kind": "thinking",
            "activity_type": "thinking",
            "stage": "running",
            "summary": "I've saved the",
            "created_at": "2026-12-18T05:00:04+00:00",
        },
        {
            "id": "t-4",
            "kind": "thinking",
            "activity_type": "thinking",
            "stage": "running",
            "summary": "file and will send it now.",
            "created_at": "2026-12-18T05:00:05+00:00",
        },
    ]

    parsed = _parse_collector_steps(raw_steps)
    assert [step.id for step in parsed] == ["t-1", "tool-1", "t-3"]
    assert parsed[0].summary == "I'm going to save the PNG locally."
    assert parsed[0].created_at == "2026-12-18T05:00:01+00:00"
    assert parsed[1].summary == "Researching references."
    assert parsed[2].summary == "I've saved the file and will send it now."

    # Long uninterrupted thinking runs keep the latest thoughts bounded within the cap.
    long_chunks = [
        {
            "id": f"long-{idx}",
            "kind": "thinking",
            "activity_type": "thinking",
            "stage": "running",
            "summary": f"Chunk {idx} " + ("analysis " * 25),
        }
        for idx in range(12)
    ]
    coalesced = _parse_collector_steps(long_chunks)
    assert len(coalesced) == 1
    assert coalesced[0].id == "long-0"
    assert len(coalesced[0].summary) <= LIVE_PROGRESS_THINKING_MAX_CHARS
    assert coalesced[0].summary.startswith("… ")
    assert "Chunk 11" in coalesced[0].summary
