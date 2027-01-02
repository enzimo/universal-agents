"""Unit and integration tests for the external /api/workspace/* API."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
import pytest

from assistant_gateway.application.identity_service import (
    GatewayIdentityService,
    GatewayIdentitySettings,
)
from assistant_gateway.application.website_application import WEB_CHAT_CHAT_ID
from assistant_gateway.application.website_services import (
    WebsiteIdentityApplication,
    WebsiteIdentitySettings,
)
from assistant_gateway.interactive_apps.website_handlers.workspace_auth import (
    WORKSPACE_BEARER_PREFIX,
    WorkspaceAuthSupport,
    WorkspaceSessionCapacityError,
    WorkspaceSessionStore,
)
from assistant_gateway.store import GatewayStateStore
from runtime_settings.instance_config import GatewayInstanceConfig
from tests.people_directory_support import people_directory
from tests.test_gateway_identity_service import (
    _DeterministicSecrets,
    _FixedClock,
    _RoleAuthorizer,
)


class _MutableClock:
    def __init__(self, current: datetime) -> None:
        self.current = current

    def now_utc(self) -> datetime:
        return self.current


class _StaticBootstrapSource:
    def __init__(self, token: str | None) -> None:
        self._token = token

    def read(self) -> str | None:
        return self._token


def _identity_stack(
    tmp_path: Path,
    *,
    bootstrap_token: str | None = "bootstrap_secret_token",
    clock: _MutableClock | None = None,
) -> tuple[
    GatewayStateStore,
    GatewayIdentityService,
    WebsiteIdentityApplication,
    _MutableClock,
]:
    active_clock = clock or _MutableClock(_FixedClock().now_utc())
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    people_sync, _ = people_directory(
        tmp_path,
        store.identity_repository,
        team_id="team_test",
        clock=active_clock,
    )
    service = GatewayIdentityService(
        repository=store.identity_repository,
        unit_of_work_factory=store,
        authorizer=_RoleAuthorizer(),
        secrets=_DeterministicSecrets(),
        clock=active_clock,
        settings=GatewayIdentitySettings(
            enabled=True,
            allow_newuser_registration=False,
            web_user_tokens_enabled=True,
            web_user_token_ttl_days=30,
            web_user_invite_ttl_seconds=3600,
            link_code_ttl_seconds=600,
            default_timezone="UTC",
            team_id="team_test",
            web_chat_url="http://127.0.0.1:18500/webchat",
        ),
        people_directory=people_sync,
    )
    website_identity = WebsiteIdentityApplication(
        identity=service,
        bootstrap_tokens=_StaticBootstrapSource(bootstrap_token),
        settings=WebsiteIdentitySettings(
            bootstrap_canonical_user_id="user_bootstrap",
            bootstrap_display_name="Bootstrap Admin",
        ),
    )
    return store, service, website_identity, active_clock


def _register_user(
    store: GatewayStateStore,
    *,
    canonical_user_id: str,
    display_name: str,
    role: str = "member",
) -> None:
    with store.identity_unit_of_work() as uow:
        uow.identity.create_gateway_user(
            canonical_user_id=canonical_user_id,
            display_name=display_name,
            timezone="UTC",
        )
        uow.identity.create_team_membership(
            canonical_user_id=canonical_user_id,
            team_id="team_test",
            role=role,
        )
        uow.commit()


def test_workspace_api_config_gate_is_off_by_default(tmp_path: Path) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="workspace-default-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
    )
    assert config.interactive_apps.internal_website.workspace_api.enabled is False


def test_auth_workspace_token_discriminates_user_bootstrap_and_preserves_invite(
    tmp_path: Path,
) -> None:
    store, service, website_identity, clock = _identity_stack(tmp_path)
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")

    issued = service.issue_web_token(canonical_user_id="user_alpha", label="Primary")
    assert issued is not None

    # Create a one-time browser invite for user_alpha.
    invite_raw = "uainvite_one_time_code"
    store.identity_repository.create_web_user_invite(
        invite_hash=service.hash_secret(invite_raw),
        canonical_user_id="user_alpha",
        label="Browser invite",
        expires_at_utc=(clock.now_utc() + timedelta(hours=1)).isoformat(),
        created_by_canonical_user_id="user_alpha",
    )

    # 1. Valid permanent user token succeeds and carries source_token_id.
    user_identity = website_identity.authenticate_workspace_token(issued.raw_token)
    assert user_identity is not None
    assert user_identity.auth_kind == "user"
    assert user_identity.credential_kind == "user_token"
    assert user_identity.canonical_user_id == "user_alpha"
    assert user_identity.source_token_id == issued.record.token_id

    # 2. Bootstrap token is identified as bootstrap_token (so HTTP layer returns 403).
    boot_identity = website_identity.authenticate_workspace_token("bootstrap_secret_token")
    assert boot_identity is not None
    assert boot_identity.auth_kind == "bootstrap"
    assert boot_identity.credential_kind == "bootstrap_token"

    # 3. Invalid token returns None.
    assert website_identity.authenticate_workspace_token("invalid_token") is None

    # 4. Invite code returns None AND is NOT consumed, so browser Web Chat auth still succeeds.
    assert website_identity.authenticate_workspace_token(invite_raw) is None
    browser_invite = website_identity.authenticate_web_chat_token(invite_raw)
    assert browser_invite is not None
    assert browser_invite.credential_kind == "invite"
    assert browser_invite.enrollment_required is True


def test_auth_token_active_check_is_read_only_and_detects_revocation_and_expiry(
    tmp_path: Path,
) -> None:
    store, service, website_identity, clock = _identity_stack(tmp_path)
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha")
    issued = service.issue_web_token(canonical_user_id="user_alpha", label="CLI")
    assert issued is not None

    before = store.list_web_user_tokens("user_alpha", status="active")[0]
    assert before.last_used_at_utc is None

    assert (
        website_identity.is_workspace_token_active("user_alpha", issued.record.token_id)
        is True
    )
    after = store.list_web_user_tokens("user_alpha", status="active")[0]
    assert after.last_used_at_utc is None

    # Advancing past token TTL marks it inactive without DB writes.
    clock.current = clock.current + timedelta(days=31)
    assert (
        website_identity.is_workspace_token_active("user_alpha", issued.record.token_id)
        is False
    )

    # Reset clock, then revoke the token explicitly.
    clock.current = _FixedClock().now_utc()
    assert (
        website_identity.is_workspace_token_active("user_alpha", issued.record.token_id)
        is True
    )
    assert store.revoke_web_user_token(issued.record.token_id, canonical_user_id="user_alpha") is True
    assert (
        website_identity.is_workspace_token_active("user_alpha", issued.record.token_id)
        is False
    )


def test_auth_session_store_caps_isolation_hashing_and_revocation() -> None:
    now = [1_700_000_000.0]
    store = WorkspaceSessionStore(
        ttl_seconds=600,
        max_sessions=4,
        max_sessions_per_user=2,
        clock=lambda: now[0],
    )

    tok_a1, sess_a1 = store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_src_1",
    )
    assert tok_a1.startswith(WORKSPACE_BEARER_PREFIX)
    # Raw bearer token is never stored as a dict key.
    assert tok_a1 not in store._sessions
    assert sess_a1.source_token_id == "tok_src_1"

    now[0] += 1
    tok_a2, _ = store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_src_1",
    )
    now[0] += 1
    tok_b1, _ = store.issue(
        canonical_user_id="user_beta",
        display_name="User Beta",
        source_token_id="tok_src_b",
    )
    now[0] += 1
    tok_b2, _ = store.issue(
        canonical_user_id="user_beta",
        display_name="User Beta",
        source_token_id="tok_src_b",
    )

    # User Alpha issuing a 3rd session evicts ONLY Alpha's oldest (tok_a1), never Beta's.
    now[0] += 1
    tok_a3, _ = store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_src_1",
    )
    assert store.lookup(tok_a1) is None
    assert store.lookup(tok_a2) is not None
    assert store.lookup(tok_a3) is not None
    assert store.lookup(tok_b1) is not None
    assert store.lookup(tok_b2) is not None

    # Store is now at global cap (4). User Gamma cannot evict Alpha or Beta.
    with pytest.raises(WorkspaceSessionCapacityError):
        store.issue(
            canonical_user_id="user_gamma",
            display_name="User Gamma",
            source_token_id="tok_src_g",
        )
    assert store.lookup(tok_a2) is not None
    assert store.lookup(tok_b1) is not None

    # Revoking source_token_id invalidates every session issued from that UA token.
    assert store.revoke_source_token("user_alpha", "tok_src_1") == 2
    assert store.lookup(tok_a2) is None
    assert store.lookup(tok_a3) is None
    assert store.lookup(tok_b1) is not None

    # Expiry clears sessions cleanly.
    now[0] += 700
    assert store.lookup(tok_b1) is None
    assert store.lookup(tok_b2) is None


def test_auth_support_bearer_only_and_owner_verified_route_context() -> None:
    store = WorkspaceSessionStore(ttl_seconds=600)
    tok_alpha, _ = store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_1",
    )
    active_flag = {"active": True}
    revoked_users: list[str] = []

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda uid: active_flag["active"],
            is_workspace_token_active=lambda uid, tid: active_flag["active"],
        ),
        access_inbox=SimpleNamespace(
            person=lambda uid: SimpleNamespace(roles=("owner",))
            if uid == "user_alpha"
            else None
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **kwargs: (
                [SimpleNamespace(session_key="website:web-chat:alpha-1")]
                if kwargs.get("owner_canonical_user_id") == "user_alpha"
                else []
            ),
            can_access_web_chat_session=lambda **kwargs: (
                kwargs.get("session_key") == "website:web-chat:alpha-1"
                and kwargs.get("owner_canonical_user_id") == "user_alpha"
                and kwargs.get("allow_missing") is False
            ),
            get_session_details=lambda key: (
                SimpleNamespace(channel_name="website", chat_id=WEB_CHAT_CHAT_ID)
                if key == "website:web-chat:alpha-1"
                else None
            ),
        ),
    )
    auth = WorkspaceAuthSupport(
        application=fake_app,  # type: ignore[arg-type]
        sessions=store,
        on_session_revoked=revoked_users.append,
    )

    # Cookie or X-Web-Chat-Session alone is ignored and rejected with 401.
    cookie_req = SimpleNamespace(
        headers={"X-Web-Chat-Session": tok_alpha},
        cookies={"ua_web_chat_session": tok_alpha},
    )
    assert auth.extract_bearer_token(cookie_req) == ""  # type: ignore[arg-type]
    with pytest.raises(web.HTTPUnauthorized):
        auth.require_workspace_session(cookie_req)  # type: ignore[arg-type]

    # Valid Authorization: Bearer succeeds.
    bearer_req = SimpleNamespace(
        headers={"Authorization": f"Bearer {tok_alpha}"},
        cookies={},
        get=lambda *_args, **_kwargs: None,
    )
    web_sess = auth.require_workspace_session(bearer_req)  # type: ignore[arg-type]
    assert web_sess.canonical_user_id == "user_alpha"
    assert auth.resolve_roles("user_alpha") == ("owner",)

    # Default session key returns existing thread for Alpha and None (no fabrication) for Beta.
    assert auth.default_session_key("user_alpha") == "website:web-chat:alpha-1"
    assert auth.default_session_key("user_beta") is None

    # Route context uses chat_id="web-chat" and rejects foreign/missing session keys with 404.
    ctx = auth.permission_api_context(
        bearer_req,  # type: ignore[arg-type]
        web_sess,
        session_key="website:web-chat:alpha-1",
    )
    assert ctx.chat_id == WEB_CHAT_CHAT_ID
    assert ctx.canonical_user_id == "user_alpha"
    with pytest.raises(web.HTTPNotFound):
        auth.permission_api_context(
            bearer_req,  # type: ignore[arg-type]
            web_sess,
            session_key="website:web-chat:other",
        )

    # Underlying token becoming inactive revokes the workspace session immediately on recheck.
    active_flag["active"] = False
    with pytest.raises(web.HTTPUnauthorized):
        auth.require_workspace_session(bearer_req, force_token_recheck=True)  # type: ignore[arg-type]
    assert store.lookup(tok_alpha) is None
    assert revoked_users == ["user_alpha"]


@pytest.mark.parametrize("checked_active", [True, False, None])
def test_auth_require_workspace_session_middleware_and_scheduled_recheck(
    tmp_path: Path,
    checked_active: bool | None,
) -> None:
    """Verify off-loop middleware verdicts avoid loop DB I/O and scheduled rechecks isolate tokens (C09/C10/C11)."""

    from assistant_gateway.interactive_apps.website_handlers.off_loop import (
        CHECKED_PERSON_KEY,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_auth import (
        WORKSPACE_STANDING_KEY,
        _token_digest,
    )

    store, service, website_identity, _clock = _identity_stack(tmp_path)
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    tok_one = service.issue_web_token(canonical_user_id="user_alpha", label="Device 1")
    tok_two = service.issue_web_token(canonical_user_id="user_alpha", label="Device 2")
    assert tok_one is not None and tok_two is not None

    now = [1_700_000_000.0]
    session_store = WorkspaceSessionStore(ttl_seconds=3600, clock=lambda: now[0])
    # Fail-closed check: empty source_token_id is rejected at issue time.
    with pytest.raises(ValueError, match="source_token_id"):
        session_store.issue(
            canonical_user_id="user_alpha",
            display_name="User Alpha",
            source_token_id="",
        )

    bearer_1, _ = session_store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id=tok_one.record.token_id,
    )
    bearer_2, _ = session_store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id=tok_two.record.token_id,
    )

    db_calls: list[str] = []

    class _CountingIdentity:
        def is_web_chat_user_active(self, uid: str) -> bool:
            db_calls.append(f"user:{uid}")
            return website_identity.is_web_chat_user_active(uid)

        def is_workspace_token_active(self, uid: str, tid: str) -> bool:
            db_calls.append(f"token:{uid}:{tid}")
            return website_identity.is_workspace_token_active(uid, tid)

    revoked_users: list[str] = []
    fake_app = SimpleNamespace(
        identity=_CountingIdentity(),
        access_inbox=SimpleNamespace(person=lambda uid: SimpleNamespace(roles=("owner",))),
        sessions=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(
        application=fake_app,  # type: ignore[arg-type]
        sessions=session_store,
        token_recheck_interval_seconds=60.0,
        on_session_revoked=revoked_users.append,
        clock=lambda: now[0],
    )

    class _FakeReq(dict):
        def __init__(self, token: str, path: str = "/api/workspace/inbox") -> None:
            super().__init__()
            self.headers = {"Authorization": f"Bearer {token}"}
            self.cookies: dict[str, str] = {}
            self.path = path

    req1 = _FakeReq(bearer_1)
    # Browser CHECKED_PERSON_KEY must never be trusted by require_workspace_session (C12).
    req1[CHECKED_PERSON_KEY] = ("user_alpha", True)
    if checked_active is not None:
        req1[WORKSPACE_STANDING_KEY] = (_token_digest(bearer_1), checked_active)

    if checked_active is False:
        with pytest.raises(web.HTTPUnauthorized):
            auth.require_workspace_session(req1)  # type: ignore[arg-type]
        assert db_calls == []
        assert session_store.lookup(bearer_1) is None
        assert session_store.lookup(bearer_2) is None
        assert revoked_users == ["user_alpha"]
        return

    sess = auth.require_workspace_session(req1)  # type: ignore[arg-type]
    assert sess.canonical_user_id == "user_alpha"
    if checked_active is True:
        # Middleware already verified standing off-loop: handler makes zero DB reads.
        assert db_calls == []
    else:
        # No middleware verdict (e.g. off-loop SSE tick): performs one user check.
        assert db_calls == ["user:user_alpha"]

    # Now revoke ONLY tok_one in SQLite and advance clock past the 60s recheck interval.
    db_calls.clear()
    assert store.revoke_web_user_token(tok_one.record.token_id, canonical_user_id="user_alpha") is True
    now[0] += 61.0

    # Middleware standing check runs off-loop: rejects bearer_1 and revokes ONLY tok_one's sessions.
    assert auth.check_request_standing(_FakeReq(bearer_1)) is False  # type: ignore[arg-type]
    assert revoked_users == ["user_alpha"]
    assert session_store.lookup(bearer_1) is None
    assert session_store.lookup(bearer_2) is not None
    assert db_calls == [f"token:user_alpha:{tok_one.record.token_id}"]

    # bearer_2 (issued from tok_two) still passes scheduled recheck cleanly.
    db_calls.clear()
    assert auth.check_request_standing(_FakeReq(bearer_2)) is True  # type: ignore[arg-type]
    assert db_calls == [f"token:user_alpha:{tok_two.record.token_id}"]
    req2 = _FakeReq(bearer_2)
    req2[WORKSPACE_STANDING_KEY] = (_token_digest(bearer_2), True)
    db_calls.clear()
    assert auth.require_workspace_session(req2).canonical_user_id == "user_alpha"  # type: ignore[arg-type]
    assert db_calls == []


# ---------------------------------------------------------------------------
# Checkpoint 2: WorkspaceEventBroker & resumable SSE stream unit tests (A4)
# ---------------------------------------------------------------------------


def test_stream_cursor_parse_and_reject_malformed() -> None:
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventCursorError,
        format_workspace_cursor,
        parse_workspace_cursor,
    )

    encoded = format_workspace_cursor(
        stream_id="ws_0123456789ab",
        state_seq=7,
        transcript_cursor="eyJraW5kIjoiZXZlbnRzIiwic2VxdWVuY2UiOjMsInN0cmVhbSI6ImFiYyIsInYiOjF9",
    )
    parsed = parse_workspace_cursor(encoded)
    assert parsed.stream_id == "ws_0123456789ab"
    assert parsed.state_seq == 7
    assert parsed.format() == encoded

    for bad in (
        "",
        "invalid",
        "ws2:ws_0123456789ab:1:abc",
        "ws1:bad_stream:1:abc",
        "ws1:ws_0123456789ab:-1:abc",
        "ws1:ws_0123456789ab:abc:xyz",
        "ws1:ws_0123456789ab:1:bad space",
    ):
        with pytest.raises(WorkspaceEventCursorError):
            parse_workspace_cursor(bad)


async def _read_sse_event(response: object) -> tuple[str | None, str, dict[str, object]]:
    import asyncio
    import json

    async def _read() -> tuple[str | None, str, dict[str, object]]:
        while True:
            event_id: str | None = None
            event_type = "message"
            data_lines: list[str] = []
            while True:
                line = await response.content.readline()  # type: ignore[attr-defined]
                if not line:
                    raise AssertionError("SSE stream closed before next event")
                if line in (b"\n", b"\r\n"):
                    break
                text = line.decode("utf-8").rstrip("\r\n")
                if text.startswith(":"):
                    continue
                if text.startswith("id:"):
                    event_id = text[3:].strip()
                elif text.startswith("event:"):
                    event_type = text[6:].strip()
                elif text.startswith("data:"):
                    data_lines.append(text[5:].strip())
            if data_lines:
                return event_id, event_type, json.loads("\n".join(data_lines))

    return await asyncio.wait_for(_read(), timeout=5.0)


@pytest.mark.asyncio
async def test_stream_broker_shared_poller_probe_isolation_and_no_session_writes(
    tmp_path: Path,
) -> None:
    """Two concurrent refreshes share one poller; a failing/slow probe never blocks healthy domains or creates sessions."""

    import asyncio

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    probe_counts = {"threads": 0, "inbox": 0, "objectives": 0, "tasks": 0}
    inbox_state = {
        "reviews": [],
        "counts": {"decidable_requests": 0, "unread_notices": 0},
    }

    async def slow_objectives(_ctx: object, **_kw: object) -> object:
        probe_counts["objectives"] += 1
        await asyncio.sleep(2.0)
        return SimpleNamespace(model_dump=lambda **_kw: {"objectives": []})

    async def failing_tasks(_req: object) -> object:
        probe_counts["tasks"] += 1
        raise RuntimeError("team services unreachable")

    async def inbox_read(_owner: str, _query: object) -> dict[str, object]:
        probe_counts["inbox"] += 1
        await asyncio.sleep(0.03)
        return {"reviews": list(inbox_state["reviews"])}

    async def inbox_counts(_owner: str) -> dict[str, int]:
        return dict(inbox_state["counts"])  # type: ignore[arg-type]

    def list_threads(**kwargs: object) -> list[object]:
        probe_counts["threads"] += 1
        return []

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            person=lambda _u: SimpleNamespace(roles=("owner",)),
            inbox=inbox_read,
            counts=inbox_counts,
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=list_threads,
            can_access_web_chat_session=lambda **_kw: False,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=slow_objectives,
            list_web_chat_tasks=failing_tasks,
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": [{"agent_id": "lead_1"}]}
            ),
        ),
        transcripts=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        probe_timeout_seconds=0.1,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=0.0,
        objectives_interval_seconds=0.0,
        tasks_interval_seconds=0.0,
    )

    # User has no Web Chat thread -> objectives/tasks probes skipped and ZERO sessions created.
    await asyncio.gather(
        broker.refresh_owner("user_alpha", force_all=True, baseline_only=True),
        broker.refresh_owner("user_alpha", force_all=True, baseline_only=True),
    )
    assert probe_counts["inbox"] == 1
    assert probe_counts["objectives"] == 0
    assert probe_counts["tasks"] == 0
    assert store.session_repository.list_sessions() == []

    # Now add a waiting inbox request AND enable an existing thread so slow/failing probes run
    # without blocking inbox.request emission!
    store.create_session(
        session_key="website:web-chat:alpha-1",
        conversation_id="conv_1",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    fake_app.sessions.list_web_chat_threads = lambda **_kw: [
        SimpleNamespace(session_key="website:web-chat:alpha-1")
    ]
    fake_app.sessions.can_access_web_chat_session = lambda **kw: (
        kw.get("session_key") == "website:web-chat:alpha-1"
        and kw.get("owner_canonical_user_id") == "user_alpha"
    )
    inbox_state["reviews"] = [{"request_id": "req_1", "title": "Approve tool"}]
    inbox_state["counts"] = {"decidable_requests": 1, "unread_notices": 0}

    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    stream = broker.stream_for("user_alpha")
    events = stream.events_after(0)
    assert [ev.event_type for ev in events] == ["inbox.request"]
    assert events[0].data["request_id"] == "req_1"
    # Slow objectives timed out at 0.1s, failing tasks raised, yet inbox succeeded & no extra sessions created.
    assert probe_counts["objectives"] == 1
    assert probe_counts["tasks"] == 1
    sessions = store.session_repository.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].chat_id == WEB_CHAT_CHAT_ID


@pytest.mark.asyncio
async def test_stream_sse_resume_last_event_id_after_restart_and_revocation(
    tmp_path: Path,
) -> None:
    """Verify end-to-end SSE monotonic cursors, Last-Event-ID/?after= resume, restart durability, and revocation."""

    from aiohttp.test_utils import TestClient, TestServer

    from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
    from assistant_gateway.application.website_services import (
        WebsiteTranscriptApplication,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
        stream_workspace_events,
    )
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
    from tests.test_gateway_transcript import _create_web_session, _service

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(store, session_key="website:web-chat:alpha", owner="user_alpha")
    _create_web_session(store, session_key="website:web-chat:beta", owner="user_beta")
    transcript_svc = _service(store)
    web_transcripts = WebsiteTranscriptApplication(
        credential_actions=lambda _owner: (),
        transcript=transcript_svc,
        session_repository=store.session_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_test",
    )

    state: dict[str, object] = {
        "threads_rev": "rev_1",
        "reviews": [],
        "counts": {"decidable_requests": 0, "unread_notices": 0},
        "decided": {},
        "objectives": [
            {
                "objective_id": "obj_1",
                "record_digest": "a" * 64,
                "status": "active",
                "updated_at": "2026-12-23T00:00:00Z",
            }
        ],
        "tasks_lead": {
            "tasks": [],
            "total": 0,
            "queued_count": 0,
            "current_count": 0,
            "inventory_digest": "b" * 64,
        },
        "tasks_worker": {
            "tasks": [],
            "total": 0,
            "queued_count": 0,
            "current_count": 0,
            "inventory_digest": "c" * 64,
        },
    }

    async def _inbox(owner: str, _q: object) -> dict[str, object]:
        return {"reviews": list(state["reviews"]) if owner == "user_alpha" else []}  # type: ignore[arg-type]

    async def _counts(owner: str) -> dict[str, int]:
        return (
            dict(state["counts"])  # type: ignore[arg-type]
            if owner == "user_alpha"
            else {"decidable_requests": 0, "unread_notices": 0}
        )

    async def _review(owner: str, req_id: str) -> dict[str, object] | None:
        if owner != "user_alpha":
            return None
        return state["decided"].get(req_id)  # type: ignore[attr-defined]

    async def _objectives(ctx: object, **_kw: object) -> object:
        items = list(state["objectives"]) if ctx.canonical_user_id == "user_alpha" else []  # type: ignore[attr-defined]
        return SimpleNamespace(model_dump=lambda **_kw: {"objectives": items})

    async def _tasks(req: object) -> object:
        key = "tasks_lead" if req.agent_id == "agent_lead" else "tasks_worker"  # type: ignore[attr-defined]
        return SimpleNamespace(model_dump=lambda **_kw: dict(state[key]))  # type: ignore[arg-type]

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            person=lambda _u: SimpleNamespace(roles=("owner",)),
            inbox=_inbox,
            counts=_counts,
            review=_review,
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **kw: [
                SimpleNamespace(
                    session_key=f"website:web-chat:{'alpha' if kw['owner_canonical_user_id'] == 'user_alpha' else 'beta'}"
                )
            ],
            can_access_web_chat_session=lambda **kw: (
                kw.get("session_key")
                == f"website:web-chat:{'alpha' if kw['owner_canonical_user_id'] == 'user_alpha' else 'beta'}"
            ),
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": state["threads_rev"]
                    if kw["owner_canonical_user_id"] == "user_alpha"
                    else "rev_beta",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=_objectives,
            list_web_chat_tasks=_tasks,
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "members": [
                        {"agent_id": "agent_lead"},
                        {"agent_id": "agent_worker"},
                    ]
                }
            ),
        ),
        transcripts=web_transcripts,
    )

    session_store = WorkspaceSessionStore(ttl_seconds=600)
    tok_alpha, _ = session_store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_alpha",
    )
    tok_beta, _ = session_store.issue(
        canonical_user_id="user_beta",
        display_name="User Beta",
        source_token_id="tok_beta",
    )
    broker_holder: dict[str, WorkspaceEventBroker] = {}
    auth = WorkspaceAuthSupport(
        application=fake_app,  # type: ignore[arg-type]
        sessions=session_store,
        on_session_revoked=lambda uid: broker_holder["broker"].notify(uid),
    )

    def _new_broker() -> WorkspaceEventBroker:
        return WorkspaceEventBroker(
            application=fake_app,  # type: ignore[arg-type]
            auth=auth,
            poll_interval_seconds=0.05,
            thread_status_interval_seconds=0.02,
            inbox_interval_seconds=0.02,
            objectives_interval_seconds=0.02,
            tasks_interval_seconds=0.02,
            heartbeat_seconds=5.0,
        )

    broker_holder["broker"] = _new_broker()

    def _append_msg(event_id: str, session_key: str, text: str) -> None:
        transcript_svc.append_delivery_event(
            GatewayDeliveryEvent(
                text=text,
                session_key=session_key,
                channel_name="website",
                user_id="user_alpha" if "alpha" in session_key else "user_beta",
                chat_id="web-chat",
                thread_id=None,
                conversation_id="conversation_alpha",
                scheduled_job_id=None,
                correlation_id=event_id,
                original_message_id=None,
                event_id=event_id,
                message_type="assistant_message",
            )
        )

    async def _handle_stream(req: web.Request) -> web.StreamResponse:
        return await stream_workspace_events(
            req, auth=auth, broker=broker_holder["broker"]
        )

    app = web.Application()
    app.router.add_get("/api/workspace/events/stream", _handle_stream)

    headers_a = {"Authorization": f"Bearer {tok_alpha}"}
    headers_b = {"Authorization": f"Bearer {tok_beta}"}
    async with TestClient(TestServer(app)) as client:
        # Unauthenticated & malformed cursor rejected before streaming headers.
        assert (await client.get("/api/workspace/events/stream")).status == 401
        assert (
            await client.get(
                "/api/workspace/events/stream",
                headers=headers_a,
                params={"after": "not-a-cursor"},
            )
        ).status == 400

        # Open fresh stream -> receives ready with valid ws1 cursor.
        stream1 = await client.get("/api/workspace/events/stream", headers=headers_a)
        assert stream1.status == 200
        assert stream1.headers["Content-Type"] == "text/event-stream"
        ready_id, ready_type, ready_payload = await _read_sse_event(stream1)
        assert ready_type == "ready"
        assert ready_id == ready_payload["cursor"]
        last_seq = int(ready_payload["seq"])  # type: ignore[arg-type]

        # Trigger events across thread.message (alpha + private beta), inbox.request, objective, worker task.
        _append_msg("ev_a1", "website:web-chat:alpha", "Hello Alpha 1")
        _append_msg("ev_b1", "website:web-chat:beta", "Private Beta")
        state["reviews"] = [{"request_id": "req_10", "title": "Need access"}]
        state["counts"] = {"decidable_requests": 1, "unread_notices": 0}
        state["objectives"] = [
            {
                "objective_id": "obj_1",
                "record_digest": "d" * 64,
                "status": "paused",
                "updated_at": "2026-12-23T00:01:00Z",
            }
        ]
        state["tasks_worker"] = {
            "tasks": [{"root_task_id": "t_1", "state": "in_progress"}],
            "total": 1,
            "queued_count": 0,
            "current_count": 1,
            "inventory_digest": "e" * 64,
        }
        broker_holder["broker"].notify("user_alpha")

        seen_types: list[str] = []
        last_id = ready_id
        for _ in range(4):
            ev_id, ev_type, ev_payload = await _read_sse_event(stream1)
            assert ev_id is not None
            seq = int(ev_payload["seq"])  # type: ignore[arg-type]
            assert seq > last_seq
            last_seq = seq
            last_id = ev_id
            seen_types.append(ev_type)
            if ev_type == "thread.message":
                assert ev_payload["data"]["content"] == "Hello Alpha 1"  # type: ignore[index]
        assert set(seen_types) == {
            "thread.message",
            "inbox.request",
            "objective.updated",
            "task.updated",
        }
        stream1.close()

        # While disconnected, append a message AND decide the inbox request.
        _append_msg("ev_a2", "website:web-chat:alpha", "Offline Alpha 2")
        state["reviews"] = []
        state["counts"] = {"decidable_requests": 0, "unread_notices": 1}
        state["decided"] = {"req_10": {"request_id": "req_10", "status": "approved"}}

        # Resume with Last-Event-ID taking precedence over an older ?after= query parameter!
        assert last_id is not None and ready_id is not None
        stream2 = await client.get(
            "/api/workspace/events/stream",
            headers={**headers_a, "Last-Event-ID": last_id},
            params={"after": ready_id},
        )
        resumed_types: list[str] = []
        resume_id = last_id
        for _ in range(3):
            ev_id, ev_type, ev_payload = await _read_sse_event(stream2)
            assert ev_id is not None
            seq = int(ev_payload["seq"])  # type: ignore[arg-type]
            assert seq > last_seq
            last_seq = seq
            resume_id = ev_id
            resumed_types.append(ev_type)
            if ev_type == "thread.message":
                assert ev_payload["data"]["content"] == "Offline Alpha 2"  # type: ignore[index]
            if ev_type == "inbox.decision":
                assert ev_payload["data"]["request_id"] == "req_10"  # type: ignore[index]
        assert resumed_types == ["thread.message", "inbox.decision", "inbox.notices"]
        stream2.close()

        # Simulate a broker restart (new stream_id) with an offline durable message:
        # ONE atomic resync frame arrives FIRST carrying requested transcript_cursor,
        # followed by durable thread.message frames (C19).
        _append_msg("ev_a3", "website:web-chat:alpha", "After Restart Alpha 3")
        broker_holder["broker"] = _new_broker()
        new_stream_id = broker_holder["broker"].stream_for("user_alpha").stream_id
        stream3 = await client.get(
            "/api/workspace/events/stream",
            headers=headers_a,
            params={"after": resume_id},
        )
        resync_id, resync_type, resync_payload = await _read_sse_event(stream3)
        assert resync_type == "resync"
        assert resync_id == resync_payload["cursor"]
        assert resync_payload["stream_id"] == new_stream_id
        assert resync_payload["data"]["stale_domains"] == []  # type: ignore[index]
        assert len(resync_payload["data"]["objectives"]) == 1  # type: ignore[index]
        assert "agent_worker" in resync_payload["data"]["tasks_by_agent"]  # type: ignore[index]
        # Drop RIGHT AFTER the resync frame (before reading messages) and reconnect with resync_id:
        # all missed durable messages MUST arrive once (C19)!
        stream3.close()

        stream3_after_resync = await client.get(
            "/api/workspace/events/stream",
            headers={**headers_a, "Last-Event-ID": str(resync_id)},
        )
        ev_id, ev_type, ev_payload = await _read_sse_event(stream3_after_resync)
        assert ev_type == "thread.message"
        assert ev_payload["data"]["content"] == "After Restart Alpha 3"  # type: ignore[index]
        assert ev_payload["stream_id"] == new_stream_id

        # Reconnecting from the last message ID repeats nothing.
        stream3_resume = await client.get(
            "/api/workspace/events/stream",
            headers={**headers_a, "Last-Event-ID": str(ev_id)},
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_read_sse_event(stream3_resume), timeout=0.15)
        stream3_resume.close()

        # User Beta cannot see ANY of Alpha's events even when passing Alpha's cursor (C17).
        stream_b = await client.get(
            "/api/workspace/events/stream",
            headers=headers_b,
            params={"after": ready_id},
        )
        beta_frames: list[tuple[str | None, str, dict[str, object]]] = []
        while True:
            try:
                beta_frames.append(
                    await asyncio.wait_for(_read_sse_event(stream_b), timeout=0.15)
                )
            except TimeoutError:
                break
        assert any(
            ft == "thread.message" and fp["data"]["content"] == "Private Beta"  # type: ignore[index]
            for _, ft, fp in beta_frames
        )
        for _, _, fp in beta_frames:
            assert "Alpha" not in json.dumps(fp)
            assert "req_10" not in json.dumps(fp)
            assert "obj_1" not in json.dumps(fp)
        stream_b.close()

        # Revoking Alpha's bearer session closes stream3_after_resync with event: unauthorized.
        session_store.revoke(tok_alpha)
        broker_holder["broker"].notify("user_alpha")
        while True:
            _u_id, u_type, _u_payload = await _read_sse_event(stream3_after_resync)
            if u_type == "unauthorized":
                break
        stream3_after_resync.close()


@pytest.mark.asyncio
async def test_stream_notify_during_probe_blocked_thread_guard_and_coordination_refresh() -> None:
    """Verify C14 (notify mid-probe preserved), C15 (blocked probe not duplicated), C16 (coordination refresh)."""

    import asyncio
    import threading

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        DOMAIN_OBJECTIVES,
        WorkspaceEventBroker,
    )

    obj_started = asyncio.Event()
    obj_release = asyncio.Event()
    obj_calls = 0
    thread_probe_calls = 0
    thread_gate = threading.Event()
    coordination_calls: list[dict[str, object]] = []

    async def blocking_objectives(_ctx: object, **_kw: object) -> object:
        nonlocal obj_calls
        obj_calls += 1
        if obj_calls == 1:
            obj_started.set()
            await obj_release.wait()
        return SimpleNamespace(model_dump=lambda **_kw: {"objectives": []})

    def slow_threads(**_kw: object) -> list[object]:
        nonlocal thread_probe_calls
        thread_probe_calls += 1
        if thread_probe_calls == 1:
            thread_gate.wait(timeout=2.0)
        return [
            SimpleNamespace(
                session_key="website:web-chat:alpha-1",
                running_task_id="task_active_1",
                has_open_request=True,
            )
        ]

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            person=lambda _u: SimpleNamespace(roles=("owner",)),
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(
                0, result={"decidable_requests": 0, "unread_notices": 0}
            ),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=slow_threads,
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            schedule_thread_coordination_refresh=lambda **kw: coordination_calls.append(
                kw
            ),
            build_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev_active",
                    "busy_session_keys": ["website:web-chat:alpha-1"],
                    "open_request_session_keys": ["website:web-chat:alpha-1"],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=blocking_objectives,
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_kw: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=SimpleNamespace(),
    )

    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    # Keep default_session_key fast (non-blocking) for this test so only thread_status blocks.
    auth.default_session_key = lambda _owner: "website:web-chat:alpha-1"  # type: ignore[method-assign]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        probe_timeout_seconds=0.05,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=60.0,
        objectives_interval_seconds=60.0,
        tasks_interval_seconds=60.0,
    )

    # C15: Run 3 refreshes while thread_status probe thread is blocked -> only ONE probe thread started.
    obj_release.set()
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
    await broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    await broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    assert thread_probe_calls == 1

    # Release the blocked thread, wait briefly for task completion, then run thread_status probe -> C16 coordination refresh fires!
    thread_gate.set()
    stream = broker.stream_for("user_alpha")
    inflight = stream._domain_inflight.get("thread_status")
    if inflight is not None:
        await inflight
    await broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    assert len(coordination_calls) >= 1
    assert coordination_calls[0] == {
        "owner_canonical_user_id": "user_alpha",
        "has_active": True,
    }

    # C14/F9: notify(DOMAIN_OBJECTIVES) arriving while objectives probe is in flight is NOT lost,
    # and refresh_owner automatically runs the follow-up refresh inside the same call.
    obj_calls = 0
    obj_started.clear()
    obj_release.clear()
    broker.probe_timeout_seconds = 2.0
    broker.notify("user_alpha", domains=(DOMAIN_OBJECTIVES,))
    refresh_task = asyncio.create_task(
        broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    )
    await asyncio.wait_for(obj_started.wait(), timeout=2.0)
    # Notify while first probe is mid-flight!
    broker.notify("user_alpha", domains=(DOMAIN_OBJECTIVES,))
    obj_release.set()
    await refresh_task
    assert obj_calls == 2
    # Dirty flag was drained by the follow-up refresh; another call without notify is a no-op.
    await broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    assert obj_calls == 2


@pytest.mark.asyncio
async def test_stream_worker_thread_notify_wakes_waiter() -> None:
    """Verify C20: broker.notify called from a worker thread wakes wait_for_generation promptly."""

    import time

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(),
        sessions=SimpleNamespace(),
        operations=SimpleNamespace(),
        transcripts=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
    )
    stream = broker.stream_for("user_alpha")
    gen = stream.wakeup_generation

    async def _worker_notify() -> None:
        await asyncio.sleep(0.05)
        await asyncio.to_thread(broker.notify, "user_alpha")

    start = time.monotonic()
    notifier = asyncio.create_task(_worker_notify())
    new_gen, woke = await stream.wait_for_generation(gen, 2.0)
    elapsed = time.monotonic() - start
    await notifier
    assert woke is True
    assert new_gen > gen
    assert elapsed < 0.8


# ---------------------------------------------------------------------------
# Checkpoint 4: Real build_app() HTTP integration tests across A1-A4 (C22)
# ---------------------------------------------------------------------------


class _WorkspaceHttpFakeAccessInbox:
    """Per-user stateful inbox and access-map double enforcing real ownership and refusal rules."""

    def __init__(self, store: GatewayStateStore) -> None:
        self._store = store
        self.roles: dict[str, tuple[str, ...]] = {
            "user_alpha": ("owner",),
            "user_beta": ("member",),
        }
        self.requests: dict[str, dict[str, object]] = {
            "req_alpha_1": {
                "request_id": "req_alpha_1",
                "owner_id": "user_alpha",
                "status": "waiting",
                "title": "Allow read access to team docs",
                "can_decide": True,
            },
            "req_beta_1": {
                "request_id": "req_beta_1",
                "owner_id": "user_beta",
                "status": "waiting",
                "title": "Allow web search for Beta",
                "can_decide": True,
            },
        }
        self.notices: dict[str, list[dict[str, object]]] = {
            "user_alpha": [
                {"notice_id": "not_a1", "title": "Alpha notice 1", "read": False},
                {"notice_id": "not_a2", "title": "Alpha notice 2", "read": True},
            ],
            "user_beta": [
                {"notice_id": "not_b1", "title": "Beta notice 1", "read": False},
            ],
        }
        self.access_map = SimpleNamespace(view=self._access_map_view)
        self.raise_on_next_inbox: bool = False
        self.decide_calls: list[dict[str, object]] = []

    def person(self, person_id: str) -> object | None:
        roles = self.roles.get(person_id)
        if not roles:
            return None
        return SimpleNamespace(person_id=person_id, team_id="team_test", roles=roles)

    async def inbox(self, person_id: str, notices: object) -> dict[str, object]:
        if self.raise_on_next_inbox:
            self.raise_on_next_inbox = False
            raise RuntimeError("secret internal failure detail")
        reviews = [
            {k: v for k, v in req.items() if k != "owner_id"}
            for req in self.requests.values()
            if req["owner_id"] == person_id and req["status"] == "waiting"
        ]
        all_notices = list(self.notices.get(person_id, []))
        unread_only = bool(getattr(notices, "unread_only", True))
        filtered = [n for n in all_notices if not n["read"]] if unread_only else all_notices
        offset = int(getattr(notices, "offset", 0))
        limit = int(getattr(notices, "limit", 20))
        unread_count = sum(1 for n in all_notices if not n["read"])
        return {
            "reviews": reviews,
            "notices": filtered[offset : offset + limit],
            "notices_offset": offset,
            "notices_total": len(filtered),
            "notices_all_total": len(all_notices),
            "unread_notices": unread_count,
        }

    async def counts(self, person_id: str) -> dict[str, int]:
        decidable = sum(
            1
            for req in self.requests.values()
            if req["owner_id"] == person_id and req["status"] == "waiting"
        )
        unread = sum(1 for n in self.notices.get(person_id, []) if not n["read"])
        return {"decidable_requests": decidable, "unread_notices": unread}

    async def review(self, person_id: str, request_id: str) -> dict[str, object] | None:
        req = self.requests.get(request_id)
        if req is None or req["owner_id"] != person_id:
            return None
        return {k: v for k, v in req.items() if k != "owner_id"}

    async def decide(
        self,
        person_id: str,
        request_id: str,
        choice: str,
        note: str = "",
        **kwargs: object,
    ) -> dict[str, object]:
        from access_control.decisions import HandDownRefused
        from assistant_gateway.application.access_reviews import CHANGE_REVIEW_CHOICES
        from custom_messages.contracts.access_v2 import AccessReviewChoice

        valid_choices = {item.value for item in AccessReviewChoice} | set(
            CHANGE_REVIEW_CHOICES
        )
        self.decide_calls.append(
            {
                "person_id": person_id,
                "request_id": request_id,
                "choice": choice,
                "note": note,
                **kwargs,
            }
        )
        req = self.requests.get(request_id)
        if req is None or req["owner_id"] != person_id:
            raise HandDownRefused("You cannot decide this access request.")
        if req["status"] != "waiting":
            raise HandDownRefused("This request has already been decided.")
        if choice not in valid_choices:
            raise HandDownRefused("Choose a valid Access Inbox decision.")
        req["status"] = "denied" if choice in {"deny", "stop_request"} else "approved"
        req["decision"] = choice
        req["note"] = note
        return {k: v for k, v in req.items() if k != "owner_id"}

    async def mark_notices_read(
        self, person_id: str, notice_ids: tuple[str, ...] | None
    ) -> dict[str, int]:
        marked = 0
        for item in self.notices.get(person_id, []):
            if item["read"]:
                continue
            if notice_ids is None or item["notice_id"] in notice_ids:
                item["read"] = True
                marked += 1
        unread = sum(1 for item in self.notices.get(person_id, []) if not item["read"])
        return {"marked": marked, "unread_notices": unread}

    async def _access_map_view(
        self,
        person_id: str,
        *,
        view: str,
        offset: int = 0,
        agent: str = "",
    ) -> dict[str, object]:
        return {
            "view": view,
            "offset": offset,
            "agent": agent,
            "viewer": person_id,
            "entries": [{"owner": person_id, "rule": f"{view}:default"}],
        }


def _build_workspace_http_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    workspace_api_enabled: bool = True,
) -> dict[str, object]:
    """Compose a real InternalWebsiteInteractiveApp backed by real SQLite identity & transcripts."""

    from tests.test_gateway_website_app import (
        InternalWebsiteInteractiveApp,
        _StatefulFakeGateway,
        _config,
    )

    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.workspace_api.enabled = workspace_api_enabled
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "bootstrap_host_secret_value")

    store, identity_svc, _website_identity, clock = _identity_stack(tmp_path)
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    _register_user(store, canonical_user_id="user_beta", display_name="User Beta", role="member")
    tok_alpha = identity_svc.issue_web_token(canonical_user_id="user_alpha", label="Alpha WS")
    tok_beta = identity_svc.issue_web_token(canonical_user_id="user_beta", label="Beta WS")
    assert tok_alpha is not None and tok_beta is not None

    invite_raw = "uainvite_http_preserved"
    store.identity_repository.create_web_user_invite(
        invite_hash=identity_svc.hash_secret(invite_raw),
        canonical_user_id="user_alpha",
        label="Browser invite",
        expires_at_utc=(clock.now_utc() + timedelta(hours=2)).isoformat(),
        created_by_canonical_user_id="user_alpha",
    )

    class _WorkspaceHttpFakeGateway(_StatefulFakeGateway):
        def __init__(self) -> None:
            super().__init__(store)
            self.identity_service = identity_svc
            self.access_inbox = _WorkspaceHttpFakeAccessInbox(store)
            self.objectives_by_user: dict[str, list[dict[str, object]]] = {
                "user_alpha": [
                    {
                        "objective_id": "obj_alpha_1",
                        "record_digest": "a" * 64,
                        "title": "Alpha objective",
                        "desired_outcome": "Deliver alpha milestone.",
                        "status": "active",
                        "horizon": "finite",
                        "priority": "normal",
                        "updated_at": "2026-12-23T00:00:00Z",
                        "available_actions": ["pause", "resume", "stop"],
                    }
                ],
                "user_beta": [
                    {
                        "objective_id": "obj_beta_1",
                        "record_digest": "b" * 64,
                        "title": "Beta objective",
                        "desired_outcome": "Deliver beta milestone.",
                        "status": "active",
                        "horizon": "finite",
                        "priority": "normal",
                        "updated_at": "2026-12-23T00:00:00Z",
                        "available_actions": ["pause", "stop"],
                    }
                ],
            }
            self.tasks_by_user: dict[str, list[dict[str, object]]] = {
                "user_alpha": [
                    {
                        "root_task_id": "task_alpha_1",
                        "state": "in_progress",
                        "problem_statement": "Run alpha checks",
                        "is_current": True,
                    }
                ],
                "user_beta": [],
            }
            self.task_digest_by_user: dict[str, str] = {
                "user_alpha": "c" * 64,
                "user_beta": "d" * 64,
            }
            self.task_control_calls: list[dict[str, object]] = []
            self.timeout_next_objectives: bool = False

        async def list_web_chat_objectives(self, **context: object) -> list[dict[str, object]]:
            if self.timeout_next_objectives:
                self.timeout_next_objectives = False
                raise TimeoutError("Team services timed out")
            owner = str(context.get("canonical_user_id") or "")
            return list(self.objectives_by_user.get(owner, []))

        async def control_web_chat_objective(self, **request: object) -> dict[str, object]:
            self.objective_control_calls.append(dict(request))
            owner = str(request.get("canonical_user_id") or "")
            obj_id = str(request.get("objective_id") or "")
            action = str(request.get("action") or "")
            for item in self.objectives_by_user.get(owner, []):
                if item["objective_id"] == obj_id:
                    item["status"] = (
                        "paused"
                        if action in {"pause", "stop"}
                        else "active"
                        if action == "resume"
                        else "abandoned"
                    )
                    item["record_digest"] = ("e" if action == "pause" else "f") * 64
                    return {
                        "objective_id": obj_id,
                        "action": action,
                        "status": item["status"],
                        "success": True,
                        "message": f"Objective {action} applied.",
                        "cancellation_receipts": [],
                    }
            raise LookupError("Objective not found.")

        async def list_web_chat_tasks(self, **request: object) -> dict[str, object]:
            owner = str(request.get("canonical_user_id") or "")
            tasks = list(self.tasks_by_user.get(owner, []))
            return {
                "tasks": tasks,
                "total": len(tasks),
                "queued_count": 0,
                "current_count": len(tasks),
                "inventory_digest": self.task_digest_by_user.get(owner, "0" * 64),
            }

        async def control_web_chat_tasks(self, **request: object) -> dict[str, object]:
            self.task_control_calls.append(dict(request))
            owner = str(request.get("canonical_user_id") or "")
            task_id = request.get("task_id")
            if request.get("action") == "remove":
                self.tasks_by_user[owner] = [
                    t
                    for t in self.tasks_by_user.get(owner, [])
                    if t["root_task_id"] != task_id
                ]
                self.task_digest_by_user[owner] = "9" * 64
            return {
                "success": True,
                "message": "Removed 1 task.",
                "cancellation_receipts": [
                    {
                        "root_task_id": str(task_id or "task_alpha_1"),
                        "confirmed": True,
                        "cancelled_task_count": 1,
                        "stop_signals_sent": 1,
                        "unconfirmed_worker_count": 0,
                        "message": "",
                    }
                ],
            }

    gateway = _WorkspaceHttpFakeGateway()
    website = InternalWebsiteInteractiveApp(
        config,
        gateway=gateway,
        bridge=SimpleNamespace(),
    )
    # Keep SSE polling snappy in tests.
    website.workspace_api.broker.poll_interval_seconds = 0.05
    website.workspace_api.broker._domain_intervals = {
        k: 0.02 for k in website.workspace_api.broker._domain_intervals
    }
    return {
        "config": config,
        "store": store,
        "identity": identity_svc,
        "clock": clock,
        "gateway": gateway,
        "website": website,
        "tok_alpha": tok_alpha,
        "tok_beta": tok_beta,
        "invite_raw": invite_raw,
    }


@pytest.mark.asyncio
async def test_auth_http_disabled_gate_refuses_without_touching_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When workspace_api.enabled is False (default), /api/workspace/* returns 404 workspace_api_disabled."""

    from aiohttp.test_utils import TestClient, TestServer

    caplog.set_level("INFO")
    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=False)
    website = h["website"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    invite_raw: str = h["invite_raw"]  # type: ignore[assignment]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        assert any(
            "event=workspace_api_config_loaded enabled=False" in rec.getMessage()
            for rec in caplog.records
        )
        r_auth = await client.post("/api/workspace/auth", json={"token": invite_raw})
        assert r_auth.status == 404
        assert r_auth.content_type == "application/json"
        assert (await r_auth.json())["code"] == "workspace_api_disabled"

        r_decide = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            json={"choice": "approve"},
        )
        assert r_decide.status == 404
        assert (await r_decide.json())["code"] == "workspace_api_disabled"

        # Invite was NOT consumed while disabled, so browser auth still consumes it cleanly.
        browser_auth = await client.post("/api/web-chat/auth", json={"token": invite_raw})
        assert browser_auth.status == 200
        assert store.session_repository.list_sessions() == []


@pytest.mark.asyncio
async def test_auth_http_sign_in_session_logout_bootstrap_invite_and_channel_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Full A1 HTTP lifecycle: auth, fresh roles, logout, 401/403, token isolation, no secret logs."""

    from aiohttp.test_utils import TestClient, TestServer

    caplog.set_level("DEBUG")
    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    tok_alpha = h["tok_alpha"]
    invite_raw: str = h["invite_raw"]  # type: ignore[assignment]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        assert any(
            "event=workspace_api_config_loaded enabled=True" in rec.getMessage()
            for rec in caplog.records
        )
        # Invalid & empty tokens -> 401 JSON; wrong method preserves Allow header (C24).
        bad_method = await client.get("/api/workspace/auth")
        assert bad_method.status == 405
        assert "POST" in bad_method.headers.get("Allow", "")
        assert (await bad_method.json())["code"] == "method_not_allowed"

        bad = await client.post("/api/workspace/auth", json={"token": "bad_token"})
        assert bad.status == 401
        assert (await bad.json())["code"] == "unauthorized"

        # Bootstrap token -> 403 bootstrap_token_refused.
        boot = await client.post(
            "/api/workspace/auth", json={"token": "bootstrap_host_secret_value"}
        )
        assert boot.status == 403
        assert (await boot.json())["code"] == "bootstrap_token_refused"

        # Invite code -> 401 AND NOT consumed.
        inv = await client.post("/api/workspace/auth", json={"token": invite_raw})
        assert inv.status == 401

        # Registered user token -> 200 Bearer session with no browser cookie set.
        ok = await client.post("/api/workspace/auth", json={"token": tok_alpha.raw_token})  # type: ignore[attr-defined]
        assert ok.status == 200
        assert ok.headers["Cache-Control"] == "no-store"
        assert "ua_web_chat_session" not in ok.cookies
        auth_body = await ok.json()
        bearer = auth_body["access_token"]
        assert auth_body["token_type"] == "Bearer"
        assert auth_body["canonical_user_id"] == "user_alpha"
        assert auth_body["roles"] == ["owner"]
        headers = {"Authorization": f"Bearer {bearer}"}

        # GET /api/workspace/session reflects live role updates immediately.
        gateway.access_inbox.roles["user_alpha"] = ("owner", "admin")  # type: ignore[attr-defined]
        sess_res = await client.get("/api/workspace/session", headers=headers)
        assert sess_res.status == 200
        sess_body = await sess_res.json()
        assert sess_body["canonical_user_id"] == "user_alpha"
        assert sess_body["roles"] == ["owner", "admin"]

        # Workspace bearer token is refused on browser /api/web-chat/* routes (C02/C08).
        for method, path in (
            ("GET", "/api/web-chat/sessions"),
            ("GET", "/api/web-chat/access-inbox"),
            ("GET", "/api/web-chat/host-joins"),
            ("GET", "/api/web-chat/federation/pairings"),
            ("GET", "/api/web-chat/team-links"),
            ("POST", "/api/web-chat/access-map/blocks"),
            ("POST", "/api/web-chat/access-inbox/grants/grant_1/revoke"),
        ):
            res = await client.request(method, path, headers=headers)
            assert res.status in {401, 403}, f"{method} {path} returned {res.status}"

        # Browser sign-in cookie & browser session token as Bearer are refused on /api/workspace/session (C08).
        browser_login = await client.post(
            "/api/web-chat/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
        )
        assert browser_login.status == 200
        browser_cookie = browser_login.cookies["ua_web_chat_session"].value
        cookie_only = await client.get("/api/workspace/session")
        assert cookie_only.status == 401
        browser_as_bearer = await client.get(
            "/api/workspace/session",
            headers={"Authorization": f"Bearer {browser_cookie}"},
        )
        assert browser_as_bearer.status == 401

        # Invite code was still untouched and works on browser /api/web-chat/auth.
        invite_browser = await client.post("/api/web-chat/auth", json={"token": invite_raw})
        assert invite_browser.status == 200

        # Logout revokes bearer session; subsequent /session and /logout return 401.
        out = await client.post("/api/workspace/logout", headers=headers)
        assert out.status == 200
        assert (await client.get("/api/workspace/session", headers=headers)).status == 401
        assert (await client.post("/api/workspace/logout", headers=headers)).status == 401

        # Neither raw user token nor issued bearer token appears in logs (A6).
        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert tok_alpha.raw_token not in all_logs  # type: ignore[attr-defined]
        assert bearer not in all_logs
        assert "bootstrap_host_secret_value" not in all_logs


@pytest.mark.asyncio
async def test_auth_http_token_revocation_via_real_middleware_and_global_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revoking the underlying UA token fails the next /api/workspace/inbox through workspace_standing_middleware (C12)."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    now = [1_700_000_000.0]
    website.workspace_api.auth._clock = lambda: now[0]  # type: ignore[attr-defined]
    website.workspace_api.auth.sessions._clock = lambda: now[0]  # type: ignore[attr-defined]
    website.workspace_api.auth.sessions._max_sessions = 2  # type: ignore[attr-defined]
    website.workspace_api.auth.sessions._max_sessions_per_user = 1  # type: ignore[attr-defined]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        r_a = await client.post("/api/workspace/auth", json={"token": tok_alpha.raw_token})  # type: ignore[attr-defined]
        bearer_a = (await r_a.json())["access_token"]
        r_b = await client.post("/api/workspace/auth", json={"token": tok_beta.raw_token})  # type: ignore[attr-defined]
        bearer_b = (await r_b.json())["access_token"]

        # Both users hold 1 session (global cap = 2). Third user would get 503 if added;
        # Alpha re-authing evicts ONLY Alpha's own session, never Beta's!
        now[0] += 1.0
        r_a2 = await client.post("/api/workspace/auth", json={"token": tok_alpha.raw_token})  # type: ignore[attr-defined]
        assert r_a2.status == 200
        bearer_a2 = (await r_a2.json())["access_token"]
        assert (
            await client.get(
                "/api/workspace/session",
                headers={"Authorization": f"Bearer {bearer_a}"},
            )
        ).status == 401
        assert (
            await client.get(
                "/api/workspace/session",
                headers={"Authorization": f"Bearer {bearer_b}"},
            )
        ).status == 200

        # Revoke Alpha's underlying UA token in SQLite and advance clock past 60s recheck interval.
        assert (
            store.revoke_web_user_token(
                tok_alpha.record.token_id, canonical_user_id="user_alpha"  # type: ignore[attr-defined]
            )
            is True
        )
        now[0] += 65.0
        revoked_inbox = await client.get(
            "/api/workspace/inbox",
            headers={"Authorization": f"Bearer {bearer_a2}"},
        )
        assert revoked_inbox.status == 401
        assert (await revoked_inbox.json())["code"] == "unauthorized"


@pytest.mark.asyncio
async def test_inbox_and_access_map_http_per_user_auth_decisions_and_error_envelopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify A2 + C02 audit tags + C18 JSON error envelopes across inbox and access-map routes."""

    from aiohttp.test_utils import TestClient, TestServer

    caplog.set_level("INFO")
    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_beta.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Per-user inbox and counts.
        inbox_a = await client.get("/api/workspace/inbox", headers=headers_a)
        assert inbox_a.status == 200
        inbox_a_body = await inbox_a.json()
        assert [r["request_id"] for r in inbox_a_body["reviews"]] == ["req_alpha_1"]
        assert len(inbox_a_body["notices"]) == 1

        counts_a = await (
            await client.get("/api/workspace/inbox/counts", headers=headers_a)
        ).json()
        assert counts_a["decidable_requests"] == 1
        assert counts_a["unread_notices"] == 1

        # Bad notices filter -> 400 JSON error envelope.
        bad_notices = await client.get(
            "/api/workspace/inbox?notices=bogus", headers=headers_a
        )
        assert bad_notices.status == 400
        assert (await bad_notices.json())["code"] == "bad_request"

        # Cross-user review -> 404 normalized JSON envelope (C18).
        foreign_review = await client.get(
            "/api/workspace/inbox/requests/req_alpha_1", headers=headers_b
        )
        assert foreign_review.status == 404
        foreign_review_body = await foreign_review.json()
        assert foreign_review_body["status"] == "error"
        assert foreign_review_body["code"] == "not_found"

        # Cross-user decision -> 409 normalized JSON envelope (C18).
        foreign_decide = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            headers=headers_b,
            json={"choice": "approve"},
        )
        assert foreign_decide.status == 409
        foreign_decide_body = await foreign_decide.json()
        assert foreign_decide_body["status"] == "error"
        assert foreign_decide_body["code"] == "refused"

        # Authorized decision succeeds and logs source=workspace_api audit tag (C02).
        ok_decide = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            headers=headers_a,
            json={"choice": "approve", "note": "Looks good"},
        )
        assert ok_decide.status == 200
        assert (await ok_decide.json())["review"]["status"] == "approved"
        assert any(
            "event=workspace_api_inbox_decision_applied" in rec.getMessage()
            and "source=workspace_api" in rec.getMessage()
            for rec in caplog.records
        )

        # Mark notices read scoped to Alpha; Beta's unread notice stays unread.
        marked = await client.post(
            "/api/workspace/inbox/notices/read",
            headers=headers_a,
            json={"notice_ids": ["not_a1"]},
        )
        assert marked.status == 200
        assert (await marked.json())["unread_notices"] == 0
        counts_b = await (
            await client.get("/api/workspace/inbox/counts", headers=headers_b)
        ).json()
        assert counts_b["unread_notices"] == 1

        # Access map is user-scoped and validates view parameter.
        am_a = await client.get("/api/workspace/access-map?view=tools", headers=headers_a)
        assert am_a.status == 200
        assert (await am_a.json())["viewer"] == "user_alpha"
        bad_view = await client.get(
            "/api/workspace/access-map?view=invalid", headers=headers_a
        )
        assert bad_view.status == 400
        assert (await bad_view.json())["code"] == "bad_request"

        # Unhandled 500 exception produces safe JSON envelope without leaking exception text (C18).
        gateway.access_inbox.raise_on_next_inbox = True  # type: ignore[attr-defined]
        err_500 = await client.get("/api/workspace/inbox", headers=headers_a)
        assert err_500.status == 500
        assert err_500.headers["Cache-Control"] == "no-store"
        err_500_body = await err_500.json()
        assert err_500_body == {
            "status": "error",
            "code": "internal_error",
            "message": "Internal server error.",
        }
        assert "secret internal failure detail" not in json.dumps(err_500_body)


@pytest.mark.asyncio
async def test_sessions_and_chat_http_idempotency_steering_multipart_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify A3 sessions/messages/chat: idempotent client_request_id, steering, multipart session_id, isolation."""

    from aiohttp import FormData
    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_beta.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Create a new thread for Alpha and list user-scoped sessions.
        created = await client.post("/api/workspace/sessions", headers=headers_a)
        assert created.status == 201
        session_key = (await created.json())["session"]["session_key"]

        sessions_a = await (
            await client.get("/api/workspace/sessions", headers=headers_a)
        ).json()
        assert [s["session_key"] for s in sessions_a["sessions"]] == [session_key]
        sessions_b = await (
            await client.get("/api/workspace/sessions", headers=headers_b)
        ).json()
        assert sessions_b["sessions"] == []

        # Send message via session_id alias + client_request_id; replay returns same exchange without 2nd dispatch!
        chat1 = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_id": session_key,
                "client_request_id": "req-idem-1",
                "message": "Hello lead",
            },
        )
        assert chat1.status == 200
        chat1_body = await chat1.json()
        assert len(gateway.sent_user_messages) == 1  # type: ignore[attr-defined]

        chat1_retry = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_id": session_key,
                "client_request_id": "req-idem-1",
                "message": "Hello lead",
            },
        )
        assert chat1_retry.status == 200
        assert len(gateway.sent_user_messages) == 1  # type: ignore[attr-defined]
        assert [m["message_id"] for m in (await chat1_retry.json())["messages"]] == [
            m["message_id"] for m in chat1_body["messages"]
        ]

        # Multipart send with session_id alias works (C07), and cross-user multipart returns 404.
        form = FormData()
        form.add_field("session_id", session_key)
        form.add_field("client_request_id", "req-multipart-1")
        form.add_field("message", "Multipart hello")
        form.add_field(
            "file",
            b"hello workspace attachment",
            filename="note.txt",
            content_type="text/plain",
        )
        mp_ok = await client.post("/api/workspace/chat", headers=headers_a, data=form)
        assert mp_ok.status == 200
        assert len(gateway.sent_user_messages) == 2  # type: ignore[attr-defined]

        form_foreign = FormData()
        form_foreign.add_field("session_id", session_key)
        form_foreign.add_field("client_request_id", "req-multipart-foreign")
        form_foreign.add_field("message", "Sneaky")
        form_foreign.add_field(
            "file",
            b"sneaky bytes",
            filename="note.txt",
            content_type="text/plain",
        )
        mp_foreign = await client.post(
            "/api/workspace/chat", headers=headers_b, data=form_foreign
        )
        assert mp_foreign.status == 404
        assert (await mp_foreign.json())["code"] == "not_found"

        # Mismatched session_key and session_id -> 400 bad_request.
        mismatch = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": session_key,
                "session_id": "other-id",
                "client_request_id": "req-mismatch-1",
                "message": "Mismatch",
            },
        )
        assert mismatch.status == 400
        assert (await mismatch.json())["code"] == "bad_request"

        # GET /api/workspace/sessions/{session_id}/messages returns Alpha's history, 404 to Beta.
        msgs_a = await client.get(
            f"/api/workspace/sessions/{session_key}/messages", headers=headers_a
        )
        assert msgs_a.status == 200
        assert len((await msgs_a.json())["messages"]) >= 2
        msgs_b = await client.get(
            f"/api/workspace/sessions/{session_key}/messages", headers=headers_b
        )
        assert msgs_b.status == 404
        assert (await msgs_b.json())["code"] == "not_found"

        # Steering / answering a waiting question routes through reply_to_pending_query.
        store.create_session(
            session_key="pending_session",
            conversation_id="conv_pending",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="user_alpha",
            chat_id=WEB_CHAT_CHAT_ID,
            owner_canonical_user_id="user_alpha",
        )
        gateway.waiting_question = "q_123"  # type: ignore[attr-defined]
        steer = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": "pending_session",
                "client_request_id": "req-steer-1",
                "message": "Proceed with plan B",
            },
        )
        assert steer.status == 200
        assert len(gateway.replies_to_pending) == 1  # type: ignore[attr-defined]
        assert gateway.replies_to_pending[0]["task_query_id"] == "q_123"  # type: ignore[attr-defined]

        # Archived thread chat returns normalized 409 JSON envelope with code='thread_archived' (C18).
        assert (
            website.application.sessions.archive_web_chat_session(  # type: ignore[attr-defined]
                session_key=session_key,
                owner_canonical_user_id="user_alpha",
            )
            is True
        )
        archived_chat = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": session_key,
                "client_request_id": "req-arch-1",
                "message": "After archive",
            },
        )
        assert archived_chat.status == 409
        archived_body = await archived_chat.json()
        assert archived_body["status"] == "error"
        assert archived_body["code"] == "thread_archived"


@pytest.mark.asyncio
async def test_objectives_and_tasks_http_controls_no_side_effect_sessions_and_single_standing_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify A3 objectives/tasks: no session fabrication (C01), cancel->remove, single standing check (C21/C22)."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    standing_calls = 0
    orig_verify = website.workspace_api.auth._verify_standing_sync  # type: ignore[attr-defined]

    def _spy_verify(**kwargs: object) -> bool:
        nonlocal standing_calls
        standing_calls += 1
        return bool(orig_verify(**kwargs))

    monkeypatch.setattr(
        website.workspace_api.auth, "_verify_standing_sync", _spy_verify  # type: ignore[attr-defined]
    )

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_beta.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Before any thread exists: reads return empty lists, controls return 409 no_thread,
        # and ZERO sessions are created in SQLite (C01).
        assert store.session_repository.list_sessions() == []
        obj_empty = await client.get("/api/workspace/objectives", headers=headers_a)
        assert obj_empty.status == 200
        assert (await obj_empty.json())["objectives"] == []

        tasks_empty = await client.get("/api/workspace/tasks", headers=headers_a)
        assert tasks_empty.status == 200
        assert (await tasks_empty.json())["tasks"] == []

        no_thread_obj = await client.post(
            "/api/workspace/objectives/obj_alpha_1/control",
            headers=headers_a,
            json={"action": "pause", "expected_record_digest": "a" * 64},
        )
        assert no_thread_obj.status == 409
        assert (await no_thread_obj.json())["code"] == "no_thread"

        no_thread_task = await client.post(
            "/api/workspace/tasks/control",
            headers=headers_a,
            json={
                "action": "cancel",
                "task_id": "task_alpha_1",
                "inventory_digest": "c" * 64,
            },
        )
        assert no_thread_task.status == 409
        assert (await no_thread_task.json())["code"] == "no_thread"
        assert store.session_repository.list_sessions() == []

        # Create one real Web Chat thread for Alpha.
        session_key = (
            await (
                await client.post("/api/workspace/sessions", headers=headers_a)
            ).json()
        )["session"]["session_key"]
        assert len(store.session_repository.list_sessions()) == 1

        # List objectives & run pause -> resume -> stop; verify standing check runs ONCE per request.
        standing_calls = 0
        objs = await client.get("/api/workspace/objectives", headers=headers_a)
        assert objs.status == 200
        assert [o["objective_id"] for o in (await objs.json())["objectives"]] == [
            "obj_alpha_1"
        ]
        assert standing_calls == 1

        for action, digest in (
            ("pause", "a" * 64),
            ("resume", "e" * 64),
            ("stop", "f" * 64),
        ):
            standing_calls = 0
            ctrl = await client.post(
                "/api/workspace/objectives/obj_alpha_1/control",
                headers=headers_a,
                json={"action": action, "expected_record_digest": digest},
            )
            assert ctrl.status == 200
            assert (await ctrl.json())["action"] == action
            assert standing_calls == 1

        # Timeout maps to 504 JSON code='timeout' (C05).
        gateway.timeout_next_objectives = True  # type: ignore[attr-defined]
        to_res = await client.get("/api/workspace/objectives", headers=headers_a)
        assert to_res.status == 504
        assert (await to_res.json())["code"] == "timeout"

        # Tasks list (defaulting to lead agent) + cancel (normalized to remove) + bad payload -> 400.
        standing_calls = 0
        t_list = await client.get("/api/workspace/tasks", headers=headers_a)
        assert t_list.status == 200
        t_body = await t_list.json()
        assert [t["root_task_id"] for t in t_body["tasks"]] == ["task_alpha_1"]
        assert standing_calls == 1

        bad_task = await client.post(
            "/api/workspace/tasks/control",
            headers=headers_a,
            json={"action": "cancel", "task_id": "task_alpha_1"},
        )
        assert bad_task.status == 400
        assert (await bad_task.json())["code"] == "bad_request"

        standing_calls = 0
        t_cancel = await client.post(
            "/api/workspace/tasks/control",
            headers=headers_a,
            json={
                "action": "cancel",
                "task_id": "task_alpha_1",
                "inventory_digest": "c" * 64,
            },
        )
        assert t_cancel.status == 200
        assert gateway.task_control_calls[-1]["action"] == "remove"  # type: ignore[attr-defined]
        assert gateway.task_control_calls[-1]["canonical_user_id"] == "user_alpha"  # type: ignore[attr-defined]
        assert standing_calls == 1

        # Cross-user objective & task control naming Alpha's session_key returns 404 JSON.
        foreign_obj = await client.post(
            "/api/workspace/objectives/obj_alpha_1/control",
            headers=headers_b,
            json={
                "session_key": session_key,
                "action": "stop",
                "expected_record_digest": "f" * 64,
            },
        )
        assert foreign_obj.status == 404
        assert (await foreign_obj.json())["code"] == "not_found"

        foreign_task = await client.post(
            "/api/workspace/tasks/control",
            headers=headers_b,
            json={
                "session_key": session_key,
                "action": "remove",
                "task_id": "task_alpha_1",
                "inventory_digest": "c" * 64,
            },
        )
        assert foreign_task.status == 404
        assert (await foreign_task.json())["code"] == "not_found"

        # Session count stayed exactly 1 and chat_id stayed 'web-chat' (C01).
        all_sessions = store.session_repository.list_sessions()
        assert len(all_sessions) == 1
        assert all_sessions[0].chat_id == WEB_CHAT_CHAT_ID


@pytest.mark.asyncio
async def test_stream_http_build_app_end_to_end_and_scheduled_token_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify A4 & C17 through real build_app(): live events, offline resume, and scheduled UA token revocation."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]

    now = [1_700_000_000.0]
    website.workspace_api.auth._clock = lambda: now[0]  # type: ignore[attr-defined]
    website.workspace_api.auth.sessions._clock = lambda: now[0]  # type: ignore[attr-defined]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        assert (await client.get("/api/workspace/events/stream")).status == 401
        bearer = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers = {"Authorization": f"Bearer {bearer}"}

        # Create one thread before opening stream.
        session_key = (
            await (
                await client.post("/api/workspace/sessions", headers=headers)
            ).json()
        )["session"]["session_key"]

        stream = await client.get("/api/workspace/events/stream", headers=headers)
        assert stream.status == 200
        ready_id, ready_type, ready_payload = await _read_sse_event(stream)
        assert ready_type == "ready"
        last_seq = int(ready_payload["seq"])  # type: ignore[arg-type]

        # Trigger live events through real /api/workspace/* HTTP endpoints: chat + inbox decide + objective pause + task cancel!
        assert (
            await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "stream-chat-1",
                    "message": "Trigger stream",
                },
            )
        ).status == 200
        assert (
            await client.post(
                "/api/workspace/inbox/requests/req_alpha_1/decision",
                headers=headers,
                json={"choice": "approve"},
            )
        ).status == 200
        assert (
            await client.post(
                "/api/workspace/objectives/obj_alpha_1/control",
                headers=headers,
                json={"action": "pause", "expected_record_digest": "a" * 64},
            )
        ).status == 200
        assert (
            await client.post(
                "/api/workspace/tasks/control",
                headers=headers,
                json={
                    "action": "cancel",
                    "task_id": "task_alpha_1",
                    "inventory_digest": "c" * 64,
                },
            )
        ).status == 200

        seen: set[str] = set()
        expected = {"thread.message", "inbox.decision", "objective.updated", "task.updated"}
        last_id = ready_id
        for _ in range(12):
            ev_id, ev_type, ev_payload = await _read_sse_event(stream)
            assert ev_id is not None
            seq = int(ev_payload["seq"])  # type: ignore[arg-type]
            assert seq > last_seq
            last_seq = seq
            last_id = ev_id
            seen.add(ev_type)
            if expected.issubset(seen):
                break
        assert expected.issubset(seen)

        # Revoke Alpha's underlying UA Web Chat token in SQLite and advance clock past 60s recheck interval:
        # scheduled recheck inside stream loop MUST emit event: unauthorized and close (C17)!
        assert (
            store.revoke_web_user_token(
                tok_alpha.record.token_id, canonical_user_id="user_alpha"  # type: ignore[attr-defined]
            )
            is True
        )
        now[0] += 65.0
        website.workspace_api.broker.notify("user_alpha")  # type: ignore[attr-defined]
        got_unauth = False
        for _ in range(10):
            _u_id, u_type, _u_payload = await _read_sse_event(stream)
            if u_type == "unauthorized":
                got_unauth = True
                break
        assert got_unauth is True
        stream.close()
        assert last_id is not None
        # Still exactly 1 session row with chat_id == 'web-chat' after all stream ticks (C01).
        rows = store.session_repository.list_sessions()
        assert len(rows) == 1
        assert rows[0].chat_id == WEB_CHAT_CHAT_ID



# ---------------------------------------------------------------------------
# Fix-round regression tests for findings F1-F13
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_workspace_refuses_privileged_slash_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: /api/workspace/chat refuses privileged slash commands with 403 and no side effects."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    tok_alpha = h["tok_alpha"]

    executed_commands: list[str] = []

    async def _exec_cmd(**kwargs: object) -> object:
        executed_commands.append(str(kwargs.get("raw_text") or ""))
        return SimpleNamespace(
            handled=True,
            text="Workspace help response.",
            session_key=kwargs.get("current_session_key"),
            transient_action=None,
        )

    monkeypatch.setattr(
        website.application,  # type: ignore[attr-defined]
        "execute_interactive_command",
        _exec_cmd,
    )

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        session_key = (
            await (
                await client.post("/api/workspace/sessions", headers=headers_a)
            ).json()
        )["session"]["session_key"]

        privileged_commands = (
            "/user token persist",
            "/USER list",
            "/access grant tool web_search",
            "/auth status",
            "/link code",
            "/accounts list",
            "/setup",
            "/mcp add demo",
            "/disable",
            "/upgrade",
            "/reply 123 hi",
        )
        for idx, cmd in enumerate(privileged_commands):
            res = await client.post(
                "/api/workspace/chat",
                headers=headers_a,
                json={
                    "session_key": session_key,
                    "client_request_id": f"req-priv-{idx}",
                    "message": cmd,
                },
            )
            assert res.status == 403, f"Expected 403 for {cmd!r}, got {res.status}"
            body = await res.json()
            assert body["status"] == "error"
            assert body["code"] == "forbidden"

        assert executed_commands == []
        assert gateway.sent_user_messages == []  # type: ignore[attr-defined]
        msgs_before = await (
            await client.get(
                f"/api/workspace/sessions/{session_key}/messages", headers=headers_a
            )
        ).json()
        assert msgs_before["messages"] == []

        # Non-privileged /help command remains permitted.
        ok_help = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": session_key,
                "client_request_id": "req-help-ok",
                "message": "/help",
            },
        )
        assert ok_help.status == 200
        assert executed_commands == ["/help"]


@pytest.mark.asyncio
async def test_sessions_chat_objectives_tasks_reject_non_web_chat_channels_without_mutating_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2: Non-Web-Chat (Telegram/Discord) sessions are refused with 404 across all workspace endpoints."""

    import sqlite3

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]

    tg_key = "telegram:tg-999:user_alpha"
    dc_key = "discord:dc-888:user_alpha"
    store.create_session(
        session_key=tg_key,
        conversation_id="conv_tg",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="tg_uid_alpha",
        chat_id="tg-999",
        owner_canonical_user_id="user_alpha",
    )
    store.create_session(
        session_key=dc_key,
        conversation_id="conv_dc",
        manager_agent_id="manager_1",
        channel_name="discord",
        user_id="dc_uid_alpha",
        chat_id="dc-888",
        owner_canonical_user_id="user_alpha",
    )

    def _snapshot_channels() -> list[tuple[object, ...]]:
        with sqlite3.connect(str(tmp_path / "gateway.db")) as conn:
            return conn.execute(
                "SELECT session_key, channel_name, chat_id, updated_at "
                "FROM gateway_sessions ORDER BY session_key"
            ).fetchall()

    before = _snapshot_channels()

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # Telegram/Discord sessions must not appear in /api/workspace/sessions.
        listed = await (
            await client.get("/api/workspace/sessions", headers=headers_a)
        ).json()
        assert listed["sessions"] == []

        # Every workspace endpoint naming a Telegram/Discord session_key returns 404 not_found.
        checks = [
            await client.get(
                "/api/workspace/objectives",
                headers=headers_a,
                params={"session_key": tg_key},
            ),
            await client.post(
                "/api/workspace/objectives/obj_alpha_1/control",
                headers=headers_a,
                json={
                    "session_key": tg_key,
                    "action": "pause",
                    "expected_record_digest": "a" * 64,
                },
            ),
            await client.get(
                "/api/workspace/tasks",
                headers=headers_a,
                params={"session_key": dc_key},
            ),
            await client.post(
                "/api/workspace/tasks/control",
                headers=headers_a,
                json={
                    "session_key": dc_key,
                    "action": "cancel",
                    "task_id": "task_alpha_1",
                    "inventory_digest": "c" * 64,
                },
            ),
            await client.post(
                "/api/workspace/chat",
                headers=headers_a,
                json={
                    "session_key": tg_key,
                    "client_request_id": "req-tg-chat",
                    "message": "Should fail",
                },
            ),
            await client.get(
                f"/api/workspace/sessions/{tg_key}/messages",
                headers=headers_a,
            ),
        ]
        for res in checks:
            assert res.status == 404
            body = await res.json()
            assert body["status"] == "error"
            assert body["code"] == "not_found"

    assert _snapshot_channels() == before


@pytest.mark.asyncio
async def test_objectives_operational_control_readonly_preserves_sqlite_sessions_and_saved_ask(
    tmp_path: Path,
) -> None:
    """F3: Real GatewayOperationalControlApplication never mutates gateway_sessions/channel_sessions on read/web control."""

    import sqlite3

    from assistant_gateway.application.operational_control import (
        GatewayOperationalControlApplication,
        GatewayOperationalControlSettings,
    )
    from assistant_gateway.application.request_context import (
        GatewayCommandPerson,
        GatewayRequestRoute,
    )
    from assistant_gateway.application.session_service import GatewaySessionService
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")

    older_key = "website:web-chat:alpha-older"
    active_key = "website:web-chat:alpha-active"
    saved_ask_key = "website:web-chat:alpha-saved-ask"

    store.create_session(
        session_key=older_key,
        conversation_id="conv_older",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    store.create_session(
        session_key=saved_ask_key,
        conversation_id="conv_saved_ask",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    store.create_session(
        session_key=active_key,
        conversation_id="conv_active",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    store.session_repository.set_active_session_for_channel(
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        thread_id=None,
        session_key=active_key,
    )

    # Mark saved_ask_key as an archived saved Ask thread and backdate older_key's updated_at
    # so any upsert_session call would immediately mutate SQLite.
    with sqlite3.connect(str(tmp_path / "gateway.db")) as conn:
        conn.execute(
            "UPDATE gateway_sessions SET saved_knowledge_page = 'kb/notes', status = 'archived' WHERE session_key = ?",
            (saved_ask_key,),
        )
        conn.execute(
            "UPDATE gateway_sessions SET updated_at = '2026-01-01T00:00:00Z' WHERE session_key = ?",
            (older_key,),
        )
        conn.commit()

    def _sqlite_snapshot() -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
        with sqlite3.connect(str(tmp_path / "gateway.db")) as conn:
            sessions_rows = conn.execute(
                "SELECT session_key, channel_name, chat_id, status, saved_knowledge_page, updated_at "
                "FROM gateway_sessions ORDER BY session_key"
            ).fetchall()
            channel_rows = conn.execute(
                "SELECT channel_name, user_id, chat_id, thread_id, session_key "
                "FROM gateway_channel_sessions ORDER BY channel_name, user_id, chat_id"
            ).fetchall()
            return sessions_rows, channel_rows

    before_sessions, before_channels = _sqlite_snapshot()

    class _FakeIds:
        def new_session_key(self) -> str:
            raise AssertionError("new_session_key must not be called")

        def new_conversation_id(self) -> str:
            raise AssertionError("new_conversation_id must not be called")

        def new_correlation_id(self) -> str:
            return "corr_test_1"

    class _FakeRequestContext:
        users_enabled = True

        def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
            return route.canonical_user_id

        def requester_presentation_for_session(
            self, session: object, route: GatewayRequestRoute
        ) -> object:
            _ = session
            return SimpleNamespace(
                canonical_user_id=route.canonical_user_id,
                display_name="User Alpha",
                timezone="UTC",
            )

        def manager_principal(self, route: GatewayRequestRoute) -> GatewayCommandPerson:
            return GatewayCommandPerson(
                canonical_user_id=str(route.canonical_user_id or "user_alpha"),
                team_id="team_test",
                roles=("owner",),
            )

    class _FakeTeamCommands:
        async def request(
            self,
            command_name: str,
            body: dict[str, object],
            *,
            person_id: str,
        ) -> dict[str, object]:
            _ = person_id
            if command_name == "objectives.list":
                return {
                    "outcome": "ok",
                    "objectives": [
                        {
                            "objective_id": "obj_1",
                            "seen_version": "a" * 64,
                            "title": "Alpha objective",
                            "desired_outcome": "Deliver milestone.",
                            "status": "active",
                            "horizon": "finite",
                            "priority": "normal",
                            "updated_at": "2026-12-23T00:00:00Z",
                        }
                    ],
                    "next_offset": None,
                }
            return {
                "outcome": "ok",
                "objective_id": body.get("objective_id"),
                "status": "paused",
                "seen_version": "b" * 64,
                "message": "Paused.",
                "receipts": [],
                "incomplete": [],
            }

    session_service = GatewaySessionService(
        repository=store.session_repository,
        id_generator=_FakeIds(),  # type: ignore[arg-type]
        authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_test",
    )
    ops = GatewayOperationalControlApplication(
        settings=GatewayOperationalControlSettings(
            response_route="gateway",
            default_session_key=active_key,
            default_owner_canonical_user_id="user_alpha",
        ),
        sessions=session_service,
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        requests=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_agent_id="manager_1"),  # type: ignore[arg-type]
        id_generator=_FakeIds(),  # type: ignore[arg-type]
        team_commands=_FakeTeamCommands(),  # type: ignore[arg-type]
        local_responses=SimpleNamespace(),  # type: ignore[arg-type]
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
    )

    from assistant_gateway.application.website_application import (
        GatewayRouteContextV1,
        WebObjectiveControlRequestV1,
    )
    from assistant_gateway.application.website_services import (
        WebsiteOperationsApplication,
    )

    web_ops = WebsiteOperationsApplication(
        team=SimpleNamespace(),  # type: ignore[arg-type]
        mcp=SimpleNamespace(),  # type: ignore[arg-type]
        event_output=SimpleNamespace(),  # type: ignore[arg-type]
        operational_controls=ops,
        team_commands=_FakeTeamCommands(),  # type: ignore[arg-type]
        schedules=SimpleNamespace(),  # type: ignore[arg-type]
        memory_operations=SimpleNamespace(),  # type: ignore[arg-type]
        workspace_browser=SimpleNamespace(),  # type: ignore[arg-type]
    )

    older_ctx = GatewayRouteContextV1(
        session_key=older_key,
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id="user_alpha",
    )
    saved_ctx = GatewayRouteContextV1(
        session_key=saved_ask_key,
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id="user_alpha",
    )

    # 1. WebsiteOperationsApplication.list_web_chat_objectives passes for_web=True -> read-only on older & archived saved Ask threads (F3/C31).
    objs_older = await web_ops.list_web_chat_objectives(older_ctx)
    assert [o.objective_id for o in objs_older.objectives] == ["obj_1"]
    objs_saved = await web_ops.list_web_chat_objectives(saved_ctx)
    assert [o.objective_id for o in objs_saved.objectives] == ["obj_1"]

    # 2. WebsiteOperationsApplication.control_web_chat_objective passes for_web=True -> read-only on older & archived saved Ask threads (F3/C31).
    ctrl_older = await web_ops.control_web_chat_objective(
        WebObjectiveControlRequestV1(
            context=older_ctx,
            objective_id="obj_1",
            action="pause",
            expected_record_digest="a" * 64,
        )
    )
    assert ctrl_older.success is True
    ctrl_saved = await web_ops.control_web_chat_objective(
        WebObjectiveControlRequestV1(
            context=saved_ctx,
            objective_id="obj_1",
            action="pause",
            expected_record_digest="a" * 64,
        )
    )
    assert ctrl_saved.success is True

    # ZERO mutations to gateway_sessions (including updated_at) or gateway_channel_sessions!
    after_sessions, after_channels = _sqlite_snapshot()
    assert after_sessions == before_sessions
    assert after_channels == before_channels


@pytest.mark.asyncio
async def test_stream_stale_reconnect_preserves_live_subscriber_diffs_and_validates_cursor_first(
    tmp_path: Path,
) -> None:
    """F4: Stale stream_id reconnect does not suppress live subscriber diffs and validates transcript cursor before probing."""

    from aiohttp.test_utils import TestClient, TestServer

    from assistant_gateway.application.website_services import (
        WebsiteTranscriptApplication,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
        format_workspace_cursor,
        stream_workspace_events,
    )
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
    from tests.test_gateway_transcript import _create_web_session, _service

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _create_web_session(store, session_key="website:web-chat:alpha", owner="user_alpha")
    transcript_svc = _service(store)
    web_transcripts = WebsiteTranscriptApplication(
        credential_actions=lambda _owner: (),
        transcript=transcript_svc,
        session_repository=store.session_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_test",
    )

    state: dict[str, object] = {"reviews": [], "inbox_probes": 0}

    async def _inbox(_owner: str, _q: object) -> dict[str, object]:
        state["inbox_probes"] = int(state["inbox_probes"]) + 1  # type: ignore[arg-type]
        return {"reviews": list(state["reviews"])}  # type: ignore[arg-type]

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            person=lambda _u: SimpleNamespace(roles=("owner",)),
            inbox=_inbox,
            counts=lambda _u: asyncio.sleep(
                0,
                result={
                    "decidable_requests": len(state["reviews"]),  # type: ignore[arg-type]
                    "unread_notices": 0,
                },
            ),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [
                SimpleNamespace(session_key="website:web-chat:alpha")
            ],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(
                0, result=SimpleNamespace(model_dump=lambda **_k: {"objectives": []})
            ),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=web_transcripts,
    )

    session_store = WorkspaceSessionStore(ttl_seconds=600)
    tok_alpha, _ = session_store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_alpha",
    )
    auth = WorkspaceAuthSupport(application=fake_app, sessions=session_store)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        poll_interval_seconds=0.05,
        thread_status_interval_seconds=60.0,
        inbox_interval_seconds=60.0,
        objectives_interval_seconds=60.0,
        tasks_interval_seconds=60.0,
    )

    async def _handle_stream(req: web.Request) -> web.StreamResponse:
        return await stream_workspace_events(req, auth=auth, broker=broker)

    app = web.Application()
    app.router.add_get("/api/workspace/events/stream", _handle_stream)
    app.on_shutdown.append(broker.close)
    headers = {"Authorization": f"Bearer {tok_alpha}"}

    async with TestClient(TestServer(app)) as client:
        # Part A: Client A opens a live stream on the current stream_id.
        client_a = await client.get("/api/workspace/events/stream", headers=headers)
        _ready_id, ready_type, _ready_payload = await _read_sse_event(client_a)
        assert ready_type == "ready"
        valid_tc = web_transcripts.snapshot_cursor()

        # New inbox request appears. Before Client A polls, Client B reconnects with an OLD stream_id!
        state["reviews"] = [{"request_id": "req_live_1", "title": "Approve tool"}]
        stale_cursor = format_workspace_cursor(
            stream_id="ws_000000000000",
            state_seq=0,
            transcript_cursor=valid_tc,
        )
        client_b = await client.get(
            "/api/workspace/events/stream",
            headers=headers,
            params={"after": stale_cursor},
        )
        _b_id, b_type, b_payload = await _read_sse_event(client_b)
        assert b_type == "resync"
        assert len(b_payload["data"]["inbox"]["requests"]) == 1  # type: ignore[index]

        # Client A MUST STILL receive the live inbox.request diff event!
        _a_id, a_type, a_payload = await _read_sse_event(client_a)
        assert a_type == "inbox.request"
        assert a_payload["data"]["request_id"] == "req_live_1"  # type: ignore[index]
        client_a.close()
        client_b.close()

        # Part B: Reconnect with old stream_id AND an invalid/replaced transcript_cursor
        # must emit cursor_reset_required WITHOUT calling refresh_owner (no new inbox probes)!
        probes_before = int(state["inbox_probes"])  # type: ignore[arg-type]
        bad_tc_cursor = format_workspace_cursor(
            stream_id="ws_111111111111",
            state_seq=0,
            transcript_cursor="invalid_replaced_transcript_cursor",
        )
        client_c = await client.get(
            "/api/workspace/events/stream",
            headers=headers,
            params={"after": bad_tc_cursor},
        )
        _c_id, c_type, c_payload = await _read_sse_event(client_c)
        assert c_type == "cursor_reset_required"
        assert "current_cursor" in c_payload
        assert int(state["inbox_probes"]) == probes_before  # type: ignore[arg-type]
        client_c.close()


@pytest.mark.asyncio
async def test_inbox_real_decision_choices_passthrough_and_log_injection_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F5 + F6: Real AccessReviewChoice/CHANGE_REVIEW_CHOICES passthrough and control-char log guard."""

    from aiohttp.test_utils import TestClient, TestServer

    caplog.set_level("INFO")
    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    tok_alpha = h["tok_alpha"]

    # Add two extra waiting requests for alpha to test approve_read, approve_task, and use_change.
    gateway.access_inbox.requests["req_alpha_2"] = {  # type: ignore[attr-defined]
        "request_id": "req_alpha_2",
        "owner_id": "user_alpha",
        "status": "waiting",
        "title": "Read access",
        "can_decide": True,
    }
    gateway.access_inbox.requests["req_alpha_3"] = {  # type: ignore[attr-defined]
        "request_id": "req_alpha_3",
        "owner_id": "user_alpha",
        "status": "waiting",
        "title": "Change review",
        "can_decide": True,
    }

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        # F6: Unauthenticated request with newline in request_id still returns 401.
        unauth_nl = await client.get(
            "/api/workspace/inbox/requests/req_alpha_1%0Aforged=1"
        )
        assert unauth_nl.status == 401

        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # F5: Bogus legacy choice name is rejected with 409 refused.
        bogus = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            headers=headers_a,
            json={"choice": "approve_read_only"},
        )
        assert bogus.status == 409
        assert (await bogus.json())["code"] == "refused"

        # F5: Real choices + optional checkbox fields pass through cleanly.
        ok_read = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1/decision",
            headers=headers_a,
            json={
                "choice": "approve_read",
                "note": "Read only ok",
                "keep": True,
                "kept_item_ids": ["item_1"],
                "keep_hours": 12,
                "hand_on": False,
            },
        )
        assert ok_read.status == 200
        last_call = gateway.access_inbox.decide_calls[-1]  # type: ignore[attr-defined]
        assert last_call["choice"] == "approve_read"
        assert last_call["keep"] is True
        assert last_call["kept_item_ids"] == ("item_1",)
        assert last_call["keep_hours"] == 12
        assert last_call["hand_on"] is False

        ok_task = await client.post(
            "/api/workspace/inbox/requests/req_alpha_2/decision",
            headers=headers_a,
            json={"choice": "approve_task"},
        )
        assert ok_task.status == 200
        assert (await ok_task.json())["review"]["decision"] == "approve_task"

        ok_change = await client.post(
            "/api/workspace/inbox/requests/req_alpha_3/decision",
            headers=headers_a,
            json={"choice": "use_change"},
        )
        assert ok_change.status == 200
        assert (await ok_change.json())["review"]["decision"] == "use_change"

        # F6: Control characters (%0A / %0D) in request_id are rejected with 400 bad_request
        # and never forge raw newline-separated log lines.
        caplog.clear()
        nl_review = await client.get(
            "/api/workspace/inbox/requests/req_alpha_1%0Aforged=1",
            headers=headers_a,
        )
        assert nl_review.status == 400
        assert (await nl_review.json())["code"] == "bad_request"

        nl_decide = await client.post(
            "/api/workspace/inbox/requests/req_alpha_1%0Aforged=1/decision",
            headers=headers_a,
            json={"choice": "approve"},
        )
        assert nl_decide.status == 400
        assert (await nl_decide.json())["code"] == "bad_request"
        for rec in caplog.records:
            assert "\nforged=1" not in rec.getMessage()

        # F6: Unhandled 500 log escapes request.path via %r.
        caplog.clear()
        gateway.access_inbox.raise_on_next_inbox = True  # type: ignore[attr-defined]
        err_res = await client.get("/api/workspace/inbox", headers=headers_a)
        assert err_res.status == 500
        assert any(
            "event=workspace_api_unhandled_error path='/api/workspace/inbox'"
            in rec.getMessage()
            for rec in caplog.records
        )


@pytest.mark.asyncio
async def test_stream_graceful_shutdown_closes_open_sse_and_cancels_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F7: aiohttp app shutdown closes active SSE connections promptly and cancels tracked broker tasks."""

    import time

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    tok_alpha = h["tok_alpha"]
    broker = website.workspace_api.broker  # type: ignore[attr-defined]
    # Keep poll interval long so without broker.close() shutdown would stall!
    broker.poll_interval_seconds = 30.0

    server = TestServer(website.build_app())  # type: ignore[attr-defined]
    client = TestClient(server)
    await client.start_server()
    try:
        bearer = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers = {"Authorization": f"Bearer {bearer}"}

        stream_resp = await client.get("/api/workspace/events/stream", headers=headers)
        assert stream_resp.status == 200
        _ready_id, ready_type, _ready_payload = await _read_sse_event(stream_resp)
        assert ready_type == "ready"

        # Register an artificial long-running task on the stream to verify close() cancels and drains it.
        stream_obj = broker.stream_for("user_alpha")
        lingering = asyncio.create_task(asyncio.sleep(60.0))
        stream_obj._domain_inflight["test_lingering"] = lingering

        started = time.monotonic()
        await client.close()
        elapsed = time.monotonic() - started

        assert broker.closing is True
        assert elapsed < 2.0
        assert lingering.done()
        stream_resp.close()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stream_tasks_concurrent_per_agent_isolation_departure_and_last_thread_archive() -> (
    None
):
    """F8: Task probes run concurrently with per-agent isolation, emit removed=True on departure, and clear cache when last thread archives."""

    import time

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    state: dict[str, object] = {
        "has_thread": True,
        "members": [{"agent_id": "agent_slow"}, {"agent_id": "agent_fast"}],
        "fast_tasks": [{"root_task_id": "t_fast_1", "state": "in_progress"}],
        "objectives": [
            {
                "objective_id": "obj_1",
                "record_digest": "a" * 64,
                "status": "active",
                "updated_at": "2026-12-23T00:00:00Z",
            }
        ],
    }

    async def _tasks(req: object) -> object:
        agent_id = str(getattr(req, "agent_id", ""))
        if agent_id == "agent_slow":
            await asyncio.sleep(5.0)
        return SimpleNamespace(
            model_dump=lambda **_kw: {
                "tasks": list(state["fast_tasks"]),  # type: ignore[arg-type]
                "total": len(state["fast_tasks"]),  # type: ignore[arg-type]
                "queued_count": 0,
                "current_count": len(state["fast_tasks"]),  # type: ignore[arg-type]
                "inventory_digest": "b" * 64,
            }
        )

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            person=lambda _u: SimpleNamespace(roles=("owner",)),
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(
                0, result={"decidable_requests": 0, "unread_notices": 0}
            ),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: (
                [SimpleNamespace(session_key="website:web-chat:alpha-1")]
                if state["has_thread"]
                else []
            ),
            can_access_web_chat_session=lambda **_kw: bool(state["has_thread"]),
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {"objectives": list(state["objectives"])}  # type: ignore[arg-type]
                ),
            ),
            list_web_chat_tasks=_tasks,
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": list(state["members"])}  # type: ignore[arg-type]
            ),
        ),
        transcripts=SimpleNamespace(),
    )

    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        probe_timeout_seconds=0.12,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=0.0,
        objectives_interval_seconds=0.0,
        tasks_interval_seconds=0.0,
    )

    # 1. Baseline refresh with one hanging agent + one healthy agent succeeds promptly and keeps agent_fast!
    t0 = time.monotonic()
    stream = await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    snap = stream.resync_payload()
    assert "agent_fast" in snap["tasks_by_agent"]
    assert "obj_1" in {o["objective_id"] for o in snap["objectives"]}

    # 2. Healthy agent_fast updates while agent_slow still times out -> emits task.updated for agent_fast!
    state["fast_tasks"] = [
        {"root_task_id": "t_fast_1", "state": "in_progress"},
        {"root_task_id": "t_fast_2", "state": "queued"},
    ]
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    events = stream.events_after(0)
    assert any(
        ev.event_type == "task.updated" and ev.data.get("agent_id") == "agent_fast"
        for ev in events
    )
    seq_after_update = stream.latest_state_seq

    # 3. agent_fast departs from team presence -> emits task.updated with removed=True and removes from cache!
    state["members"] = []
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    depart_events = stream.events_after(seq_after_update)
    assert any(
        ev.event_type == "task.updated"
        and ev.data.get("agent_id") == "agent_fast"
        and ev.data.get("removed") is True
        and ev.data.get("tasks") == []
        for ev in depart_events
    )
    assert stream.resync_payload()["tasks_by_agent"] == {}
    seq_after_depart = stream.latest_state_seq

    # 4. User has no Web Chat thread at all (default_session_key -> None) -> clears cached objectives and emits removal!
    state["has_thread"] = False
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    archive_events = stream.events_after(seq_after_depart)
    assert any(
        ev.event_type == "objective.updated"
        and ev.data.get("objective_id") == "obj_1"
        and ev.data.get("action") == "removed"
        for ev in archive_events
    )
    assert stream.resync_payload()["objectives"] == []


@pytest.mark.asyncio
async def test_stream_refresh_owner_cancellation_force_all_coalescing_and_exception_handling(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F9: Cancelled caller does not clear _inflight_refresh; concurrent force_all coalesces; failed background task is retrieved."""

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    caplog.set_level("WARNING")
    started = asyncio.Event()
    release = asyncio.Event()
    run_count = 0
    should_fail = False

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(),
        sessions=SimpleNamespace(),
        operations=SimpleNamespace(),
        transcripts=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(application=fake_app, auth=auth)  # type: ignore[arg-type]

    async def _controlled_run_refresh(
        stream: object, *, force_all: bool, baseline_only: bool
    ) -> None:
        nonlocal run_count
        _ = (stream, force_all, baseline_only)
        run_count += 1
        started.set()
        await release.wait()
        if should_fail:
            raise RuntimeError("boom inside background refresh")

    broker._run_refresh = _controlled_run_refresh  # type: ignore[method-assign]

    # 1. Caller 1 is cancelled mid-flight; Caller 2 joins the same in-flight task (no duplicate refresh!).
    caller1 = asyncio.create_task(broker.refresh_owner("user_alpha", force_all=True))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    stream = broker.stream_for("user_alpha")
    inflight_task = stream._inflight_refresh
    assert inflight_task is not None

    caller1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller1
    # Cancelled caller MUST NOT clear _inflight_refresh while the shielded task is still running!
    assert stream._inflight_refresh is inflight_task

    caller2 = asyncio.create_task(broker.refresh_owner("user_alpha", force_all=True))
    await asyncio.sleep(0.02)
    assert run_count == 1
    release.set()
    await caller2
    await asyncio.sleep(0)
    assert run_count == 1
    assert stream._inflight_refresh is None

    # 2. If the shielded task fails after its caller was cancelled, done-callback retrieves & logs the exception.
    started.clear()
    release.clear()
    should_fail = True
    caller3 = asyncio.create_task(broker.refresh_owner("user_alpha", force_all=True))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    bg_task = stream._inflight_refresh
    assert bg_task is not None
    caller3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller3
    release.set()
    await asyncio.gather(bg_task, return_exceptions=True)
    await asyncio.sleep(0)
    assert stream._inflight_refresh is None
    assert any(
        "event=workspace_api_refresh_failed" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_stream_objective_subgoal_and_task_blocker_emit_updates() -> None:
    """F10: Payload-level diffs detect objective subgoal/plan edits and task blocker/activity edits even when digests are unchanged."""

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    state: dict[str, object] = {
        "objectives": [
            {
                "objective_id": "obj_1",
                "record_digest": "a" * 64,
                "status": "active",
                "updated_at": "2026-12-23T00:00:00Z",
                "plan_summary": "Step 1 running",
                "subgoals": [{"step_id": "s1", "status": "in_progress"}],
            }
        ],
        "tasks": [
            {
                "root_task_id": "task_1",
                "state": "in_progress",
                "blocker": None,
                "latest_activity": "Starting",
            }
        ],
    }

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(
                0, result={"decidable_requests": 0, "unread_notices": 0}
            ),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [
                SimpleNamespace(session_key="website:web-chat:alpha-1")
            ],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {"objectives": list(state["objectives"])}  # type: ignore[arg-type]
                ),
            ),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_kw: {
                        "tasks": list(state["tasks"]),  # type: ignore[arg-type]
                        "total": 1,
                        "queued_count": 0,
                        "current_count": 1,
                        "inventory_digest": "b" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": [{"agent_id": "agent_lead"}]}
            ),
        ),
        transcripts=SimpleNamespace(),
    )

    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=0.0,
        objectives_interval_seconds=0.0,
        tasks_interval_seconds=0.0,
    )
    stream = await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
    assert stream.events_after(0) == []

    # Mutate ONLY subgoal/plan_summary and task blocker/latest_activity while keeping both digests identical!
    state["objectives"] = [
        {
            "objective_id": "obj_1",
            "record_digest": "a" * 64,
            "status": "active",
            "updated_at": "2026-12-23T00:00:00Z",
            "plan_summary": "Step 1 done; Step 2 running",
            "subgoals": [{"step_id": "s1", "status": "completed"}],
        }
    ]
    state["tasks"] = [
        {
            "root_task_id": "task_1",
            "state": "in_progress",
            "blocker": "Waiting for approval",
            "latest_activity": "Blocked on access request",
        }
    ]
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    events = stream.events_after(0)
    assert {ev.event_type for ev in events} == {"objective.updated", "task.updated"}


@pytest.mark.asyncio
async def test_tasks_empty_presence_validates_foreign_session_key_and_empty_objectives_schema_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F11: Empty team presence still validates explicit foreign session_key (404), and empty objectives includes schema_version=1."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    # Simulate zero observed team members.
    monkeypatch.setattr(
        gateway,
        "list_web_chat_team_members",
        lambda *, presence_only=False: [],
    )

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_beta.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Empty objectives response includes schema_version: 1.
        empty_obj = await client.get("/api/workspace/objectives", headers=headers_a)
        assert empty_obj.status == 200
        assert await empty_obj.json() == {
            "status": "ok",
            "schema_version": 1,
            "objectives": [],
        }

        alpha_session = (
            await (
                await client.post("/api/workspace/sessions", headers=headers_a)
            ).json()
        )["session"]["session_key"]

        # With empty team presence, Beta naming Alpha's session_key gets 404 on BOTH GET and POST /tasks!
        foreign_get = await client.get(
            "/api/workspace/tasks",
            headers=headers_b,
            params={"session_key": alpha_session},
        )
        assert foreign_get.status == 404
        assert (await foreign_get.json())["code"] == "not_found"

        foreign_post = await client.post(
            "/api/workspace/tasks/control",
            headers=headers_b,
            json={
                "session_key": alpha_session,
                "action": "cancel",
                "task_id": "task_1",
                "inventory_digest": "c" * 64,
            },
        )
        assert foreign_post.status == 404
        assert (await foreign_post.json())["code"] == "not_found"


@pytest.mark.asyncio
async def test_auth_http_middleware_runs_off_event_loop_and_503_global_capacity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F12: Standing verification runs off the event-loop thread once per request, and global cap returns 503."""

    import threading

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    identity_svc: GatewayIdentityService = h["identity"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    _register_user(
        store, canonical_user_id="user_gamma", display_name="User Gamma", role="member"
    )
    tok_gamma = identity_svc.issue_web_token(
        canonical_user_id="user_gamma", label="Gamma WS"
    )
    assert tok_gamma is not None

    website.workspace_api.auth.sessions._max_sessions = 2  # type: ignore[attr-defined]
    website.workspace_api.auth.sessions._max_sessions_per_user = 1  # type: ignore[attr-defined]

    loop_thread_id = threading.get_ident()
    verify_thread_ids: list[int] = []
    orig_verify = website.workspace_api.auth._verify_standing_sync  # type: ignore[attr-defined]

    def _spy_verify(**kwargs: object) -> bool:
        verify_thread_ids.append(threading.get_ident())
        return bool(orig_verify(**kwargs))

    monkeypatch.setattr(
        website.workspace_api.auth, "_verify_standing_sync", _spy_verify  # type: ignore[attr-defined]
    )

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        r_a = await client.post(
            "/api/workspace/auth",
            json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
        )
        assert r_a.status == 200
        bearer_a = (await r_a.json())["access_token"]

        r_b = await client.post(
            "/api/workspace/auth",
            json={"token": tok_beta.raw_token},  # type: ignore[attr-defined]
        )
        assert r_b.status == 200
        bearer_b = (await r_b.json())["access_token"]

        # 3rd distinct user at global cap=2 receives HTTP 503 session_capacity_exceeded!
        r_g = await client.post(
            "/api/workspace/auth",
            json={"token": tok_gamma.raw_token},
        )
        assert r_g.status == 503
        g_body = await r_g.json()
        assert g_body["status"] == "error"
        assert g_body["code"] == "session_capacity_exceeded"

        # Existing Alpha and Beta sessions remain valid and verify off the event loop!
        verify_thread_ids.clear()
        inbox_a = await client.get(
            "/api/workspace/inbox",
            headers={"Authorization": f"Bearer {bearer_a}"},
        )
        assert inbox_a.status == 200
        assert len(verify_thread_ids) == 1
        assert verify_thread_ids[0] != loop_thread_id

        sess_b = await client.get(
            "/api/workspace/session",
            headers={"Authorization": f"Bearer {bearer_b}"},
        )
        assert sess_b.status == 200


@pytest.mark.asyncio
async def test_auth_and_stream_non_ascii_token_and_unicode_or_oversized_cursor_seq(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F13: Non-ASCII auth tokens return 401 and Unicode/oversized cursor sequences return 400 (never 500)."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    tok_alpha = h["tok_alpha"]

    # Direct service-level check on both browser and workspace auth paths.
    assert website.application.identity.authenticate_workspace_token("tok_é_🚀") is None  # type: ignore[attr-defined]
    assert website.application.identity.authenticate_web_chat_token("tok_é_🚀") is None  # type: ignore[attr-defined]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        non_ascii_auth = await client.post(
            "/api/workspace/auth", json={"token": "tok_é_🚀"}
        )
        assert non_ascii_auth.status == 401
        assert (await non_ascii_auth.json())["code"] == "unauthorized"

        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # Superscript Unicode digit '²' and 5000-digit integer must return 400 bad_request (never 500).
        for bad_cursor in (
            "ws1:ws_0123456789ab:²:abc",
            f"ws1:ws_0123456789ab:{'9' * 5000}:abc",
        ):
            res = await client.get(
                "/api/workspace/events/stream",
                headers=headers_a,
                params={"after": bad_cursor},
            )
            assert res.status == 400
            body = await res.json()
            assert body["status"] == "error"
            assert body["code"] == "bad_request"


@pytest.mark.asyncio
async def test_stream_refresh_owner_no_spin_on_stuck_dirty_domain() -> None:
    """C26: refresh_owner does not busy-spin when a dirty domain's probe is stuck in _domain_inflight."""

    import threading
    import time

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        DOMAIN_THREAD_STATUS,
        WorkspaceEventBroker,
    )

    gate = threading.Event()
    run_refresh_calls = 0

    def blocked_threads(**_kw: object) -> list[object]:
        gate.wait(timeout=5.0)
        return [SimpleNamespace(session_key="website:web-chat:alpha-1")]

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            person=lambda _u: SimpleNamespace(roles=("owner",)),
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(
                0, result={"decidable_requests": 0, "unread_notices": 0}
            ),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=blocked_threads,
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(
                0, result=SimpleNamespace(model_dump=lambda **_k: {"objectives": []})
            ),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    auth.default_session_key = lambda _owner: "website:web-chat:alpha-1"  # type: ignore[method-assign]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        probe_timeout_seconds=0.05,
        thread_status_interval_seconds=60.0,
        inbox_interval_seconds=60.0,
        objectives_interval_seconds=60.0,
        tasks_interval_seconds=60.0,
    )

    orig_run_refresh = broker._run_refresh

    async def _counting_run_refresh(*args: object, **kwargs: object) -> None:
        nonlocal run_refresh_calls
        run_refresh_calls += 1
        await orig_run_refresh(*args, **kwargs)  # type: ignore[arg-type]

    broker._run_refresh = _counting_run_refresh  # type: ignore[method-assign]

    try:
        # 1. Start baseline refresh so thread_status times out at 0.05s and stays stuck in _domain_inflight.
        await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
        stream = broker.stream_for("user_alpha")
        assert DOMAIN_THREAD_STATUS in stream._domain_inflight
        assert not stream._domain_inflight[DOMAIN_THREAD_STATUS].done()

        # 2. Mark the stuck domain dirty and call refresh_owner -> must return promptly with <= 2 _run_refresh calls (no busy spin!).
        run_refresh_calls = 0
        broker.notify("user_alpha", domains=(DOMAIN_THREAD_STATUS,))
        started = time.monotonic()
        await asyncio.wait_for(
            broker.refresh_owner("user_alpha", force_all=False, baseline_only=False),
            timeout=1.0,
        )
        elapsed = time.monotonic() - started
        assert elapsed < 0.2
        assert run_refresh_calls <= 2
    finally:
        gate.set()
        await broker.close()


@pytest.mark.asyncio
async def test_stream_broker_close_wakes_waiters_and_preserves_caller_cancellation() -> None:
    """C27: broker.close() wakes wait_for_generation directly (woke=True < 0.2s) and refresh_owner re-raises direct caller cancellation."""

    import time

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(),
        sessions=SimpleNamespace(),
        operations=SimpleNamespace(),
        transcripts=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(application=fake_app, auth=auth)  # type: ignore[arg-type]
    stream = broker.stream_for("user_alpha")
    initial_gen = stream.wakeup_generation

    # 1. Direct close() wakes a long waiter with woke=True promptly (without cancelling its own wake-up).
    waiter = asyncio.create_task(stream.wait_for_generation(initial_gen, 5.0))
    await asyncio.sleep(0.02)
    t0 = time.monotonic()
    await broker.close()
    new_gen, woke = await asyncio.wait_for(waiter, timeout=1.0)
    elapsed = time.monotonic() - t0
    assert woke is True
    assert new_gen > initial_gen
    assert elapsed < 0.2

    # 2. If a caller awaiting refresh_owner is directly cancelled even after _closing is set,
    # CancelledError MUST propagate (not be swallowed by _closing).
    broker2 = WorkspaceEventBroker(application=fake_app, auth=auth)  # type: ignore[arg-type]
    started = asyncio.Event()
    never = asyncio.Event()

    async def _hang(_s: object, *, force_all: bool, baseline_only: bool) -> None:
        _ = (force_all, baseline_only)
        started.set()
        await never.wait()

    broker2._run_refresh = _hang  # type: ignore[method-assign]
    caller = asyncio.create_task(broker2.refresh_owner("user_alpha", force_all=True))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    broker2._closing = True
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    await broker2.close()


@pytest.mark.asyncio
async def test_stream_waiter_after_cancelled_creator_picks_up_mid_probe_notify() -> None:
    """C30: When the creator of an in-flight refresh is cancelled and a notify arrives mid-probe, a waiting handler repeats once."""

    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        DOMAIN_INBOX,
        WorkspaceEventBroker,
    )

    inbox_started = asyncio.Event()
    inbox_release = asyncio.Event()
    inbox_calls = 0

    async def _slow_inbox(_owner: str, _q: object) -> dict[str, object]:
        nonlocal inbox_calls
        inbox_calls += 1
        if inbox_calls == 1:
            inbox_started.set()
            await inbox_release.wait()
        return {"reviews": [{"request_id": f"req_{inbox_calls}", "title": "Need access"}]}

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(
            inbox=_slow_inbox,
            counts=lambda _u: asyncio.sleep(
                0, result={"decidable_requests": 1, "unread_notices": 0}
            ),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [
                SimpleNamespace(session_key="website:web-chat:alpha-1")
            ],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(
                0, result=SimpleNamespace(model_dump=lambda **_k: {"objectives": []})
            ),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=SimpleNamespace(),
    )
    auth = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth,
        probe_timeout_seconds=2.0,
        thread_status_interval_seconds=60.0,
        inbox_interval_seconds=60.0,
        objectives_interval_seconds=60.0,
        tasks_interval_seconds=60.0,
    )

    # 1. Creator starts force_all refresh and blocks inside inbox probe #1.
    creator = asyncio.create_task(
        broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    )
    await asyncio.wait_for(inbox_started.wait(), timeout=2.0)

    # 2. Creator disconnects (cancelled); then notify(DOMAIN_INBOX) arrives mid-probe BEFORE waiter joins!
    creator.cancel()
    with pytest.raises(asyncio.CancelledError):
        await creator
    broker.notify("user_alpha", domains=(DOMAIN_INBOX,))

    # 3. Waiter joins the still-running refresh -> must compare against _inflight_dirty_gen
    #    (captured when the refresh started) and execute follow-up inbox probe #2!
    waiter = asyncio.create_task(
        broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    )
    await asyncio.sleep(0.02)
    inbox_release.set()
    stream = await asyncio.wait_for(waiter, timeout=2.0)

    assert inbox_calls == 2
    assert DOMAIN_INBOX not in stream._dirty_domains
    await broker.close()


@pytest.mark.asyncio
async def test_gateway_objective_hydration_inline_blob_and_defensive_bounds() -> None:
    """Checkpoint 4: _hydrate_objective_item decodes Protocol 1.9 tracking fields inline, from details_file blobs, and under Protocol 1.8."""

    from assistant_gateway.application.operational_control import _hydrate_objective_item
    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENT_POINTS,
        MAX_OBJECTIVE_MEASUREMENTS,
        MAX_OBJECTIVE_NEEDS,
        MAX_OBJECTIVE_PROPOSALS,
    )

    inline_wire = {
        "objective_id": "obj_track_1",
        "seen_version": "a" * 64,
        "title": "Ship Objective Tracking",
        "desired_outcome": {"type": "inline", "text": "External displays read full state."},
        "status": "active",
        "horizon": "long_horizon",
        "priority": "high",
        "updated_at": "2026-12-24T10:00:00.000Z",
        "created_at": "2026-12-01T08:00:00.000Z",
        "satisfied_at": "2026-12-24T09:55:00.000Z",
        "root_conversation_id": "conv_root_alpha",
        "created_by_task_id": "task_root_1",
        "target_date": "2027-03-31",
        "next_scheduled_run": "2026-12-25T09:00:00.000Z",
        "subgoals": [
            {
                "step_id": "step_1",
                "title": {"type": "inline", "text": "Measure latency"},
                "status": "completed",
                "order_index": 0,
                "depends_on_step_ids": [],
                "expected_start": "2026-12-10",
                "expected_end": "2026-12-15",
                "started_at": "2026-12-10T09:00:00.000Z",
                "ended_at": "2026-12-14T18:00:00.000Z",
                "created_at": "2026-12-01T08:05:00.000Z",
                "updated_at": "2026-12-14T18:00:00.000Z",
            },
            {
                "step_id": "step_2",
                "title": {"type": "inline", "text": "Deploy fix"},
                "status": "planned",
                "order_index": 1,
                "depends_on_step_ids": ["step_1"],
                "expected_start": "2026-12-16",
            },
        ],
        "needs": [
            {
                "need_id": "need_1",
                "from_objective_id": "obj_upstream",
                "what": "Schema finalized",
                "needed_by": "2027-01-15",
                "state": "open",
                "updated_at": "2026-12-20T00:00:00.000Z",
                "target_missing": True,
            },
            {
                "need_id": "need_2",
                "from_objective_id": "obj_live",
                "what": "Benchmarks ready",
                "state": "met",
                "updated_at": "2026-12-21T00:00:00.000Z",
            },
        ],
        "measurements": [
            {
                "measurement_id": "meas_p99",
                "name": "API p99 latency",
                "unit": "ms",
                "target": "100",
                "better_direction": "lower",
                "points": [
                    {"date": "2026-12-20", "value": "142.75", "note": "Before patch"},
                    {"date": "2026-12-22", "value": "94.5"},
                ],
                "updated_at": "2026-12-22T12:00:00.000Z",
            }
        ],
        "proposals": [
            {
                "proposal_id": "prop_cache",
                "question": "Which cache layer should we use?",
                "options": [
                    {"option_id": "opt_mem", "label": "In-process", "cost": "Low", "consequence": "Per-node"},
                    {"option_id": "opt_redis", "label": "Redis", "cost": "Medium", "consequence": "Shared"},
                ],
                "recommended_option_id": "opt_mem",
                "state": "open",
                "created_at": "2026-12-23T00:00:00.000Z",
                "updated_at": "2026-12-23T00:00:00.000Z",
            }
        ],
        "available_actions": ["pause", "stop", "abandon", "delete"],
    }

    hydrated = await _hydrate_objective_item(inline_wire, blobs=None)
    assert hydrated.created_at == "2026-12-01T08:00:00.000Z"
    assert hydrated.satisfied_at == "2026-12-24T09:55:00.000Z"
    assert hydrated.root_conversation_id == "conv_root_alpha"
    assert hydrated.created_by_task_id == "task_root_1"
    assert hydrated.target_date == "2027-03-31"
    assert hydrated.next_scheduled_run == "2026-12-25T09:00:00.000Z"
    assert len(hydrated.subgoals) == 2
    assert hydrated.subgoals[0].order_index == 0
    assert hydrated.subgoals[0].expected_start == "2026-12-10"
    assert hydrated.subgoals[0].expected_end == "2026-12-15"
    assert hydrated.subgoals[0].started_at == "2026-12-10T09:00:00.000Z"
    assert hydrated.subgoals[0].ended_at == "2026-12-14T18:00:00.000Z"
    assert hydrated.subgoals[1].depends_on_step_ids == ("step_1",)
    assert hydrated.subgoals[1].expected_end is None
    assert hydrated.needs[0].target_missing is True
    assert hydrated.needs[1].target_missing is False
    assert hydrated.measurements[0].target == 100.0
    assert [(p.date, p.value, p.note) for p in hydrated.measurements[0].points] == [
        ("2026-12-20", 142.75, "Before patch"),
        ("2026-12-22", 94.5, None),
    ]
    assert hydrated.proposals[0].recommended_option_id == "opt_mem"
    assert len(hydrated.proposals[0].options) == 2

    # 2. Details blob hydration + defensive cap enforcement on oversized / malformed inputs.
    blob_payload = {
        "desired_outcome": "Hydrated from blob.",
        "root_conversation_id": "conv_blob",
        "created_by_task_id": "task_blob_1",
        "target_date": "2027-06-30",
        "needs": [
            {
                "need_id": f"n_{idx}",
                "from_objective_id": f"obj_d_{idx}",
                "what": "Need " + ("x" * 500),
                "state": "open",
                "updated_at": "2026-12-24T00:00:00.000Z",
            }
            for idx in range(MAX_OBJECTIVE_NEEDS + 5)
        ],
        "measurements": [
            {
                "measurement_id": f"m_{idx}",
                "name": f"Series {idx}",
                "unit": "ms",
                "target": "NaN" if idx == 0 else "42.5",
                "better_direction": "lower",
                "points": [
                    {"date": f"2026-01-{(d % 28) + 1:02d}", "value": str(d)}
                    for d in range(MAX_OBJECTIVE_MEASUREMENT_POINTS + 10)
                ],
                "updated_at": "2026-12-24T00:00:00.000Z",
            }
            for idx in range(MAX_OBJECTIVE_MEASUREMENTS + 4)
        ],
        "proposals": [
            {
                "proposal_id": f"p_{idx}",
                "question": f"Choice {idx}?",
                "options": [
                    {"option_id": "a", "label": "A"},
                    {"option_id": "b", "label": "B"},
                ],
                "recommended_option_id": "nonexistent",
                "state": "open",
                "created_at": "2026-12-24T00:00:00.000Z",
                "updated_at": "2026-12-24T00:00:00.000Z",
            }
            for idx in range(MAX_OBJECTIVE_PROPOSALS + 3)
        ],
    }

    class _FakeBlobs:
        async def get(self, _ref: object) -> bytes:
            return json.dumps(blob_payload).encode("utf-8")

    compact_wire = {
        "objective_id": "obj_blob_1",
        "seen_version": "b" * 64,
        "title": "Blob Objective",
        "status": "active",
        "horizon": "finite",
        "priority": "normal",
        "updated_at": "2026-12-24T10:00:00.000Z",
        "details_file": {"bucket": "UA1_BLOBS", "key": "k1", "sha256": "c" * 64, "bytes": 100},
    }
    blob_view = await _hydrate_objective_item(compact_wire, blobs=_FakeBlobs())
    assert blob_view.root_conversation_id == "conv_blob"
    assert blob_view.created_by_task_id == "task_blob_1"
    assert blob_view.target_date == "2027-06-30"
    assert len(blob_view.needs) == MAX_OBJECTIVE_NEEDS
    assert len(blob_view.needs[0].what) == 300
    assert len(blob_view.measurements) == MAX_OBJECTIVE_MEASUREMENTS
    assert blob_view.measurements[0].target is None
    assert blob_view.measurements[1].target == 42.5
    assert len(blob_view.measurements[0].points) == MAX_OBJECTIVE_MEASUREMENT_POINTS
    assert len(blob_view.proposals) == MAX_OBJECTIVE_PROPOSALS
    assert blob_view.proposals[0].recommended_option_id is None

    # 3. Protocol 1.8 peer omits all new fields -> defaults stay None / ().
    legacy_wire = {
        "objective_id": "obj_18",
        "seen_version": "d" * 64,
        "title": "Legacy 1.8",
        "desired_outcome": {"type": "inline", "text": "Works on 1.8."},
        "status": "active",
        "horizon": "finite",
        "priority": "normal",
        "updated_at": "2026-12-24T10:00:00.000Z",
    }
    legacy_view = await _hydrate_objective_item(legacy_wire, blobs=None)
    assert legacy_view.created_at is None
    assert legacy_view.satisfied_at is None
    assert legacy_view.root_conversation_id is None
    assert legacy_view.created_by_task_id is None
    assert legacy_view.target_date is None
    assert legacy_view.next_scheduled_run is None
    assert legacy_view.needs == ()
    assert legacy_view.measurements == ()
    assert legacy_view.proposals == ()


@pytest.mark.asyncio
async def test_web_objectives_resolve_root_session_key_strict_owner_and_channel_isolation(
    tmp_path: Path,
) -> None:
    """Checkpoint 4 / A6: list_web_chat_objectives maps root_conversation_id to Web Chat root_session_key only for same owner and Web Chat channel."""

    from assistant_gateway.application.operational_control import (
        GatewayOperationalControlApplication,
        GatewayOperationalControlSettings,
    )
    from assistant_gateway.application.request_context import GatewayCommandPerson
    from assistant_gateway.application.session_service import GatewaySessionService
    from assistant_gateway.application.website_application import GatewayRouteContextV1
    from assistant_gateway.application.website_services import (
        WebsiteOperationsApplication,
        WebsiteSessionApplication,
    )
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
    from assistant_gateway.store import GatewayStateStore

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    _register_user(store, canonical_user_id="user_beta", display_name="User Beta", role="member")
    repo = store.session_repository
    authorizer = OwnershipPrivateResourceAuthorizer()
    class _FakeIds:
        def new_id(self, prefix: str) -> str:
            return f"{prefix}_1"

        def new_correlation_id(self) -> str:
            return "corr_root_1"

    session_service = GatewaySessionService(
        repository=repo,
        id_generator=_FakeIds(),  # type: ignore[arg-type]
        authorizer=authorizer,
        team_id="team_alpha",
    )

    # 1. Alice active Web Chat thread.
    alice_active_key = "website:web-chat:alice-active"
    store.create_session(
        session_key=alice_active_key,
        conversation_id="conv_alice_active",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )

    # 2. Alice archived Web Chat thread.
    alice_arch_key = "website:web-chat:alice-archived"
    store.create_session(
        session_key=alice_arch_key,
        conversation_id="conv_alice_archived",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    repo.set_session_status(alice_arch_key, "archived")

    # 3. Alice Web Chat thread that moved on to a newer conversation while keeping conv_alice_earlier registered.
    alice_moved_key = "website:web-chat:alice-moved"
    store.create_session(
        session_key=alice_moved_key,
        conversation_id="conv_alice_current",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    repo.register_conversation_session(
        session_key=alice_moved_key,
        conversation_id="conv_alice_earlier",
        owner_canonical_user_id="user_alpha",
    )

    # 4. Alice Telegram thread (same owner, non-Web-Chat channel).
    store.create_session(
        session_key="telegram:tg-chat-1",
        conversation_id="conv_alice_telegram",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="tg-chat-1",
        owner_canonical_user_id="user_alpha",
    )

    # 5. Bob Web Chat thread (DIFFERENT owner -> must be hidden completely!).
    bob_key = "website:web-chat:bob-private"
    store.create_session(
        session_key=bob_key,
        conversation_id="conv_bob_private",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_beta",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_beta",
    )

    # Record creating requests so spawn_task Objectives (whose root_conversation_id is
    # a synthetic obj_conv_* without a gateway session) resolve via created_by_task_id (C06/C38).
    req_repo = store.request_repository
    req_repo.record_request(
        correlation_id="corr_alice_web_spawn",
        session_key=alice_active_key,
        request_kind="interactive",
        request_text="Start a spawned Objective",
        conversation_id="conv_alice_active",
        followup_to_task_id=None,
        owner_canonical_user_id="user_alpha",
        active_task_id="task_alice_web_spawn",
    )
    req_repo.record_request(
        correlation_id="corr_alice_arch_spawn",
        session_key=alice_arch_key,
        request_kind="interactive",
        request_text="Start from archived thread",
        conversation_id="conv_alice_archived",
        followup_to_task_id=None,
        owner_canonical_user_id="user_alpha",
        active_task_id="task_alice_arch_spawn",
    )
    req_repo.record_request(
        correlation_id="corr_alice_tg_spawn",
        session_key="telegram:tg-chat-1",
        request_kind="interactive",
        request_text="Start from Telegram",
        conversation_id="conv_alice_telegram",
        followup_to_task_id=None,
        owner_canonical_user_id="user_alpha",
        active_task_id="task_alice_tg_spawn",
    )
    req_repo.record_request(
        correlation_id="corr_bob_web_spawn",
        session_key=bob_key,
        request_kind="interactive",
        request_text="Bob request",
        conversation_id="conv_bob_private",
        followup_to_task_id=None,
        owner_canonical_user_id="user_beta",
        active_task_id="task_bob_web_spawn",
    )

    wire_objectives = [
        {
            "objective_id": "obj_active_web",
            "seen_version": "a" * 64,
            "title": "Active Web (promote_task)",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_alice_active",
            "created_by_task_id": "task_alice_web_spawn",
            "target_date": "2027-02-01",
            "needs": [
                {
                    "need_id": "n1",
                    "from_objective_id": "obj_other",
                    "what": "Input",
                    "state": "open",
                    "updated_at": "2026-12-24T10:00:00.000Z",
                }
            ],
        },
        {
            "objective_id": "obj_spawn_active_web",
            "seen_version": "1" * 64,
            "title": "Active Web (spawn_task)",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "obj_conv_spawn_active",
            "created_by_task_id": "task_alice_web_spawn",
        },
        {
            "objective_id": "obj_archived_web",
            "seen_version": "b" * 64,
            "title": "Archived Web",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "satisfied",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "satisfied_at": "2026-12-23T15:00:00.000Z",
            "root_conversation_id": "conv_alice_archived",
        },
        {
            "objective_id": "obj_spawn_archived_web",
            "seen_version": "2" * 64,
            "title": "Archived Web (spawn_task)",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "obj_conv_spawn_archived",
            "created_by_task_id": "task_alice_arch_spawn",
        },
        {
            "objective_id": "obj_moved_web",
            "seen_version": "c" * 64,
            "title": "Moved Session Web",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_alice_earlier",
        },
        {
            "objective_id": "obj_telegram",
            "seen_version": "d" * 64,
            "title": "Telegram Originated",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_alice_telegram",
        },
        {
            "objective_id": "obj_spawn_telegram",
            "seen_version": "3" * 64,
            "title": "Telegram Spawned",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "obj_conv_spawn_tg",
            "created_by_task_id": "task_alice_tg_spawn",
        },
        {
            "objective_id": "obj_foreign_conv",
            "seen_version": "e" * 64,
            "title": "Corrupted Foreign Ref",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_bob_private",
        },
        {
            "objective_id": "obj_spawn_foreign_req",
            "seen_version": "4" * 64,
            "title": "Foreign Creating Request",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "obj_conv_foreign_req",
            "created_by_task_id": "task_bob_web_spawn",
        },
        {
            "objective_id": "obj_unknown_conv",
            "seen_version": "f" * 64,
            "title": "Unknown Conv",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_never_seen",
        },
    ]

    class _FakeTeamCommands:
        async def request(
            self,
            command_name: str,
            _body: dict[str, object],
            *,
            person_id: str,
        ) -> dict[str, object]:
            assert command_name == "objectives.list"
            assert person_id == "user_alpha"
            return {
                "outcome": "ok",
                "objectives": wire_objectives,
                "total": len(wire_objectives),
                "next_offset": None,
            }

    class _FakeRequestContext:
        users_enabled = True

        def canonical_user_id(self, route: object) -> str | None:
            return getattr(route, "canonical_user_id", None)

        def requester_presentation_for_session(
            self, _session: object, route: object
        ) -> object:
            return SimpleNamespace(
                canonical_user_id=getattr(route, "canonical_user_id", None),
                display_name="User Alpha",
                timezone="UTC",
            )

        def manager_principal(self, route: object) -> GatewayCommandPerson:
            return GatewayCommandPerson(
                canonical_user_id=str(getattr(route, "canonical_user_id", None) or "user_alpha"),
                team_id="team_alpha",
                roles=("member",),
            )

    ops = GatewayOperationalControlApplication(
        settings=GatewayOperationalControlSettings(
            response_route="web",
            default_session_key=alice_active_key,
            default_owner_canonical_user_id="user_alpha",
        ),
        sessions=session_service,
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        requests=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_agent_id="manager_1"),  # type: ignore[arg-type]
        id_generator=_FakeIds(),  # type: ignore[arg-type]
        team_commands=_FakeTeamCommands(),  # type: ignore[arg-type]
        local_responses=SimpleNamespace(),  # type: ignore[arg-type]
        private_authorizer=authorizer,
    )
    web_sessions = WebsiteSessionApplication(
        sessions=session_service,
        session_repository=repo,
        delivery_repository=store.delivery_repository,
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        private_authorizer=authorizer,
        manager_agent_id="manager_1",
        team_id="team_alpha",
        awaiting_reply_session_keys=lambda: frozenset(),
        proactive_session_key="website:web-chat:updates",
        clock=_FixedClock(),  # type: ignore[arg-type]
        request_repository=req_repo,
    )
    web_ops = WebsiteOperationsApplication(
        team=SimpleNamespace(),  # type: ignore[arg-type]
        mcp=SimpleNamespace(),  # type: ignore[arg-type]
        event_output=SimpleNamespace(),  # type: ignore[arg-type]
        operational_controls=ops,
        team_commands=_FakeTeamCommands(),  # type: ignore[arg-type]
        schedules=SimpleNamespace(),  # type: ignore[arg-type]
        memory_operations=SimpleNamespace(),  # type: ignore[arg-type]
        workspace_browser=SimpleNamespace(),  # type: ignore[arg-type]
        sessions=web_sessions,
    )

    ctx = GatewayRouteContextV1(
        session_key=alice_active_key,
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id="user_alpha",
    )
    listed = await web_ops.list_web_chat_objectives(ctx)
    by_id = {obj.objective_id: obj for obj in listed.objectives}

    assert by_id["obj_active_web"].root_conversation_id == "conv_alice_active"
    assert by_id["obj_active_web"].root_session_key == alice_active_key
    assert by_id["obj_active_web"].root_session_status == "active"
    assert by_id["obj_active_web"].target_date == "2027-02-01"
    assert len(by_id["obj_active_web"].needs) == 1

    # C06/C38: spawn_task Objective created from the same active Web Chat thread resolves to the same key + status.
    assert by_id["obj_spawn_active_web"].root_conversation_id == "obj_conv_spawn_active"
    assert by_id["obj_spawn_active_web"].root_session_key == alice_active_key
    assert by_id["obj_spawn_active_web"].root_session_status == "active"

    # C05/C38: archived root thread returns its key AND root_session_status='archived'.
    assert by_id["obj_archived_web"].root_conversation_id == "conv_alice_archived"
    assert by_id["obj_archived_web"].root_session_key == alice_arch_key
    assert by_id["obj_archived_web"].root_session_status == "archived"
    assert by_id["obj_archived_web"].satisfied_at is not None

    assert by_id["obj_spawn_archived_web"].root_conversation_id == "obj_conv_spawn_archived"
    assert by_id["obj_spawn_archived_web"].root_session_key == alice_arch_key
    assert by_id["obj_spawn_archived_web"].root_session_status == "archived"

    assert by_id["obj_moved_web"].root_conversation_id == "conv_alice_earlier"
    assert by_id["obj_moved_web"].root_session_key == alice_moved_key
    assert by_id["obj_moved_web"].root_session_status == "active"

    assert by_id["obj_telegram"].root_conversation_id == "conv_alice_telegram"
    assert by_id["obj_telegram"].root_session_key is None
    assert by_id["obj_telegram"].root_session_status is None

    assert by_id["obj_spawn_telegram"].root_conversation_id == "obj_conv_spawn_tg"
    assert by_id["obj_spawn_telegram"].root_session_key is None
    assert by_id["obj_spawn_telegram"].root_session_status is None

    # Foreign conversation owned by Bob MUST NOT leak root_conversation_id, root_session_key, or root_session_status.
    assert by_id["obj_foreign_conv"].root_conversation_id is None
    assert by_id["obj_foreign_conv"].root_session_key is None
    assert by_id["obj_foreign_conv"].root_session_status is None

    # Creating request owned by Bob MUST NOT leak Bob's session key or status.
    assert by_id["obj_spawn_foreign_req"].root_conversation_id == "obj_conv_foreign_req"
    assert by_id["obj_spawn_foreign_req"].root_session_key is None
    assert by_id["obj_spawn_foreign_req"].root_session_status is None

    assert by_id["obj_unknown_conv"].root_conversation_id == "conv_never_seen"
    assert by_id["obj_unknown_conv"].root_session_key is None
    assert by_id["obj_unknown_conv"].root_session_status is None


@pytest.mark.asyncio
async def test_workspace_objectives_http_and_sse_carry_tracking_fields_and_diff_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checkpoint 4: GET /api/workspace/objectives and objective.updated SSE transmit bounded tracking fields and root_session_key."""

    from aiohttp.test_utils import TestClient, TestServer
    from assistant_gateway.application.website_application import WebObjectiveListV1
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        WorkspaceEventBroker,
    )

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    session_key = "website:web-chat:alpha-obj-track"
    store.create_session(
        session_key=session_key,
        conversation_id="conv_alpha_track",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )

    objective_v1: dict[str, object] = {
        "objective_id": "obj_ws_1",
        "record_digest": "a" * 64,
        "title": "Q2 Throughput",
        "desired_outcome": "Double throughput safely.",
        "status": "active",
        "horizon": "long_horizon",
        "priority": "high",
        "created_at": "2026-12-01T00:00:00Z",
        "root_conversation_id": "conv_alpha_track",
        "root_session_key": session_key,
        "root_session_status": "active",
        "target_date": "2027-06-30",
        "next_scheduled_run": "2026-12-26T09:00:00Z",
        "subgoals": [
            {
                "step_id": "step_0",
                "title": "Profile hot path",
                "status": "in_progress",
                "order_index": 0,
                "depends_on_step_ids": [],
                "expected_start": "2026-12-20",
                "expected_end": "2026-12-28",
                "started_at": "2026-12-20T10:00:00Z",
            }
        ],
        "needs": [
            {
                "need_id": "need_db",
                "from_objective_id": "obj_db_upgrade",
                "what": "Index migration complete",
                "needed_by": "2027-01-15",
                "state": "open",
                "updated_at": "2026-12-24T00:00:00Z",
                "target_missing": False,
            }
        ],
        "measurements": [
            {
                "measurement_id": "meas_rps",
                "name": "Requests per second",
                "unit": "req/s",
                "target": 2000.0,
                "better_direction": "higher",
                "points": [{"date": "2026-12-20", "value": 1050.0, "note": "Baseline"}],
                "updated_at": "2026-12-20T12:00:00Z",
            }
        ],
        "proposals": [
            {
                "proposal_id": "prop_1",
                "question": "Enable batching before or after index rollout?",
                "options": [
                    {"option_id": "before", "label": "Before", "cost": "Low", "consequence": "Earlier win"},
                    {"option_id": "after", "label": "After", "cost": "None", "consequence": "Lower risk"},
                ],
                "recommended_option_id": "after",
                "state": "open",
                "created_at": "2026-12-24T00:00:00Z",
                "updated_at": "2026-12-24T00:00:00Z",
            }
        ],
        "updated_at": "2026-12-24T12:00:00Z",
        "available_actions": ["pause", "stop", "abandon", "delete"],
    }
    current_objectives: list[dict[str, object]] = [objective_v1]

    async def _list_objectives(**_context: object) -> list[dict[str, object]]:
        return list(current_objectives)

    gateway.list_web_chat_objectives = _list_objectives  # type: ignore[assignment]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        auth = await client.post("/api/workspace/auth", json={"token": tok_alpha.raw_token})  # type: ignore[attr-defined]
        assert auth.status == 200
        bearer = (await auth.json())["access_token"]
        headers = {"Authorization": f"Bearer {bearer}"}

        resp = await client.get("/api/workspace/objectives", headers=headers)
        assert resp.status == 200
        body = await resp.json()
        assert len(body["objectives"]) == 1
        obj = body["objectives"][0]
        assert obj["root_conversation_id"] == "conv_alpha_track"
        assert obj["root_session_key"] == session_key
        assert obj["root_session_status"] == "active"
        assert obj["target_date"] == "2027-06-30"
        assert obj["next_scheduled_run"] == "2026-12-26T09:00:00Z"
        assert obj["subgoals"][0]["order_index"] == 0
        assert obj["subgoals"][0]["expected_start"] == "2026-12-20"
        assert obj["needs"][0]["need_id"] == "need_db"
        assert obj["measurements"][0]["points"] == [
            {"schema_version": 1, "date": "2026-12-20", "value": 1050.0, "note": "Baseline"}
        ]
        assert obj["proposals"][0]["recommended_option_id"] == "after"

    # SSE broker emits objective.updated when a new measurement point is recorded (even with same digest).
    validated_v1 = WebObjectiveListV1.model_validate({"objectives": [objective_v1]})
    objective_v2 = {
        **objective_v1,
        "measurements": [
            {
                "measurement_id": "meas_rps",
                "name": "Requests per second",
                "unit": "req/s",
                "target": 2000.0,
                "better_direction": "higher",
                "points": [
                    {"date": "2026-12-20", "value": 1050.0, "note": "Baseline"},
                    {"date": "2026-12-24", "value": 1520.0, "note": "Batching prototype"},
                ],
                "updated_at": "2026-12-24T12:00:00Z",
            }
        ],
    }
    validated_v2 = WebObjectiveListV1.model_validate({"objectives": [objective_v2]})
    sse_state = {"result": validated_v1}
    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(0, result={"decidable_requests": 0, "unread_notices": 0}),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [SimpleNamespace(session_key=session_key)],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(0, result=sse_state["result"]),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=SimpleNamespace(),
    )
    auth_support = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth_support,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=0.0,
        objectives_interval_seconds=0.0,
        tasks_interval_seconds=0.0,
    )
    stream = await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
    resync_obj = stream.resync_payload()["objectives"][0]
    assert resync_obj["root_session_key"] == session_key
    assert len(resync_obj["measurements"][0]["points"]) == 1

    sse_state["result"] = validated_v2
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    events = [ev for ev in stream.events_after(0) if ev.event_type == "objective.updated"]
    assert len(events) == 1
    assert events[0].data["action"] == "upserted"
    assert len(events[0].data["objective"]["measurements"][0]["points"]) == 2
    assert events[0].data["objective"]["root_session_key"] == session_key
    assert events[0].data["objective"]["root_session_status"] == "active"
    await broker.close()


@pytest.mark.asyncio
async def test_web_objectives_root_thread_lookup_error_fails_closed_and_marks_sse_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C39: Ownership lookup errors fail closed on HTTP reads and fail the objectives SSE probe without emitting false diffs."""

    import sqlite3
    from assistant_gateway.application.operational_control import (
        GatewayOperationalControlApplication,
        GatewayOperationalControlSettings,
    )
    from assistant_gateway.application.request_context import GatewayCommandPerson
    from assistant_gateway.application.session_service import GatewaySessionService
    from assistant_gateway.application.website_application import GatewayRouteContextV1
    from assistant_gateway.application.website_services import (
        WebsiteOperationsApplication,
        WebsiteSessionApplication,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        DOMAIN_OBJECTIVES,
        WorkspaceEventBroker,
    )
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
    from assistant_gateway.store import GatewayStateStore

    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    _register_user(store, canonical_user_id="user_beta", display_name="User Beta", role="member")
    repo = store.session_repository
    authorizer = OwnershipPrivateResourceAuthorizer()

    class _FakeIds:
        def new_id(self, prefix: str) -> str:
            return f"{prefix}_1"

        def new_correlation_id(self) -> str:
            return "corr_c39_1"

    session_service = GatewaySessionService(
        repository=repo,
        id_generator=_FakeIds(),  # type: ignore[arg-type]
        authorizer=authorizer,
        team_id="team_alpha",
    )

    alice_key = "website:web-chat:alice-c39"
    store.create_session(
        session_key=alice_key,
        conversation_id="conv_alice_c39",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    store.create_session(
        session_key="website:web-chat:bob-c39",
        conversation_id="conv_bob_c39",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_beta",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_beta",
    )

    wire_objectives = [
        {
            "objective_id": "obj_alice_c39",
            "seen_version": "a" * 64,
            "title": "Alice Objective",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_alice_c39",
        },
        {
            "objective_id": "obj_bob_c39",
            "seen_version": "b" * 64,
            "title": "Foreign Ref Objective",
            "desired_outcome": {"type": "inline", "text": "Goal"},
            "status": "active",
            "horizon": "finite",
            "priority": "normal",
            "updated_at": "2026-12-24T10:00:00.000Z",
            "root_conversation_id": "conv_bob_c39",
        },
    ]

    class _FakeTeamCommands:
        async def request(
            self,
            command_name: str,
            _body: dict[str, object],
            *,
            person_id: str,
        ) -> dict[str, object]:
            assert command_name == "objectives.list"
            assert person_id == "user_alpha"
            return {
                "outcome": "ok",
                "objectives": wire_objectives,
                "total": len(wire_objectives),
                "next_offset": None,
            }

    class _FakeRequestContext:
        users_enabled = True

        def canonical_user_id(self, route: object) -> str | None:
            return getattr(route, "canonical_user_id", None)

        def requester_presentation_for_session(
            self, _session: object, route: object
        ) -> object:
            return SimpleNamespace(
                canonical_user_id=getattr(route, "canonical_user_id", None),
                display_name="User Alpha",
                timezone="UTC",
            )

        def manager_principal(self, route: object) -> GatewayCommandPerson:
            return GatewayCommandPerson(
                canonical_user_id=str(getattr(route, "canonical_user_id", None) or "user_alpha"),
                team_id="team_alpha",
                roles=("member",),
            )

    ops = GatewayOperationalControlApplication(
        settings=GatewayOperationalControlSettings(
            response_route="web",
            default_session_key=alice_key,
            default_owner_canonical_user_id="user_alpha",
        ),
        sessions=session_service,
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        requests=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(manager_agent_id="manager_1"),  # type: ignore[arg-type]
        id_generator=_FakeIds(),  # type: ignore[arg-type]
        team_commands=_FakeTeamCommands(),  # type: ignore[arg-type]
        local_responses=SimpleNamespace(),  # type: ignore[arg-type]
        private_authorizer=authorizer,
    )
    web_sessions = WebsiteSessionApplication(
        sessions=session_service,
        session_repository=repo,
        delivery_repository=store.delivery_repository,
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        private_authorizer=authorizer,
        manager_agent_id="manager_1",
        team_id="team_alpha",
        awaiting_reply_session_keys=lambda: frozenset(),
        proactive_session_key="website:web-chat:updates",
        clock=_FixedClock(),  # type: ignore[arg-type]
        request_repository=store.request_repository,
    )
    web_ops = WebsiteOperationsApplication(
        team=SimpleNamespace(
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            )
        ),  # type: ignore[arg-type]
        mcp=SimpleNamespace(),  # type: ignore[arg-type]
        event_output=SimpleNamespace(),  # type: ignore[arg-type]
        operational_controls=ops,
        team_commands=_FakeTeamCommands(),  # type: ignore[arg-type]
        schedules=SimpleNamespace(),  # type: ignore[arg-type]
        memory_operations=SimpleNamespace(),  # type: ignore[arg-type]
        workspace_browser=SimpleNamespace(),  # type: ignore[arg-type]
        sessions=web_sessions,
    )

    real_lookup = repo.get_session_by_conversation_id
    db_locked = {"enabled": False}

    def _flaky_lookup(conversation_id: str) -> object:
        if db_locked["enabled"]:
            raise sqlite3.OperationalError("database is locked")
        return real_lookup(conversation_id)

    monkeypatch.setattr(repo, "get_session_by_conversation_id", _flaky_lookup)

    # 1. Baseline SSE refresh succeeds with Alice's real thread key and hides Bob's foreign conversation.
    fake_app = SimpleNamespace(
        identity=SimpleNamespace(),
        access_inbox=SimpleNamespace(
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(0, result={"decidable_requests": 0, "unread_notices": 0}),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [SimpleNamespace(session_key=alice_key)],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=web_ops,
        transcripts=SimpleNamespace(),
    )
    auth_support = WorkspaceAuthSupport(application=fake_app)  # type: ignore[arg-type]
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth_support,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=0.0,
        objectives_interval_seconds=0.0,
        tasks_interval_seconds=0.0,
    )
    stream = await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
    snap_before = {o["objective_id"]: o for o in stream.resync_payload()["objectives"]}
    assert snap_before["obj_alice_c39"]["root_session_key"] == alice_key
    assert snap_before["obj_alice_c39"]["root_session_status"] == "active"
    assert snap_before["obj_bob_c39"]["root_conversation_id"] is None
    assert stream.resync_payload()["stale_domains"] == []

    # 2. When lookup raises "database is locked":
    #    (a) HTTP list_web_chat_objectives fails closed and never leaks an unchecked foreign conversation_id.
    db_locked["enabled"] = True
    ctx = GatewayRouteContextV1(
        session_key=alice_key,
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id="user_alpha",
    )
    listed = await web_ops.list_web_chat_objectives(ctx)
    by_id = {obj.objective_id: obj for obj in listed.objectives}
    assert by_id["obj_bob_c39"].root_conversation_id is None
    assert by_id["obj_bob_c39"].root_session_key is None
    assert by_id["obj_bob_c39"].root_session_status is None
    assert by_id["obj_alice_c39"].root_conversation_id is None
    assert by_id["obj_alice_c39"].root_session_key is None
    assert by_id["obj_alice_c39"].root_session_status is None

    #    (b) SSE probe fails DOMAIN_OBJECTIVES so stale_domains records it, last good values stay,
    #        and NO false objective.updated diff event is emitted!
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    resync_during_lock = stream.resync_payload()
    assert DOMAIN_OBJECTIVES in resync_during_lock["stale_domains"]
    snap_during_lock = {o["objective_id"]: o for o in resync_during_lock["objectives"]}
    assert snap_during_lock["obj_alice_c39"]["root_session_key"] == alice_key
    assert snap_during_lock["obj_alice_c39"]["root_session_status"] == "active"
    assert [ev for ev in stream.events_after(0) if ev.event_type == "objective.updated"] == []

    # 3. Once DB recovers, stale_domains clears and still no spurious diff is emitted.
    db_locked["enabled"] = False
    await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
    assert DOMAIN_OBJECTIVES not in stream.resync_payload()["stale_domains"]
    assert [ev for ev in stream.events_after(0) if ev.event_type == "objective.updated"] == []
    await broker.close()


@pytest.mark.asyncio
async def test_workspace_event_journal_byte_limit_eviction_and_cursor_reset_at_full_objective_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04/C37: Event journal stays under MAX_STATE_EVENT_BYTES_PER_USER at full Objective limits, resets evicted cursors, and replays recent cursors."""

    from aiohttp.test_utils import TestClient, TestServer
    from assistant_gateway.application.operational_control import _hydrate_objective_item
    from assistant_gateway.application.website_application import (
        WebObjectiveListV1,
        WebObjectiveV1,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        MAX_STATE_EVENT_BYTES_PER_USER,
        UserEventStream,
        WorkspaceCursorResetRequired,
        WorkspaceEventBroker,
        format_workspace_cursor,
        stream_workspace_events,
    )
    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS,
        MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS,
        MAX_OBJECTIVE_MEASUREMENT_POINTS,
        MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS,
        MAX_OBJECTIVE_MEASUREMENTS,
        MAX_OBJECTIVE_NEED_WHAT_CHARS,
        MAX_OBJECTIVE_NEEDS,
        MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS,
        MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS,
        MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS,
        MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS,
        MAX_OBJECTIVE_PROPOSAL_OPTIONS,
        MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS,
        MAX_OBJECTIVE_PROPOSALS,
    )

    # Build one Objective filled to EVERY schema limit and pass it through real hydration + WebObjectiveV1.
    def _full_limit_wire_objective(revision: int) -> dict[str, object]:
        return {
            "objective_id": "obj_full_limits",
            "seen_version": f"{revision:064x}",
            "title": f"Full Limit Objective rev {revision}",
            "desired_outcome": {"type": "inline", "text": "Stress test journal bounds."},
            "status": "active",
            "horizon": "long_horizon",
            "priority": "high",
            "updated_at": "2026-12-24T12:00:00.000Z",
            "created_at": "2026-12-01T00:00:00.000Z",
            "root_conversation_id": "conv_full_1",
            "target_date": "2027-12-31",
            "needs": [
                {
                    "need_id": f"need_{i:02d}",
                    "from_objective_id": f"obj_dep_{i:02d}",
                    "what": ("N" * (MAX_OBJECTIVE_NEED_WHAT_CHARS - 6)) + f"_{i:02d}_{revision:02d}",
                    "needed_by": "2027-06-01",
                    "state": "open",
                    "updated_at": "2026-12-24T12:00:00.000Z",
                }
                for i in range(MAX_OBJECTIVE_NEEDS)
            ],
            "measurements": [
                {
                    "measurement_id": f"meas_{m:02d}",
                    "name": ("M" * (MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS - 4)) + f"_{m:02d}",
                    "unit": "U" * MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS,
                    "target": "999.25",
                    "better_direction": "higher",
                    "points": [
                        {
                            "date": f"2026-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}",
                            "value": f"{d + revision}.5",
                            "note": ("P" * (MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS - 6)) + f"_{d:02d}_{revision:02d}",
                        }
                        for d in range(MAX_OBJECTIVE_MEASUREMENT_POINTS)
                    ],
                    "updated_at": "2026-12-24T12:00:00.000Z",
                }
                for m in range(MAX_OBJECTIVE_MEASUREMENTS)
            ],
            "proposals": [
                {
                    "proposal_id": f"prop_{p:02d}",
                    "question": ("Q" * (MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS - 6)) + f"_{p:02d}_{revision:02d}",
                    "options": [
                        {
                            "option_id": f"opt_{o}",
                            "label": ("L" * (MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS - 2)) + f"_{o}",
                            "cost": "C" * MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS,
                            "consequence": "K" * MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS,
                        }
                        for o in range(MAX_OBJECTIVE_PROPOSAL_OPTIONS)
                    ],
                    "recommended_option_id": "opt_0",
                    "state": "answered" if p == 0 else "open",
                    "chosen_option_id": "opt_0" if p == 0 else None,
                    "answer_summary": ("A" * MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS) if p == 0 else None,
                    "created_at": "2026-12-24T12:00:00.000Z",
                    "updated_at": "2026-12-24T12:00:00.000Z",
                }
                for p in range(MAX_OBJECTIVE_PROPOSALS)
            ],
            "available_actions": ["pause", "stop", "abandon", "delete"],
        }

    async def _to_web_objective_list(revision: int) -> WebObjectiveListV1:
        view = await _hydrate_objective_item(_full_limit_wire_objective(revision), blobs=None)
        obj = WebObjectiveV1.model_validate(
            {
                "objective_id": view.objective_id,
                "record_digest": view.record_digest,
                "title": view.title,
                "desired_outcome": view.desired_outcome,
                "status": view.status,
                "horizon": view.horizon,
                "priority": view.priority,
                "created_at": view.created_at,
                "root_conversation_id": view.root_conversation_id,
                "root_session_key": "website:web-chat:alpha-full",
                "root_session_status": "active",
                "target_date": view.target_date,
                "needs": [
                    {
                        "need_id": n.need_id,
                        "from_objective_id": n.from_objective_id,
                        "what": n.what,
                        "needed_by": n.needed_by,
                        "state": n.state,
                        "updated_at": n.updated_at,
                        "target_missing": n.target_missing,
                    }
                    for n in view.needs
                ],
                "measurements": [
                    {
                        "measurement_id": m.measurement_id,
                        "name": m.name,
                        "unit": m.unit,
                        "target": m.target,
                        "better_direction": m.better_direction,
                        "points": [
                            {"date": pt.date, "value": pt.value, "note": pt.note}
                            for pt in m.points
                        ],
                        "updated_at": m.updated_at,
                    }
                    for m in view.measurements
                ],
                "proposals": [
                    {
                        "proposal_id": pr.proposal_id,
                        "question": pr.question,
                        "options": [
                            {
                                "option_id": opt.option_id,
                                "label": opt.label,
                                "cost": opt.cost,
                                "consequence": opt.consequence,
                            }
                            for opt in pr.options
                        ],
                        "recommended_option_id": pr.recommended_option_id,
                        "state": pr.state,
                        "chosen_option_id": pr.chosen_option_id,
                        "answer_summary": pr.answer_summary,
                        "created_at": pr.created_at,
                        "updated_at": pr.updated_at,
                    }
                    for pr in view.proposals
                ],
                "updated_at": view.updated_at,
                "available_actions": list(view.available_actions),
            }
        )
        return WebObjectiveListV1(objectives=(obj,))

    # Build a small HTTP SSE harness backed by WorkspaceEventBroker at its default byte limit.
    from aiohttp import web
    from assistant_gateway.application.website_services import (
        WebsiteTranscriptApplication,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_auth import (
        WorkspaceSessionStore,
    )
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_transcript import _service as _transcript_service

    store = GatewayStateStore(str(tmp_path / "c37_gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    store.create_session(
        session_key="website:web-chat:alpha-full",
        conversation_id="conv_full_1",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    web_transcripts = WebsiteTranscriptApplication(
        credential_actions=lambda _owner: (),
        transcript=_transcript_service(store),
        session_repository=store.session_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_test",
    )
    baseline_list = await _to_web_objective_list(0)
    # Confirm one full-limit Objective is large (~190+ KB serialized).
    single_json_bytes = len(
        json.dumps(
            baseline_list.objectives[0].model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    assert single_json_bytes > 150_000

    sse_state = {"result": baseline_list}
    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(0, result={"decidable_requests": 0, "unread_notices": 0}),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [SimpleNamespace(session_key="website:web-chat:alpha-full")],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": "rev1",
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(0, result=sse_state["result"]),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=web_transcripts,
    )
    session_store = WorkspaceSessionStore(ttl_seconds=600)
    token_alpha, _ = session_store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_alpha",
    )
    auth_support = WorkspaceAuthSupport(
        application=fake_app,  # type: ignore[arg-type]
        sessions=session_store,
    )
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth_support,
        thread_status_interval_seconds=0.0,
        inbox_interval_seconds=0.0,
        objectives_interval_seconds=0.0,
        tasks_interval_seconds=0.0,
    )

    stream = await broker.refresh_owner("user_alpha", force_all=True, baseline_only=True)
    # Emit 15 full-limit Objective changes (~3 MB total raw JSON, well above the 1 MiB cap).
    for rev in range(1, 16):
        sse_state["result"] = await _to_web_objective_list(rev)
        await broker.refresh_owner("user_alpha", force_all=True, baseline_only=False)
        assert stream.retained_bytes <= MAX_STATE_EVENT_BYTES_PER_USER
        assert stream.retained_bytes == sum(ev.size_bytes for ev in stream._events)

    assert stream.latest_state_seq == 15
    assert stream.oldest_retained_seq > 1
    assert len(stream._events) < 15

    # Old evicted cursor raises WorkspaceCursorResetRequired; recent cursor still replays.
    with pytest.raises(WorkspaceCursorResetRequired):
        stream.events_after(0)
    with pytest.raises(WorkspaceCursorResetRequired):
        stream.events_after(stream.oldest_retained_seq - 2)

    recent_seq = stream.oldest_retained_seq - 1
    replayed = stream.events_after(recent_seq)
    assert len(replayed) == (stream.latest_state_seq - recent_seq)
    assert replayed[-1].state_seq == 15
    assert replayed[-1].data["objective"]["title"] == "Full Limit Objective rev 15"

    # Also verify over HTTP SSE: evicted cursor -> cursor_reset_required; recent cursor -> objective.updated replay.
    async def _stream_handler(req: web.Request) -> web.StreamResponse:
        return await stream_workspace_events(req, auth=auth_support, broker=broker)

    app = web.Application()
    app.router.add_get("/api/workspace/events/stream", _stream_handler)
    headers = {"Authorization": f"Bearer {token_alpha}"}
    tc = web_transcripts.snapshot_cursor()
    evicted_cursor = format_workspace_cursor(
        stream_id=stream.stream_id,
        state_seq=0,
        transcript_cursor=tc,
    )
    recent_cursor = format_workspace_cursor(
        stream_id=stream.stream_id,
        state_seq=stream.latest_state_seq - 1,
        transcript_cursor=tc,
    )

    async with TestClient(TestServer(app)) as client:
        stale_resp = await client.get(
            "/api/workspace/events/stream",
            headers=headers,
            params={"after": evicted_cursor},
        )
        _sid, stype, spayload = await _read_sse_event(stale_resp)
        assert stype == "cursor_reset_required"
        assert "current_cursor" in spayload
        stale_resp.close()

        recent_resp = await client.get(
            "/api/workspace/events/stream",
            headers=headers,
            params={"after": recent_cursor},
        )
        _rid, rtype, rpayload = await _read_sse_event(recent_resp)
        assert rtype == "objective.updated"
        assert rpayload["state_seq"] == 15
        assert rpayload["data"]["objective"]["title"] == "Full Limit Objective rev 15"  # type: ignore[index]
        recent_resp.close()

    # Single event larger than max_event_bytes is still retained as the newest entry.
    tiny_stream = UserEventStream("user_tiny", max_events=10, max_event_bytes=128)
    tiny_stream._append_locked("objective.updated", {"payload": "x" * 1000})
    assert len(tiny_stream._events) == 1
    assert tiny_stream.oldest_retained_seq == 1
    assert len(tiny_stream.events_after(0)) == 1
    tiny_stream._append_locked("objective.updated", {"payload": "y" * 1000})
    assert len(tiny_stream._events) == 1
    assert tiny_stream.oldest_retained_seq == 2
    with pytest.raises(WorkspaceCursorResetRequired):
        tiny_stream.events_after(0)
    assert [ev.state_seq for ev in tiny_stream.events_after(1)] == [2]

    await broker.close()


@pytest.mark.asyncio
async def test_workspace_event_stream_large_single_refresh_over_1mib_delivers_all_updates_without_reset(
    tmp_path: Path,
) -> None:
    """Verify C40: one refresh changing >1 MiB of Objectives delivers every update to a connected reader without reset, and a later change trims back under the limit."""

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from assistant_gateway.application.website_application import (
        WebObjectiveListV1,
        WebObjectiveMeasurementPointV1,
        WebObjectiveMeasurementV1,
        WebObjectiveV1,
    )
    from assistant_gateway.application.website_services import (
        WebsiteTranscriptApplication,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_auth import (
        WorkspaceSessionStore,
    )
    from assistant_gateway.interactive_apps.website_handlers.workspace_events import (
        MAX_STATE_EVENT_BYTES_PER_USER,
        WorkspaceEventBroker,
        stream_workspace_events,
    )
    from assistant_gateway.runtime_ports import OwnershipPrivateResourceAuthorizer
    from tests.test_gateway_transcript import _service as _transcript_service

    store = GatewayStateStore(str(tmp_path / "c40_gateway.db"))
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    store.create_session(
        session_key="website:web-chat:alpha-shared",
        conversation_id="conv_shared_1",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    web_transcripts = WebsiteTranscriptApplication(
        credential_actions=lambda _owner: (),
        transcript=_transcript_service(store),
        session_repository=store.session_repository,
        private_authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id="team_test",
    )

    # Build 12 Objectives of ~110 KB each (~1.32 MiB total when all change in one refresh).
    def _make_objectives(*, root_status: str, suffix: str) -> WebObjectiveListV1:
        items: list[WebObjectiveV1] = []
        for idx in range(12):
            measurements = tuple(
                WebObjectiveMeasurementV1(
                    measurement_id=f"m_{idx}_{m}",
                    name=f"Metric {idx}-{m}",
                    unit="ms",
                    target=10.0,
                    better_direction="lower",
                    points=tuple(
                        WebObjectiveMeasurementPointV1(
                            date=f"2026-{(p // 28) + 1:02d}-{(p % 28) + 1:02d}",
                            value=float(p),
                            note=f"Note {idx}-{m}-{p} " + ("x" * 60),
                        )
                        for p in range(60)
                    ),
                    updated_at="2026-12-25T00:00:00Z",
                )
                for m in range(12)
            )
            items.append(
                WebObjectiveV1(
                    objective_id=f"obj_big_{idx:02d}",
                    record_digest=f"{idx:02x}" * 32,
                    title=f"Big Objective {idx} {suffix}",
                    desired_outcome="Track large refresh without dropping connected readers.",
                    status="active",
                    horizon="finite",
                    priority="normal",
                    root_conversation_id="conv_shared_1",
                    root_session_key="website:web-chat:alpha-shared",
                    root_session_status=root_status,
                    measurements=measurements,
                    updated_at="2026-12-25T00:00:00Z",
                    available_actions=("pause",),
                )
            )
        return WebObjectiveListV1(objectives=tuple(items))

    baseline = _make_objectives(root_status="active", suffix="v0")
    total_batch_bytes = sum(
        len(json.dumps(obj.model_dump(mode="json"), separators=(",", ":")).encode("utf-8"))
        for obj in baseline.objectives
    )
    assert total_batch_bytes > MAX_STATE_EVENT_BYTES_PER_USER

    sse_state: dict[str, object] = {
        "objectives": baseline,
        "threads_revision": "rev0",
    }

    fake_app = SimpleNamespace(
        identity=SimpleNamespace(
            is_web_chat_user_active=lambda _u: True,
            is_workspace_token_active=lambda _u, _t: True,
        ),
        access_inbox=SimpleNamespace(
            inbox=lambda _u, _q: asyncio.sleep(0, result={"reviews": []}),
            counts=lambda _u: asyncio.sleep(0, result={"decidable_requests": 0, "unread_notices": 0}),
            review=lambda _u, _r: asyncio.sleep(0, result=None),
        ),
        sessions=SimpleNamespace(
            list_web_chat_threads=lambda **_kw: [
                SimpleNamespace(session_key="website:web-chat:alpha-shared")
            ],
            can_access_web_chat_session=lambda **_kw: True,
            get_session_details=lambda _key: SimpleNamespace(
                channel_name="website", chat_id=WEB_CHAT_CHAT_ID
            ),
            web_chat_thread_states=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {
                    "threads_revision": sse_state["threads_revision"],
                    "busy_session_keys": [],
                    "open_request_session_keys": [],
                }
            ),
        ),
        operations=SimpleNamespace(
            list_web_chat_objectives=lambda _ctx, **_kw: asyncio.sleep(
                0, result=sse_state["objectives"]
            ),
            list_web_chat_tasks=lambda _req: asyncio.sleep(
                0,
                result=SimpleNamespace(
                    model_dump=lambda **_k: {
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": "a" * 64,
                    }
                ),
            ),
            list_web_chat_team_members=lambda **_kw: SimpleNamespace(
                model_dump=lambda **_k: {"members": []}
            ),
        ),
        transcripts=web_transcripts,
    )
    session_store = WorkspaceSessionStore(ttl_seconds=600)
    token_alpha, _ = session_store.issue(
        canonical_user_id="user_alpha",
        display_name="User Alpha",
        source_token_id="tok_alpha",
    )
    auth_support = WorkspaceAuthSupport(
        application=fake_app,  # type: ignore[arg-type]
        sessions=session_store,
    )
    broker = WorkspaceEventBroker(
        application=fake_app,  # type: ignore[arg-type]
        auth=auth_support,
        poll_interval_seconds=0.05,
        thread_status_interval_seconds=60.0,
        inbox_interval_seconds=60.0,
        objectives_interval_seconds=60.0,
        tasks_interval_seconds=60.0,
    )

    async def _stream_handler(req: web.Request) -> web.StreamResponse:
        return await stream_workspace_events(req, auth=auth_support, broker=broker)

    app = web.Application()
    app.router.add_get("/api/workspace/events/stream", _stream_handler)
    headers = {"Authorization": f"Bearer {token_alpha}"}

    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/api/workspace/events/stream", headers=headers)
        assert resp.status == 200
        _rid, ready_type, _ready_payload = await _read_sse_event(resp)
        assert ready_type == "ready"

        # 1. Single refresh changes thread_status + all 12 Objectives (> 1 MiB) at once.
        sse_state["threads_revision"] = "rev1"
        sse_state["objectives"] = _make_objectives(root_status="archived", suffix="v1")
        broker.notify("user_alpha")

        received_types: list[str] = []
        received_objective_ids: list[str] = []
        for _ in range(13):
            _eid, etype, epayload = await asyncio.wait_for(
                _read_sse_event(resp), timeout=5.0
            )
            assert etype != "cursor_reset_required"
            received_types.append(etype)
            if etype == "objective.updated":
                data = epayload["data"]
                assert isinstance(data, dict)
                obj_payload = data["objective"]
                assert obj_payload["root_session_status"] == "archived"
                received_objective_ids.append(obj_payload["objective_id"])

        assert received_types[0] == "thread.status"
        assert sorted(received_objective_ids) == [f"obj_big_{i:02d}" for i in range(12)]
        stream = broker.stream_for("user_alpha")
        assert stream.retained_bytes > MAX_STATE_EVENT_BYTES_PER_USER

        # 2. A further small change evicts older events from Refresh 1 back under 1 MiB.
        sse_state["threads_revision"] = "rev2"
        broker.notify("user_alpha")
        _eid2, etype2, _epayload2 = await asyncio.wait_for(
            _read_sse_event(resp), timeout=5.0
        )
        assert etype2 == "thread.status"
        assert stream.retained_bytes <= MAX_STATE_EVENT_BYTES_PER_USER
        assert stream.retained_bytes == sum(ev.size_bytes for ev in stream._events)

        # 3. Another >1 MiB refresh evicts all older events and keeps only the newest refresh.
        sse_state["objectives"] = _make_objectives(root_status="active", suffix="v2")
        broker.notify("user_alpha")
        v2_ids: list[str] = []
        for _ in range(12):
            _eid3, etype3, epayload3 = await asyncio.wait_for(
                _read_sse_event(resp), timeout=5.0
            )
            assert etype3 == "objective.updated"
            v2_ids.append(epayload3["data"]["objective"]["objective_id"])  # type: ignore[index]
        assert sorted(v2_ids) == [f"obj_big_{i:02d}" for i in range(12)]
        assert len(stream._events) == 12
        assert all(ev.data["objective"]["title"].endswith("v2") for ev in stream._events)

        resp.close()

    await broker.close()


@pytest.mark.asyncio
async def test_workspace_auth_and_session_include_capabilities_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Lead 0003 & 0004: POST /api/workspace/auth and GET /api/workspace/session return capabilities."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    tok_alpha = h["tok_alpha"]

    expected_capabilities = {
        "thread_rename": True,
        "thread_archive": True,
        "thread_restore": True,
        "thread_pin": True,
        "thread_live_progress": True,
        "attachment_download": True,
        "objective_tracking": True,
        "thread_archived_list": True,
        "chat_recipient_lead": True,
    }

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        auth_resp = await client.post(
            "/api/workspace/auth",
            json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
        )
        assert auth_resp.status == 200
        auth_body = await auth_resp.json()
        assert auth_body["capabilities"] == expected_capabilities

        sess_resp = await client.get(
            "/api/workspace/session",
            headers={"Authorization": f"Bearer {auth_body['access_token']}"},
        )
        assert sess_resp.status == 200
        sess_body = await sess_resp.json()
        assert sess_body["capabilities"] == expected_capabilities


@pytest.mark.asyncio
async def test_workspace_thread_rename_pin_archive_restore_and_archived_list_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Plan Unit 5 + Lead 0004 + C05 + A6 across thread controls, archived list pagination, and isolation."""

    from aiohttp.test_utils import TestClient, TestServer
    from assistant_gateway.application.person_maintenance import (
        person_maintenance_session_key,
    )

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    # Seed Alpha's Telegram thread (non-Web-Chat), Beta's archived thread, a locked saved Ask thread,
    # and an empty archived delivery thread to verify strict filtering and isolation.
    tg_key = "telegram:chat_alpha_tg"
    store.create_session(
        session_key=tg_key,
        conversation_id="conv_tg_alpha",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="user_alpha",
        chat_id="chat_alpha_tg",
        owner_canonical_user_id="user_alpha",
    )
    store.session_repository.set_session_status(tg_key, "archived")

    saved_ask_key = "website:web-chat:alpha-saved-ask"
    store.create_session(
        session_key=saved_ask_key,
        conversation_id="conv_saved_ask",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
        session_alias="Ask · Knowledge · Saved",
    )
    store.session_repository.lock_saved_ask_session(
        saved_ask_key,
        saved_knowledge_page="personal/ask-20261225-saved",
        expected_last_session_sequence=0,
    )

    empty_delivery_key = person_maintenance_session_key("user_alpha")
    store.create_session(
        session_key=empty_delivery_key,
        conversation_id="conv_maint_empty",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )
    store.session_repository.set_session_status(empty_delivery_key, "archived")

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_beta.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Create 4 Web Chat threads for Alpha and 1 for Beta.
        alpha_keys: list[str] = []
        alpha_convs: list[str] = []
        for idx in range(4):
            created = await client.post("/api/workspace/sessions", headers=headers_a)
            assert created.status == 201
            sess = (await created.json())["session"]
            alpha_keys.append(sess["session_key"])
            alpha_convs.append(sess["conversation_id"])

        beta_created = await client.post("/api/workspace/sessions", headers=headers_b)
        assert beta_created.status == 201
        beta_key = (await beta_created.json())["session"]["session_key"]

        # 1. PATCH rename (session_alias and title), pin/unpin, snooze/dismiss/restore placement, parallel_thread.
        ren = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"session_alias": "Launch Plan"},
        )
        assert ren.status == 200
        assert (await ren.json())["session_alias"] == "Launch Plan"

        ren_title = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[1]}",
            headers=headers_a,
            json={"title": "Q1 Metrics"},
        )
        assert ren_title.status == 200
        assert (await ren_title.json())["session_alias"] == "Q1 Metrics"

        # Duplicate alias -> 409; reserved Ask prefix -> 400; multiple changes at once -> 400.
        dup_ren = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[2]}",
            headers=headers_a,
            json={"session_alias": "Launch Plan"},
        )
        assert dup_ren.status == 409
        assert (await dup_ren.json())["code"] == "conflict"

        multi_patch = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"title": "Other", "thread_action": "pin"},
        )
        assert multi_patch.status == 400
        assert (await multi_patch.json())["code"] == "bad_request"

        pin = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"thread_action": "pin"},
        )
        assert pin.status == 200
        assert (await pin.json())["thread_action"] == "pin"

        unpin = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"thread_action": "unpin"},
        )
        assert unpin.status == 200

        dismiss = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"thread_action": "dismiss", "seen_sequence": 0},
        )
        assert dismiss.status == 200

        restore_place = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"thread_action": "restore"},
        )
        assert restore_place.status == 200

        # F12: Exercise snooze and clear_woke through the workspace PATCH route, and verify
        # archiving a dismissed thread and a snoozed thread then restoring each clears hidden state.
        from datetime import timezone as _tz

        snooze_target = (datetime.now(_tz.utc) + timedelta(days=7)).isoformat()
        snooze_resp = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={
                "thread_action": "snooze",
                "snooze_until": snooze_target,
                "seen_sequence": 0,
            },
        )
        assert snooze_resp.status == 200
        clear_woke_resp = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"thread_action": "clear_woke"},
        )
        assert clear_woke_resp.status == 200

        # Dismiss alpha_keys[0] and snooze alpha_keys[1], archive both, then restore both.
        assert (
            await client.patch(
                f"/api/workspace/sessions/{alpha_keys[0]}",
                headers=headers_a,
                json={"thread_action": "dismiss", "seen_sequence": 0},
            )
        ).status == 200
        assert (
            await client.patch(
                f"/api/workspace/sessions/{alpha_keys[1]}",
                headers=headers_a,
                json={
                    "thread_action": "snooze",
                    "snooze_until": snooze_target,
                    "seen_sequence": 0,
                },
            )
        ).status == 200
        before_arch = {
            row["session_key"]: row
            for row in (
                await (await client.get("/api/workspace/sessions", headers=headers_a)).json()
            )["sessions"]
        }
        assert before_arch[alpha_keys[0]]["list_state"] == "dismissed"
        assert before_arch[alpha_keys[1]]["list_state"] == "snoozed"
        assert (
            await client.post(f"/api/workspace/sessions/{alpha_keys[0]}/archive", headers=headers_a)
        ).status == 200
        assert (
            await client.post(f"/api/workspace/sessions/{alpha_keys[1]}/archive", headers=headers_a)
        ).status == 200
        assert (
            await client.post(f"/api/workspace/sessions/{alpha_keys[0]}/restore", headers=headers_a)
        ).status == 200
        assert (
            await client.post(f"/api/workspace/sessions/{alpha_keys[1]}/restore", headers=headers_a)
        ).status == 200
        active_after_restore = (
            await (await client.get("/api/workspace/sessions", headers=headers_a)).json()
        )["sessions"]
        by_key = {row["session_key"]: row for row in active_after_restore}
        assert by_key[alpha_keys[0]]["list_state"] is None
        assert by_key[alpha_keys[1]]["list_state"] is None

        # F12: A PATCH rename wakes an open SSE stream promptly (with polling disabled)
        # and emits a thread.status frame with an updated threads_revision.
        prev_poll = website.workspace_api.broker.poll_interval_seconds
        prev_intervals = dict(website.workspace_api.broker._domain_intervals)
        website.workspace_api.broker.poll_interval_seconds = 60.0
        website.workspace_api.broker._domain_intervals = {k: 60.0 for k in prev_intervals}
        try:
            async with client.get("/api/workspace/events/stream", headers=headers_a) as sse_resp:
                ready_ev = await _read_sse_event(sse_resp)
                assert ready_ev[1] == "ready"
                wake_ren = await client.patch(
                    f"/api/workspace/sessions/{alpha_keys[0]}",
                    headers=headers_a,
                    json={"session_alias": "Launch Plan Live"},
                )
                assert wake_ren.status == 200
                status_ev = await asyncio.wait_for(_read_sse_event(sse_resp), timeout=3.0)
                assert status_ev[1] == "thread.status"
                assert status_ev[2]["data"]["threads_revision"]
                sse_resp.close()
        finally:
            website.workspace_api.broker.poll_interval_seconds = prev_poll
            website.workspace_api.broker._domain_intervals = prev_intervals
            await website.workspace_api.broker.close()
        await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"session_alias": "Launch Plan"},
        )

        par = await client.patch(
            f"/api/workspace/sessions/{alpha_keys[0]}",
            headers=headers_a,
            json={"parallel_thread": False, "conversation_id": alpha_convs[0]},
        )
        assert par.status == 200
        assert (await par.json())["parallel_thread"] is False

        # Isolation on PATCH: Beta cannot touch Alpha's thread; Alpha cannot touch Telegram or saved Ask.
        assert (
            await client.patch(
                f"/api/workspace/sessions/{alpha_keys[0]}",
                headers=headers_b,
                json={"title": "Hijacked"},
            )
        ).status == 404
        assert (
            await client.patch(
                f"/api/workspace/sessions/{tg_key}",
                headers=headers_a,
                json={"title": "Telegram"},
            )
        ).status == 404
        saved_patch = await client.patch(
            f"/api/workspace/sessions/{saved_ask_key}",
            headers=headers_a,
            json={"title": "Unlock"},
        )
        assert saved_patch.status == 409
        saved_patch_body = await saved_patch.json()
        assert saved_patch_body["code"] == "thread_saved"
        assert saved_patch_body["saved_knowledge_page"] == "personal/ask-20261225-saved"

        # 2. Archive 3 of Alpha's threads in order and Beta's thread.
        for key in alpha_keys[:3]:
            arch = await client.post(
                f"/api/workspace/sessions/{key}/archive",
                headers=headers_a,
            )
            assert arch.status == 200
            assert (await arch.json()) == {"status": "ok"}
        assert (
            await client.post(f"/api/workspace/sessions/{beta_key}/archive", headers=headers_b)
        ).status == 200

        # Isolation on archive: Beta gets 404 on Alpha's thread; Alpha gets 404 on Telegram; 409 on saved Ask.
        assert (
            await client.post(f"/api/workspace/sessions/{alpha_keys[3]}/archive", headers=headers_b)
        ).status == 404
        assert (
            await client.post(f"/api/workspace/sessions/{tg_key}/archive", headers=headers_a)
        ).status == 404
        saved_arch = await client.post(
            f"/api/workspace/sessions/{saved_ask_key}/archive", headers=headers_a
        )
        assert saved_arch.status == 409
        assert (await saved_arch.json())["code"] == "thread_saved"

        # 3. Default GET /api/workspace/sessions keeps archived_sessions (saved Ask only) and active thread only.
        default_resp = await client.get("/api/workspace/sessions", headers=headers_a)
        assert default_resp.status == 200
        default_body = await default_resp.json()
        assert [s["session_key"] for s in default_body["sessions"]] == [alpha_keys[3]]
        assert [s["session_key"] for s in default_body["archived_sessions"]] == [saved_ask_key]
        assert default_body["truncated"] is False
        active_row_keys = set(default_body["sessions"][0].keys())

        # 4. GET /api/workspace/sessions?view=archived returns ordinary archived threads newest first,
        # in the exact same row shape, paginated via next_before, excluding saved Ask, Telegram, Beta, and empty delivery.
        page1 = await client.get(
            "/api/workspace/sessions?view=archived&limit=2",
            headers=headers_a,
        )
        assert page1.status == 200
        page1_body = await page1.json()
        assert len(page1_body["sessions"]) == 2
        assert page1_body["next_before"] is not None
        assert page1_body["truncated"] is True
        assert set(page1_body["sessions"][0].keys()) == active_row_keys

        page2 = await client.get(
            f"/api/workspace/sessions?view=archived&limit=2&before={page1_body['next_before']}",
            headers=headers_a,
        )
        assert page2.status == 200
        page2_body = await page2.json()
        assert len(page2_body["sessions"]) == 1
        assert page2_body["next_before"] is None
        assert page2_body["truncated"] is False

        all_archived_keys = [
            s["session_key"] for s in page1_body["sessions"] + page2_body["sessions"]
        ]
        # Newest-archived first (reverse of archive order).
        assert all_archived_keys == list(reversed(alpha_keys[:3]))
        assert saved_ask_key not in all_archived_keys
        assert tg_key not in all_archived_keys
        assert beta_key not in all_archived_keys
        assert empty_delivery_key not in all_archived_keys
        assert alpha_keys[3] not in all_archived_keys

        # Beta sees only Beta's archived thread.
        beta_arch = await (
            await client.get("/api/workspace/sessions?view=archived", headers=headers_b)
        ).json()
        assert [s["session_key"] for s in beta_arch["sessions"]] == [beta_key]
        assert beta_arch["next_before"] is None
        assert beta_arch["truncated"] is False

        # Invalid view / before (including lone surrogates) / limit return 400 bad_request.
        import base64

        surrogate_updated_cursor = (
            base64.urlsafe_b64encode(
                b'{"kind":"archived_threads","session_key":"s1","updated_at":"\\ud800","v":1}'
            )
            .decode("ascii")
            .rstrip("=")
        )
        surrogate_session_cursor = (
            base64.urlsafe_b64encode(
                b'{"kind":"archived_threads","session_key":"\\ud800","updated_at":"2026-12-25T00:00:00Z","v":1}'
            )
            .decode("ascii")
            .rstrip("=")
        )
        for bad_url in (
            "/api/workspace/sessions?view=bogus",
            "/api/workspace/sessions?view=archived&before=not-valid-base64!!!",
            f"/api/workspace/sessions?view=archived&before={surrogate_updated_cursor}",
            f"/api/workspace/sessions?view=archived&before={surrogate_session_cursor}",
            "/api/workspace/sessions?view=archived&limit=0",
            "/api/workspace/sessions?view=archived&limit=abc",
        ):
            bad_resp = await client.get(bad_url, headers=headers_a)
            assert bad_resp.status == 400
            assert (await bad_resp.json())["code"] == "bad_request"

        # 5. Restore an archived thread: idempotent, moves back to active list, accepts chat again.
        restored = await client.post(
            f"/api/workspace/sessions/{alpha_keys[0]}/restore",
            headers=headers_a,
        )
        assert restored.status == 200
        assert (await restored.json()) == {"status": "ok"}

        # Idempotent when already active.
        restored_again = await client.post(
            f"/api/workspace/sessions/{alpha_keys[0]}/restore",
            headers=headers_a,
        )
        assert restored_again.status == 200

        # Active list now has alpha_keys[0] and alpha_keys[3]; archived list has only alpha_keys[1], alpha_keys[2].
        after_active = await (
            await client.get("/api/workspace/sessions", headers=headers_a)
        ).json()
        assert set(s["session_key"] for s in after_active["sessions"]) == {
            alpha_keys[0],
            alpha_keys[3],
        }
        after_archived = await (
            await client.get("/api/workspace/sessions?view=archived", headers=headers_a)
        ).json()
        assert set(s["session_key"] for s in after_archived["sessions"]) == {
            alpha_keys[1],
            alpha_keys[2],
        }

        # Restored thread can receive chat messages again.
        chat_resp = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_id": alpha_keys[0],
                "client_request_id": "req-after-restore-1",
                "message": "Back in action",
            },
        )
        assert chat_resp.status == 200

        # Restore refuses saved Ask with 409 thread_saved, foreign thread with 404, Telegram with 404.
        saved_restore = await client.post(
            f"/api/workspace/sessions/{saved_ask_key}/restore",
            headers=headers_a,
        )
        assert saved_restore.status == 409
        saved_restore_body = await saved_restore.json()
        assert saved_restore_body["code"] == "thread_saved"
        assert saved_restore_body["saved_knowledge_page"] == "personal/ask-20261225-saved"

        assert (
            await client.post(
                f"/api/workspace/sessions/{alpha_keys[1]}/restore",
                headers=headers_b,
            )
        ).status == 404
        assert (
            await client.post(
                f"/api/workspace/sessions/{tg_key}/restore",
                headers=headers_a,
            )
        ).status == 404


@pytest.mark.asyncio
async def test_workspace_sessions_default_list_sets_truncated_when_over_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GET /api/workspace/sessions always sends truncated (true when more threads exist past 100, false otherwise)."""

    from aiohttp.test_utils import TestClient, TestServer
    from assistant_gateway.application.person_maintenance import (
        person_maintenance_session_key,
    )
    from assistant_gateway.application.website_application import (
        WEB_CHAT_THREAD_LIST_LIMIT,
    )

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    config = h["config"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]

    keys: list[str] = []
    for idx in range(WEB_CHAT_THREAD_LIST_LIMIT + 1):
        key = f"website:web-chat:alpha-bulk-{idx:03d}"
        store.create_session(
            session_key=key,
            conversation_id=f"conv_bulk_{idx:03d}",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="user_alpha",
            chat_id=WEB_CHAT_CHAT_ID,
            owner_canonical_user_id="user_alpha",
        )
        keys.append(key)

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # 101 active threads -> returns 100 and sets truncated: true.
        over_body = await (
            await client.get("/api/workspace/sessions", headers=headers_a)
        ).json()
        assert len(over_body["sessions"]) == WEB_CHAT_THREAD_LIST_LIMIT
        assert over_body.get("truncated") is True

        # Archive 1 thread -> exactly 100 active threads -> truncated is false.
        assert (
            await client.post(f"/api/workspace/sessions/{keys[-1]}/archive", headers=headers_a)
        ).status == 200
        exact_body = await (
            await client.get("/api/workspace/sessions", headers=headers_a)
        ).json()
        assert len(exact_body["sessions"]) == WEB_CHAT_THREAD_LIST_LIMIT
        assert exact_body["truncated"] is False

        # Adding 2 empty pinned delivery threads pushes 2 visible threads past SQL LIMIT 100 -> truncated: true.
        for dkey in (
            config.heartbeat.session_key,  # type: ignore[attr-defined]
            person_maintenance_session_key("user_alpha"),
        ):
            store.create_session(
                session_key=dkey,
                conversation_id=f"conv_{dkey}",
                manager_agent_id="manager_1",
                channel_name="website",
                user_id="user_alpha",
                chat_id=WEB_CHAT_CHAT_ID,
                owner_canonical_user_id="user_alpha",
            )
            store.session_repository.set_session_pinned(dkey, pinned=True)

        delivery_body = await (
            await client.get("/api/workspace/sessions", headers=headers_a)
        ).json()
        assert len(delivery_body["sessions"]) == WEB_CHAT_THREAD_LIST_LIMIT - 2
        assert delivery_body.get("truncated") is True


@pytest.mark.asyncio
async def test_workspace_live_progress_and_attachment_download_channel_and_owner_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Plan Unit 5 + A6 + C05: live-progress and attachment download enforce owner and Web Chat channel checks."""

    import hashlib
    from aiohttp.test_utils import TestClient, TestServer
    from ua_kernel.instance_layout import InstanceLayout

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    config = h["config"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    # Create a Telegram session owned by Alpha to verify non-Web-Chat channel refusal.
    tg_key = "telegram:chat_alpha_files"
    store.create_session(
        session_key=tg_key,
        conversation_id="conv_tg_files",
        manager_agent_id="manager_1",
        channel_name="telegram",
        user_id="user_alpha",
        chat_id="chat_alpha_files",
        owner_canonical_user_id="user_alpha",
    )

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_beta.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        created = await client.post("/api/workspace/sessions", headers=headers_a)
        assert created.status == 201
        sess = (await created.json())["session"]
        alpha_key = sess["session_key"]
        alpha_conv = sess["conversation_id"]

        # 1. Live progress: idle Web Chat thread -> 200 active=False; foreign/Telegram -> 404.
        idle_resp = await client.get(
            f"/api/workspace/sessions/{alpha_key}/live-progress",
            headers=headers_a,
        )
        assert idle_resp.status == 200
        idle_body = await idle_resp.json()
        assert idle_body["status"] == "ok"
        assert idle_body["active"] is False
        assert idle_body["source"] == "idle"
        assert idle_body["session_key"] == alpha_key

        # Mark session as awaiting reply -> active=True.
        gateway.sessions_awaiting_reply = {alpha_key}  # type: ignore[attr-defined]
        active_resp = await client.get(
            f"/api/workspace/sessions/{alpha_key}/live-progress",
            headers=headers_a,
        )
        assert active_resp.status == 200
        active_body = await active_resp.json()
        assert active_body["active"] is True
        gateway.sessions_awaiting_reply = set()  # type: ignore[attr-defined]

        # Foreign user and Telegram thread get 404.
        assert (
            await client.get(
                f"/api/workspace/sessions/{alpha_key}/live-progress",
                headers=headers_b,
            )
        ).status == 404
        assert (
            await client.get(
                f"/api/workspace/sessions/{tg_key}/live-progress",
                headers=headers_a,
            )
        ).status == 404

        # 2. Attachments: stage real bytes inside the gateway staged attachment root.
        staged_root = InstanceLayout.at(config.instance_root_path).uploads_dir  # type: ignore[attr-defined]
        staged_root.mkdir(parents=True, exist_ok=True)
        payload_bytes = b"Objective tracking report contents.\n"
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()

        web_file = staged_root / "alpha-report.txt"
        web_file.write_bytes(payload_bytes)
        store.delivery_repository.upsert_attachment(
            attachment_id="att_web_alpha",
            session_key=alpha_key,
            conversation_id=alpha_conv,
            correlation_id="corr_1",
            filename="alpha-report.txt",
            content_type="text/plain",
            kind="document",
            size_bytes=len(payload_bytes),
            sha256=payload_sha,
            local_path=str(web_file),
            expires_at=None,
            owner_canonical_user_id="user_alpha",
        )

        # Attachment on Alpha's Telegram session (same owner, wrong channel).
        tg_file = staged_root / "tg-secret.txt"
        tg_file.write_bytes(b"Telegram attachment")
        store.delivery_repository.upsert_attachment(
            attachment_id="att_tg_alpha",
            session_key=tg_key,
            conversation_id="conv_tg_files",
            correlation_id="corr_tg",
            filename="tg-secret.txt",
            content_type="text/plain",
            kind="document",
            size_bytes=19,
            sha256=hashlib.sha256(b"Telegram attachment").hexdigest(),
            local_path=str(tg_file),
            expires_at=None,
            owner_canonical_user_id="user_alpha",
        )

        # Attachment with missing session row.
        orphan_file = staged_root / "orphan.txt"
        orphan_file.write_bytes(b"orphan")
        store.delivery_repository.upsert_attachment(
            attachment_id="att_orphan",
            session_key="website:web-chat:missing-session",
            conversation_id=None,
            correlation_id=None,
            filename="orphan.txt",
            content_type="text/plain",
            kind="document",
            size_bytes=6,
            sha256=hashlib.sha256(b"orphan").hexdigest(),
            local_path=str(orphan_file),
            expires_at=None,
            owner_canonical_user_id="user_alpha",
        )

        # Alpha downloads Web Chat attachment -> 200 with exact bytes & security headers.
        dl = await client.get(
            "/api/workspace/attachments/att_web_alpha",
            headers=headers_a,
        )
        assert dl.status == 200
        assert await dl.read() == payload_bytes
        assert dl.headers.get("X-Content-Type-Options") == "nosniff"
        assert "no-store" in dl.headers.get("Cache-Control", "")
        assert "alpha-report.txt" in dl.headers.get("Content-Disposition", "")

        # Beta cannot download Alpha's attachment -> 404.
        beta_dl = await client.get(
            "/api/workspace/attachments/att_web_alpha",
            headers=headers_b,
        )
        assert beta_dl.status == 404
        assert (await beta_dl.json())["code"] == "not_found"

        # Alpha cannot download own Telegram attachment or orphan attachment via /api/workspace/attachments -> 404.
        tg_dl = await client.get(
            "/api/workspace/attachments/att_tg_alpha",
            headers=headers_a,
        )
        assert tg_dl.status == 404
        assert (await tg_dl.json())["code"] == "not_found"

        orphan_dl = await client.get(
            "/api/workspace/attachments/att_orphan",
            headers=headers_a,
        )
        assert orphan_dl.status == 404
        assert (await orphan_dl.json())["code"] == "not_found"

        # Removing the staged file yields 410 gone JSON error envelope.
        web_file.unlink()
        gone_dl = await client.get(
            "/api/workspace/attachments/att_web_alpha",
            headers=headers_a,
        )
        assert gone_dl.status == 410
        assert (await gone_dl.json())["code"] == "gone"


@pytest.mark.asyncio
async def test_workspace_default_session_key_skips_empty_pinned_delivery_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Plan Unit 5 + A1: empty pinned Updates/Memory review threads never hide a real Web Chat thread."""

    from aiohttp.test_utils import TestClient, TestServer
    from assistant_gateway.application.person_maintenance import (
        person_maintenance_session_key,
    )

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    config = h["config"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]

    updates_key = config.heartbeat.session_key  # type: ignore[attr-defined]
    memory_key = person_maintenance_session_key("user_alpha")

    # Seed empty pinned Updates and Memory review delivery threads (sort first in SQL).
    for dkey in (updates_key, memory_key):
        store.create_session(
            session_key=dkey,
            conversation_id=f"conv_{dkey}",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="user_alpha",
            chat_id=WEB_CHAT_CHAT_ID,
            owner_canonical_user_id="user_alpha",
        )
        store.session_repository.set_session_pinned(dkey, pinned=True)

    # With ONLY empty delivery threads and no real thread, default_session_key stays None (never fabricates).
    assert website.workspace_api.auth.default_session_key("user_alpha") is None  # type: ignore[attr-defined]

    # Add one real unpinned Web Chat thread.
    real_key = "website:web-chat:alpha-real-thread"
    store.create_session(
        session_key=real_key,
        conversation_id="conv_real_alpha",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="user_alpha",
    )

    assert website.workspace_api.auth.default_session_key("user_alpha") == real_key  # type: ignore[attr-defined]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # GET /api/workspace/objectives and /api/workspace/tasks without session_key succeed via real_key!
        objs_resp = await client.get("/api/workspace/objectives", headers=headers_a)
        assert objs_resp.status == 200
        objs_body = await objs_resp.json()
        assert [o["objective_id"] for o in objs_body["objectives"]] == ["obj_alpha_1"]

        tasks_resp = await client.get("/api/workspace/tasks", headers=headers_a)
        assert tasks_resp.status == 200
        tasks_body = await tasks_resp.json()
        assert [t["root_task_id"] for t in tasks_body["tasks"]] == ["task_alpha_1"]


@pytest.mark.asyncio
async def test_workspace_archive_and_restore_notify_sse_objectives_and_thread_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify archive and restore wake SSE subscribers for thread.status and objective.updated."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # Create a keep-alive thread plus an Objective's root thread so default_session_key stays available.
        keep_created = await client.post("/api/workspace/sessions", headers=headers_a)
        assert keep_created.status == 201
        root_created = await client.post("/api/workspace/sessions", headers=headers_a)
        assert root_created.status == 201
        root_sess = (await root_created.json())["session"]
        root_key = root_sess["session_key"]
        root_conv = root_sess["conversation_id"]

        # Make gateway.list_web_chat_objectives reflect the root session's live DB status.
        async def _dynamic_objectives(**context: object) -> list[dict[str, object]]:
            owner = str(context.get("canonical_user_id") or "")
            if owner != "user_alpha":
                return []
            rec = store.session_repository.get_session(root_key)
            return [
                {
                    "objective_id": "obj_alpha_1",
                    "record_digest": "a" * 64,
                    "title": "Alpha objective",
                    "desired_outcome": "Deliver alpha milestone.",
                    "status": "active",
                    "horizon": "finite",
                    "priority": "normal",
                    "root_conversation_id": root_conv,
                    "root_session_key": root_key,
                    "root_session_status": rec.status if rec is not None else None,
                    "updated_at": "2026-12-23T00:00:00Z",
                    "available_actions": ["pause"],
                }
            ]

        gateway.list_web_chat_objectives = _dynamic_objectives  # type: ignore[attr-defined]

        # Open SSE stream and wait for ready.
        sse_resp = await client.get("/api/workspace/events/stream", headers=headers_a)
        assert sse_resp.status == 200
        _id0, t0, _p0 = await _read_sse_event(sse_resp)
        assert t0 == "ready"

        # Archive root thread -> SSE emits thread.status and objective.updated(root_session_status='archived').
        arch = await client.post(
            f"/api/workspace/sessions/{root_key}/archive",
            headers=headers_a,
        )
        assert arch.status == 200
        seen_archived_obj = False
        seen_thread_status = False
        for _ in range(6):
            _eid, etype, epayload = await asyncio.wait_for(
                _read_sse_event(sse_resp), timeout=3.0
            )
            if etype == "thread.status":
                seen_thread_status = True
            elif etype == "objective.updated":
                if epayload["data"]["objective"]["root_session_status"] == "archived":  # type: ignore[index]
                    seen_archived_obj = True
            if seen_archived_obj and seen_thread_status:
                break
        assert seen_thread_status is True
        assert seen_archived_obj is True

        # Restore root thread -> SSE emits objective.updated(root_session_status='active').
        rest = await client.post(
            f"/api/workspace/sessions/{root_key}/restore",
            headers=headers_a,
        )
        assert rest.status == 200
        seen_active_obj = False
        for _ in range(6):
            _eid, etype, epayload = await asyncio.wait_for(
                _read_sse_event(sse_resp), timeout=3.0
            )
            if etype == "objective.updated":
                if epayload["data"]["objective"]["root_session_status"] == "active":  # type: ignore[index]
                    seen_active_obj = True
                    break
        assert seen_active_obj is True
        sse_resp.close()


@pytest.mark.asyncio
async def test_workspace_archiving_last_thread_keeps_objectives_tasks_control_and_sse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify C42: archiving the sole Web Chat thread falls back to it for Objectives/Tasks/control while chat still refuses."""

    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_alpha.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth", json={"token": tok_beta.raw_token}  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Alpha has ONLY ONE Web Chat thread (no keep-alive thread). Beta has NO thread at all.
        created = await client.post("/api/workspace/sessions", headers=headers_a)
        assert created.status == 201
        sole_sess = (await created.json())["session"]
        sole_key = sole_sess["session_key"]
        sole_conv = sole_sess["conversation_id"]

        async def _dynamic_objectives(**context: object) -> list[dict[str, object]]:
            owner = str(context.get("canonical_user_id") or "")
            if owner != "user_alpha":
                return []
            rec = store.session_repository.get_session(sole_key)
            return [
                {
                    "objective_id": "obj_alpha_1",
                    "record_digest": "a" * 64,
                    "title": "Sole thread objective",
                    "desired_outcome": "Stay visible after archiving the only thread.",
                    "status": "active",
                    "horizon": "finite",
                    "priority": "normal",
                    "root_conversation_id": sole_conv,
                    "root_session_key": sole_key,
                    "root_session_status": rec.status if rec is not None else None,
                    "updated_at": "2026-12-23T00:00:00Z",
                    "available_actions": ["pause"],
                }
            ]

        gateway.list_web_chat_objectives = _dynamic_objectives  # type: ignore[attr-defined]

        # Open SSE stream for Alpha -> ready.
        sse_resp = await client.get("/api/workspace/events/stream", headers=headers_a)
        assert sse_resp.status == 200
        _id0, t0, _p0 = await _read_sse_event(sse_resp)
        assert t0 == "ready"

        # Archive Alpha's ONLY thread -> 200.
        arch = await client.post(
            f"/api/workspace/sessions/{sole_key}/archive",
            headers=headers_a,
        )
        assert arch.status == 200

        # SSE emits thread.status and objective.updated with root_session_status='archived',
        # and NEVER emits objective removed or task removed.
        seen_archived_obj = False
        seen_thread_status = False
        received_events: list[tuple[str, dict[str, object]]] = []
        for _ in range(6):
            try:
                _eid, etype, epayload = await asyncio.wait_for(
                    _read_sse_event(sse_resp), timeout=0.6
                )
            except TimeoutError:
                break
            received_events.append((etype, epayload))
            if etype == "thread.status":
                seen_thread_status = True
            elif etype == "objective.updated":
                data = epayload["data"]
                assert data.get("action") != "removed"  # type: ignore[union-attr]
                if data["objective"]["root_session_status"] == "archived":  # type: ignore[index]
                    seen_archived_obj = True
            elif etype == "task.updated":
                assert epayload["data"].get("removed") is not True  # type: ignore[union-attr]
        assert seen_thread_status is True
        assert seen_archived_obj is True
        sse_resp.close()

        # Without session_key: objectives & tasks stay filled, and pause succeeds!
        assert website.workspace_api.auth.default_session_key("user_alpha") == sole_key  # type: ignore[attr-defined]

        objs_resp = await client.get("/api/workspace/objectives", headers=headers_a)
        assert objs_resp.status == 200
        objs_body = await objs_resp.json()
        assert len(objs_body["objectives"]) == 1
        assert objs_body["objectives"][0]["objective_id"] == "obj_alpha_1"
        assert objs_body["objectives"][0]["root_session_status"] == "archived"

        tasks_resp = await client.get("/api/workspace/tasks", headers=headers_a)
        assert tasks_resp.status == 200
        tasks_body = await tasks_resp.json()
        assert [t["root_task_id"] for t in tasks_body["tasks"]] == ["task_alpha_1"]

        pause_resp = await client.post(
            "/api/workspace/objectives/obj_alpha_1/control",
            headers=headers_a,
            json={
                "action": "pause",
                "expected_record_digest": "a" * 64,
            },
        )
        assert pause_resp.status == 200
        assert (await pause_resp.json())["success"] is True

        # Chat still refuses an archived thread with 409 thread_archived.
        chat_resp = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_id": sole_key,
                "client_request_id": "req-archived-sole-1",
                "message": "Hello archived thread",
            },
        )
        assert chat_resp.status == 409
        assert (await chat_resp.json())["code"] == "thread_archived"

        # Beta has no Web Chat thread at all (neither active nor archived) -> empty lists and 409 no_thread.
        assert website.workspace_api.auth.default_session_key("user_beta") is None  # type: ignore[attr-defined]
        beta_objs = await client.get("/api/workspace/objectives", headers=headers_b)
        assert beta_objs.status == 200
        assert (await beta_objs.json())["objectives"] == []
        beta_tasks = await client.get("/api/workspace/tasks", headers=headers_b)
        assert beta_tasks.status == 200
        assert (await beta_tasks.json())["tasks"] == []
        beta_ctrl = await client.post(
            "/api/workspace/objectives/obj_beta_1/control",
            headers=headers_b,
            json={"action": "pause", "expected_record_digest": "a" * 64},
        )
        assert beta_ctrl.status == 409
        assert (await beta_ctrl.json())["code"] == "no_thread"


def _loads_no_duplicate_keys(raw: str) -> object:
    """Parse JSON while failing on duplicate object keys."""

    def _pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise AssertionError(f"Duplicate JSON key in docs/workspace-api.md: {key!r}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=_pairs_hook)


def _parse_workspace_api_doc_examples(
    doc_text: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, tuple[str | None, str, dict[str, object]]]]:
    """Extract error, REST, and SSE examples from docs/workspace-api.md."""
    import re

    endpoint_re = re.compile(r"^- `((?:GET|POST|PATCH|DELETE) /api/workspace/[^`]+)`")
    sub_variant_re = re.compile(r"^\s+- \*\*([^*]+):\*\*")
    sse_heading_re = re.compile(r"^#### `([^`]+)`(?:\s*\(([^)]+)\))?")

    error_examples: dict[str, object] = {}
    rest_examples: dict[str, object] = {}
    sse_examples: dict[str, tuple[str | None, str, dict[str, object]]] = {}

    lines = doc_text.splitlines()
    in_sse_section = False
    current_section = ""
    current_endpoint = ""
    current_variant = ""
    current_sse_key = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if line.startswith("## "):
            current_section = stripped
        if line.startswith("### Complete SSE Event Examples"):
            in_sse_section = True
            current_endpoint = ""
            current_variant = ""
        elif not in_sse_section:
            ep_match = endpoint_re.match(line)
            if ep_match:
                current_endpoint = ep_match.group(1)
                current_variant = ""
            elif current_endpoint.startswith("PATCH /api/workspace/sessions/"):
                sub_match = sub_variant_re.match(line)
                if sub_match:
                    current_variant = sub_match.group(1).strip().lower()
        else:
            sse_match = sse_heading_re.match(line)
            if sse_match:
                ev_name = sse_match.group(1)
                ev_qual = sse_match.group(2)
                current_sse_key = f"{ev_name} ({ev_qual})" if ev_qual else ev_name

        if stripped == "```json":
            buf: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "```":
                buf.append(lines[i])
                i += 1
            parsed = _loads_no_duplicate_keys("\n".join(buf))
            if current_section == "## Error format":
                error_examples["error_envelope"] = parsed
            elif current_endpoint:
                key = (
                    f"{current_endpoint} ({current_variant})"
                    if current_variant
                    else current_endpoint
                )
                assert key not in rest_examples, f"Duplicate REST doc example key: {key}"
                rest_examples[key] = parsed
        elif in_sse_section and stripped == "```text":
            buf = []
            i += 1
            while i < len(lines) and lines[i].strip() != "```":
                buf.append(lines[i])
                i += 1
            ev_id: str | None = None
            ev_type = ""
            data_lines: list[str] = []
            for frame_line in buf:
                if frame_line.startswith("id: "):
                    ev_id = frame_line[4:].strip()
                elif frame_line.startswith("event: "):
                    ev_type = frame_line[7:].strip()
                elif frame_line.startswith("data: "):
                    data_lines.append(frame_line[6:])
            parsed_data = _loads_no_duplicate_keys("\n".join(data_lines))
            assert isinstance(parsed_data, dict)
            assert current_sse_key not in sse_examples, f"Duplicate SSE example: {current_sse_key}"
            sse_examples[current_sse_key] = (ev_id, ev_type, parsed_data)
        i += 1

    return error_examples, rest_examples, sse_examples


def _assert_same_json_shape(
    doc_val: object,
    real_val: object,
    *,
    path: str,
) -> None:
    """Recursively verify documented JSON has the exact same keys and value kinds as a real reply."""

    if isinstance(doc_val, dict) and isinstance(real_val, dict):
        doc_keys = set(doc_val.keys())
        real_keys = set(real_val.keys())
        assert doc_keys == real_keys, (
            f"Key mismatch at {path}: missing_in_doc={sorted(real_keys - doc_keys)}, "
            f"extra_in_doc={sorted(doc_keys - real_keys)}"
        )
        for key in sorted(doc_keys):
            _assert_same_json_shape(doc_val[key], real_val[key], path=f"{path}.{key}")
        return

    if isinstance(doc_val, list) and isinstance(real_val, list):
        if real_val:
            assert doc_val, (
                f"Documented list at {path} is empty while real handler returned {len(real_val)} item(s)"
            )
            for idx, doc_item in enumerate(doc_val):
                sample_real = real_val[idx] if idx < len(real_val) else real_val[0]
                _assert_same_json_shape(doc_item, sample_real, path=f"{path}[{idx}]")
        return

    if doc_val is None or real_val is None:
        return

    if isinstance(doc_val, bool) or isinstance(real_val, bool):
        assert type(doc_val) is type(real_val), f"Type mismatch at {path}: {type(doc_val)} vs {type(real_val)}"
        return

    if isinstance(doc_val, (int, float)) and isinstance(real_val, (int, float)):
        return

    assert type(doc_val) is type(real_val), (
        f"Type mismatch at {path}: doc={type(doc_val).__name__}, real={type(real_val).__name__}"
    )


@pytest.mark.asyncio
async def test_workspace_api_docs_examples_match_real_handlers_and_models(
    tmp_path: Path,
) -> None:
    """Every REST and SSE example in docs/workspace-api.md matches real handlers, models, and views (C45)."""

    from datetime import timezone
    from aiohttp.test_utils import TestClient, TestServer

    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
    from access_control.inbox import StoredAccessInbox
    from access_control.requests import AccessRequests
    from assistant_gateway.access_inbox import (
        GatewayAccessInbox,
        GatewayAccessInboxSettings,
        _CHANGE_CHOICE_TO_STATUS,
    )
    from assistant_gateway.access_setup import MembershipRoles
    from assistant_gateway.application import website_tasks
    from assistant_gateway.application.access_map_ports import ACCESS_MAP_VIEWS
    from assistant_gateway.application.route_context import GatewayRouteContextV1
    from assistant_gateway.application.website_application import (
        WebObjectiveControlResultV1,
        WebObjectiveV1,
        WebTaskControlRequestV1,
        WebTaskListRequestV1,
        WebTaskListV1,
        WebTaskV1,
    )
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessNoticeKind,
        AccessNoticeV1,
        AccessRequestStatus,
        TargetKind,
        TargetRefV1,
    )
    from storage.access_repository import AccessRepository
    from storage.change_cases import ChangeCaseRecord
    from storage.change_ledger import CaseState, ChangeRecordKind
    from tests.access_workflow_support import BINARY, storage_settings
    from tests.cedar_test_support import CEDAR_BINARY
    from tests.shared_test_doubles import RecordingProtocol1Work
    from tests.test_gateway_website_app import (
        InternalWebsiteInteractiveApp,
        _StatefulFakeGateway,
        _config,
    )

    if not CEDAR_BINARY.exists():
        pytest.skip(f"Cedar authorizer binary not built at {CEDAR_BINARY}")

    doc_path = Path(__file__).resolve().parents[1] / "docs" / "workspace-api.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    error_examples, rest_examples, sse_examples = _parse_workspace_api_doc_examples(doc_text)

    expected_rest_keys = {
        "POST /api/workspace/auth",
        "GET /api/workspace/session",
        "POST /api/workspace/logout",
        "GET /api/workspace/inbox",
        "GET /api/workspace/inbox/counts",
        "GET /api/workspace/inbox/requests/{request_id}",
        "POST /api/workspace/inbox/requests/{request_id}/decision",
        "POST /api/workspace/inbox/notices/read",
        "GET /api/workspace/access-map",
        "GET /api/workspace/sessions",
        "GET /api/workspace/sessions?view=archived",
        "POST /api/workspace/sessions",
        "PATCH /api/workspace/sessions/{session_id} (rename)",
        "PATCH /api/workspace/sessions/{session_id} (placement)",
        "PATCH /api/workspace/sessions/{session_id} (concurrent execution switch)",
        "POST /api/workspace/sessions/{session_id}/archive",
        "POST /api/workspace/sessions/{session_id}/restore",
        "GET /api/workspace/sessions/{session_id}/messages",
        "GET /api/workspace/sessions/{session_id}/live-progress",
        "POST /api/workspace/chat",
        "GET /api/workspace/objectives",
        "POST /api/workspace/objectives/{objective_id}/control",
        "GET /api/workspace/tasks",
        "POST /api/workspace/tasks/control",
    }
    expected_sse_keys = {
        "ready",
        "thread.message",
        "thread.status",
        "inbox.request",
        "inbox.decision",
        "inbox.notices",
        "objective.updated (upserted)",
        "objective.updated (removed)",
        "task.updated (active)",
        "task.updated (agent departed / removed)",
        "resync",
        "cursor_reset_required",
        "unauthorized",
    }
    assert set(rest_examples.keys()) == expected_rest_keys
    assert set(sse_examples.keys()) == expected_sse_keys
    assert error_examples["error_envelope"] == {
        "status": "error",
        "code": "<stable_code>",
        "message": "<human-readable explanation>",
    }

    # Verify documented status enums and access-map views match real code.
    for req_status in AccessRequestStatus:
        assert f"`{req_status.value}`" in doc_text
    for view_name in ACCESS_MAP_VIEWS:
        assert view_name in doc_text
    assert "view=agents|people|tools|files" in doc_text
    change_statuses = (
        {"waiting", "sending"}
        | set(_CHANGE_CHOICE_TO_STATUS.values())
        | {s.value for s in CaseState if s not in {CaseState.OPEN, CaseState.ASKED}}
    )
    for change_status in change_statuses:
        assert f"`{change_status}`" in doc_text

    # Compose real GatewayAccessInbox (real Cedar + SQLite), real website_tasks, and real website app.
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.workspace_api.enabled = True
    store, identity_svc, _web_id, _clock = _identity_stack(tmp_path)
    _register_user(store, canonical_user_id="user_alpha", display_name="User Alpha", role="owner")
    tok_alpha = identity_svc.issue_web_token(canonical_user_id="user_alpha", label="Alpha WS")
    assert tok_alpha is not None
    storage = storage_settings(tmp_path)
    protocol1 = RecordingProtocol1Work()

    class _IdLookup:
        def get_gateway_user(self, pid: str) -> object | None:
            if pid == "user_alpha":
                return SimpleNamespace(status="active", display_name="User Alpha")
            return None

        def list_team_memberships(self, pid: str, status: str = "active") -> list[object]:
            if pid == "user_alpha":
                return [SimpleNamespace(team_id=config.manager.team_id, role="owner")]
            return []

    async def _noop_emit(_ev: object) -> None:
        return None

    real_inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=config.manager.team_id,
            instance_name="test",
            lead_agent_type="TeamArchitect",
            inbox_url="/webchat",
            instance_root=None,
            storage_settings=storage,
            cedar_binary=str(BINARY),
            authorization_enabled=True,
        ),
        memberships=MembershipRoles(_IdLookup()),
        session_repository=store.session_repository,
        proactive_session=lambda: None,
        emit_delivery_event=_noop_emit,
        protocol1_work=protocol1,
        person_ref_resolver={"user_alpha": "p-Alpha00000000000000001"}.get,
    )
    access_service = AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=config.manager.team_id,
        agent_role_of=agent_role_resolver("TeamArchitect"),
    )
    stored_inbox = StoredAccessInbox(access_service.store)
    access_requests = AccessRequests(
        service=access_service,
        inbox=stored_inbox,
        lead_agent_type="TeamArchitect",
    )
    owner_p = PersonPrincipal("user_alpha", config.manager.team_id, ("owner",))
    worker_p = AgentPrincipal(
        "agent_web", "WebResearchAgent", "worker", config.manager.team_id, work_id="req_work_1"
    )

    class _DocCheckTeamCommands:
        def __init__(self) -> None:
            self.active_tasks: list[dict[str, object]] = [
                {
                    "task_id": "task_alpha_1",
                    "state": "in_progress",
                    "problem_statement": "Monitor 5% canary error rate",
                    "is_current": True,
                    "is_parallel": True,
                    "queue_position": 0,
                    "last_updated_at": "2026-12-25T13:05:00Z",
                    "latest_activity": "Comparing canary error budget against baseline",
                    "blocker": None,
                }
            ]
            self.queue_digest = "c" * 64
            self.roots: list[dict[str, object]] = [
                {
                    "root_task_id": "task_alpha_1",
                    "conversation_id": "conv_placeholder",
                    "claims": [
                        {
                            "claim_id": "claim_deploy_window",
                            "resources": ["deploy:billing-v2"],
                            "ends_at": "2026-12-25T14:00:00Z",
                            "extensions_left": 2,
                            "reason": "Hold billing cutover window",
                        }
                    ],
                    "claims_total": 1,
                    "waiting_for": None,
                }
            ]

        async def request(self, kind: str, body: dict[str, object], *, person_id: str) -> dict[str, object]:
            _ = person_id
            if kind == "tasks.list":
                return {
                    "outcome": "ok",
                    "tasks": list(self.active_tasks),
                    "total": len(self.active_tasks),
                    "queued_count": sum(1 for t in self.active_tasks if not t.get("is_current")),
                    "current_count": sum(1 for t in self.active_tasks if t.get("is_current")),
                    "queue_digest": self.queue_digest,
                }
            if kind == "tasks.inventory":
                return {"outcome": "ok", "roots": list(self.roots), "schedules": [], "total": len(self.roots)}
            if kind == "tasks.remove":
                tid = body.get("task_id")
                self.active_tasks = [t for t in self.active_tasks if t["task_id"] != tid]
                self.queue_digest = "9" * 64
                return {
                    "outcome": "ok",
                    "receipts": [
                        {
                            "root_task_id": str(tid or "task_alpha_1"),
                            "cancelled_task_count": 1,
                            "stop_signals_sent": 1,
                            "unconfirmed_worker_count": 0,
                            "state": "confirmed",
                        }
                    ],
                    "removed": 1,
                    "queue_digest": self.queue_digest,
                    "all_confirmed": True,
                }
            raise AssertionError(f"Unexpected team command: {kind}")

    team_commands = _DocCheckTeamCommands()

    class _RealBackedDocGateway(_StatefulFakeGateway):
        def __init__(self) -> None:
            super().__init__(store)
            self.identity_service = identity_svc
            self.access_inbox = real_inbox
            self.team_members: list[dict[str, object]] = [
                {
                    "agent_id": "agent_architect",
                    "agent_type": "TeamArchitect",
                    "display_name": "TeamArchitect",
                    "is_team_lead": True,
                    "status": "online",
                }
            ]
            self.objectives: list[dict[str, object]] = []

        def list_web_chat_team_members(self, *, presence_only: bool = False) -> list[dict[str, object]]:
            _ = presence_only
            return list(self.team_members)

        async def list_web_chat_objectives(self, **context: object) -> list[dict[str, object]]:
            _ = context
            return list(self.objectives)

        async def control_web_chat_objective(self, **request: object) -> WebObjectiveControlResultV1:
            from assistant_gateway.application.objective_control_text import objective_control_text
            from team_services.objectives import _CONTROL_TARGETS

            action = str(request["action"])
            obj_id = str(request["objective_id"])
            target_status, _ = _CONTROL_TARGETS[action]
            msg = objective_control_text(
                action,
                obj_id,
                {"outcome": "ok", "status": target_status.value},
                for_web=True,
            )
            assert msg is not None
            return WebObjectiveControlResultV1(
                objective_id=obj_id,
                action=action,
                status=target_status.value,
                success=True,
                message=msg,
                cancellation_receipts=(),
            )

        async def list_web_chat_tasks(self, **request: object) -> WebTaskListV1:
            ctx = GatewayRouteContextV1(
                session_key=str(request["session_key"]),
                channel_name=str(request["channel_name"]),
                user_id=str(request["user_id"]),
                chat_id=str(request["chat_id"]),
                canonical_user_id=str(request.get("canonical_user_id") or "") or None,
            )
            return await website_tasks.list_tasks(
                team_commands,  # type: ignore[arg-type]
                WebTaskListRequestV1(
                    context=ctx,
                    agent_id=str(request["agent_id"]),
                    offset=int(request.get("offset", 0)),
                    limit=int(request.get("limit", 20)),
                    view=str(request.get("view", "active")),  # type: ignore[arg-type]
                ),
            )

        async def control_web_chat_tasks(self, **request: object) -> object:
            ctx = GatewayRouteContextV1(
                session_key=str(request["session_key"]),
                channel_name=str(request["channel_name"]),
                user_id=str(request["user_id"]),
                chat_id=str(request["chat_id"]),
                canonical_user_id=str(request.get("canonical_user_id") or "") or None,
            )
            return await website_tasks.control_tasks(
                team_commands,  # type: ignore[arg-type]
                WebTaskControlRequestV1(
                    context=ctx,
                    agent_id=str(request["agent_id"]),
                    action=str(request["action"]),  # type: ignore[arg-type]
                    task_id=str(request["task_id"]) if request.get("task_id") else None,
                    inventory_digest=str(request["inventory_digest"]),
                ),
            )

    req1 = access_requests.submit(
        requester=worker_p,
        person=owner_p,
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE,
        reason="Schedule weekly release checks",
        task_id="task_alpha_1",
    ).request
    assert req1 is not None
    stored_inbox.send_notice(
        AccessNoticeV1(
            notice_id="access_notice_doc_1",
            team_id=config.manager.team_id,
            kind=AccessNoticeKind.HAND_DOWN,
            recipient_person_id="user_alpha",
            title="TeamArchitect handed read access to WebResearchAgent",
            summary="WebResearchAgent received read access to Web research for this task.",
            grant_id="grant_doc_1",
            created_at_utc=datetime(2026, 12, 25, 13, 0, 0, tzinfo=timezone.utc),
        )
    )

    gw = _RealBackedDocGateway()
    website = InternalWebsiteInteractiveApp(config, gateway=gw, bridge=SimpleNamespace())
    website.workspace_api.broker.poll_interval_seconds = 0.05
    website.workspace_api.broker._domain_intervals = {
        k: 0.02 for k in website.workspace_api.broker._domain_intervals
    }

    try:
        async with TestClient(TestServer(website.build_app())) as client:
            real_rest: dict[str, object] = {}

            auth_resp = await client.post("/api/workspace/auth", json={"token": tok_alpha.raw_token})
            assert auth_resp.status == 200
            real_rest["POST /api/workspace/auth"] = await auth_resp.json()
            headers = {"Authorization": f"Bearer {real_rest['POST /api/workspace/auth']['access_token']}"}  # type: ignore[index]

            sess_resp = await client.get("/api/workspace/session", headers=headers)
            assert sess_resp.status == 200
            real_rest["GET /api/workspace/session"] = await sess_resp.json()

            created_resp = await client.post("/api/workspace/sessions", headers=headers)
            assert created_resp.status == 201
            real_rest["POST /api/workspace/sessions"] = await created_resp.json()
            skey = real_rest["POST /api/workspace/sessions"]["session"]["session_key"]  # type: ignore[index]
            cid = real_rest["POST /api/workspace/sessions"]["session"]["conversation_id"]  # type: ignore[index]

            rename_resp = await client.patch(
                f"/api/workspace/sessions/{skey}", headers=headers, json={"session_alias": "Q1 Release Plan"}
            )
            assert rename_resp.status == 200
            real_rest["PATCH /api/workspace/sessions/{session_id} (rename)"] = await rename_resp.json()

            pin_resp = await client.patch(
                f"/api/workspace/sessions/{skey}", headers=headers, json={"thread_action": "pin"}
            )
            assert pin_resp.status == 200
            real_rest["PATCH /api/workspace/sessions/{session_id} (placement)"] = await pin_resp.json()

            par_resp = await client.patch(
                f"/api/workspace/sessions/{skey}",
                headers=headers,
                json={"parallel_thread": False, "conversation_id": cid},
            )
            assert par_resp.status == 200
            real_rest["PATCH /api/workspace/sessions/{session_id} (concurrent execution switch)"] = (
                await par_resp.json()
            )
            await client.patch(
                f"/api/workspace/sessions/{skey}",
                headers=headers,
                json={"parallel_thread": True, "conversation_id": cid},
            )

            created2 = await (await client.post("/api/workspace/sessions", headers=headers)).json()
            skey2 = created2["session"]["session_key"]
            cid2 = created2["session"]["conversation_id"]
            await client.patch(
                f"/api/workspace/sessions/{skey2}", headers=headers, json={"session_alias": "Budget Review"}
            )

            store.create_session(
                session_key="website:web-chat:alpha-saved-ask-1",
                conversation_id="conv_saved_ask_1",
                manager_agent_id=config.manager.manager_agent_id,
                channel_name="website",
                user_id="user_alpha",
                chat_id="web-chat",
                owner_canonical_user_id="user_alpha",
                session_alias="Ask: Q2 Rollout",
            )
            store.session_repository.lock_saved_ask_session(
                "website:web-chat:alpha-saved-ask-1",
                saved_knowledge_page="personal/ask-20261220-q2-rollout",
                expected_last_session_sequence=0,
            )

            chat_resp = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": skey,
                    "client_request_id": "req-doc-chat-1",
                    "message": "For proposal obj_prop_rollout, go with option obj_opt_canary.",
                    "referenced_conversation_ids": [cid2],
                },
            )
            assert chat_resp.status == 200
            real_rest["POST /api/workspace/chat"] = await chat_resp.json()

            # F13: Verify refused referenced_conversation_ids matches documented 403 forbidden.
            refused_ref_resp = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": skey,
                    "client_request_id": "req-doc-chat-bad-ref",
                    "message": "Reference a missing thread.",
                    "referenced_conversation_ids": ["conv_missing_or_foreign"],
                },
            )
            assert refused_ref_resp.status == 403
            assert (await refused_ref_resp.json())["code"] == "forbidden"
            assert "403 forbidden" in doc_text

            msgs_resp = await client.get(f"/api/workspace/sessions/{skey}/messages", headers=headers)
            assert msgs_resp.status == 200
            real_rest["GET /api/workspace/sessions/{session_id}/messages"] = await msgs_resp.json()

            lp_resp = await client.get(f"/api/workspace/sessions/{skey}/live-progress", headers=headers)
            assert lp_resp.status == 200
            real_rest["GET /api/workspace/sessions/{session_id}/live-progress"] = await lp_resp.json()

            arch_resp = await client.post(f"/api/workspace/sessions/{skey2}/archive", headers=headers)
            assert arch_resp.status == 200
            real_rest["POST /api/workspace/sessions/{session_id}/archive"] = await arch_resp.json()

            sessions_resp = await client.get("/api/workspace/sessions", headers=headers)
            assert sessions_resp.status == 200
            real_rest["GET /api/workspace/sessions"] = await sessions_resp.json()

            arch_list_resp = await client.get(
                "/api/workspace/sessions?view=archived&limit=1", headers=headers
            )
            assert arch_list_resp.status == 200
            real_rest["GET /api/workspace/sessions?view=archived"] = await arch_list_resp.json()

            rest_resp = await client.post(f"/api/workspace/sessions/{skey2}/restore", headers=headers)
            assert rest_resp.status == 200
            real_rest["POST /api/workspace/sessions/{session_id}/restore"] = await rest_resp.json()

            inbox_resp = await client.get("/api/workspace/inbox", headers=headers)
            assert inbox_resp.status == 200
            real_rest["GET /api/workspace/inbox"] = await inbox_resp.json()

            counts_resp = await client.get("/api/workspace/inbox/counts", headers=headers)
            assert counts_resp.status == 200
            real_rest["GET /api/workspace/inbox/counts"] = await counts_resp.json()

            review_resp = await client.get(
                f"/api/workspace/inbox/requests/{req1.request_id}", headers=headers
            )
            assert review_resp.status == 200
            real_rest["GET /api/workspace/inbox/requests/{request_id}"] = await review_resp.json()

            decide_resp = await client.post(
                f"/api/workspace/inbox/requests/{req1.request_id}/decision",
                headers=headers,
                json={"choice": "approve", "note": "Approved for weekly checks", "keep": False},
            )
            assert decide_resp.status == 200
            real_rest["POST /api/workspace/inbox/requests/{request_id}/decision"] = (
                await decide_resp.json()
            )

            notices_resp = await client.post(
                "/api/workspace/inbox/notices/read",
                headers=headers,
                json={"notice_ids": ["access_notice_doc_1"]},
            )
            assert notices_resp.status == 200
            real_rest["POST /api/workspace/inbox/notices/read"] = await notices_resp.json()

            amap_resp = await client.get("/api/workspace/access-map?view=agents", headers=headers)
            assert amap_resp.status == 200
            real_rest["GET /api/workspace/access-map"] = await amap_resp.json()

            gw.objectives = [
                {
                    "objective_id": "obj_launch_q1",
                    "record_digest": "a" * 64,
                    "title": "Q1 Service Launch",
                    "desired_outcome": "Ship v2 billing pipeline.",
                    "status": "active",
                    "horizon": "finite",
                    "priority": "high",
                    "progress_summary": "Load tests passed.",
                    "current_focus": "Confirm rollout strategy",
                    "current_plan_id": "plan_launch_1",
                    "plan_summary": "Validate shadow traffic.",
                    "subgoals": [
                        {
                            "step_id": "step_shadow",
                            "title": "Run shadow traffic comparison",
                            "status": "completed",
                            "status_detail": "Clean.",
                            "result_summary": "Clean.",
                            "order_index": 0,
                            "depends_on_step_ids": [],
                            "expected_start": "2026-12-20",
                            "expected_end": "2026-12-22",
                            "started_at": "2026-12-20T09:00:00Z",
                            "ended_at": "2026-12-22T09:15:00Z",
                            "created_at": "2026-12-19T16:00:00Z",
                            "updated_at": "2026-12-22T09:15:00Z",
                        }
                    ],
                    "success_criteria": [
                        {
                            "criterion_id": "crit_latency",
                            "description": "p95 under 200ms",
                            "status": "open",
                            "evidence_summary": "182.5ms",
                            "updated_at": "2026-12-24T18:00:00Z",
                        }
                    ],
                    "schedule_ids": ["sched_daily_check"],
                    "heartbeat_item_ids": ["hb_launch_watch"],
                    "work_policy_status": "active",
                    "created_at": "2026-12-19T15:30:00Z",
                    "satisfied_at": None,
                    "root_conversation_id": cid,
                    "root_session_key": skey,
                    "root_session_status": "active",
                    "target_date": "2027-01-15",
                    "next_scheduled_run": "2026-12-26T08:00:00Z",
                    "needs": [
                        {
                            "need_id": "obj_need_schema",
                            "from_objective_id": "obj_billing_schema",
                            "what": "Freeze ledger schema",
                            "needed_by": "2026-12-27",
                            "state": "met",
                            "updated_at": "2026-12-23T14:00:00Z",
                            "target_missing": False,
                        }
                    ],
                    "measurements": [
                        {
                            "measurement_id": "obj_meas_p95",
                            "name": "Checkout p95 latency",
                            "unit": "ms",
                            "target": 200.0,
                            "better_direction": "lower",
                            "points": [
                                {"date": "2026-12-21", "value": 245.5, "note": "Before tuning"}
                            ],
                            "updated_at": "2026-12-24T18:00:00Z",
                        }
                    ],
                    "proposals": [
                        {
                            "proposal_id": "obj_prop_rollout",
                            "question": "Which rollout pace?",
                            "options": [
                                {
                                    "option_id": "obj_opt_canary",
                                    "label": "5% canary",
                                    "cost": "2 days",
                                    "consequence": "Lower risk",
                                },
                                {
                                    "option_id": "obj_opt_direct",
                                    "label": "Full cutover",
                                    "cost": "Higher rollback risk",
                                    "consequence": "Finishes sooner",
                                },
                            ],
                            "recommended_option_id": "obj_opt_canary",
                            "state": "open",
                            "chosen_option_id": None,
                            "answer_summary": None,
                            "created_at": "2026-12-24T19:00:00Z",
                            "updated_at": "2026-12-24T19:00:00Z",
                        }
                    ],
                    "updated_at": "2026-12-25T10:00:00Z",
                    "available_actions": ["pause", "stop", "abandon", "delete"],
                }
            ]

            objs_resp = await client.get("/api/workspace/objectives", headers=headers)
            assert objs_resp.status == 200
            real_rest["GET /api/workspace/objectives"] = await objs_resp.json()

            obj_ctrl_resp = await client.post(
                "/api/workspace/objectives/obj_launch_q1/control",
                headers=headers,
                json={"action": "pause", "expected_record_digest": "a" * 64},
            )
            assert obj_ctrl_resp.status == 200
            real_rest["POST /api/workspace/objectives/{objective_id}/control"] = (
                await obj_ctrl_resp.json()
            )
            # F13: Verify documented control status values for stop/resume/abandon match real handler output.
            for ctrl_action, expected_ctrl_status in (
                ("stop", "paused"),
                ("resume", "active"),
                ("abandon", "abandoned"),
            ):
                ctrl_check = await client.post(
                    "/api/workspace/objectives/obj_launch_q1/control",
                    headers=headers,
                    json={"action": ctrl_action, "expected_record_digest": "a" * 64},
                )
                assert ctrl_check.status == 200
                assert (await ctrl_check.json())["status"] == expected_ctrl_status

            tasks_resp = await client.get("/api/workspace/tasks", headers=headers)
            assert tasks_resp.status == 200
            real_rest["GET /api/workspace/tasks"] = await tasks_resp.json()

            # Capture real SSE frames for all 13 event types.
            real_sse: dict[str, tuple[str | None, str, dict[str, object]]] = {}
            async with client.get("/api/workspace/events/stream", headers=headers) as sse_resp:
                ready_frame = await _read_sse_event(sse_resp)
                real_sse["ready"] = ready_frame

                await client.post(
                    "/api/workspace/chat",
                    headers=headers,
                    json={
                        "session_key": skey,
                        "client_request_id": "req-doc-sse-1",
                        "message": "Check status of step_canary.",
                    },
                )
                msg_frame = await _read_sse_event(sse_resp)
                _ = await _read_sse_event(sse_resp)  # assistant reply
                real_sse["thread.message"] = msg_frame

                await client.patch(
                    f"/api/workspace/sessions/{skey2}",
                    headers=headers,
                    json={"session_alias": "Budget Review Q1"},
                )
                real_sse["thread.status"] = await _read_sse_event(sse_resp)

                req2 = access_requests.submit(
                    requester=worker_p,
                    person=owner_p,
                    target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
                    level=AccessLevel.WRITE,
                    reason="Publish release notes draft",
                    task_id="task_alpha_1",
                ).request
                assert req2 is not None
                stored_inbox.send_notice(
                    AccessNoticeV1(
                        notice_id="access_notice_doc_2",
                        team_id=config.manager.team_id,
                        kind=AccessNoticeKind.HAND_DOWN,
                        recipient_person_id="user_alpha",
                        title="TeamArchitect handed read access to WebResearchAgent",
                        summary="WebResearchAgent received read access to Web research.",
                        grant_id="grant_doc_2",
                        created_at_utc=datetime(2026, 12, 25, 13, 10, 0, tzinfo=timezone.utc),
                    )
                )
                gw.objectives[0]["current_focus"] = "Canary 5% rollout started"
                team_commands.active_tasks[0]["latest_activity"] = "Canary error rate 0.01%"
                team_commands.queue_digest = "d" * 64
                website.workspace_api.broker.notify("user_alpha")

                for _ in range(4):
                    frame = await _read_sse_event(sse_resp)
                    etype = frame[1]
                    if etype == "objective.updated":
                        real_sse["objective.updated (upserted)"] = frame
                    elif etype == "task.updated":
                        real_sse["task.updated (active)"] = frame
                    else:
                        real_sse[etype] = frame

                dec_r = await client.post(
                    f"/api/workspace/inbox/requests/{req2.request_id}/decision",
                    headers=headers,
                    json={"choice": "approve", "keep": False},
                )
                assert dec_r.status == 200
                real_sse["inbox.decision"] = await _read_sse_event(sse_resp)

                saved_obj = gw.objectives.pop(0)
                gw.team_members = []
                website.workspace_api.broker.notify("user_alpha")
                for _ in range(2):
                    frame = await _read_sse_event(sse_resp)
                    if frame[1] == "objective.updated":
                        real_sse["objective.updated (removed)"] = frame
                    elif frame[1] == "task.updated":
                        real_sse["task.updated (agent departed / removed)"] = frame

                gw.objectives.append(saved_obj)
                gw.team_members = [
                    {
                        "agent_id": "agent_architect",
                        "agent_type": "TeamArchitect",
                        "display_name": "TeamArchitect",
                        "is_team_lead": True,
                        "status": "online",
                    }
                ]
                req3 = access_requests.submit(
                    requester=worker_p,
                    person=owner_p,
                    target=TargetRefV1(kind=TargetKind.TOOL, id="fn:memory"),
                    level=AccessLevel.WRITE,
                    reason="Record release lessons",
                    task_id="task_alpha_1",
                ).request
                assert req3 is not None
                website.workspace_api.broker.notify("user_alpha")
                for _ in range(3):
                    await _read_sse_event(sse_resp)
                sse_resp.close()

            ready_id = ready_frame[0]
            assert ready_id is not None
            stream_id = str(ready_frame[2]["stream_id"])
            stale_cursor = ready_id.replace(stream_id, "ws_000000000000")
            async with client.get(
                "/api/workspace/events/stream",
                headers={**headers, "Last-Event-ID": stale_cursor},
            ) as resync_resp:
                real_sse["resync"] = await _read_sse_event(resync_resp)
                resync_resp.close()

            bad_cursor = f"ws1:{stream_id}:0:not_a_real_transcript_cursor"
            async with client.get(
                "/api/workspace/events/stream",
                headers={**headers, "Last-Event-ID": bad_cursor},
            ) as reset_resp:
                real_sse["cursor_reset_required"] = await _read_sse_event(reset_resp)
                reset_resp.close()

            task_ctrl_resp = await client.post(
                "/api/workspace/tasks/control",
                headers=headers,
                json={"action": "cancel", "task_id": "task_alpha_1", "inventory_digest": "d" * 64},
            )
            assert task_ctrl_resp.status == 200
            real_rest["POST /api/workspace/tasks/control"] = await task_ctrl_resp.json()

            async with client.get("/api/workspace/events/stream", headers=headers) as unauth_resp:
                await _read_sse_event(unauth_resp)
                logout_resp = await client.post("/api/workspace/logout", headers=headers)
                assert logout_resp.status == 200
                real_rest["POST /api/workspace/logout"] = await logout_resp.json()
                real_sse["unauthorized"] = await _read_sse_event(unauth_resp)
                unauth_resp.close()

            await website.workspace_api.broker.close()

            # Compare every REST example against real handler output.
            for key in sorted(expected_rest_keys):
                _assert_same_json_shape(rest_examples[key], real_rest[key], path=f"REST[{key}]")

            # Compare every SSE example against real stream output.
            for key in sorted(expected_sse_keys):
                doc_id, doc_ev, doc_payload = sse_examples[key]
                real_id, real_ev, real_payload = real_sse[key]
                assert doc_ev == real_ev, f"SSE event name mismatch for {key}: {doc_ev} vs {real_ev}"
                assert (doc_id is not None) == (real_id is not None), (
                    f"SSE id presence mismatch for {key}: doc={doc_id!r}, real={real_id!r}"
                )
                _assert_same_json_shape(doc_payload, real_payload, path=f"SSE[{key}]")

            # Explicitly check critical inbox / task / objective invariants from C45 and C46.
            from custom_messages.enums import ObjectiveStatus, ProgressState

            doc_obj_ctrl = rest_examples["POST /api/workspace/objectives/{objective_id}/control"]
            real_obj_ctrl = real_rest["POST /api/workspace/objectives/{objective_id}/control"]
            assert doc_obj_ctrl["status"] == real_obj_ctrl["status"] == ObjectiveStatus.PAUSED.value  # type: ignore[index]
            assert doc_obj_ctrl["message"] == real_obj_ctrl["message"]  # type: ignore[index]

            doc_rest_dec = rest_examples["POST /api/workspace/inbox/requests/{request_id}/decision"]["review"]  # type: ignore[index]
            assert doc_rest_dec["status"] == AccessRequestStatus.GRANTED.value  # type: ignore[index]
            assert doc_rest_dec["can_decide"] is False  # type: ignore[index]
            assert doc_rest_dec["choices"] == []  # type: ignore[index]

            doc_req_card = sse_examples["inbox.request"][2]["data"]["request"]  # type: ignore[index]
            doc_dec_card = sse_examples["inbox.decision"][2]["data"]["review"]  # type: ignore[index]
            assert doc_req_card["status"] == AccessRequestStatus.WAITING.value  # type: ignore[index]
            assert doc_req_card["can_decide"] is True  # type: ignore[index]
            assert len(doc_req_card["choices"]) >= 2  # type: ignore[index]
            assert doc_dec_card["status"] == AccessRequestStatus.GRANTED.value  # type: ignore[index]
            assert doc_dec_card["can_decide"] is False  # type: ignore[index]
            assert doc_dec_card["choices"] == []  # type: ignore[index]
            assert "note" not in doc_dec_card  # type: ignore[operator]

            # Verify change_review_view has exact same fields as review_view plus case_id.
            sample_case = ChangeCaseRecord(
                team_id=config.manager.team_id,
                request_id="req_work_1",
                record_kind=ChangeRecordKind.OBJECTIVE,
                record_key="obj_launch_q1",
                case_id="case_doc_1",
                shown_position=1,
                person_id="user_alpha",
                state=CaseState.ASKED,
                opened_at_utc="2026-12-25T13:00:00Z",
                updated_at_utc="2026-12-25T13:00:00Z",
                version_shown="v1",
                planned_fields=("title",),
                planned_digest="a" * 64,
                record_label="Q1 Service Launch",
                brief_json="{}",
                review_request_id="change_req_doc_1",
                question="Keep current title or use planned change?",
                task_id="task_alpha_1",
                requester_agent_id="agent_architect",
                requester_agent_type="TeamArchitect",
            )
            cr_view = real_inbox.change_review_view(sample_case, viewer_id="user_alpha")
            assert set(cr_view.keys()) == set(doc_req_card.keys()) | {"case_id"}  # type: ignore[union-attr]

            # Verify exact model fields and valid enum states on documented tasks and objectives.
            doc_task = rest_examples["GET /api/workspace/tasks"]["tasks"][0]  # type: ignore[index]
            assert set(doc_task.keys()) == set(WebTaskV1.model_fields.keys())
            assert doc_task["state"] == real_rest["GET /api/workspace/tasks"]["tasks"][0]["state"]  # type: ignore[index]
            assert doc_task["state"] in {s.value for s in ProgressState}
            doc_sse_task = sse_examples["task.updated (active)"][2]["data"]["tasks"][0]  # type: ignore[index]
            assert set(doc_sse_task.keys()) == set(WebTaskV1.model_fields.keys())
            assert doc_sse_task["state"] in {s.value for s in ProgressState}
            doc_obj = rest_examples["GET /api/workspace/objectives"]["objectives"][0]  # type: ignore[index]
            assert set(doc_obj.keys()) == set(WebObjectiveV1.model_fields.keys())
            assert doc_obj["status"] == real_rest["GET /api/workspace/objectives"]["objectives"][0]["status"]  # type: ignore[index]
            assert doc_obj["status"] in {s.value for s in ObjectiveStatus}
    finally:
        await website.workspace_api.broker.close()
        real_inbox.close()
        access_service.cedar.close()


@pytest.mark.asyncio
async def test_workspace_chat_recipient_lead_validation_and_wrong_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1 / C01: wrong recipient values (including null, file part, duplicates) fail with 400 before storage."""

    from aiohttp import FormData
    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        bearer_a = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}

        # Use "pending_session" so _StatefulFakeGateway.waiting_question_id_for_session returns waiting_question.
        session_key = "pending_session"
        store.create_session(
            session_key=session_key,
            conversation_id="conv_pending_val",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="user_alpha",
            chat_id=WEB_CHAT_CHAT_ID,
            owner_canonical_user_id="user_alpha",
        )
        gateway.waiting_question = "q_wait_validation"  # type: ignore[attr-defined]

        # Every wrong JSON value (including explicit null) is refused with 400 before storage.
        bad_json_values: list[object] = [
            None,
            "",
            "   ",
            "worker",
            "LEAD",
            " lead ",
            "lead\n",
            123,
            True,
            ["lead"],
            {"role": "lead"},
        ]
        for index, bad_value in enumerate(bad_json_values):
            req_id = f"req-bad-json-{index}"
            resp = await client.post(
                "/api/workspace/chat",
                headers=headers_a,
                json={
                    "session_key": session_key,
                    "client_request_id": req_id,
                    "message": "For proposal p1, choose opt_a",
                    "recipient": bad_value,
                },
            )
            assert resp.status == 400, f"expected 400 for recipient={bad_value!r}"
            body = await resp.json()
            assert body["status"] == "error"
            assert body["code"] == "bad_request"
            assert body["message"] == "recipient must be 'lead' when provided."
            assert (
                website.application.transcripts.get_exchange(  # type: ignore[attr-defined]
                    owner_canonical_user_id="user_alpha",
                    session_key=session_key,
                    client_request_id=req_id,
                )
                is None
            )

        # Multipart file part named "recipient" (text/plain so attachment validation would accept it)
        # -> 400 before storage.
        form_blob = FormData(default_to_multipart=True)
        form_blob.add_field("session_key", session_key)
        form_blob.add_field("client_request_id", "req-bad-mp-blob")
        form_blob.add_field("message", "For proposal p1, choose opt_a")
        form_blob.add_field(
            "recipient",
            b"lead",
            filename="recipient.txt",
            content_type="text/plain",
        )
        resp_blob = await client.post(
            "/api/workspace/chat", headers=headers_a, data=form_blob
        )
        assert resp_blob.status == 400
        body_blob = await resp_blob.json()
        assert body_blob["status"] == "error"
        assert body_blob["code"] == "bad_request"
        assert body_blob["message"] == "recipient must be a text field with value 'lead'."
        assert (
            website.application.transcripts.get_exchange(  # type: ignore[attr-defined]
                owner_canonical_user_id="user_alpha",
                session_key=session_key,
                client_request_id="req-bad-mp-blob",
            )
            is None
        )

        # Duplicate multipart "recipient" parts (invalid+lead and lead+lead) -> 400 before storage.
        for req_id, values in (
            ("req-bad-mp-dup-mixed", ("worker", "lead")),
            ("req-bad-mp-dup-same", ("lead", "lead")),
        ):
            form_dup = FormData(default_to_multipart=True)
            form_dup.add_field("session_key", session_key)
            form_dup.add_field("client_request_id", req_id)
            form_dup.add_field("message", "Choice")
            for val in values:
                form_dup.add_field("recipient", val)
            resp_dup = await client.post(
                "/api/workspace/chat", headers=headers_a, data=form_dup
            )
            assert resp_dup.status == 400
            body_dup = await resp_dup.json()
            assert body_dup["status"] == "error"
            assert body_dup["code"] == "bad_request"
            assert body_dup["message"] == "recipient must be specified at most once."
            assert (
                website.application.transcripts.get_exchange(  # type: ignore[attr-defined]
                    owner_canonical_user_id="user_alpha",
                    session_key=session_key,
                    client_request_id=req_id,
                )
                is None
            )

        # Wrong multipart recipient with a real file attachment -> 400, zero stored attachments.
        instance_root = Path(h["config"].instance_root)  # type: ignore[attr-defined]
        files_before = (
            sorted(instance_root.rglob("*")) if instance_root.exists() else []
        )
        form_file = FormData(default_to_multipart=True)
        form_file.add_field("session_key", session_key)
        form_file.add_field("client_request_id", "req-bad-mp-with-file")
        form_file.add_field("message", "Choice with file")
        form_file.add_field("recipient", "worker")
        form_file.add_field(
            "file",
            b"must-not-be-stored",
            filename="secret.txt",
            content_type="text/plain",
        )
        resp_file = await client.post(
            "/api/workspace/chat", headers=headers_a, data=form_file
        )
        assert resp_file.status == 400
        body_file = await resp_file.json()
        assert body_file["status"] == "error"
        assert body_file["code"] == "bad_request"
        assert body_file["message"] == "recipient must be 'lead' when provided."
        assert (
            website.application.transcripts.get_exchange(  # type: ignore[attr-defined]
                owner_canonical_user_id="user_alpha",
                session_key=session_key,
                client_request_id="req-bad-mp-with-file",
            )
            is None
        )
        files_after = (
            sorted(instance_root.rglob("*")) if instance_root.exists() else []
        )
        assert files_after == files_before

        # Nothing reached the lead or answered the waiting question.
        assert gateway.sent_user_messages == []  # type: ignore[attr-defined]
        assert gateway.replies_to_pending == []  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_workspace_chat_recipient_lead_real_gateway_questions_ordering_parallel_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1 / A3: real UserGateway + SQLite proof of recipient='lead' across worker/lead questions,
    question arrival/shown/close ordering, duplicate/concurrent client_request_id, and parallel_thread off/on."""

    from aiohttp.test_utils import TestClient, TestServer

    from assistant_gateway.application.pending_questions import (
        NO_LONGER_WAITING_TEXT,
        QUESTION_WAITING_INTRO_TEXT,
    )
    from assistant_gateway.gateway import UserGateway
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
    from custom_messages.enums import MessageMetaType, RequesterType
    from runtime_settings.instance_config import GatewayInstanceConfig
    from tests.broker_access_support import bind_gateway_test_signer
    from tests.protocol1_work_support import (
        CapturedProtocol1Frame,
        attach_gateway_protocol1_work,
    )
    from tests.test_gateway_website_app import InternalWebsiteInteractiveApp

    config = GatewayInstanceConfig.create(
        instance_name="ws_recipient_real",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
        manager_agent_id="manager_1234",
    )
    config.delivery.quiet_hours.enabled = False
    config.interactive_apps.internal_website.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.workspace_api.enabled = True
    config.save()

    class _LeadTransport:
        connected = True

        def __init__(self) -> None:
            self.gateway: UserGateway | None = None
            self.task_requests: list[dict[str, object]] = []
            self.task_answers: list[dict[str, object]] = []
            self.steer_commands: list[dict[str, object]] = []
            self.on_task_request_publish: object = None

        async def on_protocol1_publish(self, captured: CapturedProtocol1Frame) -> None:
            assert self.gateway is not None
            if captured.kind == "task.request":
                body = dict(captured.body)
                self.task_requests.append(body)
                if callable(self.on_task_request_publish):
                    hook = self.on_task_request_publish
                    self.on_task_request_publish = None
                    await hook(body)
                task_id = str(body["task_id"])
                work = dict(body.get("work") or {})
                corr_id = next(
                    (
                        wait_corr
                        for (wait_corr, wait_task_id) in self.gateway._manager_client._response_queues
                        if wait_task_id == task_id
                    ),
                    None,
                )
                assert corr_id is not None
                await self.gateway._manager_client.handle_response(
                    MessageEnvelope(
                        msg_content=Task(
                            task_id=task_id,
                            task_type=MessageMetaType.RESPONSE,
                            problem_statement=str(body.get("instructions") or ""),
                            answer=TaskAnswer(
                                answer=f"Lead received: {body.get('instructions')}",
                                summary="",
                            ),
                        ),
                        msg_header=MessageHeader(from_agent_id="manager_1234"),
                        msg_meta=MessageMeta(
                            msg_correlation_id=corr_id,
                            conversation_id=work.get("conversation_id"),
                            requester_type=RequesterType.USER_REQUESTER,
                        ),
                    )
                )
            elif captured.kind == "task.answer":
                body = dict(captured.body)
                self.task_answers.append(body)
                question_id = str(body["question_id"])
                task_id = str(body["task_id"])
                pending = self.gateway.state_store.get_pending_query(question_id)
                assert pending is not None
                await self.gateway._manager_client.handle_response(
                    MessageEnvelope(
                        msg_content=Task(
                            task_id=task_id,
                            task_type=MessageMetaType.RESPONSE,
                            problem_statement="Answered question",
                            answer=TaskAnswer(
                                answer=f"Question {question_id} answered: {body.get('text')}",
                                summary="",
                            ),
                        ),
                        msg_header=MessageHeader(from_agent_id="manager_1234"),
                        msg_meta=MessageMeta(
                            msg_correlation_id=pending.correlation_id,
                            conversation_id=pending.conversation_id,
                            requester_type=RequesterType.USER_REQUESTER,
                        ),
                    )
                )

        async def command(
            self,
            kind: str,
            body: dict[str, object],
            *,
            person_ref: str,
            request_id: str,
            timeout: object = None,
            attempts: int | None = None,
        ) -> dict[str, object]:
            del person_ref, request_id, timeout, attempts
            if kind == "tasks.probe":
                return {
                    "outcome": "ok",
                    "task_id": str(body.get("task_id") or ""),
                    "known": True,
                }
            if kind == "tasks.steer":
                self.steer_commands.append(dict(body))
                return {
                    "outcome": "ok",
                    "state": "accepted",
                    "steer_id": str(body.get("steer_id") or ""),
                    "task_id": str(body.get("task_id") or ""),
                }
            return {"outcome": "ok"}

    lead = _LeadTransport()
    store = GatewayStateStore(str(tmp_path / "real_state.db"))
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=store,
        team_services=lead,
    )
    bind_gateway_test_signer(gateway)
    gateway._manager_client.set_runtime(lead)
    lead.gateway = gateway
    p1 = attach_gateway_protocol1_work(gateway, on_publish=lead.on_protocol1_publish)
    gateway._clarification_core._is_agent_live = lambda _agent_id: True  # type: ignore[attr-defined]

    owner_id = config.user.canonical_user_id
    token_result = gateway._identity_service.issue_web_token(
        canonical_user_id=owner_id,
        label="Workspace Display",
    )
    assert token_result is not None
    website = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    def _add_waiting_question(
        *,
        session_key: str,
        conversation_id: str,
        corr_id: str,
        parent_task_id: str,
        query_id: str,
        question_text: str,
        asking_agent_id: str,
        asking_agent_role: str,
        mark_shown: bool = True,
    ) -> None:
        store.record_request(
            correlation_id=corr_id,
            session_key=session_key,
            request_kind="interactive",
            request_text="Background work",
            conversation_id=conversation_id,
            followup_to_task_id=None,
            status="timed_out",
        )
        query = TaskQuery(
            task_query_id=query_id,
            parent_task_id=parent_task_id,
            query_type=MessageMetaType.REQUEST,
            message=question_text,
        )
        store.add_pending_query(
            session_key=session_key,
            correlation_id=corr_id,
            task_query_id=query_id,
            parent_task_id=parent_task_id,
            conversation_id=conversation_id,
            query_text=question_text,
            query_payload_json=query.model_dump_json(),
            asking_agent_id=asking_agent_id,
            asking_agent_role=asking_agent_role,
        )
        if mark_shown:
            store.mark_pending_query_shown(query_id)

    try:
        async with TestClient(TestServer(website.build_app())) as client:
            auth = await client.post(
                "/api/workspace/auth",
                json={"token": token_result.raw_token},
            )
            assert auth.status == 200
            bearer = (await auth.json())["access_token"]
            headers = {"Authorization": f"Bearer {bearer}"}

            created = await client.post("/api/workspace/sessions", headers=headers)
            assert created.status == 201
            session_info = (await created.json())["session"]
            session_key = session_info["session_key"]
            conversation_id = session_info["conversation_id"]
            assert p1.delivery_refs.ref(session_key)

            # 1a. Non-lead worker question row waiting: recipient="lead" goes straight to lead
            #     and leaves the worker's pending query row open and untouched.
            _add_waiting_question(
                session_key=session_key,
                conversation_id=conversation_id,
                corr_id="corr_nonlead_worker",
                parent_task_id="task_nonlead_worker",
                query_id="q_nonlead_worker",
                question_text="Worker asks: which schema?",
                asking_agent_id="worker_research",
                asking_agent_role="worker",
            )
            to_lead_nonlead = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-nonlead-worker",
                    "message": "Proposal choice while non-lead row waits",
                    "recipient": "lead",
                },
            )
            assert to_lead_nonlead.status == 200
            assert len(lead.task_requests) == 1
            assert lead.task_answers == []
            nonlead_q = store.get_pending_query("q_nonlead_worker")
            assert nonlead_q is not None and nonlead_q.status == "open"
            store.close_open_pending_queries_for_task(
                correlation_id="corr_nonlead_worker",
                parent_task_id="task_nonlead_worker",
                status="task_ended",
            )

            # 1b. Another task's waiting question in the thread: recipient="lead" goes to lead and
            #     leaves the question open; later message without recipient answers it via task.answer.
            _add_waiting_question(
                session_key=session_key,
                conversation_id=conversation_id,
                corr_id="corr_worker_1",
                parent_task_id="task_worker_1",
                query_id="q_worker_1",
                question_text="Background task asks: which bucket?",
                asking_agent_id="manager_1234",
                asking_agent_role="lead",
            )
            to_lead = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-worker-q",
                    "message": 'For proposal p1 ("Rollout"), I choose: "Canary" (opt_canary)',
                    "recipient": "lead",
                },
            )
            assert to_lead.status == 200
            assert len(lead.task_requests) == 2
            # New Web Chat sessions start with Run concurrently (parallel_thread) ON.
            assert lead.task_requests[-1]["work"]["parallel_thread"] is True  # type: ignore[index]
            assert lead.task_answers == []
            worker_q = store.get_pending_query("q_worker_1")
            assert worker_q is not None and worker_q.status == "open"

            # Same client_request_id replayed sequentially while question still waits -> idempotent!
            replay = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-worker-q",
                    "message": 'For proposal p1 ("Rollout"), I choose: "Canary" (opt_canary)',
                    "recipient": "lead",
                },
            )
            assert replay.status == 200
            assert len(lead.task_requests) == 2
            assert lead.task_answers == []
            assert store.get_pending_query("q_worker_1").status == "open"  # type: ignore[union-attr]

            # Concurrent duplicate client_request_id while question waits -> single delivery, never answers question!
            c1, c2 = await asyncio.gather(
                client.post(
                    "/api/workspace/chat",
                    headers=headers,
                    json={
                        "session_key": session_key,
                        "client_request_id": "req-lead-concurrent-dup",
                        "message": "Concurrent proposal choice",
                        "recipient": "lead",
                    },
                ),
                client.post(
                    "/api/workspace/chat",
                    headers=headers,
                    json={
                        "session_key": session_key,
                        "client_request_id": "req-lead-concurrent-dup",
                        "message": "Concurrent proposal choice",
                        "recipient": "lead",
                    },
                ),
            )
            assert c1.status == 200 and c2.status == 200
            assert len(lead.task_requests) == 3
            assert lead.task_answers == []
            assert store.get_pending_query("q_worker_1").status == "open"  # type: ignore[union-attr]

            # Subsequent message WITHOUT recipient answers the waiting question!
            answer_worker = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-answer-worker-q",
                    "message": "Use the reports bucket.",
                },
            )
            assert answer_worker.status == 200
            assert len(lead.task_answers) == 1
            assert lead.task_answers[0]["question_id"] == "q_worker_1"
            assert store.get_pending_query("q_worker_1").status == "answered"  # type: ignore[union-attr]

            # 2. Lead-asked waiting question (asking_agent_role="lead"): recipient="lead" STILL goes
            #    as an ordinary message and leaves the lead's waiting question open; later message answers it.
            _add_waiting_question(
                session_key=session_key,
                conversation_id=conversation_id,
                corr_id="corr_lead_q",
                parent_task_id="task_lead_q",
                query_id="q_lead_1",
                question_text="Lead asks: which region?",
                asking_agent_id="manager_1234",
                asking_agent_role="lead",
            )
            to_lead_over_lead_q = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-over-lead-q",
                    "message": "For proposal p2, choose opt_b",
                    "recipient": "lead",
                },
            )
            assert to_lead_over_lead_q.status == 200
            assert len(lead.task_requests) == 4
            assert len(lead.task_answers) == 1
            assert store.get_pending_query("q_lead_1").status == "open"  # type: ignore[union-attr]

            answer_lead_q = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-answer-lead-q",
                    "message": "us-west",
                },
            )
            assert answer_lead_q.status == 200
            assert len(lead.task_answers) == 2
            assert lead.task_answers[1]["question_id"] == "q_lead_1"
            assert store.get_pending_query("q_lead_1").status == "answered"  # type: ignore[union-attr]

            # 3. A3 ordering cases:
            # 3a. Question arrived but NOT YET SHOWN (was_shown=False): recipient="lead" reaches lead
            #     directly without bouncing QUESTION_WAITING_INTRO_TEXT or marking it shown.
            _add_waiting_question(
                session_key=session_key,
                conversation_id=conversation_id,
                corr_id="corr_unshown",
                parent_task_id="task_unshown",
                query_id="q_unshown_1",
                question_text="Unshown worker question?",
                asking_agent_id="worker_unshown",
                asking_agent_role="worker",
                mark_shown=False,
            )
            unshown_resp = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-unshown",
                    "message": "Choice while unshown waits",
                    "recipient": "lead",
                },
            )
            assert unshown_resp.status == 200
            unshown_body = await unshown_resp.json()
            assert all(
                QUESTION_WAITING_INTRO_TEXT not in m["content"]
                for m in unshown_body["messages"]
            )
            assert len(lead.task_requests) == 5
            assert len(lead.task_answers) == 2
            q_unshown_row = store.get_pending_query("q_unshown_1")
            assert q_unshown_row is not None
            assert q_unshown_row.status == "open" and q_unshown_row.was_shown is False

            # 3b. Question arrives WHILE send_user_message is in flight: message reaches lead and
            #     newly arrived question stays open.
            async def _arrive_in_flight(_body: dict[str, object]) -> None:
                _add_waiting_question(
                    session_key=session_key,
                    conversation_id=conversation_id,
                    corr_id="corr_inflight",
                    parent_task_id="task_inflight",
                    query_id="q_inflight_1",
                    question_text="Arrived mid-flight?",
                    asking_agent_id="worker_inflight",
                    asking_agent_role="worker",
                )

            lead.on_task_request_publish = _arrive_in_flight
            inflight_resp = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-inflight",
                    "message": "Choice during arrival",
                    "recipient": "lead",
                },
            )
            assert inflight_resp.status == 200
            assert len(lead.task_requests) == 6
            assert len(lead.task_answers) == 2
            assert store.get_pending_query("q_inflight_1").status == "open"  # type: ignore[union-attr]

            # 3c. Question closes right as recipient="lead" is sent: reaches lead cleanly, never
            #     returns NO_LONGER_WAITING_TEXT.
            store.close_open_pending_queries_for_task(
                correlation_id="corr_unshown",
                parent_task_id="task_unshown",
                status="task_ended",
            )
            store.close_open_pending_queries_for_task(
                correlation_id="corr_inflight",
                parent_task_id="task_inflight",
                status="task_ended",
            )
            closed_resp = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-after-close",
                    "message": "Choice as question closed",
                    "recipient": "lead",
                },
            )
            assert closed_resp.status == 200
            closed_body = await closed_resp.json()
            assert all(
                NO_LONGER_WAITING_TEXT not in m["content"]
                for m in closed_body["messages"]
            )
            assert len(lead.task_requests) == 7
            assert len(lead.task_answers) == 2

            # 4. Run concurrently (parallel_thread) OFF (False) and ON (True), both idle and busy:
            # 4a. Toggle parallel_thread=False via workspace PATCH endpoint and send with question waiting.
            patch_off = await client.patch(
                f"/api/workspace/sessions/{session_key}",
                headers=headers,
                json={"parallel_thread": False, "conversation_id": conversation_id},
            )
            assert patch_off.status == 200
            _add_waiting_question(
                session_key=session_key,
                conversation_id=conversation_id,
                corr_id="corr_par_off",
                parent_task_id="task_par_off",
                query_id="q_par_off",
                question_text="Worker asks while parallel is off?",
                asking_agent_id="worker_par",
                asking_agent_role="worker",
            )
            par_off_resp = await client.post(
                "/api/workspace/chat",
                headers=headers,
                json={
                    "session_key": session_key,
                    "client_request_id": "req-lead-parallel-off",
                    "message": "Proposal choice with parallel off",
                    "recipient": "lead",
                },
            )
            assert par_off_resp.status == 200
            assert len(lead.task_requests) == 8
            assert bool(lead.task_requests[-1]["work"].get("parallel_thread", False)) is False  # type: ignore[index, union-attr]
            assert store.get_pending_query("q_par_off").status == "open"  # type: ignore[union-attr]

            # 4b. Active running request in the thread (both parallel_thread=False on session_key
            #     and parallel_thread=True on a second thread) with a waiting question -> sends
            #     tasks.steer to lead, NOT task.answer; waiting question stays open!
            created_par = await client.post("/api/workspace/sessions", headers=headers)
            assert created_par.status == 201
            session_par_info = (await created_par.json())["session"]
            session_par_key = session_par_info["session_key"]
            conv_par_id = session_par_info["conversation_id"]
            assert session_par_info["parallel_thread"] is True
            _add_waiting_question(
                session_key=session_par_key,
                conversation_id=conv_par_id,
                corr_id="corr_par_on_busy_q",
                parent_task_id="task_par_on_busy_q",
                query_id="q_par_on_busy",
                question_text="Worker asks while parallel is on and busy?",
                asking_agent_id="worker_par_on",
                asking_agent_role="worker",
            )
            for idx, (s_key, c_id, run_corr, run_task, q_id) in enumerate(
                (
                    (session_key, conversation_id, "corr_running_off", "root_running_off", "q_par_off"),
                    (session_par_key, conv_par_id, "corr_running_on", "root_running_on", "q_par_on_busy"),
                )
            ):
                store.record_request(
                    correlation_id=run_corr,
                    session_key=s_key,
                    request_kind="interactive",
                    request_text="Ongoing root task",
                    conversation_id=c_id,
                    followup_to_task_id=None,
                    status="pending",
                    active_task_id=run_task,
                    run_state="running",
                )
                steer_resp = await client.post(
                    "/api/workspace/chat",
                    headers=headers,
                    json={
                        "session_key": s_key,
                        "client_request_id": f"req-lead-busy-{idx}",
                        "message": f"Proposal choice while busy #{idx}",
                        "recipient": "lead",
                    },
                )
                assert steer_resp.status == 200
                assert store.get_pending_query(q_id).status == "open"  # type: ignore[union-attr]
            assert len(lead.steer_commands) == 2
            assert [cmd["task_id"] for cmd in lead.steer_commands] == [
                "root_running_off",
                "root_running_on",
            ]
            assert len(lead.task_answers) == 2
    finally:
        await website.workspace_api.broker.close()


@pytest.mark.asyncio
async def test_workspace_chat_recipient_lead_attachments_referenced_conversations_and_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1 / A4: recipient='lead' forwards attachments + referenced_conversation_ids while question waits,
    grants no new authority (auth, owner, channel, slash commands, archived/saved Ask, access inbox),
    and leaves browser /api/web-chat/chat untouched."""

    from aiohttp import FormData
    from aiohttp.test_utils import TestClient, TestServer

    h = _build_workspace_http_harness(tmp_path, monkeypatch, workspace_api_enabled=True)
    website = h["website"]
    gateway = h["gateway"]
    store: GatewayStateStore = h["store"]  # type: ignore[assignment]
    tok_alpha = h["tok_alpha"]
    tok_beta = h["tok_beta"]

    async with TestClient(TestServer(website.build_app())) as client:  # type: ignore[attr-defined]
        auth_a = await (
            await client.post(
                "/api/workspace/auth",
                json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
            )
        ).json()
        bearer_a = auth_a["access_token"]
        bearer_b = (
            await (
                await client.post(
                    "/api/workspace/auth",
                    json={"token": tok_beta.raw_token},  # type: ignore[attr-defined]
                )
            ).json()
        )["access_token"]
        headers_a = {"Authorization": f"Bearer {bearer_a}"}
        headers_b = {"Authorization": f"Bearer {bearer_b}"}

        # Create two threads for Alpha: "pending_session" (so fake waiting_question_id is active)
        # and a second thread to reference via referenced_conversation_ids.
        session_key = "pending_session"
        store.create_session(
            session_key=session_key,
            conversation_id="conv_pending_auth",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="user_alpha",
            chat_id=WEB_CHAT_CHAT_ID,
            owner_canonical_user_id="user_alpha",
        )

        s2_resp = await client.post("/api/workspace/sessions", headers=headers_a)
        assert s2_resp.status == 201
        session_2 = (await s2_resp.json())["session"]
        ref_conv_id = session_2["conversation_id"]

        # Seed a waiting question AND a waiting Access Inbox request.
        gateway.waiting_question = "q_wait_auth"  # type: ignore[attr-defined]
        inbox_req = gateway.access_inbox.requests["req_alpha_1"]  # type: ignore[attr-defined]
        assert inbox_req["status"] == "waiting"

        # 1. Multipart attachment + referenced_conversation_ids with recipient="lead" while question waits.
        form = FormData()
        form.add_field("session_key", session_key)
        form.add_field("client_request_id", "req-lead-mp-ref")
        form.add_field("message", "Proposal choice with context")
        form.add_field("recipient", "lead")
        form.add_field("referenced_conversation_ids", json.dumps([ref_conv_id]))
        form.add_field(
            "file",
            b"proposal supporting notes",
            filename="notes.txt",
            content_type="text/plain",
        )
        mp_resp = await client.post(
            "/api/workspace/chat", headers=headers_a, data=form
        )
        assert mp_resp.status == 200
        mp_body = await mp_resp.json()
        assert mp_body["referenced_conversations_sent"] is True
        assert len(gateway.sent_user_messages) == 1  # type: ignore[attr-defined]
        sent = gateway.sent_user_messages[0]  # type: ignore[attr-defined]
        assert len(sent["attachments"]) == 1
        assert [ref.conversation_id for ref in sent["referenced_conversations"]] == [
            ref_conv_id
        ]
        assert gateway.replies_to_pending == []  # type: ignore[attr-defined]
        # Sending recipient="lead" never decides an open Access Inbox request.
        assert gateway.access_inbox.requests["req_alpha_1"]["status"] == "waiting"  # type: ignore[attr-defined]

        # 2. A4: Unauthenticated caller gets 401.
        unauth = await client.post(
            "/api/workspace/chat",
            json={
                "session_key": session_key,
                "client_request_id": "req-unauth",
                "message": "Hi",
                "recipient": "lead",
            },
        )
        assert unauth.status == 401
        assert (await unauth.json())["code"] == "unauthorized"

        # 3. A4: Foreign user gets 404.
        foreign = await client.post(
            "/api/workspace/chat",
            headers=headers_b,
            json={
                "session_key": session_key,
                "client_request_id": "req-foreign",
                "message": "Steal thread",
                "recipient": "lead",
            },
        )
        assert foreign.status == 404
        assert (await foreign.json())["code"] == "not_found"

        # 4. A4: Non-Web-Chat (Telegram) session gets 404.
        store.create_session(
            session_key="tg_session_alpha",
            conversation_id="conv_tg_alpha",
            manager_agent_id="manager_1",
            channel_name="telegram",
            user_id="user_alpha",
            chat_id="12345",
            owner_canonical_user_id="user_alpha",
        )
        tg_resp = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": "tg_session_alpha",
                "client_request_id": "req-tg",
                "message": "Cross channel",
                "recipient": "lead",
            },
        )
        assert tg_resp.status == 404
        assert (await tg_resp.json())["code"] == "not_found"

        # 5. A4: Privileged slash commands still refused with 403.
        for idx, cmd in enumerate(("/user token", "/access", "/auth")):
            cmd_resp = await client.post(
                "/api/workspace/chat",
                headers=headers_a,
                json={
                    "session_key": session_key,
                    "client_request_id": f"req-priv-{idx}",
                    "message": cmd,
                    "recipient": "lead",
                },
            )
            assert cmd_resp.status == 403
            assert (await cmd_resp.json())["code"] == "forbidden"

        # 6. A4: Saved Ask thread refused with 409 thread_saved.
        store.create_session(
            session_key="saved_ask_alpha",
            conversation_id="conv_saved_ask_alpha",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="user_alpha",
            chat_id=WEB_CHAT_CHAT_ID,
            owner_canonical_user_id="user_alpha",
        )
        store.lock_saved_ask_session(
            "saved_ask_alpha",
            saved_knowledge_page="personal/ask-notes",
            expected_last_session_sequence=0,
        )
        saved_resp = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": "saved_ask_alpha",
                "client_request_id": "req-saved-ask",
                "message": "Try saved ask",
                "recipient": "lead",
            },
        )
        assert saved_resp.status == 409
        assert (await saved_resp.json())["code"] == "thread_saved"

        # 7. Non-goal 2: Browser /api/web-chat/chat ignores recipient (allow_recipient_lead=False)
        #    and keeps answering the waiting question on pending_session as before.
        browser_auth = await client.post(
            "/api/web-chat/auth",
            json={"token": tok_alpha.raw_token},  # type: ignore[attr-defined]
        )
        assert browser_auth.status == 200
        cookie = browser_auth.cookies["ua_web_chat_session"].value
        browser_resp = await client.post(
            "/api/web-chat/chat",
            headers={"Cookie": f"ua_web_chat_session={cookie}"},
            json={
                "session_key": session_key,
                "client_request_id": "req-browser-unchanged",
                "message": "Browser answer",
                "recipient": "lead",
            },
        )
        assert browser_resp.status == 200
        assert len(gateway.replies_to_pending) == 1  # type: ignore[attr-defined]

        # 8. A4: Archived thread refused with 409 thread_archived.
        arch_resp = await client.post(
            f"/api/workspace/sessions/{session_key}/archive",
            headers=headers_a,
        )
        assert arch_resp.status == 200
        archived_chat = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": session_key,
                "client_request_id": "req-archived-lead",
                "message": "Try archived",
                "recipient": "lead",
            },
        )
        assert archived_chat.status == 409
        assert (await archived_chat.json())["code"] == "thread_archived"

        # 9. A4: Revoked bearer token gets 401.
        logout = await client.post("/api/workspace/logout", headers=headers_a)
        assert logout.status == 200
        after_logout = await client.post(
            "/api/workspace/chat",
            headers=headers_a,
            json={
                "session_key": session_2["session_key"],
                "client_request_id": "req-revoked",
                "message": "After logout",
                "recipient": "lead",
            },
        )
        assert after_logout.status == 401
        assert (await after_logout.json())["code"] == "unauthorized"
