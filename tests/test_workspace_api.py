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

    async def slow_objectives(_ctx: object) -> object:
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

    async def _objectives(ctx: object) -> object:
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
        # durable thread.message resumes cleanly via ?after= without loss, followed by ONE
        # atomic resync frame carrying all current domains + stale_domains (C13).
        _append_msg("ev_a3", "website:web-chat:alpha", "After Restart Alpha 3")
        broker_holder["broker"] = _new_broker()
        new_stream_id = broker_holder["broker"].stream_for("user_alpha").stream_id
        stream3 = await client.get(
            "/api/workspace/events/stream",
            headers=headers_a,
            params={"after": resume_id},
        )
        ev_id, ev_type, ev_payload = await _read_sse_event(stream3)
        assert ev_type == "thread.message"
        assert ev_payload["data"]["content"] == "After Restart Alpha 3"  # type: ignore[index]
        assert ev_payload["stream_id"] == new_stream_id

        resync_id, resync_type, resync_payload = await _read_sse_event(stream3)
        assert resync_type == "resync"
        assert resync_id == resync_payload["cursor"]
        assert resync_payload["stream_id"] == new_stream_id
        assert resync_payload["data"]["stale_domains"] == []  # type: ignore[index]
        assert len(resync_payload["data"]["objectives"]) == 1  # type: ignore[index]
        assert "agent_worker" in resync_payload["data"]["tasks_by_agent"]  # type: ignore[index]

        # Reconnecting with the resync frame's ID produces no duplicate resync or message frames.
        stream3_resume = await client.get(
            "/api/workspace/events/stream",
            headers={**headers_a, "Last-Event-ID": str(resync_id)},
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

        # Revoking Alpha's bearer session closes stream3 with event: unauthorized.
        session_store.revoke(tok_alpha)
        broker_holder["broker"].notify("user_alpha")
        while True:
            _u_id, u_type, _u_payload = await _read_sse_event(stream3)
            if u_type == "unauthorized":
                break
        stream3.close()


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

    async def blocking_objectives(_ctx: object) -> object:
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

    # C14: notify(DOMAIN_OBJECTIVES) arriving while objectives probe is in flight is NOT lost.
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
    assert obj_calls == 1
    # Next refresh immediately re-probes objectives without advancing clock!
    await broker.refresh_owner("user_alpha", force_all=False, baseline_only=False)
    assert obj_calls == 2

