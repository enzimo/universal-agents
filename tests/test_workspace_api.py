"""Unit and integration tests for the external /api/workspace/* API."""

from __future__ import annotations

from datetime import datetime, timedelta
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
