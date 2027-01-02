"""Regression tests for website_handlers/{access,access_inbox,access_map,accounts,configuration}."""

from __future__ import annotations

import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.account_overview import (
    AccountsPage,
    AccountsRefused,
    AccountStatus,
    ServiceAccounts,
)
from assistant_gateway.file_sharing import FileSharingRefused
from assistant_gateway.gateway import UserGateway
from assistant_gateway.interactive_apps.website_handlers import access as access_module
from assistant_gateway.runtime_ports import SystemGatewayIdentitySecrets
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.access_v2 import AccountSharing
from tests.test_gateway_website_app import (
    InternalWebsiteInteractiveApp,
    _FakeGateway,
    _UserTokenFakeGateway,
    _UserTokenStatefulFakeGateway,
    _config,
    _enable_web_chat,
    _sign_in_full,
)


class _RecordingAccessInbox:
    """Minimal fake AccessInboxApplication that records calls without requiring Cedar."""

    def __init__(self, *, active_members: set[str] | None = None, auth_enabled: bool = True) -> None:
        self.active_members = active_members if active_members is not None else {"user_alpha"}
        self.auth_enabled = auth_enabled
        self.decide_calls: list[dict[str, Any]] = []
        self.share_calls: list[dict[str, Any]] = []
        self.block_calls: list[dict[str, Any]] = []
        self.data_folder_calls: list[dict[str, Any]] = []
        self.send_calls: list[dict[str, Any]] = []
        self.file_sharing = self
        self.access_map = self

    def person(self, person_id: str) -> Any:
        if person_id not in self.active_members:
            return None
        roles = ("owner",) if person_id == "user_alpha" else ("member",)
        return SimpleNamespace(person_id=person_id, roles=roles)

    def acting(self, person_id: str) -> Any:
        if not self.auth_enabled:
            raise FileSharingRefused("Access control is off.")
        person = self.person(person_id)
        if person is None:
            raise FileSharingRefused("You are not an active member of this team.")
        return person

    def team_people(self) -> list[tuple[str, str]]:
        return [("user_alpha", "Alice"), ("user_beta", "Bob")]

    def display_name(self, person_id: str) -> str:
        return {"user_alpha": "Alice", "user_beta": "Bob"}.get(person_id, person_id)

    async def inbox(self, _person_id: str, _query: Any) -> dict[str, Any]:
        return {"reviews": [], "notices": [], "notices_total": 0, "notices_all_total": 0, "unread_notices": 0}

    async def decide(
        self,
        person_id: str,
        request_id: str,
        choice: str,
        note: str = "",
        *,
        keep: bool | None = None,
        kept_item_ids: tuple[str, ...] = (),
        keep_hours: int | None = None,
        hand_on: bool | None = None,
    ) -> dict[str, Any]:
        self.decide_calls.append(
            {
                "person_id": person_id,
                "request_id": request_id,
                "choice": choice,
                "note": note,
                "keep": keep,
                "kept_item_ids": kept_item_ids,
                "keep_hours": keep_hours,
                "hand_on": hand_on,
            }
        )
        return {"request_id": request_id, "status": "granted"}

    async def view(self, _person_id: str, **_kwargs: Any) -> dict[str, Any]:
        return {"items": [], "total": 0, "offset": 0}

    async def block(self, person_id: str, block: Any) -> dict[str, Any]:
        self.block_calls.append({"person_id": person_id, "block": block})
        return {"block": {"block_id": "blk-1"}, "message": "Blocked."}

    async def add_data_folder(self, person_id: str, name: str, path: str, *, writable: bool) -> dict[str, Any]:
        self.data_folder_calls.append({"person_id": person_id, "name": name, "path": path, "writable": writable})
        return {"name": name, "message": "Added."}

    def share(self, person_id: str, path: str, recipient: str, level: str, *, hours: int | None = None) -> Any:
        self.share_calls.append(
            {"person_id": person_id, "path": path, "recipient": recipient, "level": level, "hours": hours}
        )
        return SimpleNamespace(
            grant_id="grant-1",
            subject=SimpleNamespace(id="user_beta"),
            granted_by=SimpleNamespace(id=person_id),
            target=SimpleNamespace(id=f"users/user_alpha/{path}", kind=SimpleNamespace(value="file")),
            level=SimpleNamespace(value=level),
            expires_at_utc=None,
            created_at_utc=datetime.now(timezone.utc),
        )

    def send(self, person_id: str, path: str, destination: str, *, move: bool = False) -> str:
        self.send_calls.append({"person_id": person_id, "path": path, "destination": destination, "move": move})
        return "Sent."


class _FakeAccounts:
    def page(self, *, person_id: str, roles: tuple[str, ...]) -> AccountsPage:
        del person_id
        if not roles:
            raise AccountsRefused("You are not an active member of this team.")
        return AccountsPage(
            services=(
                ServiceAccounts(
                    subject="http:exa",
                    name="Exa",
                    sharing=AccountSharing.SHARED,
                    fixed=False,
                    team_account=AccountStatus.LINKED,
                    own_account=AccountStatus.NOT_LINKED,
                    setup_command="/link http:exa",
                    signs_in=False,
                ),
            ),
            can_change="owner" in roles or "admin" in roles,
            share_command="/accounts share",
            private_command="/accounts private",
        )


# -- Access handler security tests ------------------------------------------------


@pytest.mark.asyncio
async def test_access_handlers_reject_cross_origin_and_same_site_csrf_and_validate_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.gateway.users.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = UserGateway(config, output_sink=None, state_store=store)
    user = store.create_gateway_user(
        canonical_user_id="user_enroll_csrf",
        display_name="Enroll User",
        timezone="UTC",
    )
    store.create_team_membership(
        canonical_user_id=user.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )
    raw_invite = "uainvite_csrf_test"
    store.create_web_user_invite(
        invite_hash=SystemGatewayIdentitySecrets().hash_secret(raw_invite),
        canonical_user_id=user.canonical_user_id,
        label="Browser",
        expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
        created_by_canonical_user_id=config.user.canonical_user_id,
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        # Cross-origin and same-site subdomain auth attempts are refused.
        evil_origin = {"Origin": "https://evil.example"}
        same_site = {"Sec-Fetch-Site": "same-site"}
        assert (await client.post("/api/web-chat/auth", json={"token": raw_invite}, headers=evil_origin)).status == 403
        assert (await client.post("/api/web-chat/auth", json={"token": raw_invite}, headers=same_site)).status == 403
        # Non-string token rejected with 400.
        assert (await client.post("/api/web-chat/auth", json={"token": ["list"]})).status == 400

        # Sign in cleanly with invite token.
        _resp, auth_payload, cookie_headers, csrf_headers = await _sign_in_full(client, raw_invite)
        initial_csrf = auth_payload["permission_csrf_token"]

        # Enrollment & logout reject cross-origin and same-site subdomain requests.
        assert (await client.post("/api/web-chat/enrollment-token", headers={**cookie_headers, **evil_origin})).status == 403
        assert (await client.post("/api/web-chat/enrollment-token", headers={**cookie_headers, **same_site})).status == 403
        assert (await client.post("/api/web-chat/logout", headers={**cookie_headers, **evil_origin})).status == 403
        assert (await client.post("/api/web-chat/logout", headers={**cookie_headers, **same_site})).status == 403

        # Legitimate same-origin enrollment rotates permission_csrf_token on completion.
        same_origin = {"Origin": str(client.make_url("/")).rstrip("/"), "Sec-Fetch-Site": "same-origin"}
        gen = await client.post("/api/web-chat/enrollment-token", headers={**cookie_headers, **same_origin})
        assert gen.status == 200
        assert (await client.post("/api/web-chat/enrollment-complete", headers={**cookie_headers, **evil_origin})).status == 403
        done = await client.post("/api/web-chat/enrollment-complete", headers={**cookie_headers, **same_origin})
        assert done.status == 200
        done_payload = await done.json()
        rotated_csrf = done_payload["permission_csrf_token"]
        assert rotated_csrf and rotated_csrf != initial_csrf

        # Old CSRF token must be rejected; rotated token works; Origin with path is rejected.
        stale_csrf_resp = await client.post(
            "/api/web-chat/session-context",
            headers=csrf_headers,
            json={"session_key": "website:web-chat:t1"},
        )
        assert stale_csrf_resp.status == 403

        path_origin_resp = await client.post(
            "/api/web-chat/session-context",
            headers={
                **cookie_headers,
                "Origin": f"{same_origin['Origin']}/evil",
                "Sec-Fetch-Site": "same-origin",
                "X-UA-Permission-CSRF": rotated_csrf,
            },
            json={"session_key": "website:web-chat:t1"},
        )
        assert path_origin_resp.status == 403

        bad_key_resp = await client.post(
            "/api/web-chat/session-context",
            headers={
                **cookie_headers,
                **same_origin,
                "X-UA-Permission-CSRF": rotated_csrf,
            },
            json={"session_key": {"not": "a-string"}},
        )
        assert bad_key_resp.status == 400


@pytest.mark.asyncio
async def test_access_session_table_is_bounded_and_https_base_url_sets_secure_cookie(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _enable_web_chat(config, monkeypatch)
    monkeypatch.setattr(access_module, "MAX_WEB_CHAT_SESSIONS", 3)
    app = InternalWebsiteInteractiveApp(config, gateway=_FakeGateway(), bridge=SimpleNamespace())
    app.environment = SimpleNamespace(
        **{**app.environment.__dict__, "public_origin": "", "base_url": "https://local.example"}
    )
    app.access.environment = app.environment

    async with TestClient(TestServer(app.build_app())) as client:
        tokens: list[str] = []
        for _ in range(5):
            resp = await client.post("/api/web-chat/auth", json={"token": "uaweb_test_token"})
            assert resp.status == 200
            assert any("Secure" in h for h in resp.headers.getall("Set-Cookie"))
            tokens.append(resp.cookies["ua_web_chat_session"].value)

        assert len(app.access._web_chat_sessions) == 3
        assert tokens[0] not in app.access._web_chat_sessions
        assert tokens[-1] in app.access._web_chat_sessions


# -- Configuration handler security tests -----------------------------------------


@pytest.mark.asyncio
async def test_configuration_handlers_enforce_same_origin_no_store_no_symlinks_and_0600_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
    config_path = config.save()
    original_content = config_path.read_text(encoding="utf-8")
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")

    # Plant a symlink backup pointing inside config_dir and a corrupt non-UTF-8 backup.
    secret_sibling = config_path.parent / "secret_notes.txt"
    secret_sibling.write_text(original_content, encoding="utf-8")
    symlink_backup = config_path.with_name("instance_config.yaml.bak.symlink")
    symlink_backup.symlink_to(secret_sibling)
    corrupt_backup = config_path.with_name("instance_config.yaml.bak.corrupt")
    corrupt_backup.write_bytes(b"\xff\xfe\x00invalid")

    app = InternalWebsiteInteractiveApp(config, gateway=_UserTokenFakeGateway(), bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        _, _, cookie_headers, _ = await _sign_in_full(client)

        got = await client.get("/api/config-editor/config", headers=cookie_headers)
        assert got.status == 200
        assert got.headers["Cache-Control"] == "no-store"
        assert got.headers["X-Content-Type-Options"] == "nosniff"
        got_payload = await got.json()
        # Symlink backup must NOT appear in listed backups.
        assert "instance_config.yaml.bak.symlink" not in {b["name"] for b in got_payload["backups"]}

        dl = await client.get("/api/config-editor/download", headers=cookie_headers)
        assert dl.status == 200
        assert dl.headers["Cache-Control"] == "no-store"
        assert dl.headers["X-Content-Type-Options"] == "nosniff"

        # Cross-origin and same-site subdomain mutations are refused with 403.
        for bad_headers in (
            {**cookie_headers, "Origin": "https://evil.example"},
            {**cookie_headers, "Sec-Fetch-Site": "same-site"},
        ):
            assert (
                await client.put(
                    "/api/config-editor/config",
                    headers=bad_headers,
                    json={"content": original_content, "revision": got_payload["revision"]},
                )
            ).status == 403
            assert (
                await client.post(
                    "/api/config-editor/backups/instance_config.yaml.bak.corrupt/restore",
                    headers=bad_headers,
                    json={"revision": got_payload["revision"]},
                )
            ).status == 403
            assert (
                await client.post("/api/config-editor/restart", headers=bad_headers)
            ).status == 403

        # Non-string content returns 400.
        non_str_save = await client.put(
            "/api/config-editor/config",
            headers=cookie_headers,
            json={"content": ["not-a-string"], "revision": got_payload["revision"]},
        )
        assert non_str_save.status == 400

        # Restoring a symlink backup is refused with 400 (even inside config_dir).
        sym_restore = await client.post(
            "/api/config-editor/backups/instance_config.yaml.bak.symlink/restore",
            headers=cookie_headers,
            json={"revision": got_payload["revision"]},
        )
        assert sym_restore.status == 400

        # Restoring a non-UTF-8 corrupt backup returns 400 (not 500).
        corrupt_restore = await client.post(
            "/api/config-editor/backups/instance_config.yaml.bak.corrupt/restore",
            headers=cookie_headers,
            json={"revision": got_payload["revision"]},
        )
        assert corrupt_restore.status == 400

        # Restart writes a 0600 JSON file atomically without leaving .tmp files.
        restart = await client.post("/api/config-editor/restart", headers=cookie_headers)
        assert restart.status == 200
        assert restart.headers["Cache-Control"] == "no-store"
        restart_path = Path((await restart.json())["restart_request_path"])
        assert restart_path.is_file()
        assert stat.S_IMODE(restart_path.stat().st_mode) == 0o600
        assert list(restart_path.parent.glob("*.tmp")) == []


# -- Access inbox, access map, and accounts handler tests -------------------------


@pytest.mark.asyncio
async def test_access_inbox_and_access_map_prevent_silent_lifetime_widening_crashes_and_roster_leak(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    fake_inbox = _RecordingAccessInbox(active_members={"user_alpha"}, auth_enabled=True)
    gateway.access_inbox = fake_inbox
    gateway.accounts = _FakeAccounts()
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        _, _, cookie_headers, write_headers = await _sign_in_full(client, "ua_user_token")

        # access_inbox.decide: never silently widen keep_hours/keep/hand_on or crash on kept_item_ids!
        for bad_body in (
            {"choice": "approve", "keep_hours": "24"},
            {"choice": "approve", "keep_hours": True},
            {"choice": "approve", "keep_hours": 1.5},
            {"choice": "approve", "keep_hours": 10**12},
            {"choice": "approve", "keep": "false"},
            {"choice": "approve", "hand_on": "true"},
            {"choice": "approve", "kept_item_ids": 123},
            {"choice": "approve", "kept_item_ids": "item-1"},
            {"choice": "approve", "kept_item_ids": [1, 2]},
            {"choice": "approve", "kept_item_ids": [f"i{i}" for i in range(81)]},
            {"choice": ["approve"]},
            {"choice": "approve", "note": {"k": "v"}},
        ):
            resp = await client.post(
                "/api/web-chat/access-inbox/requests/req-1/decision",
                headers=write_headers,
                json=bad_body,
            )
            assert resp.status == 400, f"expected 400 for {bad_body!r}, got {resp.status}"
        assert fake_inbox.decide_calls == []

        # Valid decision passes exact values through.
        ok_decide = await client.post(
            "/api/web-chat/access-inbox/requests/req-1/decision",
            headers=write_headers,
            json={"choice": "approve", "keep": True, "keep_hours": 24, "hand_on": False, "kept_item_ids": ["r1"]},
        )
        assert ok_decide.status == 200
        assert fake_inbox.decide_calls[-1]["keep_hours"] == 24
        assert fake_inbox.decide_calls[-1]["hand_on"] is False

        # Huge offset on access-inbox and access-map returns 400 (no SQLite/int_max_str_digits 500).
        assert (await client.get("/api/web-chat/access-inbox", headers=cookie_headers, params={"offset": "99999999999"})).status == 400
        assert (await client.get("/api/web-chat/access-map", headers=cookie_headers, params={"offset": "9" * 5000})).status == 400

        # access_map.share: string "24" must pass hours=24 (never None/permanent), invalid hours refused!
        ok_share = await client.post(
            "/api/web-chat/files/share",
            headers=write_headers,
            json={"path": "notes.txt", "person": "user_beta", "level": "read", "hours": "24"},
        )
        assert ok_share.status == 200
        assert fake_inbox.share_calls[-1]["hours"] == 24

        for bad_hours in ("soon", True, 1.5, "9" * 5000, 10**12):
            refused = await client.post(
                "/api/web-chat/files/share",
                headers=write_headers,
                json={"path": "notes.txt", "person": "user_beta", "level": "read", "hours": bad_hours},
            )
            assert refused.status == 409, f"expected 409 for share hours={bad_hours!r}"
            payload = await refused.json()
            assert payload["error"] == "Choose how long the share lasts."
        assert len(fake_inbox.share_calls) == 1

        # access_map.block: giant hours must return clean 409 without leaking Python int digit limit.
        huge_block = await client.post(
            "/api/web-chat/access-map/blocks",
            headers=write_headers,
            json={"subject_kind": "agent_type", "subject": "Lead", "tool_id": "fn:x", "reason": "r", "hours": "9" * 5000},
        )
        assert huge_block.status == 409
        assert (await huge_block.json())["error"] == "Choose how long the block lasts."

        # Non-bool writable / move rejected cleanly with 409.
        bad_folder = await client.post(
            "/api/web-chat/access-map/data-folders",
            headers=write_headers,
            json={"name": "reports", "path": "/tmp/reports", "writable": "yes"},
        )
        assert bad_folder.status == 409
        bad_send = await client.post(
            "/api/web-chat/files/send",
            headers=write_headers,
            json={"path": "notes.txt", "to": "user_beta", "move": "yes"},
        )
        assert bad_send.status == 409

        # team_people works for active member, then refuses when membership is removed or auth is off.
        people_ok = await client.get("/api/web-chat/files/people", headers=cookie_headers)
        assert people_ok.status == 200
        assert (await people_ok.json())["people"] == [{"person_id": "user_beta", "name": "Bob"}]

        fake_inbox.active_members.clear()
        people_non_member = await client.get("/api/web-chat/files/people", headers=cookie_headers)
        assert people_non_member.status == 409
        assert "people" not in await people_non_member.json()

        # Accounts tab refuses non-member with 403 no-store, allows active member/owner with 200 no-store.
        accounts_refused = await client.get("/api/web-chat/accounts", headers=cookie_headers)
        assert accounts_refused.status == 403
        assert accounts_refused.headers["Cache-Control"] == "no-store"

        fake_inbox.active_members.add("user_alpha")
        # Header-only auth must be refused (browser cookie required).
        accounts_header_refused = await client.get(
            "/api/web-chat/accounts",
            headers={"Authorization": f"Bearer {cookie_headers['Cookie'].split('=', 1)[1]}"},
        )
        assert accounts_header_refused.status == 403

        accounts_ok = await client.get("/api/web-chat/accounts", headers=cookie_headers)
        assert accounts_ok.status == 200
        assert accounts_ok.headers["Cache-Control"] == "no-store"
        accounts_payload = await accounts_ok.json()
        assert accounts_payload["can_change"] is True
        assert accounts_payload["services"][0]["subject"] == "http:exa"
