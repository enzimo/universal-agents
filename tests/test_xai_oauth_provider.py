from __future__ import annotations

import base64
import errno
import json
import os
import stat
import time
from pathlib import Path

import pytest

from custom_agents.xai_oauth_auth import (
    XAIDeviceAuthorization,
    XAIOAuthError,
    resolve_xai_oauth_credentials,
    resolve_xai_oauth_settings,
    save_xai_oauth_device_tokens,
    validate_xai_url,
    xai_oauth_status,
)
from file_locking import FileLockUnavailable


def _jwt(*, exp_offset_seconds: int = 3600) -> str:
    header = {"alg": "none", "typ": "JWT"}
    payload = {"exp": int(time.time()) + exp_offset_seconds}

    def encode(value: dict[str, object]) -> str:
        raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{encode(header)}.{encode(payload)}."


class FakeResponse:
    def __init__(self, payload: dict[str, object], *, status: int = 200) -> None:
        self.status = status
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, _: int = -1) -> bytes:
        return self._body


def _authorization(*, expires_in: int = 900) -> XAIDeviceAuthorization:
    return XAIDeviceAuthorization(
        device_code="device-secret",
        user_code="ABCD-EFGH",
        verification_uri="https://auth.x.ai/activate",
        verification_uri_complete="https://auth.x.ai/activate?user_code=ABCD-EFGH",
        expires_in=expires_in,
        interval=1,
        token_endpoint="https://auth.x.ai/oauth2/token",
        device_authorization_endpoint="https://auth.x.ai/oauth2/device/code",
        requested_at_epoch_seconds=time.time(),
    )


def test_xai_urls_are_pinned_to_https_xai_origin() -> None:
    assert validate_xai_url("https://api.x.ai/v1", field="base_url") == "https://api.x.ai/v1"
    assert validate_xai_url("https://staging.api.x.ai/v1/", field="base_url") == "https://staging.api.x.ai/v1"
    for invalid in (
        "http://api.x.ai/v1",
        "https://x.ai.attacker.example/v1",
        "https://attacker.example/v1",
        "https://user:secret@api.x.ai/v1",
    ):
        with pytest.raises(XAIOAuthError, match="xAI OAuth"):
            validate_xai_url(invalid, field="base_url")


def test_device_tokens_use_owned_store_permissions_and_opaque_expiry_metadata(tmp_path: Path) -> None:
    store_path = tmp_path / "instance" / "auth" / "xai.json"
    saved = save_xai_oauth_device_tokens(
        _authorization(),
        {
            "access_token": "opaque-access-token",
            "refresh_token": "opaque-refresh-token",
            "expires_in": 900,
            "token_type": "Bearer",
        },
        {"auth_store_path": str(store_path)},
    )

    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["provider"] == "xai-oauth"
    assert payload["auth_mode"] == "oauth_device_code"
    assert payload["tokens"]["expires_at_epoch_seconds"] > payload["tokens"]["obtained_at_epoch_seconds"]
    if os.name != "nt":
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600
        assert stat.S_IMODE(saved.parent.stat().st_mode) == 0o700


def _refuse_file_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_descriptor: int, _operation: int) -> None:
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr("file_locking.fcntl.flock", refuse)


def test_lock_failure_stops_refresh_and_status_reports_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A rotating refresh token is never spent without the store's lock."""

    store_path = save_xai_oauth_device_tokens(
        _authorization(),
        {"access_token": _jwt(exp_offset_seconds=-10), "refresh_token": "old-refresh"},
        {"auth_store_path": str(tmp_path / "auth.json")},
    )
    original = store_path.read_text(encoding="utf-8")

    def fail_refresh(*args: object, **kwargs: object) -> None:
        raise AssertionError("the refresh must not run without the store's lock")

    monkeypatch.setattr("custom_agents.xai_oauth_auth.refresh_xai_oauth_tokens", fail_refresh)
    _refuse_file_locks(monkeypatch)
    settings = {"auth_store_path": str(store_path), "refresh_skew_seconds": 120}

    with pytest.raises(XAIOAuthError) as raised:
        resolve_xai_oauth_credentials(settings)
    status = xai_oauth_status(settings)

    assert raised.value.code == "xai_oauth_auth_store_lock_unavailable"
    assert raised.value.relogin_required is False
    assert isinstance(raised.value.__cause__, FileLockUnavailable)
    assert f"{store_path}.lock" in str(raised.value)
    assert "supports file locks" in str(raised.value)
    assert status["authenticated"] is False
    assert status["error_code"] == "xai_oauth_auth_store_lock_unavailable"
    assert status["relogin_required"] is False
    assert store_path.read_text(encoding="utf-8") == original


def test_status_never_returns_bearer_material(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAI_OAUTH_ACCESS_TOKEN", "opaque-super-secret-token")

    payload = xai_oauth_status({"auth_store_path": str(tmp_path / "missing.json")})

    assert payload["authenticated"] is True
    assert "opaque-super-secret-token" not in json.dumps(payload)
    assert "api_key" not in payload


def test_xai_settings_reject_non_xai_environment_override(tmp_path: Path) -> None:
    with pytest.raises(XAIOAuthError, match="must use HTTPS on x.ai"):
        resolve_xai_oauth_settings(
            {"auth_store_path": str(tmp_path / "auth.json")},
            env={"XAI_OAUTH_BASE_URL": "https://attacker.example/v1"},
        )
