from __future__ import annotations

import base64
import errno
import json
import os
import stat
import time
from pathlib import Path

import pytest

from assistant_cli import (
    _map_container_path_to_host,
)
from custom_agents.openai_codex_auth import (
    OpenAICodexAuthError,
    import_shared_codex_auth,
    resolve_openai_codex_credentials,
)
from file_locking import FileLockUnavailable


def _jwt(*, exp_offset_seconds: int = 3600, account_id: str = "acct_123") -> str:
    header = {"alg": "none", "typ": "JWT"}
    payload = {
        "exp": int(time.time()) + exp_offset_seconds,
        "https://api.openai.com/auth": {"chatgpt_account_id": account_id},
    }

    def encode(value: dict[str, object]) -> str:
        raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{encode(header)}.{encode(payload)}."


def _codex_auth_payload(access_token: str, refresh_token: str = "refresh-token") -> str:
    return json.dumps(
        {"tokens": {"access_token": access_token, "refresh_token": refresh_token}}
    )


def test_import_shared_codex_auth_writes_owned_store_without_mutating_shared(
    tmp_path: Path,
) -> None:
    shared_home = tmp_path / "codex-home"
    shared_home.mkdir()
    source_token = _jwt()
    shared_auth = shared_home / "auth.json"
    original = _codex_auth_payload(source_token, "source-refresh")
    shared_auth.write_text(original, encoding="utf-8")

    target = import_shared_codex_auth(
        codex_home=shared_home,
        raw_settings={"auth_store_path": "auth/openai_codex_auth.json"},
        instance_root=tmp_path / "instance",
    )

    assert target == tmp_path / "instance" / "auth" / "openai_codex_auth.json"
    assert shared_auth.read_text(encoding="utf-8") == original
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["provider"] == "openai-codex"
    assert saved["tokens"]["access_token"] == source_token
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_openai_codex_command_rejects_container_path_outside_mounted_root(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="not under container data root"):
        _map_container_path_to_host(
            "/other/auth/openai_codex_auth.json",
            host_data_root=str(tmp_path / "docker-instance"),
            container_data_root="/data",
        )


def test_openai_codex_command_rejects_container_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes host data root"):
        _map_container_path_to_host(
            "/data/../outside/openai_codex_auth.json",
            host_data_root=str(tmp_path / "docker-instance"),
            container_data_root="/data",
        )


def test_shared_codex_auth_is_read_only_and_never_refreshed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shared_home = tmp_path / "codex-home"
    shared_home.mkdir()
    shared_auth = shared_home / "auth.json"
    shared_token = _jwt(exp_offset_seconds=10)
    original = _codex_auth_payload(shared_token, "source-refresh")
    shared_auth.write_text(original, encoding="utf-8")

    def fail_refresh(*args: object, **kwargs: object) -> None:
        raise AssertionError("shared Codex auth must not be refreshed")

    monkeypatch.setattr(
        "custom_agents.openai_codex_auth.refresh_openai_codex_tokens", fail_refresh
    )

    credentials = resolve_openai_codex_credentials(
        {
            "auth_store_path": str(tmp_path / "owned.json"),
            "shared_codex_home": str(shared_home),
            "refresh_skew_seconds": 120,
        }
    )

    assert credentials.source == f"shared_codex_auth:{shared_auth.resolve()}"
    assert credentials.api_key == shared_token
    assert shared_auth.read_text(encoding="utf-8") == original


def test_owned_auth_store_refreshes_expiring_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    auth_store = tmp_path / "auth.json"
    auth_store.write_text(
        _codex_auth_payload(_jwt(exp_offset_seconds=10), "old-refresh"),
        encoding="utf-8",
    )
    refreshed_token = _jwt(account_id="acct_new")

    class FakeResponse:
        status = 200

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, _: int = -1) -> bytes:
            return json.dumps(
                {"access_token": refreshed_token, "refresh_token": "new-refresh"}
            ).encode("utf-8")

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        assert timeout >= 5
        return FakeResponse()

    monkeypatch.setattr(
        "custom_agents.openai_codex_auth.urllib_request.urlopen", fake_urlopen
    )

    credentials = resolve_openai_codex_credentials(
        {"auth_store_path": str(auth_store), "refresh_skew_seconds": 120}
    )

    assert credentials.api_key == refreshed_token
    saved = json.loads(auth_store.read_text(encoding="utf-8"))
    assert saved["tokens"]["refresh_token"] == "new-refresh"


def _refuse_file_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_descriptor: int, _operation: int) -> None:
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr("file_locking.fcntl.flock", refuse)


def test_lock_failure_stops_refresh_with_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A single-use refresh token is never spent without the store's lock."""

    auth_store = tmp_path / "auth.json"
    original = _codex_auth_payload(_jwt(exp_offset_seconds=10), "old-refresh")
    auth_store.write_text(original, encoding="utf-8")

    def fail_refresh(*args: object, **kwargs: object) -> None:
        raise AssertionError("the refresh must not run without the store's lock")

    monkeypatch.setattr(
        "custom_agents.openai_codex_auth.refresh_openai_codex_tokens", fail_refresh
    )
    _refuse_file_locks(monkeypatch)

    with pytest.raises(OpenAICodexAuthError) as raised:
        resolve_openai_codex_credentials(
            {"auth_store_path": str(auth_store), "refresh_skew_seconds": 120}
        )

    assert raised.value.code == "openai_codex_auth_store_lock_unavailable"
    assert raised.value.relogin_required is False
    assert isinstance(raised.value.__cause__, FileLockUnavailable)
    assert f"{auth_store}.lock" in str(raised.value)
    assert "supports file locks" in str(raised.value)
    assert auth_store.read_text(encoding="utf-8") == original
