
import errno
import os
import stat
from pathlib import Path

import pytest

from internal_credentials import (
    InternalCredentialRequest,
    generate_internal_credentials,
    merge_env_file,
    parse_env_file,
)


def test_generate_internal_credentials_includes_owned_service_secrets() -> None:
    generated = generate_internal_credentials(
        InternalCredentialRequest(
            instance_name="My Bot",
            storage_backend="postgres",
        )
    )

    assert "NATS_USER" not in generated
    assert "NATS_PASSWORD" not in generated
    assert generated["POSTGRES_DSN"].startswith("postgresql://team_my_bot:")
    assert generated["ACTIVITY_COLLECTOR_USER_TOKEN"].startswith("acu_")
    assert generated["ACTIVITY_COLLECTOR_ADMIN_TOKEN"].startswith("aca_")
    assert generated["ACTIVITY_COLLECTOR_INGEST_TOKEN"].startswith("aci_")
    assert generated["WEB_CHAT_AUTH_TOKEN"].startswith("uaweb_")
    assert generated["SECURE_TOOL_BROKER_TOKEN"].startswith("stb_")
    assert generated["GOG_KEYRING_PASSWORD"].startswith("gog_")


def test_generate_internal_credentials_preserves_file_secret_surfaces() -> None:
    generated = generate_internal_credentials(
        InternalCredentialRequest(
            instance_name="My Bot",
            storage_backend="postgres",
        ),
        existing={
            "POSTGRES_DSN_FILE": "/run/secrets/postgres_dsn",
            "ACTIVITY_COLLECTOR_USER_TOKEN_FILE": "/run/secrets/activity_user",
            "ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE": "/run/secrets/activity_ingest",
            "WEB_CHAT_AUTH_TOKEN_FILE": "/run/secrets/web_chat",
            "SECURE_TOOL_BROKER_TOKEN_FILE": "/run/secrets/broker_token",
            "GOG_KEYRING_PASSWORD_FILE": "/run/secrets/gog_keyring",
        },
    )

    assert "NATS_USER" not in generated
    assert "NATS_PASSWORD" not in generated
    assert "POSTGRES_DSN" not in generated
    assert "ACTIVITY_COLLECTOR_USER_TOKEN" not in generated
    assert generated["ACTIVITY_COLLECTOR_ADMIN_TOKEN"].startswith("aca_")
    assert "ACTIVITY_COLLECTOR_INGEST_TOKEN" not in generated
    assert "WEB_CHAT_AUTH_TOKEN" not in generated
    assert "SECURE_TOOL_BROKER_TOKEN" not in generated
    assert "GOG_KEYRING_PASSWORD" not in generated


@pytest.mark.parametrize("initial_mode", [0o600, 0o640])
def test_merge_env_file_removes_nats_auth_vars_preserving_comments_keys_and_mode(
    tmp_path: Path, initial_mode: int
) -> None:
    env_path = tmp_path / "team.env"
    env_path.write_text(
        "# Operator header comment\n"
        "OPENAI_API_KEY=sk-keep-me\n"
        "NATS_USER=legacy-user\n"
        "export NATS_PASSWORD=legacy-secret\n"
        "NATS_USER_FILE=/run/secrets/nats_user\n"
        "NATS_PASSWORD_FILE=/run/secrets/nats_password\n"
        "NATS_CREDENTIALS_FILE=/run/secrets/nats.creds\n"
        "NATS_CREDENTIALS_FILE_FILE=/run/secrets/nats_creds_path\n"
        "# Tail comment\n"
        "WEB_CHAT_AUTH_TOKEN=uaweb_keep\n",
        encoding="utf-8",
    )
    os.chmod(env_path, initial_mode)

    merged = merge_env_file(
        env_path,
        {},
        remove_keys=(
            "NATS_USER",
            "NATS_USER_FILE",
            "NATS_PASSWORD",
            "NATS_PASSWORD_FILE",
            "NATS_CREDENTIALS_FILE",
            "NATS_CREDENTIALS_FILE_FILE",
        ),
    )

    assert merged == {"OPENAI_API_KEY": "sk-keep-me", "WEB_CHAT_AUTH_TOKEN": "uaweb_keep"}
    written = env_path.read_text(encoding="utf-8")
    assert "# Operator header comment" in written
    assert "# Tail comment" in written
    assert "OPENAI_API_KEY=sk-keep-me" in written
    assert "WEB_CHAT_AUTH_TOKEN=uaweb_keep" in written
    for removed in (
        "NATS_USER",
        "NATS_PASSWORD",
        "NATS_CREDENTIALS_FILE",
        "legacy-user",
        "legacy-secret",
    ):
        assert removed not in written
    assert stat.S_IMODE(env_path.stat().st_mode) == initial_mode
    assert parse_env_file(env_path) == {"OPENAI_API_KEY": "sk-keep-me", "WEB_CHAT_AUTH_TOKEN": "uaweb_keep"}


def test_merge_env_file_preserves_owner_when_root_and_falls_back_on_ebusy_bind_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = tmp_path / "team.env"
    env_path.write_text("KEEP=1\nNATS_USER=old\n", encoding="utf-8")
    os.chmod(env_path, 0o640)
    st = env_path.stat()

    chown_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda _fd, uid, gid: chown_calls.append((uid, gid)))

    merge_env_file(env_path, {}, remove_keys=("NATS_USER",))
    assert chown_calls == [(st.st_uid, st.st_gid)]
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o640
    assert env_path.read_text(encoding="utf-8") == "KEEP=1\n"

    # Simulate a single-file Docker bind mount where os.replace raises EBUSY.
    env_path.write_text("KEEP=2\nNATS_PASSWORD=old\n", encoding="utf-8")
    os.chmod(env_path, 0o600)
    orig_inode = env_path.stat().st_ino

    def _ebusy_replace(_src: object, _dst: object) -> None:
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(os, "replace", _ebusy_replace)
    merge_env_file(env_path, {}, remove_keys=("NATS_PASSWORD",))
    assert env_path.stat().st_ino == orig_inode
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
    assert env_path.read_text(encoding="utf-8") == "KEEP=2\n"
    assert not list(tmp_path.glob(".team.env.tmp.*"))
