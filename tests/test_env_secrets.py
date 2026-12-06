from pathlib import Path

import pytest
import yaml

from env_secrets import (
    PROCESS_NAMES,
    container_secret_file_problems,
    environment_for,
    get_env_with_file_fallback,
    materialize_secret_file_envs,
)


def _processes_yaml() -> str:
    """A ``processes`` section naming every known process, as the loader requires."""

    return yaml.safe_dump({"processes": {name: f"The {name} process." for name in sorted(PROCESS_NAMES)}})


def _write_list(tmp_path: Path, groups_yaml: str, *, processes_yaml: str | None = None) -> Path:
    list_path = tmp_path / "secret_env_vars.yaml"
    list_path.write_text((processes_yaml if processes_yaml is not None else _processes_yaml()) + groups_yaml, encoding="utf-8")
    return list_path


def test_get_env_with_file_fallback_keeps_a_value_the_process_set(tmp_path: Path) -> None:
    """After startup the direct value wins: the broker stores a fresh Bitwarden
    session in the environment, and a stale mounted file must not replace it."""

    secret_path = tmp_path / "bw.session"
    secret_path.write_text("stale-from-file\n", encoding="utf-8")

    value = get_env_with_file_fallback(
        "BW_SESSION",
        env={"BW_SESSION": "fresh-from-sign-in", "BW_SESSION_FILE": str(secret_path)},
    )

    assert value == "fresh-from-sign-in"


def test_materialize_secret_file_envs_lets_a_secret_file_beat_a_direct_value(tmp_path: Path) -> None:
    user_secret_path = tmp_path / "nats.user"
    password_secret_path = tmp_path / "nats.password"
    web_chat_secret_path = tmp_path / "web_chat.token"
    user_secret_path.write_text("user-from-file\n", encoding="utf-8")
    password_secret_path.write_text("from-file\n", encoding="utf-8")
    web_chat_secret_path.write_text("web-chat-from-file\n", encoding="utf-8")
    env = {
        "NATS_USER": "user-from-env",
        "NATS_USER_FILE": str(user_secret_path),
        "NATS_PASSWORD": "from-env",
        "NATS_PASSWORD_FILE": str(password_secret_path),
        "WEB_CHAT_AUTH_TOKEN": "web-chat-from-team-env",
        "WEB_CHAT_AUTH_TOKEN_FILE": str(web_chat_secret_path),
    }

    resolved = materialize_secret_file_envs(env)

    assert resolved["NATS_USER"] == env["NATS_USER"] == "user-from-file"
    assert resolved["NATS_PASSWORD"] == env["NATS_PASSWORD"] == "from-file"
    assert resolved["WEB_CHAT_AUTH_TOKEN"] == env["WEB_CHAT_AUTH_TOKEN"] == "web-chat-from-file"


def test_materialize_secret_file_envs_fails_on_a_missing_secret_file(tmp_path: Path) -> None:
    env = {"WEB_CHAT_AUTH_TOKEN_FILE": str(tmp_path / "missing")}

    with pytest.raises(FileNotFoundError, match="Secret file does not exist"):
        materialize_secret_file_envs(env)


def test_container_check_refuses_a_secret_set_twice_or_a_missing_file(tmp_path: Path) -> None:
    secret = tmp_path / "web_chat_token"
    secret.write_text("from-file\n", encoding="utf-8")
    env = {
        "WEB_CHAT_AUTH_TOKEN": "direct-value",
        "WEB_CHAT_AUTH_TOKEN_FILE": str(secret),
        "DISCORD_BOT_TOKEN_FILE": str(tmp_path / "missing.json"),
        "OPENAI_API_KEY_FILE": str(secret),
        # Sealbox reads its own file; a "none" entry has no NAME_FILE form to check.
        "SEALBOX_TOKEN": "sealbox",
        "SEALBOX_TOKEN_FILE": str(tmp_path / "missing"),
    }

    problems = container_secret_file_problems(env)

    assert sorted(problems) == sorted([
        "Both WEB_CHAT_AUTH_TOKEN and WEB_CHAT_AUTH_TOKEN_FILE are set; use only one.",
        f"DISCORD_BOT_TOKEN_FILE points to a missing file: {tmp_path / 'missing.json'}",
    ])
    assert not any("direct-value" in problem for problem in problems)


def test_environment_for_keeps_each_secret_and_its_file_form_with_its_processes() -> None:
    env = {
        "PATH": "/usr/bin",
        "WEB_CHAT_AUTH_TOKEN": "web",
        "WEB_CHAT_AUTH_TOKEN_FILE": "/run/secrets/web",
        "BW_SESSION_FILE": "/run/secrets/bw",
        "OP_SESSION_team": "session",
        "SEALBOX_TOKEN_FILE": "/broker/sealbox-token",
        "OPENAI_API_KEY": "sk",
    }

    gateway = environment_for("gateway", env)
    broker = environment_for("secure_broker", env)
    manager = environment_for("manager", env)

    assert gateway == {
        "PATH": "/usr/bin",
        "WEB_CHAT_AUTH_TOKEN": "web",
        "WEB_CHAT_AUTH_TOKEN_FILE": "/run/secrets/web",
    }
    assert set(broker) == {"PATH", "BW_SESSION_FILE", "OP_SESSION_team", "SEALBOX_TOKEN_FILE"}
    assert set(manager) == {"PATH", "OPENAI_API_KEY"}


def test_environment_for_routes_a_configured_name_like_the_name_it_replaces() -> None:
    env = {"TEAM_WEB_TOKEN": "web", "TEAM_WEB_TOKEN_FILE": "/run/secrets/web", "OTHER": "x"}
    renamed = {"TEAM_WEB_TOKEN": "WEB_CHAT_AUTH_TOKEN"}

    assert environment_for("gateway", env, renamed=renamed) == env
    assert environment_for("manager", env, renamed=renamed) == {"OTHER": "x"}
    with pytest.raises(ValueError, match="not listed"):
        environment_for("manager", env, renamed={"TEAM_WEB_TOKEN": "NOT_A_LISTED_NAME"})
