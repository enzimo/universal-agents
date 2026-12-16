"""The secure tool broker always runs, so its token always exists.

Every credentialed tool call (web research, GitHub, Google, Hugging Face, X
and MCP servers) goes through the broker, so no security mode or switch turns
it off. Onboarding (web and CLI) always creates ``SECURE_TOOL_BROKER_TOKEN``
(and the gog keyring password) in team.env, the environment-mode list of
required secrets always names the token, and the launcher refuses to start
with a plain message when it is missing (the broker itself refuses to start
with no token). The removed ways of turning the broker off
(``security_layer.mode: disabled``, ``security_layer.secure_cli_enabled`` and
``SECURE_CLI_ENABLED``) are refused at startup by name.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.onboarding_engine import (
    OnboardingTemplate,
    OnboardingWriteOptions,
    normalize_onboarding_answers,
    write_onboarded_instance,
)
from docker.launch_headless import missing_secret_refusal
from internal_credentials import parse_env_file
from runtime_settings.secrets_source import SECRETS_SOURCE_ENVIRONMENT
from ua_kernel.env_constants import SECRETS_SOURCE_ENV_FILE
from runtime_settings.security import SecurityLayerSettings

BROKER_TOKEN = "SECURE_TOOL_BROKER_TOKEN"
KEYRING_PASSWORD = "GOG_KEYRING_PASSWORD"
MODES = ("broker", "openshell")


@pytest.fixture(autouse=True)
def _no_host_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    # The host running the tests must not supply the names under test.
    for name in (
        BROKER_TOKEN,
        KEYRING_PASSWORD,
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_CONTEXT_VERIFY_KEYS",
    ):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"{name}_FILE", raising=False)
    for name in ("SECURE_CLI_ENABLED", "SECURITY_LAYER_MODE"):
        monkeypatch.delenv(name, raising=False)


def _config(tmp_path: Path, *, mode: str = "broker") -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="tokens", instance_root=str(tmp_path / "instance"), team_id="team_tokens", timezone="UTC"
    )
    config.security_layer.mode = mode
    # MCP used to be one of the reasons the broker started; off here to show
    # the broker no longer depends on it.
    config.mcp.enabled = False
    return config


def _environment_mode(config: GatewayInstanceConfig) -> GatewayInstanceConfig:
    config.launch.env_file_path = None
    config.launch.secrets_source = SECRETS_SOURCE_ENVIRONMENT  # type: ignore[assignment]
    return config


def test_default_web_install_gets_a_broker_token(tmp_path: Path) -> None:
    raw = {
        "instance_name": "tokens",
        "instance_root": str(tmp_path / "instance"),
        "team_id": "team_tokens",
        "assistant_name": "Nova",
        "user_display_name": "Owner",
        "model_provider": "OpenAI",
        "model_id": "gpt-test",
        "secrets_source": SECRETS_SOURCE_ENV_FILE,
    }
    template = OnboardingTemplate(team_id="team_tokens")

    write_onboarded_instance(
        answers=normalize_onboarding_answers(raw, template), template=template, options=OnboardingWriteOptions()
    )

    config = GatewayInstanceConfig.load(tmp_path / "instance" / "instance_config.yaml")
    values = parse_env_file(tmp_path / "instance" / "team.env")
    assert config.security_layer.mode == "broker"
    assert values[BROKER_TOKEN].startswith("stb_")
    assert values[KEYRING_PASSWORD].startswith("gog_")


def test_launcher_refuses_to_start_without_the_broker_token_and_names_the_fix(tmp_path: Path) -> None:
    config = _config(tmp_path)
    env_path = tmp_path / "instance" / "team.env"

    message = missing_secret_refusal(config, env_path, {})

    assert message is not None
    assert "No SECURE_TOOL_BROKER_TOKEN is set (reason_code=broker_token_missing)" in message
    assert "always starts" in message
    assert (
        f"python3 -m scripts.generate_internal_credentials --instance-name tokens --env-file {env_path} --write"
    ) in message
    assert missing_secret_refusal(config, env_path, {BROKER_TOKEN: "stb_x"}) is None


@pytest.mark.parametrize(
    ("payload", "names"),
    [
        pytest.param({"mode": "disabled"}, ["security_layer.mode 'disabled'"], id="mode-disabled"),
        pytest.param({"mode": " Disabled "}, ["security_layer.mode 'disabled'"], id="mode-disabled-spelled-loosely"),
        pytest.param({"secure_cli_enabled": True}, ["security_layer.secure_cli_enabled"], id="secure-cli-on"),
        pytest.param({"secure_cli_enabled": False}, ["security_layer.secure_cli_enabled"], id="secure-cli-off"),
        pytest.param(
            {"mode": "disabled", "secure_cli_enabled": False},
            ["security_layer.mode 'disabled'", "security_layer.secure_cli_enabled"],
            id="both",
        ),
    ],
)
def test_instance_config_refuses_the_removed_broker_switches(payload: dict, names: list[str]) -> None:
    with pytest.raises(ValidationError) as refused:
        SecurityLayerSettings.model_validate(payload)

    message = str(refused.value)
    for name in names:
        assert name in message
    assert "the secure tool broker now always runs" in message
