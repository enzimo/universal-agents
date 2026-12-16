"""Secrets from the environment (launch.secrets_source: environment) and the tolerant settings import.

Covers the Docker Swarm install where every secret reaches the container as an
environment variable or Docker secret: onboarding writes no team.env and
generates nothing, lists missing secrets by name only, and the launcher reads
no env file. Also covers importing an old instance_config.yaml that the full
loaders would refuse.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_cli import build_parser
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.instance_secrets import (
    NATS_DECISION_ENV_NAMES,
    uses_local_nats_endpoint,
)
from assistant_gateway.onboarding_account_keys import read_handover
from assistant_gateway.onboarding_engine import (
    OnboardingTemplate,
    OnboardingWriteOptions,
    normalize_onboarding_answers,
    write_onboarded_instance,
)
from assistant_gateway.onboarding_web.server import OnboardingWebService, OnboardingWebSettings
from docker.launch_headless import resolve_env_file_path
from runtime_settings.secrets_source import SECRETS_SOURCE_ENVIRONMENT

# Every name onboarding may require or read; cleared so the host running the
# tests cannot supply them by accident.
SECRET_NAMES = (
    "ACCESS_GATEWAY_SIGNING_KEY",
    "ACCESS_SCHEDULER_SIGNING_KEY",
    "ACCESS_CONTEXT_VERIFY_KEYS",
    "ACTIVITY_COLLECTOR_USER_TOKEN",
    "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
    "ACTIVITY_COLLECTOR_INGEST_TOKEN",
    "WEB_CHAT_AUTH_TOKEN",
    "NATS_USER",
    "NATS_PASSWORD",
    "NATS_URL",
    "NATS_SERVERS",
    "NATS_CREDENTIALS_FILE",
    "POSTGRES_DSN",
    "SECURE_TOOL_BROKER_TOKEN",
    "GOG_KEYRING_PASSWORD",
    "OPENAI_API_KEY",
    "LITELLM_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "EXA_API_KEY",
    "NETWORK_PUBLIC_ORIGIN",
    "INTERNAL_WEBSITE_PUBLIC_PORT",
)
PRESENT_VALUE = "value-that-must-never-be-shown"


def _clear_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SECRET_NAMES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"{name}_FILE", raising=False)


def _answers(tmp_path: Path, **overrides: object) -> dict[str, object]:
    raw = {
        "instance_name": "swarm",
        "instance_root": str(tmp_path / "instance"),
        "team_id": "team_swarm",
        "assistant_name": "Nova",
        "user_display_name": "Owner",
        "model_provider": "OpenAI",
        "model_id": "gpt-test",
        "secrets_source": SECRETS_SOURCE_ENVIRONMENT,
        **overrides,
    }
    return normalize_onboarding_answers(raw, OnboardingTemplate(team_id="team_swarm"))


def test_environment_mode_writes_no_team_env_and_generates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_secret_env(monkeypatch)
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", PRESENT_VALUE)

    def refuse_generation(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise AssertionError("nothing may be generated when secrets come from the environment")

    monkeypatch.setattr("runtime_settings.instance_secrets.generate_internal_credentials", refuse_generation)
    seeded_envs: list[dict[str, str]] = []
    monkeypatch.setattr(
        "assistant_gateway.onboarding_engine.seed_default_gateway_user",
        lambda _config, *, env: seeded_envs.append(dict(env)) or True,
    )
    answers = _answers(tmp_path, exa_api_key="typed-in-form")

    result = write_onboarded_instance(
        answers=answers,
        template=OnboardingTemplate(team_id="team_swarm"),
        options=OnboardingWriteOptions(generate_internal_credentials=True),
    )

    instance_root = tmp_path / "instance"
    assert not (instance_root / "team.env").exists()
    assert result.env_path is None
    assert answers["web_chat_auth_token"] == "", "no Web Chat token is generated either"
    config = GatewayInstanceConfig.load(instance_root / "instance_config.yaml")
    assert config.launch.secrets_source == SECRETS_SOURCE_ENVIRONMENT
    assert config.launch.env_file_path is None
    # The first user is created with the process environment's view.
    assert seeded_envs and seeded_envs[0]["ACTIVITY_COLLECTOR_USER_TOKEN"] == PRESENT_VALUE
    missing = {item.name for item in result.missing_secrets}
    assert {
        "SECURE_TOOL_BROKER_TOKEN",
        "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
        "WEB_CHAT_AUTH_TOKEN",
    } <= missing
    assert not {
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_CONTEXT_VERIFY_KEYS",
    } & missing, "signing keys left team.env in 0.10"
    # Model keys are not environment secrets: they are saved with /auth model.
    assert "OPENAI_API_KEY" not in missing
    assert "ACTIVITY_COLLECTOR_USER_TOKEN" not in missing, "present in the environment"
    # The typed Exa key is not an environment secret: it waits for the gateway,
    # which links it for the team in the credential store at its first start.
    assert "EXA_API_KEY" not in missing
    assert result.unsaved_secret_names == ()
    handover = read_handover(instance_root)
    assert handover is not None and handover.keys == {"http:exa": "typed-in-form"}
    assert handover.person_id == config.user.canonical_user_id
    assert (config.layout.onboarding_account_keys_path.stat().st_mode & 0o777) == 0o600


def test_missing_secrets_are_named_with_a_fix_and_never_show_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _clear_secret_env(monkeypatch)
    secret_file = tmp_path / "broker_token"
    secret_file.write_text(PRESENT_VALUE + "\n", encoding="utf-8")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN_FILE", str(secret_file))
    caplog.set_level(logging.INFO)

    result = write_onboarded_instance(
        answers=_answers(tmp_path),
        template=OnboardingTemplate(team_id="team_swarm"),
        options=OnboardingWriteOptions(),
    )

    by_name = {item.name: item for item in result.missing_secrets}
    assert "SECURE_TOOL_BROKER_TOKEN" not in by_name, "a Docker secret file counts as present"
    web_chat = by_name["WEB_CHAT_AUTH_TOKEN"]
    assert "-m scripts.generate_internal_credentials --instance-name swarm" in web_chat.how_to_create
    assert "--print" in web_chat.how_to_create
    rendered = repr(result.missing_secrets) + caplog.text
    assert PRESENT_VALUE not in rendered
    assert "event=onboarding_secrets_from_environment" in caplog.text


def _environment_config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="swarm", instance_root=str(tmp_path / "instance"), team_id="team_swarm", timezone="UTC"
    )
    config.launch.env_file_path = None
    config.launch.secrets_source = SECRETS_SOURCE_ENVIRONMENT  # type: ignore[assignment]
    return config


def test_launcher_ignores_an_existing_team_env_with_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _environment_config(tmp_path)
    team_env = config.instance_root_path / "team.env"
    team_env.parent.mkdir(parents=True, exist_ok=True)
    team_env.write_text("OPENAI_API_KEY=stale\n", encoding="utf-8")
    caplog.set_level(logging.WARNING)

    assert resolve_env_file_path(config, None) is None
    assert resolve_env_file_path(config, None, report_ignored_env_file=False) is None

    warnings = [record for record in caplog.records if "event=launch_team_env_ignored" in record.getMessage()]
    assert len(warnings) == 1
    assert str(team_env) in warnings[0].getMessage()
    assert "stale" not in caplog.text


def test_launcher_refuses_an_explicit_env_file_in_environment_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="launch.secrets_source is environment"):
        resolve_env_file_path(_environment_config(tmp_path), str(tmp_path / "other.env"))


OLD_INSTANCE_CONFIG = """
schema_version: 9
instance_name: old_team
instance_root: /srv/old-instance
gateway:
  team_id: team_old
  storage:
    backend: sqlite
user:
  display_name: Riley
  timezone: Europe/Berlin
assistant:
  display_name: Nova
authorization:
  enabled: true
  engine: cedar
human_interactions:
  max_steps: 4
tool_policy:
  data_folders:
    - /srv/data
agent:
  memory_graph_enabled: true
  external_mcp_servers:
    - name: search
      continue_on_error: true
workspace:
  python_envs_dir: python_envs
llm:
  provider: litellm
  model_id: old-model
  litellm_api_base: https://llm.example.test/v1
  failover:
    enabled: true
    state_path: failover.json
interactive_apps:
  telegram:
    enabled: true
    allowed_user_ids: ["42"]
mcp_profiles:
  research: {}
agent_types:
  Researcher: {}
activity_collector:
  user_token: not-for-the-browser
  bind_port: 18600
"""


@pytest.mark.asyncio
async def test_web_onboarding_in_environment_mode_saves_no_uploaded_env_and_blocks_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_secret_env(monkeypatch)
    instance_root = tmp_path / "instance"
    service = OnboardingWebService(
        OnboardingWebSettings(host="127.0.0.1", port=18090, instance_root=str(instance_root), restart_on_complete=True)
    )

    async with TestClient(TestServer(service.build_app())) as client:
        complete = await client.post(
            "/api/onboarding/complete",
            json={
                "instance_name": "swarm",
                "instance_root": "/srv/old-instance",
                "team_id": "team_swarm",
                "assistant_name": "Nova",
                "model_provider": "OpenAI Compatible",
                "model_id": "test-model",
                "secrets_source": SECRETS_SOURCE_ENVIRONMENT,
                "source_env_filename": "old.env",
                "source_env_content": "OPENAI_API_KEY=from-upload\n",
                "finalize_only": True,
            },
        )
        payload = await complete.json()
        restart = await client.post("/api/onboarding/restart", json={})
        bootstrap = await (await client.get("/api/bootstrap")).json()

    assert complete.status == 200
    assert payload["env_path"] is None
    assert payload["source_env_ignored"] is True
    assert "SECURE_TOOL_BROKER_TOKEN" in {item["name"] for item in payload["missing_secrets"]}
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in {item["name"] for item in payload["missing_secrets"]}
    assert "from-upload" not in str(payload)
    assert not (instance_root / "team.env").exists()
    assert (instance_root / "instance_config.yaml").exists(), "the page's remembered folder never moves the instance"
    assert restart.status == 409
    assert bootstrap["secrets_source"] == SECRETS_SOURCE_ENVIRONMENT, "a rerun keeps the instance's choice"


def _cli_args(tmp_path: Path, *extra: str):
    return build_parser().parse_args(
        ["onboard", "--instance-name", "swarm", "--instance-root", str(tmp_path / "instance"), "--non-interactive", *extra]
    )


class _RecordingEnvironment(Mapping[str, str]):
    """An empty environment that remembers every name looked up in it."""

    def __init__(self) -> None:
        self.read: list[str] = []

    def __getitem__(self, name: str) -> str:
        self.read.append(name)
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


def test_the_nats_decision_reads_only_the_names_the_team_export_compares(tmp_path: Path) -> None:
    # The team export compares this decision between the instance's
    # environment and its own command's by these names
    # (team_transfer.operator_secrets); a variable the rule starts to read
    # must join them.
    environment = _RecordingEnvironment()
    uses_local_nats_endpoint(_environment_config(tmp_path), environment)

    assert set(environment.read) == set(NATS_DECISION_ENV_NAMES)
