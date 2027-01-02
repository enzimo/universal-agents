from pathlib import Path

import pytest

from config_loader import CONFIG_SCHEMA_VERSION, load_config, resolve_agent_type_settings
from storage.config import resolve_storage_settings


def _clear_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "TASK_HISTORY_DB_PATH",
        "PYTHON_ENVS_DIR",
        "STORAGE_BACKEND",
        "SQLITE_DB_PATH",
        "POSTGRES_DSN",
        "POSTGRES_DSN_FILE",
        "LLM_STREAM",
        "LLM_REQUEST_TIMEOUT_SECONDS",
        "AGENT_DEBUG_TERMINAL_REASONING_ENABLED",
        "SECURITY_LAYER_MODE",
        "SECURE_CLI_ENABLED",
        "NETWORK_PUBLIC_ORIGIN",
        "SECURE_TOOL_BROKER_INTERNAL_BASE_URL",
        "SECURE_TOOL_BROKER_PUBLIC_BASE_URL",
        "SECURE_TOOL_BROKER_PUBLIC_PORT",
        "SECURE_TOOL_BROKER_HOST",
        "SECURE_TOOL_BROKER_PORT",
        "SECURE_TOOL_BROKER_CREDENTIALS_DIR",
        "USER_DOCS_BIND_HOST",
        "USER_DOCS_BIND_PORT",
        "USER_DOCS_BASE_URL",
        "USER_DOCS_ROOT",
        "USER_DOCS_SKILLS_DIR",
        "WEBSITE_APP_ENABLED",
        "WEBSITE_APP_BIND_HOST",
        "WEBSITE_APP_BIND_PORT",
        "WEBSITE_APP_BASE_URL",
        "WEBSITE_APP_SITES_DIR",
        "INTERNAL_WEBSITE_ENABLED",
        "INTERNAL_WEBSITE_PORT",
        "INTERNAL_WEBSITE_BIND_HOST",
        "INTERNAL_WEBSITE_BIND_PORT",
        "INTERNAL_WEBSITE_BASE_URL",
        "INTERNAL_WEBSITE_PUBLIC_PORT",
        "INTERNAL_WEBSITE_DOCS_ROOT",
        "INTERNAL_WEBSITE_SKILLS_DIR",
        "INTERNAL_WEBSITE_SITES_DIR",
        "SEALBOX_TOKEN_FILE",
        "SEALBOX_AUTH_TOKEN_FILE",
        "SEALBOX_PUBLIC_KEY_FILE",
        "SEALBOX_PRIVATE_KEY_FILE",
        "SEALBOX_ROOT_TOKEN_FILE",
        "SEALBOX_URL",
        "SECURE_TOOL_BROKER_SEALBOX_TENANT_MATERIAL_DIR",
        "SEALBOX_API_VERSION",
    ):
        monkeypatch.delenv(env_name, raising=False)


def test_compose_public_base_url_derives_service_urls_and_rejects_non_origins() -> None:
    from runtime_settings.network import compose_public_base_url

    assert compose_public_base_url("http://127.0.0.1", 18500) == "http://127.0.0.1:18500"
    assert compose_public_base_url("https://example.com", 443) == "https://example.com:443"
    assert compose_public_base_url("https://example.com", None) == "https://example.com"
    assert compose_public_base_url("https://example.com/", None) == "https://example.com"

    for origin in (
        "https://example.com/path",
        "https://example.com?query=1",
        "https://example.com#fragment",
        "https://user@example.com",
        "ftp://example.com",
        "example.com",
    ):
        with pytest.raises(ValueError):
            compose_public_base_url(origin, 18500)


def test_resolve_storage_settings_requires_postgres_dsn(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="storage.postgres.dsn is required"):
        resolve_storage_settings(
            {"backend": "postgres"},
            base_dir=str(tmp_path),
        )


def test_broker_security_layer_enables_secure_cli_by_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_config_env_overrides(monkeypatch)
    instance_root = tmp_path / "instance"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
schema_version: {CONFIG_SCHEMA_VERSION}
agent:
  instance_root: "{instance_root}"
network:
  public_origin: "http://broker.public"
security_layer:
  mode: "broker"
  broker_internal_base_url: "http://broker.internal"
  broker_bind_host: "0.0.0.0"
  broker_bind_port: "8767"
  broker_credentials_dir: "broker_credentials"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    settings = resolve_agent_type_settings(load_config(str(config_path)), "TeamArchitect")

    assert settings["security_layer_mode"] == "broker"
    assert settings["secure_tool_broker_internal_base_url"] == "http://broker.internal"
    assert settings["secure_tool_broker_public_base_url"] == "http://broker.public:18600"
    assert settings["secure_tool_broker_bind_host"] == "0.0.0.0"
    assert settings["secure_tool_broker_bind_port"] == 8767
    assert settings["secure_tool_broker_credentials_dir"] == "broker_credentials"


def test_broker_security_layer_accepts_multi_tenant_sealbox_env_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_config_env_overrides(monkeypatch)
    monkeypatch.setenv("SEALBOX_ROOT_TOKEN_FILE", "env/sealbox-root-token")
    monkeypatch.setenv("SEALBOX_URL", "https://sealbox.example.test")
    monkeypatch.setenv("SECURE_TOOL_BROKER_SEALBOX_TENANT_MATERIAL_DIR", "env/sealbox-tenants")
    instance_root = tmp_path / "instance"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
schema_version: {CONFIG_SCHEMA_VERSION}
agent:
  instance_root: "{instance_root}"
security_layer:
  mode: "broker"
  sealbox:
    root_token_file: "configured/sealbox-token"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    settings = resolve_agent_type_settings(load_config(str(config_path)), "TeamArchitect")

    assert settings["secure_tool_broker_sealbox"]["root_token_file"] == "env/sealbox-root-token"
    assert settings["secure_tool_broker_sealbox"]["service_url"] == "https://sealbox.example.test"
    assert settings["secure_tool_broker_sealbox"]["tenant_material_dir"] == "env/sealbox-tenants"
    assert "public_key_file" not in settings["secure_tool_broker_sealbox"]
    assert "private_key_file" not in settings["secure_tool_broker_sealbox"]


def test_load_config_applies_storage_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    instance_root = tmp_path / "instance"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
schema_version: {CONFIG_SCHEMA_VERSION}
agent:
  instance_root: "{instance_root}"
storage:
  backend: "sqlite"
  sqlite:
    path: "runtime/from-config.db"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://team:secret@db/team_agents")

    cfg = load_config(str(config_path))
    settings = resolve_agent_type_settings(cfg, "TeamArchitect")

    assert settings["storage_backend"] == "postgres"
    assert settings["storage_postgres_dsn"] == "postgresql://team:secret@db/team_agents"


def test_load_config_refuses_removed_nats_user_file_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"schema_version: {CONFIG_SCHEMA_VERSION}\ntransport: {{}}\nagent: {{}}\nworkspace: {{}}\n",
        encoding="utf-8",
    )
    user_secret_path = tmp_path / "nats.user"
    user_secret_path.write_text("file-user\n", encoding="utf-8")

    monkeypatch.delenv("NATS_USER", raising=False)
    monkeypatch.setenv("NATS_USER_FILE", str(user_secret_path))

    with pytest.raises(ValueError, match="NATS_USER_FILE.*removed in 0.10"):
        load_config(str(config_path))


def test_load_config_applies_postgres_dsn_file_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    instance_root = tmp_path / "instance"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
schema_version: {CONFIG_SCHEMA_VERSION}
agent:
  instance_root: "{instance_root}"
storage:
  backend: "postgres"
  postgres:
    dsn: "postgresql://team:secret@db/from_config"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    secret_path = tmp_path / "postgres.dsn"
    secret_path.write_text("postgresql://team:secret@db/from_secret_file\n", encoding="utf-8")

    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.setenv("POSTGRES_DSN_FILE", str(secret_path))

    cfg = load_config(str(config_path))
    settings = resolve_agent_type_settings(cfg, "TeamArchitect")

    assert settings["storage_backend"] == "postgres"
    assert settings["storage_postgres_dsn"] == "postgresql://team:secret@db/from_secret_file"


def test_load_config_ignores_yaml_api_key_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
schema_version: {CONFIG_SCHEMA_VERSION}
llm:
  provider: "openai"
  openai_api_key: "yaml-openai-secret"
  gemini_api_key: "yaml-gemini-secret"
  litellm_api_key: "yaml-litellm-secret"
embedding:
  provider: "openai_compatible"
  model_id: "pplx-embed-v1-0.6b"
  api_base: "https://litellm.example.com/v1"
  api_key: "yaml-embedding-secret"
agent_types:
  WebResearchAgent:
    llm:
      openai_api_key: "yaml-agent-openai-secret"
    embedding:
      api_key: "yaml-agent-embedding-secret"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)

    cfg = load_config(str(config_path))
    manager_settings = resolve_agent_type_settings(cfg, "TeamArchitect")
    web_settings = resolve_agent_type_settings(cfg, "WebResearchAgent")

    assert cfg.get("llm.openai_api_key") is None
    assert cfg.get("llm.gemini_api_key") is None
    assert cfg.get("llm.litellm_api_key") is None
    assert cfg.get("embedding.api_key") is None
    assert cfg.get("agent_types.WebResearchAgent.llm.openai_api_key") is None
    assert cfg.get("agent_types.WebResearchAgent.embedding.api_key") is None
    for key_field in ("openai_api_key", "gemini_api_key", "litellm_api_key", "embedding_api_key"):
        assert key_field not in manager_settings
        assert key_field not in web_settings
