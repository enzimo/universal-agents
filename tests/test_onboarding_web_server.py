from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

from runtime_settings.instance_config import GatewayInstanceConfig, INSTANCE_CONFIG_SCHEMA_VERSION
from assistant_gateway.onboarding_web import provider_test
from model_providers import connection_test
from assistant_gateway.onboarding_web.server import OnboardingWebService, OnboardingWebSettings
from assistant_gateway.store import GatewayStateStore
from runtime_settings.governance import REMOVED_TOOL_POLICY_KEYS


@pytest.mark.asyncio
async def test_onboarding_web_service_validates_team_skills_repositories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_validate_skill_repositories(repositories: list[str]) -> list[dict[str, object]]:
        return [
            {"url": repositories[0], "ok": True, "message": "Repository is reachable."},
            {"url": repositories[1], "ok": False, "message": "Repository could not be reached."},
        ]

    monkeypatch.setattr(
        "assistant_gateway.onboarding_web.server.validate_skill_repositories",
        fake_validate_skill_repositories,
    )
    service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(tmp_path / "instance"),
            restart_on_complete=False,
        )
    )

    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post(
            "/api/onboarding/skills-repos/validate",
            json={
                "repositories": [
                    "https://github.com/enzimo/ua-skills",
                    "https://github.com/example/missing-skills",
                ]
            },
        )
        payload = await response.json()

    assert response.status == 400
    assert payload["status"] == "warning"
    assert payload["repositories"][0]["ok"] is True
    assert payload["repositories"][1]["message"] == "Repository could not be reached."


@pytest.mark.asyncio
async def test_onboarding_web_service_writes_runtime_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    instance_root = tmp_path / "instance"
    merged_skill_repos: list[tuple[list[str], Path]] = []

    def fake_merge_team_skills_repositories(
        repositories: list[str],
        config: GatewayInstanceConfig,
    ) -> list[dict[str, object]]:
        merged_skill_repos.append((list(repositories), config.layout.skills_dir))
        return [
            {
                "url": repositories[0],
                "ok": True,
                "copied": 1,
                "message": "Merged 1 skill item.",
                "skills_dir": str(config.layout.skills_dir),
            }
        ]

    monkeypatch.setattr(
        "assistant_gateway.onboarding_web.server.merge_team_skills_repositories",
        fake_merge_team_skills_repositories,
    )
    monkeypatch.setenv("NETWORK_PUBLIC_ORIGIN", "http://10.0.0.5")
    service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(instance_root),
            restart_on_complete=False,
        )
    )

    async with TestClient(TestServer(service.build_app())) as client:
        bootstrap_response = await client.get("/api/bootstrap")
        complete_response = await client.post(
            "/api/onboarding/complete",
            json={
                "instance_name": "instance_ava",
                "team_id": "team_ava",
                "assistant_name": "Ava",
                "user_display_name": "Ada",
                "user_role": "Platform engineer",
                "timezone": "Europe/Paris",
                "network_public_origin": "http://10.0.0.5",
                "documentation_port": 18090,
                "model_provider": "OpenAI Compatible",
                "model_endpoint": "https://openrouter.ai/api/v1",
                "model_token": "provider-token",
                "model_id": "deepseek/deepseek-v4-flash",
                "reasoning_effort": "high",
                "reasoning_summary": None,
                "litellm_api_mode": "chat_completions",
                "context_window_tokens": 123456,
                "stream": False,
                "supports_image_input": True,
                "llm_failover": {
                    "enabled": True,
                    "switch_for": {
                        "min_turns": 5,
                        "min_seconds": 120,
                    },
                    "demotion": {
                        "failure_threshold": 2,
                        "failure_window_seconds": 300,
                        "demotion_seconds": 0,
                    },
                    "notify_user": False,
                    "fallbacks": [
                        {"provider": "openai", "model_id": "gpt-4.1-mini"},
                    ],
                },
                "embedding_enabled": True,
                "embedding_provider": "openai_compatible",
                "embedding_model_id": "text-embedding-3-small",
                "embedding_api_base": "https://embeddings.example.test/v1",
                "embedding_api_key": "embedding-secret",
                "embedding_dimensions": 1536,
                "embedding_timeout_seconds": 12.5,
                "embedding_organization": "org-test",
                "web_chat_auth_token": "uaweb_test_token",
                "appearance": {
                    "light_colors": ["#0000ff", "#ffff00", "#00ff00", "#ff0000"],
                    "light_diffusion": 10,
                    "polygon_opacity_low": 25,
                    "polygon_opacity_high": 65,
                    "polygon_line_color": "#123456",
                    "polygon_line_opacity": 21,
                    "dynamic_background": False,
                },
                "quiet_enabled": True,
                "quiet_start": 21,
                "quiet_end": 7,
                "generate_internal_credentials": True,
                "security_layer": {
                    "mode": "broker",
                    "broker_internal_base_url": "http://127.0.0.1:9876",
                    "broker_public_port": 9876,
                    "broker_bind_host": "0.0.0.0",
                    "broker_bind_port": 9876,
                    "broker_credentials_dir": "secure-creds",
                    "credential_state_backend": {
                        "mode": "credential_source",
                        "source": "sealbox",
                        "namespace": "test-namespace",
                        "fallback_to_files": True,
                    },
                    "credential_catalog": {
                        "enabled": True,
                        "template_overrides_path": "catalog_overrides.yaml",
                        "default_write_source": "bitwarden",
                        "collection_session_ttl_seconds": 321,
                        "secret_cache_ttl_seconds": 0,
                    },
                    "bitwarden_server_url": "https://vault.example.test",
                    "sealbox": {
                        "enabled": True,
                        "manage_service": False,
                        "auto_initialize": False,
                        "bind_host": "127.0.0.1",
                        "bind_port": 9988,
                        "service_url": "https://sealbox.example.test",
                        "store_path": "sealbox/custom.db",
                        "root_token_file": "sealbox/root-token",
                        "tenant_material_dir": "sealbox/tenant-material",
                        "api_version": "v2",
                        "ready_timeout_seconds": 45,
                    },
                },
                "activity_collector": {
                    "base_url": "http://collector.example.test",
                    "connect_timeout_seconds": 0.5,
                    "request_timeout_seconds": 4.5,
                    "batch_max_events": 7,
                    "flush_interval_seconds": 0.5,
                    "max_buffered_events": 77,
                    "drop_when_unavailable": False,
                    "bind_host": "0.0.0.0",
                    "bind_port": 9875,
                    "user_url_path": "events",
                    "admin_url_path": "admin-events",
                    "otel_trace_base_url": "http://traces.example.test",
                    "storage": {
                        "backend": "sqlite",
                        "sqlite": {"path": "dbs/custom_activity.db"},
                        "postgres": {},
                    },
                },
                "internal_website_docs_root": "user_docs/site",
                "internal_website_skills_dir": "skills",
                "source_env_filename": "uploaded.env",
                "source_env_content": "ACTIVITY_COLLECTOR_USER_TOKEN=acu_uploaded\n",
                "brave_search_api_key": "brave-secret",
                "crawl4ai_mcp_server_url": "http://crawl4ai.example.test/mcp/sse",
                "postgres_dsn": "postgresql://ua:secret@postgres.example.test:5432/ua",
                "searxng_base_url": "https://searxng.example.test",
                "searxng_verify_tls": "false",
                "searxng_timeout_seconds": "9",
                "searxng_default_num_results": "12",
                "team_skills_repositories": ["https://github.com/enzimo/ua-skills"],
                "selected_agents": {
                    "TeamArchitect": True,
                    "PersonalAdminAgent": True,
                    "ResearchComparisonAgent": True,
                    "HomeErrandsAgent": True,
                    "MemReviewAgent": True,
                    "LearningCoachingAgent": False,
                    "InternalImprovementAgent": False,
                },
                "selected_agent_counts": {
                    "PersonalAdminAgent": 1,
                    "ResearchComparisonAgent": 2,
                    "HomeErrandsAgent": 1,
                    "MemReviewAgent": 2,
                },
                "voice_enabled": True,
                "voice_response_mode": "text_only",
                "website_enabled": True,
                "default_delivery_channel": "website",
                "telegram_enabled": True,
                "telegram_allowed_user_ids": ["111", "222"],
                "telegram_allowed_chat_ids": ["-100123", "-100456"],
                "telegram_rich_messages": False,
                "discord_enabled": True,
                "discord_allowed_user_ids": ["333", "444"],
                "discord_allowed_channel_ids": ["555", "666"],
                "signal_enabled": True,
                "signal_base_url": "http://signal.example.test:8080",
                "signal_account": "+15550001111",
                "signal_allowed_sender_ids": ["+15551234567"],
                "signal_allowed_group_ids": ["group.signal"],
                "signal_group_policy": "mention",
                "signal_mention_markers": ["@Ava"],
                "signal_poll_timeout_seconds": 3.5,
                "signal_max_messages_per_poll": 25,
                "signal_drop_pending_messages_on_startup": True,
                "photon_enabled": True,
                "photon_project_id": "photon-project",
                "photon_project_secret": "photon-secret",
                "photon_allowed_sender_ids": ["imessage:+15551234567"],
                "photon_allowed_group_ids": ["photon-group"],
                "photon_group_policy": "mention",
                "photon_mention_markers": ["@Ava"],
            },
        )
        bootstrap_payload = await bootstrap_response.json()
        complete_payload = await complete_response.json()

    config_path = instance_root / "instance_config.yaml"
    env_path = instance_root / "team.env"
    config_text = config_path.read_text(encoding="utf-8")
    raw_config = yaml.safe_load(config_text)
    loaded = GatewayInstanceConfig.load(config_path)
    env_text = env_path.read_text(encoding="utf-8")

    assert bootstrap_response.status == 200
    assert bootstrap_payload["network_public_origin"] == "http://10.0.0.5"
    assert "llm_failover" in bootstrap_payload
    assert bootstrap_payload["llm_failover"]["enabled"] is False
    assert bootstrap_payload["llm_failover"]["fallbacks"] == []
    assert "security_layer" in bootstrap_payload
    assert "activity_collector" in bootstrap_payload
    assert "nodejs_available" in bootstrap_payload
    bootstrap_agent_types = {agent["type"] for agent in bootstrap_payload["agent_catalog"]}
    assert "PersonalAdminAgent" in bootstrap_agent_types
    assert "WebResearchAgent" in bootstrap_agent_types
    assert "CodebaseAnalysisAgent" not in bootstrap_agent_types
    assert "IntegrationAgent" not in bootstrap_agent_types
    assert "TestVerificationAgent" not in bootstrap_agent_types
    assert complete_response.status == 200
    assert complete_payload["restart_required"] is False
    assert complete_payload["skills_repos"][0]["copied"] == 1
    assert merged_skill_repos == [
        (["https://github.com/enzimo/ua-skills.git"], loaded.layout.skills_dir)
    ]
    assert loaded.workspace.external_skill_repositories == [
        "https://github.com/enzimo/ua-skills.git"
    ]
    assert config_path.is_file()
    assert env_path.is_file()
    assert "# Instance config schema version" in config_text
    assert "# Gateway-local SQLite DB. Relative paths resolve under instance_root." in config_text
    assert "# Specialist agent processes supervised at headless startup." in config_text
    assert "# Activity collector SQLite DB. Relative paths resolve under instance_root." in config_text
    assert raw_config["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert raw_config["ui"]["onboarding"]["appearance"]["polygon_line_color"] == "#123456"
    assert loaded.interactive_apps.internal_website.web_chat_enabled is True
    assert loaded.interactive_apps.internal_website.public_port == 18090
    assert loaded.network.public_origin == "http://10.0.0.5"
    assert loaded.user.role == "Platform engineer"
    assert loaded.llm.reasoning_effort == "high"
    assert loaded.llm.reasoning_summary is None
    assert loaded.llm.litellm_api_mode == "chat_completions"
    assert loaded.llm.context_window_tokens == 123456
    assert loaded.llm.stream is False
    assert loaded.llm.supports_image_input is True
    assert loaded.llm.failover["enabled"] is True
    assert loaded.llm.failover["switch_for"]["min_turns"] == 5
    assert loaded.llm.failover["switch_for"]["min_seconds"] == 120
    assert loaded.llm.failover["demotion"]["failure_threshold"] == 2
    assert loaded.llm.failover["demotion"]["failure_window_seconds"] == 300
    assert loaded.llm.failover["demotion"]["demotion_seconds"] == 0
    assert loaded.llm.failover["notify_user"] is False
    assert loaded.llm.failover["fallbacks"] == [{"provider": "openai", "model_id": "gpt-4.1-mini"}]
    assert loaded.embedding.provider == "openai_compatible"
    assert loaded.embedding.model_id == "text-embedding-3-small"
    assert loaded.embedding.api_base == "https://embeddings.example.test/v1"
    assert loaded.embedding.dimensions == 1536
    assert loaded.embedding.timeout_seconds == 12.5
    assert loaded.embedding.organization == "org-test"
    assert loaded.security_layer.mode == "broker"
    assert loaded.security_layer.broker_internal_base_url == "http://127.0.0.1:9876"
    assert loaded.security_layer.broker_public_port == 9876
    assert loaded.security_layer.broker_bind_host == "0.0.0.0"
    assert loaded.security_layer.broker_bind_port == 9876
    assert loaded.security_layer.broker_credentials_dir == "secure-creds"
    assert loaded.security_layer.credential_state_backend.namespace == "test-namespace"
    assert loaded.security_layer.credential_state_backend.fallback_to_files is True
    assert loaded.security_layer.credential_catalog.default_write_source == "bitwarden"
    assert loaded.security_layer.credential_catalog.secret_cache_ttl_seconds == 0
    assert loaded.security_layer.bitwarden_server_url == "https://vault.example.test"
    assert loaded.security_layer.sealbox.manage_service is False
    assert loaded.security_layer.sealbox.service_url == "https://sealbox.example.test"
    assert loaded.security_layer.sealbox.store_path == "sealbox/custom.db"
    assert loaded.security_layer.sealbox.root_token_file == "sealbox/root-token"
    assert loaded.security_layer.sealbox.tenant_material_dir == "sealbox/tenant-material"
    assert loaded.activity_collector.base_url == "http://collector.example.test"
    assert loaded.activity_collector.connect_timeout_seconds == 0.5
    assert loaded.activity_collector.request_timeout_seconds == 4.5
    assert loaded.activity_collector.batch_max_events == 7
    assert loaded.activity_collector.flush_interval_seconds == 0.5
    assert loaded.activity_collector.max_buffered_events == 77
    assert loaded.activity_collector.drop_when_unavailable is False
    assert loaded.activity_collector.bind_host == "0.0.0.0"
    assert loaded.activity_collector.bind_port == 9875
    assert loaded.activity_collector.user_url_path == "/events"
    assert loaded.activity_collector.admin_url_path == "/admin-events"
    assert loaded.activity_collector.otel_trace_base_url == "http://traces.example.test"
    assert loaded.activity_collector.storage.sqlite.path == str(instance_root / "dbs" / "custom_activity.db")
    assert loaded.gateway.storage.sqlite.path == str(instance_root / "dbs" / "gateway_state.db")
    assert {
        agent.named_agent_type: agent.count
        for agent in loaded.gateway.startup_agents
    } == {
        "PersonalAdminAgent": 1,
        "ResearchComparisonAgent": 2,
        "HomeErrandsAgent": 1,
        "MemReviewAgent": 2,
    }
    assert loaded.voice.enabled is True
    assert loaded.voice.response_mode == "text_only"
    assert loaded.voice.input_enabled is True
    assert loaded.voice.output_enabled is False
    assert loaded.interactive_apps.telegram.allowed_user_ids == ["111", "222"]
    assert loaded.interactive_apps.telegram.allowed_chat_ids == ["-100123", "-100456"]
    assert loaded.interactive_apps.telegram.rich_messages is False
    assert loaded.interactive_apps.discord.allowed_user_ids == ["333", "444"]
    assert loaded.interactive_apps.discord.allowed_channel_ids == ["555", "666"]
    assert loaded.interactive_apps.signal.enabled is True
    assert loaded.interactive_apps.signal.base_url == "http://signal.example.test:8080"
    assert loaded.interactive_apps.signal.account == "+15550001111"
    assert loaded.interactive_apps.signal.allowed_sender_ids == ["+15551234567"]
    assert loaded.interactive_apps.signal.allowed_group_ids == ["group.signal"]
    assert loaded.interactive_apps.signal.group_policy == "mention"
    assert loaded.interactive_apps.signal.mention_markers == ["@Ava"]
    assert loaded.interactive_apps.signal.poll_timeout_seconds == 3.5
    assert loaded.interactive_apps.signal.max_messages_per_poll == 25
    assert loaded.interactive_apps.signal.drop_pending_messages_on_startup is True
    assert loaded.interactive_apps.photon.enabled is True
    assert loaded.interactive_apps.photon.project_id == "photon-project"
    assert loaded.interactive_apps.photon.allowed_sender_ids == ["imessage:+15551234567"]
    assert loaded.interactive_apps.photon.allowed_group_ids == ["photon-group"]
    assert loaded.interactive_apps.photon.group_policy == "mention"
    assert loaded.interactive_apps.photon.mention_markers == ["@Ava"]
    assert loaded.interactive_apps.internal_website.docs_root == "user_docs/site"
    assert loaded.interactive_apps.internal_website.skills_dir == "skills"
    assert loaded.layout.published_sites_dir == instance_root.resolve() / "state" / "published_sites"
    assert "WEB_CHAT_AUTH_TOKEN=uaweb_test_token" in env_text
    # Model keys and the Brave key are never written to team.env (a variable
    # there would override every key saved later): they wait in the private
    # hand-over file until the gateway hands them to the broker.
    for secret in ("BRAVE_SEARCH_API_KEY", "brave-secret", "EMBEDDING_API_KEY", "embedding-secret", "provider-token"):
        assert secret not in env_text
    handover_path = loaded.layout.onboarding_account_keys_path
    handover = json.loads(handover_path.read_text(encoding="utf-8"))
    assert handover["keys"] == {"http:brave-search": "brave-secret"}
    model_keys = {address: (entry["kind"], entry["value"]) for address, entry in handover["model_keys"].items()}
    assert model_keys["https://embeddings.example.test"] == ("openai_compatible", "embedding-secret")
    assert "provider-token" in {value for _kind, value in model_keys.values()}
    assert (handover_path.stat().st_mode & 0o777) == 0o600
    assert "CRAWL4AI_MCP_SERVER_URL=http://crawl4ai.example.test/mcp/sse" in env_text
    assert "CRAWL4AI_BASE_URL=" not in env_text
    assert "POSTGRES_DSN=postgresql://ua:secret@postgres.example.test:5432/ua" in env_text
    assert "SEARXNG_BASE_URL=https://searxng.example.test" in env_text
    assert "SEARXNG_VERIFY_TLS=false" in env_text
    assert "SEARXNG_TIMEOUT_SECONDS=9" in env_text
    assert "SEARXNG_DEFAULT_NUM_RESULTS=12" in env_text
    assert "PHOTON_PROJECT_ID=photon-project" in env_text
    assert "PHOTON_PROJECT_SECRET=photon-secret" in env_text
    assert "ACTIVITY_COLLECTOR_USER_TOKEN=acu_uploaded" in env_text
    assert "ACTIVITY_COLLECTOR_ADMIN_TOKEN=" in env_text
    assert "ACTIVITY_COLLECTOR_INGEST_TOKEN=" in env_text


@pytest.mark.asyncio
async def test_fresh_onboarding_imports_current_sealbox_config_and_seeds_owner(tmp_path: Path) -> None:
    """Current Sealbox settings are imported; the removed single-tenant key files are listed, not kept."""
    instance_root = tmp_path / "instance"
    service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(instance_root),
            restart_on_complete=False,
        )
    )
    config_yaml = """
schema_version: 1
agent:
  default_team_id: team_legacy
  default_request_timezone: America/Chicago
security_layer:
  mode: broker
  sealbox:
    enabled: true
    manage_service: true
    auto_initialize: true
    root_token_file: migrated/root-token
    legacy_public_key_file: migrated/public-key.pem
    legacy_private_key_file: migrated/private-key.pem
  credential_catalog:
    database_path: migrated/credential_catalog.db
    path: credential_bindings.yaml
    legacy_owner_canonical_user_id: first-admin
"""

    async with TestClient(TestServer(service.build_app())) as client:
        import_response = await client.post(
            "/api/onboarding/import-config",
            json={"filename": "config.yaml", "content": config_yaml},
        )
        imported = await import_response.json()
        settings = imported["settings"]
        complete_response = await client.post(
            "/api/onboarding/complete",
            json={
                "instance_name": "instance_legacy",
                "team_id": settings["team_id"],
                "assistant_name": "Nova",
                "user_display_name": "First Admin",
                "timezone": settings["timezone"],
                "model_provider": "OpenAI Compatible",
                "model_id": "test-model",
                "web_chat_auth_token": "uaweb_test_token",
                "generate_internal_credentials": False,
                "security_layer": settings["security_layer"],
            },
        )

    assert import_response.status == 200
    sealbox_settings = settings["security_layer"]["sealbox"]
    assert sealbox_settings["root_token_file"] == "migrated/root-token"
    assert not {"legacy_public_key_file", "legacy_private_key_file"} & sealbox_settings.keys()
    skipped = {item["path"]: item["reason"] for item in imported["skipped"]}
    for removed in ("legacy_public_key_file", "legacy_private_key_file"):
        assert "Removed in this version" in skipped[f"security_layer.sealbox.{removed}"]
    catalog_settings = settings["security_layer"]["credential_catalog"]
    assert catalog_settings["database_path"] == "migrated/credential_catalog.db"
    assert not {"path", "legacy_owner_canonical_user_id"} & catalog_settings.keys()
    for removed in ("path", "legacy_owner_canonical_user_id"):
        assert "Removed in this version" in skipped[f"security_layer.credential_catalog.{removed}"]
    assert sealbox_settings["api_version"] == "v2"
    assert complete_response.status == 200

    config = GatewayInstanceConfig.load(instance_root / "instance_config.yaml")
    assert config.security_layer.sealbox.root_token_file == "migrated/root-token"
    assert config.security_layer.sealbox.api_version == "v2"
    assert config.security_layer.credential_catalog.database_path == "migrated/credential_catalog.db"

    storage_settings = config.resolve_state_storage_settings(env={})
    store = GatewayStateStore(
        storage_settings.sqlite_path or "",
        storage_settings=storage_settings,
    )
    memberships = store.list_team_memberships(config.user.canonical_user_id, status="active")
    assert [(membership.team_id, membership.role) for membership in memberships] == [
        ("team_legacy", "owner")
    ]


@pytest.mark.asyncio
async def test_onboarding_web_service_imports_instance_config_yaml(tmp_path: Path) -> None:
    instance_root = tmp_path / "source"
    config = GatewayInstanceConfig.create(
        instance_name="imported",
        instance_root=str(instance_root),
        team_id="team_imported",
        timezone="Asia/Tokyo",
        display_name="Riley",
        assistant_name="Nova",
    )
    config.user.role = "Engineering lead"
    config.user.initial_context = "Prefers detailed vehicle comparisons."
    config.llm.provider = "litellm"
    config.llm.model_id = "custom-model"
    config.llm.litellm_api_base = "https://llm.example.test/v1"
    config.llm.supports_image_input = True
    config.llm.supports_audio_input = False
    config.llm.supports_file_input = True
    config.llm.model_capabilities = {
        "litellm": {
            "custom-model": {
                "supports_image_input": True,
                "supports_audio_input": False,
                "supports_file_input": True,
            }
        }
    }
    config.delivery.quiet_hours.enabled = False
    config.voice.enabled = True
    config.voice.response_mode = "text_only"
    config.interactive_apps.telegram.enabled = True
    config.interactive_apps.telegram.allowed_user_ids = ["67890"]
    config.interactive_apps.telegram.allowed_chat_ids = ["12345"]
    config.interactive_apps.telegram.rich_messages = False
    config.interactive_apps.discord.enabled = True
    config.interactive_apps.discord.allowed_user_ids = ["24680"]
    config.interactive_apps.discord.allowed_channel_ids = ["13579"]
    config.interactive_apps.signal.enabled = True
    config.interactive_apps.signal.base_url = "http://signal.example.test:8080"
    config.interactive_apps.signal.account = "+15550001111"
    config.interactive_apps.signal.allowed_sender_ids = ["+15551234567"]
    config.interactive_apps.signal.allowed_group_ids = ["group.signal"]
    config.interactive_apps.signal.mention_markers = ["@Nova"]
    config_path = tmp_path / "instance_config.yaml"
    config.save(config_path)
    service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(tmp_path / "target"),
            restart_on_complete=False,
        )
    )

    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post(
            "/api/onboarding/import-config",
            json={"filename": "instance_config.yaml", "content": config_path.read_text(encoding="utf-8")},
        )
        payload = await response.json()

    assert response.status == 200
    assert payload["kind"] == "instance_config"
    settings = payload["settings"]
    # The new instance keeps its own folder; the old one is listed as not imported.
    assert "instance_root" not in settings
    assert "workspace_dir" not in settings
    skipped = {item["path"]: item["reason"] for item in payload["skipped"]}
    assert "own folder" in skipped["instance_root"]
    assert settings["team_id"] == "team_imported"
    assert settings["timezone"] == "Asia/Tokyo"
    assert settings["user_display_name"] == "Riley"
    assert settings["user_role"] == "Engineering lead"
    assert settings["user_context"] == "Prefers detailed vehicle comparisons."
    assert settings["assistant_name"] == "Nova"
    assert settings["model_provider"] == "OpenAI Compatible"
    assert settings["model_endpoint"] == "https://llm.example.test/v1"
    assert settings["supports_image_input"] is True
    assert settings["supports_audio_input"] is False
    assert settings["supports_file_input"] is True
    assert settings["model_capabilities"]["litellm"]["custom-model"] == {
        "supports_image_input": True,
        "supports_audio_input": False,
        "supports_file_input": True,
    }
    assert settings["quiet_enabled"] is False
    assert settings["voice_response_mode"] == "text_only"
    assert not set(REMOVED_TOOL_POLICY_KEYS) & settings.keys()
    assert settings["telegram_enabled"] is True
    assert settings["telegram_allowed_user_ids"] == ["67890"]
    assert settings["telegram_allowed_chat_ids"] == ["12345"]
    assert settings["telegram_rich_messages"] is False
    assert settings["discord_enabled"] is True
    assert settings["discord_allowed_user_ids"] == ["24680"]
    assert settings["discord_allowed_channel_ids"] == ["13579"]
    assert settings["signal_enabled"] is True
    assert settings["signal_base_url"] == "http://signal.example.test:8080"
    assert settings["signal_account"] == "+15550001111"
    assert settings["signal_allowed_sender_ids"] == ["+15551234567"]
    assert settings["signal_allowed_group_ids"] == ["group.signal"]
    assert settings["signal_group_policy"] == "mention"
    assert settings["signal_mention_markers"] == ["@Nova"]


@pytest.mark.asyncio
async def test_provider_test_handler_logs_sanitized_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fake_test_provider_connection(check) -> provider_test.ProviderTestResult:
        return provider_test.ProviderTestResult(
            ok=False,
            provider=check.provider,
            message="Could not reach the configured API Base URL: [Errno 111] Connection refused",
        )

    monkeypatch.setattr(
        "assistant_gateway.onboarding_web.provider_process.run_provider_check",
        fake_test_provider_connection,
    )
    service = OnboardingWebService(
        OnboardingWebSettings(
            instance_root=str(tmp_path / "instance"), restart_on_complete=False
        )
    )
    caplog.set_level("WARNING", logger="assistant_gateway.onboarding_web.server")

    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post(
            "/api/provider-test",
            json={
                "provider": "OpenAI Compatible",
                "endpoint": "https://url-user:url-secret@example.test/v1?key=query-secret",
                "token": "token-secret",
                "model": "openrouter/deepseek/deepseek-v4.1-flash",
            },
        )

    assert response.status == 502
    assert "event=onboarding_provider_test_failed" in caplog.text
    assert "provider=OpenAI Compatible" in caplog.text
    assert "endpoint_host=example.test" in caplog.text
    assert "endpoint_path=/v1" in caplog.text
    assert "Connection refused" in caplog.text
    assert "url-secret" not in caplog.text
    assert "query-secret" not in caplog.text
    assert "token-secret" not in caplog.text


def test_openai_provider_connection_uses_responses_reasoning_and_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, exc_type, exc, traceback) -> None:  # type: ignore[no-untyped-def]
            return None

        def read(self, _limit: int = -1) -> bytes:
            return (
                'event: response.output_text.delta\n'
                'data: {"type":"response.output_text.delta","delta":"I\'m connected and ready to go!"}\n\n'
                'event: response.completed\n'
                'data: {"type":"response.completed","response":{"id":"response-test"}}\n\n'
            ).encode("utf-8")

    def fake_urlopen(request, timeout):  # type: ignore[no-untyped-def]
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr(connection_test.urllib_request, "urlopen", fake_urlopen)

    result = provider_test.test_provider_connection(
        provider="OpenAI",
        endpoint="https://example.test/v1",
        token="secret-token",
        model="gpt-5.6-luna",
        reasoning_effort="medium",
        reasoning_summary="auto",
    )

    assert result.ok is True
    assert result.sample == "I'm connected and ready to go!"
    assert captured["url"] == "https://example.test/v1/responses"
    assert captured["body"] == {
        "model": "gpt-5.6-luna",
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Reply to me: 'I'm connected and ready to go!'",
                    }
                ],
            }
        ],
        "max_output_tokens": connection_test.CONNECTION_TEST_MAX_OUTPUT_TOKENS,
        "tools": [connection_test.CONNECTION_TEST_RESPONSES_TOOL],
        "reasoning": {"effort": "medium", "summary": "auto"},
        "stream": True,
        "store": False,
    }


def _sharing_service(tmp_path: Path) -> OnboardingWebService:
    return OnboardingWebService(
        OnboardingWebSettings(host="127.0.0.1", port=18090, instance_root=str(tmp_path / "instance"), restart_on_complete=False)
    )


def _finalize_answers(**extra: object) -> dict[str, object]:
    return {
        "instance_name": "instance_ava",
        "team_id": "team_ava",
        "assistant_name": "Ava",
        "model_endpoint": "https://openrouter.ai/api/v1",
        "model_token": "provider-token",
        "model_id": "deepseek/deepseek-v4-flash",
        "web_chat_auth_token": "uaweb_test_token",
        "finalize_only": True,
        "website_enabled": True,
        "default_delivery_channel": "website",
        **extra,
    }


@pytest.mark.asyncio
async def test_sharing_off_makes_everything_private_and_a_fixed_service_is_refused(tmp_path: Path) -> None:
    from assistant_gateway.onboarding_account_keys import read_handover

    async with TestClient(TestServer(_sharing_service(tmp_path).build_app())) as client:
        off = await client.post(
            "/api/onboarding/complete", json=_finalize_answers(account_sharing={"share_with_team": False, "choices": {}})
        )
        handover = read_handover(tmp_path / "instance")
        refused = await client.post(
            "/api/onboarding/complete",
            json=_finalize_answers(account_sharing={"share_with_team": True, "choices": {"cli:google": "shared"}}),
        )
        refused_text = await refused.text()

    assert off.status == 200
    assert handover is not None and set(handover.sharing.values()) == {"private"}
    assert refused.status == 400
    assert "not services the team can share or keep private: cli:google" in refused_text


@pytest.mark.asyncio
async def test_onboarding_embedding_toggle_defaults_off_and_preserves_imported_endpoint(
    tmp_path: Path,
) -> None:
    """Default onboarding keeps embedding_enabled off; importing a file with api_base turns it on and preserves embedding settings."""
    from assistant_gateway.onboarding_engine import OnboardingTemplate, normalize_onboarding_answers

    # 1. Default template has provider/model_id defaults but no api_base -> toggle is off.
    default_template = OnboardingTemplate(team_id="team_default")
    default_answers = normalize_onboarding_answers({}, default_template)
    assert default_answers["embedding_enabled"] is False

    # 2. Template with explicit api_base -> toggle is on.
    configured_template = OnboardingTemplate(
        team_id="team_configured",
        embedding_api_base="https://embeddings.example.test/v1",
    )
    configured_answers = normalize_onboarding_answers({}, configured_template)
    assert configured_answers["embedding_enabled"] is True

    # 3. Bootstrap on a fresh instance reports embedding_enabled=False, and importing a legacy config
    # with retired memory_graph/sqlite.vector keys plus an embedding api_base reports the retired keys
    # as removed while keeping the embedding block through completion.
    instance_root = tmp_path / "instance"
    service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(instance_root),
            restart_on_complete=False,
        )
    )
    legacy_yaml = """schema_version: 20
instance_name: old_inst
instance_root: /srv/old
gateway:
  team_id: team_emb
user:
  timezone: UTC
agent:
  memory_graph_enabled: true
state:
  storage:
    backend: sqlite
    sqlite:
      path: dbs/task_history.db
      vector:
        enabled: true
        provider: sqlite_vec
        require_extension: true
embedding:
  provider: openai_compatible
  model_id: text-embedding-3-small
  api_base: https://embeddings.example.test/v1
  dimensions: 1536
"""
    async with TestClient(TestServer(service.build_app())) as client:
        bootstrap = await (await client.get("/api/bootstrap")).json()
        assert bootstrap["embedding_enabled"] is False

        import_resp = await client.post(
            "/api/onboarding/import-config",
            json={"filename": "instance_config.yaml", "content": legacy_yaml},
        )
        imported = await import_resp.json()
        assert import_resp.status == 200
        skipped = {item["path"]: item["reason"] for item in imported["skipped"]}
        assert "Removed in this version" in skipped["agent.memory_graph_enabled"]
        assert "Removed in this version" in skipped["state.storage.sqlite.vector"]
        settings = imported["settings"]
        assert settings["embedding_enabled"] is True
        assert settings["embedding"]["api_base"] == "https://embeddings.example.test/v1"

        complete_resp = await client.post(
            "/api/onboarding/complete",
            json=_finalize_answers(
                team_id=settings["team_id"],
                embedding_enabled=settings["embedding_enabled"],
                embedding_provider=settings["embedding"]["provider"],
                embedding_model_id=settings["embedding"]["model_id"],
                embedding_api_base=settings["embedding"]["api_base"],
                embedding_dimensions=settings["embedding"]["dimensions"],
            ),
        )
        assert complete_resp.status == 200

    loaded = GatewayInstanceConfig.load(instance_root / "instance_config.yaml")
    assert loaded.embedding.provider == "openai_compatible"
    assert loaded.embedding.model_id == "text-embedding-3-small"
    assert loaded.embedding.api_base == "https://embeddings.example.test/v1"
    assert loaded.embedding.dimensions == 1536


@pytest.mark.asyncio
async def test_onboarding_preserves_local_embedding_provider_on_import_and_bootstrap_enables_configured_base(
    tmp_path: Path,
) -> None:
    """Importing embedding.provider=local keeps embeddings on through completion, and /api/bootstrap reflects configured embedding.api_base."""
    from assistant_gateway.onboarding_engine import OnboardingTemplate, normalize_onboarding_answers
    from config_loader import CONFIG_SCHEMA_VERSION

    # 1. Local provider without api_base counts as configured.
    local_template = OnboardingTemplate(
        team_id="team_local",
        embedding_provider="local",
        embedding_api_base=None,
    )
    assert normalize_onboarding_answers({}, local_template)["embedding_enabled"] is True

    # 2. /api/bootstrap reports embedding_enabled=True when base_config sets embedding.api_base.
    base_cfg_path = tmp_path / "base_config.yaml"
    base_cfg_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "embedding": {
                    "provider": "openai_compatible",
                    "model_id": "text-embedding-3-small",
                    "api_base": "https://embeddings.example.test/v1",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    bootstrap_service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(tmp_path / "bootstrap_inst"),
            base_config=str(base_cfg_path),
            restart_on_complete=False,
        )
    )
    async with TestClient(TestServer(bootstrap_service.build_app())) as client:
        bootstrap = await (await client.get("/api/bootstrap")).json()
        assert bootstrap["embedding_enabled"] is True
        assert bootstrap["embedding"]["api_base"] == "https://embeddings.example.test/v1"

    # 3. Importing a legacy instance_config.yaml with memory_graph_enabled=true and
    #    embedding={provider: local, api_base: null} keeps embeddings enabled through completion.
    local_root = tmp_path / "local_inst"
    local_service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(local_root),
            restart_on_complete=False,
        )
    )
    legacy_local_yaml = """schema_version: 20
instance_name: old_local
instance_root: /srv/old_local
gateway:
  team_id: team_local
user:
  timezone: UTC
agent:
  memory_graph_enabled: true
embedding:
  provider: local
  model_id: harrier-oss-v1-0.6b
  api_base: null
"""
    async with TestClient(TestServer(local_service.build_app())) as client:
        import_resp = await client.post(
            "/api/onboarding/import-config",
            json={"filename": "instance_config.yaml", "content": legacy_local_yaml},
        )
        imported = await import_resp.json()
        assert import_resp.status == 200
        settings = imported["settings"]
        assert settings["embedding_enabled"] is True
        assert settings["embedding"]["provider"] == "local"
        assert settings["embedding"]["api_base"] is None

        complete_resp = await client.post(
            "/api/onboarding/complete",
            json=_finalize_answers(
                team_id=settings["team_id"],
                embedding_enabled=settings["embedding_enabled"],
                embedding_provider=settings["embedding"]["provider"],
                embedding_model_id=settings["embedding"]["model_id"],
                embedding_api_base=settings["embedding"]["api_base"],
            ),
        )
        assert complete_resp.status == 200

    loaded = GatewayInstanceConfig.load(local_root / "instance_config.yaml")
    assert loaded.embedding.provider == "local"
    assert loaded.embedding.model_id == "harrier-oss-v1-0.6b"
    assert loaded.embedding.api_base is None


def test_source_env_file_sanitizes_dot_and_traversal_filenames_and_cleans_up_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = OnboardingWebService(
        OnboardingWebSettings(instance_root=str(tmp_path / "instance"))
    )

    for bad_name in ("..", ".", "dir/..", "..\\..", "bad\x00name.env"):
        env_path_str, temp_dir = service._source_env_file(
            {"source_env_content": "FOO=bar\n", "source_env_filename": bad_name}
        )
        assert env_path_str is not None and temp_dir is not None
        try:
            env_path = Path(env_path_str).resolve()
            temp_root = Path(temp_dir.name).resolve()
            assert env_path.parent == temp_root
            assert env_path.read_text(encoding="utf-8") == "FOO=bar\n"
        finally:
            temp_dir.cleanup()

    created_dirs: list[Path] = []
    real_write_text = Path.write_text

    def _failing_write(self: Path, *args, **kwargs):
        created_dirs.append(self.parent)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", _failing_write)
    try:
        with pytest.raises(OSError, match="disk full"):
            service._source_env_file(
                {"source_env_content": "FOO=bar\n", "source_env_filename": "team.env"}
            )
    finally:
        monkeypatch.setattr(Path, "write_text", real_write_text)

    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()
