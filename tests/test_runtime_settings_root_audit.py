"""Targeted regression tests for runtime_settings, deploy/searxng, and root runtime helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

import strands_main
from reply_routing_trace import is_reply_routing_trace_enabled
from runtime_settings.appearance import (
    DarkMetalAppearanceSettings,
    OnboardingAppearanceSettings,
)
from runtime_settings.deployment_environment import apply_deployment_environment
from runtime_settings.environment import _apply_env_overrides
from runtime_settings.execution import (
    ExecutionArtifactStoreSettings,
    ExecutionControlRunnerSettings,
    ExecutionSSHSettings,
    ExecutionSSHTargetSettings,
)
from runtime_settings.governance import (
    MAX_RETENTION_DAYS,
    RowRetentionSettings,
    ToolPolicySettings,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.instance_secrets import uses_local_nats_endpoint
from runtime_settings.mcp import MCPHostingSettings, MCPSettings
from runtime_settings.models import (
    AgentTypeLLMOverrideSettings,
    InstanceEmbeddingSettings,
    InstanceLLMSettings,
    OpenAICodexModelDiscoverySettings,
    OpenAICodexSettings,
    System1Settings,
    XAIOAuthSettings,
)
from runtime_settings.network import (
    compose_public_base_url,
    rewrite_url_to_public_base,
    website_base_url,
)
from runtime_settings.security import (
    CredentialCatalogSettings,
    OpenShellSecuritySettings,
    SealboxSecuritySettings,
    SecurityLayerSettings,
    security_layer_mode,
)
from runtime_settings.services import Crawl4AIServiceSettings, SearXNGServiceSettings
from runtime_settings.telemetry import ActivityCollectorSettings
from runtime_settings.transport import (
    NatsTlsSettings,
    TransportSettings,
    reject_plaintext_remote_nats_config,
    reject_plaintext_remote_nats_env_vars,
)
from runtime_settings.values import _normalize_positive_int
from runtime_settings.voice import VoiceSettings
from runtime_settings.worker_pools import (
    ProgressNoticeSettings,
    ProviderLimitSettings,
    WorkerPoolsConfig,
    move_worker_capacity_settings,
)
from runtime_settings.workspace import WorkspaceSkillInstallationSettings
from time_presentation import format_user_date, format_user_timestamp
from topic_tags import (
    TopicTagInputError,
    contains_secret_pattern,
    normalize_topic_tag,
    sanitize_turn_signal_flags,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# values.py & numeric strictness across runtime_settings models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_int", [True, False, 1.5, 2.0, "1.5", "²", "nan"])
def test_normalize_positive_int_rejects_bools_floats_and_non_ascii_digits(bad_int: object) -> None:
    with pytest.raises(ValueError):
        _normalize_positive_int(bad_int, field_name="test.limit", min_value=0)


def test_strict_int_and_finite_float_validation_across_settings_models() -> None:
    # Execution settings
    with pytest.raises(ValidationError):
        ExecutionControlRunnerSettings(max_concurrent_jobs=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionControlRunnerSettings(lease_ttl_seconds=1.9)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionArtifactStoreSettings(maximum_artifact_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionSSHSettings(lease_ttl_seconds="+-5")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionSSHTargetSettings(
            target_id="prod",
            host="10.0.0.2",
            port=True,  # type: ignore[arg-type]
            username="ops",
            host_key_algorithm="ssh-ed25519",
            host_key_fingerprint="SHA256:abcdefghijklmnop",
            credential_binding_id="cred-1",
            identity_file="/tmp/id_ed25519",
            known_hosts_file="/tmp/known_hosts",
        )
    with pytest.raises(ValidationError):
        ExecutionSSHTargetSettings(
            target_id="prod",
            host="10.0.0.2",
            port=22,
            username="ops",
            host_key_algorithm="ssh-ed25519",
            host_key_fingerprint="SHA256:abcdefghijklmnop",
            credential_binding_id="cred-1",
            identity_file="/tmp/id\nProxyCommand=evil",
            known_hosts_file="/tmp/known_hosts",
        )

    # Governance retention bounds & bool rejection
    with pytest.raises(ValidationError):
        ToolPolicySettings(scratch_retention_days=MAX_RETENTION_DAYS + 1)
    with pytest.raises(ValidationError):
        ToolPolicySettings(output_retention_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RowRetentionSettings(audit_history_days=True)  # type: ignore[arg-type]

    # Workspace skill installation
    with pytest.raises(ValidationError):
        WorkspaceSkillInstallationSettings(safe_max_score=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WorkspaceSkillInstallationSettings(scanner_timeout_seconds=15.9)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WorkspaceSkillInstallationSettings(scanner_executable="skillspector\n--evil")

    # Services, telemetry, voice, MCP, appearance, worker pools
    with pytest.raises(ValidationError):
        SearXNGServiceSettings(default_num_results=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ActivityCollectorSettings(bind_port=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ActivityCollectorSettings(batch_max_events=True)  # type: ignore[arg-type]
    for bad_timeout in (float("nan"), float("inf"), True, -1.0, 0.0):
        with pytest.raises(ValidationError):
            VoiceSettings(connect_timeout_seconds=bad_timeout)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VoiceSettings(tts_bit_rate=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MCPSettings(load_retry_window_minutes=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MCPHostingSettings(bind_host="   ")
    with pytest.raises(ValidationError):
        DarkMetalAppearanceSettings(shine=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        OnboardingAppearanceSettings(polygon_seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ProviderLimitSettings(max_retries=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ProgressNoticeSettings(min_tasks=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WorkerPoolsConfig(default_max_workers_per_type=True)  # type: ignore[arg-type]

    # move_worker_capacity_settings must not treat bool as an int ceiling
    doc: dict[str, Any] = {"agent": {"worker_pools": {"max_total_workers_per_team": True}}}
    notes = move_worker_capacity_settings(doc)
    assert notes == []
    assert "max_workers_per_type_ceiling" not in doc["agent"]["worker_pools"]


# ---------------------------------------------------------------------------
# network.py & services.py URL validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_origin",
    [
        "https://@example.com",
        "https://:@example.com",
        "https://example.com:99999",
        "https://example.com:abc",
        "https://example.com\r\nX-Test: 1",
    ],
)
def test_compose_public_base_url_rejects_empty_userinfo_bad_ports_and_control_chars(
    bad_origin: str,
) -> None:
    with pytest.raises(ValueError):
        compose_public_base_url(bad_origin, None)


@pytest.mark.parametrize("bad_port", [True, False, 8080.5])
def test_compose_public_base_url_rejects_bool_and_float_ports(bad_port: Any) -> None:
    with pytest.raises(ValueError):
        compose_public_base_url("https://example.com", bad_port)


def test_rewrite_url_to_public_base_prefixes_relative_paths_safely() -> None:
    assert (
        rewrite_url_to_public_base("foo/bar?x=1#top", public_base_url="https://example.com")
        == "https://example.com/foo/bar?x=1#top"
    )


def test_website_base_url_rejects_invalid_port_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERNAL_WEBSITE_BASE_URL", raising=False)
    monkeypatch.setenv("NETWORK_PUBLIC_ORIGIN", "https://example.com")
    monkeypatch.setenv("INTERNAL_WEBSITE_PUBLIC_PORT", "99999")
    with pytest.raises(ValueError):
        website_base_url()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://@searxng:8080",
        "http://searxng:99999",
        "http://searxng:notaport",
    ],
)
def test_internal_service_urls_reject_empty_userinfo_and_invalid_ports(bad_url: str) -> None:
    with pytest.raises(ValidationError):
        SearXNGServiceSettings(base_url=bad_url)
    with pytest.raises(ValidationError):
        Crawl4AIServiceSettings(base_url=bad_url)


# ---------------------------------------------------------------------------
# transport.py, deployment_environment.py, environment.py, instance_secrets.py
# ---------------------------------------------------------------------------


def test_nats_tls_policy_rejects_comma_separated_plaintext_in_nats_url() -> None:
    bypass_url = "tls://nats.example.com:4222,nats://evil.example.com:4222"
    with pytest.raises(ValueError, match="Plaintext NATS endpoint"):
        reject_plaintext_remote_nats_env_vars({"NATS_URL": bypass_url})
    with pytest.raises(ValueError, match="Plaintext NATS endpoint"):
        reject_plaintext_remote_nats_config({"transport": {"nats_url": bypass_url}})
    with pytest.raises(ValidationError):
        TransportSettings(nats_url=bypass_url)


def test_reject_plaintext_remote_nats_config_fails_closed_on_malformed_types() -> None:
    with pytest.raises(ValueError, match="transport must be a mapping"):
        reject_plaintext_remote_nats_config({"transport": "nats://evil.example.com:4222"})
    with pytest.raises(ValueError, match="transport.nats_servers must be a list"):
        reject_plaintext_remote_nats_config({"transport": {"nats_servers": "nats://evil.example.com:4222"}})


def test_transport_settings_rejects_non_finite_negative_and_bool_values() -> None:
    with pytest.raises(ValidationError):
        TransportSettings(ack_wait_seconds=float("nan"))
    with pytest.raises(ValidationError):
        TransportSettings(process_consumer_inactive_threshold_seconds=float("inf"))
    with pytest.raises(ValidationError):
        TransportSettings(duplicate_window_seconds=-1.0)
    with pytest.raises(ValidationError):
        TransportSettings(work_max_age_seconds=float("nan"))
    with pytest.raises(ValidationError):
        TransportSettings(max_deliver=0)
    with pytest.raises(ValidationError):
        TransportSettings(max_deliver=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NatsTlsSettings(ca_cert_path=True)  # type: ignore[arg-type]
    # JetStream unlimited max_deliver (-1) remains valid.
    assert TransportSettings(max_deliver=-1).max_deliver == -1


def test_deployment_environment_validates_booleans_origins_mtls_and_ports(tmp_path: Path) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="dep-test",
        instance_root=str(tmp_path / "inst"),
        team_id="team_dep",
        timezone="UTC",
    )

    # Typo in NATS_TLS_CHECK_HOSTNAME must raise, never silently disable hostname verification.
    with pytest.raises(ValueError, match="Invalid boolean"):
        apply_deployment_environment(config.model_copy(deep=True), {"NATS_TLS_CHECK_HOSTNAME": "ture"})

    with pytest.raises(ValueError, match="public_origin"):
        apply_deployment_environment(
            config.model_copy(deep=True),
            {"NETWORK_PUBLIC_ORIGIN": "https://user:pass@evil.example.com/path"},
        )

    with pytest.raises(ValueError, match="must be set together for mTLS"):
        apply_deployment_environment(
            config.model_copy(deep=True),
            {"NATS_TLS_CLIENT_CERT": str(tmp_path / "client.pem")},
        )

    with pytest.raises(ValueError, match="NATS_ACK_WAIT_SECONDS"):
        apply_deployment_environment(config.model_copy(deep=True), {"NATS_ACK_WAIT_SECONDS": "nan"})

    with pytest.raises(ValueError, match="INTERNAL_WEBSITE_BIND_PORT"):
        apply_deployment_environment(config.model_copy(deep=True), {"INTERNAL_WEBSITE_BIND_PORT": "99999"})


def test_apply_env_overrides_rejects_invalid_boolean_typos(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_var in (
        "SECURE_TOOL_BROKER_SEALBOX_ENABLED",
        "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_FALLBACK_TO_FILES",
        "ACTIVITY_COLLECTOR_DROP_WHEN_UNAVAILABLE",
        "OTEL_ENABLED",
    ):
        monkeypatch.setenv(env_var, "ture")
        try:
            with pytest.raises(ValueError, match="Invalid boolean"):
                _apply_env_overrides({}, ignore_nats_env=True)
        finally:
            monkeypatch.delenv(env_var, raising=False)


def test_uses_local_nats_endpoint_sanitizes_malformed_url_without_leaking_credentials() -> None:
    with pytest.raises(ValueError, match="missing a readable host") as exc_info:
        uses_local_nats_endpoint(
            SimpleNamespace(transport=SimpleNamespace(nats_servers=[], nats_url="")),  # type: ignore[arg-type]
            {"NATS_URL": "nats://user:SUPERSECRET@[bad"},
        )
    assert "SUPERSECRET" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# security.py & models.py
# ---------------------------------------------------------------------------


def test_security_settings_reject_traversal_bad_ports_bools_and_removed_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError):
        OpenShellSecuritySettings(workspace_mount="/workspace/../../etc")
    with pytest.raises(ValidationError):
        OpenShellSecuritySettings(gateway_bind_port=-1)
    with pytest.raises(ValidationError):
        OpenShellSecuritySettings(gateway_ready_timeout_seconds=0)
    with pytest.raises(ValidationError):
        OpenShellSecuritySettings(provision_timeout_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CredentialCatalogSettings(openshell_binding_ttl_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CredentialCatalogSettings(secret_cache_ttl_seconds=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SealboxSecuritySettings(bind_port=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SealboxSecuritySettings(ready_timeout_seconds=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SecurityLayerSettings(broker_public_port=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SecurityLayerSettings(tool_setup_recheck_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SecurityLayerSettings(bitwarden_server_url="https://bw.example.com:99999")
    with pytest.raises(ValidationError):
        SecurityLayerSettings(bitwarden_server_url="https://@bw.example.com")

    monkeypatch.setenv("SECURITY_LAYER_MODE", "")
    assert security_layer_mode() == "broker"
    monkeypatch.setenv("SECURITY_LAYER_MODE", "disabled")
    with pytest.raises(ValueError, match="has been removed"):
        security_layer_mode()


def test_model_settings_reject_nan_inf_bool_and_invalid_xai_urls() -> None:
    for bad_timeout in (float("nan"), float("inf"), True, 0, -5):
        with pytest.raises(ValidationError):
            InstanceLLMSettings(request_timeout_seconds=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            AgentTypeLLMOverrideSettings(model_call_timeout_seconds=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            InstanceEmbeddingSettings(timeout_seconds=bad_timeout)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        InstanceLLMSettings(temperature=float("nan"))
    with pytest.raises(ValidationError):
        InstanceLLMSettings(context_window_tokens=-1)
    with pytest.raises(ValidationError):
        InstanceEmbeddingSettings(dimensions=0)
    with pytest.raises(ValidationError):
        OpenAICodexSettings(refresh_timeout_seconds=float("inf"))
    with pytest.raises(ValidationError):
        OpenAICodexModelDiscoverySettings(cache_ttl_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        System1Settings(timeout_ms=500.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        XAIOAuthSettings(base_url="https://@api.x.ai")
    with pytest.raises(ValidationError):
        XAIOAuthSettings(base_url="https://api.x.ai:99999")
    with pytest.raises(ValidationError):
        XAIOAuthSettings(base_url="https://api.x.ai/v1?x=1")
    with pytest.raises(ValidationError):
        XAIOAuthSettings(refresh_timeout_seconds=float("inf"))


# ---------------------------------------------------------------------------
# deploy/searxng/settings.yml & root helpers
# ---------------------------------------------------------------------------


def test_deploy_searxng_settings_disables_image_proxy() -> None:
    settings_path = REPO_ROOT / "deploy" / "searxng" / "settings.yml"
    data = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    assert data["server"]["image_proxy"] is False


def test_time_presentation_handles_overflow_naive_tzinfo_lowercase_z_and_bad_types() -> None:
    class _NoOffsetTz(tzinfo):
        def utcoffset(self, dt: datetime | None) -> None:
            return None

        def dst(self, dt: datetime | None) -> None:
            return None

        def tzname(self, dt: datetime | None) -> None:
            return None

    # Overflow converting datetime.min UTC to negative offset returns Unavailable instead of raising.
    min_utc = datetime(1, 1, 1, 0, 0, tzinfo=timezone.utc)
    assert format_user_timestamp(min_utc, timezone_name="America/New_York") == "Unavailable"
    assert format_user_date(min_utc, timezone_name="America/New_York") == "Unavailable"

    # tzinfo returning utcoffset()=None is naive and must be treated as UTC, not OS local timezone.
    naive_custom = datetime(2026, 11, 3, 15, 4, 5, tzinfo=_NoOffsetTz())
    assert format_user_timestamp(naive_custom, timezone_name="UTC") == "Nov 3, 2026 at 3:04:05 PM UTC"

    # Lowercase 'z' suffix parses cleanly; non-string/non-datetime fails cleanly to Unavailable.
    assert format_user_timestamp("2026-11-03T15:04:05z", timezone_name="UTC") == "Nov 3, 2026 at 3:04:05 PM UTC"
    assert format_user_timestamp(12345, timezone_name="UTC") == "Unavailable"  # type: ignore[arg-type]


def test_topic_tags_secret_detection_and_boolean_signal_coercion() -> None:
    # Uppercase SK-ANT / XAI and real hyphenated Slack & Stripe tokens must be rejected.
    for secret in (
        "SK-ANT-1234567890abcd",
        "SK-PROJ-abcdefghijkl",
        "XAI-1234567890abcdef",
        "xoxb-123456789012-abcdefghijkl",
        "sk_live_abcdefghijkl1234",
    ):
        assert contains_secret_pattern(secret), secret
        with pytest.raises(TopicTagInputError):
            normalize_topic_tag(secret, reject_secrets=True)

    # Ordinary hyphenated English term still passes.
    assert normalize_topic_tag("sk-learn-pipeline-tuning", reject_secrets=True) == "sk-learn-pipeline-tuning"

    # String false values must not coerce to True via bool("false").
    sanitized = sanitize_turn_signal_flags(
        {
            "is_ephemeral_chatter": "false",
            "has_decision_or_change": "0",
            "has_open_loop": "yes",
            "possible_retraction": 1,
        }
    )
    assert sanitized == {
        "is_ephemeral_chatter": False,
        "has_decision_or_change": False,
        "has_open_loop": True,
        "possible_retraction": True,
    }


def test_reply_routing_trace_dict_enabled_parses_boolean_strings() -> None:
    assert is_reply_routing_trace_enabled({"reply_routing_trace": {"enabled": "false"}}) is False
    assert is_reply_routing_trace_enabled({"reply_routing_trace": {"enabled": "0"}}) is False
    assert is_reply_routing_trace_enabled({"reply_routing_trace": {"enabled": "off"}}) is False
    assert is_reply_routing_trace_enabled({"reply_routing_trace": {"enabled": "true"}}) is True
    assert is_reply_routing_trace_enabled({"reply_routing_trace": {"enabled": True}}) is True


def test_strands_main_rejects_malformed_snapshot_tasks_field_with_runtime_error() -> None:
    rows = [SimpleNamespace(updated_at=None, runtime_state_json=json.dumps({"tasks": "not-a-list"}))]
    with pytest.raises(RuntimeError, match="JSON array"):
        strands_main._resolve_operator_target_task_id(rows, None)

    rows_non_dict_entry = [
        SimpleNamespace(updated_at=None, runtime_state_json=json.dumps({"tasks": ["str-entry"]}))
    ]
    with pytest.raises(RuntimeError, match="No tasks were present"):
        strands_main._resolve_operator_target_task_id(rows_non_dict_entry, None)
