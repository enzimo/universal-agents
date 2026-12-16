"""Deployment details applied in memory to the saved instance configuration.

Owner's decision (2026-09-29): every process runs from one saved settings
file, ``<instance_root>/instance_config.yaml``. What a deployment supplies for
its own services (the Docker bundle's NATS server, an operator's NATS
credentials, the public origin, the website's listener) arrives as environment
variables and is applied here, when a process loads its configuration
(``GatewayInstanceConfig.load_for_process``). Nothing here is ever saved: code
that writes settings loads the file with ``GatewayInstanceConfig.load_saved``
and changes only its own fields. The bundle's PostgreSQL address is applied by
the storage resolvers (``storage.postgres_connection.BUNDLED_POSTGRES_ADDRESS_ENV``),
so every connection string is covered however it is read.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from runtime_settings.network import reject_removed_public_url_env_vars
from runtime_settings.security import normalize_api_request_user_agent
from runtime_settings.transport import (
    NATS_TLS_CA_CERT_ENV,
    NATS_TLS_CHECK_HOSTNAME_ENV,
    NATS_TLS_CLIENT_CERT_ENV,
    NATS_TLS_CLIENT_KEY_ENV,
    reject_plaintext_remote_nats_env_vars,
    reject_removed_nats_auth_env_vars,
    validate_nats_endpoints_tls_policy,
)

if TYPE_CHECKING:
    from assistant_gateway.config import GatewayInstanceConfig

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _flag(env: Mapping[str, str], name: str) -> bool | None:
    raw = str(env.get(name) or "").strip()
    return raw.lower() in _TRUE_VALUES if raw else None


def _resolve_tls_path(config: "GatewayInstanceConfig", raw_value: str) -> str | None:
    cleaned = str(raw_value or "").strip()
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        candidate = config.instance_root_path / candidate
    return str(candidate.resolve())


def _apply_transport(config: "GatewayInstanceConfig", env: Mapping[str, str]) -> None:
    transport = config.transport
    transport.type = "nats"
    if env.get("NATS_URL"):
        transport.nats_url = env["NATS_URL"]
        transport.nats_servers = [transport.nats_url]
    if env.get("NATS_SERVERS"):
        transport.nats_servers = [item.strip() for item in env["NATS_SERVERS"].split(",") if item.strip()]
    if env.get("NATS_NAME"):
        transport.nats_name = env["NATS_NAME"]
    if env.get("NATS_SUBJECT_PREFIX"):
        transport.subject_prefix = env["NATS_SUBJECT_PREFIX"]
    jetstream = _flag(env, "NATS_JETSTREAM_ENABLED")
    if jetstream is not None:
        transport.jetstream_enabled = jetstream
    if env.get("NATS_ACK_WAIT_SECONDS"):
        transport.ack_wait_seconds = float(env["NATS_ACK_WAIT_SECONDS"])
    if env.get("NATS_MAX_DELIVER"):
        transport.max_deliver = int(env["NATS_MAX_DELIVER"])
    if env.get("NATS_PROCESS_CONSUMER_INACTIVE_THRESHOLD_SECONDS"):
        transport.process_consumer_inactive_threshold_seconds = float(
            env["NATS_PROCESS_CONSUMER_INACTIVE_THRESHOLD_SECONDS"]
        )
    if env.get(NATS_TLS_CA_CERT_ENV):
        transport.tls.ca_cert_path = _resolve_tls_path(config, env[NATS_TLS_CA_CERT_ENV])
    if env.get(NATS_TLS_CLIENT_CERT_ENV):
        transport.tls.client_cert_path = _resolve_tls_path(config, env[NATS_TLS_CLIENT_CERT_ENV])
    if env.get(NATS_TLS_CLIENT_KEY_ENV):
        transport.tls.client_key_path = _resolve_tls_path(config, env[NATS_TLS_CLIENT_KEY_ENV])
    check_host = _flag(env, NATS_TLS_CHECK_HOSTNAME_ENV)
    if check_host is not None:
        transport.tls.check_hostname = check_host
    if transport.nats_url and transport.nats_url.strip():
        validate_nats_endpoints_tls_policy((transport.nats_url.strip(),), setting_name="transport.nats_url")
    if transport.nats_servers:
        validate_nats_endpoints_tls_policy(transport.nats_servers, setting_name="transport.nats_servers")


def _apply_website(config: "GatewayInstanceConfig", env: Mapping[str, str]) -> None:
    website = config.interactive_apps.internal_website
    enabled = _flag(env, "INTERNAL_WEBSITE_ENABLED")
    if enabled is not None:
        website.enabled = enabled
    if env.get("INTERNAL_WEBSITE_BIND_HOST"):
        website.bind_host = env["INTERNAL_WEBSITE_BIND_HOST"]
    if env.get("INTERNAL_WEBSITE_BIND_PORT"):
        website.bind_port = int(env["INTERNAL_WEBSITE_BIND_PORT"])
    if "INTERNAL_WEBSITE_PUBLIC_PORT" in env:
        raw_port = str(env.get("INTERNAL_WEBSITE_PUBLIC_PORT") or "").strip()
        website.public_port = int(raw_port) if raw_port else None
    if env.get("INTERNAL_WEBSITE_DOCS_ROOT"):
        website.docs_root = env["INTERNAL_WEBSITE_DOCS_ROOT"]
    if env.get("INTERNAL_WEBSITE_SKILLS_DIR"):
        website.skills_dir = env["INTERNAL_WEBSITE_SKILLS_DIR"]


def apply_deployment_environment(
    config: "GatewayInstanceConfig", env: Mapping[str, str]
) -> "GatewayInstanceConfig":
    """The configuration with the deployment's own details from ``env``, changed in place and returned."""

    reject_removed_public_url_env_vars(env)
    reject_removed_nats_auth_env_vars(env)
    reject_plaintext_remote_nats_env_vars(env)
    _apply_transport(config, env)
    if env.get("SECURE_TOOL_BROKER_INTERNAL_BASE_URL"):
        config.security_layer.broker_internal_base_url = env["SECURE_TOOL_BROKER_INTERNAL_BASE_URL"]
    if env.get("SECURE_TOOL_BROKER_API_REQUEST_USER_AGENT"):
        config.security_layer.api_request_user_agent = normalize_api_request_user_agent(
            env["SECURE_TOOL_BROKER_API_REQUEST_USER_AGENT"]
        )
    if env.get("NETWORK_PUBLIC_ORIGIN"):
        config.network.public_origin = env["NETWORK_PUBLIC_ORIGIN"]
    _apply_website(config, env)
    return config


__all__ = ["apply_deployment_environment"]
