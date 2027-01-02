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

from typing import TYPE_CHECKING, Mapping

from ua_kernel.instance_layout import resolve_instance_path
from runtime_settings.network import compose_public_base_url, reject_removed_public_url_env_vars
from runtime_settings.security import normalize_api_request_user_agent
from runtime_settings.transport import (
    NATS_TLS_CA_CERT_ENV,
    NATS_TLS_CHECK_HOSTNAME_ENV,
    NATS_TLS_CLIENT_CERT_ENV,
    NATS_TLS_CLIENT_KEY_ENV,
    reject_plaintext_remote_nats_env_vars,
    reject_removed_nats_auth_env_vars,
    split_nats_servers,
)
from runtime_settings.values import (
    _normalize_positive_float,
    _parse_strict_int,
    parse_bool_env_value,
)
from ua_kernel.nats_endpoints import validate_nats_endpoints_tls_policy

if TYPE_CHECKING:
    from runtime_settings.instance_config import GatewayInstanceConfig


def _flag(env: Mapping[str, str], name: str) -> bool | None:
    raw = str(env.get(name) or "").strip()
    return parse_bool_env_value(name, raw) if raw else None


def _apply_transport(config: "GatewayInstanceConfig", env: Mapping[str, str]) -> None:
    transport = config.transport
    transport.type = "nats"
    if env.get("NATS_URL"):
        endpoints = split_nats_servers(env["NATS_URL"])
        if endpoints:
            transport.nats_url = endpoints[0]
            transport.nats_servers = endpoints
    if env.get("NATS_SERVERS"):
        transport.nats_servers = split_nats_servers(env["NATS_SERVERS"])
    if env.get("NATS_NAME"):
        transport.nats_name = env["NATS_NAME"]
    if env.get("NATS_SUBJECT_PREFIX"):
        transport.subject_prefix = env["NATS_SUBJECT_PREFIX"]
    jetstream = _flag(env, "NATS_JETSTREAM_ENABLED")
    if jetstream is not None:
        transport.jetstream_enabled = jetstream
    if env.get("NATS_ACK_WAIT_SECONDS"):
        transport.ack_wait_seconds = _normalize_positive_float(
            env["NATS_ACK_WAIT_SECONDS"], field_name="NATS_ACK_WAIT_SECONDS"
        )
    if env.get("NATS_MAX_DELIVER"):
        max_deliver = _parse_strict_int(env["NATS_MAX_DELIVER"], field_name="NATS_MAX_DELIVER")
        if max_deliver != -1 and max_deliver < 1:
            raise ValueError("NATS_MAX_DELIVER must be -1 (unlimited) or >= 1.")
        transport.max_deliver = max_deliver
    if env.get("NATS_PROCESS_CONSUMER_INACTIVE_THRESHOLD_SECONDS"):
        transport.process_consumer_inactive_threshold_seconds = _normalize_positive_float(
            env["NATS_PROCESS_CONSUMER_INACTIVE_THRESHOLD_SECONDS"],
            field_name="NATS_PROCESS_CONSUMER_INACTIVE_THRESHOLD_SECONDS",
        )
    if env.get(NATS_TLS_CA_CERT_ENV):
        transport.tls.ca_cert_path = resolve_instance_path(
            env[NATS_TLS_CA_CERT_ENV], instance_root_path=config.instance_root_path
        )
    if env.get(NATS_TLS_CLIENT_CERT_ENV):
        transport.tls.client_cert_path = resolve_instance_path(
            env[NATS_TLS_CLIENT_CERT_ENV], instance_root_path=config.instance_root_path
        )
    if env.get(NATS_TLS_CLIENT_KEY_ENV):
        transport.tls.client_key_path = resolve_instance_path(
            env[NATS_TLS_CLIENT_KEY_ENV], instance_root_path=config.instance_root_path
        )
    if (transport.tls.client_cert_path is None) != (transport.tls.client_key_path is None):
        raise ValueError(
            "Both transport.tls.client_cert_path and transport.tls.client_key_path must be set together for mTLS."
        )
    check_host = _flag(env, NATS_TLS_CHECK_HOSTNAME_ENV)
    if check_host is not None:
        transport.tls.check_hostname = check_host
    if transport.nats_url and transport.nats_url.strip():
        validate_nats_endpoints_tls_policy(
            split_nats_servers(transport.nats_url), setting_name="transport.nats_url"
        )
    if transport.nats_servers:
        expanded = [item for entry in transport.nats_servers for item in split_nats_servers(entry)]
        if expanded:
            validate_nats_endpoints_tls_policy(expanded, setting_name="transport.nats_servers")


def _validated_port(raw: str, *, name: str) -> int:
    parsed = _parse_strict_int(raw, field_name=name)
    if parsed < 1 or parsed > 65_535:
        raise ValueError(f"{name} must be between 1 and 65535.")
    return parsed


def _apply_website(config: "GatewayInstanceConfig", env: Mapping[str, str]) -> None:
    website = config.interactive_apps.internal_website
    enabled = _flag(env, "INTERNAL_WEBSITE_ENABLED")
    if enabled is not None:
        website.enabled = enabled
    if env.get("INTERNAL_WEBSITE_BIND_HOST"):
        website.bind_host = env["INTERNAL_WEBSITE_BIND_HOST"]
    if env.get("INTERNAL_WEBSITE_BIND_PORT"):
        website.bind_port = _validated_port(
            env["INTERNAL_WEBSITE_BIND_PORT"], name="INTERNAL_WEBSITE_BIND_PORT"
        )
    if "INTERNAL_WEBSITE_PUBLIC_PORT" in env:
        raw_port = str(env.get("INTERNAL_WEBSITE_PUBLIC_PORT") or "").strip()
        website.public_port = (
            _validated_port(raw_port, name="INTERNAL_WEBSITE_PUBLIC_PORT") if raw_port else None
        )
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
        config.network.public_origin = compose_public_base_url(env["NETWORK_PUBLIC_ORIGIN"], None)
    _apply_website(config, env)
    return config


__all__ = ["apply_deployment_environment"]
