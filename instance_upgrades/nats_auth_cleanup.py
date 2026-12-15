"""Bundled-NATS legacy auth cleanup (0.9 -> 0.10 upgrade) and external-NATS pre-flight guard.

Two distinct responsibilities share the same fail-closed bundled-vs-external detector:

1. **0.9 -> 0.10 bundled-NATS upgrade cleanup** (removable once pre-0.10 upgrade steps retire):
   - ``cleanup_bundled_nats_auth_env_file`` strips retired shared NATS login variables
     (``NATS_USER``, ``NATS_PASSWORD``, ``NATS_CREDENTIALS_FILE``, and their ``_FILE`` forms)
     from the resolved env file (typically ``team.env``) in place via
     ``internal_credentials.merge_env_file``, preserving other keys, comments, owner, and mode.
   - Bundled launchers pass ``allow_bundled_nats_auth_cleanup=True`` to the 0.9 config schema
     upgrade so retired non-empty ``transport.nats_user`` / ``transport.nats_password`` /
     ``transport.credentials_file`` fields are dropped cleanly.

2. **Ongoing bundled-container ambient env safeguard** (kept while Compose files or Docker
   secrets may still pass retired NATS variables into a bundled container):
   - ``strip_bundled_ambient_nats_auth_env`` strips all 6 retired variables from the ambient
     container environment before starting bundled NATS or runtime processes while emitting a
     prominent ``WARNING`` instructing the operator to remove them from their Compose file or
     Docker secrets.

External NATS deployments (``TEAM_LOCAL_NATS_ENABLED=false``, non-local ``NATS_URL`` /
``NATS_SERVERS`` / ``transport.nats_url`` / ``transport.nats_servers``, or an instance that
already holds external-only ``trust/authority/nats-account-signing.json``) stay strictly
fail-closed: ``inspect_early_nats_auth`` refuses startup BEFORE any disk mutation and names
the exact deciding signal and host (never secret values).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, MutableMapping

import yaml

from custom_transport.protocol1.nats_operator import (
    account_signing_keys_path,
    bundled_operator_keys_path,
)
from docker.nats_service import (
    LOCAL_NATS_ENABLED_ENV,
    NATS_SERVERS_ENV,
    NATS_URL_ENV,
    local_nats_enabled_from_env,
)
from instance_upgrades.protocol1_ids import load_saved_for_check
from internal_credentials import remove_env_file_keys
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import (
    REMOVED_NATS_AUTH_ENV_VARS,
    drop_retired_nats_auth_settings,
    is_local_nats_endpoint,
    nats_endpoint_host,
    present_removed_nats_auth_env_vars,
    reject_plaintext_remote_nats_config,
    reject_plaintext_remote_nats_env_vars,
    reject_removed_nats_auth_env_vars,
    split_nats_servers,
    transport_config_non_local_nats_signal,
)

if TYPE_CHECKING:
    from assistant_gateway.config import GatewayInstanceConfig

EnvResolver = Callable[["GatewayInstanceConfig", str | None], Path | None]
EnvLoader = Callable[[Path | None], dict[str, str]]


def _all_removed_nats_auth_env_names() -> tuple[str, ...]:
    return tuple(
        key
        for base in REMOVED_NATS_AUTH_ENV_VARS
        for key in (base, f"{base}_FILE")
    )


@dataclass(frozen=True)
class ExternalNatsReason:
    """Why an instance was classified as using an external NATS server (names/hosts only, never secrets)."""

    signal: str
    source: str
    host: str | None = None

    def explain(self) -> str:
        if self.signal == LOCAL_NATS_ENABLED_ENV:
            return f"Treated as an external NATS server because {self.signal}=false is set in {self.source}."
        if self.signal == "external_account_signing_key":
            return (
                "Treated as an external NATS server because external operator-mode account signing keys "
                f"exist at {self.source} without bundled operator keys."
            )
        return (
            f"Treated as an external NATS server because {self.signal} in {self.source} points at "
            f"{self.host}; if this instance uses the bundled NATS server, remove or clear that setting."
        )


@dataclass(frozen=True)
class EarlyNatsAuthInspection:
    """Pre-mutation result of classifying bundled vs external NATS and resolving the launch env file."""

    config: GatewayInstanceConfig
    env_file_path: Path | None
    bundled_local_nats: bool
    external_reason: ExternalNatsReason | None
    env_file_values: Mapping[str, str]
    combined_env: Mapping[str, str]


def _first_non_local_env_signal(
    env: Mapping[str, str],
    *,
    source: str,
) -> ExternalNatsReason | None:
    for var_name in (NATS_SERVERS_ENV, NATS_URL_ENV):
        for endpoint in split_nats_servers(env.get(var_name)):
            if not is_local_nats_endpoint(endpoint):
                return ExternalNatsReason(var_name, source, nats_endpoint_host(endpoint))
    return None


def detect_external_nats(
    raw_config: Mapping[str, Any],
    *,
    env_file_values: Mapping[str, str],
    ambient_env: Mapping[str, str],
    env_file_path: Path | None,
    config_path: Path,
    layout: InstanceLayout | None = None,
) -> ExternalNatsReason | None:
    """Return the deciding external-NATS signal, or ``None`` when bundled/local NATS is active."""

    env_source = str(env_file_path) if env_file_path is not None else "the env file"
    combined_toggle_env = {**env_file_values, **ambient_env}
    if not local_nats_enabled_from_env(combined_toggle_env, default=True):
        source = (
            "the container environment"
            if LOCAL_NATS_ENABLED_ENV in ambient_env
            else env_source
        )
        return ExternalNatsReason(LOCAL_NATS_ENABLED_ENV, source)

    if (
        layout is not None
        and account_signing_keys_path(layout).exists()
        and not bundled_operator_keys_path(layout).exists()
    ):
        return ExternalNatsReason("external_account_signing_key", str(account_signing_keys_path(layout)))

    ambient_endpoint = _first_non_local_env_signal(ambient_env, source="the container environment")
    if ambient_endpoint is not None:
        return ambient_endpoint
    file_endpoint = _first_non_local_env_signal(env_file_values, source=env_source)
    if file_endpoint is not None:
        return file_endpoint

    config_signal = transport_config_non_local_nats_signal(raw_config)
    if config_signal is not None:
        setting_name, host = config_signal
        return ExternalNatsReason(setting_name, str(config_path), host)

    return None


def _read_raw_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, dict) else {}


def _resolve_raw_layout_and_env_file(
    raw_saved: Mapping[str, Any],
    config_path: Path,
    explicit_env_path: str | None,
) -> tuple[InstanceLayout, Path | None]:
    raw_root = str(raw_saved.get("instance_root") or "").strip()
    instance_root = (
        Path(raw_root).expanduser().resolve()
        if raw_root
        else config_path.parent.resolve()
    )
    layout = InstanceLayout.at(instance_root)
    raw_launch = raw_saved.get("launch")
    launch = raw_launch if isinstance(raw_launch, Mapping) else {}
    secrets_source = str(launch.get("secrets_source") or "env_file").strip().lower()
    if secrets_source == "environment":
        if explicit_env_path:
            raise ValueError(
                f"An env file was given ({explicit_env_path}), but launch.secrets_source is "
                "environment, so secrets come only from environment variables and Docker secrets. "
                "Remove --env (or TEAM_ASSISTANT_ENV_FILE), or set launch.secrets_source to env_file."
            )
        return layout, None
    raw_env = explicit_env_path or launch.get("env_file_path")
    if not raw_env:
        return layout, None
    candidate = Path(str(raw_env)).expanduser()
    env_path = (
        candidate.resolve()
        if candidate.is_absolute()
        else (instance_root / candidate).resolve()
    )
    if not env_path.exists():
        if explicit_env_path:
            raise FileNotFoundError(f"Explicit env file does not exist: {env_path}")
        return layout, None
    if not env_path.is_file():
        raise ValueError(f"Env path is not a file: {env_path}")
    return layout, env_path


def _check_early_nats_policy(
    raw_saved: Mapping[str, Any],
    *,
    env_file_values: Mapping[str, str],
    ambient_env: Mapping[str, str],
    env_file_path: Path | None,
    config_path: Path,
    layout: InstanceLayout | None,
) -> ExternalNatsReason | None:
    combined_env = {**env_file_values, **ambient_env}
    external_reason = detect_external_nats(
        raw_saved,
        env_file_values=env_file_values,
        ambient_env=ambient_env,
        env_file_path=env_file_path,
        config_path=config_path,
        layout=layout,
    )
    if external_reason is not None:
        explanation = external_reason.explain()
        reject_removed_nats_auth_env_vars(combined_env, reason=explanation)
        drop_retired_nats_auth_settings(
            dict(raw_saved),
            allow_non_empty=False,
            reason=explanation,
            log_removed=False,
        )
    reject_plaintext_remote_nats_env_vars(combined_env)
    reject_plaintext_remote_nats_config(raw_saved)
    return external_reason


def precheck_early_nats_auth(
    config_path: Path,
    explicit_env_path: str | None,
    *,
    env_loader: EnvLoader,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Validate raw saved YAML and env NATS auth/TLS policy BEFORE Pydantic model loading.

    Ensures operators see a single plain-language refusal sentence (never a raw Pydantic
    validation dump or embedded URL credentials) and preserves external legacy-auth
    refusal ordering before TLS validation.
    """

    resolved_path = config_path.expanduser().resolve()
    try:
        raw_saved = _read_raw_yaml_mapping(resolved_path)
    except yaml.YAMLError:
        # Let load_saved_for_check report malformed YAML with its standard error message.
        return
    raw_layout, raw_env_path = _resolve_raw_layout_and_env_file(
        raw_saved, resolved_path, explicit_env_path
    )
    env_file_values = env_loader(raw_env_path)
    ambient = dict(os.environ if environ is None else environ)
    _check_early_nats_policy(
        raw_saved,
        env_file_values=env_file_values,
        ambient_env=ambient,
        env_file_path=raw_env_path,
        config_path=resolved_path,
        layout=raw_layout,
    )


def inspect_early_nats_auth(
    config_path: Path,
    explicit_env_path: str | None,
    *,
    env_resolver: EnvResolver,
    env_loader: EnvLoader,
    environ: Mapping[str, str] | None = None,
    config: GatewayInstanceConfig | None = None,
) -> EarlyNatsAuthInspection:
    """Inspect config and env BEFORE any disk mutation; refuse external NATS legacy auth immediately.

    Checks raw saved YAML and env before constructing ``GatewayInstanceConfig`` so NATS
    legacy-auth and remote-TLS refusals never surface as raw Pydantic validation dumps,
    then resolves the env file once through ``env_resolver`` on the in-memory config so
    early detection, external refusal, and bundled cleanup all read the exact env file the
    launcher will read and respect ``launch.secrets_source: environment``.
    """

    if config is None:
        precheck_early_nats_auth(
            config_path,
            explicit_env_path,
            env_loader=env_loader,
            environ=environ,
        )
    loaded_config = (
        config
        if config is not None
        else load_saved_for_check(config_path, allow_bundled_nats_auth_cleanup=True)
    )
    raw_saved = _read_raw_yaml_mapping(loaded_config.config_path)
    env_file_path = env_resolver(loaded_config, explicit_env_path)
    env_file_values = env_loader(env_file_path)
    ambient = dict(os.environ if environ is None else environ)
    combined_env = {**env_file_values, **ambient}

    external_reason = _check_early_nats_policy(
        raw_saved,
        env_file_values=env_file_values,
        ambient_env=ambient,
        env_file_path=env_file_path,
        config_path=loaded_config.config_path,
        layout=loaded_config.layout,
    )

    return EarlyNatsAuthInspection(
        config=loaded_config,
        env_file_path=env_file_path,
        bundled_local_nats=external_reason is None,
        external_reason=external_reason,
        env_file_values=env_file_values,
        combined_env=combined_env,
    )


def cleanup_bundled_nats_auth_env_file(
    env_path: Path | None,
    *,
    logger: logging.Logger,
) -> list[str]:
    """Strip all 6 retired shared NATS auth vars from ``env_path`` in place during bundled upgrades.

    Preserves all other keys, comments, owner, and file permissions via
    ``internal_credentials.merge_env_file``. Logs variable names only, never values.
    """

    return remove_env_file_keys(
        env_path,
        _all_removed_nats_auth_env_names(),
        description="retired shared NATS login variable(s)",
        log_context="during bundled NATS upgrade",
        event="upgrade_removed_nats_auth_env_vars",
        logger=logger,
    )


def strip_bundled_ambient_nats_auth_env(
    env: MutableMapping[str, str],
    *,
    logger: logging.Logger,
) -> list[str]:
    """Strip all 6 retired shared NATS auth vars from ``env`` in place and warn the operator.

    Ongoing safeguard for bundled-NATS containers whose Compose file or Docker secrets still
    export legacy ``NATS_USER`` / ``NATS_PASSWORD`` / ``NATS_CREDENTIALS_FILE`` (or ``*_FILE``).
    Emits a prominent WARNING naming only the non-empty variables stripped.
    """

    non_empty = present_removed_nats_auth_env_vars(env)
    for name in _all_removed_nats_auth_env_names():
        env.pop(name, None)
    if non_empty:
        logger.warning(
            "Ignoring retired shared NATS login variable(s) from the container environment while using "
            "the bundled NATS server (%s). Bundled NATS now runs in operator mode and manages its own "
            "keys automatically; these variables were stripped before starting NATS and runtime "
            "services. Remove them from your Compose file, deployment environment, or Docker secrets. "
            "event=bundled_nats_ignored_removed_auth_env_vars names=%s",
            ", ".join(non_empty),
            ",".join(non_empty),
        )
    return non_empty


__all__ = [
    "EarlyNatsAuthInspection",
    "ExternalNatsReason",
    "cleanup_bundled_nats_auth_env_file",
    "detect_external_nats",
    "inspect_early_nats_auth",
    "strip_bundled_ambient_nats_auth_env",
]
