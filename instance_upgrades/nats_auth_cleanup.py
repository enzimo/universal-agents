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
    env_bool,
)
from instance_upgrades.protocol1_ids import load_saved_for_check
from internal_credentials import _env_line_key, merge_env_file
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import (
    REMOVED_NATS_AUTH_ENV_VARS,
    drop_retired_nats_auth_settings,
    is_local_nats_endpoint,
    nats_endpoint_host,
    present_removed_nats_auth_env_vars,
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
    ambient_toggle = str(ambient_env.get(LOCAL_NATS_ENABLED_ENV) or "").strip()
    file_toggle = str(env_file_values.get(LOCAL_NATS_ENABLED_ENV) or "").strip()
    if ambient_toggle:
        if not env_bool(ambient_env, LOCAL_NATS_ENABLED_ENV, True):
            return ExternalNatsReason(LOCAL_NATS_ENABLED_ENV, "the container environment")
    elif file_toggle:
        if not env_bool(env_file_values, LOCAL_NATS_ENABLED_ENV, True):
            return ExternalNatsReason(LOCAL_NATS_ENABLED_ENV, env_source)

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

    Resolves the env file once through ``env_resolver`` (``resolve_env_file_path``) on the
    in-memory config from ``load_saved_for_check(..., allow_bundled_nats_auth_cleanup=True)``,
    so early detection, external refusal, and bundled cleanup all read the exact env file the
    launcher will read and respect ``launch.secrets_source: environment``.
    """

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

    external_reason = detect_external_nats(
        raw_saved,
        env_file_values=env_file_values,
        ambient_env=ambient,
        env_file_path=env_file_path,
        config_path=loaded_config.config_path,
        layout=loaded_config.layout,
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

    if env_path is None or not env_path.is_file():
        return []
    removed_names = _all_removed_nats_auth_env_names()
    removed_set = frozenset(removed_names)
    found_order: list[str] = []
    seen: set[str] = set()
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        key = _env_line_key(raw_line)
        if key in removed_set and key not in seen:
            found_order.append(key)
            seen.add(key)
    if not found_order:
        return []
    ordered_found = [name for name in removed_names if name in seen]
    try:
        merge_env_file(env_path, {}, remove_keys=removed_names)
    except OSError as exc:
        names_text = ", ".join(ordered_found)
        raise ValueError(
            f"Could not automatically remove retired shared NATS login variable(s) ({names_text}) "
            f"from {env_path}: {exc}. Remove them manually from that file and restart."
        ) from exc
    logger.info(
        "Removed retired shared NATS login variable(s) from %s during bundled NATS upgrade (%s). "
        "event=upgrade_removed_nats_auth_env_vars path=%s names=%s",
        env_path,
        ", ".join(ordered_found),
        env_path,
        ",".join(ordered_found),
    )
    return ordered_found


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
