"""Upgrade helper ensuring upgraded instances receive ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN`` (C72, C74)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, MutableMapping

from runtime_settings.instance_secrets import (
    generate_credentials_command,
    internal_credential_request,
)
from internal_credentials import (
    generate_internal_credentials,
    merge_env_file,
    parse_env_file,
)
from ua_kernel.secrets_source import SECRETS_SOURCE_ENV_FILE
from runtime_settings.telemetry import ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_ENV

LOGGER = logging.getLogger(__name__)


def _credentials_hint_command(config: Any, env: MutableMapping[str, str]) -> str:
    return generate_credentials_command(internal_credential_request(config, env=env))


def ensure_agent_query_token_for_launch(
    config: Any,
    env_path: Path | None,
    inherited_env: MutableMapping[str, str],
    *,
    logger: logging.Logger | None = None,
) -> bool:
    """Ensure ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN`` is provisioned on upgraded instances.

    - If the token (or its ``_FILE`` companion) is already set in ``inherited_env`` or ``env_path``,
      no change is made.
    - When ``launch.secrets_source == "env_file"`` and ``env_path`` is set and writable, generates
      one ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN`` via ``generate_internal_credentials``, writes it
      atomically into ``env_path`` with ``merge_env_file``, populates ``inherited_env``, and logs
      ``event=upgrade_added_internal_credential`` (name only).
    - If ``env_path`` cannot be read or written (for example a read-only mounted secret file) or
      the instance uses external/environment secrets, logs one startup warning with the working
      ``generate_credentials_command(...)`` and returns ``False`` without blocking launch.

    Returns ``True`` if a new token was written to ``env_path``, otherwise ``False``.
    """

    log = logger or LOGGER
    key = ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_ENV
    file_key = f"{key}_FILE"
    if str(inherited_env.get(key) or "").strip() or str(inherited_env.get(file_key) or "").strip():
        return False

    command = _credentials_hint_command(config, inherited_env)
    launch_cfg = getattr(config, "launch", None)
    secrets_source = getattr(launch_cfg, "secrets_source", None)
    if secrets_source == SECRETS_SOURCE_ENV_FILE and env_path is not None:
        try:
            existing_file = parse_env_file(env_path)
        except OSError as exc:
            log.warning(
                "%s is not set and %s could not be read (%s); agent telemetry query endpoints "
                "will stay disabled until you run `%s` and store the printed %s value (or set %s). "
                "event=telemetry_agent_query_token_missing name=%s path=%s error=%s",
                key,
                env_path,
                exc,
                command,
                key,
                file_key,
                key,
                env_path,
                exc,
            )
            return False

        existing_val = str(existing_file.get(key) or "").strip()
        existing_file_val = str(existing_file.get(file_key) or "").strip()
        if existing_val or existing_file_val:
            if existing_val:
                inherited_env[key] = existing_file[key]
            elif existing_file_val:
                inherited_env[file_key] = existing_file[file_key]
            return False
        manages_collector_tokens = any(
            str(existing_file.get(tok) or "").strip()
            for tok in (
                "ACTIVITY_COLLECTOR_USER_TOKEN",
                "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
                "ACTIVITY_COLLECTOR_INGEST_TOKEN",
            )
        )
        if manages_collector_tokens:
            generated_all = generate_internal_credentials(
                internal_credential_request(config, env=inherited_env),
                existing=existing_file,
            )
            generated = generated_all[key]
            try:
                merge_env_file(env_path, {key: generated})
            except OSError as exc:
                log.warning(
                    "%s is not set and %s could not be updated (%s); agent telemetry query "
                    "endpoints will stay disabled until you run `%s` and store the printed %s "
                    "value (or set %s). "
                    "event=telemetry_agent_query_token_missing name=%s path=%s error=%s",
                    key,
                    env_path,
                    exc,
                    command,
                    key,
                    file_key,
                    key,
                    env_path,
                    exc,
                )
                return False
            inherited_env[key] = generated
            log.info(
                "Added missing internal credential during upgrade. "
                "event=upgrade_added_internal_credential name=%s path=%s",
                key,
                env_path,
            )
            return True

    log.warning(
        "%s is not set in the environment; agent telemetry query endpoints will stay disabled "
        "until you run `%s` and store the printed %s value (or set %s). "
        "event=telemetry_agent_query_token_missing name=%s",
        key,
        command,
        key,
        file_key,
        key,
    )
    return False


__all__ = ["ensure_agent_query_token_for_launch"]
