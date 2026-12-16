"""Upgrade helper ensuring upgraded instances receive ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN`` (C72)."""

from __future__ import annotations

import logging
import secrets
from pathlib import Path
from typing import Any, MutableMapping

from internal_credentials import merge_env_file, parse_env_file
from runtime_settings.secrets_source import SECRETS_SOURCE_ENV_FILE
from runtime_settings.telemetry import ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_ENV

LOGGER = logging.getLogger(__name__)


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
    - When ``launch.secrets_source == "env_file"`` and ``env_path`` is set, generates one
      ``acq_...`` token, writes it atomically into ``env_path`` with ``merge_env_file``, populates
      ``inherited_env``, and logs ``event=upgrade_added_internal_credential`` (name only).
    - For environment / external secret setups where no env file is edited, logs one startup
      warning naming ``python -m scripts.generate_internal_credentials`` so operators know why
      agent telemetry tools remain disabled until set.

    Returns ``True`` if a new token was written to ``env_path``, otherwise ``False``.
    """

    log = logger or LOGGER
    key = ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_ENV
    file_key = f"{key}_FILE"
    if str(inherited_env.get(key) or "").strip() or str(inherited_env.get(file_key) or "").strip():
        return False

    launch_cfg = getattr(config, "launch", None)
    secrets_source = getattr(launch_cfg, "secrets_source", None)
    if secrets_source == SECRETS_SOURCE_ENV_FILE and env_path is not None:
        existing_file = parse_env_file(env_path)
        if str(existing_file.get(key) or "").strip() or str(existing_file.get(file_key) or "").strip():
            if existing_file.get(key):
                inherited_env[key] = existing_file[key]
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
            generated = f"acq_{secrets.token_urlsafe(32)}"
            merge_env_file(env_path, {key: generated})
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
        "until you add it (run `python -m scripts.generate_internal_credentials` or set %s / %s). "
        "event=telemetry_agent_query_token_missing name=%s",
        key,
        key,
        file_key,
        key,
    )
    return False


__all__ = ["ensure_agent_query_token_for_launch"]
