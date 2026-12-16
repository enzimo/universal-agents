"""Where an instance's secrets come from (``launch.secrets_source``).

``env_file`` (the default) keeps secrets and generated internal credentials in
the instance's ``team.env``: onboarding writes the file and the launcher reads
it. ``environment`` is for installs that hand every secret to the container as
environment variables or Docker secrets (``*_FILE``), such as Docker Swarm:
onboarding writes no ``team.env`` and generates no values, and the launcher
reads no env file. A second source of the same secrets would drift from the
real ones, so the two modes never mix.

This module lives in ``ua_kernel`` with no upward project imports so
``default_values`` and every settings model can use it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

SECRETS_SOURCE_ENV_FILE = "env_file"
SECRETS_SOURCE_ENVIRONMENT = "environment"
SECRETS_SOURCES: tuple[str, ...] = (SECRETS_SOURCE_ENV_FILE, SECRETS_SOURCE_ENVIRONMENT)

SecretsSource = Literal["env_file", "environment"]


def normalize_secrets_source(value: object, *, default: str = SECRETS_SOURCE_ENV_FILE) -> str:
    """Return a known secrets source; empty means ``default``, anything else is refused."""

    normalized = str(value or "").strip().lower()
    if not normalized:
        return default
    if normalized not in SECRETS_SOURCES:
        raise ValueError(
            f"launch.secrets_source must be one of {', '.join(SECRETS_SOURCES)}; got {value!r}."
        )
    return normalized


def resolve_launch_env_file_path(
    *,
    secrets_source: object,
    configured_env_file_path: object,
    explicit_env_path: str | None,
    instance_root: Path,
    on_missing_configured: Callable[[Path], None] | None = None,
) -> Path | None:
    """Resolve the active launch env file from raw or validated settings.

    Shared by ``docker.launch_headless.resolve_env_file_path`` and
    ``instance_upgrades.nats_auth_cleanup.precheck_early_nats_auth`` so both follow the exact
    same path rules:
    - Under ``secrets_source == "environment"``: any explicit env file is refused and no file is read.
    - An explicit ``--env`` / ``TEAM_ASSISTANT_ENV_FILE`` resolves relative to the current working
      directory; missing explicit files raise ``FileNotFoundError``.
    - A configured ``launch.env_file_path`` resolves relative to ``instance_root`` when relative
      (matching ``GatewayInstanceConfig``); missing configured files invoke ``on_missing_configured``
      (if provided) and return ``None``.
    """

    source = normalize_secrets_source(secrets_source)
    explicit = str(explicit_env_path or "").strip() or None
    if source == SECRETS_SOURCE_ENVIRONMENT:
        if explicit:
            raise ValueError(
                f"An env file was given ({explicit_env_path}), but launch.secrets_source is "
                "environment, so secrets come only from environment variables and Docker secrets. "
                "Remove --env (or TEAM_ASSISTANT_ENV_FILE), or set launch.secrets_source to env_file."
            )
        return None
    if explicit:
        env_path = Path(explicit).expanduser().resolve()
        if not env_path.exists():
            raise FileNotFoundError(f"Explicit env file does not exist: {env_path}")
        if not env_path.is_file():
            raise ValueError(f"Env path is not a file: {env_path}")
        return env_path
    configured = str(configured_env_file_path or "").strip()
    if not configured:
        return None
    candidate = Path(configured).expanduser()
    env_path = (
        candidate.resolve()
        if candidate.is_absolute()
        else (instance_root / candidate).resolve()
    )
    if not env_path.exists():
        if on_missing_configured is not None:
            on_missing_configured(env_path)
        return None
    if not env_path.is_file():
        raise ValueError(f"Env path is not a file: {env_path}")
    return env_path
