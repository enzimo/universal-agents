"""Binary discovery and launch helpers for the Rust ``ua-telemetry`` service."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Mapping

from ua_kernel.storage_backends import (
    ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV,
    STORAGE_BACKEND_POSTGRES,
)

UA_TELEMETRY_BIN_ENV = "UA_TELEMETRY_BIN"
UA_TELEMETRY_BINARY_NAME = "ua-telemetry"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def resolve_telemetry_binary(
    *,
    env: Mapping[str, str] | None = None,
    allow_path_lookup: bool = True,
) -> Path:
    """Resolve the ``ua-telemetry`` executable deterministically (matching ``access_control.cedar``).

    Search order:
    1. ``UA_TELEMETRY_BIN`` environment variable (must point to an existing executable if set).
    2. ``PATH`` lookup when ``allow_path_lookup`` is True (so installed copies in
       ``$install_home/bin`` or ``/usr/local/bin`` take precedence over leftover build folders).
    3. Installed system location: ``/usr/local/bin/ua-telemetry``.
    4. Workspace build outputs: ``target/release/ua-telemetry``, then ``target/debug/ua-telemetry``.
    """

    source = os.environ if env is None else env
    override = str(source.get(UA_TELEMETRY_BIN_ENV) or "").strip()
    if override:
        candidate = Path(override).expanduser()
        if _is_executable_file(candidate):
            return candidate.resolve()
        raise FileNotFoundError(
            f"{UA_TELEMETRY_BIN_ENV}={override!r} does not point to an executable ua-telemetry binary."
        )

    if allow_path_lookup:
        # When an explicit ``env`` mapping omits PATH, pass ``""`` so
        # ``shutil.which`` does not fall back to the ambient process PATH.
        path_value = source.get("PATH") if env is None else (source.get("PATH") or "")
        discovered = shutil.which(
            UA_TELEMETRY_BINARY_NAME,
            path=path_value,
        )
        if discovered:
            return Path(discovered).resolve()

    candidates = (
        Path("/usr/local/bin") / UA_TELEMETRY_BINARY_NAME,
        REPO_ROOT / "target" / "release" / UA_TELEMETRY_BINARY_NAME,
        REPO_ROOT / "target" / "debug" / UA_TELEMETRY_BINARY_NAME,
    )
    for candidate in candidates:
        if _is_executable_file(candidate):
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate the Rust 'ua-telemetry' binary. Build it with "
        "`cargo build --locked -p ua-telemetry` or set UA_TELEMETRY_BIN."
    )


def build_telemetry_serve_command(
    *,
    binary_path: Path | None = None,
    manifest_path: Path | None = None,
    allow_path_lookup: bool = True,
) -> list[str]:
    """Build the ``ua-telemetry serve`` command line (never embeds secrets on CLI arguments)."""

    exe = binary_path or resolve_telemetry_binary(allow_path_lookup=allow_path_lookup)
    cmd = [str(exe), "serve"]
    if manifest_path is not None:
        cmd.extend(["--manifest", str(manifest_path)])
    return cmd


def inject_collector_postgres_dsn(
    config: object,
    collector_env: dict[str, str],
    *,
    source_env: Mapping[str, str],
) -> dict[str, str]:
    """Populate ``ACTIVITY_COLLECTOR_POSTGRES_DSN`` in the collector's scoped env when using PostgreSQL (C02)."""

    collector_cfg = getattr(config, "activity_collector", None)
    storage_cfg = getattr(collector_cfg, "storage", None)
    if getattr(storage_cfg, "backend", None) != STORAGE_BACKEND_POSTGRES:
        return collector_env
    if str(collector_env.get(ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV) or "").strip() or str(
        collector_env.get(f"{ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV}_FILE") or ""
    ).strip():
        return collector_env
    resolved = config.resolve_activity_collector_storage_settings(env=source_env)  # type: ignore[attr-defined]
    if resolved.postgres_dsn:
        collector_env[ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV] = resolved.postgres_dsn
    return collector_env


__all__ = [
    "UA_TELEMETRY_BINARY_NAME",
    "UA_TELEMETRY_BIN_ENV",
    "build_telemetry_serve_command",
    "inject_collector_postgres_dsn",
    "resolve_telemetry_binary",
]
