"""Bundled-NATS configuration constants, store-dir resolution, and startup-log parsing.

Extracted from ``docker.nats_service`` so lower-layer packages
(``assistant_gateway.storage_capacity``, ``instance_upgrades.*``,
``team_transfer.operator_secrets``) never import ``docker`` while OS subprocess
spawning and supervision stay in ``docker/nats_service.py`` (A4) and the loopback
``/varz`` monitoring probe lives in ``custom_transport/bundled_nats_monitor.py``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path

INTERNAL_NATS_HOST = "127.0.0.1"
INTERNAL_NATS_PORT = 4222
INTERNAL_NATS_MONITOR_PORT = 8222
LOCAL_NATS_ENABLED_ENV = "TEAM_LOCAL_NATS_ENABLED"
NATS_URL_ENV = "NATS_URL"
NATS_SERVERS_ENV = "NATS_SERVERS"
# The bundled server's JetStream store folder (its ``-sd``), which ``docker.nats_service.start_local_nats``,
# and nothing else, sets in the environment it is given, the one the runtime's processes get. The
# bundled server sets no max_file_store, so at each start it takes three quarters of the free
# space on that folder's disk, plus three quarters of what its streams already store there, as
# its room, and the Status page measures that disk (``assistant_gateway.storage_capacity``). A hand-off
# to child processes, not a setting: both launchers call ``start_local_nats``
# (``docker/launch_headless.py``, and the bundle's ``docker/run_bundle.py``, which then hands the
# headless launcher TEAM_LOCAL_NATS_ENABLED=false), so it is the one place that knows the server is
# the bundled one and where its store is. A value from team.env, or from the bundle container's own
# environment, is dropped (``docker.nats_service.drop_supplied_bundled_store_dir``). A headless
# launcher started directly cannot tell a value its container set from one the bundle handed it, so
# ``bundled_nats_store_dir`` accepts one only beside the bundled server's address; its own start of
# the server replaces any value. The ``_DIR`` ending keeps it clear of the secret-name check.
BUNDLED_NATS_STORE_DIR_ENV = "TEAM_BUNDLED_NATS_STORE_DIR"

NATS_LISTENING_MARKER = "Listening for client connections on"
NATS_READY_MARKER = "Server is ready"
NATS_PORT_TAKEN_RE = re.compile(r"listen tcp (\S+): bind: address already in use")


def local_nats_url(host: str = INTERNAL_NATS_HOST, port: int = INTERNAL_NATS_PORT) -> str:
    return f"nats://{host}:{port}"


def env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = str(env.get(key, "")).strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def local_nats_enabled_from_env(env: Mapping[str, str] | None = None, *, default: bool = True) -> bool:
    values = os.environ if env is None else env
    if LOCAL_NATS_ENABLED_ENV in values:
        return env_bool(values, LOCAL_NATS_ENABLED_ENV, default)
    return default


def resolve_nats_service_root(env: Mapping[str, str] | None = None) -> Path:
    values = os.environ if env is None else env
    return Path(values.get("TEAM_NATS_SERVICE_ROOT") or "/data/services/nats").expanduser().resolve()


def bundled_nats_store_dir(
    env: Mapping[str, str],
    *,
    logger: logging.Logger | None = None,
) -> Path | None:
    """The bundled NATS server's store folder when this process uses that server; None otherwise.

    The folder counts only beside the bundled server's own address in both NATS_URL and
    NATS_SERVERS, which both launchers set when they start that server. A folder beside any
    other address, or one that is not an absolute path, is ignored with a warning, so the
    Status page never measures a folder the server it uses does not keep its store in. The
    addresses are not logged: an operator's address can carry a password. Absent, it gives
    None without a log line; the caller says once that the room is not checked.
    """

    raw = str(env.get(BUNDLED_NATS_STORE_DIR_ENV) or "").strip()
    if not raw:
        return None
    folder = Path(raw)
    local = local_nats_url()
    url = str(env.get(NATS_URL_ENV) or "").strip()
    servers = [item.strip() for item in str(env.get(NATS_SERVERS_ENV) or "").split(",") if item.strip()]
    bundled_address = url == local and servers == [local]
    if bundled_address and folder.is_absolute():
        return folder
    (logger or logging.getLogger(__name__)).warning(
        "Ignoring %s: this process does not use the bundled NATS server at %s, or the folder is not an "
        "absolute path, so the Status page does not check the message server's room. "
        "event=bundled_nats_marker_ignored folder=%s bundled_address=%s absolute=%s",
        BUNDLED_NATS_STORE_DIR_ENV,
        local,
        raw,
        bundled_address,
        folder.is_absolute(),
    )
    return None


def read_nats_startup_output(startup_log_path: Path, offset: int, pid: int) -> str:
    """The lines the server of this start wrote to the startup log every start appends to.

    The offset drops what earlier starts wrote. A start of the same instance that overlaps
    this one appends to the file at the same time, so its server's ready or "address
    already in use" lines can follow the offset too. nats-server begins every log line
    with ``[<pid>] ``, so only the lines of this start's server count. Lines without the
    prefix (an error printed before the server's logger starts) matter only once the
    server has exited, and that message carries the whole log tail.
    """

    prefix = f"[{pid}] "
    with startup_log_path.open("rb") as log:
        log.seek(offset)
        text = log.read().decode("utf-8", errors="replace")
    return "\n".join(line for line in text.splitlines() if line.startswith(prefix))


__all__ = [
    "BUNDLED_NATS_STORE_DIR_ENV",
    "INTERNAL_NATS_HOST",
    "INTERNAL_NATS_MONITOR_PORT",
    "INTERNAL_NATS_PORT",
    "LOCAL_NATS_ENABLED_ENV",
    "NATS_LISTENING_MARKER",
    "NATS_PORT_TAKEN_RE",
    "NATS_READY_MARKER",
    "NATS_SERVERS_ENV",
    "NATS_URL_ENV",
    "bundled_nats_store_dir",
    "env_bool",
    "local_nats_enabled_from_env",
    "local_nats_url",
    "read_nats_startup_output",
    "resolve_nats_service_root",
]
