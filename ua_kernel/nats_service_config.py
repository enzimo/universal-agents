"""Pure bundled-NATS configuration constants, store-dir resolution, monitoring probe, and startup-log parsing.

Extracted from ``docker.nats_service`` so lower-layer packages
(``assistant_gateway.storage_capacity``, ``instance_upgrades.*``,
``team_transfer.operator_secrets``) never import ``docker`` while OS subprocess
spawning and supervision stay in ``docker/nats_service.py`` (A4).
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
import re
import socket
import time
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

INTERNAL_NATS_HOST = "127.0.0.1"
INTERNAL_NATS_PORT = 4222
INTERNAL_NATS_MONITOR_PORT = 8222
MONITOR_TIMEOUT_SECONDS = 2.0
MONITOR_REPLY_LIMIT_BYTES = 1 << 20
LOCAL_NATS_ENABLED_ENV = "TEAM_LOCAL_NATS_ENABLED"
NATS_URL_ENV = "NATS_URL"
NATS_SERVERS_ENV = "NATS_SERVERS"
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
    values = dict(env or os.environ)
    return Path(values.get("TEAM_NATS_SERVICE_ROOT") or "/data/services/nats").expanduser().resolve()


def bundled_nats_store_dir(
    env: Mapping[str, str],
    *,
    logger: logging.Logger | None = None,
) -> Path | None:
    """The bundled NATS server's store folder when this process uses that server; None otherwise."""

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


class RunningRoom(NamedTuple):
    """The bundled server's room as it runs and what its streams store, from one ``/varz`` reply."""

    room: int
    stored: int


def _varz_bytes(jetstream: object, part: str, key: str) -> int:
    section = jetstream.get(part) if isinstance(jetstream, dict) else None
    value = section.get(key) if isinstance(section, dict) else None
    if type(value) is not int or value < 0:  # a JSON true is refused too
        raise ValueError(f"the monitoring endpoint reports no jetstream.{part}.{key} (got {value!r})")
    return value


class _ReadReply:
    """A reply already read in full, in the shape ``http.client.HTTPResponse`` reads from."""

    def __init__(self, raw: bytes) -> None:
        self._raw = raw

    def makefile(self, *_args: object, **_kwargs: object) -> io.BytesIO:
        return io.BytesIO(self._raw)


def _time_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the monitoring endpoint did not finish its reply in time")
    return left


def _monitor_get(port: int, path: str, *, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    raw = bytearray()
    with socket.create_connection((INTERNAL_NATS_HOST, port), timeout=timeout) as connection:
        connection.settimeout(_time_left(deadline))
        connection.sendall(
            f"GET {path} HTTP/1.1\r\nHost: {INTERNAL_NATS_HOST}:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        while True:
            connection.settimeout(_time_left(deadline))
            chunk = connection.recv(65536)
            if not chunk:
                break
            raw += chunk
            if len(raw) > MONITOR_REPLY_LIMIT_BYTES:
                raise OSError(f"the monitoring endpoint's reply is longer than {MONITOR_REPLY_LIMIT_BYTES} bytes")
    response = http.client.HTTPResponse(_ReadReply(bytes(raw)), method="GET")  # type: ignore[arg-type]
    try:
        response.begin()
        body = response.read()
    except http.client.HTTPException as exc:
        raise OSError(f"the monitoring endpoint's reply is not valid HTTP: {type(exc).__name__}: {exc}") from exc
    if response.status != 200:
        raise OSError(f"the monitoring endpoint answered {response.status} {response.reason}")
    return body


def bundled_running_room(port: int | None = None, *, timeout: float = MONITOR_TIMEOUT_SECONDS) -> RunningRoom:
    """The bundled server's room as it runs and what its streams store, from its loopback ``/varz``."""

    reply = json.loads(
        _monitor_get(INTERNAL_NATS_MONITOR_PORT if port is None else port, "/varz", timeout=timeout)
    )
    jetstream = reply.get("jetstream") if isinstance(reply, dict) else None
    return RunningRoom(
        room=_varz_bytes(jetstream, "config", "max_storage"),
        stored=_varz_bytes(jetstream, "stats", "storage"),
    )


def read_nats_startup_output(startup_log_path: Path, offset: int, pid: int) -> str:
    """Read lines written by ``pid`` from ``startup_log_path`` starting at byte ``offset``."""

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
    "MONITOR_REPLY_LIMIT_BYTES",
    "MONITOR_TIMEOUT_SECONDS",
    "NATS_LISTENING_MARKER",
    "NATS_PORT_TAKEN_RE",
    "NATS_READY_MARKER",
    "NATS_SERVERS_ENV",
    "NATS_URL_ENV",
    "RunningRoom",
    "bundled_nats_store_dir",
    "bundled_running_room",
    "env_bool",
    "local_nats_enabled_from_env",
    "local_nats_url",
    "read_nats_startup_output",
    "resolve_nats_service_root",
]
