"""Read the bundled local NATS server's running JetStream room from its loopback ``/varz`` endpoint.

Moved from ``docker.nats_service`` into ``custom_transport`` alongside
``custom_transport.jetstream_account`` so ``assistant_gateway.storage_capacity`` can query the
bundled server's monitoring endpoint without importing ``docker`` and while keeping ``ua_kernel``
free of network I/O.
"""

from __future__ import annotations

import http.client
import io
import json
import socket
import time
from typing import NamedTuple

from ua_kernel.nats_service_config import INTERNAL_NATS_HOST, INTERNAL_NATS_MONITOR_PORT

# How long reading the bundled server's monitoring endpoint (bundled_running_room) may take in all:
# connecting, asking and the whole reply, under one deadline. It is on the same machine, so an
# answer takes milliseconds. This is the only bound on that wait: the Status page runs its storage
# check in a worker thread with no time limit of its own.
MONITOR_TIMEOUT_SECONDS = 2.0
# The longest reply read from that endpoint, headers included. The bundled server's /varz reply is
# a few kilobytes; a longer one is not that server answering, and is refused unread.
MONITOR_REPLY_LIMIT_BYTES = 1 << 20


class RunningRoom(NamedTuple):
    """The bundled server's room as it runs and what its streams store, from one ``/varz`` reply.

    Both from the same reply, so whether the server already refuses new messages compares two
    figures taken at the same moment (``assistant_gateway.storage_capacity``).
    """

    room: int  # jetstream.config.max_storage: the room it took when it last started
    stored: int  # jetstream.stats.storage: what its file streams store now, counted as NATS counts it


def bundled_running_room(port: int | None = None, *, timeout: float = MONITOR_TIMEOUT_SECONDS) -> RunningRoom:
    """The bundled server's room as it runs and what its streams store, from its ``/varz``.

    The server takes its room once, when it starts (three quarters of the free space on its
    store's disk plus three quarters of what its streams store, since its configuration sets no
    max_file_store), and checks every new or changed stream against it until it starts again,
    whatever the disk shows meanwhile; it refuses every new message once its streams store more
    than that room. So these figures, not the disk, tell whether it refuses new streams or new
    messages now (Status page, ``assistant_gateway.storage_capacity``). They come from the
    loopback monitoring port ``docker.nats_service.start_local_nats`` always opens (``port`` for a
    test's own server), read as ``_monitor_get`` reads it. Raises ``OSError`` when the endpoint
    does not answer in time, answers other than 200 (a redirect included, which is not followed),
    answers at more than ``MONITOR_REPLY_LIMIT_BYTES`` or with a reply that is not valid HTTP, and
    ``ValueError`` when the reply is not JSON or lacks either figure as a whole number of 0 or more.
    """

    reply = json.loads(
        _monitor_get(INTERNAL_NATS_MONITOR_PORT if port is None else port, "/varz", timeout=timeout)
    )
    jetstream = reply.get("jetstream") if isinstance(reply, dict) else None
    return RunningRoom(
        room=_varz_bytes(jetstream, "config", "max_storage"),
        stored=_varz_bytes(jetstream, "stats", "storage"),
    )


def _varz_bytes(jetstream: object, part: str, key: str) -> int:
    """The byte figure ``jetstream.<part>.<key>`` of a ``/varz`` reply; ``ValueError`` when it is not a whole number of 0 or more."""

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


def _monitor_get(port: int, path: str, *, timeout: float) -> bytes:
    """The body of a GET of ``path`` on the loopback monitoring port, read within ``timeout`` in all.

    The whole reply is read first, under one monotonic deadline and at most
    ``MONITOR_REPLY_LIMIT_BYTES``, and only then parsed by ``http.client``. Its own connection
    reads would wait up to the socket timeout at every step, so a reply sent a few bytes at a
    time could hold the storage check far longer than the timeout. Nothing is followed (a
    redirect is a reply that is not 200), and no HTTP proxy the environment names is used.
    """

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
            if not chunk:  # the endpoint closed the connection: the reply is complete
                break
            raw += chunk
            if len(raw) > MONITOR_REPLY_LIMIT_BYTES:
                raise OSError(f"the monitoring endpoint's reply is longer than {MONITOR_REPLY_LIMIT_BYTES} bytes")
    response = http.client.HTTPResponse(_ReadReply(bytes(raw)), method="GET")  # type: ignore[arg-type]
    try:
        response.begin()
        body = response.read()
    except http.client.HTTPException as exc:
        # A reply cut off (a server stopping), or one that is not HTTP: the endpoint did not answer
        # properly, so callers treat it as not answering.
        raise OSError(f"the monitoring endpoint's reply is not valid HTTP: {type(exc).__name__}: {exc}") from exc
    if response.status != 200:
        raise OSError(f"the monitoring endpoint answered {response.status} {response.reason}")
    return body


def _time_left(deadline: float) -> float:
    """The seconds left before ``deadline``; ``TimeoutError`` when none are."""

    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the monitoring endpoint did not finish its reply in time")
    return left


__all__ = [
    "MONITOR_REPLY_LIMIT_BYTES",
    "MONITOR_TIMEOUT_SECONDS",
    "RunningRoom",
    "bundled_running_room",
]
