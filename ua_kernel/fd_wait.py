"""Wait for a file descriptor to become readable, whatever its number.

``select.select`` accepts only descriptors below ``FD_SETSIZE`` (1024 on Linux) and
raises ``ValueError: filedescriptor out of range in select()`` for any other. A
long-running broker holds many sockets, files and child pipes, and containers allow
far more than 1024 open files, so the pipe or pseudo-terminal a child process writes
to can easily get a higher number. ``selectors.DefaultSelector`` (epoll on Linux,
kqueue on macOS) has no such limit.
"""

from __future__ import annotations

import selectors


def wait_readable(fd: int, timeout_seconds: float) -> bool:
    """True when ``fd`` has data or end-of-file to read within ``timeout_seconds`` (0 polls once).

    Raises ``OSError`` for a closed descriptor and ``ValueError`` for a negative one,
    as ``select.select`` does.
    """

    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        return bool(selector.select(max(0.0, timeout_seconds)))
