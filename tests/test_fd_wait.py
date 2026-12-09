"""Reading a child's pipe or pseudo-terminal works whatever the descriptor's number.

``select.select`` refuses descriptors of 1024 and above, which a long-running broker
reaches once it holds that many files and sockets (the full test suite does too). Each
test here gives the code under test a descriptor above that limit.
"""

from __future__ import annotations

import os
import resource
import subprocess
import sys
import time
from collections.abc import Iterator

import pytest

from runtime_hosting.ssh_credentials import _drain_fd_with_timeout, _read_line_with_deadline
from secure_tool_broker.bitwarden_cli import _run_bw_with_pty
from secure_tool_broker.fd_wait import wait_readable

SELECT_LIMIT = 1024
HIGH_FD = 1500


@pytest.fixture
def descriptor_room() -> Iterator[None]:
    """Allow descriptors above HIGH_FD for the test, restoring the old limit after."""

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = HIGH_FD + 200
    if hard != resource.RLIM_INFINITY and hard < wanted:
        pytest.skip(f"the open-file limit ({hard}) is too low for descriptors above {SELECT_LIMIT}")
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.fixture
def high_pipe(descriptor_room: None) -> Iterator[tuple[int, int]]:
    """A pipe whose read end is HIGH_FD: (read_fd, write_fd)."""

    read_fd, write_fd = os.pipe()
    os.dup2(read_fd, HIGH_FD)
    os.close(read_fd)
    try:
        yield HIGH_FD, write_fd
    finally:
        for fd in (HIGH_FD, write_fd):
            try:
                os.close(fd)
            except OSError:
                pass


def test_wait_readable_sees_data_end_of_file_and_silence_on_a_high_descriptor(high_pipe: tuple[int, int]) -> None:
    read_fd, write_fd = high_pipe

    assert wait_readable(read_fd, 0.05) is False
    os.write(write_fd, b"x")
    assert wait_readable(read_fd, 0) is True
    assert os.read(read_fd, 1) == b"x"
    os.close(write_fd)
    assert wait_readable(read_fd, 1) is True  # end of file is readable
    assert os.read(read_fd, 1) == b""


def test_ssh_agent_socket_line_and_drained_output_are_read_from_a_high_descriptor(high_pipe: tuple[int, int]) -> None:
    read_fd, write_fd = high_pipe
    os.write(write_fd, b"SSH_AUTH_SOCK=/tmp/agent.sock; export SSH_AUTH_SOCK;\nrest")

    line, timed_out = _read_line_with_deadline(read_fd, deadline=time.monotonic() + 2)
    assert (line, timed_out) == ("SSH_AUTH_SOCK=/tmp/agent.sock; export SSH_AUTH_SOCK;", False)

    os.write(write_fd, b"agent pid 42\n")
    # Before the fix select() raised here and the drain returned nothing, hiding the output.
    assert "agent pid 42" in _drain_fd_with_timeout(read_fd, timeout_seconds=0.3)


def test_bw_output_is_read_through_a_pseudo_terminal_numbered_above_the_select_limit(descriptor_room: None) -> None:
    # Fill the low descriptors so the pseudo-terminal pty.openpty() makes gets a number above the limit.
    held: list[int] = []
    try:
        while not held or held[-1] < SELECT_LIMIT:
            held.append(os.open(os.devnull, os.O_RDONLY))
        result = _run_bw_with_pty([sys.executable, "-c", "print('vault-ok')"], env=dict(os.environ), timeout_seconds=30)
    finally:
        for fd in held:
            os.close(fd)

    assert isinstance(result, subprocess.CompletedProcess), result
    assert result.returncode == 0 and "vault-ok" in result.stdout
