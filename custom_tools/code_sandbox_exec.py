"""Apply a Linux Landlock filesystem sandbox, then exec one command.

This file is executed directly as ``python -I -S code_sandbox_exec.py`` in the
child process, before the agent-authored command replaces it. It must depend
only on the Python standard library and must never import project modules
because the runtime launches it with isolated mode.

Landlock is an allowlist. Everything below a granted directory receives the
granted rights and nothing else is reachable, including secret files outside
the workspace. Landlock also stops the sandboxed process tree from inspecting
processes outside it (``/proc/<pid>/environ``, ``/proc/<pid>/mem``), which is
why removing secrets from the child's environment is not the only safeguard.

Usage: code_sandbox_exec.py <policy-json> <command> [args...]

``policy-json`` holds ``read`` (read and execute), ``write`` (full access),
and ``device`` (read/write existing device files) path lists, ``network``:
when false, TCP connect and bind are denied (Landlock ABI 4 and later; the
launcher refuses to start such a command on an older kernel), optional
``block_sockets``: when true (used by ``run_tool_script`` and document
conversion), also installs a Linux seccomp-bpf filter that denies ``socket``,
``socketpair``, and ``io_uring_setup`` (blocking UDP, TCP, raw, and other
sockets even through ``ctypes``) as well as non-native syscall ABIs and, on
x86_64, every x32-ABI call (x32 calls carry the native audit arch with bit
``0x40000000`` set in the call number, so they would otherwise slip past the
per-call checks; libseccomp and Docker's default profile deny them the same
way), optional positive-integer resource limits ``max_file_bytes``
(``RLIMIT_FSIZE``, restoring ``SIGXFSZ`` to ``SIG_DFL``),
``max_memory_bytes`` (``RLIMIT_AS``), and ``max_cpu_seconds`` (``RLIMIT_CPU``,
restoring ``SIGXCPU`` to ``SIG_DFL``) — whenever any resource limit is set,
``RLIMIT_CORE`` is set to 0 so a terminated child cannot dump document bytes to
disk — and optional ``parent_pid``: when set, installs ``PR_SET_PDEATHSIG``
with ``SIGKILL`` and exits immediately if the parent process already died, so
an orphaned child dies with its parent. Every rule path
is walked from ``/`` one component at a time with ``O_PATH | O_CLOEXEC |
O_NOFOLLOW`` and checked with ``fstat``: missing paths are skipped, and any
symbolic link (final or intermediate) is refused with status 126 before the
command runs so a post-planning link swap cannot widen the sandbox. Callers
building a policy must therefore pass canonical, link-free system paths (for
example ``/usr/bin`` where ``/bin`` is a symbolic link), as ``sandbox_policy``
does. Any failure to apply the sandbox exits with status 126 before the
command runs, so the command never executes unconfined.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import resource
import signal
import socket
import stat
import struct
import sys
from typing import Any, NoReturn

# Generic syscall numbers shared by x86_64 and aarch64 since Linux 5.13.
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_PDEATHSIG = 1
_PR_SET_SECCOMP = 22
_PR_SET_NO_NEW_PRIVS = 38
_SECCOMP_MODE_FILTER = 2

# Linux seccomp-bpf constants (identical on x86_64 and aarch64).
_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_JGE = 0x30
_BPF_K = 0x00
_BPF_RET = 0x06
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
# Offsets inside struct seccomp_data { int nr; __u32 arch; __u64 ip; __u64 args[6]; }.
_SECCOMP_DATA_NR_OFFSET = 0
_SECCOMP_DATA_ARCH_OFFSET = 4
# x32-ABI calls on x86_64 share AUDIT_ARCH_X86_64 and set this bit in the call number.
X32_SYSCALL_BIT = 0x40000000
# (AUDIT_ARCH_*, (__NR_socket, __NR_socketpair, __NR_io_uring_setup), has an x32 ABI) per 64-bit Linux arch.
_X86_64_SOCKET_BLOCK = (0xC000003E, (41, 53, 425), True)
_AARCH64_SOCKET_BLOCK = (0xC00000B7, (198, 199, 425), False)
_SOCKET_BLOCK_ARCH: dict[str, tuple[int, tuple[int, ...], bool]] = {
    "x86_64": _X86_64_SOCKET_BLOCK,
    "amd64": _X86_64_SOCKET_BLOCK,
    "aarch64": _AARCH64_SOCKET_BLOCK,
    "arm64": _AARCH64_SOCKET_BLOCK,
}
CHECK_SOCKET_BLOCK_ARG = "--check-socket-block"

_EXECUTE = 1 << 0
_WRITE_FILE = 1 << 1
_READ_FILE = 1 << 2
_READ_DIR = 1 << 3
_MAKE_CHAR = 1 << 6
_MAKE_BLOCK = 1 << 11
_REFER = 1 << 13
_TRUNCATE = 1 << 14
_IOCTL_DEV = 1 << 15
# ABI 6 (Linux 6.12+) scopes: block signals to, and abstract-socket
# connections with, processes outside the sandbox.
_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
_SCOPE_SIGNAL = 1 << 1
# ABI 4 (Linux 6.7+) network rights. Handling both with no port rule denies
# every TCP connection and listening socket; UDP is not covered by Landlock.
_NET_BIND_TCP = 1 << 0
_NET_CONNECT_TCP = 1 << 1
NETWORK_ABI = 4

# Rights that make sense on a regular file; directory-only rights are invalid
# on file rules and the kernel rejects them.
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE | _IOCTL_DEV

SANDBOX_FAILURE_EXIT_CODE = 126
SANDBOX_LINK_REFUSAL_PREFIX = "code sandbox: refusing path with symbolic link: "
# Extra headroom above the soft RLIMIT_CPU limit so Linux delivers SIGXCPU first
# (instead of immediate SIGKILL when soft == hard) while keeping a hard kill backstop.
_CPU_HARD_LIMIT_GRACE_SECONDS = 5


def _fail(message: str) -> NoReturn:
    sys.stderr.write(f"code sandbox: {message}\n")
    sys.stderr.flush()
    os._exit(SANDBOX_FAILURE_EXIT_CODE)


def _fail_link(path: str) -> NoReturn:
    safe_path = path.replace("\r", "\\r").replace("\n", "\\n")
    sys.stderr.write(f"{SANDBOX_LINK_REFUSAL_PREFIX}{safe_path}\n")
    sys.stderr.flush()
    os._exit(SANDBOX_FAILURE_EXIT_CODE)


def _handled_rights(abi: int) -> int:
    """All filesystem rights this kernel's Landlock ABI understands."""

    rights = (1 << 13) - 1  # ABI 1: execute .. make_sym
    if abi >= 2:
        rights |= _REFER
    if abi >= 3:
        rights |= _TRUNCATE
    if abi >= 5:
        rights |= _IOCTL_DEV
    return rights


def ruleset_attr(abi: int, handled_fs: int, handled_net: int = 0) -> bytes:
    """Pack struct landlock_ruleset_attr for this ABI.

    Fields: handled_access_fs, handled_access_net (ABI 4+), scoped (ABI 6+).
    ``handled_net`` is zero when the command may use the network. Passing a
    shorter struct is valid on every ABI; the kernel treats omitted trailing
    fields as zero.
    """

    if abi >= 6:
        return struct.pack("=QQQ", handled_fs, handled_net, _SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL)
    if abi >= NETWORK_ABI:
        return struct.pack("=QQ", handled_fs, handled_net)
    return struct.pack("=Q", handled_fs)


def _create_ruleset(libc: ctypes.CDLL, *, network: bool) -> tuple[int, int]:
    """Create a ruleset handling every filesystem right this kernel knows.

    Without ``network`` it also handles TCP connect and bind, so both are denied.
    """

    abi = libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET,
        None,
        ctypes.c_size_t(0),
        ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
    )
    if abi < 1:
        _fail(f"Linux Landlock is unavailable (errno {ctypes.get_errno()})")
    handled = _handled_rights(abi)
    if not network and abi < NETWORK_ABI:
        _fail(f"this kernel's Landlock (ABI {abi}) cannot limit the network; ABI {NETWORK_ABI} is needed")
    attr_bytes = ruleset_attr(abi, handled, 0 if network else _NET_BIND_TCP | _NET_CONNECT_TCP)
    attr = ctypes.create_string_buffer(attr_bytes, len(attr_bytes))
    ruleset_fd = libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET, attr, ctypes.c_size_t(len(attr_bytes)), ctypes.c_uint32(0)
    )
    if ruleset_fd < 0:
        _fail(f"could not create the Landlock ruleset (errno {ctypes.get_errno()})")
    return ruleset_fd, handled


def _policy_grants(policy: dict[str, Any], handled: int) -> list[tuple[str, int]]:
    read_rights = _EXECUTE | _READ_FILE | _READ_DIR
    device_rights = (_READ_FILE | _WRITE_FILE | _READ_DIR | _TRUNCATE | _IOCTL_DEV) & handled
    grants = [(path, read_rights) for path in policy.get("read", [])]
    grants += [(path, device_rights) for path in policy.get("device", [])]
    # Writable folders get every right except making device files, which code
    # never needs there. Links may be made (Python environments need them):
    # trusted code opens files without following links (ua_kernel.safe_open).
    write_rights = handled & ~(_MAKE_CHAR | _MAKE_BLOCK)
    grants += [(path, write_rights) for path in policy.get("write", [])]
    return grants


def _open_component(parent_fd: int, part: str, path: str) -> int | None:
    """Open one path component below ``parent_fd`` without following symbolic links."""

    try:
        return os.open(part, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent_fd)
    except FileNotFoundError:
        return None
    except NotADirectoryError:
        _fail(f"sandbox path component is not a directory for {path!r}")
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            _fail_link(path)
        _fail(f"could not open sandbox path {path!r}: {exc}")


def _rule_path_parts(path: str) -> list[str]:
    """Validate an absolute sandbox rule path and return its path components."""

    if not path or not path.startswith("/") or "\x00" in path:
        _fail(f"invalid sandbox path {path!r}")
    raw_parts = path.split("/")[1:]
    if any(part in {".", ".."} for part in raw_parts):
        _fail(f"invalid sandbox path {path!r}")
    return [part for part in raw_parts if part]


def _inspect_component(fd: int, path: str, *, require_dir: bool) -> bool:
    """Verify an opened descriptor is not a link (and is a directory when required); return is_dir."""

    try:
        st = os.fstat(fd)
    except OSError as exc:
        _fail(f"could not inspect sandbox path {path!r}: {exc}")
    if stat.S_ISLNK(st.st_mode):
        _fail_link(path)
    is_dir = stat.S_ISDIR(st.st_mode)
    if require_dir and not is_dir:
        _fail(f"sandbox path component is not a directory for {path!r}")
    return is_dir


def _open_rule_path(path: str) -> tuple[int, bool] | None:
    """Walk ``path`` from ``/`` with ``O_NOFOLLOW``; return ``(fd, is_dir)`` or None if missing."""

    parts = _rule_path_parts(path)
    try:
        current_fd = os.open("/", os.O_PATH | os.O_CLOEXEC | os.O_DIRECTORY)
    except OSError as exc:
        _fail(f"could not open root directory for {path!r}: {exc}")
    is_dir = True
    try:
        for index, part in enumerate(parts):
            next_fd = _open_component(current_fd, part, path)
            if next_fd is None:
                os.close(current_fd)
                return None
            os.close(current_fd)
            current_fd = next_fd
            is_dir = _inspect_component(current_fd, path, require_dir=index < len(parts) - 1)
    except BaseException:
        os.close(current_fd)
        raise
    return current_fd, is_dir


def _add_rule(libc: ctypes.CDLL, ruleset_fd: int, path: str, rights: int) -> None:
    """Grant ``rights`` below ``path``; missing paths are skipped and symbolic links fail closed."""

    opened = _open_rule_path(path)
    if opened is None:
        return
    path_fd, is_dir = opened
    try:
        allowed = rights if is_dir else rights & _FILE_RIGHTS
        # struct landlock_path_beneath_attr is packed: __u64 then __s32.
        rule = ctypes.create_string_buffer(struct.pack("=Qi", allowed, path_fd), 12)
        result = libc.syscall(
            _SYS_LANDLOCK_ADD_RULE,
            ctypes.c_int(ruleset_fd),
            ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
            rule,
            ctypes.c_uint32(0),
        )
        if result != 0:
            _fail(f"could not add sandbox rule for {path!r} (errno {ctypes.get_errno()})")
    finally:
        os.close(path_fd)


def _bpf_stmt(code: int, k: int, jt: int = 0, jf: int = 0) -> bytes:
    return struct.pack("<HBBI", code, jt, jf, k)


def _socket_block_spec() -> tuple[int, tuple[int, ...], bool]:
    arch = platform.machine().lower()
    spec = _SOCKET_BLOCK_ARCH.get(arch)
    if spec is None:
        _fail(f"seccomp socket filter is unsupported on architecture {arch!r}")
    return spec


def _socket_block_bpf() -> bytes:
    """Seccomp-BPF program returning EPERM for non-native ABIs, x32 calls, socket, socketpair, and io_uring_setup.

    Layout: load arch; wrong arch -> deny; load nr; each check jumps to deny on
    a match; otherwise allow. Jump offsets count from the next instruction, so
    they are computed from the number of checks rather than written by hand.
    """

    audit_arch, denied_numbers, has_x32 = _socket_block_spec()
    # (jump op, constant) pairs; any match denies.
    checks = [(_BPF_JGE, X32_SYSCALL_BIT)] if has_x32 else []
    checks += [(_BPF_JEQ, nr) for nr in denied_numbers]
    count = len(checks)
    deny = _SECCOMP_RET_ERRNO | errno.EPERM
    return b"".join(
        (
            # Reject any non-native syscall ABI (e.g. 32-bit int 0x80 on x86_64).
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_DATA_ARCH_OFFSET),
            _bpf_stmt(_BPF_JMP | _BPF_JEQ | _BPF_K, audit_arch, 0, count + 2),
            # Load the call number; deny x32 calls, socket creation and io_uring_setup.
            _bpf_stmt(_BPF_LD | _BPF_W | _BPF_ABS, _SECCOMP_DATA_NR_OFFSET),
            *(_bpf_stmt(_BPF_JMP | op | _BPF_K, k, count - index, 0) for index, (op, k) in enumerate(checks)),
            _bpf_stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ALLOW),
            _bpf_stmt(_BPF_RET | _BPF_K, deny),
        )
    )


def _apply_socket_block(libc: ctypes.CDLL) -> None:
    """Install the seccomp-bpf socket filter (fails closed with status 126 on any error)."""

    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        _fail(f"could not set no_new_privs for socket filter (errno {ctypes.get_errno()})")
    prog = _socket_block_bpf()
    prog_buf = ctypes.create_string_buffer(prog, len(prog))
    fprog = struct.pack("@HP", len(prog) // 8, ctypes.addressof(prog_buf))
    fprog_buf = ctypes.create_string_buffer(fprog, len(fprog))
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, fprog_buf, 0, 0) != 0:
        _fail(f"could not apply seccomp socket filter (errno {ctypes.get_errno()})")


def _check_socket_block(libc: ctypes.CDLL) -> None:
    """Self-test mode: install the seccomp socket filter and verify UDP sockets are refused.

    A native ``socket`` call must fail with EPERM. On x86_64 the x32 form of the
    same call must fail too: EPERM from the filter, or ENOSYS where the kernel
    has x32 turned off (both mean no socket was made).
    """

    _, denied_numbers, has_x32 = _socket_block_spec()
    _apply_socket_block(libc)
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    except OSError as exc:
        if exc.errno != errno.EPERM:
            _fail(f"seccomp socket filter returned unexpected errno {exc.errno}")
    else:
        sock.close()
        _fail("seccomp socket filter did not reject AF_INET UDP socket")
    if has_x32:
        _check_x32_socket_refused(libc, X32_SYSCALL_BIT | denied_numbers[0])


def _check_x32_socket_refused(libc: ctypes.CDLL, x32_socket_nr: int) -> None:
    fd = libc.syscall(ctypes.c_long(x32_socket_nr), socket.AF_INET, socket.SOCK_DGRAM, 0)
    if fd >= 0:
        os.close(fd)
        _fail("seccomp socket filter did not reject the x32 AF_INET UDP socket call")
    err = ctypes.get_errno()
    if err not in (errno.EPERM, errno.ENOSYS):
        _fail(f"seccomp socket filter returned unexpected errno {err} for the x32 socket call")


def _restrict_self(libc: ctypes.CDLL, ruleset_fd: int) -> None:
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        _fail(f"could not set no_new_privs (errno {ctypes.get_errno()})")
    if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset_fd), ctypes.c_uint32(0)) != 0:
        _fail(f"could not apply the Landlock ruleset (errno {ctypes.get_errno()})")
    os.close(ruleset_fd)


def _parse_positive_limit(policy: dict[str, Any], key: str) -> int | None:
    raw = policy.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        _fail(f"invalid {key} limit: {raw!r}")
    return raw


def _set_rlimit_capped(
    limit_kind: int,
    requested: int,
    label: str,
    *,
    hard_extra: int = 0,
) -> None:
    try:
        _, cur_hard = resource.getrlimit(limit_kind)
        soft = requested if cur_hard == resource.RLIM_INFINITY else min(requested, cur_hard)
        hard_target = soft + hard_extra
        hard = hard_target if cur_hard == resource.RLIM_INFINITY else min(hard_target, cur_hard)
        resource.setrlimit(limit_kind, (soft, hard))
    except (OSError, ValueError) as exc:
        _fail(f"could not apply {label} limit: {exc}")


def _apply_parent_death_signal(libc: ctypes.CDLL, expected_parent_pid: int | None) -> None:
    """Arrange for the kernel to send SIGKILL when the spawning parent dies."""

    if expected_parent_pid is None:
        return
    if libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
        _fail(f"could not set parent-death signal (errno {ctypes.get_errno()})")
    if os.getppid() != expected_parent_pid:
        _fail("parent process exited before sandbox exec")


def _apply_resource_limits(
    max_file_bytes: int | None,
    max_memory_bytes: int | None,
    max_cpu_seconds: int | None = None,
) -> None:
    """Apply optional file-size, address-space, and CPU-time limits and disable core dumps before exec."""

    if max_file_bytes is None and max_memory_bytes is None and max_cpu_seconds is None:
        return
    # Disable core dumps so SIGXFSZ, SIGXCPU, or an allocation abort cannot write document bytes to disk.
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (OSError, ValueError) as exc:
        _fail(f"could not disable core dumps: {exc}")
    if max_file_bytes is not None:
        _set_rlimit_capped(resource.RLIMIT_FSIZE, max_file_bytes, "max_file_bytes")
        # Python ignores SIGXFSZ by default; restore default action so the child stops immediately.
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
    if max_memory_bytes is not None:
        _set_rlimit_capped(resource.RLIMIT_AS, max_memory_bytes, "max_memory_bytes")
    if max_cpu_seconds is not None:
        _set_rlimit_capped(
            resource.RLIMIT_CPU,
            max_cpu_seconds,
            "max_cpu_seconds",
            hard_extra=_CPU_HARD_LIMIT_GRACE_SECONDS,
        )
        signal.signal(signal.SIGXCPU, signal.SIG_DFL)


def _main(argv: list[str]) -> None:
    if len(argv) == 2 and argv[1] == CHECK_SOCKET_BLOCK_ARG:
        _check_socket_block(ctypes.CDLL(None, use_errno=True))
        return
    if len(argv) < 3:
        _fail("usage: code_sandbox_exec.py <policy-json> <command> [args...]")
    try:
        policy = json.loads(argv[1])
    except json.JSONDecodeError as exc:
        _fail(f"invalid policy: {exc}")
    max_file_bytes = _parse_positive_limit(policy, "max_file_bytes")
    max_memory_bytes = _parse_positive_limit(policy, "max_memory_bytes")
    max_cpu_seconds = _parse_positive_limit(policy, "max_cpu_seconds")
    parent_pid = _parse_positive_limit(policy, "parent_pid")
    command = argv[2:]
    libc = ctypes.CDLL(None, use_errno=True)
    _apply_parent_death_signal(libc, parent_pid)
    ruleset_fd, handled = _create_ruleset(libc, network=bool(policy.get("network", False)))
    for path, rights in _policy_grants(policy, handled):
        _add_rule(libc, ruleset_fd, path, rights & handled)
    _restrict_self(libc, ruleset_fd)
    if policy.get("block_sockets"):
        _apply_socket_block(libc)
    _apply_resource_limits(max_file_bytes, max_memory_bytes, max_cpu_seconds)
    try:
        os.execvp(command[0], command)
    except OSError as exc:
        sys.stderr.write(f"{command[0]}: {exc}\n")
        os._exit(127)


if __name__ == "__main__":
    _main(sys.argv)
