"""Broker-owned Sealbox SSH credential material, ephemeral ssh-agent, and secret scrubbing.

Secrets are resolved only in the trusted broker process (never in agent
processes) within the verified owner scope, loaded into a private ephemeral
``ssh-agent`` via standard input so private keys never touch disk, kept under
``InstanceLayout.ssh_ephemeral_dir`` (never under ``/dev`` or ``workspaces/``),
and scrubbed across both streaming reads and complete transcripts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
import fcntl
import logging
import os
from pathlib import Path
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from typing import Protocol

from runtime_hosting.execution_contracts import (
    InteractiveSessionV1,
    OwnerScopeKind,
    OwnerScopeV1,
    ssh_public_key_sha256_fingerprint,
)
from runtime_hosting.ssh_network import ssh_host_key_alias
from secure_tool_broker.credential_catalog import ResolvedCredentialField, resolve_secret_field
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from secure_tool_broker.fd_wait import wait_readable
from secure_tool_broker.redaction import redact_text
from secure_tools.providers import ToolResult

CATALOG_BINDING_PREFIX = "catalog:"
SSH_EPHEMERAL_DIR_PREFIX = "ua-ssh-"
MIN_EXACT_SCRUB_SECRET_LENGTH = 6
FORBIDDEN_EXTRA_SECRET_FIELDS: frozenset[str] = frozenset(
    {"admin_password", "ssh_private_key", "ssh_passphrase"}
)

_LOGGER = logging.getLogger(__name__)
_REDACTED_TEXT = "[REDACTED]"
_REDACTED_BYTES = b"[REDACTED]"
_AGENT_SOCKET_RELATIVE = "./s"
_AGENT_PID_FILENAME = "agent.pid"
_SSH_PID_FILENAME = "ssh.pid"
_PASSWORD_FIFO_RELATIVE = "./pw.fifo"
_PEM_HEADER_PREFIX = "-----BEGIN "
_PEM_FOOTER_PREFIX = "-----END "
_ASKPASS_HELPER_PATH = Path(__file__).resolve().with_name("_ssh_askpass_helper.sh")
_ALLOWED_SUBPROCESS_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
_TOKEN_ALNUM_BYTES = frozenset(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)
_TOKEN_BYTES = _TOKEN_ALNUM_BYTES | frozenset(b"_.=-")
_MAX_PATTERN_HOLDBACK_BYTES = 1024
_DEFAULT_QUIET_RELEASE_SECONDS = 0.3
_DEFAULT_AGENT_START_TIMEOUT_SECONDS = 5.0
_AGENT_KEEPER_CODE = (
    "import os, sys; "
    "print(os.environ['SSH_AGENT_PID'], flush=True); "
    "sys.stdin.buffer.read()"
)

SecretFieldResolver = Callable[[str, str, OwnerScopeV1], str | None]
KnownHostsLineProvider = Callable[[InteractiveSessionV1], tuple[str, str]]


def _resolve_askpass_python_executable(python_executable: str | None) -> str | None:
    """Resolve the broker's configured Python interpreter to a canonical absolute path."""

    if not python_executable:
        return None
    candidate = Path(python_executable)
    if candidate.is_absolute():
        return str(candidate.resolve())
    found = shutil.which(python_executable)
    return str(Path(found).resolve()) if found else None


def _build_askpass_env(
    mode_key: str,
    mode_value: str,
    *,
    python_executable: str | None,
    logger: logging.Logger = _LOGGER,
) -> dict[str, str]:
    """Build the broker-private environment variables for one SSH_ASKPASS invocation."""

    env: dict[str, str] = {
        "SSH_ASKPASS": str(_ASKPASS_HELPER_PATH),
        "SSH_ASKPASS_REQUIRE": "force",
        "DISPLAY": "none",
        mode_key: mode_value,
    }
    resolved_python = _resolve_askpass_python_executable(python_executable)
    if resolved_python:
        env["UA_SSH_ASKPASS_PYTHON"] = resolved_python
    elif python_executable:
        logger.warning(
            "Configured SSH askpass Python interpreter could not be resolved; "
            "falling back to PATH lookup. event=ssh_askpass_python_unresolved python_executable=%s",
            python_executable,
        )
    return env


def build_ssh_subprocess_env(
    *,
    extra: Mapping[str, str] | None = None,
    python_executable: str | None = None,
    include_term: bool = False,
) -> dict[str, str]:
    """Build a short allowlisted environment for OpenSSH binaries and helpers.

    Never passes the broker's full process environment (which holds Sealbox
    tokens, broker tokens, and other tool secrets) into ``ssh``, ``ssh-agent``,
    ``ssh-add``, or ``SSH_ASKPASS`` subprocesses.
    """

    keys = (*_ALLOWED_SUBPROCESS_ENV_KEYS, "TERM") if include_term else _ALLOWED_SUBPROCESS_ENV_KEYS
    env: dict[str, str] = {}
    for key in keys:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    path_value = env.get("PATH") or os.defpath
    if python_executable:
        py_dir = str(Path(python_executable).resolve().parent)
        path_parts = [part for part in path_value.split(os.pathsep) if part]
        if py_dir and py_dir not in path_parts:
            path_value = os.pathsep.join([py_dir, *path_parts])
    env["PATH"] = path_value
    if extra:
        for key, value in extra.items():
            env[key] = value
    return env


def _resolve_material_path(path: Path, working_dir: Path | None) -> Path:
    if path.is_absolute() or working_dir is None:
        return path
    if ".." in path.parts:
        raise PermissionError("Relative SSH material path must not traverse parent directories.")
    return working_dir / path


def _format_relative_ssh_path(path: Path, working_dir: Path | None) -> str:
    if working_dir is not None and not path.is_absolute():
        parts = path.parts
        if ".." in parts:
            raise PermissionError("Relative SSH material path must not traverse parent directories.")
        if not parts:
            raise PermissionError("Relative SSH material path must not be empty.")
        return f"./{'/'.join(parts)}"
    return str(path)


@dataclass(frozen=True)
class SSHCredentialMaterial:
    """Broker-prepared SSH identity and known-hosts material for one session."""

    identity_file: Path
    known_hosts_file: Path
    ssh_auth_sock: str | None = None
    working_dir: Path | None = None
    public_key: str | None = None
    touched_secrets: tuple[str, ...] = field(default=(), repr=False)

    def resolved_identity_file(self) -> Path:
        return _resolve_material_path(self.identity_file, self.working_dir)

    def resolved_known_hosts_file(self) -> Path:
        return _resolve_material_path(self.known_hosts_file, self.working_dir)

    def argv_identity_file(self) -> str:
        return _format_relative_ssh_path(self.identity_file, self.working_dir)

    def argv_known_hosts_file(self) -> str:
        return _format_relative_ssh_path(self.known_hosts_file, self.working_dir)


@dataclass(frozen=True)
class SSHAskpassContext:
    """Environment updates and private working dir for one SSH_ASKPASS invocation."""

    env: dict[str, str]
    working_dir: Path | None = None
    touched_secrets: tuple[str, ...] = field(default=(), repr=False)


@dataclass
class _EphemeralAgentHandle:
    keeper_proc: subprocess.Popen[bytes]
    agent_pid: int
    agent_start_time: int | None


class SSHCredentialMaterialProvider(Protocol):
    def prepare(
        self, session: InteractiveSessionV1
    ) -> AbstractContextManager[SSHCredentialMaterial]: ...


@dataclass(frozen=True)
class ConfiguredSSHCredentialMaterialProvider:
    """Resolve only operator-configured binding ids to broker-owned key paths."""

    materials: dict[str, SSHCredentialMaterial]

    def prepare(
        self, session: InteractiveSessionV1
    ) -> AbstractContextManager[SSHCredentialMaterial]:
        material = self.materials.get(session.target.credential_binding_id)
        if material is None:
            raise PermissionError("SSH credential binding is not installed in this broker.")
        return nullcontext(material)


def is_short_secret(value: str) -> bool:
    """Return True when a secret is shorter than the exact-match scrubbing threshold."""

    return len(value.strip()) < MIN_EXACT_SCRUB_SECRET_LENGTH


class InvalidSSHCredentialValueError(ValueError):
    """Raised when a stored Sealbox SSH secret violates single-line stdin framing."""

    def __init__(self, *, credential_key: str, field_name: str, message: str) -> None:
        super().__init__(message)
        self.credential_key = credential_key
        self.field_name = field_name


def validate_single_line_secret(
    value: str, *, credential_key: str, field_name: str
) -> None:
    """Refuse line breaks or NUL bytes in secrets framed as single stdin lines."""

    if "\n" in value or "\r" in value or "\x00" in value:
        raise InvalidSSHCredentialValueError(
            credential_key=credential_key,
            field_name=field_name,
            message=(
                f"SSH credential {credential_key!r} field {field_name!r} must be a single line "
                "without line breaks or NUL bytes; update the stored credential and retry."
            ),
        )


def _extract_scrub_variants(secret: str) -> tuple[str, ...]:
    """Return exact strings (full secret plus non-header PEM body lines) to scrub."""

    stripped = secret.strip()
    if len(stripped) < MIN_EXACT_SCRUB_SECRET_LENGTH:
        return ()
    variants: list[str] = [stripped]
    if "\n" in stripped:
        for raw_line in stripped.splitlines():
            line = raw_line.strip()
            if (
                len(line) >= MIN_EXACT_SCRUB_SECRET_LENGTH
                and not line.startswith(_PEM_HEADER_PREFIX)
                and not line.startswith(_PEM_FOOTER_PREFIX)
            ):
                variants.append(line)
    # Deduplicate while ordering longest-first so full values replace before substrings.
    return tuple(sorted(set(variants), key=len, reverse=True))


class SessionSecretScrubber:
    """Tracks exact Sealbox secrets touched by one SSH session and scrubs all outputs.

    Combines exact longest-first matching (with streaming prefix holdback via
    ``StreamSecretScrubber``) and ``secure_tool_broker.redaction.redact_text``.
    """

    def __init__(
        self,
        initial_secrets: Iterable[str] = (),
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._logger = logger or _LOGGER
        self._lock = threading.Lock()
        self._text_secrets: tuple[str, ...] = ()
        self._byte_secrets: tuple[bytes, ...] = ()
        self._short_secret_warned = False
        for item in initial_secrets:
            self.register(item)

    def register(self, secret: str | None) -> bool:
        """Register a touched secret for exact scrubbing.

        Returns False and logs a warning (without logging the secret) when the
        value is shorter than ``MIN_EXACT_SCRUB_SECRET_LENGTH``.
        """

        if not secret:
            return False
        variants = _extract_scrub_variants(secret)
        if not variants:
            if not self._short_secret_warned:
                self._short_secret_warned = True
                self._logger.warning(
                    "Stored SSH secret is shorter than the exact-match scrubbing threshold; "
                    "rotate it to at least %d characters. "
                    "event=ssh_short_secret_skipped_from_exact_scrubbing min_length=%d",
                    MIN_EXACT_SCRUB_SECRET_LENGTH,
                    MIN_EXACT_SCRUB_SECRET_LENGTH,
                )
            return False
        with self._lock:
            merged_text = set(self._text_secrets)
            merged_text.update(variants)
            ordered_text = tuple(sorted(merged_text, key=len, reverse=True))
            self._text_secrets = ordered_text
            self._byte_secrets = tuple(item.encode("utf-8") for item in ordered_text)
        return True

    def register_many(self, secrets_iter: Iterable[str | None]) -> None:
        for item in secrets_iter:
            self.register(item)

    @property
    def byte_patterns(self) -> tuple[bytes, ...]:
        with self._lock:
            return self._byte_secrets

    @property
    def text_patterns(self) -> tuple[str, ...]:
        with self._lock:
            return self._text_secrets

    def scrub_text(self, value: str) -> str:
        """Scrub all exact registered secrets and standard broker token patterns."""

        if not value:
            return value
        result = value
        for pattern in self.text_patterns:
            if pattern in result:
                result = result.replace(pattern, _REDACTED_TEXT)
        return redact_text(result)

    def scrub_bytes(self, data: bytes) -> bytes:
        """Scrub exact UTF-8 byte secrets before decoding, plus standard token patterns."""

        if not data:
            return data
        result = data
        for pattern in self.byte_patterns:
            if pattern in result:
                result = result.replace(pattern, _REDACTED_BYTES)
        # Preserve non-UTF-8 binary bytes via surrogateescape while redacting token regexes.
        decoded = result.decode("utf-8", errors="surrogateescape")
        redacted = redact_text(decoded)
        if redacted != decoded:
            return redacted.encode("utf-8", errors="surrogateescape")
        return result

    def strip_trailing_secret_prefix(self, data: bytes) -> bytes:
        """Drop any trailing suffix that strictly prefixes a registered exact secret."""

        if not data:
            return data
        prefix_len = _trailing_prefix_holdback(data, self.byte_patterns)
        if prefix_len > 0:
            return data[:-prefix_len]
        return data

    def new_stream_scrubber(
        self,
        *,
        max_pattern_holdback: int = _MAX_PATTERN_HOLDBACK_BYTES,
        quiet_release_seconds: float = _DEFAULT_QUIET_RELEASE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> "StreamSecretScrubber":
        """Create a chunk-safe streaming scrubber for PTY or command output."""

        return StreamSecretScrubber(
            self,
            max_pattern_holdback=max_pattern_holdback,
            quiet_release_seconds=quiet_release_seconds,
            clock=clock,
        )


class StreamSecretScrubber:
    """Streaming byte scrubber that prevents secrets split across chunks from leaking.

    Holds back the larger of:
    1. the longest trailing suffix that strictly prefixes any registered exact
       secret, and
    2. the trailing run of token characters (``[A-Za-z0-9_.=-]``) counted from
       its first letter or digit (bounded by ``max_pattern_holdback`` bytes) so
       token patterns recognized by ``redact_text`` (GitHub/GitLab/Slack/broker
       tokens, API keys, JWTs) are scrubbed even when split across arbitrary
       read boundaries. Pure punctuation runs with no letter or digit (such as
       steady progress dots ``....`` or separators ``----``) are released at
       once rather than held or counted toward ``max_pattern_holdback``.

    Interactive output that ends in a word (such as ``Enter the new hostname``,
    ``Username``, ``--More--``, typed echoes, or trailing terminal escape
    sequences) is released by ``release_quiet()`` once no new bytes arrive for
    ``quiet_release_seconds`` (default 300 ms), after passing through
    ``scrub_bytes()`` and while still retaining any trailing prefix of a
    registered exact secret. Because programs emit a token in one burst, a
    transport stall longer than ``quiet_release_seconds`` inside an
    unregistered pattern token is the accepted trade-off for prompt liveness.

    Fail-closed bound for long runs: when a trailing run of token characters
    reaches ``max_pattern_holdback`` bytes (default 1024), the entire run is
    replaced with ``[REDACTED]`` and any remaining contiguous token bytes are
    dropped until a non-token boundary arrives (or ``flush()``), so no prefix
    or suffix of an overlong split token (such as a 2 KB JWT) can leak.
    """

    def __init__(
        self,
        scrubber: SessionSecretScrubber,
        *,
        max_pattern_holdback: int = _MAX_PATTERN_HOLDBACK_BYTES,
        quiet_release_seconds: float = _DEFAULT_QUIET_RELEASE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._scrubber = scrubber
        self._max_pattern_holdback = max(0, int(max_pattern_holdback))
        self._quiet_release_seconds = max(0.0, float(quiet_release_seconds))
        self._clock = clock
        self._pending = bytearray()
        self._last_feed_at: float | None = None
        self._dropping_overlong_token = False

    def feed(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        self._last_feed_at = self._clock()
        if self._dropping_overlong_token:
            idx = 0
            chunk_len = len(chunk)
            while idx < chunk_len and chunk[idx] in _TOKEN_BYTES:
                idx += 1
            if idx >= chunk_len:
                return b""
            self._dropping_overlong_token = False
            chunk = chunk[idx:]

        self._pending.extend(chunk)
        # Replace any complete exact matches already present in the pending buffer.
        buf = bytes(self._pending)
        patterns = self._scrubber.byte_patterns
        for pattern in patterns:
            if pattern in buf:
                buf = buf.replace(pattern, _REDACTED_BYTES)

        trailing_token_run = (
            _trailing_token_run_length(buf) if self._max_pattern_holdback > 0 else 0
        )
        if self._max_pattern_holdback > 0 and trailing_token_run >= self._max_pattern_holdback:
            emit_prefix = buf[:-trailing_token_run]
            self._pending.clear()
            self._dropping_overlong_token = True
            scrubbed_prefix = self._scrubber.scrub_bytes(emit_prefix) if emit_prefix else b""
            return scrubbed_prefix + _REDACTED_BYTES

        holdback = max(
            _trailing_prefix_holdback(buf, patterns),
            trailing_token_run,
        )
        if holdback > 0:
            emit_raw = buf[:-holdback]
            self._pending = bytearray(buf[-holdback:])
        else:
            emit_raw = buf
            self._pending.clear()
        return self._scrubber.scrub_bytes(emit_raw) if emit_raw else b""

    def time_until_quiet_release(self) -> float | None:
        """Return seconds until held token bytes can release, or None if none are releasable."""

        if not self._pending or self._last_feed_at is None or self._dropping_overlong_token:
            return None
        prefix_holdback = _trailing_prefix_holdback(
            bytes(self._pending),
            self._scrubber.byte_patterns,
        )
        if len(self._pending) <= prefix_holdback:
            return None
        elapsed = self._clock() - self._last_feed_at
        return max(0.0, self._quiet_release_seconds - elapsed)

    def release_quiet(self) -> bytes:
        """Release held non-secret token bytes after ``quiet_release_seconds`` of silence."""

        if not self._pending or self._last_feed_at is None or self._dropping_overlong_token:
            return b""
        if (self._clock() - self._last_feed_at) < self._quiet_release_seconds:
            return b""
        buf = bytes(self._pending)
        patterns = self._scrubber.byte_patterns
        for pattern in patterns:
            if pattern in buf:
                buf = buf.replace(pattern, _REDACTED_BYTES)
        prefix_holdback = _trailing_prefix_holdback(buf, patterns)
        if prefix_holdback > 0:
            emit_raw = buf[:-prefix_holdback]
            self._pending = bytearray(buf[-prefix_holdback:])
        else:
            emit_raw = buf
            self._pending.clear()
        return self._scrubber.scrub_bytes(emit_raw) if emit_raw else b""

    def flush(self) -> bytes:
        self._dropping_overlong_token = False
        if not self._pending:
            return b""
        remaining = bytes(self._pending)
        self._pending.clear()
        return self._scrubber.scrub_bytes(remaining)


def _trailing_prefix_holdback(buf: bytes, patterns: tuple[bytes, ...]) -> int:
    """Return the length of the longest suffix of ``buf`` that strictly prefixes a pattern."""

    if not buf or not patterns:
        return 0
    buf_len = len(buf)
    holdback = 0
    for pattern in patterns:
        max_prefix = min(buf_len, len(pattern) - 1)
        if max_prefix <= holdback:
            continue
        for length in range(max_prefix, holdback, -1):
            if buf.endswith(pattern[:length]):
                holdback = length
                break
    return holdback


def _trailing_token_run_length(buf: bytes) -> int:
    """Return the trailing token-run length from its first letter or digit, or 0 if none.

    Pure punctuation runs (such as progress dots ``....`` or separators
    ``====``) never form a pattern token in ``redact_text`` because every
    recognized prefix and JWT contains letters or digits. Likewise, no pattern
    in ``redact_text`` contains ``..``, so any ``..`` (such as ``Installing...``)
    terminates a candidate pattern token immediately while exact stored secrets
    remain protected by ``_trailing_prefix_holdback``.
    """

    if not buf:
        return 0
    run_start = len(buf)
    while run_start > 0 and buf[run_start - 1] in _TOKEN_BYTES:
        run_start -= 1
    if run_start == len(buf):
        return 0
    double_dot = buf.rfind(b"..", run_start)
    if double_dot != -1:
        run_start = double_dot + 2
    for idx in range(run_start, len(buf)):
        if buf[idx] in _TOKEN_ALNUM_BYTES:
            return len(buf) - idx
    return 0


def _assert_safe_ephemeral_base_dir(base_dir: Path) -> Path:
    resolved = base_dir.expanduser().resolve()
    dev_root = Path("/dev").resolve()
    if resolved == dev_root or dev_root in resolved.parents:
        raise ValueError(
            "SSH ephemeral directory must not live under /dev (including /dev/shm), "
            "because the agent code sandbox permits /dev access. Use InstanceLayout.ssh_ephemeral_dir."
        )
    return resolved


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)


def _create_ephemeral_session_dir(base_dir: Path) -> Path:
    _ensure_private_dir(base_dir)
    for _ in range(16):
        candidate = base_dir / f"{SSH_EPHEMERAL_DIR_PREFIX}{secrets.token_hex(16)}"
        try:
            os.mkdir(candidate, 0o700)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("Could not allocate a unique ephemeral SSH directory.")


def _write_private_file(path: Path, payload: bytes, *, mode: int = 0o600) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, mode)
    try:
        os.fchmod(fd, mode)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)


def _wipe_and_unlink(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError:
        return
    if stat.S_ISREG(st.st_mode) and st.st_size > 0:
        flags = os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(path, flags)
            try:
                remaining = st.st_size
                zeros = b"\x00" * min(remaining, 65_536)
                while remaining > 0:
                    chunk = zeros if remaining >= len(zeros) else b"\x00" * remaining
                    written = os.write(fd, chunk)
                    remaining -= written
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _wipe_tree(directory: Path) -> None:
    try:
        dir_stat = os.lstat(directory)
    except OSError:
        return
    if not stat.S_ISDIR(dir_stat.st_mode):
        return
    for root, dirs, files in os.walk(directory, topdown=False, followlinks=False):
        root_path = Path(root)
        for name in files:
            _wipe_and_unlink(root_path / name)
        for name in dirs:
            child = root_path / name
            try:
                if child.is_symlink():
                    child.unlink(missing_ok=True)
                else:
                    child.rmdir()
            except OSError:
                pass
    shutil.rmtree(directory, ignore_errors=True)


def _read_line_with_deadline(fd: int, deadline: float) -> tuple[str | None, bool]:
    """Read one newline-terminated line from ``fd`` without blocking past ``deadline``.

    Returns ``(line, timed_out)``. ``line`` is None when the deadline expires
    before a newline or EOF arrives or when a line exceeds 256 bytes without a
    newline.
    """

    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, True
        if not wait_readable(fd, remaining):
            return None, True
        try:
            chunk = os.read(fd, 256)
        except OSError:
            return None, False
        if not chunk:
            first_line = bytes(buf).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            return first_line, False
        buf.extend(chunk)
        if b"\n" in buf:
            first_line = bytes(buf).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            return first_line, False
        if len(buf) >= 256:
            return None, False


def _drain_fd_with_timeout(
    fd: int,
    *,
    timeout_seconds: float = 0.3,
    max_bytes: int = 4096,
) -> str:
    """Read buffered bytes from ``fd`` without blocking past ``timeout_seconds``."""

    deadline = time.monotonic() + max(0.0, timeout_seconds)
    buf = bytearray()
    while len(buf) < max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            if not wait_readable(fd, remaining):
                break
        except (OSError, ValueError):
            break
        try:
            chunk = os.read(fd, min(1024, max_bytes - len(buf)))
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf).decode("utf-8", errors="replace")


def _find_child_ssh_agents(parent_pid: int) -> list[tuple[int, int | None]]:
    """Return ``(pid, start_time)`` for direct ``ssh-agent`` children of ``parent_pid`` on Linux."""

    if sys.platform != "linux" or parent_pid <= 1:
        return []
    child_pids: set[int] = set()
    used_children_file = False
    task_root = Path(f"/proc/{parent_pid}/task")
    try:
        for task_dir in task_root.iterdir():
            children_file = task_dir / "children"
            try:
                raw = children_file.read_text(encoding="utf-8", errors="ignore")
                used_children_file = True
            except OSError:
                continue
            for token in raw.split():
                if token.isdigit():
                    child_pids.add(int(token))
    except OSError:
        pass
    if not used_children_file:
        try:
            for entry in os.listdir("/proc"):
                if not entry.isdigit():
                    continue
                pid = int(entry)
                fields = _read_proc_stat_fields(pid)
                if fields is not None and len(fields) > 1 and fields[1] == str(parent_pid):
                    child_pids.add(pid)
        except OSError:
            return []
    found: list[tuple[int, int | None]] = []
    for child_pid in sorted(child_pids):
        if _pid_is_ssh_agent(child_pid):
            found.append((child_pid, _read_proc_start_time(child_pid)))
    return found


def _read_proc_stat_fields(pid: int) -> list[str] | None:
    if sys.platform != "linux":
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    _, sep, rest = stat_text.rpartition(")")
    if not sep:
        return None
    return rest.split()


def _read_proc_start_time(pid: int) -> int | None:
    """Return the kernel start-time tick (field 22 of ``/proc/<pid>/stat``) on Linux."""

    fields = _read_proc_stat_fields(pid)
    if fields is None or len(fields) <= 19:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _pid_is_ssh_agent(pid: int) -> bool:
    """Confirm a recorded PID still belongs to an ssh-agent process before signalling."""

    if pid <= 1 or pid == os.getpid():
        return False
    if sys.platform == "linux":
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        try:
            raw = cmdline_path.read_bytes()
            if raw:
                argv0 = raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                return Path(argv0).name == "ssh-agent"
        except OSError:
            pass
        try:
            comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="ignore").strip()
            return comm == "ssh-agent"
        except OSError:
            return False
    return _read_proc_comm(pid) == "ssh-agent"


def _pid_is_zombie(pid: int) -> bool:
    fields = _read_proc_stat_fields(pid)
    return fields is not None and len(fields) > 0 and fields[0] == "Z"


def _pid_matches_recorded_agent(pid: int, *, expected_start_time: int | None) -> bool:
    if not _pid_is_ssh_agent(pid):
        return False
    if sys.platform == "linux":
        if expected_start_time is None:
            return False
        actual_start_time = _read_proc_start_time(pid)
        if actual_start_time != expected_start_time:
            return False
    return True


def _parse_agent_pid_file(pid_file: Path) -> tuple[int, int | None] | None:
    try:
        st = os.lstat(pid_file)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    try:
        parts = pid_file.read_text(encoding="utf-8").strip().split()
    except OSError:
        return None
    if not parts:
        return None
    try:
        pid = int(parts[0])
        start_time = int(parts[1]) if len(parts) >= 2 else None
    except ValueError:
        return None
    return pid, start_time


def _terminate_pid(pid: int, *, expected_start_time: int | None) -> bool:
    if not _pid_matches_recorded_agent(pid, expected_start_time=expected_start_time):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except OSError:
        return False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if _pid_is_zombie(pid):
            return True
        if sys.platform == "linux" and expected_start_time is not None:
            if _read_proc_start_time(pid) != expected_start_time:
                return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return True
        time.sleep(0.05)
    if _pid_matches_recorded_agent(pid, expected_start_time=expected_start_time):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return True


def _read_proc_comm(pid: int) -> str | None:
    if sys.platform == "linux":
        try:
            comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="ignore").strip()
            return comm or None
        except OSError:
            return None
    if os.name != "posix":
        return None
    try:
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "comm="],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=build_ssh_subprocess_env(),
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    # macOS `ps -o comm=` may return a full path such as /usr/bin/ssh; normalize to basename.
    return Path(lines[0]).name or None


def record_ssh_child_pid(working_dir: Path | None, pid: int) -> None:
    """Record a spawned broker SSH client PID and kernel identity for crash-recovery sweeping."""

    if working_dir is None or pid <= 1:
        return
    pid_path = working_dir / _SSH_PID_FILENAME
    start_time = _read_proc_start_time(pid)
    comm = _read_proc_comm(pid) or ""
    if start_time is not None:
        payload = f"{pid} {start_time} {comm}\n" if comm else f"{pid} {start_time}\n"
    elif comm:
        payload = f"{pid} - {comm}\n"
    else:
        payload = f"{pid}\n"
    try:
        os.unlink(pid_path)
    except FileNotFoundError:
        pass
    except OSError:
        return
    try:
        _write_private_file(pid_path, payload.encode("utf-8"), mode=0o600)
    except OSError:
        pass


def _parse_ssh_pid_file(pid_file: Path) -> tuple[int, int | None, str | None] | None:
    try:
        st = os.lstat(pid_file)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    try:
        parts = pid_file.read_text(encoding="utf-8").strip().split(None, 2)
    except OSError:
        return None
    if not parts:
        return None
    try:
        pid = int(parts[0])
        start_time = None if len(parts) < 2 or parts[1] == "-" else int(parts[1])
        comm = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
    except ValueError:
        return None
    return pid, start_time, comm


def _pid_matches_recorded_ssh(
    pid: int,
    *,
    expected_start_time: int | None,
    expected_comm: str | None,
) -> bool:
    if pid <= 1 or pid == os.getpid():
        return False
    if sys.platform == "linux":
        if expected_start_time is None:
            return False
        if _read_proc_start_time(pid) != expected_start_time:
            return False
        if expected_comm is not None and _read_proc_comm(pid) != expected_comm:
            return False
        return True
    actual_comm = _read_proc_comm(pid)
    if actual_comm is None:
        return False
    if expected_comm is not None:
        return actual_comm == expected_comm
    return actual_comm == "ssh"


def _terminate_recorded_ssh_pid(
    pid: int,
    *,
    expected_start_time: int | None,
    expected_comm: str | None,
) -> bool:
    if not _pid_matches_recorded_ssh(
        pid,
        expected_start_time=expected_start_time,
        expected_comm=expected_comm,
    ):
        return False
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return False
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if _pid_is_zombie(pid):
            return True
        if sys.platform == "linux" and expected_start_time is not None:
            if _read_proc_start_time(pid) != expected_start_time:
                return True
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    if _pid_matches_recorded_ssh(
        pid,
        expected_start_time=expected_start_time,
        expected_comm=expected_comm,
    ):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return True


@contextmanager
def _base_dir_lock(base_dir: Path) -> Iterator[None]:
    """Serialize session-directory creation+locking against cross-process sweeps.

    Locking ``base_dir`` itself leaves zero extra files on disk and guarantees
    a sweep never observes an unlocked newly-created session directory or
    collides with ``_acquire_dir_owner_lock``.
    """

    resolved_base = _assert_safe_ephemeral_base_dir(base_dir)
    resolved_base.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(resolved_base, 0o700)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(resolved_base, flags)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def _create_locked_ephemeral_session_dir(base_dir: Path) -> tuple[Path, int]:
    """Create and exclusively lock an ephemeral SSH session dir atomically under ``_base_dir_lock``."""

    with _base_dir_lock(base_dir):
        session_dir = _create_ephemeral_session_dir(base_dir)
        try:
            owner_lock_fd = _acquire_dir_owner_lock(session_dir)
        except BaseException:
            _wipe_tree(session_dir)
            raise
        return session_dir, owner_lock_fd


def _acquire_dir_owner_lock(session_dir: Path) -> int:
    """Hold a non-blocking exclusive flock directly on ``session_dir`` for this process's lifetime.

    Locking the directory descriptor itself leaves zero extra files inside
    ``session_dir``. The kernel releases the lock automatically if the broker
    crashes or receives ``SIGKILL``, while preventing another live broker
    process (for example a concurrent worker process) from sweeping an active
    ephemeral directory.
    """

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(session_dir, flags)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _is_dir_locked_by_other_process(session_dir: Path) -> bool:
    """Return True if another live process currently holds an exclusive flock on ``session_dir``."""

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(session_dir, flags)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError as exc:
            if exc.errno in {errno.EAGAIN, errno.EACCES}:
                return True
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return False
    finally:
        os.close(fd)


def sweep_stale_ssh_ephemeral_dirs(
    base_dir: Path,
    *,
    active_dirs: Iterable[Path] = (),
    logger: logging.Logger | None = None,
) -> int:
    """Remove leftover broker SSH ephemeral directories, orphaned ssh clients, and ssh-agents after a crash."""

    log = logger or _LOGGER
    resolved_base = base_dir.expanduser().resolve()
    if not resolved_base.exists():
        return 0
    active_resolved = {Path(item).resolve() for item in active_dirs}
    swept = 0
    with _base_dir_lock(resolved_base):
        for entry in sorted(resolved_base.iterdir()):
            if not entry.name.startswith(SSH_EPHEMERAL_DIR_PREFIX):
                continue
            try:
                entry_stat = os.lstat(entry)
            except OSError:
                continue
            if not stat.S_ISDIR(entry_stat.st_mode):
                log.warning(
                    "Skipping non-directory entry under SSH ephemeral base directory. "
                    "event=ssh_ephemeral_non_dir_skipped entry=%s",
                    entry.name,
                )
                continue
            if entry.resolve() in active_resolved:
                continue
            if _is_dir_locked_by_other_process(entry):
                continue
            killed_ssh = False
            parsed_ssh = _parse_ssh_pid_file(entry / _SSH_PID_FILENAME)
            if parsed_ssh is not None:
                ssh_pid, ssh_start, ssh_comm = parsed_ssh
                killed_ssh = _terminate_recorded_ssh_pid(
                    ssh_pid,
                    expected_start_time=ssh_start,
                    expected_comm=ssh_comm,
                )
            killed_agent = False
            parsed_pid = _parse_agent_pid_file(entry / _AGENT_PID_FILENAME)
            if parsed_pid is not None:
                recorded_pid, recorded_start = parsed_pid
                killed_agent = _terminate_pid(recorded_pid, expected_start_time=recorded_start)
            _wipe_tree(entry)
            swept += 1
            log.info(
                "Swept stale ephemeral SSH session directory. "
                "event=ssh_ephemeral_dir_swept directory=%s killed_ssh=%s killed_agent=%s",
                entry.name,
                killed_ssh,
                killed_agent,
            )
    return swept


def _default_catalog_secret_resolver(
    credential_key: str,
    field_name: str,
    owner: OwnerScopeV1,
) -> str | None:
    scope = (
        CredentialOwnerScope.user(owner.owner_id)
        if owner.scope_kind == OwnerScopeKind.USER
        else CredentialOwnerScope.team(owner.team_id)
    )
    resolved = resolve_secret_field(
        credential_key,
        field_name,
        scope=scope,
    )
    if isinstance(resolved, ToolResult):
        error_code = (resolved.content or {}).get("error_code") if isinstance(resolved.content, dict) else None
        if error_code == "credential_field_missing":
            return None
        raise PermissionError(
            f"Could not resolve SSH credential {credential_key!r}.{field_name}: {resolved.error or error_code}"
        )
    assert isinstance(resolved, ResolvedCredentialField)
    return resolved.value or None


def make_catalog_secret_resolver() -> SecretFieldResolver:
    """Build the broker-process catalog secret resolver (uses broker Sealbox/catalog env)."""

    return _default_catalog_secret_resolver


def _serve_oneshot_fifo(
    fifo_path: Path,
    payload: bytes,
    stop_event: threading.Event,
) -> None:
    """Serve one secret over a named pipe and immediately unlink it so a second read fails."""

    flags = os.O_WRONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    while not stop_event.is_set():
        try:
            fd = os.open(fifo_path, flags)
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                stop_event.wait(0.01)
                continue
            return
        try:
            info = os.fstat(fd)
            if not stat.S_ISFIFO(info.st_mode):
                return
            try:
                os.unlink(fifo_path)
            except OSError:
                pass
            if stop_event.is_set():
                return
            os.set_blocking(fd, True)
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                view = view[written:]
        except OSError:
            return
        finally:
            os.close(fd)
        return


def _extract_catalog_credential_key(binding_id: str) -> str:
    if not binding_id.startswith(CATALOG_BINDING_PREFIX):
        raise PermissionError(
            f"Credential binding {binding_id!r} is not a Sealbox catalog SSH credential."
        )
    key = binding_id[len(CATALOG_BINDING_PREFIX) :].strip()
    if not key:
        raise PermissionError("SSH catalog credential binding key must not be empty.")
    return key


def _compute_key_lifetime_seconds(
    session: InteractiveSessionV1,
    *,
    requested_lifetime_seconds: int | None,
    default_lifetime_seconds: int,
) -> int:
    candidates: list[int] = [max(1, int(default_lifetime_seconds))]
    if requested_lifetime_seconds is not None:
        if requested_lifetime_seconds <= 0:
            raise PermissionError("SSH key lifetime must be positive.")
        candidates.append(int(requested_lifetime_seconds))
    activation = session.connect_activation
    if activation is not None and activation.expires_at_utc is not None:
        remaining = int(
            (activation.expires_at_utc - datetime.now(timezone.utc)).total_seconds()
        )
        if remaining <= 0:
            raise PermissionError("SSH session activation has already expired.")
        candidates.append(remaining)
    return max(1, min(candidates))


def _sanitize_public_key_line(raw: str) -> str:
    line = raw.strip()
    if not line or "\n" in line or "\r" in line:
        raise PermissionError("SSH public key must be a single OpenSSH public key line.")
    parts = line.split()
    if len(parts) < 2:
        raise PermissionError("SSH public key must include key algorithm and encoded key data.")
    return line


@dataclass
class CatalogSSHCredentialMaterialProvider:
    """Resolve owner-scoped Sealbox SSH credentials into an isolated private ssh-agent.

    Security invariants:
    - Ephemeral session artifacts live under ``ephemeral_base_dir`` (derived from
      ``InstanceLayout.ssh_ephemeral_dir``), never under ``/dev`` or ``workspaces/``.
    - Raw private keys, passphrases, and bootstrap passwords are never written to
      disk: private keys stream over stdin to ``ssh-add -t <ttl> -``, passphrases
      flow over an inherited pipe FD, and bootstrap passwords flow one-shot over a
      ``0600`` named pipe (FIFO) inside the private session directory.
    - ``SSH_ASKPASS`` points to the tracked package wrapper
      ``runtime_hosting/_ssh_askpass_helper.sh`` (which dispatches to sibling
      ``_ssh_askpass_helper.py`` or compiled ``_ssh_askpass_helper.pyc``), so
      nothing executable is ever written under the instance directory (``noexec``
      mounts keep working) and no session-folder path ever appears on any command
      line.
    - ``ssh-agent`` runs in command mode (``ssh-agent -a ./s <keeper>``) bound to a
      pipe held by the broker so it exits automatically even if the broker dies
      with ``SIGKILL`` on setgid-``_ssh`` hosts where ``PR_SET_PDEATHSIG`` is
      cleared, and all SSH subprocesses receive a short allowlisted environment.
    - Material paths returned to ``ssh`` are relative (``./id.pub``,
      ``./known_hosts``, ``./s``) with ``cwd`` set to the private session folder,
      keeping the session folder path off ``/proc/<pid>/cmdline`` for every process.
    """

    ephemeral_base_dir: Path
    secret_resolver: SecretFieldResolver = _default_catalog_secret_resolver
    known_hosts_line_provider: KnownHostsLineProvider | None = None
    ssh_agent_executable: str = "ssh-agent"
    ssh_add_executable: str = "ssh-add"
    python_executable: str = field(default_factory=lambda: sys.executable)
    default_key_lifetime_seconds: int = 60
    agent_start_timeout_seconds: float = _DEFAULT_AGENT_START_TIMEOUT_SECONDS
    logger: logging.Logger = field(default_factory=lambda: _LOGGER)
    _active_dirs: set[Path] = field(default_factory=set, init=False, repr=False)
    _active_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.ephemeral_base_dir = _assert_safe_ephemeral_base_dir(self.ephemeral_base_dir)

    def sweep_stale(self) -> int:
        with self._active_lock:
            active = tuple(self._active_dirs)
        return sweep_stale_ssh_ephemeral_dirs(
            self.ephemeral_base_dir,
            active_dirs=active,
            logger=self.logger,
        )

    @contextmanager
    def prepare(
        self,
        session: InteractiveSessionV1,
        *,
        key_lifetime_seconds: int | None = None,
        scrubber: SessionSecretScrubber | None = None,
    ) -> Iterator[SSHCredentialMaterial]:
        credential_key = _extract_catalog_credential_key(session.target.credential_binding_id)
        credential_owner = session.target.credential_owner_scope or session.owner
        if credential_owner.team_id != session.owner.team_id or (
            credential_owner != session.owner
            and not (
                credential_owner.scope_kind == OwnerScopeKind.TEAM
                and credential_owner.owner_id == session.owner.team_id
            )
        ):
            raise PermissionError(
                "Approved SSH credential owner scope is not reachable from this session owner."
            )
        lifetime = _compute_key_lifetime_seconds(
            session,
            requested_lifetime_seconds=key_lifetime_seconds,
            default_lifetime_seconds=self.default_key_lifetime_seconds,
        )

        private_key = self.secret_resolver(credential_key, "ssh_private_key", credential_owner)
        if not private_key or not private_key.strip():
            raise PermissionError(
                f"SSH credential {credential_key!r} is missing required field 'ssh_private_key'."
            )
        passphrase = self.secret_resolver(credential_key, "ssh_passphrase", credential_owner)
        stored_public_key = self.secret_resolver(credential_key, "ssh_public_key", credential_owner)

        touched: list[str] = [private_key]
        if passphrase:
            touched.append(passphrase)
        active_scrubber = scrubber or SessionSecretScrubber(logger=self.logger)
        active_scrubber.register_many(touched)

        known_hosts_line = self._resolve_known_hosts_line(session)
        session_dir, owner_lock_fd = _create_locked_ephemeral_session_dir(self.ephemeral_base_dir)
        with self._active_lock:
            self._active_dirs.add(session_dir)

        agent_handle: _EphemeralAgentHandle | None = None
        try:
            known_hosts_path = session_dir / "known_hosts"
            _write_private_file(known_hosts_path, known_hosts_line.encode("utf-8"), mode=0o600)

            agent_handle = self._start_ephemeral_agent(session_dir)
            self._load_key_into_agent(
                session_dir=session_dir,
                private_key=private_key,
                passphrase=passphrase,
                lifetime_seconds=lifetime,
                scrubber=active_scrubber,
            )
            agent_public_key = self._read_agent_public_key(session_dir, active_scrubber)
            if stored_public_key and stored_public_key.strip():
                sanitized_stored = _sanitize_public_key_line(stored_public_key)
                if sanitized_stored.split()[:2] != agent_public_key.split()[:2]:
                    raise PermissionError(
                        "Stored ssh_public_key metadata does not match the unlocked ssh_private_key."
                    )
                public_key_line = sanitized_stored
            else:
                public_key_line = agent_public_key
            expected_fingerprint = session.target.credential_public_key_fingerprint
            if not expected_fingerprint:
                raise PermissionError(
                    "Catalog SSH target is missing a pinned credential_public_key_fingerprint."
                )
            try:
                _algo, actual_fingerprint = ssh_public_key_sha256_fingerprint(public_key_line)
            except ValueError as exc:
                raise PermissionError(
                    "Unlocked SSH credential public key is invalid."
                ) from exc
            if actual_fingerprint != expected_fingerprint:
                raise PermissionError(
                    "Resolved SSH credential public key fingerprint does not match the approved target."
                )

            pub_path = session_dir / "id.pub"
            _write_private_file(pub_path, f"{public_key_line}\n".encode("utf-8"), mode=0o600)

            yield SSHCredentialMaterial(
                identity_file=Path("id.pub"),
                known_hosts_file=Path("known_hosts"),
                ssh_auth_sock=_AGENT_SOCKET_RELATIVE,
                working_dir=session_dir,
                public_key=public_key_line,
                touched_secrets=tuple(touched),
            )
        finally:
            self._stop_ephemeral_agent(agent_handle)
            if owner_lock_fd is not None:
                try:
                    os.close(owner_lock_fd)
                except OSError:
                    pass
            _wipe_tree(session_dir)
            with self._active_lock:
                self._active_dirs.discard(session_dir)

    @contextmanager
    def prepare_password_askpass(
        self,
        *,
        owner: OwnerScopeV1,
        credential_key: str,
        scrubber: SessionSecretScrubber | None = None,
    ) -> Iterator[SSHAskpassContext]:
        """Prepare a one-shot FIFO-backed SSH_ASKPASS context for password bootstrap."""

        password = self.resolve_admin_password(
            owner=owner,
            credential_key=credential_key,
            scrubber=scrubber,
        )
        session_dir, owner_lock_fd = _create_locked_ephemeral_session_dir(self.ephemeral_base_dir)
        with self._active_lock:
            self._active_dirs.add(session_dir)
        fifo_path = session_dir / "pw.fifo"
        stop_event = threading.Event()
        writer_thread: threading.Thread | None = None
        try:
            os.mkfifo(fifo_path, 0o600)
            os.chmod(fifo_path, 0o600)
            writer_thread = threading.Thread(
                target=_serve_oneshot_fifo,
                args=(fifo_path, f"{password}\n".encode("utf-8"), stop_event),
                name="ssh-password-askpass-fifo",
                daemon=True,
            )
            writer_thread.start()
            askpass_env = _build_askpass_env(
                "UA_SSH_ASKPASS_FIFO",
                _PASSWORD_FIFO_RELATIVE,
                python_executable=self.python_executable,
                logger=self.logger,
            )
            yield SSHAskpassContext(
                env=askpass_env,
                working_dir=session_dir,
                touched_secrets=(password,),
            )
        finally:
            stop_event.set()
            if writer_thread is not None:
                writer_thread.join(timeout=2.0)
            if owner_lock_fd is not None:
                try:
                    os.close(owner_lock_fd)
                except OSError:
                    pass
            _wipe_tree(session_dir)
            with self._active_lock:
                self._active_dirs.discard(session_dir)

    def resolve_admin_password(
        self,
        *,
        owner: OwnerScopeV1,
        credential_key: str,
        scrubber: SessionSecretScrubber | None = None,
    ) -> str:
        """Resolve ``admin_password`` strictly within ``owner`` scope for broker-controlled use."""

        password = self.secret_resolver(credential_key, "admin_password", owner)
        if not password:
            raise PermissionError(
                f"SSH credential {credential_key!r} is missing required field 'admin_password'."
            )
        validate_single_line_secret(
            password,
            credential_key=credential_key,
            field_name="admin_password",
        )
        if scrubber is not None:
            scrubber.register(password)
        return password

    def resolve_named_secret(
        self,
        *,
        owner: OwnerScopeV1,
        credential_key: str,
        field_name: str,
        scrubber: SessionSecretScrubber | None = None,
    ) -> str:
        """Resolve a non-forbidden named secret field (for example ``tailscale_auth_key``)."""

        normalized = str(field_name or "").strip()
        if not normalized or normalized in FORBIDDEN_EXTRA_SECRET_FIELDS:
            raise PermissionError(
                f"Credential field {normalized!r} is not permitted as an extra secret field."
            )
        value = self.secret_resolver(credential_key, normalized, owner)
        if not value:
            raise PermissionError(
                f"SSH credential {credential_key!r} is missing secret field {normalized!r}."
            )
        validate_single_line_secret(
            value,
            credential_key=credential_key,
            field_name=normalized,
        )
        if scrubber is not None:
            scrubber.register(value)
        return value

    def _resolve_known_hosts_line(self, session: InteractiveSessionV1) -> str:
        if self.known_hosts_line_provider is not None:
            algorithm, encoded_key = self.known_hosts_line_provider(session)
        elif session.target.host_key_public_key:
            algorithm, fingerprint = ssh_public_key_sha256_fingerprint(
                session.target.host_key_public_key
            )
            if (
                algorithm != session.target.host_key_algorithm
                or fingerprint != session.target.host_key_fingerprint
            ):
                raise PermissionError(
                    "Session host_key_public_key does not match the pinned host key."
                )
            encoded_key = session.target.host_key_public_key.strip().split()[1]
        else:
            raise PermissionError(
                "Catalog SSH credential provider requires a pinned host public key."
            )
        alias = ssh_host_key_alias(session.target.host, session.target.port)
        return f"{alias} {algorithm} {encoded_key}\n"

    def _start_ephemeral_agent(self, session_dir: Path) -> _EphemeralAgentHandle:
        proc = subprocess.Popen(
            [
                self.ssh_agent_executable,
                "-a",
                _AGENT_SOCKET_RELATIVE,
                self.python_executable,
                "-c",
                _AGENT_KEEPER_CODE,
            ],
            cwd=str(session_dir),
            env=build_ssh_subprocess_env(python_executable=self.python_executable),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            close_fds=True,
        )
        deadline = time.monotonic() + max(0.1, float(self.agent_start_timeout_seconds))
        agent_pid: int | None = None
        stopped = False
        try:
            assert proc.stdout is not None
            line, timed_out = _read_line_with_deadline(proc.stdout.fileno(), deadline)
            if line:
                try:
                    agent_pid = int(line)
                except ValueError:
                    agent_pid = None
            if agent_pid is None or agent_pid <= 1:
                stderr = self._stop_ephemeral_agent(
                    _EphemeralAgentHandle(
                        keeper_proc=proc,
                        agent_pid=0,
                        agent_start_time=None,
                    ),
                    collect_stderr=True,
                    fast_terminate=True,
                )
                stopped = True
                reason = (
                    "timed out waiting for ssh-agent pid"
                    if timed_out
                    else f"exit {proc.poll()}"
                )
                detail = redact_text(stderr).strip()
                msg = f"Private ssh-agent failed to start ({reason})"
                if detail:
                    msg = f"{msg}: {detail}"
                raise RuntimeError(msg)
            socket_path = session_dir / "s"
            while time.monotonic() < deadline and not socket_path.exists():
                if proc.poll() is not None:
                    break
                time.sleep(0.02)
            if not socket_path.exists():
                stderr = self._stop_ephemeral_agent(
                    _EphemeralAgentHandle(
                        keeper_proc=proc,
                        agent_pid=agent_pid,
                        agent_start_time=_read_proc_start_time(agent_pid),
                    ),
                    collect_stderr=True,
                    fast_terminate=True,
                )
                stopped = True
                detail = redact_text(stderr).strip()
                msg = "Timed out waiting for private ssh-agent socket."
                if detail:
                    msg = f"{msg} ({detail})"
                raise RuntimeError(msg)
            start_time = _read_proc_start_time(agent_pid)
            pid_payload = (
                f"{agent_pid} {start_time}\n"
                if start_time is not None
                else f"{agent_pid}\n"
            )
            _write_private_file(
                session_dir / _AGENT_PID_FILENAME,
                pid_payload.encode("ascii"),
                mode=0o600,
            )
            return _EphemeralAgentHandle(
                keeper_proc=proc,
                agent_pid=agent_pid,
                agent_start_time=start_time,
            )
        except Exception:
            if not stopped:
                self._stop_ephemeral_agent(
                    _EphemeralAgentHandle(
                        keeper_proc=proc,
                        agent_pid=agent_pid or 0,
                        agent_start_time=_read_proc_start_time(agent_pid) if agent_pid else None,
                    )
                )
            raise

    def _stop_ephemeral_agent(
        self,
        handle: _EphemeralAgentHandle | None,
        *,
        collect_stderr: bool = False,
        fast_terminate: bool = False,
    ) -> str:
        if handle is None:
            return ""
        proc = handle.keeper_proc
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        # If startup failed before the keeper reported SSH_AGENT_PID (for example a
        # slow Python interpreter after real ssh-agent already forked its daemon),
        # find and stop any direct ssh-agent child before stopping the keeper.
        agent_targets: list[tuple[int, int | None]] = []
        if handle.agent_pid > 1:
            agent_targets.append((handle.agent_pid, handle.agent_start_time))
        elif proc.poll() is None:
            agent_targets.extend(_find_child_ssh_agents(proc.pid))
        for target_pid, target_start_time in agent_targets:
            _terminate_pid(target_pid, expected_start_time=target_start_time)
        if proc.poll() is None:
            wait_eof = 0.2 if fast_terminate else 2.0
            wait_term = 1.0 if fast_terminate else 2.0
            try:
                proc.wait(timeout=wait_eof)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=wait_term)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=wait_term)
                    except subprocess.TimeoutExpired:
                        pass
        stderr_text = ""
        if collect_stderr and proc.stderr is not None:
            stderr_text = _drain_fd_with_timeout(proc.stderr.fileno(), timeout_seconds=0.3)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        return stderr_text

    def _load_key_into_agent(
        self,
        *,
        session_dir: Path,
        private_key: str,
        passphrase: str | None,
        lifetime_seconds: int,
        scrubber: SessionSecretScrubber,
    ) -> None:
        key_payload = private_key if private_key.endswith("\n") else f"{private_key}\n"
        extra_env: dict[str, str] = {"SSH_AUTH_SOCK": _AGENT_SOCKET_RELATIVE}
        r_fd: int | None = None
        pass_fds: tuple[int, ...] = ()
        try:
            if passphrase:
                r_fd, w_fd = os.pipe()
                try:
                    os.write(w_fd, f"{passphrase}\n".encode("utf-8"))
                finally:
                    os.close(w_fd)
                extra_env.update(
                    _build_askpass_env(
                        "UA_SSH_ASKPASS_FD",
                        str(r_fd),
                        python_executable=self.python_executable,
                        logger=self.logger,
                    )
                )
                pass_fds = (r_fd,)
            else:
                extra_env["SSH_ASKPASS_REQUIRE"] = "never"
                extra_env["DISPLAY"] = ""

            env = build_ssh_subprocess_env(
                extra=extra_env,
                python_executable=self.python_executable,
            )
            result = subprocess.run(
                [self.ssh_add_executable, "-t", str(lifetime_seconds), "-"],
                input=key_payload,
                text=True,
                capture_output=True,
                cwd=str(session_dir),
                env=env,
                pass_fds=pass_fds,
                timeout=15,
                check=False,
            )
            if result.returncode != 0:
                detail = scrubber.scrub_text(result.stderr or result.stdout).strip()
                raise PermissionError(
                    f"Could not unlock SSH private key in broker ssh-agent: {detail or 'ssh-add failed'}"
                )
        finally:
            if r_fd is not None:
                try:
                    os.close(r_fd)
                except OSError:
                    pass

    def _read_agent_public_key(
        self,
        session_dir: Path,
        scrubber: SessionSecretScrubber,
    ) -> str:
        env = build_ssh_subprocess_env(
            extra={"SSH_AUTH_SOCK": _AGENT_SOCKET_RELATIVE},
            python_executable=self.python_executable,
        )
        result = subprocess.run(
            [self.ssh_add_executable, "-L"],
            text=True,
            capture_output=True,
            cwd=str(session_dir),
            env=env,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            detail = scrubber.scrub_text(result.stderr).strip()
            raise PermissionError(f"Could not inspect unlocked SSH key in broker ssh-agent: {detail}")
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            raise PermissionError("Private ssh-agent holds no unlocked SSH key.")
        return _sanitize_public_key_line(lines[0])


@dataclass(frozen=True)
class CompositeSSHCredentialMaterialProvider:
    """Dispatch catalog:<key> bindings to Sealbox and static bindings to configured disk keys."""

    configured_provider: SSHCredentialMaterialProvider
    catalog_provider: CatalogSSHCredentialMaterialProvider | None = None

    def sweep_stale(self) -> int:
        if self.catalog_provider is None:
            return 0
        return self.catalog_provider.sweep_stale()

    def prepare(
        self,
        session: InteractiveSessionV1,
        *,
        key_lifetime_seconds: int | None = None,
        scrubber: SessionSecretScrubber | None = None,
    ) -> AbstractContextManager[SSHCredentialMaterial]:
        if session.target.credential_binding_id.startswith(CATALOG_BINDING_PREFIX):
            if self.catalog_provider is None:
                raise PermissionError(
                    "Sealbox SSH credential provider is not enabled in this broker."
                )
            return self.catalog_provider.prepare(
                session,
                key_lifetime_seconds=key_lifetime_seconds,
                scrubber=scrubber,
            )
        return self.configured_provider.prepare(session)


__all__ = [
    "CATALOG_BINDING_PREFIX",
    "FORBIDDEN_EXTRA_SECRET_FIELDS",
    "MIN_EXACT_SCRUB_SECRET_LENGTH",
    "SSH_EPHEMERAL_DIR_PREFIX",
    "CatalogSSHCredentialMaterialProvider",
    "CompositeSSHCredentialMaterialProvider",
    "ConfiguredSSHCredentialMaterialProvider",
    "InvalidSSHCredentialValueError",
    "KnownHostsLineProvider",
    "SSHAskpassContext",
    "SSHCredentialMaterial",
    "SSHCredentialMaterialProvider",
    "SecretFieldResolver",
    "SessionSecretScrubber",
    "StreamSecretScrubber",
    "build_ssh_subprocess_env",
    "is_short_secret",
    "make_catalog_secret_resolver",
    "record_ssh_child_pid",
    "sweep_stale_ssh_ephemeral_dirs",
    "validate_single_line_secret",
]
