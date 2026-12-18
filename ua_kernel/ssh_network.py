"""Pure SSH hostname validation and shared SSH contract constants."""

from __future__ import annotations

import re

_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

MAX_PTY_WRITE_BYTES = 65536
FORBIDDEN_EXTRA_SECRET_FIELDS: frozenset[str] = frozenset(
    {"admin_password", "ssh_private_key", "ssh_passphrase"}
)
SSH_DISABLED_MESSAGE = "execution_control.ssh.enabled is false."
SSH_SINGLE_REQUEST_ENDED_MESSAGE = (
    "This approval is for another request. Create a new session; "
    "to keep its approval across messages, stage it with this_request_only=false."
)


class SSHDisabledError(RuntimeError):
    """Raised when ``execution_control.ssh.enabled`` is false."""

    def __init__(self, message: str = SSH_DISABLED_MESSAGE) -> None:
        super().__init__(message)


def normalize_ssh_hostname(raw_host: str) -> str:
    """Validate and normalize an SSH hostname or domain (lowercase, no trailing dot).

    Shared by both runtime settings validation (``allowed_domains``) and
    ``validate_ssh_host`` so domain matching rules cannot drift apart.
    """

    if not isinstance(raw_host, str):
        raise ValueError("SSH hostname must be a non-empty string.")
    candidate = raw_host.strip().lower()
    if candidate.endswith("."):
        candidate = candidate[:-1]
    if not candidate or len(candidate) > 253:
        raise ValueError(f"Invalid SSH hostname {raw_host!r}.")
    if candidate.startswith("-") or any(ord(ch) <= 32 or ord(ch) == 127 for ch in candidate):
        raise ValueError(f"Invalid SSH hostname {raw_host!r}.")
    labels = candidate.split(".")
    if any(not _HOST_LABEL_RE.match(label) for label in labels):
        raise ValueError(f"Invalid SSH hostname {raw_host!r}.")
    return candidate
