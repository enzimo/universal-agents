"""Runtime activation status for Protocol 1.1 remote hosts and Protocol 1.2 federation/external peers.

Single source of truth imported by the installation authority, Gateway Inbox HTTP handlers,
CLI commands, live frame verification, external A2A adapter, and advisory TeamLead tools so
every admission and traffic gate shares the same activation flags and plain-language refusal
messages while the underlying runtime guards remain unwired.

This module has no project imports so any layer can import it without cycles.
"""

from __future__ import annotations

from typing import Final

REMOTE_HOSTS_ACTIVE: bool = False
FEDERATION_ACTIVE: bool = False

REMOTE_HOSTS_INACTIVE_MESSAGE: Final[str] = (
    "Remote hosts (Protocol 1.1) are not yet active in this release because workers do not "
    "enforce remote access or custody checks yet. Run workers on the same machine as the team; "
    "you can still list earlier requests."
)
FEDERATION_INACTIVE_MESSAGE: Final[str] = (
    "Cross-installation federation and external peer pairing (Protocol 1.2) are not yet active "
    "in this release because runtime quota checks and external adapters are not enabled yet. "
    "Keep work within this installation (same-installation team links remain available); "
    "you can still list earlier requests."
)


def remote_hosts_active() -> bool:
    """Whether Protocol 1.1 remote host admission and renewals are active."""

    return bool(REMOTE_HOSTS_ACTIVE)


def federation_active() -> bool:
    """Whether Protocol 1.2 cross-installation federation and external peer pairing/traffic are active."""

    return bool(FEDERATION_ACTIVE)


__all__ = [
    "FEDERATION_ACTIVE",
    "FEDERATION_INACTIVE_MESSAGE",
    "REMOTE_HOSTS_ACTIVE",
    "REMOTE_HOSTS_INACTIVE_MESSAGE",
    "federation_active",
    "remote_hosts_active",
]
