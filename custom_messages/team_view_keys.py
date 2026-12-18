"""Canonical ``UA1_TEAM_VIEW_<team>`` key builders and shared roster availability constants.

Every entry lives under a three-part KV-safe key ``<team>.<entry>.<id>`` matching
``state_key`` (``^[A-Za-z0-9_-]{1,64}$``) and ``TrustStore._check_state_report``:

- ``<team>.roster.<agent_id>``
- ``<team>.task.<sha256_unpadded(task_id)>``
- ``<team>.request.<sha256_unpadded(request_id)>``
- ``<team>.objective.<sha256_unpadded(objective_id)>``
- ``<team>.topologies.current``
"""

from __future__ import annotations

import hashlib
import re

from custom_messages.wire.encoding import b64url

TEAM_VIEW_RECORD = "team_view"
TOPOLOGIES_KEY_ID = "current"
UNREACHABLE_ROSTER_AVAILABILITIES = frozenset({"offline", "exiting"})

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_STATE_KEY_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_team_id(team_id: str) -> None:
    if not team_id or "." in team_id or not _STATE_KEY_TOKEN_RE.fullmatch(team_id):
        raise ValueError(f"Invalid team_id for team_view key: {team_id!r}")


def team_view_roster_key(team_id: str, agent_id: str) -> str:
    """KV-safe three-part key for a roster entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not agent_id or not _AGENT_ID_RE.fullmatch(agent_id):
        raise ValueError(f"Invalid agent_id for team_view roster key: {agent_id!r}")
    return f"{team_id}.roster.{agent_id}"


def team_view_task_key(team_id: str, task_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one task entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not task_id:
        raise ValueError("task_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(task_id.encode("utf-8")).digest())
    return f"{team_id}.task.{digest}"


def team_view_request_key(team_id: str, request_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one request entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not request_id:
        raise ValueError("request_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(request_id.encode("utf-8")).digest())
    return f"{team_id}.request.{digest}"


def team_view_objective_key(team_id: str, objective_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one objective entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not objective_id:
        raise ValueError("objective_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(objective_id.encode("utf-8")).digest())
    return f"{team_id}.objective.{digest}"


def team_view_topologies_key(team_id: str) -> str:
    """KV-safe key for the team's topologies policy entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    return f"{team_id}.topologies.{TOPOLOGIES_KEY_ID}"


__all__ = [
    "TEAM_VIEW_RECORD",
    "TOPOLOGIES_KEY_ID",
    "UNREACHABLE_ROSTER_AVAILABILITIES",
    "team_view_objective_key",
    "team_view_request_key",
    "team_view_roster_key",
    "team_view_task_key",
    "team_view_topologies_key",
]
