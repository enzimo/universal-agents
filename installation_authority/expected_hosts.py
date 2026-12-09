"""The hosts the launcher starts, which the authority approves without asking anyone.

The launcher writes one entry per process it starts as a host: its runtime id, its
public key, roles, teams, agent types, session limit, connection class and deployment.
The authority checks joins and renewals against that entry. The file names public keys only.

The lead's entry may allow agent types from the current catalog. Its current certificate's
types remain allowed too: removing a specialist leaves its running workers running.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Optional

from pydantic import TypeAdapter, ValidationError

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.models import TokenId
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.nkeys import public_key_bytes
from custom_transport.protocol1.private_files import write_private_file

_VERSION = 1
GATEWAY_ROLE = "gateway"
_EDGE_ID: TypeAdapter[str] = TypeAdapter(TokenId)


@dataclass(frozen=True)
class ExpectedHost:
    runtime: str
    key_id: str
    public_key: str
    roles: frozenset[str]
    teams: frozenset[str]
    agent_types: frozenset[str] = frozenset()
    session_limit: int = 0
    agent_types_from_catalog: bool = False
    # Processes the launcher starts stay connected and run on this machine.
    connection_class: str = "connected"
    deployment: str = "local"
    # Per-team gateway routes/edges this host serves (decision 102, several gateways).
    edges: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Optional bootstrap NATS user public key issued for this host's join (S1), and its JWT expiry (C12).
    bootstrap_nats_public_key: Optional[str] = None
    bootstrap_nats_expires_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        if self.edges:
            normalized = {str(team): tuple(sorted(set(str(route) for route in routes)))
                          for team, routes in sorted(self.edges.items())}
            object.__setattr__(self, "edges", normalized)
        elif not isinstance(self.edges, dict):
            object.__setattr__(self, "edges", {})
        if self.bootstrap_nats_public_key is not None:
            public_key_bytes(self.bootstrap_nats_public_key)


def read_expected_hosts(path: Path) -> dict[str, ExpectedHost]:
    """The launcher's list; empty when there is none, so every join is refused."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if document.get("version") != _VERSION:
        raise ValueError(f"{path} has an unknown format")
    result: dict[str, ExpectedHost] = {}
    for runtime, entry in document["hosts"].items():
        raw_edges = entry.get("edges") or {}
        edges = {str(team): tuple(sorted(set(str(route) for route in routes)))
                 for team, routes in raw_edges.items()}
        bootstrap_key = entry.get("bootstrap_nats_public_key")
        bootstrap_exp_raw = entry.get("bootstrap_nats_expires_at")
        bootstrap_exp = parse_timestamp(str(bootstrap_exp_raw)) if bootstrap_exp_raw else None
        result[runtime] = ExpectedHost(
            runtime,
            str(entry["key_id"]),
            str(entry["public_key"]),
            frozenset(entry["roles"]),
            frozenset(entry["teams"]),
            frozenset(entry.get("agent_types", ())),
            int(entry.get("session_limit", 0)),
            connection_class=str(entry.get("connection_class", "connected")),
            deployment=str(entry.get("deployment", "local")),
            agent_types_from_catalog=bool(entry.get("agent_types_from_catalog", False)),
            edges=edges,
            bootstrap_nats_public_key=str(bootstrap_key) if bootstrap_key else None,
            bootstrap_nats_expires_at=bootstrap_exp,
        )
    return result


def write_expected_hosts(path: Path, hosts: Mapping[str, ExpectedHost]) -> None:
    """Replace the list atomically; the authority reads it at each join."""

    serialized: dict[str, dict[str, object]] = {}
    for host in hosts.values():
        entry: dict[str, object] = {
            "key_id": host.key_id,
            "public_key": host.public_key,
            "roles": sorted(host.roles),
            "teams": sorted(host.teams),
            "agent_types": sorted(host.agent_types),
            "session_limit": host.session_limit,
            "connection_class": host.connection_class,
            "deployment": host.deployment,
            "agent_types_from_catalog": host.agent_types_from_catalog,
        }
        if host.edges:
            entry["edges"] = {team: list(routes) for team, routes in sorted(host.edges.items())}
        if host.bootstrap_nats_public_key:
            entry["bootstrap_nats_public_key"] = host.bootstrap_nats_public_key
        if host.bootstrap_nats_expires_at is not None:
            entry["bootstrap_nats_expires_at"] = format_timestamp(host.bootstrap_nats_expires_at)
        serialized[host.runtime] = entry
    document = {"version": _VERSION, "hosts": serialized}
    write_private_file(path, (json.dumps(document, indent=2, sort_keys=True) + "\n").encode())


def _invalid_edge_id(edges: Mapping[str, tuple[str, ...]]) -> Optional[tuple[str, str]]:
    for team, edge_ids in sorted(edges.items()):
        for edge in edge_ids:
            try:
                _EDGE_ID.validate_python(edge)
            except ValidationError:
                return team, edge
    return None


def _missing_gateway_edge_teams(host: ExpectedHost, teams: Iterable[str]) -> list[str]:
    return [team for team in sorted(set(teams)) if not host.edges.get(team)]


def _overlapping_edge_conflict(
    expected: ExpectedHost,
    all_hosts: Mapping[str, ExpectedHost],
) -> Optional[str]:
    for other_runtime, other in sorted(all_hosts.items()):
        if other_runtime == expected.runtime or not other.edges:
            continue
        for team, edge_ids in sorted(expected.edges.items()):
            overlap = sorted(set(edge_ids) & set(other.edges.get(team, ())))
            if overlap:
                return (
                    f"Gateway host {expected.runtime!r} and host {other_runtime!r} both claim edge(s) "
                    f"{', '.join(overlap)} for team {team!r}; each (team, edge) belongs to one host."
                )
    return None


def edge_conflict_for_host(
    expected: ExpectedHost,
    all_hosts: Mapping[str, ExpectedHost],
    *,
    served_teams: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """Why ``expected``'s declared gateway edges cannot be granted against ``all_hosts``, or ``None`` when valid.

    Enforces (decision 102, C06):
    1. Every team in ``expected.edges`` must be among ``expected.teams``.
    2. Every declared edge id must be a valid protocol 1 ``TokenId``.
    3. Every ``gateway``-role host must explicitly list at least one edge id for every served team
       (no silent default, so topology consumer creation and JWT permission expansion never diverge).
    4. No two hosts in ``expected-hosts.json`` may claim the same ``(team, edge)``.
    """

    if expected.edges and not set(expected.edges) <= expected.teams:
        outside = sorted(set(expected.edges) - expected.teams)
        return (
            f"Gateway host {expected.runtime!r} lists edges for team(s) it is not allowed to serve "
            f"({', '.join(outside)})."
        )
    bad = _invalid_edge_id(expected.edges)
    if bad is not None:
        return f"Gateway host {expected.runtime!r} lists an invalid edge id {bad[1]!r} for team {bad[0]!r}."
    if GATEWAY_ROLE in expected.roles:
        teams_to_check = expected.teams if served_teams is None else set(served_teams)
        missing = _missing_gateway_edge_teams(expected, teams_to_check)
        if missing:
            return (
                f"Gateway host {expected.runtime!r} has no configured edges in expected-hosts.json for team(s) "
                f"{', '.join(missing)}. List explicit per-team edges for every gateway host in expected-hosts.json "
                "(the bundled launcher writes them on each start)."
            )
    return _overlapping_edge_conflict(expected, all_hosts)


def validate_expected_host_edges(
    hosts: Mapping[str, ExpectedHost],
    *,
    teams: Optional[Iterable[str]] = None,
) -> dict[str, tuple[str, ...]]:
    """Validate every host's gateway edges in ``expected-hosts.json`` and return ``{team: (edge, ...)}``.

    Raises ``ValueError`` with a plain-language message if any gateway host has missing edges for a
    served team, lists edges for an unserved team, uses an invalid edge id, or overlaps another host's
    ``(team, edge)``. When ``teams`` is given, the returned mapping includes only those teams.
    """

    allowed_teams = None if teams is None else set(teams)
    edges_by_team: dict[str, set[str]] = {}
    for runtime in sorted(hosts):
        host = hosts[runtime]
        problem = edge_conflict_for_host(host, hosts)
        if problem is not None:
            raise ValueError(problem)
        for team, edge_ids in host.edges.items():
            if allowed_teams is not None and team not in allowed_teams:
                continue
            if edge_ids:
                edges_by_team.setdefault(team, set()).update(edge_ids)
    return {team: tuple(sorted(edge_ids)) for team, edge_ids in sorted(edges_by_team.items())}
