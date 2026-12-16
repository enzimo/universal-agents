"""Team services host identity profile shared by launchers, upgrades, and tests.

Extracted from ``team_services.process`` so process entry-point wiring has zero
non-root importers.
"""

from __future__ import annotations

from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME
from custom_transport.protocol1.joining import HostProfile
from release_version import release_version

TEAM_SERVICES_ROLES = ("team_services", "scheduler")


def team_services_profile(team: str) -> HostProfile:
    return HostProfile(
        TEAM_SERVICES_RUNTIME,
        (team,),
        TEAM_SERVICES_ROLES,
        software={"name": "universal-agents", "version": release_version()},
    )


__all__ = [
    "TEAM_SERVICES_ROLES",
    "TEAM_SERVICES_RUNTIME",
    "team_services_profile",
]
