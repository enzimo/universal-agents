"""Shared base exception for team-services request unavailability across gateway and agents."""

from __future__ import annotations


class TeamServicesUnavailable(RuntimeError):
    """The team services could not be asked, or did not answer; the message says what the person can do."""


__all__ = ["TeamServicesUnavailable"]
