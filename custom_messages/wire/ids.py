"""Whether a team id, an agent type or an agent id fits protocol 1, and what is wrong with it in words.

Protocol 1 carries these ids in NATS subjects, consumer names, record keys and host
credentials, so the contract caps them: team ids at 24 characters, agent types at 25,
and agent ids at 32 (plan decisions 56 and 98), each one subject token of letters, digits,
``-`` and ``_`` starting with a letter or digit (``common.schema.json``; ``models.TeamId``,
``AgentType``, ``AgentId``). The checks validate with the generated types, so they follow
the contract; ``cap`` only words the length in a message, and a test holds it to the
contract's pattern.

Used by the launcher's id check at the first start of 0.10
(``instance_upgrades.protocol1_ids``) and by onboarding for the team id it writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final, Iterable

from pydantic import TypeAdapter, ValidationError

_ALLOWED_CHARACTERS: Final = "letters, digits, '-' and '_', starting with a letter or digit"


@lru_cache(maxsize=8)
def _wire_id_adapter(model_name: str) -> TypeAdapter[str]:
    """Load the generated wire type lazily so CLI runs reading only ``cap`` do not import ``wire.models``."""

    from custom_messages.wire import models

    return TypeAdapter(getattr(models, model_name))


@dataclass(frozen=True)
class IdRule:
    """One kind of protocol 1 id: what it is called, its length cap and the contract's type."""

    what: str
    cap: int
    model_name: str

    @property
    def adapter(self) -> TypeAdapter[str]:
        return _wire_id_adapter(self.model_name)

    def fits(self, value: str) -> bool:
        try:
            self.adapter.validate_python(value)
        except ValidationError:
            return False
        return True

    def problem(self, value: str) -> str | None:
        """None when ``value`` fits; otherwise what is wrong, to follow the id in a sentence."""

        if self.fits(value):
            return None
        if len(value) > self.cap:
            return f"is {len(value)} characters long; protocol 1 allows at most {self.cap}"
        return f"has characters protocol 1 does not allow; it allows {_ALLOWED_CHARACTERS}"


TEAM_ID: Final = IdRule("team id", 24, "TeamId")
AGENT_TYPE: Final = IdRule("agent type", 25, "AgentType")
AGENT_ID: Final = IdRule("agent id", 32, "AgentId")


@dataclass(frozen=True)
class IdOverCap:
    """One id protocol 1 cannot carry, and where it was found."""

    rule_what: str
    value: str
    problem: str
    # Agent types: where it is defined and started, as phrases; stored agent ids: the records that hold it.
    found_in: tuple[str, ...] = ()


def team_id_over_cap(team_id: str) -> list[IdOverCap]:
    problem = TEAM_ID.problem(team_id)
    return [] if problem is None else [IdOverCap(TEAM_ID.what, team_id, problem)]


def agent_types_over_cap(
    definitions: Iterable[tuple[str, str]],
    startup_types: Iterable[str] = (),
    config_path: Path | None = None,
    roster_types: Iterable[tuple[str, str]] = (),
) -> list[IdOverCap]:
    """Agent types protocol 1 cannot carry, each once with where it is defined, named and started.

    ``definitions`` are the catalog's ``(type, defining file)`` pairs; ``roster_types`` are
    ``(type, roster file)`` pairs from ``control/TEAM_AGENTS.yaml``; ``startup_types``
    the types ``gateway.startup_agents`` in ``config_path`` names that do not fit.
    """

    places: dict[str, list[str]] = {}
    for agent_type, source in sorted(definitions):
        if not AGENT_TYPE.fits(agent_type):
            places.setdefault(agent_type, []).extend([f"defined in {source}"] if source else [])
    for agent_type, source in sorted(set(roster_types)):
        if not AGENT_TYPE.fits(agent_type):
            places.setdefault(agent_type, []).extend([f"named in {source}"] if source else [])
    for agent_type in sorted(set(startup_types)):
        places.setdefault(agent_type, []).append(f"started by gateway.startup_agents in {config_path}")
    return [
        IdOverCap(AGENT_TYPE.what, agent_type, AGENT_TYPE.problem(agent_type) or "", tuple(found_in))
        for agent_type, found_in in sorted(places.items())
    ]


__all__ = [
    "AGENT_ID",
    "AGENT_TYPE",
    "TEAM_ID",
    "IdOverCap",
    "IdRule",
    "agent_types_over_cap",
    "team_id_over_cap",
]
