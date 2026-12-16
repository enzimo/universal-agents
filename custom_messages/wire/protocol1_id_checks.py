"""Permanent Protocol 1 ID-cap validation, roster reading, and import refusal helpers.

Protocol 1 carries the team id (max 24 chars), agent type (max 25 chars), and
agent id (max 32 chars) in NATS subjects, consumer names, record keys, and host
credentials (``custom_messages.wire.ids``). Both permanent team transfer imports
(``team_transfer.protocol1_ids``, ``team_transfer.control``) and the 0.10
first-start upgrade check (``instance_upgrades.protocol1_ids``) share these
pure validation and wording helpers so ``team_transfer`` never depends on
``instance_upgrades``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable, Sequence

from custom_messages.wire.ids import AGENT_TYPE, TEAM_ID

# A team export whose ids do not fit, refused before a fresh import writes anything
# (``team_transfer.protocol1_ids``; ``import_refusal_message``).
IMPORT_REFUSED_EVENT: Final = "team_import_ids_over_caps"

# What renaming an agent type that does not fit takes.
RENAME_AGENT_TYPE_GUIDANCE: Final = (
    f"rename it to at most {AGENT_TYPE.cap} letters, digits, '-' and '_' in the file that defines it and everywhere "
    "the instance names it: gateway.startup_agents in the configuration file and the team roster "
    "(control/TEAM_AGENTS.yaml). For a specialist the team lead created, remove it and have it "
    "created again under the shorter name."
)

_IMPORT_UNDER_A_NEW_TEAM_ID: Final = (
    f"Give the team a new team id of at most {TEAM_ID.cap} letters, digits, '-' and '_' as it is imported: "
    "onboarding's Import asks for one, and on the command line assistant_cli team review (or team import --dry-run) "
    "takes it with --new-team-id."
)


class Protocol1IdCheckFailed(RuntimeError):
    """The id check could not read a roster, agent catalog, or existing store; fail closed."""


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


def roster_agent_types_from_yaml(roster_path: Path, *, label: str | None = None) -> list[tuple[str, str]]:
    """Read agent type names referenced in ``TEAM_AGENTS.yaml`` (startup + ephemeral) without validating caps.

    Used by ``instance_upgrades.protocol1_ids`` and ``team_transfer.control`` so an over-cap roster
    entry is refused with the standard id-cap message BEFORE any disk mutation instead of failing
    later in ``load_team_composition``.
    """

    if not roster_path.is_file():
        return []
    import yaml

    try:
        raw = yaml.safe_load(roster_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise Protocol1IdCheckFailed(f"The team roster {roster_path} could not be read: {exc}") from exc
    if not isinstance(raw, dict):
        return []
    source = label or str(roster_path)
    names: set[str] = set()
    startup = raw.get("startup_agents")
    if isinstance(startup, dict):
        agents = startup.get("agents")
        if isinstance(agents, list):
            for entry in agents:
                if isinstance(entry, dict):
                    name = str(entry.get("named_agent_type") or "").strip()
                    if name:
                        names.add(name)
    ephemeral = raw.get("ephemeral_agents")
    if isinstance(ephemeral, dict):
        agent_types = ephemeral.get("agent_types")
        if isinstance(agent_types, dict):
            for key in agent_types:
                name = str(key or "").strip()
                if name:
                    names.add(name)
    return [(name, source) for name in sorted(names)]


def format_where(item: IdOverCap) -> str:
    return f" ({'; '.join(item.found_in)})" if item.found_in else ""


def import_refusal_message(found: Sequence[IdOverCap]) -> str:
    """Why a team export cannot be imported into this version, one sentence per id; nothing was written.

    The import keeps the export's agent types (``team_transfer.protocol1_ids``), so the advice
    for one is for the instance the export came from. A team id that does not
    fit is given a new one as the team is imported, so its advice names how to ask for one.
    Lines carry no list marks: onboarding's Import page shows the message as one paragraph.
    """

    lines = [
        "This export's team cannot be imported into this version: protocol 1 carries these ids in message addresses, "
        f"and they do not fit (event={IMPORT_REFUSED_EVENT}). Nothing was written."
    ]
    for item in found:
        if item.rule_what == TEAM_ID.what:
            lines.append(f"The team id {item.value!r} {item.problem}. {_IMPORT_UNDER_A_NEW_TEAM_ID}")
        else:
            lines.append(
                f"The agent type {item.value!r}{format_where(item)} {item.problem}. On the instance this export came from, "
                f"{RENAME_AGENT_TYPE_GUIDANCE} Then export the team again and import the new export."
            )
    return "\n".join(lines)


__all__ = [
    "IMPORT_REFUSED_EVENT",
    "IdOverCap",
    "Protocol1IdCheckFailed",
    "RENAME_AGENT_TYPE_GUIDANCE",
    "agent_types_over_cap",
    "format_where",
    "import_refusal_message",
    "roster_agent_types_from_yaml",
    "team_id_over_cap",
]
