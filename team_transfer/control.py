"""The ``control`` section: the team's control files (``InstanceLayout.control_dir``).

What it carries: TeamLead's ``SOUL.md``, the model overrides, the startup
roster, team templates, operator-written agent definitions and agent bundles,
Objective profile files, and any other file an operator keeps there. Parts of
``control/`` that other sections own are left to them: team skills
(``control/skills``) and team-added tools (``control/access``).

Specialists TeamLead generated (``control/agent_bundles/team_lead_generated/<type>``)
travel here too, each with its ``provisioning.json``. Their extra check is the
runtime's own rule (``custom_agents.generated_agent_runtime``): the record is
ready, belongs to this team and names this agent type, ``agent.yaml`` still
has the SHA-256 that was approved, and its default tools are the approved
ones. The approval reference inside the record is kept as it is; nothing at
runtime looks it up in the Inbox. When the import gives the team a new team id
(owner's decision 103, ``ua_kernel.team_ids``), the record is the one
control file that names the team: it is written naming the new id, the way the
provisioning service writes it, and checked with the runtime's rule as
rewritten. Its ``plan_digest`` stays: it is the digest of the plan people
approved in the old instance, and nothing checks it again. The unit records
themselves name only paths and the digests of the carried bytes.

Files travel as units: one file, or a whole agent bundle folder (a bundle's
prompt files belong with its definition). Each unit is checked with this
version's own loader against a temporary copy of the carried files before
anything is written, so a unit this version refuses is listed with the
loader's reason and the instance keeps onboarding's default for it. A file
this section does not know is carried unchecked and flagged.

Control files are written only by trusted code (``InstanceLayout`` module
docstring); the import is such code, run by the operator on the host.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Callable, ClassVar, Final

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from ua_kernel.instance_layout import (
    ACCESS_DIRNAME,
    AGENT_BUNDLES_DIRNAME,
    AGENT_DEFINITIONS_DIRNAME,
    GENERATED_AGENT_BUNDLES_DIRNAME,
    LLM_OVERRIDES_FILENAME,
    OBJECTIVE_PROFILES_DIRNAME,
    SKILLS_DIRNAME,
    SOUL_FILENAME,
    TEAM_COMPOSITION_FILENAME,
    TEAM_TEMPLATES_FILENAME,
)
from ua_kernel import safe_open
from ua_kernel.safe_open import UnsafePath
from ua_kernel.transfer.container import TransferFileError, TransferReader, check_member_name, iter_files
from ua_kernel.transfer.format import TransferModel, section_files_prefix
from ua_kernel.team_ids import TeamIds
from ua_kernel.yaml_loading import load_yaml
from team_transfer.sections import (
    TEAM_ID_RENAMES,
    ExportSource,
    ImportContext,
    PlannedRecord,
    RecordOutcome,
    SectionExport,
    SectionFiles,
    SectionRecords,
    holds_no_team_id,
    read_section_records,
)

logger = logging.getLogger(__name__)

# control/access holds team-added tools (team_tools section).
_OWNED_ELSEWHERE: Final = (PurePosixPath(SKILLS_DIRNAME), PurePosixPath(ACCESS_DIRNAME))
_SPECIALIST_RECORD: Final = "provisioning.json"
_SPECIALIST_CATALOG: Final = "agent.yaml"


class ControlKind(StrEnum):
    SOUL = "soul"
    LLM_OVERRIDES = "llm_overrides"
    TEAM_COMPOSITION = "team_composition"
    TEAM_TEMPLATES = "team_templates"
    AGENT_DEFINITIONS = "agent_definitions"
    AGENT_BUNDLE = "agent_bundle"
    SPECIALIST = "specialist"
    OBJECTIVE_PROFILE = "objective_profile"
    OTHER = "other"


def _validate_control_path(value: str, *, what: str) -> str:
    try:
        relative = check_member_name(value)
    except TransferFileError as exc:
        raise ValueError(f"{what} must be a normalized relative POSIX path: {value!r}.") from exc
    if _owned_elsewhere(relative):
        raise ValueError(f"{what} targets a folder owned by another transfer section: {value!r}.")
    return value


class ControlFileV1(TransferModel):
    path: str = Field(min_length=1, max_length=1024)
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("path")
    @classmethod
    def _check_path(cls, value: str) -> str:
        return _validate_control_path(value, what="Control file path")


class ControlUnitV1(TransferModel):
    """One file, or one agent bundle folder, relative to ``control/``."""

    unit: str = Field(min_length=1, max_length=1024)
    kind: ControlKind
    files: tuple[ControlFileV1, ...] = Field(min_length=1)

    @field_validator("unit")
    @classmethod
    def _check_unit(cls, value: str) -> str:
        return _validate_control_path(value, what="Control unit path")

    @model_validator(mode="after")
    def _check_unit_files(self) -> "ControlUnitV1":
        unit_path = PurePosixPath(self.unit)
        is_bundle = self.kind in {ControlKind.AGENT_BUNDLE, ControlKind.SPECIALIST}
        seen_files: set[str] = set()
        seen_dirs: set[str] = set()
        if not is_bundle and len(self.files) != 1:
            raise ValueError(f"Single-file control unit {self.unit!r} must carry exactly one file.")
        for entry in self.files:
            entry_path = PurePosixPath(entry.path)
            if is_bundle:
                if unit_path not in entry_path.parents:
                    raise ValueError(
                        f"Control file {entry.path!r} lies outside its bundle unit {self.unit!r}."
                    )
            elif entry.path != self.unit:
                raise ValueError(
                    f"Control file {entry.path!r} does not match single-file unit {self.unit!r}."
                )
            if entry.path in seen_files:
                raise ValueError(f"Control unit {self.unit!r} contains duplicate file path: {entry.path!r}.")
            if entry.path in seen_dirs:
                raise ValueError(f"Control unit {self.unit!r} uses {entry.path!r} as both a file and a folder.")
            parts = entry.path.split("/")
            for index in range(1, len(parts)):
                parent = "/".join(parts[:index])
                if parent in seen_files:
                    raise ValueError(f"Control unit {self.unit!r} places {entry.path!r} beneath a file path.")
                seen_dirs.add(parent)
            seen_files.add(entry.path)
        return self


def _kind_of(relative: PurePosixPath) -> tuple[str, ControlKind]:
    """The unit a control file belongs to, and what kind of unit it is."""

    first = relative.parts[0]
    single = {
        SOUL_FILENAME: ControlKind.SOUL,
        LLM_OVERRIDES_FILENAME: ControlKind.LLM_OVERRIDES,
        TEAM_COMPOSITION_FILENAME: ControlKind.TEAM_COMPOSITION,
        TEAM_TEMPLATES_FILENAME: ControlKind.TEAM_TEMPLATES,
    }
    if len(relative.parts) == 1 and first in single:
        return first, single[first]
    if (
        relative.parts[:2] == (AGENT_BUNDLES_DIRNAME, GENERATED_AGENT_BUNDLES_DIRNAME)
        and len(relative.parts) > 3
    ):
        return "/".join(relative.parts[:3]), ControlKind.SPECIALIST
    if first == AGENT_BUNDLES_DIRNAME and len(relative.parts) > 2:
        return "/".join(relative.parts[:2]), ControlKind.AGENT_BUNDLE
    if first in {
        AGENT_DEFINITIONS_DIRNAME,
        AGENT_BUNDLES_DIRNAME,
    } and relative.suffix.lower() in {".yaml", ".yml"}:
        return str(relative), ControlKind.AGENT_DEFINITIONS
    if first == OBJECTIVE_PROFILES_DIRNAME and relative.suffix.lower() in {
        ".yaml",
        ".yml",
    }:
        return str(relative), ControlKind.OBJECTIVE_PROFILE
    return str(relative), ControlKind.OTHER


# The units that define agent types: definition files, bundles and the team lead's specialists.
_DEFINING_KINDS: Final = frozenset(
    {ControlKind.AGENT_DEFINITIONS, ControlKind.AGENT_BUNDLE, ControlKind.SPECIALIST}
)


def _owned_elsewhere(relative: PurePosixPath) -> bool:
    return any(
        relative == owned or owned in relative.parents for owned in _OWNED_ELSEWHERE
    )


class ControlSection:
    name: ClassVar[str] = "control"
    schema_version: ClassVar[int] = 2
    encrypted: ClassVar[bool] = False
    after_start: ClassVar[bool] = False
    record_model: ClassVar[type[BaseModel]] = ControlUnitV1

    def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
        control = source.layout.control_dir
        units: dict[str, tuple[ControlKind, list[ControlFileV1]]] = {}
        if control.is_dir():
            for path in iter_files(control):
                relative = PurePosixPath(path.relative_to(control).as_posix())
                if _owned_elsewhere(relative):
                    continue
                data = path.read_bytes()
                if relative == PurePosixPath(LLM_OVERRIDES_FILENAME):
                    data = _model_choices(source, data)
                    if data is None:
                        continue
                files.add(str(relative), data)
                unit, kind = _kind_of(relative)
                entry = ControlFileV1(
                    path=str(relative),
                    size=len(data),
                    sha256=hashlib.sha256(data).hexdigest(),
                )
                units.setdefault(unit, (kind, []))[1].append(entry)
        return SectionExport(
            records=[
                ControlUnitV1(unit=unit, kind=kind, files=tuple(entries)).model_dump(
                    mode="json"
                )
                for unit, (kind, entries) in sorted(units.items())
            ]
        )

    def plan(
        self, records: SectionRecords, context: ImportContext
    ) -> list[PlannedRecord]:
        units = [ControlUnitV1.model_validate(record) for record in records]
        with tempfile.TemporaryDirectory(prefix="ua-control-check-") as scratch:
            shadow = Path(scratch) / "control"
            for unit in units:
                for entry in unit.files:
                    _write(shadow, entry.path, self._data(context, entry))
            planned = [self._check(unit, shadow, context.team_id) for unit in units]
            accepted = {
                record.key
                for record in planned
                if record.outcome is not RecordOutcome.REFUSED
            }
            # Validate references using only the definitions that will actually
            # be written. A refused bundle must not make a roster look valid.
            for unit in units:
                if unit.unit not in accepted:
                    for entry in unit.files:
                        (shadow / entry.path).unlink(missing_ok=True)
            known = _accepted_agent_types(units, accepted, shadow, context)
            for index, unit in enumerate(units):
                if unit.unit in accepted:
                    planned[index] = _check_control_references(
                        unit, planned[index], known, shadow
                    )
            return planned

    def _data(self, context: ImportContext, entry: ControlFileV1) -> bytes:
        """A carried file's bytes, checked against its record, as the import writes them (``_as_imported``)."""

        data = context.file(self.name, entry.path)
        if len(data) != entry.size or hashlib.sha256(data).hexdigest() != entry.sha256:
            raise TransferFileError(
                f"The control file {entry.path} does not match its record."
            )
        return _as_imported(entry.path, data, context.team_ids)

    def _check(self, unit: ControlUnitV1, shadow: Path, team_id: str) -> PlannedRecord:
        if unit.kind is ControlKind.OTHER:
            return PlannedRecord(
                self.name,
                unit.unit,
                RecordOutcome.ATTENTION,
                "carried as it is; this version does not check this file",
            )
        try:
            if unit.kind is ControlKind.SPECIALIST:
                _check_specialist(shadow / unit.unit, team_id)
            else:
                _CHECKS[unit.kind](shadow / unit.unit, shadow)
        except (
            Exception
        ) as exc:  # each loader reports in its own way; the message is the reason
            return PlannedRecord(
                self.name,
                unit.unit,
                RecordOutcome.REFUSED,
                f"this version refuses it: {exc}",
            )
        return PlannedRecord(self.name, unit.unit, RecordOutcome.IMPORT)

    def apply(
        self, records: SectionRecords, plan: list[PlannedRecord], context: ImportContext
    ) -> None:
        accepted = {
            record.key for record in plan if record.outcome is not RecordOutcome.REFUSED
        }
        control = context.layout.control_dir
        for record in records:
            unit = ControlUnitV1.model_validate(record)
            if unit.unit not in accepted:
                continue
            for entry in unit.files:
                _write(control, entry.path, self._data(context, entry))
        logger.info(
            "Team control files imported. event=team_transfer_control_imported units=%s refused=%s",
            len(accepted),
            len(plan) - len(accepted),
        )


def _accepted_agent_types(units, accepted, shadow, context):
    from custom_agents.agent_catalog import load_agent_catalog

    paths = [
        shadow / unit.unit
        for unit in units
        if unit.unit in accepted and unit.kind in _DEFINING_KINDS
    ]
    known = set(load_agent_catalog(paths, include_configured=False).agent_types)
    if context.existing:
        from team_transfer.access import known_agent_types

        known.update(known_agent_types(context))
    return known


def defined_agent_types(reader: TransferReader) -> list[tuple[str, str]]:
    """The agent types the export's control units define, each with its unit (``control/<unit>``).

    Read with this version's loader from a temporary copy, as the section's plan reads them,
    selected or not. A unit the loader cannot read is left out: the plan refuses it with the
    loader's reason, so it is never imported. Used by the import's id check
    (``team_transfer.protocol1_ids``) before anything is written.
    """

    from custom_agents.agent_catalog import load_agent_catalog
    from team_transfer.id_caps import roster_agent_types_from_yaml

    # Agent types do not depend on the team id, so the export's own records are read.
    records = read_section_records(
        reader, ControlSection.name, ControlSection.schema_version,
        team_ids=TeamIds.unchanged(reader.manifest.team_id),
    )
    found: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="ua-control-types-") as scratch:
        shadow = Path(scratch) / "control"
        for record in records:
            unit = ControlUnitV1.model_validate(record)
            if unit.kind not in _DEFINING_KINDS and unit.kind is not ControlKind.TEAM_COMPOSITION:
                continue
            for entry in unit.files:
                _write(shadow, entry.path, reader.read_member(section_files_prefix(ControlSection.name) + entry.path))
            if unit.kind is ControlKind.TEAM_COMPOSITION:
                try:
                    found.extend(roster_agent_types_from_yaml(shadow / unit.unit, label=f"control/{unit.unit}"))
                except Exception as exc:  # noqa: BLE001 - the plan refuses unreadable roster with the loader's reason
                    logger.debug("Skipping unreadable roster %s during control pre-scan: %s", unit.unit, exc)
                    continue
                continue
            try:
                agent_types = load_agent_catalog([shadow / unit.unit], include_configured=False).agent_types
            except Exception as exc:  # noqa: BLE001 - the plan refuses this unit with the loader's own reason
                logger.debug("Skipping unreadable agent catalog unit %s during control pre-scan: %s", unit.unit, exc)
                continue
            found.extend((agent_type, f"control/{unit.unit}") for agent_type in agent_types)
    return found


def _check_control_references(unit, decision, known, shadow):
    if unit.kind is ControlKind.TEAM_COMPOSITION:
        from custom_agents.team_composition import load_team_composition

        roster = load_team_composition(shadow / unit.unit)
        referenced = {a.named_agent_type for a in roster.startup_agents.agents}
        referenced.update(roster.ephemeral_agents.agent_types)
        missing = referenced - known
        if missing:
            return PlannedRecord(
                "control",
                unit.unit,
                RecordOutcome.REFUSED,
                "agent definitions are missing or refused: "
                + ", ".join(sorted(missing)),
            )
    return decision


def _write(root: Path, relative: str, data: bytes) -> None:
    safe_relative = check_member_name(relative)
    root.mkdir(parents=True, exist_ok=True)
    try:
        safe_open.write_bytes(root, safe_relative.parts, data, create_directories=True)
    except UnsafePath as exc:
        raise TransferFileError(
            f"Control file path cannot be written safely: {relative!r} ({exc})."
        ) from exc


def _model_choices(source: ExportSource, data: bytes) -> bytes | None:
    """Carry edits to the overrides, not the model defaults bootstrap copied."""
    from assistant_gateway.bootstrap import render_bootstrap_control_file
    from team_transfer.settings import changed_settings, _set_path

    saved = load_yaml(data) or {}
    baseline = (
        load_yaml(
            render_bootstrap_control_file(source.config, LLM_OVERRIDES_FILENAME)
        )
        or {}
    )
    choices: dict[str, Any] = {}
    for path, value in changed_settings(saved, baseline):
        _set_path(choices, path, value)
    return yaml.safe_dump(choices, sort_keys=False).encode("utf-8") if choices else None


# -- checks with this version's loaders ---------------------------------------------


def _check_soul(path: Path, _shadow: Path) -> None:
    from custom_agents.runtime_setting_registry import MAX_SOUL_BYTES

    data = path.read_bytes()
    if len(data) > MAX_SOUL_BYTES:
        raise ValueError(f"SOUL.md is larger than {MAX_SOUL_BYTES} bytes")
    data.decode("utf-8")


def _check_llm_overrides(path: Path, _shadow: Path) -> None:
    from config_loader import validate_llm_override_payload

    result = validate_llm_override_payload(
        load_yaml(path.read_text(encoding="utf-8"))
    )
    if not result["valid"]:
        raise ValueError("; ".join(result["errors"]))


def _check_team_composition(path: Path, _shadow: Path) -> None:
    from custom_agents.team_composition import load_team_composition

    load_team_composition(path)


def _check_team_templates(path: Path, shadow: Path) -> None:
    from custom_agents.team_templates import load_team_templates

    load_team_templates(str(shadow.parent), str(path))


def _check_agent_definitions(path: Path, _shadow: Path) -> None:
    from custom_agents.agent_catalog import load_agent_catalog

    load_agent_catalog([path], include_configured=False)


def _as_imported(path: str, data: bytes, team_ids: TeamIds) -> bytes:
    """A carried control file as the import writes it under ``team_ids``.

    Under a new team id a specialist's ``provisioning.json`` names the new team, which the
    runtime checks against the instance's own (``generated_agent_runtime``); it is written as
    the provisioning service writes it (``canonical_contract_json``). A record this version
    cannot read, or one that names another team, is left as it is, and the plan refuses it with
    the runtime's reason, as it does without a new id. Every other file is unchanged.
    """

    parts = PurePosixPath(path).parts
    specialist_record = (
        len(parts) == 4
        and parts[:2] == (AGENT_BUNDLES_DIRNAME, GENERATED_AGENT_BUNDLES_DIRNAME)
        and parts[3] == _SPECIALIST_RECORD
    )
    if not team_ids.renamed or not specialist_record:
        return data
    from custom_agents.team_composition import GeneratedAgentProvisioningRecordV1
    from custom_messages.contracts.common_v1 import canonical_contract_json

    try:
        record = GeneratedAgentProvisioningRecordV1.model_validate_json(data)
    except ValueError:
        return data
    team_id = team_ids.rename(record.team_id)
    if team_id == record.team_id:
        return data
    return (canonical_contract_json(record.model_copy(update={"team_id": team_id})) + "\n").encode("utf-8")


def _check_specialist(bundle: Path, team_id: str) -> None:
    """The runtime's rule for a generated specialist (``generated_agent_runtime``), applied before import."""

    from custom_agents.agent_catalog import load_agent_catalog
    from custom_agents.team_composition import GeneratedAgentProvisioningRecordV1

    record = GeneratedAgentProvisioningRecordV1.model_validate_json(
        (bundle / _SPECIALIST_RECORD).read_text(encoding="utf-8")
    )
    catalog = bundle / _SPECIALIST_CATALOG
    if record.status != "ready":
        raise ValueError("its provisioning record is not ready")
    if record.team_id != team_id:
        raise ValueError(f"its provisioning record belongs to team {record.team_id}")
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != record.catalog_sha256:
        raise ValueError("agent.yaml changed after the specialist was approved")
    definitions = load_agent_catalog([catalog], include_configured=False).agent_types
    definition = definitions.get(record.agent_type)
    if definition is None:
        raise ValueError(f"agent.yaml does not define {record.agent_type}")
    if tuple(definition.default_tools) != tuple(record.default_tools):
        raise ValueError("its default tools differ from the approved ones")


def _check_objective_profile(path: Path, _shadow: Path) -> None:
    from custom_agents.objective_work_config import load_objective_work_execution_config

    load_objective_work_execution_config([str(path)])


_CHECKS: dict[ControlKind, Callable[[Path, Path], Any]] = {
    ControlKind.SOUL: _check_soul,
    ControlKind.LLM_OVERRIDES: _check_llm_overrides,
    ControlKind.TEAM_COMPOSITION: _check_team_composition,
    ControlKind.TEAM_TEMPLATES: _check_team_templates,
    ControlKind.AGENT_DEFINITIONS: _check_agent_definitions,
    ControlKind.AGENT_BUNDLE: _check_agent_definitions,
    ControlKind.OBJECTIVE_PROFILE: _check_objective_profile,
}

# The unit records name only paths and the digests of the carried bytes; the one file naming
# the team, a specialist's provisioning record, follows a new team id as it is read
# (``ControlSection._data``).
TEAM_ID_RENAMES[ControlSection.name] = holds_no_team_id

__all__ = ["ControlFileV1", "ControlKind", "ControlSection", "ControlUnitV1"]
