"""The ``team_tools`` section: web API tools and CLIs the team added to its tool catalog.

An administrator-approved access proposal writes each added tool as one file
in the instance's catalog folder (``access_catalog.instance_tools``). A CLI's
entry pins its program (``installed_cli.binary_path`` under ``workspaces/``,
``installed_cli.sha256``), so the program travels with its entry: the team
would otherwise hold access to a tool whose program is gone.

Each file is checked by loading it into a copy of this version's own catalog
(``access_catalog.catalog.load_catalog``), which refuses tool ids that clash
with release tools and fields this version no longer accepts; each program
must still have its approved SHA-256. The approval itself is not repeated:
it was the administrator's decision on the old instance, and the import is
run by the operator.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import stat
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Final, Optional

from pydantic import BaseModel, Field, field_validator

from ua_kernel import safe_open
from ua_kernel.safe_open import UnsafePath
from ua_kernel.transfer.container import TransferFileError, check_member_name
from ua_kernel.transfer.format import TransferModel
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
)

logger = logging.getLogger(__name__)

_PROGRAMS_PREFIX: Final = "programs/"
_CATALOG_PREFIX: Final = "catalog/"


def _validate_binary_path(value: str) -> str:
    try:
        check_member_name(value)
    except TransferFileError as exc:
        raise ValueError(
            f"Installed CLI binary_path must be a normalized relative POSIX path: {value!r}."
        ) from exc
    return value


class ToolProgramV1(TransferModel):
    """An installed CLI's program, at its path under ``workspaces/``."""

    binary_path: str = Field(min_length=1, max_length=1024)
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("binary_path")
    @classmethod
    def _check_binary_path(cls, value: str) -> str:
        return _validate_binary_path(value)


class TeamToolFileV1(TransferModel):
    """One catalog file the team added, and the programs its CLIs need."""

    file_name: str = Field(min_length=1, max_length=255, pattern=r"^[A-Za-z0-9._-]+\.ya?ml$")
    tool_ids: tuple[str, ...] = ()
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    programs: tuple[ToolProgramV1, ...] = ()

    @field_validator("file_name")
    @classmethod
    def _check_file_name(cls, value: str) -> str:
        try:
            check_member_name(value)
        except TransferFileError as exc:
            raise ValueError(f"Tool catalog file_name is unsafe: {value!r}.") from exc
        if "/" in value:
            raise ValueError(f"Tool catalog file_name must be a single file name: {value!r}.")
        return value


def _tools_dir(layout: Any) -> Path:
    return Path(layout.instance_tools_dir)


def _entries(data: bytes) -> list[dict[str, Any]]:
    document = load_yaml(data.decode("utf-8")) or {}
    tools = document.get("tools") if isinstance(document, dict) else None
    return [entry for entry in tools or [] if isinstance(entry, dict)]


class TeamToolsSection:
    name: ClassVar[str] = "team_tools"
    schema_version: ClassVar[int] = 1
    encrypted: ClassVar[bool] = False
    after_start: ClassVar[bool] = False
    record_model: ClassVar[type[BaseModel]] = TeamToolFileV1

    def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
        directory = _tools_dir(source.layout)
        records = []
        for path in sorted(directory.glob("*.yaml")) if directory.is_dir() else []:
            if path.is_symlink() or not path.is_file():
                raise TransferFileError(f"{path} is not a regular file; the export does not follow links.")
            data = path.read_bytes()
            files.add(_CATALOG_PREFIX + path.name, data)
            entries = _entries(data)
            programs = [self._carry_program(entry, source, files) for entry in entries if "installed_cli" in entry]
            records.append(
                TeamToolFileV1(
                    file_name=path.name,
                    tool_ids=tuple(str(entry.get("tool_id", "")) for entry in entries),
                    size=len(data),
                    sha256=hashlib.sha256(data).hexdigest(),
                    programs=tuple(program for program in programs if program is not None),
                ).model_dump(mode="json")
            )
        return SectionExport(records=records)

    def _carry_program(self, entry: dict[str, Any], source: ExportSource, files: SectionFiles) -> Optional[ToolProgramV1]:
        binary_path = str((entry.get("installed_cli") or {}).get("binary_path") or "")
        if not binary_path:
            logger.warning(
                "An installed CLI's program is missing at export. event=team_transfer_cli_program_missing "
                "tool_id=%s binary_path=%s",
                entry.get("tool_id"),
                binary_path,
            )
            return None
        try:
            normalized = check_member_name(binary_path)
            data = safe_open.read_bytes(source.layout.workspaces_dir, normalized.parts)
        except (TransferFileError, UnsafePath, OSError) as exc:
            # The import refuses the entry; the operator sees it there.
            logger.warning(
                "An installed CLI's program is missing or unsafe at export. "
                "event=team_transfer_cli_program_missing tool_id=%s binary_path=%s reason=%s",
                entry.get("tool_id"),
                binary_path,
                exc,
            )
            return None
        files.add(_PROGRAMS_PREFIX + normalized.as_posix(), data)
        return ToolProgramV1(
            binary_path=normalized.as_posix(),
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )

    # -- import ----------------------------------------------------------------

    def plan(self, records: SectionRecords, context: ImportContext) -> list[PlannedRecord]:
        return [self._check(TeamToolFileV1.model_validate(record), context) for record in records]

    def _check(self, record: TeamToolFileV1, context: ImportContext) -> PlannedRecord:
        key = ",".join(record.tool_ids) or record.file_name
        data = self._data(context, _CATALOG_PREFIX + record.file_name, record.size, record.sha256)
        try:
            _check_catalog_file(record.file_name, data)
            programs: dict[str, ToolProgramV1] = {}
            for program in record.programs:
                if program.binary_path in programs:
                    raise ValueError(f"duplicate program entry for {program.binary_path!r}")
                programs[program.binary_path] = program
            referenced_paths: set[str] = set()
            for entry in _entries(data):
                cli = entry.get("installed_cli")
                if cli is None:
                    continue
                cli_path = _validate_binary_path(str(cli.get("binary_path") or ""))
                referenced_paths.add(cli_path)
                program = programs.get(cli_path)
                if program is None:
                    raise ValueError(f"the program of {entry.get('tool_id')} was missing on the old instance")
                if program.sha256 != cli.get("sha256"):
                    raise ValueError(f"the program of {entry.get('tool_id')} is not the approved one")
                # Verify the archived binary matches its recorded size and SHA-256 during planning.
                self._data(context, _PROGRAMS_PREFIX + program.binary_path, program.size, program.sha256)
            extra_paths = sorted(set(programs) - referenced_paths)
            if extra_paths:
                raise ValueError(
                    "the record carries unreferenced CLI program(s): " + ", ".join(extra_paths)
                )
        except Exception as exc:  # the catalog reports in its own way; the message is the reason
            return PlannedRecord(self.name, key, RecordOutcome.REFUSED, f"this version refuses it: {exc}")
        return PlannedRecord(self.name, key, RecordOutcome.IMPORT)

    def _data(self, context: ImportContext, member: str, size: int, sha256: str) -> bytes:
        data = context.file(self.name, member)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise TransferFileError(f"The team tool file {member} does not match its record.")
        return data

    def apply(self, records: SectionRecords, plan: list[PlannedRecord], context: ImportContext) -> None:
        accepted = {record.key for record in plan if record.outcome is not RecordOutcome.REFUSED}
        directory = _tools_dir(context.layout)
        for raw in records:
            record = TeamToolFileV1.model_validate(raw)
            if (",".join(record.tool_ids) or record.file_name) not in accepted:
                continue
            for program in record.programs:
                safe_program_path = check_member_name(program.binary_path)
                data = self._data(context, _PROGRAMS_PREFIX + program.binary_path, program.size, program.sha256)
                _write_new(context.layout.workspaces_dir, safe_program_path.parts, data, executable=True)
            safe_file_name = check_member_name(record.file_name)
            data = self._data(context, _CATALOG_PREFIX + record.file_name, record.size, record.sha256)
            _write_new(directory, safe_file_name.parts, data, executable=False)
        logger.warning(
            "Team-added tools were imported into the catalog. event=team_transfer_tools_imported files=%s refused=%s",
            len(accepted),
            len(plan) - len(accepted),
        )


@lru_cache(maxsize=1)
def _release_catalog() -> Any:
    from access_catalog.catalog import load_catalog

    return load_catalog(None)


def _check_catalog_file(file_name: str, data: bytes) -> Any:
    """Load the file into a copy of this version's catalog, as every process does at start."""

    candidate = copy.deepcopy(_release_catalog())
    with tempfile.TemporaryDirectory(prefix="ua-tool-check-") as scratch:
        path = Path(scratch) / file_name
        path.write_bytes(data)
        candidate.load_file(path, instance=True)
    candidate.validate()
    return candidate


def accepted_tool_definitions(context: ImportContext) -> dict[str, Any]:
    """The accepted catalog files, parsed by the same loader used to validate them.

    Planning must know their operations before writing the destination, so
    access review can warn when an imported block will cover a whole tool.
    Baseline files belong to earlier batches of this same signed transfer.
    """

    accepted = context.accepted("team_tools")
    definitions = {}
    for baseline, records in ((True, context.baseline.get("team_tools", ())), (False, context.records("team_tools"))):
        for raw in records:
            record = TeamToolFileV1.model_validate(raw)
            if (",".join(record.tool_ids) or record.file_name) not in accepted:
                continue
            data = context.file("team_tools", _CATALOG_PREFIX + record.file_name, baseline=baseline)
            catalog = _check_catalog_file(record.file_name, data)
            definitions.update({key: tool for key, tool in catalog.tools.items() if key not in _release_catalog().tools})
    return definitions


def _write_new(root: Path, parts: tuple[str, ...], data: bytes, *, executable: bool) -> None:
    """Create a new file under ``root`` component-by-component without following any symlink."""

    root.mkdir(parents=True, exist_ok=True)
    with safe_open.writable_file(
        root, parts, create_directories=True, exclusive=True
    ) as handle:
        handle.write(data)
        handle.flush()
        if executable:
            fd = handle.fileno()
            mode = stat.S_IMODE(os.fstat(fd).st_mode)
            os.fchmod(fd, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.fsync(handle.fileno())


# Added tools' definitions and programs name no team.
TEAM_ID_RENAMES[TeamToolsSection.name] = holds_no_team_id

__all__ = ["TeamToolFileV1", "TeamToolsSection", "ToolProgramV1", "accepted_tool_definitions"]
