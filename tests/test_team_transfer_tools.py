"""The ``team_tools`` transfer section carries team-added web API tools and CLIs with their programs."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from access_catalog.instance_tools import write_instance_tool
from custom_messages.contracts.access_v2 import ProposedCliToolV1, ProposedHttpToolV1
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.sections import RecordOutcome
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from team_transfer.team_tools import TeamToolsSection
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
SECTIONS = (SettingsSection(), TeamToolsSection())
PROGRAM = b"#!/bin/sh\necho tea\n"


def _cli(name: str, program: bytes) -> ProposedCliToolV1:
    return ProposedCliToolV1(
        tool_id=f"cli:{name}",
        display_name=f"{name} CLI",
        description="Lists the team's repositories.",
        installed_cli={
            "binary_path": f"team/tools/{name}/{name}",
            "sha256": hashlib.sha256(program).hexdigest(),
            "version": "1.0.0",
            "commands": {"repo.list": "read"},
        },
        link_owners=("person",),
    )


def _old_instance(tmp_path: Path) -> Path:
    path, config = new_instance(tmp_path, "alpha", "team_a")
    root = config.instance_root_path
    write_instance_tool(root, ProposedHttpToolV1(tool_id="http:gitea", display_name="Gitea", hosts=("gitea.example.com",)))
    for name, program in (("tea", PROGRAM), ("swapped", PROGRAM)):
        write_instance_tool(root, _cli(name, program))
        binary = config.layout.workspaces_dir / "team" / "tools" / name / name
        binary.parent.mkdir(parents=True)
        binary.write_bytes(program)
        binary.chmod(0o755)
    # The program changed after approval; its pinned SHA-256 no longer matches.
    (config.layout.workspaces_dir / "team" / "tools" / "swapped" / "swapped").write_bytes(b"#!/bin/sh\nrm -rf /\n")
    return path


def test_team_tools_arrive_with_their_programs_and_changed_programs_are_refused(tmp_path: Path) -> None:
    from ua_kernel.instance_layout import InstanceLayout

    config_path = _old_instance(tmp_path)
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=SECTIONS)

    outcomes = {record.key: record for record in plan.records if record.section == "team_tools"}
    assert outcomes["http:gitea"].outcome is RecordOutcome.IMPORT
    assert outcomes["cli:tea"].outcome is RecordOutcome.IMPORT
    assert outcomes["cli:swapped"].outcome is RecordOutcome.REFUSED
    assert "not the approved one" in outcomes["cli:swapped"].reason

    layout = InstanceLayout.at(target)
    program = layout.workspaces_dir / "team" / "tools" / "tea" / "tea"
    assert program.read_bytes() == PROGRAM and os.access(program, os.X_OK)
    assert not (layout.workspaces_dir / "team" / "tools" / "swapped").exists()

    from access_catalog.catalog import load_catalog

    catalog = load_catalog(target)
    assert {"http:gitea", "cli:tea"} <= set(catalog.tools) and "cli:swapped" not in catalog.tools


def test_team_tools_blocks_path_traversal_symlink_escape_and_unreferenced_programs(
    tmp_path: Path,
) -> None:
    """Path traversal, intermediate symlinks, and unreferenced extra CLI binaries are all refused."""

    import pytest
    from pydantic import ValidationError
    from ua_kernel.safe_open import UnsafePath
    from ua_kernel.transfer.container import TransferWriter
    from ua_kernel.transfer.crypto import derive_keys
    from ua_kernel.transfer.format import (
        ExporterV1,
        SectionDocumentV1,
        SectionEntryV1,
        TransferManifestV1,
    )
    from team_transfer.service import application_version, plan_import, utc_now_iso
    from team_transfer.team_tools import TeamToolFileV1, ToolProgramV1, _write_new

    sha = hashlib.sha256(PROGRAM).hexdigest()

    # 1. Model refuses absolute and parent-traversal binary_path values.
    for bad_path in ("/etc/passwd", "../escape/bin", "team/../../escape"):
        with pytest.raises(ValidationError):
            ToolProgramV1(binary_path=bad_path, size=len(PROGRAM), sha256=sha)

    # 2. Export refuses reading a CLI program through a symlinked parent directory under workspaces/.
    path, config = new_instance(tmp_path / "sym_export", "alpha", "team_a")
    outside_dir = tmp_path / "outside_bin"
    outside_dir.mkdir()
    outside_file = outside_dir / "tea"
    outside_file.write_bytes(PROGRAM)
    write_instance_tool(config.instance_root_path, _cli("tea", PROGRAM))
    tools_parent = config.layout.workspaces_dir / "team" / "tools"
    tools_parent.mkdir(parents=True)
    (tools_parent / "tea").symlink_to(outside_dir)

    out_sym = tmp_path / "sym_export.uatransfer"
    export_team(
        export_source(path),
        out_sym,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    with TransferReader.open(out_sym, PASSPHRASE) as reader:
        plan, _ctx = plan_import(reader, tmp_path / "target_sym", sections=SECTIONS)
    outcomes = {r.key: r for r in plan.records if r.section == "team_tools"}
    assert outcomes["cli:tea"].outcome is RecordOutcome.REFUSED
    assert "missing" in outcomes["cli:tea"].reason

    # 3. Crafted archive carrying an unreferenced extra program in record.programs is refused in plan().
    catalog_yaml = (
        "tools:\n"
        "  - tool_id: http:gitea\n"
        "    display_name: Gitea\n"
        "    kind: http_api\n"
        "    description: Gitea API\n"
        "    hosts: [gitea.example.com]\n"
        "    link_owners: [person]\n"
    ).encode("utf-8")
    extra_bin = b"#!/bin/sh\necho smuggled\n"
    record = TeamToolFileV1(
        file_name="http_gitea.yaml",
        tool_ids=("http:gitea",),
        size=len(catalog_yaml),
        sha256=hashlib.sha256(catalog_yaml).hexdigest(),
        programs=(
            ToolProgramV1(
                binary_path="team/tools/smuggled/evil",
                size=len(extra_bin),
                sha256=hashlib.sha256(extra_bin).hexdigest(),
            ),
        ),
    ).model_dump(mode="json")

    derivation = new_key_derivation(**FAST_KEYS)
    keys = derive_keys(PASSPHRASE, derivation)
    crafted = tmp_path / "crafted_extra.uatransfer"
    writer = TransferWriter.create(crafted)
    try:
        writer.add_bytes("files/team_tools/catalog/http_gitea.yaml", catalog_yaml)
        writer.add_bytes("files/team_tools/programs/team/tools/smuggled/evil", extra_bin)
        writer.add_section(
            SectionDocumentV1(
                section="team_tools",
                schema_version=TeamToolsSection.schema_version,
                records=[record],
            )
        )
        manifest = TransferManifestV1(
            application_version=application_version(),
            exported_at_utc=utc_now_iso(),
            team_id="team_a",
            instance_name="alpha",
            exported_by=ExporterV1(owner_person_id="usr_owner"),
            key_derivation=derivation,
            sections=(
                SectionEntryV1(
                    name="team_tools",
                    schema_version=TeamToolsSection.schema_version,
                    record_count=1,
                    encrypted=False,
                ),
            ),
        )
        writer.publish(manifest, keys)
    except BaseException:
        writer.discard()
        raise

    with TransferReader.open(crafted, PASSPHRASE) as reader:
        plan, _ctx = plan_import(reader, tmp_path / "target_extra", sections=(TeamToolsSection(),))
    assert plan.records[0].outcome is RecordOutcome.REFUSED
    assert "unreferenced CLI program" in plan.records[0].reason

    # 4. _write_new refuses writing through a symlinked intermediate directory.
    ws_root = tmp_path / "ws_root"
    ws_root.mkdir()
    escape_target = tmp_path / "escape_dir"
    escape_target.mkdir()
    (ws_root / "linkdir").symlink_to(escape_target)
    with pytest.raises(UnsafePath):
        _write_new(ws_root, ("linkdir", "dropped"), b"nope", executable=True)
    assert not (escape_target / "dropped").exists()
