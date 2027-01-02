"""The previous release's transfer files still read here, and older ones are refused clearly.

``fixtures/team_transfer/previous-sections.json`` holds section documents in the
format that v0.10.0 wrote into a transfer file (access v6, broker_credentials
v3, control v2, knowledge v2, operator_secrets v2, schedules v11, settings v30).
They stay frozen, independently of this release's exporters. Each must read,
through its conversion step when its section changed since v0.10.0
(``SECTION_UPGRADES``), and validate with this version's record models. When a
minor release ships, replace the fixture with that release's documents and
delete the steps from older versions.

A file from an earlier release is refused before anything is written, with a
message that names the exporting release and how to move through newer releases.
"""

import json
from pathlib import Path

import pytest

from team_transfer.access import AccessSection
from ua_kernel.transfer.container import TransferFileError, TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from ua_kernel.transfer.format import SectionDocumentV1
from team_transfer.knowledge import KnowledgeSection
from team_transfer.people import PeopleSection
from team_transfer.registry import TRANSFER_SECTIONS
from team_transfer.sections import SECTION_UPGRADES, upgrade_records
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance

FIXTURES = (
    Path(__file__).parent / "fixtures" / "team_transfer" / "previous-sections.json"
)
PASSPHRASE = "correct horse battery staple"


def test_previous_release_sections_read_and_validate_with_current_record_models():
    # The broker registers its own conversion steps; load them like the broker does.
    import secure_tool_broker.credential_transfer_api  # noqa: F401

    sections = {section.name: section for section in TRANSFER_SECTIONS}
    fixtures = json.loads(FIXTURES.read_text())
    for name, version, target in SECTION_UPGRADES:
        allowed = {fixtures[name]["schema_version"]} if name in fixtures else set()
        # MCP v1 (v0.10.0) exports have a real upgrade/refusal test in test_team_transfer_integrations.
        if name == "mcp":
            allowed.add(1)
        # Pinned memory v1 (through v0.11.0) has no sensitivity marks (test_team_transfer_pinned_memory).
        if name == "pinned_memory":
            allowed.add(1)
        # Knowledge v3 (v0.11.0) has no page marks (test_team_transfer_knowledge).
        if name == "knowledge":
            allowed.add(3)
        # Objectives v1 exports upgrade to v2 (test_team_transfer_objectives).
        if name == "objectives":
            allowed.add(1)
        # Schedules v11 (v0.10.0), v12, v13, and v14 upgrade to v15 (test_team_transfer_schedules).
        if name == "schedules":
            allowed.update({11, 12, 13, 14})
        # Settings v30 (v0.10.0) through v40 upgrade to v41 (test_team_transfer_settings).
        if name == "settings":
            allowed.update({30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40})
        assert version in allowed, f"the conversion step from {name} version {version} has no supported export case"
        assert target == sections[name].schema_version
    for name, raw in fixtures.items():
        section = sections[name]
        document = SectionDocumentV1.model_validate(raw)
        converted = upgrade_records(document, section.schema_version)
        if name == "broker_credentials":
            section.record_model.model_validate({"records": converted})
        else:
            for record in converted:
                section.record_model.model_validate(record)
        if name == "access":
            [block] = [record for record in converted if record["kind"] == "grant"]
            assert block["document"]["target"]["id"] == "fn:tool_loading#find_tools"
            [link] = [record for record in converted if record["kind"] == "account_link"]
            assert link["document"]["purpose"] == "account"
        if name == "schedules":
            [schedule] = [
                section.record_model.model_validate(record)
                for record in converted
                if record["kind"] == "schedule"
            ]
            assert schedule.schedule.document["schedule_id"] == "sched_previous"


def _run_cli(*argv: str) -> None:
    import assistant_cli
    from team_transfer.cli import run_team_command

    run_team_command(assistant_cli.build_parser().parse_args(["team", *argv]))


@pytest.mark.parametrize("source_release", ["0.8.5", "0.9.0", "0.9.15"])
def test_an_unsupported_export_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_release: str
) -> None:
    import team_transfer.service as service
    from storage.gateway_state_repository import create_gateway_state_repository

    class SettingsAsV085(SettingsSection):
        schema_version = 3

    class SettingsAsV0915(SettingsSection):
        schema_version = 9

    class AccessAsV085(AccessSection):
        schema_version = 2

    class KnowledgeAsV090(KnowledgeSection):
        schema_version = 1

    source_sections, expected_problem = {
        "0.8.5": (
            (SettingsAsV085(), PeopleSection(), AccessAsV085()),
            "This file's settings section is version 3, but this version of Universal Agents reads versions 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 and 41.",
        ),
        "0.9.0": (
            (SettingsSection(), PeopleSection(), AccessSection(), KnowledgeAsV090()),
            "This file's knowledge section is version 1, but this version of Universal Agents reads versions 2, 3 and 4.",
        ),
        "0.9.15": (
            (SettingsAsV0915(), PeopleSection(), AccessSection()),
            "This file's settings section is version 9, but this version of Universal Agents reads versions 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 and 41.",
        ),
    }[source_release]
    monkeypatch.setattr(service, "application_version", lambda: source_release)
    config_path, config = new_instance(tmp_path, "old", "team_old")
    people = create_gateway_state_repository(config.state_storage_settings)
    people.create_gateway_user(canonical_user_id="usr_owner", display_name="Owner", timezone="UTC")
    people.create_team_membership(canonical_user_id="usr_owner", team_id="team_old", role="owner")
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path), out, PASSPHRASE, owner_person_id="usr_owner",
        sections=source_sections,
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )
    secret = tmp_path / "passphrase.txt"
    secret.write_text(PASSPHRASE)
    fresh, review = tmp_path / "fresh", tmp_path / "review"

    for command in (
        ("import", "--in", str(out), "--instance-root", str(fresh), "--dry-run", "--passphrase-file", str(secret)),
        ("review", "--in", str(out), "--instance-root", str(fresh), "--review-dir", str(review), "--passphrase-file", str(secret)),
    ):
        with pytest.raises(SystemExit) as refused:
            _run_cli(*command)
        message = str(refused.value)
        assert message.startswith(expected_problem)
        assert f"exported by an older release ({source_release})" in message
        assert "Repeat with newer releases until this release can read the file." in message
        assert "See the 'Moving a team to a fresh instance' guide for the required releases." in message

    # The CLI requires a saved review before writing. Exercise the write-capable
    # service directly to prove an unsupported file never creates the target.
    with TransferReader.open(out, PASSPHRASE) as reader:
        with pytest.raises(TransferFileError) as refused:
            import_team(reader, fresh, dry_run=False)
    assert str(refused.value).startswith(expected_problem)
    assert not fresh.exists() and not review.exists()
