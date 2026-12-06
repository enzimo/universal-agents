"""Failures reproduced during the export/import review, through the real transfer path."""


import pytest

from assistant_gateway.config import GatewayInstanceConfig
from storage.gateway_state_repository import create_gateway_state_repository
from transfer_codec.container import TransferReader
from transfer_codec.crypto import new_key_derivation
from team_transfer.operator_secrets import OperatorSecretsSection
from team_transfer.people import PeopleSection
from transfer_codec.errors import TransferError
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
TEAM = "team_a"


def transfer(tmp_path, path, sections):
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(path),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=sections,
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=sections)
    return plan, GatewayInstanceConfig.load(target / "instance_config.yaml")


def owner(config):
    repository = create_gateway_state_repository(config.state_storage_settings)
    repository.create_gateway_user(
        canonical_user_id="usr_owner", display_name="Owner", timezone="UTC"
    )
    repository.create_team_membership(
        canonical_user_id="usr_owner", team_id=TEAM, role="owner"
    )
    return repository


def test_disabled_membership_does_not_reactivate_its_active_global_user(tmp_path):
    path, config = new_instance(tmp_path, "alpha", TEAM)
    repository = owner(config)
    repository.create_gateway_user(
        canonical_user_id="usr_disabled", display_name="Disabled", timezone="UTC"
    )
    repository.create_team_membership(
        canonical_user_id="usr_disabled", team_id=TEAM, role="member", status="disabled"
    )
    repository.create_web_user_token(
        token_hash="d" * 64, canonical_user_id="usr_disabled", label="old"
    )
    _plan, imported = transfer(tmp_path, path, (SettingsSection(), PeopleSection()))
    actual = create_gateway_state_repository(imported.state_storage_settings)
    assert actual.get_gateway_user("usr_disabled").status == "disabled"
    assert actual.resolve_web_user_token(token_hash="d" * 64) is None


def test_every_process_loader_refuses_an_unfinished_import(tmp_path):
    path, config = new_instance(tmp_path, "alpha", TEAM)
    config.layout.team_import_marker_path.parent.mkdir(parents=True)
    config.layout.team_import_marker_path.write_text("{}")
    with pytest.raises(TransferError, match="must not start"):
        GatewayInstanceConfig.load_for_process(path)


def test_invalid_operator_secret_errors_do_not_reveal_values():
    from types import SimpleNamespace
    from team_transfer.service import _plan_records

    section = OperatorSecretsSection()
    context = SimpleNamespace(scratch={})
    with pytest.raises(TransferError) as error:
        _plan_records(
            section,
            [
                {
                    "kind": "environment",
                    "name": "TOKEN",
                    "value": {"secret": "do-not-reveal"},
                }
            ],
            context,
        )
    assert "do-not-reveal" not in str(error.value)
