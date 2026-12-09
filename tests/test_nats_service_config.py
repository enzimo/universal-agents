"""The bundled NATS server's generated configuration follows the message contract.

README (contracts/messages/v1), "Delivery classes" and "Credential size": every server
that carries protocol 1 syncs each confirmed JetStream write to disk, and its control
line fits the largest host credential.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import docker.nats_service as nats_service

TRANSPORT = json.loads(nats_service.CONTRACT_TRANSPORT_PATH.read_text(encoding="utf-8"))


def test_the_server_configuration_applies_the_contracts_server_settings(tmp_path: Path) -> None:
    from custom_transport.protocol1 import nats_jwt
    from custom_transport.protocol1.nats_operator import ensure_bundled_nats_operator_keys
    from runtime_settings.instance_layout import InstanceLayout

    operator_keys, account_signing_keys, _ = ensure_bundled_nats_operator_keys(InstanceLayout.at(tmp_path / "inst"))
    config = nats_service.write_local_nats_server_config(
        tmp_path,
        operator_keys=operator_keys,
        account_signing_keys=account_signing_keys,
        partitions=7,
    )
    conf = json.loads(config.read_text(encoding="utf-8"))
    acct_claims = nats_jwt.decode_jwt_payload(conf["resolver_preload"][account_signing_keys.account_public_key])
    mappings = acct_claims["nats"]["mappings"]
    assert mappings["ua.v1.*.*.ctl.agent.*"] == [
        {"subject": "ua.v1.{{wildcard(1)}}.{{wildcard(2)}}.ctl.agent.{{wildcard(3)}}.{{partition(7,1,3)}}", "weight": 100}
    ]
    assert len(mappings) == len(TRANSPORT["partitions"]["account_mappings"]) == 3
    block = nats_service.mappings_block(7)
    assert block.count("{{partition(7,1,3)}}") == 3
    assert "COUNT" not in block
    assert conf["jetstream"] == {"sync_interval": "always"}
    control_line = TRANSPORT["limits"]["max_credential_bytes"] + nats_service.CONNECT_LINE_ROOM_BYTES
    assert conf["max_control_line"] == control_line
    assert TRANSPORT["server"]["jetstream"] == {"sync_interval": "always"}
    assert config.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("count", [0, 129, True, "96"])
def test_no_server_configuration_is_written_for_a_count_no_installation_may_choose(tmp_path: Path, count) -> None:
    from custom_transport.protocol1.nats_operator import ensure_bundled_nats_operator_keys
    from runtime_settings.instance_layout import InstanceLayout

    operator_keys, account_signing_keys, _ = ensure_bundled_nats_operator_keys(InstanceLayout.at(tmp_path / "inst"))
    service_root = tmp_path / "nats"
    with pytest.raises(ValueError, match="a partition count is a whole number from 1 to 128"):
        nats_service.write_local_nats_server_config(
            service_root,
            operator_keys=operator_keys,
            account_signing_keys=account_signing_keys,
            partitions=count,
        )
    assert not (service_root / "auth").exists()
    assert not (service_root / "jwt").exists()


@pytest.mark.parametrize(("output", "reported"), [
    ("nats-server: v2.15.1", False),
    ("nats-server: v2.16.0", False),
    ("nats-server: v2.14.5", True),
    ("", True),
])
def test_an_older_or_unreadable_server_version_is_reported(output: str, reported: bool, caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="test_nats_service_config"):
        nats_service.report_server_below_contract(output, logging.getLogger("test_nats_service_config"))
    assert ("nats_server_below_contract_minimum" in caplog.text) is reported


def test_the_operator_docs_state_the_contracts_numbers():
    """The guides repeat the contract's server values for external servers; they follow the contract."""

    root = Path(__file__).resolve().parents[1]
    jetstream, control_line, minimum = nats_service.contract_server_settings()
    configuration = (root / "user_docs_source" / "configuration.md").read_text(encoding="utf-8")
    docker = (root / "user_docs_source" / "docker.md").read_text(encoding="utf-8")
    assert f"{control_line:,} bytes" in configuration and f"{control_line:,} bytes" in docker
    assert f"{TRANSPORT['limits']['max_credential_bytes']:,} bytes" in configuration
    assert f"{nats_service.CONNECT_LINE_ROOM_BYTES:,} bytes" in configuration
    assert f"version {minimum} or" in configuration and f"NATS Server {minimum} or newer" in configuration
    assert f"sync_interval: {jetstream['sync_interval']}" in configuration
