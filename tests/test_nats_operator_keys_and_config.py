"""Unit tests for Phase 3 Step 11 Checkpoint 1:
operator-mode NATS keys, bundled FULL-resolver config, external-account setup CLI,
and deletion/refusal of shared NATS_USER/NATS_PASSWORD login.
"""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from assistant_cli import _nats_external_account_setup, build_parser
from assistant_gateway.config import (
    INSTANCE_CONFIG_SCHEMA_VERSION,
    GatewayInstanceConfig,
    _migrate_instance_config_dict,
)
from config_loader import CONFIG_SCHEMA_VERSION, _migrate_config_dict
from custom_messages.wire.partitions import account_mappings
from custom_transport.protocol1 import nats_jwt
from custom_transport.protocol1.host_keys import KeyFileError
from custom_transport.protocol1.nats_jwt import NatsSigningKey
from custom_transport.protocol1.nats_operator import (
    PRELOAD_ISSUED_AT,
    account_signing_keys_path,
    authority_nats_credential_path,
    bundled_operator_keys_path,
    ensure_bundled_nats_operator_keys,
    ensure_external_account_signing_keys,
    ensure_trust_reader_nats_key,
    host_bootstrap_nats_path,
    host_nats_credential_path,
    load_authority_nats_credential,
    load_bundled_nats_operator_keys,
    load_host_bootstrap_nats_credential,
    load_host_nats_credential,
    load_nats_account_signing_keys,
    load_trust_reader_nats_credential,
    reader_nats_credential_path,
    reader_nats_key_path,
    refresh_due_trust_reader_credentials,
    render_external_nats_account_settings,
    sign_authority_user_jwt,
    sign_installation_account_jwt,
    sign_joining_host_jwt,
    sign_operator_jwt,
    sign_system_account_jwt,
    sign_system_user_jwt,
    sign_trust_reader_jwt,
    write_authority_nats_credential,
    write_host_bootstrap_nats_credential,
    write_host_nats_credential,
    write_trust_reader_nats_credential,
)
from docker.nats_service import write_local_nats_server_config
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import (
    present_removed_nats_auth_env_vars,
    reject_removed_nats_auth_env_vars,
)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_bundled_operator_keys_are_private_and_reused_idempotently(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")

    op1, signing1, created1 = ensure_bundled_nats_operator_keys(layout)
    op2, signing2, created2 = ensure_bundled_nats_operator_keys(layout)

    assert created1 is True
    assert created2 is False
    assert op1.operator_key.public_key == op2.operator_key.public_key
    assert op1.account_key.public_key == signing1.account_public_key == signing2.account_public_key
    assert signing1.signing_key.public_key == signing2.signing_key.public_key
    assert _mode(layout.trust_authority_dir) == 0o700
    assert _mode(bundled_operator_keys_path(layout)) == 0o600
    assert _mode(account_signing_keys_path(layout)) == 0o600
    assert load_bundled_nats_operator_keys(layout) is not None
    assert load_nats_account_signing_keys(layout).signing_key.public_key == signing1.signing_key.public_key


def test_external_account_signing_keys_never_write_operator_key(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    external_account = NatsSigningKey.generate("account")

    keys, created = ensure_external_account_signing_keys(
        layout, account_public_key=external_account.public_key
    )
    assert created is True
    assert keys.account_public_key == external_account.public_key
    assert not bundled_operator_keys_path(layout).exists()
    assert load_bundled_nats_operator_keys(layout) is None
    assert _mode(account_signing_keys_path(layout)) == 0o600

    # Idempotent for the same account public key; refuses switching without --overwrite.
    again, created_again = ensure_external_account_signing_keys(
        layout, account_public_key=external_account.public_key
    )
    assert created_again is False
    assert again.signing_key.public_key == keys.signing_key.public_key

    other_account = NatsSigningKey.generate("account")
    with pytest.raises(KeyFileError, match="--overwrite"):
        ensure_external_account_signing_keys(layout, account_public_key=other_account.public_key)

    replaced, replaced_created = ensure_external_account_signing_keys(
        layout, account_public_key=other_account.public_key, overwrite=True
    )
    assert replaced_created is True
    assert replaced.account_public_key == other_account.public_key


def test_operator_and_account_jwts_verify_and_preload_uses_iat_1(tmp_path: Path) -> None:
    """C01: resolver_preload installation account JWT is signed with issued_at=1."""

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    op_jwt = sign_operator_jwt(op_keys)
    op_claims = nats_jwt.decode_jwt_payload(op_jwt)
    assert op_claims["sub"] == op_keys.operator_key.public_key
    assert op_claims["nats"]["system_account"] == op_keys.system_account_key.public_key
    assert op_keys.operator_signing_key.public_key in op_claims["nats"]["signing_keys"]

    sys_jwt = sign_system_account_jwt(op_keys)
    sys_claims = nats_jwt.decode_jwt_payload(sys_jwt)
    assert sys_claims["sub"] == op_keys.system_account_key.public_key
    assert sys_claims["iss"] == op_keys.operator_key.public_key
    assert op_keys.system_signing_key.public_key in sys_claims["nats"]["signing_keys"]

    acct_jwt = sign_installation_account_jwt(op_keys, signing_keys, partitions=96)
    acct_claims = nats_jwt.decode_jwt_payload(acct_jwt)
    assert acct_claims["iat"] == PRELOAD_ISSUED_AT == 1
    assert acct_claims["sub"] == op_keys.account_key.public_key
    assert acct_claims["iss"] == op_keys.operator_signing_key.public_key
    assert signing_keys.signing_key.public_key in acct_claims["nats"]["signing_keys"]
    assert acct_claims["nats"]["limits"]["consumer"] == -1
    assert acct_claims["nats"]["limits"]["streams"] == -1
    expected_mappings = account_mappings(96)
    assert set(acct_claims["nats"]["mappings"]) == set(expected_mappings)

    # C05: $SYS user JWT carries an explicit short-lived exp matching lifetime_seconds.
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now.timestamp())
    sys_user_jwt, sys_exp_ts = sign_system_user_jwt(op_keys, lifetime_seconds=900, now_ts=now_ts)
    sys_user_claims = nats_jwt.decode_jwt_payload(sys_user_jwt)
    assert sys_exp_ts == now_ts + 900
    assert sys_user_claims["exp"] == sys_exp_ts
    assert sys_user_claims["sub"] == op_keys.system_user_key.public_key
    assert sys_user_claims["nats"]["issuer_account"] == op_keys.system_account_key.public_key


def test_user_jwts_and_private_credential_storage_and_trust_reader_refresh(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    _, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now.timestamp())

    # Authority JWT + file storage
    auth_key = NatsSigningKey.generate("user")
    auth_jwt, auth_exp_ts = sign_authority_user_jwt(
        signing_keys,
        user_public_key=auth_key.public_key,
        installation="inst_1",
        teams=("team_a",),
        lifetime_seconds=900,
        now_ts=now_ts,
    )
    auth_exp = datetime.fromtimestamp(auth_exp_ts, tz=timezone.utc)
    auth_claims = nats_jwt.decode_jwt_payload(auth_jwt)
    assert auth_claims["sub"] == auth_key.public_key
    assert auth_claims["exp"] == auth_exp_ts
    assert auth_claims["nats"]["issuer_account"] == signing_keys.account_public_key
    assert "ua.v1._install.*.svc" in auth_claims["nats"]["sub"]["allow"]
    assert "_INBOX.authority.>" in auth_claims["nats"]["sub"]["allow"]

    write_authority_nats_credential(
        layout,
        signing_keys,
        user_public_key=auth_key.public_key,
        installation="inst_1",
        teams=("team_a",),
        lifetime_seconds=900,
        now=now,
    )
    assert _mode(authority_nats_credential_path(layout)) == 0o600
    loaded_auth = load_authority_nats_credential(layout)
    assert loaded_auth.nats_public_key == auth_key.public_key
    assert loaded_auth.expires_at == auth_exp

    # Joining-host bootstrap JWT + file storage
    host_key = NatsSigningKey.generate("user")
    boot_jwt, _ = sign_joining_host_jwt(
        signing_keys,
        runtime="gateway",
        user_public_key=host_key.public_key,
        lifetime_seconds=900,
        now_ts=now_ts,
    )
    boot_claims = nats_jwt.decode_jwt_payload(boot_jwt)
    assert boot_claims["nats"]["pub"]["allow"] == ["ua.v1._install.gateway.svc"]
    assert boot_claims["nats"]["sub"]["allow"] == ["_INBOX.gateway.join.>"]
    written_boot = write_host_bootstrap_nats_credential(
        layout,
        signing_keys,
        runtime="gateway",
        lifetime_seconds=900,
        now=now,
    )
    assert _mode(host_bootstrap_nats_path(layout, "gateway")) == 0o600
    loaded_boot = load_host_bootstrap_nats_credential(layout, "gateway")
    assert loaded_boot.jwt == written_boot.jwt
    assert loaded_boot.nats_public_key == written_boot.nats_public_key

    # Joined host credential file storage + owner mismatch check
    write_host_nats_credential(
        layout,
        "gateway",
        nats_public_key=host_key.public_key,
        jwt=auth_jwt,
        expires_at=auth_exp,
    )
    assert _mode(host_nats_credential_path(layout, "gateway")) == 0o600
    assert load_host_nats_credential(layout, "gateway").jwt == auth_jwt
    assert load_host_nats_credential(layout, "missing-host") is None

    # Trust reader JWT + 2/3-lifetime refresh helper
    reader_key = ensure_trust_reader_nats_key(layout, "status-page")
    assert _mode(reader_nats_key_path(layout, "status-page")) == 0o600
    reader_jwt, _ = sign_trust_reader_jwt(
        signing_keys,
        reader_id="status-page",
        user_public_key=reader_key.public_key,
        lifetime_seconds=900,
        now_ts=now_ts,
    )
    reader_claims = nats_jwt.decode_jwt_payload(reader_jwt)
    assert "$JS.API.DIRECT.GET.KV_UA1_CERTS.>" in reader_claims["nats"]["pub"]["allow"]
    assert "_INBOX.status-page.>" in reader_claims["nats"]["sub"]["allow"]

    write_trust_reader_nats_credential(
        layout,
        signing_keys,
        reader_id="status-page",
        lifetime_seconds=900,
        now=now,
    )
    assert _mode(reader_nats_credential_path(layout, "status-page")) == 0o600
    assert load_trust_reader_nats_credential(layout, "status-page").nats_public_key == reader_key.public_key

    # Not due yet at +300s (1/3 elapsed), due at +650s (>2/3 elapsed).
    assert (
        refresh_due_trust_reader_credentials(
            layout, signing_keys, lifetime_seconds=900, now=now + timedelta(seconds=300)
        )
        == []
    )
    assert refresh_due_trust_reader_credentials(
        layout, signing_keys, lifetime_seconds=900, now=now + timedelta(seconds=650)
    ) == ["status-page"]
    refreshed = load_trust_reader_nats_credential(layout, "status-page")
    assert refreshed.expires_at == now + timedelta(seconds=1550)


def test_write_local_nats_server_config_uses_full_resolver_and_preload_iat_1(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    service_root = tmp_path / "nats"
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    config_path = write_local_nats_server_config(
        service_root=service_root,
        partitions=96,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
    )

    assert config_path == service_root / "auth" / "nats-server.conf"
    assert _mode(config_path) == 0o600
    assert _mode(service_root / "auth" / "operator.jwt") == 0o600
    assert _mode(service_root / "jwt") == 0o700
    conf = json.loads(config_path.read_text(encoding="utf-8"))
    assert conf["resolver"] == {
        "type": "full",
        "dir": str(service_root / "jwt"),
        "allow_delete": False,
        "interval": "2m",
    }
    assert conf["system_account"] == op_keys.system_account_key.public_key
    assert conf["jetstream"]["sync_interval"] == "always"
    # Extract the preloaded installation account JWT and verify iat == 1 (C01).
    preloaded_jwt = conf["resolver_preload"][op_keys.account_key.public_key]
    preloaded_claims = nats_jwt.decode_jwt_payload(preloaded_jwt)
    assert preloaded_claims["iat"] == 1
    assert len(preloaded_claims["nats"]["mappings"]) == len(account_mappings(96))

    # Validate the generated operator-mode config against the real nats-server binary when available.
    nats_bin = shutil.which("nats-server")
    if nats_bin:
        check = subprocess.run(
            [nats_bin, "-t", "-c", str(config_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"nats-server -t failed:\n{check.stdout}\n{check.stderr}"


def test_cli_external_account_setup_generates_signing_key_and_prints_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="ext-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_ext",
        timezone="UTC",
    )
    config_path = config.save()
    external_account = NatsSigningKey.generate("account")

    parser = build_parser()
    args = parser.parse_args(
        [
            "nats",
            "external-account-setup",
            "--config",
            str(config_path),
            "--account-public-key",
            external_account.public_key,
        ]
    )
    _nats_external_account_setup(args)
    captured = capsys.readouterr()

    assert not bundled_operator_keys_path(config.layout).exists()
    assert _mode(account_signing_keys_path(config.layout)) == 0o600
    keys = load_nats_account_signing_keys(config.layout)
    assert keys.account_public_key == external_account.public_key
    assert f"--sk {keys.signing_key.public_key}" in captured.out
    assert 'sync_interval: "always"' in captured.out
    assert "nsc add mapping" in captured.out
    assert "max_control_line:" in captured.out

    # Re-printing without --account-public-key works once configured and matches helper output.
    reprint_args = parser.parse_args(["nats", "external-account-setup", "--config", str(config_path)])
    _nats_external_account_setup(reprint_args)
    reprinted = capsys.readouterr().out
    assert reprinted == render_external_nats_account_settings(
        keys.account_public_key, keys.signing_key.public_key, partitions=96
    )

    # Supplying an existing signing seed via file (never command line) with --overwrite works.
    custom_signing = NatsSigningKey.generate("account")
    seed_file = tmp_path / "signing.nk"
    seed_file.write_text(custom_signing.seed() + "\n", encoding="utf-8")
    overwrite_args = parser.parse_args(
        [
            "nats",
            "external-account-setup",
            "--config",
            str(config_path),
            "--account-public-key",
            external_account.public_key,
            "--signing-seed-file",
            str(seed_file),
            "--overwrite",
        ]
    )
    _nats_external_account_setup(overwrite_args)
    assert load_nats_account_signing_keys(config.layout).signing_key.public_key == custom_signing.public_key


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, []),
        ({"NATS_USER": "  ", "NATS_PASSWORD": ""}, []),
        ({"NATS_USER": "team"}, ["NATS_USER"]),
        ({"NATS_PASSWORD_FILE": "/run/secrets/pw"}, ["NATS_PASSWORD_FILE"]),
        ({"NATS_USER": "u", "NATS_PASSWORD": "p"}, ["NATS_USER", "NATS_PASSWORD"]),
        ({"NATS_USER_FILE": "/a", "NATS_PASSWORD_FILE": "/b"}, ["NATS_USER_FILE", "NATS_PASSWORD_FILE"]),
    ],
)
def test_removed_nats_auth_env_vars_detection_and_refusal(
    env: dict[str, str], expected: list[str]
) -> None:
    assert present_removed_nats_auth_env_vars(env) == expected
    if expected:
        with pytest.raises(ValueError, match="removed in 0.10"):
            reject_removed_nats_auth_env_vars(env)
    else:
        reject_removed_nats_auth_env_vars(env)


@pytest.mark.parametrize(
    ("migrate", "old_version", "current_version"),
    [
        (_migrate_config_dict, 14, CONFIG_SCHEMA_VERSION),
        (_migrate_instance_config_dict, 16, INSTANCE_CONFIG_SCHEMA_VERSION),
    ],
)
def test_schema_upgrade_drops_null_and_refuses_non_empty_retired_nats_auth(
    tmp_path: Path, migrate, old_version: int, current_version: int
) -> None:
    # Empty/null values from 0.9 templates are dropped cleanly on upgrade.
    upgraded, steps = migrate(
        {
            "schema_version": old_version,
            "transport": {"nats_user": None, "nats_password": "", "max_deliver": 5},
        },
        source_path=tmp_path / "settings.yaml",
    )
    assert upgraded["schema_version"] == current_version
    assert upgraded["transport"] == {"max_deliver": 5}
    assert any("removed" in step and "transport.nats_user" in step for step in steps)

    # Non-empty values are refused with clear operator-mode guidance.
    with pytest.raises(ValueError, match="removed in 0.10"):
        migrate(
            {"schema_version": old_version, "transport": {"nats_user": "team_agent"}},
            source_path=tmp_path / "settings.yaml",
        )
    with pytest.raises(ValueError, match="removed in 0.10"):
        migrate(
            {"schema_version": old_version, "transport": {"nats_password": "secret"}},
            source_path=tmp_path / "settings.yaml",
        )

    # Current schema version refuses even null entries.
    if migrate is _migrate_config_dict:
        with pytest.raises(ValueError, match="removed in 0.10"):
            migrate(
                {"schema_version": current_version, "transport": {"nats_user": None}},
                source_path=tmp_path / "settings.yaml",
            )
    else:
        with pytest.raises(ValueError, match="removed in 0.10"):
            GatewayInstanceConfig.model_validate(
                {
                    "schema_version": current_version,
                    "instance_name": "test",
                    "instance_root": str(tmp_path),
                    "transport": {"nats_user": None},
                }
            )


def test_c08_bundled_operator_keys_refuses_without_writing_when_external_signing_key_exists(
    tmp_path: Path,
) -> None:
    """C08: accidental bundled start on an external instance must not write an orphaned operator key."""

    layout = InstanceLayout.at(tmp_path / "instance")
    external_account = NatsSigningKey.generate("account")
    ensure_external_account_signing_keys(layout, account_public_key=external_account.public_key)
    assert not bundled_operator_keys_path(layout).exists()

    with pytest.raises(KeyFileError, match="TEAM_LOCAL_NATS_ENABLED=false"):
        ensure_bundled_nats_operator_keys(layout)

    assert not bundled_operator_keys_path(layout).exists()
    assert load_bundled_nats_operator_keys(layout) is None


def test_c10_external_account_signing_keys_validates_supplied_seed_without_overwrite(
    tmp_path: Path,
) -> None:
    """C10: passing --signing-seed-file without --overwrite validates and refuses mismatches."""

    layout = InstanceLayout.at(tmp_path / "instance")
    external_account = NatsSigningKey.generate("account")
    first_signing = NatsSigningKey.generate("account")
    other_signing = NatsSigningKey.generate("account")

    keys, created = ensure_external_account_signing_keys(
        layout,
        account_public_key=external_account.public_key,
        signing_seed=first_signing.seed(),
    )
    assert created is True
    assert keys.signing_key.public_key == first_signing.public_key

    # Matching seed succeeds idempotently.
    same, same_created = ensure_external_account_signing_keys(
        layout,
        account_public_key=external_account.public_key,
        signing_seed=first_signing.seed(),
    )
    assert same_created is False
    assert same.signing_key.public_key == first_signing.public_key

    # Mismatching seed without --overwrite raises KeyFileError.
    with pytest.raises(KeyFileError, match="--overwrite"):
        ensure_external_account_signing_keys(
            layout,
            account_public_key=external_account.public_key,
            signing_seed=other_signing.seed(),
        )

    # Invalid seed text raises ValueError even when account already exists.
    with pytest.raises(ValueError):
        ensure_external_account_signing_keys(
            layout,
            account_public_key=external_account.public_key,
            signing_seed="not-a-valid-seed",
        )


def test_c12_authority_credential_validation_and_reader_id_guard(tmp_path: Path) -> None:
    """C12: load_authority_nats_credential wraps damaged files; trust_reader_permissions rejects wildcards."""

    from custom_transport.protocol1.nats_operator import trust_reader_permissions

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.trust_authority_dir.mkdir(parents=True, mode=0o700)
    cred_path = authority_nats_credential_path(layout)

    # Wrong owner is rejected as KeyFileError.
    cred_path.write_text(
        json.dumps(
            {
                "version": 1,
                "owner": "gateway",
                "nats_public_key": NatsSigningKey.generate("user").public_key,
                "jwt": "tok",
                "expires_at": "2026-12-04T12:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    cred_path.chmod(0o600)
    with pytest.raises(KeyFileError, match="belongs to"):
        load_authority_nats_credential(layout)

    # Bad public key / missing fields are wrapped as KeyFileError.
    cred_path.write_text(
        json.dumps({"version": 1, "owner": "authority", "nats_public_key": "BAD", "jwt": "tok", "expires_at": "bad"}),
        encoding="utf-8",
    )
    with pytest.raises(KeyFileError, match="damaged"):
        load_authority_nats_credential(layout)

    # Wildcard/malformed reader_ids are refused.
    for bad_id in ("", "*", ">", "a.b", "reader*", "x-reserved", "_hidden", "has space"):
        with pytest.raises(ValueError, match="Not a trust reader id"):
            trust_reader_permissions(bad_id)
