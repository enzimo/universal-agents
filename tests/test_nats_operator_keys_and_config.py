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
    AUTHORITY_SYS_RUNTIME,
    PRELOAD_ISSUED_AT,
    account_signing_keys_path,
    bundled_operator_keys_path,
    ensure_bundled_nats_operator_keys,
    ensure_external_account_signing_keys,
    ensure_trust_reader_nats_key,
    host_bootstrap_nats_path,
    host_nats_credential_path,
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
    sign_gateway_work_upgrade_jwt,
    sign_installation_account_jwt,
    sign_joining_host_jwt,
    sign_operator_jwt,
    sign_system_account_jwt,
    sign_system_user_jwt,
    sign_trust_reader_jwt,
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

    # C05/SEC-02: $SYS user JWT carries an explicit short-lived exp and least-privilege permissions.
    now = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now.timestamp())
    sys_user_jwt, sys_exp_ts = sign_system_user_jwt(
        op_keys,
        account_public_key=signing_keys.account_public_key,
        lifetime_seconds=900,
        now_ts=now_ts,
    )
    sys_user_claims = nats_jwt.decode_jwt_payload(sys_user_jwt)
    assert sys_exp_ts == now_ts + 900
    assert sys_user_claims["exp"] == sys_exp_ts
    assert sys_user_claims["sub"] == op_keys.system_user_key.public_key
    assert sys_user_claims["nats"]["issuer_account"] == op_keys.system_account_key.public_key
    assert sys_user_claims["nats"]["pub"]["allow"] == [
        "$SYS.REQ.CLAIMS.UPDATE",
        "$SYS.REQ.SERVER.PING.ACCOUNTZ",
        f"$SYS.REQ.ACCOUNT.{signing_keys.account_public_key}.CLAIMS.LOOKUP",
    ]
    assert sys_user_claims["nats"]["sub"]["allow"] == [f"_INBOX.{AUTHORITY_SYS_RUNTIME}.>"]

    # SEC-04: gateway-work upgrade JWT uses an ephemeral inbox and minimal legacy-stream/DLQ grants.
    gw_up_key = NatsSigningKey.generate("user")
    gw_up_jwt, gw_up_exp = sign_gateway_work_upgrade_jwt(
        signing_keys,
        team_id="team_a",
        work_stream="TEAM_A_WORK",
        dead_letter_stream="TEAM_A_DEAD_LETTER",
        upgrade_runtime="upgrade-gw-abc123",
        user_public_key=gw_up_key.public_key,
        lifetime_seconds=300,
        now_ts=now_ts,
    )
    gw_up_claims = nats_jwt.decode_jwt_payload(gw_up_jwt)
    assert gw_up_exp == now_ts + 300
    assert gw_up_claims["nats"]["sub"]["allow"] == ["_INBOX.upgrade-gw-abc123.>"]
    assert "$JS.API.STREAM.INFO.UA1_DLQ_team_a" in gw_up_claims["nats"]["pub"]["allow"]
    assert "ua.v1.team_a.authority.dlq.raw.*" in gw_up_claims["nats"]["pub"]["allow"]
    assert "$KV.UA1_CERTS.host.*" not in gw_up_claims["nats"]["pub"]["allow"]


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
    seed_file.chmod(0o600)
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


def test_c12_host_credential_validation_and_reader_id_guard(tmp_path: Path) -> None:
    """C12: load_host_nats_credential wraps damaged files; trust_reader_permissions rejects wildcards."""

    from custom_transport.protocol1.nats_operator import trust_reader_permissions

    layout = InstanceLayout.at(tmp_path / "instance")
    cred_path = host_nats_credential_path(layout, "gateway")
    cred_path.parent.mkdir(parents=True, mode=0o700)

    # Wrong owner is rejected as KeyFileError.
    cred_path.write_text(
        json.dumps(
            {
                "version": 1,
                "owner": "lead",
                "nats_public_key": NatsSigningKey.generate("user").public_key,
                "jwt": "tok",
                "expires_at": "2026-12-04T12:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    cred_path.chmod(0o600)
    with pytest.raises(KeyFileError, match="belongs to"):
        load_host_nats_credential(layout, "gateway")

    # Bad public key / missing fields are wrapped as KeyFileError.
    cred_path.write_text(
        json.dumps({"version": 1, "owner": "gateway", "nats_public_key": "BAD", "jwt": "tok", "expires_at": "bad"}),
        encoding="utf-8",
    )
    with pytest.raises(KeyFileError, match="damaged"):
        load_host_nats_credential(layout, "gateway")

    # Wildcard/malformed reader_ids are refused.
    for bad_id in ("", "*", ">", "a.b", "reader*", "x-reserved", "_hidden", "has space"):
        with pytest.raises(ValueError, match="Not a trust reader id"):
            trust_reader_permissions(bad_id)


def test_f9_external_account_setup_reads_unmigrated_09_config_without_mutating_and_requires_0600_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """F9 (F5-02, SEC-07): `nats external-account-setup` reads an unmigrated pre-0.10 schema-v12
    instance_config.yaml without mutating it on disk, and refuses a non-0600 --signing-seed-file."""

    instance_root = tmp_path / "instance"
    instance_root.mkdir(parents=True)
    config_path = instance_root / "instance_config.yaml"
    original_yaml = (
        "schema_version: 12\n"
        "instance_name: pre-010-ext\n"
        f"instance_root: {instance_root}\n"
        "team_id: team_ext_09\n"
        "timezone: UTC\n"
        "transport:\n"
        "  nats_url: nats://nats.example.internal:4222\n"
        "  nats_user: legacy-user\n"
        "  nats_password: legacy-password\n"
        "  queues:\n"
        "    partitions: 16\n"
    )
    config_path.write_text(original_yaml, encoding="utf-8")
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
    out = capsys.readouterr().out
    assert "partition(16,1,3)" in out
    assert config_path.read_text(encoding="utf-8") == original_yaml
    layout = InstanceLayout.at(instance_root)
    assert load_nats_account_signing_keys(layout).account_public_key == external_account.public_key

    # SEC-07: a world-readable (0644) --signing-seed-file MUST be refused without overwriting keys.
    bad_seed = NatsSigningKey.generate("account")
    seed_file = tmp_path / "world_readable.nk"
    seed_file.write_text(bad_seed.seed() + "\n", encoding="utf-8")
    seed_file.chmod(0o644)
    bad_args = parser.parse_args(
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
    with pytest.raises(SystemExit):
        _nats_external_account_setup(bad_args)
    assert load_nats_account_signing_keys(layout).signing_key.public_key != bad_seed.public_key


def test_c30_external_account_setup_uses_instance_root_when_config_is_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """C30: `nats external-account-setup` reads YAML key `instance_root` (not `instance_root_path`),
    so when --config lives outside instance_root, keys are written under instance_root/trust/authority/."""

    config_dir = tmp_path / "external_configs"
    config_dir.mkdir(parents=True)
    actual_root = tmp_path / "actual_instance_data"
    actual_root.mkdir(parents=True)
    config_path = config_dir / "instance_config.yaml"
    original_yaml = (
        "schema_version: 12\n"
        "instance_name: split-config-09\n"
        f"instance_root: {actual_root}\n"
        "team_id: team_split\n"
        "timezone: UTC\n"
        "transport:\n"
        "  queues:\n"
        "    partitions: 12\n"
    )
    config_path.write_text(original_yaml, encoding="utf-8")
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
    out = capsys.readouterr().out
    assert "partition(12,1,3)" in out
    assert config_path.read_text(encoding="utf-8") == original_yaml
    assert account_signing_keys_path(InstanceLayout.at(actual_root)).exists()
    assert not account_signing_keys_path(InstanceLayout.at(config_dir)).exists()
    assert load_nats_account_signing_keys(InstanceLayout.at(actual_root)).account_public_key == external_account.public_key


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("nats://127.0.0.1:4222", True),
        ("nats://localhost:4222", True),
        ("nats://[::1]:4222", True),
        ("nats://user:secret@127.0.0.1:4222", True),
        ("127.0.0.1:4222", True),
        ("nats://nats:4222", False),
        ("nats://nats.prod.internal:4222", False),
        ("nats://127.0.0.1.evil.test:4222", False),
        ("", False),
    ],
)
def test_is_local_nats_endpoint_classification(endpoint: str, expected: bool) -> None:
    from runtime_settings.transport import is_local_nats_endpoint

    assert is_local_nats_endpoint(endpoint) is expected


def test_bundled_schema_upgrade_drops_non_empty_retired_nats_auth_while_refusing_external(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Bundled 0.9 instance_config upgrade drops non-empty retired transport auth fields and logs
    names only; non-local transport.nats_url still refuses even with allow_bundled_nats_auth_cleanup=True."""

    import logging

    with caplog.at_level(logging.INFO, logger="runtime_settings.transport"):
        upgraded, steps = _migrate_instance_config_dict(
            {
                "schema_version": 16,
                "transport": {
                    "nats_url": "nats://127.0.0.1:4222",
                    "nats_user": "bundled-user",
                    "nats_password": "bundled-secret-value",
                    "credentials_file": "/data/old.creds",
                    "max_deliver": 5,
                },
            },
            source_path=tmp_path / "instance_config.yaml",
            allow_bundled_nats_auth_cleanup=True,
        )
    assert upgraded["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert upgraded["transport"] == {"nats_url": "nats://127.0.0.1:4222", "max_deliver": 5}
    assert any("transport.nats_user" in step and "transport.credentials_file" in step for step in steps)
    assert "event=config_retired_setting_removed" in caplog.text
    assert "bundled-secret-value" not in caplog.text

    # Defense-in-depth: non-local transport.nats_url is still refused even when allow_bundled_nats_auth_cleanup=True.
    with pytest.raises(ValueError, match="transport.nats_url points at nats.prod.internal"):
        _migrate_instance_config_dict(
            {
                "schema_version": 16,
                "transport": {
                    "nats_url": "nats://nats.prod.internal:4222",
                    "nats_password": "external-secret-value",
                },
            },
            source_path=tmp_path / "instance_config.yaml",
            allow_bundled_nats_auth_cleanup=True,
        )


def test_nats_auth_cleanup_helpers_env_file_and_ambient_stripping(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    import os

    from instance_upgrades.nats_auth_cleanup import (
        cleanup_bundled_nats_auth_env_file,
        detect_external_nats,
        strip_bundled_ambient_nats_auth_env,
    )

    test_logger = logging.getLogger("test.nats_auth_cleanup")
    env_file = tmp_path / "team.env"
    env_file.write_text(
        "# keep comment\n"
        "OPENAI_API_KEY=sk-123\n"
        "NATS_USER=old-user\n"
        "NATS_PASSWORD=super-secret-pw\n"
        "NATS_PASSWORD_FILE=/run/secrets/nats_pw\n",
        encoding="utf-8",
    )
    os.chmod(env_file, 0o600)

    with caplog.at_level(logging.INFO, logger=test_logger.name):
        removed = cleanup_bundled_nats_auth_env_file(env_file, logger=test_logger)
    assert removed == ["NATS_USER", "NATS_PASSWORD", "NATS_PASSWORD_FILE"]
    assert "event=upgrade_removed_nats_auth_env_vars" in caplog.text
    assert "super-secret-pw" not in caplog.text
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert env_file.read_text(encoding="utf-8") == "# keep comment\nOPENAI_API_KEY=sk-123\n"

    # Second run is a clean no-op without rewriting the file.
    mtime_before = env_file.stat().st_mtime_ns
    assert cleanup_bundled_nats_auth_env_file(env_file, logger=test_logger) == []
    assert env_file.stat().st_mtime_ns == mtime_before

    # Read-only failure surfaces clear names-only guidance.
    env_file.write_text("NATS_USER=u\nNATS_PASSWORD=secret-ro\n", encoding="utf-8")
    monkeypatch.setattr(
        "instance_upgrades.nats_auth_cleanup.merge_env_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("read-only file system")),
    )
    with pytest.raises(ValueError, match="NATS_USER, NATS_PASSWORD") as exc_info:
        cleanup_bundled_nats_auth_env_file(env_file, logger=test_logger)
    assert "secret-ro" not in str(exc_info.value)

    # Ambient strip removes all 6 vars (including empty ones) and warns on non-empty vars without leaking values.
    caplog.clear()
    ambient = {
        "PATH": "/usr/bin",
        "NATS_USER": "compose-user",
        "NATS_PASSWORD_FILE": "/run/secrets/nats_password",
        "NATS_CREDENTIALS_FILE": "   ",
    }
    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        stripped = strip_bundled_ambient_nats_auth_env(ambient, logger=test_logger)
    assert stripped == ["NATS_USER", "NATS_PASSWORD_FILE"]
    assert ambient == {"PATH": "/usr/bin"}
    assert "event=bundled_nats_ignored_removed_auth_env_vars" in caplog.text
    assert "compose-user" not in caplog.text
    assert "/run/secrets/nats_password" not in caplog.text

    # detect_external_nats reports the deciding signal and host without leaking URL credentials.
    reason = detect_external_nats(
        {"transport": {"nats_url": "nats://127.0.0.1:4222"}},
        env_file_values={"NATS_URL": "nats://secretuser:secretpass@nats.example.internal:4222"},
        ambient_env={},
        env_file_path=env_file,
        config_path=tmp_path / "instance_config.yaml",
    )
    assert reason is not None
    assert reason.signal == "NATS_URL"
    assert reason.host == "nats.example.internal"
    explained = reason.explain()
    assert "nats.example.internal" in explained
    assert "secretpass" not in explained
    assert "secretuser" not in explained


@pytest.mark.parametrize(
    ("raw_config", "env_file_values", "ambient_env", "external_key_only", "expected_signal", "expected_source_sub"),
    [
        # Ambient TEAM_LOCAL_NATS_ENABLED=true overrides env file false -> bundled (None).
        ({}, {"TEAM_LOCAL_NATS_ENABLED": "false"}, {"TEAM_LOCAL_NATS_ENABLED": "true"}, False, None, None),
        # Empty ambient TEAM_LOCAL_NATS_ENABLED overrides env file false (matching launcher default=True) -> bundled.
        ({}, {"TEAM_LOCAL_NATS_ENABLED": "false"}, {"TEAM_LOCAL_NATS_ENABLED": ""}, False, None, None),
        # Ambient TEAM_LOCAL_NATS_ENABLED=false overrides env file true -> external.
        (
            {},
            {"TEAM_LOCAL_NATS_ENABLED": "true"},
            {"TEAM_LOCAL_NATS_ENABLED": "false"},
            False,
            "TEAM_LOCAL_NATS_ENABLED",
            "the container environment",
        ),
        # Env file TEAM_LOCAL_NATS_ENABLED=false -> external from env file.
        ({}, {"TEAM_LOCAL_NATS_ENABLED": "false"}, {}, False, "TEAM_LOCAL_NATS_ENABLED", "team.env"),
        # External-only account signing key without bundled operator keys -> external.
        ({}, {}, {}, True, "external_account_signing_key", "nats-account-signing.json"),
        # Ambient non-local NATS_SERVERS -> external.
        ({}, {}, {"NATS_SERVERS": "nats://127.0.0.1:4222,nats://nats.remote:4222"}, False, "NATS_SERVERS", "the container environment"),
        # Non-local transport.nats_servers in YAML -> external.
        ({"transport": {"nats_servers": ["nats://cluster-1.internal:4222"]}}, {}, {}, False, "transport.nats_servers", "instance_config.yaml"),
        # Malformed transport section fails closed as external.
        ({"transport": "not-a-mapping"}, {}, {}, False, "transport", "instance_config.yaml"),
    ],
)
def test_detect_external_nats_covers_all_signals_and_precedence(
    tmp_path: Path,
    raw_config: dict,
    env_file_values: dict[str, str],
    ambient_env: dict[str, str],
    external_key_only: bool,
    expected_signal: str | None,
    expected_source_sub: str | None,
) -> None:
    from instance_upgrades.nats_auth_cleanup import detect_external_nats

    layout = InstanceLayout.at(tmp_path / "instance")
    if external_key_only:
        external_account = NatsSigningKey.generate("account")
        ensure_external_account_signing_keys(layout, account_public_key=external_account.public_key)

    reason = detect_external_nats(
        raw_config,
        env_file_values=env_file_values,
        ambient_env=ambient_env,
        env_file_path=tmp_path / "team.env",
        config_path=tmp_path / "instance_config.yaml",
        layout=layout,
    )
    if expected_signal is None:
        assert reason is None
    else:
        assert reason is not None
        assert reason.signal == expected_signal
        assert expected_source_sub is not None and expected_source_sub in reason.source


def test_inspect_early_nats_auth_respects_secrets_source_empty_env_and_refuses_external_yaml(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """inspect_early_nats_auth ignores stale team.env under secrets_source=environment
    or empty launch.env_file_path, refuses external instances with non-empty retired YAML auth before
    any disk mutation, and does NOT emit an INFO config_retired_setting_removed log on in-memory reads."""

    import logging

    from docker.launch_headless import load_env_file_values, resolve_env_file_path
    from instance_upgrades.nats_auth_cleanup import inspect_early_nats_auth

    def resolver(cfg, explicit):
        return resolve_env_file_path(cfg, explicit, report_ignored_env_file=False)

    # 1. launch.secrets_source: environment -> stale team.env is never read or mutated.
    root1 = tmp_path / "env_mode"
    root1.mkdir()
    stale1 = root1 / "team.env"
    stale1.write_text("NATS_USER=stale-user\n", encoding="utf-8")
    mtime1 = stale1.stat().st_mtime_ns
    cfg1 = root1 / "instance_config.yaml"
    cfg1.write_text(
        f"schema_version: 16\ninstance_name: env-mode\ninstance_root: {root1}\n"
        "team_id: team_envmode\ntimezone: UTC\nlaunch:\n  secrets_source: environment\n",
        encoding="utf-8",
    )
    early1 = inspect_early_nats_auth(cfg1, None, env_resolver=resolver, env_loader=load_env_file_values, environ={})
    assert early1.env_file_path is None
    assert early1.bundled_local_nats is True
    assert stale1.stat().st_mtime_ns == mtime1

    # 2. Empty launch.env_file_path -> stray team.env is never read or mutated.
    root2 = tmp_path / "empty_env_path"
    root2.mkdir()
    stray2 = root2 / "team.env"
    stray2.write_text("NATS_USER=stray-user\n", encoding="utf-8")
    mtime2 = stray2.stat().st_mtime_ns
    cfg2 = root2 / "instance_config.yaml"
    cfg2.write_text(
        f"schema_version: 16\ninstance_name: empty-env\ninstance_root: {root2}\n"
        "team_id: team_emptyenv\ntimezone: UTC\n",
        encoding="utf-8",
    )
    early2 = inspect_early_nats_auth(cfg2, None, env_resolver=resolver, env_loader=load_env_file_values, environ={})
    assert early2.env_file_path is None
    assert early2.bundled_local_nats is True
    assert stray2.stat().st_mtime_ns == mtime2

    # 3. External via TEAM_LOCAL_NATS_ENABLED=false + v16 YAML with non-empty transport.nats_password
    #    and local nats_url -> refused before disk mutation and NO INFO config_retired_setting_removed log.
    root3 = tmp_path / "ext_yaml"
    root3.mkdir()
    cfg3 = root3 / "instance_config.yaml"
    yaml3 = (
        f"schema_version: 16\ninstance_name: ext-yaml\ninstance_root: {root3}\n"
        "team_id: team_extyaml\ntimezone: UTC\n"
        "transport:\n  nats_url: nats://127.0.0.1:4222\n  nats_password: ext-yaml-secret\n"
    )
    cfg3.write_text(yaml3, encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="runtime_settings.transport"):
        with pytest.raises(ValueError, match="TEAM_LOCAL_NATS_ENABLED=false.*external-account-setup"):
            inspect_early_nats_auth(
                cfg3,
                None,
                env_resolver=resolver,
                env_loader=load_env_file_values,
                environ={"TEAM_LOCAL_NATS_ENABLED": "false"},
            )
    assert cfg3.read_text(encoding="utf-8") == yaml3
    assert not (root3 / "trust").exists()
    assert "event=config_retired_setting_removed" not in caplog.text
    assert "ext-yaml-secret" not in caplog.text


def test_local_nats_enabled_from_empty_env_does_not_leak_os_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing an explicit empty env dict never falls back to live os.environ."""

    from docker.nats_service import local_nats_enabled_from_env
    from instance_upgrades.nats_auth_cleanup import detect_external_nats

    monkeypatch.setenv("TEAM_LOCAL_NATS_ENABLED", "false")
    assert local_nats_enabled_from_env({}, default=True) is True
    assert (
        detect_external_nats(
            {},
            env_file_values={},
            ambient_env={},
            env_file_path=None,
            config_path=tmp_path / "instance_config.yaml",
        )
        is None
    )


def test_nats_endpoint_host_returns_invalid_for_malformed_ipv6_url() -> None:
    """Malformed bracketed IPv6 URLs return '<invalid>' instead of raising ValueError."""

    from runtime_settings.transport import is_local_nats_endpoint, nats_endpoint_host

    assert nats_endpoint_host("nats://[bad") == "<invalid>"
    assert is_local_nats_endpoint("nats://[bad") is False
