"""Operator-mode NATS keys, per-process startup credentials, and external account settings.

contracts/messages/v1/README.md ("NATS users and the account", decisions 88, 89, 100, 106):
- Every process authenticates to NATS with its own short-lived user JWT in operator mode.
- On the bundled server, the launcher creates and persists the operator, operator-signing,
  installation-account, account-signing, system-account, system-signing, and system-user
  NKeys under ``InstanceLayout.trust_authority_dir`` (mode 0600, dir 0700).
- On an external operator-mode server, the server operator owns the operator key and
  installation account; Universal Agents holds only ``nats-account-signing.json``
  (the installation account public key and account signing key) and writes the exact
  account settings and partition mappings for the operator to include.
- Every key and credential file is written atomically with mode 0600 through
  ``private_files`` and never prints secret seeds in ``repr``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.partitions import account_mappings, check_partition_count, mapping_line
from custom_messages.wire.permissions import HostPlacement, roles_permissions
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1 import nkeys
from custom_transport.protocol1.contract_files import max_credential_bytes, role_permissions
from custom_transport.protocol1.host_keys import KeyFileError
from custom_transport.protocol1.nats_jwt import (
    SYSTEM_ACCOUNT_LIMITS,
    NatsSigningKey,
    encode_account_jwt,
    encode_operator_jwt,
    encode_user_jwt,
)
from custom_transport.protocol1.private_files import NotAPrivateFile, read_private_file, write_private_file
from runtime_settings.instance_layout import InstanceLayout

NATS_ACCOUNT_SIGNING_FILENAME = "nats-account-signing.json"
NATS_BUNDLED_OPERATOR_FILENAME = "nats-bundled-operator.json"
HOST_BOOTSTRAP_NATS_FILENAME = "bootstrap-nats.json"
HOST_NATS_CREDENTIAL_FILENAME = "nats-credential.json"
READER_NATS_KEY_FILENAME = "nats-key.json"
READER_NATS_CREDENTIAL_FILENAME = "nats-credential.json"
AUTHORITY_SYS_RUNTIME = "authority-sys"

_FILE_VERSION = 1
_READER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
# Fixed low iat for resolver_preload JWTs so restarting bundled nats-server never overwrites
# newer account JWTs (carrying confirmed revocations) persisted in the FULL resolver jwt/ dir (C01).
PRELOAD_ISSUED_AT = 1
CONNECT_LINE_ROOM_BYTES = 4096
_LOGGER = logging.getLogger(__name__)


def required_max_control_line() -> int:
    """Minimum ``max_control_line`` fitting the largest host JWT plus CONNECT framing (ARCH-04)."""

    return max_credential_bytes() + CONNECT_LINE_ROOM_BYTES


def _validate_reader_id(value: str, *, label: str) -> None:
    if not isinstance(value, str) or not _READER_ID_RE.fullmatch(value) or value.startswith(("x-", "_")):
        raise ValueError(f"Not a {label}: {value!r}")


def _jwt_window(lifetime_seconds: int, now_ts: Optional[int] = None) -> tuple[int, int]:
    iat = int(time.time()) if now_ts is None else int(now_ts)
    return iat, iat + max(1, int(lifetime_seconds))


@dataclass(frozen=True)
class NatsAccountSigningKeys:
    """The installation NATS account public key and its user-issuing account signing key.

    Present on both bundled and external operator-mode installations; only the launcher,
    operator setup CLI, and ``installation_authority`` read it.
    """

    account_public_key: str
    signing_key: NatsSigningKey = field(repr=False)

    def __post_init__(self) -> None:
        nkeys.account_public_key_bytes(self.account_public_key)
        if self.signing_key.role != "account":
            raise ValueError("NATS account signing key must have role 'account'")

    @property
    def signing_public_key(self) -> str:
        return self.signing_key.public_key


@dataclass(frozen=True)
class BundledNatsOperatorKeys:
    """Bundled-server NATS operator, installation-account root, and system-account NKeys.

    Absent on external NATS servers (decision 100): its presence tells
    ``installation_authority`` to enable instant revocation over ``$SYS.REQ.CLAIMS.UPDATE``.
    """

    operator_key: NatsSigningKey = field(repr=False)
    operator_signing_key: NatsSigningKey = field(repr=False)
    account_key: NatsSigningKey = field(repr=False)
    system_account_key: NatsSigningKey = field(repr=False)
    system_signing_key: NatsSigningKey = field(repr=False)
    system_user_key: NatsSigningKey = field(repr=False)

    def __post_init__(self) -> None:
        if self.operator_key.role != "operator" or self.operator_signing_key.role != "operator":
            raise ValueError("operator_key and operator_signing_key must be operator NKeys")
        if (
            self.account_key.role != "account"
            or self.system_account_key.role != "account"
            or self.system_signing_key.role != "account"
        ):
            raise ValueError("account_key, system_account_key, and system_signing_key must be account NKeys")
        if self.system_user_key.role != "user":
            raise ValueError("system_user_key must be a user NKey")


@dataclass(frozen=True)
class HostBootstrapNatsCredential:
    """A host's pre-join ``joining_host`` NATS user credential (JWT + private NATS user key)."""

    runtime: str
    nats_public_key: str
    nats_seed: str = field(repr=False)
    jwt: str = field(repr=False)
    expires_at: datetime

    def signing_key(self) -> NatsSigningKey:
        return NatsSigningKey.from_seed(self.nats_seed, expected_role="user")


@dataclass(frozen=True)
class StoredNatsJwtCredential:
    """A persisted non-seed NATS user JWT for a host, authority, or trust reader."""

    owner: str
    nats_public_key: str
    jwt: str = field(repr=False)
    expires_at: datetime


def _read_private_json(path: Path, *, missing_hint: str) -> dict[str, Any]:
    try:
        raw = read_private_file(path)
    except FileNotFoundError as error:
        raise KeyFileError(f"NATS key/credential file {path} is missing. {missing_hint}") from error
    except NotAPrivateFile as error:
        raise KeyFileError(
            f"NATS key/credential file {path} must be a regular file readable only by its owner (mode 0600): {error}."
        ) from error
    except OSError as error:
        raise KeyFileError(f"NATS key/credential file {path} cannot be opened: {error}") from error
    try:
        document = json.loads(raw)
    except ValueError as error:
        raise KeyFileError(f"NATS key/credential file {path} is damaged: {error}") from error
    if not isinstance(document, dict) or document.get("version") != _FILE_VERSION:
        raise KeyFileError(f"NATS key/credential file {path} has an unknown format.")
    return document


def _write_json_private(path: Path, document: Mapping[str, Any], *, exclusive: bool = False) -> bool:
    content = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    written = write_private_file(path, content, exclusive=exclusive)
    path.parent.chmod(0o700)
    return written


def account_signing_keys_path(layout: InstanceLayout) -> Path:
    return layout.trust_authority_dir / NATS_ACCOUNT_SIGNING_FILENAME


def bundled_operator_keys_path(layout: InstanceLayout) -> Path:
    return layout.trust_authority_dir / NATS_BUNDLED_OPERATOR_FILENAME


def host_bootstrap_nats_path(layout: InstanceLayout, runtime: str) -> Path:
    return layout.host_trust_dir(runtime) / HOST_BOOTSTRAP_NATS_FILENAME


def host_nats_credential_path(layout: InstanceLayout, runtime: str) -> Path:
    return layout.host_trust_dir(runtime) / HOST_NATS_CREDENTIAL_FILENAME


def has_host_nats_credentials(layout: Optional[InstanceLayout], runtime: str) -> bool:
    """Whether ``runtime`` has an operator-mode bootstrap or persisted NATS credential on disk."""

    if layout is None:
        return False
    return host_bootstrap_nats_path(layout, runtime).exists() or host_nats_credential_path(layout, runtime).exists()


def reader_nats_key_path(layout: InstanceLayout, reader_id: str) -> Path:
    return layout.reader_trust_dir(reader_id) / READER_NATS_KEY_FILENAME


def reader_nats_credential_path(layout: InstanceLayout, reader_id: str) -> Path:
    return layout.reader_trust_dir(reader_id) / READER_NATS_CREDENTIAL_FILENAME


def ensure_bundled_nats_operator_keys(
    layout: InstanceLayout,
) -> tuple[BundledNatsOperatorKeys, NatsAccountSigningKeys, bool]:
    """Ensure bundled-server NATS operator, account, signing, and system keys exist in ``trust/authority/``.

    Uses exclusive file creation so concurrent launches never overwrite existing keys.
    Returns ``(operator_keys, account_signing_keys, created_any)``.
    """

    layout.trust_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    layout.trust_authority_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    op_path = bundled_operator_keys_path(layout)
    signing_path = account_signing_keys_path(layout)
    if not op_path.exists() and signing_path.exists():
        raise KeyFileError(
            f"External NATS account signing key already exists at {signing_path} without bundled operator keys "
            f"({op_path}). Set TEAM_LOCAL_NATS_ENABLED=false when using an external operator-mode NATS server, "
            f"or remove {signing_path} to switch this instance to the bundled NATS server."
        )
    created_op = False
    if not op_path.exists():
        operator_key = NatsSigningKey.generate("operator")
        operator_signing_key = NatsSigningKey.generate("operator")
        account_key = NatsSigningKey.generate("account")
        system_account_key = NatsSigningKey.generate("account")
        system_signing_key = NatsSigningKey.generate("account")
        system_user_key = NatsSigningKey.generate("user")
        created_op = _write_json_private(
            op_path,
            {
                "version": _FILE_VERSION,
                "operator_seed": operator_key.seed(),
                "operator_signing_seed": operator_signing_key.seed(),
                "account_seed": account_key.seed(),
                "system_account_seed": system_account_key.seed(),
                "system_signing_seed": system_signing_key.seed(),
                "system_user_seed": system_user_key.seed(),
            },
            exclusive=True,
        )
    operator_keys = load_bundled_nats_operator_keys(layout)
    if operator_keys is None:
        raise KeyFileError(f"Bundled NATS operator keys at {op_path} disappeared during initialization.")

    created_signing = False
    if not signing_path.exists():
        account_signing = NatsSigningKey.generate("account")
        created_signing = _write_json_private(
            signing_path,
            {
                "version": _FILE_VERSION,
                "account_public_key": operator_keys.account_key.public_key,
                "account_signing_seed": account_signing.seed(),
            },
            exclusive=True,
        )
    account_signing_keys = load_nats_account_signing_keys(layout)
    if account_signing_keys.account_public_key != operator_keys.account_key.public_key:
        raise KeyFileError(
            f"Bundled NATS operator keys at {op_path} name account {operator_keys.account_key.public_key}, "
            f"but {signing_path} names {account_signing_keys.account_public_key}."
        )
    return operator_keys, account_signing_keys, (created_op or created_signing)


def ensure_external_account_signing_keys(
    layout: InstanceLayout,
    *,
    account_public_key: str,
    signing_seed: Optional[str] = None,
    overwrite: bool = False,
) -> tuple[NatsAccountSigningKeys, bool]:
    """Create or update ``trust/authority/nats-account-signing.json`` for an external operator-mode NATS server.

    Never writes an operator signing key (decision 89 / decision 100). When ``signing_seed`` is
    omitted and the file does not exist (or ``overwrite=True``), a new account signing NKey pair
    is generated so the operator can register its public key on the external NATS account.
    """

    nkeys.account_public_key_bytes(account_public_key)
    layout.trust_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    layout.trust_authority_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    op_path = bundled_operator_keys_path(layout)
    if op_path.exists() and not overwrite:
        raise KeyFileError(
            f"Bundled NATS operator keys exist at {op_path}. Remove that file (or pass --overwrite) "
            "before configuring an external operator-mode NATS account."
        )
    candidate_signing_key = (
        NatsSigningKey.from_seed(signing_seed.strip(), expected_role="account")
        if signing_seed
        else None
    )
    signing_path = account_signing_keys_path(layout)
    if signing_path.exists() and not overwrite:
        loaded = load_nats_account_signing_keys(layout)
        if loaded.account_public_key != account_public_key:
            raise KeyFileError(
                f"{signing_path} is configured for account {loaded.account_public_key}, "
                f"not {account_public_key}. Pass --overwrite to replace it."
            )
        if (
            candidate_signing_key is not None
            and candidate_signing_key.public_key != loaded.signing_key.public_key
        ):
            raise KeyFileError(
                f"{signing_path} already holds account signing key {loaded.signing_key.public_key}, "
                f"which differs from the supplied signing seed ({candidate_signing_key.public_key}). "
                "Pass --overwrite to replace it."
            )
        return loaded, False
    signing_key = (
        candidate_signing_key
        if candidate_signing_key is not None
        else NatsSigningKey.generate("account")
    )
    _write_json_private(
        signing_path,
        {
            "version": _FILE_VERSION,
            "account_public_key": account_public_key,
            "account_signing_seed": signing_key.seed(),
        },
        exclusive=False,
    )
    if op_path.exists() and overwrite:
        op_path.unlink()
    return load_nats_account_signing_keys(layout), True


def load_nats_account_signing_keys(layout: InstanceLayout) -> NatsAccountSigningKeys:
    """Load ``trust/authority/nats-account-signing.json``; raises ``KeyFileError`` if missing or invalid."""

    path = account_signing_keys_path(layout)
    document = _read_private_json(
        path,
        missing_hint=(
            "For the bundled NATS server, start the instance with the launcher. For an external "
            "operator-mode NATS server, run `assistant_cli nats external-account-setup --config <path> "
            "--account-public-key <A...>` first."
        ),
    )
    try:
        account_public_key = str(document["account_public_key"]).strip()
        signing_key = NatsSigningKey.from_seed(
            str(document["account_signing_seed"]).strip(),
            expected_role="account",
        )
        return NatsAccountSigningKeys(account_public_key=account_public_key, signing_key=signing_key)
    except (KeyError, TypeError, ValueError) as error:
        raise KeyFileError(f"NATS account signing key file {path} is damaged: {error}") from error


def load_bundled_nats_operator_keys(layout: InstanceLayout) -> Optional[BundledNatsOperatorKeys]:
    """Load bundled-server operator keys if present; returns ``None`` on external servers."""

    path = bundled_operator_keys_path(layout)
    if not path.exists():
        return None
    document = _read_private_json(path, missing_hint="Start the bundled NATS server with the launcher.")
    try:
        return BundledNatsOperatorKeys(
            operator_key=NatsSigningKey.from_seed(str(document["operator_seed"]), expected_role="operator"),
            operator_signing_key=NatsSigningKey.from_seed(
                str(document["operator_signing_seed"]), expected_role="operator"
            ),
            account_key=NatsSigningKey.from_seed(str(document["account_seed"]), expected_role="account"),
            system_account_key=NatsSigningKey.from_seed(
                str(document["system_account_seed"]), expected_role="account"
            ),
            system_signing_key=NatsSigningKey.from_seed(
                str(document["system_signing_seed"]), expected_role="account"
            ),
            system_user_key=NatsSigningKey.from_seed(str(document["system_user_seed"]), expected_role="user"),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise KeyFileError(f"Bundled NATS operator key file {path} is damaged: {error}") from error


# -- Account and operator JWT signing ----------------------------------------------------------------


def sign_operator_jwt(operator_keys: BundledNatsOperatorKeys, *, issued_at: int = PRELOAD_ISSUED_AT) -> str:
    """Encode the bundled server's operator JWT naming the system account and operator signing key."""

    return encode_operator_jwt(
        operator_keys.operator_key,
        "universal-agents-operator",
        system_account=operator_keys.system_account_key.public_key,
        signing_keys=[operator_keys.operator_signing_key.public_key],
        issued_at=issued_at,
    )


def sign_system_account_jwt(operator_keys: BundledNatsOperatorKeys, *, issued_at: int = PRELOAD_ISSUED_AT) -> str:
    """Encode the bundled server's ``$SYS`` account JWT."""

    return encode_account_jwt(
        operator_keys.operator_key,
        operator_keys.system_account_key.public_key,
        "SYS",
        signing_keys=[operator_keys.system_signing_key.public_key],
        limits=SYSTEM_ACCOUNT_LIMITS,
        issued_at=issued_at,
    )


def sign_installation_account_jwt(
    operator_keys: BundledNatsOperatorKeys,
    account_signing_keys: NatsAccountSigningKeys,
    *,
    partitions: int,
    issued_at: int = PRELOAD_ISSUED_AT,
    revocations: Optional[Mapping[str, int]] = None,
) -> str:
    """Encode the bundled installation account JWT carrying partition mappings and signing key.

    Defaults to ``issued_at=1`` (``PRELOAD_ISSUED_AT``) so writing ``resolver_preload`` on
    bundled NATS restart never overwrites a newer account JWT carrying confirmed revocations
    stored in the FULL resolver's ``jwt/`` directory (C01).
    """

    check_partition_count(partitions)
    return encode_account_jwt(
        operator_keys.operator_signing_key,
        account_signing_keys.account_public_key,
        "installation",
        signing_keys=[account_signing_keys.signing_public_key],
        mappings=account_mappings(partitions),
        revocations=revocations,
        issued_at=issued_at,
    )


def system_user_permissions(
    account_public_key: str,
    *,
    sys_runtime: str = AUTHORITY_SYS_RUNTIME,
) -> dict[str, Any]:
    """Least-privilege ``$SYS`` account permissions for ``OperatorModeRevoker`` (SEC-02)."""

    nkeys.account_public_key_bytes(account_public_key)
    _validate_reader_id(sys_runtime, label="$SYS runtime id")
    return {
        "publish": [
            "$SYS.REQ.CLAIMS.UPDATE",
            "$SYS.REQ.SERVER.PING.ACCOUNTZ",
            f"$SYS.REQ.ACCOUNT.{account_public_key}.CLAIMS.LOOKUP",
        ],
        "subscribe": [
            f"_INBOX.{sys_runtime}.>",
        ],
    }


def sign_system_user_jwt(
    operator_keys: BundledNatsOperatorKeys,
    *,
    account_public_key: Optional[str] = None,
    lifetime_seconds: int,
    sys_runtime: str = AUTHORITY_SYS_RUNTIME,
    name: str = "installation-authority-sys",
    now_ts: Optional[int] = None,
) -> tuple[str, int]:
    """Sign a short-lived, least-privilege ``$SYS`` account user JWT for ``OperatorModeRevoker`` (C05/SEC-02)."""

    target_account = account_public_key or operator_keys.account_key.public_key
    iat, exp = _jwt_window(lifetime_seconds, now_ts)
    token = encode_user_jwt(
        operator_keys.system_signing_key,
        operator_keys.system_account_key.public_key,
        operator_keys.system_user_key.public_key,
        name,
        system_user_permissions(target_account, sys_runtime=sys_runtime),
        issued_at=iat,
        expires_at=exp,
    )
    return token, exp


# -- Per-process user JWT issuance & storage ---------------------------------------------------------


def trust_reader_permissions(reader_id: str) -> dict[str, Any]:
    """Read-only ``KV_UA1_CERTS`` NATS permissions for non-host trust verifiers (broker, CLI)."""

    _validate_reader_id(reader_id, label="trust reader id")
    return {
        "publish": [
            "$JS.API.CONSUMER.CREATE.KV_UA1_CERTS",
            "$JS.API.CONSUMER.INFO.KV_UA1_CERTS.*",
            "$JS.API.DIRECT.GET.KV_UA1_CERTS",
            "$JS.API.DIRECT.GET.KV_UA1_CERTS.>",
            "$JS.API.STREAM.INFO.KV_UA1_CERTS",
            "$JS.FC.KV_UA1_CERTS.>",
        ],
        "subscribe": [
            f"_INBOX.{reader_id}.>",
        ],
    }


def sign_authority_user_jwt(
    account_signing_keys: NatsAccountSigningKeys,
    *,
    user_public_key: str,
    installation: str,
    teams: Sequence[str],
    lifetime_seconds: int,
    runtime: str = "authority",
    now_ts: Optional[int] = None,
) -> tuple[str, int]:
    """Sign a short-lived ``installation_authority`` NATS user JWT."""

    iat, exp = _jwt_window(lifetime_seconds, now_ts)
    placement = HostPlacement(
        runtime=runtime,
        installation=installation,
        teams=tuple(sorted(set(teams))),
    )
    filled = roles_permissions([role_permissions("installation_authority")], placement)
    token = encode_user_jwt(
        account_signing_keys.signing_key,
        account_signing_keys.account_public_key,
        user_public_key,
        runtime,
        filled,
        issued_at=iat,
        expires_at=exp,
    )
    return token, exp


def gateway_work_upgrade_permissions(
    *,
    team_id: str,
    work_stream: str,
    dead_letter_stream: str,
    upgrade_runtime: str,
) -> dict[str, Any]:
    """Minimal Stage-7 ``upgrade gateway-work`` permissions on its own ephemeral inbox (SEC-04)."""

    _validate_reader_id(upgrade_runtime, label="upgrade runtime id")
    for label, value in (
        ("team_id", team_id),
        ("work_stream", work_stream),
        ("dead_letter_stream", dead_letter_stream),
    ):
        if not value or any(ch in value for ch in ("*", ">", " ", "\t", "\n", "\r")):
            raise ValueError(f"Invalid {label} for gateway-work upgrade permissions: {value!r}")
    return {
        "publish": [
            f"$JS.API.STREAM.INFO.{work_stream}",
            f"$JS.API.STREAM.MSG.GET.{work_stream}",
            f"$JS.API.STREAM.MSG.DELETE.{work_stream}",
            f"$JS.API.STREAM.DELETE.{work_stream}",
            f"$JS.API.CONSUMER.NAMES.{work_stream}",
            f"$JS.API.CONSUMER.DELETE.{work_stream}.*",
            f"$JS.API.STREAM.INFO.{dead_letter_stream}",
            f"$JS.API.STREAM.DELETE.{dead_letter_stream}",
            f"$JS.API.STREAM.INFO.UA1_DLQ_{team_id}",
            f"ua.v1.{team_id}.authority.dlq.raw.*",
            f"ua.v1.{team_id}.authority.dlq.notice.*",
        ],
        "subscribe": [
            f"_INBOX.{upgrade_runtime}.>",
        ],
    }


def sign_gateway_work_upgrade_jwt(
    account_signing_keys: NatsAccountSigningKeys,
    *,
    team_id: str,
    work_stream: str,
    dead_letter_stream: str,
    upgrade_runtime: str,
    user_public_key: str,
    lifetime_seconds: int = 300,
    now_ts: Optional[int] = None,
) -> tuple[str, int]:
    """Sign a short-lived least-privilege Stage-7 ``upgrade gateway-work`` user JWT (SEC-04)."""

    iat, exp = _jwt_window(lifetime_seconds, now_ts)
    token = encode_user_jwt(
        account_signing_keys.signing_key,
        account_signing_keys.account_public_key,
        user_public_key,
        upgrade_runtime,
        gateway_work_upgrade_permissions(
            team_id=team_id,
            work_stream=work_stream,
            dead_letter_stream=dead_letter_stream,
            upgrade_runtime=upgrade_runtime,
        ),
        issued_at=iat,
        expires_at=exp,
    )
    return token, exp


def sign_joining_host_jwt(
    account_signing_keys: NatsAccountSigningKeys,
    *,
    runtime: str,
    user_public_key: str,
    lifetime_seconds: int,
    installation: str = "",
    now_ts: Optional[int] = None,
) -> tuple[str, int]:
    """Sign a short-lived pre-join ``joining_host`` NATS user JWT scoped to ``_INBOX.<runtime>.join.>``."""

    iat, exp = _jwt_window(lifetime_seconds, now_ts)
    placement = HostPlacement(runtime=runtime, installation=installation, teams=())
    filled = roles_permissions([role_permissions("joining_host")], placement)
    token = encode_user_jwt(
        account_signing_keys.signing_key,
        account_signing_keys.account_public_key,
        user_public_key,
        f"join-{runtime}",
        filled,
        issued_at=iat,
        expires_at=exp,
    )
    return token, exp


def cli_inspector_permissions(cli_runtime: str) -> dict[str, Any]:
    """Minimal read-only JetStream inspection permissions for one-shot CLI ``UserGateway`` runs (C04)."""

    _validate_reader_id(cli_runtime, label="CLI runtime id")
    return {
        "publish": [
            "$JS.API.INFO",
            "$JS.API.STREAM.LIST",
        ],
        "subscribe": [
            f"_INBOX.{cli_runtime}.>",
        ],
    }


def sign_cli_inspector_jwt(
    account_signing_keys: NatsAccountSigningKeys,
    *,
    cli_runtime: str,
    user_public_key: str,
    lifetime_seconds: int = 300,
    now_ts: Optional[int] = None,
) -> tuple[str, int]:
    """Sign a short-lived read-only JetStream inspection NATS user JWT for a one-shot CLI run (C04)."""

    iat, exp = _jwt_window(lifetime_seconds, now_ts)
    token = encode_user_jwt(
        account_signing_keys.signing_key,
        account_signing_keys.account_public_key,
        user_public_key,
        cli_runtime,
        cli_inspector_permissions(cli_runtime),
        issued_at=iat,
        expires_at=exp,
    )
    return token, exp


def sign_trust_reader_jwt(
    account_signing_keys: NatsAccountSigningKeys,
    *,
    reader_id: str,
    user_public_key: str,
    lifetime_seconds: int,
    now_ts: Optional[int] = None,
) -> tuple[str, int]:
    """Sign a short-lived read-only ``UA1_CERTS`` NATS user JWT for ``reader_id``."""

    iat, exp = _jwt_window(lifetime_seconds, now_ts)
    token = encode_user_jwt(
        account_signing_keys.signing_key,
        account_signing_keys.account_public_key,
        user_public_key,
        reader_id,
        trust_reader_permissions(reader_id),
        issued_at=iat,
        expires_at=exp,
    )
    return token, exp


def _write_stored_nats_credential(
    path: Path,
    *,
    owner: str,
    nats_public_key: str,
    jwt: str,
    expires_at: datetime,
) -> StoredNatsJwtCredential:
    nkeys.public_key_bytes(nats_public_key)
    _write_json_private(
        path,
        {
            "version": _FILE_VERSION,
            "owner": owner,
            "nats_public_key": nats_public_key,
            "jwt": jwt,
            "expires_at": format_timestamp(expires_at),
        },
    )
    return StoredNatsJwtCredential(owner, nats_public_key, jwt, expires_at)


def _load_stored_nats_credential(
    path: Path,
    *,
    expected_owner: str,
    label: str,
    missing_hint: str,
) -> StoredNatsJwtCredential:
    document = _read_private_json(path, missing_hint=missing_hint)
    try:
        if document["owner"] != expected_owner:
            raise KeyFileError(f"{label} {path} belongs to {document['owner']!r}, not {expected_owner!r}.")
        pub = str(document["nats_public_key"])
        nkeys.public_key_bytes(pub)
        return StoredNatsJwtCredential(
            owner=expected_owner,
            nats_public_key=pub,
            jwt=str(document["jwt"]),
            expires_at=parse_timestamp(str(document["expires_at"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise KeyFileError(f"{label} {path} is damaged: {error}") from error


def write_host_bootstrap_nats_credential(
    layout: InstanceLayout,
    account_signing_keys: NatsAccountSigningKeys,
    *,
    runtime: str,
    lifetime_seconds: int,
    installation: str = "",
    now: Optional[datetime] = None,
) -> HostBootstrapNatsCredential:
    """Mint a fresh ``joining_host`` key + JWT and persist to ``trust/hosts/<runtime>/bootstrap-nats.json`` (0600)."""

    now_dt = datetime.now(timezone.utc) if now is None else now
    bootstrap_key = NatsSigningKey.generate("user")
    token, exp = sign_joining_host_jwt(
        account_signing_keys,
        runtime=runtime,
        user_public_key=bootstrap_key.public_key,
        lifetime_seconds=lifetime_seconds,
        installation=installation,
        now_ts=int(now_dt.timestamp()),
    )
    expires_at = datetime.fromtimestamp(exp, tz=timezone.utc)
    _write_json_private(
        host_bootstrap_nats_path(layout, runtime),
        {
            "version": _FILE_VERSION,
            "runtime": runtime,
            "nats_public_key": bootstrap_key.public_key,
            "nats_seed": bootstrap_key.seed(),
            "jwt": token,
            "expires_at": format_timestamp(expires_at),
        },
    )
    return HostBootstrapNatsCredential(
        runtime=runtime,
        nats_public_key=bootstrap_key.public_key,
        nats_seed=bootstrap_key.seed(),
        jwt=token,
        expires_at=expires_at,
    )


def load_host_bootstrap_nats_credential(layout: InstanceLayout, runtime: str) -> HostBootstrapNatsCredential:
    path = host_bootstrap_nats_path(layout, runtime)
    document = _read_private_json(
        path,
        missing_hint=f"The launcher writes {path.name} before starting host {runtime!r}.",
    )
    try:
        if document["runtime"] != runtime:
            raise KeyFileError(f"Bootstrap NATS credential {path} belongs to {document['runtime']!r}, not {runtime!r}.")
        seed = str(document["nats_seed"])
        key = NatsSigningKey.from_seed(seed, expected_role="user")
        if str(document["nats_public_key"]) != key.public_key:
            raise KeyFileError(f"Bootstrap NATS credential {path} public key does not match its seed.")
        return HostBootstrapNatsCredential(
            runtime=runtime,
            nats_public_key=key.public_key,
            nats_seed=seed,
            jwt=str(document["jwt"]),
            expires_at=parse_timestamp(str(document["expires_at"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise KeyFileError(f"Bootstrap NATS credential {path} is damaged: {error}") from error


def write_host_nats_credential(
    layout: InstanceLayout,
    runtime: str,
    *,
    nats_public_key: str,
    jwt: str,
    expires_at: datetime,
) -> StoredNatsJwtCredential:
    """Persist a host's authority-issued NATS user JWT in ``trust/hosts/<runtime>/nats-credential.json`` (0600)."""

    return _write_stored_nats_credential(
        host_nats_credential_path(layout, runtime),
        owner=runtime,
        nats_public_key=nats_public_key,
        jwt=jwt,
        expires_at=expires_at,
    )


def load_host_nats_credential(layout: InstanceLayout, runtime: str) -> Optional[StoredNatsJwtCredential]:
    """Load a host's persisted authority-issued NATS user JWT, or ``None`` if absent."""

    path = host_nats_credential_path(layout, runtime)
    if not path.exists():
        return None
    return _load_stored_nats_credential(
        path,
        expected_owner=runtime,
        label="Host NATS credential",
        missing_hint="",
    )


def ensure_trust_reader_nats_key(layout: InstanceLayout, reader_id: str) -> NatsSigningKey:
    """Ensure a dedicated NATS user NKey exists for ``reader_id`` in ``trust/readers/<reader_id>/nats-key.json``."""

    path = reader_nats_key_path(layout, reader_id)
    if not path.exists():
        key = NatsSigningKey.generate("user")
        _write_json_private(
            path,
            {
                "version": _FILE_VERSION,
                "reader_id": reader_id,
                "nats_public_key": key.public_key,
                "nats_seed": key.seed(),
            },
            exclusive=True,
        )
    return load_trust_reader_nats_key(layout, reader_id)


def load_trust_reader_nats_key(layout: InstanceLayout, reader_id: str) -> NatsSigningKey:
    path = reader_nats_key_path(layout, reader_id)
    document = _read_private_json(
        path,
        missing_hint=f"The launcher writes {path.name} before starting {reader_id!r}.",
    )
    try:
        if document["reader_id"] != reader_id:
            raise KeyFileError(f"Trust reader key {path} belongs to {document['reader_id']!r}, not {reader_id!r}.")
        key = NatsSigningKey.from_seed(str(document["nats_seed"]), expected_role="user")
        if str(document["nats_public_key"]) != key.public_key:
            raise KeyFileError(f"Trust reader key {path} public key does not match its seed.")
        return key
    except (KeyError, TypeError, ValueError) as error:
        raise KeyFileError(f"Trust reader key {path} is damaged: {error}") from error


def write_trust_reader_nats_credential(
    layout: InstanceLayout,
    account_signing_keys: NatsAccountSigningKeys,
    *,
    reader_id: str,
    lifetime_seconds: int,
    now: Optional[datetime] = None,
) -> StoredNatsJwtCredential:
    """Ensure ``reader_id``'s key and write a fresh read-only ``UA1_CERTS`` JWT (mode 0600)."""

    key = ensure_trust_reader_nats_key(layout, reader_id)
    now_dt = datetime.now(timezone.utc) if now is None else now
    token, exp = sign_trust_reader_jwt(
        account_signing_keys,
        reader_id=reader_id,
        user_public_key=key.public_key,
        lifetime_seconds=lifetime_seconds,
        now_ts=int(now_dt.timestamp()),
    )
    expires_at = datetime.fromtimestamp(exp, tz=timezone.utc)
    return _write_stored_nats_credential(
        reader_nats_credential_path(layout, reader_id),
        owner=reader_id,
        nats_public_key=key.public_key,
        jwt=token,
        expires_at=expires_at,
    )


def load_trust_reader_nats_credential(layout: InstanceLayout, reader_id: str) -> StoredNatsJwtCredential:
    path = reader_nats_credential_path(layout, reader_id)
    return _load_stored_nats_credential(
        path,
        expected_owner=reader_id,
        label="Trust reader credential",
        missing_hint=f"The launcher writes {path.name} before starting {reader_id!r}.",
    )


def refresh_due_trust_reader_credentials(
    layout: InstanceLayout,
    account_signing_keys: NatsAccountSigningKeys,
    *,
    lifetime_seconds: int,
    now: Optional[datetime] = None,
) -> list[str]:
    """Refresh every registered local trust reader under ``trust/readers/`` whose JWT passed 2/3 lifetime.

    Isolates per-reader errors, ignores symlinks or invalid directory names, and re-signs when
    a reader's stored JWT public key no longer matches its NKey (F-06/SEC-07).
    """

    readers_root = layout.trust_dir / "readers"
    if not readers_root.is_dir() or readers_root.is_symlink():
        return []
    now_dt = datetime.now(timezone.utc) if now is None else now
    refresh_margin = timedelta(seconds=max(1.0, float(lifetime_seconds) / 3.0))
    refreshed: list[str] = []
    for entry in sorted(readers_root.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            continue
        key_path = entry / READER_NATS_KEY_FILENAME
        if key_path.is_symlink() or not key_path.is_file():
            continue
        reader_id = entry.name
        try:
            _validate_reader_id(reader_id, label="trust reader id")
            reader_key = load_trust_reader_nats_key(layout, reader_id)
        except (KeyFileError, OSError, ValueError) as exc:
            _LOGGER.warning(
                "Skipping trust reader with invalid id or unreadable key during credential refresh. "
                "event=trust_reader_refresh_skipped reader=%s error=%s",
                reader_id,
                exc,
            )
            continue
        needs_refresh = True
        cred_path = entry / READER_NATS_CREDENTIAL_FILENAME
        if cred_path.is_file() and not cred_path.is_symlink():
            try:
                current = load_trust_reader_nats_credential(layout, reader_id)
                if (
                    current.nats_public_key == reader_key.public_key
                    and current.expires_at - now_dt > refresh_margin
                ):
                    needs_refresh = False
            except KeyFileError:
                needs_refresh = True
        if needs_refresh:
            try:
                write_trust_reader_nats_credential(
                    layout,
                    account_signing_keys,
                    reader_id=reader_id,
                    lifetime_seconds=lifetime_seconds,
                    now=now_dt,
                )
                refreshed.append(reader_id)
            except (KeyFileError, OSError, ValueError) as exc:
                _LOGGER.warning(
                    "Could not refresh trust reader NATS credential; continuing with remaining readers. "
                    "event=trust_reader_refresh_failed reader=%s error=%s",
                    reader_id,
                    exc,
                )
    return refreshed


# -- External operator-mode account settings helper (Decision 89) ------------------------------------


def render_external_nats_account_settings(
    account_public_key: str,
    signing_public_key: str,
    *,
    partitions: int,
) -> str:
    """Render external operator-mode NATS server/account settings and partition mappings (Decision 89).

    Intended for operators running their own operator-mode NATS server: Universal Agents holds
    only the account signing key (no operator key) and prints the exact account claims,
    partition mappings, and server requirements to apply on the external server.
    """

    nkeys.account_public_key_bytes(account_public_key)
    nkeys.account_public_key_bytes(signing_public_key)
    check_partition_count(partitions)
    mappings = account_mappings(partitions)
    control_line = required_max_control_line()
    jwt_mappings = {
        source: [{"subject": target, "weight": 100}]
        for source, target in sorted(mappings.items())
    }
    conf_mapping_lines = "\n".join(
        f"  {mapping_line(source, target)}" for source, target in sorted(mappings.items())
    )
    nsc_commands = "\n".join(
        f'nsc add mapping --account <ACCOUNT_NAME> --from "{source}" --to "{target}"'
        for source, target in sorted(mappings.items())
    )
    return (
        "# External NATS operator-mode account settings for Universal Agents\n"
        f"# Installation account public key: {account_public_key}\n"
        f"# Account signing public key (add to account signing_keys): {signing_public_key}\n"
        f"# Partition count: {partitions}\n\n"
        "## 1. Server requirements (nats-server >= 2.15.1 in operator mode)\n"
        f"max_control_line: {control_line}\n"
        "jetstream {\n"
        '  sync_interval: "always"\n'
        "}\n\n"
        "## 2. Account signing key and JetStream limits\n"
        "- Register the account signing public key on the installation account:\n"
        f"    nsc edit account --name <ACCOUNT_NAME> --sk {signing_public_key}\n"
        "- Enable JetStream on the account with max_consumers >= 4096 (or unlimited -1),\n"
        "  max_streams unlimited (-1), and disk storage >= 3 GiB per team (2.125 GiB reserved\n"
        "  at default stream limits).\n\n"
        "## 3. Account subject mappings (nsc commands)\n"
        f"{nsc_commands}\n\n"
        "## 4. Account JWT mappings JSON (nats.mappings)\n"
        f"{json.dumps(jwt_mappings, indent=2, sort_keys=True)}\n\n"
        "## 5. Equivalent NATS mappings block\n"
        "mappings {\n"
        f"{conf_mapping_lines}\n"
        "}\n"
    )
