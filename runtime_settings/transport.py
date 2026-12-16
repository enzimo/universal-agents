"""Transport configuration and contracts."""

from __future__ import annotations
import logging
import os
from typing import Any, Final, Mapping, Optional
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator
from custom_messages.contracts.runtime_v1 import TRANSPORT_NATS
from default_values import (
    MAX_NATS_CREDENTIAL_LIFETIME_SECONDS,
    MAX_QUEUE_MESSAGE_BYTES,
    MAX_QUEUE_PARTITIONS,
    MIN_NATS_CREDENTIAL_LIFETIME_SECONDS,
    MIN_QUEUE_BYTES,
    QUEUE_MESSAGE_STORAGE_OVERHEAD_BYTES,
    QUEUE_SENDERS_AT_CAP,
    TRANSPORT_DEFAULTS,
)
from runtime_settings.values import MAX_INT64, whole_number

logger = logging.getLogger(__name__)

# How long the presence stream kept agents' heartbeats. The stream was removed in message
# contract step 7d (who is live comes from the team's signed agent records), so the setting
# is gone: the configuration upgrade steps drop it (instance_config.yaml 12 -> 13,
# config.yaml 10 -> 11), and the team transfer drops it from settings exported by versions
# 5 to 9, main's version 9 included (team_transfer.settings). This is the one name for that
# path.
RETIRED_PRESENCE_SETTING: Final = ("transport", "presence_max_age_seconds")


def drop_retired_presence_setting(config: dict[str, Any]) -> bool:
    """Upgrade step: remove the presence stream's retention from a configuration being upgraded.

    Removed whatever its value: nothing reads it any more. Callers pass a shallow copy of the
    file's mapping, so the ``transport`` section is copied before it is changed. Returns
    whether the setting was there.
    """

    section, key = RETIRED_PRESENCE_SETTING
    transport = config.get(section)
    if not isinstance(transport, dict) or key not in transport:
        return False
    config[section] = {name: value for name, value in transport.items() if name != key}
    logger.info("Removed a setting this version no longer has from the configuration being upgraded. "
                "event=config_retired_setting_removed setting=%s", ".".join(RETIRED_PRESENCE_SETTING))
    return True


def refuse_retired_presence_setting(config: Any) -> None:
    """Refuse a current-version configuration that names the retired setting.

    The upgrade step removes it from older files, so a current file holding it was edited
    by hand; it is refused by name, like other removed settings, rather than ignored.
    """

    section, key = RETIRED_PRESENCE_SETTING
    transport = config.get(section) if isinstance(config, dict) else None
    if isinstance(transport, dict) and key in transport:
        raise ValueError(
            f"{'.'.join(RETIRED_PRESENCE_SETTING)} has been removed: the presence stream it sized is gone. "
            "Remove the setting from the file."
        )


# Shared NATS user/password login and static .creds files were deleted in 0.10 (owner
# decisions 88 and 89): every installation runs in NATS operator mode with one short-lived
# user JWT per process.
REMOVED_NATS_AUTH_ENV_VARS: Final[tuple[str, ...]] = (
    "NATS_USER",
    "NATS_PASSWORD",
    "NATS_CREDENTIALS_FILE",
)
RETIRED_NATS_AUTH_SETTINGS: Final[tuple[tuple[str, str], ...]] = (
    ("transport", "nats_user"),
    ("transport", "nats_password"),
    ("transport", "credentials_file"),
)
_REMOVED_NATS_AUTH_GUIDANCE: Final = (
    "Shared NATS_USER/NATS_PASSWORD and static NATS_CREDENTIALS_FILE login were removed in 0.10: "
    "every process now logs in with its own short-lived user JWT in NATS operator mode. For the "
    "bundled NATS server, remove NATS_USER, NATS_PASSWORD, and NATS_CREDENTIALS_FILE (and their "
    "_FILE forms or transport.nats_user/transport.nats_password/transport.credentials_file fields) "
    "from team.env, Docker secrets, and config files—keys are managed automatically. For an external "
    "NATS server, configure operator mode with `assistant_cli nats external-account-setup --config "
    "<path> --account-public-key <A...>` (see the upgrading guide at /docs/upgrading/)."
)


_LOOPBACK_NATS_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})
NATS_TLS_CA_CERT_ENV: Final = "NATS_TLS_CA_CERT"
NATS_TLS_CLIENT_CERT_ENV: Final = "NATS_TLS_CLIENT_CERT"
NATS_TLS_CLIENT_KEY_ENV: Final = "NATS_TLS_CLIENT_KEY"
NATS_TLS_CHECK_HOSTNAME_ENV: Final = "NATS_TLS_CHECK_HOSTNAME"
TLS_SETTING_PATHS: Final[tuple[tuple[str, ...], ...]] = (
    ("transport", "tls", "ca_cert_path"),
    ("transport", "tls", "client_cert_path"),
    ("transport", "tls", "client_key_path"),
    ("transport", "tls", "check_hostname"),
)


def split_nats_servers(raw: object) -> list[str]:
    """Split a comma-separated NATS_SERVERS / NATS_URL value into stripped non-empty endpoints."""

    return [item.strip() for item in str(raw or "").split(",") if item.strip()]


def nats_endpoint_host(endpoint: str) -> str:
    """Return the hostname of a NATS endpoint without credentials, or ``<invalid>`` when unparseable."""

    candidate = str(endpoint or "").strip()
    if not candidate:
        return "<empty>"
    try:
        parsed = urlsplit(candidate if "://" in candidate else f"nats://{candidate}")
    except ValueError:
        return "<invalid>"
    return (parsed.hostname or "").strip() or "<invalid>"


def is_local_nats_endpoint(endpoint: str) -> bool:
    """Whether ``endpoint`` targets the loopback NATS host (127.0.0.1, localhost, or ::1)."""

    host = nats_endpoint_host(endpoint).lower()
    return host in _LOOPBACK_NATS_HOSTS


def validate_nats_endpoints_tls_policy(
    endpoints: Any,
    *,
    allow_loopback_plaintext: bool = True,
    setting_name: str | None = None,
) -> tuple[str, ...]:
    """Validate that every non-loopback NATS endpoint uses ``tls://`` and no list mixes plaintext with TLS.

    Returns a normalized tuple of endpoints. Never includes raw endpoint strings in error
    messages so embedded URL credentials (``user:password@``) can never leak into logs or
    refusal text. Loopback endpoints (``127.0.0.1``, ``localhost``, ``::1``) may use plaintext
    ``nats://`` when ``allow_loopback_plaintext`` is True, unless mixed in the same server list
    with ``tls://`` endpoints (``nats-py`` enforces TLS uniformly across every server in a
    client's pool).
    """

    normalized: list[str] = []
    has_tls = False
    has_plaintext = False
    where = f" in {setting_name}" if setting_name else ""
    for raw in endpoints:
        endpoint = str(raw or "").strip()
        if not endpoint:
            continue
        try:
            parsed = urlsplit(endpoint if "://" in endpoint else f"nats://{endpoint}")
        except ValueError:
            raise ValueError(
                f"Unreadable NATS address{where}: cannot parse URL. "
                "Provide a valid tls:// address for external NATS servers or a loopback nats:// address."
            ) from None
        scheme = (parsed.scheme or "nats").lower()
        host = nats_endpoint_host(endpoint)
        if host in {"<empty>", "<invalid>"}:
            raise ValueError(
                f"Unreadable NATS address{where}: missing or invalid hostname. "
                "Provide a valid tls:// address for external NATS servers or a loopback nats:// address."
            )
        local = host.lower() in _LOOPBACK_NATS_HOSTS
        if scheme == "tls":
            has_tls = True
            normalized.append(endpoint)
            continue
        if scheme == "nats" and local and allow_loopback_plaintext:
            has_plaintext = True
            normalized.append(endpoint)
            continue
        if scheme == "nats+tls":
            raise ValueError(
                f"Unsupported NATS scheme {scheme}://{host}{where}: "
                "nats-py does not accept nats+tls://; switch to tls:// "
                "(and set transport.tls.ca_cert_path or NATS_TLS_CA_CERT if using a private CA)."
            )
        if scheme == "nats":
            raise ValueError(
                f"Plaintext NATS endpoint ({scheme}:// host {host!r}){where} is refused for non-loopback connections: "
                "switch external NATS URLs to tls:// before starting "
                "(and set transport.tls.ca_cert_path or NATS_TLS_CA_CERT if using a private CA). "
                "Loopback endpoints (127.0.0.1, localhost, ::1) remain allowed on nats://."
            )
        raise ValueError(
            f"Unsupported NATS endpoint scheme ({scheme}:// host {host!r}){where}: "
            "use tls:// for external NATS servers (or nats:// for loopback 127.0.0.1, localhost, ::1)."
        )
    if has_tls and has_plaintext:
        raise ValueError(
            f"Mixed plaintext nats:// and tls:// NATS endpoints{where} are refused: "
            "nats-py applies TLS to every server in a connection pool. "
            "Use tls:// for every server in the list, or loopback nats:// only."
        )
    return tuple(normalized)


def reject_plaintext_remote_nats_env_vars(env: Mapping[str, str] | None = None) -> None:
    """Refuse startup when NATS_URL or NATS_SERVERS names a plaintext non-loopback endpoint or mixes TLS and plaintext."""

    source = os.environ if env is None else env
    raw_url = str(source.get("NATS_URL") or "").strip()
    if raw_url:
        validate_nats_endpoints_tls_policy((raw_url,), setting_name="NATS_URL")
    raw_servers = str(source.get("NATS_SERVERS") or "").strip()
    if raw_servers:
        validate_nats_endpoints_tls_policy(split_nats_servers(raw_servers), setting_name="NATS_SERVERS")


def reject_plaintext_remote_nats_config(config: Mapping[str, Any]) -> None:
    """Refuse startup when transport.nats_url or transport.nats_servers names a plaintext non-loopback endpoint."""

    transport = config.get("transport")
    if not isinstance(transport, Mapping):
        return
    raw_url = transport.get("nats_url")
    if isinstance(raw_url, str) and raw_url.strip():
        validate_nats_endpoints_tls_policy((raw_url.strip(),), setting_name="transport.nats_url")
    raw_servers = transport.get("nats_servers")
    if isinstance(raw_servers, (list, tuple)):
        endpoints = [entry.strip() for entry in raw_servers if isinstance(entry, str) and entry.strip()]
        if endpoints:
            validate_nats_endpoints_tls_policy(endpoints, setting_name="transport.nats_servers")


def transport_config_non_local_nats_signal(config: Mapping[str, Any]) -> tuple[str, str] | None:
    """Return ``(setting_name, host)`` when ``config['transport']`` points at a non-local NATS endpoint.

    Returns ``None`` when ``transport`` is absent/empty or every configured endpoint is loopback.
    Malformed ``transport``, ``nats_servers``, or ``nats_url`` types fail closed as non-local.
    """

    transport = config.get("transport")
    if transport is None:
        return None
    if not isinstance(transport, Mapping):
        return ("transport", "<invalid>")
    raw_servers = transport.get("nats_servers")
    if raw_servers is not None:
        if not isinstance(raw_servers, (list, tuple)):
            return ("transport.nats_servers", "<invalid>")
        for entry in raw_servers:
            if not isinstance(entry, str):
                return ("transport.nats_servers", "<invalid>")
            if entry.strip() and not is_local_nats_endpoint(entry):
                return ("transport.nats_servers", nats_endpoint_host(entry))
    raw_url = transport.get("nats_url")
    if raw_url is not None:
        if not isinstance(raw_url, str):
            return ("transport.nats_url", "<invalid>")
        if raw_url.strip() and not is_local_nats_endpoint(raw_url):
            return ("transport.nats_url", nats_endpoint_host(raw_url))
    return None


def present_removed_nats_auth_env_vars(env: Mapping[str, str] | None = None) -> list[str]:
    """Return every removed NATS_USER/NATS_PASSWORD variable (or its _FILE form) set in ``env``."""

    source = os.environ if env is None else env
    present: list[str] = []
    for base in REMOVED_NATS_AUTH_ENV_VARS:
        for key in (base, f"{base}_FILE"):
            if str(source.get(key) or "").strip():
                present.append(key)
    return present


def reject_removed_nats_auth_env_vars(
    env: Mapping[str, str] | None = None,
    *,
    reason: str | None = None,
) -> None:
    """Refuse to start while legacy NATS_USER or NATS_PASSWORD variables (or _FILE forms) are set."""

    present = present_removed_nats_auth_env_vars(env)
    if present:
        names = ", ".join(present)
        prefix = f"{reason} " if reason else ""
        raise ValueError(
            f"Removed shared NATS login variable(s) are set ({names}). {prefix}{_REMOVED_NATS_AUTH_GUIDANCE}"
        )


def drop_retired_nats_auth_settings(
    config: dict[str, Any],
    *,
    allow_non_empty: bool = False,
    reason: str | None = None,
    log_removed: bool = True,
) -> list[str]:
    """Upgrade step: drop retired transport.nats_user/nats_password/credentials_file.

    Older 0.9 files commonly carried ``transport.nats_user: null`` from config templates, which
    always drops cleanly. By default (``allow_non_empty=False``), non-empty shared login
    credentials stop the upgrade with operator instructions so external NATS servers migrate
    intentionally to operator mode (decision 89). When bundled/local NATS launchers explicitly
    pass ``allow_non_empty=True`` (and ``transport`` itself names no non-local NATS endpoint),
    non-empty retired fields from 0.9 configs are dropped automatically. Set ``log_removed=False``
    for read-only in-memory upgrades so ``event=config_retired_setting_removed`` is logged at
    INFO only when the upgraded file is actually written.
    """

    transport = config.get("transport")
    if not isinstance(transport, dict):
        return []
    present = [key for _section, key in RETIRED_NATS_AUTH_SETTINGS if key in transport]
    if not present:
        return []
    non_empty = [
        f"transport.{key}"
        for key in present
        if transport.get(key) is not None and str(transport.get(key)).strip() != ""
    ]
    non_local_signal = transport_config_non_local_nats_signal(config) if allow_non_empty else None
    if non_empty and (not allow_non_empty or non_local_signal is not None):
        explanation = reason
        if explanation is None and non_local_signal is not None:
            setting_name, host = non_local_signal
            explanation = (
                f"Treated as an external NATS server because {setting_name} points at {host}; "
                "if this instance uses the bundled NATS server, remove or clear that setting."
            )
        prefix = f"{explanation} " if explanation else ""
        raise ValueError(
            f"Removed shared NATS login setting(s) are configured ({', '.join(non_empty)}). "
            f"{prefix}{_REMOVED_NATS_AUTH_GUIDANCE}"
        )
    config["transport"] = {k: v for k, v in transport.items() if k not in present}
    log = logger.info if log_removed else logger.debug
    if non_empty:
        log(
            "Removed retired shared NATS login setting(s) during bundled NATS configuration upgrade. "
            "event=config_retired_setting_removed settings=%s",
            ",".join(f"transport.{key}" for key in present),
        )
    else:
        log(
            "Removed empty retired shared NATS login setting(s) during configuration upgrade. "
            "event=config_retired_setting_removed settings=%s",
            ",".join(f"transport.{key}" for key in present),
        )
    return [f"transport.{key}" for key in present]


def refuse_retired_nats_auth_settings(config: Any) -> None:
    """Refuse a current-version configuration that still names transport.nats_user or transport.nats_password."""

    transport = config.get("transport") if isinstance(config, dict) else None
    if not isinstance(transport, dict):
        return
    present = [f"transport.{key}" for _section, key in RETIRED_NATS_AUTH_SETTINGS if key in transport]
    if present:
        raise ValueError(
            f"Removed shared NATS login setting(s) are present ({', '.join(present)}). "
            f"{_REMOVED_NATS_AUTH_GUIDANCE}"
        )


# The installation's partition count is fixed when the installation is created: another
# count puts every queued message in another stream (contracts/messages/v1/README.md,
# "Partitions"). So it does not travel with a team (team_transfer.settings), and the
# installation authority refuses to start with a count other than the one its teams'
# streams were created with.
PARTITION_COUNT_SETTING: Final = ("transport", "queues", "partitions")
# Installation-wide NATS operator-mode user JWT lifetime (contracts/messages/v1/transport.yaml
# nats_account.credential_lifetime_setting; owner decision 100). Does not travel with a team
# because it governs the destination installation's NATS server and authority renewal policy.
CREDENTIAL_LIFETIME_SETTING: Final = ("transport", "nats", "credential_lifetime_seconds")
# The size warning ends three points below its level (assistant_gateway.storage_capacity
# RELEASE_POINTS), so a level of 3 or less could never end; below 10 it would also be
# raised by a handful of messages.
MIN_WARN_AT_PERCENT: Final = 10
MAX_WARN_AT_PERCENT: Final = 99
# JetStream's most copies of a stream (transport.replicas).
MAX_JETSTREAM_REPLICAS: Final = 5


def store_partition_count(config: dict[str, Any]) -> bool:
    """Write this release's partition count into a saved file that holds none; whether it wrote it.

    The instance configuration's upgrade step 14 -> 15. The count is fixed when an
    installation is created, but a file written before the setting existed holds none, so
    its instance would take whatever the code's default is at each start; a later release
    with another default would then ask for another count than its streams were created
    with, and the installation authority would refuse to start. The launcher's upgrade
    writes the upgraded mapping rather than saving through the model, so this step is what
    puts the count in an upgraded instance's file. A value of the wrong type is left for
    validation to refuse by name. The caller's mapping is not changed. Logs nothing: the
    upgrade also runs in memory at every read of an older file, so what an upgrade did is
    reported where the file is written, from its applied steps.
    """

    section, group, key = PARTITION_COUNT_SETTING
    transport = config.get(section)
    transport = {} if transport is None else transport  # an empty section reads as none
    queues = transport.get(group) if isinstance(transport, dict) else False
    queues = {} if queues is None else queues
    if not isinstance(queues, dict) or key in queues:
        return False
    count = TRANSPORT_DEFAULTS.queues_partitions.value
    config[section] = {**transport, group: {**queues, key: count}}
    return True


# Releases before 0.10 read ``transport.replicas`` as a pydantic ``int``, which also takes a
# whole float, a boolean and a numeric string ("0", "3"), and made every stream with
# ``int(replicas or 1)`` copies, so a saved 0 meant one copy. ``TransportSettings`` takes only a
# whole number from 1 to 5 now, so that every stream the installation authority creates has
# the count the settings name; the upgrade steps write the count an older file meant
# (instance configuration 14 -> 15, config.yaml 12 -> 13, and the team transfer's settings
# section from versions before 12; DI-1 of pull request 152's review).
REPLICAS_SETTING: Final = ("transport", "replicas")
_OLDER_RELEASES_INT: Final = TypeAdapter(int)


def upgraded_replicas(value: Any) -> Optional[int]:
    """The whole number to write for a ``transport.replicas`` an older release saved, or None to leave it as it is.

    None for a whole number other than 0, which needs no change, and for a value older releases
    refused or one whose count is outside 1 to 5: validation refuses those by name.
    """

    try:
        count = _OLDER_RELEASES_INT.validate_python(value) or 1
    except ValidationError:
        return None
    if (type(value) is int and value == count) or not 1 <= count <= MAX_JETSTREAM_REPLICAS:
        return None
    return count


def write_upgraded_replicas(config: dict[str, Any]) -> Optional[tuple[Any, int]]:
    """Upgrade step: write a saved replica count as the whole number older releases read; ``(saved, written)`` if it did.

    Callers pass a shallow copy of the file's mapping; the ``transport`` section is copied
    before it is changed. Logs nothing, like ``store_partition_count``: the callers name the
    change in the upgrade's steps.
    """

    section, key = REPLICAS_SETTING
    transport = config.get(section)
    if not isinstance(transport, dict) or key not in transport:
        return None
    written = upgraded_replicas(transport[key])
    if written is None:
        return None
    config[section] = {**transport, key: written}
    return transport[key], written


def replicas_step(written: Optional[tuple[Any, int]]) -> str:
    """The upgrade step's words for ``write_upgraded_replicas``'s result: nothing when it wrote nothing."""

    return f"; {'.'.join(REPLICAS_SETTING)} {written[0]!r} set to {written[1]}" if written else ""


def least_partition_bytes(per_subject_cap: int) -> int:
    """The smallest partition byte limit at which ``per_subject_cap`` still keeps room for control messages.

    The cap protects control messages only while a partition stream has room left once the
    senders reach it: ``QUEUE_SENDERS_AT_CAP`` senders' waiting messages for one agent at the
    cap, each a full-size message plus ``QUEUE_MESSAGE_STORAGE_OVERHEAD_BYTES`` of JetStream
    per-message storage overhead (EA-1), plus one more sender's, so that agent's and its
    neighbours' control messages still fit. A team can have more senders than that (one per
    gateway, worker host and edge adapter, beside the lead host, team services and
    scheduler); with more of them at the cap at once, the room depends on their messages
    being smaller than the largest size (contract README, "Stream sizes").
    """

    per_message_bytes = MAX_QUEUE_MESSAGE_BYTES + QUEUE_MESSAGE_STORAGE_OVERHEAD_BYTES
    return (QUEUE_SENDERS_AT_CAP + 1) * per_subject_cap * per_message_bytes


def most_per_subject_cap(partition_bytes: int) -> int:
    """The largest per-subject cap a partition byte limit leaves room for (``least_partition_bytes``)."""

    return partition_bytes // least_partition_bytes(1)


class QueueByteLimits(BaseModel):
    """``transport.queues.max_bytes``: one byte limit per size kind of the contract's streams.

    The field names are the contract's size kinds (``transport.yaml`` ``queues.size_kinds``).
    Per-team limits apply to each stream of that kind, each team's apart: every one of a team's
    partition streams has the ``partition`` limit; ``blobs`` bounds the installation-wide
    ``OBJ_UA1_BLOBS`` object store stream. NATS sets the whole limit aside from its storage
    when it creates each stream, so these are also what the installation reserves.
    """

    model_config = ConfigDict(extra="forbid")

    partition: int = TRANSPORT_DEFAULTS.queues_max_bytes_partition.value
    pool: int = TRANSPORT_DEFAULTS.queues_max_bytes_pool.value
    edge: int = TRANSPORT_DEFAULTS.queues_max_bytes_edge.value
    team_services: int = TRANSPORT_DEFAULTS.queues_max_bytes_team_services.value
    dead_letter: int = TRANSPORT_DEFAULTS.queues_max_bytes_dead_letter.value
    blobs: int = TRANSPORT_DEFAULTS.queues_max_bytes_blobs.value

    @field_validator("partition", "pool", "edge", "team_services", "dead_letter", "blobs", mode="before")
    @classmethod
    def _at_least_one_frame(cls, value: Any, info: Any) -> int:
        return whole_number(
            value, name=f"transport.queues.max_bytes.{info.field_name}", least=MIN_QUEUE_BYTES, most=MAX_INT64
        )


class QueueSettings(BaseModel):
    """``transport.queues``: the protocol 1 work and dead-letter streams of every team.

    The installation authority creates the streams with these limits at every start and the
    gateway warns administrators when one fills (contracts/messages/v1/README.md, "Stream
    sizes"). ``partitions`` is fixed when the installation is created
    (``PARTITION_COUNT_SETTING``). ``max_messages_per_subject`` caps one sender's waiting
    messages for one agent's inbox or control queue in a partition stream, so one agent's
    backlog leaves room for its own and its neighbours' control messages.
    """

    model_config = ConfigDict(extra="forbid")

    max_bytes: QueueByteLimits = Field(default_factory=QueueByteLimits)
    warn_at_percent: int = TRANSPORT_DEFAULTS.queues_warn_at_percent.value
    partitions: int = TRANSPORT_DEFAULTS.queues_partitions.value
    max_messages_per_subject: int = TRANSPORT_DEFAULTS.queues_max_messages_per_subject.value

    @field_validator("warn_at_percent", mode="before")
    @classmethod
    def _warn_level(cls, value: Any) -> int:
        return whole_number(
            value, name="transport.queues.warn_at_percent", least=MIN_WARN_AT_PERCENT, most=MAX_WARN_AT_PERCENT
        )

    @field_validator("partitions", mode="before")
    @classmethod
    def _partition_count(cls, value: Any) -> int:
        return whole_number(value, name="transport.queues.partitions", least=1, most=MAX_QUEUE_PARTITIONS)

    @field_validator("max_messages_per_subject", mode="before")
    @classmethod
    def _per_subject_cap(cls, value: Any) -> int:
        return whole_number(value, name="transport.queues.max_messages_per_subject", least=1, most=MAX_INT64)

    @model_validator(mode="after")
    def _cap_leaves_room_for_control_messages(self) -> "QueueSettings":
        """Refuse a partition limit and per-subject cap that together bring back FA-3's lockout.

        Lowering ``max_bytes.partition`` alone (as the storage refusal suggests) or raising the
        cap alone can let one agent's backlog fill its partition stream before the senders
        reach the cap; then that agent's and its neighbours' control messages are refused.
        """

        cap, partition = self.max_messages_per_subject, self.max_bytes.partition
        least = least_partition_bytes(cap)
        if partition >= least:
            return self
        most = most_per_subject_cap(partition)
        lower_cap = f", or lower transport.queues.max_messages_per_subject to {most} or less" if most else ""
        raise ValueError(
            f"transport.queues.max_bytes.partition ({partition:,} bytes) is too small for "
            f"transport.queues.max_messages_per_subject ({cap}). A partition stream must hold "
            f"{QUEUE_SENDERS_AT_CAP + 1} senders' waiting messages for one agent at that cap, at up to "
            f"{MAX_QUEUE_MESSAGE_BYTES:,} bytes plus {QUEUE_MESSAGE_STORAGE_OVERHEAD_BYTES} bytes of storage overhead each ({least:,} bytes), so that {QUEUE_SENDERS_AT_CAP} senders' "
            f"backlog for one agent still leaves room for control messages. Raise transport.queues.max_bytes.partition to {least:,} or more{lower_cap}."
        )


class NatsAccountSettings(BaseModel):
    """``transport.nats``: NATS operator-mode account and user credential settings.

    Every issued NATS user JWT—host credentials and bootstrap users alike—expires after
    ``credential_lifetime_seconds`` (ending no later than the host's certificate). Hosts renew
    before expiry; on external servers without operator-mode revocation, handovers and retired
    hosts wait out this lifetime plus ``clock_skew_seconds``.
    """

    model_config = ConfigDict(extra="forbid")

    credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value

    @field_validator("credential_lifetime_seconds", mode="before")
    @classmethod
    def _credential_lifetime(cls, value: Any) -> int:
        return whole_number(
            value,
            name="transport.nats.credential_lifetime_seconds",
            least=MIN_NATS_CREDENTIAL_LIFETIME_SECONDS,
            most=MAX_NATS_CREDENTIAL_LIFETIME_SECONDS,
        )


class NatsTlsSettings(BaseModel):
    """``transport.tls``: TLS certificate settings for ``tls://`` NATS endpoints.

    When connecting to an external NATS server with a private CA certificate, set
    ``ca_cert_path`` (or ``NATS_TLS_CA_CERT``) to the PEM CA bundle. Set both
    ``client_cert_path`` and ``client_key_path`` for mTLS. When every configured
    endpoint is loopback ``nats://``, these settings are ignored so local loopback
    connections do not force TLS.
    """

    model_config = ConfigDict(extra="forbid")

    ca_cert_path: Optional[str] = None
    client_cert_path: Optional[str] = None
    client_key_path: Optional[str] = None
    check_hostname: bool = True

    @field_validator("ca_cert_path", "client_cert_path", "client_key_path", mode="before")
    @classmethod
    def _normalize_optional_path(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @model_validator(mode="after")
    def _validate_client_cert_pair(self) -> "NatsTlsSettings":
        if (self.client_cert_path is None) != (self.client_key_path is None):
            raise ValueError(
                "Both transport.tls.client_cert_path and transport.tls.client_key_path must be set together for mTLS."
            )
        return self


class TransportSettings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    type: str = TRANSPORT_DEFAULTS.type.value
    nats_url: str = TRANSPORT_DEFAULTS.nats_url.value
    nats_servers: list[str] = Field(
        default_factory=lambda: list(TRANSPORT_DEFAULTS.nats_servers.value)
    )
    nats_name: Optional[str] = TRANSPORT_DEFAULTS.nats_name.value
    jetstream_enabled: bool = TRANSPORT_DEFAULTS.jetstream_enabled.value
    subject_prefix: str = TRANSPORT_DEFAULTS.subject_prefix.value
    storage: str = TRANSPORT_DEFAULTS.storage.value
    replicas: int = TRANSPORT_DEFAULTS.replicas.value
    ack_wait_seconds: float = TRANSPORT_DEFAULTS.ack_wait_seconds.value
    max_deliver: int = TRANSPORT_DEFAULTS.max_deliver.value
    duplicate_window_seconds: float = TRANSPORT_DEFAULTS.duplicate_window_seconds.value
    work_max_age_seconds: Optional[float] = (
        TRANSPORT_DEFAULTS.work_max_age_seconds.value
    )
    process_consumer_inactive_threshold_seconds: float = Field(
        default=TRANSPORT_DEFAULTS.process_consumer_inactive_threshold_seconds.value,
        gt=0,
    )
    nats: NatsAccountSettings = Field(default_factory=NatsAccountSettings)
    tls: NatsTlsSettings = Field(default_factory=NatsTlsSettings)
    queues: QueueSettings = Field(default_factory=QueueSettings)

    @field_validator("replicas", mode="before")
    @classmethod
    def _replica_count(cls, value: Any) -> int:
        """JetStream keeps 1 to 5 copies of a stream. 0 is refused rather than read as 1, so every
        stream the installation authority creates has the count the settings name."""

        return whole_number(value, name="transport.replicas", least=1, most=MAX_JETSTREAM_REPLICAS)

    @field_validator("type")
    @classmethod
    def _validate_type(cls, value: str) -> str:
        normalized = str(value or TRANSPORT_DEFAULTS.type.value).strip().lower()
        if normalized != TRANSPORT_NATS:
            raise ValueError("NATS/JetStream is the only supported transport.")
        return TRANSPORT_DEFAULTS.type.value

    @model_validator(mode="after")
    def _validate_remote_tls_policy(self) -> "TransportSettings":
        if self.nats_url and self.nats_url.strip():
            validate_nats_endpoints_tls_policy((self.nats_url.strip(),), setting_name="transport.nats_url")
        if self.nats_servers:
            validate_nats_endpoints_tls_policy(self.nats_servers, setting_name="transport.nats_servers")
        return self
