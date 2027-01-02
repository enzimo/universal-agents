"""The ``operator_secrets`` section: secrets the operator supplied, encrypted in the file.

What travels (owner's decision 2026-10-05: credentials move with the team):

- every secret variable in ``docker/secret_env_vars.yaml`` the operator
  supplied, from ``team.env`` or the environment (chat channel tokens, model
  key overrides, password-manager and cloud settings). Internally generated
  values (``internal_credentials.INTERNAL_ENV_KEYS``: the broker token,
  database credentials, collector tokens) and removed shared NATS logins
  (``NATS_USER``, ``NATS_PASSWORD``) are never carried: every 0.10 instance runs
  NATS in operator mode with per-process user JWTs, and external servers are
  configured via ``assistant_cli nats external-account-setup``.
- the model-provider sign-in files ``auth/openai_codex_auth.json`` and
  ``auth/xai_oauth_auth.json``. Their refresh tokens rotate, so the old
  instance must stop right after the export (the export says so).

The records are encrypted with the transfer passphrase and decrypted only by
the import. They go into the new ``team.env`` (``launch.secrets_source:
env_file``) or, when the new instance takes its secrets from the environment,
are listed by name so the operator sets them there. Values never appear in
reports, logs or messages; only names do.

Who handles the values: the operator's own command, which already holds the
instance's root secrets on the host. The broker's credentials (stored
sign-ins, model keys, credential catalog) are a separate section that only
the running broker decrypts.
"""

from __future__ import annotations

import logging
import os
import secrets
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Mapping

from pydantic import BaseModel, Field

from ua_kernel.transfer.errors import TransferError
from ua_kernel.transfer.format import TransferModel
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

_FILE_SUFFIX = "_FILE"
# The guide section every NATS line of the export and the import ends with; it
# holds the details the lines leave out (user_docs_source/team-transfer.md).
EXTERNAL_NATS_DOCS = "/docs/team-transfer/#an-external-nats-server"
_SEE_THE_GUIDE = f'See "An external NATS server" in the team transfer guide ({EXTERNAL_NATS_DOCS}).'
# Where the import reads the new instance's NATS decision when it takes secrets from the environment.
IMPORT_ENVIRONMENT = "the environment this import runs in"


class SecretKind(StrEnum):
    ENVIRONMENT = "environment"
    AUTH_FILE = "auth_file"


class OperatorSecretV1(TransferModel):
    kind: SecretKind
    # The variable name, or the sign-in file's name under auth/.
    name: str = Field(min_length=1, max_length=200)
    value: str = Field(repr=False)


def _generated_names(
    config: Any = None, environment: Mapping[str, str] | None = None
) -> frozenset[str]:
    from internal_credentials import INTERNAL_ENV_KEYS
    from ua_kernel.removed_env_vars import REMOVED_SIGNING_KEY_ENV_VARS
    from ua_kernel.removed_env_vars import REMOVED_NATS_AUTH_ENV_VARS

    del config, environment
    return frozenset(set(INTERNAL_ENV_KEYS) | set(REMOVED_SIGNING_KEY_ENV_VARS) | set(REMOVED_NATS_AUTH_ENV_VARS))


def _process_environment() -> dict[str, str]:
    """This command's process environment, without empty values.

    The export reads it as the old instance's environment, and the import's
    plan as the new instance's, only when that instance takes its secrets
    from the environment: the command then runs where the instance runs (for
    example inside its container, or onboarding's Import inside the new one).
    Otherwise it may hold the operator's own variables, which the instance
    never used.
    """

    return {key: value for key, value in os.environ.items() if value}


def _environment(source: ExportSource) -> dict[str, str]:
    """Where the running instance takes its secrets from (``launch.secrets_source``).

    With ``env_file`` only its ``team.env`` is read: the command's own
    environment may hold the operator's personal variables, which the
    instance never used. With ``environment`` the process environment is the
    instance's (run the export inside its container).
    """

    from internal_credentials import parse_env_file

    if source.config.launch.secrets_from_environment:
        return _process_environment()
    env_path = Path(source.config.launch.env_file_path or source.layout.team_env_path)
    return parse_env_file(env_path) if env_path.is_file() else {}


def _saved_config(source: ExportSource) -> Any:
    """The instance's saved settings (``instance_config.yaml``), with no environment applied.

    Whether the instance targets a local or external NATS server is decided from
    these settings plus the instance's environment (``_environment``):
    ``uses_local_nats_endpoint`` reads ``NATS_SERVERS`` and ``NATS_URL`` ahead of
    the saved addresses.
    """

    from runtime_settings.instance_config import GatewayInstanceConfig

    return GatewayInstanceConfig.load_saved(source.layout.instance_config_path)


def _nats_notices(
    source: ExportSource,
    config: Any,
    environment: Mapping[str, str],
    values: Mapping[str, str],
) -> list[str]:
    """At most two fixed lines about NATS, each pointing to the guide; names only, as an address may hold a login."""

    from runtime_settings.instance_secrets import NATS_DECISION_ENV_NAMES, uses_local_nats_endpoint
    from ua_kernel.nats_service_config import LOCAL_NATS_ENABLED_ENV

    del values
    instance_local = uses_local_nats_endpoint(config, environment)
    side = "local" if instance_local else "external"
    lines = []
    if unused := _unused_command_nats(source, config, environment, instance_local):
        lines.append(
            f"NATS: with the environment this export ran in (the instance's own, under /upgrade) laid over team.env, "
            f"the instance would use {', '.join(unused)}, which this export did not use. The export decided from "
            f"instance_config.yaml and team.env that the NATS server is {side}. {_SEE_THE_GUIDE}"
        )
    if not instance_local:
        needed = [f"{LOCAL_NATS_ENABLED_ENV}=false", *(name for name in NATS_DECISION_ENV_NAMES if environment.get(name))]
        lines.append(
            f"NATS: the server is external (operator mode). Configure the new instance's external NATS account signing key "
            f"with `assistant_cli nats external-account-setup` and set these before starting; they do not travel: "
            f"{', '.join(needed)}. {_SEE_THE_GUIDE}"
        )
    return lines


def _unused_command_nats(
    source: ExportSource,
    config: Any,
    environment: Mapping[str, str],
    instance_local: bool,
) -> list[str]:
    from runtime_settings.instance_secrets import NATS_DECISION_ENV_NAMES, uses_local_nats_endpoint

    if source.config.launch.secrets_from_environment:
        return []
    overlay = {**environment, **{name: os.environ[name] for name in NATS_DECISION_ENV_NAMES if name in os.environ}}
    names = [name for name in NATS_DECISION_ENV_NAMES if overlay.get(name, "") != environment.get(name, "")]
    event = "team_transfer_nats_environment_differs"
    try:
        decides_otherwise = uses_local_nats_endpoint(config, overlay) != instance_local
    except ValueError:
        decides_otherwise, event = True, "team_transfer_nats_environment_unreadable"
    if not decides_otherwise and (instance_local or not names):
        return []
    logger.warning(
        "The export did not use NATS variables the instance would use with this command's environment; the "
        "instance's own settings decided. event=%s team_id=%s instance_name=%s decided_by=instance_settings "
        "command_names=%s instance_nats=%s",
        event, source.team_id, source.instance_name, ",".join(names), "local" if instance_local else "external",
    )
    return names


def _operator_values(
    environment: Mapping[str, str], config: Any = None
) -> dict[str, str]:
    from env_secrets import get_env_with_file_fallback, load_listed_variables

    generated = _generated_names(config, environment)
    names = [
        name
        for listed in load_listed_variables()
        for name in _names_of(listed, environment)
    ]
    if config is not None:
        from runtime_settings.secret_names import configured_secret_names

        names.extend(configured_secret_names(config))
    values = {
        name: get_env_with_file_fallback(name, env=environment)
        for name in names
        if name not in generated
    }
    return {name: value for name, value in values.items() if value}


def _names_of(listed: Any, environment: Mapping[str, str]) -> list[str]:
    """The variable names one list entry covers; a prefix entry covers every such name present."""

    if not listed.is_prefix:
        return [listed.name]
    prefix = listed.name[:-1]
    return [
        key
        for key in environment
        if key.startswith(prefix) and not key.endswith(_FILE_SUFFIX)
    ]


def _auth_files(layout: Any) -> list[Any]:
    return [layout.openai_codex_auth_path, layout.xai_oauth_auth_path]


class OperatorSecretsSection:
    name: ClassVar[str] = "operator_secrets"
    schema_version: ClassVar[int] = 2
    encrypted: ClassVar[bool] = True
    after_start: ClassVar[bool] = False
    record_model: ClassVar[type[BaseModel]] = OperatorSecretV1

    def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
        from team_transfer.sections import encrypt_section
        from team_transfer.settings import _relative_to_root

        environment = _environment(source)
        config = _saved_config(source)
        values = _operator_values(environment, config)
        secrets = [
            OperatorSecretV1(
                kind=SecretKind.ENVIRONMENT,
                name=name,
                value=(
                    _relative_to_root(value, str(source.layout.root))
                    if _is_path_variable(name)
                    else value
                ),
            )
            for name, value in sorted(values.items())
        ]
        for path in _auth_files(source.layout):
            if path.is_file() and not path.is_symlink():
                secrets.append(
                    OperatorSecretV1(
                        kind=SecretKind.AUTH_FILE,
                        name=path.name,
                        value=path.read_text(encoding="utf-8"),
                    )
                )
        records = [secret.model_dump(mode="json") for secret in secrets]
        return SectionExport(
            records=records,
            ciphertext=encrypt_section(
                self.name, self.schema_version, records, files.keys
            ),
            notices=_nats_notices(source, config, environment, values),
        )

    def plan(
        self, records: SectionRecords, context: ImportContext
    ) -> list[PlannedRecord]:
        from internal_credentials import is_valid_env_key
        from runtime_settings.instance_config import GatewayInstanceConfig

        secrets = [OperatorSecretV1.model_validate(record) for record in records]
        environment_mode = False
        config = context.scratch.get("settings.config")
        if isinstance(config, GatewayInstanceConfig):
            environment_mode = bool(config.launch.secrets_from_environment)
        auth_names = {path.name for path in _auth_files(context.layout)}
        existing = _target_env(context)
        # Where the new instance's NATS decision is read; the refusal and the error name it.
        where = IMPORT_ENVIRONMENT if environment_mode else str(_target_env_path(context))
        generated = _new_instance_generated(config, environment_mode, existing, where)
        planned = []
        for secret in secrets:
            key = f"{secret.kind.value}/{secret.name}"
            if secret.kind is SecretKind.AUTH_FILE and secret.name not in auth_names:
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.REFUSED,
                        "this version has no such sign-in file",
                    )
                )
            elif (
                secret.kind is SecretKind.ENVIRONMENT
                and not is_valid_env_key(secret.name)
            ):
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.REFUSED,
                        "this is not a valid environment variable name",
                    )
                )
            elif secret.kind is SecretKind.ENVIRONMENT and any(
                ch in secret.value for ch in ("\n", "\r", "\x00")
            ):
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.REFUSED,
                        "the secret value contains a line break or NUL byte and cannot be written to team.env",
                    )
                )
            elif (
                secret.kind is SecretKind.AUTH_FILE
                and (context.layout.auth_dir / secret.name).exists()
            ):
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.ATTENTION,
                        "a sign-in already exists in the new instance; it is kept",
                    )
                )
            elif secret.kind is SecretKind.ENVIRONMENT and secret.name in generated:
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.REFUSED,
                        _generated_reason(secret.name, where),
                    )
                )
            elif secret.kind is SecretKind.ENVIRONMENT and existing.get(secret.name):
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.ATTENTION,
                        "the new team.env already has a value; it is kept",
                    )
                )
            elif secret.kind is SecretKind.ENVIRONMENT and environment_mode:
                planned.append(
                    PlannedRecord(
                        self.name,
                        key,
                        RecordOutcome.ATTENTION,
                        "this instance takes secrets from the environment: set it there or as a Docker secret",
                    )
                )
            else:
                planned.append(PlannedRecord(self.name, key, RecordOutcome.IMPORT))
        return planned

    def apply(
        self, records: SectionRecords, plan: list[PlannedRecord], context: ImportContext
    ) -> None:
        from internal_credentials import merge_env_file
        from team_transfer.settings import _under_root

        to_write = {
            record.key for record in plan if record.outcome is RecordOutcome.IMPORT
        }
        env_values: dict[str, str] = {}
        auth_by_name = {path.name: path for path in _auth_files(context.layout)}
        for raw in records:
            secret = OperatorSecretV1.model_validate(raw)
            if f"{secret.kind.value}/{secret.name}" not in to_write:
                continue
            if secret.kind is SecretKind.ENVIRONMENT:
                env_values[secret.name] = (
                    _under_root(secret.value, str(context.layout.root))
                    if _is_path_variable(secret.name)
                    else secret.value
                )
            else:
                _write_private(auth_by_name[secret.name], secret.value)
        if env_values:
            config = context.scratch["settings.config"]
            merge_env_file(
                Path(config.launch.env_file_path or context.layout.team_env_path),
                env_values,
                rotate=False,
            )
        logger.warning(
            "Operator secrets imported. event=team_transfer_operator_secrets_imported names=%s",
            ",".join(
                sorted(
                    record.key
                    for record in plan
                    if record.outcome is RecordOutcome.IMPORT
                )
            ),
        )


def _target_env_path(context: ImportContext) -> Path:
    """The new instance's env file: ``launch.env_file_path`` as planned, or its ``team.env``."""

    config = context.scratch.get("settings.config")
    return Path(
        getattr(getattr(config, "launch", None), "env_file_path", None)
        or context.layout.team_env_path
    )


def _target_env(context: ImportContext) -> dict[str, str]:
    """Values the operator already put in the new instance's team.env (they win over imported ones)."""

    from internal_credentials import parse_env_file

    path = _target_env_path(context)
    return parse_env_file(path) if path.is_file() else {}


def _new_instance_generated(
    config: Any, environment_mode: bool, env_file_values: Mapping[str, str], where: str
) -> frozenset[str]:
    """The values the new instance generates or refuses, while validating its NATS address."""

    from runtime_settings.instance_secrets import uses_local_nats_endpoint

    if config is not None:
        environment = _process_environment() if environment_mode else env_file_values
        unreadable: list[str] = []
        try:
            uses_local_nats_endpoint(config, environment)
        except ValueError:
            unreadable = _unreadable_nats_names(config, environment)
            if not unreadable:
                raise
        if unreadable:
            logger.warning(
                "The new instance's NATS address could not be read; the import stops. "
                "event=team_transfer_import_nats_address_unreadable team_id=%s names=%s secrets_source=%s",
                config.gateway.team_id,
                ",".join(unreadable),
                "environment" if environment_mode else "env_file",
            )
            raise TransferError(
                f"The import cannot tell whether the new instance's NATS server is external, because it could not read these "
                f"variables in {where}: {', '.join(unreadable)}. Correct or unset them, then validate again. {_SEE_THE_GUIDE}"
            )
    return _generated_names(config)


def _unreadable_nats_names(config: Any, environment: Mapping[str, str]) -> list[str]:
    """The NATS variables set in ``environment`` that the decision cannot read, each tried alone through it."""

    from runtime_settings.instance_secrets import NATS_DECISION_ENV_NAMES, uses_local_nats_endpoint

    unreadable = []
    for name in NATS_DECISION_ENV_NAMES:
        try:
            if environment.get(name):
                uses_local_nats_endpoint(config, {name: environment[name]})
        except ValueError:
            unreadable.append(name)
    return unreadable


def _generated_reason(name: str, where: str) -> str:
    """Why the import refuses a carried value the new instance generates or removed."""

    from ua_kernel.removed_env_vars import REMOVED_NATS_AUTH_ENV_VARS

    del where
    if name not in REMOVED_NATS_AUTH_ENV_VARS:
        return "the new instance generates its own"
    return (
        "shared NATS_USER/NATS_PASSWORD login was removed in 0.10 (replaced by NATS operator mode). "
        f"Unselect this record; for an external NATS server, run `assistant_cli nats external-account-setup`. {_SEE_THE_GUIDE}"
    )


def _is_path_variable(name: str) -> bool:
    return name.endswith(("_DIR", "_PATH", "_DATABASE", "_FILE"))


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    descriptor = os.open(
        tmp_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    try:
        try:
            os.fchmod(descriptor, 0o600)
            payload = text.encode("utf-8")
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(descriptor, view[written:])
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# Operator secrets are names and values that name no team.
TEAM_ID_RENAMES[OperatorSecretsSection.name] = holds_no_team_id

__all__ = ["OperatorSecretV1", "OperatorSecretsSection", "SecretKind"]
