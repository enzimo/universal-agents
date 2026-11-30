"""Carry the broker's stored credentials to a new instance (team transfer).

The team transfer (``team_transfer``) moves a team's configuration to a fresh
instance of a newer version. The owner decided on 2026-10-05 that credentials
move with it, the team's and each person's. Only the broker handles secret
values, so this module runs inside the broker: the operator's command calls
the broker's transfer routes (operator caller only, ``access_control.caller_tokens``)
with the encryption key derived from the transfer passphrase, and the broker
returns or accepts ciphertext. The command never holds a value.

What travels, for the team and for each person the export names:

- stored sign-ins and app settings (``credential_state_store.STATE_KEY_PATHS``)
  under stable names, so a later rename of the internal keys does not change
  the transfer format;
- model provider keys by endpoint address (``model_keys.ModelKeyStore``). They
  are stored again without a new live test: they were tested when first saved
  (owner's decision 2026-10-05, the same exception as onboarding);
- credential catalog entries. Secret fields stored inside this instance
  (Sealbox) carry their values and are stored again through the catalog's
  Sealbox writer; the complete catalog row keeps its original metadata and
  saves the new references in one commit. Fields kept in an external
  password manager carry only their references, which stay valid because the
  manager sessions travel too;
- password-manager session files in the owner's private folder (Bitwarden,
  1Password, Vault, KeePass);
- the team's approved credential form variants
  (``credential_template_overrides.yaml``, ``credential_templates``), which the
  broker owns and reads from the path its own settings give.

Every outcome names records only; values never appear in results or logs.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Literal

from pydantic import BaseModel, ConfigDict, Field

from access_control import safe_open

if TYPE_CHECKING:
    from team_transfer.team_ids import TeamIds

logger = logging.getLogger(__name__)

TEAM_OWNER = "team"
PERSON_OWNER = "person"
EXPIRED_BEFORE_IMPORT_REASON = "expired before import"
EXPIRED_BEFORE_IMPORT_LINK_RETRY_REASON = (
    "expired before import; its account link could not be removed yet (the next start retries automatically)"
)
DROPPED_CLEANUP_RETRY_REASON = (
    "stored credential, but older Sealbox record(s) could not be deleted yet "
    "(retry import or wait for janitor cleanup)"
)
# Sources whose values live inside this instance; others are external stores.
_INTERNAL_SOURCES = frozenset({"sealbox"})
# Password-manager sessions in an owner's private folder (credential_state.credential_owner_environment).
OWNER_FILE_FOLDERS = ("bitwarden", "onepassword", "vault", "keepass")
# Stable transfer names of the stored sign-ins and app settings. Model keys are
# carried as typed records instead (ModelKeyStore).
STATE_TRANSFER_NAMES: dict[str, str] = {
    "xurl.sessions_json": "x.cli_sessions",
    "x.sign_in_json": "x.sign_in",
    "x.oauth_client_json": "x.team_app",
    "github.token": "github.sign_in",
    "gog.token_json": "google.sign_in",
    "gog.oauth_client_credentials_json": "google.oauth_client",
}
_MODEL_KEYS_STATE = "model.endpoint_keys_json"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CredentialImportRefused(RuntimeError):
    """A destination conflict that must not be retried as a store outage."""


class CredentialOwnerV1(_Model):
    kind: Literal["team", "person"]
    owner_id: str = Field(min_length=1, max_length=240)

    @property
    def label(self) -> str:
        return TEAM_OWNER if self.kind == TEAM_OWNER else f"person:{self.owner_id}"


class StoredValueV1(_Model):
    kind: Literal["stored_value"] = "stored_value"
    owner: CredentialOwnerV1
    name: str = Field(min_length=1, max_length=120)
    value: str = Field(repr=False)


class ModelKeyV1(_Model):
    kind: Literal["model_key"] = "model_key"
    owner: CredentialOwnerV1
    entry: dict[str, Any] = Field(repr=False)


class CatalogEntryV1(_Model):
    kind: Literal["catalog_entry"] = "catalog_entry"
    owner: CredentialOwnerV1
    credential_key: str = Field(min_length=1, max_length=200)
    credential: dict[str, Any]
    secret_values: dict[str, str] = Field(default_factory=dict, repr=False)


class ExpiredCatalogEntryV1(_Model):
    """A temporary catalog entry that had already expired at export time (key and expiry only, no values)."""

    kind: Literal["expired_catalog_entry"] = "expired_catalog_entry"
    owner: CredentialOwnerV1
    credential_key: str = Field(min_length=1, max_length=200)
    expires_at: str = Field(min_length=1, max_length=64)


class OwnerFileV1(_Model):
    kind: Literal["owner_file"] = "owner_file"
    owner: CredentialOwnerV1
    path: str = Field(min_length=1, max_length=500)
    content_b64: str = Field(repr=False)


class TemplateOverridesV1(_Model):
    kind: Literal["template_overrides"] = "template_overrides"
    owner: CredentialOwnerV1
    content: str


_RECORD_MODELS: dict[str, type[_Model]] = {
    "template_overrides": TemplateOverridesV1,
    "stored_value": StoredValueV1,
    "model_key": ModelKeyV1,
    "catalog_entry": CatalogEntryV1,
    "expired_catalog_entry": ExpiredCatalogEntryV1,
    "owner_file": OwnerFileV1,
}


class BrokerCredentialsDocumentV1(_Model):
    """The plaintext shape of the ``broker_credentials`` transfer section (for its tracked schema)."""

    records: list[
        StoredValueV1
        | ModelKeyV1
        | CatalogEntryV1
        | ExpiredCatalogEntryV1
        | OwnerFileV1
        | TemplateOverridesV1
    ] = Field(default_factory=list)


class CredentialOutcomeV1(_Model):
    """What happened to one record; ``key`` names it, never its value."""

    key: str
    owner: CredentialOwnerV1
    imported: bool
    reason: str = ""
    retryable: bool = False


def renamed_credential_owners(records: list[dict[str, Any]], team_ids: "TeamIds") -> list[dict[str, Any]]:
    """``records`` with the export's team as owner filed under the team id the import gave it.

    The ``broker_credentials`` section's rename under a new team id (owner's decision 103,
    ``team_transfer.team_ids``). Only a team owner names the team: a person owner names the
    person, and keys, values and owner-file paths name no team (the team's folder is derived from
    the owner when the record is stored). Another team's owner keeps its id, so ``_import_record``
    still refuses it. Index entries (``credential_index``) carry the same ``owner``, so the review
    shows the owner the broker stores under. The input is not changed.
    """

    renamed = []
    for raw in records:
        owner = raw.get("owner")
        if isinstance(owner, dict) and owner.get("kind") == TEAM_OWNER:
            raw = {**raw, "owner": {**owner, "owner_id": team_ids.rename(owner.get("owner_id"))}}
        renamed.append(raw)
    return renamed


def owners(team_id: str, person_ids: list[str]) -> list[CredentialOwnerV1]:
    return [CredentialOwnerV1(kind=TEAM_OWNER, owner_id=team_id)] + [
        CredentialOwnerV1(kind=PERSON_OWNER, owner_id=person) for person in sorted(set(person_ids))
    ]


def _owner_context(owner: CredentialOwnerV1) -> ContextManager[None]:
    from secure_tool_broker.credential_state import credential_owner_context

    return credential_owner_context(owner.owner_id, scope_kind="team" if owner.kind == TEAM_OWNER else "user")


def _catalog_scope(owner: CredentialOwnerV1) -> Any:
    from secure_tool_broker.credential_catalog_store import CredentialOwnerScope

    return CredentialOwnerScope.team(owner.owner_id) if owner.kind == TEAM_OWNER else CredentialOwnerScope.user(owner.owner_id)


def _model_key_store(owner: CredentialOwnerV1) -> Any:
    from secure_tool_broker.model_keys import PERSON_SCOPE, TEAM_SCOPE, ModelKeyStore

    return ModelKeyStore(owner.owner_id, scope=TEAM_SCOPE if owner.kind == TEAM_OWNER else PERSON_SCOPE)


def _owner_folder(owner: CredentialOwnerV1) -> Path | None:
    from secure_tool_broker.credential_state import (
        TEAMS_DIRNAME,
        USERS_DIRNAME,
        _owner_material_id,
        broker_credentials_root,
    )

    root = broker_credentials_root()
    if root is None:
        return None
    return root / (TEAMS_DIRNAME if owner.kind == TEAM_OWNER else USERS_DIRNAME) / _owner_material_id(owner.owner_id)


# -- export ----------------------------------------------------------------------------


def export_credentials(team_id: str, person_ids: list[str]) -> list[dict[str, Any]]:
    """Every stored credential of the team and of the named people, as transfer records."""

    records: list[dict[str, Any]] = []
    for owner in owners(team_id, person_ids):
        records.extend(record.model_dump(mode="json") for record in _export_owner(owner))
    records.extend(record.model_dump(mode="json") for record in _export_template_overrides(team_id))
    logger.warning(
        "Stored credentials exported for a team transfer. event=credentials_transfer_exported team_id=%s "
        "owners=%s records=%s",
        team_id,
        len(person_ids) + 1,
        len(records),
    )
    return records


def _export_owner(owner: CredentialOwnerV1) -> list[_Model]:
    records: list[_Model] = []
    with _owner_context(owner):
        records.extend(_export_stored_values(owner))
    records.extend(ModelKeyV1(owner=owner, entry=entry.model_dump(mode="json")) for entry in _model_key_store(owner).entries())
    records.extend(_export_catalog(owner))
    records.extend(_export_owner_files(owner))
    return records


def _export_stored_values(owner: CredentialOwnerV1) -> list[StoredValueV1]:
    from secure_tool_broker.credential_state_store import read_credential_state

    values = []
    for key, name in STATE_TRANSFER_NAMES.items():
        value = read_credential_state(key)
        if isinstance(value, str) and value:
            values.append(StoredValueV1(owner=owner, name=name, value=value))
        elif value is not None and not isinstance(value, str):
            raise RuntimeError(f"Could not read {name} for {owner.label}: {getattr(value, 'error', value)}")
    return values


class _ExpiredDuringExport(Exception):
    """Internal signal when a temporary credential expires mid-export read."""


def _export_catalog(owner: CredentialOwnerV1) -> list[CatalogEntryV1 | ExpiredCatalogEntryV1]:
    from secure_tool_broker.credential_catalog import (
        CatalogCredential,
        CredentialCatalog,
        credential_key_lock,
        load_catalog,
    )
    from secure_tool_broker.credential_catalog_store import CredentialCatalogStore, resolve_catalog_db_path
    from secure_tool_broker.credential_expiry import is_expired

    scope = _catalog_scope(owner)
    candidate_keys = sorted(load_catalog(scope=scope).credentials)
    store = CredentialCatalogStore(resolve_catalog_db_path())
    entries: list[CatalogEntryV1 | ExpiredCatalogEntryV1] = []
    for key in candidate_keys:
        with credential_key_lock(scope, key):
            row = store.load_credential(scope, key)
            if row is None:
                continue
            credential = CatalogCredential.model_validate(row.credential)
            if is_expired(credential.expires_at):
                assert credential.expires_at is not None
                entries.append(
                    ExpiredCatalogEntryV1(
                        owner=owner,
                        credential_key=key,
                        expires_at=credential.expires_at,
                    )
                )
                continue
            single_catalog = CredentialCatalog(credentials={key: credential})
            secret_values: dict[str, str] = {}
            try:
                for field_name, spec in credential.fields.items():
                    if spec.is_secret() and _internal(spec):
                        secret_values[field_name] = _stored_secret_value(
                            owner, key, field_name, catalog=single_catalog, scope=scope
                        )
            except _ExpiredDuringExport:
                if credential.expires_at is not None:
                    entries.append(
                        ExpiredCatalogEntryV1(
                            owner=owner,
                            credential_key=key,
                            expires_at=credential.expires_at,
                        )
                    )
                continue
            entries.append(
                CatalogEntryV1(
                    owner=owner,
                    credential_key=key,
                    credential=credential.model_dump(mode="json"),
                    secret_values=secret_values,
                )
            )
    return entries


def _stored_secret_value(owner: CredentialOwnerV1, key: str, field_name: str, *, catalog: Any, scope: Any) -> str:
    """One secret field's value as this instance's store holds it.

    ``resolve_secret_field`` returns a ``ResolvedCredentialField`` (or a
    ``ToolResult`` when no source answers) and names the source that answered.
    Only a value from this instance's store is carried: the import stores it
    again and points the field at the new copy, so a value that came from an
    external password manager would silently become a stored secret.
    Credentials save each stored field with that one source, so any other
    answer is an anomaly and stops the export with the reason.
    """

    from secure_tool_broker.credential_catalog import ResolvedCredentialField, resolve_secret_field
    from secure_tool_broker.credential_diagnostics import CREDENTIAL_EXPIRED

    resolved = resolve_secret_field(key, field_name, catalog=catalog, scope=scope)
    if isinstance(resolved, ResolvedCredentialField) and resolved.source in _INTERNAL_SOURCES:
        return resolved.value
    if not isinstance(resolved, ResolvedCredentialField):
        content = getattr(resolved, "content", None) or {}
        if isinstance(content, dict) and content.get("error_code") == CREDENTIAL_EXPIRED:
            raise _ExpiredDuringExport()
    reason = (
        f"its value came from {resolved.source}, not this instance's store"
        if isinstance(resolved, ResolvedCredentialField)
        else getattr(resolved, "error", None) or "no source returned a value"
    )
    raise RuntimeError(f"Could not read the credential {key} field {field_name} for {owner.label}: {reason}.")


def _export_template_overrides(team_id: str) -> list[TemplateOverridesV1]:
    from secure_tool_broker.credential_templates import (
        is_missing_template_path_error,
        resolve_template_overrides_root_and_parts,
    )

    root, parts = resolve_template_overrides_root_and_parts()
    try:
        content = safe_open.read_bytes(root, parts).decode("utf-8")
    except safe_open.UnsafePath as exc:
        if is_missing_template_path_error(exc):
            return []
        raise RuntimeError(f"Could not safely read credential template overrides: {exc}") from exc
    owner = CredentialOwnerV1(kind=TEAM_OWNER, owner_id=team_id)
    return [TemplateOverridesV1(owner=owner, content=content)]


def _internal(spec: Any) -> bool:
    return any(ref.source in _INTERNAL_SOURCES for ref in spec.resolution_order)


def _export_owner_files(owner: CredentialOwnerV1) -> list[OwnerFileV1]:
    from secure_tool_broker.private_files import TEMPORARY_FILE_PREFIX

    folder = _owner_folder(owner)
    if folder is None or not folder.is_dir():
        return []
    files = []
    for name in OWNER_FILE_FOLDERS:
        base = folder / name
        for path in sorted(base.rglob("*")) if base.is_dir() else []:
            if path.is_symlink():
                raise RuntimeError(f"A link stands in {owner.label}'s credentials folder; it is not followed.")
            # A concurrent save has not published these bytes as a credential yet.
            if path.name.startswith(TEMPORARY_FILE_PREFIX):
                continue
            if path.is_file():
                files.append(
                    OwnerFileV1(
                        owner=owner,
                        path=path.relative_to(folder).as_posix(),
                        content_b64=base64.b64encode(path.read_bytes()).decode("ascii"),
                    )
                )
    return files


# -- import ----------------------------------------------------------------------------


class _ExpiredBeforeImport(Exception):
    """Internal signal when an imported temporary credential expired before or during import."""

    def __init__(self, expires_at: str) -> None:
        super().__init__("expired before import")
        self.expires_at = expires_at


class _DroppedSealboxDeleteFailed(RuntimeError):
    """Raised when a catalog import saved the new row but could not delete replaced Sealbox record(s)."""

    def __init__(self, failed_keys: list[str]) -> None:
        super().__init__(f"failed to delete dropped Sealbox record(s): {', '.join(failed_keys)}")
        self.failed_keys = tuple(failed_keys)


def import_credentials(
    records: list[dict[str, Any]],
    *,
    team_id: str,
    source_team_id: str | None = None,
    access_gate: Any = None,
    now: datetime | None = None,
) -> list[CredentialOutcomeV1]:
    """Store every record for its owner; one outcome per record, values never included.

    ``source_team_id`` is the export's team id, only logged: ``decrypt_records`` already filed
    that team's records under ``team_id`` (``renamed_credential_owners``).

    Temporary catalog entries that expired before import are skipped without storing and,
    when ``access_gate`` is available, any active destination account or gate links naming
    those keys for that owner are revoked with the system actor and notified through the
    janitor's shared revocation-and-notice helper.
    """

    outcomes = []
    for raw in records:
        record = _RECORD_MODELS[str(raw.get("kind"))].model_validate(raw)
        outcomes.append(_import_record(record, team_id, access_gate=access_gate, now=now))
    logger.warning(
        "Stored credentials imported from a team transfer. event=credentials_transfer_imported team_id=%s "
        "source_team_id=%r imported=%s refused=%s",
        team_id,
        source_team_id or team_id,
        sum(1 for outcome in outcomes if outcome.imported),
        sum(1 for outcome in outcomes if not outcome.imported),
    )
    return outcomes


def _revoke_expired_import_links(
    access_gate: Any,
    owner: CredentialOwnerV1,
    credential_key: str,
    *,
    expires_at: str,
    now: datetime,
) -> int:
    if access_gate is None:
        return 0
    from secure_tool_broker.janitor import revoke_links_for_expired_credential

    _revoked, _noticed, link_failures = revoke_links_for_expired_credential(
        access_gate,
        _catalog_scope(owner),
        credential_key,
        expires_at=expires_at,
        now=now,
    )
    return link_failures


def _expired_import_outcome(
    key: str,
    owner: CredentialOwnerV1,
    credential_key: str,
    *,
    access_gate: Any,
    now: datetime,
    expires_at: str,
) -> CredentialOutcomeV1:
    link_failures = _revoke_expired_import_links(
        access_gate,
        owner,
        credential_key,
        expires_at=expires_at,
        now=now,
    )
    if link_failures > 0:
        return CredentialOutcomeV1(
            key=key,
            owner=owner,
            imported=False,
            reason=EXPIRED_BEFORE_IMPORT_LINK_RETRY_REASON,
            retryable=True,
        )
    return CredentialOutcomeV1(
        key=key,
        owner=owner,
        imported=False,
        reason=EXPIRED_BEFORE_IMPORT_REASON,
        retryable=False,
    )


def _import_record(
    record: Any,
    team_id: str,
    *,
    access_gate: Any = None,
    now: datetime | None = None,
) -> CredentialOutcomeV1:
    owner: CredentialOwnerV1 = record.owner
    key = f"{owner.label}/{record.kind}/{_record_name(record)}"
    moment = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    if owner.kind == TEAM_OWNER and owner.owner_id != team_id:
        return CredentialOutcomeV1(key=key, owner=owner, imported=False, reason="it belongs to another team")
    try:
        if isinstance(record, (CatalogEntryV1, ExpiredCatalogEntryV1)):
            from secure_tool_broker.credential_catalog import (
                credential_key_lock,
                retry_pending_dropped_sealbox_deletes,
            )
            from secure_tool_broker.credential_catalog_store import (
                DROPPED_DELETE_QUEUED_BY_TRANSFER_IMPORT,
                CredentialCatalogStore,
                resolve_catalog_db_path,
            )

            scope = _catalog_scope(owner)
            with credential_key_lock(scope, record.credential_key):
                if _already_stored(record, now=moment):
                    if isinstance(record, CatalogEntryV1):
                        db_path = resolve_catalog_db_path()
                        pending_for_key = (
                            CredentialCatalogStore(db_path).list_pending_dropped_sealbox_deletes(
                                scope=scope,
                                credential_key=record.credential_key,
                            )
                            if db_path.is_file()
                            else []
                        )
                        if any(
                            entry.queued_by == DROPPED_DELETE_QUEUED_BY_TRANSFER_IMPORT
                            for entry in pending_for_key
                        ):
                            retry_report = retry_pending_dropped_sealbox_deletes(
                                scope=scope,
                                credential_key=record.credential_key,
                            )
                            if retry_report.failed > 0:
                                return CredentialOutcomeV1(
                                    key=key,
                                    owner=owner,
                                    imported=False,
                                    reason=DROPPED_CLEANUP_RETRY_REASON,
                                    retryable=True,
                                )
                            return CredentialOutcomeV1(key=key, owner=owner, imported=True)
                    return CredentialOutcomeV1(
                        key=key,
                        owner=owner,
                        imported=False,
                        reason="already stored in this instance; kept the current credential",
                    )
                if isinstance(record, ExpiredCatalogEntryV1):
                    return _expired_import_outcome(
                        key,
                        owner,
                        record.credential_key,
                        access_gate=access_gate,
                        now=moment,
                        expires_at=record.expires_at,
                    )
                from secure_tool_broker.credential_expiry import is_expired

                raw_expires = record.credential.get("expires_at")
                if raw_expires is not None and is_expired(raw_expires, now=moment):
                    return _expired_import_outcome(
                        key,
                        owner,
                        record.credential_key,
                        access_gate=access_gate,
                        now=moment,
                        expires_at=str(raw_expires),
                    )
                try:
                    _import_catalog_entry(record, now=now)
                except _ExpiredBeforeImport as exc:
                    return _expired_import_outcome(
                        key,
                        owner,
                        record.credential_key,
                        access_gate=access_gate,
                        now=datetime.now(timezone.utc) if now is None else moment,
                        expires_at=exc.expires_at,
                    )
                except _DroppedSealboxDeleteFailed:
                    return CredentialOutcomeV1(
                        key=key,
                        owner=owner,
                        imported=False,
                        reason=DROPPED_CLEANUP_RETRY_REASON,
                        retryable=True,
                    )
        else:
            if _already_stored(record, now=moment):
                return CredentialOutcomeV1(
                    key=key,
                    owner=owner,
                    imported=False,
                    reason="already stored in this instance; kept the current credential",
                )
            _IMPORTERS[record.kind](record)
    except Exception as exc:  # each store reports in its own way; no value is in these messages
        logger.error(
            "A transferred credential could not be stored. event=credentials_transfer_record_failed key=%s error=%s",
            key,
            type(exc).__name__,
        )
        # Invalid records cannot improve on retry. Store and service failures
        # may recover, so the first-start importer must retain their values.
        return CredentialOutcomeV1(
            key=key,
            owner=owner,
            imported=False,
            reason=f"could not be stored ({type(exc).__name__})",
            retryable=not isinstance(exc, (ValueError, KeyError, CredentialImportRefused)),
        )
    return CredentialOutcomeV1(key=key, owner=owner, imported=True)


def _already_stored(record: Any, *, now: datetime | None = None) -> bool:
    """Later batches must not replace a sign-in created after the first start."""
    if isinstance(record, StoredValueV1):
        from secure_tool_broker.credential_state_store import read_credential_state

        internal = {name: key for key, name in STATE_TRANSFER_NAMES.items()}
        with _owner_context(record.owner):
            value = read_credential_state(internal[record.name])
        if value is not None and not isinstance(value, str):
            raise RuntimeError("could not inspect the destination credential")
        return value is not None
    if isinstance(record, ModelKeyV1):
        return any(entry.address == record.entry.get("address") for entry in _model_key_store(record.owner).entries())
    if isinstance(record, (CatalogEntryV1, ExpiredCatalogEntryV1)):
        from secure_tool_broker.credential_catalog import load_catalog
        from secure_tool_broker.credential_expiry import is_expired

        existing = load_catalog(scope=_catalog_scope(record.owner)).credentials.get(record.credential_key)
        return existing is not None and not is_expired(existing.expires_at, now=now)
    if isinstance(record, OwnerFileV1):
        folder = _owner_folder(record.owner)
        if folder is None:
            return False
        parts = tuple(record.path.split("/"))
        if parts[0] not in OWNER_FILE_FOLDERS or any(part in {"", ".", ".."} for part in parts):
            raise ValueError("unexpected path")
        return folder.joinpath(*parts).exists() or folder.joinpath(*parts).is_symlink()
    from secure_tool_broker.credential_templates import (
        is_missing_template_path_error,
        resolve_template_overrides_root_and_parts,
    )

    root, parts = resolve_template_overrides_root_and_parts()
    try:
        st = safe_open.entry_status(root, parts)
    except safe_open.UnsafePath as exc:
        if is_missing_template_path_error(exc):
            return False
        raise
    if st is None:
        return False
    if stat.S_ISLNK(st.st_mode):
        raise safe_open.UnsafePath(
            f"Refused symlink at credential template overrides path: {root.joinpath(*parts)}",
            reason=safe_open.REASON_LINK,
        )
    if not stat.S_ISREG(st.st_mode):
        raise safe_open.UnsafePath(
            f"Refused non-regular file at credential template overrides path: {root.joinpath(*parts)}",
            reason=safe_open.REASON_NOT_REGULAR_FILE,
        )
    return True


def _record_name(record: Any) -> str:
    if isinstance(record, StoredValueV1):
        return record.name
    if isinstance(record, ModelKeyV1):
        return str(record.entry.get("address", ""))
    if isinstance(record, (CatalogEntryV1, ExpiredCatalogEntryV1)):
        return record.credential_key
    if isinstance(record, TemplateOverridesV1):
        return "credential_template_overrides"
    return str(record.path)


def credential_index(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Public selection metadata. Secret fields never leave the broker."""
    index = []
    for raw in records:
        record = _RECORD_MODELS[str(raw.get("kind"))].model_validate(raw)
        index.append({
            "key": f"{record.owner.label}/{record.kind}/{_record_name(record)}",
            "owner": record.owner.model_dump(mode="json"),
        })
    if len({entry["key"] for entry in index}) != len(index):
        raise ValueError("duplicate credential transfer keys")
    return index


def _import_stored_value(record: StoredValueV1) -> None:
    from secure_tool_broker.credential_state_store import write_credential_state

    internal = {name: key for key, name in STATE_TRANSFER_NAMES.items()}
    if record.name not in internal:
        raise KeyError(record.name)
    with _owner_context(record.owner):
        try:
            result = write_credential_state(internal[record.name], record.value, exclusive=True)
        except FileExistsError as exc:
            raise CredentialImportRefused("A destination credential appeared during import; kept it.") from exc
    if result.status != "success":
        raise RuntimeError(result.error or "write failed")


def _import_model_key(record: ModelKeyV1) -> None:
    from secure_tool_broker.model_keys import StoredModelKey

    _model_key_store(record.owner).save(StoredModelKey.model_validate(record.entry))


def _import_catalog_entry(record: CatalogEntryV1, *, now: datetime | None = None) -> None:
    from secure_tool_broker.credential_catalog import (
        CatalogCredential,
        _credential_sealbox_record_keys,
        _find_shared_sealbox_record,
        _normalize_field_specs,
        _pending_dropped_sealbox_conflict,
        _resolve_pending_dropped_sealbox_conflict,
        _save_credential_and_cleanup_dropped,
        _scope_catalog_lock,
        load_catalog,
        sealbox_record_locks,
        warn_legacy_env_catalog_entry,
        write_credential_to_source,
    )
    from secure_tool_broker.credential_catalog_store import (
        DROPPED_DELETE_QUEUED_BY_TRANSFER_IMPORT,
    )
    from secure_tool_broker.credential_expiry import remaining_ttl_seconds
    from secure_tools.providers import ToolResult

    original = CatalogCredential.model_validate(record.credential)
    scope = _catalog_scope(record.owner)
    ttl_seconds: int | None = None
    if original.expires_at is not None:
        ttl_seconds = remaining_ttl_seconds(original.expires_at, now=now)
        if ttl_seconds <= 0:
            raise _ExpiredBeforeImport(original.expires_at)
    if not record.secret_values:
        # Only external references and public fields: store the entry as it was,
        # checking and cleaning any Sealbox records dropped from an expired destination row.
        new_keys = _credential_sealbox_record_keys(original)
        with _scope_catalog_lock(scope):
            peek_row = load_catalog(scope=scope).credentials.get(record.credential_key)
            existing_keys = _credential_sealbox_record_keys(peek_row) if peek_row is not None else set()
        with sealbox_record_locks(scope, new_keys | existing_keys):
            with _scope_catalog_lock(scope):
                catalog = load_catalog(scope=scope)
                pending_conflict = _resolve_pending_dropped_sealbox_conflict(
                    scope,
                    new_keys,
                    catalog=catalog,
                    credential_key=record.credential_key,
                )
                if pending_conflict is not None:
                    raise CredentialImportRefused(
                        f"Cannot import {record.credential_key} onto Sealbox record {pending_conflict} "
                        "because an earlier value is still waiting to be deleted. "
                        "The broker retries deletion automatically within 6 hours."
                    )
                existing_row = catalog.credentials.get(record.credential_key)
                if existing_row is not None:
                    dropped_keys = _credential_sealbox_record_keys(existing_row) - new_keys
                    shared_dropped = _find_shared_sealbox_record(
                        catalog,
                        exclude_key=record.credential_key,
                        target_keys=dropped_keys,
                        temporary_only=False,
                    )
                    if shared_dropped is not None:
                        other_key, _record_key = shared_dropped
                        raise CredentialImportRefused(
                            f"Cannot replace {record.credential_key} because credential {other_key} "
                            f"for {record.owner.label} still references one of its Sealbox records."
                        )
                failed_dropped = _save_credential_and_cleanup_dropped(
                    record.credential_key,
                    original,
                    existing_credential=existing_row,
                    scope=scope,
                    queued_by=DROPPED_DELETE_QUEUED_BY_TRANSFER_IMPORT,
                )
        # An old env-backed entry still imports; the warning names it so the
        # person can re-enter it (an account link using it fails clearly).
        warn_legacy_env_catalog_entry(
            scope=scope,
            credential_key=record.credential_key,
            credential=original,
            context="transfer_import",
        )
        if failed_dropped:
            raise _DroppedSealboxDeleteFailed(failed_dropped)
        return
    values = {name: value.strip() for name, value in record.secret_values.items()}
    if any(not value for value in values.values()):
        raise ValueError("An imported secret field has no value.")
    request = _collection_request(record, original)
    planned_targets = {f"{request['item_id']}:{field['field_ref']}" for field in request["fields"]}
    with _scope_catalog_lock(scope):
        peek_before = load_catalog(scope=scope).credentials.get(record.credential_key)
        existing_keys = _credential_sealbox_record_keys(peek_before) if peek_before is not None else set()
    with sealbox_record_locks(scope, planned_targets | existing_keys):
        with _scope_catalog_lock(scope):
            catalog = load_catalog(scope=scope)
            pending_conflict = _resolve_pending_dropped_sealbox_conflict(
                scope,
                planned_targets,
                catalog=catalog,
                credential_key=record.credential_key,
            )
            if pending_conflict is not None:
                raise CredentialImportRefused(
                    f"Cannot import {record.credential_key} onto Sealbox record {pending_conflict} "
                    "because an earlier value is still waiting to be deleted. "
                    "The broker retries deletion automatically within 6 hours."
                )
            _require_unreferenced_import_items(
                record.owner, request, scope=scope, catalog=catalog, exclude_key=record.credential_key
            )
            existing_before = catalog.credentials.get(record.credential_key)
            if existing_before is not None:
                dropped_keys = _credential_sealbox_record_keys(existing_before) - planned_targets
                shared_dropped = _find_shared_sealbox_record(
                    catalog,
                    exclude_key=record.credential_key,
                    target_keys=dropped_keys,
                    temporary_only=False,
                )
                if shared_dropped is not None:
                    other_key, _record_key = shared_dropped
                    raise CredentialImportRefused(
                        f"Cannot replace {record.credential_key} because credential {other_key} "
                        f"for {record.owner.label} still references one of its Sealbox records."
                    )
        try:
            written = write_credential_to_source(
                write_source=request["write_source"],
                credential_key=record.credential_key,
                request_payload=request,
                values=values,
                field_specs=_normalize_field_specs(request["fields"]),
                scope=scope,
                ttl_seconds=ttl_seconds,
            )
            if isinstance(written, ToolResult):
                raise RuntimeError(written.error or "write failed")
            # Publish the complete record once. A temporary secret-only catalog row
            # would make a failed metadata restore look like a completed import.
            fields = dict(original.fields)
            for name in values:
                fields[name] = original.fields[name].model_copy(
                    update={"resolution_order": [written.source_ref_by_field[name]]}
                )
            saved_credential = original.model_copy(update={"fields": fields})
            with _scope_catalog_lock(scope):
                actual_new_keys = _credential_sealbox_record_keys(saved_credential)
                pending_conflict = _pending_dropped_sealbox_conflict(scope, actual_new_keys)
                if pending_conflict is not None:
                    raise CredentialImportRefused(
                        f"Cannot import {record.credential_key} onto Sealbox record {pending_conflict} "
                        "because an earlier value is still waiting to be deleted. "
                        "The broker retries deletion automatically within 6 hours."
                    )
                latest_catalog = load_catalog(scope=scope)
                _require_unreferenced_import_items(
                    record.owner, request, scope=scope, catalog=latest_catalog, exclude_key=record.credential_key
                )
                latest_existing = latest_catalog.credentials.get(record.credential_key)
                if latest_existing is not None:
                    actual_dropped = _credential_sealbox_record_keys(latest_existing) - actual_new_keys
                    shared_dropped = _find_shared_sealbox_record(
                        latest_catalog,
                        exclude_key=record.credential_key,
                        target_keys=actual_dropped,
                        temporary_only=False,
                    )
                    if shared_dropped is not None:
                        other_key, _record_key = shared_dropped
                        raise CredentialImportRefused(
                            f"Cannot replace {record.credential_key} because credential {other_key} "
                            f"for {record.owner.label} still references one of its Sealbox records."
                        )
                failed_dropped = _save_credential_and_cleanup_dropped(
                    record.credential_key,
                    saved_credential,
                    existing_credential=latest_existing,
                    scope=scope,
                    queued_by=DROPPED_DELETE_QUEUED_BY_TRANSFER_IMPORT,
                )
            warn_legacy_env_catalog_entry(
                scope=scope,
                credential_key=record.credential_key,
                credential=saved_credential,
                context="transfer_import",
            )
            if failed_dropped:
                raise _DroppedSealboxDeleteFailed(failed_dropped)
        except Exception as exc:
            logger.warning(
                "A catalog credential import failed; retry the same backup to reuse its stored secret items. "
                "event=credentials_transfer_catalog_import_failed key=%s owner=%s item_id=%s error=%s",
                record.credential_key, record.owner.label, request["item_id"], type(exc).__name__,
            )
            raise


def _require_unreferenced_import_items(
    owner: CredentialOwnerV1,
    request: dict[str, Any],
    *,
    scope: Any,
    catalog: Any = None,
    exclude_key: str | None = None,
) -> None:
    """Do not overwrite an item a destination credential already names, including a registered alias."""
    from secure_tool_broker.credential_catalog import load_catalog

    targets = {f"{request['item_id']}:{field['field_ref']}" for field in request["fields"]}
    active_catalog = catalog if catalog is not None else load_catalog(scope=scope)
    for key, credential in active_catalog.credentials.items():
        if exclude_key is not None and key == exclude_key:
            continue
        for field in credential.fields.values():
            if any(_sealbox_secret_item(ref) in targets for ref in field.resolution_order):
                raise CredentialImportRefused(
                    f"An imported secret item is already used by credential {key} for {owner.label}."
                )


def _sealbox_secret_item(ref: Any) -> str | None:
    """Match the Sealbox source adapter's secret item addressing, without resolving a value."""
    if ref.source not in _INTERNAL_SOURCES or ref.field_ref.strip() in {"", "password"}:
        return None
    key = (ref.item_id or ref.item_name or "").strip()
    return key if ref.field_ref.strip() == "value" else f"{key}:{ref.field_ref.strip()}"


def _collection_request(record: CatalogEntryV1, original: Any) -> dict[str, Any]:
    """Store imported values under references bound to the exact source record.

    Catalog names allow punctuation that Sealbox's key normalization strips.
    Fingerprinting the source metadata keeps distinct catalog names separate
    and lets a failed import or restart reuse its secret items on retry. Secret
    values are excluded from the fingerprint. Indexed field references keep
    distinct names within this credential from sharing a stored value. The
    catalog's identity check still skips completed imports before this runs.
    """

    from team_transfer.crypto import canonical_json

    identity = {
        "owner": record.owner.model_dump(mode="json"),
        "credential_key": record.credential_key,
        "credential": original.model_dump(mode="json"),
        "stored_fields": sorted(record.secret_values),
    }

    return {
        "credential_key": record.credential_key,
        "display_name": original.display_name,
        "purpose": original.purpose,
        "write_source": "sealbox",
        "item_id": f"team-transfer:{hashlib.sha256(canonical_json(identity)).hexdigest()}",
        "fields": [
            {
                "name": name,
                "kind": original.fields[name].kind,
                "secret": True,
                "required": True,
                "field_ref": f"field-{index}",
            }
            for index, name in enumerate(sorted(record.secret_values))
        ],
    }


def _import_owner_file(record: OwnerFileV1) -> None:
    from access_control import safe_open
    from secure_tool_broker.credential_state import broker_credentials_root

    folder = _owner_folder(record.owner)
    root = broker_credentials_root()
    if folder is None or root is None:
        raise RuntimeError("the broker has no credentials folder")
    parts = tuple(record.path.split("/"))
    if parts[0] not in OWNER_FILE_FOLDERS or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("unexpected path")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Keep owner folders below the trusted root, so links in them are refused.
    owner_directory = safe_open.open_directory(root, folder.relative_to(root).parts, create=True)
    try:
        # A person's credential folder is private even with a permissive umask.
        os.fchmod(owner_directory, 0o700)
    finally:
        os.close(owner_directory)
    destination = folder.relative_to(root).parts + parts
    _publish_import_file(root, destination, base64.b64decode(record.content_b64))


def _import_template_overrides(record: TemplateOverridesV1) -> None:
    from secure_tool_broker.credential_templates import (
        _TEMPLATE_OVERRIDES_LOCK,
        resolve_template_overrides_root_and_parts,
        validate_template_overrides_yaml,
    )

    validate_template_overrides_yaml(record.content)
    with _TEMPLATE_OVERRIDES_LOCK:
        root, parts = resolve_template_overrides_root_and_parts()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        _publish_import_file(root, parts, record.content.encode("utf-8"))


def _publish_import_file(root: Path, parts: tuple[str, ...], content: bytes) -> None:
    from secure_tool_broker.private_files import write_private_file

    try:
        write_private_file(root, parts, content, exclusive=True)
    except FileExistsError as exc:
        raise CredentialImportRefused("A destination credential appeared during import; kept it.") from exc


_IMPORTERS: dict[str, Callable[[Any], None]] = {
    "template_overrides": _import_template_overrides,
    "stored_value": _import_stored_value,
    "model_key": _import_model_key,
    "catalog_entry": _import_catalog_entry,
    "owner_file": _import_owner_file,
}


def upgrade_v2_to_v3(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert version 2 ``broker_credentials`` records to version 3.

    Version 3 adds optional ``expires_at`` to ``CatalogCredential``; version 2
    catalog entries have no expiry and remain valid unchanged.
    """

    return list(records)


def owners_with_imports(outcomes: list[CredentialOutcomeV1]) -> list[str]:
    """People who had something stored for them (they get an Inbox notice)."""

    return sorted({outcome.owner.owner_id for outcome in outcomes if outcome.imported and outcome.owner.kind == PERSON_OWNER})


__all__ = [
    "BrokerCredentialsDocumentV1",
    "CatalogEntryV1",
    "CredentialOutcomeV1",
    "CredentialOwnerV1",
    "EXPIRED_BEFORE_IMPORT_LINK_RETRY_REASON",
    "EXPIRED_BEFORE_IMPORT_REASON",
    "ExpiredCatalogEntryV1",
    "ModelKeyV1",
    "OwnerFileV1",
    "STATE_TRANSFER_NAMES",
    "StoredValueV1",
    "TemplateOverridesV1",
    "export_credentials",
    "import_credentials",
    "owners",
    "owners_with_imports",
    "renamed_credential_owners",
    "upgrade_v2_to_v3",
]
