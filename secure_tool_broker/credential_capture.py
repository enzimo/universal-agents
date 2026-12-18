"""Agent-driven capture of a secret from a task file into a person's temporary credential store.

Implements broker action ``credential.capture_file`` on ``procedure:credentials``
(level ``write``). The secret value is read once directly from a regular file
inside the task person's folders without following symbolic links, stored in
the person's Sealbox tenant with a required expiry (5 minutes to 90 days) via
``credential_catalog.collect_credential``, deleted with an identity check after
the catalog commit succeeds, and reported to the person with one Inbox notice.
Routine captures respect ``security_layer.credential_catalog.notify_on_agent_capture``;
a capture onto a key that one or more of the person's active account links use
always sends a notice naming the linked tools, the expiry, and how to re-link,
even when that setting is off (the owed notice is recorded atomically with the
catalog row and retried by the maintenance janitor if immediate delivery fails).
Captures are refused before any write when ``field_name`` does not cover every
injection field read by the person's active links to that key. No secret bytes
ever appear in parameters, results, notices, or logs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Mapping

from pydantic import ValidationError

from ua_kernel import safe_open
from access_control.folders import FolderIdError
from ua_kernel.safe_open import UnsafePath
from custom_messages.contracts.access_v2 import (
    CREDENTIAL_KEY_PATTERN,
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccountLinkV1,
    LinkPurpose,
)
from secure_tool_broker.account_links import FIXED_CLI_FIELDS
from secure_tool_broker.credential_catalog import (
    CAPTURE_APPROVAL_SOURCE,
    CAPTURE_APPROVAL_STATUS,
    CatalogCredential,
    collect_credential,
    credential_has_non_sealbox_source,
    is_agent_captured_for_person,
    load_catalog,
)
from secure_tool_broker.credential_catalog_store import (
    CredentialCatalogStore,
    PendingCaptureNotice,
    resolve_catalog_db_path,
)
from ua_kernel.credential_scopes import CredentialOwnerScope
from secure_tool_broker.credential_expiry import (
    CredentialExpiryError,
    capture_expiry_window,
    format_expiry_label,
    format_utc_timestamp,
    validate_capture_expiry,
)
from secure_tool_broker.credential_links import (
    active_links_for_credential,
    tool_display_name,
)
from ua_kernel.broker_defaults import (
    credential_max_file_bytes,
    notify_on_agent_capture_enabled,
)
from secure_tool_broker.sealbox_cli import safe_key_component
from secure_tool_broker.task_files import LocatedTaskFile, TaskFileRejected, locate_task_file
from custom_messages.contracts.chat_commands import LINK_COMMAND, link_command
from ua_kernel.chat_commands import ACCOUNTS_COMMAND
from secure_tools.providers import ToolContext, ToolResult

if TYPE_CHECKING:
    from secure_tool_broker.access_gate import BrokerAccessGate

LOGGER = logging.getLogger(__name__)

DEFAULT_CAPTURE_FIELD_NAME = "secret"
CAPTURE_DISPLAY_NAME_MAX_CHARS = 120
CAPTURE_PURPOSE_MAX_CHARS = 400

CAPTURE_PERSON_REQUIRED = "capture_person_required"
CAPTURE_SECRET_PARAM_REJECTED = "capture_secret_param_rejected"
CAPTURE_TEAM_SCOPE_REFUSED = "capture_team_scope_refused"
CAPTURE_UNEXPECTED_PARAMS = "capture_unexpected_params"
CAPTURE_INVALID_PARAMS = "capture_invalid_params"
CAPTURE_PATH_OUTSIDE_SCOPE = "capture_path_outside_scope"
CAPTURE_ACCESS_GATE_REQUIRED = "capture_access_gate_required"
CAPTURE_FOLDER_ACCESS_DENIED = "capture_folder_access_denied"
CAPTURE_FOLDER_CHECK_UNAVAILABLE = "capture_folder_check_unavailable"
CAPTURE_SYMLINK_REFUSED = "capture_symlink_refused"
CAPTURE_NOT_REGULAR_FILE = "capture_not_regular_file"
CAPTURE_FILE_NOT_FOUND = "capture_file_not_found"
CAPTURE_FILE_TOO_LARGE = "capture_file_too_large"
CAPTURE_FILE_EMPTY = "capture_file_empty"
CAPTURE_FILE_INVALID_ENCODING = "capture_file_invalid_encoding"
CAPTURE_FILE_UNREADABLE = "capture_file_unreadable"
CAPTURE_TEAM_KEY_REFUSED = "capture_team_key_refused"
CAPTURE_EXTERNAL_SOURCE_KEY_REFUSED = "capture_external_source_key_refused"
CAPTURE_PERSON_CREDENTIAL_REFUSED = "capture_person_credential_refused"
CAPTURE_FIELD_NAME_MISMATCH = "capture_field_name_mismatch"
CAPTURE_LINKED_FIELD_MISMATCH = "capture_linked_field_mismatch"
CAPTURE_LINKS_CHECK_UNAVAILABLE = "capture_links_check_unavailable"

_CAPTURE_NOTICE_ID_PREFIX = "credential_captured_"
_LINKED_NOTICE_MAX_NAMED_TOOLS = 10
_CAPTURE_VERB_SAVED = "saved"
_CAPTURE_VERB_REPLACED = "replaced"

NOTICE_STATUS_SENT = "sent"
NOTICE_STATUS_OFF = "off"
NOTICE_STATUS_FAILED = "failed"

SOURCE_FILE_STATUS_DELETED = "deleted"
SOURCE_FILE_STATUS_ALREADY_GONE = "already_gone"
SOURCE_FILE_STATUS_CHANGED_AFTER_READ = "changed_after_read"
SOURCE_FILE_STATUS_LEFT_IN_PLACE = "left_in_place"

_ALLOWED_PARAMS = frozenset(
    {"path", "credential_key", "display_name", "purpose", "field_name", "expires_at"}
)
_SECRET_PARAM_KEYS = frozenset(
    {
        "value",
        "secret",
        "password",
        "token",
        "content",
        "contents",
        "content_base64",
        "submitted_fields",
        "fields_values",
        "fields",
        "data",
        "body",
        "text",
        "bytes",
        "raw",
    }
)
_TEAM_SCOPE_PARAM_KEYS = frozenset(
    {"scope", "scope_kind", "owner_scope", "owner_scope_kind", "team_scope", "owner_kind"}
)
_FILE_LEFT_IN_PLACE_NOTE = "The source file was left in place."


@dataclass(frozen=True)
class _ValidatedCaptureParams:
    path: str
    credential_key: str
    display_name: str
    purpose: str
    field_name: str
    expires_at: datetime
    expires_at_iso: str


@dataclass
class _CaptureNoticePlan:
    replaced: bool = False
    linked_tools: tuple[str, ...] = ()
    notice: AccessNoticeV1 | None = None
    pending_notice: PendingCaptureNotice | None = None


def _refuse(error_code: str, message: str, **extra: Any) -> ToolResult:
    text = message.strip()
    if error_code != CAPTURE_FILE_NOT_FOUND and _FILE_LEFT_IN_PLACE_NOTE not in text:
        text = f"{text} {_FILE_LEFT_IN_PLACE_NOTE}"
    content: dict[str, Any] = {
        "error_code": error_code,
        "source_file_deleted": False,
    }
    content.update({key: value for key, value in extra.items() if value is not None})
    return ToolResult(status="error", error=text, content=content)


def _validate_single_line_text(
    raw: Any,
    *,
    param_name: str,
    max_chars: int,
) -> str | ToolResult:
    if not isinstance(raw, str):
        return _refuse(CAPTURE_INVALID_PARAMS, f"Parameter '{param_name}' must be a non-empty string.")
    text = raw.strip()
    if not text:
        return _refuse(CAPTURE_INVALID_PARAMS, f"Parameter '{param_name}' is required.")
    if len(text) > max_chars:
        return _refuse(
            CAPTURE_INVALID_PARAMS,
            f"Parameter '{param_name}' must be at most {max_chars} characters.",
        )
    if any(ch in {"\r", "\n", "\x00"} or not ch.isprintable() for ch in text):
        return _refuse(
            CAPTURE_INVALID_PARAMS,
            f"Parameter '{param_name}' must be single-line printable text.",
        )
    return text


def _check_param_keys(params: Mapping[str, Any]) -> ToolResult | None:
    lowered_keys = {str(key).strip().lower(): str(key) for key in params}
    secret_keys = sorted(orig for low, orig in lowered_keys.items() if low in _SECRET_PARAM_KEYS)
    if secret_keys:
        return _refuse(
            CAPTURE_SECRET_PARAM_REJECTED,
            "credential.capture_file reads secrets only from a local file; "
            f"secret-bearing parameters are refused ({', '.join(secret_keys)}).",
        )
    scope_keys = sorted(orig for low, orig in lowered_keys.items() if low in _TEAM_SCOPE_PARAM_KEYS)
    if scope_keys:
        return _refuse(
            CAPTURE_TEAM_SCOPE_REFUSED,
            "credential.capture_file stores credentials only in the task person's own scope; "
            f"scope parameters are refused ({', '.join(scope_keys)}).",
        )
    unexpected = sorted(str(key) for key in params if str(key) not in _ALLOWED_PARAMS)
    if unexpected:
        return _refuse(
            CAPTURE_UNEXPECTED_PARAMS,
            f"Unexpected parameter(s) for credential.capture_file: {', '.join(unexpected)}.",
        )
    return None


def _validate_identifier(
    raw: Any,
    *,
    param_name: str,
    default: str | None = None,
    credential_key: str | None = None,
) -> str | ToolResult:
    if raw is None and default is not None:
        return default
    if (
        not isinstance(raw, str)
        or raw != raw.strip()
        or not CREDENTIAL_KEY_PATTERN.fullmatch(raw)
        or safe_key_component(raw, fallback="") != raw
    ):
        return _refuse(
            CAPTURE_INVALID_PARAMS,
            f"Parameter '{param_name}' must already be in normalized form: start and end with an "
            "ASCII letter or number and contain only ASCII letters, numbers, '.', '_', or '-' "
            "without leading or trailing whitespace or punctuation (at most 120 characters).",
            credential_key=credential_key,
        )
    return raw


def _validate_params(
    params: Mapping[str, Any],
    *,
    now: datetime,
) -> _ValidatedCaptureParams | ToolResult:
    key_refusal = _check_param_keys(params)
    if key_refusal is not None:
        return key_refusal

    raw_path = params.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return _refuse(CAPTURE_INVALID_PARAMS, "Parameter 'path' must be a non-empty file path string.")
    path = raw_path.strip()

    credential_key = _validate_identifier(params.get("credential_key"), param_name="credential_key")
    if isinstance(credential_key, ToolResult):
        return credential_key

    field_name = _validate_identifier(
        params.get("field_name"),
        param_name="field_name",
        default=DEFAULT_CAPTURE_FIELD_NAME,
        credential_key=credential_key,
    )
    if isinstance(field_name, ToolResult):
        return field_name

    display_name = _validate_single_line_text(
        params.get("display_name"),
        param_name="display_name",
        max_chars=CAPTURE_DISPLAY_NAME_MAX_CHARS,
    )
    if isinstance(display_name, ToolResult):
        return display_name

    purpose = _validate_single_line_text(
        params.get("purpose"),
        param_name="purpose",
        max_chars=CAPTURE_PURPOSE_MAX_CHARS,
    )
    if isinstance(purpose, ToolResult):
        return purpose

    broker_now, earliest, latest = capture_expiry_window(now=now)
    try:
        validated_expiry = validate_capture_expiry(params.get("expires_at"), now=now)
    except CredentialExpiryError as exc:
        return _refuse(
            exc.code,
            exc.message,
            credential_key=credential_key,
            broker_now_utc=broker_now,
            earliest_expires_at=earliest,
            latest_expires_at=latest,
        )

    return _ValidatedCaptureParams(
        path=path,
        credential_key=credential_key,
        display_name=display_name,
        purpose=purpose,
        field_name=field_name,
        expires_at=validated_expiry,
        expires_at_iso=format_utc_timestamp(validated_expiry),
    )


def _format_linked_capture_summary(
    access_gate: BrokerAccessGate,
    *,
    agent_type: str,
    validated: _ValidatedCaptureParams,
    linked_accounts: Sequence[AccountLinkV1],
    verb: str,
    replaced: bool,
) -> str:
    """Format the summary for a capture affecting one or more of the person's active account links.

    Person links are always account links with at most one active link per tool
    (enforced by ``AccountLinkV1`` and ``_one_active_link_per_owner``), so each
    entry names one tool and uses the person's own ``/link <tool_id>`` form.
    Naming up to ``_LINKED_NOTICE_MAX_NAMED_TOOLS`` tools keeps the summary well
    within ``AccessNoticeV1``'s 4000-character limit.
    """

    shown = linked_accounts[:_LINKED_NOTICE_MAX_NAMED_TOOLS]
    overflow = len(linked_accounts) - len(shown)
    tool_names = [tool_display_name(access_gate, link.tool_id) for link in shown]
    commands = [link_command(link.tool_id) for link in shown]

    if len(linked_accounts) == 1:
        tools_phrase = f"Your linked account for {tool_names[0]} now uses this new value."
        undo_phrase = f"To undo this, re-link the tool with {commands[0]}."
    else:
        names_text = ", ".join(tool_names)
        commands_text = ", ".join(commands)
        if overflow > 0:
            names_text = f"{names_text}, and {overflow} more"
            undo_phrase = (
                f"To undo this, re-link these tools with {commands_text}, or run {ACCOUNTS_COMMAND} "
                f"(Settings -> Accounts) to see your linked tools and re-link the rest with {LINK_COMMAND} <tool>."
            )
        else:
            undo_phrase = f"To undo this, re-link each tool with {commands_text}."
        tools_phrase = f"Your linked accounts for {names_text} now use this new value."

    expiry_phrase = (
        f"The new expiry is {format_expiry_label(validated.expires_at)} ({validated.expires_at_iso})."
        if replaced
        else f"It is set to be deleted automatically on {format_expiry_label(validated.expires_at)} ({validated.expires_at_iso})."
    )
    return (
        f"{agent_type} {verb} a temporary credential ({validated.display_name}, key {validated.credential_key}) "
        f"for your account from a task file. {tools_phrase} {expiry_phrase} {undo_phrase}"
    )


def _capture_notice_id(
    team_id: str,
    person_id: str,
    credential_key: str,
    capture_item_id: str,
) -> str:
    """Deterministic notice id for one capture commit so retries never duplicate the notice."""

    raw = "|".join([team_id, person_id, credential_key, capture_item_id])
    return _CAPTURE_NOTICE_ID_PREFIX + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]


def _pending_capture_notice_entry(
    notice: AccessNoticeV1,
    *,
    person_id: str,
    credential_key: str,
) -> PendingCaptureNotice:
    return PendingCaptureNotice(
        notice_id=notice.notice_id,
        team_id=notice.team_id,
        scope_kind="user",
        owner_id=person_id,
        credential_key=credential_key,
        notice_json=notice.model_dump_json(),
        created_at=format_utc_timestamp(notice.created_at_utc),
    )


def _build_capture_notice(
    access_gate: BrokerAccessGate,
    *,
    team_id: str,
    person_id: str,
    agent_type: str,
    validated: _ValidatedCaptureParams,
    capture_item_id: str,
    now: datetime,
    replaced: bool,
    linked_accounts: Sequence[AccountLinkV1],
) -> AccessNoticeV1:
    """Build the person's Inbox notice (never contains secret values or file content)."""

    notice_id = _capture_notice_id(team_id, person_id, validated.credential_key, capture_item_id)
    verb = _CAPTURE_VERB_REPLACED if replaced else _CAPTURE_VERB_SAVED
    if linked_accounts:
        title = f"{agent_type} {verb} a linked temporary credential: {validated.display_name}"
        summary = _format_linked_capture_summary(
            access_gate,
            agent_type=agent_type,
            validated=validated,
            linked_accounts=linked_accounts,
            verb=verb,
            replaced=replaced,
        )
    else:
        title = f"{agent_type} {verb} a temporary credential: {validated.display_name}"
        summary = (
            f"{agent_type} {verb} a temporary credential ({validated.display_name}, key {validated.credential_key}) "
            f"for your account from a task file. It is set to be deleted automatically on "
            f"{format_expiry_label(validated.expires_at)} ({validated.expires_at_iso})."
        )
    return AccessNoticeV1(
        notice_id=notice_id,
        team_id=team_id,
        kind=AccessNoticeKind.CREDENTIAL_CAPTURED,
        recipient_person_id=person_id,
        recipient_roles=(),
        title=title,
        summary=summary,
        created_at_utc=now,
    )


def _check_folder_access(
    access_gate: BrokerAccessGate,
    context: ToolContext,
    located: LocatedTaskFile,
    *,
    credential_key: str,
) -> ToolResult | None:
    if access_gate.access is None:
        return None
    try:
        decision = access_gate.decide_folder_for_context(
            context,
            located.folder_id,
            is_file=True,
            level=AccessLevel.WRITE,
        )
    except FolderIdError as exc:
        return _refuse(
            CAPTURE_FOLDER_ACCESS_DENIED,
            f"Folder access check refused this file path ({exc}).",
            credential_key=credential_key,
            folder_id=located.folder_id,
        )
    except Exception as exc:  # noqa: BLE001 - Cedar, SQLite, or driver failures return unavailable, not HTTP 500
        LOGGER.warning(
            "Folder access check could not run for credential.capture_file. "
            "event=credential_capture_folder_check_failed credential_key=%s person_id=%s folder_id=%s error=%s",
            credential_key,
            context.canonical_user_id,
            located.folder_id,
            type(exc).__name__,
        )
        return _refuse(
            CAPTURE_FOLDER_CHECK_UNAVAILABLE,
            f"The folder access check for {located.folder_id} could not run ({type(exc).__name__}).",
            credential_key=credential_key,
            folder_id=located.folder_id,
        )
    if decision is not None and not decision.allowed:
        reason = f"{decision.reason} {decision.next_step}".strip()
        return _refuse(
            CAPTURE_FOLDER_ACCESS_DENIED,
            reason or "Folder write access is denied for this file.",
            credential_key=credential_key,
            folder_id=decision.folder_id or located.folder_id,
            next_step=decision.next_step or None,
        )
    return None


def _unsafe_path_code(reason: str) -> str:
    if reason == safe_open.REASON_LINK:
        return CAPTURE_SYMLINK_REFUSED
    if reason == safe_open.REASON_NOT_FOUND:
        return CAPTURE_FILE_NOT_FOUND
    if reason in {
        safe_open.REASON_NOT_REGULAR_FILE,
        safe_open.REASON_NOT_DIRECTORY,
        safe_open.REASON_SEVERAL_LINKS,
    }:
        return CAPTURE_NOT_REGULAR_FILE
    if reason == safe_open.REASON_TOO_LARGE:
        return CAPTURE_FILE_TOO_LARGE
    return CAPTURE_FILE_UNREADABLE


def _unsafe_path_message(reason: str, folder_id: str, *, max_bytes: int) -> str:
    """Format a safe refusal naming ``folder_id``, never the host filesystem path."""

    if reason == safe_open.REASON_NOT_FOUND:
        return f"Source file was not found: {folder_id}."
    if reason == safe_open.REASON_LINK:
        return f"Symbolic links are not followed for credential capture: {folder_id}."
    if reason == safe_open.REASON_NOT_REGULAR_FILE:
        return f"Source path is not a regular file: {folder_id}."
    if reason == safe_open.REASON_NOT_DIRECTORY:
        return f"A parent component on this path is not a folder: {folder_id}."
    if reason == safe_open.REASON_SEVERAL_LINKS:
        return f"Files with more than one hard link cannot be captured: {folder_id}."
    if reason == safe_open.REASON_TOO_LARGE:
        return f"The source file {folder_id} exceeds the maximum credential file size of {max_bytes} bytes."
    if reason == safe_open.REASON_UNSAFE_NAME:
        return f"The source file path contains an unsafe path component: {folder_id}."
    if reason == safe_open.REASON_ROOT_UNAVAILABLE:
        return f"The workspace folder for {folder_id} is unavailable."
    return f"The source file could not be opened safely: {folder_id}."


def _read_secret_file(
    located: LocatedTaskFile,
    *,
    max_bytes: int,
    credential_key: str,
) -> tuple[str, tuple[int, int, int, int]] | ToolResult:
    """Open once without following links, capture file identity, read once, and decode UTF-8."""

    try:
        with safe_open.opened_file(located.root, located.parts) as (descriptor, info):
            identity = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
            if info.st_size > max_bytes:
                return _refuse(
                    CAPTURE_FILE_TOO_LARGE,
                    f"The source file {located.folder_id} exceeds the maximum credential file size of {max_bytes} bytes.",
                    credential_key=credential_key,
                    folder_id=located.folder_id,
                    max_file_bytes=max_bytes,
                )
            with os.fdopen(os.dup(descriptor), "rb") as reader:
                raw_bytes = reader.read(max_bytes + 1)
    except UnsafePath as exc:
        return _refuse(
            _unsafe_path_code(exc.reason),
            _unsafe_path_message(exc.reason, located.folder_id, max_bytes=max_bytes),
            credential_key=credential_key,
            folder_id=located.folder_id,
        )
    except OSError as exc:
        return _refuse(
            CAPTURE_FILE_UNREADABLE,
            f"The source file {located.folder_id} could not be read: {exc.strerror or type(exc).__name__}.",
            credential_key=credential_key,
            folder_id=located.folder_id,
        )

    if len(raw_bytes) > max_bytes:
        return _refuse(
            CAPTURE_FILE_TOO_LARGE,
            f"The source file exceeds the maximum credential file size of {max_bytes} bytes.",
            credential_key=credential_key,
            max_file_bytes=max_bytes,
        )
    if not raw_bytes:
        return _refuse(
            CAPTURE_FILE_EMPTY,
            "The source file is empty and cannot be stored as a credential.",
            credential_key=credential_key,
        )
    if b"\x00" in raw_bytes:
        return _refuse(
            CAPTURE_FILE_INVALID_ENCODING,
            "The source file contains NUL bytes and cannot be stored as a text credential.",
            credential_key=credential_key,
        )
    try:
        # Fixed error message: never format UnicodeDecodeError, which embeds raw failing bytes.
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return _refuse(
            CAPTURE_FILE_INVALID_ENCODING,
            "The source file is not valid UTF-8 text and cannot be stored as a credential.",
            credential_key=credential_key,
        )
    secret_value = decoded.strip()
    if not secret_value:
        return _refuse(
            CAPTURE_FILE_EMPTY,
            "The source file contains only whitespace and cannot be stored as a credential.",
            credential_key=credential_key,
        )
    return secret_value, identity


def _find_person_links_for_credential(
    access_gate: BrokerAccessGate,
    *,
    team_id: str | None,
    person_id: str,
    credential_key: str,
) -> tuple[AccountLinkV1, ...] | ToolResult:
    """List the person's active account links pointing at ``credential_key``; fail closed on store errors."""

    if access_gate.links is None or not team_id:
        LOGGER.warning(
            "Refusing credential.capture_file because the broker access store is unavailable to check account links. "
            "event=credential_capture_links_check_unavailable credential_key=%s person_id=%s",
            credential_key,
            person_id,
        )
        return _refuse(
            CAPTURE_LINKS_CHECK_UNAVAILABLE,
            "The broker could not check whether your account links use this credential key because "
            "the access store is unavailable.",
            credential_key=credential_key,
        )
    try:
        matched = active_links_for_credential(
            access_gate.links,
            team_id,
            CredentialOwnerScope.user(person_id),
            credential_key,
        )
    except Exception as exc:  # noqa: BLE001 - SQLite, PostgreSQL, or store failures fail closed, not HTTP 500
        LOGGER.warning(
            "Refusing credential.capture_file because checking account links failed. "
            "event=credential_capture_links_check_failed credential_key=%s person_id=%s error=%s",
            credential_key,
            person_id,
            type(exc).__name__,
        )
        return _refuse(
            CAPTURE_LINKS_CHECK_UNAVAILABLE,
            f"The broker could not check whether your account links use this credential key ({type(exc).__name__}).",
            credential_key=credential_key,
        )
    return tuple(matched)


def _check_existing_credential(
    existing: CatalogCredential | None,
    *,
    credential_key: str,
    field_name: str,
    person_id: str,
) -> ToolResult | None:
    if existing is None:
        return None
    if credential_has_non_sealbox_source(existing):
        return _refuse(
            CAPTURE_EXTERNAL_SOURCE_KEY_REFUSED,
            f"Credential '{credential_key}' uses an external (non-Sealbox) source and cannot be "
            "replaced by credential.capture_file.",
            credential_key=credential_key,
        )
    if not is_agent_captured_for_person(existing, person_id):
        return _refuse(
            CAPTURE_PERSON_CREDENTIAL_REFUSED,
            f"Credential '{credential_key}' was not created by agent file capture for this person "
            "and cannot be replaced by an agent.",
            credential_key=credential_key,
        )
    existing_secret_fields = {
        name for name, field in existing.fields.items() if field.is_secret()
    }
    if existing_secret_fields != {field_name}:
        return _refuse(
            CAPTURE_FIELD_NAME_MISMATCH,
            f"Captured credential '{credential_key}' already uses field_name "
            f"{sorted(existing_secret_fields)!r}, not {field_name!r}; use the same field_name or a "
            "different credential_key.",
            credential_key=credential_key,
            existing_field_names=sorted(existing_secret_fields),
            requested_field_name=field_name,
        )
    return None


def _check_linked_injection_fields(
    access_gate: BrokerAccessGate,
    linked_accounts: Sequence[AccountLinkV1],
    *,
    credential_key: str,
    field_name: str,
) -> ToolResult | None:
    """Refuse before any write when ``field_name`` does not cover every linked tool's injection fields."""

    if not linked_accounts:
        return None
    required_by_tool: dict[str, tuple[str, ...]] = {}
    all_required: set[str] = set()
    for link in linked_accounts:
        fields_set = {item.field for item in link.injections if item.field}
        if link.purpose is LinkPurpose.ACCOUNT and link.tool_id in FIXED_CLI_FIELDS:
            fields_set.add(FIXED_CLI_FIELDS[link.tool_id])
        fields = tuple(sorted(fields_set))
        if fields:
            required_by_tool[link.tool_id] = fields
            all_required.update(fields)
    if not all_required or all_required <= {field_name}:
        return None

    required_fields = sorted(all_required)
    missing_fields = sorted(all_required - {field_name})
    mismatched_tools = sorted(
        tool_id
        for tool_id, fields in required_by_tool.items()
        if any(required_field != field_name for required_field in fields)
    )
    mismatched_names = [tool_display_name(access_gate, tool_id) for tool_id in mismatched_tools]
    tools_text = ", ".join(mismatched_names)
    if len(required_fields) == 1:
        expected = required_fields[0]
        message = (
            f"Credential key '{credential_key}' is linked to {tools_text}, which reads field "
            f"'{expected}' rather than '{field_name}'. Pass field_name='{expected}' so the linked "
            "tool can read the captured value, or use a different credential_key."
        )
    else:
        fields_text = ", ".join(required_fields)
        message = (
            f"Credential key '{credential_key}' is linked to {tools_text}, which require multiple "
            f"fields ({fields_text}) that a single-field credential.capture_file write cannot cover. "
            "Use a different credential_key or update the credential through the person's secure form."
        )
    return _refuse(
        CAPTURE_LINKED_FIELD_MISMATCH,
        message,
        credential_key=credential_key,
        requested_field_name=field_name,
        required_field_names=required_fields,
        missing_field_names=missing_fields,
        linked_tools=mismatched_tools,
    )


def _make_overwrite_guard(
    *,
    access_gate: BrokerAccessGate,
    validated: _ValidatedCaptureParams,
    capture_item_id: str,
    person_id: str,
    team_id: str | None,
    agent_type: str,
    now: datetime,
    plan_state: _CaptureNoticePlan,
) -> Callable[[CatalogCredential | None], ToolResult | None]:
    team_checked = False
    credential_key = validated.credential_key
    field_name = validated.field_name

    def _guard(existing: CatalogCredential | None) -> ToolResult | None:
        nonlocal team_checked
        # Check the team catalog only before writing to Sealbox (it lives in a
        # separate tenant and does not share Sealbox records with this person).
        if team_id and not team_checked:
            team_checked = True
            team_catalog = load_catalog(scope=CredentialOwnerScope.team(team_id))
            if credential_key in team_catalog.credentials:
                return _refuse(
                    CAPTURE_TEAM_KEY_REFUSED,
                    f"Credential key '{credential_key}' belongs to the team's credential store and "
                    "cannot be created or replaced by credential.capture_file.",
                    credential_key=credential_key,
                )
        existing_refusal = _check_existing_credential(
            existing,
            credential_key=credential_key,
            field_name=field_name,
            person_id=person_id,
        )
        if existing_refusal is not None:
            return existing_refusal

        # Read the person's active links on both Call 1 (pre-Sealbox-write: refuses before
        # any secret write if links cannot be read or field_name does not cover them) and
        # Call 2 (post-Sealbox-write, pre-catalog-commit: narrows the window where a link
        # is created during the Sealbox write, rolling back the fresh Sealbox record on
        # refusal or read failure). After commit, capture_file_credential re-reads links
        # once more so links added right at commit still receive the linked notice.
        linked_accounts = _find_person_links_for_credential(
            access_gate,
            team_id=team_id,
            person_id=person_id,
            credential_key=credential_key,
        )
        if isinstance(linked_accounts, ToolResult):
            return linked_accounts

        linked_field_refusal = _check_linked_injection_fields(
            access_gate,
            linked_accounts,
            credential_key=credential_key,
            field_name=field_name,
        )
        if linked_field_refusal is not None:
            return linked_field_refusal

        replaced = existing is not None
        planned_notice = _plan_capture_notice(
            access_gate,
            team_id=team_id or access_gate.team_id,
            person_id=person_id,
            agent_type=agent_type,
            validated=validated,
            capture_item_id=capture_item_id,
            now=now,
            replaced=replaced,
            linked_accounts=linked_accounts,
        )
        if isinstance(planned_notice, ToolResult):
            return planned_notice

        plan_state.replaced = replaced
        plan_state.linked_tools = tuple(link.tool_id for link in linked_accounts)
        plan_state.notice = planned_notice
        plan_state.pending_notice = (
            _pending_capture_notice_entry(
                planned_notice,
                person_id=person_id,
                credential_key=credential_key,
            )
            if linked_accounts and planned_notice is not None
            else None
        )
        return None

    return _guard


def _delete_source_file(
    located: LocatedTaskFile,
    *,
    expected_identity: tuple[int, int, int, int],
    credential_key: str,
    person_id: str,
) -> tuple[bool, str, str | None]:
    try:
        removed = safe_open.remove_file(
            located.root,
            located.parts,
            expected_identity=expected_identity,
        )
    except UnsafePath as exc:
        if exc.reason == safe_open.REASON_NOT_FOUND:
            LOGGER.info(
                "Captured credential was stored; its source file was already gone before deletion. "
                "event=credential_capture_source_already_gone credential_key=%s person_id=%s folder_id=%s",
                credential_key,
                person_id,
                located.folder_id,
            )
            return False, SOURCE_FILE_STATUS_ALREADY_GONE, "source_file_already_gone"
        LOGGER.warning(
            "Captured credential was stored, but its source file could not be removed safely. "
            "event=credential_capture_delete_failed credential_key=%s person_id=%s reason=%s",
            credential_key,
            person_id,
            exc.reason,
        )
        return False, SOURCE_FILE_STATUS_LEFT_IN_PLACE, exc.reason
    except OSError as exc:
        LOGGER.warning(
            "Captured credential was stored, but its source file could not be removed. "
            "event=credential_capture_delete_failed credential_key=%s person_id=%s error=%s",
            credential_key,
            person_id,
            type(exc).__name__,
        )
        return False, SOURCE_FILE_STATUS_LEFT_IN_PLACE, "delete_failed"
    if not removed:
        LOGGER.warning(
            "Captured credential was stored, but its source file changed after reading and was left in place. "
            "event=credential_capture_delete_skipped_changed credential_key=%s person_id=%s folder_id=%s",
            credential_key,
            person_id,
            located.folder_id,
        )
        return False, SOURCE_FILE_STATUS_CHANGED_AFTER_READ, "source_file_changed"
    return True, SOURCE_FILE_STATUS_DELETED, None


def _refresh_notice_plan_after_save(
    access_gate: BrokerAccessGate,
    *,
    team_id: str,
    person_id: str,
    agent_type: str,
    validated: _ValidatedCaptureParams,
    capture_item_id: str,
    now: datetime,
    plan_state: _CaptureNoticePlan,
) -> None:
    """Re-read the person's active links after the catalog commit to close the commit-race window.

    Never refuses after the commit: if re-reading links or rebuilding the notice
    fails, keeps the pre-save ``plan_state`` and logs a warning.
    """

    links_store = access_gate.links
    assert links_store is not None
    try:
        post_links = tuple(
            active_links_for_credential(
                links_store,
                team_id,
                CredentialOwnerScope.user(person_id),
                validated.credential_key,
            )
        )
    except Exception as exc:  # noqa: BLE001 - never refuse or undo after commit
        LOGGER.warning(
            "Captured credential was stored, but re-reading active account links after commit failed; "
            "using the pre-save linked tools for the capture notice. "
            "event=credential_capture_post_save_links_check_failed credential_key=%s person_id=%s error=%s",
            validated.credential_key,
            person_id,
            type(exc).__name__,
        )
        return

    post_tool_ids = tuple(link.tool_id for link in post_links)
    if post_tool_ids == plan_state.linked_tools:
        return

    rebuilt = _plan_capture_notice(
        access_gate,
        team_id=team_id,
        person_id=person_id,
        agent_type=agent_type,
        validated=validated,
        capture_item_id=capture_item_id,
        now=now,
        replaced=plan_state.replaced,
        linked_accounts=post_links,
    )
    if isinstance(rebuilt, ToolResult):
        LOGGER.warning(
            "Captured credential was stored, but rebuilding the capture notice from post-save links failed; "
            "using the pre-save notice. "
            "event=credential_capture_post_save_notice_build_failed credential_key=%s person_id=%s",
            validated.credential_key,
            person_id,
        )
        return

    previous_pending = plan_state.pending_notice
    plan_state.linked_tools = post_tool_ids
    plan_state.notice = rebuilt
    if post_links and rebuilt is not None:
        updated_pending = _pending_capture_notice_entry(
            rebuilt,
            person_id=person_id,
            credential_key=validated.credential_key,
        )
        plan_state.pending_notice = updated_pending
        try:
            CredentialCatalogStore(resolve_catalog_db_path()).put_pending_capture_notice(updated_pending)
        except Exception as exc:  # noqa: BLE001 - never undo a committed capture on queue sync failure
            LOGGER.warning(
                "Captured credential was stored, but updating the pending linked-capture notice failed. "
                "event=credential_capture_pending_notice_sync_failed credential_key=%s person_id=%s "
                "notice_id=%s error=%s",
                validated.credential_key,
                person_id,
                updated_pending.notice_id,
                type(exc).__name__,
            )
    else:
        plan_state.pending_notice = None
        if previous_pending is not None:
            try:
                CredentialCatalogStore(resolve_catalog_db_path()).remove_pending_capture_notice(
                    previous_pending.notice_id
                )
            except Exception as exc:  # noqa: BLE001 - never undo a committed capture on queue sync failure
                LOGGER.warning(
                    "Captured credential was stored, but clearing a superseded pending linked-capture notice failed. "
                    "event=credential_capture_pending_notice_clear_failed credential_key=%s person_id=%s "
                    "notice_id=%s error=%s",
                    validated.credential_key,
                    person_id,
                    previous_pending.notice_id,
                    type(exc).__name__,
                )


def _clear_pending_capture_notice(
    pending_notice_id: str,
    *,
    credential_key: str,
    person_id: str,
) -> None:
    try:
        CredentialCatalogStore(resolve_catalog_db_path()).remove_pending_capture_notice(pending_notice_id)
    except Exception as exc:  # noqa: BLE001 - delivered notice stays idempotent for janitor cleanup
        LOGGER.warning(
            "Captured credential notice was delivered, but clearing its pending marker failed; "
            "the janitor will clean it up without sending a duplicate. "
            "event=credential_capture_pending_notice_clear_failed credential_key=%s person_id=%s "
            "notice_id=%s error=%s",
            credential_key,
            person_id,
            pending_notice_id,
            type(exc).__name__,
        )


def _deliver_capture_notice(
    access_gate: BrokerAccessGate,
    notice: AccessNoticeV1 | None,
    *,
    credential_key: str,
    person_id: str,
    pending_notice_id: str | None = None,
) -> tuple[bool, str]:
    if notice is None:
        return False, NOTICE_STATUS_OFF
    links_store = access_gate.links
    assert links_store is not None
    try:
        delivered = bool(links_store.create_notice_if_absent(notice))
    except Exception as exc:  # noqa: BLE001 - never undo a committed capture on notice failure
        LOGGER.warning(
            "Captured credential was stored, but sending the Inbox notice failed. "
            "event=credential_capture_notice_failed credential_key=%s person_id=%s notice_id=%s "
            "retry_scheduled=%s error=%s",
            credential_key,
            person_id,
            notice.notice_id,
            pending_notice_id is not None,
            type(exc).__name__,
        )
        return False, NOTICE_STATUS_FAILED
    if not delivered:
        if pending_notice_id is not None:
            # A deterministic linked notice already exists in access_notices
            # (for example, delivered concurrently by the maintenance janitor).
            _clear_pending_capture_notice(
                pending_notice_id,
                credential_key=credential_key,
                person_id=person_id,
            )
            return True, NOTICE_STATUS_SENT
        LOGGER.warning(
            "Captured credential was stored, but the Inbox notice was not recorded. "
            "event=credential_capture_notice_not_recorded credential_key=%s person_id=%s notice_id=%s",
            credential_key,
            person_id,
            notice.notice_id,
        )
        return False, NOTICE_STATUS_FAILED
    if pending_notice_id is not None:
        _clear_pending_capture_notice(
            pending_notice_id,
            credential_key=credential_key,
            person_id=person_id,
        )
    return True, NOTICE_STATUS_SENT


def _plan_capture_notice(
    access_gate: BrokerAccessGate,
    *,
    team_id: str,
    person_id: str,
    agent_type: str,
    validated: _ValidatedCaptureParams,
    capture_item_id: str,
    now: datetime,
    replaced: bool,
    linked_accounts: Sequence[AccountLinkV1],
) -> AccessNoticeV1 | ToolResult | None:
    """Build and validate the Inbox notice pre-write so metadata errors never follow a commit.

    Captures affecting any of the person's active account links always produce a
    notice, even when ``notify_on_agent_capture`` is off.
    """

    if not linked_accounts and not notify_on_agent_capture_enabled():
        return None
    try:
        return _build_capture_notice(
            access_gate,
            team_id=team_id,
            person_id=person_id,
            agent_type=agent_type,
            validated=validated,
            capture_item_id=capture_item_id,
            now=now,
            replaced=replaced,
            linked_accounts=linked_accounts,
        )
    except ValidationError as exc:
        return _refuse(
            CAPTURE_INVALID_PARAMS,
            f"Could not construct the capture notice from the provided metadata: {exc.errors()[0]['msg']}.",
            credential_key=validated.credential_key,
        )


def _store_captured_secret(
    access_gate: BrokerAccessGate,
    validated: _ValidatedCaptureParams,
    secret_value: str,
    *,
    capture_item_id: str,
    person_id: str,
    team_id: str | None,
    agent_type: str,
    now: datetime,
    plan_state: _CaptureNoticePlan,
) -> ToolResult:
    # Every capture writes to a fresh Sealbox record name so a failed or
    # refused re-capture never mutates the previous record's value or TTL in
    # place, and re-capturing a transferred or renamed-instance capture works
    # cleanly. collect_credential only allows dropping the old record when the
    # existing row is this same person's own Sealbox-only agent capture.
    request_payload = {
        "credential_key": validated.credential_key,
        "display_name": validated.display_name,
        "purpose": validated.purpose,
        "store_target": "sealbox",
        "item_id": capture_item_id,
        "fields": [
            {
                "name": validated.field_name,
                "kind": "credential_file",
                "visibility": "secret",
                "value_source": CAPTURE_APPROVAL_SOURCE,
                "required": True,
            }
        ],
    }
    approval_record = {
        "status": CAPTURE_APPROVAL_STATUS,
        "source": CAPTURE_APPROVAL_SOURCE,
        "captured_by_agent_type": agent_type,
        "captured_for_person_id": person_id,
        "captured_at": format_utc_timestamp(now),
    }
    result = collect_credential(
        request_payload,
        {validated.field_name: secret_value},
        scope=CredentialOwnerScope.user(person_id),
        expires_at=validated.expires_at,
        allow_expiry_change=True,
        allow_drop_captured_for_person=person_id,
        overwrite_guard=_make_overwrite_guard(
            access_gate=access_gate,
            validated=validated,
            capture_item_id=capture_item_id,
            person_id=person_id,
            team_id=team_id,
            agent_type=agent_type,
            now=now,
            plan_state=plan_state,
        ),
        pending_capture_notice=lambda: plan_state.pending_notice,
        approval=approval_record,
        now=now,
    )
    if result.status == "success":
        return result
    content = dict(result.content or {})
    content["source_file_deleted"] = False
    error_text = str(result.error or "Failed to store captured credential.").strip()
    if content.get("partial_store_write") and "could not be removed" not in error_text.lower():
        error_text = (
            f"{error_text} Note: the earlier stored value is unchanged, but a copy of the new "
            "value could not be removed from Sealbox and will expire with its TTL."
        )
    if _FILE_LEFT_IN_PLACE_NOTE not in error_text:
        error_text = f"{error_text} {_FILE_LEFT_IN_PLACE_NOTE}"
    return ToolResult(status="error", error=error_text, content=content)


def capture_file_credential(
    params: Mapping[str, Any],
    *,
    context: ToolContext,
    access_gate: BrokerAccessGate | None = None,
    instance_root: str | None = None,
    now: datetime | None = None,
) -> ToolResult:
    """Store a task file's secret bytes as a temporary Sealbox credential for the verified person."""

    person_id = str(context.canonical_user_id or "").strip()
    principal_type = str(context.principal_type or "").strip().lower()
    if not person_id or principal_type != "user":
        return _refuse(
            CAPTURE_PERSON_REQUIRED,
            "credential.capture_file requires a verified person context and cannot run for system work.",
        )

    current_now = now if now is not None else datetime.now(timezone.utc)
    validated = _validate_params(params, now=current_now)
    if isinstance(validated, ToolResult):
        return validated

    agent_type = str(context.named_agent_type or context.agent_id or "agent").strip() or "agent"
    if access_gate is None:
        LOGGER.warning(
            "Refusing credential.capture_file because no BrokerAccessGate was provided. "
            "event=credential_capture_access_gate_missing credential_key=%s person_id=%s agent_type=%s",
            validated.credential_key,
            person_id,
            agent_type,
        )
        return _refuse(
            CAPTURE_ACCESS_GATE_REQUIRED,
            "credential.capture_file requires the broker access gate to enforce folder access.",
            credential_key=validated.credential_key,
        )

    team_id = str(access_gate.team_id or context.team_id or "").strip() or None

    resolved_root = instance_root if instance_root is not None else os.getenv("TEAM_INSTANCE_ROOT")
    try:
        located = locate_task_file(
            validated.path,
            instance_root=resolved_root,
            person_id=person_id,
        )
    except TaskFileRejected as exc:
        return _refuse(
            CAPTURE_PATH_OUTSIDE_SCOPE,
            str(exc),
            credential_key=validated.credential_key,
        )

    folder_refusal = _check_folder_access(
        access_gate,
        context,
        located,
        credential_key=validated.credential_key,
    )
    if folder_refusal is not None:
        return folder_refusal

    loaded = _read_secret_file(
        located,
        max_bytes=credential_max_file_bytes(),
        credential_key=validated.credential_key,
    )
    if isinstance(loaded, ToolResult):
        return loaded
    secret_value, file_identity = loaded

    capture_item_id = f"agent-capture:{validated.credential_key}:{secrets.token_hex(8)}"
    notice_plan = _CaptureNoticePlan()
    store_result = _store_captured_secret(
        access_gate,
        validated,
        secret_value,
        capture_item_id=capture_item_id,
        person_id=person_id,
        team_id=team_id,
        agent_type=agent_type,
        now=current_now,
        plan_state=notice_plan,
    )
    if store_result.status != "success":
        return store_result

    resolved_team_id = team_id or access_gate.team_id
    _refresh_notice_plan_after_save(
        access_gate,
        team_id=resolved_team_id,
        person_id=person_id,
        agent_type=agent_type,
        validated=validated,
        capture_item_id=capture_item_id,
        now=current_now,
        plan_state=notice_plan,
    )
    deleted, source_file_status, delete_reason = _delete_source_file(
        located,
        expected_identity=file_identity,
        credential_key=validated.credential_key,
        person_id=person_id,
    )
    notice_sent, notice_status = _deliver_capture_notice(
        access_gate,
        notice_plan.notice,
        credential_key=validated.credential_key,
        person_id=person_id,
        pending_notice_id=(
            notice_plan.pending_notice.notice_id
            if notice_plan.pending_notice is not None
            else None
        ),
    )

    LOGGER.info(
        "Stored captured file credential. event=credential_file_captured "
        "credential_key=%s field_name=%s person_id=%s agent_type=%s expires_at=%s "
        "replaced=%s linked_tools=%s source_file_deleted=%s source_file_status=%s "
        "notice_sent=%s notice_status=%s",
        validated.credential_key,
        validated.field_name,
        person_id,
        agent_type,
        validated.expires_at_iso,
        notice_plan.replaced,
        ",".join(notice_plan.linked_tools) or "none",
        deleted,
        source_file_status,
        notice_sent,
        notice_status,
    )

    already_gone = source_file_status == SOURCE_FILE_STATUS_ALREADY_GONE
    changed_after_read = source_file_status == SOURCE_FILE_STATUS_CHANGED_AFTER_READ
    result_content: dict[str, Any] = {
        "status": "credential_captured",
        "credential_key": validated.credential_key,
        "field_name": validated.field_name,
        "display_name": validated.display_name,
        "expires_at": validated.expires_at_iso,
        "replaced": notice_plan.replaced,
        "linked_tools": list(notice_plan.linked_tools),
        "write_source": store_result.content.get("write_source", "sealbox"),
        "stored_secret_fields": store_result.content.get("stored_secret_fields", [validated.field_name]),
        "metadata": store_result.content.get("metadata"),
        "source_file_deleted": deleted,
        "source_file_status": source_file_status,
        "source_file_already_gone": already_gone,
        "source_file_changed_after_read": changed_after_read,
        "notice_sent": notice_sent,
        "notice_status": notice_status,
    }
    if not deleted and delete_reason:
        result_content["source_file_delete_reason"] = delete_reason
    return ToolResult(status="success", content=result_content)


__all__ = [
    "CAPTURE_ACCESS_GATE_REQUIRED",
    "CAPTURE_APPROVAL_SOURCE",
    "CAPTURE_DISPLAY_NAME_MAX_CHARS",
    "CAPTURE_EXTERNAL_SOURCE_KEY_REFUSED",
    "CAPTURE_FIELD_NAME_MISMATCH",
    "CAPTURE_FILE_EMPTY",
    "CAPTURE_FILE_INVALID_ENCODING",
    "CAPTURE_FILE_NOT_FOUND",
    "CAPTURE_FILE_TOO_LARGE",
    "CAPTURE_FILE_UNREADABLE",
    "CAPTURE_FOLDER_ACCESS_DENIED",
    "CAPTURE_FOLDER_CHECK_UNAVAILABLE",
    "CAPTURE_INVALID_PARAMS",
    "CAPTURE_LINKED_FIELD_MISMATCH",
    "CAPTURE_LINKS_CHECK_UNAVAILABLE",
    "CAPTURE_NOT_REGULAR_FILE",
    "CAPTURE_PATH_OUTSIDE_SCOPE",
    "CAPTURE_PERSON_CREDENTIAL_REFUSED",
    "CAPTURE_PERSON_REQUIRED",
    "CAPTURE_PURPOSE_MAX_CHARS",
    "CAPTURE_SECRET_PARAM_REJECTED",
    "CAPTURE_SYMLINK_REFUSED",
    "CAPTURE_TEAM_KEY_REFUSED",
    "CAPTURE_TEAM_SCOPE_REFUSED",
    "CAPTURE_UNEXPECTED_PARAMS",
    "DEFAULT_CAPTURE_FIELD_NAME",
    "NOTICE_STATUS_FAILED",
    "NOTICE_STATUS_OFF",
    "NOTICE_STATUS_SENT",
    "SOURCE_FILE_STATUS_ALREADY_GONE",
    "SOURCE_FILE_STATUS_CHANGED_AFTER_READ",
    "SOURCE_FILE_STATUS_DELETED",
    "SOURCE_FILE_STATUS_LEFT_IN_PLACE",
    "capture_file_credential",
    "is_agent_captured_for_person",
]
