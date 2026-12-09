"""The files a conversation turn received, as the conversation store keeps them.

Each turn row (``conversation_task_links``) keeps its files in the
``attachments_json`` column: a JSON list of full ``UserTaskAttachment``
records, one per ``attachment_id``, in the order they arrived (the request's
own files first, then files sent with guidance or answers while it ran).

Only trusted runtime code writes them, from the gateway's records on the task's
messages. The full records include where the bytes are stored, so they leave
the store only through ``list_turn_attachments`` for trusted callers. Generic
turn reads, which reach models through prompts and conversation tools, carry
the descriptive fields only (``TURN_ATTACHMENT_SUMMARY_FIELDS``).

A NULL or ``[]`` list only means no files are recorded. Whether all of the
turn's request files are recorded is kept apart, in the row's
``attachments_recorded`` marker. ``append_turn`` sets it: 1 when it
records all the files sent with the request (none included), 0 when some or
all of them were not kept at admission
(``custom_agents.conversation_attachments.admit_request_files``). The one
other writer is the adapter-host files upgrade step
(``instance_upgrades.adapter_host_files``, through
``ConversationRepository.relocate_turn_attachment``), which sets it to 0 on a
turn whose file it drops because the file could not be moved. A turn
saved before turns kept their files reads 0 as well. Files sent to a turn
later (guidance, answers) are merged into its list without changing the
marker, so a turn marked 0 can list kept request files and later files while
the missing request files stay unknown. The marker is a column of its own,
not a list encoding, so readers keep using the plain list. Models are told
the difference, so they do not read such a turn as one that received only
the files it lists: turn reads carry ``attachments_recorded`` and the
prompt's file list names the latest such turn
(``last_turn_without_file_records``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from custom_messages.contracts.attachments_v1 import UserTaskAttachment

# The most files the prompt lists, an error offers as choices, a conversation
# slice shows per turn and a delegation may name (approved bound). Defined here,
# beside the summaries, so model contracts (``structured_llm_messages``) can use
# it without importing the runtime's resolver (``conversation_attachments``).
INVENTORY_LIMIT = 20
# The fields of a file record a model may see: no storage references, no checksum.
TURN_ATTACHMENT_SUMMARY_FIELDS = (
    "attachment_id",
    "filename",
    "content_type",
    "kind",
    "size_bytes",
    "created_at",
    "caption",
)


# Every dumped file record (``UserTaskAttachment``) has this field and no other
# message contract does. It says where the bytes are, so it marks a file record.
_STORAGE_REFS_FIELD = "storage_refs"
# ``TaskSteering.attachments``: the files a held guidance copy carries.
_STEERING_ATTACHMENTS_FIELD = "attachments"


def _summary_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    return {field: record.get(field) for field in TURN_ATTACHMENT_SUMMARY_FIELDS}


def attachment_summary(attachment: UserTaskAttachment) -> dict[str, Any]:
    """The descriptive fields of one file record, without where it is stored."""

    return _summary_fields(attachment.model_dump(mode="json"))


def summarize_file_records(value: Any) -> Any:
    """A copy of ``value`` with every file record in it reduced to ``attachment_summary``'s fields.

    For views that show a model stored values holding file records, such as
    task history ``details``. The history keeps full records, because trusted
    code reads where the bytes are from them (``TaskAttachments``) and a
    restart rebuilds held guidance from its stored copy, so those views filter
    what they show instead. A file record is any mapping with
    ``storage_refs``, which every dumped ``UserTaskAttachment`` has. Other
    mappings, lists and tuples are copied with their items filtered; ``value``
    is not changed.
    """

    if isinstance(value, Mapping):
        if _STORAGE_REFS_FIELD in value:
            return _summary_fields(value)
        return {key: summarize_file_records(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [summarize_file_records(item) for item in value]
    return value


@dataclass(frozen=True)
class TurnAttachment:
    """One file a conversation turn received, with the turn it belongs to."""

    turn_index: int
    task_id: str
    attachment: UserTaskAttachment

    def summary(self) -> dict[str, Any]:
        """Descriptive fields and the turn's ids; never storage references."""

        return {**attachment_summary(self.attachment), "turn_index": self.turn_index, "task_id": self.task_id}


def encode_turn_attachments(attachments: Sequence[UserTaskAttachment]) -> str:
    return json.dumps([attachment.model_dump(mode="json") for attachment in attachments])


def decode_turn_attachments(
    raw: Any,
    *,
    logger: logging.Logger,
    conversation_id: str,
    task_id: str,
) -> list[UserTaskAttachment]:
    """The records stored in one turn's column; unreadable entries are logged and skipped.

    Only this module's encoder writes the column, so an unreadable value is a
    defect worth a warning, not a normal state.
    """

    if raw in (None, ""):
        return []
    try:
        items = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        logger.warning(
            "event=conversation_turn_attachments_unreadable conversation_id=%s task_id=%s reason=invalid_json",
            conversation_id,
            task_id,
        )
        return []
    if not isinstance(items, list):
        logger.warning(
            "event=conversation_turn_attachments_unreadable conversation_id=%s task_id=%s reason=not_a_list",
            conversation_id,
            task_id,
        )
        return []
    records: list[UserTaskAttachment] = []
    for position, item in enumerate(items):
        try:
            records.append(UserTaskAttachment.model_validate(item))
        except ValidationError:
            attachment_id = item.get("attachment_id") if isinstance(item, dict) else None
            logger.warning(
                "event=conversation_turn_attachment_unreadable conversation_id=%s task_id=%s position=%d "
                "attachment_id=%s",
                conversation_id,
                task_id,
                position,
                attachment_id,
            )
    return records


def merge_unique(
    existing: Sequence[UserTaskAttachment],
    incoming: Iterable[UserTaskAttachment],
    *,
    logger: logging.Logger,
    conversation_id: str,
    task_id: str,
) -> tuple[list[UserTaskAttachment], int]:
    """``existing`` followed by the incoming records whose ids it lacks, and how many were added.

    The first record for an id wins. A later record with the same id but other
    details is not saved and is logged: the gateway gives each upload its own
    id, so a different record under a known id is an anomaly, not an update.
    """

    merged = list(existing)
    by_id = {attachment.attachment_id: attachment for attachment in merged}
    added = 0
    for attachment in incoming:
        known = by_id.get(attachment.attachment_id)
        if known is None:
            merged.append(attachment)
            by_id[attachment.attachment_id] = attachment
            added += 1
        elif known != attachment:
            logger.warning(
                "event=conversation_turn_attachment_conflict conversation_id=%s task_id=%s attachment_id=%s "
                "kept=first_record",
                conversation_id,
                task_id,
                attachment.attachment_id,
            )
    return merged, added


def merge_stored_turn_attachments(
    raw: Any,
    incoming: Iterable[UserTaskAttachment],
    *,
    logger: logging.Logger,
    conversation_id: str,
    task_id: str,
) -> tuple[str, int]:
    """Append incoming records whose ids are not already present in ``raw``, keeping existing list entries intact.

    When ``raw`` is a JSON list, existing entries (including entries from an
    earlier schema that an upgrade step may concurrently relocate or drop) are
    preserved untouched; only genuinely new ``attachment_id`` records are
    appended. When ``raw`` is empty or invalid JSON, a fresh list is written.
    """

    existing_items = _stored_list(raw)
    if existing_items is None:
        # Log the unreadable stored value if non-empty, then build a fresh list.
        decode_turn_attachments(raw, logger=logger, conversation_id=conversation_id, task_id=task_id)
        merged, added = merge_unique((), incoming, logger=logger, conversation_id=conversation_id, task_id=task_id)
        return encode_turn_attachments(merged), added

    raw_items = list(existing_items)
    seen_ids: set[str] = set()
    valid_by_id: dict[str, UserTaskAttachment] = {}
    for item in raw_items:
        if isinstance(item, dict) and isinstance(item.get("attachment_id"), str):
            seen_ids.add(item["attachment_id"])
            try:
                parsed = UserTaskAttachment.model_validate(item)
            except ValidationError:
                continue
            valid_by_id.setdefault(parsed.attachment_id, parsed)

    added = 0
    for attachment in incoming:
        if attachment.attachment_id not in seen_ids:
            raw_items.append(attachment.model_dump(mode="json"))
            seen_ids.add(attachment.attachment_id)
            valid_by_id[attachment.attachment_id] = attachment
            added += 1
        else:
            known = valid_by_id.get(attachment.attachment_id)
            if known is not None and known != attachment:
                logger.warning(
                    "event=conversation_turn_attachment_conflict conversation_id=%s task_id=%s attachment_id=%s "
                    "kept=first_record",
                    conversation_id,
                    task_id,
                    attachment.attachment_id,
                )
    return json.dumps(raw_items), added



@dataclass(frozen=True)
class LegacyLocalAttachment:
    """One 0.9.13 attachment entry carrying a local path, used only by the one-time upgrade step."""

    attachment_id: str
    sha256: str
    local_path: str | None


def _parse_legacy_local_attachment(item: Any) -> LegacyLocalAttachment | None:
    if not isinstance(item, dict):
        return None
    attachment_id = item.get("attachment_id")
    sha256 = item.get("sha256")
    refs = item.get(_STORAGE_REFS_FIELD)
    if not isinstance(attachment_id, str) or not attachment_id or not isinstance(sha256, str) or not isinstance(refs, list):
        return None
    local_path: str | None = None
    for ref in refs:
        if isinstance(ref, dict) and ref.get("storage_type") == "local":
            raw_path = ref.get("path")
            if isinstance(raw_path, str) and raw_path:
                local_path = raw_path
                break
    return LegacyLocalAttachment(attachment_id=attachment_id, sha256=sha256, local_path=local_path)


def decode_legacy_local_attachments(
    raw: Any,
    *,
    logger: logging.Logger,
    conversation_id: str,
    task_id: str,
) -> list[LegacyLocalAttachment]:
    """Decode 0.9.13 turn attachment entries (including ``storage_type="local"``) for upgrade steps only."""

    if raw in (None, ""):
        return []
    try:
        items = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        logger.warning(
            "event=conversation_turn_attachments_unreadable conversation_id=%s task_id=%s reason=invalid_json",
            conversation_id,
            task_id,
        )
        return []
    if not isinstance(items, list):
        logger.warning(
            "event=conversation_turn_attachments_unreadable conversation_id=%s task_id=%s reason=not_a_list",
            conversation_id,
            task_id,
        )
        return []
    records: list[LegacyLocalAttachment] = []
    for position, item in enumerate(items):
        parsed = _parse_legacy_local_attachment(item)
        if parsed is not None:
            records.append(parsed)
        else:
            attachment_id = item.get("attachment_id") if isinstance(item, dict) else None
            logger.warning(
                "event=conversation_turn_attachment_unreadable conversation_id=%s task_id=%s position=%d "
                "attachment_id=%s",
                conversation_id,
                task_id,
                position,
                attachment_id,
            )
    return records


def decode_legacy_steering_attachments(raw: Any) -> list[LegacyLocalAttachment] | None:
    """Decode attachments from a 0.9.13 held-guidance ``steering_json`` copy for upgrade steps only.

    Returns ``None`` when the stored JSON is unreadable so the caller can log it and leave it alone.
    """

    if not isinstance(raw, (str, bytes)):
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    raw_items = payload.get(_STEERING_ATTACHMENTS_FIELD)
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        return None
    records: list[LegacyLocalAttachment] = []
    for item in raw_items:
        parsed = _parse_legacy_local_attachment(item)
        if parsed is None:
            return None
        records.append(parsed)
    return records


def relocate_turn_attachment(raw: Any, attachment_id: str, local_path: str | None) -> str | None:
    """One turn's column with ``attachment_id``'s entries moved to ``local_path``, or removed when it is None.

    For the upgrade step that moves files out of the adapter host's transfer
    folder (``instance_upgrades.adapter_host_files``). It edits the
    stored JSON, not decoded records, so every other entry, an unreadable one
    included, is kept exactly as stored: only the matching entries' local
    storage references change. Returns None when nothing changes (no entry
    has that id, they already point there, or the value is not a list), so
    the caller writes nothing.
    """

    items = _stored_list(raw)
    if items is None or not any(_has_id(item, attachment_id) for item in items):
        return None
    if local_path is None:
        return json.dumps([item for item in items if not _has_id(item, attachment_id)])
    changed = [_point_at(item, local_path) for item in items if _has_id(item, attachment_id)]
    return json.dumps(items) if any(changed) else None


def relocate_steering_attachment(raw: Any, attachment_id: str, local_path: str) -> str | None:
    """A held guidance's stored ``TaskSteering`` with ``attachment_id``'s entries moved to ``local_path``.

    For the same upgrade step, on the gateway's held guidance copies
    (``gateway_held_guidance.steering_json``), which the gateway signs again
    at each send, so a rewritten path is the one it signs. Like
    ``relocate_turn_attachment`` it edits the stored JSON: only the matching
    entries' local storage references change, every other field is kept as
    stored, and the result is written in the compact form the gateway's
    ``model_dump_json`` writes. Returns None when nothing changes (no entry
    has that id, they already point there, or the value is not a steering
    object with a list of files).
    """

    try:
        steering = json.loads(raw) if isinstance(raw, (str, bytes)) else None
    except json.JSONDecodeError:
        return None
    items = steering.get(_STEERING_ATTACHMENTS_FIELD) if isinstance(steering, dict) else None
    if not isinstance(items, list):
        return None
    changed = [_point_at(item, local_path) for item in items if _has_id(item, attachment_id)]
    return json.dumps(steering, ensure_ascii=False, separators=(",", ":")) if any(changed) else None


def _stored_list(raw: Any) -> list[Any] | None:
    try:
        items = json.loads(raw) if raw not in (None, "") else []
    except (TypeError, json.JSONDecodeError):
        return None
    return items if isinstance(items, list) else None


def _has_id(item: Any, attachment_id: str) -> bool:
    return isinstance(item, dict) and item.get("attachment_id") == attachment_id


def _point_at(item: dict[str, Any], local_path: str) -> bool:
    """Set the stored record's local storage references to ``local_path``; whether any changed."""

    local_refs = [
        ref for ref in item.get(_STORAGE_REFS_FIELD) or [] if isinstance(ref, dict) and ref.get("storage_type") == "local"
    ]
    changed = [ref for ref in local_refs if ref.get("path") != local_path]
    for ref in changed:
        ref["path"] = local_path
    return bool(changed)

class NewestFilesFirst:
    """Picks a conversation's files from its turns, given newest turn first.

    Within a turn the file that arrived last comes first. Each id is kept once,
    with the newest turn that recorded it. ``attachment_ids`` keeps only those
    ids; ``limit`` stops after that many files. ``done`` says when reading
    older turns can stop.
    """

    def __init__(self, *, attachment_ids: Collection[str] | None = None, limit: int | None = None) -> None:
        self._wanted = None if attachment_ids is None else set(attachment_ids)
        self._limit = limit
        self._seen: set[str] = set()
        self.found: list[TurnAttachment] = []

    @property
    def done(self) -> bool:
        if self._limit is not None and len(self.found) >= self._limit:
            return True
        return self._wanted is not None and self._seen >= self._wanted

    def add_turn(self, turn_index: int, task_id: str, attachments: Sequence[UserTaskAttachment]) -> None:
        """Add one turn's files, given in the order they arrived."""

        for attachment in reversed(attachments):
            if self.done:
                return
            if attachment.attachment_id in self._seen:
                continue
            if self._wanted is not None and attachment.attachment_id not in self._wanted:
                continue
            self._seen.add(attachment.attachment_id)
            self.found.append(TurnAttachment(turn_index=turn_index, task_id=task_id, attachment=attachment))
