"""Open the current task's uploads by attachment id, for agent tools.

``inspect_user_attachment`` and ``load_local_media_for_model_context`` name a
person's uploads by ``attachment_id`` only. This module asks the trusted
resolver (``custom_agents.conversation_attachments``) which files the task the
tool call runs for may use, and where on this host their bytes are:

- the task is the tool call's bound task (``custom_tools.runtime_context``),
  read from the agent's task records, never from tool arguments;
- the task may use its own files (its request's, and those of guidance and
  answers it accepted, from its durable history) and, for a top-level task
  that works for its conversation's person, the files earlier turns of that
  conversation received (``TaskAttachments``). A delegated task (a worker's)
  uses only the files its delegation named;
- bytes are read only from below this host's upload folder (``state/uploads``):
  the record's path is resolved (links in it followed) and must lie inside it,
  and the file is then opened from that folder without following links
  (``locate_upload``, ``LocatedUpload``).

A file the task may not use, or whose bytes cannot be read here, comes back as
the tool result to return. Results describe files by their descriptive fields
(``storage.turn_attachments.attachment_summary``) and checksum: no storage
reference or path reaches the model, so a model neither sees nor supplies
where uploads are stored.

Tool results here use the statuses Strands and every model provider accept,
``success`` and ``error``; ``result`` in the payload names the outcome the
agent instructions refer to (``remote_copy_required``, ``upload_unavailable``).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from ua_kernel.agent_roles import AgentStoresHost

from ua_kernel.safe_open import REASON_NOT_FOUND, UnsafePath
from custom_agents.conversation_attachments import (
    INVENTORY_LIMIT,
    UNRECORDED_TURNS_NOTE,
    UPLOAD_CORRUPTED,
    UPLOAD_CORRUPTED_MESSAGE,
    UPLOAD_FILE_MISSING,
    UPLOAD_GONE_MESSAGE,
    UPLOAD_OUTSIDE_FOLDERS,
    UPLOAD_UNREADABLE,
    UPLOAD_UNREADABLE_MESSAGE,
    LocatedUpload,
    TaskAttachments,
    locate_upload,
    resolve_agent_blob_store,
)
from ua_kernel.ports.conversation import UnavailableUpload
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_tools.runtime_context import bound_task_id, get_agent_ref
from custom_transport.protocol1.blob_errors import (
    BlobCorrupted,
    BlobDeleted,
    BlobError,
    BlobNotFound,
    BlobTooLarge,
)
from storage.turn_attachments import attachment_summary

logger = logging.getLogger(__name__)

# ``result`` values of a by-id tool result that did not open the file.
RESULT_UNKNOWN_ATTACHMENT = "unknown_attachment_id"
RESULT_UPLOAD_UNAVAILABLE = "upload_unavailable"
RESULT_REMOTE_COPY_REQUIRED = "remote_copy_required"
RESULT_REFUSED = "refused"
# What an agent can do when an upload is not stored where it runs (no local
# copy, or another host). No agent tool copies files between hosts, and a file
# sent again is stored where the gateway stores uploads, the team lead's host,
# so asking for it again does not help a specialist elsewhere: the lead opens
# the file and does that part of the work itself.
REMOTE_COPY_NEXT_STEP = (
    "This file is not stored where this agent runs, and no agent tool can copy it here. A specialist says in its "
    "result that it could not open the file; the team lead opens it itself and does that part of the work. If the "
    "team lead gets this result, it tells the person the file cannot be opened here."
)


_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def tool_result(status: str, payload: dict[str, Any]) -> dict[str, Any]:
    """A Strands tool result with ``payload`` as UTF-8 JSON text (``status``: success or error).

    Uses ``ensure_ascii=False`` so non-Latin scripts (Cyrillic, CJK, etc.) stay
    compact instead of expanding into 6-character ``\\uXXXX`` escapes, and
    replaces any lone surrogates (for example from non-UTF-8 disk filenames)
    with ``U+FFFD`` so the text always encodes cleanly as UTF-8.
    """

    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    safe_rendered = _LONE_SURROGATE_RE.sub("\ufffd", rendered)
    return {"status": status, "content": [{"text": safe_rendered}]}


def described(attachment: UserTaskAttachment) -> dict[str, Any]:
    """How a by-id result names a file: its descriptive fields and checksum, never where it is stored."""

    return {**attachment_summary(attachment), "sha256": attachment.sha256}


def read_failed(attachment: UserTaskAttachment, exc: Exception) -> dict[str, Any]:
    """The error payload when an upload, or the copy of it written to the task's folder, fails.

    A deleted or missing ``UA1_BLOBS`` object gives ``upload_unavailable``, as one deleted
    before. A SHA-256 or size mismatch (``BlobCorrupted``) gives ``refused`` and logs the
    attachment id. Any other error comes from writing the copy into the task's own folder
    (``file_access``), whose text names only that folder.
    """

    logger.warning(
        "An upload could not be read or copied. event=attachment_read_failed attachment_id=%s error=%s",
        attachment.attachment_id,
        exc,
    )
    if isinstance(exc, (BlobDeleted, BlobNotFound)):
        return {
            "error": UPLOAD_GONE_MESSAGE,
            "result": RESULT_UPLOAD_UNAVAILABLE,
            "reason": UPLOAD_FILE_MISSING,
            "attachment": described(attachment),
        }
    if isinstance(exc, BlobCorrupted):
        return {
            "error": UPLOAD_CORRUPTED_MESSAGE,
            "result": RESULT_REFUSED,
            "reason": UPLOAD_CORRUPTED,
            "attachment": described(attachment),
        }
    if isinstance(exc, BlobTooLarge):
        return {
            "error": "This file is larger than the read limit.",
            "reason": "too_large",
            "attachment": described(attachment),
        }
    if isinstance(exc, BlobError):
        return {
            "error": UPLOAD_UNREADABLE_MESSAGE,
            "result": RESULT_UPLOAD_UNAVAILABLE,
            "reason": UPLOAD_UNREADABLE,
            "attachment": described(attachment),
        }
    if isinstance(exc, UnsafePath) and exc.reason == REASON_NOT_FOUND:
        return {
            "error": UPLOAD_GONE_MESSAGE,
            "result": RESULT_UPLOAD_UNAVAILABLE,
            "reason": exc.reason,
            "attachment": described(attachment),
        }
    if isinstance(exc, UnsafePath):
        return {
            "error": "This file could not be opened safely, so it was not read.",
            "reason": exc.reason,
            "attachment": described(attachment),
        }
    return {"error": str(exc), "attachment": described(attachment)}


def remote_copy_required(payload: dict[str, Any]) -> dict[str, Any]:
    """The result for an upload this host has no copy of (none on disk, or stored on another host).

    ``next_step`` says what the agent can actually do (``REMOTE_COPY_NEXT_STEP``).
    """

    return tool_result("error", {**payload, "result": RESULT_REMOTE_COPY_REQUIRED, "next_step": REMOTE_COPY_NEXT_STEP})


@dataclass(frozen=True)
class TaskUpload:
    """An upload the current task may use, and its bytes on this host."""

    attachment: UserTaskAttachment
    located: LocatedUpload


def open_task_upload(attachment_id: str) -> TaskUpload | dict[str, Any]:
    """The upload ``attachment_id`` names for the current tool call's task, or the tool result saying why not."""

    agent = get_agent_ref()
    wanted = str(attachment_id or "").strip()
    scope = TaskAttachments.for_task(
        getattr(agent, "task_manager", None),
        _task_info(agent),
        agent.stores.conversation_store if agent is not None else None,
        is_team_lead=bool(getattr(agent, "is_team_lead", False)),
    )
    found, _unknown = scope.find([wanted])
    if not found:
        return _not_in_scope(scope, wanted)
    attachment = found[0]
    blob_store, loop = resolve_agent_blob_store(agent)
    located = locate_upload(
        attachment,
        task_id=scope.task_id,
        conversation_id=scope.conversation_id,
        blob_store=blob_store,
        loop=loop,
    )
    if isinstance(located, UnavailableUpload):
        return _unavailable(attachment, located)
    return TaskUpload(attachment, located)


def _task_info(agent: AgentStoresHost | None) -> Any:
    """The record of the task the tool call runs for, or None outside a task's handling."""

    task_id = bound_task_id()
    get_task_info = getattr(getattr(agent, "task_manager", None), "get_task_info", None)
    if not task_id or not callable(get_task_info):
        return None
    return get_task_info(task_id)


def _not_in_scope(scope: TaskAttachments, attachment_id: str) -> dict[str, Any]:
    """The result for an id that is not a file the task may use: the files it may use instead."""

    logger.info(
        "An attachment id is not a file this task may use. "
        "event=attachment_id_not_available attachment_id=%s task_id=%s conversation_id=%s",
        attachment_id or "-",
        scope.task_id or "-",
        scope.conversation_id or "-",
    )
    payload: dict[str, Any] = {
        "error": (
            "This attachment_id is not a file this task may use. available_attachments lists the files it may "
            f"use, newest first (at most {INVENTORY_LIMIT})."
        ),
        "result": RESULT_UNKNOWN_ATTACHMENT,
        "attachment_id": attachment_id,
        "available_attachments": scope.choices(),
    }
    unrecorded: Optional[int] = scope.last_unrecorded_turn()
    if unrecorded is not None:
        payload["note"] = UNRECORDED_TURNS_NOTE.format(turn=unrecorded)
    return tool_result("error", payload)


def _unavailable(attachment: UserTaskAttachment, located: UnavailableUpload) -> dict[str, Any]:
    """The result for a file the task may use whose bytes cannot be read here (``locate_upload`` logged it).

    A deleted file and one this host cannot read are both ``upload_unavailable``:
    either way the person can send it again.
    """

    payload = {"attachment": described(attachment), "reason": located.reason, "error": located.message}
    if located.reason in {UPLOAD_FILE_MISSING, UPLOAD_UNREADABLE}:
        return tool_result("error", {**payload, "result": RESULT_UPLOAD_UNAVAILABLE})
    if located.reason in {UPLOAD_OUTSIDE_FOLDERS, UPLOAD_CORRUPTED}:
        return tool_result("error", {**payload, "result": RESULT_REFUSED})
    return remote_copy_required(payload)


__all__ = [
    "REMOTE_COPY_NEXT_STEP",
    "RESULT_REFUSED",
    "RESULT_REMOTE_COPY_REQUIRED",
    "RESULT_UNKNOWN_ATTACHMENT",
    "RESULT_UPLOAD_UNAVAILABLE",
    "TaskUpload",
    "described",
    "open_task_upload",
    "read_failed",
    "remote_copy_required",
    "tool_result",
]
