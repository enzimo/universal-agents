"""Bounded inspection tools for user-provided task attachments.

Uploads are named by ``attachment_id``: the runtime decides which files the
task may use (its own and, for a top-level task, its conversation's earlier
files) and reads them only from this host's upload folder
(``custom_tools.task_uploads``); results by id never show where they are
stored. A file named by path is checked and read once through the agent file
library (``custom_tools.file_access``), and the inspection works on those
bytes, so a link swapped in afterwards changes nothing.
"""

from __future__ import annotations

import logging
import mimetypes
import shutil
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional

from strands import tool
from strands.types.tools import ToolContext

from access_control.call_arg_rules.common import parse_bool_arg, validate_start_char
from custom_agents.conversation_attachments import (
    UPLOAD_FILE_MISSING,
    UPLOAD_GONE_MESSAGE,
)
from custom_tools import file_access
from custom_tools.document_conversion import (
    REASON_SOURCE_DELETED,
    convert_document_to_markdown,
)
from custom_tools.document_reading import (
    TEXT_CONTENT_TYPES,
    classify_document,
    page_markdown,
    page_text,
)
from custom_tools.runtime_context import get_agent_ref
from custom_tools.task_uploads import (
    RESULT_UPLOAD_UNAVAILABLE,
    TaskUpload,
    described,
    open_task_upload,
    read_failed,
    tool_result,
)
from custom_tools.tool_stop import tracked_tool_call
from custom_tools.workspace_scope import current_workspace_scope
from custom_transport.protocol1.blob_errors import BlobDeleted, BlobError, BlobNotFound
from old_file_cleanup import remove_converted_document_cache
from runtime_settings.runtime_paths import resolve_runtime_instance_root
from ua_kernel.instance_layout import PERSON_UPLOADS_DIRNAME, InstanceLayout

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 6000
HARD_MAX_CHARS = 12000
DEFAULT_MAX_LINES = 80
HARD_MAX_LINES = 200
# Inspection reads the whole file once; larger files return metadata only.
MAX_INSPECTED_BYTES = 64 * 1024 * 1024


def _safe_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _path_summary(path: Path, size_bytes: Optional[int] = None) -> Dict[str, Any]:
    """How a by-path result names the file: the workspace path the caller gave, resolved."""

    content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return {
        "attachment_id": None,
        "filename": path.name,
        "content_type": content_type,
        "kind": _kind_for_content_type(content_type),
        "size_bytes": size_bytes,
        "sha256": None,
        "path": str(path),
    }


def _kind_for_content_type(content_type: str) -> str:
    normalized = str(content_type or "").split(";", 1)[0].strip().lower()
    if normalized.startswith("image/"):
        return "image"
    if normalized.startswith("audio/"):
        return "audio"
    if normalized.startswith("video/"):
        return "video"
    if normalized.startswith("text/") or normalized in TEXT_CONTENT_TYPES:
        return "document"
    return "other"


def _converted_documents_dir() -> Optional[Path]:
    """Instance-private cache folder for converted documents, or None when no instance root is configured."""

    agent = get_agent_ref()
    if agent is None:
        return None
    root = resolve_runtime_instance_root(
        instance_root=getattr(agent, "instance_root", None),
        bootstrap_config=dict(getattr(agent, "bootstrap_config", {}) or {}),
        instance_config_path=getattr(agent, "instance_config_path", None),
        workspace_dir=getattr(agent, "workspace_dir", None),
    )
    if not root:
        return None
    return InstanceLayout.at(root).converted_documents_dir


def _evict_upload_cache_quietly(source: _Source) -> None:
    if source.upload is None or source.copy is not None:
        return
    cache_dir = _converted_documents_dir()
    if cache_dir is None:
        return
    sha = str(source.upload.attachment.sha256 or "").strip().lower()
    if not sha:
        return
    try:
        remove_converted_document_cache(cache_dir, sha)
    except (OSError, ValueError) as exc:
        logger.warning(
            "Could not evict converted-document cache after missing upload read. "
            "event=attachment_converted_cache_evict_failed attachment_id=%s error=%s",
            source.upload.attachment.attachment_id,
            exc,
        )


def _copy_into_task_folder(upload: TaskUpload) -> Path:
    """Copy an upload the task may use into the task's own folder, where shell and Python can reach it."""

    attachment, located = upload.attachment, upload.located
    home = current_workspace_scope().home
    name = Path(str(attachment.filename or located.path.name)).name or located.path.name
    target = home / PERSON_UPLOADS_DIRNAME / f"{attachment.attachment_id}_{name}"
    with located.reader() as reader, file_access.writable(target) as (location, writer):
        shutil.copyfileobj(reader, writer, length=1024 * 1024)
    return location.path


@tool(context=True)
def inspect_user_attachment(
    attachment_id: str = "",
    path: str = "",
    start_char: Any = 0,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
    copy_to_workspace: bool = False,
    tool_context: ToolContext | None = None,
) -> Dict[str, Any]:
    """
    Inspect a file the person sent, or a file in this task's folders, in parts without returning raw bytes.

    Name a file the person sent by its `attachment_id`. Ids are listed in the
    prompt (this request's files and earlier files in this conversation), in
    guidance or answers that came with files, and by
    get_conversation_context_slice. A delegated task can open only the files
    its delegation gave it. Use `path` only for a file in this task's folders.

    Text, PDF, Office, OpenDocument, RTF, and EPUB files return bounded text
    or Markdown parts with `start_char`, `end_char`, `total_chars`, and
    `next_start_char` (pass `next_start_char` as `start_char` to read the next
    part). Long truncated documents include a short heading `outline` with
    `start_char` offsets on the first part. Office and PDF conversion runs
    inside the code sandbox; scanned image-only PDFs are not OCRed. Images,
    audio, video, and other binary files return metadata only.

    When a file cannot be opened, `result` says why: `unknown_attachment_id`,
    `upload_unavailable`, or `remote_copy_required` (see `next_step`). Set
    `copy_to_workspace=true` with an `attachment_id` to copy the file into
    `uploads/` in this task's folder (`workspace_path` in the result) for
    shell or Python processing.
    """
    try:
        offset = validate_start_char(start_char)
    except ValueError as exc:
        return tool_result("error", {"error": str(exc)})
    clean_attachment_id = str(attachment_id or "").strip()
    copy_requested = parse_bool_arg(copy_to_workspace, default=False)
    if copy_requested and not clean_attachment_id:
        return tool_result("error", {"error": "copy_to_workspace needs an attachment_id."})
    requested_chars = _safe_int(max_chars, default=DEFAULT_MAX_CHARS, minimum=1, maximum=HARD_MAX_CHARS)
    requested_lines = _safe_int(max_lines, default=DEFAULT_MAX_LINES, minimum=1, maximum=HARD_MAX_LINES)
    resolved_attachment_id = clean_attachment_id
    if clean_attachment_id:
        from custom_agents.label_intent import LabelIntentError, resolve_target_reference
        from custom_agents.work_ledger import LABEL_KIND_ATTACHMENT

        agent = get_agent_ref()
        if agent is not None:
            try:
                resolved_attachment_id = resolve_target_reference(
                    agent,
                    clean_attachment_id,
                    expected_kind=LABEL_KIND_ATTACHMENT,
                    require_open=False,
                )
            except LabelIntentError as exc:
                return tool_result(
                    exc.code,
                    {"error": str(exc), "valid_labels": list(exc.valid_labels)},
                )
    source = _source(resolved_attachment_id, path)
    if isinstance(source, dict):
        return source
    summary = source.summary()
    content_type = str(summary.get("content_type") or mimetypes.guess_type(source.path.name)[0] or "")
    payload: Dict[str, Any] = {"attachment": summary, "bytes_returned_inline": 0, "binary_bytes_included": False}
    if source.upload is None:
        payload["local_path"] = str(source.path)  # the path the caller named, in the task's folders
    if copy_requested and source.upload is not None:
        try:
            copied = _copy_into_task_folder(source.upload)
        except (OSError, file_access.PathPolicyError, BlobError) as exc:
            if isinstance(exc, (BlobDeleted, BlobNotFound)):
                _evict_upload_cache_quietly(source)
            return _read_failed(source, exc)
        payload["workspace_path"] = str(copied)
        # Inspect the copy: the same bytes, still readable if the upload is deleted meanwhile.
        source = replace(source, copy=copied)
    try:
        inspection = _inspection(
            source,
            content_type,
            start_char=offset,
            max_chars=requested_chars,
            max_lines=requested_lines,
            tool_context=tool_context,
        )
    except (OSError, file_access.PathPolicyError, BlobError) as exc:
        if isinstance(exc, (BlobDeleted, BlobNotFound)):
            _evict_upload_cache_quietly(source)
        return _read_failed(source, exc)
    if inspection.get("kind") == "conversion_error" and inspection.get("reason") == REASON_SOURCE_DELETED:
        return tool_result(
            "error",
            {
                "error": UPLOAD_GONE_MESSAGE,
                "result": RESULT_UPLOAD_UNAVAILABLE,
                "reason": UPLOAD_FILE_MISSING,
                "attachment": source.summary(),
            },
        )
    payload["inspection"] = inspection
    return tool_result("success", payload)


# Keep start_char declared as an integer in the LLM tool schema while using `Any`
# in the signature so Strands' Pydantic input model does not coerce bool/str/float
# inputs before validate_start_char rejects them identically to the access planner.
inspect_user_attachment.tool_spec["inputSchema"]["json"]["properties"]["start_char"]["type"] = "integer"


@dataclass(frozen=True)
class _Source:
    """The file to inspect: an upload the task may use (by id) or a file in the task's folders (by path).

    ``path`` is where the bytes are; it is shown only for a file named by path.
    ``copy`` is the upload's copy in the task's folder once
    ``copy_to_workspace`` made it; the inspection then reads the copy.
    """

    path: Path
    size_bytes: int
    upload: Optional[TaskUpload] = None
    copy: Optional[Path] = None

    def summary(self) -> Dict[str, Any]:
        if self.upload is not None:
            return described(self.upload.attachment)
        return _path_summary(self.path, self.size_bytes)

    def read(self, *, max_bytes: int) -> bytes:
        """The bytes, read once: an upload from its upload folder, a file or a copy through the agent file library."""

        if self.copy is not None:
            return file_access.read_bytes(self.copy, max_bytes=max_bytes)[1]
        if self.upload is not None:
            return self.upload.located.read_bytes(max_bytes=max_bytes)
        return file_access.read_bytes(self.path, max_bytes=max_bytes)[1]


def _source(attachment_id: str, path: str) -> _Source | Dict[str, Any]:
    """The file to inspect, or the tool result that explains why there is none."""

    if attachment_id:
        upload = open_task_upload(attachment_id)
        if isinstance(upload, dict):
            return upload
        return _Source(upload.located.path, upload.located.size_bytes, upload)
    if not path:
        return tool_result("error", {"error": "Provide attachment_id or path."})
    try:
        location, entry = file_access.status(path)
    except Exception as exc:
        return tool_result("error", {"error": str(exc), "path": path})
    if entry is None or not stat.S_ISREG(entry.st_mode):
        # A path names a file in this task's own folders: missing or a folder, it is not a person's upload.
        return tool_result("error", {"error": "Local file is unavailable.", "path": str(location.path)})
    return _Source(location.path, entry.st_size)


def _read_failed(source: _Source, exc: Exception) -> Dict[str, Any]:
    """The result when the file could not be read or copied; an upload's error never shows where it is stored.

    Once the upload was copied, an error comes from reading the copy in the
    task's own folder: it names only that folder and keeps ``workspace_path``,
    so the copy is never lost behind an error that asks for the file again.
    """

    if source.copy is not None:
        return tool_result(
            "error", {"error": str(exc), "attachment": source.summary(), "workspace_path": str(source.copy)}
        )
    if source.upload is None:
        return tool_result("error", {"error": str(exc), "path": str(source.path)})
    return tool_result("error", read_failed(source.upload.attachment, exc))


def _convert_with_optional_stop(
    data: bytes,
    *,
    staging_extension: str,
    is_pdf: bool,
    cache_dir: Optional[Path],
    verify_source_live: Any,
    tool_context: ToolContext | None,
) -> Any:
    if tool_context is not None:
        with tracked_tool_call(tool_context, "inspect_user_attachment") as tool_stop:
            return convert_document_to_markdown(
                data,
                staging_extension=staging_extension,
                is_pdf=is_pdf,
                cache_dir=cache_dir,
                cancel_event=tool_stop.event if tool_stop is not None else None,
                on_spawn=(
                    tool_stop.process_group_recorder("inspect_user_attachment")
                    if tool_stop is not None
                    else None
                ),
                verify_source_live=verify_source_live,
            )
    return convert_document_to_markdown(
        data,
        staging_extension=staging_extension,
        is_pdf=is_pdf,
        cache_dir=cache_dir,
        verify_source_live=verify_source_live,
    )


def _inspection(
    source: _Source,
    content_type: str,
    *,
    start_char: int = 0,
    max_chars: int,
    max_lines: int,
    tool_context: ToolContext | None = None,
) -> Dict[str, Any]:
    """A bounded text or converted Markdown part, read once; metadata only for anything else."""

    prelim = classify_document(filename=source.path.name, content_type=content_type)
    if prelim.mode == "metadata_only":
        return {
            "kind": "metadata_only",
            "message": "Binary attachment metadata returned. Raw bytes and base64 are intentionally omitted.",
        }
    if source.size_bytes > MAX_INSPECTED_BYTES:
        return {
            "kind": "metadata_only",
            "message": f"The file is larger than {MAX_INSPECTED_BYTES} bytes, so only its metadata is returned.",
        }
    data = source.read(max_bytes=MAX_INSPECTED_BYTES)
    # Re-classify with the leading bytes so plain-text files with legacy OLE suffixes
    # (such as README.doc or gettext .pot) stay plain text while real OLE binaries convert.
    classification = classify_document(
        filename=source.path.name,
        content_type=content_type,
        header=data[:8],
    )
    if classification.mode == "text":
        return {
            "kind": "text_excerpt",
            **page_text(
                data,
                start_char=start_char,
                max_chars=max_chars,
                max_lines=max_lines,
                content_type=content_type,
                suffix=source.path.suffix,
            ),
        }

    verify_live = (
        source.upload.located.is_live
        if source.upload is not None and source.copy is None
        else None
    )
    conversion = _convert_with_optional_stop(
        data,
        staging_extension=classification.staging_extension,
        is_pdf=classification.is_pdf,
        cache_dir=_converted_documents_dir(),
        verify_source_live=verify_live,
        tool_context=tool_context,
    )
    if not conversion.ok:
        return conversion.to_error_inspection()
    logger.info(
        "Document converted for inspection. event=document_conversion_completed "
        "format=%s cached=%s",
        classification.format_name,
        conversion.cached,
    )
    return {
        "kind": "converted_markdown",
        "format": classification.format_name,
        **page_markdown(
            conversion.markdown,
            start_char=start_char,
            max_chars=max_chars,
            is_pdf=classification.is_pdf,
        ),
    }
