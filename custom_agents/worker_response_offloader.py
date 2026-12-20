"""Automatic offloading of oversized delegated worker responses into ArtifactRepository.

Keeps TeamLead's prompt context bounded by storing oversized delegated worker
answer payloads in ``state/tool_results`` using the standard v1 manifest format
readable by ``inspect_tool_result_artifact`` and registering them in
``ArtifactRepository`` bound to the parent task and verified person owner.

The offload directory path is keyed deterministically by
``(parent_task_id, subtask_id, content_sha256)`` without a timestamp so
re-deliveries before terminal state reuse the same folder and artifact record
idempotently. Provenance taint flags are captured from durable task provenance
at offload time (failing closed when provenance is unavailable) and written to
both the manifest and artifact metadata so later artifact inspection preserves
external-content taint accurately.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Union

from custom_agents.token_estimation import count_text_tokens, estimate_tokens, truncate_to_token_budget
from custom_agents.turn_provenance import peek_unpersisted_taint
from storage.artifact_repository import (
    ArtifactRepository,
    REF_KIND_TASK,
    RETENTION_TASK,
)

logger = logging.getLogger(__name__)

WORKER_RESPONSE_ARTIFACT_KIND = "worker_response"
WORKER_RESPONSE_TOOL_NAME = "worker_response"
OFFLOADED_WORKER_RESPONSE_MARKER = '"offloaded_worker_response": true'
DEFAULT_WORKER_RESPONSE_MAX_INLINE_TOKENS = 1500
DEFAULT_WORKER_RESPONSE_SUMMARY_TOKENS = 350
DEFAULT_WORK_LEDGER_ANSWER_PREVIEW_CHARS = 1200


@dataclass(frozen=True)
class WorkerResponseProvenance:
    """Durable external-content provenance captured when offloading a worker answer."""

    external_content_tainted: bool
    provenance_recorded_clean: bool
    taint_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class OffloadedWorkerResponse:
    """Result of offloading an oversized worker answer into artifact storage."""

    artifact_id: Optional[str]
    artifact_dir: str
    artifact_manifest_path: str
    summary_text: str
    replacement_answer_text: str
    original_chars: int
    original_tokens: int
    content_sha256: str
    provenance: WorkerResponseProvenance

    def handle_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "artifact_dir": self.artifact_dir,
            "artifact_manifest_path": self.artifact_manifest_path,
            "original_chars": self.original_chars,
            "original_tokens": self.original_tokens,
            "content_sha256": self.content_sha256,
            "external_content_tainted": self.provenance.external_content_tainted,
            "provenance_recorded_clean": self.provenance.provenance_recorded_clean,
            "taint_sources": list(self.provenance.taint_sources),
        }


def _safe_slug(value: str, *, fallback: str = "unknown") -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value or "").strip()).strip("-._")
    return (slug or fallback)[:80]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)


def is_offloaded_worker_response_text(text: Optional[str]) -> bool:
    """Whether ``text`` is already a compact offloaded worker-response replacement."""
    cleaned = str(text or "")
    return OFFLOADED_WORKER_RESPONSE_MARKER in cleaned


def _count_tokens(model: Any, text: str) -> int:
    if model is not None and callable(getattr(model, "count_tokens", None)):
        return count_text_tokens(model, text)
    return estimate_tokens(text)


def should_offload_worker_response(
    answer_text: Optional[str],
    *,
    max_inline_tokens: int = DEFAULT_WORKER_RESPONSE_MAX_INLINE_TOKENS,
    model: Any = None,
) -> bool:
    """Return True when ``answer_text`` exceeds the inline token ceiling for TeamLead."""
    raw = str(answer_text or "")
    if not raw.strip():
        return False
    if is_offloaded_worker_response_text(raw):
        return False
    limit = max(1, int(max_inline_tokens))
    return _count_tokens(model, raw) > limit


def deterministic_worker_response_dir(
    artifact_root: Union[str, Path],
    *,
    parent_task_id: str,
    subtask_id: str,
    content_sha256: str,
) -> tuple[Path, Path]:
    """Compute the deterministic ``(artifact_dir, manifest_path)`` without a timestamp."""
    root = Path(artifact_root).expanduser().resolve()
    parent_slug = _safe_slug(parent_task_id, fallback="no_parent_task")
    subtask_slug = _safe_slug(subtask_id, fallback="subtask")
    short_hash = _safe_slug(content_sha256[:16], fallback="digest")
    artifact_dir = root / parent_slug / f"worker_response_{subtask_slug}_{short_hash}"
    return artifact_dir, artifact_dir / "manifest.json"


def resolve_subtask_provenance(
    conversation_store: Any,
    *,
    subtask_id: str,
    parent_task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    logger_: Optional[logging.Logger] = None,
) -> WorkerResponseProvenance:
    """Read durable provenance for a worker subtask, failing closed when unknown or unreadable."""
    log = logger_ or logger
    lookup_ids: list[str] = []
    for candidate in (subtask_id, root_task_id, parent_task_id):
        cleaned = str(candidate or "").strip()
        if cleaned and cleaned not in lookup_ids:
            lookup_ids.append(cleaned)

    if not lookup_ids:
        return WorkerResponseProvenance(
            external_content_tainted=True,
            provenance_recorded_clean=False,
            taint_sources=("worker_response:provenance_unverified",),
        )

    latched = peek_unpersisted_taint(lookup_ids)
    tainted = bool(latched)
    recorded_clean = False
    taint_sources: set[str] = set(latched)

    if conversation_store is None:
        return WorkerResponseProvenance(
            external_content_tainted=True,
            provenance_recorded_clean=False,
            taint_sources=tuple(sorted(taint_sources) or ["worker_response:provenance_unavailable"]),
        )

    batch_getter = getattr(conversation_store, "get_tasks_provenance_taint", None)
    single_getter = getattr(conversation_store, "get_task_provenance_taint", None)
    rows_by_id: Mapping[str, Mapping[str, Any]] = {}
    try:
        if callable(batch_getter):
            rows_by_id = batch_getter(lookup_ids) or {}
        elif callable(single_getter):
            collected: dict[str, Mapping[str, Any]] = {}
            for tid in lookup_ids:
                row = single_getter(tid)
                if isinstance(row, Mapping):
                    collected[tid] = row
            rows_by_id = collected
        else:
            return WorkerResponseProvenance(
                external_content_tainted=True,
                provenance_recorded_clean=False,
                taint_sources=tuple(sorted(taint_sources) or ["worker_response:provenance_unavailable"]),
            )
    except Exception as exc:
        log.warning(
            "Failed to read durable provenance while offloading worker response; failing closed to tainted. "
            "event=worker_response_provenance_read_failed subtask_id=%s parent_task_id=%s error=%s",
            subtask_id,
            parent_task_id or "-",
            exc,
        )
        return WorkerResponseProvenance(
            external_content_tainted=True,
            provenance_recorded_clean=False,
            taint_sources=tuple(sorted(taint_sources) or ["worker_response:provenance_read_failed"]),
        )

    for row in rows_by_id.values():
        if not isinstance(row, Mapping):
            continue
        if bool(row.get("external_content_tainted")):
            tainted = True
        if bool(row.get("recorded_clean")):
            recorded_clean = True
        for src in row.get("taint_sources") or ():
            clean_src = str(src or "").strip()
            if clean_src:
                taint_sources.add(clean_src)

    if tainted:
        return WorkerResponseProvenance(
            external_content_tainted=True,
            provenance_recorded_clean=False,
            taint_sources=tuple(sorted(taint_sources)[:64] or ["worker_response:external_tainted"]),
        )
    if recorded_clean:
        return WorkerResponseProvenance(
            external_content_tainted=False,
            provenance_recorded_clean=True,
            taint_sources=(),
        )
    return WorkerResponseProvenance(
        external_content_tainted=True,
        provenance_recorded_clean=False,
        taint_sources=("worker_response:provenance_unverified",),
    )


def _build_compact_summary(
    answer_text: str,
    *,
    summary_tokens: int,
    model: Any = None,
) -> str:
    budget = max(40, int(summary_tokens))
    def estimate(text: str) -> int:
        return _count_tokens(model, text)
    if estimate(answer_text) <= budget:
        return answer_text
    head_budget = max(24, int(budget * 0.65))
    tail_budget = max(16, budget - head_budget - 12)
    head = truncate_to_token_budget(answer_text, max_tokens=head_budget, estimate=estimate).rstrip()
    tail_chars = max(120, tail_budget * 4)
    raw_tail = answer_text[-tail_chars:].lstrip() if len(answer_text) > tail_chars else ""
    tail = (
        truncate_to_token_budget(raw_tail, max_tokens=tail_budget, estimate=estimate).strip()
        if raw_tail
        else ""
    )
    if tail and tail not in head:
        return f"{head}\n...\n{tail}"
    return head


def offload_worker_response(
    answer_text: str,
    *,
    artifact_root: Union[str, Path],
    parent_task_id: str,
    subtask_id: str,
    team_id: str,
    agent_id: str,
    named_agent_type: Optional[str] = None,
    conversation_id: Optional[str] = None,
    owner_person_id: Optional[str] = None,
    worker_agent_id: Optional[str] = None,
    worker_agent_type: Optional[str] = None,
    root_task_id: Optional[str] = None,
    artifact_repository: Optional[ArtifactRepository] = None,
    conversation_store: Any = None,
    provenance_override: Optional[WorkerResponseProvenance] = None,
    max_inline_tokens: int = DEFAULT_WORKER_RESPONSE_MAX_INLINE_TOKENS,
    summary_tokens: int = DEFAULT_WORKER_RESPONSE_SUMMARY_TOKENS,
    model: Any = None,
    logger_: Optional[logging.Logger] = None,
) -> Optional[OffloadedWorkerResponse]:
    """Offload an oversized worker response into ``state/tool_results`` and ``ArtifactRepository``."""
    log = logger_ or logger
    raw_text = str(answer_text or "")
    if not should_offload_worker_response(raw_text, max_inline_tokens=max_inline_tokens, model=model):
        return None

    clean_parent_id = str(parent_task_id or "").strip()
    clean_subtask_id = str(subtask_id or "").strip()
    clean_team_id = str(team_id or "").strip()
    clean_agent_id = str(agent_id or "").strip()
    clean_owner_id = str(owner_person_id or "").strip()
    clean_conv_id = str(conversation_id or "").strip() or None

    raw_bytes = raw_text.encode("utf-8")
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    original_tokens = _count_tokens(model, raw_text)
    provenance = provenance_override or resolve_subtask_provenance(
        conversation_store,
        subtask_id=clean_subtask_id,
        parent_task_id=clean_parent_id,
        root_task_id=root_task_id,
        logger_=log,
    )

    artifact_dir, manifest_path = deterministic_worker_response_dir(
        artifact_root,
        parent_task_id=clean_parent_id,
        subtask_id=clean_subtask_id,
        content_sha256=content_sha256,
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)

    block_path = artifact_dir / "block_0.txt"
    _atomic_write_bytes(block_path, raw_bytes)
    blocks = [
        {
            "index": 0,
            "content_type": "text/plain",
            "path": str(block_path),
            "bytes": len(raw_bytes),
            "chars": len(raw_text),
            "sha256": content_sha256,
        }
    ]
    manifest = {
        "manifest_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reason": "worker_response_exceeded_inline_limit",
        "artifact_kind": WORKER_RESPONSE_ARTIFACT_KIND,
        "task_id": clean_parent_id or None,
        "subtask_id": clean_subtask_id or None,
        "conversation_id": clean_conv_id,
        "team_id": clean_team_id or None,
        "agent_id": clean_agent_id or None,
        "named_agent_type": str(named_agent_type or "").strip() or None,
        "worker_agent_id": str(worker_agent_id or "").strip() or None,
        "worker_agent_type": str(worker_agent_type or "").strip() or None,
        "tool_name": WORKER_RESPONSE_TOOL_NAME,
        "tool_use_id": clean_subtask_id or "worker_response",
        "original_tokens": original_tokens,
        "original_chars": len(raw_text),
        "max_inline_tokens": max(1, int(max_inline_tokens)),
        "content_sha256": content_sha256,
        "external_content_tainted": provenance.external_content_tainted,
        "provenance_recorded_clean": provenance.provenance_recorded_clean,
        "taint_sources": list(provenance.taint_sources),
        "blocks": blocks,
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_bytes = manifest_text.encode("utf-8")
    _atomic_write_bytes(manifest_path, manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    artifact_id: Optional[str] = None
    if artifact_repository is not None and clean_team_id:
        try:
            row = artifact_repository.register_artifact(
                team_id=clean_team_id,
                storage_path=str(manifest_path),
                owner_canonical_user_id=clean_owner_id,
                owner_agent_id=clean_agent_id,
                source_task_id=clean_parent_id,
                source_conversation_id=clean_conv_id or "",
                source_tool_name=WORKER_RESPONSE_TOOL_NAME,
                source_tool_use_id=clean_subtask_id,
                artifact_kind=WORKER_RESPONSE_ARTIFACT_KIND,
                sha256=manifest_sha,
                media_type="application/json",
                size_bytes=len(manifest_bytes) + len(raw_bytes),
                retention_class=RETENTION_TASK,
                metadata={
                    "artifact_dir": str(artifact_dir),
                    "block_count": 1,
                    "subtask_id": clean_subtask_id,
                    "worker_agent_id": str(worker_agent_id or "").strip(),
                    "worker_agent_type": str(worker_agent_type or "").strip(),
                    "content_sha256": content_sha256,
                    "external_content_tainted": provenance.external_content_tainted,
                    "provenance_recorded_clean": provenance.provenance_recorded_clean,
                    "taint_sources": list(provenance.taint_sources),
                },
                initial_refs=((REF_KIND_TASK, clean_parent_id),) if clean_parent_id else (),
            )
            artifact_id = row.artifact_id
        except Exception as exc:
            log.warning(
                "Failed to register offloaded worker-response artifact in ArtifactRepository; "
                "saved file remains readable on disk. event=worker_response_artifact_register_failed "
                "parent_task_id=%s subtask_id=%s path=%s error=%s",
                clean_parent_id or "-",
                clean_subtask_id or "-",
                manifest_path,
                exc,
            )

    summary_text = _build_compact_summary(raw_text, summary_tokens=summary_tokens, model=model)
    replacement_payload = {
        "offloaded_worker_response": True,
        "status": "offloaded",
        "subtask_id": clean_subtask_id,
        "artifact_id": artifact_id,
        "artifact_manifest_path": str(manifest_path),
        "artifact_dir": str(artifact_dir),
        "original_chars": len(raw_text),
        "original_tokens": original_tokens,
        "summary": summary_text,
        "message": (
            "The delegated worker response exceeded the inline prompt limit and was saved as an artifact. "
            "Inspect specific sections with inspect_tool_result_artifact(manifest_path=..., action=...) "
            "or forward the complete verbatim worker answer to the person with forward_subtask."
        ),
    }
    replacement_answer_text = json.dumps(replacement_payload, indent=2, sort_keys=True)
    log.info(
        "Offloaded oversized delegated worker response to artifact storage. "
        "event=worker_response_offloaded parent_task_id=%s subtask_id=%s artifact_id=%s "
        "original_tokens=%s original_chars=%s tainted=%s manifest=%s",
        clean_parent_id or "-",
        clean_subtask_id or "-",
        artifact_id or "-",
        original_tokens,
        len(raw_text),
        provenance.external_content_tainted,
        manifest_path,
    )
    return OffloadedWorkerResponse(
        artifact_id=artifact_id,
        artifact_dir=str(artifact_dir),
        artifact_manifest_path=str(manifest_path),
        summary_text=summary_text,
        replacement_answer_text=replacement_answer_text,
        original_chars=len(raw_text),
        original_tokens=original_tokens,
        content_sha256=content_sha256,
        provenance=provenance,
    )


def format_bounded_work_ledger_answer(
    result_answer: Mapping[str, Any],
    *,
    offload_handle: Optional[Mapping[str, Any]] = None,
    max_chars: int = DEFAULT_WORK_LEDGER_ANSWER_PREVIEW_CHARS,
) -> dict[str, Any]:
    """Return a bounded read view of a WorkLedger ``result_answer`` without mutating stored data."""
    out = dict(result_answer)
    raw_text = out.get("text")
    limit = max(200, int(max_chars))
    if isinstance(raw_text, str) and len(raw_text) > limit:
        preview = raw_text[:limit].rstrip() + f"\n...[truncated {len(raw_text) - limit} chars]"
        out["text"] = preview
        out["text_truncated"] = True
        out["original_chars"] = len(raw_text)
    if isinstance(offload_handle, Mapping) and offload_handle.get("artifact_manifest_path"):
        out["artifact_manifest_path"] = str(offload_handle["artifact_manifest_path"])
        if offload_handle.get("artifact_id"):
            out["artifact_id"] = str(offload_handle["artifact_id"])
    return out


__all__ = [
    "DEFAULT_WORKER_RESPONSE_MAX_INLINE_TOKENS",
    "DEFAULT_WORKER_RESPONSE_SUMMARY_TOKENS",
    "DEFAULT_WORK_LEDGER_ANSWER_PREVIEW_CHARS",
    "OFFLOADED_WORKER_RESPONSE_MARKER",
    "OffloadedWorkerResponse",
    "WORKER_RESPONSE_ARTIFACT_KIND",
    "WORKER_RESPONSE_TOOL_NAME",
    "WorkerResponseProvenance",
    "deterministic_worker_response_dir",
    "format_bounded_work_ledger_answer",
    "is_offloaded_worker_response_text",
    "offload_worker_response",
    "resolve_subtask_provenance",
    "should_offload_worker_response",
]
