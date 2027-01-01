"""Backend-neutral repository boundary for durable conversation-thread persistence."""

from __future__ import annotations

from storage.sql_dialect import POSTGRES, SqlDialect, table_exists

import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Iterator, Optional, Protocol

from ua_kernel.conversation_delivery_states import (
    MODEL_VISIBLE_TIMER_DELIVERY_STATES,
)
from ua_kernel.context_profile_constants import (
    SYSTEM_AUTOMATION_DELIVERY_MODES,
    TEAM_LEAD_AGENT_TYPE,
    WORKER_CONVERSATION_PREFIX,
)
from ua_kernel.redaction import redact_text
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.system_schedules import MEMORY_REVIEW_DELIVERY_MODE
from id_generation import new_id
from topic_tags import (
    SCOPE_KIND_PERSONAL,
    TAG_KIND_MANUAL,
    TAG_KIND_PRECEDENCE,
    TAG_KIND_SEMANTIC,
    TAG_KIND_STRUCTURAL,
    TOPIC_TAG_MAX,
    TURN_SIGNAL_CARRIER_STATUS,
    TURN_SIGNAL_CARRIER_TAG,
    TopicTagInputError,
    VALID_SCOPE_KINDS,
    VALID_TAG_KINDS,
    expand_search_filter_tags,
    is_noisy_structural_tag,
    is_structural_tag,
    normalize_tag_for_kind,
    normalize_topic_tag,
    normalize_topic_tags,
    sanitize_turn_signal_flags,
)
from storage.delegated_task_repository import OPEN_DELEGATED_STATUSES
from storage.operation_outcomes import (
    CommandOutcome, StoredOutcome, ensure_outcome_table, stored_outcome, save_refusal, purge_expired,
)
from storage.protocol1_replay_ledger import (
    ReplayAdmission,
    ReplayStatus,
    admit_once,
    ensure_replay_ledger_table,
)

from .artifact_repository import (
    PROTECTED_ARTIFACT_STATES,
    REF_KIND_CONTEXT_EPOCH,
    REF_KIND_TASK,
    RETENTION_TASK,
    ArtifactInputError,
    classify_and_bind_artifact_references_by_paths_in_tx,
    extract_artifact_paths_from_payload,
    normalize_storage_path,
    register_artifact_in_tx,
    release_artifact_references_for_targets_in_tx,
    resolve_candidate_storage_paths,
)
from .config import StorageSettings
from .postgres_connection import (
    CONVERSATION_TAG_WRITE_LOCK_KEY,
    ensure_storage_parent_dir,
)
from .repository_base import (
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from .row_codecs import utc_now_iso
from .schema_setup import begin_schema_setup
from .table_columns import ensure_column
from .turn_attachments import (
    NewestFilesFirst,
    TurnAttachment,
    attachment_summary,
    decode_turn_attachments,
    encode_turn_attachments,
    merge_stored_turn_attachments,
    merge_unique,
)

# Maximum number of context epochs retained per conversation (newest kept).
MAX_CONTEXT_EPOCHS_PER_CONVERSATION = 20

_UNSET: Any = object()


def thread_subject_preview(text: Optional[str], *, max_chars: int = 160) -> Optional[str]:
    """Redact secrets before cutting a thread's subject preview to ``max_chars``."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    redacted = redact_text(cleaned).strip()
    if not redacted:
        return None
    return redacted[: max(1, int(max_chars))] or None


def _strip_inactive_artifact_paths(value: Any, inactive_paths: set[str]) -> Any:
    """Remove references to inactive/purged artifact paths from structured epoch payloads."""
    if not inactive_paths or value is None:
        return value
    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            if isinstance(item, str):
                try:
                    if normalize_storage_path(item) in inactive_paths:
                        continue
                except ArtifactInputError:
                    pass
                cleaned_list.append(item)
            elif isinstance(item, dict):
                path_val = item.get("artifact_manifest_path") or item.get("storage_path") or item.get("manifest_path")
                if isinstance(path_val, str):
                    try:
                        if normalize_storage_path(path_val) in inactive_paths:
                            continue
                    except ArtifactInputError:
                        pass
                cleaned_list.append(_strip_inactive_artifact_paths(item, inactive_paths))
            else:
                cleaned_list.append(_strip_inactive_artifact_paths(item, inactive_paths))
        return cleaned_list
    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for k, v in value.items():
            if k in {"artifact_manifest_path", "storage_path", "manifest_path"} and isinstance(v, str):
                try:
                    if normalize_storage_path(v) in inactive_paths:
                        continue
                except ArtifactInputError:
                    pass
            cleaned_dict[k] = _strip_inactive_artifact_paths(v, inactive_paths)
        return cleaned_dict
    return value


class ContextEpochConflictError(RuntimeError):
    """Raised when a compare-and-swap epoch or delta write sees a newer epoch revision."""


CONTEXT_EPOCH_SELECT_COLUMNS = """
    context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id, trigger, status,
    through_turn_index, preserved_suffix_start_turn, latest_task_id,
    summary_json, summary_markdown, rehydration_manifest_json,
    source_lengths_before_json, source_lengths_after_json,
    pre_compact_estimated_tokens, post_compact_estimated_tokens,
    compactor_type, created_by_agent_id, created_at, updated_at, error_text,
    base_snapshot_sha256, base_snapshot_json, delta_rev, deltas_json,
    snapshot_revision, topic_states_json, quality_degraded,
    verification_report_json, rebake_required, rebake_reason
"""

WORKING_BRIEF_SELECT_COLUMNS = """
    lineage_key, owner_agent_id, task_id, root_task_id, conversation_id,
    team_id, owner_canonical_user_id, context_epoch_id, base_snapshot_sha256,
    active_topic, brief_json, brief_markdown, delta_rev, estimated_tokens,
    created_at, updated_at
"""


def _normalize_created_at_filter(
    value: Optional[str],
    *,
    boundary: str,
) -> tuple[Optional[str], Optional[datetime], Optional[str]]:
    raw_value = str(value or "").strip()
    if not raw_value:
        return None, None, None

    try:
        parsed = datetime.fromisoformat(raw_value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"Invalid {boundary} filter {raw_value!r}. Use an ISO-8601 timestamp or YYYY-MM-DD date."
        ) from exc

    is_date_only = "T" not in raw_value and " " not in raw_value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)

    if boundary == "created_before":
        if is_date_only:
            parsed = parsed + timedelta(days=1)
        return parsed.isoformat(), parsed, "<"
    return parsed.isoformat(), parsed, ">="


def enum_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    return getattr(value, "value", value)


def is_memory_review_turn(
    turn: Optional[Mapping[str, Any]] = None,
    *,
    owner_named_agent_type: Optional[str] = None,
    delivery_mode: Optional[str] = None,
) -> bool:
    """Return True when a turn is a memory-review turn, decided by trusted runtime fields only."""
    if turn is not None:
        owner = turn.get("owner_named_agent_type")
        mode = turn.get("delivery_mode")
    else:
        owner = owner_named_agent_type
        mode = delivery_mode
    return (
        owner == MEMORY_REVIEW_AGENT_TYPE
        or mode == MEMORY_REVIEW_DELIVERY_MODE
    )


def _memory_review_initial_status(
    *,
    memory_review_status: Optional[str],
    requester_type: Optional[str],
    owner_named_agent_type: Optional[str],
    delivery_mode: Optional[str],
) -> str:
    explicit_status = enum_value(memory_review_status)
    if explicit_status:
        if explicit_status not in VALID_TURN_MEMORY_REVIEW_STATUSES:
            raise ValueError(f"Invalid memory_review_status: {explicit_status}")
        return explicit_status

    requester_value = enum_value(requester_type)
    if requester_value is not None and requester_value != "user_req":
        return TURN_MEMORY_REVIEW_IGNORED
    if is_memory_review_turn(
        owner_named_agent_type=owner_named_agent_type,
        delivery_mode=delivery_mode,
    ):
        return TURN_MEMORY_REVIEW_IGNORED
    return TURN_MEMORY_REVIEW_UNREVIEWED


def _is_memory_review_source_turn(turn: dict[str, Any]) -> bool:
    if turn.get("task_status") != "completed":
        return False
    requester_type = enum_value(turn.get("requester_type"))
    if requester_type is not None and requester_type != "user_req":
        return False
    if is_memory_review_turn(turn):
        return False
    return True


def default_synopsis() -> dict[str, Any]:
    return {
        "goals": [],
        "decisions": [],
        "rationales": [],
        "constraints": [],
        "active_assumptions": [],
        "important_facts": [],
        "tool_results": [],
        "artifacts": [],
        "rejected_approaches": [],
        "open_risks": [],
        "open_questions": [],
        "current_state": "",
        "next_step_intent": "",
        "summary_markdown": "",
    }


def _json_loads(raw_value: Any, default: Any) -> Any:
    if raw_value in (None, ""):
        return default
    try:
        return json.loads(raw_value)
    except (TypeError, json.JSONDecodeError):
        return default


TURN_MEMORY_REVIEW_UNREVIEWED = "unreviewed"
TURN_MEMORY_REVIEW_QUEUED = "review_queued"
TURN_MEMORY_REVIEW_REVIEWED = "reviewed"
TURN_MEMORY_REVIEW_FAILED = "review_failed"
TURN_MEMORY_REVIEW_IGNORED = "ignored"

MEMORY_REVIEW_AGENT_TYPE = "MemReviewAgent"
MEMORY_REVIEW_PROMPT_PREFIX = "Review the queued memory job below."


def _exclude_memory_review_turns_sql(table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    return f"""
                  AND COALESCE({prefix}owner_named_agent_type, '') <> '{MEMORY_REVIEW_AGENT_TYPE}'
                  AND COALESCE({prefix}delivery_mode, '') <> '{MEMORY_REVIEW_DELIVERY_MODE}'
"""


_TERMINAL_TURN_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
_TERMINAL_TURN_STATUSES_SQL = "('completed', 'failed', 'cancelled')"
_TERMINAL_TAINT_ORIGINS_SQL = "('', 'external_tainted', 'unknown')"
_SEARCH_CANDIDATE_BATCH_SIZE = 200
_SEARCH_CANDIDATE_MAX_SCAN = 2000


def _compact_two_line_synopsis(text: Any, *, max_chars: int = 240) -> str:
    """Redact credentials first, then collapse to at most two non-empty lines within max_chars."""
    redacted = redact_text(str(text or ""))
    raw_lines = [
        " ".join(line.split())
        for line in redacted.splitlines()
        if line.strip()
    ]
    if not raw_lines:
        return ""
    joined = "\n".join(raw_lines[:2])
    if len(joined) <= max_chars:
        return joined
    return joined[: max(0, max_chars - 1)].rstrip() + "…"


def _date_range_label(created_at: Any, updated_at: Any) -> str:
    start = str(created_at or "").strip()[:10]
    end = str(updated_at or "").strip()[:10]
    if start and end and start != end:
        return f"{start}..{end}"
    return end or start or ""


def _memory_review_eligible_turn_sql(table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    return (
        f"\n                  AND ({prefix}requester_type IS NULL OR {prefix}requester_type = 'user_req')"
        + _exclude_memory_review_turns_sql(table_alias=table_alias)
    )
VALID_TURN_MEMORY_REVIEW_STATUSES = {
    TURN_MEMORY_REVIEW_UNREVIEWED,
    TURN_MEMORY_REVIEW_QUEUED,
    TURN_MEMORY_REVIEW_REVIEWED,
    TURN_MEMORY_REVIEW_FAILED,
    TURN_MEMORY_REVIEW_IGNORED,
}


TURN_SELECT_COLUMNS = """
    conversation_id, task_id, followup_to_task_id, turn_index,
    owner_canonical_user_id,
    owner_agent_id, owner_named_agent_type, requester_name, requester_id, requester_type,
    correlation_id, delivery_mode, delivery_state, delivery_via, delivered_at,
    task_status, problem_text, final_answer_text, clarification_summary_text,
    execution_history_text, turn_summary_text, user_request_summary,
    assistant_response_summary, context_summary_text, artifact_summary_json,
    summary_generator, summary_generated_at, tool_artifact_manifest_json,
    gateway_context_json, attachments_json, attachments_recorded,
    memory_review_status, memory_review_job_id, memory_review_queued_at_utc,
    memory_reviewed_at_utc, memory_reviewed_by_agent_id,
    dream_consolidated_at_utc, dream_episode_id,
    origin_class, external_content_tainted, taint_sources_json,
    created_at, updated_at
"""

# Rows read per query while looking through a conversation's files, newest
# turns first (list_turn_attachments). Most lookups stop in the first batch.
TURN_ATTACHMENT_SCAN_BATCH_ROWS = 100


class ConversationRepository(Protocol):
    def ensure_thread(
        self,
        *,
        conversation_id: Optional[str],
        team_id: Optional[str],
        owner_agent_id: Optional[str],
        owner_agent_name: Optional[str],
        requester_name: Optional[str],
        requester_id: Optional[str],
        root_task_id: str,
        subject_preview: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        owner_named_agent_type: Optional[str] = None,
    ) -> dict[str, Any]: ...

    def get_thread(self, conversation_id: str) -> Optional[dict[str, Any]]: ...

    def update_thread_compaction(
        self,
        conversation_id: str,
        *,
        synopsis_json: Optional[dict[str, Any]] = None,
        synopsis_markdown: Optional[str] = None,
        summarized_through_turn_index: Optional[int] = None,
        last_token_estimate: Optional[int] = None,
        last_compacted_at: Optional[str] = None,
        compaction_version: Optional[int] = None,
        compactor_type: Optional[str] = None,
        compaction_state: Optional[dict[str, Any]] = None,
        status: Optional[str] = None,
        latest_task_id: Optional[str] = None,
    ) -> None: ...

    def mark_summary_trim_warned(
        self,
        conversation_id: str,
        *,
        warned_at: Optional[str] = None,
    ) -> bool: ...

    def clear_summary_trim_warned(
        self,
        conversation_id: str,
        *,
        expected_warned_at: str,
    ) -> bool: ...

    def get_turn_by_task_id(self, task_id: str) -> Optional[dict[str, Any]]: ...

    def get_latest_task_link(
        self,
        conversation_id: str,
        *,
        include_memory_review_turns: bool = False,
    ) -> Optional[dict[str, Any]]: ...

    def append_turn(
        self,
        *,
        conversation_id: str,
        task_id: str,
        followup_to_task_id: Optional[str],
        owner_agent_id: Optional[str],
        requester_name: Optional[str],
        requester_id: Optional[str],
        correlation_id: Optional[str],
        problem_text: str,
        owner_named_agent_type: Optional[str] = None,
        requester_type: Optional[str] = None,
        delivery_mode: Optional[str] = None,
        delivery_state: Optional[str] = None,
        gateway_context: Optional[dict[str, Any]] = None,
        task_status: str = "accepted",
        memory_review_status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        attachments: Sequence[UserTaskAttachment] = (),
        request_files_known: bool = True,
    ) -> dict[str, Any]: ...

    def merge_turn_attachments(
        self,
        *,
        conversation_id: str,
        task_id: str,
        attachments: Sequence[UserTaskAttachment],
    ) -> Optional[int]: ...

    def list_turn_attachments(
        self,
        conversation_id: str,
        *,
        attachment_ids: Optional[Collection[str]] = None,
        limit: Optional[int] = None,
    ) -> list[TurnAttachment]: ...

    def last_turn_without_file_records(
        self, conversation_id: str, *, exclude_task_id: Optional[str] = None
    ) -> Optional[int]: ...

    def append_clarification(
        self,
        *,
        task_id: str,
        message: str,
    ) -> None: ...

    def update_turn_completion(
        self,
        *,
        task_id: str,
        task_status: str,
        final_answer_text: str,
        turn_summary_text: str,
        clarification_summary_text: Optional[str] = None,
        execution_history_text: Optional[str] = None,
        tool_artifact_manifest: Optional[list[dict[str, Any]]] = None,
        user_request_summary: Optional[str] = None,
        assistant_response_summary: Optional[str] = None,
        context_summary_text: Optional[str] = None,
        artifact_summary: Optional[list[dict[str, Any]]] = None,
        summary_generator: Optional[str] = None,
        origin_class: Optional[str] = None,
        external_content_tainted: Optional[bool] = None,
        taint_sources: Optional[Sequence[str]] = None,
    ) -> Optional[dict[str, Any]]: ...

    def record_task_provenance_taint(
        self,
        root_task_id: str,
        *,
        team_id: Optional[str] = None,
        tainted: bool,
        taint_sources: Sequence[str] = (),
    ) -> dict[str, Any]: ...

    def get_task_provenance_taint(
        self,
        root_task_id: str,
    ) -> Optional[dict[str, Any]]: ...

    def get_tasks_provenance_taint(
        self,
        root_task_ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]: ...

    def update_turn_delivery(
        self,
        *,
        task_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        delivery_state: str,
        delivery_via: Optional[str] = None,
        delivered_at: Optional[str] = None,
    ) -> Optional[dict[str, Any]]: ...

    def apply_protocol1_delivery_receipt(
        self,
        *,
        task_id: str,
        conversation_id: str,
        delivery_state: str,
        delivery_via: str,
        delivered_at: str,
        replay_admission: ReplayAdmission,
    ) -> tuple[Optional[dict[str, Any]], ReplayStatus]: ...

    def list_conversations(
        self,
        *,
        limit: int = 10,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[dict[str, Any]]: ...

    def search_past_threads(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        query: str = "",
        tags: Optional[Sequence[str]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 8,
    ) -> dict[str, Any]: ...

    def list_recent_threads_for_person(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        exclude_conversation_id: Optional[str] = None,
        recent_since_utc: Optional[str] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]: ...

    def get_thread_reference_snapshot(
        self,
        conversation_id: str,
        *,
        recent_turns_limit: int = 2,
    ) -> Optional[dict[str, Any]]: ...

    def get_conversation_turns(
        self,
        *,
        conversation_id: str,
        start_turn: int = 1,
        limit: int = 10,
        created_after: Optional[str] = None,
        created_before: Optional[str] = None,
        include_memory_review_turns: bool = True,
    ) -> list[dict[str, Any]]: ...

    def get_recent_turns(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
        *,
        include_pending_delivery: bool = True,
        include_memory_review_turns: bool = False,
        after_turn_index: Optional[int] = None,
    ) -> list[dict[str, Any]]: ...

    def offload_large_text(
        self,
        *,
        conversation_id: str,
        task_id: str,
        artifact_type: str,
        raw_text: str,
        summary_text: str,
        extension: str = "txt",
    ) -> dict[str, Any]: ...

    def delete_artifacts_created_before(
        self, cutoff: str, *, limit: int, exclude_paths: Collection[str] = ()
    ) -> tuple[str, ...]: ...

    def count_artifacts_created_before(
        self, cutoff: str, *, exclude_paths: Collection[str] = ()
    ) -> int: ...

    def list_artifact_paths_created_before(
        self, cutoff: str, *, after_path: str, limit: int, exclude_paths: Collection[str] = ()
    ) -> tuple[str, ...]: ...

    def list_context_epoch_cited_paths(self, *, batch_size: int = 500) -> set[str]: ...

    def commit_context_epoch(
        self,
        *,
        conversation_id: str,
        trigger: str,
        expected_epoch_id: Any = _UNSET,
        expected_snapshot_revision: Any = _UNSET,
        expected_delta_rev: Any = _UNSET,
        through_turn_index: Any = _UNSET,
        preserved_suffix_start_turn: Any = _UNSET,
        latest_task_id: Any = _UNSET,
        summary_json: Any = _UNSET,
        summary_markdown: Any = _UNSET,
        rehydration_manifest: Any = _UNSET,
        source_lengths_before: Any = _UNSET,
        source_lengths_after: Any = _UNSET,
        pre_compact_estimated_tokens: Any = _UNSET,
        post_compact_estimated_tokens: Any = _UNSET,
        compactor_type: Any = _UNSET,
        created_by_agent_id: Any = _UNSET,
        status: str = "active",
        error_text: Any = _UNSET,
        owner_canonical_user_id: Any = _UNSET,
        base_snapshot_sha256: Any = _UNSET,
        base_snapshot_json: Any = _UNSET,
        delta_rev: Any = _UNSET,
        deltas: Any = _UNSET,
        topic_states: Any = _UNSET,
        quality_degraded: Any = _UNSET,
        verification_report: Any = _UNSET,
        rebake_required: Any = _UNSET,
        rebake_reason: Any = _UNSET,
        in_place_snapshot_only: bool = False,
        thread_compaction_update: Optional[dict[str, Any]] = None,
        expected_compacted_task_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]: ...

    def append_context_epoch_delta(
        self,
        *,
        conversation_id: str,
        context_epoch_id: str,
        expected_snapshot_revision: int,
        expected_delta_rev: int,
        delta_entry: dict[str, Any],
    ) -> dict[str, Any]: ...

    def clear_stored_layer2_snapshots(
        self,
        *,
        conversation_id: Optional[str] = None,
        team_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        reason: str = "snapshot_invalidated",
    ) -> int: ...

    def get_latest_context_epoch(self, conversation_id: str) -> Optional[dict[str, Any]]: ...

    def list_context_epochs(self, conversation_id: str, *, limit: int = 20) -> list[dict[str, Any]]: ...

    def get_context_epoch(self, context_epoch_id: str) -> Optional[dict[str, Any]]: ...

    def mark_context_epoch_failed(self, context_epoch_id: str, *, error_text: str) -> Optional[dict[str, Any]]: ...

    def update_context_epoch_dream_breadcrumbs(
        self,
        context_epoch_id: str,
        dream_breadcrumbs: Sequence[Mapping[str, Any]],
    ) -> bool: ...

    def upsert_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: str,
        task_id: str,
        root_task_id: str,
        conversation_id: Optional[str],
        team_id: Optional[str],
        owner_canonical_user_id: Optional[str],
        context_epoch_id: Optional[str],
        base_snapshot_sha256: Optional[str],
        active_topic: str,
        brief_json: dict[str, Any],
        brief_markdown: str,
        delta_rev: int = 0,
        estimated_tokens: int = 0,
    ) -> dict[str, Any]: ...

    def get_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: str,
    ) -> Optional[dict[str, Any]]: ...

    def delete_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: Optional[str] = None,
    ) -> int: ...

    def delete_working_briefs_for_task(self, task_id: str) -> int: ...

    def delete_working_briefs_for_conversation(self, conversation_id: str) -> int: ...

    def delete_working_briefs_for_owner(self, owner_canonical_user_id: str) -> int: ...

    def list_working_briefs_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]: ...

    def purge_terminal_or_orphaned_working_briefs(
        self,
        *,
        older_than_iso: Optional[str] = None,
        live_task_ids: Optional[Collection[str]] = None,
    ) -> int: ...

    def reconcile_terminal_turns_for_tasks(
        self,
        task_statuses: Mapping[str, str],
    ) -> int: ...

    def reconcile_terminal_turns(
        self,
        conversation_id: str,
        *,
        after_turn_index: int = 0,
    ) -> int: ...

    def tag_thread(
        self,
        *,
        conversation_id: str,
        tag: str,
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        source: str = "manual",
        created_by_agent_id: Optional[str] = None,
        from_tainted_turn: bool = False,
    ) -> dict[str, Any]: ...

    def tag_thread_with_tags(self, *, conversation_id: str, tags: list[str], team_id: Optional[str] = None,
                    canonical_user_id: Optional[str] = None, source: str = "manual",
                    created_by_agent_id: Optional[str] = None,
                    from_tainted_turn: bool = False,
                    command_outcome: Optional[CommandOutcome] = None) -> list[dict[str, Any]]: ...

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]: ...

    def save_command_refusal(self, command_outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]: ...

    def purge_command_outcomes(self, now: datetime) -> int: ...

    def untag_thread(self, *, conversation_id: str, tag: str) -> bool: ...

    def list_thread_tags(self, conversation_id: str) -> list[dict[str, Any]]: ...

    def list_known_thread_tags(
        self,
        *,
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]: ...

    def find_threads_by_tags(
        self,
        *,
        tags: list[str],
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]: ...

    def tag_turn(
        self,
        *,
        conversation_id: str,
        turn_index: int,
        tag: str,
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        source: str = "manual",
        created_by_agent_id: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
        tag_kind: str = TAG_KIND_SEMANTIC,
        from_tainted_turn: bool = False,
        signal_flags: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]: ...

    def list_turn_tags(self, *, conversation_id: str, turn_index: int) -> list[dict[str, Any]]: ...

    def persist_turn_tags_if_turn_alive(
        self,
        *,
        conversation_id: str,
        turn_index: int,
        expected_owner_canonical_user_id: str,
        expected_task_id: Optional[str] = None,
        tags: Sequence[str] = (),
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        source: str = "system1_semantic",
        created_by_agent_id: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
        tag_kind: str = TAG_KIND_SEMANTIC,
        from_tainted_turn: bool = False,
        signal_flags: Optional[Mapping[str, Any]] = None,
        max_tags: int = 10,
    ) -> dict[str, Any]: ...

    def get_turn_signal_flags(
        self, *, conversation_id: str, turn_index: int
    ) -> Optional[dict[str, Any]]: ...

    def list_recent_person_turn_tags(
        self,
        *,
        team_id: Optional[str] = None,
        canonical_user_id: str,
        limit: int = 20,
        include_tainted: bool = False,
    ) -> list[dict[str, Any]]: ...

    def get_memory_review_window(
        self,
        *,
        conversation_id: str,
        max_unreviewed_turns: int,
        overlap_turns: int = 0,
        allow_partial: bool = False,
    ) -> Optional[dict[str, Any]]: ...

    def get_earliest_tainted_turn_index(self, conversation_id: str) -> Optional[int]: ...

    def list_conversation_memory_review_candidates(
        self,
        *,
        team_id: Optional[str] = None,
        stale_before_utc: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]: ...

    def mark_turns_memory_review_queued(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
    ) -> int: ...

    def mark_turns_memory_reviewed(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
        reviewed_by_agent_id: Optional[str] = None,
    ) -> int: ...

    def mark_turns_memory_review_failed(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
    ) -> int: ...

    def list_dream_consolidation_candidates(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        exclude_conversation_ids: Optional[Sequence[str]] = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]: ...

    def has_older_unconsolidated_dream_turn(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        before_created_at: str = "",
        current_conversation_id: Optional[str] = None,
        current_turn_index: int = 0,
    ) -> bool: ...

    def stored_text_bytes_by_owner(self) -> dict[str, int]: ...

    def conversation_owners(self) -> dict[str, str]: ...


# Text a person's conversations keep, counted for their storage notices
# (stored_text_bytes_by_owner). Ids, states and timestamps are left out.
_TASK_LINK_TEXT_COLUMNS = (
    "problem_text",
    "final_answer_text",
    "clarification_summary_text",
    "execution_history_text",
    "turn_summary_text",
    "user_request_summary",
    "assistant_response_summary",
    "context_summary_text",
    "artifact_summary_json",
    "tool_artifact_manifest_json",
    "gateway_context_json",
    "attachments_json",
)
_THREAD_TEXT_COLUMNS = ("subject_preview", "synopsis_json", "synopsis_markdown", "compaction_state_json")
_CONTEXT_EPOCH_TEXT_COLUMNS = (
    "summary_json",
    "summary_markdown",
    "rehydration_manifest_json",
    "source_lengths_before_json",
    "source_lengths_after_json",
    "error_text",
    "base_snapshot_json",
    "deltas_json",
    "topic_states_json",
    "verification_report_json",
)
_WORKING_BRIEF_TEXT_COLUMNS = (
    "brief_json",
    "brief_markdown",
)


class _RelationalConversationRepository:
    """Shared record operations for durable conversation-thread persistence."""

    _dialect: SqlDialect
    _logger: logging.Logger
    _db_path: str
    _artifacts_dir: Path

    def _connect(self) -> Any:
        raise NotImplementedError


    def _init_schema(self) -> None:
        ensure_storage_parent_dir(self._db_path)
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            ensure_outcome_table(conn)
            ensure_replay_ledger_table(conn, self._dialect)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_threads (
                    conversation_id TEXT PRIMARY KEY,
                    team_id TEXT,
                    owner_canonical_user_id TEXT,
                    owner_agent_id TEXT,
                    owner_agent_name TEXT,
                    owner_named_agent_type TEXT,
                    requester_name TEXT,
                    requester_id TEXT,
                    root_task_id TEXT,
                    latest_task_id TEXT,
                    status TEXT,
                    subject_preview TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    synopsis_json TEXT,
                    synopsis_markdown TEXT,
                    summarized_through_turn_index INTEGER DEFAULT 0,
                    last_token_estimate INTEGER DEFAULT 0,
                    last_compacted_at TEXT,
                    compaction_version INTEGER DEFAULT 1,
                    compactor_type TEXT,
                    compaction_state_json TEXT,
                    summary_trim_warned_at TEXT
                )
                """
            )
            ensure_column(conn, "conversation_threads", "team_id", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_threads", "owner_canonical_user_id", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_threads", "owner_named_agent_type", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_threads", "summary_trim_warned_at", "TEXT", logger=self._logger)
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS conversation_task_links (
                    conversation_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    followup_to_task_id TEXT,
                    turn_index INTEGER NOT NULL,
                    owner_canonical_user_id TEXT,
                    owner_agent_id TEXT,
                    owner_named_agent_type TEXT,
                    requester_name TEXT,
                    requester_id TEXT,
                    requester_type TEXT,
                    correlation_id TEXT,
                    delivery_mode TEXT,
                    delivery_state TEXT,
                    delivery_via TEXT,
                    delivered_at TEXT,
                    task_status TEXT,
                    problem_text TEXT,
                    final_answer_text TEXT,
                    clarification_summary_text TEXT,
                    execution_history_text TEXT,
                    turn_summary_text TEXT,
                    user_request_summary TEXT,
                    assistant_response_summary TEXT,
                    context_summary_text TEXT,
                    artifact_summary_json TEXT,
                    summary_generator TEXT,
                    summary_generated_at TEXT,
                    tool_artifact_manifest_json TEXT,
                    gateway_context_json TEXT,
                    attachments_json TEXT,
                    attachments_recorded INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT,
                    updated_at TEXT,
                    memory_review_status TEXT NOT NULL DEFAULT '{TURN_MEMORY_REVIEW_UNREVIEWED}',
                    memory_review_job_id TEXT,
                    memory_review_queued_at_utc TEXT,
                    memory_reviewed_at_utc TEXT,
                    memory_reviewed_by_agent_id TEXT,
                    dream_consolidated_at_utc TEXT,
                    dream_episode_id TEXT,
                    origin_class TEXT NOT NULL DEFAULT '',
                    external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (conversation_id, task_id)
                )
                """
            )
            ensure_column(conn, "conversation_task_links", "owner_canonical_user_id", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "owner_named_agent_type", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "user_request_summary", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "assistant_response_summary", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "context_summary_text", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "artifact_summary_json", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "summary_generator", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "summary_generated_at", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "gateway_context_json", "TEXT", logger=self._logger)
            ensure_column(
                conn,
                "conversation_task_links",
                "memory_review_status",
                f"TEXT NOT NULL DEFAULT '{TURN_MEMORY_REVIEW_UNREVIEWED}'",
                logger=self._logger,
            )
            ensure_column(conn, "conversation_task_links", "memory_review_job_id", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "memory_review_queued_at_utc", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "memory_reviewed_at_utc", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "memory_reviewed_by_agent_id", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "dream_consolidated_at_utc", "TEXT", logger=self._logger)
            ensure_column(conn, "conversation_task_links", "dream_episode_id", "TEXT", logger=self._logger)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_task_links_dream_unconsolidated "
                "ON conversation_task_links(owner_canonical_user_id, dream_consolidated_at_utc, created_at)"
            )
            ensure_column(
                conn,
                "conversation_task_links",
                "origin_class",
                "TEXT NOT NULL DEFAULT ''",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "conversation_task_links",
                "external_content_tainted",
                "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "conversation_task_links",
                "taint_sources_json",
                "TEXT NOT NULL DEFAULT '[]'",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_provenance_taint (
                    root_task_id TEXT PRIMARY KEY,
                    team_id TEXT,
                    external_content_tainted INTEGER NOT NULL DEFAULT 0,
                    taint_sources_json TEXT NOT NULL DEFAULT '[]',
                    recorded_clean INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_task_provenance_taint_updated "
                "ON task_provenance_taint(updated_at)"
            )
            # The turn's files (storage.turn_attachments); NULL or [] when none were recorded.
            ensure_column(conn, "conversation_task_links", "attachments_json", "TEXT", logger=self._logger)
            # 1 when all of the turn's own request files are recorded, 0 when some or all
            # are not (not kept at admission, or the row was saved before turns kept their
            # files): append_turn writes it, the adapter-host files upgrade step sets it
            # to 0 when it drops a file it could not move (relocate_turn_attachment),
            # and merging files sent later leaves it as it is (storage.turn_attachments).
            # Added before the partial index below, which reads it.
            ensure_column(
                conn,
                "conversation_task_links",
                "attachments_recorded",
                "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    conversation_id TEXT,
                    task_id TEXT,
                    artifact_type TEXT,
                    storage_path TEXT,
                    summary_text TEXT,
                    created_at TEXT
                )
                """
            )
            # The saved-output cleanup deletes the oldest records first
            # (delete_artifacts_created_before).
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_artifacts_created_at "
                "ON conversation_artifacts(created_at)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_context_epochs (
                    context_epoch_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    epoch_index INTEGER NOT NULL,
                    owner_canonical_user_id TEXT,
                    trigger TEXT,
                    status TEXT,
                    through_turn_index INTEGER NOT NULL,
                    preserved_suffix_start_turn INTEGER NOT NULL,
                    latest_task_id TEXT,
                    summary_json TEXT,
                    summary_markdown TEXT,
                    rehydration_manifest_json TEXT,
                    source_lengths_before_json TEXT,
                    source_lengths_after_json TEXT,
                    pre_compact_estimated_tokens INTEGER,
                    post_compact_estimated_tokens INTEGER,
                    compactor_type TEXT,
                    created_by_agent_id TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    error_text TEXT,
                    base_snapshot_sha256 TEXT,
                    base_snapshot_json TEXT,
                    delta_rev INTEGER NOT NULL DEFAULT 0,
                    deltas_json TEXT,
                    snapshot_revision INTEGER NOT NULL DEFAULT 0,
                    topic_states_json TEXT,
                    quality_degraded INTEGER NOT NULL DEFAULT 0,
                    verification_report_json TEXT,
                    rebake_required INTEGER NOT NULL DEFAULT 0,
                    rebake_reason TEXT
                )
                """
            )
            ensure_conversation_epoch_columns(conn, self._dialect, logger=self._logger)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_working_briefs (
                    lineage_key TEXT NOT NULL,
                    owner_agent_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    root_task_id TEXT NOT NULL,
                    conversation_id TEXT,
                    team_id TEXT,
                    owner_canonical_user_id TEXT,
                    context_epoch_id TEXT,
                    base_snapshot_sha256 TEXT,
                    active_topic TEXT NOT NULL DEFAULT 'general',
                    brief_json TEXT NOT NULL,
                    brief_markdown TEXT NOT NULL DEFAULT '',
                    delta_rev INTEGER NOT NULL DEFAULT 0,
                    estimated_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (lineage_key, owner_agent_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_working_briefs_conversation
                ON task_working_briefs(conversation_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_working_briefs_owner
                ON task_working_briefs(owner_canonical_user_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_task_working_briefs_task
                ON task_working_briefs(task_id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_thread_tags (
                    conversation_id TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    team_id TEXT,
                    canonical_user_id TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'manual',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_by_agent_id TEXT,
                    from_tainted_turn INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, tag)
                )
                """
            )
            ensure_column(
                conn,
                "conversation_thread_tags",
                "from_tainted_turn",
                "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turn_tags (
                    conversation_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    tag TEXT NOT NULL,
                    team_id TEXT,
                    canonical_user_id TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'manual',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_by_agent_id TEXT,
                    scope_kind TEXT NOT NULL DEFAULT 'personal',
                    tag_kind TEXT NOT NULL DEFAULT 'semantic',
                    from_tainted_turn INTEGER NOT NULL DEFAULT 0,
                    signal_flags_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, turn_index, tag)
                )
                """
            )
            ensure_column(
                conn,
                "conversation_turn_tags",
                "scope_kind",
                "TEXT NOT NULL DEFAULT 'personal'",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "conversation_turn_tags",
                "tag_kind",
                "TEXT NOT NULL DEFAULT 'semantic'",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "conversation_turn_tags",
                "from_tainted_turn",
                "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            ensure_column(
                conn,
                "conversation_turn_tags",
                "signal_flags_json",
                "TEXT NOT NULL DEFAULT '{}'",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_conversation_turn
                ON conversation_task_links(conversation_id, turn_index)
                """
            )
            # Only turns whose request files are not all recorded
            # (attachments_recorded 0: saved before turns kept their files, or
            # with request files not kept at admission) are in it, so finding a
            # conversation's latest such turn (last_turn_without_file_records,
            # asked for every prompt) reads a few entries, and usually none in
            # conversations started after the upgrade.
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_request_files_unknown
                ON conversation_task_links(conversation_id, turn_index)
                WHERE attachments_recorded = 0
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_updated
                ON conversation_task_links(conversation_id, updated_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_created
                ON conversation_task_links(conversation_id, created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_task_id
                ON conversation_task_links(task_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_timer_quiet
                ON conversation_task_links(requester_type, delivery_state, task_status, updated_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_owner
                ON conversation_task_links(owner_agent_id, updated_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_memory_review
                ON conversation_task_links(conversation_id, memory_review_status, turn_index)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_threads_owner
                ON conversation_threads(owner_agent_id, updated_at DESC)
                """
            )
            # A person's own conversations and turns, by the person they belong
            # to (history overview and clean-up, person departure).
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_threads_person
                ON conversation_threads(owner_canonical_user_id, updated_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_task_links_person
                ON conversation_task_links(owner_canonical_user_id, created_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_context_epochs_conversation
                ON conversation_context_epochs(conversation_id, epoch_index DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_context_epochs_status
                ON conversation_context_epochs(conversation_id, status, epoch_index DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_thread_tags_lookup
                ON conversation_thread_tags(tag, team_id, canonical_user_id, status, updated_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_turn_tags_lookup
                ON conversation_turn_tags(tag, team_id, canonical_user_id, status, updated_at DESC)
                """
            )
            conn.commit()


    def ensure_thread(
        self,
        *,
        conversation_id: Optional[str],
        team_id: Optional[str],
        owner_agent_id: Optional[str],
        owner_agent_name: Optional[str],
        requester_name: Optional[str],
        requester_id: Optional[str],
        root_task_id: str,
        subject_preview: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        owner_named_agent_type: Optional[str] = None,
    ) -> dict[str, Any]:
        resolved_conversation_id = conversation_id or new_id("conversation_id")
        existing = self.get_thread(resolved_conversation_id)
        if existing:
            return existing

        now_ts = utc_now_iso()
        synopsis = default_synopsis()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO conversation_threads (
                    conversation_id, team_id, owner_canonical_user_id, owner_agent_id, owner_agent_name,
                    owner_named_agent_type,
                    requester_name, requester_id, root_task_id, latest_task_id,
                    status, subject_preview, created_at, updated_at,
                    synopsis_json, synopsis_markdown, summarized_through_turn_index,
                    last_token_estimate, last_compacted_at, compaction_version,
                    compactor_type, compaction_state_json
                ) VALUES ({", ".join([self._dialect.bind] * 22)})
                """,
                (
                    resolved_conversation_id,
                    team_id,
                    owner_canonical_user_id,
                    owner_agent_id,
                    owner_agent_name,
                    owner_named_agent_type,
                    requester_name,
                    requester_id,
                    root_task_id,
                    root_task_id,
                    "active",
                    subject_preview,
                    now_ts,
                    now_ts,
                    json.dumps(synopsis),
                    "",
                    0,
                    0,
                    None,
                    1,
                    None,
                    json.dumps({}),
                ),
            )
            conn.commit()
        return self.get_thread(resolved_conversation_id) or {}

    def get_thread(self, conversation_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT conversation_id, team_id, owner_agent_id, owner_agent_name,
                       owner_named_agent_type,
                       requester_name, requester_id, root_task_id, latest_task_id,
                       status, subject_preview, created_at, updated_at,
                       synopsis_json, synopsis_markdown, summarized_through_turn_index,
                       last_token_estimate, last_compacted_at, compaction_version,
                       compactor_type, compaction_state_json, owner_canonical_user_id,
                       summary_trim_warned_at
                FROM conversation_threads
                WHERE conversation_id = {self._dialect.bind}
                """,
                (conversation_id,),
            ).fetchone()
        return self._row_to_thread(row) if row else None

    def _row_to_thread(self, row: sqlite3.Row) -> dict[str, Any]:
        synopsis_raw = row["synopsis_json"] or json.dumps(default_synopsis())
        compaction_state_raw = row["compaction_state_json"] or "{}"
        try:
            synopsis = json.loads(synopsis_raw)
        except json.JSONDecodeError:
            synopsis = default_synopsis()
        try:
            compaction_state = json.loads(compaction_state_raw)
        except json.JSONDecodeError:
            compaction_state = {}
        return {
            "conversation_id": row["conversation_id"],
            "team_id": row["team_id"],
            "owner_canonical_user_id": row["owner_canonical_user_id"],
            "owner_agent_id": row["owner_agent_id"],
            "owner_agent_name": row["owner_agent_name"],
            "owner_named_agent_type": row["owner_named_agent_type"],
            "requester_name": row["requester_name"],
            "requester_id": row["requester_id"],
            "root_task_id": row["root_task_id"],
            "latest_task_id": row["latest_task_id"],
            "status": row["status"],
            "subject_preview": row["subject_preview"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "synopsis_json": synopsis,
            "synopsis_markdown": row["synopsis_markdown"] or "",
            "summarized_through_turn_index": row["summarized_through_turn_index"] or 0,
            "last_token_estimate": row["last_token_estimate"] or 0,
            "last_compacted_at": row["last_compacted_at"],
            "compaction_version": row["compaction_version"] or 1,
            "compactor_type": row["compactor_type"],
            "compaction_state": compaction_state,
            "summary_trim_warned_at": row["summary_trim_warned_at"],
        }

    def update_thread_compaction(
        self,
        conversation_id: str,
        *,
        synopsis_json: Optional[dict[str, Any]] = None,
        synopsis_markdown: Optional[str] = None,
        summarized_through_turn_index: Optional[int] = None,
        last_token_estimate: Optional[int] = None,
        last_compacted_at: Optional[str] = None,
        compaction_version: Optional[int] = None,
        compactor_type: Optional[str] = None,
        compaction_state: Optional[dict[str, Any]] = None,
        status: Optional[str] = None,
        latest_task_id: Optional[str] = None,
    ) -> None:
        assignments: list[str] = [f"updated_at = {self._dialect.bind}"]
        params: list[Any] = [utc_now_iso()]
        if synopsis_json is not None:
            assignments.append(f"synopsis_json = {self._dialect.bind}")
            params.append(json.dumps(synopsis_json))
        if synopsis_markdown is not None:
            assignments.append(f"synopsis_markdown = {self._dialect.bind}")
            params.append(synopsis_markdown)
        if summarized_through_turn_index is not None:
            assignments.append(f"summarized_through_turn_index = {self._dialect.bind}")
            params.append(int(summarized_through_turn_index))
        if last_token_estimate is not None:
            assignments.append(f"last_token_estimate = {self._dialect.bind}")
            params.append(int(last_token_estimate))
        if last_compacted_at is not None:
            assignments.append(f"last_compacted_at = {self._dialect.bind}")
            params.append(last_compacted_at)
        if compaction_version is not None:
            assignments.append(f"compaction_version = {self._dialect.bind}")
            params.append(int(compaction_version))
        if compactor_type is not None:
            assignments.append(f"compactor_type = {self._dialect.bind}")
            params.append(compactor_type)
        if compaction_state is not None:
            assignments.append(f"compaction_state_json = {self._dialect.bind}")
            params.append(json.dumps(compaction_state))
        if status is not None:
            assignments.append(f"status = {self._dialect.bind}")
            params.append(status)
        if latest_task_id is not None:
            assignments.append(f"latest_task_id = {self._dialect.bind}")
            params.append(latest_task_id)
        params.append(conversation_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE conversation_threads SET {', '.join(assignments)} WHERE conversation_id = {self._dialect.bind}",
                params,
            )
            conn.commit()

    def mark_summary_trim_warned(
        self,
        conversation_id: str,
        *,
        warned_at: Optional[str] = None,
    ) -> bool:
        """Atomically record that this thread's summary-trimmed notice was claimed once."""
        bind = self._dialect.bind
        timestamp = str(warned_at or utc_now_iso())
        with self._write() as conn:
            cursor = conn.execute(
                f"""
                UPDATE conversation_threads
                SET summary_trim_warned_at = {bind}, updated_at = {bind}
                WHERE conversation_id = {bind}
                  AND (summary_trim_warned_at IS NULL OR summary_trim_warned_at = '')
                """,
                (timestamp, utc_now_iso(), conversation_id),
            )
        return bool(cursor.rowcount)

    def clear_summary_trim_warned(
        self,
        conversation_id: str,
        *,
        expected_warned_at: str,
    ) -> bool:
        """Roll back a failed notice claim only if the stored timestamp matches."""
        bind = self._dialect.bind
        with self._write() as conn:
            cursor = conn.execute(
                f"""
                UPDATE conversation_threads
                SET summary_trim_warned_at = NULL, updated_at = {bind}
                WHERE conversation_id = {bind}
                  AND summary_trim_warned_at = {bind}
                """,
                (utc_now_iso(), conversation_id, expected_warned_at),
            )
        return bool(cursor.rowcount)

    def get_turn_by_task_id(self, task_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {TURN_SELECT_COLUMNS}
                FROM conversation_task_links
                WHERE task_id = {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (task_id,),
            ).fetchone()
        return self._row_to_turn(row) if row else None

    def get_latest_task_link(
        self,
        conversation_id: str,
        *,
        include_memory_review_turns: bool = False,
    ) -> Optional[dict[str, Any]]:
        review_filter = "" if include_memory_review_turns else _exclude_memory_review_turns_sql()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {TURN_SELECT_COLUMNS}
                FROM conversation_task_links
                WHERE conversation_id = {self._dialect.bind}
                {review_filter}
                ORDER BY turn_index DESC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
        return self._row_to_turn(row) if row else None

    def _row_to_turn(self, row: sqlite3.Row) -> dict[str, Any]:
        manifest_raw = row["tool_artifact_manifest_json"] or "[]"
        try:
            manifest = json.loads(manifest_raw)
        except json.JSONDecodeError:
            manifest = []
        artifact_summary_raw = row["artifact_summary_json"] or "[]"
        try:
            artifact_summary = json.loads(artifact_summary_raw)
        except json.JSONDecodeError:
            artifact_summary = []
        gateway_context_raw = row["gateway_context_json"] or "{}"
        try:
            gateway_context = json.loads(gateway_context_raw)
        except json.JSONDecodeError:
            gateway_context = {}
        taint_sources_raw = row["taint_sources_json"] or "[]"
        try:
            parsed_taint_sources = json.loads(taint_sources_raw)
        except json.JSONDecodeError:
            parsed_taint_sources = []
        taint_sources = (
            [str(item) for item in parsed_taint_sources if str(item or "").strip()]
            if isinstance(parsed_taint_sources, list)
            else []
        )
        # Pre-upgrade or unrecorded turns with empty origin_class decode as "unknown"
        # rather than silently assuming clean person authorship.
        raw_origin = str(row["origin_class"] or "").strip()
        origin_class = raw_origin if raw_origin else "unknown"
        return {
            "conversation_id": row["conversation_id"],
            "task_id": row["task_id"],
            "followup_to_task_id": row["followup_to_task_id"],
            "turn_index": row["turn_index"],
            "owner_canonical_user_id": row["owner_canonical_user_id"],
            "owner_agent_id": row["owner_agent_id"],
            "owner_named_agent_type": row["owner_named_agent_type"],
            "requester_name": row["requester_name"],
            "requester_id": row["requester_id"],
            "requester_type": row["requester_type"],
            "correlation_id": row["correlation_id"],
            "delivery_mode": row["delivery_mode"],
            "delivery_state": row["delivery_state"] or "not_applicable",
            "delivery_via": row["delivery_via"],
            "delivered_at": row["delivered_at"],
            "task_status": row["task_status"],
            "problem_text": row["problem_text"] or "",
            "final_answer_text": row["final_answer_text"] or "",
            "clarification_summary_text": row["clarification_summary_text"] or "",
            "execution_history_text": row["execution_history_text"] or "",
            "turn_summary_text": row["turn_summary_text"] or "",
            "user_request_summary": row["user_request_summary"] or "",
            "assistant_response_summary": row["assistant_response_summary"] or "",
            "context_summary_text": row["context_summary_text"] or "",
            "artifact_summary": artifact_summary,
            "summary_generator": row["summary_generator"] or "",
            "summary_generated_at": row["summary_generated_at"],
            "tool_artifact_manifest": manifest,
            "gateway_context": gateway_context if isinstance(gateway_context, dict) else {},
            "attachments": self._turn_attachment_summaries(row),
            # False on turns saved before turns kept their files: their request's
            # files are unknown, not absent, even when files sent later are
            # listed (storage.turn_attachments).
            "attachments_recorded": bool(row["attachments_recorded"]),
            "memory_review_status": row["memory_review_status"] or TURN_MEMORY_REVIEW_UNREVIEWED,
            "memory_review_job_id": row["memory_review_job_id"],
            "memory_review_queued_at_utc": row["memory_review_queued_at_utc"],
            "memory_reviewed_at_utc": row["memory_reviewed_at_utc"],
            "memory_reviewed_by_agent_id": row["memory_reviewed_by_agent_id"],
            "dream_consolidated_at_utc": row["dream_consolidated_at_utc"],
            "dream_episode_id": row["dream_episode_id"],
            "origin_class": origin_class,
            "external_content_tainted": bool(row["external_content_tainted"]),
            "taint_sources": taint_sources,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _turn_attachment_summaries(self, row: Any) -> list[dict[str, Any]]:
        """A turn row's files, descriptive fields only: generic turn reads reach models."""

        stored = decode_turn_attachments(
            row["attachments_json"], logger=self._logger, conversation_id=row["conversation_id"], task_id=row["task_id"]
        )
        return [attachment_summary(attachment) for attachment in stored]

    def append_turn(
        self,
        *,
        conversation_id: str,
        task_id: str,
        followup_to_task_id: Optional[str],
        owner_agent_id: Optional[str],
        requester_name: Optional[str],
        requester_id: Optional[str],
        correlation_id: Optional[str],
        problem_text: str,
        owner_named_agent_type: Optional[str] = None,
        requester_type: Optional[str] = None,
        delivery_mode: Optional[str] = None,
        delivery_state: Optional[str] = None,
        gateway_context: Optional[dict[str, Any]] = None,
        task_status: str = "accepted",
        memory_review_status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        attachments: Sequence[UserTaskAttachment] = (),
        request_files_known: bool = True,
    ) -> dict[str, Any]:
        """Record a new turn with the request's own files; an existing turn is returned unchanged.

        ``attachments`` are trusted records only (admitted by
        ``custom_agents.conversation_attachments.admit_request_files``);
        files that arrive later are added with ``merge_turn_attachments``.
        ``request_files_known`` becomes the turn's ``attachments_recorded``
        marker: True when ``attachments`` are all the files sent with the
        request (none included), False when some or all of them were not
        kept at admission, so their records are not here.
        """

        existing = self.get_turn_by_task_id(task_id)
        if existing:
            return existing
        turn_attachments, _ = merge_unique(
            (), attachments, logger=self._logger, conversation_id=conversation_id, task_id=task_id
        )

        initial_memory_review_status = _memory_review_initial_status(
            memory_review_status=memory_review_status,
            requester_type=requester_type,
            owner_named_agent_type=owner_named_agent_type,
            delivery_mode=delivery_mode,
        )
        review_turn = is_memory_review_turn(
            owner_named_agent_type=owner_named_agent_type,
            delivery_mode=delivery_mode,
        )
        # Only the caller's verified owner counts, never the gateway context's
        # claim (custom_agents.conversation_runtime).
        resolved_owner = str(owner_canonical_user_id or "").strip() or None

        with self._connect() as conn:
            row = conn.execute(
                f"SELECT COALESCE(MAX(turn_index), 0) FROM conversation_task_links WHERE conversation_id = {self._dialect.bind}",
                (conversation_id,),
            ).fetchone()
            next_turn_index = int((row[0] or 0) + 1)
            now_ts = utc_now_iso()
            conn.execute(
                f"""
                INSERT INTO conversation_task_links (
                    conversation_id, task_id, followup_to_task_id, turn_index,
                    owner_canonical_user_id,
                    owner_agent_id, owner_named_agent_type, requester_name, requester_id, requester_type,
                    correlation_id, delivery_mode, delivery_state, delivery_via, delivered_at,
                    task_status, problem_text, final_answer_text, clarification_summary_text,
                    execution_history_text, turn_summary_text, user_request_summary,
                    assistant_response_summary, context_summary_text, artifact_summary_json,
                    summary_generator, summary_generated_at, tool_artifact_manifest_json,
                    gateway_context_json, attachments_json, attachments_recorded,
                    memory_review_status,
                    created_at, updated_at
                ) VALUES ({", ".join([self._dialect.bind] * 34)})
                """,
                (
                    conversation_id,
                    task_id,
                    followup_to_task_id,
                    next_turn_index,
                    resolved_owner,
                    owner_agent_id,
                    owner_named_agent_type,
                    requester_name,
                    requester_id,
                    enum_value(requester_type),
                    correlation_id,
                    delivery_mode,
                    delivery_state or "not_applicable",
                    None,
                    None,
                    task_status,
                    problem_text,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "[]",
                    "",
                    None,
                    "[]",
                    json.dumps(gateway_context or {}),
                    encode_turn_attachments(turn_attachments),
                    1 if request_files_known else 0,
                    initial_memory_review_status,
                    now_ts,
                    now_ts,
                ),
            )
            if not review_turn:
                conn.execute(
                    f"""
                    UPDATE conversation_threads
                    SET latest_task_id = {self._dialect.bind},
                        updated_at = {self._dialect.bind},
                        status = {self._dialect.bind},
                        root_task_id = COALESCE(root_task_id, {self._dialect.bind}),
                        owner_canonical_user_id = COALESCE(owner_canonical_user_id, {self._dialect.bind}),
                        owner_named_agent_type = COALESCE(
                            owner_named_agent_type,
                            (
                                SELECT t.owner_named_agent_type
                                FROM conversation_task_links t
                                WHERE t.conversation_id = conversation_threads.conversation_id
                                  AND t.task_id = COALESCE(conversation_threads.root_task_id, {self._dialect.bind})
                                  AND t.owner_named_agent_type IS NOT NULL
                                  AND t.owner_named_agent_type <> ''
                                LIMIT 1
                            ),
                            {self._dialect.bind}
                        )
                    WHERE conversation_id = {self._dialect.bind}
                    """,
                    (
                        task_id,
                        now_ts,
                        task_status,
                        task_id,
                        resolved_owner,
                        task_id,
                        owner_named_agent_type,
                        conversation_id,
                    ),
                )
            conn.commit()
        return self.get_turn_by_task_id(task_id) or {}

    def merge_turn_attachments(
        self,
        *,
        conversation_id: str,
        task_id: str,
        attachments: Sequence[UserTaskAttachment],
    ) -> Optional[int]:
        """Add files a running turn received to its record; how many were new, None without the turn.

        One write transaction reads, merges and writes the list, so concurrent
        merges into one turn each see the other's files: SQLite's write
        transaction (``BEGIN IMMEDIATE``) runs them one at a time, and in
        PostgreSQL the store's write lock (``_write``) and the turn's row lock
        (``SELECT ... FOR UPDATE``) hold until commit. Ids already recorded are skipped, so a retried merge adds
        nothing twice. ``attachments`` are trusted records only, as for
        ``append_turn``.

        The turn's ``attachments_recorded`` marker is left as it is: a turn
        whose request's files are not all recorded (saved before turns kept
        their files, or some were not kept at admission) lists the merged
        files beside any request files it has, and the missing request files
        stay unknown.
        """

        bind = self._dialect.bind
        row_lock = " FOR UPDATE" if self._dialect == POSTGRES else ""
        with self._write() as conn:
            row = conn.execute(
                f"""
                SELECT attachments_json FROM conversation_task_links
                WHERE conversation_id = {bind} AND task_id = {bind}{row_lock}
                """,
                (conversation_id, task_id),
            ).fetchone()
            if row is None:
                return None
            encoded, added = merge_stored_turn_attachments(
                row["attachments_json"],
                attachments,
                logger=self._logger,
                conversation_id=conversation_id,
                task_id=task_id,
            )
            if added:
                conn.execute(
                    f"""
                    UPDATE conversation_task_links
                    SET attachments_json = {bind}, updated_at = {bind}
                    WHERE conversation_id = {bind} AND task_id = {bind}
                    """,
                    (encoded, utc_now_iso(), conversation_id, task_id),
                )
        return added

    def list_turn_attachments(
        self,
        conversation_id: str,
        *,
        attachment_ids: Optional[Collection[str]] = None,
        limit: Optional[int] = None,
    ) -> list[TurnAttachment]:
        """A conversation's files with their turns, newest first, one per id.

        Newest means the latest turn first and, within a turn, the file that
        arrived last first; an id recorded on more than one turn is listed with
        its newest turn. ``attachment_ids`` keeps only those ids; ``limit``
        stops after that many files. Rows are read in batches
        (``TURN_ATTACHMENT_SCAN_BATCH_ROWS``), newest turns first, and reading
        stops once the limit is reached or every requested id was found.

        The records are complete, storage references included: trusted
        callers only (``custom_agents.conversation_attachments``).
        """

        picked = NewestFilesFirst(attachment_ids=attachment_ids, limit=limit)
        before: Optional[tuple[int, str]] = None
        with self._connect() as conn:
            while not picked.done:
                rows = self._turn_attachment_rows(conn, conversation_id, before=before)
                for row in rows:
                    if picked.done:
                        break
                    task_id = str(row["task_id"])
                    turn_files = decode_turn_attachments(
                        row["attachments_json"], logger=self._logger, conversation_id=conversation_id, task_id=task_id
                    )
                    picked.add_turn(int(row["turn_index"]), task_id, turn_files)
                if len(rows) < TURN_ATTACHMENT_SCAN_BATCH_ROWS:
                    break
                before = (int(rows[-1]["turn_index"]), str(rows[-1]["task_id"]))
        return picked.found

    def _turn_attachment_rows(
        self, conn: Any, conversation_id: str, *, before: Optional[tuple[int, str]]
    ) -> list[Any]:
        """One batch of a conversation's turns that recorded files, newest first, older than ``before``."""

        bind = self._dialect.bind
        older = ""
        params: tuple[Any, ...] = (conversation_id,)
        if before is not None:
            older = f" AND (turn_index < {bind} OR (turn_index = {bind} AND task_id < {bind}))"
            params += (before[0], before[0], before[1])
        rows: list[Any] = conn.execute(
            f"""
            SELECT turn_index, task_id, attachments_json FROM conversation_task_links
            WHERE conversation_id = {bind} AND attachments_json IS NOT NULL AND attachments_json <> '[]'{older}
            ORDER BY turn_index DESC, task_id DESC
            LIMIT {TURN_ATTACHMENT_SCAN_BATCH_ROWS}
            """,
            params,
        ).fetchall()
        return rows

    def last_turn_without_file_records(
        self, conversation_id: str, *, exclude_task_id: Optional[str] = None
    ) -> Optional[int]:
        """The latest turn whose request's files are not all recorded, or None when every turn has them.

        Such a turn (``attachments_recorded`` 0) was saved before turns kept
        their files, or some or all of its request's files were not kept at
        admission. The missing files are not listed and cannot be opened by
        id; the files it does list (kept request files, files sent to it
        later) can be.
        ``exclude_task_id`` leaves one turn out, such as that of the task
        asking, which holds its own request's files.
        """

        bind = self._dialect.bind
        params: tuple[Any, ...] = (conversation_id,)
        other_turns = ""
        if exclude_task_id:
            other_turns = f" AND task_id <> {bind}"
            params += (exclude_task_id,)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT MAX(turn_index) FROM conversation_task_links
                WHERE conversation_id = {bind} AND attachments_recorded = 0{other_turns}
                """,
                params,
            ).fetchone()
        return None if row is None or row[0] is None else int(row[0])

    def append_clarification(
        self,
        *,
        task_id: str,
        message: str,
    ) -> None:
        turn = self.get_turn_by_task_id(task_id)
        if not turn:
            return
        existing = turn.get("clarification_summary_text") or ""
        merged = existing.strip()
        entry = message.strip()
        if entry:
            merged = f"{merged}\n{entry}".strip() if merged else entry
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE conversation_task_links
                SET clarification_summary_text = {self._dialect.bind}, updated_at = {self._dialect.bind}
                WHERE task_id = {self._dialect.bind}
                """,
                (merged, utc_now_iso(), task_id),
            )
            conn.commit()

    def update_turn_completion(
        self,
        *,
        task_id: str,
        task_status: str,
        final_answer_text: str,
        turn_summary_text: str,
        clarification_summary_text: Optional[str] = None,
        execution_history_text: Optional[str] = None,
        tool_artifact_manifest: Optional[list[dict[str, Any]]] = None,
        user_request_summary: Optional[str] = None,
        assistant_response_summary: Optional[str] = None,
        context_summary_text: Optional[str] = None,
        artifact_summary: Optional[list[dict[str, Any]]] = None,
        summary_generator: Optional[str] = None,
        origin_class: Optional[str] = None,
        external_content_tainted: Optional[bool] = None,
        taint_sources: Optional[Sequence[str]] = None,
    ) -> Optional[dict[str, Any]]:
        b = self._dialect.bind
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.begin_write()
            cid_row = conn.execute(
                f"SELECT conversation_id FROM conversation_task_links WHERE task_id = {b}",
                (task_id,),
            ).fetchone()
            if cid_row is None:
                conn.rollback()
                return None
            conv_id = str(cid_row["conversation_id"] or "")
            if self._dialect is POSTGRES and conv_id:
                # Canonical lock order: conversation_threads before conversation_task_links.
                conn.execute(
                    f"SELECT conversation_id FROM conversation_threads WHERE conversation_id = {b} FOR UPDATE",
                    (conv_id,),
                ).fetchone()
            lock_suffix = " FOR UPDATE" if self._dialect is POSTGRES else ""
            row = conn.execute(
                f"SELECT * FROM conversation_task_links WHERE task_id = {b}{lock_suffix}",
                (task_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            turn = self._row_to_turn(row)
            manifest_json = json.dumps(tool_artifact_manifest or turn.get("tool_artifact_manifest") or [])
            clarification_text = (
                clarification_summary_text
                if clarification_summary_text is not None
                else turn.get("clarification_summary_text", "")
            )
            history_text = (
                execution_history_text
                if execution_history_text is not None
                else turn.get("execution_history_text", "")
            )
            artifact_summary_json = json.dumps(
                artifact_summary if artifact_summary is not None else turn.get("artifact_summary") or []
            )
            generated_at = (
                now_ts
                if summary_generator
                or user_request_summary
                or assistant_response_summary
                or context_summary_text
                or artifact_summary
                else turn.get("summary_generated_at")
            )
            existing_tainted = bool(turn.get("external_content_tainted"))
            merged_tainted = existing_tainted or bool(external_content_tainted)
            existing_sources = [str(item) for item in (turn.get("taint_sources") or []) if str(item or "").strip()]
            new_sources = [str(item).strip() for item in (taint_sources or ()) if str(item or "").strip()]
            merged_sources = sorted(set(existing_sources) | set(new_sources))[:64]
            existing_origin = str(turn.get("origin_class") or "").strip()
            incoming_origin = str(origin_class or "").strip() if origin_class is not None else ""
            base_origin = incoming_origin or existing_origin
            if base_origin in {"system", "agent", "unknown"}:
                resolved_origin = base_origin
            elif merged_tainted:
                resolved_origin = "external_tainted"
            else:
                resolved_origin = base_origin if base_origin else ""
            conn.execute(
                f"""
                UPDATE conversation_task_links
                SET task_status = {b}, final_answer_text = {b}, clarification_summary_text = {b},
                    execution_history_text = {b}, turn_summary_text = {b}, user_request_summary = {b},
                    assistant_response_summary = {b}, context_summary_text = {b}, artifact_summary_json = {b},
                    summary_generator = {b}, summary_generated_at = {b}, tool_artifact_manifest_json = {b},
                    origin_class = {b}, external_content_tainted = {b}, taint_sources_json = {b},
                    updated_at = {b}
                WHERE task_id = {b}
                """,
                (
                    task_status,
                    final_answer_text or "",
                    clarification_text or "",
                    history_text or "",
                    turn_summary_text or "",
                    user_request_summary if user_request_summary is not None else turn.get("user_request_summary", ""),
                    assistant_response_summary if assistant_response_summary is not None else turn.get("assistant_response_summary", ""),
                    context_summary_text if context_summary_text is not None else turn.get("context_summary_text", ""),
                    artifact_summary_json,
                    summary_generator if summary_generator is not None else turn.get("summary_generator", ""),
                    generated_at,
                    manifest_json,
                    resolved_origin,
                    1 if merged_tainted else 0,
                    json.dumps(merged_sources),
                    now_ts,
                    task_id,
                ),
            )
            if not is_memory_review_turn(turn):
                conn.execute(
                    f"""
                    UPDATE conversation_threads
                    SET latest_task_id = {b}, updated_at = {b}, status = {b}
                    WHERE conversation_id = {b}
                    """,
                    (task_id, now_ts, task_status, turn["conversation_id"]),
                )
            conn.commit()
        return self.get_turn_by_task_id(task_id)

    def record_task_provenance_taint(
        self,
        root_task_id: str,
        *,
        team_id: Optional[str] = None,
        tainted: bool,
        taint_sources: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Durably record per-root-task provenance taint with atomic monotonic OR semantics.

        Once ``external_content_tainted`` is set for a ``root_task_id``, later clean
        handlings, resumes, restarts, or subtask finishes never clear it.
        """

        clean_root = str(root_task_id or "").strip()
        if not clean_root:
            raise ValueError("root_task_id is required to record task provenance taint.")
        clean_team = str(team_id or "").strip() or None
        incoming_sources = [str(item).strip() for item in taint_sources if str(item or "").strip()]
        now_ts = utc_now_iso()
        bind = self._dialect.bind
        row_lock = " FOR UPDATE" if self._dialect == POSTGRES else ""

        with self._write() as conn:
            conn.execute(
                f"""
                INSERT INTO task_provenance_taint (
                    root_task_id, team_id, external_content_tainted, taint_sources_json, recorded_clean, updated_at
                )
                VALUES ({bind}, {bind}, 0, '[]', 0, {bind})
                ON CONFLICT(root_task_id) DO NOTHING
                """,
                (clean_root, clean_team, now_ts),
            )
            row = conn.execute(
                f"""
                SELECT team_id, external_content_tainted, taint_sources_json, recorded_clean
                FROM task_provenance_taint
                WHERE root_task_id = {bind}{row_lock}
                """,
                (clean_root,),
            ).fetchone()
            existing_team = row["team_id"] if row else None
            existing_tainted = bool(row["external_content_tainted"]) if row else False
            existing_clean = bool(row["recorded_clean"]) if row else False
            try:
                parsed_existing = json.loads((row["taint_sources_json"] if row else None) or "[]")
            except json.JSONDecodeError:
                parsed_existing = []
            existing_sources = (
                [str(item).strip() for item in parsed_existing if str(item or "").strip()]
                if isinstance(parsed_existing, list)
                else []
            )
            merged_tainted = existing_tainted or bool(tainted)
            merged_clean = existing_clean or (not bool(tainted))
            merged_sources = sorted(set(existing_sources) | set(incoming_sources))[:64]
            resolved_team = existing_team or clean_team
            conn.execute(
                f"""
                UPDATE task_provenance_taint
                SET team_id = {bind}, external_content_tainted = {bind},
                    taint_sources_json = {bind}, recorded_clean = {bind}, updated_at = {bind}
                WHERE root_task_id = {bind}
                """,
                (
                    resolved_team,
                    1 if merged_tainted else 0,
                    json.dumps(merged_sources),
                    1 if merged_clean else 0,
                    now_ts,
                    clean_root,
                ),
            )
        return {
            "root_task_id": clean_root,
            "team_id": resolved_team,
            "external_content_tainted": merged_tainted,
            "taint_sources": merged_sources,
            "recorded_clean": merged_clean,
            "updated_at": now_ts,
        }

    def get_task_provenance_taint(self, root_task_id: str) -> Optional[dict[str, Any]]:
        clean_root = str(root_task_id or "").strip()
        if not clean_root:
            return None
        found = self.get_tasks_provenance_taint([clean_root])
        return found.get(clean_root)

    def get_tasks_provenance_taint(
        self,
        root_task_ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        unique_ids = sorted({str(tid or "").strip() for tid in root_task_ids if str(tid or "").strip()})
        if not unique_ids:
            return {}
        bind = self._dialect.bind
        placeholders = ", ".join(bind for _ in unique_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT root_task_id, team_id, external_content_tainted, taint_sources_json,
                       recorded_clean, updated_at
                FROM task_provenance_taint
                WHERE root_task_id IN ({placeholders})
                """,
                tuple(unique_ids),
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                parsed_sources = json.loads(row["taint_sources_json"] or "[]")
            except json.JSONDecodeError:
                parsed_sources = []
            sources = (
                [str(item) for item in parsed_sources if str(item or "").strip()]
                if isinstance(parsed_sources, list)
                else []
            )
            rid = str(row["root_task_id"])
            out[rid] = {
                "root_task_id": rid,
                "team_id": row["team_id"],
                "external_content_tainted": bool(row["external_content_tainted"]),
                "taint_sources": sources,
                "recorded_clean": bool(row["recorded_clean"]),
                "updated_at": row["updated_at"],
            }
        return out

    def update_turn_delivery(
        self,
        *,
        task_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        delivery_state: str,
        delivery_via: Optional[str] = None,
        delivered_at: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        if not task_id and not (conversation_id and correlation_id):
            raise ValueError("update_turn_delivery requires task_id or conversation_id + correlation_id")

        with self._connect() as conn:
            row = None
            if task_id:
                row = conn.execute(
                    f"""
                    SELECT conversation_id, task_id
                    FROM conversation_task_links
                    WHERE task_id = {self._dialect.bind}
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (task_id,),
                ).fetchone()
            if row is None and conversation_id and correlation_id:
                row = conn.execute(
                    f"""
                    SELECT conversation_id, task_id
                    FROM conversation_task_links
                    WHERE conversation_id = {self._dialect.bind} AND correlation_id = {self._dialect.bind}
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (conversation_id, correlation_id),
                ).fetchone()
            if row is None:
                return None

            conn.execute(
                f"""
                UPDATE conversation_task_links
                SET delivery_state = {self._dialect.bind}, delivery_via = {self._dialect.bind}, delivered_at = {self._dialect.bind}, updated_at = {self._dialect.bind}
                WHERE conversation_id = {self._dialect.bind} AND task_id = {self._dialect.bind}
                """,
                (
                    delivery_state,
                    delivery_via,
                    delivered_at,
                    utc_now_iso(),
                    row["conversation_id"],
                    row["task_id"],
                ),
            )
            conn.commit()
        return self.get_turn_by_task_id(row["task_id"])

    def apply_protocol1_delivery_receipt(
        self,
        *,
        task_id: str,
        conversation_id: str,
        delivery_state: str,
        delivery_via: str,
        delivered_at: str,
        replay_admission: ReplayAdmission,
    ) -> tuple[Optional[dict[str, Any]], ReplayStatus]:
        """Atomically record ``replay_admission`` and mark the conversation turn delivered (C03)."""

        matched_task_id: Optional[str] = None
        p = self._dialect.bind

        def _apply(conn: Any) -> None:
            nonlocal matched_task_id
            row = conn.execute(
                f"""
                SELECT conversation_id, task_id
                FROM conversation_task_links
                WHERE conversation_id = {p} AND task_id = {p}
                LIMIT 1
                """,
                (conversation_id, task_id),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    f"""
                    SELECT conversation_id, task_id
                    FROM conversation_task_links
                    WHERE task_id = {p}
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (task_id,),
                ).fetchone()
            if row is None:
                return
            matched_task_id = str(row["task_id"])
            conn.execute(
                f"""
                UPDATE conversation_task_links
                SET delivery_state = {p}, delivery_via = {p}, delivered_at = {p}, updated_at = {p}
                WHERE conversation_id = {p} AND task_id = {p}
                """,
                (
                    delivery_state,
                    delivery_via,
                    delivered_at,
                    utc_now_iso(),
                    row["conversation_id"],
                    row["task_id"],
                ),
            )

        with self._connect() as conn:
            conn.begin_write()
            status = admit_once(conn, self._dialect, replay_admission, _apply)
            if status is ReplayStatus.NEW:
                conn.commit()
            else:
                conn.rollback()
        if status is not ReplayStatus.NEW or matched_task_id is None:
            return None, status
        return self.get_turn_by_task_id(matched_task_id), status

    def list_conversations(
        self,
        *,
        limit: int = 10,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 100))
        query = """
            SELECT conversation_id, team_id, owner_canonical_user_id, owner_agent_id, owner_agent_name,
                   requester_name, requester_id, root_task_id, latest_task_id,
                   status, subject_preview, created_at, updated_at,
                   synopsis_markdown, summarized_through_turn_index, last_token_estimate,
                   compactor_type
            FROM conversation_threads
        """
        params: list[Any] = []
        if owner_canonical_user_id is not None:
            query += f" WHERE owner_canonical_user_id = {self._dialect.bind}"
            params.append(owner_canonical_user_id)
        query += f" ORDER BY updated_at DESC LIMIT {self._dialect.bind}"
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        conversations: list[dict[str, Any]] = []
        for row in rows:
            conversations.append(
                {
                    "conversation_id": row["conversation_id"],
                    "team_id": row["team_id"],
                    "owner_canonical_user_id": row["owner_canonical_user_id"],
                    "owner_agent_id": row["owner_agent_id"],
                    "owner_agent_name": row["owner_agent_name"],
                    "requester_name": row["requester_name"],
                    "requester_id": row["requester_id"],
                    "root_task_id": row["root_task_id"],
                    "latest_task_id": row["latest_task_id"],
                    "status": row["status"],
                    "subject_preview": row["subject_preview"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "has_synopsis": bool(row["synopsis_markdown"]),
                    "summarized_through_turn_index": row["summarized_through_turn_index"] or 0,
                    "last_token_estimate": row["last_token_estimate"] or 0,
                    "compactor_type": row["compactor_type"],
                }
            )
        return conversations

    def get_conversation_turns(
        self,
        *,
        conversation_id: str,
        start_turn: int = 1,
        limit: int = 10,
        created_after: Optional[str] = None,
        created_before: Optional[str] = None,
        include_memory_review_turns: bool = True,
    ) -> list[dict[str, Any]]:
        safe_start = max(1, start_turn)
        safe_limit = max(1, min(limit, 200))
        normalized_after, after_dt, after_op = _normalize_created_at_filter(
            created_after,
            boundary="created_after",
        )
        normalized_before, before_dt, before_op = _normalize_created_at_filter(
            created_before,
            boundary="created_before",
        )
        if after_dt is not None and before_dt is not None and after_dt >= before_dt:
            raise ValueError("created_after must be earlier than created_before.")

        query = f"""
            SELECT {{columns}}
            FROM conversation_task_links
            WHERE conversation_id = {self._dialect.bind} AND turn_index >= {self._dialect.bind}
        """.format(columns=TURN_SELECT_COLUMNS)
        params: list[Any] = [conversation_id, safe_start]
        if normalized_after:
            query += f" AND created_at {after_op} {self._dialect.bind}"
            params.append(normalized_after)
        if normalized_before:
            query += f" AND created_at {before_op} {self._dialect.bind}"
            params.append(normalized_before)
        if not include_memory_review_turns:
            query += _exclude_memory_review_turns_sql()
        query += f" ORDER BY turn_index ASC LIMIT {self._dialect.bind}"
        params.append(safe_limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_turn(row) for row in rows]

    def get_recent_turns(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
        *,
        include_pending_delivery: bool = True,
        include_memory_review_turns: bool = False,
        after_turn_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        query = f"""
            SELECT {{columns}}
            FROM conversation_task_links
            WHERE conversation_id = {self._dialect.bind}
        """.format(columns=TURN_SELECT_COLUMNS)
        params: list[Any] = [conversation_id]
        if after_turn_index is not None:
            query += f" AND turn_index > {self._dialect.bind}"
            params.append(int(after_turn_index))
        if not include_pending_delivery:
            visible_states = sorted(MODEL_VISIBLE_TIMER_DELIVERY_STATES)
            placeholders = ", ".join([f"{self._dialect.bind}"] * len(visible_states))
            query += """
            AND (
                requester_type IS NULL
                OR requester_type != 'timer_req'
                OR delivery_state IN ({placeholders})
            )
            """.format(placeholders=placeholders)
            params.extend(visible_states)
        if not include_memory_review_turns:
            query += _exclude_memory_review_turns_sql()
        if limit is not None:
            query = (
                "SELECT * FROM ("
                + query
                + f" ORDER BY turn_index DESC, created_at DESC, task_id DESC LIMIT {self._dialect.bind}"
                + ") AS recent_turns ORDER BY turn_index ASC, created_at ASC, task_id ASC"
            )
            params.append(max(1, limit))
        else:
            query += " ORDER BY turn_index ASC, created_at ASC, task_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_turn(row) for row in rows]

    def get_memory_review_window(
        self,
        *,
        conversation_id: str,
        max_unreviewed_turns: int,
        overlap_turns: int = 0,
        allow_partial: bool = False,
    ) -> Optional[dict[str, Any]]:
        safe_max = max(1, min(int(max_unreviewed_turns or 1), 200))
        safe_overlap = max(0, min(int(overlap_turns or 0), 200))
        eligible_sql = _memory_review_eligible_turn_sql()
        with self._connect() as conn:
            unreviewed_rows = conn.execute(
                f"""
                SELECT turn_index
                FROM conversation_task_links
                WHERE conversation_id = {self._dialect.bind}
                  AND task_status = 'completed'
                  AND memory_review_status = {self._dialect.bind}
{eligible_sql}
                ORDER BY turn_index ASC
                LIMIT {self._dialect.bind}
                """,
                (
                    conversation_id,
                    TURN_MEMORY_REVIEW_UNREVIEWED,
                    safe_max,
                ),
            ).fetchall()
            if not unreviewed_rows:
                return None
            if not allow_partial and len(unreviewed_rows) < safe_max:
                return None

            unreviewed_indexes = [int(row["turn_index"]) for row in unreviewed_rows]
            first_unreviewed = unreviewed_indexes[0]
            last_unreviewed = unreviewed_indexes[-1]
            overlap_rows = (
                conn.execute(
                    f"""
                    SELECT {TURN_SELECT_COLUMNS}
                    FROM conversation_task_links
                    WHERE conversation_id = {self._dialect.bind}
                      AND turn_index < {self._dialect.bind}
                      AND task_status = 'completed'
{eligible_sql}
                    ORDER BY turn_index DESC
                    LIMIT {self._dialect.bind}
                    """,
                    (conversation_id, first_unreviewed, safe_overlap),
                ).fetchall()
                if safe_overlap > 0
                else []
            )
            window_rows = conn.execute(
                f"""
                SELECT {TURN_SELECT_COLUMNS}
                FROM conversation_task_links
                WHERE conversation_id = {self._dialect.bind}
                  AND turn_index >= {self._dialect.bind}
                  AND turn_index <= {self._dialect.bind}
                  AND task_status = 'completed'
{eligible_sql}
                ORDER BY turn_index ASC
                """,
                (conversation_id, first_unreviewed, last_unreviewed),
            ).fetchall()
            taint_row = conn.execute(
                f"""
                SELECT MIN(turn_index) AS earliest_tainted_turn
                FROM conversation_task_links
                WHERE conversation_id = {self._dialect.bind}
                  AND (external_content_tainted = 1 OR origin_class = 'external_tainted')
                """,
                (conversation_id,),
            ).fetchone()

        earliest_tainted_turn = (
            int(taint_row["earliest_tainted_turn"])
            if taint_row is not None and taint_row["earliest_tainted_turn"] is not None
            else None
        )
        overlap_list = [
            turn
            for turn in (self._row_to_turn(row) for row in reversed(overlap_rows))
            if _is_memory_review_source_turn(turn)
        ]
        window_list = [
            turn
            for turn in (self._row_to_turn(row) for row in window_rows)
            if _is_memory_review_source_turn(turn)
        ]
        turns = overlap_list + window_list
        window_start = int(overlap_list[0]["turn_index"]) if overlap_list else first_unreviewed
        window_end = last_unreviewed
        return {
            "conversation_id": conversation_id,
            "window_start_turn": window_start,
            "window_end_turn": window_end,
            "first_unreviewed_turn": first_unreviewed,
            "last_unreviewed_turn": last_unreviewed,
            "unreviewed_turn_indexes": unreviewed_indexes,
            "unreviewed_count": len(unreviewed_indexes),
            "overlap_turns": len(overlap_list),
            "earliest_tainted_turn": earliest_tainted_turn,
            "turns": turns,
        }

    def get_earliest_tainted_turn_index(self, conversation_id: str) -> Optional[int]:
        """Return the smallest turn_index with external content taint in this conversation, if any."""
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT MIN(turn_index) AS earliest_tainted_turn
                FROM conversation_task_links
                WHERE conversation_id = {self._dialect.bind}
                  AND (
                      external_content_tainted = 1
                      OR COALESCE(origin_class, '') IN ('', 'external_tainted', 'unknown')
                  )
                """,
                (conversation_id,),
            ).fetchone()
        if row is None or row["earliest_tainted_turn"] is None:
            return None
        return int(row["earliest_tainted_turn"])

    def list_conversation_memory_review_candidates(
        self,
        *,
        team_id: Optional[str] = None,
        stale_before_utc: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit or 50), 500))
        excluded_modes_sql = ", ".join(f"'{mode}'" for mode in SYSTEM_AUTOMATION_DELIVERY_MODES)
        worker_prefix_len = len(WORKER_CONVERSATION_PREFIX)
        query = f"""
            SELECT
                ct.conversation_id,
                ct.team_id,
                ct.latest_task_id,
                ct.status,
                ct.subject_preview,
                ct.updated_at,
                COUNT(tl.turn_index) AS unreviewed_count,
                MIN(tl.turn_index) AS first_unreviewed_turn,
                MAX(tl.turn_index) AS last_unreviewed_turn
            FROM conversation_threads ct
            JOIN conversation_task_links tl ON tl.conversation_id = ct.conversation_id
            WHERE tl.task_status = 'completed'
              AND tl.memory_review_status = {self._dialect.bind}
              AND SUBSTR(ct.conversation_id, 1, {worker_prefix_len}) <> '{WORKER_CONVERSATION_PREFIX}'
              AND (ct.owner_named_agent_type IS NULL OR ct.owner_named_agent_type = '' OR ct.owner_named_agent_type = '{TEAM_LEAD_AGENT_TYPE}')
              AND (tl.owner_named_agent_type IS NULL OR tl.owner_named_agent_type = '' OR tl.owner_named_agent_type = '{TEAM_LEAD_AGENT_TYPE}')
              AND COALESCE(tl.delivery_mode, '') NOT IN ({excluded_modes_sql})
{_memory_review_eligible_turn_sql("tl")}
        """
        params: list[Any] = [
            TURN_MEMORY_REVIEW_UNREVIEWED,
        ]
        if team_id:
            query += f" AND ct.team_id = {self._dialect.bind}"
            params.append(team_id)
        if canonical_user_id:
            query += f" AND ct.owner_canonical_user_id = {self._dialect.bind}"
            params.append(canonical_user_id)
        if stale_before_utc:
            query += f" AND ct.updated_at <= {self._dialect.bind}"
            params.append(stale_before_utc)
        query += f"""
            GROUP BY ct.conversation_id, ct.team_id, ct.latest_task_id, ct.status, ct.subject_preview, ct.updated_at
            ORDER BY ct.updated_at ASC, ct.conversation_id ASC
            LIMIT {self._dialect.bind}
        """
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            {
                "conversation_id": row["conversation_id"],
                "team_id": row["team_id"],
                "latest_task_id": row["latest_task_id"],
                "status": row["status"],
                "subject_preview": row["subject_preview"],
                "updated_at": row["updated_at"],
                "unreviewed_count": int(row["unreviewed_count"] or 0),
                "first_unreviewed_turn": int(row["first_unreviewed_turn"] or 0),
                "last_unreviewed_turn": int(row["last_unreviewed_turn"] or 0),
            }
            for row in rows
        ]

    def mark_turns_memory_review_queued(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
    ) -> int:
        now_ts = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE conversation_task_links
                SET memory_review_status = {self._dialect.bind},
                    memory_review_job_id = {self._dialect.bind},
                    memory_review_queued_at_utc = {self._dialect.bind},
                    updated_at = {self._dialect.bind}
                WHERE conversation_id = {self._dialect.bind}
                  AND turn_index BETWEEN {self._dialect.bind} AND {self._dialect.bind}
                  AND task_status = 'completed'
                  AND memory_review_status IN ({self._dialect.bind}, {self._dialect.bind})
{_memory_review_eligible_turn_sql()}
                """,
                (
                    TURN_MEMORY_REVIEW_QUEUED,
                    review_job_id,
                    now_ts,
                    now_ts,
                    conversation_id,
                    int(start_turn),
                    int(end_turn),
                    TURN_MEMORY_REVIEW_UNREVIEWED,
                    TURN_MEMORY_REVIEW_FAILED,
                ),
            )
            conn.commit()
        return int(cursor.rowcount or 0)

    def mark_turns_memory_reviewed(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
        reviewed_by_agent_id: Optional[str] = None,
    ) -> int:
        now_ts = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE conversation_task_links
                SET memory_review_status = {self._dialect.bind},
                    memory_review_job_id = {self._dialect.bind},
                    memory_reviewed_at_utc = {self._dialect.bind},
                    memory_reviewed_by_agent_id = {self._dialect.bind},
                    updated_at = {self._dialect.bind}
                WHERE conversation_id = {self._dialect.bind}
                  AND turn_index BETWEEN {self._dialect.bind} AND {self._dialect.bind}
                  AND task_status = 'completed'
                  AND (
                        memory_review_job_id = {self._dialect.bind}
                        OR memory_review_status IN ({self._dialect.bind}, {self._dialect.bind})
                  )
{_memory_review_eligible_turn_sql()}
                """,
                (
                    TURN_MEMORY_REVIEW_REVIEWED,
                    review_job_id,
                    now_ts,
                    reviewed_by_agent_id,
                    now_ts,
                    conversation_id,
                    int(start_turn),
                    int(end_turn),
                    review_job_id,
                    TURN_MEMORY_REVIEW_UNREVIEWED,
                    TURN_MEMORY_REVIEW_FAILED,
                ),
            )
            conn.commit()
        return int(cursor.rowcount or 0)

    def list_dream_consolidation_candidates(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        exclude_conversation_ids: Optional[Sequence[str]] = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Return completed, unconsolidated human-lead turns for one verified person."""

        owner = str(owner_canonical_user_id or "").strip()
        if not owner:
            return []
        safe_limit = max(1, min(int(limit or 40), 200))
        b = self._dialect.bind
        where_parts = [
            f"ctl.owner_canonical_user_id = {b}",
            f"ct.owner_canonical_user_id = {b}",
            "ctl.task_status = 'completed'",
            "ctl.dream_consolidated_at_utc IS NULL",
            f"NOT (COALESCE(ctl.conversation_id, '') LIKE {b})",
            f"(ct.owner_named_agent_type IS NULL OR ct.owner_named_agent_type = '' OR ct.owner_named_agent_type = {b})",
            f"(ctl.owner_named_agent_type IS NULL OR ctl.owner_named_agent_type = '' OR ctl.owner_named_agent_type = {b})",
            f"COALESCE(ctl.delivery_mode, '') != {b}",
            f"NOT (COALESCE(ctl.problem_text, '') LIKE {b})",
            "(ctl.requester_type IS NULL OR ctl.requester_type = '' OR ctl.requester_type = 'user_req')",
        ]
        params: list[Any] = [
            owner,
            owner,
            f"{WORKER_CONVERSATION_PREFIX}%",
            TEAM_LEAD_AGENT_TYPE,
            TEAM_LEAD_AGENT_TYPE,
            MEMORY_REVIEW_DELIVERY_MODE,
            f"{MEMORY_REVIEW_PROMPT_PREFIX}%",
        ]
        if team_id:
            where_parts.append(f"ct.team_id = {b}")
            params.append(str(team_id).strip())
        if conversation_id:
            where_parts.append(f"ctl.conversation_id = {b}")
            params.append(str(conversation_id).strip())
        excluded = sorted({str(cid).strip() for cid in (exclude_conversation_ids or ()) if str(cid).strip()})
        if excluded:
            ex_marks = ", ".join(b for _ in excluded)
            where_parts.append(f"ctl.conversation_id NOT IN ({ex_marks})")
            params.extend(excluded)
        sys_modes = tuple(sorted(SYSTEM_AUTOMATION_DELIVERY_MODES))
        if sys_modes:
            marks = ", ".join(b for _ in sys_modes)
            where_parts.append(f"COALESCE(ctl.delivery_mode, '') NOT IN ({marks})")
            params.extend(sys_modes)
        where_sql = " AND ".join(where_parts)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    ctl.conversation_id, ctl.task_id, ctl.followup_to_task_id, ctl.turn_index,
                    ctl.owner_canonical_user_id, ctl.owner_agent_id, ctl.owner_named_agent_type,
                    ctl.requester_name, ctl.requester_id, ctl.requester_type,
                    ctl.correlation_id, ctl.delivery_mode, ctl.delivery_state, ctl.delivery_via, ctl.delivered_at,
                    ctl.task_status, ctl.problem_text, ctl.final_answer_text, ctl.clarification_summary_text,
                    ctl.execution_history_text, ctl.turn_summary_text, ctl.user_request_summary,
                    ctl.assistant_response_summary, ctl.context_summary_text, ctl.artifact_summary_json,
                    ctl.summary_generator, ctl.summary_generated_at, ctl.tool_artifact_manifest_json,
                    ctl.gateway_context_json, ctl.attachments_json, ctl.attachments_recorded,
                    ctl.memory_review_status, ctl.memory_review_job_id, ctl.memory_review_queued_at_utc,
                    ctl.memory_reviewed_at_utc, ctl.memory_reviewed_by_agent_id,
                    ctl.dream_consolidated_at_utc, ctl.dream_episode_id,
                    ctl.origin_class, ctl.external_content_tainted, ctl.taint_sources_json,
                    ctl.created_at, ctl.updated_at
                FROM conversation_task_links ctl
                INNER JOIN conversation_threads ct ON ct.conversation_id = ctl.conversation_id
                WHERE {where_sql}
                ORDER BY ctl.created_at ASC, ctl.conversation_id ASC, ctl.turn_index ASC
                LIMIT {b}
                """,
                (*params, safe_limit),
            ).fetchall()
        return [self._row_to_turn(row) for row in rows]

    def has_older_unconsolidated_dream_turn(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        before_created_at: str = "",
        current_conversation_id: Optional[str] = None,
        current_turn_index: int = 0,
    ) -> bool:
        """Return True when any earlier non-failed unconsolidated turn exists (including unfinished or same-thread turns)."""

        owner = str(owner_canonical_user_id or "").strip()
        clean_ts = str(before_created_at or "").strip()
        clean_cid = str(current_conversation_id or "").strip()
        cur_idx = int(current_turn_index or 0)
        if not owner or (not clean_ts and not (clean_cid and cur_idx > 1)):
            return False
        b = self._dialect.bind
        where_parts = [
            f"ctl.owner_canonical_user_id = {b}",
            f"ct.owner_canonical_user_id = {b}",
            "ctl.dream_consolidated_at_utc IS NULL",
            "COALESCE(ctl.task_status, '') NOT IN ('failed', 'cancelled')",
            f"NOT (COALESCE(ctl.conversation_id, '') LIKE {b})",
            f"(ct.owner_named_agent_type IS NULL OR ct.owner_named_agent_type = '' OR ct.owner_named_agent_type = {b})",
            f"(ctl.owner_named_agent_type IS NULL OR ctl.owner_named_agent_type = '' OR ctl.owner_named_agent_type = {b})",
            f"COALESCE(ctl.delivery_mode, '') != {b}",
            f"NOT (COALESCE(ctl.problem_text, '') LIKE {b})",
            "(ctl.requester_type IS NULL OR ctl.requester_type = '' OR ctl.requester_type = 'user_req')",
        ]
        params: list[Any] = [
            owner,
            owner,
            f"{WORKER_CONVERSATION_PREFIX}%",
            TEAM_LEAD_AGENT_TYPE,
            TEAM_LEAD_AGENT_TYPE,
            MEMORY_REVIEW_DELIVERY_MODE,
            f"{MEMORY_REVIEW_PROMPT_PREFIX}%",
        ]
        if team_id:
            where_parts.append(f"ct.team_id = {b}")
            params.append(str(team_id).strip())
        sys_modes = tuple(sorted(SYSTEM_AUTOMATION_DELIVERY_MODES))
        if sys_modes:
            marks = ", ".join(b for _ in sys_modes)
            where_parts.append(f"COALESCE(ctl.delivery_mode, '') NOT IN ({marks})")
            params.extend(sys_modes)

        order_predicates: list[str] = []
        if clean_ts:
            order_predicates.append(f"ctl.created_at < {b}")
            params.append(clean_ts)
        if clean_cid and cur_idx > 1:
            order_predicates.append(f"(ctl.conversation_id = {b} AND ctl.turn_index < {b})")
            params.extend([clean_cid, cur_idx])
        where_parts.append("(" + " OR ".join(order_predicates) + ")")
        where_sql = " AND ".join(where_parts)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT 1
                FROM conversation_task_links ctl
                INNER JOIN conversation_threads ct ON ct.conversation_id = ctl.conversation_id
                WHERE {where_sql}
                LIMIT 1
                """,
                tuple(params),
            ).fetchone()
        return row is not None

    def mark_turns_memory_review_failed(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
    ) -> int:
        now_ts = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE conversation_task_links
                SET memory_review_status = {self._dialect.bind},
                    updated_at = {self._dialect.bind}
                WHERE conversation_id = {self._dialect.bind}
                  AND turn_index BETWEEN {self._dialect.bind} AND {self._dialect.bind}
                  AND task_status = 'completed'
                  AND memory_review_job_id = {self._dialect.bind}
                """,
                (
                    TURN_MEMORY_REVIEW_FAILED,
                    now_ts,
                    conversation_id,
                    int(start_turn),
                    int(end_turn),
                    review_job_id,
                ),
            )
            conn.commit()
        return int(cursor.rowcount or 0)

    @contextmanager
    def _write(self) -> Iterator[Any]:
        with self._connect() as conn:
            conn.begin_write()
            yield conn
            conn.commit()

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]:
        with self._connect() as conn:
            return stored_outcome(conn, self._dialect, command_outcome.team_id, command_outcome.retry_key)

    def save_command_refusal(self, command_outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]:
        with self._write() as conn:
            return save_refusal(conn, self._dialect, command_outcome, reply)

    def purge_command_outcomes(self, now: datetime) -> int:
        with self._write() as conn:
            return purge_expired(conn, self._dialect, now)

    def tag_thread(self, *, conversation_id: str, tag: str, team_id: Optional[str] = None,
                   canonical_user_id: Optional[str] = None, source: str = "manual",
                   created_by_agent_id: Optional[str] = None,
                   from_tainted_turn: bool = False) -> dict[str, Any]:
        return self.tag_thread_with_tags(conversation_id=conversation_id, tags=[tag], team_id=team_id,
                                canonical_user_id=canonical_user_id, source=source,
                                created_by_agent_id=created_by_agent_id,
                                from_tainted_turn=from_tainted_turn)[0]

    def tag_thread_with_tags(self, *, conversation_id: str, tags: list[str], team_id: Optional[str] = None,
                    canonical_user_id: Optional[str] = None, source: str = "manual",
                    created_by_agent_id: Optional[str] = None,
                    from_tainted_turn: bool = False,
                    command_outcome: Optional[CommandOutcome] = None) -> list[dict[str, Any]]:
        """All tags and the command reply commit together, after checking the retry key under the write lock.

        Upserts also handle automatic tagging racing a person's command. A retry must
        never restore a tag or privacy setting changed by a newer command.
        """

        normalized = normalize_topic_tags(tags, reject_secrets=True)
        with self._write() as conn:
            if command_outcome is not None:
                command_outcome.raise_if_stored(conn, self._dialect)
            thread = conn.execute(
                f"SELECT team_id FROM conversation_threads WHERE conversation_id = {self._dialect.bind}",
                (conversation_id,),
            ).fetchone()
            if thread is None:
                raise ValueError("That conversation was not found.")
            resolved_team_id = team_id if team_id is not None else thread["team_id"]
            rows = [self._tag_thread_row(conn, conversation_id, tag, resolved_team_id,
                                         str(canonical_user_id or "").strip(), source, created_by_agent_id,
                                         from_tainted_turn=bool(from_tainted_turn))
                    for tag in normalized]
            if command_outcome is not None:
                command_outcome.save(conn, self._dialect, rows)
        return rows

    def _tag_thread_row(self, conn: Any, conversation_id: str, tag: str, team_id: Optional[str],
                        person_id: str, source: str, agent_id: Optional[str],
                        *, from_tainted_turn: bool = False) -> dict[str, Any]:
        now = utc_now_iso()
        p = self._dialect.bind
        tainted_int = 1 if from_tainted_turn else 0
        conn.execute(
            f"""
            INSERT INTO conversation_thread_tags
                (conversation_id, tag, team_id, canonical_user_id, source, status,
                 created_by_agent_id, from_tainted_turn, created_at, updated_at)
            VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
            ON CONFLICT (conversation_id, tag) DO UPDATE SET
                team_id = excluded.team_id, canonical_user_id = excluded.canonical_user_id,
                source = excluded.source, status = excluded.status,
                created_by_agent_id = excluded.created_by_agent_id,
                from_tainted_turn = CASE
                    WHEN excluded.source = 'manual' THEN 0
                    WHEN conversation_thread_tags.from_tainted_turn > excluded.from_tainted_turn
                        THEN conversation_thread_tags.from_tainted_turn
                    ELSE excluded.from_tainted_turn
                END,
                updated_at = excluded.updated_at
            """,
            (conversation_id, tag, team_id, person_id, source or "manual", "active", agent_id, tainted_int, now, now),
        )
        row = conn.execute(
            f"SELECT * FROM conversation_thread_tags WHERE conversation_id = {p} AND tag = {p}",
            (conversation_id, tag),
        ).fetchone()
        return self._row_to_topic_tag(row)

    def untag_thread(self, *, conversation_id: str, tag: str) -> bool:
        normalized_tag = normalize_topic_tag(tag)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE conversation_thread_tags
                SET status = {self._dialect.bind}, updated_at = {self._dialect.bind}
                WHERE conversation_id = {self._dialect.bind} AND tag = {self._dialect.bind} AND status = {self._dialect.bind}
                """,
                ("inactive", utc_now_iso(), conversation_id, normalized_tag, "active"),
            )
            conn.commit()
        return bool(cursor.rowcount)

    def list_thread_tags(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT conversation_id, tag, team_id, canonical_user_id, source, status,
                       created_by_agent_id, from_tainted_turn, created_at, updated_at
                FROM conversation_thread_tags
                WHERE conversation_id = {self._dialect.bind} AND status = {self._dialect.bind}
                ORDER BY tag ASC
                """,
                (conversation_id, "active"),
            ).fetchall()
        return self._visible_topic_tags(rows)

    def _visible_topic_tags(self, rows: list[Any]) -> list[dict[str, Any]]:
        hidden = sum(len(row["tag"]) > TOPIC_TAG_MAX for row in rows)
        if hidden:
            self._logger.warning("Omitted stored topic tags longer than the limit. "
                                 "event=topic_tags_omitted count=%s limit=%s", hidden, TOPIC_TAG_MAX)
        return [self._row_to_topic_tag(row) for row in rows if len(row["tag"]) <= TOPIC_TAG_MAX]

    def list_known_thread_tags(
        self,
        *,
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit or 200), 1000))
        query = f"""
            FROM conversation_thread_tags tt
            LEFT JOIN conversation_threads ct ON ct.conversation_id = tt.conversation_id
            WHERE tt.status = {self._dialect.bind}
        """
        params: list[Any] = ["active"]
        if team_id:
            query += f" AND (tt.team_id = {self._dialect.bind} OR ct.team_id = {self._dialect.bind})"
            params.extend([team_id, team_id])
        if canonical_user_id:
            query += f" AND ct.owner_canonical_user_id = {self._dialect.bind}"
            params.append(canonical_user_id)
            query += f" AND (tt.canonical_user_id = '' OR tt.canonical_user_id = {self._dialect.bind})"
            params.append(canonical_user_id)
        else:
            query += " AND tt.canonical_user_id = ''"
        with self._connect() as conn:
            hidden = conn.execute(
                f"SELECT COUNT(*) AS count {query} AND LENGTH(tt.tag) > {TOPIC_TAG_MAX}", params,
            ).fetchone()["count"]
        if hidden:
            self._logger.warning("Omitted stored topic tags longer than the limit. "
                                 "event=topic_tags_omitted person=%s count=%s limit=%s",
                                 canonical_user_id, hidden, TOPIC_TAG_MAX)
        query += f" AND LENGTH(tt.tag) <= {TOPIC_TAG_MAX}"
        query = ("SELECT tt.tag, COUNT(DISTINCT tt.conversation_id) AS thread_count, "
                 f"MAX(tt.updated_at) AS updated_at {query}")
        query += f" GROUP BY tt.tag ORDER BY updated_at DESC, tt.tag ASC LIMIT {self._dialect.bind}"
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "tag": row["tag"],
                "thread_count": int(row["thread_count"] or 0),
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def find_threads_by_tags(
        self,
        *,
        tags: list[str],
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        normalized_tags = []
        seen: set[str] = set()
        for tag in tags:
            normalized = normalize_topic_tag(tag)
            if normalized not in seen:
                normalized_tags.append(normalized)
                seen.add(normalized)
        if not normalized_tags:
            return []
        placeholders = ", ".join(f"{self._dialect.bind}" for _ in normalized_tags)
        safe_limit = max(1, min(int(limit or 10), 100))
        query = f"""
            SELECT tt.tag, ct.conversation_id, ct.team_id, ct.owner_agent_name,
                   ct.requester_name, ct.requester_id, ct.latest_task_id, ct.status,
                   ct.subject_preview, ct.updated_at, ct.synopsis_markdown
            FROM conversation_thread_tags tt
            JOIN conversation_threads ct ON ct.conversation_id = tt.conversation_id
            WHERE tt.status = {self._dialect.bind}
              AND tt.tag IN ({placeholders})
        """
        params: list[Any] = ["active", *normalized_tags]
        if team_id:
            query += f" AND (tt.team_id = {self._dialect.bind} OR ct.team_id = {self._dialect.bind})"
            params.extend([team_id, team_id])
        if canonical_user_id:
            query += f" AND ct.owner_canonical_user_id = {self._dialect.bind}"
            params.append(canonical_user_id)
            query += f" AND (tt.canonical_user_id = '' OR tt.canonical_user_id = {self._dialect.bind})"
            params.append(canonical_user_id)
        else:
            query += " AND tt.canonical_user_id = ''"
        query += " ORDER BY ct.updated_at DESC, ct.conversation_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            conversation_id = row["conversation_id"]
            item = grouped.setdefault(
                conversation_id,
                {
                    "conversation_id": conversation_id,
                    "team_id": row["team_id"],
                    "owner_agent_name": row["owner_agent_name"],
                    "requester_name": row["requester_name"],
                    "requester_id": row["requester_id"],
                    "latest_task_id": row["latest_task_id"],
                    "status": row["status"],
                    "subject_preview": row["subject_preview"],
                    "updated_at": row["updated_at"],
                    "synopsis_markdown": row["synopsis_markdown"] or "",
                    "matched_tags": [],
                },
            )
            item["matched_tags"].append(row["tag"])
        return list(grouped.values())[:safe_limit]

    @staticmethod
    def _validate_scope_and_kind(scope_kind: str, tag_kind: str) -> tuple[str, str]:
        clean_scope = str(scope_kind or SCOPE_KIND_PERSONAL).strip().lower()
        if clean_scope not in VALID_SCOPE_KINDS:
            raise ValueError(f"Unsupported scope_kind: {clean_scope!r}")
        clean_kind = str(tag_kind or TAG_KIND_SEMANTIC).strip().lower()
        if clean_kind not in VALID_TAG_KINDS:
            raise ValueError(f"Unsupported tag_kind: {clean_kind!r}")
        return clean_scope, clean_kind

    @staticmethod
    def _encode_signal_flags(
        existing_json: Optional[str],
        incoming: Optional[Mapping[str, Any]],
    ) -> str:
        merged: dict[str, Any] = {}
        if existing_json:
            parsed = _json_loads(existing_json, {})
            if isinstance(parsed, dict):
                merged.update(sanitize_turn_signal_flags(parsed))
        if incoming is not None:
            merged.update(sanitize_turn_signal_flags(incoming))
        return json.dumps(merged, ensure_ascii=True, sort_keys=True)

    def _upsert_turn_tag_on_conn(
        self,
        conn: Any,
        *,
        conversation_id: str,
        turn_index: int,
        normalized_tag: str,
        team_id: Optional[str],
        canonical_user_id: Optional[str],
        source: str,
        status: str,
        created_by_agent_id: Optional[str],
        scope_kind: str,
        tag_kind: str,
        from_tainted_turn: bool,
        signal_flags: Optional[Mapping[str, Any]],
        now_ts: str,
    ) -> None:
        b = self._dialect.bind
        lock_clause = self._dialect.for_update
        existing = conn.execute(
            f"""
            SELECT conversation_id, turn_index, tag, team_id, canonical_user_id, source,
                   created_by_agent_id, scope_kind, tag_kind, from_tainted_turn, signal_flags_json
            FROM conversation_turn_tags
            WHERE conversation_id = {b} AND turn_index = {b} AND tag = {b}
            {lock_clause}
            """,
            (conversation_id, int(turn_index), normalized_tag),
        ).fetchone()
        clean_user = str(canonical_user_id or "").strip()
        if existing is None:
            flags_json = self._encode_signal_flags(None, signal_flags)
            conn.execute(
                f"""
                INSERT INTO conversation_turn_tags (
                    conversation_id, turn_index, tag, team_id, canonical_user_id, source,
                    status, created_by_agent_id, scope_kind, tag_kind, from_tainted_turn,
                    signal_flags_json, created_at, updated_at
                ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
                """,
                (
                    conversation_id,
                    int(turn_index),
                    normalized_tag,
                    team_id,
                    clean_user,
                    source or "manual",
                    status,
                    created_by_agent_id,
                    scope_kind,
                    tag_kind,
                    1 if from_tainted_turn else 0,
                    flags_json,
                    now_ts,
                    now_ts,
                ),
            )
            return

        # Enforce precedence (manual > structural > semantic), personal-scope retention, and monotonic taint.
        # Pre-upgrade or restored manual/agent_tool rows carry column default 'semantic',
        # so treat existing source in ('manual', 'agent_tool') as manual rank.
        existing_source = str(existing["source"] or "").strip().lower()
        existing_kind = str(existing["tag_kind"] or TAG_KIND_SEMANTIC).strip().lower()
        existing_scope = str(existing["scope_kind"] or scope_kind).strip().lower() or scope_kind
        existing_user = str(existing["canonical_user_id"] or "").strip()
        if existing_source in {"manual", "agent_tool"}:
            existing_kind = TAG_KIND_MANUAL
        existing_rank = TAG_KIND_PRECEDENCE.get(existing_kind, 1)
        incoming_rank = TAG_KIND_PRECEDENCE.get(tag_kind, 1)
        if existing_rank > incoming_rank:
            effective_kind = existing_kind
            effective_source = str(existing["source"] or source or "manual")
            effective_scope = existing_scope
            effective_user = existing_user or clean_user
            effective_team_id = existing["team_id"] if existing["team_id"] not in (None, "") else team_id
            effective_created_by = (
                existing["created_by_agent_id"]
                if existing["created_by_agent_id"] not in (None, "")
                else created_by_agent_id
            )
        elif existing_rank == incoming_rank:
            effective_kind = tag_kind
            effective_source = source or str(existing["source"] or "manual")
            effective_team_id = team_id
            effective_created_by = created_by_agent_id
            if existing_scope == SCOPE_KIND_PERSONAL or scope_kind == SCOPE_KIND_PERSONAL:
                effective_scope = SCOPE_KIND_PERSONAL
                effective_user = existing_user or clean_user
            else:
                effective_scope = scope_kind
                effective_user = clean_user or existing_user
        else:
            effective_kind = tag_kind
            effective_source = source or "manual"
            effective_team_id = team_id
            effective_created_by = created_by_agent_id
            if existing_scope == SCOPE_KIND_PERSONAL and scope_kind != SCOPE_KIND_PERSONAL:
                effective_scope = SCOPE_KIND_PERSONAL
                effective_user = existing_user or clean_user
            else:
                effective_scope = scope_kind
                effective_user = clean_user or existing_user
        effective_tainted = 1 if (bool(existing["from_tainted_turn"]) or bool(from_tainted_turn)) else 0
        flags_json = (
            self._encode_signal_flags(existing["signal_flags_json"], signal_flags)
            if signal_flags is not None
            else str(existing["signal_flags_json"] or "{}")
        )
        conn.execute(
            f"""
            UPDATE conversation_turn_tags
            SET team_id = {b}, canonical_user_id = {b}, source = {b}, status = {b},
                created_by_agent_id = {b}, scope_kind = {b}, tag_kind = {b},
                from_tainted_turn = {b}, signal_flags_json = {b}, updated_at = {b}
            WHERE conversation_id = {b} AND turn_index = {b} AND tag = {b}
            """,
            (
                effective_team_id,
                effective_user,
                effective_source,
                status,
                effective_created_by,
                effective_scope,
                effective_kind,
                effective_tainted,
                flags_json,
                now_ts,
                conversation_id,
                int(turn_index),
                normalized_tag,
            ),
        )

    def tag_turn(
        self,
        *,
        conversation_id: str,
        turn_index: int,
        tag: str,
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        source: str = "manual",
        created_by_agent_id: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
        tag_kind: str = TAG_KIND_SEMANTIC,
        from_tainted_turn: bool = False,
        signal_flags: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        clean_scope, clean_kind = self._validate_scope_and_kind(scope_kind, tag_kind)
        normalized_tag = normalize_tag_for_kind(tag, tag_kind=clean_kind, reject_secrets=True)
        now_ts = utc_now_iso()
        b = self._dialect.bind
        with self._write() as conn:
            effective_from_tainted = bool(from_tainted_turn)
            if not effective_from_tainted:
                turn_row = conn.execute(
                    f"""
                    SELECT external_content_tainted, origin_class, task_status
                    FROM conversation_task_links
                    WHERE conversation_id = {b} AND turn_index = {b}
                    """,
                    (conversation_id, int(turn_index)),
                ).fetchone()
                if turn_row is not None:
                    origin_norm = str(turn_row["origin_class"] or "").strip().lower()
                    status_norm = str(turn_row["task_status"] or "").strip().lower()
                    is_finished_turn = status_norm in {
                        "completed",
                        "failed",
                        "cancelled",
                        "abandoned",
                    }
                    if (
                        bool(turn_row["external_content_tainted"])
                        or origin_norm in {"external_tainted", "unknown"}
                        or (origin_norm == "" and is_finished_turn)
                    ):
                        effective_from_tainted = True
            self._upsert_turn_tag_on_conn(
                conn,
                conversation_id=conversation_id,
                turn_index=int(turn_index),
                normalized_tag=normalized_tag,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                source=source or "manual",
                status="active",
                created_by_agent_id=created_by_agent_id,
                scope_kind=clean_scope,
                tag_kind=clean_kind,
                from_tainted_turn=effective_from_tainted,
                signal_flags=None,
                now_ts=now_ts,
            )
            if signal_flags is not None:
                self._upsert_turn_tag_on_conn(
                    conn,
                    conversation_id=conversation_id,
                    turn_index=int(turn_index),
                    normalized_tag=TURN_SIGNAL_CARRIER_TAG,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                    source=source or "manual",
                    status=TURN_SIGNAL_CARRIER_STATUS,
                    created_by_agent_id=created_by_agent_id,
                    scope_kind=clean_scope,
                    tag_kind=TAG_KIND_SEMANTIC,
                    from_tainted_turn=effective_from_tainted,
                    signal_flags=signal_flags,
                    now_ts=now_ts,
                )
        tags = self.list_turn_tags(conversation_id=conversation_id, turn_index=int(turn_index))
        return next(item for item in tags if item["tag"] == normalized_tag)

    def persist_turn_tags_if_turn_alive(
        self,
        *,
        conversation_id: str,
        turn_index: int,
        expected_owner_canonical_user_id: str,
        expected_task_id: Optional[str] = None,
        tags: Sequence[str] = (),
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        source: str = "system1_semantic",
        created_by_agent_id: Optional[str] = None,
        scope_kind: str = SCOPE_KIND_PERSONAL,
        tag_kind: str = TAG_KIND_SEMANTIC,
        from_tainted_turn: bool = False,
        signal_flags: Optional[Mapping[str, Any]] = None,
        max_tags: int = 10,
    ) -> dict[str, Any]:
        """Atomically persist tags and carrier signal flags only while the turn still exists with the same owner.

        Opens a write transaction immediately (``BEGIN IMMEDIATE`` on SQLite, advisory write lock
        plus ``FOR UPDATE`` on ``conversation_task_links`` on PostgreSQL) following the canonical
        ``conversation_task_links`` -> ``conversation_turn_tags`` lock order so concurrent history
        clean-up or person departure cannot interleave and leave orphaned rows.
        """

        clean_scope, clean_kind = self._validate_scope_and_kind(scope_kind, tag_kind)
        safe_limit = max(1, min(int(max_tags or 10), 20))
        normalized_tags: list[str] = []
        seen: set[str] = set()
        for raw_tag in tags:
            if len(normalized_tags) >= safe_limit:
                break
            try:
                norm = normalize_tag_for_kind(
                    str(raw_tag or ""),
                    tag_kind=clean_kind,
                    reject_secrets=True,
                )
            except TopicTagInputError:
                self._logger.debug(
                    "Skipped invalid, overlong, or secret-matching turn tag candidate. "
                    "event=turn_tag_candidate_skipped conversation_id=%s turn_index=%s tag_kind=%s",
                    conversation_id,
                    int(turn_index),
                    clean_kind,
                )
                continue
            if norm not in seen:
                seen.add(norm)
                normalized_tags.append(norm)

        sanitized_signals = sanitize_turn_signal_flags(signal_flags) if signal_flags is not None else None
        if not normalized_tags and sanitized_signals is None:
            return {"persisted": False, "tags": [], "signals_persisted": False}

        now_ts = utc_now_iso()
        b = self._dialect.bind
        lock_clause = self._dialect.for_update
        expected_owner = str(expected_owner_canonical_user_id or "").strip()
        clean_expected_task = str(expected_task_id or "").strip() or None
        with self._write() as conn:
            turn_row = conn.execute(
                f"""
                SELECT owner_canonical_user_id, task_id
                FROM conversation_task_links
                WHERE conversation_id = {b} AND turn_index = {b}
                {lock_clause}
                """,
                (conversation_id, int(turn_index)),
            ).fetchone()
            if turn_row is None:
                self._logger.info(
                    "Dropped late turn tag write because conversation turn no longer exists. "
                    "event=turn_tag_write_dropped_missing_or_moved_turn conversation_id=%s turn_index=%s reason=missing_turn",
                    conversation_id,
                    int(turn_index),
                )
                return {"persisted": False, "tags": [], "signals_persisted": False}

            current_owner = str(turn_row["owner_canonical_user_id"] or "").strip()
            if current_owner != expected_owner:
                self._logger.info(
                    "Dropped late turn tag write because turn owner changed. "
                    "event=turn_tag_write_dropped_missing_or_moved_turn conversation_id=%s turn_index=%s reason=owner_mismatch",
                    conversation_id,
                    int(turn_index),
                )
                return {"persisted": False, "tags": [], "signals_persisted": False}

            current_task_id = str(turn_row["task_id"] or "").strip()
            if clean_expected_task is not None and current_task_id != clean_expected_task:
                self._logger.info(
                    "Dropped late turn tag write because turn task_id changed after reuse. "
                    "event=turn_tag_write_dropped_missing_or_moved_turn conversation_id=%s turn_index=%s reason=task_id_mismatch",
                    conversation_id,
                    int(turn_index),
                )
                return {"persisted": False, "tags": [], "signals_persisted": False}

            for norm in normalized_tags:
                self._upsert_turn_tag_on_conn(
                    conn,
                    conversation_id=conversation_id,
                    turn_index=int(turn_index),
                    normalized_tag=norm,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                    source=source,
                    status="active",
                    created_by_agent_id=created_by_agent_id,
                    scope_kind=clean_scope,
                    tag_kind=clean_kind,
                    from_tainted_turn=bool(from_tainted_turn),
                    signal_flags=None,
                    now_ts=now_ts,
                )

            signals_persisted = False
            if sanitized_signals is not None:
                self._upsert_turn_tag_on_conn(
                    conn,
                    conversation_id=conversation_id,
                    turn_index=int(turn_index),
                    normalized_tag=TURN_SIGNAL_CARRIER_TAG,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                    source=source,
                    status=TURN_SIGNAL_CARRIER_STATUS,
                    created_by_agent_id=created_by_agent_id,
                    scope_kind=clean_scope,
                    tag_kind=TAG_KIND_SEMANTIC,
                    from_tainted_turn=bool(from_tainted_turn),
                    signal_flags=sanitized_signals,
                    now_ts=now_ts,
                )
                signals_persisted = True

        return {
            "persisted": True,
            "tags": normalized_tags,
            "signals_persisted": signals_persisted,
        }

    def get_turn_signal_flags(
        self, *, conversation_id: str, turn_index: int
    ) -> Optional[dict[str, Any]]:
        """Read the canonical turn-level triage flags stored on the reserved carrier row."""

        b = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT conversation_id, turn_index, team_id, canonical_user_id, source, status,
                       scope_kind, tag_kind, from_tainted_turn, signal_flags_json,
                       created_at, updated_at
                FROM conversation_turn_tags
                WHERE conversation_id = {b}
                  AND turn_index = {b}
                  AND tag = {b}
                  AND status = {b}
                """,
                (
                    conversation_id,
                    int(turn_index),
                    TURN_SIGNAL_CARRIER_TAG,
                    TURN_SIGNAL_CARRIER_STATUS,
                ),
            ).fetchone()
        if row is None:
            return None
        parsed_flags = _json_loads(row["signal_flags_json"], {})
        return {
            "conversation_id": row["conversation_id"],
            "turn_index": int(row["turn_index"]),
            "team_id": row["team_id"],
            "canonical_user_id": row["canonical_user_id"],
            "source": row["source"],
            "scope_kind": row["scope_kind"],
            "from_tainted_turn": bool(row["from_tainted_turn"]),
            "signal_flags": parsed_flags if isinstance(parsed_flags, dict) else {},
            "signal_flags_json": row["signal_flags_json"] or "{}",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_turn_tags(self, *, conversation_id: str, turn_index: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT conversation_id, turn_index, tag, team_id, canonical_user_id, source, status,
                       created_by_agent_id, scope_kind, tag_kind, from_tainted_turn,
                       signal_flags_json, created_at, updated_at
                FROM conversation_turn_tags
                WHERE conversation_id = {self._dialect.bind} AND turn_index = {self._dialect.bind} AND status = {self._dialect.bind}
                ORDER BY tag ASC
                """,
                (conversation_id, int(turn_index), "active"),
            ).fetchall()
        return self._visible_topic_tags(rows)

    def list_recent_person_turn_tags(
        self,
        *,
        team_id: Optional[str] = None,
        canonical_user_id: str,
        limit: int = 20,
        include_tainted: bool = False,
    ) -> list[dict[str, Any]]:
        """Return a person's recent personal turn tags with taint metadata (excluding tainted by default)."""

        owner = str(canonical_user_id or "").strip()
        if not owner:
            return []
        safe_limit = max(1, min(int(limit or 20), 100))
        b = self._dialect.bind
        where_parts = [
            f"tnt.status = {b}",
            f"tnt.scope_kind = {b}",
            f"tnt.tag_kind != {b}",
            f"ct.owner_canonical_user_id = {b}",
            f"(tnt.canonical_user_id = '' OR tnt.canonical_user_id = {b})",
            f"LENGTH(tnt.tag) <= {TOPIC_TAG_MAX}",
        ]
        params: list[Any] = ["active", SCOPE_KIND_PERSONAL, TAG_KIND_STRUCTURAL, owner, owner]
        if team_id:
            where_parts.append(f"(tnt.team_id = {b} OR ct.team_id = {b})")
            params.extend([team_id, team_id])
        if not include_tainted:
            where_parts.append(
                "tnt.from_tainted_turn = 0 "
                "AND (ctl.task_id IS NULL OR ("
                "COALESCE(ctl.external_content_tainted, 0) = 0 "
                "AND LOWER(COALESCE(ctl.origin_class, '')) NOT IN ('', 'external_tainted', 'unknown')"
                "))"
            )
        where_sql = " AND ".join(where_parts)
        query = f"""
            SELECT tnt.tag,
                   MAX(
                       CASE
                           WHEN tnt.from_tainted_turn != 0
                                OR COALESCE(ctl.external_content_tainted, 0) != 0
                                OR LOWER(COALESCE(ctl.origin_class, '')) IN ('', 'external_tainted', 'unknown')
                           THEN 1
                           ELSE 0
                       END
                   ) AS from_tainted_turn,
                   COUNT(*) AS use_count,
                   MAX(tnt.updated_at) AS updated_at
            FROM conversation_turn_tags tnt
            JOIN conversation_threads ct ON ct.conversation_id = tnt.conversation_id
            LEFT JOIN conversation_task_links ctl
                ON ctl.conversation_id = tnt.conversation_id
               AND ctl.turn_index = tnt.turn_index
            WHERE {where_sql}
            GROUP BY tnt.tag
            ORDER BY updated_at DESC, use_count DESC, tnt.tag ASC
            LIMIT {b}
        """
        params.append(safe_limit * 2)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            tag = str(row["tag"] or "").strip()
            if not tag or is_structural_tag(tag):
                continue
            results.append(
                {
                    "tag": tag,
                    "from_tainted_turn": bool(row["from_tainted_turn"]),
                    "use_count": int(row["use_count"] or 0),
                    "updated_at": row["updated_at"],
                }
            )
            if len(results) >= safe_limit:
                break
        return results

    def _batch_latest_epoch_summaries_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
    ) -> dict[str, str]:
        if not conversation_ids:
            return {}
        marks = self._dialect.placeholders(len(conversation_ids))
        rows = conn.execute(
            f"""
            SELECT e.conversation_id, e.summary_markdown
            FROM conversation_context_epochs e
            JOIN (
                SELECT conversation_id, MAX(epoch_index) AS max_epoch_index
                FROM conversation_context_epochs
                WHERE conversation_id IN ({marks})
                GROUP BY conversation_id
            ) latest
              ON latest.conversation_id = e.conversation_id
             AND latest.max_epoch_index = e.epoch_index
            """,
            tuple(conversation_ids),
        ).fetchall()
        return {
            str(row["conversation_id"]): str(row["summary_markdown"] or "")
            for row in rows
        }

    def _batch_active_tags_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
        *,
        include_turn_tags: bool = False,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        if not conversation_ids:
            return {}, {}
        marks = self._dialect.placeholders(len(conversation_ids))
        thread_tags: dict[str, list[str]] = {cid: [] for cid in conversation_ids}
        t_rows = conn.execute(
            f"""
            SELECT conversation_id, tag
            FROM conversation_thread_tags
            WHERE conversation_id IN ({marks}) AND status = {self._dialect.bind}
            ORDER BY conversation_id ASC, updated_at DESC, tag ASC
            """,
            (*conversation_ids, "active"),
        ).fetchall()
        for row in t_rows:
            cid = str(row["conversation_id"])
            tag = str(row["tag"] or "").strip()
            if tag and tag not in thread_tags[cid]:
                thread_tags[cid].append(tag)

        turn_tags: dict[str, list[str]] = {cid: [] for cid in conversation_ids}
        if include_turn_tags:
            tt_rows = conn.execute(
                f"""
                SELECT conversation_id, tag
                FROM conversation_turn_tags
                WHERE conversation_id IN ({marks}) AND status = {self._dialect.bind}
                ORDER BY conversation_id ASC, updated_at DESC, tag ASC
                """,
                (*conversation_ids, "active"),
            ).fetchall()
            for row in tt_rows:
                cid = str(row["conversation_id"])
                tag = str(row["tag"] or "").strip()
                if tag and tag not in turn_tags[cid]:
                    turn_tags[cid].append(tag)
        return thread_tags, turn_tags

    def _batch_artifact_counts_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
    ) -> dict[str, int]:
        if not conversation_ids:
            return {}
        marks = self._dialect.placeholders(len(conversation_ids))
        rows = conn.execute(
            f"""
            SELECT conversation_id, COUNT(*) AS cnt
            FROM conversation_artifacts
            WHERE conversation_id IN ({marks})
            GROUP BY conversation_id
            """,
            tuple(conversation_ids),
        ).fetchall()
        return {str(row["conversation_id"]): int(row["cnt"] or 0) for row in rows}

    @staticmethod
    def _collect_json_taint_sources(raw_json: Any, target: set[str]) -> None:
        raw_sources = _json_loads(raw_json, [])
        if not isinstance(raw_sources, list):
            return
        for src in raw_sources:
            clean_src = str(src or "").strip()
            if clean_src:
                target.add(clean_src)

    def _collect_terminal_taint_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
        tainted_map: dict[str, bool],
        sources_map: dict[str, set[str]],
    ) -> None:
        marks = self._dialect.placeholders(len(conversation_ids))
        terminal_rows = conn.execute(
            f"""
            SELECT conversation_id, origin_class, external_content_tainted, taint_sources_json
            FROM conversation_task_links
            WHERE conversation_id IN ({marks})
              AND task_status IN {_TERMINAL_TURN_STATUSES_SQL}
              AND (
                  external_content_tainted = 1
                  OR COALESCE(origin_class, '') IN {_TERMINAL_TAINT_ORIGINS_SQL}
              )
{_exclude_memory_review_turns_sql()}
            """,
            tuple(conversation_ids),
        ).fetchall()
        for row in terminal_rows:
            cid = str(row["conversation_id"])
            tainted_map[cid] = True
            self._collect_json_taint_sources(row["taint_sources_json"], sources_map[cid])
            if not sources_map[cid]:
                origin = str(row["origin_class"] or "").strip().lower()
                sources_map[cid].add(f"origin:{origin or 'unknown'}")

    def _collect_running_taint_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
        tainted_map: dict[str, bool],
        sources_map: dict[str, set[str]],
        running_tasks_by_conv: dict[str, list[str]],
    ) -> None:
        marks = self._dialect.placeholders(len(conversation_ids))
        running_rows = conn.execute(
            f"""
            SELECT conversation_id, task_id, origin_class, external_content_tainted, taint_sources_json
            FROM conversation_task_links
            WHERE conversation_id IN ({marks})
              AND COALESCE(task_status, '') NOT IN {_TERMINAL_TURN_STATUSES_SQL}
{_exclude_memory_review_turns_sql()}
            """,
            tuple(conversation_ids),
        ).fetchall()
        task_to_conv: dict[str, str] = {}
        for row in running_rows:
            cid = str(row["conversation_id"])
            tid = str(row["task_id"] or "").strip()
            if tid:
                running_tasks_by_conv[cid].append(tid)
                task_to_conv[tid] = cid
            origin = str(row["origin_class"] or "").strip().lower()
            if bool(row["external_content_tainted"]) or origin in ("external_tainted", "unknown"):
                tainted_map[cid] = True
                self._collect_json_taint_sources(row["taint_sources_json"], sources_map[cid])

        if not task_to_conv:
            return
        t_ids = list(task_to_conv.keys())
        t_marks = self._dialect.placeholders(len(t_ids))
        prov_rows = conn.execute(
            f"""
            SELECT root_task_id, external_content_tainted, taint_sources_json
            FROM task_provenance_taint
            WHERE root_task_id IN ({t_marks})
              AND external_content_tainted = 1
            """,
            tuple(t_ids),
        ).fetchall()
        for row in prov_rows:
            cid = task_to_conv.get(str(row["root_task_id"]))
            if not cid:
                continue
            tainted_map[cid] = True
            self._collect_json_taint_sources(row["taint_sources_json"], sources_map[cid])

    @staticmethod
    def _as_str_list(raw: Any) -> list[str]:
        if not isinstance(raw, (list, tuple)):
            return []
        return [s for s in (str(item or "").strip() for item in raw) if s]

    def _collect_zero_turn_and_source_taint_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
        tainted_map: dict[str, bool],
        sources_map: dict[str, set[str]],
        *,
        _depth: int = 0,
    ) -> None:
        """Propagate taint from focused-conversation source threads and fail closed on unverified zero-turn summaries."""
        clean_cids = [cid for cid in conversation_ids if not tainted_map.get(cid, False)]
        if not clean_cids:
            return
        marks = self._dialect.placeholders(len(clean_cids))
        # Identify which still-clean conversations have any non-memory-review turn rows.
        turn_count_rows = conn.execute(
            f"""
            SELECT conversation_id, COUNT(*) AS cnt
            FROM conversation_task_links
            WHERE conversation_id IN ({marks})
{_exclude_memory_review_turns_sql()}
            GROUP BY conversation_id
            """,
            tuple(clean_cids),
        ).fetchall()
        has_turns = {str(r["conversation_id"]): int(r["cnt"] or 0) > 0 for r in turn_count_rows}

        # Inspect thread synopsis/compaction_state and ALL epochs' summary/manifest for clean threads
        # so focused-conversation taint and source links survive later compactions monotonically.
        thread_rows = conn.execute(
            f"""
            SELECT conversation_id, synopsis_markdown, compaction_state_json
            FROM conversation_threads
            WHERE conversation_id IN ({marks})
            """,
            tuple(clean_cids),
        ).fetchall()
        thread_meta = {str(r["conversation_id"]): r for r in thread_rows}

        epoch_rows = conn.execute(
            f"""
            SELECT conversation_id, epoch_index, summary_markdown, rehydration_manifest_json
            FROM conversation_context_epochs
            WHERE conversation_id IN ({marks})
            ORDER BY conversation_id ASC, epoch_index DESC
            """,
            tuple(clean_cids),
        ).fetchall()
        epochs_by_cid: dict[str, list[Any]] = {cid: [] for cid in clean_cids}
        for erow in epoch_rows:
            ecid = str(erow["conversation_id"])
            if ecid in epochs_by_cid:
                epochs_by_cid[ecid].append(erow)

        source_edges: dict[str, list[str]] = {}
        for cid in clean_cids:
            trow = thread_meta.get(cid)
            cid_epochs = epochs_by_cid.get(cid, [])
            comp_state = _json_loads(trow["compaction_state_json"], {}) if trow is not None else {}
            if not isinstance(comp_state, dict):
                comp_state = {}

            manifests: list[dict[str, Any]] = []
            for erow in cid_epochs:
                parsed_manifest = _json_loads(erow["rehydration_manifest_json"], {})
                if isinstance(parsed_manifest, dict):
                    manifests.append(parsed_manifest)

            # Check explicit persisted taint flag across compaction_state and EVERY epoch manifest.
            explicit_tainted = bool(comp_state.get("external_content_tainted")) or any(
                bool(m.get("external_content_tainted")) for m in manifests
            )
            if explicit_tainted:
                tainted_map[cid] = True
                for raw_src in self._as_str_list(comp_state.get("taint_sources")):
                    sources_map[cid].add(raw_src)
                for m in manifests:
                    for raw_src in self._as_str_list(m.get("taint_sources")):
                        sources_map[cid].add(raw_src)
                if not sources_map[cid]:
                    sources_map[cid].add("focused_source_tainted")
                continue

            # Collect all source_conversation_id links across compaction_state and every epoch.
            linked_sources: list[str] = []
            for candidate in (comp_state, *manifests):
                src_cid = str(candidate.get("source_conversation_id") or "").strip()
                if src_cid and src_cid not in linked_sources:
                    linked_sources.append(src_cid)
            if linked_sources:
                source_edges[cid] = linked_sources
                continue

            # Fail closed on zero-turn threads carrying summary/synopsis text with no verifiable source.
            if not has_turns.get(cid, False):
                has_summary = bool(
                    (trow is not None and str(trow["synopsis_markdown"] or "").strip())
                    or any(str(erow["summary_markdown"] or "").strip() for erow in cid_epochs)
                )
                if has_summary:
                    tainted_map[cid] = True
                    sources_map[cid].add("zero_turn_summary_unverified")

        if not source_edges:
            return

        if _depth >= 8:
            for cid, linked_sources in source_edges.items():
                tainted_map[cid] = True
                sources_map[cid].add(f"source_thread_depth_exceeded:{linked_sources[0]}")
            return

        # Resolve external sources (not in the current batch) in one batched query, while
        # resolving in-batch sibling sources directly without mistaking siblings for cycles.
        batch_set = set(conversation_ids)
        external_sources = sorted(
            {
                src
                for srcs in source_edges.values()
                for src in srcs
                if src not in batch_set
            }
        )
        existing_external: set[str] = set()
        if external_sources:
            src_marks = self._dialect.placeholders(len(external_sources))
            existing_rows = conn.execute(
                f"SELECT conversation_id FROM conversation_threads WHERE conversation_id IN ({src_marks})",
                tuple(external_sources),
            ).fetchall()
            existing_external = {str(r["conversation_id"]) for r in existing_rows}

        external_taint_map: dict[str, tuple[bool, list[str], list[str]]] = {}
        if existing_external:
            external_taint_map = self._conversation_taint_map_on_conn(
                conn,
                sorted(existing_external),
                _depth=_depth + 1,
            )

        resolved_in_batch: dict[str, tuple[bool, set[str]]] = {}

        def _resolve_node(node: str, path: frozenset[str]) -> tuple[bool, set[str]]:
            if node in path:
                return True, {f"source_thread_unverified:{node}"}
            if node in resolved_in_batch:
                return resolved_in_batch[node]
            if node in batch_set:
                if tainted_map.get(node, False):
                    return True, set(sources_map[node])
                linked = source_edges.get(node)
                if not linked:
                    resolved_in_batch[node] = (False, set())
                    return False, set()
                node_tainted = False
                node_sources: set[str] = set()
                next_path = path | {node}
                for src in linked:
                    src_tainted, src_srcs = _resolve_node(src, next_path)
                    if src_tainted:
                        node_tainted = True
                        node_sources.add(f"source_thread:{src}")
                        node_sources.update(src_srcs)
                if node_tainted:
                    tainted_map[node] = True
                    sources_map[node].update(node_sources)
                resolved_in_batch[node] = (node_tainted, node_sources)
                return node_tainted, node_sources
            # External node
            if node not in existing_external:
                return True, {f"source_thread_unverified:{node}"}
            ext_tainted, ext_sources, _ = external_taint_map.get(node, (True, [], []))
            return bool(ext_tainted), set(ext_sources)

        for cid in source_edges:
            _resolve_node(cid, frozenset())

    def _conversation_taint_map_on_conn(
        self,
        conn: Any,
        conversation_ids: Sequence[str],
        *,
        _depth: int = 0,
    ) -> dict[str, tuple[bool, list[str], list[str]]]:
        """Compute conservative per-conversation taint using shared terminal and running-turn rules."""
        if not conversation_ids:
            return {}
        tainted_map: dict[str, bool] = {cid: False for cid in conversation_ids}
        sources_map: dict[str, set[str]] = {cid: set() for cid in conversation_ids}
        running_tasks_by_conv: dict[str, list[str]] = {cid: [] for cid in conversation_ids}
        self._collect_terminal_taint_on_conn(conn, conversation_ids, tainted_map, sources_map)
        self._collect_running_taint_on_conn(
            conn, conversation_ids, tainted_map, sources_map, running_tasks_by_conv
        )
        self._collect_zero_turn_and_source_taint_on_conn(
            conn,
            conversation_ids,
            tainted_map,
            sources_map,
            _depth=_depth,
        )
        return {
            cid: (tainted_map[cid], sorted(sources_map[cid])[:32], running_tasks_by_conv[cid])
            for cid in conversation_ids
        }

    def _build_thread_search_where(
        self,
        *,
        owner: str,
        team_id: Optional[str],
        norm_from: Optional[str],
        norm_to: Optional[str],
        normalized_tags: Sequence[str],
    ) -> tuple[str, list[Any]]:
        b = self._dialect.bind
        where_clauses = [f"ct.owner_canonical_user_id = {b}"]
        params: list[Any] = [owner]
        if team_id:
            where_clauses.append(f"ct.team_id = {b}")
            params.append(team_id)
        if norm_from is not None:
            where_clauses.append(f"COALESCE(ct.updated_at, ct.created_at, '') >= {b}")
            params.append(norm_from)
        if norm_to is not None:
            where_clauses.append(f"COALESCE(ct.created_at, ct.updated_at, '') < {b}")
            params.append(norm_to)
        if normalized_tags:
            tag_marks = self._dialect.placeholders(len(normalized_tags))
            where_clauses.append(
                f"""(
                    EXISTS (
                        SELECT 1 FROM conversation_thread_tags tt
                        WHERE tt.conversation_id = ct.conversation_id
                          AND tt.status = {b}
                          AND tt.tag IN ({tag_marks})
                          AND (tt.canonical_user_id = '' OR tt.canonical_user_id = {b})
                    )
                    OR EXISTS (
                        SELECT 1 FROM conversation_turn_tags tnt
                        WHERE tnt.conversation_id = ct.conversation_id
                          AND tnt.status = {b}
                          AND tnt.tag IN ({tag_marks})
                          AND (tnt.canonical_user_id = '' OR tnt.canonical_user_id = {b})
                    )
                )"""
            )
            params.extend(["active", *normalized_tags, owner, "active", *normalized_tags, owner])
        return " AND ".join(where_clauses), params

    @staticmethod
    def _thread_matches_query_tokens(
        row: Mapping[str, Any],
        *,
        epoch_summary: str,
        thread_tags: Sequence[str],
        turn_tags: Sequence[str],
        query_tokens: Sequence[str],
    ) -> bool:
        if not query_tokens:
            return True
        searchable_semantic_tags: list[str] = []
        exact_structural_values: set[str] = set()
        for tag in turn_tags:
            clean = str(tag or "").strip()
            if not clean or is_noisy_structural_tag(clean):
                continue
            if is_structural_tag(clean):
                cf = clean.casefold()
                exact_structural_values.add(cf)
                _, value_part = cf.split(":", 1)
                if value_part:
                    exact_structural_values.add(value_part)
            else:
                searchable_semantic_tags.append(clean)

        haystack = "\n".join(
            part
            for part in (
                str(row["subject_preview"] or ""),
                str(row["synopsis_markdown"] or ""),
                epoch_summary,
                " ".join(thread_tags),
                " ".join(searchable_semantic_tags),
            )
            if part
        ).casefold()
        return all(
            (tok in haystack) or (tok in exact_structural_values)
            for tok in query_tokens
        )

    @staticmethod
    def _dedupe_tags(tags: Optional[Sequence[str]]) -> list[str]:
        return expand_search_filter_tags(tags)

    @staticmethod
    def _prioritize_matched_tags(
        tags: Sequence[str],
        *,
        filter_tags: Sequence[str],
        query_tokens: Sequence[str],
    ) -> list[str]:
        """Put tags matching the explicit tag filter or any query token first before capping.

        Excludes high-frequency ``tool:`` and ``worker:`` structural tags unless explicitly filtered.
        """
        filter_set = set(filter_tags)
        prioritized: list[str] = []
        rest: list[str] = []
        for tag in dict.fromkeys(tags):
            if is_noisy_structural_tag(tag) and tag not in filter_set:
                continue
            tag_cf = tag.casefold()
            if tag in filter_set or (
                not is_structural_tag(tag) and any(tok in tag_cf for tok in query_tokens)
            ) or (
                is_structural_tag(tag)
                and any(tok in (tag_cf, tag_cf.split(":", 1)[1]) for tok in query_tokens)
            ):
                prioritized.append(tag)
            else:
                rest.append(tag)
        return [*prioritized, *rest][:8]

    def search_past_threads(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        query: str = "",
        tags: Optional[Sequence[str]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search a verified person's conversation threads across titles, tags, synopses, and epochs."""
        owner = str(owner_canonical_user_id or "").strip()
        if not owner:
            raise ValueError("search_past_threads requires owner_canonical_user_id.")
        safe_limit = max(1, min(int(limit or 8), 20))
        norm_from, from_dt, _ = _normalize_created_at_filter(date_from, boundary="created_after")
        norm_to, to_dt, _ = _normalize_created_at_filter(date_to, boundary="created_before")
        if from_dt is not None and to_dt is not None and from_dt >= to_dt:
            raise ValueError("date_from must be earlier than date_to.")

        normalized_filter_tags = self._dedupe_tags(tags)
        query_tokens = [tok.casefold() for tok in str(query or "").split() if tok.strip()]
        where_sql, base_params = self._build_thread_search_where(
            owner=owner,
            team_id=team_id,
            norm_from=norm_from,
            norm_to=norm_to,
            normalized_tags=normalized_filter_tags,
        )
        matched_rows: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        matched_tags_by_cid: dict[str, list[str]] = {}
        matched_epochs: dict[str, str] = {}

        batch_size = safe_limit if not query_tokens else _SEARCH_CANDIDATE_BATCH_SIZE
        max_scan = safe_limit if not query_tokens else _SEARCH_CANDIDATE_MAX_SCAN
        offset = 0
        exhausted = False
        b = self._dialect.bind

        with self._connect() as conn:
            while len(matched_rows) < safe_limit and offset < max_scan:
                fetch_limit = min(batch_size, max_scan - offset)
                rows = conn.execute(
                    f"""
                    SELECT ct.conversation_id, ct.team_id, ct.status, ct.subject_preview,
                           ct.created_at, ct.updated_at, ct.synopsis_markdown
                    FROM conversation_threads ct
                    WHERE {where_sql}
                    ORDER BY ct.updated_at DESC, ct.conversation_id ASC
                    LIMIT {b} OFFSET {b}
                    """,
                    (*base_params, fetch_limit, offset),
                ).fetchall()
                if not rows:
                    exhausted = True
                    break
                offset += len(rows)
                cids = [str(row["conversation_id"]) for row in rows]
                epoch_map = self._batch_latest_epoch_summaries_on_conn(conn, cids)
                t_tags_map, turn_tags_map = self._batch_active_tags_on_conn(
                    conn, cids, include_turn_tags=True
                )
                for row in rows:
                    cid = str(row["conversation_id"])
                    if cid in seen_cids:
                        continue
                    seen_cids.add(cid)
                    epoch_summary = epoch_map.get(cid, "")
                    t_tags = t_tags_map.get(cid, [])
                    tr_tags = turn_tags_map.get(cid, [])
                    if not self._thread_matches_query_tokens(
                        row,
                        epoch_summary=epoch_summary,
                        thread_tags=t_tags,
                        turn_tags=tr_tags,
                        query_tokens=query_tokens,
                    ):
                        continue
                    matched_rows.append(dict(row))
                    matched_tags_by_cid[cid] = self._prioritize_matched_tags(
                        (*t_tags, *tr_tags),
                        filter_tags=normalized_filter_tags,
                        query_tokens=query_tokens,
                    )
                    matched_epochs[cid] = epoch_summary
                    if len(matched_rows) >= safe_limit:
                        break
                if len(rows) < fetch_limit:
                    exhausted = True
                    break

            scan_truncated = False
            if query_tokens and len(matched_rows) < safe_limit and not exhausted and offset >= max_scan:
                probe = conn.execute(
                    f"""
                    SELECT 1
                    FROM conversation_threads ct
                    WHERE {where_sql}
                    ORDER BY ct.updated_at DESC, ct.conversation_id ASC
                    LIMIT 1 OFFSET {b}
                    """,
                    (*base_params, offset),
                ).fetchone()
                scan_truncated = probe is not None

            final_cids = [str(item["conversation_id"]) for item in matched_rows]
            artifact_counts = self._batch_artifact_counts_on_conn(conn, final_cids)
            taint_map = self._conversation_taint_map_on_conn(conn, final_cids)

        cards = [
            self._build_search_card(
                item,
                matched_tags=matched_tags_by_cid.get(str(item["conversation_id"]), []),
                epoch_summary=matched_epochs.get(str(item["conversation_id"]), ""),
                artifact_count=artifact_counts.get(str(item["conversation_id"]), 0),
                taint_info=taint_map.get(str(item["conversation_id"]), (False, [], [])),
            )
            for item in matched_rows
        ]
        return {
            "threads": cards,
            "scan_truncated": scan_truncated,
            "scanned_count": offset,
        }

    @staticmethod
    def _build_search_card(
        item: Mapping[str, Any],
        *,
        matched_tags: Sequence[str],
        epoch_summary: str,
        artifact_count: int,
        taint_info: tuple[bool, list[str], list[str]],
    ) -> dict[str, Any]:
        cid = str(item["conversation_id"])
        tainted, taint_sources, active_task_ids = taint_info
        raw_synopsis = epoch_summary or str(item.get("synopsis_markdown") or "")
        return {
            "conversation_id": cid,
            "title": redact_text(str(item.get("subject_preview") or "")).strip(),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
            "date_range": _date_range_label(item.get("created_at"), item.get("updated_at")),
            "status": str(item.get("status") or ""),
            "matched_tags": list(matched_tags)[:8],
            "synopsis": _compact_two_line_synopsis(raw_synopsis),
            "artifact_count": artifact_count,
            "external_content_tainted": bool(tainted),
            "taint_sources": taint_sources,
            "active_turn_task_ids": active_task_ids,
        }

    def list_recent_threads_for_person(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        exclude_conversation_id: Optional[str] = None,
        recent_since_utc: Optional[str] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """List top recent/open conversation threads owned by one verified person."""
        owner = str(owner_canonical_user_id or "").strip()
        if not owner:
            raise ValueError("list_recent_threads_for_person requires owner_canonical_user_id.")
        safe_limit = max(1, min(int(limit or 8), 20))
        b = self._dialect.bind
        where_clauses = [f"ct.owner_canonical_user_id = {b}"]
        params: list[Any] = [owner]
        if team_id:
            where_clauses.append(f"ct.team_id = {b}")
            params.append(team_id)
        if exclude_conversation_id:
            where_clauses.append(f"ct.conversation_id <> {b}")
            params.append(exclude_conversation_id)
        open_count_sql = (
            "(SELECT COUNT(*) FROM conversation_task_links tl "
            f"WHERE tl.conversation_id = ct.conversation_id "
            f"AND COALESCE(tl.task_status, '') NOT IN {_TERMINAL_TURN_STATUSES_SQL} "
            f"{_exclude_memory_review_turns_sql('tl')})"
        )
        if recent_since_utc:
            where_clauses.append(
                f"(COALESCE(ct.updated_at, ct.created_at, '') >= {b} OR {open_count_sql} > 0)"
            )
            params.append(recent_since_utc)
        where_sql = " AND ".join(where_clauses)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT ct.conversation_id, ct.team_id, ct.status, ct.subject_preview,
                       ct.created_at, ct.updated_at,
                       {open_count_sql} AS open_task_count
                FROM conversation_threads ct
                WHERE {where_sql}
                ORDER BY CASE WHEN {open_count_sql} > 0 THEN 0 ELSE 1 END ASC,
                         ct.updated_at DESC,
                         ct.conversation_id ASC
                LIMIT {b}
                """,
                (*params, safe_limit),
            ).fetchall()
            cids = [str(row["conversation_id"]) for row in rows]
            thread_tags_map, _ = self._batch_active_tags_on_conn(conn, cids, include_turn_tags=False)

        return [
            {
                "conversation_id": str(row["conversation_id"]),
                "team_id": row["team_id"],
                "status": str(row["status"] or ""),
                "subject_preview": redact_text(str(row["subject_preview"] or "")).strip(),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "top_tags": thread_tags_map.get(str(row["conversation_id"]), [])[:3],
                "open_task_count": int(row["open_task_count"] or 0),
            }
            for row in rows
        ]

    def get_thread_reference_snapshot(
        self,
        conversation_id: str,
        *,
        recent_turns_limit: int = 2,
    ) -> Optional[dict[str, Any]]:
        """Load authoritative metadata, epoch summary, recent turn outcomes, and taint for one thread."""
        cid = str(conversation_id or "").strip()
        if not cid:
            return None
        safe_turns = max(1, min(int(recent_turns_limit or 2), 5))
        b = self._dialect.bind
        with self._connect() as conn:
            thread_row = conn.execute(
                f"""
                SELECT conversation_id, team_id, owner_canonical_user_id, status,
                       subject_preview, created_at, updated_at, synopsis_markdown
                FROM conversation_threads
                WHERE conversation_id = {b}
                """,
                (cid,),
            ).fetchone()
            if thread_row is None:
                return None

            epoch_map = self._batch_latest_epoch_summaries_on_conn(conn, [cid])
            thread_tags_map, _ = self._batch_active_tags_on_conn(conn, [cid], include_turn_tags=False)
            artifact_counts = self._batch_artifact_counts_on_conn(conn, [cid])
            taint_map = self._conversation_taint_map_on_conn(conn, [cid])

            open_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM conversation_task_links
                WHERE conversation_id = {b}
                  AND COALESCE(task_status, '') NOT IN {_TERMINAL_TURN_STATUSES_SQL}
{_exclude_memory_review_turns_sql()}
                """,
                (cid,),
            ).fetchone()
            recent_turn_rows = conn.execute(
                f"""
                SELECT turn_index, task_id, task_status, problem_text,
                       user_request_summary, assistant_response_summary,
                       context_summary_text, turn_summary_text, final_answer_text,
                       created_at, updated_at
                FROM conversation_task_links
                WHERE conversation_id = {b}
{_exclude_memory_review_turns_sql()}
                ORDER BY turn_index DESC
                LIMIT {b}
                """,
                (cid, safe_turns),
            ).fetchall()

        tainted, taint_sources, active_task_ids = taint_map.get(cid, (False, [], []))
        recent_turns: list[dict[str, Any]] = []
        for row in reversed(recent_turn_rows):
            user_text = redact_text(str(row["user_request_summary"] or row["problem_text"] or "")).strip()
            assistant_text = redact_text(
                str(
                    row["assistant_response_summary"]
                    or row["context_summary_text"]
                    or row["turn_summary_text"]
                    or row["final_answer_text"]
                    or ""
                )
            ).strip()
            recent_turns.append(
                {
                    "turn_index": int(row["turn_index"]),
                    "task_id": str(row["task_id"] or ""),
                    "task_status": str(row["task_status"] or ""),
                    "user_summary": user_text[:200],
                    "assistant_summary": assistant_text[:240],
                }
            )
        return {
            "conversation_id": cid,
            "team_id": thread_row["team_id"],
            "owner_canonical_user_id": thread_row["owner_canonical_user_id"],
            "status": str(thread_row["status"] or ""),
            "title": redact_text(str(thread_row["subject_preview"] or "")).strip(),
            "created_at": thread_row["created_at"],
            "updated_at": thread_row["updated_at"],
            "date_range": _date_range_label(thread_row["created_at"], thread_row["updated_at"]),
            "top_tags": thread_tags_map.get(cid, [])[:5],
            "latest_epoch_summary_markdown": redact_text(epoch_map.get(cid, "")),
            "synopsis_markdown": redact_text(str(thread_row["synopsis_markdown"] or "")),
            "recent_turns": recent_turns,
            "open_task_count": int(open_row["cnt"] or 0) if open_row is not None else 0,
            "artifact_count": artifact_counts.get(cid, 0),
            "external_content_tainted": bool(tainted),
            "taint_sources": taint_sources,
            "active_turn_task_ids": active_task_ids,
        }

    @staticmethod
    def _row_to_topic_tag(row: sqlite3.Row) -> dict[str, Any]:
        payload = dict(row)
        if "turn_index" in payload and payload["turn_index"] is not None:
            payload["turn_index"] = int(payload["turn_index"])
        if "from_tainted_turn" in payload:
            payload["from_tainted_turn"] = bool(payload["from_tainted_turn"])
        if "signal_flags_json" in payload:
            parsed = _json_loads(payload["signal_flags_json"], {})
            payload["signal_flags"] = parsed if isinstance(parsed, dict) else {}
        return payload

    def offload_large_text(
        self,
        *,
        conversation_id: str,
        task_id: str,
        artifact_type: str,
        raw_text: str,
        summary_text: str,
        extension: str = "txt",
    ) -> dict[str, Any]:
        artifact_id = new_id("artifact")
        conv_dir = self._artifacts_dir / conversation_id
        conv_dir.mkdir(parents=True, exist_ok=True)
        file_path = conv_dir / f"{task_id}_{artifact_id}.{extension}"
        file_path.write_text(raw_text, encoding="utf-8")
        raw_bytes = raw_text.encode("utf-8")
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        now_ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO conversation_artifacts (
                    artifact_id, conversation_id, task_id, artifact_type,
                    storage_path, summary_text, created_at
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                """,
                (artifact_id, conversation_id, task_id, artifact_type, str(file_path), summary_text, now_ts),
            )
            thread_row = conn.execute(
                f"SELECT team_id, owner_canonical_user_id, owner_agent_id FROM conversation_threads WHERE conversation_id = {self._dialect.bind}",
                (conversation_id,),
            ).fetchone()
            if thread_row is not None and str(thread_row["team_id"] or "").strip():
                register_artifact_in_tx(
                    conn,
                    self._dialect,
                    team_id=str(thread_row["team_id"]),
                    storage_path=str(file_path),
                    owner_canonical_user_id=str(thread_row["owner_canonical_user_id"] or ""),
                    owner_agent_id=str(thread_row["owner_agent_id"] or ""),
                    source_task_id=task_id,
                    source_conversation_id=conversation_id,
                    artifact_kind="conversation_artifact",
                    sha256=raw_sha256,
                    media_type="text/plain",
                    size_bytes=len(raw_bytes),
                    retention_class=RETENTION_TASK,
                    metadata={
                        "conversation_artifact_id": artifact_id,
                        "artifact_type": artifact_type,
                    },
                    initial_refs=((REF_KIND_TASK, task_id),) if task_id else (),
                    created_at_utc=now_ts,
                )
            conn.commit()
        return {
            "artifact_id": artifact_id,
            "conversation_id": conversation_id,
            "task_id": task_id,
            "artifact_type": artifact_type,
            "storage_path": str(file_path),
            "summary_text": summary_text,
            "created_at": now_ts,
        }

    def _unprotected_artifact_filter_sql(self, conn: Any) -> tuple[str, tuple[Any, ...]]:
        """Indexed SQL predicate and bound params excluding tracked artifacts and conversation context epochs."""
        b = self._dialect.bind
        clauses: list[str] = []
        params: list[Any] = []
        if table_exists(conn, self._dialect, "artifacts"):
            states = tuple(sorted(PROTECTED_ARTIFACT_STATES))
            marks = ", ".join(b for _ in states)
            clauses.append(
                "NOT EXISTS ("
                "SELECT 1 FROM artifacts a "
                "WHERE a.storage_path = conversation_artifacts.storage_path "
                f"AND a.state IN ({marks})"
                ")"
            )
            params.extend(states)
        if table_exists(conn, self._dialect, "conversation_context_epochs"):
            match_fn = "strpos" if self._dialect is POSTGRES else "instr"
            # Scope to the same conversation so the query uses the (conversation_id, epoch_index) index.
            clauses.append(
                "NOT EXISTS ("
                "SELECT 1 FROM conversation_context_epochs e "
                "WHERE e.conversation_id = conversation_artifacts.conversation_id "
                "AND COALESCE(conversation_artifacts.storage_path, '') != '' "
                f"AND {match_fn}(COALESCE(e.rehydration_manifest_json, ''), "
                "'\"' || conversation_artifacts.storage_path || '\"') > 0"
                ")"
            )
        if not clauses:
            return "", ()
        return " AND " + " AND ".join(clauses), tuple(params)

    @staticmethod
    def _is_path_excluded(raw_path: str, exclude_set: set[str]) -> bool:
        if not raw_path or not exclude_set:
            return False
        if raw_path in exclude_set:
            return True
        try:
            return normalize_storage_path(raw_path) in exclude_set
        except ArtifactInputError:
            return False

    def delete_artifacts_created_before(
        self, cutoff: str, *, limit: int, exclude_paths: Collection[str] = ()
    ) -> tuple[str, ...]:
        """Delete up to ``limit`` unprotected artifact records created before ``cutoff``, oldest first.

        ``exclude_paths`` is filtered in Python over keyset-paged candidates rather
        than bound as SQL parameters so large non-ASCII deployments never exceed
        database parameter limits.
        """

        bind = self._dialect.bind
        safe_limit = max(1, int(limit))
        exclude_set = {str(p) for p in exclude_paths if str(p or "").strip()}
        with self._connect() as conn:
            filter_sql, filter_params = self._unprotected_artifact_filter_sql(conn)
            if not exclude_set:
                rows = conn.execute(
                    f"""
                    DELETE FROM conversation_artifacts
                    WHERE artifact_id IN (
                        SELECT artifact_id FROM conversation_artifacts
                        WHERE created_at < {bind}{filter_sql}
                        ORDER BY created_at
                        LIMIT {bind}
                    )
                    RETURNING storage_path
                    """,
                    (cutoff, *filter_params, safe_limit),
                ).fetchall()
                conn.commit()
                return tuple(str(row[0] or "") for row in rows)

            selected_ids: list[str] = []
            cursor_ts = ""
            cursor_id = ""
            page_size = min(max(safe_limit, 500), 1000)
            while len(selected_ids) < safe_limit:
                if cursor_id:
                    cand_rows = conn.execute(
                        f"""
                        SELECT artifact_id, created_at, storage_path
                        FROM conversation_artifacts
                        WHERE created_at < {bind}{filter_sql}
                          AND (created_at > {bind} OR (created_at = {bind} AND artifact_id > {bind}))
                        ORDER BY created_at ASC, artifact_id ASC
                        LIMIT {bind}
                        """,
                        (cutoff, *filter_params, cursor_ts, cursor_ts, cursor_id, page_size),
                    ).fetchall()
                else:
                    cand_rows = conn.execute(
                        f"""
                        SELECT artifact_id, created_at, storage_path
                        FROM conversation_artifacts
                        WHERE created_at < {bind}{filter_sql}
                        ORDER BY created_at ASC, artifact_id ASC
                        LIMIT {bind}
                        """,
                        (cutoff, *filter_params, page_size),
                    ).fetchall()
                if not cand_rows:
                    break
                for row in cand_rows:
                    aid = str(row[0] or "")
                    spath = str(row[2] or "")
                    if aid and not self._is_path_excluded(spath, exclude_set):
                        selected_ids.append(aid)
                        if len(selected_ids) >= safe_limit:
                            break
                cursor_ts = str(cand_rows[-1][1] or "")
                cursor_id = str(cand_rows[-1][0] or "")
                if len(cand_rows) < page_size:
                    break
            if not selected_ids:
                return ()
            deleted_paths: list[str] = []
            for start in range(0, len(selected_ids), 200):
                chunk = selected_ids[start : start + 200]
                marks = ", ".join(bind for _ in chunk)
                rows = conn.execute(
                    f"DELETE FROM conversation_artifacts WHERE artifact_id IN ({marks}){filter_sql} RETURNING storage_path",
                    (*chunk, *filter_params),
                ).fetchall()
                deleted_paths.extend(str(row[0] or "") for row in rows)
            conn.commit()
        return tuple(deleted_paths)

    def count_artifacts_created_before(
        self, cutoff: str, *, exclude_paths: Collection[str] = ()
    ) -> int:
        """How many unprotected artifact records ``delete_artifacts_created_before`` would delete (a dry run)."""

        bind = self._dialect.bind
        exclude_set = {str(p) for p in exclude_paths if str(p or "").strip()}
        with self._connect() as conn:
            filter_sql, filter_params = self._unprotected_artifact_filter_sql(conn)
            if not exclude_set:
                row = conn.execute(
                    f"SELECT COUNT(*) FROM conversation_artifacts WHERE created_at < {bind}{filter_sql}",
                    (cutoff, *filter_params),
                ).fetchone()
                return int(row[0]) if row else 0

            total = 0
            cursor_id = ""
            page_size = 1000
            while True:
                if cursor_id:
                    rows = conn.execute(
                        f"""
                        SELECT artifact_id, storage_path
                        FROM conversation_artifacts
                        WHERE created_at < {bind}{filter_sql}
                          AND artifact_id > {bind}
                        ORDER BY artifact_id ASC
                        LIMIT {bind}
                        """,
                        (cutoff, *filter_params, cursor_id, page_size),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"""
                        SELECT artifact_id, storage_path
                        FROM conversation_artifacts
                        WHERE created_at < {bind}{filter_sql}
                        ORDER BY artifact_id ASC
                        LIMIT {bind}
                        """,
                        (cutoff, *filter_params, page_size),
                    ).fetchall()
                if not rows:
                    break
                for row in rows:
                    if not self._is_path_excluded(str(row[1] or ""), exclude_set):
                        total += 1
                cursor_id = str(rows[-1][0] or "")
                if len(rows) < page_size:
                    break
        return total

    def list_artifact_paths_created_before(
        self, cutoff: str, *, after_path: str, limit: int, exclude_paths: Collection[str] = ()
    ) -> tuple[str, ...]:
        """One bounded page of distinct files named by expired unprotected records, for the retention dry run."""

        bind = self._dialect.bind
        safe_limit = max(1, int(limit))
        exclude_set = {str(p) for p in exclude_paths if str(p or "").strip()}
        with self._connect() as conn:
            filter_sql, filter_params = self._unprotected_artifact_filter_sql(conn)
            if not exclude_set:
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT storage_path FROM conversation_artifacts
                    WHERE created_at < {bind} AND storage_path > {bind}{filter_sql}
                    ORDER BY storage_path LIMIT {bind}
                    """,
                    (cutoff, after_path, *filter_params, safe_limit),
                ).fetchall()
                return tuple(str(row[0]) for row in rows)

            collected: list[str] = []
            cursor_path = after_path
            page_size = min(max(safe_limit, 500), 1000)
            while len(collected) < safe_limit:
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT storage_path FROM conversation_artifacts
                    WHERE created_at < {bind} AND storage_path > {bind}{filter_sql}
                    ORDER BY storage_path LIMIT {bind}
                    """,
                    (cutoff, cursor_path, *filter_params, page_size),
                ).fetchall()
                if not rows:
                    break
                for row in rows:
                    spath = str(row[0] or "")
                    if spath and not self._is_path_excluded(spath, exclude_set):
                        collected.append(spath)
                        if len(collected) >= safe_limit:
                            break
                cursor_path = str(rows[-1][0] or "")
                if len(rows) < page_size:
                    break
        return tuple(collected)

    def list_context_epoch_cited_paths(self, *, batch_size: int = 500) -> set[str]:
        """Collect all normalized paths (and manifest directories) cited by active context epochs in one paged pass."""
        safe_batch = max(1, min(int(batch_size or 500), 2000))
        bind = self._dialect.bind
        cited: set[str] = set()
        cursor = ""
        with self._connect() as conn:
            if not table_exists(conn, self._dialect, "conversation_context_epochs"):
                return cited
            while True:
                if cursor:
                    rows = conn.execute(
                        f"""
                        SELECT context_epoch_id, rehydration_manifest_json
                        FROM conversation_context_epochs
                        WHERE context_epoch_id > {bind}
                        ORDER BY context_epoch_id ASC
                        LIMIT {bind}
                        """,
                        (cursor, safe_batch),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"""
                        SELECT context_epoch_id, rehydration_manifest_json
                        FROM conversation_context_epochs
                        ORDER BY context_epoch_id ASC
                        LIMIT {bind}
                        """,
                        (safe_batch,),
                    ).fetchall()
                if not rows:
                    break
                for row in rows:
                    raw_manifest = row["rehydration_manifest_json"]
                    if not raw_manifest:
                        continue
                    try:
                        parsed = json.loads(str(raw_manifest))
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
                    for raw_path in extract_artifact_paths_from_payload(parsed):
                        try:
                            norm = normalize_storage_path(raw_path)
                        except ArtifactInputError:
                            continue
                        cited.add(norm)
                        for cand in resolve_candidate_storage_paths(norm):
                            cited.add(cand)
                        if Path(norm).name == "manifest.json":
                            cited.add(str(Path(norm).parent))
                cursor = str(rows[-1]["context_epoch_id"] or "")
                if len(rows) < safe_batch or not cursor:
                    break
        return cited

    def stored_text_bytes_by_owner(self) -> dict[str, int]:
        """Bytes of the text each person's conversations keep here, by owner.

        For people's storage notices, measured by the manager (``custom_agents.storage_usage_runtime``):
        the turns' texts (``conversation_task_links``), the threads' summaries
        and the compaction summaries, one aggregate per table so no row is
        loaded. Long texts moved to files (``offload_large_text``) are counted
        from the files, by ``conversation_owners``.
        """

        def text_bytes(columns: tuple[str, ...]) -> str:
            return " + ".join(self._dialect.text_bytes(column) for column in columns)

        owned = "owner_canonical_user_id IS NOT NULL AND owner_canonical_user_id <> ''"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT owner, SUM(stored) FROM (
                    SELECT owner_canonical_user_id AS owner, SUM({text_bytes(_TASK_LINK_TEXT_COLUMNS)}) AS stored
                    FROM conversation_task_links WHERE {owned} GROUP BY owner_canonical_user_id
                    UNION ALL
                    SELECT owner_canonical_user_id, SUM({text_bytes(_THREAD_TEXT_COLUMNS)})
                    FROM conversation_threads WHERE {owned} GROUP BY owner_canonical_user_id
                    UNION ALL
                    SELECT owner_canonical_user_id, SUM({text_bytes(_CONTEXT_EPOCH_TEXT_COLUMNS)})
                    FROM conversation_context_epochs WHERE {owned} GROUP BY owner_canonical_user_id
                    UNION ALL
                    SELECT owner_canonical_user_id, SUM({text_bytes(_WORKING_BRIEF_TEXT_COLUMNS)})
                    FROM task_working_briefs WHERE {owned} GROUP BY owner_canonical_user_id
                ) AS conversation_text GROUP BY owner
                """
            ).fetchall()
        return {str(row[0]): int(row[1] or 0) for row in rows if row[0]}

    def conversation_owners(self) -> dict[str, str]:
        """Each conversation's owner, for conversations that have one (ids only)."""

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT conversation_id, owner_canonical_user_id FROM conversation_threads "
                "WHERE owner_canonical_user_id IS NOT NULL AND owner_canonical_user_id <> ''"
            ).fetchall()
        return {str(row[0]): str(row[1]) for row in rows}

    def _lock_conversation_thread_in_tx(self, conn: Any, conversation_id: str) -> None:
        if self._dialect == POSTGRES:
            conn.execute(
                f"SELECT conversation_id FROM conversation_threads WHERE conversation_id = {self._dialect.bind} FOR UPDATE",
                (conversation_id,),
            ).fetchone()

    def _latest_active_epoch_in_tx(self, conn: Any, conversation_id: str) -> Optional[dict[str, Any]]:
        row = conn.execute(
            f"""
            SELECT {CONTEXT_EPOCH_SELECT_COLUMNS}
            FROM conversation_context_epochs
            WHERE conversation_id = {self._dialect.bind} AND status = 'active'
            ORDER BY epoch_index DESC
            LIMIT 1
            """,
            (conversation_id,),
        ).fetchone()
        return self._row_to_context_epoch(row) if row else None

    def _apply_thread_compaction_update_in_tx(
        self,
        conn: Any,
        conversation_id: str,
        update: Mapping[str, Any],
        *,
        now_ts: str,
    ) -> None:
        bind = self._dialect.bind
        fields = [f"updated_at = {bind}"]
        params: list[Any] = [now_ts]
        mapping = (
            ("synopsis_json", "synopsis_json", lambda value: json.dumps(value)),
            ("synopsis_markdown", "synopsis_markdown", lambda value: str(value)),
            ("summarized_through_turn_index", "summarized_through_turn_index", lambda value: int(value)),
            ("last_token_estimate", "last_token_estimate", lambda value: int(value)),
            ("last_compacted_at", "last_compacted_at", lambda value: str(value)),
            ("compaction_version", "compaction_version", lambda value: int(value)),
            ("compactor_type", "compactor_type", lambda value: str(value)),
            ("compaction_state", "compaction_state_json", lambda value: json.dumps(value)),
            ("status", "status", lambda value: str(value)),
            ("latest_task_id", "latest_task_id", lambda value: str(value)),
        )
        for key, column, coerce in mapping:
            if key in update and update[key] is not None:
                fields.append(f"{column} = {bind}")
                params.append(coerce(update[key]))
        params.append(conversation_id)
        conn.execute(
            f"UPDATE conversation_threads SET {', '.join(fields)} WHERE conversation_id = {bind}",
            tuple(params),
        )

    def commit_context_epoch(
        self,
        *,
        conversation_id: str,
        trigger: str,
        expected_epoch_id: Any = _UNSET,
        expected_snapshot_revision: Any = _UNSET,
        expected_delta_rev: Any = _UNSET,
        through_turn_index: Any = _UNSET,
        preserved_suffix_start_turn: Any = _UNSET,
        latest_task_id: Any = _UNSET,
        summary_json: Any = _UNSET,
        summary_markdown: Any = _UNSET,
        rehydration_manifest: Any = _UNSET,
        source_lengths_before: Any = _UNSET,
        source_lengths_after: Any = _UNSET,
        pre_compact_estimated_tokens: Any = _UNSET,
        post_compact_estimated_tokens: Any = _UNSET,
        compactor_type: Any = _UNSET,
        created_by_agent_id: Any = _UNSET,
        status: str = "active",
        error_text: Any = _UNSET,
        owner_canonical_user_id: Any = _UNSET,
        base_snapshot_sha256: Any = _UNSET,
        base_snapshot_json: Any = _UNSET,
        delta_rev: Any = _UNSET,
        deltas: Any = _UNSET,
        topic_states: Any = _UNSET,
        quality_degraded: Any = _UNSET,
        verification_report: Any = _UNSET,
        rebake_required: Any = _UNSET,
        rebake_reason: Any = _UNSET,
        in_place_snapshot_only: bool = False,
        thread_compaction_update: Optional[dict[str, Any]] = None,
        expected_compacted_task_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Atomically commit a successor context epoch or in-place snapshot rebake with CAS checks."""

        if in_place_snapshot_only:
            disallowed = [
                name
                for name, value in (
                    ("through_turn_index", through_turn_index),
                    ("preserved_suffix_start_turn", preserved_suffix_start_turn),
                    ("summary_json", summary_json),
                    ("summary_markdown", summary_markdown),
                    ("rehydration_manifest", rehydration_manifest),
                    ("source_lengths_before", source_lengths_before),
                    ("source_lengths_after", source_lengths_after),
                    ("pre_compact_estimated_tokens", pre_compact_estimated_tokens),
                    ("post_compact_estimated_tokens", post_compact_estimated_tokens),
                    ("compactor_type", compactor_type),
                    ("error_text", error_text),
                    ("topic_states", topic_states),
                    ("quality_degraded", quality_degraded),
                    ("verification_report", verification_report),
                )
                if value is not _UNSET
            ]
            if disallowed:
                raise ValueError(
                    "in_place_snapshot_only does not update compaction or summary fields: "
                    + ", ".join(disallowed)
                )

        now_ts = utc_now_iso()
        bind = self._dialect.bind
        resolved_owner_arg = (
            str(owner_canonical_user_id or "").strip() or None
            if owner_canonical_user_id is not _UNSET
            else None
        )
        with self._write() as conn:
            self._lock_conversation_thread_in_tx(conn, conversation_id)
            thread_exists = conn.execute(
                f"SELECT 1 FROM conversation_threads WHERE conversation_id = {bind} LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if thread_exists is None:
                raise ContextEpochConflictError(
                    f"Conversation thread {conversation_id} no longer exists (pruned before epoch commit)."
                )
            if expected_compacted_task_ids:
                required_task_ids = sorted(
                    {str(tid).strip() for tid in expected_compacted_task_ids if str(tid).strip()}
                )
                if required_task_ids:
                    marks = ", ".join(bind for _ in required_task_ids)
                    found_rows = conn.execute(
                        f"SELECT task_id FROM conversation_task_links "
                        f"WHERE conversation_id = {bind} AND task_id IN ({marks})",
                        (conversation_id, *required_task_ids),
                    ).fetchall()
                    found_ids = {str(r["task_id"]) for r in found_rows}
                    missing_ids = [tid for tid in required_task_ids if tid not in found_ids]
                    if missing_ids:
                        raise ContextEpochConflictError(
                            f"Compacted turns for {conversation_id} were pruned before epoch commit: "
                            f"{missing_ids[:5]}"
                        )
            current = self._latest_active_epoch_in_tx(conn, conversation_id)
            current_id = current.get("context_epoch_id") if current else None

            if expected_epoch_id is not _UNSET and current_id != expected_epoch_id:
                raise ContextEpochConflictError(
                    f"Context epoch CAS mismatch for {conversation_id}: "
                    f"expected {expected_epoch_id!r}, found {current_id!r}."
                )

            has_fresh_snapshot = (
                base_snapshot_json is not _UNSET and base_snapshot_json is not None
            )
            if has_fresh_snapshot and current is not None:
                if expected_snapshot_revision is _UNSET or expected_delta_rev is _UNSET:
                    raise ValueError(
                        "Committing a Layer-2 snapshot against an existing epoch requires "
                        "expected_snapshot_revision and expected_delta_rev."
                    )
                current_snap_rev = int(current.get("snapshot_revision") or 0)
                current_delta_rev = int(current.get("delta_rev") or 0)
                if (
                    current_snap_rev != int(expected_snapshot_revision)
                    or current_delta_rev != int(expected_delta_rev)
                ):
                    raise ContextEpochConflictError(
                        f"Layer-2 snapshot CAS mismatch for {conversation_id}: "
                        f"expected snapshot_revision={expected_snapshot_revision}, "
                        f"delta_rev={expected_delta_rev}; found "
                        f"snapshot_revision={current_snap_rev}, delta_rev={current_delta_rev}."
                    )
            elif current is not None:
                if (
                    expected_snapshot_revision is not _UNSET
                    and int(current.get("snapshot_revision") or 0) != int(expected_snapshot_revision)
                ):
                    raise ContextEpochConflictError(
                        f"Layer-2 snapshot_revision mismatch for {conversation_id}: "
                        f"expected {expected_snapshot_revision}, "
                        f"found {int(current.get('snapshot_revision') or 0)}."
                    )
                if (
                    expected_delta_rev is not _UNSET
                    and int(current.get("delta_rev") or 0) != int(expected_delta_rev)
                ):
                    raise ContextEpochConflictError(
                        f"Layer-2 delta_rev mismatch for {conversation_id}: "
                        f"expected {expected_delta_rev}, "
                        f"found {int(current.get('delta_rev') or 0)}."
                    )

            current_through = int((current or {}).get("through_turn_index") or 0)
            resolved_through = (
                int(through_turn_index)
                if through_turn_index is not _UNSET
                else current_through
            )
            if current is not None and resolved_through < current_through:
                raise ContextEpochConflictError(
                    f"Context epoch through_turn_index cannot regress for {conversation_id}: "
                    f"attempted {resolved_through}, current {current_through}."
                )

            # Determine resolved owner from argument, current epoch, or thread row.
            resolved_owner = resolved_owner_arg
            if resolved_owner is None and current is not None:
                resolved_owner = str(current.get("owner_canonical_user_id") or "").strip() or None
            resolved_team_id = ""
            thread_meta_row = conn.execute(
                f"SELECT team_id, owner_canonical_user_id FROM conversation_threads WHERE conversation_id = {bind}",
                (conversation_id,),
            ).fetchone()
            if thread_meta_row is not None:
                resolved_team_id = str(thread_meta_row[0] or "").strip()
                if resolved_owner is None:
                    resolved_owner = str(thread_meta_row[1] or "").strip() or None

            resolved_snapshot_sha = (
                base_snapshot_sha256
                if base_snapshot_sha256 is not _UNSET
                else ((current or {}).get("base_snapshot_sha256") if not has_fresh_snapshot else None)
            )
            resolved_snapshot_json = (
                base_snapshot_json
                if base_snapshot_json is not _UNSET
                else (current or {}).get("base_snapshot_json")
            )
            if has_fresh_snapshot:
                resolved_delta_rev = int(delta_rev) if delta_rev is not _UNSET else 0
                resolved_deltas = list(deltas) if deltas is not _UNSET and deltas is not None else []
            else:
                resolved_delta_rev = (
                    int(delta_rev)
                    if delta_rev is not _UNSET
                    else int((current or {}).get("delta_rev") or 0)
                )
                resolved_deltas = (
                    list(deltas)
                    if deltas is not _UNSET and deltas is not None
                    else list((current or {}).get("deltas") or [])
                )

            if rebake_required is not _UNSET:
                resolved_rebake_required = bool(rebake_required)
                resolved_rebake_reason = (
                    rebake_reason
                    if rebake_reason is not _UNSET
                    else (None if not resolved_rebake_required else (current or {}).get("rebake_reason"))
                )
            elif has_fresh_snapshot:
                resolved_rebake_required = False
                resolved_rebake_reason = None
            else:
                resolved_rebake_required = bool((current or {}).get("rebake_required", False))
                resolved_rebake_reason = (current or {}).get("rebake_reason")

            is_active_row = (status or "active") == "active"

            # In-place snapshot update keeps compaction epoch slots intact and wipes older snapshots.
            if in_place_snapshot_only and current is not None and is_active_row:
                target_epoch_id = str(current["context_epoch_id"])
                next_snapshot_rev = int(current.get("snapshot_revision") or 0) + 1
                conn.execute(
                    f"""
                    UPDATE conversation_context_epochs
                    SET owner_canonical_user_id = {bind},
                        base_snapshot_sha256 = {bind},
                        base_snapshot_json = {bind},
                        delta_rev = {bind},
                        deltas_json = {bind},
                        snapshot_revision = {bind},
                        rebake_required = {bind},
                        rebake_reason = {bind},
                        updated_at = {bind}
                    WHERE context_epoch_id = {bind}
                    """,
                    (
                        resolved_owner,
                        resolved_snapshot_sha,
                        json.dumps(resolved_snapshot_json) if resolved_snapshot_json is not None else None,
                        int(resolved_delta_rev),
                        json.dumps(resolved_deltas),
                        next_snapshot_rev,
                        1 if resolved_rebake_required else 0,
                        resolved_rebake_reason,
                        now_ts,
                        target_epoch_id,
                    ),
                )
                # Clear stored snapshots and deltas on all predecessor rows so deleted facts never persist.
                conn.execute(
                    f"""
                    UPDATE conversation_context_epochs
                    SET base_snapshot_json = NULL, deltas_json = NULL
                    WHERE conversation_id = {bind} AND context_epoch_id <> {bind}
                    """,
                    (conversation_id, target_epoch_id),
                )
                if thread_compaction_update:
                    self._apply_thread_compaction_update_in_tx(
                        conn,
                        conversation_id,
                        thread_compaction_update,
                        now_ts=now_ts,
                    )
                updated_row = conn.execute(
                    f"SELECT {CONTEXT_EPOCH_SELECT_COLUMNS} FROM conversation_context_epochs WHERE context_epoch_id = {bind}",
                    (target_epoch_id,),
                ).fetchone()
                return self._row_to_context_epoch(updated_row) if updated_row else {}

            def _pick(value: Any, key: str, default: Any) -> Any:
                if value is not _UNSET:
                    return value
                if current is not None and key in current:
                    return current[key]
                return default

            context_epoch_id = new_id("context_epoch")
            row = conn.execute(
                f"SELECT COALESCE(MAX(epoch_index), 0) FROM conversation_context_epochs WHERE conversation_id = {bind}",
                (conversation_id,),
            ).fetchone()
            epoch_index = int((row[0] or 0) + 1)
            if preserved_suffix_start_turn is not _UNSET:
                resolved_preserved_start = int(preserved_suffix_start_turn or 1)
            elif through_turn_index is not _UNSET:
                resolved_preserved_start = max(1, resolved_through + 1)
            else:
                resolved_preserved_start = int(
                    (current or {}).get("preserved_suffix_start_turn") or max(1, resolved_through + 1)
                )
            resolved_latest_task = _pick(latest_task_id, "latest_task_id", None)
            resolved_summary_json = _pick(summary_json, "summary_json", {}) or {}
            resolved_summary_md = str(_pick(summary_markdown, "summary_markdown", "") or "")
            resolved_manifest = _pick(rehydration_manifest, "rehydration_manifest", {}) or {}
            resolved_before = _pick(source_lengths_before, "source_lengths_before", []) or []
            resolved_after = _pick(source_lengths_after, "source_lengths_after", []) or []
            resolved_pre_tokens = _pick(
                pre_compact_estimated_tokens, "pre_compact_estimated_tokens", None
            )
            resolved_post_tokens = _pick(
                post_compact_estimated_tokens, "post_compact_estimated_tokens", None
            )
            resolved_compactor = _pick(compactor_type, "compactor_type", None)
            resolved_created_by = _pick(created_by_agent_id, "created_by_agent_id", None)
            resolved_error = _pick(error_text, "error_text", None)
            resolved_topic_states = _pick(topic_states, "topic_states", {}) or {}
            resolved_quality_degraded = bool(_pick(quality_degraded, "quality_degraded", False))
            resolved_verification_report = _pick(verification_report, "verification_report", {}) or {}
            resolved_snapshot_rev = (
                int((current or {}).get("snapshot_revision") or 0) + (1 if has_fresh_snapshot else 0)
            )

            # Bind live artifact references for all active artifacts cited by this epoch
            # in the same transaction (conversation_threads already locked -> canonical lock order).
            # Drop citations to artifacts that are already soft_deleted/held/purged rather than failing compaction.
            cited_paths = extract_artifact_paths_from_payload(
                [resolved_manifest, resolved_topic_states]
            )
            if cited_paths:
                _bound_paths, inactive_paths, _untracked_paths = (
                    classify_and_bind_artifact_references_by_paths_in_tx(
                        conn,
                        self._dialect,
                        storage_paths=cited_paths,
                        ref_kind=REF_KIND_CONTEXT_EPOCH,
                        ref_id=context_epoch_id,
                        team_id=resolved_team_id,
                        owner_canonical_user_id=resolved_owner,
                        team_shared_only=(not resolved_owner),
                    )
                )
                if inactive_paths:
                    inactive_set = {normalize_storage_path(p) for p in inactive_paths}
                    resolved_manifest = _strip_inactive_artifact_paths(resolved_manifest, inactive_set)
                    resolved_topic_states = _strip_inactive_artifact_paths(
                        resolved_topic_states, inactive_set
                    )
                    self._logger.warning(
                        "Dropped inactive artifact citation(s) from committed context epoch. "
                        "event=context_epoch_dropped_inactive_artifact_citations "
                        "conversation_id=%s context_epoch_id=%s count=%s",
                        conversation_id,
                        context_epoch_id,
                        len(inactive_paths),
                    )

            # Monotonically carry forward focused-thread provenance (external_content_tainted,
            # taint_sources, source_conversation_id) from retained epochs and compaction_state
            # before inserting and pruning so taint survives past MAX_CONTEXT_EPOCHS_PER_CONVERSATION.
            manifest_is_mapping = isinstance(resolved_manifest, Mapping)
            manifest_dict: dict[str, Any] = dict(resolved_manifest) if manifest_is_mapping else {}
            carried_tainted = bool(manifest_dict.get("external_content_tainted"))
            carried_sources: list[str] = list(self._as_str_list(manifest_dict.get("taint_sources")))
            carried_source_cid = str(manifest_dict.get("source_conversation_id") or "").strip()

            prior_epoch_rows = conn.execute(
                f"""
                SELECT rehydration_manifest_json
                FROM conversation_context_epochs
                WHERE conversation_id = {bind}
                ORDER BY epoch_index DESC
                """,
                (conversation_id,),
            ).fetchall()
            prior_thread_row = conn.execute(
                f"""
                SELECT compaction_state_json
                FROM conversation_threads
                WHERE conversation_id = {bind}
                """,
                (conversation_id,),
            ).fetchone()
            prior_dicts: list[dict[str, Any]] = []
            for prow in prior_epoch_rows:
                parsed = _json_loads(prow[0], {})
                if isinstance(parsed, dict):
                    prior_dicts.append(parsed)
            if prior_thread_row is not None:
                parsed_cs = _json_loads(prior_thread_row[0], {})
                if isinstance(parsed_cs, dict):
                    prior_dicts.append(parsed_cs)
            for pdict in prior_dicts:
                if bool(pdict.get("external_content_tainted")):
                    carried_tainted = True
                for src in self._as_str_list(pdict.get("taint_sources")):
                    if src not in carried_sources:
                        carried_sources.append(src)
                if not carried_source_cid:
                    candidate_src = str(pdict.get("source_conversation_id") or "").strip()
                    if candidate_src:
                        carried_source_cid = candidate_src

            needs_taint_write = carried_tainted and not bool(manifest_dict.get("external_content_tainted"))
            needs_sources_write = carried_tainted and bool(carried_sources) and (
                self._as_str_list(manifest_dict.get("taint_sources")) != carried_sources[:32]
            )
            needs_source_cid_write = bool(carried_source_cid) and not str(
                manifest_dict.get("source_conversation_id") or ""
            ).strip()
            if manifest_is_mapping:
                if carried_tainted:
                    manifest_dict["external_content_tainted"] = True
                    if carried_sources:
                        manifest_dict["taint_sources"] = carried_sources[:32]
                if needs_source_cid_write:
                    manifest_dict["source_conversation_id"] = carried_source_cid
                resolved_manifest = manifest_dict
            elif needs_taint_write or needs_sources_write or needs_source_cid_write:
                # Preserve non-mapping manifests (such as list-shaped citation manifests)
                # inside a wrapper dict only when provenance fields must be carried forward.
                wrapped_manifest: dict[str, Any] = {"entries": resolved_manifest} if resolved_manifest else {}
                if carried_tainted:
                    wrapped_manifest["external_content_tainted"] = True
                    if carried_sources:
                        wrapped_manifest["taint_sources"] = carried_sources[:32]
                if carried_source_cid:
                    wrapped_manifest["source_conversation_id"] = carried_source_cid
                resolved_manifest = wrapped_manifest

            conn.execute(
                f"""
                INSERT INTO conversation_context_epochs (
                    context_epoch_id, conversation_id, epoch_index, owner_canonical_user_id, trigger, status,
                    through_turn_index, preserved_suffix_start_turn, latest_task_id,
                    summary_json, summary_markdown, rehydration_manifest_json,
                    source_lengths_before_json, source_lengths_after_json,
                    pre_compact_estimated_tokens, post_compact_estimated_tokens,
                    compactor_type, created_by_agent_id, created_at, updated_at, error_text,
                    base_snapshot_sha256, base_snapshot_json, delta_rev, deltas_json,
                    snapshot_revision, topic_states_json, quality_degraded,
                    verification_report_json, rebake_required, rebake_reason
                ) VALUES ({", ".join([bind] * 31)})
                """,
                (
                    context_epoch_id,
                    conversation_id,
                    epoch_index,
                    resolved_owner,
                    trigger,
                    status or "active",
                    resolved_through,
                    resolved_preserved_start,
                    resolved_latest_task,
                    json.dumps(resolved_summary_json),
                    resolved_summary_md,
                    json.dumps(resolved_manifest, ensure_ascii=False),
                    json.dumps(resolved_before),
                    json.dumps(resolved_after),
                    int(resolved_pre_tokens) if resolved_pre_tokens is not None else None,
                    int(resolved_post_tokens) if resolved_post_tokens is not None else None,
                    resolved_compactor,
                    resolved_created_by,
                    now_ts,
                    now_ts,
                    resolved_error,
                    resolved_snapshot_sha,
                    json.dumps(resolved_snapshot_json) if is_active_row and resolved_snapshot_json is not None else None,
                    int(resolved_delta_rev),
                    json.dumps(resolved_deltas) if is_active_row and (resolved_snapshot_json is not None or resolved_deltas) else None,
                    resolved_snapshot_rev,
                    json.dumps(resolved_topic_states) if resolved_topic_states else None,
                    1 if resolved_quality_degraded else 0,
                    json.dumps(resolved_verification_report) if resolved_verification_report else None,
                    1 if resolved_rebake_required else 0,
                    resolved_rebake_reason,
                ),
            )
            if is_active_row:
                # Clear stored snapshots and deltas on all predecessor rows so retracted data cannot linger.
                conn.execute(
                    f"""
                    UPDATE conversation_context_epochs
                    SET base_snapshot_json = NULL, deltas_json = NULL
                    WHERE conversation_id = {bind} AND context_epoch_id <> {bind}
                    """,
                    (conversation_id, context_epoch_id),
                )
            if thread_compaction_update:
                self._apply_thread_compaction_update_in_tx(
                    conn,
                    conversation_id,
                    thread_compaction_update,
                    now_ts=now_ts,
                )
            pruned_epoch_rows = conn.execute(
                f"""
                SELECT context_epoch_id
                FROM conversation_context_epochs
                WHERE conversation_id = {bind}
                  AND context_epoch_id NOT IN (
                      SELECT context_epoch_id
                      FROM conversation_context_epochs
                      WHERE conversation_id = {bind}
                      ORDER BY epoch_index DESC, created_at DESC, context_epoch_id DESC
                      LIMIT {bind}
                  )
                """,
                (conversation_id, conversation_id, MAX_CONTEXT_EPOCHS_PER_CONVERSATION),
            ).fetchall()
            pruned_epoch_ids = [str(r[0]) for r in pruned_epoch_rows if r and r[0]]
            if pruned_epoch_ids:
                release_artifact_references_for_targets_in_tx(
                    conn,
                    self._dialect,
                    ref_kind=REF_KIND_CONTEXT_EPOCH,
                    ref_ids=pruned_epoch_ids,
                )
                marks = ", ".join(bind for _ in pruned_epoch_ids)
                conn.execute(
                    f"DELETE FROM conversation_context_epochs WHERE context_epoch_id IN ({marks})",
                    tuple(pruned_epoch_ids),
                )
        return self.get_context_epoch(context_epoch_id) or {}

    def append_context_epoch_delta(
        self,
        *,
        conversation_id: str,
        context_epoch_id: str,
        expected_snapshot_revision: int,
        expected_delta_rev: int,
        delta_entry: dict[str, Any],
    ) -> dict[str, Any]:
        """Atomically append one bounded context delta using compare-and-swap on snapshot_revision and delta_rev."""

        now_ts = utc_now_iso()
        bind = self._dialect.bind
        with self._write() as conn:
            self._lock_conversation_thread_in_tx(conn, conversation_id)
            current = self._latest_active_epoch_in_tx(conn, conversation_id)
            if current is None or current.get("context_epoch_id") != context_epoch_id:
                raise ContextEpochConflictError(
                    f"Active epoch changed for {conversation_id}: expected {context_epoch_id!r}, "
                    f"found {(current or {}).get('context_epoch_id')!r}."
                )
            if current.get("rebake_required"):
                raise ContextEpochConflictError(
                    f"Epoch {context_epoch_id} requires a full snapshot rebake before accepting deltas."
                )
            current_snap_rev = int(current.get("snapshot_revision") or 0)
            if current_snap_rev != int(expected_snapshot_revision):
                raise ContextEpochConflictError(
                    f"Snapshot revision conflict on {context_epoch_id}: "
                    f"expected {expected_snapshot_revision}, found {current_snap_rev}."
                )
            current_rev = int(current.get("delta_rev") or 0)
            if current_rev != int(expected_delta_rev):
                raise ContextEpochConflictError(
                    f"Delta revision conflict on {context_epoch_id}: expected {expected_delta_rev}, found {current_rev}."
                )
            next_rev = current_rev + 1
            deltas = list(current.get("deltas") or [])
            entry = dict(delta_entry)
            entry["rev"] = next_rev
            deltas.append(entry)
            cur = conn.execute(
                f"""
                UPDATE conversation_context_epochs
                SET delta_rev = {bind}, deltas_json = {bind}, updated_at = {bind}
                WHERE context_epoch_id = {bind}
                  AND conversation_id = {bind}
                  AND status = 'active'
                  AND snapshot_revision = {bind}
                  AND delta_rev = {bind}
                  AND rebake_required = 0
                """,
                (
                    next_rev,
                    json.dumps(deltas),
                    now_ts,
                    context_epoch_id,
                    conversation_id,
                    current_snap_rev,
                    current_rev,
                ),
            )
            if int(getattr(cur, "rowcount", 0) or 0) != 1:
                raise ContextEpochConflictError(
                    f"Concurrent modification on epoch {context_epoch_id} while appending delta rev {next_rev}."
                )
            updated_row = conn.execute(
                f"SELECT {CONTEXT_EPOCH_SELECT_COLUMNS} FROM conversation_context_epochs WHERE context_epoch_id = {bind}",
                (context_epoch_id,),
            ).fetchone()
        return self._row_to_context_epoch(updated_row) if updated_row else {}

    def clear_stored_layer2_snapshots(
        self,
        *,
        conversation_id: Optional[str] = None,
        team_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        reason: str = "snapshot_invalidated",
    ) -> int:
        """Wipe stored snapshot payloads immediately, bump snapshot_revision, and require rebake."""

        with self._write() as conn:
            return clear_stored_layer2_snapshots_in_tx(
                conn,
                self._dialect,
                conversation_id=conversation_id,
                team_id=team_id,
                owner_canonical_user_id=owner_canonical_user_id,
                reason=reason,
            )

    def get_latest_context_epoch(self, conversation_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {CONTEXT_EPOCH_SELECT_COLUMNS}
                FROM conversation_context_epochs
                WHERE conversation_id = {self._dialect.bind} AND status = 'active'
                ORDER BY epoch_index DESC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
        return self._row_to_context_epoch(row) if row else None

    def list_context_epochs(self, conversation_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit or 20), 100))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {CONTEXT_EPOCH_SELECT_COLUMNS}
                FROM conversation_context_epochs
                WHERE conversation_id = {self._dialect.bind}
                ORDER BY epoch_index DESC
                LIMIT {self._dialect.bind}
                """,
                (conversation_id, safe_limit),
            ).fetchall()
        return [self._row_to_context_epoch(row) for row in rows]

    def get_context_epoch(self, context_epoch_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {CONTEXT_EPOCH_SELECT_COLUMNS}
                FROM conversation_context_epochs
                WHERE context_epoch_id = {self._dialect.bind}
                """,
                (context_epoch_id,),
            ).fetchone()
        return self._row_to_context_epoch(row) if row else None

    def update_context_epoch_dream_breadcrumbs(
        self,
        context_epoch_id: str,
        dream_breadcrumbs: Sequence[Mapping[str, Any]],
    ) -> bool:
        """Persist Dream ``topic_id`` / ``episode_ids`` breadcrumbs onto a compacted epoch's rehydration manifest."""

        clean_eid = str(context_epoch_id or "").strip()
        if not clean_eid or not dream_breadcrumbs:
            return False
        grouped: dict[str, set[str]] = {}
        for item in dream_breadcrumbs:
            if not isinstance(item, Mapping):
                continue
            tid = str(item.get("topic_id") or "").strip()
            if not tid:
                continue
            ep_ids = grouped.setdefault(tid, set())
            raw_eps = item.get("episode_ids")
            if isinstance(raw_eps, (list, tuple, set)):
                for raw_ep in raw_eps:
                    clean_ep = str(raw_ep or "").strip()
                    if clean_ep:
                        ep_ids.add(clean_ep)
            single_ep = str(item.get("episode_id") or "").strip()
            if single_ep:
                ep_ids.add(single_ep)
        if not grouped:
            return False

        now_ts = utc_now_iso()
        bind = self._dialect.bind
        with self._write() as conn:
            row = conn.execute(
                f"""
                SELECT conversation_id, rehydration_manifest_json
                FROM conversation_context_epochs
                WHERE context_epoch_id = {bind}
                """,
                (clean_eid,),
            ).fetchone()
            if row is None:
                return False
            conv_id = str(row["conversation_id"] or "").strip()
            if conv_id:
                self._lock_conversation_thread_in_tx(conn, conv_id)
                row = conn.execute(
                    f"""
                    SELECT rehydration_manifest_json
                    FROM conversation_context_epochs
                    WHERE context_epoch_id = {bind}
                    """,
                    (clean_eid,),
                ).fetchone()
                if row is None:
                    return False
            manifest = _json_loads(row["rehydration_manifest_json"], {})
            if not isinstance(manifest, dict):
                manifest = {}
            existing_crumbs = manifest.get("dream_breadcrumbs")
            if isinstance(existing_crumbs, list):
                for item in existing_crumbs:
                    if not isinstance(item, Mapping):
                        continue
                    tid = str(item.get("topic_id") or "").strip()
                    if not tid:
                        continue
                    ep_ids = grouped.setdefault(tid, set())
                    for raw_ep in item.get("episode_ids") or ():
                        clean_ep = str(raw_ep or "").strip()
                        if clean_ep:
                            ep_ids.add(clean_ep)
            manifest["dream_breadcrumbs"] = [
                {"topic_id": tid, "episode_ids": sorted(ep_ids)}
                for tid, ep_ids in sorted(grouped.items())
            ]
            conn.execute(
                f"""
                UPDATE conversation_context_epochs
                SET rehydration_manifest_json = {bind}, updated_at = {bind}
                WHERE context_epoch_id = {bind}
                """,
                (json.dumps(manifest, sort_keys=True), now_ts, clean_eid),
            )
            conn.commit()
        return True

    def mark_context_epoch_failed(self, context_epoch_id: str, *, error_text: str) -> Optional[dict[str, Any]]:
        now_ts = utc_now_iso()
        bind = self._dialect.bind
        with self._write() as conn:
            existing = conn.execute(
                f"SELECT conversation_id FROM conversation_context_epochs WHERE context_epoch_id = {bind}",
                (context_epoch_id,),
            ).fetchone()
            if existing is not None and existing[0]:
                self._lock_conversation_thread_in_tx(conn, str(existing[0]))
            conn.execute(
                f"""
                UPDATE conversation_context_epochs
                SET status = {bind}, error_text = {bind}, base_snapshot_json = NULL,
                    deltas_json = NULL, updated_at = {bind}
                WHERE context_epoch_id = {bind}
                """,
                ("failed", error_text, now_ts, context_epoch_id),
            )
            if existing is not None and existing[0]:
                # Force the remaining active epoch (if any) to rebake cleanly and bump snapshot_revision.
                conn.execute(
                    f"""
                    UPDATE conversation_context_epochs
                    SET base_snapshot_json = NULL, deltas_json = NULL, delta_rev = 0,
                        snapshot_revision = COALESCE(snapshot_revision, 0) + 1,
                        rebake_required = 1, rebake_reason = {bind}, updated_at = {bind}
                    WHERE conversation_id = {bind} AND status = 'active'
                    """,
                    ("epoch_failed", now_ts, str(existing[0])),
                )
        return self.get_context_epoch(context_epoch_id)

    def _row_to_context_epoch(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "context_epoch_id": row["context_epoch_id"],
            "conversation_id": row["conversation_id"],
            "epoch_index": row["epoch_index"],
            "owner_canonical_user_id": row["owner_canonical_user_id"],
            "trigger": row["trigger"],
            "status": row["status"] or "active",
            "through_turn_index": row["through_turn_index"] or 0,
            "preserved_suffix_start_turn": row["preserved_suffix_start_turn"] or 1,
            "latest_task_id": row["latest_task_id"],
            "summary_json": _json_loads(row["summary_json"], {}),
            "summary_markdown": row["summary_markdown"] or "",
            "rehydration_manifest": _json_loads(row["rehydration_manifest_json"], {}),
            "source_lengths_before": _json_loads(row["source_lengths_before_json"], []),
            "source_lengths_after": _json_loads(row["source_lengths_after_json"], []),
            "pre_compact_estimated_tokens": row["pre_compact_estimated_tokens"],
            "post_compact_estimated_tokens": row["post_compact_estimated_tokens"],
            "compactor_type": row["compactor_type"],
            "created_by_agent_id": row["created_by_agent_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "error_text": row["error_text"],
            "base_snapshot_sha256": row["base_snapshot_sha256"],
            "base_snapshot_json": _json_loads(row["base_snapshot_json"], None),
            "delta_rev": int(row["delta_rev"] or 0),
            "deltas": _json_loads(row["deltas_json"], []),
            "snapshot_revision": int(row["snapshot_revision"] or 0),
            "topic_states": _json_loads(row["topic_states_json"], {}),
            "quality_degraded": bool(row["quality_degraded"]),
            "verification_report": _json_loads(row["verification_report_json"], {}),
            "rebake_required": bool(row["rebake_required"]),
            "rebake_reason": row["rebake_reason"],
        }

    def upsert_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: str,
        task_id: str,
        root_task_id: str,
        conversation_id: Optional[str],
        team_id: Optional[str],
        owner_canonical_user_id: Optional[str],
        context_epoch_id: Optional[str],
        base_snapshot_sha256: Optional[str],
        active_topic: str,
        brief_json: dict[str, Any],
        brief_markdown: str,
        delta_rev: int = 0,
        estimated_tokens: int = 0,
    ) -> dict[str, Any]:
        now_ts = utc_now_iso()
        bind = self._dialect.bind
        resolved_owner = str(owner_canonical_user_id or "").strip() or None
        resolved_topic = str(active_topic or "general").strip() or "general"
        with self._write() as conn:
            conn.execute(
                f"""
                INSERT INTO task_working_briefs (
                    lineage_key, owner_agent_id, task_id, root_task_id, conversation_id,
                    team_id, owner_canonical_user_id, context_epoch_id, base_snapshot_sha256,
                    active_topic, brief_json, brief_markdown, delta_rev, estimated_tokens,
                    created_at, updated_at
                ) VALUES ({", ".join([bind] * 16)})
                ON CONFLICT (lineage_key, owner_agent_id) DO UPDATE SET
                    task_id = EXCLUDED.task_id,
                    root_task_id = EXCLUDED.root_task_id,
                    conversation_id = EXCLUDED.conversation_id,
                    team_id = EXCLUDED.team_id,
                    owner_canonical_user_id = EXCLUDED.owner_canonical_user_id,
                    context_epoch_id = EXCLUDED.context_epoch_id,
                    base_snapshot_sha256 = EXCLUDED.base_snapshot_sha256,
                    active_topic = EXCLUDED.active_topic,
                    brief_json = EXCLUDED.brief_json,
                    brief_markdown = EXCLUDED.brief_markdown,
                    delta_rev = EXCLUDED.delta_rev,
                    estimated_tokens = EXCLUDED.estimated_tokens,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    lineage_key,
                    owner_agent_id,
                    task_id,
                    root_task_id,
                    conversation_id,
                    team_id,
                    resolved_owner,
                    context_epoch_id,
                    base_snapshot_sha256,
                    resolved_topic,
                    json.dumps(brief_json or {}),
                    brief_markdown or "",
                    int(delta_rev or 0),
                    max(0, int(estimated_tokens or 0)),
                    now_ts,
                    now_ts,
                ),
            )
        return self.get_working_brief(lineage_key=lineage_key, owner_agent_id=owner_agent_id) or {}

    def get_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: str,
    ) -> Optional[dict[str, Any]]:
        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {WORKING_BRIEF_SELECT_COLUMNS}
                FROM task_working_briefs
                WHERE lineage_key = {bind} AND owner_agent_id = {bind}
                """,
                (lineage_key, owner_agent_id),
            ).fetchone()
        return self._row_to_working_brief(row) if row else None

    def delete_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: Optional[str] = None,
    ) -> int:
        bind = self._dialect.bind
        with self._write() as conn:
            if owner_agent_id:
                cur = conn.execute(
                    f"DELETE FROM task_working_briefs WHERE lineage_key = {bind} AND owner_agent_id = {bind}",
                    (lineage_key, owner_agent_id),
                )
            else:
                cur = conn.execute(
                    f"DELETE FROM task_working_briefs WHERE lineage_key = {bind}",
                    (lineage_key,),
                )
            return int(getattr(cur, "rowcount", 0) or 0)

    def delete_working_briefs_for_task(self, task_id: str) -> int:
        bind = self._dialect.bind
        with self._write() as conn:
            cur = conn.execute(
                f"DELETE FROM task_working_briefs WHERE task_id = {bind} OR root_task_id = {bind} OR lineage_key = {bind}",
                (task_id, task_id, task_id),
            )
            return int(getattr(cur, "rowcount", 0) or 0)

    def delete_working_briefs_for_conversation(self, conversation_id: str) -> int:
        bind = self._dialect.bind
        with self._write() as conn:
            cur = conn.execute(
                f"DELETE FROM task_working_briefs WHERE conversation_id = {bind}",
                (conversation_id,),
            )
            return int(getattr(cur, "rowcount", 0) or 0)

    def delete_working_briefs_for_owner(self, owner_canonical_user_id: str) -> int:
        with self._write() as conn:
            return delete_working_briefs_for_owner_in_tx(
                conn,
                self._dialect,
                person_id=owner_canonical_user_id,
            )

    def list_working_briefs_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        bind = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {WORKING_BRIEF_SELECT_COLUMNS}
                FROM task_working_briefs
                WHERE conversation_id = {bind}
                ORDER BY updated_at DESC, lineage_key ASC, owner_agent_id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [self._row_to_working_brief(row) for row in rows]

    def purge_terminal_or_orphaned_working_briefs(
        self,
        *,
        older_than_iso: Optional[str] = None,
        live_task_ids: Optional[Collection[str]] = None,
    ) -> int:
        """Delete working briefs belonging to terminal tasks or stale orphaned lineages.

        Active or waiting tasks keep their briefs: any brief whose conversation turn is still
        unfinished is retained, and age-based orphan deletion runs only when task liveness can
        be established from ``live_task_ids`` or ``active_task_runtime_records``.
        """

        bind = self._dialect.bind
        deleted = 0
        unfinished_guard = """
            NOT EXISTS (
                SELECT 1 FROM conversation_task_links l
                WHERE (l.task_id = task_working_briefs.task_id OR l.task_id = task_working_briefs.root_task_id)
                  AND COALESCE(l.task_status, '') NOT IN ('completed', 'failed', 'cancelled')
            )
        """
        with self._write() as conn:
            cur = conn.execute(
                """
                DELETE FROM task_working_briefs
                WHERE EXISTS (
                    SELECT 1 FROM conversation_task_links l
                    WHERE (l.task_id = task_working_briefs.task_id OR l.task_id = task_working_briefs.root_task_id)
                      AND l.task_status IN ('completed', 'failed', 'cancelled')
                )
                """
            )
            deleted += int(getattr(cur, "rowcount", 0) or 0)
            if table_exists(conn, self._dialect, "completed_tasks"):
                cur = conn.execute(
                    """
                    DELETE FROM task_working_briefs
                    WHERE EXISTS (
                        SELECT 1 FROM completed_tasks c
                        WHERE c.task_id = task_working_briefs.task_id
                           OR c.task_id = task_working_briefs.root_task_id
                           OR c.task_id = task_working_briefs.lineage_key
                    )
                    """
                )
                deleted += int(getattr(cur, "rowcount", 0) or 0)
            if older_than_iso:
                if live_task_ids is not None:
                    live_list = sorted({str(item) for item in live_task_ids if str(item)})
                    if live_list:
                        marks = ", ".join(bind for _ in live_list)
                        cur = conn.execute(
                            f"""
                            DELETE FROM task_working_briefs
                            WHERE updated_at < {bind}
                              AND {unfinished_guard}
                              AND task_id NOT IN ({marks})
                              AND root_task_id NOT IN ({marks})
                            """,
                            (older_than_iso, *live_list, *live_list),
                        )
                    else:
                        cur = conn.execute(
                            f"""
                            DELETE FROM task_working_briefs
                            WHERE updated_at < {bind}
                              AND {unfinished_guard}
                            """,
                            (older_than_iso,),
                        )
                    deleted += int(getattr(cur, "rowcount", 0) or 0)
                elif table_exists(conn, self._dialect, "active_task_runtime_records"):
                    open_statuses = tuple(sorted(OPEN_DELEGATED_STATUSES))
                    has_delegated = table_exists(conn, self._dialect, "delegated_tasks")
                    if has_delegated:
                        open_status_marks = ", ".join(bind for _ in open_statuses)
                        delegated_guard = f"""
                          AND NOT EXISTS (
                              SELECT 1 FROM delegated_tasks d
                              WHERE (d.task_id = task_working_briefs.task_id
                                     OR d.root_task_id = task_working_briefs.root_task_id)
                                AND d.status IN ({open_status_marks})
                          )
                        """
                        query_params: tuple[Any, ...] = (older_than_iso, *open_statuses)
                    else:
                        delegated_guard = ""
                        query_params = (older_than_iso,)
                    cur = conn.execute(
                        f"""
                        DELETE FROM task_working_briefs
                        WHERE updated_at < {bind}
                          AND {unfinished_guard}
                          AND NOT EXISTS (
                              SELECT 1 FROM active_task_runtime_records r
                              WHERE r.section = 'tasks'
                                AND (r.record_id = task_working_briefs.task_id
                                     OR r.record_id = task_working_briefs.root_task_id)
                          )
                          {delegated_guard}
                        """,
                        query_params,
                    )
                    deleted += int(getattr(cur, "rowcount", 0) or 0)
        return deleted

    def reconcile_terminal_turns_for_tasks(
        self,
        task_statuses: Mapping[str, str],
    ) -> int:
        """Mark unfinished conversation turns terminal when recovery already closed/dropped their task."""
        cleaned: dict[str, str] = {}
        for raw_task_id, raw_status in (task_statuses or {}).items():
            tid = str(raw_task_id or "").strip()
            if not tid:
                continue
            cleaned[tid] = _normalize_terminal_turn_status(raw_status)
        if not cleaned:
            return 0
        now_ts = utc_now_iso()
        bind = self._dialect.bind
        updated = 0
        with self._write() as conn:
            for tid, status in cleaned.items():
                cur = conn.execute(
                    f"""
                    UPDATE conversation_task_links
                    SET task_status = {bind}, updated_at = {bind}
                    WHERE task_id = {bind}
                      AND COALESCE(task_status, '') NOT IN ('completed', 'partial', 'failed', 'cancelled')
                    """,
                    (status, now_ts, tid),
                )
                updated += int(getattr(cur, "rowcount", 0) or 0)
        return updated

    def reconcile_terminal_turns(
        self,
        conversation_id: str,
        *,
        after_turn_index: int = 0,
    ) -> int:
        """Reconcile stale unfinished turns whose task is already terminal/archived with no live holder."""
        bind = self._dialect.bind
        now_ts = utc_now_iso()
        with self._write() as conn:
            thread_row = conn.execute(
                f"SELECT team_id FROM conversation_threads WHERE conversation_id = {bind} LIMIT 1",
                (conversation_id,),
            ).fetchone()
            thread_team_id = str(thread_row[0]).strip() if thread_row and thread_row[0] else ""
            unfinished = conn.execute(
                f"""
                SELECT task_id
                FROM conversation_task_links
                WHERE conversation_id = {bind}
                  AND turn_index > {bind}
                  AND COALESCE(task_status, '') NOT IN ('completed', 'partial', 'failed', 'cancelled')
                ORDER BY turn_index ASC
                """,
                (conversation_id, int(after_turn_index or 0)),
            ).fetchall()
            task_ids = [str(row[0]).strip() for row in unfinished if row and row[0]]
            if not task_ids:
                return 0
            resolved: dict[str, str] = {}
            has_completed = table_exists(conn, self._dialect, "completed_tasks")
            has_cancellations = table_exists(conn, self._dialect, "runtime_task_cancellations")
            has_custody = table_exists(conn, self._dialect, "team_services_task_custody")
            has_active_runtime = table_exists(conn, self._dialect, "active_task_runtime_records")
            has_delegated = table_exists(conn, self._dialect, "delegated_tasks")
            open_delegated_statuses = tuple(sorted(OPEN_DELEGATED_STATUSES))
            open_delegated_marks = ", ".join(bind for _ in open_delegated_statuses)
            for tid in task_ids:
                if has_completed:
                    if thread_team_id:
                        row = conn.execute(
                            f"""
                            SELECT status
                            FROM completed_tasks
                            WHERE task_id = {bind}
                              AND (team_id = {bind} OR team_id IS NULL)
                            ORDER BY timestamp DESC
                            LIMIT 1
                            """,
                            (tid, thread_team_id),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            f"""
                            SELECT status
                            FROM completed_tasks
                            WHERE task_id = {bind}
                            ORDER BY timestamp DESC
                            LIMIT 1
                            """,
                            (tid,),
                        ).fetchone()
                    if row is not None:
                        resolved[tid] = _normalize_terminal_turn_status(row[0])
                        continue
                custody_row = None
                if has_custody and thread_team_id:
                    custody_row = conn.execute(
                        f"""
                        SELECT state
                        FROM team_services_task_custody
                        WHERE team_id = {bind}
                          AND task_id = {bind}
                        LIMIT 1
                        """,
                        (thread_team_id, tid),
                    ).fetchone()
                    if custody_row is not None:
                        custody_state = str(custody_row[0] or "").strip().lower()
                        if custody_state in {"completed", "partial", "failed", "cancelled", "abandoned"}:
                            resolved[tid] = _normalize_terminal_turn_status(custody_state)
                            continue
                # Treat a team-scoped cancellation marker as final only when no live holder
                # remains in custody, active runtime snapshots, or open delegated tasks.
                if has_cancellations and thread_team_id:
                    cancel_row = conn.execute(
                        f"""
                        SELECT 1
                        FROM runtime_task_cancellations
                        WHERE team_id = {bind}
                          AND task_id = {bind}
                        LIMIT 1
                        """,
                        (thread_team_id, tid),
                    ).fetchone()
                    if cancel_row is not None:
                        if custody_row is not None:
                            continue
                        if has_active_runtime:
                            active_row = conn.execute(
                                f"""
                                SELECT 1
                                FROM active_task_runtime_records
                                WHERE section = 'tasks'
                                  AND record_id = {bind}
                                LIMIT 1
                                """,
                                (tid,),
                            ).fetchone()
                            if active_row is not None:
                                continue
                        if has_delegated:
                            delegated_row = conn.execute(
                                f"""
                                SELECT 1
                                FROM delegated_tasks
                                WHERE task_id = {bind}
                                  AND status IN ({open_delegated_marks})
                                LIMIT 1
                                """,
                                (tid, *open_delegated_statuses),
                            ).fetchone()
                            if delegated_row is not None:
                                continue
                        resolved[tid] = "cancelled"
                        continue
            updated = 0
            for tid, status in resolved.items():
                cur = conn.execute(
                    f"""
                    UPDATE conversation_task_links
                    SET task_status = {bind}, updated_at = {bind}
                    WHERE conversation_id = {bind}
                      AND task_id = {bind}
                      AND COALESCE(task_status, '') NOT IN ('completed', 'partial', 'failed', 'cancelled')
                    """,
                    (status, now_ts, conversation_id, tid),
                )
                updated += int(getattr(cur, "rowcount", 0) or 0)
        return updated

    def _row_to_working_brief(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "lineage_key": row["lineage_key"],
            "owner_agent_id": row["owner_agent_id"],
            "task_id": row["task_id"],
            "root_task_id": row["root_task_id"],
            "conversation_id": row["conversation_id"],
            "team_id": row["team_id"],
            "owner_canonical_user_id": row["owner_canonical_user_id"],
            "context_epoch_id": row["context_epoch_id"],
            "base_snapshot_sha256": row["base_snapshot_sha256"],
            "active_topic": row["active_topic"] or "general",
            "brief_json": _json_loads(row["brief_json"], {}),
            "brief_markdown": row["brief_markdown"] or "",
            "delta_rev": int(row["delta_rev"] or 0),
            "estimated_tokens": int(row["estimated_tokens"] or 0),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }


class SqliteConversationRepository(SqliteRepositoryMixin, _RelationalConversationRepository):
    """SQLite lifecycle and database-specific operations."""

    # The task's conversation turns, written several times per task; in an
    # agent process they are flushed before its next send
    # (storage.sqlite_connection, "Flushing before sending").
    _sqlite_row_factory = sqlite3.Row
    _sqlite_defer_flush = True

    def __init__(
        self,
        db_path: str,
        *,
        artifacts_dir: str | Path,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._artifacts_dir = Path(artifacts_dir)
        super().__init__(db_path, logger=logger)


class PostgresConversationRepository(PostgresRepositoryMixin, _RelationalConversationRepository):
    """Postgres implementation for durable conversation-thread persistence."""

    _postgres_write_lock_key = CONVERSATION_TAG_WRITE_LOCK_KEY

    def __init__(
        self,
        dsn: str,
        *,
        artifacts_dir: str | Path,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._artifacts_dir = Path(artifacts_dir)
        super().__init__(dsn, logger=logger)


def _normalize_terminal_turn_status(raw_status: Any) -> str:
    text = str(raw_status or "").strip().lower()
    if text in {"cancelled", "canceled", "abandoned", "stopped"}:
        return "cancelled"
    if text in {"failed", "error"}:
        return "failed"
    if text == "partial":
        return "partial"
    return "completed"


def create_conversation_repository(
    storage_settings: StorageSettings,
    *,
    artifacts_dir: str | Path,
    logger: Optional[logging.Logger] = None,
) -> ConversationRepository:
    """The conversation repository for this backend.

    ``artifacts_dir`` is the instance's ``InstanceLayout.conversation_artifacts_dir``
    (``dbs/conversation_artifacts``) for every backend; it is never guessed
    from the database path or the working directory.
    """

    return create_backend_repository(
        storage_settings,
        repository_name="ConversationRepository",
        sqlite_cls=SqliteConversationRepository,
        postgres_cls=PostgresConversationRepository,
        logger=logger,
        artifacts_dir=artifacts_dir,
    )


def prune_conversation_turns_for_cleanup_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    conversation_id: str,
    through_turn_index: int,
    selected_at: str,
    keep_from: str | None,
    existing_tables: set[str],
) -> tuple[bool, dict[str, int]]:
    """Delete selected conversation turns and dependent conversation records inside the caller's transaction.

    Returns ``(matched, deleted_counts_by_table)``. ``matched`` is False when
    another approved cleanup order already removed those turns before this
    transaction started (preventing deletion of reused turn indexes on a fresh
    thread).

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: ``ConversationRepository`` uses ``CONVERSATION_TAG_WRITE_LOCK_KEY``
    for tag/turn writes; history cleanup opens a plain PostgreSQL connection
    without that advisory lock, and no advisory lock is added here. This
    command deletes ``conversation_task_links`` -> ``conversation_turn_tags``
    -> ``conversation_context_epochs`` -> ``conversation_artifacts`` ->
    ``conversation_threads`` / ``conversation_thread_tags`` before the caller
    deletes ``memory_review_jobs`` and ``completed_tasks``.
    """

    p = dialect.bind
    conversation = (conversation_id,)
    through = (conversation_id, through_turn_index)
    counts: dict[str, int] = {}

    def _add(table: str, cursor: Any) -> None:
        n = int(getattr(cursor, "rowcount", 0) or 0)
        if n > 0:
            counts[table] = counts.get(table, 0) + n

    # Lock conversation_threads first on PostgreSQL so cleanup follows the same
    # conversation_threads -> conversation_context_epochs lock order as epoch commits.
    if dialect == POSTGRES and "conversation_threads" in existing_tables:
        conn.execute(
            f"SELECT conversation_id FROM conversation_threads WHERE conversation_id = {p} FOR UPDATE",
            conversation,
        ).fetchone()

    if (
        "conversation_task_links" in existing_tables
        and conn.execute(
            f"SELECT 1 FROM conversation_task_links WHERE conversation_id={p} AND turn_index<={p} "
            f"AND created_at<{p} LIMIT 1",
            (*through, selected_at),
        ).fetchone()
        is None
    ):
        return False, counts

    deleted_task_ids: list[str] = []
    if "conversation_task_links" in existing_tables:
        if "task_provenance_taint" in existing_tables:
            deleted_task_ids = [
                str(r["task_id"])
                for r in conn.execute(
                    f"SELECT task_id FROM conversation_task_links WHERE conversation_id = {p} AND turn_index <= {p} "
                    f"AND created_at < {p}",
                    (*through, selected_at),
                ).fetchall()
            ]
        _add(
            "conversation_task_links",
            conn.execute(
                f"DELETE FROM conversation_task_links WHERE conversation_id = {p} AND turn_index <= {p} "
                f"AND created_at < {p}",
                (*through, selected_at),
            ),
        )
    if deleted_task_ids and "task_provenance_taint" in existing_tables:
        taint_deleted = 0
        for tid in deleted_task_ids:
            cur = conn.execute(
                f"DELETE FROM task_provenance_taint WHERE root_task_id = {p}",
                (tid,),
            )
            taint_deleted += int(cur.rowcount or 0)
        if taint_deleted > 0:
            counts["task_provenance_taint"] = counts.get("task_provenance_taint", 0) + taint_deleted
    if "conversation_turn_tags" in existing_tables:
        _add(
            "conversation_turn_tags",
            conn.execute(
                f"DELETE FROM conversation_turn_tags WHERE conversation_id = {p} AND turn_index <= {p}",
                through,
            ),
        )
    # Every summary of the conversation covers its earliest turns, which are
    # the ones deleted, so none may stay; kept turns are shown in full until
    # the conversation is compacted again.
    if "conversation_context_epochs" in existing_tables:
        epoch_rows = conn.execute(
            f"SELECT context_epoch_id FROM conversation_context_epochs WHERE conversation_id = {p}",
            conversation,
        ).fetchall()
        epoch_ids = [str(r[0]) for r in epoch_rows if r and r[0]]
        if epoch_ids:
            release_artifact_references_for_targets_in_tx(
                conn,
                dialect,
                ref_kind=REF_KIND_CONTEXT_EPOCH,
                ref_ids=epoch_ids,
            )
        _add(
            "conversation_context_epochs",
            conn.execute(
                f"DELETE FROM conversation_context_epochs WHERE conversation_id = {p}",
                conversation,
            ),
        )
    if "task_working_briefs" in existing_tables:
        _add(
            "task_working_briefs",
            conn.execute(
                f"DELETE FROM task_working_briefs WHERE conversation_id = {p}",
                conversation,
            ),
        )
    if "conversation_artifacts" in existing_tables:
        _add(
            "conversation_artifacts",
            conn.execute(
                f"DELETE FROM conversation_artifacts WHERE conversation_id = {p} AND COALESCE(created_at, '') < {p}",
                (conversation_id, keep_from or selected_at),
            ),
        )
    if "conversation_threads" not in existing_tables:
        return True, counts
    remaining = (
        conn.execute(
            f"SELECT task_id, COALESCE(problem_text, '') AS problem_text FROM conversation_task_links "
            f"WHERE conversation_id = {p} ORDER BY turn_index LIMIT 1",
            conversation,
        ).fetchone()
        if "conversation_task_links" in existing_tables
        else None
    )
    if remaining is None:
        if "conversation_thread_tags" in existing_tables:
            _add(
                "conversation_thread_tags",
                conn.execute(
                    f"DELETE FROM conversation_thread_tags WHERE conversation_id = {p}",
                    conversation,
                ),
            )
        _add(
            "conversation_threads",
            conn.execute(
                f"DELETE FROM conversation_threads WHERE conversation_id = {p}",
                conversation,
            ),
        )
        return True, counts

    # Partly deleted: the thread's summary and compaction state came from the
    # deleted turns too, and its title from the first of them.
    conn.execute(
        "UPDATE conversation_threads SET synopsis_json = NULL, synopsis_markdown = NULL, "
        "summarized_through_turn_index = 0, compaction_state_json = NULL, last_compacted_at = NULL, "
        f"subject_preview = {p}, root_task_id = {p} WHERE conversation_id = {p}",
        (
            thread_subject_preview(str(remaining["problem_text"])),
            str(remaining["task_id"]),
            conversation_id,
        ),
    )
    return True, counts


def lock_conversation_threads_for_snapshot_clear_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    conversation_id: Optional[str] = None,
    conversation_ids: Sequence[str] = (),
    team_id: Optional[str] = None,
    owner_canonical_user_id: Optional[str] = None,
    team_ids: Sequence[str] = (),
    owner_canonical_user_ids: Sequence[str] = (),
    match_any_scope: bool = False,
) -> None:
    """Lock matching ``conversation_threads`` rows in ``conversation_id ASC`` order on PostgreSQL.

    Acquiring every thread row lock for a transaction in one sorted ``FOR UPDATE`` pass prevents
    both READ COMMITTED missed-insert races against open compaction commits and AB-BA lock-order
    deadlocks when one transaction clears multiple scopes (such as departures or batch expiry pruning).
    """

    if dialect != POSTGRES:
        return
    resolved_conversations = tuple(
        sorted({str(cid).strip() for cid in (conversation_id, *conversation_ids) if str(cid or "").strip()})
    )
    resolved_teams = tuple(sorted({t for t in (team_id, *team_ids) if t}))
    resolved_owners = tuple(sorted({o for o in (owner_canonical_user_id, *owner_canonical_user_ids) if o}))
    if not (resolved_conversations or resolved_teams or resolved_owners):
        return
    if not table_exists(conn, dialect, "conversation_threads"):
        return
    bind = dialect.bind
    has_epochs = table_exists(conn, dialect, "conversation_context_epochs")
    thread_where: list[str] = []
    thread_params: list[Any] = []
    if resolved_conversations:
        marks = ", ".join(bind for _ in resolved_conversations)
        thread_where.append(f"conversation_id IN ({marks})")
        thread_params.extend(resolved_conversations)
    if resolved_teams:
        marks = ", ".join(bind for _ in resolved_teams)
        thread_where.append(f"team_id IN ({marks})")
        thread_params.extend(resolved_teams)
    if resolved_owners:
        marks = ", ".join(bind for _ in resolved_owners)
        if has_epochs:
            thread_where.append(
                f"(owner_canonical_user_id IN ({marks}) OR conversation_id IN ("
                f"SELECT DISTINCT conversation_id FROM conversation_context_epochs "
                f"WHERE owner_canonical_user_id IN ({marks})))"
            )
            thread_params.extend(resolved_owners)
            thread_params.extend(resolved_owners)
        else:
            thread_where.append(f"owner_canonical_user_id IN ({marks})")
            thread_params.extend(resolved_owners)
    if not thread_where:
        return
    joiner = " OR " if match_any_scope else " AND "
    conn.execute(
        f"SELECT conversation_id FROM conversation_threads "
        f"WHERE {joiner.join(thread_where)} "
        f"ORDER BY conversation_id ASC FOR UPDATE",
        tuple(thread_params),
    ).fetchall()


def ensure_dream_turn_columns_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Ensure ``dream_consolidated_at_utc`` and ``dream_episode_id`` exist on ``conversation_task_links``."""

    if not table_exists(conn, dialect, "conversation_task_links"):
        return False
    ensure_column(conn, "conversation_task_links", "dream_consolidated_at_utc", "TEXT", logger=logger)
    ensure_column(conn, "conversation_task_links", "dream_episode_id", "TEXT", logger=logger)
    return True


def verify_and_mark_turns_dream_consolidated_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_canonical_user_id: str,
    conversation_id: str,
    turn_indices: Sequence[int],
    episode_id: Optional[str],
    consolidated_at_utc: Optional[str] = None,
) -> tuple[bool, str]:
    """Atomically verify source turns still exist, belong to the person, and are unconsolidated, then mark them.

    Must run inside the caller's open write transaction AFTER locking the ``conversation_threads``
    row(s) and acquiring ``DREAM_TOPIC_WRITE_LOCK_KEY``. Returns ``(False, reason)`` without
    mutating any row if any turn was deleted, departed/held, reassigned, or already consolidated.
    Passing ``episode_id=None`` marks skipped ephemeral chatter turns as processed without
    creating a topic or episode so they cannot starve the consolidation queue.
    """

    clean_team = str(team_id or "").strip()
    clean_owner = str(owner_canonical_user_id or "").strip()
    clean_conv = str(conversation_id or "").strip()
    clean_ep = str(episode_id).strip() if episode_id is not None else None
    if episode_id is not None and not clean_ep:
        return False, "invalid_arguments"
    clean_turns = sorted({int(idx) for idx in turn_indices if int(idx) > 0})
    if not (clean_team and clean_owner and clean_conv and clean_turns):
        return False, "invalid_arguments"
    if not table_exists(conn, dialect, "conversation_threads") or not table_exists(
        conn, dialect, "conversation_task_links"
    ):
        return False, "conversation_tables_missing"
    b = dialect.bind
    thread = conn.execute(
        f"SELECT team_id, owner_canonical_user_id FROM conversation_threads WHERE conversation_id = {b}",
        (clean_conv,),
    ).fetchone()
    if thread is None:
        return False, "conversation_missing"
    if str(thread["team_id"] or "").strip() != clean_team:
        return False, "team_mismatch"
    if str(thread["owner_canonical_user_id"] or "").strip() != clean_owner:
        return False, "owner_mismatch"

    marks = ", ".join(b for _ in clean_turns)
    rows = conn.execute(
        f"""
        SELECT turn_index, owner_canonical_user_id, task_status, dream_consolidated_at_utc
        FROM conversation_task_links
        WHERE conversation_id = {b} AND turn_index IN ({marks})
        """,
        (clean_conv, *clean_turns),
    ).fetchall()
    by_idx = {int(row["turn_index"]): row for row in rows}
    if len(by_idx) != len(clean_turns):
        return False, "turns_missing"
    for idx in clean_turns:
        row = by_idx[idx]
        row_owner = str(row["owner_canonical_user_id"] or "").strip()
        if row_owner != clean_owner:
            return False, "turn_owner_mismatch"
        if str(row["task_status"] or "").strip() != "completed":
            return False, "turn_not_completed"
        if row["dream_consolidated_at_utc"] is not None:
            return False, "turn_already_consolidated"

    now_ts = consolidated_at_utc or utc_now_iso()
    cur = conn.execute(
        f"""
        UPDATE conversation_task_links
        SET dream_consolidated_at_utc = {b},
            dream_episode_id = {b},
            updated_at = {b}
        WHERE conversation_id = {b}
          AND turn_index IN ({marks})
          AND dream_consolidated_at_utc IS NULL
        """,
        (now_ts, clean_ep, now_ts, clean_conv, *clean_turns),
    )
    if int(getattr(cur, "rowcount", 0) or 0) != len(clean_turns):
        return False, "turn_update_race"
    return True, "ok"


def resolve_verified_turn_timestamps_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_canonical_user_id: str,
    source_turns: Sequence[tuple[str, int]],
) -> tuple[bool, str, dict[tuple[str, int], str]]:
    """Verify every ``(conversation_id, turn_index)`` belongs to ``(team_id, owner)`` and return each turn's ``created_at``.

    Must run inside the caller's open transaction AFTER locking the relevant ``conversation_threads``
    rows. Returns ``(ok, reason, {(conversation_id, turn_index): created_at_iso})``.
    """

    clean_team = str(team_id or "").strip()
    clean_owner = str(owner_canonical_user_id or "").strip()
    if not (clean_team and clean_owner and source_turns):
        return False, "invalid_arguments", {}
    if not table_exists(conn, dialect, "conversation_threads") or not table_exists(
        conn, dialect, "conversation_task_links"
    ):
        return False, "conversation_tables_missing", {}

    by_conv: dict[str, set[int]] = {}
    for raw_conv, raw_turn in source_turns:
        cid = str(raw_conv or "").strip()
        t_idx = int(raw_turn or 0)
        if not cid or t_idx <= 0:
            return False, "missing_source_turn", {}
        by_conv.setdefault(cid, set()).add(t_idx)

    timestamps: dict[tuple[str, int], str] = {}
    b = dialect.bind
    for cid in sorted(by_conv):
        thread = conn.execute(
            f"SELECT team_id, owner_canonical_user_id FROM conversation_threads WHERE conversation_id = {b}",
            (cid,),
        ).fetchone()
        if thread is None:
            return False, "conversation_missing", {}
        if str(thread["team_id"] or "").strip() != clean_team:
            return False, "team_mismatch", {}
        if str(thread["owner_canonical_user_id"] or "").strip() != clean_owner:
            return False, "owner_mismatch", {}
        needed = sorted(by_conv[cid])
        marks = ", ".join(b for _ in needed)
        rows = conn.execute(
            f"""
            SELECT turn_index, owner_canonical_user_id, created_at
            FROM conversation_task_links
            WHERE conversation_id = {b} AND turn_index IN ({marks})
            """,
            (cid, *needed),
        ).fetchall()
        found = {
            int(r["turn_index"]): (
                str(r["owner_canonical_user_id"] or "").strip(),
                str(r["created_at"] or "").strip(),
            )
            for r in rows
        }
        if len(found) != len(needed):
            return False, "turns_missing", {}
        for t_idx in needed:
            row_owner, created_at = found[t_idx]
            if row_owner != clean_owner:
                return False, "turn_owner_mismatch", {}
            timestamps[(cid, t_idx)] = created_at
    return True, "ok", timestamps


def verify_turns_exist_for_owner_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    owner_canonical_user_id: str,
    source_turns: Sequence[tuple[str, int]],
) -> tuple[bool, str]:
    """Verify every ``(conversation_id, turn_index)`` exists and belongs to ``(team_id, owner)`` in-tx."""

    ok, reason, _timestamps = resolve_verified_turn_timestamps_in_tx(
        conn,
        dialect,
        team_id=team_id,
        owner_canonical_user_id=owner_canonical_user_id,
        source_turns=source_turns,
    )
    return ok, reason


def clear_dream_consolidation_marks_for_turns_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    conversation_id: str,
    turn_indices: Sequence[int],
) -> int:
    """Clear Dream consolidation marks on surviving turns of a partially cleaned episode in-tx."""

    clean_conv = str(conversation_id or "").strip()
    clean_turns = sorted({int(idx) for idx in turn_indices if int(idx) > 0})
    if not clean_conv or not clean_turns or not table_exists(conn, dialect, "conversation_task_links"):
        return 0
    b = dialect.bind
    marks = ", ".join(b for _ in clean_turns)
    cur = conn.execute(
        f"""
        UPDATE conversation_task_links
        SET dream_consolidated_at_utc = NULL,
            dream_episode_id = NULL,
            updated_at = {b}
        WHERE conversation_id = {b}
          AND turn_index IN ({marks})
        """,
        (utc_now_iso(), clean_conv, *clean_turns),
    )
    return max(0, int(getattr(cur, "rowcount", 0) or 0))


def ensure_conversation_epoch_columns(
    conn: Any,
    dialect: SqlDialect,
    *,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Add snapshot, delta, and topic-checkpoint columns when conversation_context_epochs exists."""

    begin_schema_setup(conn, "storage.conversation_context_epochs")
    if not table_exists(conn, dialect, "conversation_context_epochs"):
        return
    for col_name, col_type in (
        ("owner_canonical_user_id", "TEXT"),
        ("base_snapshot_sha256", "TEXT"),
        ("base_snapshot_json", "TEXT"),
        ("delta_rev", "INTEGER NOT NULL DEFAULT 0"),
        ("deltas_json", "TEXT"),
        ("snapshot_revision", "INTEGER NOT NULL DEFAULT 0"),
        ("topic_states_json", "TEXT"),
        ("quality_degraded", "INTEGER NOT NULL DEFAULT 0"),
        ("verification_report_json", "TEXT"),
        ("rebake_required", "INTEGER NOT NULL DEFAULT 0"),
        ("rebake_reason", "TEXT"),
    ):
        ensure_column(conn, "conversation_context_epochs", col_name, col_type, logger=logger)


def clear_stored_layer2_snapshots_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    conversation_id: Optional[str] = None,
    team_id: Optional[str] = None,
    owner_canonical_user_id: Optional[str] = None,
    reason: str = "snapshot_invalidated",
    threads_already_locked: bool = False,
) -> int:
    """Wipe stored Layer-2 snapshot payloads, bump snapshot_revision, and require rebake in the caller's tx."""

    if not (conversation_id or team_id or owner_canonical_user_id):
        raise ValueError("clear_stored_layer2_snapshots_in_tx requires at least one scope filter.")
    if not table_exists(conn, dialect, "conversation_context_epochs"):
        return 0
    now_ts = utc_now_iso()
    bind = dialect.bind
    if not threads_already_locked:
        lock_conversation_threads_for_snapshot_clear_in_tx(
            conn,
            dialect,
            conversation_id=conversation_id,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            match_any_scope=False,
        )
    where_clauses: list[str] = []
    params: list[Any] = []
    if conversation_id:
        where_clauses.append(f"conversation_id = {bind}")
        params.append(conversation_id)
    if owner_canonical_user_id:
        if table_exists(conn, dialect, "conversation_threads"):
            where_clauses.append(
                f"(owner_canonical_user_id = {bind} OR conversation_id IN ("
                f"SELECT conversation_id FROM conversation_threads WHERE owner_canonical_user_id = {bind}))"
            )
            params.append(owner_canonical_user_id)
            params.append(owner_canonical_user_id)
        else:
            where_clauses.append(f"owner_canonical_user_id = {bind}")
            params.append(owner_canonical_user_id)
    if team_id:
        if not table_exists(conn, dialect, "conversation_threads"):
            return 0
        where_clauses.append(
            f"conversation_id IN (SELECT conversation_id FROM conversation_threads WHERE team_id = {bind})"
        )
        params.append(team_id)
    where_sql = " AND ".join(where_clauses)
    cur = conn.execute(
        f"""
        UPDATE conversation_context_epochs
        SET base_snapshot_json = NULL,
            deltas_json = NULL,
            delta_rev = 0,
            snapshot_revision = COALESCE(snapshot_revision, 0) + 1,
            rebake_required = CASE WHEN status = 'active' THEN 1 ELSE rebake_required END,
            rebake_reason = CASE WHEN status = 'active' THEN {bind} ELSE rebake_reason END,
            updated_at = {bind}
        WHERE {where_sql}
        """,
        (reason, now_ts, *params),
    )
    return int(getattr(cur, "rowcount", 0) or 0)


def delete_working_briefs_for_owner_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    person_id: str,
) -> int:
    """Delete all transient task working briefs belonging to ``person_id`` inside the caller's transaction."""

    if not person_id or not table_exists(conn, dialect, "task_working_briefs"):
        return 0
    p = dialect.bind
    cur = conn.execute(
        f"DELETE FROM task_working_briefs WHERE owner_canonical_user_id = {p}",
        (person_id,),
    )
    return int(getattr(cur, "rowcount", 0) or 0)


def delete_task_provenance_taint_for_tasks_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    task_ids: Sequence[str],
) -> int:
    """Delete ``task_provenance_taint`` rows for ``task_ids`` inside the caller's transaction."""

    clean_ids = sorted({str(tid or "").strip() for tid in task_ids if str(tid or "").strip()})
    if not clean_ids or not table_exists(conn, dialect, "task_provenance_taint"):
        return 0
    p = dialect.bind
    deleted = 0
    chunk_size = 200
    for idx in range(0, len(clean_ids), chunk_size):
        chunk = clean_ids[idx : idx + chunk_size]
        marks = ", ".join(p for _ in chunk)
        cur = conn.execute(
            f"DELETE FROM task_provenance_taint WHERE root_task_id IN ({marks})",
            tuple(chunk),
        )
        deleted += int(getattr(cur, "rowcount", 0) or 0)
    return deleted


def prune_task_provenance_taint_batch_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    before_iso: str,
    batch_size: int,
    dry_run: bool = False,
) -> tuple[int, bool, Optional[str]]:
    """Prune expired ``task_provenance_taint`` rows older than ``before_iso`` (single SQL writer).

    Returns ``(count, more_remaining, oldest_kept)``.
    """

    if not table_exists(conn, dialect, "task_provenance_taint"):
        return 0, False, None
    p = dialect.bind
    if dry_run:
        count_row = conn.execute(
            f"SELECT COUNT(*) FROM task_provenance_taint WHERE updated_at < {p}",
            (before_iso,),
        ).fetchone()
        oldest_row = conn.execute("SELECT MIN(updated_at) FROM task_provenance_taint").fetchone()
        oldest = str(oldest_row[0]) if oldest_row and oldest_row[0] else None
        return int(count_row[0] if count_row else 0), False, oldest

    limit = max(1, int(batch_size))
    rows = conn.execute(
        f"""
        SELECT root_task_id FROM task_provenance_taint
        WHERE updated_at < {p}
        ORDER BY updated_at ASC, root_task_id ASC
        LIMIT {p}
        """,
        (before_iso, limit),
    ).fetchall()
    ids = [str(row[0]) for row in rows if row and row[0]]
    deleted = delete_task_provenance_taint_for_tasks_in_tx(conn, dialect, task_ids=ids)
    more = len(ids) >= limit
    oldest_row = conn.execute("SELECT MIN(updated_at) FROM task_provenance_taint").fetchone()
    oldest = str(oldest_row[0]) if oldest_row and oldest_row[0] else None
    return deleted, more, oldest


def delete_conversation_turn_batch_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    items: Sequence[tuple[str, str, int]],
    has_turn_tags: bool,
    has_threads: bool,
    has_artifacts: bool,
    has_thread_tags: bool,
    has_epochs: bool,
    has_working_briefs: bool = False,
    has_provenance_taint: bool = False,
) -> tuple[int, dict[str, int]]:
    """Delete a batch of ``(conversation_id, task_id, turn_index)`` rows and any newly emptied threads.

    Returns ``(links_deleted, related_deleted_counts_by_table)``.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers hold ``CONVERSATION_TAG_WRITE_LOCK_KEY`` (via the
    retention rule's ``postgres_write_lock_key`` on ``conn.begin_write()``) and
    this command locks each candidate ``conversation_threads`` row
    ``FOR UPDATE`` before checking emptiness under READ COMMITTED. No extra
    advisory lock is acquired here.
    """

    p = dialect.bind
    links_deleted = 0
    related: dict[str, int] = {}

    def _add(table: str, count: int) -> None:
        if count > 0:
            related[table] = related.get(table, 0) + count

    for conv_id, task_id, _turn_index in items:
        cur = conn.execute(
            f"DELETE FROM conversation_task_links WHERE conversation_id = {p} AND task_id = {p}",
            (conv_id, task_id),
        )
        links_deleted += int(cur.rowcount or 0)

    if has_turn_tags:
        turn_tags_deleted = 0
        for conv_id, _task_id, turn_index in items:
            cur = conn.execute(
                f"DELETE FROM conversation_turn_tags WHERE conversation_id = {p} AND turn_index = {p}",
                (conv_id, turn_index),
            )
            turn_tags_deleted += int(cur.rowcount or 0)
        _add("conversation_turn_tags", turn_tags_deleted)

    if has_working_briefs:
        briefs_deleted = 0
        for _conv_id, task_id, _turn_index in items:
            cur = conn.execute(
                f"DELETE FROM task_working_briefs WHERE task_id = {p} OR root_task_id = {p} OR lineage_key = {p}",
                (task_id, task_id, task_id),
            )
            briefs_deleted += int(cur.rowcount or 0)
        _add("task_working_briefs", briefs_deleted)

    if has_provenance_taint:
        taint_deleted = 0
        for _conv_id, task_id, _turn_index in items:
            cur = conn.execute(
                f"DELETE FROM task_provenance_taint WHERE root_task_id = {p}",
                (task_id,),
            )
            taint_deleted += int(cur.rowcount or 0)
        _add("task_provenance_taint", taint_deleted)

    conv_ids = list(dict.fromkeys(item[0] for item in items))
    if has_threads and conv_ids:
        deleted_thread_ids: list[str] = []
        threads_deleted = 0
        artifact_guard = (
            "AND NOT EXISTS (SELECT 1 FROM conversation_artifacts a "
            "WHERE a.conversation_id = conversation_threads.conversation_id) "
            if has_artifacts
            else ""
        )
        for conv_id in conv_ids:
            if dialect == POSTGRES:
                # Lock candidate thread row before checking emptiness under READ COMMITTED.
                locked = conn.execute(
                    f"SELECT conversation_id FROM conversation_threads "
                    f"WHERE conversation_id = {p} FOR UPDATE",
                    (conv_id,),
                ).fetchone()
                if locked is None:
                    continue
            remaining_turn = conn.execute(
                f"SELECT 1 FROM conversation_task_links WHERE conversation_id = {p} LIMIT 1",
                (conv_id,),
            ).fetchone()
            if remaining_turn is not None:
                continue
            if has_artifacts:
                remaining_artifact = conn.execute(
                    f"SELECT 1 FROM conversation_artifacts WHERE conversation_id = {p} LIMIT 1",
                    (conv_id,),
                ).fetchone()
                if remaining_artifact is not None:
                    continue
            cur = conn.execute(
                f"DELETE FROM conversation_threads "
                f"WHERE conversation_id = {p} "
                f"AND NOT EXISTS (SELECT 1 FROM conversation_task_links l "
                f"WHERE l.conversation_id = conversation_threads.conversation_id) "
                f"{artifact_guard}",
                (conv_id,),
            )
            removed_here = int(cur.rowcount or 0)
            if removed_here > 0:
                threads_deleted += removed_here
                deleted_thread_ids.append(conv_id)
        if deleted_thread_ids:
            _add("conversation_threads", threads_deleted)
            marks = ", ".join(p for _ in deleted_thread_ids)
            if has_thread_tags:
                cur = conn.execute(
                    f"DELETE FROM conversation_thread_tags WHERE conversation_id IN ({marks})",
                    tuple(deleted_thread_ids),
                )
                _add("conversation_thread_tags", int(cur.rowcount or 0))
            if has_epochs:
                epoch_rows = conn.execute(
                    f"SELECT context_epoch_id FROM conversation_context_epochs WHERE conversation_id IN ({marks})",
                    tuple(deleted_thread_ids),
                ).fetchall()
                epoch_ids = [str(r[0]) for r in epoch_rows if r and r[0]]
                if epoch_ids:
                    release_artifact_references_for_targets_in_tx(
                        conn,
                        dialect,
                        ref_kind=REF_KIND_CONTEXT_EPOCH,
                        ref_ids=epoch_ids,
                    )
                cur = conn.execute(
                    f"DELETE FROM conversation_context_epochs WHERE conversation_id IN ({marks})",
                    tuple(deleted_thread_ids),
                )
                _add("conversation_context_epochs", int(cur.rowcount or 0))
            if has_working_briefs:
                cur = conn.execute(
                    f"DELETE FROM task_working_briefs WHERE conversation_id IN ({marks})",
                    tuple(deleted_thread_ids),
                )
                _add("task_working_briefs", int(cur.rowcount or 0))

    return links_deleted, related
