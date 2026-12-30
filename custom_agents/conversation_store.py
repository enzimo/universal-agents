"""Durable conversation store backed by the selected storage repository."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional
from datetime import datetime

from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from default_values import STORAGE_DEFAULTS
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings, resolve_storage_settings
from storage.operation_outcomes import CommandOutcome, StoredOutcome
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.conversation_repository import (
    ContextEpochConflictError as ContextEpochConflictError,
    MAX_CONTEXT_EPOCHS_PER_CONVERSATION as MAX_CONTEXT_EPOCHS_PER_CONVERSATION,
    create_conversation_repository,
    default_synopsis,
)
from storage.turn_attachments import TurnAttachment


class ConversationStore:
    """
    Persist durable multi-turn conversation thread state.

    This class is intentionally persistence-focused. Prompt construction and
    compaction policy live in pluggable compactor implementations.
    """

    def __init__(
        self,
        db_path: str,
        *,
        artifacts_dir: str | Path,
        logger: Optional[logging.Logger] = None,
        storage_settings: Optional[StorageSettings] = None,
    ) -> None:
        """``artifacts_dir`` is ``InstanceLayout.conversation_artifacts_dir`` (``storage.conversation_repository``)."""

        resolved_db_path = storage_settings.sqlite_path if storage_settings and storage_settings.sqlite_path else db_path
        self._db_path = resolved_db_path
        self._logger = logger or logging.getLogger(__name__)
        resolved_artifacts_dir = str(Path(artifacts_dir))
        self._artifacts_dir = Path(resolved_artifacts_dir)
        self._storage_settings = storage_settings or resolve_storage_settings(
            {"backend": STORAGE_DEFAULTS.backend.value, STORAGE_BACKEND_SQLITE: {"path": db_path}}
        )
        self._repository = create_conversation_repository(
            self._storage_settings,
            logger=self._logger,
            artifacts_dir=resolved_artifacts_dir,
        )

    @staticmethod
    def default_synopsis() -> dict[str, Any]:
        return default_synopsis()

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
        return self._repository.ensure_thread(
            conversation_id=conversation_id,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_name,
            owner_named_agent_type=owner_named_agent_type,
            requester_name=requester_name,
            requester_id=requester_id,
            root_task_id=root_task_id,
            subject_preview=subject_preview,
        )

    def get_thread(self, conversation_id: str) -> Optional[dict[str, Any]]:
        return self._repository.get_thread(conversation_id)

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
        self._repository.update_thread_compaction(
            conversation_id,
            synopsis_json=synopsis_json,
            synopsis_markdown=synopsis_markdown,
            summarized_through_turn_index=summarized_through_turn_index,
            last_token_estimate=last_token_estimate,
            last_compacted_at=last_compacted_at,
            compaction_version=compaction_version,
            compactor_type=compactor_type,
            compaction_state=compaction_state,
            status=status,
            latest_task_id=latest_task_id,
        )

    def update_thread_token_estimate(
        self,
        conversation_id: str,
        *,
        token_estimate: int,
        compactor_type: Optional[str] = None,
        compaction_state: Optional[dict[str, Any]] = None,
    ) -> None:
        self.update_thread_compaction(
            conversation_id,
            last_token_estimate=token_estimate,
            compactor_type=compactor_type,
            compaction_state=compaction_state,
        )

    def mark_summary_trim_warned(
        self,
        conversation_id: str,
        *,
        warned_at: Optional[str] = None,
    ) -> bool:
        return self._repository.mark_summary_trim_warned(
            conversation_id,
            warned_at=warned_at,
        )

    def clear_summary_trim_warned(
        self,
        conversation_id: str,
        *,
        expected_warned_at: str,
    ) -> bool:
        return self._repository.clear_summary_trim_warned(
            conversation_id,
            expected_warned_at=expected_warned_at,
        )

    def get_turn_by_task_id(self, task_id: str) -> Optional[dict[str, Any]]:
        return self._repository.get_turn_by_task_id(task_id)

    def get_latest_task_link(
        self,
        conversation_id: str,
        *,
        include_memory_review_turns: bool = False,
    ) -> Optional[dict[str, Any]]:
        return self._repository.get_latest_task_link(
            conversation_id,
            include_memory_review_turns=include_memory_review_turns,
        )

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
        return self._repository.append_turn(
            conversation_id=conversation_id,
            task_id=task_id,
            followup_to_task_id=followup_to_task_id,
            owner_agent_id=owner_agent_id,
            owner_named_agent_type=owner_named_agent_type,
            requester_name=requester_name,
            requester_id=requester_id,
            correlation_id=correlation_id,
            problem_text=problem_text,
            requester_type=requester_type,
            delivery_mode=delivery_mode,
            delivery_state=delivery_state,
            gateway_context=gateway_context,
            task_status=task_status,
            memory_review_status=memory_review_status,
            owner_canonical_user_id=owner_canonical_user_id,
            attachments=attachments,
            request_files_known=request_files_known,
        )

    def merge_turn_attachments(
        self,
        *,
        conversation_id: str,
        task_id: str,
        attachments: Sequence[UserTaskAttachment],
    ) -> Optional[int]:
        return self._repository.merge_turn_attachments(
            conversation_id=conversation_id,
            task_id=task_id,
            attachments=attachments,
        )

    def list_turn_attachments(
        self,
        conversation_id: str,
        *,
        attachment_ids: Optional[Collection[str]] = None,
        limit: Optional[int] = None,
    ) -> list[TurnAttachment]:
        return self._repository.list_turn_attachments(
            conversation_id,
            attachment_ids=attachment_ids,
            limit=limit,
        )

    def last_turn_without_file_records(
        self, conversation_id: str, *, exclude_task_id: Optional[str] = None
    ) -> Optional[int]:
        return self._repository.last_turn_without_file_records(conversation_id, exclude_task_id=exclude_task_id)

    def append_clarification(
        self,
        *,
        task_id: str,
        message: str,
    ) -> None:
        self._repository.append_clarification(task_id=task_id, message=message)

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
        return self._repository.update_turn_completion(
            task_id=task_id,
            task_status=task_status,
            final_answer_text=final_answer_text,
            turn_summary_text=turn_summary_text,
            clarification_summary_text=clarification_summary_text,
            execution_history_text=execution_history_text,
            tool_artifact_manifest=tool_artifact_manifest,
            user_request_summary=user_request_summary,
            assistant_response_summary=assistant_response_summary,
            context_summary_text=context_summary_text,
            artifact_summary=artifact_summary,
            summary_generator=summary_generator,
            origin_class=origin_class,
            external_content_tainted=external_content_tainted,
            taint_sources=taint_sources,
        )

    def record_task_provenance_taint(
        self,
        root_task_id: str,
        *,
        team_id: Optional[str] = None,
        tainted: bool,
        taint_sources: Sequence[str] = (),
    ) -> dict[str, Any]:
        return self._repository.record_task_provenance_taint(
            root_task_id,
            team_id=team_id,
            tainted=tainted,
            taint_sources=taint_sources,
        )

    def get_task_provenance_taint(self, root_task_id: str) -> Optional[dict[str, Any]]:
        return self._repository.get_task_provenance_taint(root_task_id)

    def get_tasks_provenance_taint(
        self,
        root_task_ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        return self._repository.get_tasks_provenance_taint(root_task_ids)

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
        return self._repository.update_turn_delivery(
            task_id=task_id,
            conversation_id=conversation_id,
            correlation_id=correlation_id,
            delivery_state=delivery_state,
            delivery_via=delivery_via,
            delivered_at=delivered_at,
        )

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
        return self._repository.apply_protocol1_delivery_receipt(
            task_id=task_id,
            conversation_id=conversation_id,
            delivery_state=delivery_state,
            delivery_via=delivery_via,
            delivered_at=delivered_at,
            replay_admission=replay_admission,
        )

    def list_conversations(
        self,
        *,
        limit: int = 10,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        return self._repository.list_conversations(
            limit=limit,
            owner_canonical_user_id=owner_canonical_user_id,
        )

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
        return self._repository.search_past_threads(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            query=query,
            tags=tags,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )

    def list_recent_threads_for_person(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        exclude_conversation_id: Optional[str] = None,
        recent_since_utc: Optional[str] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        return self._repository.list_recent_threads_for_person(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            exclude_conversation_id=exclude_conversation_id,
            recent_since_utc=recent_since_utc,
            limit=limit,
        )

    def get_thread_reference_snapshot(
        self,
        conversation_id: str,
        *,
        recent_turns_limit: int = 2,
    ) -> Optional[dict[str, Any]]:
        return self._repository.get_thread_reference_snapshot(
            conversation_id,
            recent_turns_limit=recent_turns_limit,
        )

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
        return self._repository.get_conversation_turns(
            conversation_id=conversation_id,
            start_turn=start_turn,
            limit=limit,
            created_after=created_after,
            created_before=created_before,
            include_memory_review_turns=include_memory_review_turns,
        )

    def get_recent_turns(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
        *,
        include_pending_delivery: bool = True,
        include_memory_review_turns: bool = False,
        after_turn_index: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        return self._repository.get_recent_turns(
            conversation_id,
            limit=limit,
            include_pending_delivery=include_pending_delivery,
            include_memory_review_turns=include_memory_review_turns,
            after_turn_index=after_turn_index,
        )

    def get_conversation_summary(self, conversation_id: str) -> dict[str, Any]:
        thread = self.get_thread(conversation_id)
        if not thread:
            return {"error": f"Conversation {conversation_id} not found"}
        turns = self.get_recent_turns(conversation_id, include_memory_review_turns=False)
        return {
            "thread": thread,
            "turn_count": len(turns),
            "turns": turns,
        }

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
    ) -> dict[str, Any]:
        return self._repository.tag_thread(
            conversation_id=conversation_id,
            tag=tag,
            team_id=team_id,
            canonical_user_id=canonical_user_id,
            source=source,
            created_by_agent_id=created_by_agent_id,
            from_tainted_turn=from_tainted_turn,
        )

    def tag_thread_with_tags(self, *, conversation_id: str, tags: list[str], team_id: Optional[str] = None,
                             canonical_user_id: Optional[str] = None, source: str = "manual",
                             created_by_agent_id: Optional[str] = None,
                             from_tainted_turn: bool = False,
                             command_outcome: Optional[CommandOutcome] = None) -> list[dict[str, Any]]:
        return self._repository.tag_thread_with_tags(
            conversation_id=conversation_id, tags=tags, team_id=team_id, canonical_user_id=canonical_user_id,
            source=source, created_by_agent_id=created_by_agent_id,
            from_tainted_turn=from_tainted_turn, command_outcome=command_outcome,
        )

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]:
        return self._repository.stored_command_outcome(command_outcome)

    def save_command_refusal(self, command_outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]:
        return self._repository.save_command_refusal(command_outcome, reply)

    def purge_command_outcomes(self, now: datetime) -> int:
        return self._repository.purge_command_outcomes(now)

    def untag_thread(self, *, conversation_id: str, tag: str) -> bool:
        return self._repository.untag_thread(conversation_id=conversation_id, tag=tag)

    def list_thread_tags(self, conversation_id: str) -> list[dict[str, Any]]:
        return self._repository.list_thread_tags(conversation_id)

    def list_known_thread_tags(
        self,
        *,
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        return self._repository.list_known_thread_tags(
            team_id=team_id,
            canonical_user_id=canonical_user_id,
            limit=limit,
        )

    def find_threads_by_tags(
        self,
        *,
        tags: list[str],
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return self._repository.find_threads_by_tags(
            tags=tags,
            team_id=team_id,
            canonical_user_id=canonical_user_id,
            limit=limit,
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
        scope_kind: str = "personal",
        tag_kind: str = "semantic",
        from_tainted_turn: bool = False,
        signal_flags: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        return self._repository.tag_turn(
            conversation_id=conversation_id,
            turn_index=turn_index,
            tag=tag,
            team_id=team_id,
            canonical_user_id=canonical_user_id,
            source=source,
            created_by_agent_id=created_by_agent_id,
            scope_kind=scope_kind,
            tag_kind=tag_kind,
            from_tainted_turn=from_tainted_turn,
            signal_flags=signal_flags,
        )

    def persist_turn_tags_if_turn_alive(
        self,
        *,
        conversation_id: str,
        turn_index: int,
        expected_owner_canonical_user_id: str,
        expected_task_id: Optional[str] = None,
        tags: list[str] | tuple[str, ...] = (),
        team_id: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        source: str = "system1_semantic",
        created_by_agent_id: Optional[str] = None,
        scope_kind: str = "personal",
        tag_kind: str = "semantic",
        from_tainted_turn: bool = False,
        signal_flags: Optional[dict[str, Any]] = None,
        max_tags: int = 10,
    ) -> dict[str, Any]:
        return self._repository.persist_turn_tags_if_turn_alive(
            conversation_id=conversation_id,
            turn_index=turn_index,
            expected_owner_canonical_user_id=expected_owner_canonical_user_id,
            expected_task_id=expected_task_id,
            tags=tags,
            team_id=team_id,
            canonical_user_id=canonical_user_id,
            source=source,
            created_by_agent_id=created_by_agent_id,
            scope_kind=scope_kind,
            tag_kind=tag_kind,
            from_tainted_turn=from_tainted_turn,
            signal_flags=signal_flags,
            max_tags=max_tags,
        )

    def get_turn_signal_flags(
        self, *, conversation_id: str, turn_index: int
    ) -> Optional[dict[str, Any]]:
        return self._repository.get_turn_signal_flags(
            conversation_id=conversation_id,
            turn_index=turn_index,
        )

    def list_turn_tags(self, *, conversation_id: str, turn_index: int) -> list[dict[str, Any]]:
        return self._repository.list_turn_tags(conversation_id=conversation_id, turn_index=turn_index)

    def list_recent_person_turn_tags(
        self,
        *,
        team_id: Optional[str] = None,
        canonical_user_id: str,
        limit: int = 20,
        include_tainted: bool = False,
    ) -> list[dict[str, Any]]:
        return self._repository.list_recent_person_turn_tags(
            team_id=team_id,
            canonical_user_id=canonical_user_id,
            limit=limit,
            include_tainted=include_tainted,
        )

    def get_memory_review_window(
        self,
        *,
        conversation_id: str,
        max_unreviewed_turns: int,
        overlap_turns: int = 0,
        allow_partial: bool = False,
    ) -> Optional[dict[str, Any]]:
        return self._repository.get_memory_review_window(
            conversation_id=conversation_id,
            max_unreviewed_turns=max_unreviewed_turns,
            overlap_turns=overlap_turns,
            allow_partial=allow_partial,
        )

    def list_conversation_memory_review_candidates(
        self,
        *,
        team_id: Optional[str] = None,
        stale_before_utc: Optional[str] = None,
        canonical_user_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        return self._repository.list_conversation_memory_review_candidates(
            team_id=team_id,
            stale_before_utc=stale_before_utc,
            canonical_user_id=canonical_user_id,
            limit=limit,
        )

    def get_earliest_tainted_turn_index(self, conversation_id: str) -> Optional[int]:
        return self._repository.get_earliest_tainted_turn_index(conversation_id)

    def mark_turns_memory_review_queued(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
    ) -> int:
        return self._repository.mark_turns_memory_review_queued(
            conversation_id=conversation_id,
            start_turn=start_turn,
            end_turn=end_turn,
            review_job_id=review_job_id,
        )

    def mark_turns_memory_reviewed(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
        reviewed_by_agent_id: Optional[str] = None,
    ) -> int:
        return self._repository.mark_turns_memory_reviewed(
            conversation_id=conversation_id,
            start_turn=start_turn,
            end_turn=end_turn,
            review_job_id=review_job_id,
            reviewed_by_agent_id=reviewed_by_agent_id,
        )

    def mark_turns_memory_review_failed(
        self,
        *,
        conversation_id: str,
        start_turn: int,
        end_turn: int,
        review_job_id: str,
    ) -> int:
        return self._repository.mark_turns_memory_review_failed(
            conversation_id=conversation_id,
            start_turn=start_turn,
            end_turn=end_turn,
            review_job_id=review_job_id,
        )

    def list_dream_consolidation_candidates(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        exclude_conversation_ids: Optional[Sequence[str]] = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        return self._repository.list_dream_consolidation_candidates(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            conversation_id=conversation_id,
            exclude_conversation_ids=exclude_conversation_ids,
            limit=limit,
        )

    def has_older_unconsolidated_dream_turn(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: Optional[str] = None,
        before_created_at: str = "",
        current_conversation_id: Optional[str] = None,
        current_turn_index: int = 0,
    ) -> bool:
        return self._repository.has_older_unconsolidated_dream_turn(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            before_created_at=before_created_at,
            current_conversation_id=current_conversation_id,
            current_turn_index=current_turn_index,
        )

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
        return self._repository.offload_large_text(
            conversation_id=conversation_id,
            task_id=task_id,
            artifact_type=artifact_type,
            raw_text=raw_text,
            summary_text=summary_text,
            extension=extension,
        )

    def delete_artifacts_created_before(
        self, cutoff: str, *, limit: int, exclude_paths: set[str] | tuple[str, ...] | list[str] = ()
    ) -> tuple[str, ...]:
        """Delete the oldest unprotected artifact records created before ``cutoff``; their files' paths."""

        return self._repository.delete_artifacts_created_before(cutoff, limit=limit, exclude_paths=exclude_paths)

    def count_artifacts_created_before(
        self, cutoff: str, *, exclude_paths: set[str] | tuple[str, ...] | list[str] = ()
    ) -> int:
        """How many unprotected artifact records ``delete_artifacts_created_before`` would delete (a dry run)."""

        return self._repository.count_artifacts_created_before(cutoff, exclude_paths=exclude_paths)

    def list_artifact_paths_created_before(
        self, cutoff: str, *, after_path: str, limit: int, exclude_paths: set[str] | tuple[str, ...] | list[str] = ()
    ) -> tuple[str, ...]:
        """One bounded page of files that expired unprotected artifact records name, for the retention dry run."""

        return self._repository.list_artifact_paths_created_before(
            cutoff, after_path=after_path, limit=limit, exclude_paths=exclude_paths
        )

    def list_context_epoch_cited_paths(self, *, batch_size: int = 500) -> set[str]:
        """Collect all normalized paths cited by active context epochs in one paged read."""

        return self._repository.list_context_epoch_cited_paths(batch_size=batch_size)

    def stored_text_bytes_by_owner(self) -> dict[str, int]:
        """Bytes of each person's conversation text here (``custom_agents.storage_usage_runtime``)."""

        return self._repository.stored_text_bytes_by_owner()

    def conversation_owners(self) -> dict[str, str]:
        """Each conversation's owner, for the files saved beside it (``custom_agents.storage_usage_runtime``)."""

        return self._repository.conversation_owners()

    def commit_context_epoch(self, **kwargs: Any) -> dict[str, Any]:
        return self._repository.commit_context_epoch(**kwargs)

    def append_context_epoch_delta(
        self,
        *,
        conversation_id: str,
        context_epoch_id: str,
        expected_snapshot_revision: int,
        expected_delta_rev: int,
        delta_entry: dict[str, Any],
    ) -> dict[str, Any]:
        return self._repository.append_context_epoch_delta(
            conversation_id=conversation_id,
            context_epoch_id=context_epoch_id,
            expected_snapshot_revision=expected_snapshot_revision,
            expected_delta_rev=expected_delta_rev,
            delta_entry=delta_entry,
        )

    def clear_stored_layer2_snapshots(
        self,
        *,
        conversation_id: Optional[str] = None,
        team_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        reason: str = "snapshot_invalidated",
    ) -> int:
        return self._repository.clear_stored_layer2_snapshots(
            conversation_id=conversation_id,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            reason=reason,
        )

    def get_latest_context_epoch(self, conversation_id: str) -> Optional[dict[str, Any]]:
        return self._repository.get_latest_context_epoch(conversation_id)

    def list_context_epochs(self, conversation_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        return self._repository.list_context_epochs(conversation_id, limit=limit)

    def get_context_epoch(self, context_epoch_id: str) -> Optional[dict[str, Any]]:
        return self._repository.get_context_epoch(context_epoch_id)

    def mark_context_epoch_failed(self, context_epoch_id: str, *, error_text: str) -> Optional[dict[str, Any]]:
        return self._repository.mark_context_epoch_failed(context_epoch_id, error_text=error_text)

    def update_context_epoch_dream_breadcrumbs(
        self,
        context_epoch_id: str,
        dream_breadcrumbs: Sequence[Mapping[str, Any]],
    ) -> bool:
        return self._repository.update_context_epoch_dream_breadcrumbs(
            context_epoch_id,
            dream_breadcrumbs,
        )

    def upsert_working_brief(self, **kwargs: Any) -> dict[str, Any]:
        return self._repository.upsert_working_brief(**kwargs)

    def get_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: str,
    ) -> Optional[dict[str, Any]]:
        return self._repository.get_working_brief(
            lineage_key=lineage_key,
            owner_agent_id=owner_agent_id,
        )

    def delete_working_brief(
        self,
        *,
        lineage_key: str,
        owner_agent_id: Optional[str] = None,
    ) -> int:
        return self._repository.delete_working_brief(
            lineage_key=lineage_key,
            owner_agent_id=owner_agent_id,
        )

    def delete_working_briefs_for_task(self, task_id: str) -> int:
        return self._repository.delete_working_briefs_for_task(task_id)

    def delete_working_briefs_for_conversation(self, conversation_id: str) -> int:
        return self._repository.delete_working_briefs_for_conversation(conversation_id)

    def delete_working_briefs_for_owner(self, owner_canonical_user_id: str) -> int:
        return self._repository.delete_working_briefs_for_owner(owner_canonical_user_id)

    def list_working_briefs_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        return self._repository.list_working_briefs_for_conversation(conversation_id)

    def purge_terminal_or_orphaned_working_briefs(
        self,
        *,
        older_than_iso: Optional[str] = None,
        live_task_ids: Optional[Collection[str]] = None,
    ) -> int:
        return self._repository.purge_terminal_or_orphaned_working_briefs(
            older_than_iso=older_than_iso,
            live_task_ids=live_task_ids,
        )

    def reconcile_terminal_turns_for_tasks(
        self,
        task_statuses: Mapping[str, str],
    ) -> int:
        return self._repository.reconcile_terminal_turns_for_tasks(task_statuses)

    def reconcile_terminal_turns(
        self,
        conversation_id: str,
        *,
        after_turn_index: int = 0,
    ) -> int:
        return self._repository.reconcile_terminal_turns(
            conversation_id,
            after_turn_index=after_turn_index,
        )
