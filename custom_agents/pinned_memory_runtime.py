"""Shared runtime helpers for first-class coremem/usermem management.

``PinnedMemoryService`` is the one path for memory commands from agent tools,
people (slash commands and the Settings page, through the manager) and trusted
imports. A replace or delete that names the fact version it was based on
(``expected_record_digest``) is checked by the repository inside its write
transaction (``storage.pinned_memory_repository``). Agent tools must name it:
a model may act on a fact it read many steps, or a restart, earlier, while
another request changed or replaced the fact, so the version it read is the
only safe target. People's own commands name a fact by the number they see.
"""

from __future__ import annotations

import hmac
import json
import logging
import re
import shlex
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Collection, Iterable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import dateparser
from default_values import AGENT_DEFAULTS

from runtime_settings.memory_config import (
    bank_agent_write_tools_enabled,
    fact_summary_max_chars,
    normalize_memory_config,
)
from custom_agents.pinned_memory_metadata import public_pinned_memory_metadata
from custom_messages.contracts.control_v1 import (
    PINNED_MEMORY_CLEAR_EXPIRY,
    PINNED_MEMORY_SORT_NEWEST,
    PinnedMemoryFactPayload,
)
from storage.change_ledger import ChangeWriter, ChangeWriterKind
from storage.operation_outcomes import CommandOutcome
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import (
    COREMEM_BANK,
    USERMEM_BANK,
    PinnedMemoryFactRow,
    PinnedMemoryInputError,
    PinnedMemoryNotFoundError,
    PinnedMemoryRepository,
    fact_text_sha256,
    pinned_memory_record_digest,
    pinned_memory_record_digest_values,
)
from time_presentation import format_user_timestamp
from ua_kernel.memory_sensitivity import (
    ORDINARY,
    SENSITIVE,
    SENSITIVITY_MARKS,
    SET_BY_AGENT,
    SET_BY_PERSON,
    shown_as_sensitive,
)


PINNED_MEMORY_BANKS = {COREMEM_BANK, USERMEM_BANK}
# The team's bank, for gateway code that must not import the store (assistant_gateway.pinned_memory_commands).
PINNED_MEMORY_TEAM_BANK = COREMEM_BANK
# The command origin of agents' memory tools: they need agent write access to
# the bank, and their replace and delete must name the fact version they read.
AGENT_TOOL_COMMAND_ORIGIN = "agent_tool"
# The changes that must name a version when an agent tool sends them.
_VERSIONED_ACTIONS = ("replace", "delete", "summarize", "clear_summary")
SORT_ALIASES = {
    PINNED_MEMORY_SORT_NEWEST: PINNED_MEMORY_SORT_NEWEST,
    "id": "memory_id",
    "memory_id": "memory_id",
    "valid_from_utc": "valid_from_utc",
    "from": "valid_from_utc",
    "expiration": "invalid_after_utc",
    "expires": "invalid_after_utc",
    "invalid_after_utc": "invalid_after_utc",
}


@dataclass(frozen=True)
class PinnedMemoryActor:
    kind: str = "user"
    id: Optional[str] = None
    display_name: Optional[str] = None

    def payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "id": self.id, "display_name": self.display_name}


@dataclass(frozen=True)
class PinnedMemorySource:
    conversation_id: Optional[str] = None
    task_id: Optional[str] = None
    turn_index: Optional[int] = None
    gateway_session_key: Optional[str] = None
    channel_name: Optional[str] = None
    chat_id: Optional[str] = None
    thread_id: Optional[str] = None

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PinnedMemoryRequestContext:
    team_id: Optional[str]
    # Who changes facts, from verified identity only, for the change ledger:
    # agent tools from the task (custom_agents.change_writers), people's
    # commands from the person the gateway signed for, trusted code as system.
    writer: ChangeWriter
    canonical_user_id: Optional[str] = None
    request_timezone: Optional[str] = None
    source: PinnedMemorySource = PinnedMemorySource()
    actor: PinnedMemoryActor = PinnedMemoryActor()


@dataclass(frozen=True)
class PinnedMemoryCommand:
    bank: str
    action: str
    memory_id: Optional[int] = None
    event_id: Optional[str] = None
    fact_text: Optional[str] = None
    tags: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None
    valid_from_utc: Optional[str] = None
    invalid_after_utc: Optional[str] = None
    timezone_name: Optional[str] = None
    sort: str = "memory_id"
    range_start: int = 1
    range_end: int = 50
    source_key: Optional[str] = None
    expected_record_digest: Optional[str] = None
    summary_text: Optional[str] = None
    allowed_summary_fact_text_hashes: Optional[tuple[str, ...]] = None
    summary_review_job_id: Optional[str] = None
    # usermem only (ua_kernel.memory_sensitivity). ``mark_from_person``: the
    # person said it, so it stands as their own choice.
    sensitivity: Optional[str] = None
    mark_from_person: bool = False


class PinnedMemoryService:
    """Typed command/service layer over pinned memory repositories."""

    def __init__(
        self,
        repository: PinnedMemoryRepository,
        *,
        config: Optional[dict[str, Any]] = None,
        command_origin: str = "manual",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.repository = repository
        self.config = normalize_memory_config(config)
        self.command_origin = command_origin
        self.logger = logger or logging.getLogger(__name__)

    def execute_command(self, command_text: str, *, bank: str, context: PinnedMemoryRequestContext) -> str:
        command = parse_pinned_memory_command(command_text, bank=bank)
        try:
            result = self.execute(command, context=context)
        except Exception as exc:
            self.logger.warning(
                "Pinned memory command failed. event=pinned_memory_command_failed bank=%s action=%s",
                command.bank,
                command.action,
                exc_info=True,
            )
            return f"{_bank_label(command.bank)} command failed: {exc}"
        return render_pinned_memory_result(
            result,
            timezone_name=context.request_timezone,
        )

    @staticmethod
    def _require_memory_id(bank: str, action: str, memory_id: Optional[int]) -> int:
        if memory_id is None:
            raise PinnedMemoryInputError(f"{bank} {action} requires a memory id.")
        return memory_id

    def _execute_list(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, _outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        return self.list(bank=bank, context=context, sort=command.sort, range_start=command.range_start, range_end=command.range_end)

    def _execute_show(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, _outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        return self.show(bank=bank, context=context, memory_id=self._require_memory_id(bank, "show", command.memory_id))

    def _execute_create(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        if not command.fact_text:
            raise PinnedMemoryInputError(f"{bank} create requires fact_text.")
        return self.create(
            bank=bank,
            context=context,
            fact_text=command.fact_text,
            tags=command.tags,
            metadata=command.metadata,
            valid_from_utc=command.valid_from_utc,
            invalid_after_utc=command.invalid_after_utc,
            timezone_name=command.timezone_name,
            source_key=command.source_key,
            sensitivity=command.sensitivity,
            mark_from_person=command.mark_from_person,
            command_outcome=outcome,
        )

    def _execute_replace(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        return self.replace(
            bank=bank,
            context=context,
            memory_id=self._require_memory_id(bank, "replace", command.memory_id),
            fact_text=command.fact_text,
            tags=command.tags,
            metadata=command.metadata,
            valid_from_utc=command.valid_from_utc,
            invalid_after_utc=command.invalid_after_utc,
            timezone_name=command.timezone_name,
            expected_record_digest=command.expected_record_digest,
            sensitivity=command.sensitivity,
            mark_from_person=command.mark_from_person,
            command_outcome=outcome,
        )

    def _execute_delete(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        return self.delete(
            bank=bank,
            context=context,
            memory_id=self._require_memory_id(bank, "delete", command.memory_id),
            expected_record_digest=command.expected_record_digest,
            command_outcome=outcome,
        )

    def _execute_undo(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        if not command.event_id:
            raise PinnedMemoryInputError(f"{bank} undo requires a memory event id.")
        return self.undo(bank=bank, context=context, event_id=command.event_id, command_outcome=outcome)

    def _execute_summarize(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, _outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        return self.summarize(
            bank=bank,
            context=context,
            memory_id=self._require_memory_id(bank, "summarize", command.memory_id),
            summary_text=command.summary_text,
            expected_record_digest=command.expected_record_digest,
            allowed_fact_text_hashes=command.allowed_summary_fact_text_hashes or (),
            review_job_id=command.summary_review_job_id,
        )

    def _execute_clear_summary(self, bank: str, command: PinnedMemoryCommand, context: PinnedMemoryRequestContext, _outcome: Optional[CommandOutcome]) -> dict[str, Any]:
        return self.clear_summary(
            bank=bank,
            context=context,
            memory_id=self._require_memory_id(bank, "clear_summary", command.memory_id),
            expected_record_digest=command.expected_record_digest,
            review_job_id=command.summary_review_job_id,
        )

    def execute(
        self,
        command: PinnedMemoryCommand,
        *,
        context: PinnedMemoryRequestContext,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]:
        """Run one parsed command; ``command_outcome`` stores a change's reply with it (team services)."""

        bank = _normalize_bank(command.bank)
        handlers = {
            "list": self._execute_list,
            "show": self._execute_show,
            "create": self._execute_create,
            "replace": self._execute_replace,
            "delete": self._execute_delete,
            "undo": self._execute_undo,
            "summarize": self._execute_summarize,
            "clear_summary": self._execute_clear_summary,
        }
        handler = handlers.get(command.action)
        if handler is None:
            raise PinnedMemoryInputError(f"Unsupported {bank} action: {command.action}")
        return handler(bank, command, context, command_outcome)

    def list(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        sort: str = "memory_id",
        range_start: int = 1,
        range_end: int = 50,
    ) -> dict[str, Any]:
        scope = self._resolve_scope(bank, context)
        rows = self._list_rows(bank=bank, scope=scope, sort=_normalize_sort(sort))
        start = max(1, int(range_start or 1))
        end = max(start, int(range_end or start))
        visible = rows[start - 1 : end]
        return {
            "ok": True,
            "bank": bank,
            "action": "list",
            "scope": scope,
            "range": [start, end],
            "sort": _normalize_sort(sort),
            "total": len(rows),
            "returned": len(visible),
            "facts": [public_pinned_memory_fact(row) for row in visible],
        }

    def show(self, *, bank: str, context: PinnedMemoryRequestContext, memory_id: int) -> dict[str, Any]:
        scope = self._resolve_scope(bank, context)
        rows = self._list_rows(bank=bank, scope=scope, sort="memory_id")
        for row in rows:
            if row.memory_id == int(memory_id):
                return {
                    "ok": True,
                    "bank": bank,
                    "action": "show",
                    "scope": scope,
                    "memory_id": int(memory_id),
                    "fact": public_pinned_memory_fact(row),
                }
        raise PinnedMemoryNotFoundError(f"{bank} #{memory_id} was not found.")

    def read_facts(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        memory_ids: Iterable[int],
    ) -> dict[str, Any]:
        """Read full facts and current summaries for the requested ``memory_ids``, reporting unknown ids per id."""
        normalized_bank = _normalize_bank(bank)
        scope = self._resolve_scope(normalized_bank, context)
        rows = self._list_rows(bank=normalized_bank, scope=scope, sort="memory_id")
        by_id = {row.memory_id: row for row in rows}
        facts: list[dict[str, Any]] = []
        not_found: list[dict[str, Any]] = []
        seen: set[int] = set()
        for raw_id in memory_ids:
            memory_id = int(raw_id)
            if memory_id in seen:
                continue
            seen.add(memory_id)
            row = by_id.get(memory_id)
            if row is None:
                not_found.append(
                    {
                        "memory_id": memory_id,
                        "error_code": "not_found",
                        "message": f"{normalized_bank} #{memory_id} was not found.",
                    }
                )
                continue
            fact = public_pinned_memory_fact(row)
            fact["summary_text"] = row.current_summary_text
            facts.append(fact)
        return {
            "ok": True,
            "bank": normalized_bank,
            "scope": scope,
            "facts": facts,
            "not_found": not_found,
        }

    def summarize(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        memory_id: int,
        summary_text: Optional[str],
        expected_record_digest: Optional[str],
        allowed_fact_text_hashes: Collection[str],
        review_job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Store a concise summary bound to the fact version read, without altering fact text, digest, or ledger.

        Callers must supply non-empty ``allowed_fact_text_hashes`` derived from
        an active, in-scope ``fact_summary`` review job so summary writes cannot
        bypass review-job scoping at the service boundary.
        """
        normalized_bank = _normalize_bank(bank)
        self._ensure_write_allowed(bank=normalized_bank, action="summarize")
        scope = self._resolve_scope(normalized_bank, context)
        expected_version = str(expected_record_digest or "").strip()
        if not expected_version:
            raise PinnedMemoryInputError(
                f"{normalized_bank} summarize needs the record_digest of the fact as you read it; list {normalized_bank} to get it."
            )
        normalized_allowed = tuple(
            item for item in (str(raw or "").strip() for raw in (allowed_fact_text_hashes or ())) if item
        )
        if not normalized_allowed:
            raise PinnedMemoryInputError(
                f"{normalized_bank} summarize requires allowed_fact_text_hashes from an active fact_summary review job."
            )
        audit_context = {
            "team_id": str(context.team_id or ""),
            "agent_id": str(context.actor.id or ""),
            "verified_person_id": str(context.canonical_user_id or ""),
            "task_id": str(context.source.task_id or ""),
            "review_job_id": str(review_job_id or ""),
        }
        max_chars = fact_summary_max_chars(self.config)
        if normalized_bank == COREMEM_BANK:
            row = self.repository.summarize_coremem(
                team_id=scope["team_id"],
                memory_id=int(memory_id),
                summary_text=str(summary_text or ""),
                expected_record_digest=expected_version,
                max_summary_chars=max_chars,
                allowed_fact_text_hashes=normalized_allowed,
                audit_context=audit_context,
            )
        else:
            row = self.repository.summarize_usermem(
                canonical_user_id=scope["canonical_user_id"],
                memory_id=int(memory_id),
                summary_text=str(summary_text or ""),
                expected_record_digest=expected_version,
                max_summary_chars=max_chars,
                allowed_fact_text_hashes=normalized_allowed,
                audit_context=audit_context,
            )
        if row is None:
            raise PinnedMemoryNotFoundError(f"{normalized_bank} #{memory_id} was not found.")
        return {
            "ok": True,
            "bank": normalized_bank,
            "action": "summarize",
            "scope": scope,
            "memory_id": row.memory_id,
            "summary_text": row.current_summary_text,
            "record_digest": pinned_memory_record_digest(row),
            "message": f"{_bank_label(normalized_bank)} summary saved: {normalized_bank} #{row.memory_id}",
        }

    def clear_summary(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        memory_id: int,
        expected_record_digest: Optional[str],
        review_job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Clear a bad summary and mark this fact version declined without altering fact text, updated_at_utc, or record_digest."""
        normalized_bank = _normalize_bank(bank)
        self._ensure_write_allowed(bank=normalized_bank, action="clear_summary")
        scope = self._resolve_scope(normalized_bank, context)
        expected_version = str(expected_record_digest or "").strip()
        if not expected_version:
            raise PinnedMemoryInputError(
                f"{normalized_bank} clear_summary needs the record_digest of the fact as you read it; "
                f"list {normalized_bank} or call read_memory_facts to get it."
            )
        audit_context = {
            "team_id": str(context.team_id or ""),
            "agent_id": str(context.actor.id or ""),
            "verified_person_id": str(context.canonical_user_id or ""),
            "task_id": str(context.source.task_id or ""),
            "review_job_id": str(review_job_id or ""),
        }
        if normalized_bank == COREMEM_BANK:
            row = self.repository.clear_summary_coremem(
                team_id=scope["team_id"],
                memory_id=int(memory_id),
                expected_record_digest=expected_version,
                audit_context=audit_context,
            )
        else:
            row = self.repository.clear_summary_usermem(
                canonical_user_id=scope["canonical_user_id"],
                memory_id=int(memory_id),
                expected_record_digest=expected_version,
                audit_context=audit_context,
            )
        if row is None:
            raise PinnedMemoryNotFoundError(f"{normalized_bank} #{memory_id} was not found.")
        return {
            "ok": True,
            "bank": normalized_bank,
            "action": "clear_summary",
            "scope": scope,
            "memory_id": row.memory_id,
            "summary_text": row.current_summary_text,
            "record_digest": pinned_memory_record_digest(row),
            "message": f"{_bank_label(normalized_bank)} summary cleared: {normalized_bank} #{row.memory_id}",
        }

    def create(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        fact_text: str,
        tags: Optional[Iterable[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        valid_from_utc: Optional[str] = None,
        invalid_after_utc: Optional[str] = None,
        timezone_name: Optional[str] = None,
        source_key: Optional[str] = None,
        sensitivity: Optional[str] = None,
        mark_from_person: bool = False,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]:
        self._ensure_write_allowed(bank=bank, action="create")
        scope = self._resolve_scope(bank, context)
        tz_name = _resolve_timezone(timezone_name or context.request_timezone)
        parsed_valid_from_utc = parse_memory_timestamp(valid_from_utc, timezone_name=tz_name) if valid_from_utc else None
        parsed_invalid_after_utc = (
            parse_memory_timestamp(invalid_after_utc, timezone_name=tz_name) if invalid_after_utc else None
        )
        if bank == COREMEM_BANK:
            write = self.repository.create_coremem(
                team_id=scope["team_id"],
                fact_text=fact_text,
                capacity=self.coremem_capacity,
                valid_from_utc=parsed_valid_from_utc,
                invalid_after_utc=parsed_invalid_after_utc,
                tags=self._normalize_tags(bank, tags),
                metadata=self._normalize_metadata(bank, metadata),
                source=context.source.payload(),
                actor=context.actor.payload(),
                writer=_memory_writer(context),
                source_key=source_key,
                sensitivity=sensitivity,
                command_outcome=command_outcome,
            )
        else:
            write = self.repository.create_usermem(
                canonical_user_id=scope["canonical_user_id"],
                fact_text=fact_text,
                capacity=self.usermem_capacity,
                valid_from_utc=parsed_valid_from_utc,
                invalid_after_utc=parsed_invalid_after_utc,
                tags=self._normalize_tags(bank, tags),
                metadata=self._normalize_metadata(bank, metadata),
                source=context.source.payload(),
                actor=context.actor.payload(),
                writer=_memory_writer(context),
                source_key=source_key,
                sensitivity=sensitivity,
                sensitivity_set_by=_mark_setter(context, mark_from_person),
                command_outcome=command_outcome,
            )
        return self._result_with_fact(bank=bank, action="create", scope=scope, row=write.fact, event_id=write.event_id)

    def replace(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        memory_id: int,
        fact_text: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        valid_from_utc: Optional[str] = None,
        invalid_after_utc: Optional[str] = None,
        timezone_name: Optional[str] = None,
        expected_record_digest: Optional[str] = None,
        sensitivity: Optional[str] = None,
        mark_from_person: bool = False,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]:
        self._ensure_write_allowed(bank=bank, action="replace")
        scope = self._resolve_scope(bank, context)
        expected_version = self._expected_version(bank=bank, action="replace", digest=expected_record_digest)
        tz_name = _resolve_timezone(timezone_name or context.request_timezone)
        parsed_valid_from_utc = parse_memory_timestamp(valid_from_utc, timezone_name=tz_name) if valid_from_utc else None
        parsed_invalid_after_utc = (
            parse_memory_timestamp(invalid_after_utc, timezone_name=tz_name) if invalid_after_utc else None
        )
        clear_invalid_after_utc = invalid_after_utc is not None and parsed_invalid_after_utc is None
        if bank == COREMEM_BANK:
            write = self.repository.replace_coremem(
                team_id=scope["team_id"],
                memory_id=memory_id,
                fact_text=fact_text,
                valid_from_utc=parsed_valid_from_utc,
                invalid_after_utc=parsed_invalid_after_utc,
                clear_invalid_after_utc=clear_invalid_after_utc,
                tags=self._normalize_tags(bank, tags) if tags is not None else None,
                metadata=self._normalize_metadata(bank, metadata) if metadata is not None else None,
                source=context.source.payload(),
                actor=context.actor.payload(),
                writer=_memory_writer(context),
                expected_record_digest=expected_version,
                sensitivity=sensitivity,
                command_outcome=command_outcome,
            )
        else:
            write = self.repository.replace_usermem(
                canonical_user_id=scope["canonical_user_id"],
                memory_id=memory_id,
                fact_text=fact_text,
                valid_from_utc=parsed_valid_from_utc,
                invalid_after_utc=parsed_invalid_after_utc,
                clear_invalid_after_utc=clear_invalid_after_utc,
                tags=self._normalize_tags(bank, tags) if tags is not None else None,
                metadata=self._normalize_metadata(bank, metadata) if metadata is not None else None,
                source=context.source.payload(),
                actor=context.actor.payload(),
                writer=_memory_writer(context),
                expected_record_digest=expected_version,
                sensitivity=sensitivity,
                sensitivity_set_by=_mark_setter(context, mark_from_person),
                command_outcome=command_outcome,
            )
        if write is None:
            raise PinnedMemoryNotFoundError(f"{bank} #{memory_id} was not found.")
        return self._result_with_fact(bank=bank, action="replace", scope=scope, row=write.fact, event_id=write.event_id)

    def delete(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        memory_id: int,
        expected_record_digest: Optional[str] = None,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]:
        self._ensure_write_allowed(bank=bank, action="delete")
        scope = self._resolve_scope(bank, context)
        expected_version = self._expected_version(bank=bank, action="delete", digest=expected_record_digest)
        if bank == COREMEM_BANK:
            write = self.repository.delete_coremem(
                team_id=scope["team_id"],
                memory_id=memory_id,
                source=context.source.payload(),
                actor=context.actor.payload(),
                writer=_memory_writer(context),
                expected_record_digest=expected_version,
                command_outcome=command_outcome,
            )
        else:
            write = self.repository.delete_usermem(
                canonical_user_id=scope["canonical_user_id"],
                memory_id=memory_id,
                source=context.source.payload(),
                actor=context.actor.payload(),
                writer=_memory_writer(context),
                expected_record_digest=expected_version,
                command_outcome=command_outcome,
            )
        if write is None:
            raise PinnedMemoryNotFoundError(f"{bank} #{memory_id} was not found.")
        return {
            "ok": True,
            "bank": bank,
            "action": "delete",
            "scope": scope,
            "memory_id": memory_id,
            "event_id": write.event_id,
            "deleted": True,
            "message": f"{_bank_label(bank)} deleted: {bank} #{memory_id}",
        }

    def undo(
        self,
        *,
        bank: str,
        context: PinnedMemoryRequestContext,
        event_id: str,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]:
        self._ensure_write_allowed(bank=bank, action="undo")
        scope = self._resolve_scope(bank, context)
        event = self.repository.get_event(event_id)
        if event is None:
            raise PinnedMemoryNotFoundError(f"{bank} event {event_id!r} was not found.")
        if event.bank != bank:
            raise PinnedMemoryInputError(f"Event {event_id!r} belongs to {event.bank}, not {bank}.")
        if bank == COREMEM_BANK and event.team_id != scope["team_id"]:
            raise PinnedMemoryInputError(f"Event {event_id!r} does not belong to this team.")
        if bank == USERMEM_BANK and event.canonical_user_id != scope["canonical_user_id"]:
            raise PinnedMemoryInputError(f"Event {event_id!r} does not belong to this user.")
        result = self.repository.undo_memory_event(
            event_id,
            source=context.source.payload(),
            actor=context.actor.payload(),
            writer=_memory_writer(context),
            command_outcome=command_outcome,
        )
        fact_payload = result.get("fact")
        fact = public_pinned_memory_fact_from_dict(fact_payload) if isinstance(fact_payload, dict) else None
        return {
            "ok": True,
            "bank": bank,
            "action": "undo",
            "scope": scope,
            "memory_id": result.get("memory_id"),
            "event_id": result.get("event_id"),
            "undone_event_id": event_id,
            "undone_event_type": result.get("event_type"),
            "fact": fact,
            "deleted": bool(result.get("deleted")),
            "message": f"{_bank_label(bank)} undo recorded for event {event_id}.",
        }

    @property
    def coremem_capacity(self) -> int:
        return bank_capacity(self.config, COREMEM_BANK)

    @property
    def usermem_capacity(self) -> int:
        return bank_capacity(self.config, USERMEM_BANK)

    def _ensure_write_allowed(self, *, bank: str, action: str) -> None:
        if self.command_origin != AGENT_TOOL_COMMAND_ORIGIN:
            return
        if bank_agent_write_tools_enabled(self.config, bank):
            return
        raise PinnedMemoryInputError(
            f"{bank} {action} is disabled for agent tools by "
            f"agent.memory.{bank}.agent_write_tools_enabled=false. Use the /{bank} command instead."
        )

    def _normalize_tags(self, bank: str, value: Optional[Iterable[str]]) -> list[str]:
        return normalize_bank_tags(self.config, bank, value)

    def _normalize_metadata(self, bank: str, value: Optional[dict[str, Any]]) -> dict[str, Any]:
        return normalize_bank_metadata(self.config, bank, value)

    @staticmethod
    def _result_with_fact(
        *,
        bank: str,
        action: str,
        scope: dict[str, str],
        row: PinnedMemoryFactRow,
        event_id: Optional[str],
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "bank": bank,
            "action": action,
            "scope": scope,
            "memory_id": row.memory_id,
            "event_id": event_id,
            "fact_preview": row.fact_text[:160],
            "fact": public_pinned_memory_fact(row),
            "message": f"{_bank_label(bank)} {action}d: {bank} #{row.memory_id}",
        }

    def _resolve_scope(self, bank: str, context: PinnedMemoryRequestContext) -> dict[str, str]:
        if bank == COREMEM_BANK:
            team_id = str(context.team_id or "").strip()
            if not team_id:
                raise PinnedMemoryInputError("coremem requires a team_id.")
            return {"team_id": team_id}
        canonical_user_id = str(context.canonical_user_id or "").strip()
        if not canonical_user_id:
            raise PinnedMemoryInputError("usermem requires a registered canonical user id. Use /user first.")
        return {"canonical_user_id": canonical_user_id}

    def _list_rows(self, *, bank: str, scope: dict[str, str], sort: str) -> list[PinnedMemoryFactRow]:
        if bank == COREMEM_BANK:
            return self.repository.list_coremem(team_id=scope["team_id"], sort=sort)
        return self.repository.list_usermem(canonical_user_id=scope["canonical_user_id"], sort=sort)

    def _expected_version(self, *, bank: str, action: str, digest: Optional[str]) -> Optional[str]:
        """The fact version a replace or delete is based on, which the repository checks in its write.

        Agent tools must name one (module docstring). Checking it here with a
        fresh read would not do: the repository compares it with the fact
        inside the same write transaction that changes it.
        """

        version = str(digest or "").strip() or None
        if version is None and self.command_origin == AGENT_TOOL_COMMAND_ORIGIN and action in _VERSIONED_ACTIONS:
            raise PinnedMemoryInputError(
                f"{bank} {action} needs the record_digest of the fact as you read it; list {bank} to get it."
            )
        return version



def _memory_writer(context: PinnedMemoryRequestContext) -> MemoryWriter:
    """The change ledger writer of a memory change: the context's verified writer, in its team's ledger."""

    return MemoryWriter(team_id=str(context.team_id or ""), writer=context.writer)


def _mark_setter(context: PinnedMemoryRequestContext, mark_from_person: bool) -> str:
    """Whose choice a sensitivity mark is: the person's own controls, or what an agent was told by them."""

    if context.writer.kind is ChangeWriterKind.PERSON or mark_from_person:
        return SET_BY_PERSON
    return SET_BY_AGENT


_CAPACITY_SETTING = {COREMEM_BANK: "max_facts_per_team", USERMEM_BANK: "max_facts_per_user"}


def bank_capacity(config: dict[str, Any], bank: str) -> int:
    """How many active facts one team (coremem) or one person (usermem) may hold.

    ``config`` is the normalized ``agent.memory`` settings. The service and
    the memory import both use this, so an import stops at the same limit an
    agent or a slash command would.
    """

    setting = _CAPACITY_SETTING[bank]
    default = AGENT_DEFAULTS.memory.value[bank][setting]
    return max(1, int((config.get(bank) or {}).get(setting, default)))


def normalize_bank_tags(config: dict[str, Any], bank: str, value: Optional[Iterable[str]]) -> list[str]:
    """Tags checked against the bank's tag limits in the normalized memory settings."""

    settings = dict(config.get(bank) or {})
    return normalize_tags(
        value,
        max_tags=int(settings.get("max_tags", 20)),
        max_tag_chars=int(settings.get("max_tag_chars", 64)),
    )


def normalize_bank_metadata(config: dict[str, Any], bank: str, value: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Metadata checked against the bank's size limit in the normalized memory settings."""

    settings = dict(config.get(bank) or {})
    return normalize_metadata(value, max_chars=int(settings.get("max_metadata_chars", 2000)))


def parse_pinned_memory_command(command_text: str, *, bank: str) -> PinnedMemoryCommand:
    parts = _split_command(command_text)
    if not parts:
        return PinnedMemoryCommand(bank=bank, action="list")
    if parts[0].startswith("/"):
        parts = parts[1:]
    if not parts:
        return PinnedMemoryCommand(bank=bank, action="list")
    raw_action = parts[0].strip().lower()
    if raw_action.isdigit():
        memory_id = int(raw_action)
        if len(parts) < 2:
            return PinnedMemoryCommand(bank=bank, action="show", memory_id=memory_id)
        id_first_action = parts[1].strip().lower()
        if id_first_action in {"show", "list", "view"}:
            return PinnedMemoryCommand(bank=bank, action="show", memory_id=memory_id)
        if id_first_action in {"delete", "del", "remove", "rm"}:
            return PinnedMemoryCommand(bank=bank, action="delete", memory_id=memory_id)
        if id_first_action == "mark":
            return _mark_command(bank, parts[:1] + parts[2:])
        if id_first_action in {"replace", "edit", "update"}:
            options = _parse_options(parts[2:])
            fact_text = _collect_fact_text(parts[2:])
            metadata_value = parse_json_option(options.get("json", options.get("meta", options.get("metadata"))))
            return PinnedMemoryCommand(
                bank=bank,
                action="replace",
                memory_id=memory_id,
                fact_text=fact_text,
                tags=normalize_tags(options.get("tags")) if "tags" in options else None,
                metadata=normalize_metadata(metadata_value) if metadata_value is not None else None,
                valid_from_utc=_first_option(options, "from", "valid-from", "valid-after", "valid_from_utc", "valid-from-utc"),
                invalid_after_utc=_first_option(
                    options,
                    "until",
                    "expires",
                    "expire",
                    "expiration",
                    "valid-until",
                    "valid_until",
                    "invalid_after_utc",
                    "invalid-after-utc",
                ),
                timezone_name=str(options.get("tz") or options.get("timezone") or "").strip() or None,
            )
        raise PinnedMemoryInputError(f"Unknown {bank} id-first action {id_first_action!r}. Use show, replace, mark, or delete.")
    if raw_action == "mark":
        return _mark_command(bank, parts[1:])
    action = {
        "add": "create",
        "create": "create",
        "new": "create",
        "list": "list",
        "ls": "list",
        "show": "show",
        "view": "show",
        "replace": "replace",
        "edit": "replace",
        "update": "replace",
        "delete": "delete",
        "del": "delete",
        "remove": "delete",
        "rm": "delete",
        "undo": "undo",
    }.get(raw_action)
    if action is None:
        raise PinnedMemoryInputError(f"Unknown {bank} action {raw_action!r}. Use list, add, replace, mark, or delete.")
    args = parts[1:]
    options = _parse_options(args)
    if action == "list":
        range_start, range_end = _parse_range_option(options)
        return PinnedMemoryCommand(
            bank=bank,
            action=action,
            sort=_normalize_sort(str(options.get("sort") or "memory_id")),
            range_start=range_start,
            range_end=range_end,
        )
    if action == "show":
        if not args or not str(args[0]).isdigit():
            raise PinnedMemoryInputError(f"Usage: /{bank} show <id>")
        return PinnedMemoryCommand(bank=bank, action=action, memory_id=int(args[0]))
    if action == "delete":
        if not args or not str(args[0]).isdigit():
            raise PinnedMemoryInputError(f"Usage: /{bank} delete <id>")
        return PinnedMemoryCommand(bank=bank, action=action, memory_id=int(args[0]))
    if action == "undo":
        if not args:
            raise PinnedMemoryInputError(f"Usage: /{bank} undo <event_id>")
        return PinnedMemoryCommand(bank=bank, action=action, event_id=str(args[0]).strip())
    memory_id: Optional[int] = None
    fact_args = args
    if action == "replace":
        if not args or not str(args[0]).isdigit():
            raise PinnedMemoryInputError(f"Usage: /{bank} replace <id> \"fact\" [tags=a,b] [until=...]")
        memory_id = int(args[0])
        fact_args = args[1:]
    fact_text = _collect_fact_text(fact_args)
    metadata_value = parse_json_option(options.get("json", options.get("meta", options.get("metadata"))))
    return PinnedMemoryCommand(
        bank=bank,
        action=action,
        memory_id=memory_id,
        fact_text=fact_text,
        tags=normalize_tags(options.get("tags")) if "tags" in options else None,
        metadata=normalize_metadata(metadata_value) if metadata_value is not None else None,
        valid_from_utc=_first_option(options, "from", "valid-from", "valid-after", "valid_from_utc", "valid-from-utc"),
        invalid_after_utc=_first_option(
            options,
            "until",
            "expires",
            "expire",
            "expiration",
            "valid-until",
            "valid_until",
            "invalid_after_utc",
            "invalid-after-utc",
        ),
        timezone_name=str(options.get("tz") or options.get("timezone") or "").strip() or None,
    )


def _mark_command(bank: str, args: list[str]) -> PinnedMemoryCommand:
    """``mark <id> sensitive|ordinary``: change only who may hear about a personal fact."""

    usage = f"Usage: /{USERMEM_BANK} mark <id> {SENSITIVE}|{ORDINARY}"
    if bank != USERMEM_BANK:
        raise PinnedMemoryInputError(f"Only your own facts can be marked. {usage}")
    if len(args) != 2 or not args[0].isdigit() or args[1].lower() not in SENSITIVITY_MARKS:
        raise PinnedMemoryInputError(usage)
    return PinnedMemoryCommand(bank=bank, action="replace", memory_id=int(args[0]), sensitivity=args[1].lower())


def parse_memory_timestamp(raw_value: Optional[str], *, timezone_name: Optional[str] = None) -> Optional[str]:
    text = str(raw_value or "").strip()
    if not text:
        return None
    if text.lower() == PINNED_MEMORY_CLEAR_EXPIRY:
        return None
    tz_name = _resolve_timezone(timezone_name)
    tz = ZoneInfo(tz_name)
    now_utc = datetime.now(timezone.utc)
    if text.lower() == "now":
        return now_utc.isoformat()
    iso_candidate = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError:
        parsed = None
    if parsed is not None:
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=tz)
        return parsed.astimezone(timezone.utc).isoformat()
    parsed = dateparser.parse(
        text,
        settings={
            "TIMEZONE": tz_name,
            "TO_TIMEZONE": "UTC",
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": now_utc.astimezone(tz),
        },
    )
    if parsed is None:
        raise PinnedMemoryInputError(f"Could not parse timestamp {raw_value!r}. Include an ISO timestamp or tz=America/Chicago.")
    return parsed.astimezone(timezone.utc).isoformat()


def normalize_tags(value: Optional[Any], *, max_tags: int = 20, max_tag_chars: int = 64) -> list[str]:
    if value is None:
        return []
    raw_items: Iterable[Any]
    if isinstance(value, str):
        raw_items = value.split(",")
    else:
        raw_items = value
    tags: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        tag = _slugify_tag(str(raw or "").strip())
        if not tag or tag in seen:
            continue
        if len(tag) > max_tag_chars:
            raise PinnedMemoryInputError(f"tag {tag!r} exceeds max length {max_tag_chars}.")
        tags.append(tag)
        seen.add(tag)
    if len(tags) > max_tags:
        raise PinnedMemoryInputError(f"too many tags: maximum is {max_tags}.")
    return sorted(tags)


def normalize_metadata(value: Optional[dict[str, Any]], *, max_chars: Optional[int] = None) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PinnedMemoryInputError("metadata must be a JSON object.")
    normalized = dict(value)
    if max_chars is not None and len(json.dumps(normalized, sort_keys=True)) > int(max_chars):
        raise PinnedMemoryInputError(f"metadata JSON exceeds max length {max_chars}.")
    return normalized


def parse_json_option(value: Any) -> Optional[dict[str, Any]]:
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        return value
    parsed = json.loads(str(value))
    if not isinstance(parsed, dict):
        raise PinnedMemoryInputError("meta must be a JSON object.")
    return parsed


def public_pinned_memory_fact(row: PinnedMemoryFactRow) -> dict[str, Any]:
    """The public view of a stored fact, built field by field.

    Agent memory tools and memory reviews get this view: content, validity,
    tags, the metadata the person or agent attached (skills keep progress there,
    for example the onboarding guide's ``resume_section``), the importer key
    trusted imports use to stay idempotent (``source_key``, such as
    ``onboarding:user_context:v1``; ``manager_bootstrap_runtime`` finds its
    earlier imports by it), timestamps and the revision digest. Where the fact came from (source chat, session,
    conversation, task, creator) and its internal UUID stay in storage: a Signal
    chat id is a phone number. The team services' ``memory.*`` replies narrow it
    further (``team_services.memory``): no metadata and no import key.
    """

    return _public_fact(
        bank=row.bank,
        team_id=row.team_id,
        canonical_user_id=row.canonical_user_id,
        memory_id=row.memory_id,
        fact_text=row.fact_text,
        summary_text=row.current_summary_text,
        valid_from_utc=row.valid_from_utc,
        invalid_after_utc=row.invalid_after_utc,
        tags=row.tags,
        metadata=row.metadata,
        source_key=row.source_key,
        created_at_utc=row.created_at_utc,
        updated_at_utc=row.updated_at_utc,
        record_digest=pinned_memory_record_digest(row),
        sensitivity=row.sensitivity,
        marked_by=row.sensitivity_set_by,
    )


def _public_fact(*, metadata: dict[str, Any], source_key: Optional[str], **fields: Any) -> dict[str, Any]:
    view = PinnedMemoryFactPayload(**fields).model_dump(mode="json")
    view["metadata"] = public_pinned_memory_metadata(metadata)
    view["source_key"] = source_key
    if view["bank"] == USERMEM_BANK:
        # Agents read this view: a fact nobody reviewed counts as sensitive.
        view["sensitive"] = shown_as_sensitive(view["sensitivity"])
    return view


def _current_summary_from_dict(row: dict[str, Any]) -> Optional[str]:
    summary_text = row.get("summary_text")
    source_sha = row.get("summary_source_sha256")
    if not summary_text or not source_sha:
        return None
    if hmac.compare_digest(str(source_sha), fact_text_sha256(str(row.get("fact_text") or ""))):
        return str(summary_text)
    return None


def public_pinned_memory_fact_from_dict(row: dict[str, Any]) -> dict[str, Any]:
    """``public_pinned_memory_fact`` for a stored row the repository returned as a dict."""

    return _public_fact(
        bank=row["bank"],
        team_id=row.get("team_id") or "",
        canonical_user_id=row.get("canonical_user_id") or "",
        memory_id=row["memory_id"],
        fact_text=row["fact_text"],
        summary_text=_current_summary_from_dict(row),
        valid_from_utc=row["valid_from_utc"],
        invalid_after_utc=row.get("invalid_after_utc"),
        tags=list(json.loads(str(row.get("tags_json") or "[]"))),
        metadata=dict(json.loads(str(row.get("metadata_json") or "{}"))),
        source_key=row.get("source_key"),
        created_at_utc=row["created_at_utc"],
        updated_at_utc=row["updated_at_utc"],
        record_digest=pinned_memory_record_digest_values(row),
        sensitivity=row.get("sensitivity"),
        marked_by=row.get("sensitivity_set_by"),
    )


def render_pinned_memory_result(
    result: dict[str, Any], *, timezone_name: str | None = None
) -> str:
    bank = str(result.get("bank") or "")
    label = _bank_label(bank)
    action = str(result.get("action") or "")
    if action == "list":
        facts = list(result.get("facts") or [])
        scope = result.get("scope") or {}
        scope_text = scope.get("team_id") or scope.get("canonical_user_id") or "unknown"
        lines = [
            (
                f"{label} for {scope_text}: {result.get('returned', 0)} of "
                f"{result.get('total', 0)} active facts "
                f"(range {result.get('range', ['?', '?'])[0]}-"
                f"{result.get('range', ['?', '?'])[1]}, sort {result.get('sort')})."
            )
        ]
        if not facts:
            lines.append("No active facts.")
            return "\n".join(lines)
        for fact in facts:
            lines.append(_render_fact_line(fact, timezone_name=timezone_name))
        return "\n".join(lines)
    if action == "show":
        fact = dict(result.get("fact") or {})
        return _render_fact_line(fact, timezone_name=timezone_name)
    if action == "create":
        fact = dict(result.get("fact") or {})
        event_id = result.get("event_id") or "unknown"
        return f"{label} saved: {bank} #{fact.get('memory_id')} (event {event_id})\nUndo: /{bank} undo {event_id}"
    if action == "replace":
        fact = dict(result.get("fact") or {})
        event_id = result.get("event_id") or "unknown"
        return f"{label} replaced: {bank} #{fact.get('memory_id')} (event {event_id})\nUndo: /{bank} undo {event_id}"
    if action == "delete":
        event_id = result.get("event_id") or "unknown"
        return f"{label} deleted: {bank} #{result.get('memory_id')} (event {event_id})\nUndo: /{bank} undo {event_id}"
    if action == "undo":
        return f"{label} undo recorded for event {result.get('undone_event_id')} (event {result.get('event_id')})."
    return json.dumps(result, default=str)


def _render_fact_line(
    fact: dict[str, Any], *, timezone_name: str | None
) -> str:
    bits = [f"#{fact.get('memory_id')}: {fact.get('fact_text')}"]
    tags = fact.get("tags") or []
    if tags:
        bits.append(f"tags={','.join(str(tag) for tag in tags)}")
    if fact.get("invalid_after_utc"):
        bits.append(
            "invalid_after="
            f"{format_user_timestamp(fact.get('invalid_after_utc'), timezone_name=timezone_name)}"
        )
    if fact.get("valid_from_utc"):
        bits.append(
            "valid_from="
            f"{format_user_timestamp(fact.get('valid_from_utc'), timezone_name=timezone_name)}"
        )
    if fact.get("sensitivity"):
        bits.append(f"marked={fact['sensitivity']} by {'you' if fact.get('marked_by') == SET_BY_PERSON else 'your agents'}")
    if fact.get("summary_text"):
        bits.append(f"summary={fact.get('summary_text')}")
    return " | ".join(bits)


def _split_command(command_text: str) -> list[str]:
    try:
        return shlex.split(str(command_text or ""))
    except ValueError as exc:
        raise PinnedMemoryInputError(f"Could not parse command: {exc}") from exc


def _parse_options(args: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    idx = 0
    while idx < len(args):
        token = args[idx]
        if "=" in token:
            key, value = token.split("=", 1)
            options[key.strip().lower().lstrip("-")] = value.strip()
        elif token.lower().lstrip("-") in _OPTION_WORDS and idx + 1 < len(args):
            options[token.lower().lstrip("-")] = args[idx + 1].strip()
            idx += 1
        idx += 1
    return options


def _collect_fact_text(args: list[str]) -> str:
    fact_parts: list[str] = []
    skip_next = False
    for token in args:
        lowered = token.lower().lstrip("-")
        if skip_next:
            skip_next = False
            continue
        if "=" in token:
            continue
        if lowered in _OPTION_WORDS:
            skip_next = True
            continue
        fact_parts.append(token)
    return " ".join(fact_parts).strip()


def _parse_range_option(options: dict[str, Any]) -> tuple[int, int]:
    raw = str(options.get("range") or "1-50").strip()
    if "-" in raw:
        left, right = raw.split("-", 1)
        start = int(left.strip())
        end = int(right.strip())
    else:
        start = 1
        end = int(raw)
    if start < 1 or end < start:
        raise PinnedMemoryInputError("range must be positive and ascending, e.g. range=1-50.")
    return start, end


def _normalize_bank(bank: str) -> str:
    normalized = str(bank or "").strip().lower()
    if normalized not in PINNED_MEMORY_BANKS:
        raise PinnedMemoryInputError(f"Unsupported pinned memory bank {bank!r}.")
    return normalized


def _normalize_sort(sort: str) -> str:
    return SORT_ALIASES.get(str(sort or "memory_id").strip().lower(), "memory_id")


def _first_option(options: dict[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        value = options.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _slugify_tag(value: str) -> str:
    lowered = value.strip().lower()
    lowered = re.sub(r"[^a-z0-9_-]+", "-", lowered)
    lowered = re.sub(r"-{2,}", "-", lowered)
    return lowered.strip("-_")


def _resolve_timezone(timezone_name: Optional[str]) -> str:
    candidate = str(timezone_name or "UTC").strip() or "UTC"
    try:
        return ZoneInfo(candidate).key
    except ZoneInfoNotFoundError as exc:
        raise PinnedMemoryInputError(f"Unknown timezone {candidate!r}. Use an IANA timezone such as America/Chicago.") from exc


def _bank_label(bank: str) -> str:
    return "Core memory" if bank == COREMEM_BANK else "User memory"


_OPTION_WORDS = {
    "range",
    "sort",
    "tags",
    "from",
    "valid-from",
    "valid-after",
    "valid_from_utc",
    "valid-from-utc",
    "until",
    "expires",
    "expire",
    "expiration",
    "valid-until",
    "valid_until",
    "invalid_after_utc",
    "invalid-after-utc",
    "tz",
    "timezone",
    "json",
    "meta",
    "metadata",
}
