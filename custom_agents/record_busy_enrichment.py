"""Host-side ``record_busy`` refusal enrichment (§7.4, §7.7, C37) and §7.9 ``write_refused`` recording.

Every covered write path (files, knowledge, pinned memory, schedules, Objectives, heartbeats)
refuses writes to a resource another request currently claims with a slim ``record_busy`` claim
block (``claim_id``, ``resource``, ``ends_at``, ``whose``, ``notes_total``). Before the model
sees that refusal, trusted host code here:

1. Records ``write_refused`` in durable task history so delegated worker ``task.result.coordination``
   surfaces it to the lead (§7.9).
2. Enriches the slim claim block with the holder's description and notes on the resource — via
   ``shared_work.check`` on async wire paths (``enrich_record_busy_via_check``) or direct read-only
   lookup on local storage paths (``enrich_record_busy_details``) — strictly honoring §7.7 privacy
   (never exposing another person's title, reason, state, or note text).
3. Quotes all external model-written text in place via ``custom_agents.shared_work_text`` and
   attaches ``choices`` (wait, carry on with other work, or ask the person).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from custom_agents.agent_requests import ask_team
from custom_agents.change_writers import resolve_coordination_root_task_id, verified_work
from custom_agents.shared_work_context import record_coordination_write_refused
from custom_agents.shared_work_text import (
    EXTERNAL_TEXT_NOTICE,
    quote_external_text,
    sanitize_record_busy_claim,
)
from custom_tools.runtime_context import active_tool_call, bound_task_id
from storage.backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import CHANGE_REQUESTS_TABLE
from storage.config import StorageSettings
from storage.coordination_repository import (
    CHANGE_REQUESTS_TITLE_COLUMN,
    WORK_CLAIMS_TABLE,
    list_resource_notes,
    person_scope_for_key,
)
from storage.postgres_connection import connect_postgres
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

RECORD_BUSY_CHOICES: tuple[str, ...] = (
    'Wait for the resource with shared_work(action="wait")',
    "Carry on with other work",
    "Ask the person",
)
_ENRICHED_SENTINEL = "_record_busy_enriched"
_OTHER_PERSON_NOTE_TEXT = "another team member's request left a note"


def _active_task_id(agent: Any, explicit_task_id: Optional[str] = None) -> str:
    if explicit_task_id and str(explicit_task_id).strip():
        return str(explicit_task_id).strip()
    call = active_tool_call()
    if call is not None and call.task_id:
        return str(call.task_id).strip()
    tid = bound_task_id()
    if tid:
        return str(tid).strip()
    return resolve_coordination_root_task_id(agent)


def _dialect_for(settings: StorageSettings) -> SqlDialect:
    return POSTGRES if settings.backend == STORAGE_BACKEND_POSTGRES else SQLITE


def _connect(settings: StorageSettings) -> Any:
    if settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
        return connect_postgres(settings.postgres_dsn)
    if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
        return connect_sqlite(settings.sqlite_path, logger=logger)
    return None


def _format_holder_description(claim: Mapping[str, Any]) -> str:
    whose = str(claim.get("whose") or "another_person")
    ends_at = str(claim.get("ends_at") or "").strip()
    until_part = f" until {ends_at}" if ends_at else ""
    if whose == "same_person":
        title = str(claim.get("title") or "").strip()
        reason = str(claim.get("reason") or "").strip()
        base = f"another of your requests ({title})" if title else "another of your requests"
        if reason:
            return f"{base}: {reason}{until_part}"
        return f"{base}{until_part}"
    if whose == "team_maintenance":
        reason = str(claim.get("reason") or "").strip()
        if reason:
            return f"team maintenance: {reason}{until_part}"
        return f"team maintenance{until_part}"
    # §7.7: another team member's request reveals only that it holds the claim and until when.
    return f"another team member's request{until_part}"


def _sanitize_notes(
    raw_notes: Any,
    *,
    viewer_person_id: str = "",
) -> tuple[list[dict[str, Any]], bool]:
    """Quote model-written note text for same-person/team-maintenance notes and redact other-person text."""

    if not isinstance(raw_notes, list):
        return [], False
    out: list[dict[str, Any]] = []
    any_quoted = False
    for item in raw_notes:
        if not isinstance(item, Mapping):
            continue
        whose = str(item.get("whose") or "")
        if not whose:
            owner_person = str(item.get("person_id") or "")
            if not owner_person:
                whose = "team_maintenance"
            elif viewer_person_id and owner_person == viewer_person_id:
                whose = "same_person"
            else:
                whose = "another_person"
        if whose == "another_person":
            entry: dict[str, Any] = {
                "whose": "another_person",
                "message": _OTHER_PERSON_NOTE_TEXT,
            }
            if item.get("written_at"):
                entry["written_at"] = item["written_at"]
            out.append(entry)
            continue
        entry = {"whose": whose}
        if item.get("note_id"):
            entry["note_id"] = item["note_id"]
        if item.get("written_at"):
            entry["written_at"] = item["written_at"]
        if item.get("expires_at"):
            entry["expires_at"] = item["expires_at"]
        raw_text = item.get("text")
        if raw_text is not None:
            entry["text"] = quote_external_text(raw_text)
            any_quoted = True
        out.append(entry)
    return out, any_quoted


def _apply_check_reply(
    base_claim: Mapping[str, Any],
    check_reply: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Merge a ``shared_work.check.reply`` into a slim ``record_busy`` claim block and quote external text."""

    merged_claim = dict(base_claim)
    resource = str(base_claim.get("resource") or "")
    claim_id = str(base_claim.get("claim_id") or "")
    raw_notes: list[Any] = []

    results = check_reply.get("results")
    if isinstance(results, list):
        matched_entry: Optional[Mapping[str, Any]] = None
        for entry in results:
            if isinstance(entry, Mapping) and str(entry.get("resource") or "") == resource:
                matched_entry = entry
                break
        if matched_entry is None and results and isinstance(results[0], Mapping):
            matched_entry = results[0]
        if matched_entry is not None:
            claims = matched_entry.get("claims")
            if isinstance(claims, list):
                chosen: Optional[Mapping[str, Any]] = None
                for c in claims:
                    if isinstance(c, Mapping) and claim_id and str(c.get("claim_id") or "") == claim_id:
                        chosen = c
                        break
                if chosen is None:
                    for c in claims:
                        if isinstance(c, Mapping):
                            chosen = c
                            break
                if chosen is not None:
                    whose = str(chosen.get("whose") or merged_claim.get("whose") or "another_person")
                    merged_claim["whose"] = whose
                    if chosen.get("ends_at"):
                        merged_claim["ends_at"] = chosen["ends_at"]
                    if whose == "same_person":
                        for field in ("title", "reason", "state", "request_id", "root_task_id"):
                            if chosen.get(field):
                                merged_claim[field] = chosen[field]
                    elif whose == "team_maintenance":
                        merged_claim["title"] = "team maintenance"
                        if chosen.get("reason"):
                            merged_claim["reason"] = chosen["reason"]
                    else:
                        # Enforce §7.7: strip any non-permitted fields on another_person claims.
                        for forbidden in ("title", "reason", "state", "request_id", "root_task_id"):
                            merged_claim.pop(forbidden, None)
            if isinstance(matched_entry.get("notes"), list):
                raw_notes = list(matched_entry["notes"])

    sanitized_claim, claim_quoted = sanitize_record_busy_claim(merged_claim)
    sanitized_notes, notes_quoted = _sanitize_notes(raw_notes)
    return sanitized_claim, sanitized_notes, (claim_quoted or notes_quoted)


def _enrich_from_local_storage(
    agent: Any,
    base_claim: Mapping[str, Any],
    *,
    now: datetime,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Read holder description and live notes from local coordination storage, honoring §7.7 privacy."""

    merged_claim = dict(base_claim)
    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    claim_id = str(base_claim.get("claim_id") or "").strip()
    resource = str(base_claim.get("resource") or "").strip()
    whose = str(base_claim.get("whose") or "another_person")
    viewer_person = verified_work(agent).person_id if agent is not None else ""

    raw_notes: list[dict[str, Any]] = []
    if (
        isinstance(settings, StorageSettings)
        and team_id
        and resource
        and settings.backend in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES)
        and (
            (settings.backend == STORAGE_BACKEND_SQLITE and bool(settings.sqlite_path))
            or (settings.backend == STORAGE_BACKEND_POSTGRES and bool(settings.postgres_dsn))
        )
    ):
        dialect = _dialect_for(settings)
        p = dialect.bind
        try:
            with _connect(settings) as conn:
                if claim_id and whose in {"same_person", "team_maintenance"}:
                    row = conn.execute(
                        f"""
                        SELECT c.request_id, c.person_id, c.reason, r.{CHANGE_REQUESTS_TITLE_COLUMN}
                        FROM {WORK_CLAIMS_TABLE} AS c
                        LEFT JOIN {CHANGE_REQUESTS_TABLE} AS r
                          ON r.team_id = c.team_id AND r.request_id = c.request_id
                        WHERE c.team_id = {p} AND c.claim_id = {p}
                        """,
                        (team_id, claim_id),
                    ).fetchone()
                    if row is not None:
                        holder_person = str(row[1] or "")
                        holder_reason = str(row[2] or "").strip()
                        holder_title = str(row[3] or "").strip()
                        if whose == "same_person" and viewer_person and holder_person == viewer_person:
                            if holder_title:
                                merged_claim["title"] = holder_title
                            if holder_reason:
                                merged_claim["reason"] = holder_reason
                        elif whose == "team_maintenance" and not holder_person:
                            merged_claim["title"] = "team maintenance"
                            if holder_reason:
                                merged_claim["reason"] = holder_reason
                elif whose == "another_person":
                    for forbidden in ("title", "reason", "state", "request_id", "root_task_id"):
                        merged_claim.pop(forbidden, None)

                person_scope = person_scope_for_key(resource, viewer_person)
                notes, _total = list_resource_notes(
                    conn,
                    dialect,
                    team_id=team_id,
                    resource_key=resource,
                    person_scope=person_scope,
                    now=now,
                    limit=16,
                )
                for note in notes:
                    note_whose = (
                        "team_maintenance"
                        if not note.person_id
                        else ("same_person" if viewer_person and note.person_id == viewer_person else "another_person")
                    )
                    if note_whose == "another_person":
                        raw_notes.append({"whose": "another_person", "written_at": note.written_at_utc})
                    else:
                        raw_notes.append(
                            {
                                "note_id": note.note_id,
                                "whose": note_whose,
                                "text": note.text,
                                "written_at": note.written_at_utc,
                                "expires_at": note.expires_at_utc,
                            }
                        )
        except Exception as exc:  # noqa: BLE001
            if "no such table" not in str(exc).lower() and "does not exist" not in str(exc).lower():
                logger.warning(
                    "Could not enrich record_busy refusal from local coordination storage. "
                    "event=record_busy_local_enrichment_failed team_id=%s resource=%s error=%s",
                    team_id,
                    resource,
                    exc,
                )

    sanitized_claim, claim_quoted = sanitize_record_busy_claim(merged_claim)
    sanitized_notes, notes_quoted = _sanitize_notes(raw_notes, viewer_person_id=viewer_person)
    return sanitized_claim, sanitized_notes, (claim_quoted or notes_quoted)


async def enrich_record_busy_via_check(
    agent: Any,
    reply_or_details: Mapping[str, Any],
    *,
    task_id: Optional[str] = None,
    authority: Any = None,
) -> dict[str, Any]:
    """Host-side ``shared_work.check`` enrichment for async wire ``record_busy`` replies (§7.4)."""

    out = dict(reply_or_details)
    raw_claim = reply_or_details.get("claim")
    if not isinstance(raw_claim, Mapping):
        return out
    resource = str(raw_claim.get("resource") or "").strip()
    active_tid = _active_task_id(agent, task_id)
    check_reply: Optional[Mapping[str, Any]] = None
    if resource and active_tid and agent is not None:
        try:
            candidate = await ask_team(
                agent,
                "shared_work.check",
                {"task_id": active_tid, "resources": [resource]},
                authority=authority,
            )
            if isinstance(candidate, Mapping) and candidate.get("outcome") == "ok":
                check_reply = candidate
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Host shared_work.check enrichment for record_busy failed; keeping slim claim block. "
                "event=record_busy_check_enrichment_failed task_id=%s resource=%s error=%s",
                active_tid,
                resource,
                exc,
            )

    if check_reply is not None:
        sanitized_claim, sanitized_notes, any_quoted = _apply_check_reply(raw_claim, check_reply)
    else:
        sanitized_claim, any_quoted = sanitize_record_busy_claim(raw_claim)
        sanitized_notes = []

    out["claim"] = sanitized_claim
    out["holder_description"] = _format_holder_description(sanitized_claim)
    if sanitized_notes:
        out["notes"] = sanitized_notes
    out["choices"] = list(RECORD_BUSY_CHOICES)
    if any_quoted:
        out["external_text_notice"] = EXTERNAL_TEXT_NOTICE
    out[_ENRICHED_SENTINEL] = True
    return out


def enrich_record_busy_details(
    agent: Any,
    details: Mapping[str, Any],
    *,
    task_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Enrich a ``ChangeRefused(RECORD_BUSY).details`` dict and record §7.9 ``write_refused``."""

    out = dict(details)
    already_enriched = bool(out.pop(_ENRICHED_SENTINEL, False))
    raw_claim = out.get("claim")
    if not isinstance(raw_claim, Mapping):
        return out

    resource = str(raw_claim.get("resource") or "").strip()
    active_tid = _active_task_id(agent, task_id)
    if agent is not None and active_tid and resource:
        record_coordination_write_refused(agent, task_id=active_tid, resource=resource)

    if already_enriched:
        out.setdefault("choices", list(RECORD_BUSY_CHOICES))
        out.setdefault("holder_description", _format_holder_description(raw_claim))
        return out

    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    sanitized_claim, sanitized_notes, any_quoted = _enrich_from_local_storage(
        agent,
        raw_claim,
        now=moment,
    )
    out["claim"] = sanitized_claim
    out["holder_description"] = _format_holder_description(sanitized_claim)
    if sanitized_notes:
        out["notes"] = sanitized_notes
    out["choices"] = list(RECORD_BUSY_CHOICES)
    if any_quoted:
        out["external_text_notice"] = EXTERNAL_TEXT_NOTICE
    return out


__all__ = [
    "RECORD_BUSY_CHOICES",
    "enrich_record_busy_details",
    "enrich_record_busy_via_check",
]
