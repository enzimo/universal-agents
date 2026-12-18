"""Shared read-only SQL queries and §7.7 privacy wire formatters for ``shared_work.check`` (C53, C59, C62).

Kept in ``storage`` (DS) so both ``team_services.shared_work`` (DP3) and host-side
``custom_agents.record_busy_enrichment`` (DP4) share one exact query and privacy formatter
without upward cross-package imports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from custom_messages.wire.encoding import format_timestamp
from storage.change_ledger_schema import CHANGE_REQUESTS_TABLE
from storage.coordination_repository import (
    CHANGE_REQUESTS_TITLE_COLUMN,
    MAX_LIST_ITEMS,
    NOTE_MAX_CHARS,
    find_overlapping_claims,
    find_overlapping_waits,
    list_resource_notes,
    parse_utc,
    person_scope_for_key,
)

DEFAULT_COORDINATION_TITLE = "Running request"
DEFAULT_COORDINATION_REASON = "Working on resource"


def _utc(moment: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""

    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _short_text(value: Any, *, max_len: int, fallback: str = "") -> str:
    """Collapse whitespace and bound text to ``max_len`` characters (ellipsis when truncated)."""

    collapsed = " ".join(str(value or "").split()).strip()
    if not collapsed:
        return fallback
    if len(collapsed) <= max_len:
        return collapsed
    if max_len <= 1:
        return collapsed[:max_len]
    return collapsed[: max_len - 1] + "…"


def coordination_seen_claim_wire(
    overlap: Any,
    *,
    viewer_request_id: str,
    viewer_person_id: str,
    titles: Mapping[str, str],
) -> dict[str, Any]:
    """Build the frozen ``common.$defs.coordination_seen_claim`` dict enforcing §7.7 privacy (C53)."""

    claim = overlap.claim
    reason = _short_text(claim.reason, max_len=500, fallback=DEFAULT_COORDINATION_REASON)
    if viewer_request_id and claim.request_id == viewer_request_id:
        holder: dict[str, Any] = {
            "whose": "this_request",
            "agent": claim.agent_id,
            "reason": reason,
        }
    elif not claim.person_id:
        holder = {
            "whose": "team_maintenance",
            "reason": reason,
        }
    elif viewer_person_id and claim.person_id == viewer_person_id:
        holder = {
            "whose": "same_person",
            "root_task_id": claim.root_task_id,
            "title": _short_text(
                titles.get(claim.request_id, DEFAULT_COORDINATION_TITLE),
                max_len=200,
                fallback=DEFAULT_COORDINATION_TITLE,
            ),
            "reason": reason,
        }
    else:
        holder = {"whose": "another_member"}
    return {
        "claim_id": claim.claim_id,
        "resource": overlap.resource_key,
        "relation": overlap.relation,
        "ends_at": format_timestamp(_utc(parse_utc(claim.ends_at_utc))),
        "holder": holder,
    }


def coordination_seen_note_wire(
    note: Any,
    *,
    viewer_request_id: str,
    viewer_person_id: str,
    titles: Mapping[str, str],
) -> dict[str, Any]:
    """Build the frozen ``common.$defs.coordination_seen_note`` dict enforcing §7.7 privacy (C53)."""

    text = _short_text(note.text, max_len=NOTE_MAX_CHARS, fallback="Note")
    if viewer_request_id and note.request_id == viewer_request_id:
        return {
            "whose": "this_request",
            "note_id": note.note_id,
            "text": text,
            "written_at": format_timestamp(_utc(parse_utc(note.written_at_utc))),
        }
    if not note.person_id:
        return {
            "whose": "team_maintenance",
            "note_id": note.note_id,
            "text": text,
            "written_at": format_timestamp(_utc(parse_utc(note.written_at_utc))),
        }
    if viewer_person_id and note.person_id == viewer_person_id:
        return {
            "whose": "same_person",
            "note_id": note.note_id,
            "root_task_id": note.root_task_id,
            "title": _short_text(
                titles.get(note.request_id, DEFAULT_COORDINATION_TITLE),
                max_len=200,
                fallback=DEFAULT_COORDINATION_TITLE,
            ),
            "text": text,
            "written_at": format_timestamp(_utc(parse_utc(note.written_at_utc))),
        }
    return {"whose": "another_member"}


def request_titles_tx(
    conn: Any,
    dialect: Any,
    *,
    team_id: str,
    request_ids: Sequence[str],
) -> dict[str, str]:
    """Load bounded display titles for ``request_ids`` from ``change_requests`` (C62)."""

    unique_ids = sorted({str(r) for r in request_ids if r})
    if not unique_ids:
        return {}
    p = dialect.bind
    placeholders = ", ".join(p for _ in unique_ids)
    rows = conn.execute(
        f"SELECT request_id, {CHANGE_REQUESTS_TITLE_COLUMN} FROM {CHANGE_REQUESTS_TABLE} "
        f"WHERE team_id = {p} AND request_id IN ({placeholders})",
        (team_id, *unique_ids),
    ).fetchall()
    return {
        str(row[0]): _short_text(row[1], max_len=200, fallback=DEFAULT_COORDINATION_TITLE)
        for row in rows
    }


def collect_check_resources_tx(
    conn: Any,
    dialect: Any,
    *,
    team_id: str,
    resource_keys: Sequence[str],
    viewer_request_id: str,
    viewer_person_id: str,
    now: datetime,
    include_waits: bool = False,
    can_wait_fn: Callable[[str, list[Any], list[Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Shared per-resource ``shared_work.check`` query and entry builder (C59).

    Reads overlapping claims and active notes per key (and overlapping waits when
    ``include_waits=True``), resolves titles strictly for ``same_person`` requests,
    and formats claims/notes through ``coordination_seen_claim_wire`` and
    ``coordination_seen_note_wire``. Callers supply ``can_wait_fn`` when policy
    and wait-loop checks apply (``svc.team``); local host checks pass ``None``
    (``can_wait=False``).
    """

    raw_results: list[tuple[str, list[Any], list[Any], int, list[Any]]] = []
    same_person_req_ids: set[str] = set()
    for key in resource_keys:
        scope = person_scope_for_key(key, viewer_person_id)
        overlaps = find_overlapping_claims(
            conn,
            dialect,
            team_id=team_id,
            resource_key=key,
            person_scope=scope,
            now=now,
        )
        notes, notes_total = list_resource_notes(
            conn,
            dialect,
            team_id=team_id,
            resource_key=key,
            person_scope=scope,
            now=now,
            limit=MAX_LIST_ITEMS,
        )
        waits: list[Any] = (
            find_overlapping_waits(
                conn,
                dialect,
                team_id=team_id,
                resource_key=key,
                person_scope=scope,
                now=now,
            )
            if include_waits
            else []
        )
        for oc in overlaps[:MAX_LIST_ITEMS]:
            if viewer_person_id and oc.claim.person_id == viewer_person_id and oc.claim.request_id != viewer_request_id:
                same_person_req_ids.add(oc.claim.request_id)
        for note in notes:
            if viewer_person_id and note.person_id == viewer_person_id and note.request_id != viewer_request_id:
                same_person_req_ids.add(note.request_id)
        raw_results.append((key, overlaps, notes, notes_total, waits))

    titles = request_titles_tx(
        conn,
        dialect,
        team_id=team_id,
        request_ids=sorted(same_person_req_ids),
    )

    entries: list[dict[str, Any]] = []
    for key, overlaps, notes, notes_total, waits in raw_results:
        can_wait = bool(can_wait_fn(key, overlaps, waits)) if can_wait_fn is not None else False
        entries.append(
            {
                "resource": key,
                "claims": [
                    coordination_seen_claim_wire(
                        oc,
                        viewer_request_id=viewer_request_id,
                        viewer_person_id=viewer_person_id,
                        titles=titles,
                    )
                    for oc in overlaps[:MAX_LIST_ITEMS]
                ],
                "claims_total": len(overlaps),
                "notes": [
                    coordination_seen_note_wire(
                        note,
                        viewer_request_id=viewer_request_id,
                        viewer_person_id=viewer_person_id,
                        titles=titles,
                    )
                    for note in notes[:MAX_LIST_ITEMS]
                ],
                "notes_total": notes_total,
                "can_wait": can_wait,
            }
        )
    return entries


__all__ = [
    "DEFAULT_COORDINATION_REASON",
    "DEFAULT_COORDINATION_TITLE",
    "collect_check_resources_tx",
    "coordination_seen_claim_wire",
    "coordination_seen_note_wire",
    "request_titles_tx",
]
