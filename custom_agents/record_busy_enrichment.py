"""Host-side ``record_busy`` refusal enrichment (§7.4, §7.7, C37, C53, C56), §7.9 ``write_refused``
recording, and Phase D writable-folder claims pre-check (``claims_seen``) for shell and Python.

All privacy filtering reuses ``team_services.wire_helpers.coordination_seen_claim_wire`` and
``coordination_seen_note_wire`` (the exact same formatter ``svc.team`` uses for ``shared_work.check``),
and wire parsing reads the frozen ``shared_work.check.reply`` shape (``resources`` -> ``claims`` with
nested ``holder`` and wire ``whose`` values ``this_request`` / ``same_person`` / ``another_member`` /
``team_maintenance``).
"""

from __future__ import annotations

import logging
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from custom_agents.agent_requests import ask_team
from custom_agents.change_writers import resolve_coordination_root_task_id, verified_work
from custom_agents.shared_work_context import record_coordination_write_refused
from custom_agents.shared_work_keys import file_path_to_resource_key
from custom_agents.shared_work_text import EXTERNAL_TEXT_NOTICE, quote_external_text
from custom_agents.task_authority import resolve_active_root_task_authority
from custom_messages.enums import ChangeRefusal
from custom_tools.runtime_context import active_tool_call, bound_task_id
from storage.backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import CHANGE_REQUESTS_TABLE
from storage.config import StorageSettings
from storage.coordination_repository import (
    CHANGE_REQUESTS_TITLE_COLUMN,
    MAX_LIST_ITEMS,
    coordination_tables_present,
    find_overlapping_claims,
    list_resource_notes,
    person_scope_for_key,
)
from storage.postgres_connection import connect_postgres
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from team_services.wire_helpers import (
    DEFAULT_COORDINATION_TITLE,
    coordination_seen_claim_wire,
    coordination_seen_note_wire,
    short_text,
)

logger = logging.getLogger(__name__)

RECORD_BUSY_CHOICES: tuple[str, ...] = (
    'Wait for the resource with shared_work(action="wait")',
    "Carry on with other work",
    "Ask the person",
)
WRITABLE_FOLDER_CLAIMS_CHOICES: tuple[str, ...] = (
    "Call again with claims_seen=true to run anyway",
    'Wait for the resource with shared_work(action="wait")',
    "Work in another folder",
)
REASON_CLAIMS_IN_WRITABLE_FOLDERS = "claims_in_writable_folders"
_ENRICHED_SENTINEL = "_record_busy_enriched"
_OTHER_MEMBER_NOTE_TEXT = "another team member's request left a note"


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


def _has_local_storage(settings: Any) -> bool:
    if not isinstance(settings, StorageSettings):
        return False
    if settings.backend == STORAGE_BACKEND_SQLITE:
        return bool(settings.sqlite_path)
    if settings.backend == STORAGE_BACKEND_POSTGRES:
        return bool(settings.postgres_dsn)
    return False


def _format_holder_description(claim: Mapping[str, Any]) -> str:
    whose = str(claim.get("whose") or "another_member")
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
    # §7.7: another_member reveals only that another team member's request holds the claim and until when.
    return f"another team member's request{until_part}"


def _sanitize_seen_note(raw_note: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Quote model-written fields on a wire ``coordination_seen_note`` in place; keep ``another_member`` minimal."""

    whose = str(raw_note.get("whose") or "another_member")
    if whose == "another_member":
        # §7.7 / frozen schema: another_member notes carry ONLY whose (+ plain notice, never written_at or text).
        return {"whose": "another_member", "message": _OTHER_MEMBER_NOTE_TEXT}, False

    out: dict[str, Any] = {"whose": whose}
    any_quoted = False
    for keep in ("note_id", "root_task_id", "written_at"):
        if raw_note.get(keep):
            out[keep] = raw_note[keep]
    if raw_note.get("title") is not None:
        if whose == "same_person":
            out["title"] = quote_external_text(raw_note["title"])
            any_quoted = True
        else:
            out["title"] = str(raw_note["title"])
    if raw_note.get("text") is not None:
        if whose in {"same_person", "team_maintenance"}:
            out["text"] = quote_external_text(raw_note["text"])
            any_quoted = True
        else:
            out["text"] = str(raw_note["text"])
    return out, any_quoted


def _sanitize_seen_claim_for_model(seen_claim: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Flatten & quote a wire ``coordination_seen_claim`` (nested ``holder``) for model presentation."""

    raw_holder = seen_claim.get("holder")
    holder: Mapping[str, Any] = raw_holder if isinstance(raw_holder, Mapping) else {}
    whose = str(holder.get("whose") or "another_member")
    out: dict[str, Any] = {
        "claim_id": str(seen_claim.get("claim_id") or ""),
        "resource": str(seen_claim.get("resource") or ""),
        "ends_at": str(seen_claim.get("ends_at") or ""),
        "whose": whose,
    }
    if seen_claim.get("relation"):
        out["relation"] = str(seen_claim["relation"])
    any_quoted = False
    if whose == "same_person":
        if holder.get("root_task_id"):
            out["root_task_id"] = str(holder["root_task_id"])
        if holder.get("title") is not None:
            out["title"] = quote_external_text(holder["title"])
            any_quoted = True
        if holder.get("reason") is not None:
            out["reason"] = quote_external_text(holder["reason"])
            any_quoted = True
    elif whose == "team_maintenance":
        out["title"] = "team maintenance"
        if holder.get("reason") is not None:
            out["reason"] = quote_external_text(holder["reason"])
            any_quoted = True
    elif whose == "this_request":
        if holder.get("agent"):
            out["agent"] = str(holder["agent"])
        if holder.get("reason") is not None:
            out["reason"] = str(holder["reason"])
    out["holder_description"] = _format_holder_description(out)
    return out, any_quoted


def _apply_check_reply(
    base_claim: Mapping[str, Any],
    check_reply: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Merge a frozen-wire ``shared_work.check.reply`` into a slim ``record_busy`` claim block (C53)."""

    resource = str(base_claim.get("resource") or "")
    claim_id = str(base_claim.get("claim_id") or "")
    base_whose = str(base_claim.get("whose") or "another_member")

    sanitized_claim: dict[str, Any] = {
        "claim_id": claim_id,
        "resource": resource,
        "ends_at": str(base_claim.get("ends_at") or ""),
        "whose": base_whose,
    }
    if "notes_total" in base_claim:
        sanitized_claim["notes_total"] = base_claim["notes_total"]

    any_quoted = False
    sanitized_notes: list[dict[str, Any]] = []

    resources_list = check_reply.get("resources")
    if isinstance(resources_list, list):
        matched_entry: Optional[Mapping[str, Any]] = None
        for entry in resources_list:
            if isinstance(entry, Mapping) and str(entry.get("resource") or "") == resource:
                matched_entry = entry
                break
        if matched_entry is not None:
            claims = matched_entry.get("claims")
            if isinstance(claims, list) and claim_id:
                chosen: Optional[Mapping[str, Any]] = None
                for c in claims:
                    if isinstance(c, Mapping) and str(c.get("claim_id") or "") == claim_id:
                        if chosen is None or str(c.get("relation") or "") == "exact":
                            chosen = c
                if chosen is not None:
                    enriched, claim_quoted = _sanitize_seen_claim_for_model(chosen)
                    if "notes_total" in matched_entry:
                        enriched["notes_total"] = matched_entry["notes_total"]
                    elif "notes_total" in base_claim:
                        enriched["notes_total"] = base_claim["notes_total"]
                    sanitized_claim = enriched
                    any_quoted = any_quoted or claim_quoted
            raw_notes = matched_entry.get("notes")
            if isinstance(raw_notes, list):
                for note in raw_notes:
                    if isinstance(note, Mapping):
                        s_note, note_quoted = _sanitize_seen_note(note)
                        sanitized_notes.append(s_note)
                        any_quoted = any_quoted or note_quoted

    return sanitized_claim, sanitized_notes, any_quoted


def _local_check_reply(
    agent: Any,
    resources: Sequence[str],
    *,
    now: datetime,
) -> Optional[dict[str, Any]]:
    """Build a wire-identical ``shared_work.check.reply`` from local coordination storage using the single
    shared privacy formatters in ``team_services.wire_helpers`` (C53)."""

    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    cleaned_resources = [str(r).strip() for r in resources if str(r or "").strip()]
    if not _has_local_storage(settings) or not team_id or not cleaned_resources:
        return None
    assert isinstance(settings, StorageSettings)
    work = verified_work(agent)
    viewer_request_id = work.coordination_id
    viewer_person_id = work.person_id
    dialect = _dialect_for(settings)
    p = dialect.bind

    try:
        with _connect(settings) as conn:
            if not coordination_tables_present(conn, dialect):
                return None
            overlaps_by_res: dict[str, list[Any]] = {}
            notes_by_res: dict[str, tuple[list[Any], int]] = {}
            title_req_ids: set[str] = set()
            for res_key in cleaned_resources:
                scope = person_scope_for_key(res_key, viewer_person_id)
                overlaps = find_overlapping_claims(
                    conn,
                    dialect,
                    team_id=team_id,
                    resource_key=res_key,
                    person_scope=scope,
                    now=now,
                )
                overlaps_by_res[res_key] = overlaps
                for ov in overlaps[:MAX_LIST_ITEMS]:
                    if ov.claim.request_id:
                        title_req_ids.add(ov.claim.request_id)
                notes, notes_total = list_resource_notes(
                    conn,
                    dialect,
                    team_id=team_id,
                    resource_key=res_key,
                    person_scope=scope,
                    now=now,
                    limit=MAX_LIST_ITEMS,
                )
                notes_by_res[res_key] = (notes, notes_total)
                for n in notes:
                    if n.request_id:
                        title_req_ids.add(n.request_id)

            titles: dict[str, str] = {}
            if title_req_ids:
                unique_ids = sorted(title_req_ids)
                placeholders = ", ".join(p for _ in unique_ids)
                rows = conn.execute(
                    f"SELECT request_id, {CHANGE_REQUESTS_TITLE_COLUMN} FROM {CHANGE_REQUESTS_TABLE} "
                    f"WHERE team_id = {p} AND request_id IN ({placeholders})",
                    (team_id, *unique_ids),
                ).fetchall()
                for row in rows:
                    titles[str(row[0])] = short_text(
                        row[1], max_len=200, fallback=DEFAULT_COORDINATION_TITLE
                    )

            resource_entries: list[dict[str, Any]] = []
            for res_key in cleaned_resources:
                overlaps = overlaps_by_res[res_key]
                notes, notes_total = notes_by_res[res_key]
                resource_entries.append(
                    {
                        "resource": res_key,
                        "claims": [
                            coordination_seen_claim_wire(
                                ov,
                                viewer_request_id=viewer_request_id,
                                viewer_person_id=viewer_person_id,
                                titles=titles,
                            )
                            for ov in overlaps[:MAX_LIST_ITEMS]
                        ],
                        "claims_total": len(overlaps),
                        "notes": [
                            coordination_seen_note_wire(
                                n,
                                viewer_request_id=viewer_request_id,
                                viewer_person_id=viewer_person_id,
                                titles=titles,
                            )
                            for n in notes[:MAX_LIST_ITEMS]
                        ],
                        "notes_total": notes_total,
                        "can_wait": True,
                    }
                )
            return {"outcome": "ok", "resources": resource_entries}
    except Exception as exc:  # noqa: BLE001
        if "no such table" not in str(exc).lower() and "does not exist" not in str(exc).lower():
            logger.warning(
                "Could not read local coordination tables for shared_work check. "
                "event=record_busy_local_enrichment_failed team_id=%s resources=%s error=%s",
                team_id,
                ",".join(cleaned_resources[:4]),
                exc,
            )
        return None


def _sync_check_reply(
    agent: Any,
    resources: Sequence[str],
    *,
    now: datetime,
    task_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Read ``shared_work.check`` via local storage, or via ``svc.team`` on remote workers."""

    local = _local_check_reply(agent, resources, now=now)
    if local is not None:
        return local
    cleaned = [str(r).strip() for r in resources if str(r or "").strip()][:MAX_LIST_ITEMS]
    if not cleaned or agent is None:
        return None
    has_team_transport = (
        getattr(agent, "_protocol1_work_bridge", None) is not None
        or getattr(agent, "_team_client", None) is not None
    )
    runtime_loop = getattr(agent, "_runtime_loop", None)
    if not has_team_transport or runtime_loop is None or not runtime_loop.is_running():
        return None
    active_tid = _active_task_id(agent, task_id)
    if not active_tid:
        return None
    try:
        token = resolve_active_root_task_authority(agent)
    except Exception:  # noqa: BLE001
        return None
    if token is None:
        return None
    from custom_tools.providers._runtime import _run_agent_coroutine

    try:
        reply = _run_agent_coroutine(
            agent,
            ask_team(agent, "shared_work.check", {"task_id": active_tid, "resources": cleaned}, authority=token),
            timeout=5.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Remote shared_work.check lookup failed during sync tool check. "
            "event=record_busy_sync_check_failed task_id=%s resources=%s error=%s",
            active_tid,
            ",".join(cleaned[:4]),
            exc,
        )
        return None
    if isinstance(reply, Mapping) and reply.get("outcome") == "ok":
        return dict(reply)
    logger.warning(
        "Remote shared_work.check returned non-ok outcome during sync tool check. "
        "event=record_busy_check_enrichment_non_ok task_id=%s resource=%s outcome=%s",
        active_tid,
        cleaned[0],
        reply.get("outcome") if isinstance(reply, Mapping) else type(reply).__name__,
    )
    return None


async def enrich_record_busy_via_check(
    agent: Any,
    reply_or_details: Mapping[str, Any],
    *,
    task_id: Optional[str] = None,
    authority: Any = None,
) -> dict[str, Any]:
    """Host-side ``shared_work.check`` enrichment for async wire ``record_busy`` replies (§7.4, C53)."""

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
            else:
                logger.warning(
                    "Host shared_work.check returned non-ok outcome during record_busy enrichment. "
                    "event=record_busy_check_enrichment_non_ok task_id=%s resource=%s outcome=%s",
                    active_tid,
                    resource,
                    candidate.get("outcome") if isinstance(candidate, Mapping) else type(candidate).__name__,
                )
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
        sanitized_claim = dict(raw_claim)
        sanitized_notes = []
        any_quoted = False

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
    check_reply = (
        _sync_check_reply(agent, [resource], now=moment, task_id=active_tid)
        if (agent is not None and resource)
        else None
    )
    if check_reply is not None:
        sanitized_claim, sanitized_notes, any_quoted = _apply_check_reply(raw_claim, check_reply)
    else:
        sanitized_claim = dict(raw_claim)
        sanitized_notes = []
        any_quoted = False

    out["claim"] = sanitized_claim
    out["holder_description"] = _format_holder_description(sanitized_claim)
    if sanitized_notes:
        out["notes"] = sanitized_notes
    out["choices"] = list(RECORD_BUSY_CHOICES)
    if any_quoted:
        out["external_text_notice"] = EXTERNAL_TEXT_NOTICE
    return out


def refusal_details(
    agent: Any,
    reason: Any,
    details: Mapping[str, Any],
    *,
    task_id: Optional[str] = None,
) -> dict[str, Any]:
    """Single shared refusal-details helper for all covered write tools (C56).

    Enriches and records ``write_refused`` when ``reason`` is ``ChangeRefusal.RECORD_BUSY``;
    otherwise returns a plain copy of ``details`` untouched.
    """

    is_busy = (
        reason is ChangeRefusal.RECORD_BUSY
        or str(getattr(reason, "value", reason) or "") == ChangeRefusal.RECORD_BUSY.value
    )
    if not is_busy:
        return dict(details)
    return enrich_record_busy_details(agent, details, task_id=task_id)


# -- Phase D: writable-folder claims pre-check for shell & python_env ------------------------


def _writable_folder_keys_for_command(
    agent: Any,
    scope: Any,
    *,
    tool_id: str,
    unconfined: bool,
    data_folders: tuple[Any, ...],
) -> list[str]:
    """Derive canonical ``file:<folder>/`` keys for folders this command may write."""

    from custom_agents.code_access import CodeAccessRefused, code_access

    writable_paths: list[Path] = []
    if unconfined:
        writable_paths.extend(Path(r) for r in getattr(scope, "roots", ()))
        for df in data_folders:
            if getattr(df, "writable", False):
                writable_paths.append(Path(df.path))
    else:
        try:
            planned = code_access(
                agent,
                scope,
                tool_id=tool_id,
                unconfined=False,
                data_folders=data_folders,
            )
            writable_paths.extend(planned.read_write)
        except CodeAccessRefused:
            return []
        except Exception:  # noqa: BLE001
            logger.debug("Could not plan writable folders for Phase D claim check.", exc_info=True)
            return []

    keys: list[str] = []
    seen: set[str] = set()
    for folder_path in writable_paths:
        try:
            key = file_path_to_resource_key(folder_path, agent=agent, is_folder=True)
        except Exception:  # noqa: BLE001
            continue
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def check_writable_folder_claims(
    agent: Any,
    scope: Any,
    *,
    tool_id: str,
    unconfined: bool = False,
    data_folders: tuple[Any, ...] = (),
    now: Optional[datetime] = None,
) -> Optional[dict[str, Any]]:
    """Phase D: Hold a shell/Python command once if another request claims anything in its writable folders.

    Returns ``None`` when no other request holds an overlapping live claim (or when running
    without an agent in embedded mode), so ordinary commands run with zero extra step.
    """

    if agent is None:
        return None
    folder_keys = _writable_folder_keys_for_command(
        agent,
        scope,
        tool_id=tool_id,
        unconfined=unconfined,
        data_folders=data_folders,
    )
    if not folder_keys:
        return None
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    check_reply = _sync_check_reply(agent, folder_keys, now=moment)
    if check_reply is None:
        return None

    other_claims: list[dict[str, Any]] = []
    seen_claim_ids: set[str] = set()
    notes_out: list[dict[str, Any]] = []
    seen_note_keys: set[tuple[str, str]] = set()
    claimed_child_resources: list[str] = []
    folder_key_set = set(folder_keys)
    any_quoted = False

    def _collect_notes(resource_label: str, raw_notes: Any) -> None:
        nonlocal any_quoted
        for raw_note in raw_notes or ():
            if not isinstance(raw_note, Mapping):
                continue
            s_note, n_quoted = _sanitize_seen_note(raw_note)
            note_id = str(s_note.get("note_id") or "")
            note_dedupe = (resource_label, note_id)
            if note_id and note_dedupe in seen_note_keys:
                continue
            if note_id:
                seen_note_keys.add(note_dedupe)
            s_note["resource"] = resource_label
            notes_out.append(s_note)
            any_quoted = any_quoted or n_quoted

    for entry in check_reply.get("resources") or ():
        if not isinstance(entry, Mapping):
            continue
        folder_resource = str(entry.get("resource") or "")
        entry_has_other_claim = False
        for seen_claim in entry.get("claims") or ():
            if not isinstance(seen_claim, Mapping):
                continue
            raw_holder = seen_claim.get("holder")
            holder: Mapping[str, Any] = raw_holder if isinstance(raw_holder, Mapping) else {}
            if str(holder.get("whose") or "") == "this_request":
                continue
            entry_has_other_claim = True
            cid = str(seen_claim.get("claim_id") or "")
            if cid and cid in seen_claim_ids:
                continue
            if cid:
                seen_claim_ids.add(cid)
            flattened, c_quoted = _sanitize_seen_claim_for_model(seen_claim)
            flattened["writable_folder"] = folder_resource
            other_claims.append(flattened)
            any_quoted = any_quoted or c_quoted
            child_res = str(seen_claim.get("resource") or "")
            if child_res and child_res not in folder_key_set and child_res not in claimed_child_resources:
                claimed_child_resources.append(child_res)
        if entry_has_other_claim:
            _collect_notes(folder_resource, entry.get("notes"))

    if not other_claims:
        return None

    # Also fetch notes attached directly to claimed files/subfolders under the writable folders (§9 Phase D).
    if claimed_child_resources:
        child_check = _sync_check_reply(agent, claimed_child_resources[:MAX_LIST_ITEMS], now=moment)
        if isinstance(child_check, Mapping):
            for child_entry in child_check.get("resources") or ():
                if isinstance(child_entry, Mapping):
                    _collect_notes(str(child_entry.get("resource") or ""), child_entry.get("notes"))

    payload: dict[str, Any] = {
        "error": (
            "Another request holds live claims inside folders this command may write. "
            "Review the claims below and either call again with claims_seen=true to run anyway, "
            'wait with shared_work(action="wait"), or work in another folder.'
        ),
        "reason_code": REASON_CLAIMS_IN_WRITABLE_FOLDERS,
        "claims": other_claims,
        "choices": list(WRITABLE_FOLDER_CLAIMS_CHOICES),
    }
    if notes_out:
        payload["notes"] = notes_out
    if any_quoted:
        payload["external_text_notice"] = EXTERNAL_TEXT_NOTICE
    return {
        "status": "error",
        "reason_code": REASON_CLAIMS_IN_WRITABLE_FOLDERS,
        "claims": other_claims,
        **({"notes": notes_out} if notes_out else {}),
        **({"external_text_notice": EXTERNAL_TEXT_NOTICE} if any_quoted else {}),
        "choices": list(WRITABLE_FOLDER_CLAIMS_CHOICES),
        "content": [{"text": json.dumps(payload)}],
    }


__all__ = [
    "REASON_CLAIMS_IN_WRITABLE_FOLDERS",
    "RECORD_BUSY_CHOICES",
    "WRITABLE_FOLDER_CLAIMS_CHOICES",
    "check_writable_folder_claims",
    "enrich_record_busy_details",
    "enrich_record_busy_via_check",
    "refusal_details",
]
