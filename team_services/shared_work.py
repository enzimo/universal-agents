"""Team-services shared-work coordination operations on ``svc.team`` (Phase 4 Step 8, A2).

Implements the protocol 1 ``shared_work.*`` family against ``storage.coordination_repository``:
- CP4 (read operations): ``shared_work.count``, ``shared_work.list``, ``shared_work.check``,
  with strict sender/session/authority/custody verification via the shared
  ``team_services.people.resolve_root_task_caller`` (C25), resource-key validation,
  per-resource privacy and access enforcement (Revision 5, §7.3 & §7.7), derived request
  states (C04, keeping ``change_requests.state`` strictly ``open|stopped|ended``), and
  exact wait-graph loop detection for ``can_wait``.
- CP5 (mutating operations): ``shared_work.claim``, ``shared_work.extend``,
  ``shared_work.release``, and ``shared_work.note``, using ``CommandOnce`` (C05) for
  idempotent retries, ``SensitiveContentRules`` for model-written reasons/notes,
  15+10+10=35m claim timers, Revision 5 waiter-place protection, one-hold-at-a-time,
  2026-11-06 own-wait exemption on ``claim``, all-or-none multi-resource claims, and
  per-request per-key note caps (3).
- CP6 adds ``shared_work.wait``, the FIFO claim granter, durable ``wait.ended`` delivery,
  startup reconciliation, and the earliest-deadline wake loop on the same module.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from datetime import datetime, timezone
import json
import logging
from typing import Any, Callable, Mapping, Optional, Sequence, cast

from access_control.decisions import AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal
from ua_kernel.agent_constants import AGENT_ROLE_WORKER
from access_control.folders import (
    FolderIdError,
    is_person_folder,
    normalize_folder_id,
    person_folder_id,
)
from access_control.ownership import (
    PRIVATE_READ,
    PRIVATE_UPDATE,
    RESOURCE_OBJECTIVE,
    RESOURCE_SCHEDULE,
    private_access,
)
from access_control.people_directory import PeopleDirectory
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ClassificationSource,
    OperationResolutionV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.sizes import REPLY_BODY_MAX_BYTES, encoded_size
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from id_generation import new_id
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from storage.change_ledger_schema import CHANGE_REQUESTS_TABLE, RequestState
from storage.coordination_repository import (
    CHANGE_REQUESTS_KIND_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
    CHANGE_REQUESTS_TITLE_COLUMN,
    CLAIM_EXTENSION_DURATION,
    CLAIM_INITIAL_DURATION,
    CLAIM_MAX_EXTENSIONS,
    MAX_LIST_ITEMS,
    MAX_RESOURCES_PER_CALL,
    NOTE_MAX_CHARS,
    NOTE_MAX_PER_KEY_PER_REQUEST,
    PENDING_WAIT_ENDS_TABLE,
    RESOURCE_NOTES_TABLE,
    WAIT_MAX_DURATION,
    WORK_CLAIMS_TABLE,
    WORK_CLAIM_RESOURCES_TABLE,
    WORK_WAITS_TABLE,
    ClaimRecord,
    ClaimState,
    CoordinationRepository,
    NoteState,
    OverlappingClaim,
    RequestKind,
    ResourceNoteRecord,
    WaitState,
    WorkWaitRecord,
    cancel_task_waits_tx,
    claim_record_from_row as _row_to_claim,
    count_person_work,
    end_request_coordination_tx,
    find_overlapping_claims,
    find_overlapping_waits,
    format_storage_utc,
    grant_eligible_waits_tx,
    insert_claim_tx,
    insert_wait_tx,
    is_file_key,
    is_person_space_key,
    list_pending_wait_ends,
    list_resource_notes,
    lock_team_coordination,
    note_record_from_row as _row_to_note,
    on_record_removed,
    parse_utc,
    person_scope_for_key,
    record_exists_readonly,
    resources_overlap,
    safe_validate_resource_key,
    wait_record_from_row as _row_to_wait,
)
from storage.operation_outcomes import OutcomeKeyTaken
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.team_custody_fsm import STATE_CLAIMED, STATE_HANDED_BACK, STATE_QUEUED
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord
from storage.coordination_check_queries import (
    DEFAULT_COORDINATION_REASON as _FALLBACK_REASON,
    DEFAULT_COORDINATION_TITLE as _FALLBACK_TITLE,
    collect_check_resources_tx as _collect_check_resources_tx,
    coordination_seen_claim_wire as _seen_claim_wire,
    coordination_seen_note_wire as _seen_note_wire,
    request_titles_tx as _request_titles_tx,
)
from storage.command_outcomes import AnswerUnknown, CommandOnce
from team_services.people import RootTaskCaller, resolve_root_task_caller
from storage.protocol1_durable_types import OperationFamily
from storage.task_activity_types import TaskActivityReaderHandle
from storage.task_activity_types import RootTree, custody_progress_state
from team_services.wire_helpers import (
    coordination_claim_wire as _claim_wire,
    coordination_wait_target_wire as _wait_target_wire,
)
from custom_messages.wire_helpers import message_reply as _message_reply
from custom_messages.wire_text import short_text, utc as _utc

_LOGGER = logging.getLogger(__name__)

SHARED_WORK_READ_KINDS: tuple[str, ...] = (
    "shared_work.count",
    "shared_work.list",
    "shared_work.check",
)
SHARED_WORK_WRITE_KINDS: tuple[str, ...] = (
    "shared_work.claim",
    "shared_work.extend",
    "shared_work.release",
    "shared_work.note",
    "shared_work.wait",
)
SHARED_WORK_KINDS: tuple[str, ...] = SHARED_WORK_READ_KINDS + SHARED_WORK_WRITE_KINDS
SIDE_BY_SIDE_KINDS: frozenset[str] = frozenset(SHARED_WORK_KINDS)

_VALID_REQUEST_KINDS = frozenset(k.value for k in RequestKind)
_RUNTIME_ERROR_TEXT = "Shared-work coordination request failed; try again in a moment."
_OUTCOME_NOT_STORED_TEXT = "The shared-work change could not be recorded; try again in a moment."
_WAIT_ENDED_KIND = "wait.ended"

_COUNT_REPLY = body_model("shared_work.count.reply")[0]
_LIST_REPLY = body_model("shared_work.list.reply")[0]
_CHECK_REPLY = body_model("shared_work.check.reply")[0]
_CLAIM_REPLY = body_model("shared_work.claim.reply")[0]
_EXTEND_REPLY = body_model("shared_work.extend.reply")[0]
_RELEASE_REPLY = body_model("shared_work.release.reply")[0]
_NOTE_REPLY = body_model("shared_work.note.reply")[0]
_WAIT_REPLY = body_model("shared_work.wait.reply")[0]
_WAIT_ENDED_BODY = body_model("wait.ended")[0]

_REPLY_ADAPTERS: dict[str, Any] = {
    "shared_work.count": _COUNT_REPLY,
    "shared_work.list": _LIST_REPLY,
    "shared_work.check": _CHECK_REPLY,
    "shared_work.claim": _CLAIM_REPLY,
    "shared_work.extend": _EXTEND_REPLY,
    "shared_work.release": _RELEASE_REPLY,
    "shared_work.note": _NOTE_REPLY,
    "shared_work.wait": _WAIT_REPLY,
}


class _CommandRefusal(Exception):
    """Internal typed refusal raised inside ``CommandOnce.run`` so the refusal is stored atomically."""

    def __init__(self, reply: dict[str, Any]) -> None:
        super().__init__(str(reply.get("message") or reply.get("outcome") or "refused"))
        self.reply = reply


def _validate_reply(adapter: Any, payload: dict[str, Any]) -> dict[str, Any]:
    validated = adapter.validate_python(payload)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


def _trim_coordination_reply_to_budget(
    reply: dict[str, Any],
    *,
    max_bytes: int = REPLY_BODY_MAX_BYTES,
    offset: int = 0,
) -> dict[str, Any]:
    """Fit a coordination reply within ``max_bytes`` per contracts/messages/v1/README.md (F15).

    Omits oldest notes first, then claims ending soonest first, without ever dropping a
    requested resource or changing any ``*_total`` count. As a last resort for huge
    ``shared_work.list`` pages, drops trailing ``requests`` entries and updates ``next_offset``.
    """

    if encoded_size(reply) <= max_bytes:
        return reply

    # 1. Omit oldest notes first (notes are newest-first, so tail element is oldest).
    note_containers: list[list[dict[str, Any]]] = []
    for key in ("requests", "resources", "notes"):
        raw = reply.get(key)
        if not isinstance(raw, list):
            continue
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("notes"), list):
                note_containers.append(item["notes"])

    while encoded_size(reply) > max_bytes:
        best_idx = -1
        best_ts = "\uffff"
        for idx, notes_list in enumerate(note_containers):
            if not notes_list:
                continue
            tail = notes_list[-1]
            ts = str(tail.get("written_at") or "") if isinstance(tail, dict) else ""
            if best_idx < 0 or ts < best_ts:
                best_idx = idx
                best_ts = ts
        if best_idx < 0:
            break
        note_containers[best_idx].pop()

    if encoded_size(reply) <= max_bytes:
        return reply

    # 2. Omit claims ending soonest first.
    claim_containers: list[list[dict[str, Any]]] = []
    this_req = reply.get("this_request")
    if isinstance(this_req, dict) and isinstance(this_req.get("claims"), list):
        claim_containers.append(this_req["claims"])
    for key in ("requests", "resources", "conflicts"):
        raw = reply.get(key)
        if not isinstance(raw, list):
            continue
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("claims"), list):
                claim_containers.append(item["claims"])

    while encoded_size(reply) > max_bytes:
        best_c_idx = -1
        best_item_idx = -1
        best_ends = "\uffff"
        for c_idx, claims_list in enumerate(claim_containers):
            for i_idx, claim_item in enumerate(claims_list):
                ends = str(claim_item.get("ends_at") or "") if isinstance(claim_item, dict) else ""
                if best_c_idx < 0 or ends < best_ends:
                    best_c_idx = c_idx
                    best_item_idx = i_idx
                    best_ends = ends
        if best_c_idx < 0:
            break
        claim_containers[best_c_idx].pop(best_item_idx)

    if encoded_size(reply) <= max_bytes:
        return reply

    # 3. Last resort for shared_work.list: shorten the requests page and set next_offset.
    req_list = reply.get("requests")
    if isinstance(req_list, list):
        while len(req_list) > 0 and encoded_size(reply) > max_bytes:
            req_list.pop()
            total = int(reply.get("total") or 0)
            if offset + len(req_list) < total:
                reply["next_offset"] = offset + len(req_list)
    return reply


def _wire_ts(raw: datetime | str) -> str:
    return format_timestamp(parse_utc(raw))


def _clean_title(raw: Any) -> str:
    text = " ".join(str(raw or "").split()).strip()[:200]
    return text or _FALLBACK_TITLE


def _clean_reason(raw: Any) -> str:
    return short_text(raw, max_len=500, fallback=_FALLBACK_REASON)


def _table_exists(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
    if dialect is POSTGRES:
        row = conn.execute("SELECT to_regclass(%s)", (table_name,)).fetchone()
        return row is not None and row[0] is not None
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _note_wire(note: ResourceNoteRecord) -> dict[str, Any]:
    return {
        "note_id": note.note_id,
        "resource": note.resource_key,
        "text": short_text(note.text, max_len=NOTE_MAX_CHARS, fallback="Note"),
        "written_at": _wire_ts(note.written_at_utc),
    }


def detect_wait_loop(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    waiting_request_id: str,
    blockers: set[str],
    now: datetime,
) -> tuple[bool, list[str]]:
    """Return ``(would_loop, holding_resources_newest_first)`` for adding waits from ``waiting_request_id`` to ``blockers``.

    Revision 5 wait graph:
    - Request ``A`` waits on request ``B`` when ``A`` has an active ``target_type='request'`` wait on ``B``.
    - Request ``A`` waits on request ``B`` when ``A`` has an active ``target_type='resource'`` wait on
      ``(key, scope)`` and ``B != A`` holds a live overlapping claim OR holds an earlier active wait
      (``B.seq < A.seq``) on an overlapping ``(key, scope)``.
    """

    if not waiting_request_id or not blockers:
        return False, []
    if waiting_request_id in blockers:
        return True, []

    p = dialect.bind
    now_iso = format_storage_utc(now)

    active_waits_rows = conn.execute(
        f"""
        SELECT team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id,
               target_type, resource_key, person_scope, target_root_task_id, target_request_id,
               reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc
        FROM {WORK_WAITS_TABLE}
        WHERE team_id = {p} AND state = {p} AND ends_by_utc > {p}
        ORDER BY seq ASC
        """,
        (team_id, WaitState.WAITING.value, now_iso),
    ).fetchall()
    active_waits = [_row_to_wait(r) for r in active_waits_rows]

    active_claim_res_rows = conn.execute(
        f"""
        SELECT r.resource_key, r.person_scope, r.request_id, c.created_at_utc, r.claim_id
        FROM {WORK_CLAIM_RESOURCES_TABLE} r
        JOIN {WORK_CLAIMS_TABLE} c
          ON c.team_id = r.team_id AND c.claim_id = r.claim_id
        WHERE r.team_id = {p} AND r.state = {p} AND c.state = {p} AND c.ends_at_utc > {p}
        ORDER BY c.created_at_utc DESC, r.claim_id DESC
        """,
        (team_id, ClaimState.ACTIVE.value, ClaimState.ACTIVE.value, now_iso),
    ).fetchall()
    claim_entries: list[tuple[str, str, str]] = [
        (str(r[0]), str(r[1] or ""), str(r[2])) for r in active_claim_res_rows
    ]

    adj: dict[str, set[str]] = {}
    resource_waits_by_scope: dict[str, list[WorkWaitRecord]] = {}
    for w in active_waits:
        if w.target_type == "request":
            if w.target_request_id and w.target_request_id != w.request_id:
                adj.setdefault(w.request_id, set()).add(w.target_request_id)
        else:
            resource_waits_by_scope.setdefault(w.person_scope, []).append(w)

    for scope, scope_waits in resource_waits_by_scope.items():
        scope_claims = [(rk, req) for rk, sc, req in claim_entries if sc == scope]
        for idx, w in enumerate(scope_waits):
            targets = adj.setdefault(w.request_id, set())
            for rk, holder_req in scope_claims:
                if holder_req != w.request_id and resources_overlap(w.resource_key, rk):
                    targets.add(holder_req)
            for earlier in scope_waits[:idx]:
                if earlier.request_id != w.request_id and resources_overlap(w.resource_key, earlier.resource_key):
                    targets.add(earlier.request_id)

    visited: set[str] = set()
    queue: deque[str] = deque(blockers)
    while queue:
        node = queue.popleft()
        if node == waiting_request_id:
            holding: list[str] = []
            seen_keys: set[str] = set()
            own_claims = [(rk, sc) for rk, sc, req in claim_entries if req == waiting_request_id]
            for rk, sc in own_claims:
                if rk in seen_keys:
                    continue
                for w in resource_waits_by_scope.get(sc, ()):
                    if w.request_id in visited and resources_overlap(w.resource_key, rk):
                        holding.append(rk)
                        seen_keys.add(rk)
                        break
            return True, holding
        if node in visited:
            continue
        visited.add(node)
        for nxt in adj.get(node, ()):
            if nxt not in visited:
                queue.append(nxt)
    return False, []


class SharedWorkOperations:
    """Answers ``shared_work.*`` requests at ``svc.team`` for one team."""

    def __init__(
        self,
        repository: CoordinationRepository,
        people: PeopleDirectory,
        custody: TeamCustodyRepository,
        *,
        access_service: Optional[AccessService] = None,
        access_service_fn: Optional[Callable[[], Optional[AccessService]]] = None,
        activity: Optional[TaskActivityReaderHandle] = None,
        sensitive_content: Optional[SensitiveContentRules] = None,
        outbox_fn: Optional[Callable[[], Optional[Protocol1DurableOutbox]]] = None,
        installation_fn: Optional[Callable[[], Optional[str]]] = None,
        on_claim_ended: Optional[Callable[..., None]] = None,
        poll_interval_seconds: float = 5.0,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._repository = repository
        self._people = people
        self._team_id = people.team_id
        self._custody = custody
        self._access_service = access_service
        self._access_service_fn = access_service_fn
        self._activity = activity
        self._sensitive_content = sensitive_content or SensitiveContentRules()
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._on_claim_ended = on_claim_ended
        self._poll_interval_seconds = max(0.1, float(poll_interval_seconds))
        self._clock = clock
        self._logger = logger
        self._wake_event: Optional[asyncio.Event] = None
        self._wake_loop: Optional[asyncio.AbstractEventLoop] = None
        # C33: ensure this team's lock row exists before any first claim/wait can race empty-team_id deletes.
        self._repository.ensure_team_coordination_lock_row(self._team_id)

    def _resolve_access_service(self) -> Optional[AccessService]:
        if self._access_service is not None:
            return self._access_service
        if self._access_service_fn is not None:
            return self._access_service_fn()
        return None

    def _signal_wake(self) -> None:
        wake = self._wake_event
        loop = self._wake_loop
        if wake is None:
            return
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)
                return
        wake.set()

    def family(self) -> OperationFamily:
        """Handlers at ``svc.team``, startup reconciliation, wake loop, and periodic upkeep."""

        return OperationFamily(
            handlers={kind: self.handle for kind in SHARED_WORK_KINDS},
            side_by_side=SIDE_BY_SIDE_KINDS,
            upkeep=self.maintain,
            prepare=self.prepare,
            run=self.run,
        )

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        reply = await asyncio.to_thread(self.answer, verified)
        if verified.frame.kind in ("shared_work.release", "shared_work.claim", "shared_work.extend", "shared_work.wait"):
            self._signal_wake()
        if verified.frame.kind == "shared_work.release" and reply.get("outcome") == "ok":
            with contextlib.suppress(Exception):
                await self.flush_pending_wait_ends()
        return reply

    async def purge_outcomes(self) -> None:
        """Delete expired stored replies from ``operation_outcomes``."""

        purged = await asyncio.to_thread(self._repository.purge_command_outcomes, _utc(self._clock()))
        if purged:
            self._logger.info("Deleted old shared-work stored replies. event=team_shared_work_outcomes_purged count=%s", purged)

    async def prepare(self) -> None:
        """Startup reconciliation before serving ``svc.team``: sweep due timers, grant eligible waits, flush outbox."""

        try:
            await self.reconcile_and_flush(reconcile_on_startup=True)
        except Exception:
            self._logger.warning(
                "Startup shared-work reconciliation failed; background scanner will retry. "
                "event=team_shared_work_prepare_failed team=%s",
                self._team_id,
                exc_info=True,
            )

    async def maintain(self) -> None:
        """Periodic upkeep: sweep due timers/outbox and purge expired stored command outcomes."""

        await self.reconcile_and_flush(reconcile_on_startup=False)
        await self.purge_outcomes()

    async def run(self, stop: asyncio.Event) -> None:
        """Earliest-deadline wake loop for expiring claims/waits and flushing ``wait.ended`` until ``stop``."""

        wake = asyncio.Event()
        self._wake_event = wake
        self._wake_loop = asyncio.get_running_loop()
        try:
            while not stop.is_set():
                wake.clear()
                had_error = False
                made_progress = False
                try:
                    stats = await self.reconcile_and_flush(reconcile_on_startup=False)
                    made_progress = sum(stats.values()) > 0
                except asyncio.CancelledError:
                    raise
                except Exception:
                    had_error = True
                    self._logger.warning(
                        "Shared-work timer scanner pass failed; backing off before retry. "
                        "event=team_shared_work_scanner_failed team=%s backoff_seconds=%.2f",
                        self._team_id,
                        self._poll_interval_seconds,
                        exc_info=True,
                    )
                if wake.is_set() or stop.is_set():
                    continue
                timeout_seconds = (
                    self._poll_interval_seconds
                    if had_error
                    else await asyncio.to_thread(self._next_sleep_seconds, made_progress)
                )
                stop_wait = asyncio.create_task(stop.wait())
                wake_wait = asyncio.create_task(wake.wait())
                try:
                    done, pending = await asyncio.wait(
                        (stop_wait, wake_wait),
                        timeout=timeout_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                    _ = done
                except asyncio.CancelledError:
                    stop_wait.cancel()
                    wake_wait.cancel()
                    raise
        finally:
            self._wake_event = None
            self._wake_loop = None

    def answer(self, verified: VerifiedFrame) -> dict[str, Any]:
        from pydantic import MISSING

        from custom_messages.wire.frame import wire_optional
        from custom_messages.wire.models import (
            SharedWorkCheckBody,
            SharedWorkClaimBody,
            SharedWorkExtendBody,
            SharedWorkListBody,
            SharedWorkNoteBody,
            SharedWorkReleaseBody,
            SharedWorkWaitBody,
            WireModel,
        )

        kind = verified.frame.kind
        typed_body = verified.require_body(WireModel)
        try:
            check = resolve_root_task_caller(
                verified,
                task_id=str(wire_optional(getattr(typed_body, "task_id", MISSING), "") or ""),
                people=self._people,
                custody=self._custody,
                logger=self._logger,
                allow_inactive_person=(kind == "shared_work.release"),
                allow_terminal_last_holder=(kind == "shared_work.release"),
            )
            if check.caller is None:
                refusal = self._validated_error_reply(kind, _message_reply("not_allowed", check.reason))
                if kind in SHARED_WORK_WRITE_KINDS and check.person_id:
                    once = self._once_for_actor(verified, actor_id=check.person_id, kind=kind)
                    stored = once.stored_reply()
                    return stored if stored is not None else once.final(refusal)
                return refusal
            caller = check.caller
            if kind == "shared_work.count":
                return self._handle_count(caller)
            if kind == "shared_work.list":
                return self._handle_list(caller, verified.require_body(SharedWorkListBody))
            if kind == "shared_work.check":
                return self._handle_check(caller, verified.require_body(SharedWorkCheckBody))
            if kind == "shared_work.claim":
                return self._handle_claim(verified, caller, verified.require_body(SharedWorkClaimBody))
            if kind == "shared_work.extend":
                return self._handle_extend(verified, caller, verified.require_body(SharedWorkExtendBody))
            if kind == "shared_work.release":
                return self._handle_release(verified, caller, verified.require_body(SharedWorkReleaseBody))
            if kind == "shared_work.note":
                return self._handle_note(verified, caller, verified.require_body(SharedWorkNoteBody))
            if kind == "shared_work.wait":
                return self._handle_wait(verified, caller, verified.require_body(SharedWorkWaitBody))
            return self._validated_error_reply(kind, _message_reply("runtime_error", f"Unsupported operation {kind!r}."))
        except (FrameRefused, AnswerUnknown):
            raise
        except Exception:  # noqa: BLE001 - every unhandled error becomes a typed runtime_error reply
            self._logger.warning(
                "Unhandled error answering shared_work request. event=team_shared_work_error team=%s kind=%s",
                self._team_id,
                kind,
                exc_info=True,
            )
            return self._validated_error_reply(kind, _message_reply("runtime_error", _RUNTIME_ERROR_TEXT))

    # -- idempotency, principals, and resource access ----------------------------------

    def _validated_error_reply(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        adapter = _REPLY_ADAPTERS.get(kind)
        if adapter is None:
            return payload
        return _validate_reply(adapter, payload)

    def _once_for_actor(self, verified: VerifiedFrame, *, actor_id: str, kind: str) -> CommandOnce:
        adapter = _REPLY_ADAPTERS[kind]

        def _key_taken(error: OutcomeKeyTaken) -> dict[str, Any]:
            outcome = "runtime_error" if kind == "shared_work.release" else "not_allowed"
            return _validate_reply(adapter, _message_reply(outcome, str(error)))

        return CommandOnce.for_frame(
            self._repository,
            verified,
            team_id=self._team_id,
            person_id=actor_id,
            clock=lambda: _utc(self._clock()),
            key_taken=_key_taken,
            not_stored=_validate_reply(adapter, _message_reply("runtime_error", _OUTCOME_NOT_STORED_TEXT)),
            logger=self._logger,
            reply_for=lambda payload: _validate_reply(adapter, payload),
            reply_from_receipt=lambda payload: _validate_reply(adapter, payload),
        )

    def _once(self, verified: VerifiedFrame, caller: RootTaskCaller, *, kind: str) -> CommandOnce:
        outcome_actor = caller.person_id or f"system:{caller.agent_id}"
        return self._once_for_actor(verified, actor_id=outcome_actor, kind=kind)

    def _principals(self, caller: RootTaskCaller, access_service: AccessService) -> tuple[AgentPrincipal, Optional[PersonPrincipal]]:
        role = access_service.agent_role_of(caller.agent_type)
        job_schedule = (
            caller.schedule_id
            if (caller.person is not None and role == AGENT_ROLE_WORKER and caller.schedule_id)
            else None
        )
        agent_principal = AgentPrincipal(
            agent_id=caller.agent_id,
            agent_type=caller.agent_type,
            role=role,
            team_id=self._team_id,
            schedule_id=job_schedule,
            work_id=caller.request_id,
        )
        # C25: always feed caller.decision_roles (() for unvouched runs) into PersonPrincipal.
        person_principal = (
            PersonPrincipal(caller.person.person_id, caller.person.team_id, caller.decision_roles)
            if caller.person is not None
            else None
        )
        return agent_principal, person_principal

    def _check_resource_access(
        self,
        conn: Any,
        dialect: SqlDialect,
        caller: RootTaskCaller,
        resource_key: str,
        *,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        """Enforce Revision 5 resource-key access and privacy checks BEFORE any coordination read or write."""

        if not caller.person_id and (is_person_space_key(resource_key) or resource_key.startswith("file:users/")):
            return _message_reply("not_allowed", "Team maintenance cannot access a person's private space.")

        if resource_key.startswith("file:"):
            return self._check_folder_key_access(caller, resource_key, level=level)

        if resource_key.startswith("record:schedule:"):
            sched_id = resource_key.removeprefix("record:schedule:")
            return self._check_owned_record_access(
                conn,
                dialect,
                caller,
                table="scheduled_messages",
                id_col="schedule_id",
                owner_col="owner_canonical_user_id",
                record_id=sched_id,
                resource_kind=RESOURCE_SCHEDULE,
                level=level,
            )

        if resource_key.startswith("record:objective:"):
            obj_id = resource_key.removeprefix("record:objective:")
            return self._check_owned_record_access(
                conn,
                dialect,
                caller,
                table="objectives",
                id_col="objective_id",
                owner_col="owner_canonical_user_id",
                record_id=obj_id,
                resource_kind=RESOURCE_OBJECTIVE,
                level=level,
            )

        if resource_key.startswith("account:"):
            return self._check_account_key_access(caller, resource_key, level=level)

        return None

    def _check_folder_key_access(
        self,
        caller: RootTaskCaller,
        resource_key: str,
        *,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        raw_target = resource_key.removeprefix("file:").rstrip("/")
        try:
            target_id = normalize_folder_id(raw_target)
        except FolderIdError:
            return _message_reply("invalid_request", f"Invalid folder resource key {resource_key!r}.")

        access_service = self._resolve_access_service()
        if is_person_folder(target_id):
            if not caller.person_id:
                return _message_reply("not_allowed", "Team maintenance cannot access a person's folder.")
            own_root = person_folder_id(caller.person_id)
            in_own_folder = target_id == own_root or target_id.startswith(own_root + "/")
            if access_service is None:
                if not in_own_folder:
                    return _message_reply("not_allowed", "You do not have access to another person's folder.")
                return None

        if access_service is not None:
            agent_principal, person_principal = self._principals(caller, access_service)
            decision = access_service.decide_folder(
                agent=agent_principal,
                person=person_principal,
                target_id=target_id,
                is_file=is_file_key(resource_key),
                level=level,
                task_id=caller.request_id,
                consume=False,
                hand_on_for_task=False,
            )
            if not decision.allowed:
                can_hand_on = (
                    not decision.blocking_policy_ids
                    and bool(decision.folder_id)
                    and not is_person_folder(target_id)
                    and access_service.may_hand_on_for_task(
                        agent_principal,
                        person_principal,
                        TargetRefV1(kind=TargetKind.FOLDER, id=str(decision.folder_id)),
                        level,
                        caller.request_id,
                    )
                )
                if not can_hand_on:
                    return _message_reply("not_allowed", decision.reason or "Access to that folder is not allowed.")
        return None

    def _check_owned_record_access(
        self,
        conn: Any,
        dialect: SqlDialect,
        caller: RootTaskCaller,
        *,
        table: str,
        id_col: str,
        owner_col: str,
        record_id: str,
        resource_kind: str,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        if not _table_exists(conn, dialect, table):
            return None
        p = dialect.bind
        row = conn.execute(
            f"SELECT {owner_col} FROM {table} WHERE {id_col} = {p} LIMIT 1",
            (record_id,),
        ).fetchone()
        if row is None or not row[0]:
            return None
        owner_id = str(row[0]).strip()
        if not owner_id:
            return None
        if not caller.person_id:
            return _message_reply("not_allowed", "Team maintenance cannot access a person's private record.")
        if owner_id == caller.person_id:
            return None
        assert caller.person is not None
        action = PRIVATE_READ if level is AccessLevel.READ else PRIVATE_UPDATE
        decision = private_access(
            person_id=caller.person.person_id,
            owner_id=owner_id,
            resource_type=resource_kind,
            resource_id=record_id,
            action=action,
            team_id=self._team_id,
            roles=caller.decision_roles,
        )
        if not decision.allowed:
            return _message_reply("not_allowed", decision.reason)
        return None

    def _check_account_key_access(
        self,
        caller: RootTaskCaller,
        resource_key: str,
        *,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        parts = resource_key.split(":")
        if len(parts) != 4:
            return _message_reply("invalid_request", f"Invalid account resource key {resource_key!r}.")
        tool_id = f"{parts[1]}:{parts[2]}"
        access_service = self._resolve_access_service()
        if access_service is not None:
            agent_principal, person_principal = self._principals(caller, access_service)
            resolution = OperationResolutionV1(
                tool_id=tool_id,
                operation="shared_work",
                level=level,
                source=ClassificationSource.TRUSTED,
            )
            decision = access_service.decide(
                agent=agent_principal,
                person=person_principal,
                resolution=resolution,
                task_id=caller.request_id,
                consume=False,
                hand_on_for_task=False,
            )
            if not decision.allowed:
                can_hand_on = (
                    not decision.blocking_policy_ids
                    and access_service.may_hand_on_for_task(
                        agent_principal,
                        person_principal,
                        TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
                        level,
                        caller.request_id,
                    )
                )
                if not can_hand_on:
                    return _message_reply("not_allowed", decision.reason or "Access to that account tool is not allowed.")
        return None

    def _validate_resource_list(self, raw_resources: Any) -> tuple[Optional[list[str]], Optional[dict[str, Any]]]:
        if not isinstance(raw_resources, list) or not (1 <= len(raw_resources) <= MAX_RESOURCES_PER_CALL):
            return None, _message_reply(
                "invalid_request",
                f"resources must contain 1 to {MAX_RESOURCES_PER_CALL} resource keys.",
            )
        validated: list[str] = []
        seen: set[str] = set()
        for raw_key in raw_resources:
            if not isinstance(raw_key, str):
                return None, _message_reply("invalid_request", "Resource keys must be strings.")
            key = safe_validate_resource_key(raw_key)
            if key is None:
                return None, _message_reply("invalid_request", f"Invalid resource key {raw_key!r}.")
            if key in seen:
                return None, _message_reply("invalid_request", f"Duplicate resource key {key!r}.")
            seen.add(key)
            validated.append(key)
        return validated, None

    # -- shared_work.count -------------------------------------------------------------

    def _handle_count(self, caller: RootTaskCaller) -> dict[str, Any]:
        now = _utc(self._clock())
        with self._repository.connect() as conn:
            counts = count_person_work(
                conn,
                self._repository.dialect,
                team_id=self._team_id,
                person_id=caller.person_id,
                exclude_request_id=caller.request_id,
                now=now,
            )
        return _validate_reply(
            _COUNT_REPLY,
            {
                "outcome": "ok",
                "other_requests": counts.other_requests,
                "scheduled_runs": counts.scheduled_runs,
                "holding_claims": counts.holding_claims,
                "waiting_in_this_request": counts.waiting_in_this_request,
            },
        )

    # -- shared_work.list --------------------------------------------------------------

    def _request_titles(
        self,
        conn: Any,
        dialect: SqlDialect,
        request_ids: Sequence[str],
    ) -> dict[str, str]:
        return _request_titles_tx(conn, dialect, team_id=self._team_id, request_ids=request_ids)

    def _derive_request_state(
        self,
        *,
        request_id: str,
        root_task_id: str,
        waiting_request_ids: set[str],
        trees_by_root: Mapping[str, RootTree],
        activities_by_root: Mapping[str, Any],
    ) -> str:
        """Derive the wire request state from live waits, custody, and held task activity (C04)."""

        if request_id in waiting_request_ids:
            return "waiting_for_request"
        tree = trees_by_root.get(root_task_id)
        if tree is None:
            return "running"
        root_row = tree.root_row
        if root_row.state in (STATE_QUEUED, STATE_HANDED_BACK):
            return "queued"
        activity = activities_by_root.get(root_task_id)
        if activity is not None:
            if activity.waits_on_requester:
                return "waiting_for_person"
            progress = str(activity.state or "")
        else:
            progress = custody_progress_state(root_row)
        if progress in ("waiting", "paused"):
            has_open_children = any(r.task_id != root_row.task_id and r.is_open for r in tree.rows)
            if has_open_children:
                return "waiting_for_workers"
            return "waiting_for_person"
        return "running"

    def _handle_list(self, caller: RootTaskCaller, body: Any) -> dict[str, Any]:
        from custom_messages.wire.frame import wire_optional

        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind
        offset = max(0, int(wire_optional(body.offset, 0)))
        limit = max(1, min(64, int(wire_optional(body.limit, 16))))

        with self._repository.connect() as conn:
            own_claim_rows = conn.execute(
                f"""
                SELECT team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
                       reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
                FROM {WORK_CLAIMS_TABLE}
                WHERE team_id = {p} AND request_id = {p} AND state = {p} AND ends_at_utc > {p}
                ORDER BY created_at_utc DESC, claim_id DESC
                """,
                (self._team_id, caller.request_id, ClaimState.ACTIVE.value, now_iso),
            ).fetchall()
            own_claims = [_row_to_claim(r) for r in own_claim_rows]

            own_wait_rows = conn.execute(
                f"""
                SELECT team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id,
                       target_type, resource_key, person_scope, target_root_task_id, target_request_id,
                       reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc
                FROM {WORK_WAITS_TABLE}
                WHERE team_id = {p} AND request_id = {p} AND state = {p} AND ends_by_utc > {p}
                ORDER BY seq DESC
                """,
                (self._team_id, caller.request_id, WaitState.WAITING.value, now_iso),
            ).fetchall()
            own_waits = [_row_to_wait(r) for r in own_wait_rows]
            wait_target_titles = self._request_titles(
                conn,
                dialect,
                [w.target_request_id for w in own_waits[:MAX_LIST_ITEMS] if w.target_type == "request"],
            )

            own_waits_wire: list[dict[str, Any]] = []
            for w in own_waits[:MAX_LIST_ITEMS]:
                on_obj = _wait_target_wire(
                    w,
                    title=wait_target_titles.get(w.target_request_id, _FALLBACK_TITLE),
                )
                own_waits_wire.append(
                    {
                        "wait_id": w.wait_id,
                        "task_id": w.task_id,
                        "on": on_obj,
                        "ends_by": _wire_ts(w.ends_by_utc),
                    }
                )

            this_request_obj = {
                "claims": [_claim_wire(c) for c in own_claims[:MAX_LIST_ITEMS]],
                "claims_total": len(own_claims),
                "waits": own_waits_wire,
                "waits_total": len(own_waits),
            }

            if not caller.person_id:
                return _validate_reply(
                    _LIST_REPLY,
                    {
                        "outcome": "ok",
                        "this_request": this_request_obj,
                        "requests": [],
                        "total": 0,
                    },
                )

            total_row = conn.execute(
                f"""
                SELECT COUNT(*) FROM {CHANGE_REQUESTS_TABLE}
                WHERE team_id = {p} AND person_id = {p} AND state = {p} AND request_id <> {p}
                """,
                (self._team_id, caller.person_id, RequestState.OPEN.value, caller.request_id),
            ).fetchone()
            total = int(total_row[0]) if total_row is not None else 0

            page_rows = conn.execute(
                f"""
                SELECT request_id, root_task_id, {CHANGE_REQUESTS_KIND_COLUMN},
                       {CHANGE_REQUESTS_TITLE_COLUMN}, {CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN},
                       {CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN}, opened_at_utc
                FROM {CHANGE_REQUESTS_TABLE}
                WHERE team_id = {p} AND person_id = {p} AND state = {p} AND request_id <> {p}
                ORDER BY {CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN} DESC, opened_at_utc DESC, request_id DESC
                LIMIT {limit} OFFSET {offset}
                """,
                (self._team_id, caller.person_id, RequestState.OPEN.value, caller.request_id),
            ).fetchall()

            page_req_ids = [str(r[0]) for r in page_rows]
            waiting_req_ids: set[str] = set()
            claims_by_req: dict[str, list[ClaimRecord]] = {}
            notes_by_req: dict[str, list[ResourceNoteRecord]] = {}

            if page_req_ids:
                req_placeholders = ", ".join(p for _ in page_req_ids)
                w_rows = conn.execute(
                    f"""
                    SELECT DISTINCT request_id FROM {WORK_WAITS_TABLE}
                    WHERE team_id = {p} AND state = {p} AND ends_by_utc > {p}
                      AND request_id IN ({req_placeholders})
                    """,
                    (self._team_id, WaitState.WAITING.value, now_iso, *page_req_ids),
                ).fetchall()
                waiting_req_ids = {str(r[0]) for r in w_rows}

                c_rows = conn.execute(
                    f"""
                    SELECT team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
                           reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
                    FROM {WORK_CLAIMS_TABLE}
                    WHERE team_id = {p} AND state = {p} AND ends_at_utc > {p}
                      AND request_id IN ({req_placeholders})
                    ORDER BY created_at_utc DESC, claim_id DESC
                    """,
                    (self._team_id, ClaimState.ACTIVE.value, now_iso, *page_req_ids),
                ).fetchall()
                for crow in c_rows:
                    rec = _row_to_claim(crow)
                    claims_by_req.setdefault(rec.request_id, []).append(rec)

                n_rows = conn.execute(
                    f"""
                    SELECT team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id,
                           agent_id, task_id, text, written_at_utc, expires_at_utc, state
                    FROM {RESOURCE_NOTES_TABLE}
                    WHERE team_id = {p} AND state = {p}
                      AND (expires_at_utc = '' OR expires_at_utc > {p})
                      AND request_id IN ({req_placeholders})
                    ORDER BY written_at_utc DESC, note_id DESC
                    """,
                    (self._team_id, NoteState.ACTIVE.value, now_iso, *page_req_ids),
                ).fetchall()
                for nrow in n_rows:
                    nrec = _row_to_note(nrow)
                    notes_by_req.setdefault(nrec.request_id, []).append(nrec)

        trees_by_root: dict[str, RootTree] = {}
        activities_by_root: dict[str, Any] = {}
        root_ids = [str(r[1] or r[0]) for r in page_rows]
        if root_ids:
            custody_rows = self._custody.list_by_root_tasks(self._team_id, root_ids, open_only=True)
            grouped: dict[str, list[TeamTaskCustodyRecord]] = {}
            for row in custody_rows:
                grouped.setdefault(row.root_task_id, []).append(row)
            for rid, rows_for_root in grouped.items():
                root_row = next((r for r in rows_for_root if r.task_id == rid), None)
                if root_row is None:
                    root_row = max(rows_for_root, key=lambda r: r.updated_at)
                trees_by_root[rid] = RootTree(root_task_id=rid, root_row=root_row, rows=rows_for_root)
            if self._activity is not None and trees_by_root:
                activities_by_root = self._activity.read_roots(list(trees_by_root.values()))

        requests_wire: list[dict[str, Any]] = []
        for row in page_rows:
            req_id = str(row[0])
            root_id = str(row[1] or req_id)
            raw_kind = str(row[2] or RequestKind.CHAT.value)
            kind_val = raw_kind if raw_kind in _VALID_REQUEST_KINDS else RequestKind.CHAT.value
            title_val = _clean_title(row[3])
            stored_activity = " ".join(str(row[4] or "").split()).strip()[:500]
            stored_activity_at = str(row[5] or row[6] or "")
            act = activities_by_root.get(root_id)
            activity_text = (
                " ".join(str(act.latest_activity or "").split()).strip()[:500]
                if act is not None and act.latest_activity
                else stored_activity
            )
            activity_at_ts = (
                _wire_ts(act.latest_activity_at)
                if act is not None and act.latest_activity_at
                else _wire_ts(stored_activity_at or now)
            )
            state_val = self._derive_request_state(
                request_id=req_id,
                root_task_id=root_id,
                waiting_request_ids=waiting_req_ids,
                trees_by_root=trees_by_root,
                activities_by_root=activities_by_root,
            )
            req_claims = claims_by_req.get(req_id, [])
            req_notes = notes_by_req.get(req_id, [])
            entry: dict[str, Any] = {
                "root_task_id": root_id,
                "title": title_val,
                "kind": kind_val,
                "state": state_val,
                "last_activity_at": activity_at_ts,
                "claims": [_claim_wire(c) for c in req_claims[:MAX_LIST_ITEMS]],
                "claims_total": len(req_claims),
                "notes": [_note_wire(n) for n in req_notes[:MAX_LIST_ITEMS]],
                "notes_total": len(req_notes),
            }
            if activity_text:
                entry["last_activity"] = activity_text
            requests_wire.append(entry)

        reply: dict[str, Any] = {
            "outcome": "ok",
            "this_request": this_request_obj,
            "requests": requests_wire,
            "total": total,
        }
        if offset + len(requests_wire) < total:
            reply["next_offset"] = offset + len(requests_wire)
        _trim_coordination_reply_to_budget(reply, offset=offset)
        return _validate_reply(_LIST_REPLY, reply)

    # -- shared_work.check -------------------------------------------------------------

    def _format_seen_claim(
        self,
        caller: RootTaskCaller,
        overlap: OverlappingClaim,
        titles: Mapping[str, str],
    ) -> dict[str, Any]:
        return _seen_claim_wire(
            overlap,
            viewer_request_id=caller.request_id,
            viewer_person_id=caller.person_id,
            titles=titles,
        )

    def _format_seen_note(
        self,
        caller: RootTaskCaller,
        note: ResourceNoteRecord,
        titles: Mapping[str, str],
    ) -> dict[str, Any]:
        return _seen_note_wire(
            note,
            viewer_request_id=caller.request_id,
            viewer_person_id=caller.person_id,
            titles=titles,
        )

    def _caller_request_closed(self, conn: Any, dialect: SqlDialect, caller: RootTaskCaller) -> bool:
        p = dialect.bind
        row = conn.execute(
            f"SELECT state FROM {CHANGE_REQUESTS_TABLE} WHERE team_id = {p} AND request_id = {p}",
            (self._team_id, caller.request_id),
        ).fetchone()
        return row is not None and str(row[0]) != RequestState.OPEN.value

    def _handle_check(self, caller: RootTaskCaller, body: Any) -> dict[str, Any]:
        validated_keys, invalid_reply = self._validate_resource_list(body.resources)
        if invalid_reply is not None or validated_keys is None:
            return _validate_reply(_CHECK_REPLY, invalid_reply or _message_reply("invalid_request", "Invalid resources."))

        now = _utc(self._clock())
        dialect = self._repository.dialect
        with self._repository.connect() as conn:
            for key in validated_keys:
                refusal = self._check_resource_access(conn, dialect, caller, key, level=AccessLevel.READ)
                if refusal is not None:
                    return _validate_reply(_CHECK_REPLY, refusal)

            request_closed = self._caller_request_closed(conn, dialect, caller)

            def _can_wait_for_key(key: str, overlaps: list[Any], waits: list[Any]) -> bool:
                holds_own_claim = any(oc.claim.request_id == caller.request_id for oc in overlaps)
                blockers = {oc.claim.request_id for oc in overlaps if oc.claim.request_id != caller.request_id} | {
                    w.request_id for w in waits if w.request_id != caller.request_id
                }
                if request_closed or holds_own_claim or not blockers:
                    return False
                write_refusal = self._check_resource_access(conn, dialect, caller, key, level=AccessLevel.WRITE)
                if write_refusal is not None:
                    return False
                would_loop, _ = detect_wait_loop(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    waiting_request_id=caller.request_id,
                    blockers=blockers,
                    now=now,
                )
                return not would_loop

            resources_wire = _collect_check_resources_tx(
                conn,
                dialect,
                team_id=self._team_id,
                resource_keys=validated_keys,
                viewer_request_id=caller.request_id,
                viewer_person_id=caller.person_id,
                now=now,
                include_waits=True,
                can_wait_fn=_can_wait_for_key,
            )

        reply: dict[str, Any] = {
            "outcome": "ok",
            "resources": resources_wire,
        }
        _trim_coordination_reply_to_budget(reply)
        return _validate_reply(_CHECK_REPLY, reply)

    # -- shared_work.claim (CP5) -------------------------------------------------------

    def _refusal_for(self, kind: str, error: Exception) -> dict[str, Any]:
        if isinstance(error, _CommandRefusal):
            return _validate_reply(_REPLY_ADAPTERS[kind], error.reply)
        self._logger.warning(
            "Error executing shared_work mutation. event=team_shared_work_mutation_error team=%s kind=%s",
            self._team_id,
            kind,
            exc_info=True,
        )
        return _validate_reply(_REPLY_ADAPTERS[kind], _message_reply("runtime_error", _RUNTIME_ERROR_TEXT))

    def _handle_claim(
        self,
        verified: VerifiedFrame,
        caller: RootTaskCaller,
        body: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.claim"
        once = self._once(verified, caller, kind=kind)
        stored = once.stored_reply()
        if stored is not None:
            return stored

        validated_keys, invalid_reply = self._validate_resource_list(body.resources)
        if invalid_reply is not None or validated_keys is None:
            return once.final(
                _validate_reply(_CLAIM_REPLY, invalid_reply or _message_reply("invalid_request", "Invalid resources."))
            )

        raw_reason_val = body.reason
        raw_reason = raw_reason_val.strip() if isinstance(raw_reason_val, str) else ""
        if not raw_reason or len(raw_reason) > 500:
            return once.final(
                _validate_reply(_CLAIM_REPLY, _message_reply("invalid_request", "reason must be 1 to 500 characters."))
            )
        scan = self._sensitive_content.scan(raw_reason)
        if scan.is_blocked:
            return once.final(
                _validate_reply(
                    _CLAIM_REPLY,
                    _message_reply("sensitive_content", short_text(scan.blocked_message(), max_len=500)),
                )
            )

        now = _utc(self._clock())
        dialect = self._repository.dialect

        def attempt() -> dict[str, Any]:
            with self._repository.connect() as conn:
                # Access first (Revision 5, §7.3): check WRITE access on ALL keys before taking the lock.
                for key in validated_keys:
                    refusal = self._check_resource_access(conn, dialect, caller, key, level=AccessLevel.WRITE)
                    if refusal is not None:
                        raise _CommandRefusal(refusal)

                conn.begin_write()
                lock_team_coordination(conn, dialect, self._team_id)
                once.outcome.raise_if_stored(conn, dialect)

                if self._caller_request_closed(conn, dialect, caller):
                    raise _CommandRefusal(_message_reply("request_closed", "This request has already ended."))

                # C10/C19: read-only record existence check under lock_team_coordination (no store locks).
                for key in validated_keys:
                    scope = person_scope_for_key(key, caller.person_id)
                    if not record_exists_readonly(
                        conn,
                        dialect,
                        team_id=self._team_id,
                        resource_key=key,
                        person_scope=scope,
                        now=now,
                    ):
                        raise _CommandRefusal(
                            _message_reply("invalid_request", f"Record {key} does not exist or has been removed.")
                        )

                # All-or-none check across every requested resource:
                # - Revision 5 one-hold-at-a-time: own live overlapping claims also refuse.
                # - Revision 5 waiter-place protection: another request's active overlapping waits refuse.
                # - 2026-11-06 rule: this request's own active waits NEVER refuse its own claims.
                conflicts_raw: list[tuple[str, list[OverlappingClaim], int]] = []
                same_person_req_ids: set[str] = set()
                for key in validated_keys:
                    scope = person_scope_for_key(key, caller.person_id)
                    overlaps = find_overlapping_claims(
                        conn,
                        dialect,
                        team_id=self._team_id,
                        resource_key=key,
                        person_scope=scope,
                        now=now,
                    )
                    other_waits = [
                        w
                        for w in find_overlapping_waits(
                            conn,
                            dialect,
                            team_id=self._team_id,
                            resource_key=key,
                            person_scope=scope,
                            now=now,
                        )
                        if w.request_id != caller.request_id
                    ]
                    waiting_requests = len({w.request_id for w in other_waits})
                    if overlaps or waiting_requests > 0:
                        conflicts_raw.append((key, overlaps, waiting_requests))
                        for oc in overlaps[:MAX_LIST_ITEMS]:
                            if (
                                caller.person_id
                                and oc.claim.person_id == caller.person_id
                                and oc.claim.request_id != caller.request_id
                            ):
                                same_person_req_ids.add(oc.claim.request_id)

                if conflicts_raw:
                    titles = self._request_titles(conn, dialect, sorted(same_person_req_ids))
                    conflicts_wire = [
                        {
                            "resource": key,
                            "claims": [self._format_seen_claim(caller, oc, titles) for oc in overlaps[:MAX_LIST_ITEMS]],
                            "claims_total": len(overlaps),
                            "waiting_requests": waiting_requests,
                        }
                        for key, overlaps, waiting_requests in conflicts_raw
                    ]
                    refusal_payload: dict[str, Any] = {
                        "outcome": "claimed",
                        "conflicts": conflicts_wire,
                        "message": "One or more requested resources are already claimed or have waiting requests ahead.",
                    }
                    _trim_coordination_reply_to_budget(refusal_payload)
                    raise _CommandRefusal(refusal_payload)

                claim_id = new_id("clm")
                ends_at = now + CLAIM_INITIAL_DURATION
                claim = insert_claim_tx(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    claim_id=claim_id,
                    request_id=caller.request_id,
                    root_task_id=caller.root_task_id,
                    person_id=caller.person_id,
                    agent_id=caller.agent_id,
                    task_id=caller.task_id,
                    reason=raw_reason,
                    resources=validated_keys,
                    created_at=now,
                    ends_at=ends_at,
                )

                # Collect existing active notes on each claimed resource that has any (§7.5).
                raw_notes_per_key: list[tuple[str, list[ResourceNoteRecord], int]] = []
                note_req_ids: set[str] = set()
                for key in validated_keys:
                    scope = person_scope_for_key(key, caller.person_id)
                    notes, notes_total = list_resource_notes(
                        conn,
                        dialect,
                        team_id=self._team_id,
                        resource_key=key,
                        person_scope=scope,
                        now=now,
                        limit=MAX_LIST_ITEMS,
                    )
                    if notes_total > 0:
                        raw_notes_per_key.append((key, notes, notes_total))
                        for n in notes:
                            if caller.person_id and n.person_id == caller.person_id and n.request_id != caller.request_id:
                                note_req_ids.add(n.request_id)
                note_titles = self._request_titles(conn, dialect, sorted(note_req_ids))
                resource_notes_wire = [
                    {
                        "resource": key,
                        "notes": [self._format_seen_note(caller, n, note_titles) for n in notes],
                        "notes_total": notes_total,
                    }
                    for key, notes, notes_total in raw_notes_per_key
                ]

                claim_payload: dict[str, Any] = {
                    "outcome": "ok",
                    "claim": _claim_wire(claim),
                    "notes": resource_notes_wire,
                }
                _trim_coordination_reply_to_budget(claim_payload)
                reply = _validate_reply(_CLAIM_REPLY, claim_payload)
                once.outcome.save(conn, dialect, reply)
                conn.commit()
                return reply

        return once.run(attempt, lambda err: self._refusal_for(kind, err))

    # -- shared_work.extend (CP5) ------------------------------------------------------

    def _load_claim_for_update(self, conn: Any, dialect: SqlDialect, claim_id: str) -> Optional[ClaimRecord]:
        p = dialect.bind
        row = conn.execute(
            f"""
            SELECT team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
                   reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
            FROM {WORK_CLAIMS_TABLE}
            WHERE team_id = {p} AND claim_id = {p}
            """,
            (self._team_id, claim_id),
        ).fetchone()
        return _row_to_claim(row) if row is not None else None

    def _handle_extend(
        self,
        verified: VerifiedFrame,
        caller: RootTaskCaller,
        body: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.extend"
        once = self._once(verified, caller, kind=kind)
        stored = once.stored_reply()
        if stored is not None:
            return stored

        claim_id = str(body.claim_id or "").strip()
        if not claim_id:
            return once.final(_validate_reply(_EXTEND_REPLY, _message_reply("not_found", "Claim not found.")))

        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind

        def attempt() -> dict[str, Any]:
            with self._repository.connect() as conn:
                # Contract README: "A claim that has ended answers not_found, and a claim on a
                # resource the task may no longer reach answers not_allowed." Check WRITE access
                # outside the DB write lock so Cedar IPC never blocks concurrent writers.
                preview_claim = self._load_claim_for_update(conn, dialect, claim_id)
                if (
                    preview_claim is not None
                    and preview_claim.request_id == caller.request_id
                    and preview_claim.state is ClaimState.ACTIVE
                    and preview_claim.ends_at_utc > now_iso
                ):
                    for key in preview_claim.resources:
                        refusal = self._check_resource_access(conn, dialect, caller, key, level=AccessLevel.WRITE)
                        if refusal is not None:
                            raise _CommandRefusal(refusal)

                conn.begin_write()
                lock_team_coordination(conn, dialect, self._team_id)
                once.outcome.raise_if_stored(conn, dialect)

                if self._caller_request_closed(conn, dialect, caller):
                    raise _CommandRefusal(_message_reply("request_closed", "This request has already ended."))

                claim = self._load_claim_for_update(conn, dialect, claim_id)
                if (
                    claim is None
                    or claim.request_id != caller.request_id
                    or claim.state is not ClaimState.ACTIVE
                    or claim.ends_at_utc <= now_iso
                ):
                    raise _CommandRefusal(_message_reply("not_found", "No active claim with that id belongs to this request."))

                if claim.extensions_used >= CLAIM_MAX_EXTENSIONS:
                    raise _CommandRefusal(
                        _message_reply(
                            "limit_reached",
                            f"This claim has already been extended the maximum {CLAIM_MAX_EXTENSIONS} times (35 minutes total).",
                        )
                    )

                new_ends_at = parse_utc(claim.ends_at_utc) + CLAIM_EXTENSION_DURATION
                new_ends_iso = format_storage_utc(new_ends_at)
                new_extensions = claim.extensions_used + 1

                conn.execute(
                    f"""
                    UPDATE {WORK_CLAIMS_TABLE}
                    SET ends_at_utc = {p}, extensions_used = {p}
                    WHERE team_id = {p} AND claim_id = {p}
                    """,
                    (new_ends_iso, new_extensions, self._team_id, claim_id),
                )
                conn.execute(
                    f"""
                    UPDATE {WORK_CLAIM_RESOURCES_TABLE}
                    SET ends_at_utc = {p}
                    WHERE team_id = {p} AND claim_id = {p} AND state = {p}
                    """,
                    (new_ends_iso, self._team_id, claim_id, ClaimState.ACTIVE.value),
                )

                updated = ClaimRecord(
                    team_id=claim.team_id,
                    claim_id=claim.claim_id,
                    request_id=claim.request_id,
                    root_task_id=claim.root_task_id,
                    person_id=claim.person_id,
                    agent_id=claim.agent_id,
                    task_id=claim.task_id,
                    reason=claim.reason,
                    resources=claim.resources,
                    created_at_utc=claim.created_at_utc,
                    ends_at_utc=new_ends_iso,
                    extensions_used=new_extensions,
                    state=ClaimState.ACTIVE,
                    ended_at_utc="",
                )
                reply = _validate_reply(_EXTEND_REPLY, {"outcome": "ok", "claim": _claim_wire(updated)})
                once.outcome.save(conn, dialect, reply)
                conn.commit()
                return reply

        return once.run(attempt, lambda err: self._refusal_for(kind, err))

    # -- shared_work.release (CP5) -----------------------------------------------------

    def _handle_release(
        self,
        verified: VerifiedFrame,
        caller: RootTaskCaller,
        body: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.release"
        once = self._once(verified, caller, kind=kind)
        stored = once.stored_reply()
        if stored is not None:
            return stored

        claim_id = str(body.claim_id or "").strip()
        if not claim_id:
            return once.final(_validate_reply(_RELEASE_REPLY, _message_reply("not_found", "Claim not found.")))

        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind

        def attempt() -> dict[str, Any]:
            with self._repository.connect() as conn:
                conn.begin_write()
                lock_team_coordination(conn, dialect, self._team_id)
                once.outcome.raise_if_stored(conn, dialect)

                claim = self._load_claim_for_update(conn, dialect, claim_id)
                if claim is None or claim.request_id != caller.request_id:
                    raise _CommandRefusal(_message_reply("not_found", "No claim with that id belongs to this request."))
                if caller.terminal_last_holder and claim.task_id != caller.task_id:
                    raise _CommandRefusal(
                        _message_reply("not_found", "An ended task may only release its own unwanted claim.")
                    )

                # Contract README: "Giving a claim up is never refused: a claim of this request
                # that has already ended answers ok with the time it ended, and only a claim id
                # that is not this request's answers not_found."
                if claim.state is not ClaimState.ACTIVE:
                    released_ts = _wire_ts(claim.ended_at_utc or claim.ends_at_utc)
                elif claim.ends_at_utc <= now_iso:
                    freed = [(rk, person_scope_for_key(rk, claim.person_id)) for rk in claim.resources]
                    conn.execute(
                        f"""
                        UPDATE {WORK_CLAIMS_TABLE}
                        SET state = {p}, ended_at_utc = {p}
                        WHERE team_id = {p} AND claim_id = {p}
                        """,
                        (ClaimState.ENDED.value, claim.ends_at_utc, self._team_id, claim_id),
                    )
                    conn.execute(
                        f"""
                        UPDATE {WORK_CLAIM_RESOURCES_TABLE}
                        SET state = {p}
                        WHERE team_id = {p} AND claim_id = {p}
                        """,
                        (ClaimState.ENDED.value, self._team_id, claim_id),
                    )
                    grant_eligible_waits_tx(conn, dialect, team_id=self._team_id, freed_resources=freed, now=now)
                    if self._on_claim_ended is not None:
                        self._on_claim_ended(conn, dialect, claim=claim, now=now)
                    released_ts = _wire_ts(claim.ends_at_utc)
                else:
                    freed = [(rk, person_scope_for_key(rk, claim.person_id)) for rk in claim.resources]
                    conn.execute(
                        f"""
                        UPDATE {WORK_CLAIMS_TABLE}
                        SET state = {p}, ended_at_utc = {p}
                        WHERE team_id = {p} AND claim_id = {p}
                        """,
                        (ClaimState.RELEASED.value, now_iso, self._team_id, claim_id),
                    )
                    conn.execute(
                        f"""
                        UPDATE {WORK_CLAIM_RESOURCES_TABLE}
                        SET state = {p}
                        WHERE team_id = {p} AND claim_id = {p}
                        """,
                        (ClaimState.RELEASED.value, self._team_id, claim_id),
                    )
                    grant_eligible_waits_tx(conn, dialect, team_id=self._team_id, freed_resources=freed, now=now)
                    if self._on_claim_ended is not None:
                        self._on_claim_ended(conn, dialect, claim=claim, now=now)
                    released_ts = _wire_ts(now)

                reply = _validate_reply(
                    _RELEASE_REPLY,
                    {
                        "outcome": "ok",
                        "claim_id": claim_id,
                        "released_at": released_ts,
                    },
                )
                once.outcome.save(conn, dialect, reply)
                conn.commit()
                return reply

        return once.run(attempt, lambda err: self._refusal_for(kind, err))

    # -- shared_work.note (CP5) --------------------------------------------------------

    def _handle_note(
        self,
        verified: VerifiedFrame,
        caller: RootTaskCaller,
        body: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.note"
        once = self._once(verified, caller, kind=kind)
        stored = once.stored_reply()
        if stored is not None:
            return stored

        raw_resource = body.resource
        resource_key = safe_validate_resource_key(raw_resource) if isinstance(raw_resource, str) else None
        if resource_key is None:
            return once.final(
                _validate_reply(_NOTE_REPLY, _message_reply("invalid_request", f"Invalid resource key {raw_resource!r}."))
            )

        raw_text_val = body.text
        raw_text = raw_text_val.strip() if isinstance(raw_text_val, str) else ""
        if not raw_text or len(raw_text) > NOTE_MAX_CHARS:
            return once.final(
                _validate_reply(
                    _NOTE_REPLY,
                    _message_reply("invalid_request", f"text must be 1 to {NOTE_MAX_CHARS} characters."),
                )
            )
        scan = self._sensitive_content.scan(raw_text)
        if scan.is_blocked:
            return once.final(
                _validate_reply(
                    _NOTE_REPLY,
                    _message_reply("sensitive_content", short_text(scan.blocked_message(), max_len=500)),
                )
            )

        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind

        def attempt() -> dict[str, Any]:
            with self._repository.connect() as conn:
                refusal = self._check_resource_access(conn, dialect, caller, resource_key, level=AccessLevel.READ)
                if refusal is not None:
                    raise _CommandRefusal(refusal)

                conn.begin_write()
                lock_team_coordination(conn, dialect, self._team_id)
                once.outcome.raise_if_stored(conn, dialect)

                if self._caller_request_closed(conn, dialect, caller):
                    raise _CommandRefusal(_message_reply("request_closed", "This request has already ended."))

                scope = person_scope_for_key(resource_key, caller.person_id)
                if not record_exists_readonly(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    resource_key=resource_key,
                    person_scope=scope,
                    now=now,
                ):
                    raise _CommandRefusal(
                        _message_reply("invalid_request", f"Record {resource_key} does not exist or has been removed.")
                    )
                count_row = conn.execute(
                    f"""
                    SELECT COUNT(*) FROM {RESOURCE_NOTES_TABLE}
                    WHERE team_id = {p} AND request_id = {p} AND resource_key = {p}
                      AND person_scope = {p} AND state = {p}
                      AND (expires_at_utc = '' OR expires_at_utc > {p})
                    """,
                    (self._team_id, caller.request_id, resource_key, scope, NoteState.ACTIVE.value, now_iso),
                ).fetchone()
                existing_count = int(count_row[0]) if count_row is not None else 0
                if existing_count >= NOTE_MAX_PER_KEY_PER_REQUEST:
                    raise _CommandRefusal(
                        _message_reply(
                            "limit_reached",
                            f"This request already left the maximum {NOTE_MAX_PER_KEY_PER_REQUEST} notes on {resource_key}.",
                        )
                    )

                note_id = new_id("note")
                conn.execute(
                    f"""
                    INSERT INTO {RESOURCE_NOTES_TABLE} (
                        team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id,
                        agent_id, task_id, text, written_at_utc, expires_at_utc, state
                    ) VALUES ({', '.join(p for _ in range(13))})
                    """,
                    (
                        self._team_id,
                        note_id,
                        resource_key,
                        scope,
                        caller.request_id,
                        caller.root_task_id,
                        caller.person_id,
                        caller.agent_id,
                        caller.task_id,
                        raw_text,
                        now_iso,
                        "",
                        NoteState.ACTIVE.value,
                    ),
                )

                reply = _validate_reply(
                    _NOTE_REPLY,
                    {
                        "outcome": "ok",
                        "note_id": note_id,
                        "written_at": _wire_ts(now),
                    },
                )
                once.outcome.save(conn, dialect, reply)
                conn.commit()
                return reply

        return once.run(attempt, lambda err: self._refusal_for(kind, err))

    # -- shared_work.wait (CP6) --------------------------------------------------------

    def _format_own_seen_claim(self, overlap: OverlappingClaim) -> dict[str, Any]:
        claim = overlap.claim
        return {
            "claim_id": claim.claim_id,
            "resource": overlap.resource_key,
            "relation": overlap.relation,
            "ends_at": _wire_ts(claim.ends_at_utc),
            "holder": {
                "whose": "this_request",
                "agent": claim.agent_id,
                "reason": _clean_reason(claim.reason),
            },
        }

    def _load_root_trees_and_activity(
        self,
        root_ids: Sequence[str],
    ) -> tuple[dict[str, RootTree], dict[str, Any]]:
        """Read open custody trees and activity snapshots outside ``lock_team_coordination`` (F15)."""

        unique_roots = sorted({str(r).strip() for r in root_ids if str(r or "").strip()})
        trees_by_root: dict[str, RootTree] = {}
        activities_by_root: dict[str, Any] = {}
        if not unique_roots:
            return trees_by_root, activities_by_root
        custody_rows = self._custody.list_by_root_tasks(self._team_id, unique_roots, open_only=True)
        grouped: dict[str, list[TeamTaskCustodyRecord]] = {}
        for row in custody_rows:
            grouped.setdefault(row.root_task_id, []).append(row)
        for rid, rows_for_root in grouped.items():
            root_row = next((r for r in rows_for_root if r.task_id == rid), None)
            if root_row is None:
                root_row = max(rows_for_root, key=lambda r: r.updated_at)
            trees_by_root[rid] = RootTree(root_task_id=rid, root_row=root_row, rows=rows_for_root)
        if self._activity is not None and trees_by_root:
            activities_by_root = self._activity.read_roots(list(trees_by_root.values()))
        return trees_by_root, activities_by_root

    def _is_request_waiting_for_person(
        self,
        conn: Any,
        dialect: SqlDialect,
        *,
        request_id: str,
        root_task_id: str,
        now: datetime,
        preloaded: Optional[tuple[dict[str, RootTree], dict[str, Any]]] = None,
    ) -> bool:
        """Whether ``request_id`` is currently in derived ``waiting_for_person`` state."""

        p = dialect.bind
        now_iso = format_storage_utc(now)
        waiting_row = conn.execute(
            f"""
            SELECT 1 FROM {WORK_WAITS_TABLE}
            WHERE team_id = {p} AND request_id = {p} AND state = {p} AND ends_by_utc > {p}
            LIMIT 1
            """,
            (self._team_id, request_id, WaitState.WAITING.value, now_iso),
        ).fetchone()
        waiting_req_ids = {request_id} if waiting_row is not None else set()

        rid = root_task_id or request_id
        if preloaded is not None:
            trees_by_root, activities_by_root = preloaded
        else:
            trees_by_root, activities_by_root = self._load_root_trees_and_activity([rid])

        return (
            self._derive_request_state(
                request_id=request_id,
                root_task_id=rid,
                waiting_request_ids=waiting_req_ids,
                trees_by_root=trees_by_root,
                activities_by_root=activities_by_root,
            )
            == "waiting_for_person"
        )

    def _handle_wait(
        self,
        verified: VerifiedFrame,
        caller: RootTaskCaller,
        body: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.wait"
        once = self._once(verified, caller, kind=kind)
        stored = once.stored_reply()
        if stored is not None:
            return stored

        on_obj = body.on
        target_type = str(on_obj.type or "")
        if target_type == "resource":
            return self._handle_wait_resource(once, caller, on_obj)
        if target_type == "request":
            return self._handle_wait_request(once, caller, on_obj)
        return once.final(
            _validate_reply(_WAIT_REPLY, _message_reply("invalid_request", f"Unknown wait target type {target_type!r}."))
        )

    def _handle_wait_resource(
        self,
        once: CommandOnce,
        caller: RootTaskCaller,
        on_obj: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.wait"
        raw_resource = on_obj.resource
        resource_key = safe_validate_resource_key(raw_resource) if isinstance(raw_resource, str) else None
        if resource_key is None:
            return once.final(
                _validate_reply(_WAIT_REPLY, _message_reply("invalid_request", f"Invalid resource key {raw_resource!r}."))
            )
        raw_reason_val = on_obj.reason
        reason = raw_reason_val.strip() if isinstance(raw_reason_val, str) else ""
        if not reason or len(reason) > 500:
            return once.final(
                _validate_reply(_WAIT_REPLY, _message_reply("invalid_request", "reason must be 1 to 500 characters."))
            )
        scan = self._sensitive_content.scan(reason)
        if scan.is_blocked:
            return once.final(
                _validate_reply(
                    _WAIT_REPLY,
                    _message_reply("sensitive_content", short_text(scan.blocked_message(), max_len=500)),
                )
            )

        now = _utc(self._clock())
        dialect = self._repository.dialect

        def attempt() -> dict[str, Any]:
            with self._repository.connect() as conn:
                # Access first (outside write lock): waiting on a resource grants a WRITE claim.
                refusal = self._check_resource_access(conn, dialect, caller, resource_key, level=AccessLevel.WRITE)
                if refusal is not None:
                    raise _CommandRefusal(refusal)

                # F15: Preload blocking holders' custody/activity outside lock_team_coordination.
                scope_preview = person_scope_for_key(resource_key, caller.person_id)
                pre_overlaps = find_overlapping_claims(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    resource_key=resource_key,
                    person_scope=scope_preview,
                    now=now,
                )
                pre_root_ids = [
                    oc.claim.root_task_id or oc.claim.request_id
                    for oc in pre_overlaps
                    if caller.person_id and oc.claim.person_id == caller.person_id and oc.claim.request_id != caller.request_id
                ]
                preloaded = self._load_root_trees_and_activity(pre_root_ids) if pre_root_ids else None

                conn.begin_write()
                lock_team_coordination(conn, dialect, self._team_id)
                once.outcome.raise_if_stored(conn, dialect)

                if self._caller_request_closed(conn, dialect, caller):
                    raise _CommandRefusal(_message_reply("request_closed", "This request has already ended."))

                scope = person_scope_for_key(resource_key, caller.person_id)
                # C10/C19: read-only record existence check under lock_team_coordination (no store locks).
                if not record_exists_readonly(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    resource_key=resource_key,
                    person_scope=scope,
                    now=now,
                ):
                    raise _CommandRefusal(
                        _message_reply("not_found", f"Record {resource_key} does not exist or has been removed.")
                    )

                overlaps = find_overlapping_claims(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    resource_key=resource_key,
                    person_scope=scope,
                    now=now,
                )
                # Step 1 (Contract README): holds_claim when this request holds a live claim on/above/under it.
                own_overlaps = [oc for oc in overlaps if oc.claim.request_id == caller.request_id]
                if own_overlaps:
                    raise _CommandRefusal(
                        {
                            "outcome": "holds_claim",
                            "claims": [self._format_own_seen_claim(oc) for oc in own_overlaps[:MAX_LIST_ITEMS]],
                            "claims_total": len(own_overlaps),
                            "message": "This request already holds a live claim overlapping that resource; use, extend, or release it instead.",
                        }
                    )

                other_claims = [oc for oc in overlaps if oc.claim.request_id != caller.request_id]
                other_waits = [
                    w
                    for w in find_overlapping_waits(
                        conn,
                        dialect,
                        team_id=self._team_id,
                        resource_key=resource_key,
                        person_scope=scope,
                        now=now,
                    )
                    if w.request_id != caller.request_id
                ]
                blockers = {oc.claim.request_id for oc in other_claims} | {w.request_id for w in other_waits}
                if not blockers:
                    raise _CommandRefusal(
                        _message_reply("nothing_to_wait_for", "Nothing else currently holds or waits for that resource.")
                    )

                # Step 2 (Contract README): loop check across all blocking claims and earlier waits.
                would_loop, held_keys = detect_wait_loop(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    waiting_request_id=caller.request_id,
                    blockers=blockers,
                    now=now,
                )
                if would_loop:
                    raise _CommandRefusal(
                        {
                            "outcome": "would_loop",
                            "reason": "loop",
                            "holding": held_keys[:MAX_LIST_ITEMS],
                            "holding_total": len(held_keys),
                            "message": "Waiting here would form a loop because the blocking request waits for something you hold.",
                        }
                    )

                wait_id = new_id("wait")
                ends_by = now + WAIT_MAX_DURATION
                insert_wait_tx(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    wait_id=wait_id,
                    request_id=caller.request_id,
                    root_task_id=caller.root_task_id,
                    task_id=caller.task_id,
                    person_id=caller.person_id,
                    agent_id=caller.agent_id,
                    target_type="resource",
                    resource_key=resource_key,
                    reason=reason,
                    created_at=now,
                    ends_by=ends_by,
                )

                payload: dict[str, Any] = {
                    "outcome": "ok",
                    "wait_id": wait_id,
                    "ends_by": _wire_ts(ends_by),
                }
                # Privacy rule: holder_waiting_for_person is sent ONLY when every blocking holder is the asking person's own request.
                if (
                    caller.person_id
                    and other_claims
                    and all(oc.claim.person_id == caller.person_id for oc in other_claims)
                    and all(w.person_id == caller.person_id for w in other_waits)
                ):
                    seen_holders: set[tuple[str, str]] = {
                        (oc.claim.request_id, oc.claim.root_task_id) for oc in other_claims
                    }
                    payload["holder_waiting_for_person"] = any(
                        self._is_request_waiting_for_person(
                            conn,
                            dialect,
                            request_id=h_req,
                            root_task_id=h_root,
                            now=now,
                            preloaded=(
                                preloaded
                                if (preloaded is not None and (h_root or h_req) in pre_root_ids)
                                else None
                            ),
                        )
                        for h_req, h_root in sorted(seen_holders)
                    )

                reply = _validate_reply(_WAIT_REPLY, payload)
                once.outcome.save(conn, dialect, reply)
                conn.commit()
                return reply

        return once.run(attempt, lambda err: self._refusal_for(kind, err))

    def _handle_wait_request(
        self,
        once: CommandOnce,
        caller: RootTaskCaller,
        on_obj: Any,
    ) -> dict[str, Any]:
        kind = "shared_work.wait"
        if not caller.person_id:
            return once.final(
                _validate_reply(
                    _WAIT_REPLY,
                    _message_reply("not_allowed", "Team maintenance may wait for resources, not for requests."),
                )
            )
        raw_root = on_obj.root_task_id
        target_root_id = raw_root.strip() if isinstance(raw_root, str) else ""
        if not target_root_id:
            return once.final(_validate_reply(_WAIT_REPLY, _message_reply("invalid_request", "Missing root_task_id.")))

        now = _utc(self._clock())
        dialect = self._repository.dialect
        p = dialect.bind

        def attempt() -> dict[str, Any]:
            # F15: Preload target request custody/activity outside lock_team_coordination.
            preloaded_req = self._load_root_trees_and_activity([target_root_id])
            with self._repository.connect() as conn:
                conn.begin_write()
                lock_team_coordination(conn, dialect, self._team_id)
                once.outcome.raise_if_stored(conn, dialect)

                if self._caller_request_closed(conn, dialect, caller):
                    raise _CommandRefusal(_message_reply("request_closed", "This request has already ended."))

                if target_root_id in (caller.root_task_id, caller.request_id):
                    raise _CommandRefusal(
                        {
                            "outcome": "would_loop",
                            "reason": "own_request",
                            "holding": [],
                            "holding_total": 0,
                            "message": "A request cannot wait for itself.",
                        }
                    )

                row = conn.execute(
                    f"""
                    SELECT request_id, root_task_id, state
                    FROM {CHANGE_REQUESTS_TABLE}
                    WHERE team_id = {p} AND person_id = {p}
                      AND (root_task_id = {p} OR request_id = {p})
                    LIMIT 1
                    """,
                    (self._team_id, caller.person_id, target_root_id, target_root_id),
                ).fetchone()
                if row is None:
                    raise _CommandRefusal(_message_reply("not_found", "No running request with that id was found for you."))
                target_req_id = str(row[0])
                resolved_root = str(row[1] or target_req_id)
                target_state = str(row[2])

                if target_req_id == caller.request_id:
                    raise _CommandRefusal(
                        {
                            "outcome": "would_loop",
                            "reason": "own_request",
                            "holding": [],
                            "holding_total": 0,
                            "message": "A request cannot wait for itself.",
                        }
                    )
                if target_state != RequestState.OPEN.value:
                    raise _CommandRefusal(_message_reply("nothing_to_wait_for", "That request has already finished."))

                would_loop, held_keys = detect_wait_loop(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    waiting_request_id=caller.request_id,
                    blockers={target_req_id},
                    now=now,
                )
                if would_loop:
                    raise _CommandRefusal(
                        {
                            "outcome": "would_loop",
                            "reason": "loop",
                            "holding": held_keys[:MAX_LIST_ITEMS],
                            "holding_total": len(held_keys),
                            "message": "Waiting for that request would form a loop because it waits for something you hold.",
                        }
                    )

                wait_id = new_id("wait")
                ends_by = now + WAIT_MAX_DURATION
                insert_wait_tx(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    wait_id=wait_id,
                    request_id=caller.request_id,
                    root_task_id=caller.root_task_id,
                    task_id=caller.task_id,
                    person_id=caller.person_id,
                    agent_id=caller.agent_id,
                    target_type="request",
                    target_root_task_id=resolved_root,
                    target_request_id=target_req_id,
                    created_at=now,
                    ends_by=ends_by,
                )

                holder_waiting = self._is_request_waiting_for_person(
                    conn,
                    dialect,
                    request_id=target_req_id,
                    root_task_id=resolved_root,
                    now=now,
                    preloaded=preloaded_req if resolved_root == target_root_id else None,
                )
                reply = _validate_reply(
                    _WAIT_REPLY,
                    {
                        "outcome": "ok",
                        "wait_id": wait_id,
                        "ends_by": _wire_ts(ends_by),
                        "holder_waiting_for_person": holder_waiting,
                    },
                )
                once.outcome.save(conn, dialect, reply)
                conn.commit()
                return reply

        return once.run(attempt, lambda err: self._refusal_for(kind, err))

    # -- Custody lifecycle hooks (C01, C02, C27) ---------------------------------------

    def on_request_ended(self, *, request_id: str = "", root_task_id: str = "") -> dict[str, int]:
        """End all claims, start 1-day note TTL, cancel waits, and wake waiters when a root task ends (C01, C27)."""

        now = _utc(self._clock())
        with self._repository.connect() as conn:
            conn.begin_write()
            stats = end_request_coordination_tx(
                conn,
                self._repository.dialect,
                team_id=self._team_id,
                request_id=request_id,
                root_task_id=root_task_id,
                now=now,
            )
            conn.commit()
        if stats.get("grants_made") or stats.get("request_waiters_woken"):
            self._signal_wake()
        return stats

    def on_task_wait_ended(self, *, task_id: str) -> dict[str, int]:
        """Cancel waits (and any un-delivered grants) when a task stops, ends, moves, or is handed back (C02)."""

        now = _utc(self._clock())
        with self._repository.connect() as conn:
            conn.begin_write()
            stats = cancel_task_waits_tx(
                conn,
                self._repository.dialect,
                team_id=self._team_id,
                task_id=task_id,
                now=now,
            )
            conn.commit()
        if stats.get("grants_made"):
            self._signal_wake()
        return stats

    # -- Expiry sweep, startup reconciliation, and wait.ended outbox publisher ---------

    def _sweep_due_sync(self, *, reconcile_on_startup: bool = False) -> dict[str, int]:
        """Expire due claims/waits and run FIFO grants in one serialized transaction."""

        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind

        claims_expired = 0
        waits_expired = 0
        request_waiters_reconciled = 0
        freed_resources: list[tuple[str, str]] = []

        # F8/F15: Preload external custody and activity data OUTSIDE lock_team_coordination.
        preloaded_req_targets: Optional[tuple[dict[str, RootTree], dict[str, Any]]] = None
        preloaded_req_root_ids: set[str] = set()
        terminal_claim_roots: set[str] = set()
        wait_task_custody: dict[str, TeamTaskCustodyRecord] = {}

        with self._repository.connect() as pre_conn:
            due_req_rows = pre_conn.execute(
                f"""
                SELECT DISTINCT target_root_task_id, target_request_id
                FROM {WORK_WAITS_TABLE}
                WHERE team_id = {p} AND state = {p} AND target_type = 'request' AND ends_by_utc <= {p}
                """,
                (self._team_id, WaitState.WAITING.value, now_iso),
            ).fetchall()
            preloaded_req_root_ids = {
                str(r[0] or r[1] or "").strip() for r in due_req_rows if str(r[0] or r[1] or "").strip()
            }
            startup_claim_roots: set[str] = set()
            startup_wait_tasks: set[str] = set()
            if reconcile_on_startup:
                claim_root_rows = pre_conn.execute(
                    f"""
                    SELECT DISTINCT root_task_id, request_id FROM {WORK_CLAIMS_TABLE}
                    WHERE team_id = {p} AND state = {p} AND ends_at_utc > {p}
                    """,
                    (self._team_id, ClaimState.ACTIVE.value, now_iso),
                ).fetchall()
                startup_claim_roots = {
                    str(r[0] or r[1] or "").strip() for r in claim_root_rows if str(r[0] or r[1] or "").strip()
                }
                wait_task_rows = pre_conn.execute(
                    f"""
                    SELECT DISTINCT task_id FROM {WORK_WAITS_TABLE}
                    WHERE team_id = {p} AND state = {p} AND ends_by_utc > {p}
                    """,
                    (self._team_id, WaitState.WAITING.value, now_iso),
                ).fetchall()
                startup_wait_tasks = {str(r[0]).strip() for r in wait_task_rows if str(r[0] or "").strip()}

        if preloaded_req_root_ids:
            preloaded_req_targets = self._load_root_trees_and_activity(sorted(preloaded_req_root_ids))
        if reconcile_on_startup:
            for root_id in sorted(startup_claim_roots):
                rec = self._custody.get(self._team_id, root_id)
                if rec is not None and rec.is_terminal:
                    terminal_claim_roots.add(root_id)
            for task_id in sorted(startup_wait_tasks):
                rec = self._custody.get(self._team_id, task_id)
                if rec is not None:
                    wait_task_custody[task_id] = rec

        with self._repository.connect() as conn:
            conn.begin_write()
            lock_team_coordination(conn, dialect, self._team_id)

            # 1. Expire active claims whose ends_at_utc <= now.
            exp_claims = conn.execute(
                f"""
                SELECT claim_id, ends_at_utc FROM {WORK_CLAIMS_TABLE}
                WHERE team_id = {p} AND state = {p} AND ends_at_utc <= {p}
                """,
                (self._team_id, ClaimState.ACTIVE.value, now_iso),
            ).fetchall()
            for crow in exp_claims:
                cid, ends_str = str(crow[0]), str(crow[1])
                rrows = conn.execute(
                    f"SELECT resource_key, person_scope FROM {WORK_CLAIM_RESOURCES_TABLE} "
                    f"WHERE team_id = {p} AND claim_id = {p} AND state = {p}",
                    (self._team_id, cid, ClaimState.ACTIVE.value),
                ).fetchall()
                for rr in rrows:
                    freed_resources.append((str(rr[0]), str(rr[1])))
                conn.execute(
                    f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} "
                    f"WHERE team_id = {p} AND claim_id = {p}",
                    (ClaimState.ENDED.value, ends_str, self._team_id, cid),
                )
                conn.execute(
                    f"UPDATE {WORK_CLAIM_RESOURCES_TABLE} SET state = {p} "
                    f"WHERE team_id = {p} AND claim_id = {p}",
                    (ClaimState.ENDED.value, self._team_id, cid),
                )
                claims_expired += 1

            # 2. Expire waiting waits whose ends_by_utc <= now (why='limit_reached').
            exp_waits = conn.execute(
                f"""
                SELECT wait_id, root_task_id, task_id, agent_id, target_type, resource_key,
                       person_scope, target_root_task_id, target_request_id
                FROM {WORK_WAITS_TABLE}
                WHERE team_id = {p} AND state = {p} AND ends_by_utc <= {p}
                ORDER BY seq ASC
                """,
                (self._team_id, WaitState.WAITING.value, now_iso),
            ).fetchall()
            for wrow in exp_waits:
                wid, w_root, w_task, w_agent, ttype, rkey, pscope, t_root, t_req = (
                    str(wrow[0]),
                    str(wrow[1]),
                    str(wrow[2]),
                    str(wrow[3]),
                    str(wrow[4]),
                    str(wrow[5]),
                    str(wrow[6]),
                    str(wrow[7]),
                    str(wrow[8]),
                )
                conn.execute(
                    f"""
                    UPDATE {WORK_WAITS_TABLE}
                    SET state = {p}, ended_why = 'limit_reached', ended_at_utc = {p}
                    WHERE team_id = {p} AND wait_id = {p}
                    """,
                    (WaitState.ENDED.value, now_iso, self._team_id, wid),
                )
                if ttype == "resource":
                    if rkey:
                        freed_resources.append((rkey, pscope))
                    still_val = "claimed"
                else:
                    target_rid = t_root or t_req
                    still_val = (
                        "waiting_for_person"
                        if self._is_request_waiting_for_person(
                            conn,
                            dialect,
                            request_id=t_req or t_root,
                            root_task_id=target_rid,
                            now=now,
                            preloaded=(
                                preloaded_req_targets
                                if (preloaded_req_targets is not None and target_rid in preloaded_req_root_ids)
                                else None
                            ),
                        )
                        else "running"
                    )
                ended_payload = json.dumps(
                    {"why": "limit_reached", "still": still_val},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                conn.execute(
                    f"""
                    INSERT INTO {PENDING_WAIT_ENDS_TABLE} (
                        team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
                    ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, '')
                    ON CONFLICT (team_id, wait_id) DO NOTHING
                    """,
                    (self._team_id, wid, w_root, w_task, w_agent, ended_payload, now_iso),
                )
                waits_expired += 1

            # 3. Startup reconciliation (§8, F8): end claims of closed/terminal requests, cancel waits of
            #    closed requests or tasks no longer held by the waiting agent, end active record: claims/waits
            #    whose record expired during downtime, wake waits on closed target requests, and run FIFO grants.
            if reconcile_on_startup:
                # 3a. End orphaned active claims whose change_requests row is closed or root custody is terminal.
                active_claims = conn.execute(
                    f"""
                    SELECT c.claim_id, c.request_id, c.root_task_id, cr.state
                    FROM {WORK_CLAIMS_TABLE} c
                    LEFT JOIN {CHANGE_REQUESTS_TABLE} cr
                      ON cr.team_id = c.team_id AND cr.request_id = c.request_id
                    WHERE c.team_id = {p} AND c.state = {p} AND c.ends_at_utc > {p}
                    """,
                    (self._team_id, ClaimState.ACTIVE.value, now_iso),
                ).fetchall()
                for crow in active_claims:
                    cid, _c_req, c_root, cr_state = (
                        str(crow[0]),
                        str(crow[1]),
                        str(crow[2] or crow[1]),
                        str(crow[3]) if crow[3] is not None else None,
                    )
                    if (cr_state is not None and cr_state != RequestState.OPEN.value) or (
                        c_root in terminal_claim_roots
                    ):
                        rrows = conn.execute(
                            f"SELECT resource_key, person_scope FROM {WORK_CLAIM_RESOURCES_TABLE} "
                            f"WHERE team_id = {p} AND claim_id = {p} AND state = {p}",
                            (self._team_id, cid, ClaimState.ACTIVE.value),
                        ).fetchall()
                        for rr in rrows:
                            freed_resources.append((str(rr[0]), str(rr[1])))
                        conn.execute(
                            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} "
                            f"WHERE team_id = {p} AND claim_id = {p}",
                            (ClaimState.ENDED.value, now_iso, self._team_id, cid),
                        )
                        conn.execute(
                            f"UPDATE {WORK_CLAIM_RESOURCES_TABLE} SET state = {p} "
                            f"WHERE team_id = {p} AND claim_id = {p}",
                            (ClaimState.ENDED.value, self._team_id, cid),
                        )
                        claims_expired += 1

                # 3b. Cancel WAITING waits whose own request is closed or whose task is no longer held by wait.agent_id.
                open_waits = conn.execute(
                    f"""
                    SELECT w.wait_id, w.task_id, w.agent_id, w.target_type, w.resource_key, w.person_scope, cr.state
                    FROM {WORK_WAITS_TABLE} w
                    LEFT JOIN {CHANGE_REQUESTS_TABLE} cr
                      ON cr.team_id = w.team_id AND cr.request_id = w.request_id
                    WHERE w.team_id = {p} AND w.state = {p} AND w.ends_by_utc > {p}
                    ORDER BY w.seq ASC
                    """,
                    (self._team_id, WaitState.WAITING.value, now_iso),
                ).fetchall()
                for ow in open_waits:
                    wid, w_task, w_agent, ttype, rkey, pscope = (
                        str(ow[0]),
                        str(ow[1]),
                        str(ow[2]),
                        str(ow[3]),
                        str(ow[4]),
                        str(ow[5]),
                    )
                    cr_state = str(ow[6]) if ow[6] is not None else None
                    cust_rec = wait_task_custody.get(w_task)
                    task_lost_holder = cust_rec is not None and (
                        cust_rec.state != STATE_CLAIMED or cust_rec.holder_agent_id != w_agent
                    )
                    if (cr_state is not None and cr_state != RequestState.OPEN.value) or task_lost_holder:
                        conn.execute(
                            f"""
                            UPDATE {WORK_WAITS_TABLE}
                            SET state = {p}, ended_why = 'cancelled', ended_at_utc = {p}
                            WHERE team_id = {p} AND wait_id = {p}
                            """,
                            (WaitState.ENDED.value, now_iso, self._team_id, wid),
                        )
                        if ttype == "resource" and rkey:
                            freed_resources.append((rkey, pscope))

                # 3c. End active record: claims/waits whose backing record disappeared or expired during downtime.
                record_keys_to_check: set[tuple[str, str]] = set()
                active_rec_claims = conn.execute(
                    f"""
                    SELECT DISTINCT resource_key, person_scope FROM {WORK_CLAIM_RESOURCES_TABLE}
                    WHERE team_id = {p} AND state = {p} AND ends_at_utc > {p}
                      AND resource_key LIKE 'record:%'
                    """,
                    (self._team_id, ClaimState.ACTIVE.value, now_iso),
                ).fetchall()
                for ar in active_rec_claims:
                    record_keys_to_check.add((str(ar[0]), str(ar[1])))
                active_rec_waits = conn.execute(
                    f"""
                    SELECT DISTINCT resource_key, person_scope FROM {WORK_WAITS_TABLE}
                    WHERE team_id = {p} AND state = {p} AND target_type = 'resource' AND ends_by_utc > {p}
                      AND resource_key LIKE 'record:%'
                    """,
                    (self._team_id, WaitState.WAITING.value, now_iso),
                ).fetchall()
                for aw in active_rec_waits:
                    record_keys_to_check.add((str(aw[0]), str(aw[1])))
                for rkey, pscope in sorted(record_keys_to_check):
                    if not record_exists_readonly(
                        conn,
                        dialect,
                        team_id=self._team_id,
                        resource_key=rkey,
                        person_scope=pscope,
                        now=now,
                    ):
                        on_record_removed(
                            conn,
                            dialect,
                            team_id=self._team_id,
                            resource_key=rkey,
                            person_scope=pscope,
                            now=now,
                        )

                # 3d. Reconcile remaining WAITING target_type='request' waits whose target request is already closed.
                req_waits = conn.execute(
                    f"""
                    SELECT w.wait_id, w.root_task_id, w.task_id, w.agent_id, w.target_root_task_id, w.target_request_id
                    FROM {WORK_WAITS_TABLE} w
                    LEFT JOIN {CHANGE_REQUESTS_TABLE} cr
                      ON cr.team_id = w.team_id AND cr.request_id = w.target_request_id
                    WHERE w.team_id = {p} AND w.state = {p} AND w.target_type = 'request'
                      AND (cr.state IS NULL OR cr.state <> {p})
                    ORDER BY w.seq ASC
                    """,
                    (self._team_id, WaitState.WAITING.value, RequestState.OPEN.value),
                ).fetchall()
                for rw in req_waits:
                    wid, w_root, w_task, w_agent, t_root, t_req = (
                        str(rw[0]),
                        str(rw[1]),
                        str(rw[2]),
                        str(rw[3]),
                        str(rw[4]),
                        str(rw[5]),
                    )
                    conn.execute(
                        f"""
                        UPDATE {WORK_WAITS_TABLE}
                        SET state = {p}, ended_why = 'request_ended', ended_at_utc = {p}
                        WHERE team_id = {p} AND wait_id = {p}
                        """,
                        (WaitState.ENDED.value, now_iso, self._team_id, wid),
                    )
                    ended_payload = json.dumps(
                        {"why": "request_ended", "other_root_task_id": t_root or t_req},
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    conn.execute(
                        f"""
                        INSERT INTO {PENDING_WAIT_ENDS_TABLE} (
                            team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc
                        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, '')
                        ON CONFLICT (team_id, wait_id) DO NOTHING
                        """,
                        (self._team_id, wid, w_root, w_task, w_agent, ended_payload, now_iso),
                    )
                    request_waiters_reconciled += 1

                pending_res_rows = conn.execute(
                    f"""
                    SELECT DISTINCT resource_key, person_scope FROM {WORK_WAITS_TABLE}
                    WHERE team_id = {p} AND state = {p} AND target_type = 'resource' AND ends_by_utc > {p}
                    """,
                    (self._team_id, WaitState.WAITING.value, now_iso),
                ).fetchall()
                for pr in pending_res_rows:
                    freed_resources.append((str(pr[0]), str(pr[1])))

            grants = grant_eligible_waits_tx(
                conn,
                dialect,
                team_id=self._team_id,
                freed_resources=freed_resources,
                now=now,
            )
            conn.commit()

        return {
            "claims_expired": claims_expired,
            "waits_expired": waits_expired,
            "request_waiters_reconciled": request_waiters_reconciled,
            "grants_made": len(grants),
        }

    def _release_no_holder_pending_wait_sync(
        self,
        *,
        wait_id: str,
        task_id: str,
        recorded_agent_id: str,
        custody_state: str,
        ended_obj: Mapping[str, Any],
    ) -> int:
        """C02: release a granted claim whose waiting task has no matching live holder and re-run FIFO granter."""

        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind

        with self._repository.connect() as conn:
            conn.begin_write()
            lock_team_coordination(conn, dialect, self._team_id)

            freed: list[tuple[str, str]] = []
            if ended_obj.get("why") == "claim_granted":
                claim_id = str((ended_obj.get("claim") or {}).get("claim_id") or "")
                if claim_id:
                    crow = conn.execute(
                        f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = {p} AND claim_id = {p}",
                        (self._team_id, claim_id),
                    ).fetchone()
                    if crow is not None and str(crow[0]) == ClaimState.ACTIVE.value:
                        rrows = conn.execute(
                            f"SELECT resource_key, person_scope FROM {WORK_CLAIM_RESOURCES_TABLE} "
                            f"WHERE team_id = {p} AND claim_id = {p}",
                            (self._team_id, claim_id),
                        ).fetchall()
                        for rr in rrows:
                            freed.append((str(rr[0]), str(rr[1])))
                        conn.execute(
                            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} "
                            f"WHERE team_id = {p} AND claim_id = {p}",
                            (ClaimState.ENDED.value, now_iso, self._team_id, claim_id),
                        )
                        conn.execute(
                            f"UPDATE {WORK_CLAIM_RESOURCES_TABLE} SET state = {p} "
                            f"WHERE team_id = {p} AND claim_id = {p}",
                            (ClaimState.ENDED.value, self._team_id, claim_id),
                        )
                        self._logger.info(
                            "Released granted shared-work claim because waiting task has no matching live holder. "
                            "event=shared_work_grant_released_no_holder team=%s wait_id=%s task_id=%s "
                            "claim_id=%s recorded_agent=%s custody_state=%s",
                            self._team_id,
                            wait_id,
                            task_id,
                            claim_id,
                            recorded_agent_id,
                            custody_state,
                        )

            conn.execute(
                f"DELETE FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND wait_id = {p}",
                (self._team_id, wait_id),
            )
            grants = grant_eligible_waits_tx(
                conn,
                dialect,
                team_id=self._team_id,
                freed_resources=freed,
                now=now,
            )
            conn.commit()
            return len(grants)

    def _mark_pending_wait_published_sync(self, wait_id: str) -> None:
        now_iso = format_storage_utc(_utc(self._clock()))
        dialect = self._repository.dialect
        p = dialect.bind
        with self._repository.connect() as conn:
            conn.begin_write()
            conn.execute(
                f"UPDATE {PENDING_WAIT_ENDS_TABLE} SET published_at_utc = {p} "
                f"WHERE team_id = {p} AND wait_id = {p} AND published_at_utc = ''",
                (now_iso, self._team_id, wait_id),
            )
            conn.commit()

    def _list_unpublished_wait_ends_sync(self) -> list[Any]:
        with self._repository.connect() as conn:
            return list_pending_wait_ends(conn, self._repository.dialect, team_id=self._team_id)

    async def flush_pending_wait_ends(self) -> dict[str, int]:
        """Publish staged ``wait.ended`` frames to each holder's ``work.control.<agent>`` via durable outbox (C02)."""

        published = 0
        released_no_holder = 0
        outbox = self._outbox_fn() if self._outbox_fn is not None else None
        installation = self._installation_fn() if self._installation_fn is not None else None

        # Loop so that releasing an unheld grant (C02) immediately publishes the next waiter's grant in the same pass.
        for _ in range(32):
            pending = await asyncio.to_thread(self._list_unpublished_wait_ends_sync)
            if not pending:
                break
            progressed = False
            for entry in pending:
                ended_obj = entry.ended if isinstance(entry.ended, dict) else {}
                custody_row = await asyncio.to_thread(self._custody.get, self._team_id, entry.task_id)
                has_matching_holder = False
                custody_state = "untracked"
                if custody_row is not None:
                    custody_state = str(custody_row.state)
                    has_matching_holder = (
                        custody_row.state == STATE_CLAIMED
                        and custody_row.holder_agent_id == entry.agent_id
                    )
                elif entry.task_id == entry.root_task_id and bool(entry.agent_id):
                    has_matching_holder = True

                if not has_matching_holder:
                    await asyncio.to_thread(
                        self._release_no_holder_pending_wait_sync,
                        wait_id=entry.wait_id,
                        task_id=entry.task_id,
                        recorded_agent_id=entry.agent_id,
                        custody_state=custody_state,
                        ended_obj=ended_obj if isinstance(ended_obj, dict) else {},
                    )
                    released_no_holder += 1
                    progressed = True
                    continue

                if outbox is None or not installation:
                    continue

                body = _validate_reply(
                    _WAIT_ENDED_BODY,
                    {
                        "wait_id": entry.wait_id,
                        "root_task_id": entry.root_task_id,
                        "task_id": entry.task_id,
                        "ended": ended_obj,
                    },
                )
                await outbox.enqueue_and_publish(
                    kind=_WAIT_ENDED_KIND,
                    team=self._team_id,
                    body=body,
                    audience={
                        "installation": installation,
                        "team": self._team_id,
                        "target": "agent",
                        "id": entry.agent_id,
                    },
                    correlation={
                        "wait_id": entry.wait_id,
                        "task_id": entry.task_id,
                        "root_task_id": entry.root_task_id,
                        "holder": entry.agent_id,
                    },
                    deduplicate_unsent=True,
                )
                await asyncio.to_thread(self._mark_pending_wait_published_sync, entry.wait_id)
                published += 1
                progressed = True
            if not progressed:
                break

        return {"published": published, "released_no_holder": released_no_holder}

    async def reconcile_and_flush(self, *, reconcile_on_startup: bool = False) -> dict[str, int]:
        """Run one sweep/reconciliation pass followed by durable ``wait.ended`` outbox publication."""

        sweep_stats = await asyncio.to_thread(self._sweep_due_sync, reconcile_on_startup=reconcile_on_startup)
        flush_stats = await self.flush_pending_wait_ends()
        return {**sweep_stats, **flush_stats}

    def _next_sleep_seconds(self, made_progress: bool) -> float:
        now = _utc(self._clock())
        dialect = self._repository.dialect
        p = dialect.bind
        deadlines: list[datetime] = []
        with self._repository.connect() as conn:
            crow = conn.execute(
                f"SELECT MIN(ends_at_utc) FROM {WORK_CLAIMS_TABLE} WHERE team_id = {p} AND state = {p}",
                (self._team_id, ClaimState.ACTIVE.value),
            ).fetchone()
            if crow is not None and crow[0]:
                deadlines.append(parse_utc(str(crow[0])))
            wrow = conn.execute(
                f"SELECT MIN(ends_by_utc) FROM {WORK_WAITS_TABLE} WHERE team_id = {p} AND state = {p}",
                (self._team_id, WaitState.WAITING.value),
            ).fetchone()
            if wrow is not None and wrow[0]:
                deadlines.append(parse_utc(str(wrow[0])))
            prow = conn.execute(
                f"SELECT 1 FROM {PENDING_WAIT_ENDS_TABLE} WHERE team_id = {p} AND published_at_utc = '' LIMIT 1",
                (self._team_id,),
            ).fetchone()
            if prow is not None:
                return 0.05 if made_progress else self._poll_interval_seconds
        if not deadlines:
            return self._poll_interval_seconds
        earliest = min(deadlines)
        remaining = (earliest - now).total_seconds()
        if remaining <= 0 and not made_progress:
            return self._poll_interval_seconds
        return min(self._poll_interval_seconds, max(0.05, remaining))


__all__ = [
    "SHARED_WORK_KINDS",
    "SHARED_WORK_READ_KINDS",
    "SHARED_WORK_WRITE_KINDS",
    "SIDE_BY_SIDE_KINDS",
    "SharedWorkOperations",
    "detect_wait_loop",
]
