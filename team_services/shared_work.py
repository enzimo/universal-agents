"""Team-services shared-work coordination operations on ``svc.team`` (Phase 4 Step 8, A2).

Implements the protocol 1 ``shared_work.*`` family against ``storage.coordination_repository``:
- CP4 (read operations): ``shared_work.count``, ``shared_work.list``, ``shared_work.check``,
  with strict sender/session/authority/custody verification, resource-key validation,
  per-resource privacy and access enforcement (Revision 5, §7.3 & §7.7), derived request
  states (C04, keeping ``change_requests.state`` strictly ``open|stopped|ended``), and
  exact wait-graph loop detection for ``can_wait``.
- CP5-CP6 add the mutating operations (``claim``, ``extend``, ``release``, ``note``, ``wait``),
  the FIFO claim granter, durable ``wait.ended`` delivery, startup reconciliation, and the
  earliest-deadline wake loop on the same module.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, cast

from access_control.decisions import AccessService
from access_control.entities import AGENT_ROLE_WORKER, AgentPrincipal, PersonPrincipal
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
from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ClassificationSource,
    OperationResolutionV1,
)
from custom_messages.wire.authority_bindings import is_schedule_permit_binding
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model
from custom_messages.wire.ids import AGENT_ID
from storage.change_ledger import CHANGE_REQUESTS_TABLE, RequestState
from storage.coordination_repository import (
    CHANGE_REQUESTS_KIND_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
    CHANGE_REQUESTS_TITLE_COLUMN,
    MAX_LIST_ITEMS,
    MAX_RESOURCES_PER_CALL,
    RESOURCE_NOTES_TABLE,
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
    count_person_work,
    find_overlapping_claims,
    find_overlapping_waits,
    format_storage_utc,
    is_file_key,
    is_person_space_key,
    list_resource_notes,
    parse_utc,
    person_scope_for_key,
    resources_overlap,
    safe_validate_resource_key,
)
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.team_custody_repository import (
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from team_services.people import CommandPerson
from team_services.service import OperationFamily
from team_services.task_activity import RootTree, TaskActivityReader, custody_progress_state
from team_services.wire_helpers import message_reply as _message_reply, short_text, utc as _utc

_LOGGER = logging.getLogger(__name__)

SHARED_WORK_READ_KINDS: tuple[str, ...] = (
    "shared_work.count",
    "shared_work.list",
    "shared_work.check",
)
SHARED_WORK_KINDS: tuple[str, ...] = SHARED_WORK_READ_KINDS
SIDE_BY_SIDE_KINDS: frozenset[str] = frozenset(SHARED_WORK_READ_KINDS)

_AGENT_HOST_ROLES = frozenset({"lead_host", "worker_host"})
_VALID_REQUEST_KINDS = frozenset(k.value for k in RequestKind)
_FALLBACK_TITLE = "Running request"
_FALLBACK_REASON = "Working on resource"
_RUNTIME_ERROR_TEXT = "Shared-work coordination request failed; try again in a moment."

_COUNT_REPLY = body_model("shared_work.count.reply")[0]
_LIST_REPLY = body_model("shared_work.list.reply")[0]
_CHECK_REPLY = body_model("shared_work.check.reply")[0]


@dataclass(frozen=True)
class _Caller:
    """Verified caller identity extracted from a protocol 1 frame + custody check."""

    agent_id: str
    agent_type: str
    task_id: str
    root_task_id: str
    request_id: str
    person_id: str  # empty for team maintenance
    person: Optional[CommandPerson]
    schedule_id: Optional[str]


def _validate_reply(adapter: Any, payload: dict[str, Any]) -> dict[str, Any]:
    validated = adapter.validate_python(payload)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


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


def _parse_claim_resources(raw_json: str) -> list[str]:
    try:
        parsed = json.loads(raw_json or "[]")
    except (TypeError, ValueError):
        return []
    return [str(item) for item in parsed if isinstance(item, str)]


def _row_to_claim(row: Any) -> ClaimRecord:
    return ClaimRecord(
        team_id=str(row[0]),
        claim_id=str(row[1]),
        request_id=str(row[2]),
        root_task_id=str(row[3]),
        person_id=str(row[4] or ""),
        agent_id=str(row[5]),
        task_id=str(row[6]),
        reason=str(row[7] or ""),
        resources=tuple(_parse_claim_resources(str(row[8] or "[]"))),
        created_at_utc=str(row[9]),
        ends_at_utc=str(row[10]),
        extensions_used=int(row[11] or 0),
        state=ClaimState(str(row[12])),
        ended_at_utc=str(row[13] or ""),
    )


def _row_to_wait(row: Any) -> WorkWaitRecord:
    raw_target = str(row[8])
    target_type: Literal["resource", "request"] = "request" if raw_target == "request" else "resource"
    return WorkWaitRecord(
        team_id=str(row[0]),
        wait_id=str(row[1]),
        seq=int(row[2]),
        request_id=str(row[3]),
        root_task_id=str(row[4]),
        task_id=str(row[5]),
        person_id=str(row[6] or ""),
        agent_id=str(row[7]),
        target_type=target_type,
        resource_key=str(row[9] or ""),
        person_scope=str(row[10] or ""),
        target_root_task_id=str(row[11] or ""),
        target_request_id=str(row[12] or ""),
        reason=str(row[13] or ""),
        created_at_utc=str(row[14]),
        ends_by_utc=str(row[15]),
        state=WaitState(str(row[16])),
        ended_why=str(row[17] or ""),
        granted_claim_id=str(row[18] or ""),
        ended_at_utc=str(row[19] or ""),
    )


def _row_to_note(row: Any) -> ResourceNoteRecord:
    return ResourceNoteRecord(
        team_id=str(row[0]),
        note_id=str(row[1]),
        resource_key=str(row[2]),
        person_scope=str(row[3] or ""),
        request_id=str(row[4]),
        root_task_id=str(row[5]),
        person_id=str(row[6] or ""),
        agent_id=str(row[7]),
        task_id=str(row[8]),
        text=str(row[9]),
        written_at_utc=str(row[10]),
        expires_at_utc=str(row[11] or ""),
        state=NoteState(str(row[12])),
    )


def _claim_wire(claim: ClaimRecord) -> dict[str, Any]:
    return {
        "claim_id": claim.claim_id,
        "resources": list(claim.resources)[:MAX_RESOURCES_PER_CALL],
        "ends_at": _wire_ts(claim.ends_at_utc),
        "extensions_left": claim.extensions_left,
        "reason": _clean_reason(claim.reason),
    }


def _note_wire(note: ResourceNoteRecord) -> dict[str, Any]:
    return {
        "note_id": note.note_id,
        "resource": note.resource_key,
        "text": short_text(note.text, max_len=500, fallback="Note"),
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
        WHERE r.team_id = {p} AND c.state = {p} AND c.ends_at_utc > {p}
        ORDER BY c.created_at_utc DESC, r.claim_id DESC
        """,
        (team_id, ClaimState.ACTIVE.value, now_iso),
    ).fetchall()
    # (resource_key, person_scope, request_id) newest first
    claim_entries: list[tuple[str, str, str]] = [
        (str(r[0]), str(r[1] or ""), str(r[2])) for r in active_claim_res_rows
    ]

    # Build adjacency: req -> set of requests it currently waits on.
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
            # Revision 5: earlier active waiters on overlapping resources block later waiters.
            for earlier in scope_waits[:idx]:
                if earlier.request_id != w.request_id and resources_overlap(w.resource_key, earlier.resource_key):
                    targets.add(earlier.request_id)

    # BFS from blockers to see if waiting_request_id is reachable.
    visited: set[str] = set()
    queue: deque[str] = deque(blockers)
    while queue:
        node = queue.popleft()
        if node == waiting_request_id:
            # Collect resources held by waiting_request_id that any visited blocker/waiter waits on (newest first).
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
        *,
        custody: Optional[TeamCustodyRepository] = None,
        access_service: Optional[AccessService] = None,
        activity: Optional[TaskActivityReader] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._repository = repository
        self._people = people
        self._team_id = people.team_id
        self._custody = custody
        self._access_service = access_service
        self._activity = activity
        self._clock = clock
        self._logger = logger

    def family(self) -> OperationFamily:
        """Handlers at ``svc.team``; read operations run side by side."""

        return OperationFamily(
            handlers={kind: self.handle for kind in SHARED_WORK_KINDS},
            side_by_side=SIDE_BY_SIDE_KINDS,
        )

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        return await asyncio.to_thread(self.answer, verified)

    def answer(self, verified: VerifiedFrame) -> dict[str, Any]:
        kind = verified.frame.kind
        body = verified.raw.get("body") or {}
        try:
            caller_or_refusal = self._authorize_caller(verified, body)
            if isinstance(caller_or_refusal, dict):
                return self._validated_error_reply(kind, caller_or_refusal)
            caller = caller_or_refusal
            if kind == "shared_work.count":
                return self._handle_count(caller)
            if kind == "shared_work.list":
                return self._handle_list(caller, body)
            if kind == "shared_work.check":
                return self._handle_check(caller, body)
            return self._validated_error_reply(kind, _message_reply("runtime_error", f"Unsupported operation {kind!r}."))
        except Exception:  # noqa: BLE001 - every unhandled error becomes a typed runtime_error reply
            self._logger.warning(
                "Unhandled error answering shared_work request. event=team_shared_work_error team=%s kind=%s",
                self._team_id,
                kind,
                exc_info=True,
            )
            return self._validated_error_reply(kind, _message_reply("runtime_error", _RUNTIME_ERROR_TEXT))

    # -- authorization, custody, and resource access -----------------------------------

    def _validated_error_reply(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        adapter = {
            "shared_work.count": _COUNT_REPLY,
            "shared_work.list": _LIST_REPLY,
            "shared_work.check": _CHECK_REPLY,
        }.get(kind)
        if adapter is None:
            return payload
        return _validate_reply(adapter, payload)

    def _authorize_caller(self, verified: VerifiedFrame, body: Mapping[str, Any]) -> _Caller | dict[str, Any]:
        cert = verified.certificate
        if cert is None or not (_AGENT_HOST_ROLES & set(cert.roles)):
            return _message_reply("not_allowed", "Only a lead or worker host may call shared_work operations.")
        session = verified.session
        if session is None:
            return _message_reply("not_allowed", "shared_work requires a verified agent session.")
        raw_agent = session.agent
        raw_type = session.agent_type
        if (
            not isinstance(raw_agent, str)
            or not AGENT_ID.fits(raw_agent)
            or not isinstance(raw_type, str)
            or not raw_type.strip()
        ):
            return _message_reply("not_allowed", "shared_work requires a valid agent identity.")

        authority = verified.authority
        if authority is None or authority.token.bound_to.type != "root_task":
            return _message_reply("not_allowed", "shared_work requires a root_task authority token.")
        bound = authority.token.bound_to
        token_root_id = str(bound.id or "").strip()
        token_request_id = str(bound.request_id or "").strip()
        if not token_root_id or is_schedule_permit_binding(token_root_id) or is_schedule_permit_binding(token_request_id):
            return _message_reply("not_allowed", "shared_work requires a root_task authority token, not a schedule permit.")

        task_id = str(body.get("task_id") or "").strip()
        if not task_id:
            return _message_reply("not_allowed", "shared_work requires a valid task_id.")

        schedule_id = authority.token.schedule_id if isinstance(authority.token.schedule_id, str) else None
        person_ref = authority.token.person if isinstance(authority.token.person, str) else None
        person_cmd: Optional[CommandPerson] = None
        person_id = ""
        if person_ref is not None:
            now_person: Optional[PersonNow] = self._people.person_by_ref(person_ref)
            if now_person is None:
                return _message_reply("not_allowed", "The authority token names a person this team does not know.")
            if not now_person.active or not now_person.roles:
                return _message_reply("not_allowed", f"The person is {now_person.describe()} in this team.")
            person_cmd = CommandPerson(now_person.person_id, self._team_id, now_person.roles)
            person_id = now_person.person_id

        # Verify the sending agent currently holds task_id and that it belongs to token_root_id.
        if self._custody is not None:
            row = self._custody.get(self._team_id, task_id)
            if (
                row is None
                or row.state != STATE_CLAIMED
                or row.holder_agent_id != raw_agent
                or row.root_task_id != token_root_id
            ):
                return _message_reply(
                    "not_allowed",
                    "The agent does not currently hold this task under the authority token's root task.",
                )

        # Canonical coordination request identity (C18): signed request_id (== AgentPrincipal.work_id),
        # falling back to root_task_id when no distinct request_id is carried.
        request_id = token_request_id or token_root_id
        return _Caller(
            agent_id=raw_agent,
            agent_type=raw_type,
            task_id=task_id,
            root_task_id=token_root_id,
            request_id=request_id,
            person_id=person_id,
            person=person_cmd,
            schedule_id=schedule_id,
        )

    def _principals(self, caller: _Caller) -> tuple[AgentPrincipal, Optional[PersonPrincipal]]:
        assert self._access_service is not None
        role = self._access_service.agent_role_of(caller.agent_type)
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
        person_principal = (
            PersonPrincipal(caller.person.person_id, caller.person.team_id, caller.person.roles)
            if caller.person is not None
            else None
        )
        return agent_principal, person_principal

    def _check_resource_access(
        self,
        conn: Any,
        dialect: SqlDialect,
        caller: _Caller,
        resource_key: str,
        *,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        """Enforce Revision 5 resource-key access and privacy checks BEFORE any coordination read or write."""

        # Team maintenance (no person) never reaches a person's private space (§7.7).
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

        # Knowledge pages (team/personal), memory facts (coremem/usermem), and heartbeat items:
        # personal space was already gated above for team maintenance and is scoped to caller.person_id.
        return None

    def _check_folder_key_access(
        self,
        caller: _Caller,
        resource_key: str,
        *,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        raw_target = resource_key.removeprefix("file:").rstrip("/")
        try:
            target_id = normalize_folder_id(raw_target)
        except FolderIdError:
            return _message_reply("invalid_request", f"Invalid folder resource key {resource_key!r}.")

        if is_person_folder(target_id):
            if not caller.person_id:
                return _message_reply("not_allowed", "Team maintenance cannot access a person's folder.")
            own_root = person_folder_id(caller.person_id)
            in_own_folder = target_id == own_root or target_id.startswith(own_root + "/")
            if self._access_service is None:
                if not in_own_folder:
                    return _message_reply("not_allowed", "You do not have access to another person's folder.")
                return None

        if self._access_service is not None:
            agent_principal, person_principal = self._principals(caller)
            decision = self._access_service.decide_folder(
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
                return _message_reply("not_allowed", decision.reason or "Access to that folder is not allowed.")
        return None

    def _check_owned_record_access(
        self,
        conn: Any,
        dialect: SqlDialect,
        caller: _Caller,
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
            roles=caller.person.roles,
        )
        if not decision.allowed:
            return _message_reply("not_allowed", decision.reason)
        return None

    def _check_account_key_access(
        self,
        caller: _Caller,
        resource_key: str,
        *,
        level: AccessLevel,
    ) -> Optional[dict[str, Any]]:
        # Grammar: account:<kind>:<name>:<team|person>
        parts = resource_key.split(":")
        if len(parts) != 4:
            return _message_reply("invalid_request", f"Invalid account resource key {resource_key!r}.")
        tool_id = f"{parts[1]}:{parts[2]}"
        if self._access_service is not None:
            agent_principal, person_principal = self._principals(caller)
            resolution = OperationResolutionV1(
                tool_id=tool_id,
                operation="shared_work",
                level=level,
                source=ClassificationSource.TRUSTED,
            )
            decision = self._access_service.decide(
                agent=agent_principal,
                person=person_principal,
                resolution=resolution,
                task_id=caller.request_id,
                consume=False,
                hand_on_for_task=False,
            )
            if not decision.allowed:
                return _message_reply("not_allowed", decision.reason or "Access to that account tool is not allowed.")
        return None

    # -- shared_work.count -------------------------------------------------------------

    def _handle_count(self, caller: _Caller) -> dict[str, Any]:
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
        unique_ids = sorted({str(r) for r in request_ids if r})
        if not unique_ids:
            return {}
        p = dialect.bind
        placeholders = ", ".join(p for _ in unique_ids)
        rows = conn.execute(
            f"SELECT request_id, {CHANGE_REQUESTS_TITLE_COLUMN} FROM {CHANGE_REQUESTS_TABLE} "
            f"WHERE team_id = {p} AND request_id IN ({placeholders})",
            (self._team_id, *unique_ids),
        ).fetchall()
        return {str(r[0]): _clean_title(r[1]) for r in rows}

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
            has_open_children = any(r.task_id != root_task_id and r.is_open for r in tree.rows)
            if has_open_children:
                return "waiting_for_workers"
            return "waiting_for_person"
        return "running"

    def _handle_list(self, caller: _Caller, body: Mapping[str, Any]) -> dict[str, Any]:
        now = _utc(self._clock())
        now_iso = format_storage_utc(now)
        dialect = self._repository.dialect
        p = dialect.bind
        offset = max(0, int(body.get("offset", 0)))
        limit = max(1, min(64, int(body.get("limit", 16))))

        with self._repository.connect() as conn:
            # 1. this_request: own live claims & active waits across all tasks of this request.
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
                ORDER BY seq ASC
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
                if w.target_type == "request":
                    on_obj: dict[str, Any] = {
                        "type": "request",
                        "root_task_id": w.target_root_task_id or w.target_request_id,
                        "title": wait_target_titles.get(w.target_request_id, _FALLBACK_TITLE),
                    }
                else:
                    on_obj = {"type": "resource", "resource": w.resource_key}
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

            # 2. Other open requests of the same person (empty for team maintenance, §7.7).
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

        # Batch-load custody trees and held activity outside the coordination read connection (C04).
        trees_by_root: dict[str, RootTree] = {}
        activities_by_root: dict[str, Any] = {}
        root_ids = [str(r[1] or r[0]) for r in page_rows]
        if self._custody is not None and root_ids:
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
        return _validate_reply(_LIST_REPLY, reply)

    # -- shared_work.check -------------------------------------------------------------

    def _format_seen_claim(
        self,
        caller: _Caller,
        overlap: OverlappingClaim,
        titles: Mapping[str, str],
    ) -> dict[str, Any]:
        claim = overlap.claim
        if claim.request_id == caller.request_id:
            holder: dict[str, Any] = {
                "whose": "this_request",
                "agent": claim.agent_id,
                "reason": _clean_reason(claim.reason),
            }
        elif not claim.person_id:
            holder = {
                "whose": "team_maintenance",
                "reason": _clean_reason(claim.reason),
            }
        elif caller.person_id and claim.person_id == caller.person_id:
            holder = {
                "whose": "same_person",
                "root_task_id": claim.root_task_id,
                "title": titles.get(claim.request_id, _FALLBACK_TITLE),
                "reason": _clean_reason(claim.reason),
            }
        else:
            # §7.7: another team member's request reveals ONLY whose='another_member'.
            holder = {"whose": "another_member"}
        return {
            "claim_id": claim.claim_id,
            "resource": overlap.resource_key,
            "relation": overlap.relation,
            "ends_at": _wire_ts(claim.ends_at_utc),
            "holder": holder,
        }

    def _format_seen_note(
        self,
        caller: _Caller,
        note: ResourceNoteRecord,
        titles: Mapping[str, str],
    ) -> dict[str, Any]:
        text = short_text(note.text, max_len=500, fallback="Note")
        if note.request_id == caller.request_id:
            return {
                "whose": "this_request",
                "note_id": note.note_id,
                "text": text,
                "written_at": _wire_ts(note.written_at_utc),
            }
        if not note.person_id:
            return {
                "whose": "team_maintenance",
                "note_id": note.note_id,
                "text": text,
                "written_at": _wire_ts(note.written_at_utc),
            }
        if caller.person_id and note.person_id == caller.person_id:
            return {
                "whose": "same_person",
                "note_id": note.note_id,
                "root_task_id": note.root_task_id,
                "title": titles.get(note.request_id, _FALLBACK_TITLE),
                "text": text,
                "written_at": _wire_ts(note.written_at_utc),
            }
        # §7.7: another team member's note reveals ONLY that one exists, never text or metadata.
        return {"whose": "another_member"}

    def _caller_request_closed(self, conn: Any, dialect: SqlDialect, caller: _Caller) -> bool:
        if not caller.person_id:
            return False
        p = dialect.bind
        row = conn.execute(
            f"SELECT state FROM {CHANGE_REQUESTS_TABLE} WHERE team_id = {p} AND request_id = {p}",
            (self._team_id, caller.request_id),
        ).fetchone()
        return row is not None and str(row[0]) != RequestState.OPEN.value

    def _handle_check(self, caller: _Caller, body: Mapping[str, Any]) -> dict[str, Any]:
        raw_resources = body.get("resources")
        if not isinstance(raw_resources, list) or not (1 <= len(raw_resources) <= MAX_RESOURCES_PER_CALL):
            return _validate_reply(
                _CHECK_REPLY,
                _message_reply("invalid_request", f"resources must contain 1 to {MAX_RESOURCES_PER_CALL} resource keys."),
            )
        validated_keys: list[str] = []
        seen_keys: set[str] = set()
        for raw_key in raw_resources:
            if not isinstance(raw_key, str):
                return _validate_reply(_CHECK_REPLY, _message_reply("invalid_request", "Resource keys must be strings."))
            key = safe_validate_resource_key(raw_key)
            if key is None:
                return _validate_reply(
                    _CHECK_REPLY,
                    _message_reply("invalid_request", f"Invalid resource key {raw_key!r}."),
                )
            if key in seen_keys:
                return _validate_reply(
                    _CHECK_REPLY,
                    _message_reply("invalid_request", f"Duplicate resource key {key!r}."),
                )
            seen_keys.add(key)
            validated_keys.append(key)

        now = _utc(self._clock())
        dialect = self._repository.dialect
        with self._repository.connect() as conn:
            # Access first (Revision 5, §7.3): check ALL keys BEFORE reading any claim or note.
            for key in validated_keys:
                refusal = self._check_resource_access(conn, dialect, caller, key, level=AccessLevel.READ)
                if refusal is not None:
                    return _validate_reply(_CHECK_REPLY, refusal)

            request_closed = self._caller_request_closed(conn, dialect, caller)

            raw_results: list[tuple[str, str, list[OverlappingClaim], list[ResourceNoteRecord], int, list[WorkWaitRecord]]] = []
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
                notes, notes_total = list_resource_notes(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    resource_key=key,
                    person_scope=scope,
                    now=now,
                    limit=MAX_LIST_ITEMS,
                )
                waits = find_overlapping_waits(
                    conn,
                    dialect,
                    team_id=self._team_id,
                    resource_key=key,
                    person_scope=scope,
                    now=now,
                )
                for oc in overlaps[:MAX_LIST_ITEMS]:
                    if caller.person_id and oc.claim.person_id == caller.person_id and oc.claim.request_id != caller.request_id:
                        same_person_req_ids.add(oc.claim.request_id)
                for n in notes:
                    if caller.person_id and n.person_id == caller.person_id and n.request_id != caller.request_id:
                        same_person_req_ids.add(n.request_id)
                raw_results.append((key, scope, overlaps, notes, notes_total, waits))

            titles = self._request_titles(conn, dialect, sorted(same_person_req_ids))

            resources_wire: list[dict[str, Any]] = []
            for key, _scope, overlaps, notes, notes_total, waits in raw_results:
                holds_own_claim = any(oc.claim.request_id == caller.request_id for oc in overlaps)
                blockers = {oc.claim.request_id for oc in overlaps if oc.claim.request_id != caller.request_id} | {
                    w.request_id for w in waits if w.request_id != caller.request_id
                }
                can_wait = False
                if not request_closed and not holds_own_claim and blockers:
                    write_refusal = self._check_resource_access(conn, dialect, caller, key, level=AccessLevel.WRITE)
                    if write_refusal is None:
                        would_loop, _ = detect_wait_loop(
                            conn,
                            dialect,
                            team_id=self._team_id,
                            waiting_request_id=caller.request_id,
                            blockers=blockers,
                            now=now,
                        )
                        can_wait = not would_loop

                resources_wire.append(
                    {
                        "resource": key,
                        "claims": [self._format_seen_claim(caller, oc, titles) for oc in overlaps[:MAX_LIST_ITEMS]],
                        "claims_total": len(overlaps),
                        "notes": [self._format_seen_note(caller, n, titles) for n in notes],
                        "notes_total": notes_total,
                        "can_wait": can_wait,
                    }
                )

        return _validate_reply(
            _CHECK_REPLY,
            {
                "outcome": "ok",
                "resources": resources_wire,
            },
        )


__all__ = [
    "SHARED_WORK_KINDS",
    "SHARED_WORK_READ_KINDS",
    "SIDE_BY_SIDE_KINDS",
    "SharedWorkOperations",
    "detect_wait_loop",
]
