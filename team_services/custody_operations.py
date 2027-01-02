"""Team-services ``custody.decide`` request/reply handler on ``svc.team`` (A4, C04).

Handles:
- ``decision.type == "reassign"`` to a placed agent (``to.target == "agent"``) or worker
  pool (``to.target == "pool"``), enforcing:
  - sender role and authority rules (``gateway`` command token + owner/admin, ``lead_host``
    verified lead session + matching ``root_task`` token if presented, ``worker_host``
    same-type self-takeover of ``STATE_CLAIMED`` work);
  - custody window + clock tolerance and host/session liveness (bypassed only on retired
    host, ended holder ``agent_session``, pre-upgrade legacy row, handed-back row, or
    authorized gateway ``override``);
  - live target verification against ``UA1_PLACEMENT``, open ``agent_session`` in
    ``UA1_CERTS``, and target host certificate ``connection_class`` (README "Custody
    windows", C04);
  - omitting expired stored authority tokens when issuing ``custody.confirmed(reassigned)``
    (C04);
  - atomic commit with ``protocol1_durable_outbox`` (``custody.moved`` + ``custody.confirmed``)
    and ``CommandOutcome`` retry idempotency (storing ``custody_window_open`` and other
    final refusals while never caching transient errors).
- ``decision.type == "adopt_late_work"`` -> returns ``late_work_not_found`` (Phase 4).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from ua_kernel.person_roles import is_administrator
from access_control.people_directory import PeopleDirectory
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model, wire_dump, wire_optional
from custom_messages.wire.models import (
    CustodyDecideBody,
    CustodyDecideBodyDecisionAdoptLateWork,
    CustodyDecideBodyDecisionReassign,
    CustodyDecideBodyDecisionReassignToAgent,
    CustodyDecideBodyOverride,
)
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import AgentSession, HostCertificate, VerifiedRecord
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.state_records import StateRecords, require_record_key
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.operation_outcomes import CommandOutcome, OutcomeAlreadyStored, OutcomeKeyTaken
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import (
    CustodyDecideRefused,
    CustodySequenceChanged,
    LateWorkRecord,
    TeamTaskCustodyRecord,
)
from team_services.custody import (
    TeamCustodyService,
    build_reassignment_checkpoint_steer_outbox,
    custody_window_for_host,
    custody_window_open_until,
    holder_host_retired,
    holder_session_ended,
    live_authority_token,
    refresh_trust_revocations,
)
from storage.protocol1_durable_types import OperationFamily
from team_services.sessions import AGENT_SESSION, PLACEMENT, placement_key

_LOGGER = logging.getLogger(__name__)

CUSTODY_DECIDE_KIND = "custody.decide"
_MESSAGE_MAX = 500
_WATCH_RETRY_SECONDS = 1.0
# team_services writes its own UA1_HOSTS record every 10s (LIVENESS_INTERVAL), so 45s without any
# watch delivery indicates a silently stalled watcher that must be reopened (C15).
_WATCH_SILENCE_SECONDS = 45.0


async def _stopped_within(stop: asyncio.Event, seconds: float) -> bool:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
        return True
    except asyncio.TimeoutError:
        return stop.is_set()


def _epoch_from_certificate_key(key: str) -> Optional[int]:
    suffix = key.rsplit(".", 1)[-1]
    try:
        return int(suffix)
    except ValueError:
        return None


@dataclass(frozen=True)
class _ResolvedTarget:
    agent_id: str
    runtime_id: str
    agent_type: str
    session_id: str
    connection_class: str


@dataclass(frozen=True)
class _SenderContext:
    agent_id: Optional[str]
    is_gateway: bool
    is_lead: bool
    is_worker: bool
    agent_type: Optional[str]


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _message(outcome: str, message: str, **extra: Any) -> dict[str, Any]:
    text = (message or "").strip() or "No details."
    if len(text) > _MESSAGE_MAX:
        text = text[: _MESSAGE_MAX - 1] + "…"
    return {"outcome": outcome, "message": text, **extra}


def _validate_reply(reply: dict[str, Any]) -> dict[str, Any]:
    body_model("custody.decide.reply")[0].validate_python(reply)
    return reply


def _places_session(placement: VerifiedRecord, session: AgentSession) -> bool:
    return bool(
        placement.body.host == session.runtime
        and placement.body.placed_at == format_timestamp(session.started_at)
    )


def _sender_context(verified: VerifiedFrame) -> _SenderContext:
    cert = verified.certificate
    roles = frozenset(cert.roles) if cert is not None else frozenset()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    agent_id = str(raw_agent).strip() if isinstance(raw_agent, str) and raw_agent.strip() else None
    is_gateway = "gateway" in roles
    is_lead = "lead_host" in roles and session is not None and session.agent_role == "lead"
    is_worker = (
        ("worker_host" in roles or "lead_host" in roles)
        and not is_lead
        and session is not None
        and bool(agent_id)
    )
    agent_type = (
        str(session.agent_type)
        if session is not None and isinstance(getattr(session, "agent_type", None), str) and session.agent_type
        else None
    )
    return _SenderContext(
        agent_id=agent_id,
        is_gateway=is_gateway,
        is_lead=is_lead,
        is_worker=is_worker,
        agent_type=agent_type,
    )


class CustodyOperations:
    """Answers ``custody.decide`` on ``svc.team`` with stored outcomes and custody-window enforcement."""

    def __init__(
        self,
        *,
        team_id: str,
        custody_service: TeamCustodyService,
        people: PeopleDirectory,
        records_fn: Callable[[], Optional[StateRecords]],
        trust_fn: Callable[[], Optional[PersistentTrustStore]],
        access_list_builder: Optional[Any] = None,
        renewal_service: Optional[Any] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        watch_retry_seconds: float = _WATCH_RETRY_SECONDS,
        watch_silence_seconds: float = _WATCH_SILENCE_SECONDS,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._custody = custody_service
        self._repository = custody_service.repository
        self._people = people
        self._records_fn = records_fn
        self._trust_fn = trust_fn
        self._access_list_builder = access_list_builder
        self._renewal_service = renewal_service
        self._clock = clock
        self._watch_retry_seconds = max(0.01, float(watch_retry_seconds))
        self._watch_silence_seconds = max(0.05, float(watch_silence_seconds))
        self._logger = logger
        # Conservative lower bound refreshed in prepare() on lock acquisition and whenever the
        # UA1_HOSTS watcher reopens after a close/error/silence so a restart or blind watch never
        # collapses an active host_record custody window while heartbeat history is cold (C10, C15).
        self._started_at: datetime = _utc(clock())
        # runtime_id -> newest verified UA1_HOSTS issued_at observed by prepare(), watch, or decide (C14).
        self._last_host_issued_at: dict[str, datetime] = {}

    async def _maintain(self) -> None:
        await self.purge_outcomes()
        if self._renewal_service is not None:
            await self._renewal_service.maintain()

    def family(self) -> OperationFamily:
        return OperationFamily(
            handlers={CUSTODY_DECIDE_KIND: self.handle},
            side_by_side=frozenset({CUSTODY_DECIDE_KIND}),
            prepare=self.prepare,
            run=self.run,
            upkeep=self._maintain,
        )

    def _raise_started_at_bound(self) -> datetime:
        """Advance the conservative lower bound to ``now`` when starting or reopening the host watch (C15)."""

        now = _utc(self._clock())
        if now > self._started_at:
            self._started_at = now
        return self._started_at

    def observe_host_issued_at(self, runtime: str, issued_at: datetime) -> None:
        """Record the newest verified ``UA1_HOSTS`` ``issued_at`` timestamp for ``runtime`` (C14)."""

        if not runtime:
            return
        issued = _utc(issued_at)
        previous = self._last_host_issued_at.get(runtime)
        if previous is None or issued > previous:
            self._last_host_issued_at[runtime] = issued

    def _latest_host_issued_at(
        self,
        runtime: Optional[str],
        *,
        claimed_at: datetime,
    ) -> datetime:
        """Return ``max(claimed_at, _started_at, last_seen[runtime])`` for host_record window checks (C14).

        Per lead ruling on C14 (Phase 3 / decision 91 boundary): count a connected host's custody
        window from the newest verified host record seen rather than permanently ending the window
        after a transient pause; host-side holds and ``custody.confirmed(reason='renewed')`` belong
        to Phase 5.
        """

        latest = max(_utc(claimed_at), self._started_at)
        if runtime:
            seen = self._last_host_issued_at.get(runtime)
            if seen is not None and seen > latest:
                latest = seen
        return latest

    async def prepare(self) -> None:
        """Reset startup lower bound on lock acquisition and seed any currently live UA1_HOSTS entries."""

        now = _utc(self._clock())
        self._started_at = now
        records = self._records_fn()
        if records is None:
            return
        try:
            host_keys = await records.keys("host", "")
        except Exception:
            self._logger.debug(
                "Could not seed UA1_HOSTS keys during CustodyOperations.prepare; watcher will catch up. "
                "event=custody_prepare_host_seed_skipped team=%s",
                self._team_id,
                exc_info=True,
            )
            return
        for key in host_keys:
            try:
                stored = await records.read_report("host", key, now=now)
            except FrameRefused as refused:
                self._logger.warning(
                    "Refused UA1_HOSTS record during CustodyOperations.prepare. "
                    "event=custody_host_record_refused team=%s runtime=%s code=%s",
                    self._team_id,
                    key,
                    refused.code,
                )
                continue
            except Exception as exc:
                _LOGGER.debug("Skipping unreadable host record key=%s for team=%s: %s", key, self._team_id, exc)
                continue
            if stored is not None:
                issued_at = parse_timestamp(stored.record.document.issued_at)
                expires_at = parse_timestamp(stored.record.document.expires_at)
                self.observe_host_issued_at(key, issued_at)
                if self._renewal_service is not None:
                    await self._renewal_service.on_startup_live_host(
                        key,
                        issued_at=issued_at,
                        expires_at=expires_at,
                        now=now,
                    )

    async def _observe_raw_host_record(
        self,
        key: str,
        raw: Optional[bytes],
        *,
        records: StateRecords,
        trust: PersistentTrustStore,
    ) -> None:
        if raw is None:
            return
        now = _utc(self._clock())
        verified: Optional[VerifiedRecord] = None
        try:
            with trust.lock:
                candidate = trust.store.verify(raw, record="host", now=now)
            require_record_key(candidate, key)
            verified = candidate
        except FrameRefused as refused:
            if refused.code != "unknown_key":
                self._logger.warning(
                    "Refused UA1_HOSTS record during custody watch. "
                    "event=custody_host_record_refused team=%s runtime=%s code=%s",
                    self._team_id,
                    key,
                    refused.code,
                )
                return
            try:
                stored = await records.read_report("host", key, now=now)
            except FrameRefused as fallback_refused:
                self._logger.warning(
                    "Refused UA1_HOSTS record after trust refresh during custody watch. "
                    "event=custody_host_record_refused team=%s runtime=%s code=%s",
                    self._team_id,
                    key,
                    fallback_refused.code,
                )
                return
            verified = stored.record if stored is not None else None
        if verified is not None:
            issued_at = parse_timestamp(verified.document.issued_at)
            expires_at = parse_timestamp(verified.document.expires_at)
            self.observe_host_issued_at(key, issued_at)
            if self._renewal_service is not None:
                await self._renewal_service.on_host_record_observed(
                    key,
                    issued_at=issued_at,
                    expires_at=expires_at,
                    now=now,
                )

    async def _watch_hosts_once(
        self,
        *,
        records: StateRecords,
        trust: PersistentTrustStore,
        stop: asyncio.Event,
    ) -> str:
        """Consume one ``UA1_HOSTS`` watch until stop, silence timeout, or stream end (C15)."""

        raw_stream: Any = records.watch("host", ">")
        async with contextlib.aclosing(raw_stream) as stream:
            while not stop.is_set():
                try:
                    async with asyncio.timeout(self._watch_silence_seconds):
                        key, raw = await stream.__anext__()
                except TimeoutError:
                    return "silent"
                except StopAsyncIteration:
                    return "closed"
                await self._observe_raw_host_record(key, raw, records=records, trust=trust)
        return "stopped"

    async def run(self, stop: asyncio.Event) -> None:
        """Continuously watch ``UA1_HOSTS`` so host_record custody windows survive the 30s KV TTL (C10, C15)."""

        opened_once = False
        stop_task: asyncio.Task[bool] = asyncio.create_task(stop.wait())
        try:
            while not stop.is_set():
                records = self._records_fn()
                trust = self._trust_fn()
                if records is None or trust is None:
                    if await _stopped_within(stop, 0.25):
                        return
                    continue
                if opened_once:
                    # Raise the conservative lower bound on reopen so records missed while the watch
                    # was closed, errored, or silently stalled never cut short an active holder's window (C15).
                    self._raise_started_at_bound()
                opened_once = True
                watch_task: asyncio.Task[str] = asyncio.create_task(
                    self._watch_hosts_once(records=records, trust=trust, stop=stop)
                )
                try:
                    done, _ = await asyncio.wait(
                        {watch_task, stop_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if stop_task in done or stop.is_set():
                        if not watch_task.done():
                            watch_task.cancel()
                        await asyncio.gather(watch_task, return_exceptions=True)
                        return
                    outcome = watch_task.result()
                    if outcome == "silent":
                        self._raise_started_at_bound()
                        self._logger.warning(
                            "UA1_HOSTS watcher delivered no records within silence window; reopening. "
                            "event=custody_host_watch_silent team=%s silence_seconds=%.1f",
                            self._team_id,
                            self._watch_silence_seconds,
                        )
                    elif outcome == "closed":
                        self._raise_started_at_bound()
                        self._logger.warning(
                            "UA1_HOSTS watcher for custody windows ended unexpectedly; reopening. "
                            "event=custody_host_watch_closed team=%s",
                            self._team_id,
                        )
                except asyncio.CancelledError:
                    if not watch_task.done():
                        watch_task.cancel()
                    await asyncio.gather(watch_task, return_exceptions=True)
                    raise
                except Exception:
                    self._raise_started_at_bound()
                    self._logger.warning(
                        "UA1_HOSTS watcher for custody windows stopped; reopening. "
                        "event=custody_host_watch_failed team=%s",
                        self._team_id,
                        exc_info=True,
                    )
                if await _stopped_within(stop, self._watch_retry_seconds):
                    return
        finally:
            if not stop_task.done():
                stop_task.cancel()
            await asyncio.gather(stop_task, return_exceptions=True)

    async def purge_outcomes(self) -> None:
        purged = await asyncio.to_thread(self._repository.purge_command_outcomes, self._clock())
        if purged:
            self._logger.info(
                "Deleted old stored custody.decide replies. "
                "event=team_custody_outcomes_purged team=%s count=%d",
                self._team_id,
                purged,
            )

    def _derive_person_id(
        self,
        verified: VerifiedFrame,
        row: Optional[TeamTaskCustodyRecord],
    ) -> str:
        """Deterministic non-null ``CommandOnce`` ``person_id`` even when authority is omitted (C04)."""

        if verified.authority is not None and verified.authority.token.person:
            person_ref = str(verified.authority.token.person)
            person = self._people.person_by_ref(person_ref)
            if person is not None:
                return person.person_id
            return f"ref:{person_ref}"
        if row is not None and row.person_ref:
            person = self._people.person_by_ref(row.person_ref)
            if person is not None:
                return person.person_id
            return f"ref:{row.person_ref}"
        return f"system:{self._team_id}"

    async def _store_and_return_refusal(
        self,
        outcome: CommandOutcome,
        reply: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist a final refusal outcome before replying; transient DB errors propagate unstored."""

        _validate_reply(reply)
        stored = await asyncio.to_thread(self._repository.save_command_refusal, outcome, reply)
        if stored is None:
            return reply
        try:
            return outcome.answer_from(stored)
        except OutcomeKeyTaken as exc:
            return _message("not_allowed", str(exc))

    def _authorize_sender_and_row(
        self,
        *,
        verified: VerifiedFrame,
        sender: _SenderContext,
        row: Optional[TeamTaskCustodyRecord],
        task_id: str,
        decision: CustodyDecideBodyDecisionReassign | CustodyDecideBodyDecisionAdoptLateWork,
        override: Optional[CustodyDecideBodyOverride],
    ) -> Optional[dict[str, Any]]:
        """Return a final refusal reply if sender/override/binding rules reject this command, else None."""

        # 1. Override and gateway command-token checks run even before task lookup.
        if override is not None:
            if not sender.is_gateway:
                return _message(
                    "not_allowed",
                    "Only the gateway with a person's command token may override a custody window.",
                )
        if sender.is_gateway:
            if (
                verified.authority is None
                or getattr(verified.authority.token.bound_to, "type", None) != "command"
                or not verified.authority.token.person
            ):
                return _message(
                    "not_allowed",
                    "Gateway custody.decide commands require a verified person command token.",
                )
            person = self._people.person_by_ref(str(verified.authority.token.person))
            if person is None or not person.active:
                return _message("not_allowed", "The command's person is not active on this team.")
            if row is not None:
                is_owner = row.person_ref is not None and str(verified.authority.token.person) == row.person_ref
                if not (is_owner or is_administrator(person.roles)):
                    return _message(
                        "not_allowed",
                        "Only the request's person or a team administrator may move this task.",
                    )
            return None

        if isinstance(decision, CustodyDecideBodyDecisionAdoptLateWork):
            if not sender.is_lead:
                return _message("not_allowed", "Only the team lead or gateway may adopt late work.")
            if row is None:
                return _message("not_found", f"Task {task_id} was not found.")
            if verified.authority is not None:
                bound_id = getattr(verified.authority.token.bound_to, "id", None)
                if bound_id != row.root_task_id:
                    return _message(
                        "not_own_request",
                        "Authority token does not match this task's root_task_id.",
                    )
            return None

        if not (sender.is_lead or sender.is_worker):
            return _message("not_allowed", "Sender role is not permitted to call custody.decide.")

        if row is None:
            return _message("not_found", f"Task {task_id} was not found.")

        if verified.authority is not None:
            bound_id = getattr(verified.authority.token.bound_to, "id", None)
            if bound_id != row.root_task_id:
                return _message(
                    "not_own_request",
                    "Authority token does not match this task's root_task_id.",
                )

        if sender.is_worker:
            if row.is_terminal or row.stop_requested:
                return _message(
                    "request_closed",
                    f"Task {row.task_id} is already closed or stopping (state={row.state}).",
                )
            to = decision.to
            if (
                not isinstance(to, CustodyDecideBodyDecisionReassignToAgent)
                or str(to.agent or "") != sender.agent_id
            ):
                return _message(
                    "not_allowed",
                    "A worker host may only take over a task for its own agent.",
                )
            if row.state != STATE_CLAIMED:
                return _message(
                    "not_allowed",
                    f"Worker self-takeover requires an active claimed task (state={row.state}).",
                )
            if not sender.agent_type or row.holder_agent_type != sender.agent_type:
                return _message(
                    "not_allowed",
                    "Worker self-takeover requires a matching agent type.",
                )
            if row.holder_agent_id == sender.agent_id:
                return _message("not_allowed", "This agent already holds the task.")

        return None

    async def _refresh_revocations(
        self,
        *,
        installation: str,
        records: Optional[StateRecords],
        now: datetime,
    ) -> None:
        await refresh_trust_revocations(installation=installation, records=records, now=now)

    async def _holder_host_retired(
        self,
        row: TeamTaskCustodyRecord,
        *,
        installation: str,
        records: Optional[StateRecords],
        trust: PersistentTrustStore,
        now: datetime,
    ) -> bool:
        return await holder_host_retired(
            row,
            installation=installation,
            records=records,
            trust=trust,
            now=now,
        )

    async def _holder_session_ended(
        self,
        row: TeamTaskCustodyRecord,
        *,
        installation: str,
        records: Optional[StateRecords],
        trust: PersistentTrustStore,
        now: datetime,
    ) -> bool:
        return await holder_session_ended(
            row,
            team_id=self._team_id,
            installation=installation,
            records=records,
            trust=trust,
            now=now,
        )

    async def holder_custody_window_open_until(
        self,
        row: TeamTaskCustodyRecord,
        now: datetime,
    ) -> Optional[datetime]:
        """Shared liveness + custody-window check used by both ``custody.decide`` and ``TeamCustodyService.maintain()``."""

        return await custody_window_open_until(
            row,
            team_id=self._team_id,
            installation=self._custody._installation_fn(),
            records=self._records_fn(),
            trust=self._trust_fn(),
            now=now,
            latest_host_issued_at=lambda rt, claimed_at: self._latest_host_issued_at(
                rt, claimed_at=claimed_at
            ),
            observe_host_issued_at=self.observe_host_issued_at,
            logger=self._logger,
        )

    async def _check_custody_window_open(
        self,
        row: TeamTaskCustodyRecord,
        *,
        installation: str,
        records: Optional[StateRecords],
        trust: Optional[PersistentTrustStore],
        now: datetime,
    ) -> Optional[dict[str, Any]]:
        """Return a ``custody_window_open`` reply if the current holder's window is still open."""

        window_end = await custody_window_open_until(
            row,
            team_id=self._team_id,
            installation=installation,
            records=records,
            trust=trust,
            now=now,
            latest_host_issued_at=lambda rt, claimed_at: self._latest_host_issued_at(
                rt, claimed_at=claimed_at
            ),
            observe_host_issued_at=self.observe_host_issued_at,
            logger=self._logger,
        )
        if window_end is not None:
            return _message(
                "custody_window_open",
                "The current holder's custody window is still open.",
                window_ends_at=format_timestamp(window_end),
            )
        return None

    async def _find_open_session_for_placement(
        self,
        *,
        installation: str,
        target_agent: str,
        placement: VerifiedRecord,
        verified: VerifiedFrame,
        records: StateRecords,
        trust: PersistentTrustStore,
        now: datetime,
    ) -> Optional[AgentSession]:
        if (
            verified.session is not None
            and verified.session.team == self._team_id
            and verified.session.agent == target_agent
            and verified.session.ends_at > now
            and _places_session(placement, verified.session)
        ):
            return verified.session

        def _search_loaded() -> Optional[AgentSession]:
            with trust.lock:
                sessions = trust.store.agent_sessions_of_agent(installation, self._team_id, target_agent)
            matching = [
                sess
                for sess in sessions
                if sess.ends_at > now and _places_session(placement, sess)
            ]
            return matching[-1] if matching else None

        found = _search_loaded()
        if found is not None:
            return found

        prefix = f"session.{installation}.{self._team_id}."
        for key in await records.keys(AGENT_SESSION, prefix, team=self._team_id):
            with contextlib.suppress(FrameRefused):
                await records.take_trust_record(AGENT_SESSION, key, now=now)
        return _search_loaded()

    async def _resolve_host_certificate(
        self,
        *,
        installation: str,
        runtime: str,
        host_epoch: int,
        records: StateRecords,
        trust: PersistentTrustStore,
        now: datetime,
    ) -> Optional[HostCertificate]:
        await self._refresh_revocations(installation=installation, records=records, now=now)

        def _newest_valid_at_or_above() -> Optional[HostCertificate]:
            with trust.lock:
                for candidate in reversed(trust.store.certificates_of_runtime(installation, runtime)):
                    if (
                        candidate.membership_epoch >= host_epoch
                        and not trust.store.revoked(candidate)
                        and candidate.valid_at(now)
                    ):
                        return candidate
            return None

        with trust.lock:
            cert = trust.store.host_certificate(installation, runtime, host_epoch)
        if cert is None:
            cert_key = f"host.{installation}.{runtime}.{host_epoch}"
            with contextlib.suppress(FrameRefused):
                await records.take_trust_record("certificate", cert_key, now=now)
            with trust.lock:
                cert = trust.store.host_certificate(installation, runtime, host_epoch)
        if cert is not None:
            with trust.lock:
                if trust.store.revoked(cert):
                    return None
                if cert.valid_at(now):
                    return cert

        # C13: cert is either missing or an older unrevoked epoch superseded/expired by a renewal;
        # resolve the newest non-revoked, currently valid certificate at epoch >= host_epoch.
        renewed = _newest_valid_at_or_above()
        if renewed is not None:
            return renewed

        prefix = f"host.{installation}.{runtime}."
        held_record = getattr(trust.store, "held_record", None)
        for key in await records.keys("certificate", prefix):
            key_epoch = _epoch_from_certificate_key(key)
            if key_epoch is None or key_epoch < host_epoch:
                continue
            if callable(held_record):
                with trust.lock:
                    if held_record("certificate", key) is not None:
                        continue
            with contextlib.suppress(FrameRefused):
                await records.take_trust_record("certificate", key, now=now)
        return _newest_valid_at_or_above()

    async def _resolve_target_agent(
        self,
        *,
        target_agent: str,
        installation: str,
        verified: VerifiedFrame,
        records: StateRecords,
        trust: PersistentTrustStore,
        now: datetime,
    ) -> tuple[Optional[_ResolvedTarget], Optional[dict[str, Any]]]:
        """Verify target placement (UA1_PLACEMENT), open session (UA1_CERTS), and host connection_class (C04)."""

        try:
            stored_placement = await records.read_report(
                PLACEMENT,
                placement_key(self._team_id, target_agent),
                now=now,
            )
        except FrameRefused as refused:
            self._logger.warning(
                "Target agent placement failed verification during custody.decide. "
                "event=custody_decide_target_placement_refused team=%s target=%s code=%s",
                self._team_id,
                target_agent,
                refused.code,
            )
            return None, _message("not_allowed", f"Target agent {target_agent} has no valid placement.")

        if stored_placement is None:
            return None, _message("not_allowed", f"Target agent {target_agent} has no active placement.")

        placement = stored_placement.record
        session = await self._find_open_session_for_placement(
            installation=installation,
            target_agent=target_agent,
            placement=placement,
            verified=verified,
            records=records,
            trust=trust,
            now=now,
        )
        if session is None:
            return None, _message("not_allowed", f"Target agent {target_agent} has no open session.")

        cert = await self._resolve_host_certificate(
            installation=installation,
            runtime=str(placement.body.host),
            host_epoch=int(placement.body.host_epoch),
            records=records,
            trust=trust,
            now=now,
        )
        if cert is None:
            return None, _message(
                "not_allowed",
                f"Target host {placement.body.host} certificate is unavailable or revoked.",
            )

        return (
            _ResolvedTarget(
                agent_id=target_agent,
                runtime_id=str(placement.body.host),
                agent_type=session.agent_type,
                session_id=session.session,
                connection_class=str(cert.connection_class),
            ),
            None,
        )

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Handle one verified ``custody.decide`` request on ``svc.team``."""

        now = _utc(self._clock())
        body = verified.require_body(CustodyDecideBody)
        task_id = str(body.task_id)
        seen_custody_token = int(body.seen_custody_token)
        decision = body.decision
        override = wire_optional(body.override)
        sender = _sender_context(verified)

        row = await asyncio.to_thread(self._repository.get, self._team_id, task_id)
        person_id = await asyncio.to_thread(self._derive_person_id, verified, row)
        outcome = CommandOutcome(
            team_id=self._team_id,
            retry_key=verified.frame.idempotency_key,
            person_id=person_id,
            kind=CUSTODY_DECIDE_KIND,
            body_digest=verified.frame.body_digest,
            now=now,
            reply_for=_validate_reply,
            logger=self._logger,
        )

        # 1. Answer repeats immediately from stored outcome before re-checking live state.
        stored = await asyncio.to_thread(self._repository.stored_command_outcome, outcome)
        if stored is not None:
            try:
                return outcome.answer_from(stored)
            except OutcomeKeyTaken as exc:
                return _message("not_allowed", str(exc))

        # 2. Validate sender role, override rules, and authority binding.
        auth_refusal = await asyncio.to_thread(
            self._authorize_sender_and_row,
            verified=verified,
            sender=sender,
            row=row,
            task_id=task_id,
            decision=decision,
            override=override,
        )
        if auth_refusal is not None:
            return await self._store_and_return_refusal(outcome, auth_refusal)

        # 3. Phase 4 Step 6: adopt late work from a former holder (A3, C05).
        if isinstance(decision, CustodyDecideBodyDecisionAdoptLateWork):
            return await self._handle_adopt_late_work(
                verified=verified,
                sender=sender,
                row=row,
                task_id=task_id,
                seen_custody_token=seen_custody_token,
                decision=decision,
                outcome=outcome,
                now=now,
            )

        if row is None:
            return await self._store_and_return_refusal(
                outcome,
                _message("not_found", f"Task {task_id} was not found."),
            )

        if row.is_terminal or row.stop_requested:
            return await self._store_and_return_refusal(
                outcome,
                _message(
                    "request_closed",
                    f"Task {task_id} is already closed or stopping (state={row.state}).",
                ),
            )
        if row.custody_token < 1:
            return await self._store_and_return_refusal(
                outcome,
                _message("not_allowed", f"Task {task_id} has not been claimed yet."),
            )
        if seen_custody_token != row.custody_token:
            return await self._store_and_return_refusal(
                outcome,
                _message(
                    "stale_custody",
                    f"Seen custody_token {seen_custody_token} does not match current {row.custody_token}.",
                    current_custody_token=int(row.custody_token),
                ),
            )

        outbox = self._custody._outbox_fn()
        installation = self._custody._installation_fn()
        records = self._records_fn()
        trust = self._trust_fn()
        if outbox is None or not installation:
            raise RuntimeError("team_services outbox or installation identity is not ready for custody.decide")

        # 4-6. Re-evaluate under bounded retry if a concurrent same-holder re-claim refreshes custody_sequence.
        result = None
        for _seq_attempt in range(3):
            if _seq_attempt > 0:
                row = await asyncio.to_thread(self._repository.get, self._team_id, task_id)
                if row is None:
                    return await self._store_and_return_refusal(
                        outcome,
                        _message("not_found", f"Task {task_id} was not found."),
                    )
                if row.is_terminal or row.stop_requested:
                    return await self._store_and_return_refusal(
                        outcome,
                        _message(
                            "request_closed",
                            f"Task {task_id} is already closed or stopping (state={row.state}).",
                        ),
                    )
                if seen_custody_token != row.custody_token:
                    return await self._store_and_return_refusal(
                        outcome,
                        _message(
                            "stale_custody",
                            f"Seen custody_token {seen_custody_token} does not match current {row.custody_token}.",
                            current_custody_token=int(row.custody_token),
                        ),
                    )

            # Enforce active-person check so departed/disabled people's tasks are never reassigned
            # and their live AuthorityToken is never re-issued.
            if row.person_ref and self._people is not None:
                owner_person = await asyncio.to_thread(self._people.person_by_ref, row.person_ref)
                if owner_person is not None and not owner_person.active:
                    self._logger.warning(
                        "Refused custody.decide because task owner is inactive or departed. "
                        "event=custody_decide_owner_inactive team_id=%s task_id=%s person_ref=%s",
                        self._team_id,
                        task_id,
                        row.person_ref,
                    )
                    return await self._store_and_return_refusal(
                        outcome,
                        _message(
                            "request_closed",
                            f"Task {task_id} belongs to an inactive or departed person.",
                        ),
                    )

            # 4. Enforce custody window + host/session liveness unless gateway override is present.
            if override is None:
                window_refusal = await self._check_custody_window_open(
                    row,
                    installation=installation,
                    records=records,
                    trust=trust,
                    now=now,
                )
                if window_refusal is not None:
                    return await self._store_and_return_refusal(outcome, window_refusal)

            # 5. Resolve target (agent placement/session/host connection_class vs pool).
            to = decision.to
            target_kind = str(to.target)
            resolved_target: Optional[_ResolvedTarget] = None
            new_window: Optional[dict[str, Any]] = None
            if isinstance(to, CustodyDecideBodyDecisionReassignToAgent):
                if records is None or trust is None:
                    raise RuntimeError("StateRecords and TrustStore are required to verify target agent placement")
                resolved_target, target_refusal = await self._resolve_target_agent(
                    target_agent=str(to.agent),
                    installation=installation,
                    verified=verified,
                    records=records,
                    trust=trust,
                    now=now,
                )
                if target_refusal is not None or resolved_target is None:
                    return await self._store_and_return_refusal(
                        outcome,
                        target_refusal or _message("not_allowed", "Target agent could not be verified."),
                    )
                target_id = resolved_target.agent_id
                new_window = custody_window_for_host(resolved_target.connection_class, now)
            else:
                target_id = str(to.pool)

            same_type_self_takeover = (
                target_kind == "agent"
                and sender.agent_id == target_id
                and resolved_target is not None
                and row.holder_agent_type is not None
                and resolved_target.agent_type == row.holder_agent_type
            )
            moved_reason = "adopted_elsewhere" if same_type_self_takeover else "reassigned"

            def _build_moved(
                _old_row: TeamTaskCustodyRecord,
                old_holder: str,
                old_token: int,
                moved_seq: int,
            ) -> NewDurableOutboxEntry:
                return outbox.prepare_entry(
                    kind="custody.moved",
                    team=self._team_id,
                    body={
                        "task_id": task_id,
                        "custody_token": max(1, int(old_token)),
                        "sequence": int(moved_seq),
                        "reason": moved_reason,
                    },
                    audience={
                        "installation": installation,
                        "team": self._team_id,
                        "target": "agent",
                        "id": old_holder,
                    },
                    correlation={"task_id": task_id, "former_holder": old_holder, "reason": moved_reason},
                )

            def _build_confirmed(updated: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
                assert new_window is not None
                confirm_body: dict[str, Any] = {
                    "task_id": updated.task_id,
                    "custody_token": int(updated.custody_token),
                    "sequence": int(updated.custody_sequence),
                    "reason": "reassigned",
                    "custody_window": new_window,
                }
                if self._access_list_builder is not None:
                    access_list = self._access_list_builder.build_for_custody_row(
                        updated,
                        sequence=max(1, int(updated.access_list_sequence)),
                        now=now,
                    )
                    if access_list is not None:
                        confirm_body["access_list"] = access_list
                return outbox.prepare_entry(
                    kind="custody.confirmed",
                    team=self._team_id,
                    body=confirm_body,
                    audience={
                        "installation": installation,
                        "team": self._team_id,
                        "target": "agent",
                        "id": target_id,
                    },
                    authority=live_authority_token(updated.authority_token, now),
                    correlation={"task_id": updated.task_id, "holder": target_id, "reason": "reassigned"},
                )

            # 6. Commit custody transfer + outbox frames + stored CommandOutcome atomically.
            raw_from_checkpoint = wire_optional(decision.from_checkpoint)
            from_checkpoint = wire_dump(raw_from_checkpoint) if raw_from_checkpoint is not None else None

            def _build_checkpoint_steer(
                updated: TeamTaskCustodyRecord,
            ) -> Optional[NewDurableOutboxEntry]:
                if from_checkpoint is None:
                    return None
                return build_reassignment_checkpoint_steer_outbox(
                    outbox,
                    installation=installation,
                    team_id=self._team_id,
                    rec=updated,
                    recipient_agent_id=target_id,
                    checkpoint_ref=from_checkpoint,
                    now=now,
                )

            expected_seq = (
                int(row.custody_sequence) if (override is None and row.state == STATE_CLAIMED) else None
            )
            try:
                result = await asyncio.to_thread(
                    self._repository.decide_custody_reassign,
                    team_id=self._team_id,
                    task_id=task_id,
                    seen_custody_token=seen_custody_token,
                    target_kind="agent" if target_kind == "agent" else "pool",
                    target_id=target_id,
                    new_holder_runtime_id=resolved_target.runtime_id if resolved_target is not None else None,
                    new_holder_agent_type=resolved_target.agent_type if resolved_target is not None else None,
                    new_holder_session_id=resolved_target.session_id if resolved_target is not None else None,
                    new_custody_window=new_window,
                    now=now,
                    command_outcome=outcome,
                    from_checkpoint=from_checkpoint,
                    require_claimed_state=sender.is_worker,
                    expected_holder_agent_type=sender.agent_type if sender.is_worker else None,
                    expected_custody_sequence=expected_seq,
                    build_moved_outbox=_build_moved,
                    build_confirmed_outbox=_build_confirmed if target_kind == "agent" else None,
                    build_checkpoint_steer_outbox=(
                        _build_checkpoint_steer
                        if target_kind == "agent" and from_checkpoint is not None
                        else None
                    ),
                )
                break
            except CustodySequenceChanged:
                continue
            except OutcomeAlreadyStored as already:
                return already.reply
            except OutcomeKeyTaken as taken:
                return _message("not_allowed", str(taken))
            except CustodyDecideRefused as refused:
                stored_after = await asyncio.to_thread(self._repository.stored_command_outcome, outcome)
                if stored_after is not None:
                    try:
                        return outcome.answer_from(stored_after)
                    except OutcomeKeyTaken as taken:
                        return _message("not_allowed", str(taken))
                extra: dict[str, Any] = {}
                if refused.current_custody_token is not None:
                    extra["current_custody_token"] = max(1, int(refused.current_custody_token))
                return await self._store_and_return_refusal(
                    outcome,
                    _message(refused.outcome, refused.message, **extra),
                )
        if result is None:
            return _message(
                "custody_window_open",
                "The holder's custody state changed concurrently; retry later.",
            )

        # 7. Mirror to UA1_TEAM_VIEW_<team> FIRST, then publish custody.moved / custody.confirmed.
        await self._custody._sync_view_best_effort(result.record, now)
        for entry in result.outbox_entries:
            await self._custody._publish_entry_best_effort(entry)

        self._logger.info(
            "Reassigned task custody via custody.decide. event=team_custody_decided "
            "team=%s task_id=%s target=%s:%s custody_token=%d moved_reason=%s override=%s",
            self._team_id,
            task_id,
            target_kind,
            target_id,
            result.record.custody_token,
            moved_reason,
            override is not None,
        )
        await self._custody.notify_shared_work_task_moved(task_id)
        return result.reply

    async def _handle_adopt_late_work(
        self,
        *,
        verified: VerifiedFrame,
        sender: _SenderContext,
        row: Optional[TeamTaskCustodyRecord],
        task_id: str,
        seen_custody_token: int,
        decision: CustodyDecideBodyDecisionAdoptLateWork,
        outcome: CommandOutcome,
        now: datetime,
    ) -> dict[str, Any]:
        """Atomically adopt a pending former-holder ``task.result`` and optionally stop the current holder."""

        if row is None:
            return await self._store_and_return_refusal(
                outcome,
                _message("not_found", f"Task {task_id} was not found."),
            )
        if row.is_terminal or row.stop_requested:
            return await self._store_and_return_refusal(
                outcome,
                _message(
                    "request_closed",
                    f"Task {task_id} is already closed or stopping (state={row.state}).",
                ),
            )
        if row.custody_token < 1:
            return await self._store_and_return_refusal(
                outcome,
                _message("not_allowed", f"Task {task_id} has not been claimed yet."),
            )
        if seen_custody_token != row.custody_token:
            return await self._store_and_return_refusal(
                outcome,
                _message(
                    "stale_custody",
                    f"Seen custody_token {seen_custody_token} does not match current {row.custody_token}.",
                    current_custody_token=int(row.custody_token),
                ),
            )
        if row.person_ref and self._people is not None:
            owner_person = await asyncio.to_thread(self._people.person_by_ref, row.person_ref)
            if owner_person is not None and not owner_person.active:
                self._logger.warning(
                    "Refused custody.decide(adopt_late_work) because task owner is inactive or departed. "
                    "event=custody_decide_owner_inactive team_id=%s task_id=%s person_ref=%s",
                    self._team_id,
                    task_id,
                    row.person_ref,
                )
                return await self._store_and_return_refusal(
                    outcome,
                    _message(
                        "request_closed",
                        f"Task {task_id} belongs to an inactive or departed person.",
                    ),
                )

        outbox = self._custody._outbox_fn()
        installation = self._custody._installation_fn()
        if outbox is None or not installation:
            raise RuntimeError("team_services outbox or installation identity is not ready for custody.decide")

        late_message_id = str(decision.late_message_id or "").strip()
        stop_current = bool(wire_optional(decision.stop_current, False))
        decided_by = (
            str(verified.authority.token.person)
            if sender.is_gateway and verified.authority is not None and verified.authority.token.person
            else (sender.agent_id or "lead")
        )

        def _build_stop_current(old_row: TeamTaskCustodyRecord, _old_holder: str) -> NewDurableOutboxEntry:
            return self._custody.build_forward_stop_entry(
                old_row,
                stop_id=f"adopt_late:{task_id}:{late_message_id}",
                cascade=True,
                reason="Adopted late work from former holder.",
            )

        def _build_moved_current(
            _old_row: TeamTaskCustodyRecord,
            old_holder: str,
            old_token: int,
            moved_seq: int,
        ) -> NewDurableOutboxEntry:
            return outbox.prepare_entry(
                kind="custody.moved",
                team=self._team_id,
                body={
                    "task_id": task_id,
                    "custody_token": max(1, int(old_token)),
                    "sequence": int(moved_seq),
                    "reason": "adopted_elsewhere",
                },
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "agent",
                    "id": old_holder,
                },
                correlation={
                    "task_id": task_id,
                    "former_holder": old_holder,
                    "late_message_id": late_message_id,
                    "reason": "adopted_elsewhere",
                },
            )

        def _build_requester_result(
            updated_row: TeamTaskCustodyRecord,
            late_rec: LateWorkRecord,
        ) -> Optional[NewDurableOutboxEntry]:
            if updated_row.requester_target not in {"edge", "agent"} or not updated_row.requester_id:
                return None
            if updated_row.requester_target == "edge" and not updated_row.delivery_ref:
                return None
            late_body = late_rec.body
            raw_outcome = late_body.get("outcome")
            if not isinstance(raw_outcome, Mapping):
                return None
            outcome_copy = dict(raw_outcome)
            outcome_copy["custody_token"] = max(1, int(updated_row.custody_token))
            result_body: dict[str, Any] = {
                "task_id": updated_row.task_id,
                "sequence": max(1, int(updated_row.custody_sequence)),
                "outcome": outcome_copy,
            }
            if isinstance(late_body.get("summary"), str) and late_body["summary"].strip():
                result_body["summary"] = late_body["summary"]
            if isinstance(late_body.get("assumptions"), list) and late_body["assumptions"]:
                result_body["assumptions"] = list(late_body["assumptions"])
            raw_intent_ver = late_body.get("intent_version")
            if isinstance(raw_intent_ver, int) and not isinstance(raw_intent_ver, bool) and raw_intent_ver >= 0:
                result_body["intent_version"] = raw_intent_ver
            if isinstance(late_body.get("steering_seen"), str) and late_body["steering_seen"].strip():
                result_body["steering_seen"] = late_body["steering_seen"].strip()
            if isinstance(late_body.get("coordination"), list) and late_body["coordination"]:
                result_body["coordination"] = list(late_body["coordination"])
            late_ans = outcome_copy.get("answer")
            if outcome_copy.get("state") in {"completed", "partial"} and not (isinstance(late_ans, Mapping) and late_ans.get("forwarded_from_task_id")):
                if checks := [dict(item) for item in (late_body.get("completion_checks") or ()) if isinstance(item, Mapping)]:
                    result_body["completion_checks"] = checks
            if updated_row.requester_target == "edge" and updated_row.delivery_ref:
                result_body["delivery_ref"] = updated_row.delivery_ref
            if updated_row.conversation_id:
                result_body["conversation_id"] = updated_row.conversation_id
            return outbox.prepare_entry(
                kind="task.result",
                team=self._team_id,
                body=result_body,
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": updated_row.requester_target,
                    "id": updated_row.requester_id,
                },
                correlation={
                    "task_id": updated_row.task_id,
                    "adopted_late_message_id": late_rec.message_id,
                    "adopted_former_holder": late_rec.former_holder_agent_id,
                },
            )

        try:
            result = await asyncio.to_thread(
                self._repository.decide_adopt_late_work,
                team_id=self._team_id,
                task_id=task_id,
                seen_custody_token=seen_custody_token,
                late_message_id=late_message_id,
                stop_current=stop_current,
                decided_by=decided_by,
                now=now,
                command_outcome=outcome,
                build_stop_current_outbox=_build_stop_current,
                build_moved_current_outbox=_build_moved_current,
                build_requester_result_outbox=_build_requester_result,
            )
        except OutcomeAlreadyStored as already:
            return already.reply
        except OutcomeKeyTaken as taken:
            return _message("not_allowed", str(taken))
        except CustodyDecideRefused as refused:
            stored_after = await asyncio.to_thread(self._repository.stored_command_outcome, outcome)
            if stored_after is not None:
                try:
                    return outcome.answer_from(stored_after)
                except OutcomeKeyTaken as taken:
                    return _message("not_allowed", str(taken))
            extra: dict[str, Any] = {}
            if refused.current_custody_token is not None:
                extra["current_custody_token"] = max(1, int(refused.current_custody_token))
            return await self._store_and_return_refusal(
                outcome,
                _message(refused.outcome, refused.message, **extra),
            )

        await self._custody._sync_view_best_effort(result.record, now)
        for entry in result.outbox_entries:
            await self._custody._publish_entry_best_effort(entry)
        if (
            self._custody._blobs is not None
            and result.record.task_id == result.record.root_task_id
        ):
            await self._custody._blobs.mark_request_ended_for_task(
                result.record.task_id,
                ended_at=now,
                sender_is_lead=False,
                sender_is_team_services=True,
            )

        self._logger.info(
            "Adopted late work via custody.decide. event=team_custody_late_work_adopted "
            "team=%s task_id=%s late_message_id=%s holder=%s custody_token=%d stop_current=%s",
            self._team_id,
            task_id,
            late_message_id,
            result.record.holder_agent_id or "-",
            result.record.custody_token,
            stop_current,
        )
        return result.reply


__all__ = [
    "CUSTODY_DECIDE_KIND",
    "CustodyOperations",
]
