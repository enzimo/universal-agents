"""Shared setup for tests of scheduled runs using protocol 1 scheduler permits and ``svc.scheduler``.

A lead, a worker, and ``team_services.scheduler.SchedulerOperations`` share one test
process and one SQLite database (schedule rows, claims, the team's people, the task store).
Neither the lead nor the worker holds any signing key; only ``SchedulerOperations`` holds
the scheduler certificate. Requests to ``svc.scheduler`` (``run_context.sign``) go through
an in-memory process-host double that forwards a ``VerifiedFrame`` naming the asking agent
to ``SchedulerOperations.handle``.

Used by ``tests/test_scheduled_run_contexts.py``, ``tests/test_schedule_permits.py``,
``tests/test_schedule_final_runs.py``, and related scheduled-run identity tests.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    set_process_verifier,
)
from access_control.people_directory import PeopleDirectory
from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
from custom_agents import access_runtime, agent_requests
from custom_agents.agent_requests import configure_process_host
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.schedule_store import ScheduleStore
from custom_agents.scheduled_runtime import _fire_claimed_schedule
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import b64url, canonical_bytes
from custom_messages.wire.frame import body_model, verify_authority_token
from custom_messages.wire.models import AuthorityToken
from custom_transport.protocol1.authority_tokens import root_task_token
from storage.access_repository import AccessRepository
from team_services.scheduler import PermitPassResult, SchedulerOperations
from team_services.schedules import ScheduleInstallDefaults, ScheduleOperations
from tests.broker_access_support import (
    broker_gateway_identity,
    broker_people_store,
    broker_person_ref,
    broker_scheduler_identity,
    broker_trust_store,
    forget_task_context_keys,
)
from tests.task_work_support import bind_task

TEAM = "team_1"
ANN = "usr_ann"
WORKER_TYPE = "WebResearchAgent"
WORKER_ID = "worker_1"
MANAGER_ID = "manager_1"
SCHEDULE_ID = "sched_launch_check"
NOW = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)
ROOT = Path(__file__).resolve().parents[1]
CEDAR = ROOT / "target" / "debug" / "ua-cedar-authorizer"
needs_cedar = pytest.mark.skipif(not CEDAR.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


def fake_verified_frame(
    kind: str,
    body: Mapping[str, Any],
    *,
    sender_agent: Optional[str],
    team: str = TEAM,
) -> Any:
    """Build a minimal VerifiedFrame double carrying ``issuer.agent`` and typed ``body``."""

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame

    typed_body = body_model(kind)[0].validate_python(dict(body))
    return VerifiedFrame(
        frame=SimpleNamespace(  # type: ignore[arg-type]
            kind=kind,
            message_id="msg_fake_1",
            idempotency_key=f"{kind}:fake",
            body_digest="0" * 43,
            issuer=SimpleNamespace(agent=sender_agent, team=team, runtime="lead"),
        ),
        body=typed_body,
        certificate=None,
        session=None,
        authority=None,
        replay_key=ReplayKey(installation="inst_test", runtime="lead", membership_epoch=1, message_id="msg_fake_1"),
        frame_digest="0" * 64,
        raw={"body": dict(body)},
    )


class _InMemoryBlobStore:
    """Minimal in-memory ``BlobStore`` for unit tests exercising >32KB ``schedules.install`` instructions."""

    def __init__(self) -> None:
        self._items: dict[str, bytes] = {}

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: Any,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        payload = bytes(data)
        digest = b64url(hashlib.sha256(payload).digest())
        self._items[digest] = payload
        ref: dict[str, Any] = {
            "sha256": digest,
            "size": len(payload),
            "media_type": media_type,
        }
        if name is not None:
            ref["name"] = name
        return ref

    async def get(self, ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
        data = self._items[str(ref["sha256"])]
        if max_bytes is not None and len(data) > max_bytes:
            raise ValueError(f"Blob exceeds max_bytes={max_bytes}")
        return data


class _FallbackPeopleStore:
    """Looks up people in the test's AccessRepository first, then falls back to ``broker_people_store()``."""

    def __init__(self, primary: Any, fallback: Any) -> None:
        self._primary = primary
        self._fallback = fallback

    def team_person(self, team_id: str, person_id: str) -> Any:
        found = self._primary.team_person(team_id, person_id)
        return found if found is not None else self._fallback.team_person(team_id, person_id)

    def team_person_by_ref(self, team_id: str, person_ref: str) -> Any:
        found = self._primary.team_person_by_ref(team_id, person_ref)
        return found if found is not None else self._fallback.team_person_by_ref(team_id, person_ref)

    def team_people(self, team_id: str) -> list[Any]:
        primary = list(self._primary.team_people(team_id)) if hasattr(self._primary, "team_people") else []
        seen = {getattr(p, "person_id", None) for p in primary}
        extra = [
            p
            for p in (self._fallback.team_people(team_id) if hasattr(self._fallback, "team_people") else [])
            if getattr(p, "person_id", None) not in seen
        ]
        return primary + extra

    def people_synced_at(self, team_id: str) -> Any:
        synced = self._primary.people_synced_at(team_id) if hasattr(self._primary, "people_synced_at") else None
        if synced is not None:
            return synced
        return self._fallback.people_synced_at(team_id) if hasattr(self._fallback, "people_synced_at") else None


def _verified_team_frame(
    kind: str,
    body: Mapping[str, Any],
    *,
    sender_agent: str,
    authority: Mapping[str, Any],
    team: str,
    sender_roles: Optional[frozenset[str]] = None,
    session_agent_role: Optional[str] = None,
) -> Any:
    """Validate ``body`` and ``authority`` with the real contract models and trust store."""

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame

    typed_body = body_model(kind)[0].validate_python(dict(body))
    now = datetime.now(timezone.utc)
    token = AuthorityToken.model_validate(dict(authority))
    verified_authority = verify_authority_token(
        token,
        dict(authority),
        broker_trust_store(),
        valid_at=now,
        now=now,
    )
    request_id = str(body.get("request_id") or uuid4().hex)
    digest = b64url(hashlib.sha256(canonical_bytes(dict(body))).digest())
    resolved_roles = sender_roles if sender_roles is not None else frozenset({"lead_host", "worker_host"})
    resolved_session_role = (
        session_agent_role
        if session_agent_role is not None
        else ("lead" if "lead" in sender_agent or "manager" in sender_agent else "worker")
    )
    sender_cert = SimpleNamespace(
        installation=verified_authority.certificate.installation,
        runtime="lead",
        roles=resolved_roles,
    )
    idem = f"{kind}:{request_id}"
    return VerifiedFrame(
        frame=SimpleNamespace(  # type: ignore[arg-type]
            kind=kind,
            message_id=request_id,
            idempotency_key=idem,
            body_digest=digest,
            issuer=SimpleNamespace(agent=sender_agent, team=team, runtime="lead"),
        ),
        body=typed_body,
        authority=verified_authority,
        certificate=sender_cert,  # type: ignore[arg-type]
        session=SimpleNamespace(agent_role=resolved_session_role, agent_type="TeamArchitect"),  # type: ignore[arg-type]
        replay_key=ReplayKey(
            installation=verified_authority.certificate.installation,
            runtime="lead",
            membership_epoch=1,
            message_id=request_id,
        ),
        frame_digest="0" * 64,
        raw={
            "kind": kind,
            "body": dict(body),
            "idempotency_key": idem,
            "body_digest": digest,
        },
    )


def seed_test_task_custody(
    custody_repo: Any,
    *,
    team_id: str,
    task_id: str,
    holder_agent_id: str,
    root_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    schedule_id: Optional[str] = None,
    person_ref: Optional[str] = None,
    authority_token: Optional[dict[str, Any]] = None,
    request_id: Optional[str] = None,
    person_id: Optional[str] = None,
) -> None:
    """Seed one claimed custody row in ``team_services_task_custody`` (and open ``change_requests``) for tests."""

    from custom_messages.wire.authority_bindings import is_schedule_permit_binding
    from storage.change_ledger import ChangeRequestStore
    from storage.team_custody_repository import NewTaskCustodyRequest

    now = datetime.now(timezone.utc)
    resolved_root = root_task_id or task_id
    effective_task_id = task_id
    existing = custody_repo.get(team_id, effective_task_id)
    if existing is not None and (
        existing.holder_agent_id != holder_agent_id
        or existing.root_task_id != resolved_root
        or (person_ref is not None and existing.person_ref != person_ref)
    ):
        effective_task_id = f"seed:{effective_task_id}:{holder_agent_id}"
    resolved_request_id = str(request_id or "").strip() or f"req_{effective_task_id}"
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=team_id,
            task_id=effective_task_id,
            root_task_id=resolved_root,
            parent_task_id=parent_task_id,
            request_id=resolved_request_id,
            task_number=1,
            origin="schedule_run" if schedule_id else ("delegation" if parent_task_id else "person_request"),
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id=holder_agent_id,
            dispatch_message_id=f"msg_{effective_task_id}",
            authority_token=authority_token,
            person_ref=person_ref,
            schedule_id=schedule_id,
            objective_id=None,
            copy_expires_at=None,
            now=now,
        )
    )
    custody_repo.process_claim(
        team_id=team_id,
        task_id=effective_task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id="lead",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host", "worker_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    storage_settings = getattr(custody_repo, "settings", None) or getattr(custody_repo, "_storage_settings", None)
    if storage_settings is not None and resolved_request_id and not is_schedule_permit_binding(resolved_request_id):
        resolved_person = str(person_id or "").strip()
        if not resolved_person and person_ref:
            try:
                rec = AccessRepository(storage_settings).team_person_by_ref(team_id, person_ref)
                if rec is not None:
                    resolved_person = str(rec.person_id)
            except Exception:
                pass
            if not resolved_person:
                try:
                    rec = broker_people_store().team_person_by_ref(team_id, person_ref)
                    if rec is not None:
                        resolved_person = str(rec.person_id)
                except Exception:
                    pass
        if resolved_person:
            ChangeRequestStore(storage_settings).open(
                team_id=team_id,
                request_id=resolved_request_id,
                person_id=resolved_person,
                root_task_id=resolved_root,
                now=now,
            )


def seed_test_permit_run(
    store: ScheduleStore,
    *,
    team_id: str,
    schedule_id: str,
    task_id: str,
    request_id: str,
    agent_id: str,
    person_id: str,
    named_agent_type: str = "TeamArchitect",
    now: Optional[datetime] = None,
) -> None:
    """Seed real production records for a locally claimed permit-backed scheduled run (C39).

    Inserts an admitted ``ScheduleOccurrenceV1`` in ``schedule_occurrences`` and opens the
    matching ``change_requests`` row with ``request_id=<context_id>`` and ``root_task_id=<task_id>``
    (matching ``commit_admission`` + ``record_task_request_state``) without creating a custody row.
    """

    from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
    from storage.change_ledger import ChangeRequestStore
    from storage.schedule_worker_repository import occurrence_index_columns

    at = now or datetime.now(timezone.utc)
    occ = ScheduleOccurrenceV1(
        occurrence_id=f"occ_{task_id}",
        schedule_id=schedule_id,
        due_at=at.isoformat(),
        task_id=task_id,
        team_id=team_id,
        owner_canonical_user_id=person_id,
        named_agent_type=named_agent_type,
        execution_digest="test-digest",
        agent_id=agent_id,
        claim_token=f"claim_{task_id}",
        state="admitted",
        created_at_utc=at,
        admitted_at_utc=at,
    )
    state, due_at, admitted_at, finished_at = occurrence_index_columns(occ)
    repo = store.worker_records
    p = repo.dialect.bind
    with repo._connect() as conn:
        conn.execute(
            f"INSERT INTO schedule_occurrences("
            f"occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
            f"state,due_at,admitted_at,finished_at,payload_json"
            f") VALUES ({','.join([p] * 11)}) ON CONFLICT(occurrence_id) DO NOTHING",
            (
                occ.occurrence_id,
                occ.schedule_id,
                occ.task_id,
                occ.team_id,
                occ.owner_canonical_user_id,
                occ.agent_id,
                state,
                due_at,
                admitted_at,
                finished_at,
                occ.model_dump_json(),
            ),
        )
        conn.commit()
    storage_settings = getattr(store, "_storage_settings", None)
    if storage_settings is not None:
        ChangeRequestStore(storage_settings).open(
            team_id=team_id,
            request_id=request_id,
            person_id=person_id,
            root_task_id=task_id,
            now=at,
        )


class FakeSchedulerHost:
    """In-memory ``AgentProcessHost`` double routing ``svc.scheduler`` and ``svc.team`` (``schedules.install``)."""

    def __init__(
        self,
        scheduler: Optional[SchedulerOperations] = None,
        *,
        schedule_ops: Optional[ScheduleOperations] = None,
        team: str = TEAM,
    ) -> None:
        self.scheduler = scheduler
        self.schedule_ops = schedule_ops
        self.team = team
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.team_requests: list[tuple[str, str, dict[str, Any]]] = []
        self.custom_handler: Optional[Callable[[str, dict[str, Any], str], Any]] = None
        self.team_agents = None
        self.loop = None
        self.blob_store = _InMemoryBlobStore()
        self.profile = SimpleNamespace(runtime=f"fake-host-{team.replace('_', '-')}")
        self.logger = logging.getLogger("test.fake_scheduler_host")

    def report(self, *_args: Any, **_kwargs: Any) -> None:
        """No-op state report hook for tests where ``_PROCESS_HOST`` is a ``FakeSchedulerHost``."""

    def usable_partitions(self) -> tuple[int, ...]:
        return ()

    def cannot_ask(self, _agent_id: str) -> Any:
        return None

    async def ask_scheduler(
        self,
        kind: str,
        body: Mapping[str, Any],
        *,
        sender_agent: str,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        payload = dict(body)
        self.requests.append((sender_agent, payload))
        if self.custom_handler is not None:
            result = self.custom_handler(kind, payload, sender_agent)
            if asyncio.iscoroutine(result):
                return await result
            return result
        if self.scheduler is None:
            raise RuntimeError("No test scheduler is bound on this FakeSchedulerHost.")
        verified = fake_verified_frame(kind, payload, sender_agent=sender_agent, team=self.team)
        return await self.scheduler.handle(verified)

    def _resolve_schedule_ops(self, authority: Mapping[str, Any]) -> tuple[ScheduleOperations, str]:
        if self.schedule_ops is not None:
            return self.schedule_ops, self.team
        from custom_tools.runtime_context import get_agent_ref

        agent = get_agent_ref()
        if agent is None:
            raise RuntimeError("No active agent or bound ScheduleOperations for in-process schedules.install.")
        store = agent.stores.schedule_store
        if store is None:
            raise RuntimeError("Active test agent has no stores.schedule_store.")
        team_id = str(getattr(agent, "team_id", "") or authority.get("audience", {}).get("team") or self.team)
        storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
        people_store: Any = broker_people_store()
        if storage is not None:
            people_store = _FallbackPeopleStore(AccessRepository(storage), people_store)
        people = PeopleDirectory(people_store, team_id)
        task_info = getattr(getattr(agent, "task_manager", None), "_task_info", None)
        response_route = getattr(getattr(task_info, "header", None), "response_routing_key", None)
        ops = ScheduleOperations(
            store,
            people,
            None,
            lambda person: bool(set(person.roles) & {"owner", "admin"}),
            lambda: datetime.now(timezone.utc),
            logging.getLogger("test.team_schedules"),
            blobs=self.blob_store,
            conversations=agent.stores.conversation_store,
            install_defaults=ScheduleInstallDefaults(
                lead_agent_type=str(getattr(agent, "named_agent_type", None) or "TeamArchitect"),
                response_route=response_route,
                default_timezone=getattr(agent, "instance_timezone", None),
            ),
        )
        return ops, team_id

    async def ask_team(
        self,
        kind: str,
        body: Mapping[str, Any],
        *,
        sender_agent: str,
        authority: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        payload = dict(body)
        self.team_requests.append((sender_agent, kind, payload))
        if kind != "schedules.install":
            raise RuntimeError(f"FakeSchedulerHost does not handle svc.team kind {kind!r}")
        if authority is None:
            raise RuntimeError("schedules.install requires an authority token")
        ops, team_id = self._resolve_schedule_ops(authority)
        # Seed in-process test custody strictly for the active test agent's own currently held task.
        from custom_tools.runtime_context import current_task_work, get_agent_ref

        active_agent = get_agent_ref()
        active_agent_id = getattr(active_agent, "agent_id", None) or getattr(active_agent, "id", None)
        bound_id = str(authority.get("bound_to", {}).get("id") or "")
        sched_id = authority.get("schedule_id")
        if (
            active_agent is not None
            and active_agent_id == sender_agent
            and ops._custody_repository is not None
        ):
            tm = getattr(active_agent, "task_manager", None)
            active_work = current_task_work()
            task_info = getattr(tm, "_task_info", None)
            if task_info is None and tm is not None:
                get_info = getattr(tm, "get_task_info", None)
                if callable(get_info):
                    for candidate_id in (
                        bound_id,
                        getattr(tm, "current_task_id", None),
                        getattr(active_work, "task_id", None),
                    ):
                        if candidate_id:
                            task_info = get_info(str(candidate_id))
                            if task_info is not None:
                                break
                if task_info is None:
                    tasks_map = getattr(getattr(tm, "task_state", None), "tasks", None)
                    if isinstance(tasks_map, dict):
                        for candidate in tasks_map.values():
                            c_tid = getattr(getattr(candidate, "task", None), "task_id", None)
                            c_root = getattr(candidate, "protocol1_root_task_id", None)
                            c_gw = getattr(getattr(candidate, "meta", None), "gateway_context", None)
                            c_sched = getattr(c_gw, "scheduled_job_id", None)
                            if (
                                (bound_id and (c_tid == bound_id or c_root == bound_id))
                                or (sched_id and c_sched == sched_id)
                            ):
                                task_info = candidate
                                break
                        if task_info is None and tasks_map:
                            task_info = next(iter(tasks_map.values()))
            if task_info is not None or active_work is not None:
                active_task_id = (
                    getattr(getattr(task_info, "task", None), "task_id", None)
                    if task_info is not None
                    else getattr(active_work, "task_id", None)
                )
                seed_root_id = bound_id or str(active_task_id or "")
                seed_task_id = bound_id if (sched_id and bound_id) else str(active_task_id or bound_id or "")
                raw_person = authority.get("person")
                seed_person_ref = str(raw_person) if isinstance(raw_person, str) and raw_person else None
                seed_sched_id = str(sched_id) if isinstance(sched_id, str) and sched_id else None
                needs_seed = bool(seed_root_id) and not ops._custody_repository.holds_root_task(
                    team_id,
                    sender_agent,
                    seed_root_id,
                    person_ref=seed_person_ref,
                    schedule_id=seed_sched_id,
                )
                if not needs_seed and seed_sched_id:
                    needs_seed = not ops._custody_repository.holds_schedule_task(
                        team_id, sender_agent, seed_sched_id, person_ref=seed_person_ref
                    )
                if needs_seed and seed_task_id:
                    from custom_messages.wire.authority_bindings import (
                        is_schedule_permit_binding,
                    )

                    if not is_schedule_permit_binding(bound_id):
                        seed_test_task_custody(
                            ops._custody_repository,
                            team_id=team_id,
                            task_id=seed_task_id,
                            root_task_id=seed_root_id or seed_task_id,
                            holder_agent_id=sender_agent,
                            schedule_id=seed_sched_id,
                            person_ref=seed_person_ref,
                            request_id=str(authority.get("bound_to", {}).get("request_id") or "").strip() or None,
                        )
        verified = _verified_team_frame(
            kind, payload, sender_agent=sender_agent, authority=authority, team=team_id
        )
        reply = await ops.handle(verified)
        body_model(f"{kind}.reply")[0].validate_python(reply)
        return reply


def bind_test_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    store: ScheduleStore,
    team_id: str,
    storage_settings: Any | None = None,
    people_store: Any | None = None,
    identity: Any | None = None,
    heartbeat_store: HeartbeatStore | None = None,
) -> SimpleNamespace:
    """Wire protocol 1 ``SchedulerOperations`` and ``ScheduleOperations`` onto an existing store."""

    if storage_settings is not None:
        access_repo: Any = AccessRepository(storage_settings)
        merged_people: Any = _FallbackPeopleStore(access_repo, broker_people_store())
    elif people_store is not None:
        access_repo = people_store
        merged_people = people_store
    else:
        access_repo = broker_people_store()
        merged_people = access_repo
    people = PeopleDirectory(merged_people, team_id)
    verifier = AuthorityTokenVerifier(broker_trust_store(), people=merged_people)
    set_process_verifier(verifier)

    scheduler_state: dict[str, Any] = {
        "identity": identity if identity is not None else broker_scheduler_identity(team_id)
    }

    def _heartbeat_store() -> HeartbeatStore:
        if heartbeat_store is not None:
            return heartbeat_store
        if storage_settings is not None:
            return HeartbeatStore(storage_settings=storage_settings)
        from storage.config import resolve_storage_settings

        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(store._repository._db_path)}})
        return HeartbeatStore(storage_settings=settings)

    scheduler = SchedulerOperations(
        store,
        people,
        team_id,
        identity_fn=lambda: scheduler_state["identity"],
        verifier_fn=lambda: verifier,
        heartbeat_store_fn=_heartbeat_store,
        clock=lambda: datetime.now(timezone.utc),
        logger=logging.getLogger("test.scheduler"),
    )
    blob_store = _InMemoryBlobStore()
    schedule_ops = ScheduleOperations(
        store,
        people,
        None,
        lambda person: bool(set(person.roles) & {"owner", "admin"}),
        lambda: datetime.now(timezone.utc),
        logging.getLogger("test.team_schedules"),
        blobs=blob_store,
        on_schedule_installed=scheduler.issue_permit_for_schedule,
    )
    host = FakeSchedulerHost(scheduler, schedule_ops=schedule_ops, team=team_id)
    host.blob_store = blob_store
    monkeypatch.setattr(agent_requests, "_PROCESS_HOST", host)
    return SimpleNamespace(
        scheduler=scheduler,
        schedule_ops=schedule_ops,
        scheduler_state=scheduler_state,
        host=host,
        verifier=verifier,
        people=people,
        access_repo=access_repo,
    )


def build_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Build a test world with protocol 1 trust, ``SchedulerOperations``, lead, and worker.

    Call ``cleanup_world(world)`` or ``forget_task_context_keys()`` after the test.
    """

    forget_task_context_keys()
    db_path = str(tmp_path / "manager.db")
    tasks = TaskManager(db_path=db_path)
    tasks.set_owner_identity(agent_id=WORKER_ID, agent_name="researcher", team_id=TEAM, named_agent_type=WORKER_TYPE)
    store = ScheduleStore(db_path=db_path, storage_settings=tasks.storage_settings)
    access_repo = AccessRepository(tasks.storage_settings)
    people = PeopleDirectory(access_repo, TEAM)
    verifier = AuthorityTokenVerifier(broker_trust_store(), people=access_repo)
    set_process_verifier(verifier)

    scheduler_state: dict[str, Any] = {"identity": broker_scheduler_identity(TEAM)}
    scheduler = SchedulerOperations(
        store,
        people,
        TEAM,
        identity_fn=lambda: scheduler_state["identity"],
        verifier_fn=lambda: verifier,
        heartbeat_store_fn=lambda: HeartbeatStore(db_path=db_path, storage_settings=tasks.storage_settings),
        clock=lambda: datetime.now(timezone.utc),
        logger=logging.getLogger("test.scheduler"),
    )
    host = FakeSchedulerHost(scheduler, team=TEAM)
    monkeypatch.setattr(agent_requests, "_PROCESS_HOST", host)

    manager = SimpleNamespace(
        id=MANAGER_ID,
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tasks,
        stores=AgentStoreRegistry(schedule_store=store),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    worker = worker_agent(tasks, store, WORKER_ID)
    return SimpleNamespace(
        tasks=tasks,
        store=store,
        access_repo=access_repo,
        people=people,
        verifier=verifier,
        scheduler=scheduler,
        scheduler_state=scheduler_state,
        host=host,
        bus=SimpleNamespace(published=host.requests),
        manager=manager,
        worker=worker,
        db_path=db_path,
    )


def worker_agent(tasks: TaskManager, store: ScheduleStore, agent_id: str) -> SimpleNamespace:
    worker = SimpleNamespace(
        id=agent_id,
        name="researcher",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type=WORKER_TYPE,
        task_manager=tasks,
        schedule_workers={},
        paused=False,
        is_executing=True,  # queue the run instead of starting a model turn
        main_lane_busy=True,  # the main lane (runtime_hosting.agent_execution)
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(task=None),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        continue_pending_work=AsyncMock(),
        ensure_request_timezone=lambda meta, top_level_request: meta,
        logger=logging.getLogger("test.worker"),
        stores=AgentStoreRegistry(
            schedule_store=store,
            conversation_store=None,
        ),
    )
    return worker


def record_people(world, *people: tuple[str, PersonStanding, tuple[str, ...]]) -> None:
    """What the gateway keeps in the access store: each person's standing and current roles."""

    AccessRepository(world.tasks.storage_settings).replace_people(
        TEAM,
        [
            TeamPersonV1(
                person_ref=broker_person_ref(person_id),
                team_id=TEAM,
                person_id=person_id,
                standing=standing,
                roles=roles,
                changed_at_utc=NOW,
            )
            for person_id, standing, roles in people
        ],
        at=NOW,
    )


def record_ann(world, standing: PersonStanding, roles: tuple[str, ...] = ("member",)) -> None:
    record_people(world, (ANN, standing, roles))


def issue_permits(world, now: datetime | None = None) -> PermitPassResult:
    """Run one ``SchedulerOperations.renew_permits`` pass."""

    return world.scheduler.renew_permits(now=now)


def save_schedule(
    world,
    *,
    schedule_id: str = SCHEDULE_ID,
    owner: str | None = ANN,
    vouched: bool = True,
    heartbeat_source_id: str | None = None,
) -> ScheduledMessage:
    """A daily check for the research worker, saved from its owner's request.

    ``vouched``: the gateway signed the request's protocol 1 root-task token for the owner.
    """

    signed = None
    if vouched and owner:
        signed = AuthorityTokenRecord.model_validate(
            root_task_token(
                broker_gateway_identity(TEAM),
                team=TEAM,
                root_task_id=f"task_{schedule_id}",
                request_id=f"task_context_{schedule_id}",
                person_ref=broker_person_ref(owner),
                issued=datetime.now(timezone.utc),
            )
        )
    schedule = ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=f"heartbeat:{heartbeat_source_id}" if heartbeat_source_id else "Starship launch check",
        management_class=ScheduleManagementClass.SYSTEM if heartbeat_source_id else ScheduleManagementClass.USER,
        system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER if heartbeat_source_id else None,
        payload=Task(task_id=f"task_{schedule_id}", task_type=MessageMetaType.REQUEST, problem_statement="Check launches."),
        payload_header=MessageHeader(from_agent_id="gateway", to_routing_path=MANAGER_ID),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id=owner,
                delivery_ref=f"dr_{b64url(hashlib.sha256(schedule_id.encode('utf-8')).digest())}",
                task_context=signed,
                heartbeat_source_id=heartbeat_source_id,
            )
        ),
        interval_ms=86_400_000,  # daily, until removed
        repeat_count=None,
        next_fire_at=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),  # due now
    )
    world.store.add(
        schedule,
        claim_team_id=TEAM,
        claim_named_agent_type=WORKER_TYPE,
        owner_vouched=vouched,
    )
    return schedule


def claim(world, agent_id: str = WORKER_ID, schedule_id: str = SCHEDULE_ID) -> dict:
    claimed = world.store.claim_next_due(
        claimer_agent_id=agent_id, claimer_named_agent_type=WORKER_TYPE, claimer_team_id=TEAM
    )
    assert claimed is not None and claimed["schedule_id"] == schedule_id
    return claimed


async def subscribe(world) -> None:
    """Ensure the test process host is configured for ``svc.scheduler`` requests."""

    configure_process_host(world.host)


async def fire(world, claimed: dict, agent=None) -> dict:
    deadlines: dict = {}

    async def no_sleep(_seconds: float) -> None:
        return None

    await _fire_claimed_schedule(agent or world.worker, claimed, deadlines, no_sleep)
    return deadlines


def queued(world) -> list:
    return world.tasks.list_task_infos()


def queued_run(world):
    runs = queued(world)
    assert len(runs) == 1
    return runs[0]


def run_context(task_info, world=None):
    gw = task_info.meta.gateway_context
    verifier = world.verifier if world is not None else access_runtime.context_verifier()
    lookup = ScheduleRunLookup.from_storage(world.tasks.storage_settings) if world is not None else None
    return resolve_task_identity(
        verifier=verifier,
        team_id=TEAM,
        task_context=gw.task_context,
        schedule_run=gw.schedule_run,
        schedule_runs=lookup,
    )


def claim_row(world) -> tuple:
    row = world.store._repository.get_schedule_row(SCHEDULE_ID)
    return row[15], row[16]


def access_agent(world, run) -> SimpleNamespace:
    """The worker as the access hook sees it while it runs ``run``."""

    access_runtime._runtime_access.cache_clear()
    bind_task(run.task.task_id)
    return SimpleNamespace(
        id=WORKER_ID,
        name="researcher",
        team_id=TEAM,
        named_agent_type=WORKER_TYPE,
        is_team_lead=False,
        access_role="worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(CEDAR)},
        task_manager=world.tasks,
        instance_root=None,
        test_task_id=run.task.task_id,
        stores=AgentStoreRegistry(schedule_store=world.store),
    )
