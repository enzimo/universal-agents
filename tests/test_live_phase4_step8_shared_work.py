"""Live operator-mode NATS >= 2.15.3 end-to-end verification for Phase 4 Step 8 (A5).

Fails loudly (never skips) if ``nats-server`` is absent or older than 2.15.3.

Runs real operator-mode ``nats-server`` 2.15.3 with separate per-role user JWT identities and
distinct NATS connections (team services, worker 1, worker 2, and gateway, hosted within the
pytest process following the repository's live NATS harness pattern) generated from
``contracts/messages/v1/generated/permissions/*.json`` and verifies:

1. Separate-identity worker coordination + Phase D ``claims_seen`` + busy-inbox control wake:
   - ``worker-host-1`` (``researcher-2``) claims ``file:team/live-report/`` via ``shared_work.claim``
     on ``svc.team``.
   - ``worker-host-2`` (``researcher-3``, with ``inbox_ready=lambda: False`` simulating a busy work
     inbox) sees ``shared_work.count == 1``, ``shared_work.check`` returning Request 1's claim,
     ``shared_work.claim`` returning ``claimed``, a covered write returning ``record_busy``, and
     Phase D ``check_writable_folder_claims`` blocking a command on ``team/live-report`` until
     ``claims_seen=True``.
   - ``researcher-3`` calls ``shared_work.wait`` on ``file:team/live-report/``.
   - ``researcher-2`` calls ``shared_work.release`` -> ``SharedWorkOperations`` grants the claim to
     Request 2 and delivers signed ``wait.ended(why="claim_granted")`` on
     ``work.control.researcher-3``, waking ``researcher-3`` even though its inbox is busy.

2. Restart mid-wait FIFO reconciliation & ``record_removed``:
   - Two waiting requests queue on ``file:team/fifo-dir/`` (Request B first, Request C second).
   - After Request A's claim expires/releases before flush, a restarted ``SharedWorkOperations``
     runs ``prepare()`` -> Request B (FIFO #1) receives signed ``wait.ended(why="claim_granted")``
     on ``work.control.researcher-2`` while Request C stays waiting.
   - Removing a covered schedule record (`on_record_removed`) delivers signed
     ``wait.ended(why="record_removed")`` on ``work.control.researcher-3`` with no claim granted.

3. Phase S ``schedule_kind_defaults`` & B11 deduplicated account setup across gateway restart over
   live operator-mode NATS 2.15.3:
   - Lead sends two signed ``credential.form.request`` frames over ``work.edge.web``; lead's
     ``WorkLedger`` records ``credential_form`` then display-only ``other_request_form`` (with
     bounded ``deadline_at``).
   - Gateway 1 receives both over live NATS, opens ONE broker form, persists the second as a
     waiter in ``gateway_credential_waiters``, and shuts down while the form is pending.
   - Gateway 2 starts fresh against the same store, calls ``recover_collections()``, the broker
     completes the form, and BOTH requests receive signed ``credential.form.result`` over live
     NATS ``work.agent.lead`` and close their lead ``WorkLedger`` waits.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import uuid
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.credential_workflow import (
    GatewayCredentialWorkflow,
    GatewayCredentialWorkflowSettings,
)
from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from assistant_gateway.store import GatewayStateStore
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.protocol1_control_work import (
    DecodedWaitEnded,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_work import (
    DecodedProtocol1CredentialFormResult,
    create_agent_protocol1_work_bridge,
)
from custom_agents.record_busy_enrichment import check_writable_folder_claims
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_agents.work_ledger import WorkLedger
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    ChangeRecordKind,
    ChangeRefusal,
    MessageMetaType,
    ProgressState,
)
from custom_messages.wire.frame import Receiver
from custom_tools.providers.schedules import (
    create_scheduled_job,
    manage_schedule_kind_defaults,
)
from custom_tools.runtime_context import set_agent_ref, task_work
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.live import LiveHost, utc_now
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.change_ledger import (
    ChangeRefused,
    ChangeType,
    PlannedChange,
    RecordRef,
    check_change,
    open_request,
    update_request_registry_metadata,
    work_writer,
)
from storage.config import SqliteStorageSettings, StorageSettings
from storage.coordination_repository import (
    WORK_CLAIMS_TABLE,
    CoordinationRepository,
    insert_claim_tx,
    on_record_removed,
    person_scope_for_key,
)
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.service import TeamServices
from team_services.sessions import SessionService
from team_services.shared_work import SharedWorkOperations
from tests.test_live_delegation_custody import (
    ALICE_ID,
    ALICE_REF,
    LEAD_AGENT_ID,
    WORKER1_AGENT_ID,
    WORKER2_AGENT_ID,
    _admit_into_tm,
    _connect_worker2,
    _issue_live_trust,
    _run_in_stack,
    _seed_people,
    _wait_until,
)
from tests.test_live_message_contract import (
    INSTALLATION,
    TEAM,
    connect,
    isolated_broker,  # noqa: F401 - pytest fixture
)
from tests.test_live_step7b_stops_handbacks import _provision_step7b_topology

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

LOGGER = logging.getLogger("test.live_phase4_step8")
_MIN_NATS_VERSION = (2, 15, 3)
TO_SERVICES = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
ALICE_DELIVERY_REF_1 = "dr_Phase4Step8LiveAliceRef0000000001"
ALICE_DELIVERY_REF_2 = "dr_Phase4Step8LiveAliceRef0000000002"


@pytest.fixture(scope="module", autouse=True)
def _require_nats_server_2_15_3() -> None:
    """Fail loudly (never silently skip) if nats-server is absent or older than 2.15.3 (A5)."""

    binary = os.environ.get("LIVE_TEST_NATS_SERVER") or shutil.which("nats-server")
    if not binary:
        pytest.fail("A5 requires nats-server >= 2.15.3 on PATH or LIVE_TEST_NATS_SERVER; none found.")
    proc = subprocess.run([binary, "--version"], capture_output=True, text=True, check=False)
    output = f"{proc.stdout} {proc.stderr}".strip()
    match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", output)
    if proc.returncode != 0 or match is None:
        pytest.fail(f"Could not determine nats-server version from {binary!r}: {output!r}")
    version = tuple(int(part) for part in match.groups())
    if version < _MIN_NATS_VERSION:
        pytest.fail(f"A5 requires nats-server >= 2.15.3, found {version} from {binary!r}.")


def _register_live_request(
    *,
    storage: StorageSettings,
    custody_repo: TeamCustodyRepository,
    gw_id: Any,
    task_id: str,
    root_task_id: str,
    holder_agent_id: str,
    holder_agent_type: str,
    holder_runtime: str,
    holder_role: str,
    title: str,
    now: datetime,
    person_id: str = ALICE_ID,
    person_ref: str = ALICE_REF,
    delivery_ref: str = ALICE_DELIVERY_REF_1,
) -> dict[str, Any]:
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=root_task_id,
            parent_task_id=None if task_id == root_task_id else root_task_id,
            request_id=root_task_id,
            task_number=1,
            origin="person_request",
            requester_id="web" if task_id == root_task_id else LEAD_AGENT_ID,
            requester_target="edge" if task_id == root_task_id else "agent",
            target_kind="agent",
            target_id=holder_agent_id,
            dispatch_message_id=str(uuid.uuid4()),
            authority_token=None,
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            delivery_ref=delivery_ref,
            conversation_id=f"conv-{root_task_id}",
            copy_expires_at=now + timedelta(days=7),
            now=now,
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id=holder_runtime,
        claimant_agent_type=holder_agent_type,
        claimant_roles=frozenset({"lead_host" if holder_role == "lead" else "worker_host"}),
        claimant_agent_types=frozenset({holder_agent_type}),
        claimant_session_role=holder_role,
        claimant_session_id=f"sess_{holder_agent_id}_{task_id}",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    with connect_sqlite(storage.sqlite.path) as conn:  # type: ignore[union-attr]
        open_request(conn, SQLITE, team_id=TEAM, request_id=root_task_id, person_id=person_id, now=now)
        update_request_registry_metadata(
            conn,
            SQLITE,
            team_id=TEAM,
            request_id=root_task_id,
            kind="chat",
            title=title,
            last_activity_at=now,
        )
        conn.commit()
    return root_task_token(
        gw_id,
        team=TEAM,
        root_task_id=root_task_id,
        request_id=root_task_id,
        person_ref=person_ref,
        issued=now,
    )


class _DummySessions(SessionService):
    def __init__(self) -> None:
        pass


@pytest.mark.asyncio
async def test_live_separate_identities_claim_wait_busy_inbox_control_wake_and_phase_d(
    isolated_broker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A5 Scenario 1+3 (separate NATS identities): worker1 claims folder -> worker2
    count/check/record_busy/Phase D/wait -> release -> wait.ended(claim_granted) wakes worker2 on
    work.control.<agent> even when inbox is busy."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path / "trust_s1", now)
    db_path = tmp_path / "team_s1.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    access_repo = _seed_people(storage, now)
    custody_repo = TeamCustodyRepository(storage)
    CoordinationRepository(storage)  # Ensure change_ledger & coordination tables exist.
    coord_repo = CoordinationRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        services_conn = await connect(stack, isolated_broker, "services")
        w1_conn = await connect(stack, isolated_broker, "worker")
        w2_conn = await _connect_worker2(stack, isolated_broker)

        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID)
        )

        ts_trust = trust_env["make_store"]("ts")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        stack.enter_context(
            use_process_verifier(AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo))
        )

        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)
        w1_live = LiveHost(w1_conn.nc, trust_env["worker1_id"], w1_trust, clock=utc_now)
        w2_live = LiveHost(w2_conn.nc, trust_env["worker2_id"], w2_trust, clock=utc_now)

        ts_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(storage),
            js=services_conn.nc.jetstream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: trust_env["ts_id"],
            clock=utc_now,
        )
        shared_work = SharedWorkOperations(
            coord_repo,
            people,
            custody_repo,
            access_service_fn=lambda: None,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            clock=utc_now,
            logger=LOGGER,
        )
        ts_svc = TeamServices(_DummySessions(), [shared_work.family()])
        sub = await ts_live.serve(
            "svc.team",
            Receiver(
                installation=INSTALLATION,
                team=TEAM,
                target="team_services",
                id=TEAM,
                runtime=trust_env["ts_id"].runtime,
            ),
            ts_svc.handle,
        )
        await services_conn.nc.flush()
        stack.push_async_callback(sub.unsubscribe)
        await _run_in_stack(stack, shared_work.run)

        # Worker 2 bridge with inbox_ready=False (busy inbox!) to prove work.control.<agent> still wakes!
        w2_tm = TaskManager(db_path=str(tmp_path / "w2_tm.db"))
        w2_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2_b.db")))
        w2_replay = Protocol1ReplayLedger(w2_db, receiver_scope=f"agent:{WORKER2_AGENT_ID}:s1")
        w2_waits_ended: list[DecodedWaitEnded] = []

        async def _w2_on_wait_ended(
            decoded: DecodedWaitEnded,
            _verified: Any,
            adm: ReplayAdmission,
            _taken_over: Optional[str] = None,
        ) -> ReplayStatus:
            w2_waits_ended.append(decoded)
            return w2_replay.record_standalone(adm)

        w2_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER2_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(w2_db),
            replay_ledger=w2_replay,
            js=w2_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:{trust_env['worker2_id'].runtime}",
            identity_provider=lambda: trust_env["worker2_id"],
            on_task_request=lambda d, adm: _admit_into_tm(w2_tm, d, w2_replay, adm)[1],  # type: ignore[arg-type,return-value]
            on_wait_ended=_w2_on_wait_ended,
            control_coordinator=Protocol1ControlCoordinator(agent_id=WORKER2_AGENT_ID),
            team_custody_repo=custody_repo,
            agent_role="worker",
            inbox_ready=lambda: False,  # Work inbox is BUSY!
            clock=utc_now,
        )
        await _run_in_stack(
            stack,
            lambda stop: w2_bridge.run(
                SimpleNamespace(live=w2_live, identity=trust_env["worker2_id"], nc=w2_conn.nc), stop
            ),
        )

        # Register two live requests for Alice across two distinct worker hosts.
        auth1 = _register_live_request(
            storage=storage,
            custody_repo=custody_repo,
            gw_id=trust_env["gw_id"],
            task_id="task_w1_1",
            root_task_id="req_live_1",
            holder_agent_id=WORKER1_AGENT_ID,
            holder_agent_type="researcher",
            holder_runtime=trust_env["worker1_id"].runtime,
            holder_role="worker",
            title="Draft quarterly report",
            now=now,
        )
        auth2 = _register_live_request(
            storage=storage,
            custody_repo=custody_repo,
            gw_id=trust_env["gw_id"],
            task_id="task_w2_2",
            root_task_id="req_live_2",
            holder_agent_id=WORKER2_AGENT_ID,
            holder_agent_type="researcher",
            holder_runtime=trust_env["worker2_id"].runtime,
            holder_role="worker",
            title="Update report charts",
            now=now,
        )

        # 1. Worker 1 claims file:team/live-report/ over live operator-mode NATS.
        claim1 = await w1_live.request(
            "shared_work.claim",
            {
                "request_id": "cmd_claim_live_1",
                "task_id": "task_w1_1",
                "resources": ["file:team/live-report/"],
                "reason": "Writing quarterly report tables",
            },
            TO_SERVICES,
            team=TEAM,
            agent=WORKER1_AGENT_ID,
            authority=auth1,
            timeout=5.0,
        )
        assert claim1.raw["body"]["outcome"] == "ok"
        claim1_id = claim1.raw["body"]["claim"]["claim_id"]

        # 2. Worker 2 checks count, check, and claim -> record_busy over live NATS.
        count2 = await w2_live.request(
            "shared_work.count",
            {"task_id": "task_w2_2"},
            TO_SERVICES,
            team=TEAM,
            agent=WORKER2_AGENT_ID,
            authority=auth2,
            timeout=5.0,
        )
        assert count2.raw["body"]["other_requests"] == 1
        assert count2.raw["body"]["holding_claims"] == 1

        check2 = await w2_live.request(
            "shared_work.check",
            {"task_id": "task_w2_2", "resources": ["file:team/live-report/"]},
            TO_SERVICES,
            team=TEAM,
            agent=WORKER2_AGENT_ID,
            authority=auth2,
            timeout=5.0,
        )
        assert check2.raw["body"]["outcome"] == "ok"
        assert len(check2.raw["body"]["resources"][0]["claims"]) == 1
        assert check2.raw["body"]["resources"][0]["claims"][0]["claim_id"] == claim1_id

        busy2 = await w2_live.request(
            "shared_work.claim",
            {
                "request_id": "cmd_claim_live_2",
                "task_id": "task_w2_2",
                "resources": ["file:team/live-report/"],
                "reason": "Want to edit charts",
            },
            TO_SERVICES,
            team=TEAM,
            agent=WORKER2_AGENT_ID,
            authority=auth2,
            timeout=5.0,
        )
        assert busy2.raw["body"]["outcome"] == "claimed"
        assert len(busy2.raw["body"]["conflicts"]) == 1

        # Covered write by Request 2 against a file inside Request 1's live claimed folder -> record_busy!
        with connect_sqlite(storage.sqlite.path) as conn:  # type: ignore[union-attr]
            with pytest.raises(ChangeRefused) as refused_exc:
                check_change(
                    conn,
                    SQLITE,
                    team_id=TEAM,
                    writer=work_writer(
                        person_id=ALICE_ID,
                        request_id="req_live_2",
                        checked=True,
                    ),
                    change=PlannedChange(
                        record=RecordRef(kind=ChangeRecordKind.FILE, key="team/live-report/q1.md"),
                        change_type=ChangeType.CHANGE,
                        fields=frozenset({"body"}),
                        current={"body": "draft"},
                        planned={"body": "chart update"},
                        current_version="v1",
                    ),
                    now=utc_now(),
                )
            assert refused_exc.value.reason is ChangeRefusal.RECORD_BUSY

        # 3. Phase D `claims_seen` pre-check over live NATS (remote host check path).
        from custom_messages.wire.authority_bindings import AuthorityTokenRecord
        from ua_kernel.instance_layout import InstanceLayout, workspace_scope

        loop = asyncio.get_running_loop()
        live_check_calls: list[list[str]] = []

        async def _live_ask_team(
            _agent: Any,
            kind: str,
            body: Mapping[str, Any],
            *,
            authority: Optional[Mapping[str, Any]] = None,
            timeout: float = 5.0,
            **_kwargs: Any,
        ) -> Mapping[str, Any]:
            live_check_calls.append(list(body.get("resources") or []))
            reply = await w2_live.request(
                kind,
                dict(body),
                TO_SERVICES,
                team=TEAM,
                agent=WORKER2_AGENT_ID,
                authority=authority or auth2,
                timeout=timeout,
            )
            return dict(reply.raw["body"])

        monkeypatch.setattr("custom_agents.record_busy_enrichment.ask_team", _live_ask_team)

        inst_root = tmp_path / "inst_s1"
        ws_root = InstanceLayout.at(inst_root).workspaces_dir
        (ws_root / "team" / "live-report").mkdir(parents=True, exist_ok=True)
        (ws_root / "agents").mkdir(parents=True, exist_ok=True)
        scope = workspace_scope(ws_root, ALICE_ID)
        _seed_people(w2_db, now)  # Local access table for signed-token check; no coordination tables in w2_db.
        w2_meta = SimpleNamespace(
            root_task_id="req_live_2",
            gateway_context=SimpleNamespace(
                canonical_user_id=ALICE_ID,
                task_context=AuthorityTokenRecord.model_validate(auth2),
            ),
        )
        w2_agent = SimpleNamespace(
            id=WORKER2_AGENT_ID,
            team_id=TEAM,
            named_agent_type="researcher",
            instance_root=inst_root,
            workspace_dir=str(ws_root),
            authorization_config={"enabled": False},
            protocol1=AgentProtocol1Collaborators(work_bridge=w2_bridge),
            turn_execution=AgentTurnExecutionState(runtime_loop=loop),
            should_exit=asyncio.Event(),
            pending_work=AgentPendingWorkState(owned_tasks=set()),
            logger=LOGGER,
            task_manager=SimpleNamespace(storage_settings=w2_db, get_task_info=lambda tid: SimpleNamespace(meta=w2_meta) if tid == "task_w2_2" else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: "req_live_2" if tid == "task_w2_2" else tid)),
        )

        def _run_phase_d() -> Optional[dict[str, Any]]:
            set_agent_ref(w2_agent)  # type: ignore[arg-type]
            try:
                with task_work("task_w2_2"):
                    return check_writable_folder_claims(
                        w2_agent,
                        scope,
                        tool_id="code:shell",
                        unconfined=False,
                        now=utc_now(),
                    )
            finally:
                set_agent_ref(None)

        phase_d_notice = await asyncio.to_thread(_run_phase_d)
        assert live_check_calls, "Phase D must have queried svc.team shared_work.check over live NATS"
        assert phase_d_notice is not None
        assert phase_d_notice["status"] == "error"
        assert phase_d_notice["reason_code"] == "claims_in_writable_folders"
        assert "claims_seen=true" in phase_d_notice["content"][0]["text"]
        assert any(c["claim_id"] == claim1_id for c in phase_d_notice["claims"])

        # 4. Worker 2 waits on file:team/live-report/ over live NATS.
        wait2 = await w2_live.request(
            "shared_work.wait",
            {
                "request_id": "cmd_wait_live_2",
                "task_id": "task_w2_2",
                "on": {
                    "type": "resource",
                    "resource": "file:team/live-report/",
                    "reason": "Waiting for quarterly report folder",
                },
            },
            TO_SERVICES,
            team=TEAM,
            agent=WORKER2_AGENT_ID,
            authority=auth2,
            timeout=5.0,
        )
        assert wait2.raw["body"]["outcome"] == "ok"
        wait2_id = wait2.raw["body"]["wait_id"]

        # 5. Worker 1 releases -> wait.ended(claim_granted) arrives on work.control.researcher-3
        #    EVEN THOUGH researcher-3's inbox is busy (inbox_ready=False)!
        rel1 = await w1_live.request(
            "shared_work.release",
            {"request_id": "cmd_rel_live_1", "task_id": "task_w1_1", "claim_id": claim1_id},
            TO_SERVICES,
            team=TEAM,
            agent=WORKER1_AGENT_ID,
            authority=auth1,
            timeout=5.0,
        )
        assert rel1.raw["body"]["outcome"] == "ok"

        await _wait_until(lambda: len(w2_waits_ended) >= 1, timeout=10.0)
        ended = w2_waits_ended[0]
        assert ended.wait_id == wait2_id
        assert ended.task_id == "task_w2_2"
        assert ended.ended["why"] == "claim_granted"
        assert "file:team/live-report/" in ended.ended["claim"]["resources"]


@pytest.mark.asyncio
async def test_live_restart_mid_wait_fifo_reconciliation_and_record_removed(
    isolated_broker: Any, tmp_path: Path  # noqa: F811
) -> None:
    """A5 Scenario 2: restart mid-wait reconciles FIFO grant to waiter #1 and delivers record_removed."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path / "trust_s2", now)
    db_path = tmp_path / "team_s2.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    access_repo = _seed_people(storage, now)
    custody_repo = TeamCustodyRepository(storage)
    CoordinationRepository(storage)  # Ensure change_ledger & coordination tables exist.
    coord_repo = CoordinationRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        services_conn = await connect(stack, isolated_broker, "services")
        w1_conn = await connect(stack, isolated_broker, "worker")
        w2_conn = await _connect_worker2(stack, isolated_broker)

        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID)
        )

        ts_trust = trust_env["make_store"]("ts2")
        w1_trust = trust_env["make_store"]("w1_2")
        w2_trust = trust_env["make_store"]("w2_2")
        stack.enter_context(
            use_process_verifier(AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo))
        )

        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)
        w1_live = LiveHost(w1_conn.nc, trust_env["worker1_id"], w1_trust, clock=utc_now)
        w2_live = LiveHost(w2_conn.nc, trust_env["worker2_id"], w2_trust, clock=utc_now)

        ts_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(storage),
            js=services_conn.nc.jetstream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: trust_env["ts_id"],
            clock=utc_now,
        )

        # Connect both worker control bridges to observe wait.ended deliveries.
        w1_waits: list[DecodedWaitEnded] = []
        w2_waits: list[DecodedWaitEnded] = []

        for agent_id, host_id, conn, live, bucket, tag in (
            (WORKER1_AGENT_ID, trust_env["worker1_id"], w1_conn, w1_live, w1_waits, "w1"),
            (WORKER2_AGENT_ID, trust_env["worker2_id"], w2_conn, w2_live, w2_waits, "w2"),
        ):
            tm = TaskManager(db_path=str(tmp_path / f"{tag}_tm2.db"))
            b_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{tag}_b2.db")))
            rep = Protocol1ReplayLedger(b_db, receiver_scope=f"agent:{agent_id}:s2")

            def _make_handler(target_list: list[DecodedWaitEnded], ledger: Protocol1ReplayLedger) -> Any:
                async def _h(
                    decoded: DecodedWaitEnded,
                    _verified: Any,
                    adm: ReplayAdmission,
                    _taken_over: Optional[str] = None,
                ) -> ReplayStatus:
                    target_list.append(decoded)
                    return ledger.record_standalone(adm)

                return _h

            bridge = create_agent_protocol1_work_bridge(
                team_id=TEAM,
                agent_id=agent_id,
                outbox_repository=Protocol1DurableOutboxRepository(b_db),
                replay_ledger=rep,
                js=conn.nc.jetstream(),
                owner_scope=f"host:{TEAM}:{host_id.runtime}",
                identity_provider=lambda hid=host_id: hid,  # type: ignore[misc]
                on_task_request=lambda d, adm, t=tm, r=rep: _admit_into_tm(t, d, r, adm)[1],  # type: ignore[arg-type,misc]
                on_wait_ended=_make_handler(bucket, rep),
                control_coordinator=Protocol1ControlCoordinator(agent_id=agent_id),
                team_custody_repo=custody_repo,
                agent_role="worker",
                inbox_ready=lambda: False,
                clock=utc_now,
            )
            await _run_in_stack(
                stack,
                lambda stop, b=bridge, lv=live, hid=host_id, nc=conn.nc: b.run(
                    SimpleNamespace(live=lv, identity=hid, nc=nc), stop
                ),
            )

        # Register 3 requests: A holds folder, B (worker1) waits #1, C (worker2) waits #2.
        auth_a = _register_live_request(
            storage=storage, custody_repo=custody_repo, gw_id=trust_env["gw_id"],
            task_id="task_fifo_a", root_task_id="req_fifo_a",
            holder_agent_id=LEAD_AGENT_ID, holder_agent_type="TeamArchitect",
            holder_runtime=trust_env["lead_id"].runtime, holder_role="lead",
            title="Holder A", now=now,
        )
        auth_b = _register_live_request(
            storage=storage, custody_repo=custody_repo, gw_id=trust_env["gw_id"],
            task_id="task_fifo_b", root_task_id="req_fifo_b",
            holder_agent_id=WORKER1_AGENT_ID, holder_agent_type="researcher",
            holder_runtime=trust_env["worker1_id"].runtime, holder_role="worker",
            title="Waiter B (FIFO 1)", now=now,
        )
        auth_c = _register_live_request(
            storage=storage, custody_repo=custody_repo, gw_id=trust_env["gw_id"],
            task_id="task_fifo_c", root_task_id="req_fifo_c",
            holder_agent_id=WORKER2_AGENT_ID, holder_agent_type="researcher",
            holder_runtime=trust_env["worker2_id"].runtime, holder_role="worker",
            title="Waiter C (FIFO 2)", now=now,
        )

        # Phase 1: Start team_services instance 1 (no background runner yet so we control restart!).
        sw1 = SharedWorkOperations(
            coord_repo,
            people,
            custody_repo,
            access_service_fn=lambda: None,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            clock=utc_now,
            logger=LOGGER,
        )
        ts_svc1 = TeamServices(_DummySessions(), [sw1.family()])
        sub1 = await ts_live.serve(
            "svc.team",
            Receiver(
                installation=INSTALLATION,
                team=TEAM,
                target="team_services",
                id=TEAM,
                runtime=trust_env["ts_id"].runtime,
            ),
            ts_svc1.handle,
        )
        await services_conn.nc.flush()
        try:
            # Seed an active claim by A that will expire before restart, plus schedule claim by A.
            with connect_sqlite(storage.sqlite.path) as conn:  # type: ignore[union-attr]
                insert_claim_tx(
                    conn,
                    SQLITE,
                    team_id=TEAM,
                    claim_id="claim_fifo_a",
                    request_id="req_fifo_a",
                    root_task_id="req_fifo_a",
                    person_id=ALICE_ID,
                    agent_id=LEAD_AGENT_ID,
                    task_id="task_fifo_a",
                    reason="Holding folder",
                    resources=("file:team/fifo-dir/",),
                    created_at=now,
                    ends_at=now + timedelta(minutes=5),
                )
                insert_claim_tx(
                    conn,
                    SQLITE,
                    team_id=TEAM,
                    claim_id="claim_sched_rm_a",
                    request_id="req_fifo_a",
                    root_task_id="req_fifo_a",
                    person_id=ALICE_ID,
                    agent_id=LEAD_AGENT_ID,
                    task_id="task_fifo_a",
                    reason="Editing schedule",
                    resources=("record:schedule:sched_live_rm_1",),
                    created_at=now,
                    ends_at=now + timedelta(minutes=5),
                )
                conn.commit()
            del auth_a

            # Waiter B queues #1, Waiter C queues #2 on file:team/fifo-dir/.
            wb = await w1_live.request(
                "shared_work.wait",
                {
                    "request_id": "cmd_fifo_wb",
                    "task_id": "task_fifo_b",
                    "on": {"type": "resource", "resource": "file:team/fifo-dir/", "reason": "FIFO 1"},
                },
                TO_SERVICES, team=TEAM, agent=WORKER1_AGENT_ID, authority=auth_b, timeout=5.0,
            )
            assert wb.raw["body"]["outcome"] == "ok"
            wb_id = wb.raw["body"]["wait_id"]

            wc = await w2_live.request(
                "shared_work.wait",
                {
                    "request_id": "cmd_fifo_wc",
                    "task_id": "task_fifo_c",
                    "on": {"type": "resource", "resource": "file:team/fifo-dir/", "reason": "FIFO 2"},
                },
                TO_SERVICES, team=TEAM, agent=WORKER2_AGENT_ID, authority=auth_c, timeout=5.0,
            )
            assert wc.raw["body"]["outcome"] == "ok"

            # Waiter C also queues on schedule:sched_live_rm_1 which will be removed.
            w_rm = await w2_live.request(
                "shared_work.wait",
                {
                    "request_id": "cmd_rm_wc",
                    "task_id": "task_fifo_c",
                    "on": {"type": "resource", "resource": "record:schedule:sched_live_rm_1", "reason": "Wait for schedule"},
                },
                TO_SERVICES, team=TEAM, agent=WORKER2_AGENT_ID, authority=auth_c, timeout=5.0,
            )
            assert w_rm.raw["body"]["outcome"] == "ok"
            w_rm_id = w_rm.raw["body"]["wait_id"]
        finally:
            await sub1.unsubscribe()

        # Simulate crash while Holder A's claim expires AND schedule:sched_live_rm_1 is removed.
        with connect_sqlite(storage.sqlite.path) as conn:  # type: ignore[union-attr]
            conn.execute(
                f"UPDATE {WORK_CLAIMS_TABLE} SET ends_at_utc = ? WHERE claim_id = ?",
                ((now - timedelta(seconds=10)).isoformat(), "claim_fifo_a"),
            )
            on_record_removed(
                conn,
                SQLITE,
                team_id=TEAM,
                resource_key="record:schedule:sched_live_rm_1",
                person_scope=person_scope_for_key("record:schedule:sched_live_rm_1", ALICE_ID),
                now=utc_now(),
            )
            conn.commit()

        # Phase 2: Restart fresh SharedWorkOperations against the SAME database and run prepare()!
        sw_restarted = SharedWorkOperations(
            CoordinationRepository(storage),
            people,
            custody_repo,
            access_service_fn=lambda: None,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            clock=utc_now,
            logger=LOGGER,
        )
        await sw_restarted.prepare()

        # Waiter B (FIFO #1 on worker1) receives claim_granted; Waiter C (worker2) receives record_removed
        # and does NOT receive a grant on folder:team/fifo-dir!
        await _wait_until(lambda: len(w1_waits) >= 1 and len(w2_waits) >= 1, timeout=10.0)
        assert w1_waits[0].wait_id == wb_id
        assert w1_waits[0].ended["why"] == "claim_granted"
        assert "file:team/fifo-dir/" in w1_waits[0].ended["claim"]["resources"]

        assert len(w2_waits) == 1
        assert w2_waits[0].wait_id == w_rm_id
        assert w2_waits[0].ended["why"] == "record_removed"
        assert "claim" not in w2_waits[0].ended


@pytest.mark.asyncio
async def test_live_phase_s_and_b11_deduplicated_account_setup_across_gateway_restart(
    isolated_broker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A5 Scenarios 4+5: Phase S kind defaults + B11 deduplicated account setup across live NATS gateway restart."""

    # --- Part A: Phase S schedule_kind_defaults end-to-end ---
    sched_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "phase_s_live.db"))
    )
    sched_store = ScheduleStore(storage_settings=sched_storage, default_cron_timezone="UTC")
    installed_scheds: list[Any] = []
    meta_s = MessageMeta(
        from_agent_name="user",
        to_named_agent_type="TeamArchitect",
        conversation_id="conv_s_live",
        gateway_context=GatewayContext(canonical_user_id=ALICE_ID, delivery_ref=ALICE_DELIVERY_REF_1),
    )
    task_s = Task(
        task_id="task_s_live",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Daily brief",
        task_state=[(ProgressState.IN_PROGRESS, utc_now().isoformat())],
    )
    hdr_s = MessageHeader(from_agent_id="gateway-1", to_routing_path=LEAD_AGENT_ID)
    ti_s = SimpleNamespace(task=task_s, header=hdr_s, meta=meta_s)
    lead_stub = SimpleNamespace(
        id=LEAD_AGENT_ID,
        name=LEAD_AGENT_ID,
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=SimpleNamespace(storage_settings=sched_storage, operations_runtime=SimpleNamespace(run_sync=lambda fn, *a, **k: fn(*a, **k)), get_task_info=lambda tid: ti_s if tid == "task_s_live" else None, objective_coordinator=SimpleNamespace(get_task_objective_id=lambda _tid: None)),
        schedule_store=sched_store,
        authorization_config={"enabled": False},
        logger=LOGGER,
        stores=AgentStoreRegistry(schedule_store=sched_store),
    )
    monkeypatch.setattr(
        "custom_tools.agent_team_port.current_agent_type_map",
        lambda: {
            "TeamArchitect": SimpleNamespace(named_agent_type="TeamArchitect"),
            "ResearchWorker": SimpleNamespace(named_agent_type="ResearchWorker"),
            "AnalystWorker": SimpleNamespace(named_agent_type="AnalystWorker"),
        },
    )
    def _install_sched(_a: Any, sched: Any, **_k: Any) -> dict[str, Any]:
        installed_scheds.append(sched)
        sched_store.add(sched)
        return {"outcome": "ok"}

    monkeypatch.setattr(
        "custom_agents.schedule_install_client.install_schedule_via_team_services_sync",
        _install_sched,
    )
    monkeypatch.setattr("custom_agents.schedule_install_client.extract_task_authority_token", lambda _m: "tok_s")
    monkeypatch.setattr("custom_tools.providers.schedules.wake_scheduler", lambda _a: None)
    monkeypatch.setattr("custom_tools.providers.schedules._private_user_scope", lambda _a, **_k: (ALICE_ID, None))
    monkeypatch.setattr("custom_tools.providers.schedules.ensure_dedicated_schedule_conversation", lambda _a, s, **_k: (s, None))
    monkeypatch.setattr(
        "custom_tools.providers.schedules._build_schedule_payload_meta",
        lambda _a, _sid, **_k: (hdr_s, meta_s.model_copy(deep=True)),
    )
    set_agent_ref(lead_stub)  # type: ignore[arg-type]
    try:
        with task_work("task_s_live"):
            res_set = json.loads(
                str(
                    manage_schedule_kind_defaults(
                        action="set",
                        schedule_kind="Daily Brief",
                        target_agent_type="ResearchWorker",
                    )
                )
            )
            assert res_set["status"] == "saved"
            auto_sched = json.loads(
                str(
                    create_scheduled_job(
                        instruction="Morning digest",
                        schedule_name="Morning Digest",
                        interval_seconds=3600,
                        schedule_kind="daily brief",
                    )
                )
            )
            assert auto_sched["target_agent_type"] == "ResearchWorker"
            override_sched = json.loads(
                str(
                    create_scheduled_job(
                        instruction="SQL digest",
                        schedule_name="SQL Digest",
                        interval_seconds=3600,
                        schedule_kind="daily brief",
                        target_agent_type="AnalystWorker",
                        override_reason="Needs warehouse access",
                    )
                )
            )
            assert override_sched["target_agent_type"] == "AnalystWorker"
            assert override_sched["schedule_memory"]["policy"]["custom"]["kind_default_override"]["reason"] == "Needs warehouse access"
            assert sched_store.get_kind_default(TEAM, "daily brief").target_agent_type == "ResearchWorker"  # type: ignore[union-attr]
    finally:
        set_agent_ref(None)

    # --- Part B: B11 Deduplicated Account Setup across real Gateway Restart over live NATS 2.15.3 ---
    now = utc_now()
    trust_env = _issue_live_trust(tmp_path / "trust_b11", now)
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "team_b11.db")))
    access_repo = _seed_people(storage, now)
    custody_repo = TeamCustodyRepository(storage)
    CoordinationRepository(storage)  # Ensure change_ledger & coordination tables exist.

    class _LiveBrokerStub:
        def __init__(self) -> None:
            self.available = True
            self.collection_ttl_seconds = 600
            self.created: list[str] = []
            self.status = "pending"

        async def create_collection_session(self, *, request: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
            del request, context
            sid = f"bsess_live_{len(self.created) + 1}"
            self.created.append(sid)
            return {
                "session_id": sid,
                "form_url": f"https://broker.local/forms/{sid}",
                "status_url": f"https://broker.local/status/{sid}",
                "expires_at": (utc_now() + timedelta(seconds=600)).isoformat(),
            }

        def user_form_url(self, url: str) -> str:
            return url

        async def get_collection_status(self, *, status_url: str = "", session_id: str = "") -> dict[str, Any]:
            del status_url
            if self.status == "pending":
                return {"session_id": session_id, "status": "pending"}
            return {
                "session_id": session_id,
                "status": self.status,
                "result": {
                    "status": "ok",
                    "content": {"status": self.status, "metadata": {}, "message": "Stored over live NATS."},
                },
            }

    broker_stub = _LiveBrokerStub()
    gw_db_path = tmp_path / "gw_b11_live.db"
    gw_store_init = GatewayStateStore(str(gw_db_path))
    sess1 = gw_store_init.create_session(
        session_key="webchat:alice:1",
        conversation_id="conv-b11-1",
        manager_agent_id=LEAD_AGENT_ID,
        owner_canonical_user_id=ALICE_ID,
    )
    sess2 = gw_store_init.create_session(
        session_key="webchat:alice:2",
        conversation_id="conv-b11-2",
        manager_agent_id=LEAD_AGENT_ID,
        owner_canonical_user_id=ALICE_ID,
    )

    def _resolve_target(delivery_ref: str) -> ResolvedProtocol1Delivery:
        if delivery_ref == ALICE_DELIVERY_REF_2:
            return ResolvedProtocol1Delivery(
                session_key=sess2.session_key,
                session=sess2,
                delivery_ref=ALICE_DELIVERY_REF_2,
                conversation_id=sess2.conversation_id,
                correlation_id="corr_b11_live_2",
                scheduled_job_id=None,
                original_message_id=None,
                owner_canonical_user_id=ALICE_ID,
                request_record=None,
            )
        return ResolvedProtocol1Delivery(
            session_key=sess1.session_key,
            session=sess1,
            delivery_ref=ALICE_DELIVERY_REF_1,
            conversation_id=sess1.conversation_id,
            correlation_id="corr_b11_live_1",
            scheduled_job_id=None,
            original_message_id=None,
            owner_canonical_user_id=ALICE_ID,
            request_record=None,
        )

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID,))

        lead_trust = trust_env["make_store"]("lead_b11")
        ts_trust = trust_env["make_store"]("ts_b11")
        stack.enter_context(
            use_process_verifier(AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo))
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        lead_runtime_store = RuntimeStateStore(db_path=str(tmp_path / "lead_runtime_b11.db"))
        lead_ledger = WorkLedger(repository=lead_runtime_store, team_id=TEAM, owner_agent_id=LEAD_AGENT_ID)
        lead_ledger.register_task(task_id="req_b11_live_1", root_task_id="req_b11_live_1", person_ref=ALICE_REF, state="waiting")
        lead_ledger.register_task(task_id="req_b11_live_2", root_task_id="req_b11_live_2", person_ref=ALICE_REF, state="waiting")

        lead_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_b11.db")))
        lead_tm = TaskManager(db_path=str(tmp_path / "lead_tm_b11.db"))
        lead_replay = Protocol1ReplayLedger(lead_db, receiver_scope=f"agent:{LEAD_AGENT_ID}:b11")
        lead_form_results: list[DecodedProtocol1CredentialFormResult] = []

        async def _on_lead_form_result(
            decoded: DecodedProtocol1CredentialFormResult, adm: ReplayAdmission
        ) -> ReplayStatus:
            lead_form_results.append(decoded)
            return lead_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(lead_db),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:{trust_env['lead_id'].runtime}",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda d, adm: _admit_into_tm(lead_tm, d, lead_replay, adm)[1],  # type: ignore[arg-type,return-value]
            on_credential_form_result=_on_lead_form_result,
            control_coordinator=Protocol1ControlCoordinator(agent_id=LEAD_AGENT_ID),
            team_custody_repo=custody_repo,
            agent_role="lead",
            inbox_ready=lambda: True,
            runtime_state_store=lead_runtime_store,
            clock=utc_now,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )

        auth_b1 = _register_live_request(
            storage=storage, custody_repo=custody_repo, gw_id=trust_env["gw_id"],
            task_id="req_b11_live_1", root_task_id="req_b11_live_1",
            holder_agent_id=LEAD_AGENT_ID, holder_agent_type="TeamArchitect",
            holder_runtime=trust_env["lead_id"].runtime, holder_role="lead",
            title="Connect Stripe 1", now=now, delivery_ref=ALICE_DELIVERY_REF_1,
        )
        auth_b2 = _register_live_request(
            storage=storage, custody_repo=custody_repo, gw_id=trust_env["gw_id"],
            task_id="req_b11_live_2", root_task_id="req_b11_live_2",
            holder_agent_id=LEAD_AGENT_ID, holder_agent_type="TeamArchitect",
            holder_runtime=trust_env["lead_id"].runtime, holder_role="lead",
            title="Connect Stripe 2", now=now, delivery_ref=ALICE_DELIVERY_REF_2,
        )

        async def _build_live_gateway(run_tag: str) -> tuple[Any, GatewayCredentialWorkflow, GatewayStateStore, asyncio.Event, asyncio.Task[None]]:
            gw_conn = await connect(stack, isolated_broker, "gateway")
            gw_trust = trust_env["make_store"](f"gw_{run_tag}")
            gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
            gw_store = GatewayStateStore(str(gw_db_path))
            gw_p1_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"gw_p1_{run_tag}.db")))
            gw_outbox = Protocol1DurableOutbox(
                repository=Protocol1DurableOutboxRepository(gw_p1_db),
                js=gw_conn.nc.jetstream(),
                owner_scope=f"gateway:{TEAM}:web",
                identity_provider=lambda: trust_env["gw_id"],
                clock=utc_now,
            )
            wf_holder: list[GatewayCredentialWorkflow] = []
            handled_count = [0]

            async def _handle_inbound(envelope: MessageEnvelope) -> None:
                content = envelope.msg_content
                if isinstance(content, SecureCredentialCollectionRequest) and wf_holder:
                    dref = str(getattr(getattr(envelope.msg_meta, "gateway_context", None), "delivery_ref", "") or "")
                    tgt = _resolve_target(dref)
                    await wf_holder[0].start_collection(
                        request_content=content,
                        request_envelope=envelope,
                        correlation_id=str(tgt.correlation_id or ""),
                        conversation_id=tgt.conversation_id,
                        session_key=tgt.session_key,
                    )
                    handled_count[0] += 1

            gw_bridge = GatewayProtocol1WorkBridge(
                team_id=TEAM,
                edge_ids=("web",),
                outbox=gw_outbox,
                replay_ledger=Protocol1ReplayLedger(gw_p1_db, receiver_scope=f"gateway:{TEAM}:web"),
                projection=SimpleNamespace(resolve_protocol1_delivery=lambda **kw: _resolve_target(str(kw.get("delivery_ref") or ""))),  # type: ignore[arg-type]
                requests=SimpleNamespace(get_by_task_id=lambda _tid: None),  # type: ignore[arg-type]
                manager_client=SimpleNamespace(handle_response=_handle_inbound),  # type: ignore[arg-type]
                identity_provider=lambda: trust_env["gw_id"],
                admin_targets_resolver=lambda: (),
                person_id_resolver=lambda ref: ALICE_ID if ref == ALICE_REF else None,
                clock=utc_now,
            )
            gw_wf = GatewayCredentialWorkflow(
                settings=GatewayCredentialWorkflowSettings(
                    gateway_instance_name="gw_b11_live",
                    user_display_name="Alice",
                    assistant_display_name="Assistant",
                    team_id=TEAM,
                    response_route="resp",
                    request_timezone="UTC",
                    poll_interval_seconds=0.02,
                ),
                broker=broker_stub,  # type: ignore[arg-type]
                account_links=SimpleNamespace(),  # type: ignore[arg-type]
                team_roles=lambda _pid: ("member",),
                manager_client=SimpleNamespace(manager_id=LEAD_AGENT_ID, lead_from_records=True),  # type: ignore[arg-type]
                session_repository=gw_store.session_repository,
                tool_setup_repository=gw_store.tool_setup_repository,
                collection_repository=gw_store.credential_collection_repository,
                request_service=GatewayRequestService(
                    repository=gw_store.request_repository,
                    unit_of_work_factory=gw_store,
                ),
                clock=SimpleNamespace(now_utc=utc_now),
                event_output=SimpleNamespace(emit=lambda _ev: asyncio.sleep(0)),
                protocol1_work=gw_bridge,
                logger=LOGGER,
            )
            wf_holder.append(gw_wf)
            stop_ev = asyncio.Event()
            run_task = asyncio.create_task(
                gw_bridge.run(SimpleNamespace(live=gw_live, identity=trust_env["gw_id"], nc=gw_conn.nc), stop_ev)
            )
            return handled_count, gw_wf, gw_store, stop_ev, run_task

        # Gateway 1 receives BOTH credential.form.request frames over live NATS, opens 1 form, persists waiter!
        handled1, wf1, store1, stop1, task1 = await _build_live_gateway("gw1")
        try:
            await lead_bridge.send_credential_form_request(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="form_b11_live_1",
                    parent_task_id="req_b11_live_1",
                    service_name="Stripe",
                    credential_key="stripe_live_key",
                    purpose="First Stripe request",
                    continue_task=True,
                ),
                reply_edge="web",
                delivery_ref=ALICE_DELIVERY_REF_1,
                authority=auth_b1,
                task_id="req_b11_live_1",
                root_task_id="req_b11_live_1",
            )
            await lead_bridge.send_credential_form_request(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="form_b11_live_2",
                    parent_task_id="req_b11_live_2",
                    service_name="Stripe",
                    credential_key="stripe_live_key",
                    purpose="Second Stripe request",
                    continue_task=True,
                ),
                reply_edge="web",
                delivery_ref=ALICE_DELIVERY_REF_2,
                authority=auth_b2,
                task_id="req_b11_live_2",
                root_task_id="req_b11_live_2",
            )

            # Lead's WorkLedger tracks Request 1 as credential_form and Request 2 as display-only other_request_form!
            lead_open = {w.wait_id: w for w in lead_ledger.list_waits(open_only=True)}
            assert lead_open["credential_form:form_b11_live_1"].wait_kind == "credential_form"
            assert lead_open["credential_form:form_b11_live_1"].deadline_at is not None
            assert lead_open["credential_form:form_b11_live_2"].wait_kind == "other_request_form"
            assert lead_open["credential_form:form_b11_live_2"].metadata.get("display_only") is True

            await _wait_until(lambda: handled1[0] >= 2, timeout=10.0)
            assert len(broker_stub.created) == 1  # Only ONE broker form opened!
            assert len(store1.credential_collection_repository.list_credential_collections()) == 1
            assert len(store1.credential_collection_repository.list_credential_waiters("form_b11_live_1")) == 1
        finally:
            # Shut down Gateway 1 while the broker form is STILL pending!
            await wf1.close()
            stop1.set()
            task1.cancel()
            await asyncio.gather(task1, return_exceptions=True)

        # Gateway 2 starts fresh against the SAME DB, recovers primary + waiter, and delivers BOTH over live NATS!
        _, wf2, store2, stop2, task2 = await _build_live_gateway("gw2")
        try:
            recovered = await wf2.recover_collections()
            assert recovered == 1
            broker_stub.status = "credential_stored"

            await _wait_until(lambda: len(lead_form_results) >= 2, timeout=10.0)
            by_form = {item.form_id: item for item in lead_form_results}
            assert set(by_form.keys()) == {"form_b11_live_1", "form_b11_live_2"}
            assert by_form["form_b11_live_1"].status == "credential_stored"
            assert by_form["form_b11_live_2"].status == "credential_stored"
            # Both lead WorkLedger waits were closed upon live credential.form.result receipt!
            await _wait_until(lambda: len(lead_ledger.list_waits(open_only=True)) == 0, timeout=5.0)
            assert store2.credential_collection_repository.list_credential_collections() == []
            assert store2.credential_collection_repository.list_credential_waiters() == []
        finally:
            await wf2.close()
            stop2.set()
            task2.cancel()
            await asyncio.gather(task2, return_exceptions=True)
