"""Phase 4 Step 6 (A2): Holder pending report, assumptions + rework, Decision 51 custody-window
outward-action guard, post-access durable outward-action tracking (C06), running UA1_BLOBS
checkpoints + periodic task.progress (<= 5m), and cut-off deadline partial-result builder."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, cast

import pytest
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry

from custom_agents.access_runtime import ACCESS_HOOK_ORDER, AccessDecisionHook
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.pending_report_runtime import PendingReportRuntime, is_custody_window_expired
from storage.team_custody_rules import CUSTODY_WINDOW_EXPIRED_HOLD_NOTE
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    build_task_result_body,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.work_ledger import WorkLedger
from custom_agents.worker_steering_hold import (
    WorkerHoldRegistry,
    WorkerSteeringHoldPlugin,
)
from custom_messages.contracts.access_v2 import AccessLevel
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.models import TaskProgressBody, TaskResultBody
from custom_tools.runtime_context import task_work
from custom_transport.protocol1.blobs import BlobError, BlobOwner, sha256_unpadded
from custom_transport.protocol1.host_keys import HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.work_blobs import fetch_checkpoint_blob
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from tests import message_contract_support as fixtures

INSTALLATION = "install_example"
TEAM = "team_example"
BASE_TIME = datetime(2026, 10, 22, 4, 30, 0, tzinfo=timezone.utc)


class _MutableClock:
    def __init__(self, initial: datetime = BASE_TIME) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class _MemoryBlobStore:
    def __init__(self, *, fail_puts: bool = False) -> None:
        self.fail_puts = fail_puts
        self._items: dict[str, bytes] = {}
        self.puts: list[dict[str, Any]] = []

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: BlobOwner,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        _ = owner
        if self.fail_puts:
            raise BlobError("UA1_BLOBS unreachable while cut off")
        digest = sha256_unpadded(data)
        self._items[digest] = bytes(data)
        ref: dict[str, Any] = {
            "sha256": digest,
            "size": len(data),
            "media_type": media_type,
        }
        if name:
            ref["name"] = name
        self.puts.append(ref)
        return dict(ref)

    async def get(self, ref: Mapping[str, Any], *, max_bytes: int) -> bytes:
        digest = str(ref["sha256"])
        data = self._items[digest]
        assert len(data) <= max_bytes
        return data


class _RecordingJetStream:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes, dict[str, str]]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: Optional[Mapping[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        _ = timeout
        self.published.append((subject, bytes(payload), dict(headers or {})))
        return SimpleNamespace(stream="UA1_TEAM_WORK_team_example", seq=len(self.published))


def _make_ledger(tmp_path: Path, name: str = "ledger.db") -> tuple[RuntimeStateStore, WorkLedger]:
    store = RuntimeStateStore(db_path=str(tmp_path / name))
    ledger = WorkLedger(repository=store, team_id=TEAM, owner_agent_id="worker_1")
    return store, ledger


def _worker_identity() -> HostIdentity:
    trust = fixtures.trust_store()
    cert = trust.host_certificate(INSTALLATION, "worker-host-1", 3)
    assert cert is not None
    session = trust.agent_session(INSTALLATION, TEAM, "s-researcher-2-1")
    assert session is not None
    keys = HostKeys(
        runtime="worker-host-1",
        key_id="test-worker-key-1",
        application_key=fixtures.private_key("test-worker-key-1"),
        nats_seed=bytes(32),
    )
    return HostIdentity(
        keys,
        cert,
        sessions={"researcher-2": session.session},
        session_records={"researcher-2": session},
    )


def test_pending_report_tracks_owed_outputs_outbox_count_and_assumptions_with_rework(tmp_path: Path) -> None:
    """Durable pending report tracks owed outputs, queued outbox count, assumptions, and dependent rework markers."""

    clock = _MutableClock()
    store, ledger = _make_ledger(tmp_path, "pending_report.db")
    ledger.register_task(
        task_id="sub_a2_1",
        root_task_id="root_a2_1",
        parent_task_id="root_a2_1",
        requester_target="agent",
        requester_id="lead",
        person_ref="alice",
        deadline_at=format_timestamp(BASE_TIME + timedelta(hours=4)),
        deadline_rule="partial_result",
        durable=True,
    )

    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "outbox.db")))
    )
    js = _RecordingJetStream()
    owner_scope = f"host:{TEAM}:worker-host-1"
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=owner_scope,
        identity_provider=_worker_identity,
        clock=clock,
    )
    # Queue one unsent task.progress frame for sub_a2_1 (do not publish so it remains queued).
    outbox.enqueue(
        kind="task.progress",
        team=TEAM,
        body={
            "task_id": "sub_a2_1",
            "sequence": 1,
            "custody_token": 1,
            "status": "Scanning Q3 invoices",
            "state": "working",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        agent="researcher-2",
    )

    runtime = PendingReportRuntime(ledger, clock=clock)
    asm = runtime.record_assumption(
        "sub_a2_1",
        assumption_id="asm_q3_scope",
        text="Report covers Q3 invoices only.",
        affects=["section_2_totals", "chart_q3"],
    )
    assert asm["assumption_id"] == "asm_q3_scope"
    assert asm["affects"] == ["section_2_totals", "chart_q3"]

    snap = runtime.get_pending_report(
        "sub_a2_1",
        outbox_repository=outbox_repo,
        owner_scope=owner_scope,
    )
    assert snap.outbox_queued_count == 1
    assert any(o.kind == "task.result" and o.status == "owed" and o.target == "agent:lead" for o in snap.owed_outputs)
    assert any(o.kind == "task.progress" and o.status == "queued_pending" for o in snap.owed_outputs)
    assert len(snap.assumptions) == 1
    assert snap.rework_markers == ()

    # Steering corrects the assumption -> marks dependent parts for rework durably across restart!
    marker = runtime.mark_assumption_rework(
        "sub_a2_1",
        assumption_id="asm_q3_scope",
        correction_text="Include Q2 as well as Q3.",
        steer_id="steer_42",
    )
    assert marker.affects == ("section_2_totals", "chart_q3")
    assert marker.steer_id == "steer_42"

    # Restart PendingReportRuntime against the same SQLite database.
    restarted = PendingReportRuntime(
        WorkLedger(repository=store, team_id=TEAM, owner_agent_id="worker_1"),
        clock=clock,
    )
    restarted_snap = restarted.get_pending_report(
        "sub_a2_1",
        outbox_repository=outbox_repo,
        owner_scope=owner_scope,
    )
    assert len(restarted_snap.rework_markers) == 1
    assert restarted_snap.rework_markers[0].affects == ("section_2_totals", "chart_q3")
    assert restarted_snap.rework_markers[0].correction_text == "Include Q2 as well as Q3."

    # Wire assumptions and build_task_result_body strip private rework keys and validate cleanly!
    wire_asms = restarted.wire_assumptions("sub_a2_1")
    assert wire_asms == [
        {
            "assumption_id": "asm_q3_scope",
            "text": "Report covers Q3 invoices only.",
            "affects": ["section_2_totals", "chart_q3"],
        }
    ]
    task = Task(
        task_id="sub_a2_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Analyze invoices",
        task_state=[(ProgressState.COMPLETED, format_timestamp(clock.now))],
        results=["Done"],
    )
    result_body = build_task_result_body(
        task=task,
        delivery_ref=None,
        require_delivery_ref=False,
        assumptions=wire_asms,
    )
    validated = TaskResultBody.model_validate(result_body)
    assert validated.assumptions is not None and len(validated.assumptions) == 1

    # Completing rework clears open markers and updates assumption text.
    assert restarted.complete_assumption_rework(
        "sub_a2_1",
        assumption_id="asm_q3_scope",
        replacement_text="Report covers Q2 and Q3 invoices.",
    )
    assert restarted.list_rework_markers("sub_a2_1") == []
    assert restarted.wire_assumptions("sub_a2_1")[0]["text"] == "Report covers Q2 and Q3 invoices."


@pytest.mark.asyncio
async def test_custody_window_expiry_holds_outward_actions_pre_access_with_zero_grants_spent_decision_51(
    tmp_path: Path,
) -> None:
    """Decision 51: Once custody window expires, outward tools are cancelled BEFORE AccessDecisionHook
    (zero one-time grants spent) and recorded durably as held, while local read-only tools continue."""

    clock = _MutableClock()
    _store, ledger = _make_ledger(tmp_path, "decision51.db")
    ledger.register_task(
        task_id="sub_d51",
        root_task_id="root_d51",
        requester_target="agent",
        requester_id="lead",
        person_ref="alice",
        durable=True,
    )

    window_end = BASE_TIME + timedelta(minutes=30)
    intermittent_window = {
        "renewed_by": "reconnection",
        "ends_at": format_timestamp(window_end),
    }
    # Pure helper checks for both intermittent and connected hosts (C26).
    assert is_custody_window_expired(intermittent_window, now=BASE_TIME + timedelta(minutes=29)) is False
    assert is_custody_window_expired(intermittent_window, now=window_end) is True
    connected_window = {"renewed_by": "host_record", "seconds": 120}
    assert is_custody_window_expired(connected_window, now=BASE_TIME + timedelta(minutes=10)) is False
    assert (
        is_custody_window_expired(
            connected_window,
            now=BASE_TIME + timedelta(seconds=119),
            last_host_record_at=BASE_TIME,
        )
        is False
    )
    assert (
        is_custody_window_expired(
            connected_window,
            now=BASE_TIME + timedelta(seconds=120),
            last_host_record_at=BASE_TIME,
        )
        is True
    )

    from custom_agents.agent_host import AgentProcessHost
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.enums import RequesterType

    tm = TaskManager(db_path=str(tmp_path / "d51_tm.db"))
    tm.set_owner_identity("worker_1", "worker_1", TEAM, "Researcher")
    tm.add_task(
        Task(task_id="sub_d51", task_type=MessageMetaType.REQUEST, problem_statement="Local work"),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="alice",
    )
    tm.get_task_info("sub_d51").custody_window = dict(intermittent_window)

    reg = WorkerHoldRegistry(clock=clock)
    pending_runtime = PendingReportRuntime(ledger, clock=clock)
    agent = SimpleNamespace(
        id="worker_1",
        task_manager=tm,
        _clock=clock,
        turn_execution=AgentTurnExecutionState(worker_hold_registry=reg),
        _work_ledger=ledger,
        _pending_report_runtime=pending_runtime,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    access_calls: list[str] = []

    async def _spy_access_hook(event: BeforeToolCallEvent) -> None:
        if event.cancel_tool:
            return
        access_calls.append(str(event.tool_use.get("name")))

    plugin = WorkerSteeringHoldPlugin(agent)
    hooks = HookRegistry()
    plugin.register_hooks(hooks)
    hooks.add_callback(BeforeToolCallEvent, _spy_access_hook, order=ACCESS_HOOK_ORDER)

    dummy_strands: Any = SimpleNamespace()
    with task_work("sub_d51"):
        # 1. Before custody window ends: outward tool (publish_single_page_site) passes -100.0 and reaches access hook.
        ev_open = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="publish_single_page_site")),
            tool_use={"toolUseId": "tu_open_1", "name": "publish_single_page_site", "input": {}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ev_open)
        assert not ev_open.cancel_tool
        assert access_calls == ["publish_single_page_site"]

        # 2. Advance past intermittent custody window end -> outward/irreversible tools held BEFORE access (zero grants)!
        clock.advance(31 * 60)
        for tid_use, tname, tinput in (
            ("tu_held_pub", "publish_single_page_site", {}),
            ("tu_held_web", "exa_search", {"query": "prices"}),
            ("tu_held_pip", "python_env", {"action": "install", "packages": ["requests"]}),
            ("tu_held_del", "python_env", {"action": "delete", "env_name": "old"}),
            ("tu_held_unconf", "shell", {"command": "ls", "unconfined": True}),
            ("tu_held_http", "http_request", {"url": "https://example.com"}),
            ("tu_held_stopq", "control_task_queue", {"action": "stop", "task_id": "sub_d51"}),
        ):
            ev_held = BeforeToolCallEvent(
                agent=dummy_strands,
                selected_tool=cast(Any, SimpleNamespace(tool_name=tname)),
                tool_use={"toolUseId": tid_use, "name": tname, "input": tinput},
                invocation_state={},
            )
            await hooks.invoke_callbacks_async(ev_held)
            assert ev_held.cancel_tool, f"Expected {tname} to be held after custody window expiry"
            cancel_payload = json.loads(str(ev_held.cancel_tool))
            assert cancel_payload["status"] == "held_after_custody_window_expired"
            assert cancel_payload["reason"] == CUSTODY_WINDOW_EXPIRED_HOLD_NOTE

        assert access_calls == ["publish_single_page_site"]  # Spy was NOT called -> zero one-time grants spent!
        wire_held = pending_runtime.wire_held_actions("sub_d51")
        assert len(wire_held) == 7
        assert all(h["state"] == "held" for h in wire_held)
        assert len(reg.held_actions("sub_d51")) == 7

        # 3. C26 + C30: Local workspace writes, sandboxed offline code, waits, local pause, and assumptions CONTINUE!
        for tid_use, tname, tinput in (
            ("tu_local_read", "file_read", {"path": "notes.md"}),
            ("tu_local_write", "file_write", {"path": "draft.md", "content": "working draft"}),
            ("tu_local_shell", "shell", {"command": "python -c 'print(1+1)'"}),
            ("tu_local_py", "python_env", {"action": "run", "code": "print(42)"}),
            ("tu_local_wait", "wait", {"minutes": 1}),
            ("tu_local_asm", "record_task_assumption", {"text": "Using Q3 numbers"}),
            ("tu_local_listq", "list_task_queue", {}),
            ("tu_local_pauseq", "control_task_queue", {"action": "pause", "task_id": "sub_d51"}),
        ):
            ev_local = BeforeToolCallEvent(
                agent=dummy_strands,
                selected_tool=cast(Any, SimpleNamespace(tool_name=tname)),
                tool_use={"toolUseId": tid_use, "name": tname, "input": tinput},
                invocation_state={},
            )
            await hooks.invoke_callbacks_async(ev_local)
            assert not ev_local.cancel_tool, f"Expected local tool {tname} to be allowed after custody window expiry"
        assert access_calls == [
            "publish_single_page_site",
            "file_read",
            "file_write",
            "shell",
            "python_env",
            "wait",
            "record_task_assumption",
            "list_task_queue",
            "control_task_queue",
        ]

    # 4. C26 + C28: Connected host (host_record window) driven by real AgentProcessHost.last_host_record_at + TaskManager!
    ledger.register_task(
        task_id="sub_conn_d51",
        root_task_id="root_conn_d51",
        requester_target="agent",
        requester_id="lead",
        person_ref="alice",
        durable=True,
    )
    tm.add_task(
        Task(task_id="sub_conn_d51", task_type=MessageMetaType.REQUEST, problem_statement="Connected task"),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="alice",
    )
    tm.get_task_info("sub_conn_d51").custody_window = dict(connected_window)
    proc_host = object.__new__(AgentProcessHost)
    proc_host.host = cast(Any, SimpleNamespace(last_host_record_at=clock.now, nc=SimpleNamespace(is_connected=True)))
    agent.protocol1.agent_host = proc_host
    with task_work("sub_conn_d51"):
        # Fresh host record (10s old < 120s) -> outward tool allowed.
        clock.advance(10)
        ev_fresh = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="publish_single_page_site")),
            tool_use={"toolUseId": "tu_conn_ok", "name": "publish_single_page_site", "input": {}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ev_fresh)
        assert not ev_fresh.cancel_tool

        # Host stops refreshing UA1_HOSTS for >= 120s -> outward tool held pre-access!
        clock.advance(115)
        ev_stale = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="publish_single_page_site")),
            tool_use={"toolUseId": "tu_conn_held", "name": "publish_single_page_site", "input": {}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ev_stale)
        assert ev_stale.cancel_tool
        assert json.loads(str(ev_stale.cancel_tool))["status"] == "held_after_custody_window_expired"


@pytest.mark.asyncio
async def test_post_access_in_flight_outward_tracking_skips_refused_and_reconciles_crash_c06(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C06: Durable in-flight outward action marker is written strictly AFTER AccessDecisionHook permits
    the call; refused calls never leave phantom outcome_unknown entries; completion, exception, and crash
    recovery all finalize cleanly."""

    import custom_agents.access_runtime as access_runtime_mod

    clock = _MutableClock()
    store, ledger = _make_ledger(tmp_path, "c06_inflight.db")
    ledger.register_task(
        task_id="sub_c06",
        root_task_id="root_c06",
        requester_target="agent",
        requester_id="lead",
        person_ref="alice",
        durable=True,
    )

    reg = WorkerHoldRegistry(clock=clock)
    pending_runtime = PendingReportRuntime(ledger, clock=clock)
    agent = SimpleNamespace(
        id="worker_1",
        _clock=clock,
        turn_execution=AgentTurnExecutionState(worker_hold_registry=reg),
        _work_ledger=ledger,
        _pending_report_runtime=pending_runtime,
        task_manager=None,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    allow_flag = {"allowed": False}

    def _fake_decide_call_outcome(
        _agent: Any,
        _function: str,
        _arguments: Any,
        **_kwargs: Any,
    ) -> Any:
        decision = SimpleNamespace(
            allowed=allow_flag["allowed"],
            reason="denied by test policy" if not allow_flag["allowed"] else "allowed",
            tool_id="fn:files",
            operation="file_write",
            level=AccessLevel.WRITE,
            required_level=AccessLevel.WRITE,
            next_step="Ask for access.",
            blocked_by=None,
            who_decides="person",
        )
        return SimpleNamespace(
            decision=decision,
            task_id="sub_c06",
            identity_key="id_c06",
            consumed_grant_ids=(),
            refusal_reason_code="access_denied" if not allow_flag["allowed"] else None,
        )

    monkeypatch.setattr(access_runtime_mod, "_decide_call_outcome", _fake_decide_call_outcome)

    hooks = HookRegistry()
    WorkerSteeringHoldPlugin(agent).register_hooks(hooks)
    AccessDecisionHook(agent).register_hooks(hooks)

    dummy_strands: Any = SimpleNamespace()
    with task_work("sub_c06"):
        # 1. Access REFUSED -> ZERO durable in-flight marker and ZERO phantom outcome_unknown!
        allow_flag["allowed"] = False
        denied_ev = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_denied_1", "name": "file_write", "input": {"path": "x.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(denied_ev)
        assert denied_ev.cancel_tool
        assert reg.in_flight_outward_actions("sub_c06") == []
        assert pending_runtime.wire_held_actions("sub_c06") == []

        # 2. Access ALLOWED -> durable _in_flight marker written post-access, then completed on AfterToolCallEvent!
        allow_flag["allowed"] = True
        ok_before = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_ok_1", "name": "file_write", "input": {"path": "ok.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ok_before)
        assert not ok_before.cancel_tool
        assert len(reg.in_flight_outward_actions("sub_c06")) == 1
        snap_mid = pending_runtime.get_pending_report("sub_c06")
        assert len(snap_mid.in_flight_outward_actions) == 1
        assert snap_mid.in_flight_outward_actions[0]["action_id"] == "tu_ok_1"

        ok_after = AfterToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_ok_1", "name": "file_write", "input": {}},
            invocation_state={},
            result={"toolUseId": "tu_ok_1", "status": "success", "content": []},
        )
        await hooks.invoke_callbacks_async(ok_after)
        assert reg.in_flight_outward_actions("sub_c06") == []
        snap_done = pending_runtime.get_pending_report("sub_c06")
        assert snap_done.in_flight_outward_actions == ()
        # C24: Completed routine outward calls are removed cleanly so held_actions never fills up!
        assert not any(a["action_id"] == "tu_ok_1" for a in snap_done.held_actions)

        # C24 anti-eviction: 1 held + 1 outcome_unknown survive 60 completed file_write calls intact!
        pending_runtime.record_held_action(
            "sub_c06",
            action_id="held_send_email",
            action_type="send_email",
            summary="Held customer email.",
            state="held",
        )
        pending_runtime.record_held_action(
            "sub_c06",
            action_id="tu_unknown_http",
            action_type="http_post",
            summary="Unknown HTTP post outcome.",
            state="outcome_unknown",
        )
        for idx in range(60):
            tid_loop = f"tu_loop_{idx}"
            await hooks.invoke_callbacks_async(
                BeforeToolCallEvent(
                    agent=dummy_strands,
                    selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
                    tool_use={"toolUseId": tid_loop, "name": "file_write", "input": {"path": f"f{idx}.txt"}},
                    invocation_state={},
                )
            )
            await hooks.invoke_callbacks_async(
                AfterToolCallEvent(
                    agent=dummy_strands,
                    selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
                    tool_use={"toolUseId": tid_loop, "name": "file_write", "input": {}},
                    invocation_state={},
                    result={"toolUseId": tid_loop, "status": "success", "content": []},
                )
            )
        surviving_ids = {a["action_id"]: a["state"] for a in pending_runtime.wire_held_actions("sub_c06")}
        assert surviving_ids["held_send_email"] == "held"
        assert surviving_ids["tu_unknown_http"] == "outcome_unknown"
        assert len(surviving_ids) == 2

        # 3. Access ALLOWED + exception during tool execution -> cleared from in-flight, finalized outcome_unknown!
        exc_before = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_exc_1", "name": "file_write", "input": {"path": "exc.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(exc_before)
        exc_after = AfterToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_exc_1", "name": "file_write", "input": {}},
            invocation_state={},
            result={"toolUseId": "tu_exc_1", "status": "error", "content": []},
            exception=RuntimeError("network reset mid-write"),
        )
        await hooks.invoke_callbacks_async(exc_after)
        assert reg.in_flight_outward_actions("sub_c06") == []
        snap_exc = pending_runtime.get_pending_report("sub_c06")
        assert snap_exc.in_flight_outward_actions == ()
        assert any(a["action_id"] == "tu_exc_1" and a["state"] == "outcome_unknown" for a in snap_exc.held_actions)

        # 4. Simulated crash mid-action (no AfterToolCallEvent) -> restart reconciles to outcome_unknown!
        crash_before = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_crash_1", "name": "file_write", "input": {"path": "crash.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(crash_before)

    # Fresh runtime + agent on same SQLite DB invokes production reconcile_task_in_flight_on_recovery (C23)!
    from custom_agents.pending_report_runtime import (
        reconcile_task_in_flight_on_recovery,
    )

    restarted_ledger = WorkLedger(repository=store, team_id=TEAM, owner_agent_id="worker_1")
    restarted_agent = SimpleNamespace(id="worker_1", _work_ledger=restarted_ledger, _clock=clock)
    reconciled = reconcile_task_in_flight_on_recovery(restarted_agent, "sub_c06")
    assert len(reconciled) == 1
    assert reconciled[0]["action_id"] == "tu_crash_1"
    assert reconciled[0]["state"] == "outcome_unknown"
    # Second reconciliation is a no-op.
    assert reconcile_task_in_flight_on_recovery(restarted_agent, "sub_c06") == []
    restarted_runtime = PendingReportRuntime(restarted_ledger, clock=clock)
    assert restarted_runtime.get_pending_report("sub_c06").in_flight_outward_actions == ()


@pytest.mark.asyncio
async def test_a_task_that_ends_while_its_checkpoint_is_saved_sends_no_progress(tmp_path: Path) -> None:
    """The team services refuse progress on a closed task, so a short task must not send it late."""

    clock = _MutableClock()
    _store, ledger = _make_ledger(tmp_path, "ended.db")
    ledger.register_task(
        task_id="sub_short",
        root_task_id="root_short",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        durable=True,
    )

    class _TaskEndsDuringSave(_MemoryBlobStore):
        async def put(self, *args: Any, **kwargs: Any) -> Any:
            stored = await super().put(*args, **kwargs)
            ledger.close_task(task_id="sub_short", terminal_state="completed")
            return stored

    blobs = _TaskEndsDuringSave()
    sent: list[Any] = []

    async def send_progress(**progress: Any) -> None:
        sent.append(progress)

    sequence = await PendingReportRuntime(ledger, clock=clock).maybe_emit_periodic_progress(
        "sub_short",
        send_progress=send_progress,
        custody_token=1,
        reply_target="agent",
        reply_id="lead",
        status="Working on task",
        blobs=blobs,
        owner=BlobOwner(request_id="root_short", person_ref="alice"),
    )

    assert len(blobs.puts) == 1
    assert sequence is None
    assert sent == []


@pytest.mark.asyncio
async def test_running_checkpoint_blob_and_periodic_task_progress_within_interval(tmp_path: Path) -> None:
    """Running checkpoints store verified blobs in UA1_BLOBS and emit monotonic task.progress every <= 5m."""

    clock = _MutableClock()
    store, ledger = _make_ledger(tmp_path, "checkpoints.db")
    ledger.register_task(
        task_id="sub_ckpt_1",
        root_task_id="root_ckpt_1",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        durable=True,
    )

    blobs = _MemoryBlobStore()
    owner = BlobOwner(request_id="root_ckpt_1", person_ref="alice")
    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ckpt_outbox.db")))
    )
    js = _RecordingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=_worker_identity,
        clock=clock,
    )
    async def _noop_task_request(*_args: Any, **_kwargs: Any) -> None:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=_worker_identity,
        on_task_request=_noop_task_request,
        runtime_state_store=store,
        team_lead_id_provider=lambda: "lead",
        blob_store=blobs,
        clock=clock,
    )

    runtime = PendingReportRuntime(ledger, clock=clock)
    runtime.record_assumption("sub_ckpt_1", assumption_id="asm_1", text="Using USD exchange rates.")
    runtime.record_held_action(
        "sub_ckpt_1",
        action_id="act_1",
        action_type="send_email",
        summary="Held final report email.",
        state="held",
    )

    # 1. First periodic progress emits immediately (seq=1) with verified UA1_BLOBS checkpoint ref!
    seq1 = await runtime.maybe_emit_periodic_progress(
        "sub_ckpt_1",
        send_progress=bridge.send_task_progress,
        custody_token=2,
        reply_target="agent",
        reply_id="lead",
        status="Processed 10 of 30 files",
        state="working",
        expected_finish=BASE_TIME + timedelta(hours=1),
        steering_seen="steer_9",
        checkpoint_interval_seconds=300,
        blobs=blobs,
        owner=owner,
        extra_state={"processed_count": 10},
    )
    assert seq1 == 1
    assert len(blobs.puts) == 1
    # Check primary published task.progress frame validates cleanly against TaskProgressBody.
    assert len(js.published) == 2  # copy + primary
    primary_frame = json.loads(js.published[-1][1].decode("utf-8"))
    parsed_progress = TaskProgressBody.model_validate(primary_frame["body"])
    assert parsed_progress.sequence == 1
    assert parsed_progress.custody_token == 2
    assert parsed_progress.steering_seen == "steer_9"
    assert parsed_progress.checkpoint is not None
    assert parsed_progress.assumptions is not None and len(parsed_progress.assumptions) == 1
    assert parsed_progress.held_actions is not None and len(parsed_progress.held_actions) == 1

    # Verify the stored checkpoint blob passes SHA-256 verification and contains our state.
    decoded_ckpt = await fetch_checkpoint_blob(blobs, parsed_progress.checkpoint.model_dump(mode="json"))
    assert decoded_ckpt["task_id"] == "sub_ckpt_1"
    assert decoded_ckpt["extra_state"] == {"processed_count": 10}

    # 2. Within 300s interval -> does not emit duplicate progress.
    clock.advance(120)
    seq_skip = await runtime.maybe_emit_periodic_progress(
        "sub_ckpt_1",
        send_progress=bridge.send_task_progress,
        custody_token=2,
        reply_target="agent",
        reply_id="lead",
        status="Processed 15 of 30 files",
        checkpoint_interval_seconds=300,
        blobs=blobs,
        owner=owner,
    )
    assert seq_skip is None

    # 3. At +300s -> emits monotonic sequence=2!
    clock.advance(180)
    seq2 = await runtime.maybe_emit_periodic_progress(
        "sub_ckpt_1",
        send_progress=bridge.send_task_progress,
        custody_token=2,
        reply_target="agent",
        reply_id="lead",
        status="Processed 20 of 30 files",
        checkpoint_interval_seconds=300,
        blobs=blobs,
        owner=owner,
    )
    assert seq2 == 2

    # 4. Restart PendingReportRuntime on same SQLite DB & simulate UA1_BLOBS cut off -> seq=3 keeps last checkpoint_ref!
    blobs.fail_puts = True
    clock.advance(300)
    restarted = PendingReportRuntime(
        WorkLedger(repository=store, team_id=TEAM, owner_agent_id="worker_1"),
        clock=clock,
    )
    seq3 = await restarted.maybe_emit_periodic_progress(
        "sub_ckpt_1",
        send_progress=bridge.send_task_progress,
        custody_token=2,
        reply_target="agent",
        reply_id="lead",
        status="Processed 25 of 30 files while cut off",
        checkpoint_interval_seconds=300,
        blobs=blobs,
        owner=owner,
    )
    assert seq3 == 3
    latest_frame = json.loads(js.published[-1][1].decode("utf-8"))
    latest_body = TaskProgressBody.model_validate(latest_frame["body"])
    assert latest_body.sequence == 3
    assert latest_body.checkpoint is not None  # Kept prior verified ref even while blob store was unreachable!


def test_cutoff_deadline_actions_partial_result_continue_and_stop(tmp_path: Path) -> None:
    """Cut-off deadline triggers typed partial_result / continue / stop per task rule."""

    clock = _MutableClock()
    _store, ledger = _make_ledger(tmp_path, "deadlines.db")
    dl = BASE_TIME + timedelta(hours=2)
    dl_iso = format_timestamp(dl)

    for tid, rule in (
        ("sub_partial", "partial_result"),
        ("sub_continue", "continue"),
        ("sub_stop", "stop"),
    ):
        ledger.register_task(
            task_id=tid,
            root_task_id="root_dl",
            requester_target="agent",
            requester_id="lead",
            person_ref="alice",
            deadline_at=dl_iso,
            deadline_rule=rule,
            durable=True,
        )

    runtime = PendingReportRuntime(ledger, clock=clock)
    runtime.record_assumption("sub_partial", assumption_id="asm_dl", text="Assumed default tax rate.", affects=["totals"])
    runtime.mark_assumption_rework("sub_partial", assumption_id="asm_dl", correction_text="Use 2026 rate.")
    runtime.record_held_action(
        "sub_partial",
        action_id="act_dl",
        action_type="post_webhook",
        summary="Held external webhook post.",
        state="held",
    )

    # Before deadline -> action="none"
    before = runtime.evaluate_cutoff_deadline("sub_partial", now=dl - timedelta(seconds=1))
    assert before.action == "none"
    assert before.should_stop_work is False
    assert before.task_result_body is None

    # At deadline -> partial_result builds contract-valid TaskResultBody(outcome.state='partial')!
    partial = runtime.evaluate_cutoff_deadline(
        "sub_partial",
        now=dl,
        custody_token=3,
        sequence=5,
        answer_text="Completed draft analysis for sections 1 and 2.",
        steering_seen="steer_12",
    )
    assert partial.action == "partial_result"
    assert partial.should_stop_work is True
    assert partial.task_result_body is not None
    parsed_partial = TaskResultBody.model_validate(partial.task_result_body)
    assert parsed_partial.outcome.state == "partial"
    assert parsed_partial.outcome.custody_token == 3
    assert parsed_partial.outcome.answer.text == "Completed draft analysis for sections 1 and 2."
    assert "post_webhook" in parsed_partial.outcome.missing
    assert "asm_dl" in parsed_partial.outcome.missing
    assert parsed_partial.assumptions is not None and len(parsed_partial.assumptions) == 1
    assert parsed_partial.steering_seen == "steer_12"

    # At deadline -> continue keeps working without producing a terminal result.
    cont = runtime.evaluate_cutoff_deadline("sub_continue", now=dl, custody_token=1, sequence=2)
    assert cont.action == "continue"
    assert cont.should_stop_work is False
    assert cont.task_result_body is None

    # At deadline -> stop produces contract-valid TaskResultBody(outcome.state='cancelled', reason='stopped').
    stopped = runtime.evaluate_cutoff_deadline("sub_stop", now=dl, custody_token=4, sequence=3)
    assert stopped.action == "stop"
    assert stopped.should_stop_work is True
    assert stopped.task_result_body is not None
    parsed_stop = TaskResultBody.model_validate(stopped.task_result_body)
    assert parsed_stop.outcome.state == "cancelled"
    assert parsed_stop.outcome.custody_token == 4
    assert parsed_stop.outcome.reason == "stopped"


@pytest.mark.asyncio
async def test_shared_durable_progress_sequence_across_periodic_steering_and_500_event_restart_c25(
    tmp_path: Path,
) -> None:
    """C25: Periodic checkpoints and steering_seen receipts share one durable per-task sequence on
    WorkLedger, survive >500 unrelated events across restarts, reset on custody_token advance, and
    are all accepted by the requester stand-in without any stale drops."""

    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_agents.worker_steering_hold import (
        send_steering_seen_progress_best_effort,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader
    from storage.work_ledger_sql import WorkLedgerChanges, WorkLedgerEventAppend

    clock = _MutableClock()
    worker_store, worker_ledger = _make_ledger(tmp_path, "c25_worker.db")
    worker_ledger.register_task(
        task_id="sub_c25",
        root_task_id="root_c25",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        durable=True,
    )
    # Requester side (lead) WorkLedger with S1 stand-in for sub_c25.
    _lead_store, lead_ledger = _make_ledger(tmp_path, "c25_lead.db")
    lead_ledger = WorkLedger(repository=_lead_store, team_id=TEAM, owner_agent_id="lead")
    lead_ledger.register_task(task_id="root_c25", root_task_id="root_c25", person_ref="alice", durable=True)
    lead_ledger.allocate_label(
        task_id="root_c25",
        label_kind="subtask",
        record_id="sub_c25",
        summary="Worker subtask",
        metadata={"holder": "researcher-2", "custody_token": 1, "progress_sequence": 0},
        durable=True,
    )

    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c25_outbox.db")))
    )
    js = _RecordingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=_worker_identity,
        clock=clock,
    )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=_worker_identity,
        on_task_request=_noop,
        runtime_state_store=worker_store,
        team_lead_id_provider=lambda: "lead",
        clock=clock,
    )
    worker_agent = SimpleNamespace(
        id="researcher-2",
        team_id=TEAM,
        _clock=clock,
        _work_ledger=worker_ledger,
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        turn_execution=AgentTurnExecutionState(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    task_info = SimpleNamespace(
        task=Task(task_id="sub_c25", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        header=MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        custody_token=1,
    )

    runtime = PendingReportRuntime(worker_ledger, clock=clock)
    # 1. Periodic checkpoint -> seq 1
    seq1 = await runtime.maybe_emit_periodic_progress(
        "sub_c25",
        send_progress=bridge.send_task_progress,
        custody_token=1,
        reply_target="agent",
        reply_id="lead",
        status="Checkpoint 1",
        checkpoint_interval_seconds=60,
    )
    assert seq1 == 1

    # 2. steering_seen receipt -> seq 2 (must NOT collide with 1!)
    assert await send_steering_seen_progress_best_effort(
        worker_agent, task_info=task_info, steer_id="steer_c25_a", summary="Saw steer A"
    )
    # 3. Periodic checkpoint -> seq 3
    clock.advance(65)
    seq3 = await runtime.maybe_emit_periodic_progress(
        "sub_c25",
        send_progress=bridge.send_task_progress,
        custody_token=1,
        reply_target="agent",
        reply_id="lead",
        status="Checkpoint 3",
        checkpoint_interval_seconds=60,
    )
    assert seq3 == 3
    # 4. steering_seen receipt -> seq 4
    assert await send_steering_seen_progress_best_effort(
        worker_agent, task_info=task_info, steer_id="steer_c25_b", summary="Saw steer B"
    )

    # Extract every primary task.progress published and feed into the real requester stand-in!
    emitted_bodies = [
        json.loads(payload.decode("utf-8"))["body"]
        for subj, payload, _ in js.published
        if ".work.control.lead" in subj
    ]
    assert [b["sequence"] for b in emitted_bodies] == [1, 2, 3, 4]
    for idx, body in enumerate(emitted_bodies, start=1):
        changes = build_ledger_effect_changes(
            "task.progress",
            body,
            event_id=f"ev_c25_{idx}",
            task_id="root_c25",
            root_task_id="root_c25",
            person_ref="alice",
            sender_agent_id="researcher-2",
            message_id=f"msg_c25_{idx}",
            now=format_timestamp(clock.now),
        )
        assert not changes.is_empty
        lead_ledger.apply_changes(changes, durable=True)
    standin = lead_ledger.get_label_by_record_id(label_kind="subtask", record_id="sub_c25", task_id="root_c25")
    assert standin is not None
    assert standin.metadata["progress_sequence"] == 4
    assert standin.metadata["steering_seen"] == "steer_c25_b"

    # Insert > 500 unrelated ledger events, then restart PendingReportRuntime -> seq MUST continue at 5!
    noise_events = tuple(
        WorkLedgerEventAppend(
            event_id=f"noise:{i}",
            kind="noise",
            effect="noise",
            summary=f"Noise {i}",
            task_id=None,
            now=format_timestamp(clock.now),
        )
        for i in range(520)
    )
    worker_ledger.apply_changes(WorkLedgerChanges(events=noise_events), durable=False)
    clock.advance(65)
    restarted_runtime = PendingReportRuntime(
        WorkLedger(repository=worker_store, team_id=TEAM, owner_agent_id="worker_1"),
        clock=clock,
    )
    seq5 = await restarted_runtime.maybe_emit_periodic_progress(
        "sub_c25",
        send_progress=bridge.send_task_progress,
        custody_token=1,
        reply_target="agent",
        reply_id="lead",
        status="Checkpoint after 520 events and restart",
        checkpoint_interval_seconds=60,
    )
    assert seq5 == 5

    # Advancing custody_token resets the sequence cleanly to 1!
    clock.advance(65)
    seq_tok2 = await restarted_runtime.maybe_emit_periodic_progress(
        "sub_c25",
        send_progress=bridge.send_task_progress,
        custody_token=2,
        reply_target="agent",
        reply_id="lead",
        status="Checkpoint under custody_token=2",
        checkpoint_interval_seconds=60,
    )
    assert seq_tok2 == 1


@pytest.mark.asyncio
async def test_production_cutoff_pass_checkpoints_deadlines_assumption_tool_and_steering_rework_c23(
    tmp_path: Path,
) -> None:
    """C23: Exercises all real production callers end-to-end: record_task_assumption tool,
    apply_protocol1_task_steer rework marking, and run_holder_cutoff_pass (periodic checkpoints
    using team checkpoint_interval_seconds + cut-off-only deadline partial_result execution)."""


    from custom_agents.pending_report_runtime import run_holder_cutoff_pass
    from custom_agents.protocol1_control_work import (
        DecodedTaskSteer,
        apply_protocol1_task_steer,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.enums import RequesterType
    from custom_tools.providers.work_ledger import record_task_assumption
    from custom_tools.runtime_context import set_agent_ref

    clock = _MutableClock()
    store, ledger = _make_ledger(tmp_path, "c23_prod.db")
    dl = BASE_TIME + timedelta(minutes=10)
    ledger.register_task(
        task_id="sub_c23",
        root_task_id="root_c23",
        parent_task_id="root_c23",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        deadline_at=format_timestamp(dl),
        deadline_rule=None,  # Must fall back to team cutoff_deadline_action='partial_result'
        durable=True,
    )

    tm = TaskManager(db_path=str(tmp_path / "c23_tm.db"))
    tm.set_owner_identity("researcher-2", "researcher-2", TEAM, "Researcher")
    tm.add_task(
        Task(
            task_id="sub_c23",
            parent_task_id="root_c23",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Prepare Q3 cost breakdown",
        ),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="alice",
    )
    tm.update_main_task_state("sub_c23", ProgressState.IN_PROGRESS, format_timestamp(clock.now))
    tm.get_task_info("sub_c23").custody_token = 2

    blobs = _MemoryBlobStore()
    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c23_outbox.db")))
    )
    js = _RecordingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=_worker_identity,
        clock=clock,
    )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=_worker_identity,
        on_task_request=_noop,
        runtime_state_store=store,
        team_lead_id_provider=lambda: "lead",
        blob_store=blobs,
        clock=clock,
    )
    from access_catalog.catalog import load_catalog
    from custom_agents.agent_host import AgentProcessHost

    assert load_catalog().resolve_function("record_task_assumption", {}).level is AccessLevel.WRITE

    nc_stub = SimpleNamespace(is_connected=True)
    proc_host = object.__new__(AgentProcessHost)
    proc_host.host = cast(Any, SimpleNamespace(last_host_record_at=clock.now, nc=nc_stub))
    agent = SimpleNamespace(
        id="researcher-2",
        team_id=TEAM,
        task_manager=tm,
        team_settings={"checkpoint_interval_seconds": 120, "cutoff_deadline_action": "partial_result"},
        _clock=clock,
        _work_ledger=ledger,
        protocol1=AgentProtocol1Collaborators(
            work_bridge=bridge,
            agent_host=proc_host,
        ),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        turn_execution=AgentTurnExecutionState(running_turns={}),
        strands_runtime=AgentStrandsRuntimeState(),
        finalize_conversation_turn=_noop,
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None, debug=lambda *a, **k: None, exception=lambda *a, **k: None),
        mid_turn_task_steering_enabled=True,
        paused=True,
        worker_pool_state=AgentWorkerPoolState(),
    )

    # 1. Production @tool record_task_assumption records assumption durably in WorkLedger!
    set_agent_ref(cast(Any, agent))
    try:
        with task_work("sub_c23"):
            tool_out = json.loads(
                record_task_assumption(
                    text="Report covers Q3 only.",
                    affects=["section_2", "summary_table"],
                    assumption_id="asm_q3_scope",
                )
            )
    finally:
        set_agent_ref(None)
    assert tool_out["status"] == "recorded"
    assert tool_out["assumption"]["assumption_id"] == "asm_q3_scope"

    # 2. Production apply_protocol1_task_steer marks asm_q3_scope for rework when steering corrects it!
    decoded_steer = DecodedTaskSteer(
        task_id="sub_c23",
        steer_id="steer_c23_1",
        person_steering_id="ps_c23_1",
        action_type="guidance",
        guidance_source="lead",
        guidance_text="Update asm_q3_scope: include Q2 figures too.",
        attachments=(),
        replied_message=None,
        sender_agent_id="lead",
        sender_runtime="lead-host-1",
        sender_is_team_services=False,
        sender_is_lead=True,
        expires_at=clock.now + timedelta(minutes=5),
        issued_at=clock.now,
    )
    steer_outcome = await apply_protocol1_task_steer(
        agent,
        task_info=tm.get_task_info("sub_c23"),
        decoded=decoded_steer,
        blob_store=blobs,
    )
    assert steer_outcome == "guidance_applied"
    runtime = PendingReportRuntime(ledger, clock=clock)
    markers = runtime.list_rework_markers("sub_c23")
    assert len(markers) == 1
    assert markers[0].assumption_id == "asm_q3_scope"
    assert markers[0].affects == ("section_2", "summary_table")
    assert markers[0].steer_id == "steer_c23_1"

    # 3. Production run_holder_cutoff_pass emits checkpoint using team interval (120s) and does NOT fire
    # cut-off deadline while connected (nc.is_connected=True), even with a stale row in outbox (C28)!
    outbox.enqueue(
        kind="task.report",
        team=TEAM,
        body={
            "report_id": "rep_stale_c28",
            "task_id": "sub_c23",
            "sequence": 1,
            "for_person": False,
            "summary": "Queued note",
            "kind": {"type": "notice", "text": "Queued note", "urgency": "normal"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        agent="researcher-2",
    )
    clock.advance(11 * 60)  # Past dl, still connected!
    proc_host.host.last_host_record_at = clock.now
    pass1 = await run_holder_cutoff_pass(agent, now=clock.now)
    assert pass1["checkpoints_emitted"] == 1
    assert pass1["deadline_actions"] == []
    assert len(blobs.puts) == 1
    assert ledger.get_task("sub_c23").is_open is True

    # Within team interval (60s < 120s) -> does not emit a second checkpoint yet.
    clock.advance(60)
    proc_host.host.last_host_record_at = clock.now
    pass2 = await run_holder_cutoff_pass(agent, now=clock.now)
    assert pass2["checkpoints_emitted"] == 0

    # At +120s -> emits next progress, but C29 content-hash dedupe reuses the exact same blob (still 1 blob put)!
    clock.advance(65)
    proc_host.host.last_host_record_at = clock.now
    pass3 = await run_holder_cutoff_pass(agent, now=clock.now)
    assert pass3["checkpoints_emitted"] == 1
    assert len(blobs.puts) == 1  # C29: unchanged content did NOT upload a second blob!

    # 4. C32: Brief NATS reconnect blip (is_connected=False, last_host_record_at only 5s old) MUST NOT fire deadline!
    nc_stub.is_connected = False
    clock.advance(5)
    blip_pass = await run_holder_cutoff_pass(agent, now=clock.now)
    assert blip_pass["deadline_actions"] == []
    assert ledger.get_task("sub_c23").is_open is True

    # 5. C27 + C28 + C32: Disconnect lasts past 30s grace while a LIVE turn is registered in turn_registry!
    import asyncio as _asyncio

    from custom_agents.task_terminalization_runtime import (
        finish_unarchived_terminal_tasks,
    )
    from custom_agents.turn_registry import end_turn, start_turn

    turn_started = _asyncio.Event()
    turn_cancelled = {"flag": False}

    async def _live_worker_turn() -> None:
        with task_work("sub_c23"):
            start_turn(agent, "sub_c23")
            turn_started.set()
            try:
                await _asyncio.sleep(30.0)
            except _asyncio.CancelledError:
                turn_cancelled["flag"] = True
                raise
            finally:
                end_turn(agent)

    turn_task = _asyncio.create_task(_live_worker_turn())
    await turn_started.wait()
    clock.advance(30)  # Now 35s since last_host_record_at >= CUTOFF_DISCONNECT_GRACE_SECONDS!

    pass4 = await run_holder_cutoff_pass(agent, now=clock.now)
    assert pass4["deadline_actions"] == [{"task_id": "sub_c23", "action": "partial_result"}]
    with pytest.raises(_asyncio.CancelledError):
        await turn_task
    assert turn_cancelled["flag"] is True
    assert ledger.get_task("sub_c23").is_open is False

    # Terminalization record was written and sweep archives the task cleanly!
    await finish_unarchived_terminal_tasks(agent, now_ts=format_timestamp(clock.now))
    assert tm.get_task_info("sub_c23") is None
    assert tm.get_task_from_db("sub_c23") is not None

    result_frames = [
        json.loads(payload.decode("utf-8"))
        for _, payload, _ in js.published
        if json.loads(payload.decode("utf-8")).get("kind") == "task.result"
    ]
    assert len(result_frames) == 2  # Exactly ONE task.result (copy + primary)!
    validated_result = TaskResultBody.model_validate(result_frames[-1]["body"])
    assert validated_result.outcome.state == "partial"
    assert validated_result.outcome.custody_token == 2
    assert "asm_q3_scope" in validated_result.outcome.missing
    assert validated_result.assumptions is not None and len(validated_result.assumptions) == 1

    # C27 crash-between-send-and-close dedupe: re-open ledger row & re-run pass -> ZERO second task.result!
    ledger.register_task(
        task_id="sub_c23",
        root_task_id="root_c23",
        parent_task_id="root_c23",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        state="open",
        deadline_at=format_timestamp(dl),
        durable=True,
    )
    published_before_retry = len(js.published)
    await run_holder_cutoff_pass(agent, now=clock.now)
    assert len(js.published) == published_before_retry  # Deterministic cutoff_idem_key prevented duplicate send!


@pytest.mark.asyncio
async def test_connected_host_record_publish_feeds_last_host_record_at_c26(tmp_path: Path) -> None:
    """C26: Real MessageHost._publish updates last_host_record_at, exposed via AgentProcessHost.last_host_record_at
    into is_task_custody_window_expired for connected host_record custody windows."""

    from custom_agents.agent_host import AgentProcessHost
    from custom_agents.pending_report_runtime import is_task_custody_window_expired
    from custom_transport.protocol1.host_runtime import MessageHost

    clock = _MutableClock()
    written: list[tuple[str, str]] = []

    class _FakeRecords:
        def signed(self, kind: str, key: str, body: Mapping[str, Any], **_kw: Any) -> dict[str, Any]:
            return {"record": kind, "key": key, "body": dict(body)}

        async def put(self, kind: str, key: str, document: Mapping[str, Any]) -> None:
            _ = document
            written.append((kind, key))

    msg_host = object.__new__(MessageHost)
    msg_host.records = cast(Any, _FakeRecords())
    msg_host.clock = clock
    msg_host._liveness_sequence = 0
    msg_host._reported_state = None
    msg_host.last_host_record_at = None
    msg_host.profile = cast(Any, SimpleNamespace(runtime="worker-host-1"))
    msg_host.liveness_body = cast(Any, lambda state: {"state": state})  # type: ignore[method-assign]

    proc_host = object.__new__(AgentProcessHost)
    proc_host.host = msg_host

    assert proc_host.last_host_record_at is None
    await msg_host._publish("active")
    assert written == [("host", "worker-host-1")]
    assert proc_host.last_host_record_at == BASE_TIME

    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.enums import RequesterType

    tm = TaskManager(db_path=str(tmp_path / "c26_host_tm.db"))
    tm.set_owner_identity("worker_1", "worker_1", TEAM, "Researcher")
    tm.add_task(
        Task(task_id="sub_h", task_type=MessageMetaType.REQUEST, problem_statement="Host window task"),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="alice",
    )
    tm.get_task_info("sub_h").custody_window = {"renewed_by": "host_record", "seconds": 120}
    agent = SimpleNamespace(
        id="worker_1",
        task_manager=tm,
        _clock=clock,
        protocol1=AgentProtocol1Collaborators(agent_host=proc_host),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    clock.advance(60)
    assert is_task_custody_window_expired(agent, "sub_h", now=clock.now) is False
    clock.advance(60)
    assert is_task_custody_window_expired(agent, "sub_h", now=clock.now) is True
    # Writing a fresh host record renews the connected window immediately!
    await msg_host._publish("active")
    assert proc_host.last_host_record_at == clock.now
    assert is_task_custody_window_expired(agent, "sub_h", now=clock.now) is False


@pytest.mark.asyncio
async def test_checkpoint_content_dedupe_and_cutoff_progress_coalescing_c29(tmp_path: Path) -> None:
    """C29: Ten unchanged periodic passes upload only 1 UA1_BLOBS checkpoint; one simulated hour
    cut off leaves at most 1 active task.progress outbox row for the task."""

    from custom_agents.agent_host import AgentProcessHost
    from custom_agents.pending_report_runtime import (
        EVENT_CHECKPOINT_RECORDED,
        run_holder_cutoff_pass,
    )

    clock = _MutableClock()
    store, ledger = _make_ledger(tmp_path, "c29_dedupe.db")
    ledger.register_task(
        task_id="sub_c29",
        root_task_id="root_c29",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        durable=True,
    )

    blobs = _MemoryBlobStore()
    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c29_outbox.db")))
    )
    js = _RecordingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=_worker_identity,
        clock=clock,
    )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=_worker_identity,
        on_task_request=_noop,
        runtime_state_store=store,
        team_lead_id_provider=lambda: "lead",
        blob_store=blobs,
        clock=clock,
    )
    proc_host = object.__new__(AgentProcessHost)
    proc_host.host = cast(Any, SimpleNamespace(last_host_record_at=clock.now, nc=SimpleNamespace(is_connected=True)))
    agent = SimpleNamespace(
        id="researcher-2",
        team_id=TEAM,
        team_settings={"checkpoint_interval_seconds": 300},
        _clock=clock,
        _work_ledger=ledger,
        protocol1=AgentProtocol1Collaborators(
            work_bridge=bridge,
            agent_host=proc_host,
        ),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    # 1. Ten unchanged passes while connected -> ONLY 1 blob upload and 1 checkpoint_recorded event!
    for _ in range(10):
        await run_holder_cutoff_pass(agent, now=clock.now)
        clock.advance(305)
    assert len(blobs.puts) == 1
    ckpt_events = [
        ev for ev in ledger.list_events_since(after_seq=0, limit=200) if ev.kind == EVENT_CHECKPOINT_RECORDED
    ]
    assert len(ckpt_events) == 1

    # 2. One simulated hour (12 intervals of 300s) cut off (JetStream rejects publish so outbox stays pending)
    # -> AT MOST 1 active task.progress row queued in protocol1_durable_outbox!
    class _OfflineJetStream:
        async def publish(self, *_a: Any, **_k: Any) -> Any:
            raise ConnectionError("nats link severed")

    outbox._js = _OfflineJetStream()  # type: ignore[assignment]
    proc_host.host.nc.is_connected = False
    for _ in range(12):
        await run_holder_cutoff_pass(agent, now=clock.now)
        clock.advance(305)
    active_progress = [
        row
        for row in outbox_repo.list_active_for_task(f"host:{TEAM}:worker-host-1", "sub_c29")
        if row.kind == "task.progress"
    ]
    assert len(active_progress) == 1

    # C33: After reconnect drains the queued row, the VERY NEXT pass emits fresh progress immediately
    # (last_progress_at was not pushed forward during coalescing)!
    outbox._js = js  # type: ignore[assignment]
    proc_host.host.nc.is_connected = True
    proc_host.host.last_host_record_at = clock.now
    assert await outbox.drain_once() == 1
    res_after_reconnect = await run_holder_cutoff_pass(agent, now=clock.now)
    assert res_after_reconnect["checkpoints_emitted"] == 1


@pytest.mark.asyncio
async def test_cutoff_deadline_stop_branch_cancels_turn_archives_and_dedupes_after_60_events_c31(
    tmp_path: Path,
) -> None:
    """C31: The 'stop' deadline branch publishes through send_prepared_task_result with the allocated
    sequence, cancels the live turn via stop_task_execution, archives via sweep, and never publishes
    a duplicate task.result on crash-retry even after >60 unrelated ledger events."""

    import asyncio as _asyncio

    from custom_agents.agent_host import AgentProcessHost
    from custom_agents.pending_report_runtime import run_holder_cutoff_pass
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_terminalization_runtime import (
        finish_unarchived_terminal_tasks,
    )
    from custom_agents.turn_registry import end_turn, start_turn
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.enums import RequesterType
    from storage.work_ledger_sql import WorkLedgerChanges, WorkLedgerEventAppend

    clock = _MutableClock()
    store, ledger = _make_ledger(tmp_path, "c31_stop.db")
    dl = BASE_TIME + timedelta(minutes=5)
    ledger.register_task(
        task_id="sub_c31",
        root_task_id="root_c31",
        parent_task_id="root_c31",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        deadline_at=format_timestamp(dl),
        deadline_rule="stop",
        durable=True,
    )
    tm = TaskManager(db_path=str(tmp_path / "c31_tm.db"))
    tm.set_owner_identity("researcher-2", "researcher-2", TEAM, "Researcher")
    tm.add_task(
        Task(task_id="sub_c31", parent_task_id="root_c31", task_type=MessageMetaType.REQUEST, problem_statement="Stop me"),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="alice",
    )
    tm.update_main_task_state("sub_c31", ProgressState.IN_PROGRESS, format_timestamp(clock.now))
    tm.get_task_info("sub_c31").custody_token = 3

    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c31_outbox.db")))
    )
    js = _RecordingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=_worker_identity,
        clock=clock,
    )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=_worker_identity,
        on_task_request=_noop,
        runtime_state_store=store,
        team_lead_id_provider=lambda: "lead",
        clock=clock,
    )
    proc_host = object.__new__(AgentProcessHost)
    proc_host.host = cast(Any, SimpleNamespace(last_host_record_at=BASE_TIME, nc=SimpleNamespace(is_connected=False)))
    agent = SimpleNamespace(
        id="researcher-2",
        team_id=TEAM,
        task_manager=tm,
        _clock=clock,
        _work_ledger=ledger,
        protocol1=AgentProtocol1Collaborators(
            work_bridge=bridge,
            agent_host=proc_host,
        ),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        turn_execution=AgentTurnExecutionState(running_turns={}),
        strands_runtime=AgentStrandsRuntimeState(),
        finalize_conversation_turn=_noop,
        logger=SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            debug=lambda *a, **k: None,
            exception=lambda *a, **k: None,
        ),
        paused=True,
        worker_pool_state=AgentWorkerPoolState(),
    )

    turn_started = _asyncio.Event()
    turn_cancelled = {"flag": False}

    async def _live_turn() -> None:
        with task_work("sub_c31"):
            start_turn(agent, "sub_c31")
            turn_started.set()
            try:
                await _asyncio.sleep(30.0)
            except _asyncio.CancelledError:
                turn_cancelled["flag"] = True
                raise
            finally:
                end_turn(agent)

    turn_task = _asyncio.create_task(_live_turn())
    await turn_started.wait()

    clock.advance(6 * 60)  # Past deadline and past 30s disconnect grace
    res = await run_holder_cutoff_pass(agent, now=clock.now)
    assert res["deadline_actions"] == [{"task_id": "sub_c31", "action": "stop"}]
    with pytest.raises(_asyncio.CancelledError):
        await turn_task
    assert turn_cancelled["flag"] is True
    assert ledger.get_task("sub_c31").is_open is False

    await finish_unarchived_terminal_tasks(agent, now_ts=format_timestamp(clock.now))
    assert tm.get_task_info("sub_c31") is None
    assert tm.get_task_from_db("sub_c31") is not None

    result_frames = [
        json.loads(p.decode("utf-8"))
        for _, p, _ in js.published
        if json.loads(p.decode("utf-8")).get("kind") == "task.result"
    ]
    assert len(result_frames) == 2  # Exactly ONE cancelled task.result (copy + primary)
    validated = TaskResultBody.model_validate(result_frames[-1]["body"])
    assert validated.outcome.state == "cancelled"
    assert validated.outcome.custody_token == 3
    assert validated.outcome.reason == "stopped"

    # Insert 65 unrelated events and simulate crash-retry (ledger row still open) -> ZERO duplicate result!
    noise = tuple(
        WorkLedgerEventAppend(
            event_id=f"c31_noise:{i}",
            kind="noise",
            effect="noise",
            summary=f"Noise {i}",
            now=format_timestamp(clock.now),
        )
        for i in range(65)
    )
    ledger.apply_changes(WorkLedgerChanges(events=noise), durable=False)
    ledger.register_task(
        task_id="sub_c31",
        root_task_id="root_c31",
        parent_task_id="root_c31",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        state="open",
        deadline_at=format_timestamp(dl),
        deadline_rule="stop",
        durable=True,
    )
    before_retry = len(js.published)
    await run_holder_cutoff_pass(agent, now=clock.now)
    assert len(js.published) == before_retry


@pytest.mark.asyncio
async def test_steering_rework_storage_failure_does_not_abort_hold_release_or_steering_seen_c30(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C30: A transient storage failure in mark_steering_corrected_assumptions logs a warning but
    never aborts hold release or steering_seen delivery."""

    import custom_agents.pending_report_runtime as pr_mod
    from custom_agents.protocol1_control_work import (
        DecodedTaskSteer,
        apply_protocol1_task_steer,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.enums import RequesterType

    clock = _MutableClock()
    tm = TaskManager(db_path=str(tmp_path / "c30_tm.db"))
    tm.set_owner_identity("researcher-2", "researcher-2", TEAM, "Researcher")
    tm.add_task(
        Task(
            task_id="sub_c30",
            parent_task_id="root_c30",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Work",
        ),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        owner_person_id="alice",
    )
    tm.update_main_task_state("sub_c30", ProgressState.IN_PROGRESS, format_timestamp(clock.now))
    tm.get_task_info("sub_c30").custody_token = 1

    outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c30_outbox.db")))
    )
    js = _RecordingJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:worker-host-1",
        identity_provider=_worker_identity,
        clock=clock,
    )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        agent_role="worker",
        outbox=outbox,
        replay_ledger=cast(Any, SimpleNamespace()),
        identity_provider=_worker_identity,
        on_task_request=_noop,
        team_lead_id_provider=lambda: "lead",
        clock=clock,
    )
    reg = WorkerHoldRegistry(clock=clock)
    reg.apply_hold(
        task_id="sub_c30",
        steer_id="hold_c30",
        person_steering_id="ps_c30",
        issued_at=clock.now,
        expires_at=clock.now + timedelta(seconds=60),
    )
    agent = SimpleNamespace(
        id="researcher-2",
        team_id=TEAM,
        task_manager=tm,
        logger=logging.getLogger("test.pending_report.c30"),
        _clock=clock,
        turn_execution=AgentTurnExecutionState(worker_hold_registry=reg),
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        mid_turn_task_steering_enabled=True,
        paused=True,
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("simulated sqlite busy")

    monkeypatch.setattr(pr_mod, "mark_steering_corrected_assumptions", _boom)
    decoded = DecodedTaskSteer(
        task_id="sub_c30",
        steer_id="steer_c30_ok",
        person_steering_id="ps_c30",
        action_type="guidance",
        guidance_source="lead",
        guidance_text="Correct asm_1: proceed with updated numbers.",
        attachments=(),
        replied_message=None,
        sender_agent_id="lead",
        sender_runtime="lead-host-1",
        sender_is_team_services=False,
        sender_is_lead=True,
        expires_at=clock.now + timedelta(minutes=5),
        issued_at=clock.now,
    )
    outcome = await apply_protocol1_task_steer(
        agent,
        task_info=tm.get_task_info("sub_c30"),
        decoded=decoded,
        blob_store=None,
    )
    assert outcome == "guidance_applied"
    assert reg.is_actively_held("sub_c30") is False
    assert any(
        json.loads(p.decode("utf-8")).get("body", {}).get("steering_seen") == "steer_c30_ok"
        for _, p, _ in js.published
    )


@pytest.mark.asyncio
async def test_r2_5_r2_7_r2_9_r2_10_digest_rework_action_id_cutoff_isolation_and_openshell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers R2 #5 (digest [rework] + decide_late_work), R2 #7 (deterministic action_id normalization),
    R2 #9 (run_holder_cutoff_pass pre-alloc delivery_ref check + per-task isolation), and R2 #10
    (parse_bool_arg for unconfined + OpenShell mode custody-window hold)."""

    from custom_agents.pending_report_runtime import (
        PendingReportRuntime,
        normalize_action_id,
        run_holder_cutoff_pass,
    )
    from custom_agents.work_ledger import LABEL_KIND_SUBTASK
    from storage.work_ledger_types import LedgerVisibilityScope
    from custom_agents.work_ledger_digest import build_work_ledger_digest
    from custom_agents.worker_steering_hold import is_custody_window_held_tool
    from runtime_settings.security import (
        SECURITY_LAYER_MODE_BROKER,
        SECURITY_LAYER_MODE_OPENSHELL,
    )

    clock = _MutableClock()
    _store, ledger = _make_ledger(tmp_path, "r2_batch.db")
    ledger.register_task(
        task_id="root_r2",
        root_task_id="root_r2",
        person_ref="alice",
        durable=True,
    )
    ledger.register_task(
        task_id="sub_r2",
        root_task_id="root_r2",
        parent_task_id="root_r2",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        durable=True,
    )
    ledger.allocate_label(
        task_id="root_r2",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub_late",
        summary="Late subtask",
        metadata={"holder": "worker_2", "custody_token": 2},
        durable=True,
    )
    ledger.record_standin_late_work(
        parent_task_id="root_r2",
        subtask_id="sub_late",
        message_id="msg_late_r2",
        former_holder="worker_1",
        kind="task.result",
        adoptable=True,
        summary="Late answer",
        now=clock.now,
        durable=True,
    )
    rt = PendingReportRuntime(ledger, clock=clock)

    # R2 #5: mark_assumption_rework -> digest displays "(1 marked for rework)", "[rework]", and "decide_late_work".
    rt.record_assumption("sub_r2", assumption_id="asm_q1", text="Use Q1 revenue", affects=["S1"])
    rt.mark_assumption_rework("sub_r2", assumption_id="asm_q1", correction_text="Steered to Q2")
    digest_sub = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(verified_person_ref="alice", current_task_id="sub_r2"),
        execution_task_id="sub_r2",
    ).text
    assert "(1 marked for rework)" in digest_sub
    assert "asm_q1 [rework]: Use Q1 revenue" in digest_sub
    digest_root = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(verified_person_ref="alice", current_task_id="root_r2"),
        execution_task_id="root_r2",
    ).text
    assert "decide_late_work" in digest_root
    assert "adopt_late_work / resolve_late_work" not in digest_root

    # R2 #7: Non-alphanumeric and >128-char toolUseIds normalize deterministically and clear cleanly!
    weird_id = "toolu/call!@#$" + ("x" * 150)
    assert normalize_action_id(weird_id) == normalize_action_id(weird_id)
    rt.begin_in_flight_outward_action(
        "sub_r2",
        action_id=weird_id,
        action_type="http_request",
        summary="POST external",
    )
    assert len(ledger.get_task("sub_r2").held_actions) == 1
    assert rt.finish_in_flight_outward_action("sub_r2", action_id=weird_id, outcome="completed") is True
    assert list(ledger.get_task("sub_r2").held_actions) == []

    # R2 #9: Edge task missing delivery_ref does NOT burn progress_sequence and does NOT block healthy task!
    dl = BASE_TIME + timedelta(minutes=1)
    ledger.register_task(
        task_id="edge_no_ref",
        root_task_id="edge_no_ref",
        parent_task_id=None,
        requester_target="edge",
        requester_id="web",
        requester_role="edge",
        person_ref="alice",
        deadline_at=format_timestamp(dl),
        deadline_rule="partial_result",
        durable=True,
    )
    ledger.register_task(
        task_id="sub_healthy",
        root_task_id="root_r2",
        parent_task_id="root_r2",
        requester_target="agent",
        requester_id="lead",
        requester_role="lead",
        person_ref="alice",
        durable=True,
    )
    emitted_for: list[str] = []

    async def _fake_send_progress(*, task_id: str, **_kw: Any) -> Any:
        emitted_for.append(task_id)
        return SimpleNamespace(published_primary=True)

    agent = SimpleNamespace(
        id="researcher-r2",
        team_id=TEAM,
        _clock=clock,
        _pending_report_runtime=rt,
        protocol1=AgentProtocol1Collaborators(
            agent_host=SimpleNamespace(is_connected=False, last_host_record_at=BASE_TIME - timedelta(minutes=10)),
            work_bridge=SimpleNamespace(send_task_progress=_fake_send_progress, blob_store=None),
        ),
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
        checkpoint_interval_seconds=30,
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    clock.advance(120)
    res = await run_holder_cutoff_pass(agent, now=clock.now)
    # edge_no_ref skipped deadline without burning progress_sequence for deadline; sub_healthy still emitted!
    assert res["deadline_actions"] == []
    assert "sub_healthy" in emitted_for

    # R2 #10: unconfined="false" is NOT held in broker mode; code:shell IS held in OpenShell mode!
    import runtime_settings.security as security_settings_mod

    monkeypatch.setattr(security_settings_mod, "security_layer_mode", lambda: SECURITY_LAYER_MODE_BROKER)
    assert is_custody_window_held_tool(agent, "shell", {"command": "ls", "unconfined": "false"}) is False
    assert is_custody_window_held_tool(agent, "shell", {"command": "ls", "unconfined": "true"}) is True
    monkeypatch.setattr(security_settings_mod, "security_layer_mode", lambda: SECURITY_LAYER_MODE_OPENSHELL)
    assert is_custody_window_held_tool(agent, "shell", {"command": "ls", "unconfined": "false"}) is True

