"""Phase 4 Step 6 (A2): Holder pending report, assumptions + rework, Decision 51 custody-window
outward-action guard, post-access durable outward-action tracking (C06), running UA1_BLOBS
checkpoints + periodic task.progress (<= 5m), and cut-off deadline partial-result builder."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, cast

import pytest
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry

from custom_agents.access_runtime import ACCESS_HOOK_ORDER, AccessDecisionHook
from custom_agents.pending_report_runtime import (
    CUSTODY_WINDOW_EXPIRED_HOLD_NOTE,
    PendingReportRuntime,
    is_custody_window_expired,
)
from custom_agents.protocol1_work import AgentProtocol1WorkBridge, build_task_result_body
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
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.host_keys import HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.work_blobs import fetch_checkpoint_blob
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.config import SqliteStorageSettings, StorageSettings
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
    # Pure helper checks for both intermittent and connected hosts.
    assert is_custody_window_expired(intermittent_window, now=BASE_TIME + timedelta(minutes=29)) is False
    assert is_custody_window_expired(intermittent_window, now=window_end) is True
    connected_window = {"renewed_by": "host_record", "seconds": 120}
    assert is_custody_window_expired(connected_window, now=BASE_TIME + timedelta(minutes=10)) is False
    assert (
        is_custody_window_expired(
            connected_window,
            now=BASE_TIME + timedelta(seconds=119),
            disconnected_since=BASE_TIME,
        )
        is False
    )
    assert (
        is_custody_window_expired(
            connected_window,
            now=BASE_TIME + timedelta(seconds=120),
            disconnected_since=BASE_TIME,
        )
        is True
    )

    reg = WorkerHoldRegistry(clock=clock)
    pending_runtime = PendingReportRuntime(ledger, clock=clock)
    agent = SimpleNamespace(
        id="worker_1",
        _clock=clock,
        _worker_hold_registry=reg,
        _work_ledger=ledger,
        _pending_report_runtime=pending_runtime,
        _custody_windows_by_task={"sub_d51": intermittent_window},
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
        # 1. Before custody window ends: outward tool passes -100.0 and reaches access hook.
        ev_open = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_open_1", "name": "file_write", "input": {"path": "out.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ev_open)
        assert not ev_open.cancel_tool
        assert access_calls == ["file_write"]

        # 2. Advance past intermittent custody window end -> outward tool held BEFORE access (zero grants spent)!
        clock.advance(31 * 60)
        ev_held = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_held_1", "name": "file_write", "input": {"path": "out2.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ev_held)
        assert ev_held.cancel_tool
        cancel_payload = json.loads(str(ev_held.cancel_tool))
        assert cancel_payload["status"] == "held_after_custody_window_expired"
        assert cancel_payload["reason"] == CUSTODY_WINDOW_EXPIRED_HOLD_NOTE
        assert access_calls == ["file_write"]  # Spy was NOT called -> zero one-time grants spent!

        # Held action persisted durably in WorkLedger.held_actions AND WorkerHoldRegistry.
        wire_held = pending_runtime.wire_held_actions("sub_d51")
        assert len(wire_held) == 1
        assert wire_held[0]["action_id"] == "tu_held_1"
        assert wire_held[0]["state"] == "held"
        assert len(reg.held_actions("sub_d51")) == 1

        # 3. Local read-only work STILL proceeds while custody window is expired!
        ev_read = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
            tool_use={"toolUseId": "tu_read_1", "name": "file_read", "input": {"path": "notes.md"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(ev_read)
        assert not ev_read.cancel_tool
        assert access_calls == ["file_write", "file_read"]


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
        _worker_hold_registry=reg,
        _work_ledger=ledger,
        _pending_report_runtime=pending_runtime,
        task_manager=None,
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
        assert any(a["action_id"] == "tu_ok_1" and a["state"] == "completed" for a in snap_done.held_actions)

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

    # Fresh runtime on the same SQLite DB simulates process restart after crash.
    restarted_runtime = PendingReportRuntime(
        WorkLedger(repository=store, team_id=TEAM, owner_agent_id="worker_1"),
        clock=clock,
    )
    reconciled = restarted_runtime.reconcile_in_flight_on_recovery("sub_c06")
    assert len(reconciled) == 1
    assert reconciled[0]["action_id"] == "tu_crash_1"
    assert reconciled[0]["state"] == "outcome_unknown"
    # Second reconciliation is a no-op.
    assert restarted_runtime.reconcile_in_flight_on_recovery("sub_c06") == []
    assert restarted_runtime.get_pending_report("sub_c06").in_flight_outward_actions == ()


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
