"""Unit tests for Step 7b Checkpoint 2:
- Protocol 1 delegated stops (``task.stop``, A1, decision 53, C07, C16)
- Protocol 1 lead-to-holder steering (``task.steer``: hold, guidance with UA1_BLOBS + replied_message, release, A2, C06)
- Removal of ``NatsTransportAdapter.delete_work_message`` and coexistence with Step 8 gateway->lead ``.operational`` steering.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional
from unittest.mock import AsyncMock

import pytest

from custom_agents.control_runtime import register_protocol1_stop_executor_hook
from custom_agents.delegated_work_runtime import stop_delegated_task
from custom_agents.orphaned_subtasks import stop_report_for_ended_parent
from custom_agents.protocol1_control_work import (
    Protocol1ControlCoordinator,
    STEERING_HOLD_APPLIED_EVENT,
    STEERING_RELEASE_APPLIED_EVENT,
    build_task_steer_body,
    build_task_stop_body,
    decode_task_steer,
    decode_task_stop,
    deterministic_stop_id,
)
from custom_agents.protocol1_custody_runtime import verify_requester_task_result_holder
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    build_agent_protocol1_work_bridge,
    create_agent_protocol1_work_bridge,
)
from custom_agents.runtime_recovery import register_protocol1_recovery_hooks
from custom_agents.task_queue_safety import next_ready_task
from custom_agents.task_steering_runtime import (
    apply_person_task_steer,
    consume_pending_proactive_guidance_message,
    register_protocol1_steering_hooks,
    send_task_steer,
)
from custom_agents.worker_handback_runtime import register_confirmation_timeout_handback_hook
from custom_agents.team_directory import _still_waiting
from custom_messages.contracts.attachments_v1 import AttachmentStorageRef, UserTaskAttachment
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import BlobCorrupted, BlobNotFound, BlobOwner, sha256_unpadded
from protocol1_durable.durable_receiver import DeliveryRefused, DurableDelivery
from custom_transport.protocol1.live import build_frame
from custom_transport.protocol1.work_blobs import encode_protocol1_attachment
from storage.config import StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from team_services.custody import forwarded_stop_id
from tests.message_contract_support import NOW as FIXTURE_NOW
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_step7b_team_services_withdrawal_and_custody_decide import _make_full_trust_env

register_protocol1_stop_executor_hook()
register_protocol1_steering_hooks()
register_protocol1_recovery_hooks()
register_confirmation_timeout_handback_hook()

NOW = FIXTURE_NOW
PARTITIONS = DEFAULT_PARTITION_COUNT


class _InMemoryBlobStore:
    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: BlobOwner,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        _ = owner
        digest = sha256_unpadded(data)
        self._blobs[digest] = bytes(data)
        return {
            "sha256": digest,
            "size": len(data),
            "media_type": media_type,
            "name": name or "file.bin",
        }

    async def get(self, ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
        digest = str(ref.get("sha256") or "")
        if digest not in self._blobs:
            raise BlobNotFound(f"missing blob {digest}")
        data = self._blobs[digest]
        if max_bytes is not None and len(data) > max_bytes:
            raise BlobCorrupted("too large")
        return data


class _SyncOpsRuntime:
    def __init__(self) -> None:
        self.loop = None

    def inside_operation(self) -> bool:
        return True

    async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)


class _MiniTaskManager:
    def __init__(self, storage_settings: StorageSettings) -> None:
        self.storage_settings = storage_settings
        self.operations_runtime = _SyncOpsRuntime()
        self.identity = SimpleNamespace(team_id=TEAM)
        self.task_state = SimpleNamespace(
            tasks={},
            task_queue=[],
            human_interaction_blockers={},
            active_task_id=None,
        )
        self._cancelled: set[str] = set()
        self._archived: dict[str, Any] = {}
        self._parents: dict[str, str] = {}
        self._logger = logging.getLogger("test.mini_tm")

    def add_task(
        self,
        task_id: str,
        *,
        parent_task_id: Optional[str] = None,
        state: ProgressState = ProgressState.ACCEPTED,
        custody_token: int = 1,
        awaiting_custody: bool = False,
        from_agent_id: str = "lead_1",
        response_routing_key: str = "lead_1",
        to_routing_path: str = "worker_1",
        to_agent_name: Optional[str] = None,
        to_named_agent_type: Optional[str] = "Researcher",
        root_task_id: Optional[str] = None,
        gateway_context: Optional[GatewayContext] = None,
        enqueue: bool = False,
    ) -> Any:
        task = Task(
            task_id=task_id,
            parent_task_id=parent_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="do work",
            task_state=[(state, NOW.isoformat())],
        )
        info = SimpleNamespace(
            task=task,
            state=state,
            custody_token=custody_token,
            awaiting_custody=awaiting_custody,
            protocol1_custody=True,
            protocol1_root_task_id=root_task_id or parent_task_id or task_id,
            header=MessageHeader(
                from_agent_id=from_agent_id,
                to_routing_path=to_routing_path,
                response_routing_key=response_routing_key,
                agent_signature="",
            ),
            meta=MessageMeta(
                conversation_id="conv_1",
                to_agent_name=to_agent_name,
                to_named_agent_type=to_named_agent_type,
                gateway_context=gateway_context,
            ),
        )
        self.task_state.tasks[task_id] = info
        if parent_task_id:
            self._parents[task_id] = parent_task_id
        if enqueue:
            self.task_state.task_queue.append(task_id)
        return info

    def get_task_info(self, task_id: str) -> Any:
        return self.task_state.tasks.get(task_id)

    def get_parent_task_id(self, task_id: str) -> Optional[str]:
        info = self.task_state.tasks.get(task_id)
        if info is not None and info.task.parent_task_id:
            return str(info.task.parent_task_id)
        return self._parents.get(task_id)

    @property
    def runtime_operations_coordinator(self) -> Any:
        return SimpleNamespace(
            resolve_root_task_id=self._resolve_root_task_id,
            get_turn_action_batch=lambda _batch_id: None,
        )

    @property
    def runtime_snapshot_coordinator(self) -> Any:
        return SimpleNamespace(_persist_runtime_state=lambda *_a, **_k: None)

    def _resolve_root_task_id(self, task_id: str) -> str:
        cur = task_id
        while cur in self._parents and self._parents[cur] in self.task_state.tasks:
            cur = self._parents[cur]
        return cur

    def get_execution_graph_task_infos(self, root_task_id: str) -> list[Any]:
        out = []
        for tid, info in self.task_state.tasks.items():
            if tid == root_task_id or self._parents.get(tid) == root_task_id:
                out.append(info)
        return out

    def get_pending_subtasks(self, parent_task_id: str) -> list[Any]:
        return [
            info
            for tid, info in self.task_state.tasks.items()
            if self._parents.get(tid) == parent_task_id and not self.is_terminal_state(info.state)
        ]

    def is_terminal_state(self, state: ProgressState) -> bool:
        return state in {
            ProgressState.COMPLETED,
            ProgressState.FAILED,
            ProgressState.CANCELLED,
            ProgressState.PARTIAL,
        }

    def is_runnable_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.ACCEPTED, ProgressState.NOT_STARTED}

    def is_locally_executable_task(self, task_id: str) -> bool:
        return task_id in self.task_state.tasks

    def can_start_new_task(self) -> bool:
        return True

    def get_pending_recoverable_pause(self, task_id: str) -> Any:
        _ = task_id
        return None

    def _persist_runtime_state(self) -> None:
        return None

    def _check_queue_backlog_warning(self) -> None:
        return None

    def record_execution_graph_cancelled(self, **kwargs: Any) -> None:
        for tid in kwargs.get("task_ids") or ():
            self._cancelled.add(str(tid))

    def is_execution_cancelled(self, task_id: str, *, fail_closed: bool = True) -> bool:
        return task_id in self._cancelled

    def append_history_entry(self, task_id: str, summary: str, **kwargs: Any) -> Any:
        info = self.task_state.tasks.get(task_id)
        if info is None:
            return None
        entry = TaskHistoryEntry(
            entry_type=kwargs.get("entry_type"),
            summary=summary,
            importance=kwargs.get("importance"),
            timestamp=kwargs.get("timestamp") or NOW.isoformat(),
            details=kwargs.get("details") or {},
        )
        info.task.execution_history.append(entry)
        return entry

    def cancel_task(self, task_id: str, reason: str, timestamp: str, **kwargs: Any) -> bool:
        _ = reason, timestamp, kwargs
        info = self.task_state.tasks.pop(task_id, None)
        if info is None:
            return False
        info.state = ProgressState.CANCELLED
        self._cancelled.add(task_id)
        self._archived[task_id] = info
        return True

    def get_task_from_db(self, task_id: str, **kwargs: Any) -> Any:
        _ = kwargs
        return self._archived.get(task_id)

    def get_turn_action_batch(self, batch_id: str) -> Any:
        _ = batch_id
        return None


def _make_agent(
    *,
    agent_id: str,
    is_lead: bool,
    storage_settings: StorageSettings,
    bridge: Optional[AgentProtocol1WorkBridge] = None,
) -> Any:
    tm = _MiniTaskManager(storage_settings)
    return SimpleNamespace(
        id=agent_id,
        name="TeamLead" if is_lead else "Researcher-1",
        team_id=TEAM,
        is_team_lead=is_lead,
        named_agent_type="TeamArchitect" if is_lead else "Researcher",
        task_manager=tm,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _agent_id_by_name={"Researcher-1": "worker_1"},
        named_agent_type_queue_map={"Researcher": f"{TEAM}_Researcher"},
        _logger=logging.getLogger(f"test.{agent_id}"),
        _protocol1_work_bridge=bridge,
        _running_turns={},
        _stop_reasons_by_task_id={},
        _stop_reply_owner_counts={},
        _processed_task_steering_ids=set(),
        _pending_proactive_task_steering={},
        _consumed_task_steering_ids={},
        _guidance_pass_on_failures={},
        _interrupted_turn_sessions={},
        _pending_interrupt_responses={},
        paused=False,
        _should_exit=asyncio.Event(),
        _pending_work_requested=False,
        _pending_work_task=None,
        _pending_work_failures=0,
        _pending_work_retry=None,
        _pending_work_timers=set(),
        main_lane_busy=False,
        mid_turn_steering={"enabled": True, "apply_proactive_guidance_before_tools": True},
        _finalize_conversation_turn=AsyncMock(),
        _continue_pending_work=AsyncMock(return_value=True),
        _handle_task_request=AsyncMock(return_value=ReplayStatus.NEW),
        deferred_inbox=SimpleNamespace(admit_with_replay=AsyncMock(return_value=ReplayStatus.NEW)),
    )


def _make_delivery(
    *,
    env: dict[str, Any],
    sender_id: Any,
    sender_agent: Optional[str],
    sender_session: Optional[str],
    receiver_agent: str,
    receiver_runtime: str,
    kind: str,
    body: Mapping[str, Any],
    clock: _FakeClock,
    authority: Optional[Mapping[str, Any]] = None,
    issued_at: Optional[datetime] = None,
    stored_at: Optional[datetime] = None,
    verify_now: Optional[datetime] = None,
    subject_kind: str = "control",
) -> DurableDelivery:
    if subject_kind == "control":
        subj = f"ua.v1.{TEAM}.{sender_id.runtime}.work.control.{receiver_agent}"
    else:
        subj = f"ua.v1.{TEAM}.{sender_id.runtime}.work.agent.{receiver_agent}"
    issuer = dict(sender_id.issuer(TEAM))
    if sender_agent:
        issuer["agent"] = sender_agent
    if sender_session:
        issuer["session"] = sender_session
    frame = build_frame(
        kind,
        dict(body),
        {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": receiver_agent},
        issuer=issuer,
        issued=issued_at or clock.now,
        subject=subj,
        authority=dict(authority) if authority is not None else None,
    )
    signed = sign_frame(frame, sender_id.keys.application_key)
    raw = json.dumps(signed, separators=(",", ":")).encode("utf-8")
    receiver = Receiver(INSTALLATION, TEAM, "agent", receiver_agent, receiver_runtime)
    verified = verify_frame(
        raw,
        arrived_on=subj,
        receiver=receiver,
        trust=env["store"],
        now=verify_now or clock.now,
        replay=lambda _k: None,
        stored_at=stored_at or issued_at or clock.now,
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(
            f"agent:{TEAM}:{receiver_agent}", verified, now=verify_now or clock.now
        ),
        message=SimpleNamespace(is_acked=False),
        stored_at=stored_at or issued_at or clock.now,
        arrived_on=subj,
    )


def test_nats_transport_adapter_removes_delete_work_message() -> None:
    """A1 / decision 53: requesters never have direct JetStream work-stream delete access."""

    assert not hasattr(NatsTransportAdapter, "delete_work_message")


def test_protocol1_task_stop_to_holder_and_unclaimed_pool_withdrawal(tmp_path: Path) -> None:
    """A1: stop_delegated_task sends copy-first task.stop to holder or direct work.team for unclaimed pool tasks."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id="lead_1",
            agent_role="lead",
            outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
            replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"lead:{TEAM}"),
            js=env["js"],
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: lead_identity,
            on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
            partitions=PARTITIONS,
            clock=lambda: clock.now,
        )
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings, bridge=lead_bridge)
        delegated_repo = DelegatedTaskRepository(storage_settings)
        lead._delegated_task_repository = delegated_repo

        auth_dict = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_1",
            request_id="req_1",
            issued=clock.now,
            person_ref=env["alice_ref"],
            lifetime_seconds=600,
        )
        parent_ctx = GatewayContext(task_context=AuthorityTokenRecord.model_validate(auth_dict))
        lead.task_manager.add_task("root_1", gateway_context=parent_ctx)

        # (1) Claimed task -> copy-first work.team + primary work.control.worker_1 with live authority.
        sub_held = lead.task_manager.add_task("sub_held", parent_task_id="root_1", root_task_id="root_1")
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_held",
            parent_task_id="root_1",
            root_task_id="root_1",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=None,
        )
        delegated_repo.record_claim(
            team_id=TEAM,
            task_id="sub_held",
            worker_agent_id="worker_1",
            worker_agent_name="Researcher-1",
            claimed_at=NOW,
        )
        env["js"].published.clear()
        reached = await stop_delegated_task(
            lead,
            parent_task_id="root_1",
            subtask_info=sub_held,
            reason="user stopped request",
        )
        assert reached is True
        lead.team_comms.send_message.assert_not_awaited()
        published = [(subj, json.loads(data.decode("utf-8"))) for subj, data, _hdrs in env["js"].published]
        assert len(published) == 2
        assert published[0][0].endswith(".work.team")
        assert published[0][1]["kind"] == "task.stop"
        assert published[0][1]["audience"]["target"] == "team_services"
        # C20(1): task.stop omits authority so outbox-queued stops never expire early at token end.
        assert "authority" not in published[0][1]
        assert published[1][0].endswith(".work.control.worker_1") or ".work.control.worker_1." in published[1][0]
        assert published[1][1]["kind"] == "task.stop"
        assert published[1][1]["audience"] == {
            "installation": INSTALLATION,
            "team": TEAM,
            "target": "agent",
            "id": "worker_1",
        }
        assert published[1][1]["body"]["task_id"] == "sub_held"
        assert published[1][1]["body"]["cascade_to_subtasks"] is True

        # (2) Unclaimed pool task -> single direct task.stop to work.team (zero duplicate copy!),
        #     and expired root_task authority is cleanly omitted!
        sub_pool = lead.task_manager.add_task("sub_pool", parent_task_id="root_1", root_task_id="root_1")
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_pool",
            parent_task_id="root_1",
            root_task_id="root_1",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=None,
        )
        clock.now = NOW + timedelta(seconds=700)
        env["js"].published.clear()
        reached_pool = await stop_delegated_task(
            lead,
            parent_task_id="root_1",
            subtask_info=sub_pool,
            reason="pool task no longer needed",
        )
        assert reached_pool is True
        published_pool = [(subj, json.loads(data.decode("utf-8"))) for subj, data, _hdrs in env["js"].published]
        assert len(published_pool) == 1
        assert published_pool[0][0].endswith(".work.team")
        assert published_pool[0][1]["kind"] == "task.stop"
        assert published_pool[0][1]["audience"]["target"] == "team_services"
        assert "authority" not in published_pool[0][1]

    asyncio.run(_run())


def test_c16_holder_duplicate_task_stop_idempotent_single_result_and_custody_token(tmp_path: Path) -> None:
    """C16(1) & A1: Holder receiving requester primary stop_id and team_services fwd:<hash> stops once,
    sends ONE cancelled task.result carrying pre-archival custody_token, and acts past token expiry."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: False,  # inbox blocked / full backlog — control queue still acts!
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker_bridge._team_lead_id_provider = lambda: "lead_1"
        worker._protocol1_work_bridge = worker_bridge

        # Admit confirmed task with custody_token=2 (e.g. post-reassignment).
        worker.task_manager.add_task(
            "sub_c16",
            parent_task_id="root_c16",
            root_task_id="root_c16",
            custody_token=2,
            awaiting_custody=False,
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )
        short_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_c16",
            request_id="req_c16",
            issued=NOW,
            person_ref=env["alice_ref"],
            lifetime_seconds=60,
        )
        stop_id = deterministic_stop_id("sub_c16")
        primary_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.stop",
            body=build_task_stop_body(task_id="sub_c16", stop_id=stop_id, reason="cancelled by lead"),
            clock=clock,
            authority=short_auth,
            issued_at=NOW,
            stored_at=NOW,
            verify_now=NOW + timedelta(seconds=120),
        )
        fwd_delivery = _make_delivery(
            env=env,
            sender_id=env["ts_id"],
            sender_agent=None,
            sender_session=None,
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.stop",
            body=build_task_stop_body(
                task_id="sub_c16",
                stop_id=forwarded_stop_id(stop_id, "worker_1"),
                reason="cancelled by lead",
            ),
            clock=clock,
            issued_at=NOW + timedelta(seconds=120),
            stored_at=NOW + timedelta(seconds=120),
            verify_now=NOW + timedelta(seconds=120),
        )
        env["js"].published.clear()
        status_1 = await worker_bridge.handle_control_delivery(primary_delivery)
        status_2 = await worker_bridge.handle_control_delivery(fwd_delivery)
        assert status_1 is ReplayStatus.NEW
        assert status_2 is ReplayStatus.NEW
        assert worker.task_manager.get_task_info("sub_c16") is None
        assert worker.task_manager.is_execution_cancelled("sub_c16")

        # Exactly ONE cancelled task.result primary carrying custody_token=2!
        result_frames = [
            json.loads(data.decode("utf-8"))
            for _subj, data, _hdrs in env["js"].published
            if json.loads(data.decode("utf-8"))["kind"] == "task.result"
        ]
        result_primaries = [f for f in result_frames if f["audience"]["target"] == "agent"]
        assert len(result_primaries) == 1
        assert result_primaries[0]["body"]["outcome"] == {
            "state": "cancelled",
            "custody_token": 2,
            "reason": "stopped",
        }

    asyncio.run(_run())


def test_protocol1_early_task_stop_drops_subsequent_request_without_claim(tmp_path: Path) -> None:
    """A1: Early task.stop arriving before task.request drops the task immediately without claiming."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker._protocol1_work_bridge = worker_bridge

        stop_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.stop",
            body=build_task_stop_body(task_id="sub_early", stop_id="stop_early", reason="stop first"),
            clock=clock,
        )
        await worker_bridge.handle_control_delivery(stop_delivery)

        req_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.request",
            body={
                "task_id": "sub_early",
                "target": {"kind": "agent", "id": "worker_1"},
                "work": {
                    "origin": "delegation",
                    "root_task_id": "root_early",
                    "parent_task_id": "root_early",
                    "reply_to": {"target": "agent", "id": "lead_1"},
                    "topology": "hub_and_spoke",
                },
                "instructions": "should never start",
            },
            clock=clock,
            subject_kind="inbox",
        )
        env["js"].published.clear()
        await worker_bridge.handle_inbox_delivery(req_delivery)
        worker._handle_task_request.assert_not_awaited()
        assert not [
            data
            for _subj, data, _hdrs in env["js"].published
            if json.loads(data.decode("utf-8"))["kind"] == "task.claimed"
        ]

    asyncio.run(_run())


def test_c16_requester_accepts_late_cancelled_result_and_drops_handback_for_stopped_task(tmp_path: Path) -> None:
    """C16(2) & C16(3): Requester accepts late cancelled task.result after team_services marked STATE_CANCELLED,
    and drops task.handback for a locally stopped task without redispatching."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    delegated_repo = DelegatedTaskRepository(storage_settings)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")

        # Drive request -> claim -> cancelled result through real work_inbox so row is STATE_CANCELLED.
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_done_cancel",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_1",
                        "parent_task_id": "root_1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_1", "task_id": "sub_done_cancel", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_done_cancel",
                    "sequence": 1,
                    "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
                },
                agent="worker_1",
                session="s-w1",
            )
        )
        holder = verify_requester_task_result_holder(
            env["custody_repo"],
            delegated_repo,
            team_id=TEAM,
            task_id="sub_done_cancel",
            sender_agent_id="worker_1",
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            allow_cancelled_terminal=True,
        )
        assert holder == "worker_1"

        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead,
            lead_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            emit_claim_on_admit=False,
        )
        lead._protocol1_work_bridge = lead_bridge
        lead.task_manager.record_execution_graph_cancelled(task_ids=["sub_done_cancel", "sub_stopped_hb"])

        cancelled_result_delivery = _make_delivery(
            env=env,
            sender_id=env["w1_id"],
            sender_agent="worker_1",
            sender_session="s-w1",
            receiver_agent="lead_1",
            receiver_runtime=env["lead_id"].runtime,
            kind="task.result",
            body={
                "task_id": "sub_done_cancel",
                "sequence": 1,
                "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
            },
            clock=clock,
            subject_kind="inbox",
        )
        res_status = await lead_bridge.handle_inbox_delivery(cancelled_result_delivery)
        assert res_status is ReplayStatus.NEW
        lead.deferred_inbox.admit_with_replay.assert_not_awaited()

        # C16(3): handback on locally stopped task is dropped with zero redispatch!
        hb_delivery = _make_delivery(
            env=env,
            sender_id=env["w1_id"],
            sender_agent="worker_1",
            sender_session="s-w1",
            receiver_agent="lead_1",
            receiver_runtime=env["lead_id"].runtime,
            kind="task.handback",
            body={
                "task_id": "sub_stopped_hb",
                "handback_id": "hb_stopped_1",
                "launch_id": "launch_1",
                "disposition": "not_started",
                "reason": "custody_confirmation_timeout",
                "actions": [],
            },
            clock=clock,
        )
        env["js"].published.clear()
        hb_status = await lead_bridge.handle_control_delivery(hb_delivery)
        assert hb_status is ReplayStatus.NEW
        assert not env["js"].published

    asyncio.run(_run())


def test_orphaned_stop_and_team_directory_still_waiting_use_protocol1(tmp_path: Path) -> None:
    """A1 & C07: stop_report_for_ended_parent and team_directory._still_waiting send protocol 1 task.stop."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    delegated_repo = DelegatedTaskRepository(storage_settings)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id="lead_1",
            agent_role="lead",
            outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
            replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"lead:{TEAM}"),
            js=env["js"],
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: lead_identity,
            on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
            partitions=PARTITIONS,
            clock=lambda: clock.now,
        )
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings, bridge=lead_bridge)
        lead._delegated_task_repository = delegated_repo
        lead.task_manager.record_execution_graph_cancelled(task_ids=["orphan_child"])

        # (1) stop_report_for_ended_parent sends signed task.stop to worker_1 (never ControlInstruction).
        env["js"].published.clear()
        sent = await stop_report_for_ended_parent(
            lead,
            parent_task_id="ended_parent",
            child_task_id="orphan_child",
            msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1", agent_signature=""),
        )
        assert sent is True
        lead.team_comms.send_message.assert_not_awaited()
        kinds = [json.loads(data.decode("utf-8"))["kind"] for _subj, data, _hdrs in env["js"].published]
        assert kinds == ["task.stop", "task.stop"]  # copy-first work.team + primary work.control.worker_1

        # (2) team_directory._still_waiting: queued in team_services_task_custody -> emits task.stop to work.team & returns True.
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_wait_queued",
            parent_task_id="root_1",
            root_task_id="root_1",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name="Researcher-1",
            publish_sequence=None,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_wait_queued",
                    "target": {"kind": "agent", "id": "worker_1"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_1",
                        "parent_task_id": "root_1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        env["js"].published.clear()
        assert await _still_waiting(lead, "sub_wait_queued", "worker_1") is True
        assert len(env["js"].published) == 1
        assert env["js"].published[0][0].endswith(".work.team")
        assert json.loads(env["js"].published[0][1].decode("utf-8"))["kind"] == "task.stop"

        # (3) team_directory._still_waiting: claimed in team_services_task_custody -> returns False, sends no stop.
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_dir", "task_id": "sub_wait_queued", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        env["js"].published.clear()
        assert await _still_waiting(lead, "sub_wait_queued", "worker_1") is False
        assert not env["js"].published

    asyncio.run(_run())


def test_protocol1_task_steer_hold_guidance_with_blobs_and_release(tmp_path: Path) -> None:
    """A2 & C06: task.steer hold, guidance (with verified UA1_BLOBS attachment + replied_message), and release."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    blobs = _InMemoryBlobStore()

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id="lead_1",
            agent_role="lead",
            outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
            replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"lead:{TEAM}"),
            js=env["js"],
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: lead_identity,
            on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
            blob_store=blobs,
            partitions=PARTITIONS,
            clock=lambda: clock.now,
        )
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings, bridge=lead_bridge)
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker_bridge._blob_store = blobs
        control_coord = worker._protocol1_control_coordinator

        async def _steer_handler(decoded: Any, verified: Any, admission: ReplayAdmission) -> ReplayStatus:
            await control_coord.handle_task_steer(
                decoded,
                verified,
                agent=worker,
                team_custody_repo=env["custody_repo"],
                team_id=TEAM,
                blob_store=blobs,
            )
            return worker_bridge._replay_ledger.record_standalone(admission)

        worker_bridge._on_task_steer = _steer_handler
        worker._protocol1_work_bridge = worker_bridge
        worker.task_manager.add_task(
            "sub_steer",
            parent_task_id="root_steer",
            root_task_id="root_steer",
            enqueue=True,
        )

        # (1) Hold (C18 Option A): accepted and recorded in task history without pausing execution.
        env["js"].published.clear()
        await send_task_steer(
            lead,
            holder_agent_id="worker_1",
            task_id="sub_steer",
            steer_id="steer_hold_1",
            action_type="hold",
        )
        assert len(env["js"].published) == 1
        hold_frame = json.loads(env["js"].published[0][1].decode("utf-8"))
        assert hold_frame["kind"] == "task.steer"
        assert hold_frame["body"]["action"] == {"type": "hold"}

        hold_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=hold_frame["body"],
            clock=clock,
        )
        await worker_bridge.handle_control_delivery(hold_delivery)
        hold_events = [
            e
            for e in worker.task_manager.get_task_info("sub_steer").task.execution_history
            if (e.details or {}).get("event") == STEERING_HOLD_APPLIED_EVENT
        ]
        assert len(hold_events) == 1
        # Phase 4 Step 5: an active steering hold keeps the queued task paused until released.
        assert next_ready_task(worker.task_manager) is None

        # (2) Release is also accepted, recorded in task history, and unblocks the queue.
        release_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=build_task_steer_body(task_id="sub_steer", steer_id="steer_rel_1", action_type="release"),
            clock=clock,
        )
        await worker_bridge.handle_control_delivery(release_delivery)
        release_events = [
            e
            for e in worker.task_manager.get_task_info("sub_steer").task.execution_history
            if (e.details or {}).get("event") == STEERING_RELEASE_APPLIED_EVENT
        ]
        assert len(release_events) == 1
        assert next_ready_task(worker.task_manager) == "sub_steer"

        # (3) Guidance with verified UA1_BLOBS attachment + replied_message (C06!).
        blob_bytes = b"verified steer attachment payload"
        blob_ref = await blobs.put(
            blob_bytes,
            media_type="text/plain",
            owner=BlobOwner(agent_id="lead_1"),
            name="notes.txt",
        )
        att = UserTaskAttachment(
            attachment_id="att_steer_1",
            filename="notes.txt",
            content_type="text/plain",
            kind="document",
            size_bytes=len(blob_bytes),
            sha256="a" * 64,
            storage_refs=[
                AttachmentStorageRef(
                    storage_type="blob",
                    sha256=blob_ref["sha256"],
                    size=blob_ref["size"],
                    media_type="text/plain",
                    name="notes.txt",
                )
            ],
        )
        replied = RepliedMessage(author="requester", author_name="Alice", text="Use Q4 numbers", shortened=False)
        env["js"].published.clear()
        await send_task_steer(
            lead,
            holder_agent_id="worker_1",
            task_id="sub_steer",
            steer_id="steer_guid_1",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Focus on Q4 figures and read notes.txt.",
            attachments=[att],
            replied_message=replied,
            person_steering_id="psteer_1",
        )
        guid_frame = json.loads(env["js"].published[0][1].decode("utf-8"))
        assert guid_frame["kind"] == "task.steer"
        assert guid_frame["body"]["action"]["type"] == "guidance"
        assert guid_frame["body"]["action"]["attachments"][0]["attachment_id"] == "att_steer_1"
        assert guid_frame["body"]["action"]["replied_message"]["text"] == "Use Q4 numbers"

        guid_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=guid_frame["body"],
            clock=clock,
        )
        await worker_bridge.handle_control_delivery(guid_delivery)
        task_info = worker.task_manager.get_task_info("sub_steer")
        file_entries = [
            e for e in task_info.task.execution_history if (e.details or {}).get("event") == "task_files_accepted"
        ]
        assert len(file_entries) == 1
        from custom_agents.conversation_attachments import TASK_FILES_KEY

        assert file_entries[0].details[TASK_FILES_KEY][0]["attachment_id"] == "att_steer_1"
        block = await consume_pending_proactive_guidance_message(worker, "sub_steer")
        assert "Focus on Q4 figures" in block
        assert "Use Q4 numbers" in block

        # (4) Missing/corrupted blob in task.steer is cleanly refused!
        bad_att = encode_protocol1_attachment(
            att,
            {
                "sha256": sha256_unpadded(b"missing-bytes"),
                "size": 13,
                "media_type": "text/plain",
                "name": "missing.txt",
            },
        )
        bad_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=build_task_steer_body(
                task_id="sub_steer",
                steer_id="steer_bad_blob",
                action_type="guidance",
                guidance_source="lead",
                guidance_text="read missing file",
                attachments=[bad_att],
            ),
            clock=clock,
        )
        with pytest.raises(DeliveryRefused) as exc_info:
            await worker_bridge.handle_control_delivery(bad_delivery)
        assert exc_info.value.reason == "task_unknown"

    asyncio.run(_run())


def test_forward_proactive_guidance_uses_protocol1_task_steer_and_step8_operational_works(
    tmp_path: Path,
) -> None:
    """Phase 4 Step 5 (A6): apply_person_task_steer saves guidance on the lead's root task
    and sends ZERO direct worker auto-forwards (workers are held by team_services and
    steered only via the lead's decide_steering decision)."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id="lead_1",
            agent_role="lead",
            outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
            replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"lead:{TEAM}"),
            js=env["js"],
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: lead_identity,
            on_task_request=AsyncMock(return_value=ReplayStatus.NEW),
            partitions=PARTITIONS,
            clock=lambda: clock.now,
        )
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings, bridge=lead_bridge)
        delegated_repo = DelegatedTaskRepository(storage_settings)
        lead._delegated_task_repository = delegated_repo
        lead.task_manager.add_task("root_1")
        lead.task_manager.add_task(
            "sub_1",
            parent_task_id="root_1",
            to_named_agent_type="Researcher",
            to_agent_name="Researcher-1",
        )
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_1",
            parent_task_id="root_1",
            root_task_id="root_1",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=None,
        )
        delegated_repo.record_claim(
            team_id=TEAM,
            task_id="sub_1",
            worker_agent_id="worker_1",
            worker_agent_name="Researcher-1",
            claimed_at=NOW,
        )

        async def _no_files(*_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        env["js"].published.clear()
        outcome = await apply_person_task_steer(
            lead,
            task_info=lead.task_manager.get_task_info("root_1"),
            decoded=SimpleNamespace(
                steer_id="gw_key_1",
                guidance_text="Switch to metric units",
                attachments=(),
                replied_message=None,
            ),
            keep_files=_no_files,
        )
        assert outcome == "guidance_applied"
        # (1) Zero legacy team_comms sends (status replies no longer go over legacy team_comms).
        assert lead.team_comms.send_message.await_count == 0

        # (2) Phase 4 Step 5 A6: the 0.9.5 blind auto-forward bypass is deleted — zero direct
        # task.steer frames are published by the lead during apply_person_task_steer.
        assert env["js"].published == []
        assert [item.guidance_text for item in lead._pending_proactive_task_steering["root_1"]] == [
            "Switch to metric units"
        ]

    asyncio.run(_run())


def test_task_steer_and_task_stop_authorization_refusals(tmp_path: Path) -> None:
    """A1 & A2: Unauthorized senders and wrong holders are refused with DeliveryRefused."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_owned_by_w2",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_1",
                        "parent_task_id": "root_1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_w2", "task_id": "sub_owned_by_w2", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        worker_1 = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        coord = Protocol1ControlCoordinator(agent_id="worker_1")

        # Steer addressed to worker_1 when worker_2 holds custody -> DeliveryRefused("not_holder").
        steer_to_wrong_holder = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=build_task_steer_body(task_id="sub_owned_by_w2", steer_id="s_wrong", action_type="hold"),
            clock=clock,
        )
        with pytest.raises(DeliveryRefused) as exc_info:
            await coord.handle_task_steer(
                decode_task_steer(steer_to_wrong_holder.verified),
                steer_to_wrong_holder.verified,
                agent=worker_1,
                team_custody_repo=env["custody_repo"],
                team_id=TEAM,
                blob_store=None,
            )
        assert exc_info.value.reason == "not_holder"

        # task.stop with mismatched root_task authority -> DeliveryRefused("not_holder").
        wrong_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_OTHER",
            request_id="req_other",
            issued=clock.now,
            person_ref=env["alice_ref"],
            lifetime_seconds=600,
        )
        stop_wrong_root = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.stop",
            body=build_task_stop_body(task_id="sub_owned_by_w2", stop_id="stop_wrong_root"),
            clock=clock,
            authority=wrong_auth,
        )
        with pytest.raises(DeliveryRefused) as exc_stop:
            await coord.handle_task_stop(
                decode_task_stop(stop_wrong_root.verified),
                stop_wrong_root.verified,
                agent=worker_1,
                team_custody_repo=env["custody_repo"],
                team_id=TEAM,
            )
        assert exc_stop.value.reason == "not_holder"

        # EV-3: Unauthorized non-lead, non-requester worker sending task.steer is refused at wire
        # verification (FrameRefused("wrong_sender")), and task.stop / direct handle_task_steer
        # from an unauthorized non-requester agent to the REAL holder (worker_2) is refused with
        # DeliveryRefused("not_holder")!
        from custom_agents.protocol1_control_work import DecodedTaskSteer, DecodedTaskStop
        from custom_messages.wire.refusals import FrameRefused

        worker_2 = _make_agent(agent_id="worker_2", is_lead=False, storage_settings=storage_settings)
        worker_2.task_manager.add_task(
            "sub_owned_by_w2",
            parent_task_id="root_1",
            root_task_id="root_1",
            enqueue=True,
        )
        coord_w2 = Protocol1ControlCoordinator(agent_id="worker_2")
        with pytest.raises(FrameRefused) as exc_wire_steer:
            _make_delivery(
                env=env,
                sender_id=env["w1_id"],
                sender_agent="worker_1",
                sender_session="s-w1",
                receiver_agent="worker_2",
                receiver_runtime=env["w2_id"].runtime,
                kind="task.steer",
                body=build_task_steer_body(task_id="sub_owned_by_w2", steer_id="s_unauth_w1", action_type="guidance", guidance_text="hijack"),
                clock=clock,
            )
        assert exc_wire_steer.value.code == "wrong_sender"

        # Non-lead non-requester agent invoking handle_task_steer on worker_2 -> DeliveryRefused("not_holder")!
        unauth_decoded_steer = DecodedTaskSteer(
            task_id="sub_owned_by_w2",
            steer_id="s_unauth_agent",
            person_steering_id=None,
            action_type="guidance",
            guidance_source="agent",
            guidance_text="hijack",
            attachments=(),
            replied_message=None,
            sender_agent_id="worker_1",
            sender_runtime=env["w1_id"].runtime,
            sender_is_team_services=False,
            sender_is_lead=False,
            expires_at=clock.now + timedelta(minutes=5),
        )
        unauth_steer_verified = SimpleNamespace(
            frame=SimpleNamespace(kind="task.steer", issuer=SimpleNamespace(agent="worker_1", runtime=env["w1_id"].runtime)),
            certificate=SimpleNamespace(roles=("worker_host",)),
            session=SimpleNamespace(agent_id="worker_1", role="worker"),
            authority=None,
        )
        with pytest.raises(DeliveryRefused) as exc_unauth_steer:
            await coord_w2.handle_task_steer(
                unauth_decoded_steer,
                unauth_steer_verified,
                agent=worker_2,
                team_custody_repo=env["custody_repo"],
                team_id=TEAM,
                blob_store=None,
            )
        assert exc_unauth_steer.value.reason == "not_holder"

        with pytest.raises(FrameRefused) as exc_wire_stop:
            _make_delivery(
                env=env,
                sender_id=env["w1_id"],
                sender_agent="worker_1",
                sender_session="s-w1",
                receiver_agent="worker_2",
                receiver_runtime=env["w2_id"].runtime,
                kind="task.stop",
                body=build_task_stop_body(task_id="sub_owned_by_w2", stop_id="stop_unauth_w1"),
                clock=clock,
            )
        assert exc_wire_stop.value.code == "wrong_sender"

        unauth_decoded_stop = DecodedTaskStop(
            task_id="sub_owned_by_w2",
            stop_id="stop_unauth_agent",
            reason="unauthorized stop",
            cascade_to_subtasks=True,
            sender_agent_id="worker_1",
            sender_runtime=env["w1_id"].runtime,
            sender_is_team_services=False,
            sender_is_lead=False,
            expires_at=clock.now + timedelta(minutes=5),
        )
        with pytest.raises(DeliveryRefused) as exc_unauth_stop:
            await coord_w2.handle_task_stop(
                unauth_decoded_stop,
                unauth_steer_verified,
                agent=worker_2,
                team_custody_repo=env["custody_repo"],
                team_id=TEAM,
            )
        assert exc_unauth_stop.value.reason == "not_holder"

        # EV-3: Duplicate task.steer (guidance -> duplicate_guidance, and hold/release replay dedup)
        # on the real holder via handle_control_delivery!
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2,
            w2_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker_2._protocol1_work_bridge = w2_bridge
        guidance_body = build_task_steer_body(
            task_id="sub_owned_by_w2",
            steer_id="steer_dup_guid_1",
            action_type="guidance",
            guidance_text="Keep answers concise.",
        )
        g_deliv_1 = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_2",
            receiver_runtime=env["w2_id"].runtime,
            kind="task.steer",
            body=guidance_body,
            clock=clock,
        )
        assert await w2_bridge.handle_control_delivery(g_deliv_1) is ReplayStatus.NEW
        # Same message_id -> ReplayStatus.DUPLICATE; new message_id with same steer_id -> duplicate_guidance!
        assert await w2_bridge.handle_control_delivery(g_deliv_1) is ReplayStatus.DUPLICATE
        g_deliv_2 = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_2",
            receiver_runtime=env["w2_id"].runtime,
            kind="task.steer",
            body=guidance_body,
            clock=clock,
        )
        res_dup_g = await worker_2._protocol1_control_coordinator.handle_task_steer(
            decode_task_steer(g_deliv_2.verified),
            g_deliv_2.verified,
            agent=worker_2,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            blob_store=None,
        )
        assert res_dup_g == "duplicate_guidance"
        # Hold / release replay dedup by message_id:
        hold_deliv = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_2",
            receiver_runtime=env["w2_id"].runtime,
            kind="task.steer",
            body=build_task_steer_body(task_id="sub_owned_by_w2", steer_id="steer_hold_dup", action_type="hold"),
            clock=clock,
        )
        assert await w2_bridge.handle_control_delivery(hold_deliv) is ReplayStatus.NEW
        assert await w2_bridge.handle_control_delivery(hold_deliv) is ReplayStatus.DUPLICATE
        hold_entries = [
            e
            for e in (worker_2.task_manager.get_task_info("sub_owned_by_w2").task.execution_history or [])
            if (e.details or {}).get("steer_id") == "steer_hold_dup"
        ]
        assert len(hold_entries) == 1

        # EV-3: cascade_to_subtasks=True vs False passes through stop execution faithfully!
        seen_cascade: list[bool] = []
        from custom_agents import protocol1_control_work as pcw

        orig_resolver = pcw._resolve_task_stop_executor

        async def _capture_cascade(_ag: Any, *, cascade_to_subtasks: bool, **_kw: Any) -> dict[str, Any]:
            seen_cascade.append(cascade_to_subtasks)
            return {}

        pcw._resolve_task_stop_executor = lambda: _capture_cascade  # type: ignore[assignment]
        try:
            for flag, tid, sid in (
                (False, "sub_owned_by_w2", "stop_casc_false"),
                (True, "sub_owned_by_w2_b", "stop_casc_true"),
            ):
                if tid != "sub_owned_by_w2":
                    worker_2.task_manager.add_task(
                        tid, parent_task_id="root_1", root_task_id="root_1", enqueue=True
                    )
                stop_c = _make_delivery(
                    env=env,
                    sender_id=env["lead_id"],
                    sender_agent="lead_1",
                    sender_session="s-lead",
                    receiver_agent="worker_2",
                    receiver_runtime=env["w2_id"].runtime,
                    kind="task.stop",
                    body=build_task_stop_body(
                        task_id=tid,
                        stop_id=sid,
                        cascade_to_subtasks=flag,
                    ),
                    clock=clock,
                )
                await coord_w2.handle_task_stop(
                    decode_task_stop(stop_c.verified),
                    stop_c.verified,
                    agent=worker_2,
                    team_custody_repo=env["custody_repo"],
                    team_id=TEAM,
                )
        finally:
            pcw._resolve_task_stop_executor = orig_resolver
        assert seen_cascade == [False, True]

    asyncio.run(_run())


def test_protocol1_early_task_steer_buffered_and_applied_on_admission(tmp_path: Path) -> None:
    """A2: Early task.steer arriving before task.request is buffered and applied once task.request admits."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)

        async def _admit_into_tm(**kwargs: Any) -> ReplayStatus:
            task = kwargs["task_request"]
            worker.task_manager.add_task(
                task.task_id,
                parent_task_id=task.parent_task_id,
                root_task_id=kwargs.get("protocol1_root_task_id"),
                enqueue=True,
            )
            return ReplayStatus.NEW

        worker._handle_task_request = AsyncMock(side_effect=_admit_into_tm)
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker._protocol1_work_bridge = worker_bridge

        # Deliver task.steer(guidance) BEFORE task.request arrives!
        early_steer = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=build_task_steer_body(
                task_id="sub_early_steer",
                steer_id="steer_early_1",
                action_type="guidance",
                guidance_source="lead",
                guidance_text="Apply this early steering note",
            ),
            clock=clock,
        )
        await worker_bridge.handle_control_delivery(early_steer)

        # Now deliver task.request -> buffered early steer is applied automatically!
        req_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.request",
            body={
                "task_id": "sub_early_steer",
                "target": {"kind": "agent", "id": "worker_1"},
                "work": {
                    "origin": "delegation",
                    "root_task_id": "root_early_steer",
                    "parent_task_id": "root_early_steer",
                    "reply_to": {"target": "agent", "id": "lead_1"},
                    "topology": "hub_and_spoke",
                },
                "instructions": "do work with early steering",
            },
            clock=clock,
            subject_kind="inbox",
        )
        await worker_bridge.handle_inbox_delivery(req_delivery)
        block = await consume_pending_proactive_guidance_message(worker, "sub_early_steer")
        assert "Apply this early steering note" in block

    asyncio.run(_run())


def test_c17_stop_while_awaiting_custody_then_confirmation_and_forwarded_stop_closes_custody(tmp_path: Path) -> None:
    """C17: Stopping a task while awaiting_custody closes team_services custody when late confirmation + fwd stop arrive."""

    from custom_messages.wire.frame import Receiver, verify_frame
    from storage.team_custody_repository import STATE_CANCELLED, STATE_WITHDRAWN

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        bridge._team_lead_id_provider = lambda: "lead_1"
        worker._protocol1_work_bridge = bridge

        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_c17",
            request_id="req_c17",
            person_ref=env["alice_ref"],
            issued=clock.now,
        )
        # 1. task.request copy reaches team_services (named worker).
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c17",
                    "target": {"kind": "agent", "id": "worker_1"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c17",
                        "parent_task_id": "root_c17",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
                },
                agent="lead_1",
                session="s-lead",
                authority=auth,
            )
        )
        # 2. Worker admitted it and waits for custody.confirmed (task.claimed is in flight).
        worker.task_manager.add_task(
            "sub_c17",
            parent_task_id="root_c17",
            root_task_id="root_c17",
            custody_token=0,
            awaiting_custody=True,
        )
        stop_id = deterministic_stop_id("sub_c17")

        # 3. Lead's primary task.stop reaches worker BEFORE custody.confirmed.
        env["js"].published.clear()
        await bridge.handle_control_delivery(
            _make_delivery(
                env=env,
                sender_id=env["lead_id"],
                sender_agent="lead_1",
                sender_session="s-lead",
                receiver_agent="worker_1",
                receiver_runtime=env["w1_id"].runtime,
                kind="task.stop",
                body=build_task_stop_body(task_id="sub_c17", stop_id=stop_id, reason="stop"),
                clock=clock,
            )
        )
        assert worker.task_manager.get_task_info("sub_c17") is None

        # 4. team_services processes the claim copy, then the stop copy.
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c17", "task_id": "sub_c17", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.stop",
                body=build_task_stop_body(task_id="sub_c17", stop_id=stop_id, reason="stop"),
                agent="lead_1",
                session="s-lead",
            )
        )
        to_worker = [
            (subj, json.loads(data.decode("utf-8")), data)
            for subj, data, _hdrs in env["js"].published
            if json.loads(data.decode("utf-8"))["audience"].get("target") == "agent"
            and json.loads(data.decode("utf-8"))["audience"].get("id") == "worker_1"
        ]
        assert {frame["kind"] for _s, frame, _r in to_worker} == {"custody.confirmed", "task.stop"}

        # 5. Worker handles custody.confirmed and forwarded task.stop, publishing answers to work.team.
        env["js"].published.clear()
        receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_1", env["w1_id"].runtime, agent_role="worker")
        for subj, _frame, raw in to_worker:
            verified = verify_frame(
                raw,
                arrived_on=subj,
                receiver=receiver,
                trust=env["store"],
                now=clock.now,
                replay=lambda _k: None,
                stored_at=clock.now,
            )
            delivery = DurableDelivery(
                verified=verified,
                admission=ReplayAdmission.from_verified(f"agent:{TEAM}:worker_1", verified, now=clock.now),
                message=SimpleNamespace(is_acked=False),
                stored_at=clock.now,
                arrived_on=subj,
            )
            await bridge.handle_control_delivery(delivery)

        # 6. Deliver every work.team copy the worker emitted into team_services -> zero refusals, row closed!
        team_copies = [
            (subj, data)
            for subj, data, _hdrs in env["js"].published
            if subj.endswith(".work.team")
        ]
        assert team_copies
        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        for subj, raw in team_copies:
            verified = verify_frame(
                raw,
                arrived_on=subj,
                receiver=ts_receiver,
                trust=env["store"],
                now=clock.now,
                replay=lambda _k: None,
                stored_at=clock.now,
            )
            delivery = DurableDelivery(
                verified=verified,
                admission=ReplayAdmission.from_verified(f"team_services:{TEAM}", verified, now=clock.now),
                message=SimpleNamespace(is_acked=False),
                stored_at=clock.now,
                arrived_on=subj,
            )
            await env["work_inbox"].handle_delivery(delivery)

        final_row = env["custody_repo"].get(TEAM, "sub_c17")
        assert final_row is not None
        assert final_row.state in {STATE_WITHDRAWN, STATE_CANCELLED}
        assert not env["custody_repo"].holds_root_task(TEAM, "worker_1", "root_c17")

    asyncio.run(_run())


def test_c17_redelivered_stop_after_archive_and_early_stop_after_reassignment(tmp_path: Path) -> None:
    """C17 sibling paths: archived-cancelled task sends compensating result; archived-completed does not; early stop on confirmed row answers."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        bridge._team_lead_id_provider = lambda: "lead_1"
        worker._protocol1_work_bridge = bridge

        async def _claim_in_ts(tid: str) -> None:
            auth = root_task_token(
                env["gw_id"], team=TEAM, root_task_id=f"root_{tid}", request_id=f"req_{tid}",
                person_ref=env["alice_ref"], issued=clock.now,
            )
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.request",
                    body={
                        "task_id": tid,
                        "target": {"kind": "agent", "id": "worker_1"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": f"root_{tid}",
                            "parent_task_id": f"root_{tid}",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "work",
                    },
                    agent="lead_1",
                    session="s-lead",
                    authority=auth,
                )
            )
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["w1_id"],
                    kind="task.claimed",
                    body={"claim_id": f"clm_{tid}", "task_id": tid, "recovered": False},
                    agent="worker_1",
                    session="s-w1",
                )
            )

        # Sibling 1a: archived as cancelled (e.g. crash before outbox save) -> sends compensating cancelled result!
        await _claim_in_ts("sub_arch_cancel")
        worker.task_manager._archived["sub_arch_cancel"] = {
            "status": ProgressState.CANCELLED.value,
            "main_task": Task(
                task_id="sub_arch_cancel",
                task_type=MessageMetaType.REQUEST,
                problem_statement="work",
                task_state=[(ProgressState.CANCELLED, NOW.isoformat())],
            ),
        }
        env["js"].published.clear()
        await bridge.handle_control_delivery(
            _make_delivery(
                env=env,
                sender_id=env["lead_id"],
                sender_agent="lead_1",
                sender_session="s-lead",
                receiver_agent="worker_1",
                receiver_runtime=env["w1_id"].runtime,
                kind="task.stop",
                body=build_task_stop_body(task_id="sub_arch_cancel", stop_id="stop_arch_cancel", reason="stop"),
                clock=clock,
            )
        )
        results = [
            json.loads(data.decode("utf-8"))
            for _s, data, _h in env["js"].published
            if json.loads(data.decode("utf-8"))["kind"] == "task.result"
            and json.loads(data.decode("utf-8"))["audience"]["target"] == "agent"
        ]
        assert len(results) == 1
        assert results[0]["body"]["outcome"] == {"state": "cancelled", "custody_token": 1, "reason": "stopped"}

        # Sibling 1b: archived as completed -> must NOT send a cancelled result!
        await _claim_in_ts("sub_arch_done")
        worker.task_manager._archived["sub_arch_done"] = {
            "status": ProgressState.COMPLETED.value,
            "main_task": Task(
                task_id="sub_arch_done",
                task_type=MessageMetaType.REQUEST,
                problem_statement="work",
                task_state=[(ProgressState.COMPLETED, NOW.isoformat())],
            ),
        }
        env["js"].published.clear()
        await bridge.handle_control_delivery(
            _make_delivery(
                env=env,
                sender_id=env["lead_id"],
                sender_agent="lead_1",
                sender_session="s-lead",
                receiver_agent="worker_1",
                receiver_runtime=env["w1_id"].runtime,
                kind="task.stop",
                body=build_task_stop_body(task_id="sub_arch_done", stop_id="stop_arch_done", reason="stop"),
                clock=clock,
            )
        )
        assert not [
            data for _s, data, _h in env["js"].published if json.loads(data.decode("utf-8"))["kind"] == "task.result"
        ]

        # Sibling 2: early stop when team_services already confirmed custody to this worker (reassignment) ->
        # sends compensating cancelled result AND drops late task.request without claiming.
        await _claim_in_ts("sub_early_confirmed")
        env["js"].published.clear()
        await bridge.handle_control_delivery(
            _make_delivery(
                env=env,
                sender_id=env["lead_id"],
                sender_agent="lead_1",
                sender_session="s-lead",
                receiver_agent="worker_1",
                receiver_runtime=env["w1_id"].runtime,
                kind="task.stop",
                body=build_task_stop_body(task_id="sub_early_confirmed", stop_id="stop_early_conf", reason="stop"),
                clock=clock,
            )
        )
        early_results = [
            json.loads(data.decode("utf-8"))
            for _s, data, _h in env["js"].published
            if json.loads(data.decode("utf-8"))["kind"] == "task.result"
            and json.loads(data.decode("utf-8"))["audience"]["target"] == "agent"
        ]
        assert len(early_results) == 1
        assert early_results[0]["body"]["outcome"]["state"] == "cancelled"

    asyncio.run(_run())


def test_c19_and_c20_no_team_comms_delete_omitted_authority_and_steering_disabled(tmp_path: Path) -> None:
    """C19 + C20(1)(3): TeamComms removes delete_work_message; task.stop/steer omit authority; disabled steering refuses guidance."""

    from custom_tools.comms_tools import TeamComms

    assert not hasattr(TeamComms, "delete_work_message")

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead, lead_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        lead._protocol1_work_bridge = lead_bridge

        # C20(1) + C24(1): task.stop and task.steer never carry an authority token so
        # outbox-queued stops/steers never expire early at token end.
        env["js"].published.clear()
        await lead_bridge.send_task_stop(
            task_id="sub_c20",
            stop_id="stop_c20",
            reason="stop",
            holder_agent_id="worker_1",
        )
        await lead_bridge.send_task_steer(
            holder_agent_id="worker_1",
            task_id="sub_c20",
            steer_id="steer_c20",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="note",
        )
        published_frames = [json.loads(data.decode("utf-8")) for _s, data, _h in env["js"].published]
        assert published_frames
        assert all("authority" not in frame for frame in published_frames)

        # C20(3): Holder with mid-turn steering disabled refuses task.steer(guidance) cleanly.
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker.mid_turn_steering = {"enabled": False}
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker, worker_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        worker._protocol1_work_bridge = worker_bridge
        worker.task_manager.add_task("sub_c20", parent_task_id="root_c20", root_task_id="root_c20")

        guid_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_1",
            sender_session="s-lead",
            receiver_agent="worker_1",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body=build_task_steer_body(
                task_id="sub_c20",
                steer_id="steer_c20_disabled",
                action_type="guidance",
                guidance_source="lead",
                guidance_text="should be refused",
            ),
            clock=clock,
        )
        with pytest.raises(DeliveryRefused) as exc_info:
            await worker_bridge.handle_control_delivery(guid_delivery)
        assert exc_info.value.reason == "task_closed"

    asyncio.run(_run())


def test_task_steer_replied_message_uses_shared_canonical_codec(tmp_path: Path) -> None:
    """Feature 3 / C05 / F4: pin literal wire/decoded output across all codec edge cases."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    asyncio.run(
        env["place_and_open_session"](
            "lead_1",
            host_identity=env["lead_id"],
            agent_type="TeamArchitect",
            agent_role="lead",
            sess_id="s-lead",
        )
    )

    # Pin literal expected wire dicts for every valid and edge input (never compare against the codec under test).
    encode_cases: list[tuple[RepliedMessage | dict[str, Any], dict[str, Any]]] = [
        (
            RepliedMessage(
                author="other",
                author_name="Alice   Smith",
                text="  keep leading and trailing spaces  ",
                quoted_text="  leading and trailing  ",
                sent_at="2026-10-12T15:03:00.456789+02:00",
                shortened=False,
            ),
            {
                "author": "other",
                "author_name": "Alice Smith",
                "text": "  keep leading and trailing spaces  ",
                "quoted_text": "  leading and trailing  ",
                "sent_at": "2026-10-12T13:03:00.456Z",
                "shortened": False,
            },
        ),
        (
            RepliedMessage(author="assistant", text="   "),
            {"author": "assistant", "text": "   ", "shortened": False},
        ),
        (
            RepliedMessage(author="assistant", text="naive ts", sent_at="2026-10-12T13:03:00"),
            {
                "author": "assistant",
                "text": "naive ts",
                "sent_at": "2026-10-12T13:03:00.000Z",
                "shortened": False,
            },
        ),
        (
            RepliedMessage(author="assistant", text="date only", sent_at="2026-10-12"),
            {
                "author": "assistant",
                "text": "date only",
                "sent_at": "2026-10-12T00:00:00.000Z",
                "shortened": False,
            },
        ),
        # Protocol 1 timestamps are 1970-9999 UTC (common.schema.json#/$defs/timestamp); pre-1970 and garbage drop sent_at.
        (
            RepliedMessage(author="assistant", text="pre-epoch", sent_at="1960-01-01T00:00:00Z"),
            {"author": "assistant", "text": "pre-epoch", "shortened": False},
        ),
        (
            RepliedMessage(author="assistant", text="bad ts", sent_at="garbage"),
            {"author": "assistant", "text": "bad ts", "shortened": False},
        ),
    ]
    for idx, (replied_in, expected_wire) in enumerate(encode_cases):
        body = build_task_steer_body(
            task_id="sub_codec",
            steer_id=f"steer_codec_{idx}",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Follow up on this",
            replied_message=replied_in,
        )
        assert body["action"]["replied_message"] == expected_wire, idx

    # Verify round-trip through a signed protocol 1 task.steer frame to a literal RepliedMessage.
    full_body = build_task_steer_body(
        task_id="sub_codec",
        steer_id="steer_codec_full",
        action_type="guidance",
        guidance_source="lead",
        guidance_text="Follow up on this",
        replied_message=encode_cases[0][0],
    )
    delivery = _make_delivery(
        env=env,
        sender_id=env["lead_id"],
        sender_agent="lead_1",
        sender_session="s-lead",
        receiver_agent="worker_1",
        receiver_runtime=env["w1_id"].runtime,
        kind="task.steer",
        body=full_body,
        clock=clock,
    )
    decoded = decode_task_steer(delivery.verified)
    assert decoded.replied_message == RepliedMessage(
        author="other",
        author_name="Alice Smith",
        text="  keep leading and trailing spaces  ",
        quoted_text="  leading and trailing  ",
        sent_at="2026-10-12T13:03:00.456Z",
        shortened=False,
    )

    # None, empty text, and invalid/mis-cased authors are omitted rather than coerced or raising.
    for omitted_input in (
        None,
        {"author": "assistant", "text": ""},
        {"author": "ASSISTANT", "text": "mis-cased"},
        {"author": "unknown", "text": "bad author"},
    ):
        omitted_body = build_task_steer_body(
            task_id="sub_codec",
            steer_id="steer_codec_omit",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="No replied message",
            replied_message=omitted_input,
        )
        assert "replied_message" not in omitted_body["action"]

    # Decode normalizes offset sent_at to UTC, drops unparseable sent_at, and drops invalid/mis-cased authors cleanly.
    decode_cases: list[tuple[dict[str, Any], Optional[RepliedMessage]]] = [
        (
            {"author": "assistant", "text": "t", "sent_at": "2026-10-12T15:03:00+02:00"},
            RepliedMessage(author="assistant", text="t", sent_at="2026-10-12T13:03:00.000Z"),
        ),
        (
            {"author": "assistant", "text": "t", "sent_at": "bad"},
            RepliedMessage(author="assistant", text="t", sent_at=None),
        ),
        (
            {"author": "ASSISTANT", "text": "t"},
            None,
        ),
        (
            {"author": "unknown", "text": "invalid author"},
            None,
        ),
    ]
    from custom_messages.wire.frame import ReplayKey, VerifiedFrame
    from custom_messages.wire.models import (
        RepliedMessage as WireRepliedMessage,
        TaskSteerBody,
        TaskSteerBodyActionGuidance,
    )

    for raw_replied, expected_decoded in decode_cases:
        steer_body = TaskSteerBody.model_construct(
            task_id="sub_codec",
            steer_id="steer_codec_dec",
            action=TaskSteerBodyActionGuidance.model_construct(
                type="guidance",
                source="lead",
                text="Still delivered",
                replied_message=WireRepliedMessage.model_construct(**raw_replied),
            ),
        )
        raw_frame = VerifiedFrame(
            body=steer_body,
            raw={
                "body": {
                    "task_id": "sub_codec",
                    "steer_id": "steer_codec_dec",
                    "action": {
                        "type": "guidance",
                        "source": "lead",
                        "text": "Still delivered",
                        "replied_message": raw_replied,
                    },
                }
            },
            certificate=delivery.verified.certificate,
            session=delivery.verified.session,
            frame=delivery.verified.frame,
            authority=None,
            replay_key=ReplayKey(installation="inst", runtime="rt", membership_epoch=1, message_id="m-codec"),
            frame_digest="0" * 64,
        )
        decoded_case = decode_task_steer(raw_frame)
        assert decoded_case.replied_message == expected_decoded, raw_replied
