"""Phase 4 Step 5 (A1, B4): team_services steering-hold state machine tests.

Covers:
- tasks.steer persists steering + hold session before returning accepted with accurate holds_sent;
- fans out task.steer(hold) ONLY to active reachable direct subtasks of that request
  (excludes sibling requests, grandchildren per C08, and offline workers) and sets
  envelope expires_at == hold_until (C13);
- waiting-question passthrough (C01): sends straight to lead with holds_sent=0, no hold
  session/timer, leaving any open hold session untouched;
- honors Step 4 decisions_ahead.forward_steering_to_holders (subtask or root) sending
  source='person_as_is' directly and emitting ledger.fact(decision_ahead_used);
- ingests task.account (immediate + safe_point) and triggers lead steering turn early once
  all reachable held workers report OR after steering_account_wait_seconds;
- durable hold-expiry scanner releases timed-out holds with source='person_after_timeout'
  and emits ledger.fact(hold_timed_out), surviving team_services restart (B4);
- task.progress(steering_seen=...) records receipt and emits ledger.fact(steering_seen);
- notify_refused only notifies the person on root-holder refusal, never worker frames (C02).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, cast

import pytest

from custom_messages.wire.frame import body_model
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.protocol1_durable_types import DurableDelivery
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import (
    STEERING_STATE_COLLECTING,
    STEERING_STATE_PASSED_ON,
    STEERING_STATE_TIMED_OUT,
    STEERING_STATE_WITH_LEAD,
    TARGET_MODE_DIRECT_DECISION_AHEAD,
    TARGET_MODE_HELD,
    TARGET_MODE_UNREACHABLE,
)
from team_services.custody import TeamCustodyService
from team_services.decisions_ahead import serialize_decisions_ahead
from team_services.person_steering import PersonSteeringService, hold_steer_id
from team_services.steering_decisions import SteeringDecisionService
from team_services.tasks import TaskOperations
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_step8_tasks_inventory_cancel import _seed_task, _setup_env
from tests.test_step8_tasks_progress_probe_steer import _verify

OWNER_SCOPE = f"team_services:{TEAM}"


class _RecordingJetStream:
    """In-memory JetStream double capturing every published signed Protocol 1 frame."""

    def __init__(self) -> None:
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        headers: Optional[dict[str, str]] = None,
        **_kwargs: Any,
    ) -> Any:
        _ = headers
        self.published.append((subject, json.loads(payload.decode("utf-8"))))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


class _FakeTeamView:
    def __init__(self) -> None:
        self.synced_requests: list[str] = []

    async def sync_record(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    async def sync_request(self, request_id: str, **_kwargs: Any) -> bool:
        self.synced_requests.append(request_id)
        return True


def _build_service_stack(
    env: dict[str, Any],
    *,
    account_wait_seconds: int = 15,
    hold_seconds: int = 300,
    offline_agents: set[str] | None = None,
    waits_on_requester: bool = False,
) -> dict[str, Any]:
    settings = env["storage"]
    clock: _FakeClock = env["clock"]
    js = _RecordingJetStream()
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=OWNER_SCOPE)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=OWNER_SCOPE,
        identity_provider=lambda: env["services_id"],
        clock=lambda: clock.now,
    )
    fake_view = _FakeTeamView()
    offline = set(offline_agents or ())

    steering = PersonSteeringService(
        team_id=TEAM,
        repository=env["custody_repo"],
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        steering_account_wait_seconds=account_wait_seconds,
        steering_hold_seconds=hold_seconds,
        is_agent_reachable=lambda aid: aid not in offline,
        team_view=fake_view,
        clock=lambda: clock.now,
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=env["custody_repo"],
        team_view=cast(Any, fake_view),
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )
    custody_service.set_person_steering(steering)

    activity_stub = SimpleNamespace(
        read_root=lambda _tree, **_kw: SimpleNamespace(
            state="waiting" if waits_on_requester else "in_progress",
            latest_activity_at=clock.now,
            latest_activity="Working",
            blocker="Waiting for person" if waits_on_requester else None,
            waits_on_requester=waits_on_requester,
        )
    )

    steering_decisions = SteeringDecisionService(
        team_id=TEAM,
        repository=env["custody_repo"],
        custody_service=custody_service,
        person_steering=steering,
        team_view=fake_view,
        clock=lambda: clock.now,
    )

    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=env["custody_repo"],
        custody_service=custody_service,
        stopper=env["stopper"],
        people=env["people"],
        activity=cast(Any, activity_stub),
        steering=steering,
        steering_decisions=steering_decisions,
        team_view=cast(Any, fake_view),
        clock=lambda: clock.now,
    )
    return {
        "js": js,
        "outbox": outbox,
        "outbox_repo": outbox_repo,
        "replay_ledger": replay_ledger,
        "view": fake_view,
        "steering": steering,
        "custody": custody_service,
        "ops": ops,
        "offline": offline,
    }


def _signed_worker_delivery(
    env: dict[str, Any],
    *,
    kind: str,
    body: Mapping[str, Any],
    worker_agent_id: str,
    replay_key: str,
) -> DurableDelivery:
    clock: _FakeClock = env["clock"]
    # Validate wire body against the real v1 contract schema before delivering!
    body_model(kind)[0].validate_python(dict(body))
    subject = f"ua.v1.{TEAM}.work.team"
    msg_id = f"msg_{replay_key}"
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        kind,
        dict(body),
        frame=SimpleNamespace(
            kind=kind,
            message_id=msg_id,
            issuer=SimpleNamespace(agent=worker_agent_id, runtime="worker-host"),
        ),
        raw={"kind": kind, "message_id": msg_id, "body": dict(body)},
        certificate=SimpleNamespace(roles=("worker_host",)),
        session=SimpleNamespace(agent_role="worker"),
        authority=None,
    )
    return DurableDelivery(
        verified=cast(Any, verified),
        admission=ReplayAdmission(
            receiver_scope=OWNER_SCOPE,
            installation=INSTALLATION,
            runtime="worker-host",
            membership_epoch=1,
            message_id=msg_id,
            kind=kind,
            frame_digest=f"dig_{replay_key}",
            idempotency_key=replay_key,
            admitted_at_utc=clock.now,
            keep_until_utc=clock.now + timedelta(days=1),
        ),
        message=None,
        stored_at=clock.now,
        arrived_on=subject,
    )


def _set_decisions_ahead(repo: TeamCustodyRepository, task_id: str, entries: list[dict[str, str]]) -> None:
    raw = serialize_decisions_ahead(entries)
    p = repo.dialect.bind
    with repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            f"UPDATE team_services_task_custody SET decisions_ahead_json = {p} WHERE team_id = {p} AND task_id = {p}",
            (raw, TEAM, task_id),
        )
        conn.commit()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", BACKENDS)
async def test_tasks_steer_hold_fanout_scope_offline_c13_and_early_account_wake(
    backend: str,
    tmp_path: Path,
) -> None:
    """A1 + C08 + C13: Holds go only to reachable direct subtasks of that request, carry hold_until expiry, and wake lead on safe_point."""

    with backend_storage(backend, tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        stack = _build_service_stack(
            env,
            account_wait_seconds=15,
            hold_seconds=300,
            offline_agents={"worker_offline"},
        )
        repo: TeamCustodyRepository = env["custody_repo"]

        # Request 1: root + 2 online direct subtasks + 1 offline direct subtask + 1 grandchild (C08).
        _seed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, person_ref=env["alice_ref"], now=now, target_id="lead_1", claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", person_ref=env["alice_ref"], now=now, target_id="worker_1", claim_by=("worker_1", "Worker", "worker"))
        _seed_task(repo, task_id="sub_2", root_task_id="root_1", parent_task_id="root_1", person_ref=env["alice_ref"], now=now, target_id="worker_2", claim_by=("worker_2", "Worker", "worker"))
        _seed_task(repo, task_id="sub_off", root_task_id="root_1", parent_task_id="root_1", person_ref=env["alice_ref"], now=now, target_id="worker_offline", claim_by=("worker_offline", "Worker", "worker"))
        _seed_task(repo, task_id="grand_1", root_task_id="root_1", parent_task_id="sub_1", person_ref=env["alice_ref"], now=now, target_id="worker_grand", claim_by=("worker_grand", "Worker", "worker"))
        # Sibling Request 2: must NEVER receive holds.
        _seed_task(repo, task_id="root_2", root_task_id="root_2", parent_task_id=None, person_ref=env["alice_ref"], now=now, target_id="lead_1", claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="sib_1", root_task_id="root_2", parent_task_id="root_2", person_ref=env["alice_ref"], now=now, target_id="worker_sib", claim_by=("worker_sib", "Worker", "worker"))

        frame = _verify(
            env,
            "tasks.steer",
            {"steer_id": "ps_1", "task_id": "root_1", "text": "Switch S1 to EU only"},
            person_ref=env["alice_ref"],
            command_id="ps_1",
        )
        reply = await stack["ops"].handle(frame)
        assert reply == {"outcome": "ok", "state": "accepted", "holds_sent": 2, "duplicate": False}

        # Verify published holds went ONLY to worker_1 and worker_2 (not lead yet, not worker_offline, not grand_1, not sib_1).
        published = stack["js"].published
        assert len(published) == 2
        hold_targets = {msg["body"]["task_id"]: msg for _subj, msg in published}
        assert set(hold_targets.keys()) == {"sub_1", "sub_2"}
        for _tid, msg in hold_targets.items():
            assert msg["kind"] == "task.steer"
            assert msg["body"]["action"] == {"type": "hold"}
            assert msg["body"]["person_steering_id"] == "ps_1"
            # C13: envelope expires_at carries hold_until (now + 300s).
            exp = datetime.fromisoformat(msg["expires_at"].replace("Z", "+00:00"))
            assert exp == now + timedelta(seconds=300)

        # Persisted targets record held + unreachable accurately; team_view synced.
        targets = {t.task_id: t for t in repo.list_steering_targets(TEAM, "ps_1")}
        assert targets["sub_1"].delivery_mode == TARGET_MODE_HELD
        assert targets["sub_2"].delivery_mode == TARGET_MODE_HELD
        assert targets["sub_off"].delivery_mode == TARGET_MODE_UNREACHABLE
        assert targets["sub_off"].reachable is False
        assert "grand_1" not in targets
        assert "sib_1" not in targets
        assert len(stack["view"].synced_requests) == 1

        # Immediate account alone does NOT wake lead yet.
        h1 = hold_steer_id("ps_1", "sub_1")
        h2 = hold_steer_id("ps_1", "sub_2")
        await stack["custody"].handle_task_account_copy(
            _signed_worker_delivery(
                env,
                kind="task.account",
                body={
                    "task_id": "sub_1",
                    "steer_id": h1,
                    "sequence": 1,
                    "stage": {"type": "immediate", "tools_in_progress": [], "held_actions": [], "assumptions": []},
                },
                worker_agent_id="worker_1",
                replay_key="acc_1_imm",
            )
        )
        assert len(stack["js"].published) == 2

        # safe_point from sub_1 alone still waits for sub_2.
        await stack["custody"].handle_task_account_copy(
            _signed_worker_delivery(
                env,
                kind="task.account",
                body={
                    "task_id": "sub_1",
                    "steer_id": h1,
                    "sequence": 2,
                    "stage": {"type": "safe_point", "note": "50% done"},
                },
                worker_agent_id="worker_1",
                replay_key="acc_1_sp",
            )
        )
        assert len(stack["js"].published) == 2

        # safe_point from sub_2 completes all REACHABLE held workers -> wakes lead immediately (without waiting for sub_off)!
        await stack["custody"].handle_task_account_copy(
            _signed_worker_delivery(
                env,
                kind="task.account",
                body={
                    "task_id": "sub_2",
                    "steer_id": h2,
                    "sequence": 1,
                    "stage": {"type": "safe_point", "note": "Paused cleanly"},
                },
                worker_agent_id="worker_2",
                replay_key="acc_2_sp",
            )
        )
        assert len(stack["js"].published) == 3
        _subj, lead_msg = stack["js"].published[2]
        assert lead_msg["kind"] == "task.steer"
        assert lead_msg["body"]["task_id"] == "root_1"
        assert lead_msg["body"]["action"]["type"] == "guidance"
        assert lead_msg["body"]["action"]["source"] == "person_as_is"
        assert lead_msg["body"]["action"]["text"] == "Switch S1 to EU only"
        sess = repo.get_steering_session(TEAM, "ps_1")
        assert sess is not None and sess.state == STEERING_STATE_WITH_LEAD


@pytest.mark.asyncio
async def test_waiting_question_passthrough_leaves_open_hold_untouched_c01(tmp_path: Path) -> None:
    """C01: When root waits on requester, tasks.steer sends straight to lead with no holds/session and leaves open hold intact."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, person_ref=env["alice_ref"], now=now, target_id="lead_1", claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", person_ref=env["alice_ref"], now=now, target_id="worker_1", claim_by=("worker_1", "Worker", "worker"))

        # First: normal steering opens a hold session.
        stack_normal = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300, waits_on_requester=False)
        r1 = await stack_normal["ops"].handle(
            _verify(env, "tasks.steer", {"steer_id": "ps_hold", "task_id": "root_1", "text": "Change scope"}, person_ref=env["alice_ref"], command_id="ps_hold")
        )
        assert r1["holds_sent"] == 1
        assert repo.get_steering_session(TEAM, "ps_hold") is not None

        # Now lead asks the person a clarifying question -> waits_on_requester=True.
        # Person answers via tasks.steer: must NOT open a new hold session or hold sub_1!
        stack_wait = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300, waits_on_requester=True)
        r2 = await stack_wait["ops"].handle(
            _verify(env, "tasks.steer", {"steer_id": "ps_answer", "task_id": "root_1", "text": "Yes, EU only"}, person_ref=env["alice_ref"], command_id="ps_answer")
        )
        assert r2 == {"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": False}
        assert repo.get_steering_session(TEAM, "ps_answer") is None
        # Earlier hold session remains untouched!
        orig = repo.get_steering_session(TEAM, "ps_hold")
        assert orig is not None and orig.state == STEERING_STATE_COLLECTING
        # Answer went straight to lead_1.
        assert len(stack_wait["js"].published) == 1
        _subj, ans_msg = stack_wait["js"].published[0]
        assert ans_msg["body"]["task_id"] == "root_1"
        assert ans_msg["body"]["action"]["text"] == "Yes, EU only"


@pytest.mark.asyncio
async def test_decisions_ahead_forward_steering_to_holders(tmp_path: Path) -> None:
    """A1: Subtasks with forward_steering_to_holders skip holds, get direct person_as_is, and emit decision_ahead_used."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, person_ref=env["alice_ref"], now=now, target_id="lead_1", claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="sub_direct", root_task_id="root_1", parent_task_id="root_1", person_ref=env["alice_ref"], now=now, target_id="worker_1", claim_by=("worker_1", "Worker", "worker"))
        _set_decisions_ahead(
            repo,
            "sub_direct",
            [{"decision_id": "dec_steer_1", "kind": "forward_steering_to_holders"}],
        )

        stack = _build_service_stack(env)
        reply = await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_da", "task_id": "root_1", "text": "Use metric units"},
                person_ref=env["alice_ref"],
                command_id="ps_da",
            )
        )
        assert reply == {"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": False}

        kinds_and_targets = [
            (
                m["kind"],
                m["body"].get("task_id"),
                m["body"].get("action", {}).get("type")
                if m["kind"] == "task.steer"
                else m["body"].get("fact", {}).get("type"),
            )
            for _s, m in stack["js"].published
        ]
        assert ("task.steer", "sub_direct", "guidance") in kinds_and_targets
        assert ("ledger.fact", "root_1", "decision_ahead_used") in kinds_and_targets
        assert ("task.steer", "root_1", "guidance") in kinds_and_targets

        sess = repo.get_steering_session(TEAM, "ps_da")
        assert sess is not None and sess.state == STEERING_STATE_PASSED_ON
        targets = repo.list_steering_targets(TEAM, "ps_da")
        assert len(targets) == 1 and targets[0].delivery_mode == TARGET_MODE_DIRECT_DECISION_AHEAD


@pytest.mark.asyncio
async def test_account_wait_timeout_hold_expiry_restart_recovery_and_steering_seen(tmp_path: Path) -> None:
    """A1 + B4 + C02: 15s wait triggers lead turn; restart mid-hold preserves session; 5m expiry releases person_after_timeout + hold_timed_out; steering_seen -> ledger.fact."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, person_ref=env["alice_ref"], now=now, target_id="lead_1", claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", person_ref=env["alice_ref"], now=now, target_id="worker_1", claim_by=("worker_1", "Worker", "worker"))

        stack1 = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300)
        reply = await stack1["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_b4", "task_id": "root_1", "text": "Keep original scope"},
                person_ref=env["alice_ref"],
                command_id="ps_b4",
            )
        )
        assert reply["holds_sent"] == 1
        hold_msg_id = stack1["js"].published[0][1]["message_id"]

        # C02: A worker refusing its hold frame must NOT notify the person!
        notified_worker_refusal = await stack1["steering"].notify_refused(
            refused_message_id=hold_msg_id,
            reason="task_closed",
            sender_agent_id="worker_1",
        )
        assert notified_worker_refusal is False

        # Simulate team_services restart mid-hold (B4): close repository, reopen fresh service stack!
        repo.close()
        reopened_repo = TeamCustodyRepository(settings)
        env["custody_repo"] = reopened_repo
        stack2 = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300)

        # Advance clock past 15s account wait -> prepare() wakes lead steering turn!
        env["clock"].now = now + timedelta(seconds=15)
        await stack2["steering"].prepare()
        assert len(stack2["js"].published) == 1
        assert stack2["js"].published[0][1]["body"]["task_id"] == "root_1"
        assert stack2["js"].published[0][1]["body"]["action"]["source"] == "person_as_is"

        # Advance clock past 300s hold deadline -> scan_due_sessions() releases with person_after_timeout + hold_timed_out!
        env["clock"].now = now + timedelta(seconds=300)
        woken, expired = await stack2["steering"].scan_due_sessions()
        assert woken == 0 and expired == 1
        timeout_msgs = [m for _s, m in stack2["js"].published[1:]]
        assert len(timeout_msgs) == 2
        worker_timeout = next(m for m in timeout_msgs if m["kind"] == "task.steer")
        lead_fact = next(m for m in timeout_msgs if m["kind"] == "ledger.fact")
        assert worker_timeout["body"]["task_id"] == "sub_1"
        assert worker_timeout["body"]["action"]["source"] == "person_after_timeout"
        assert worker_timeout["body"]["action"]["text"] == "Keep original scope"
        assert lead_fact["body"]["task_id"] == "root_1"
        assert lead_fact["body"]["fact"] == {"type": "hold_timed_out", "person_steering_id": "ps_b4"}

        sess = reopened_repo.get_steering_session(TEAM, "ps_b4")
        assert sess is not None and sess.state == STEERING_STATE_TIMED_OUT

        # Worker sends task.progress(steering_seen=timeout_steer_id) -> marks target + emits ledger.fact(steering_seen).
        timeout_sid = worker_timeout["body"]["steer_id"]
        before_count = len(stack2["js"].published)
        await stack2["custody"].handle_task_progress_copy(
            _signed_worker_delivery(
                env,
                kind="task.progress",
                body={
                    "task_id": "sub_1",
                    "sequence": 1,
                    "custody_token": 1,
                    "status": "Received timeout steering",
                    "state": "working",
                    "steering_seen": timeout_sid,
                },
                worker_agent_id="worker_1",
                replay_key="prog_seen_1",
            )
        )
        assert len(stack2["js"].published) == before_count + 1
        seen_fact_msg = stack2["js"].published[-1][1]
        assert seen_fact_msg["kind"] == "ledger.fact"
        assert seen_fact_msg["body"]["fact"] == {
            "type": "steering_seen",
            "steer_id": timeout_sid,
            "holder": "worker_1",
        }
        targets = reopened_repo.list_steering_targets(TEAM, "ps_b4")
        assert targets[0].steering_seen_at is not None
        reopened_repo.close()


@pytest.mark.asyncio
async def test_c17_idle_scanner_opens_zero_write_transactions_and_purge_only_in_maintain(
    tmp_path: Path,
) -> None:
    """C17: idle/future scan_due_sessions opens 0 write tx; due wait opens 1; purge runs only in maintain()."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_c17",
            root_task_id="root_c17",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="sub_c17",
            root_task_id="root_c17",
            parent_task_id="root_c17",
            person_ref=env["alice_ref"],
            now=now,
            target_id="worker_1",
            claim_by=("worker_1", "Worker", "worker"),
        )
        stack = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300)

        write_tx_count = 0
        orig_connect = repo._connect

        class _CountingConn:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __enter__(self) -> "_CountingConn":
                self._inner.__enter__()
                return self

            def __exit__(self, *exc: Any) -> Any:
                return self._inner.__exit__(*exc)

            def begin_write(self) -> Any:
                nonlocal write_tx_count
                write_tx_count += 1
                return self._inner.begin_write()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        repo._connect = lambda: _CountingConn(orig_connect())  # type: ignore[method-assign]

        # 1. Idle scanner pass (no sessions): zero write transactions!
        assert await stack["steering"].scan_due_sessions() == (0, 0)
        assert write_tx_count == 0

        # Create one active steering hold session (1 write tx inside accept_person_steering_session).
        await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_c17", "task_id": "root_c17", "text": "Wait before editing"},
                person_ref=env["alice_ref"],
                command_id="ps_c17",
            )
        )
        write_tx_count = 0

        # 2. Active session with both deadlines in the future: zero write transactions!
        env["clock"].now = now + timedelta(seconds=5)
        assert await stack["steering"].scan_due_sessions() == (0, 0)
        assert write_tx_count == 0
        # Next sleep interval is tightly clamped to remaining account_wait (capped at poll_interval).
        sleep_s = await stack["steering"]._next_sleep_seconds()
        assert 0.05 <= sleep_s <= 5.0

        # 3. Only account_wait_until is due (15s < 300s): opens exactly 1 write tx (not 2)!
        env["clock"].now = now + timedelta(seconds=15)
        assert await stack["steering"].scan_due_sessions() == (1, 0)
        assert write_tx_count == 1

        # 4. Between account_wait and hold_until: zero write transactions again!
        write_tx_count = 0
        env["clock"].now = now + timedelta(seconds=60)
        assert await stack["steering"].scan_due_sessions() == (0, 0)
        assert write_tx_count == 0

        # 5. Hold expires at 300s: opens exactly 1 write tx (expiry only, no account-wait tx).
        env["clock"].now = now + timedelta(seconds=300)
        assert await stack["steering"].scan_due_sessions() == (0, 1)
        assert write_tx_count == 1

        # 6. Terminal session stays until maintain() runs past retention (8 days).
        env["clock"].now = now + timedelta(days=9)
        write_tx_count = 0
        assert await stack["steering"].scan_due_sessions() == (0, 0)
        assert write_tx_count == 0
        assert repo.get_steering_session(TEAM, "ps_c17") is not None

        await stack["steering"].maintain()
        assert repo.get_steering_session(TEAM, "ps_c17") is None


@pytest.mark.asyncio
async def test_c18_task_account_copy_is_atomic_with_steering_and_recovers_on_redelivery(
    tmp_path: Path,
) -> None:
    """C18: failure inside steering account recording rolls back replay+custody so redelivery succeeds."""

    from storage.protocol1_replay_ledger import ReplayStatus

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_c18",
            root_task_id="root_c18",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="sub_c18",
            root_task_id="root_c18",
            parent_task_id="root_c18",
            person_ref=env["alice_ref"],
            now=now,
            target_id="worker_1",
            claim_by=("worker_1", "Worker", "worker"),
        )
        stack = _build_service_stack(env)
        reply = await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_c18", "task_id": "root_c18", "text": "Pause and report"},
                person_ref=env["alice_ref"],
                command_id="ps_c18",
            )
        )
        assert reply["holds_sent"] == 1
        hold_sid = stack["js"].published[0][1]["body"]["steer_id"]
        stack["js"].published.clear()

        real_builder = stack["steering"].build_lead_guidance_for_session
        calls = 0

        def _flaky_builder(session: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected transient failure during steering account tx")
            return real_builder(session)

        stack["steering"].build_lead_guidance_for_session = _flaky_builder

        delivery = _signed_worker_delivery(
            env,
            kind="task.account",
            body={
                "task_id": "sub_c18",
                "steer_id": hold_sid,
                "sequence": 1,
                "stage": {"type": "safe_point", "note": "Paused safely before editing"},
            },
            worker_agent_id="worker_1",
            replay_key="acct_c18_sp",
        )

        # First attempt fails inside the steering step -> entire transaction must roll back!
        with pytest.raises(RuntimeError, match="injected transient failure"):
            await stack["custody"].handle_task_account_copy(delivery)

        sub_after_fail = repo.get(TEAM, "sub_c18")
        assert sub_after_fail is not None and sub_after_fail.progress_state != "paused"
        targets_after_fail = repo.list_steering_targets(TEAM, "ps_c18")
        assert targets_after_fail[0].safe_point_account_at is None
        sess_after_fail = repo.get_steering_session(TEAM, "ps_c18")
        assert sess_after_fail is not None and sess_after_fail.lead_notified_at is None
        assert len(stack["js"].published) == 0

        # Redelivery of the exact same frame must NOT be dropped as duplicate — it commits atomically!
        status = await stack["custody"].handle_task_account_copy(delivery)
        assert status is ReplayStatus.NEW
        sub_after_retry = repo.get(TEAM, "sub_c18")
        assert sub_after_retry is not None and sub_after_retry.progress_state == "paused"
        targets_after_retry = repo.list_steering_targets(TEAM, "ps_c18")
        assert targets_after_retry[0].safe_point_account_at is not None
        sess_after_retry = repo.get_steering_session(TEAM, "ps_c18")
        assert sess_after_retry is not None and sess_after_retry.state == STEERING_STATE_WITH_LEAD
        assert len(stack["js"].published) == 1
        assert stack["js"].published[0][1]["body"]["task_id"] == "root_c18"

        # A third delivery is now cleanly deduplicated.
        dup_status = await stack["custody"].handle_task_account_copy(delivery)
        assert dup_status is ReplayStatus.DUPLICATE
        assert len(stack["js"].published) == 1


@pytest.mark.asyncio
async def test_c22_scanner_backs_off_on_persistent_error_and_unready_outbox(
    tmp_path: Path,
) -> None:
    """C22: overdue scanner errors or unready outbox back off to poll_interval instead of spinning at 50 ms."""

    import asyncio

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_c22",
            root_task_id="root_c22",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="sub_c22",
            root_task_id="root_c22",
            parent_task_id="root_c22",
            person_ref=env["alice_ref"],
            now=now,
            target_id="worker_1",
            claim_by=("worker_1", "Worker", "worker"),
        )
        stack = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300)
        await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_c22", "task_id": "root_c22", "text": "Hold check"},
                person_ref=env["alice_ref"],
                command_id="ps_c22",
            )
        )

        # Advance past hold_until so the deadline is overdue.
        env["clock"].now = now + timedelta(seconds=310)
        steering: PersonSteeringService = stack["steering"]
        steering._poll_interval_seconds = 0.25

        # 1. Persistent exception in expire_due_steering_holds must back off to poll_interval (0.25s),
        #    NOT spin every 50 ms (which would hit >= 8 calls in 0.45s).
        attempts = 0

        def _failing_expire(**_kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            raise RuntimeError("simulated persistent DB failure")

        orig_expire = repo.expire_due_steering_holds
        repo.expire_due_steering_holds = _failing_expire  # type: ignore[method-assign]
        stop = asyncio.Event()
        runner = asyncio.create_task(steering.run(stop))
        await asyncio.sleep(0.40)
        stop.set()
        await runner
        repo.expire_due_steering_holds = orig_expire  # type: ignore[method-assign]
        assert 1 <= attempts <= 3, f"Expected backoff (<=3 attempts in 0.40s), got {attempts}"

        # 2. Unready outbox (scan returns (0, 0) while overdue) must also back off to poll_interval!
        steering._outbox_fn = lambda: None
        assert await steering.scan_due_sessions() == (0, 0)
        assert await steering._next_sleep_seconds(made_progress=False) == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_f2_zero_hold_session_with_unreachable_subtasks_stays_with_lead_until_decided(
    tmp_path: Path,
) -> None:
    """F2: 0-hold session with undecided unreachable subtasks does not auto-close on insert or root steering_seen."""

    from team_services.decisions_ahead import serialize_decisions_ahead
    from team_services.steering_decisions import SteeringDecisionService

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_f2",
            root_task_id="root_f2",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_f2",
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="sub_da",
            root_task_id="root_f2",
            parent_task_id="root_f2",
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_f2",
            target_id="worker_da",
            claim_by=("worker_da", "Worker", "worker"),
        )
        _seed_task(
            repo,
            task_id="sub_off",
            root_task_id="root_f2",
            parent_task_id="root_f2",
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_f2",
            target_id="worker_off",
            claim_by=("worker_off", "Worker", "worker"),
        )
        da_json = serialize_decisions_ahead([{"decision_id": "d_fwd", "kind": "forward_steering_to_holders"}])
        with repo._connect() as conn:
            conn.begin_write()
            p = repo.dialect.bind
            conn.execute(
                f"UPDATE team_services_task_custody SET decisions_ahead_json = {p} WHERE team_id = {p} AND task_id = {p}",
                (da_json, TEAM, "sub_da"),
            )
            conn.commit()

        stack = _build_service_stack(env, offline_agents={"worker_off"})
        decisions = SteeringDecisionService(
            team_id=TEAM,
            repository=repo,
            custody_service=stack["custody"],
            person_steering=stack["steering"],
            team_view=stack["view"],
            clock=env["clock"],
        )
        stack["ops"]._steering_decisions = decisions

        reply = await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_f2", "task_id": "root_f2", "text": "Switch to US only"},
                person_ref=env["alice_ref"],
                command_id="ps_f2",
            )
        )
        assert reply["holds_sent"] == 0
        # Even though sub_da was directly forwarded (direct_forwarded_count=1), sub_off is unreachable
        # and undecided -> session MUST remain with_lead, NOT prematurely passed_on!
        sess = repo.get_steering_session(TEAM, "ps_f2")
        assert sess is not None
        assert sess.state == STEERING_STATE_WITH_LEAD
        assert sess.direct_forwarded_count == 1

        # Root steering_seen progress receipt must ALSO keep state='with_lead' while sub_off is undecided!
        await stack["custody"].handle_task_progress_copy(
            _signed_worker_delivery(
                env,
                kind="task.progress",
                body={
                    "task_id": "root_f2",
                    "sequence": 1,
                    "custody_token": 1,
                    "status": "Reviewing unreachable subtask",
                    "state": "working",
                    "steering_seen": "ps_f2",
                },
                worker_agent_id="lead_1",
                replay_key="prog_root_f2_seen",
            )
        )
        sess_after_seen = repo.get_steering_session(TEAM, "ps_f2")
        assert sess_after_seen is not None and sess_after_seen.state == STEERING_STATE_WITH_LEAD

        # tasks.progress reports state='with_lead' (not prematurely 'passed_on')!
        prog = await stack["ops"].handle(
            _verify(
                env,
                "tasks.progress",
                {"request_id": "prog_f2_1", "conversation_id": "conv_f2"},
                person_ref=env["alice_ref"],
                command_id="prog_f2_1",
            )
        )
        assert prog["steering"]["state"] == "with_lead"

        # Now steering.decide can decide the unreachable subtask cleanly!
        from tests.team_services_support import make_test_verified_frame

        dec_body = {
            "request_id": "req_f2_dec",
            "person_steering_id": "ps_f2",
            "root_task_id": "root_f2",
            "decision": {
                "type": "decided",
                "actions": [{"task_id": "sub_off", "action": {"type": "stop", "reason": "Offline"}}],
            },
        }
        lead_decide_frame = make_test_verified_frame(
            "steering.decide",
            dec_body,
            raw={
                "kind": "steering.decide",
                "idempotency_key": "steering.decide:req_f2_dec",
                "body_digest": "digest_f2_dec",
                "body": dec_body,
            },
            frame=SimpleNamespace(
                kind="steering.decide",
                idempotency_key="steering.decide:req_f2_dec",
                body_digest="digest_f2_dec",
                issuer=SimpleNamespace(runtime="lead-host-1", agent="lead_1", session="s-lead-1"),
            ),
            certificate=SimpleNamespace(roles=("lead_host",)),
            session=SimpleNamespace(agent_role="lead", agent="lead_1"),
            authority=SimpleNamespace(
                token=SimpleNamespace(
                    bound_to=SimpleNamespace(type="root_task", id="root_f2"),
                    person=env["alice_ref"],
                )
            ),
        )
        dec_reply = await decisions.handle_steering_decide(lead_decide_frame)  # type: ignore[arg-type]
        assert dec_reply["outcome"] == "ok"
        assert dec_reply["state"] == "decided"
        sess_final = repo.get_steering_session(TEAM, "ps_f2")
        assert sess_final is not None and sess_final.state == "decided"


@pytest.mark.asyncio
async def test_c44_zero_hold_unreachable_session_gets_c10_followup_and_times_out_for_purge(
    tmp_path: Path,
) -> None:
    """C44: 0-hold session with undecided unreachable subtask gets C10 follow-up, expires to timed_out, and purges."""

    from custom_agents.agent_runtime_state import AgentTurnExecutionState
    from custom_agents.lead_steering_runtime import (
        get_lead_steering_coordinator,
        handle_post_steering_turn_check,
    )
    from custom_messages.enums import ProgressState

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_c44",
            root_task_id="root_c44",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_c44",
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="sub_off_c44",
            root_task_id="root_c44",
            parent_task_id="root_c44",
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_c44",
            target_id="worker_off",
            claim_by=("worker_off", "Worker", "worker"),
        )

        stack = _build_service_stack(env, offline_agents={"worker_off"}, hold_seconds=300)
        reply = await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_c44", "task_id": "root_c44", "text": "Adjust scope"},
                person_ref=env["alice_ref"],
                command_id="ps_c44",
            )
        )
        assert reply["holds_sent"] == 0
        sess = repo.get_steering_session(TEAM, "ps_c44")
        assert sess is not None
        assert sess.state == STEERING_STATE_WITH_LEAD
        assert sess.hold_until == now + timedelta(seconds=300)

        # 1. C10 follow-up covers 0-hold sessions that have undecided unreachable targets!
        enqueued: list[tuple[str, bool]] = []
        root_info = SimpleNamespace(state=ProgressState.WAITING)

        class _MiniTM:
            task_state = SimpleNamespace(task_queue=[], human_interaction_blockers={})

            def get_task_info(self, tid: str) -> Any:
                return root_info if tid == "root_c44" else None

            def update_main_task_state(self, _tid: str, st: Any, _ts: str) -> None:
                root_info.state = st

            def enqueue_task(self, tid: str, *, front: bool = False) -> bool:
                enqueued.append((tid, front))
                return True

        lead = SimpleNamespace(
            id="lead_1",
            team_id=TEAM,
            is_team_lead=True,
            task_manager=_MiniTM(),
            turn_execution=AgentTurnExecutionState(),
        )
        coord = get_lead_steering_coordinator(lead)
        coord.record_turn_open_sessions("root_c44", {"ps_c44"})
        assert await handle_post_steering_turn_check(lead, "root_c44", custody_repo=repo) is True
        assert enqueued == [("root_c44", True)]

        # 2. If the lead STILL never calls steering.decide, hold_until scanner expires it to timed_out!
        env["clock"].now = now + timedelta(seconds=301)
        assert await stack["steering"].scan_due_sessions() == (0, 1)
        sess_timed_out = repo.get_steering_session(TEAM, "ps_c44")
        assert sess_timed_out is not None and sess_timed_out.state == STEERING_STATE_TIMED_OUT

        prog = await stack["ops"].handle(
            _verify(
                env,
                "tasks.progress",
                {"request_id": "prog_c44", "conversation_id": "conv_c44"},
                person_ref=env["alice_ref"],
                command_id="prog_c44",
            )
        )
        assert prog["steering"]["state"] == "timed_out"

        # 3. Past retention, maintain() purges the terminal timed_out session (no C15 leak)!
        env["clock"].now = now + timedelta(days=9)
        await stack["steering"].maintain()
        assert repo.get_steering_session(TEAM, "ps_c44") is None


def test_f4_team_view_writer_is_agent_reachable_consults_live_team_agents() -> None:
    """F4: TeamViewWriter.is_agent_reachable uses live TeamAgents when ready and falls back to roster otherwise."""

    import threading
    from team_services.team_view import TeamViewWriter

    class _FakeTeamAgents:
        def __init__(self, *, ready: bool, live_ids: set[str]) -> None:
            self.ready = threading.Event()
            if ready:
                self.ready.set()
            self._live_ids = set(live_ids)

        def agent(self, agent_id: str) -> Any:
            return SimpleNamespace(agent=agent_id) if agent_id in self._live_ids else None

    writer = object.__new__(TeamViewWriter)
    writer._roster_snapshots = {}
    writer._team_agents = _FakeTeamAgents(ready=True, live_ids={"worker_live"})

    # Live agent -> reachable; uncached/departed/restarted offline worker -> NOT reachable!
    assert writer.is_agent_reachable("worker_live") is True
    assert writer.is_agent_reachable("worker_offline_uncached") is False
    # Depart worker_live -> immediately unreachable even if stale snapshot says online.
    writer._roster_snapshots["worker_live"] = ("hash", "Worker", "Worker", "online")
    writer._team_agents._live_ids.discard("worker_live")
    assert writer.is_agent_reachable("worker_live") is False

    # When _team_agents is not ready yet, fall back to cached _roster_snapshots.
    writer._team_agents.ready.clear()
    writer._roster_snapshots["worker_cached_off"] = ("hash", "Worker", "Worker", "offline")
    assert writer.is_agent_reachable("worker_live") is True
    assert writer.is_agent_reachable("worker_cached_off") is False
    assert writer.is_agent_reachable("worker_unknown_while_not_ready") is True

    # When _team_agents is None, fall back to cached _roster_snapshots.
    writer._team_agents = None
    assert writer.is_agent_reachable("worker_cached_off") is False
    assert writer.is_agent_reachable("worker_live") is True


@pytest.mark.asyncio
async def test_c19_tasks_steer_and_lead_apply_preserve_referenced_conversations_across_timeout_guidance_restart_and_live_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C19: referenced_conversations survives team_services hold/account-wait/timeout and lead guidance/restart/answer."""
    from datetime import timezone
    import logging
    from custom_agents import task_steering_runtime as tsr
    from custom_agents.protocol1_control_work import DecodedTaskSteer
    from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
    from custom_messages.contracts.routing_v1 import MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry, TaskSteering
    from custom_messages.enums import MessageMetaType, TaskHistoryImportance, TaskHistoryType

    from custom_agents.agent_runtime_state import AgentTurnExecutionState
    from custom_messages.enums import ProgressState

    refs_wire = [{"conversation_id": "conv_ref_1"}, {"conversation_id": "conv_ref_2"}]
    refs_models = tuple(ConversationReferenceV1(**r) for r in refs_wire)

    # 1. End-to-end team_services tasks.steer -> hold -> account-wait lead wake -> hold timeout release.
    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_c19",
            root_task_id="root_c19",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_c19",
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="sub_c19",
            root_task_id="root_c19",
            parent_task_id="root_c19",
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_c19",
            target_id="worker_1",
            claim_by=("worker_1", "Worker", "worker"),
        )

        stack = _build_service_stack(env, account_wait_seconds=5, hold_seconds=60)
        reply = await stack["ops"].handle(
            _verify(
                env,
                "tasks.steer",
                {
                    "steer_id": "ps_c19",
                    "task_id": "root_c19",
                    "text": "Compare with the two prior threads",
                    "referenced_conversations": refs_wire,
                },
                person_ref=env["alice_ref"],
                command_id="ps_c19",
            )
        )
        assert reply["holds_sent"] == 1
        sess = repo.get_steering_session(TEAM, "ps_c19")
        assert sess is not None
        assert sess.referenced_conversations == tuple(refs_wire)

        # Advance past account_wait_seconds -> lead wakes with person_as_is guidance carrying both references.
        env["clock"].now = now + timedelta(seconds=6)
        woken, expired = await stack["steering"].scan_due_sessions()
        assert woken == 1 and expired == 0
        lead_frames = [
            msg
            for _subj, msg in stack["js"].published
            if msg.get("kind") == "task.steer"
            and msg.get("body", {}).get("action", {}).get("source") == "person_as_is"
        ]
        assert len(lead_frames) == 1
        assert lead_frames[0]["body"]["action"]["referenced_conversations"] == refs_wire

        # Advance past hold_seconds -> worker receives person_after_timeout guidance carrying both references.
        env["clock"].now = now + timedelta(seconds=65)
        woken2, expired2 = await stack["steering"].scan_due_sessions()
        assert woken2 == 0 and expired2 == 1
        timeout_frames = [
            msg
            for _subj, msg in stack["js"].published
            if msg.get("kind") == "task.steer"
            and msg.get("body", {}).get("action", {}).get("source") == "person_after_timeout"
        ]
        assert len(timeout_frames) == 1
        assert timeout_frames[0]["body"]["action"]["referenced_conversations"] == refs_wire

    # 2. Lead apply_person_task_steer preserves referenced_conversations in proactive guidance + restart history.
    history_entries: list[TaskHistoryEntry] = []
    task_info = SimpleNamespace(
        task=Task(task_id="root_lead_1", task_type=MessageMetaType.REQUEST, problem_statement="Run analysis"),
        meta=MessageMeta(conversation_id="conv_lead_1"),
        state=ProgressState.IN_PROGRESS,
        history=history_entries,
    )

    class _LeadTM:
        task_state = SimpleNamespace(human_interaction_blockers={})

        class _Ops:
            async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

        operations_runtime = _Ops()

        def get_task_info(self, tid: str) -> Any:
            return task_info if tid == "root_lead_1" else None

        def append_history_entry(
            self,
            tid: str,
            summary: str,
            *,
            entry_type: TaskHistoryType,
            importance: TaskHistoryImportance,
            details: dict[str, Any],
        ) -> TaskHistoryEntry:
            entry = TaskHistoryEntry(
                entry_id=f"h_{len(history_entries) + 1}",
                task_id=tid,
                entry_type=entry_type,
                importance=importance,
                summary=summary,
                details=details,
            )
            history_entries.append(entry)
            task_info.task.execution_history.append(entry)
            return entry

    lead = SimpleNamespace(
        id="lead_1",
        team_id=TEAM,
        is_team_lead=True,
        mid_turn_steering_enabled=True,
        task_manager=_LeadTM(),
        turn_execution=AgentTurnExecutionState(),
        logger=logging.getLogger("test.c19_lead"),
    )
    decoded_guidance = DecodedTaskSteer(
        task_id="root_lead_1",
        steer_id="steer_c19_g",
        person_steering_id="ps_c19_g",
        action_type="guidance",
        guidance_source="person_as_is",
        guidance_text="Check both linked threads.",
        attachments=(),
        replied_message=None,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc),
        referenced_conversations=refs_models,
    )

    async def _noop_keep(_agent: Any, _ti: Any, _atts: Any, *, steer_id: str) -> list[Any]:
        _ = steer_id
        return []

    monkeypatch.setattr(
        tsr,
        "PENDING_WORK_RUNTIME_PORT",
        SimpleNamespace(require=lambda: SimpleNamespace(schedule_pending_work=lambda _a: None)),
    )
    outcome_g = await tsr.apply_person_task_steer(
        lead,
        task_info=task_info,
        decoded=decoded_guidance,
        keep_files=_noop_keep,
    )
    assert outcome_g == "guidance_applied"
    queued = lead.turn_execution.pending_proactive_task_steering["root_lead_1"]
    assert len(queued) == 1
    assert queued[0].referenced_conversations == list(refs_models)

    # Simulate restart recovery by reading saved_proactive_guidance from persisted task history.
    saved, saved_keys = tsr.saved_proactive_guidance(task_info)
    assert "steer_c19_g" in saved_keys
    assert "steer_c19_g" in saved
    assert saved["steer_c19_g"].referenced_conversations == list(refs_models)

    # 3. Lead apply_person_task_steer as a live answer to a waiting question preserves referenced_conversations.
    captured_answers: list[TaskSteering] = []

    async def _capture_interrupt(_agent: Any, _ti: Any, answer: TaskSteering, _key: str, _ch: Any) -> str:
        captured_answers.append(answer)
        return "answer_taken"

    monkeypatch.setattr(tsr, "answers_waiting_question", lambda _a, _ti: True)
    monkeypatch.setattr(tsr, "_take_interrupt_response", _capture_interrupt)
    decoded_answer = DecodedTaskSteer(
        task_id="root_lead_1",
        steer_id="steer_c19_a",
        person_steering_id="ps_c19_a",
        action_type="guidance",
        guidance_source="person_as_is",
        guidance_text="Use the second thread's spec.",
        attachments=(),
        replied_message=None,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc),
        referenced_conversations=refs_models,
    )
    outcome_a = await tsr.apply_person_task_steer(
        lead,
        task_info=task_info,
        decoded=decoded_answer,
        keep_files=_noop_keep,
    )
    assert outcome_a == "answer_taken"
    assert len(captured_answers) == 1
    assert captured_answers[0].referenced_conversations == list(refs_models)
