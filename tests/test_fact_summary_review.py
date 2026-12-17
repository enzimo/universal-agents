from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from custom_agents.context_engine.thread_renderer import (
    BudgetedThreadContextRenderer,
    BudgetedThreadContextRendererConfig,
)
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import HeuristicSlidingWindowCompactor
from custom_agents.conversation_compaction.noop_compactor import NoOpConversationCompactor
from ua_kernel.conversation_delivery_states import (
    DELIVERY_STATE_NOT_APPLICABLE,
)
from custom_agents.conversation_runtime import (
    _finalize_conversation_turn,
    ensure_task_conversation_context,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.memory_plugins.manager import MemoryPluginManager
from custom_agents.memory_review_runtime import (
    FACT_SUMMARY_QUEUED_STALE_SECONDS,
    FACT_SUMMARY_REVIEW_KIND,
    FACT_SUMMARY_REVIEW_PLUGIN_ID,
    MAX_FACTS_PER_SUMMARY_JOB,
    MAX_FACT_SUMMARY_ATTEMPTS,
    MAX_MEMORY_REVIEW_JOB_PICKUPS,
    enqueue_conversation_window_review_job,
    enqueue_fact_summary_review_job,
    fact_summary_conversation_id,
    fact_summary_instructions,
    memory_review_task_problem_statement,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.pinned_memory_runtime import public_pinned_memory_fact
from custom_agents.protocol1_delegation import build_delegated_task_request_body
from custom_agents.protocol1_work import (
    decode_task_request_envelope,
)
from custom_agents.scheduled_runtime import prepare_memory_review_schedule
from custom_agents.strands_agent import UniversalAgent
from custom_agents.turn_action_outbox_runtime import _should_suppress_unrequested_agent_response
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
from custom_messages.system_schedules import (
    MEMORY_REVIEW_DELIVERY_MODE,
    STALE_CONVERSATION_SCHEDULE_NAME_PREFIX,
)
from custom_messages.wire.authority_bindings import (
    AuthorityTokenAudienceRecord,
    AuthorityTokenBoundToRootTaskRecord,
    AuthorityTokenIssuerRecord,
    AuthorityTokenRecord,
)
from custom_messages.wire.frame import VerifiedFrame
from custom_messages.wire.models import TaskRequestBodyAdapter
from custom_tools.providers.context_memory import (
    compact_conversation_context,
    create_focused_conversation,
    get_conversation_context_slice,
    get_conversation_summary,
    get_conversation_turns,
)
from custom_tools.providers.memory import memory, resolve_memory_review_job
from storage import postgres_connection
from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    MEMORY_REVIEW_AGENT_TYPE,
    MEMORY_REVIEW_PROMPT_PREFIX,
    TURN_MEMORY_REVIEW_FAILED,
    TURN_MEMORY_REVIEW_IGNORED,
    is_memory_review_turn,
)
from storage.manager_retention import _prune_quiet_scheduled_runs
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK, SqlitePinnedMemoryRepository
from storage.retention_rules import RETENTION_RULES
from storage.retention_runner import RetentionRuleContext
from storage.sqlite_connection import connect_sqlite
from tests.change_approval_support import SignedTaskManager, use_signed_contexts
from tests.memory_support import SYSTEM_MEMORY_WRITER
from tests.task_work_support import set_agent_ref

TEAM = "team_example"
PERSON_A = "user_alpha"
PERSON_B = "user_beta"
BASE_NOW = datetime(2026, 11, 10, 12, 0, 0, tzinfo=timezone.utc)


def _long_fact(label: str) -> str:
    return (
        f"Synthetic deployment policy {label} for service alpha-omega: always run the preflight validation "
        "checklist on staging cluster east-2 before promoting release candidates on Tuesday at 14:00 UTC, "
        "verify at least 3 healthy replicas, confirm rollback snapshots from the prior 7 days are intact, "
        "record the deployment approval ticket number in the release notes, verify database migration checksums "
        "against the staging dry run, and notify the release coordinator channel if latency exceeds 250ms for more than 5 minutes."
    )


def _stores(tmp_path: Path) -> tuple[MemoryReviewStore, SqlitePinnedMemoryRepository, str]:
    db_path = str(tmp_path / "fact_summary_review.db")
    logger = logging.getLogger("test_fact_summary_review")
    return (
        MemoryReviewStore(db_path=db_path, logger=logger),
        SqlitePinnedMemoryRepository(db_path, logger=logger),
        db_path,
    )


def _add_core(repo: SqlitePinnedMemoryRepository, fact_text: str):
    return repo.create_coremem(
        team_id=TEAM,
        fact_text=fact_text,
        capacity=200,
        valid_from_utc="2026-11-01T00:00:00+00:00",
        writer=SYSTEM_MEMORY_WRITER,
    ).fact


def _add_user(repo: SqlitePinnedMemoryRepository, person_id: str, fact_text: str):
    return repo.create_usermem(
        canonical_user_id=person_id,
        fact_text=fact_text,
        capacity=500,
        valid_from_utc="2026-11-01T00:00:00+00:00",
        writer=SYSTEM_MEMORY_WRITER,
    ).fact


def _core_row(repo: SqlitePinnedMemoryRepository, memory_id: int):
    return next(row for row in repo.list_coremem(team_id=TEAM) if row.memory_id == memory_id)


def _user_row(repo: SqlitePinnedMemoryRepository, person_id: str, memory_id: int):
    return next(row for row in repo.list_usermem(canonical_user_id=person_id) if row.memory_id == memory_id)


def _turn_task(
    *,
    task_id: str = "task_lead_1",
    parent_task_id: str | None = None,
    problem_statement: str = "Summarize recent rollout status.",
) -> Task:
    return Task(
        task_id=task_id,
        parent_task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=problem_statement,
    )


def _turn_meta(
    *,
    requester_type: RequesterType | None = RequesterType.USER_REQUESTER,
    conversation_id: str | None = "conv_real_private_123",
    gateway_context: GatewayContext | None = None,
) -> MessageMeta:
    return MessageMeta(
        requester_type=requester_type,
        conversation_id=conversation_id,
        gateway_context=gateway_context,
    )


def _reviewer_agent(
    *,
    review_store: MemoryReviewStore,
    pinned_repo: SqlitePinnedMemoryRepository,
    db_path: str,
    person_id: str = PERSON_A,
) -> SimpleNamespace:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    return SimpleNamespace(
        id="memreview_worker_1",
        team_id=TEAM,
        named_agent_type="MemReviewAgent",
        _memory_review_store=review_store,
        _pinned_memory_repository=pinned_repo,
        _conversation_store=None,
        memory_config={},
        task_manager=SignedTaskManager(team_id=TEAM, person_id=person_id, storage_settings=storage),
        authorization_config={"enabled": False},
    )


def test_fact_summary_queues_long_facts_for_lead_chat_and_timer_turns(tmp_path: Path) -> None:
    review_store, pinned_repo, _ = _stores(tmp_path)
    _add_core(pinned_repo, "Short team fact.")
    for idx in range(MAX_FACTS_PER_SUMMARY_JOB + 3):
        _add_core(pinned_repo, _long_fact(f"core-{idx}"))
    _add_user(pinned_repo, PERSON_A, _long_fact("user-1"))

    # Automatic creation off must NOT block fact-summary queuing.
    cfg = {
        "coremem": {"automatic_creation_enabled": False},
        "usermem": {"automatic_creation_enabled": False},
    }
    meta = _turn_meta(
        gateway_context=GatewayContext(
            canonical_user_id=PERSON_A,
            channel_name="telegram",
            chat_id="chat_private_99",
        )
    )
    core_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_chat_1"),
        msg_meta=meta,
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config=cfg,
        bank=COREMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert core_ref is not None
    assert core_ref.plugin_id == FACT_SUMMARY_REVIEW_PLUGIN_ID
    expected_conv = fact_summary_conversation_id(team_id=TEAM, bank=COREMEM_BANK, canonical_user_id=PERSON_A)
    assert core_ref.payload["review_kind"] == FACT_SUMMARY_REVIEW_KIND
    assert core_ref.payload["bank"] == COREMEM_BANK
    assert core_ref.payload["conversation_id"] == expected_conv
    assert "conv_real_private_123" not in json.dumps(core_ref.payload)
    assert "gateway_context" not in core_ref.payload
    assert "fact_summary_max_chars" not in core_ref.payload
    assert len(core_ref.payload["facts"]) == MAX_FACTS_PER_SUMMARY_JOB
    assert all(entry["memory_id"] != 1 for entry in core_ref.payload["facts"])
    assert all(set(entry.keys()) == {"memory_id", "record_digest", "fact_text"} for entry in core_ref.payload["facts"])
    assert all(entry["record_digest"] and entry["fact_text"] for entry in core_ref.payload["facts"])

    instructions = core_ref.payload["instructions"]
    assert "names, numbers, dates, conditions, and preferences" in instructions
    assert "add nothing" in instructions
    assert "one or two short sentences" in instructions.lower()
    assert "changed_since_read" in instructions
    assert "read_memory_facts" in instructions
    assert "resolve the job as failed" in instructions
    assert "Do not call notify_user" in instructions
    assert core_ref.dispatch_conversation_id is None
    assert core_ref.dispatch_followup_to_task_id is None

    stored = review_store.get_review_job(core_ref.job_id)
    assert stored is not None
    assert stored.conversation_id == expected_conv

    # Timer request without a conversation_id also queues for usermem on team lead,
    # leaving dispatch routing empty so scheduled pickup handles it without an orphan thread.
    timer_meta = _turn_meta(requester_type=RequesterType.TIMER_REQUESTER, conversation_id=None)
    user_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_timer_1"),
        msg_meta=timer_meta,
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config=cfg,
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert user_ref is not None
    assert len(user_ref.payload["facts"]) == 1
    assert user_ref.dispatch_conversation_id is None
    assert user_ref.dispatch_followup_to_task_id is None


def test_fact_summary_guards_block_disabled_worker_subtask_unverified_and_write_disabled(tmp_path: Path) -> None:
    review_store, pinned_repo, _ = _stores(tmp_path)
    _add_core(pinned_repo, _long_fact("guarded"))

    base_kwargs = {
        "memory_review_store": review_store,
        "pinned_memory_repository": pinned_repo,
        "team_id": TEAM,
        "named_agent_type": "TeamArchitect",
        "agent_id": "lead_1",
        "is_team_lead": True,
        "task": _turn_task(),
        "msg_meta": _turn_meta(),
        "canonical_user_id": PERSON_A,
        "task_status": "completed",
        "memory_config": {},
        "bank": COREMEM_BANK,
        "now_utc": BASE_NOW.isoformat(),
    }

    assert enqueue_fact_summary_review_job(**(base_kwargs | {"memory_config": {"review": {"enabled": False}}})) is None
    assert (
        enqueue_fact_summary_review_job(
            **(base_kwargs | {"memory_config": {"coremem": {"agent_write_tools_enabled": False}}})
        )
        is None
    )
    assert (
        enqueue_fact_summary_review_job(
            **(base_kwargs | {"memory_config": {"coremem": {"hydrate_into_context": False}}})
        )
        is None
    )
    assert enqueue_fact_summary_review_job(**(base_kwargs | {"memory_config": {"coremem": {"enabled": False}}})) is None
    assert enqueue_fact_summary_review_job(**(base_kwargs | {"is_team_lead": False, "named_agent_type": "WorkerAgent"})) is None
    assert enqueue_fact_summary_review_job(**(base_kwargs | {"named_agent_type": "MemReviewAgent"})) is None
    assert enqueue_fact_summary_review_job(**(base_kwargs | {"task": _turn_task(parent_task_id="parent_1")})) is None
    assert enqueue_fact_summary_review_job(**(base_kwargs | {"task_status": "failed"})) is None
    assert enqueue_fact_summary_review_job(**(base_kwargs | {"canonical_user_id": None})) is None
    assert review_store.list_review_jobs(owner_team_id=TEAM) == []


def test_fact_summary_one_pending_per_bank_and_person_and_coremem_isolation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    review_store, pinned_repo, db_path = _stores(tmp_path)
    for idx in range(MAX_FACTS_PER_SUMMARY_JOB + 2):
        _add_core(pinned_repo, _long_fact(f"team-{idx}"))

    # Person A queues coremem facts 1..10; coremem is keyed per team bank (F4).
    job_a = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_a1"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=COREMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert job_a is not None
    assert job_a.payload["conversation_id"] == f"fact_summary:{TEAM}:coremem"
    assert [f["memory_id"] for f in job_a.payload["facts"]] == list(range(1, 11))
    # Queuing does NOT count as a failed attempt (F4).
    assert _core_row(pinned_repo, 1).summary_attempt_count == 0
    assert _core_row(pinned_repo, 1).summary_attempt_job_id == job_a.job_id

    # While job_a is fresh, neither Person A nor Person B creates a duplicate pending coremem job (F4).
    for person_id, task_id in ((PERSON_A, "task_a2"), (PERSON_B, "task_b1")):
        dup = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id=task_id),
            msg_meta=_turn_meta(),
            canonical_user_id=person_id,
            task_status="completed",
            memory_config={},
            bank=COREMEM_BANK,
            now_utc=(BASE_NOW + timedelta(minutes=5)).isoformat(),
        )
        assert dup is None
    assert _core_row(pinned_repo, 11).summary_attempt_count == 0

    # Once job_a is stale-queued (> 2h), Person B supersedes job_a atomically in the write transaction
    # and only ONE pending coremem job exists; 0-pickup stale-queued does not burn a failure attempt (F4).
    stale_now = BASE_NOW + timedelta(seconds=FACT_SUMMARY_QUEUED_STALE_SECONDS + 120)
    with caplog.at_level(logging.WARNING):
        job_b2 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="task_b2"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_B,
            task_status="completed",
            memory_config={},
            bank=COREMEM_BANK,
            now_utc=stale_now.isoformat(),
        )
    assert job_b2 is not None
    assert [f["memory_id"] for f in job_b2.payload["facts"]] == list(range(1, 11))
    assert _core_row(pinned_repo, 1).summary_attempt_count == 0
    assert _core_row(pinned_repo, 1).summary_attempt_job_id == job_b2.job_id
    job_a_after = review_store.get_review_job(job_a.job_id)
    assert job_a_after is not None and job_a_after.status == "failed"
    assert job_a_after.error_text == "superseded_stale_queued"
    pending = review_store.list_review_jobs(
        owner_team_id=TEAM, owner_named_agent_type="MemReviewAgent", pending_only=True
    )
    assert [j.review_job_id for j in pending] == [job_b2.job_id]
    assert "event=memory_review_job_superseded" in caplog.text
    assert "event=fact_summary_requeue" in caplog.text
    assert "reason=prior_job_stale_queued" in caplog.text


def test_fact_summary_completed_summarized_and_declined_and_requeues_after_text_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    use_signed_contexts(monkeypatch)
    review_store, pinned_repo, db_path = _stores(tmp_path)
    fact1 = _add_user(pinned_repo, PERSON_A, _long_fact("summarize-me"))
    fact2 = _add_user(pinned_repo, PERSON_A, _long_fact("decline-me"))

    job_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert job_ref is not None
    assert [f["memory_id"] for f in job_ref.payload["facts"]] == [fact1.memory_id, fact2.memory_id]

    reviewer = _reviewer_agent(
        review_store=review_store,
        pinned_repo=pinned_repo,
        db_path=db_path,
        person_id=PERSON_A,
    )
    set_agent_ref(reviewer)
    try:
        sum_raw = memory(
            action="summarize",
            bank=USERMEM_BANK,
            memory_id=fact1.memory_id,
            record_digest=job_ref.payload["facts"][0]["record_digest"],
            summary_text="Run staging east-2 preflight Tuesday 14:00 UTC with 3 replicas and 7-day rollback snapshots.",
        )
        assert json.loads(sum_raw)["ok"] is True

        with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory"):
            res_raw = resolve_memory_review_job(review_job_id=job_ref.job_id, status="completed")
        assert json.loads(res_raw)["status"] == "completed"
    finally:
        set_agent_ref(None)

    assert "event=fact_summary_declined" in caplog.text
    assert f"memory_ids=[{fact2.memory_id}]" in caplog.text

    # Neither summarized fact1 nor declined fact2 is queued again.
    assert (
        enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="task_after_done"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
        is None
    )

    # Tag-only edit on declined fact2 keeps it declined.
    cur2 = _user_row(pinned_repo, PERSON_A, fact2.memory_id)
    pinned_repo.replace_usermem(
        canonical_user_id=PERSON_A,
        memory_id=fact2.memory_id,
        tags=["ops"],
        expected_record_digest=public_pinned_memory_fact(cur2)["record_digest"],
        writer=SYSTEM_MEMORY_WRITER,
    )
    assert (
        enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="task_after_tag_edit"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
        is None
    )

    # Changing fact2's text clears declined/attempts and queues fact2 fresh.
    cur2 = _user_row(pinned_repo, PERSON_A, fact2.memory_id)
    pinned_repo.replace_usermem(
        canonical_user_id=PERSON_A,
        memory_id=fact2.memory_id,
        fact_text=_long_fact("decline-me-v2"),
        expected_record_digest=public_pinned_memory_fact(cur2)["record_digest"],
        writer=SYSTEM_MEMORY_WRITER,
    )
    requeued = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_after_text_edit"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert requeued is not None
    assert [f["memory_id"] for f in requeued.payload["facts"]] == [fact2.memory_id]

    # Resolving a job as skipped also marks its unsummarized facts declined (final for v2).
    caplog.clear()
    set_agent_ref(reviewer)
    try:
        with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory"):
            skipped_raw = resolve_memory_review_job(
                review_job_id=requeued.job_id,
                status="skipped",
                error_text="cannot summarize safely",
            )
    finally:
        set_agent_ref(None)
    assert json.loads(skipped_raw)["status"] == "skipped"
    assert "event=fact_summary_declined" in caplog.text
    assert "status=skipped" in caplog.text
    assert (
        enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="task_after_skipped"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
        is None
    )


def test_fact_summary_failed_job_retries_up_to_cap_then_stops_without_spam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    use_signed_contexts(monkeypatch)
    review_store, pinned_repo, db_path = _stores(tmp_path)
    _add_user(pinned_repo, PERSON_A, _long_fact("flaky-provider"))
    reviewer = _reviewer_agent(
        review_store=review_store,
        pinned_repo=pinned_repo,
        db_path=db_path,
        person_id=PERSON_A,
    )

    for attempt in range(1, MAX_FACT_SUMMARY_ATTEMPTS + 1):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            job_ref = enqueue_fact_summary_review_job(
                memory_review_store=review_store,
                pinned_memory_repository=pinned_repo,
                team_id=TEAM,
                named_agent_type="TeamArchitect",
                agent_id="lead_1",
                is_team_lead=True,
                task=_turn_task(task_id=f"task_attempt_{attempt}"),
                msg_meta=_turn_meta(),
                canonical_user_id=PERSON_A,
                task_status="completed",
                memory_config={},
                bank=USERMEM_BANK,
                now_utc=BASE_NOW.isoformat(),
            )
            assert job_ref is not None
            if attempt > 1:
                assert "event=fact_summary_requeue" in caplog.text
                assert "reason=prior_attempt_failed" in caplog.text
            set_agent_ref(reviewer)
            try:
                res = json.loads(
                    resolve_memory_review_job(
                        review_job_id=job_ref.job_id,
                        status="failed",
                        error_text="provider timeout",
                    )
                )
            finally:
                set_agent_ref(None)
            assert res["status"] == "failed"
            assert "event=fact_summary_job_failed" in caplog.text
            if attempt < MAX_FACT_SUMMARY_ATTEMPTS:
                assert "event=fact_summary_retry_cap_reached" not in caplog.text
            else:
                assert "event=fact_summary_retry_cap_reached" in caplog.text

    # Subsequent turns do not queue a 4th attempt and emit no further warnings.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fourth = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="task_attempt_4"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
    assert fourth is None
    assert caplog.records == []


def test_fact_summary_expired_deleted_and_claim_expired_jobs_retry_up_to_cap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    review_store, pinned_repo, db_path = _stores(tmp_path)
    _add_core(pinned_repo, _long_fact("lost-jobs"))

    # Attempt 1: claimed and claim expires without resolve; Person B picks up on expired claim.
    j1 = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t1"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=COREMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert j1 is not None
    review_store.claim_review_job(
        j1.job_id,
        owner_team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="memreview_1",
    )
    expired_claim = (BASE_NOW - timedelta(minutes=10)).isoformat()
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at = ? WHERE review_job_id = ?",
            (expired_claim, j1.job_id),
        )
        conn.commit()

    # Attempt 2: Person B picks up coremem fact after Person A's claim expired; then Person B's job is deleted.
    with caplog.at_level(logging.WARNING, logger="custom_agents.memory_review_runtime"):
        j2 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="t2"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_B,
            task_status="completed",
            memory_config={},
            bank=COREMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
    assert j2 is not None
    assert "reason=prior_job_claim_expired" in caplog.text
    with connect_sqlite(db_path) as conn:
        conn.execute("DELETE FROM memory_review_jobs WHERE review_job_id = ?", (j2.job_id,))
        conn.commit()

    # Attempt 3: re-queued after deleted job; then marked expired/archived.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.memory_review_runtime"):
        j3 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="t3"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_B,
            task_status="completed",
            memory_config={},
            bank=COREMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
    assert j3 is not None
    assert "reason=prior_job_missing" in caplog.text
    with connect_sqlite(db_path) as conn:
        conn.execute("UPDATE memory_review_jobs SET status = 'expired' WHERE review_job_id = ?", (j3.job_id,))
        conn.commit()

    # Scan after 3rd attempt expired logs cap-reached ONCE and queues nothing.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.memory_review_runtime"):
        j4 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="t4"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_B,
            task_status="completed",
            memory_config={},
            bank=COREMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
    assert j4 is None
    assert "event=fact_summary_retry_cap_reached" in caplog.text
    assert "reason=prior_job_expired" in caplog.text

    # Next turn stays silent and does not re-queue.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.memory_review_runtime"):
        j5 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="t5"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=COREMEM_BANK,
            now_utc=BASE_NOW.isoformat(),
        )
    assert j5 is None
    assert caplog.records == []


def test_memory_plugin_manager_lead_enqueues_and_dispatches_worker_does_not(tmp_path: Path) -> None:
    review_store, pinned_repo, _ = _stores(tmp_path)
    _add_core(pinned_repo, _long_fact("mgr-core"))
    _add_user(pinned_repo, PERSON_A, _long_fact("mgr-user"))

    request = SimpleNamespace(
        task_info=SimpleNamespace(task=_turn_task(), meta=_turn_meta()),
        task_status="completed",
    )

    worker_dispatched: list[object] = []
    worker_manager = MemoryPluginManager(
        agent_id="worker_1",
        team_id=TEAM,
        named_agent_type="WebResearchAgent",
        verified_person_of=lambda _meta: PERSON_A,
        is_team_lead=False,
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        review_job_sink=worker_dispatched.append,
    )
    assert worker_manager.enqueue_review_jobs(request) == []
    assert worker_dispatched == []

    lead_dispatched: list[object] = []
    lead_manager = MemoryPluginManager(
        agent_id="lead_1",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        verified_person_of=lambda _meta: PERSON_A,
        is_team_lead=True,
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        review_job_sink=lead_dispatched.append,
    )
    queued = lead_manager.enqueue_review_jobs(request)
    assert len(queued) == 2
    assert {job.payload["bank"] for job in queued} == {COREMEM_BANK, USERMEM_BANK}
    assert all(job.plugin_id == FACT_SUMMARY_REVIEW_PLUGIN_ID for job in queued)
    assert len(lead_dispatched) == 2


def test_dispatch_and_scheduled_pickup_for_fact_summary_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    review_store, pinned_repo, _ = _stores(tmp_path)
    _add_user(pinned_repo, PERSON_A, _long_fact("dispatch-a"))
    _add_user(pinned_repo, PERSON_B, _long_fact("dispatch-b"))
    job_a = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_a"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    job_b = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_b"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_B,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert job_a is not None and job_b is not None

    # 1. Verify _publish_memory_review_task dispatches fact_summary with summary-only prompt and no real gateway_context.
    sent: list[dict[str, object]] = []
    signed_calls: list[dict[str, object]] = []

    def _fake_sign(_agent, meta, *, person_id: str, review_job_id: str):
        signed_calls.append(
            {
                "person_id": person_id,
                "review_job_id": review_job_id,
                "conversation_id": meta.conversation_id,
                "gateway_context": meta.gateway_context,
            }
        )
        return meta

    monkeypatch.setattr("custom_agents.strands_agent.sign_memory_review", _fake_sign)
    monkeypatch.setattr(
        "custom_agents.delegation_runtime._verify_delegation_target",
        AsyncMock(return_value=True),
    )

    dummy_lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={},
        memory_config={},
        _logger=logging.getLogger("test_dispatch"),
        team_comms=SimpleNamespace(
            send_message=AsyncMock(side_effect=lambda **kwargs: sent.append(kwargs))
        ),
    )
    dummy_lead._memory_review_task_ttl_seconds = (
        lambda: UniversalAgent._memory_review_task_ttl_seconds(dummy_lead)
    )
    dummy_lead._publish_memory_review_task = (
        lambda rj, pl, rk: UniversalAgent._publish_memory_review_task(dummy_lead, rj, pl, rk)
    )

    scheduled_coros: list[object] = []

    def _capture_owned_task(_agent, factory, *, name: str):
        scheduled_coros.append((name, factory()))

    monkeypatch.setattr("custom_agents.strands_agent.start_owned_task", _capture_owned_task)

    async def _dispatch_and_run() -> None:
        UniversalAgent._dispatch_memory_review_job(dummy_lead, job_a)
        assert len(scheduled_coros) == 1
        _name, coro = scheduled_coros[0]
        await coro

    asyncio.run(_dispatch_and_run())
    assert len(signed_calls) == 1
    assert signed_calls[0]["person_id"] == PERSON_A
    assert signed_calls[0]["gateway_context"].delivery_mode == MEMORY_REVIEW_DELIVERY_MODE
    assert signed_calls[0]["conversation_id"] is None
    assert len(sent) == 1
    envelope = sent[0]["message"]
    assert envelope.msg_meta.conversation_id is None
    assert envelope.msg_meta.followup_to_task_id is None
    assert envelope.msg_meta.gateway_context.delivery_mode == MEMORY_REVIEW_DELIVERY_MODE
    prompt = envelope.msg_content.problem_statement
    assert prompt == memory_review_task_problem_statement(dict(job_a.payload), memory_config={})
    assert prompt.startswith(MEMORY_REVIEW_PROMPT_PREFIX)
    assert "fact_summary" in prompt
    assert prompt.count("Keep names, numbers, dates, conditions, and preferences") == 1
    assert "resolve the job as failed" in prompt
    assert 'notify_user(target=' not in prompt

    # 2. Verify stale-conversation scheduled review picks up PERSON_A's pending fact_summary job only (not PERSON_B's).
    reviewer_for_schedule = SimpleNamespace(
        id="memreview_sched_1",
        team_id=TEAM,
        named_agent_type="MemReviewAgent",
        memory_config={},
        _memory_review_store=review_store,
        _conversation_store=None,
        _pinned_memory_repository=pinned_repo,
        _logger=logging.getLogger("test_schedule_pickup"),
    )
    scheduled_msg = ScheduledMessage(
        schedule_id="sched_stale_alpha",
        schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}_{PERSON_A}",
        management_class=ScheduleManagementClass.SYSTEM,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="stale review"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.TIMER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=PERSON_A),
        ),
    )
    prepared = prepare_memory_review_schedule(reviewer_for_schedule, "sched_stale_alpha", scheduled_msg)
    assert job_a.job_id in prepared.payload.problem_statement
    assert job_b.job_id not in prepared.payload.problem_statement


def test_dispatched_fact_summary_task_admitted_by_real_conversation_store_without_orphan_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    review_store, pinned_repo, db_path = _stores(tmp_path)
    conversation_store = ConversationStore(
        db_path=db_path,
        artifacts_dir=tmp_path / "conv_artifacts",
        logger=logging.getLogger("test_real_conv"),
    )
    _add_user(pinned_repo, PERSON_A, _long_fact("end-to-end-dispatch"))

    # 1. Record a real TeamArchitect turn in conv_real_1 owned by PERSON_A.
    lead_task = _turn_task(task_id="task_chat_1")
    lead_meta = _turn_meta(conversation_id="conv_real_1")
    lead_meta = ensure_task_conversation_context(
        conversation_store=conversation_store,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        task_request=lead_task,
        msg_header=MessageHeader(from_agent_id="gateway_1", to_routing_path=f"{TEAM}_TeamArchitect"),
        msg_meta=lead_meta,
        owner_person_id=PERSON_A,
    )
    assert lead_meta.conversation_id == "conv_real_1"

    # 2. Enqueue via trusted code with the real conversation store and dispatch to MemReviewAgent.
    job_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        conversation_store=conversation_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=lead_task,
        msg_meta=lead_meta,
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert job_ref is not None
    expected_queue_key = fact_summary_conversation_id(
        team_id=TEAM, bank=USERMEM_BANK, canonical_user_id=PERSON_A
    )
    stored_job = review_store.get_review_job(job_ref.job_id)
    assert stored_job is not None
    assert stored_job.conversation_id == expected_queue_key
    assert "conv_real_1" not in json.dumps(stored_job.source_payload)
    assert job_ref.dispatch_conversation_id is None
    assert job_ref.dispatch_followup_to_task_id is None

    sent: list[dict[str, object]] = []
    monkeypatch.setattr(
        "custom_agents.strands_agent.sign_memory_review",
        lambda _agent, meta, *, person_id, review_job_id: meta,
    )
    monkeypatch.setattr(
        "custom_agents.delegation_runtime._verify_delegation_target",
        AsyncMock(return_value=True),
    )
    dummy_lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={},
        memory_config={},
        _logger=logging.getLogger("test_real_dispatch"),
        team_comms=SimpleNamespace(
            send_message=AsyncMock(side_effect=lambda **kwargs: sent.append(kwargs))
        ),
    )
    dummy_lead._memory_review_task_ttl_seconds = (
        lambda: UniversalAgent._memory_review_task_ttl_seconds(dummy_lead)
    )
    asyncio.run(
        UniversalAgent._publish_memory_review_task(
            dummy_lead, job_ref, dict(job_ref.payload), f"{TEAM}_MemReviewAgent"
        )
    )
    assert len(sent) == 1
    envelope = sent[0]["message"]
    # Fact-summary work runs OUTSIDE the person's conversation (F2).
    assert envelope.msg_meta.conversation_id is None
    assert envelope.msg_meta.followup_to_task_id is None
    assert envelope.msg_meta.gateway_context.delivery_mode == MEMORY_REVIEW_DELIVERY_MODE
    assert envelope.msg_content.problem_statement.startswith(MEMORY_REVIEW_PROMPT_PREFIX)
    assert envelope.msg_content.problem_statement.count(fact_summary_instructions()[:40]) == 1

    # 3. Run the real receiving step for MemReviewAgent with the real ConversationStore.
    admitted_meta = ensure_task_conversation_context(
        conversation_store=conversation_store,
        team_id=TEAM,
        owner_agent_id="memreview_worker_1",
        owner_agent_name="MemReviewAgent",
        owner_named_agent_type="MemReviewAgent",
        task_request=envelope.msg_content,
        msg_header=envelope.msg_header,
        msg_meta=envelope.msg_meta,
        owner_person_id=PERSON_A,
    )
    assert admitted_meta.conversation_id is not None
    assert admitted_meta.conversation_id != "conv_real_1"
    assert admitted_meta.conversation_id != expected_queue_key
    assert admitted_meta.followup_to_task_id is None

    review_turn = conversation_store.get_turn_by_task_id(envelope.msg_content.task_id)
    assert review_turn is not None
    assert review_turn["conversation_id"] == admitted_meta.conversation_id
    assert review_turn["delivery_mode"] == MEMORY_REVIEW_DELIVERY_MODE
    assert review_turn["delivery_state"] == DELIVERY_STATE_NOT_APPLICABLE
    assert review_turn["memory_review_status"] == TURN_MEMORY_REVIEW_IGNORED

    # The person's real thread is completely untouched (still 1 turn, latest_task_id == task_chat_1).
    person_thread = conversation_store.get_thread("conv_real_1")
    assert person_thread is not None and person_thread["latest_task_id"] == "task_chat_1"
    assert len(conversation_store.get_conversation_turns(conversation_id="conv_real_1", start_turn=1, limit=20)) == 1
    assert conversation_store.get_thread(expected_queue_key) is None

    # 4. Completing the review turn and running quiet-run retention removes the ephemeral thread cleanly (F2).
    conversation_store.update_turn_completion(
        task_id=envelope.msg_content.task_id,
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Done.",
    )
    old_ts = (BASE_NOW - timedelta(days=30)).isoformat()
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE conversation_task_links SET updated_at = ?, created_at = ? WHERE task_id = ?",
            (old_ts, old_ts, envelope.msg_content.task_id),
        )
        conn.commit()
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    quiet_rule = next(r for r in RETENTION_RULES if r.rule_id == "quiet_scheduled_runs")
    outcome = _prune_quiet_scheduled_runs(
        settings,
        RetentionRuleContext(
            rule=quiet_rule,
            retention_days=7,
            cutoff=BASE_NOW - timedelta(days=7),
            now=BASE_NOW,
            dry_run=False,
            batch_size=100,
            deadline_monotonic=1e18,
        ),
    )
    assert outcome.rows == 1
    assert conversation_store.get_thread(admitted_meta.conversation_id) is None
    assert conversation_store.get_thread("conv_real_1") is not None


def test_trimmed_fact_summary_entry_binds_summarize_to_exact_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_signed_contexts(monkeypatch)
    review_store, pinned_repo, db_path = _stores(tmp_path)
    fact_a = _add_user(pinned_repo, PERSON_A, _long_fact("trim-summarize"))
    fact_b = _add_user(pinned_repo, PERSON_A, _long_fact("trim-decline"))

    job_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_trim_1"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert job_ref is not None
    entries = {entry["memory_id"]: entry for entry in job_ref.payload["facts"]}
    assert set(entries.keys()) == {fact_a.memory_id, fact_b.memory_id}
    for entry in entries.values():
        assert set(entry.keys()) == {"memory_id", "record_digest", "fact_text"}

    reviewer = _reviewer_agent(
        review_store=review_store,
        pinned_repo=pinned_repo,
        db_path=db_path,
        person_id=PERSON_A,
    )
    set_agent_ref(reviewer)
    try:
        saved = json.loads(
            memory(
                action="summarize",
                bank=USERMEM_BANK,
                memory_id=entries[fact_a.memory_id]["memory_id"],
                record_digest=entries[fact_a.memory_id]["record_digest"],
                summary_text="Run staging east-2 preflight on Tue 14:00 UTC; alert if >250ms for 5m.",
            )
        )
        assert saved["ok"] is True

        # Editing fact_b changes its digest so the trimmed entry's old digest is rejected.
        pinned_repo.replace_usermem(
            canonical_user_id=PERSON_A,
            memory_id=fact_b.memory_id,
            fact_text=_long_fact("trim-decline-edited"),
            expected_record_digest=entries[fact_b.memory_id]["record_digest"],
            writer=SYSTEM_MEMORY_WRITER,
        )
        stale_raw = memory(
            action="summarize",
            bank=USERMEM_BANK,
            memory_id=entries[fact_b.memory_id]["memory_id"],
            record_digest=entries[fact_b.memory_id]["record_digest"],
            summary_text="Stale summary attempt.",
        )
        stale = (
            json.loads(stale_raw["content"][0]["text"])
            if isinstance(stale_raw, dict)
            else json.loads(stale_raw)
        )
        assert stale["ok"] is False
        assert stale["error_code"] == "changed_since_read"

        resolved = json.loads(resolve_memory_review_job(review_job_id=job_ref.job_id, status="completed"))
        assert resolved["status"] == "completed"
    finally:
        set_agent_ref(None)

    # fact_a is summarized; fact_b changed after queueing so its new version is eligible again.
    requeued = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="task_trim_2"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert requeued is not None
    assert [entry["memory_id"] for entry in requeued.payload["facts"]] == [fact_b.memory_id]


def test_memory_review_turns_are_hidden_from_rendered_context_and_preserve_base_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C22: conversation-review and fact-summary turns never appear in rendered thread context."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    conversation_store = ConversationStore(
        db_path=db_path,
        artifacts_dir=tmp_path / "conv_artifacts",
        logger=logging.getLogger("test_c22_render"),
    )
    for idx in range(10):
        _add_core(pinned_repo, _long_fact(f"team-{idx}"))
        _add_user(pinned_repo, PERSON_A, _long_fact(f"personal-{idx}"))

    # 1. Record and complete one person turn and measure the baseline rendered context.
    lead_task = Task(
        task_id="task_person_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Hi, what is on my schedule today?",
    )
    lead_meta = _turn_meta(conversation_id="conv_c22")
    lead_meta = ensure_task_conversation_context(
        conversation_store=conversation_store,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        task_request=lead_task,
        msg_header=MessageHeader(from_agent_id="gateway_1", to_routing_path=f"{TEAM}_TeamArchitect"),
        msg_meta=lead_meta,
        owner_person_id=PERSON_A,
    )
    conversation_store.update_turn_completion(
        task_id="task_person_1",
        task_status="completed",
        final_answer_text="You have a design review at 14:00 UTC.",
        turn_summary_text="Answered schedule question.",
    )

    renderer = BudgetedThreadContextRenderer()
    base_rendered = renderer.render(
        store=conversation_store,
        conversation_id="conv_c22",
        available_tokens=20_000,
    )
    assert base_rendered.visible_turn_count == 1
    assert "Hi, what is on my schedule today?" in base_rendered.text
    # Fenced earlier-turn markers (Phase 4 Step 2) add ~21 chars around the two short turns.
    assert len(base_rendered.text) < 320

    # 2. Queue and dispatch both 10-fact summary jobs (coremem + usermem) and admit them,
    #    plus admit a conversation-review turn and a prefix-only review turn on the same thread.
    sent: list[dict[str, object]] = []
    monkeypatch.setattr(
        "custom_agents.strands_agent.sign_memory_review",
        lambda _agent, meta, *, person_id, review_job_id: meta,
    )
    monkeypatch.setattr(
        "custom_agents.delegation_runtime._verify_delegation_target",
        AsyncMock(return_value=True),
    )
    dummy_lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={},
        memory_config={},
        _logger=logging.getLogger("test_c22_dispatch"),
        team_comms=SimpleNamespace(
            send_message=AsyncMock(side_effect=lambda **kwargs: sent.append(kwargs))
        ),
    )
    dummy_lead._memory_review_task_ttl_seconds = (
        lambda: UniversalAgent._memory_review_task_ttl_seconds(dummy_lead)
    )

    for bank in (COREMEM_BANK, USERMEM_BANK):
        job_ref = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            conversation_store=conversation_store,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=lead_task,
            msg_meta=lead_meta,
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=bank,
            now_utc=BASE_NOW.isoformat(),
        )
        assert job_ref is not None
        # Trimmed job payload carries only memory_id, record_digest, fact_text per fact.
        assert all(set(item.keys()) == {"memory_id", "record_digest", "fact_text"} for item in job_ref.payload["facts"])
        asyncio.run(
            UniversalAgent._publish_memory_review_task(
                dummy_lead, job_ref, dict(job_ref.payload), f"{TEAM}_MemReviewAgent"
            )
        )
    assert len(sent) == 2

    for idx, sent_item in enumerate(sent, start=1):
        envelope = sent_item["message"]
        # Trimmed 10-fact task is roughly half the previous ~13KB size.
        assert len(envelope.msg_content.problem_statement) < 9_000
        ensure_task_conversation_context(
            conversation_store=conversation_store,
            team_id=TEAM,
            owner_agent_id=f"memreview_{idx}",
            owner_agent_name=MEMORY_REVIEW_AGENT_TYPE,
            owner_named_agent_type=MEMORY_REVIEW_AGENT_TYPE,
            task_request=envelope.msg_content,
            msg_header=envelope.msg_header,
            msg_meta=envelope.msg_meta,
            owner_person_id=PERSON_A,
        )

    # Also admit a conversation-window review turn (owner MemReviewAgent) and a delivery_mode-only review turn,
    # plus verify a user message starting with MEMORY_REVIEW_PROMPT_PREFIX is NOT hidden (F13).
    conversation_store.append_turn(
        conversation_id="conv_c22",
        task_id="task_conv_review_1",
        followup_to_task_id="task_person_1",
        owner_agent_id="memreview_conv",
        owner_named_agent_type=MEMORY_REVIEW_AGENT_TYPE,
        requester_name="TeamArchitect",
        requester_id="lead_1",
        correlation_id="corr_conv_rev",
        problem_text=f"{MEMORY_REVIEW_PROMPT_PREFIX} conversation_window job JSON payload.",
        requester_type="agent_req",
        owner_canonical_user_id=PERSON_A,
        task_status="completed",
    )
    conversation_store.append_turn(
        conversation_id="conv_c22",
        task_id="task_mode_only_review",
        followup_to_task_id="task_person_1",
        owner_agent_id="unknown_agent",
        owner_named_agent_type=None,
        requester_name="TeamArchitect",
        requester_id="lead_1",
        correlation_id="corr_mode_rev",
        problem_text="Background review without owner_named_agent_type.",
        requester_type="timer_req",
        delivery_mode=MEMORY_REVIEW_DELIVERY_MODE,
        owner_canonical_user_id=PERSON_A,
        task_status="completed",
    )

    # 3. Render next-request thread context: only the person's turn appears, at the exact base size.
    after_rendered = renderer.render(
        store=conversation_store,
        conversation_id="conv_c22",
        available_tokens=20_000,
    )
    assert after_rendered.visible_turn_count == 1
    assert after_rendered.text == base_rendered.text
    assert len(after_rendered.text) == len(base_rendered.text)
    assert MEMORY_REVIEW_PROMPT_PREFIX not in after_rendered.text
    assert "fact_summary" not in after_rendered.text
    assert "conversation_window" not in after_rendered.text

    # 4. Fallback store (no SQL filtering) still hides both trusted review forms via _is_model_visible_turn.
    raw_turns = conversation_store.get_conversation_turns(conversation_id="conv_c22", start_turn=1, limit=20)
    assert len(raw_turns) == 3

    class _FallbackStore:
        def get_conversation_turns(self, *, conversation_id: str, start_turn: int = 1, limit: int = 10):
            return raw_turns

    fallback_rendered = renderer.render(
        store=_FallbackStore(),
        conversation_id="conv_c22",
        available_tokens=20_000,
    )
    assert fallback_rendered.visible_turn_count == 1
    assert fallback_rendered.text == base_rendered.text

    # 5. A real person's message that happens to begin with MEMORY_REVIEW_PROMPT_PREFIX stays visible (F13).
    conversation_store.append_turn(
        conversation_id="conv_c22",
        task_id="task_person_prefix_phrase",
        followup_to_task_id="task_person_1",
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alpha",
        requester_id="req_alpha",
        correlation_id="corr_person_prefix",
        problem_text=f"{MEMORY_REVIEW_PROMPT_PREFIX} Can you explain what that phrase means?",
        requester_type="user_req",
        delivery_mode="interactive",
        owner_canonical_user_id=PERSON_A,
        task_status="completed",
    )
    rendered_with_person_phrase = renderer.render(
        store=conversation_store,
        conversation_id="conv_c22",
        available_tokens=20_000,
    )
    assert rendered_with_person_phrase.visible_turn_count == 2
    assert "Can you explain what that phrase means?" in rendered_with_person_phrase.text


def test_memory_review_turns_are_excluded_from_compaction_epochs_and_history_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compactors, epochs, focused conversations, and history tools hide review turns; MemReview window stays intact."""
    use_signed_contexts(monkeypatch)
    _, _, db_path = _stores(tmp_path)
    store = ConversationStore(
        db_path=db_path,
        artifacts_dir=tmp_path / "conv_artifacts_all",
        logger=logging.getLogger("test_c22_all_paths"),
    )
    conv_id = "conv_c22_paths"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id=TEAM,
        owner_canonical_user_id=PERSON_A,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alpha",
        requester_id="req_alpha",
        root_task_id="user_turn_1",
        subject_preview="Quarterly rollout",
    )

    # Interleave 5 real user turns with 6 memory review turns (both owner and prefix forms).
    for idx in range(1, 6):
        store.append_turn(
            conversation_id=conv_id,
            task_id=f"user_turn_{idx}",
            followup_to_task_id=None if idx == 1 else f"user_turn_{idx - 1}",
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name="Alpha",
            requester_id="req_alpha",
            correlation_id=f"corr_u_{idx}",
            problem_text=f"User question {idx} about quarterly rollout.",
            requester_type="user_req",
            owner_canonical_user_id=PERSON_A,
            task_status="completed",
        )
        store.update_turn_completion(
            task_id=f"user_turn_{idx}",
            task_status="completed",
            final_answer_text=f"Assistant answer {idx}.",
            turn_summary_text=f"Answered question {idx}.",
        )
        store.append_turn(
            conversation_id=conv_id,
            task_id=f"review_turn_{idx}",
            followup_to_task_id=f"user_turn_{idx}",
            owner_agent_id="memreview_1",
            owner_named_agent_type=MEMORY_REVIEW_AGENT_TYPE if idx % 2 == 1 else None,
            requester_name="TeamArchitect",
            requester_id="lead_1",
            correlation_id=f"corr_r_{idx}",
            problem_text=(
                f"{MEMORY_REVIEW_PROMPT_PREFIX} Secret review payload {idx} "
                + ("x" * 2000)
            ),
            requester_type="agent_req",
            delivery_mode=None if idx % 2 == 1 else MEMORY_REVIEW_DELIVERY_MODE,
            owner_canonical_user_id=PERSON_A,
            task_status="completed",
        )
        store.update_turn_completion(
            task_id=f"review_turn_{idx}",
            task_status="completed",
            final_answer_text=f"Resolved review job {idx}.",
            turn_summary_text=f"Resolved review job {idx}.",
        )

    assert is_memory_review_turn(owner_named_agent_type=MEMORY_REVIEW_AGENT_TYPE, delivery_mode=None)
    assert is_memory_review_turn(owner_named_agent_type=None, delivery_mode=MEMORY_REVIEW_DELIVERY_MODE)
    assert not is_memory_review_turn(owner_named_agent_type="TeamArchitect", delivery_mode="interactive")
    assert not is_memory_review_turn(
        {"owner_named_agent_type": "TeamArchitect", "delivery_mode": "interactive", "problem_text": f"{MEMORY_REVIEW_PROMPT_PREFIX} user text"}
    )

    # 1. SQL LIMIT on get_recent_turns excludes review turns before limiting, so real turns are never crowded out.
    recent_four = store.get_recent_turns(conv_id, limit=4, include_pending_delivery=False)
    assert [t["task_id"] for t in recent_four] == [
        "user_turn_2",
        "user_turn_3",
        "user_turn_4",
        "user_turn_5",
    ]

    # 2. ThreadContextRenderer keeps all 4 recent real turns in full (none displaced by review turns).
    rendered = BudgetedThreadContextRenderer(
        config=BudgetedThreadContextRendererConfig(recent_full_turns=4, max_turns_to_load=4)
    ).render(store=store, conversation_id=conv_id, available_tokens=20_000)
    assert rendered.metadata["selected_task_ids"] == [
        "user_turn_2",
        "user_turn_3",
        "user_turn_4",
        "user_turn_5",
    ]
    assert "Secret review payload" not in rendered.text

    # 3. NoOpConversationCompactor excludes review turns.
    noop_result = NoOpConversationCompactor(ConversationCompactionConfig()).compact_if_needed(
        store=store, conversation_id=conv_id
    )
    assert "Secret review payload" not in noop_result.prompt_context
    assert "User question 5" in noop_result.prompt_context

    # 4. HeuristicSlidingWindowCompactor & context epochs exclude review turns.
    compactor = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            min_recent_turns=2,
            max_recent_turns=3,
        )
    )
    compaction = compactor.compact_if_needed(store=store, conversation_id=conv_id)
    assert compaction.compacted is True
    assert "Secret review payload" not in compaction.prompt_context
    thread_after = store.get_thread(conv_id)
    assert thread_after is not None
    assert "Secret review payload" not in str(thread_after.get("synopsis_markdown") or "")
    epoch = store.get_latest_context_epoch(conv_id)
    assert epoch is not None
    assert "Secret review payload" not in json.dumps(epoch)

    # 5. MemReviewAgent's own review window still gets all 5 real source turns accurately.
    window = store.get_memory_review_window(
        conversation_id=conv_id,
        max_unreviewed_turns=5,
        overlap_turns=0,
        allow_partial=True,
    )
    assert window is not None
    assert [t["task_id"] for t in window["turns"]] == [f"user_turn_{i}" for i in range(1, 6)]

    # 6. Conversation history & context tools all exclude review turns (including clean pagination).
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    task_mgr = SignedTaskManager(person_id=PERSON_A, team_id=TEAM, storage_settings=storage)
    task_mgr.operations_runtime = SimpleNamespace(run_sync=lambda fn, *args, **kwargs: fn(*args, **kwargs))
    lead_agent = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        named_agent_type="TeamArchitect",
        team_id=TEAM,
        task_manager=task_mgr,
        _conversation_store=store,
        _conversation_compactor=compactor,
        _logger=logging.getLogger("test_c22_tools"),
    )
    set_agent_ref(lead_agent)
    try:
        summary_payload = json.loads(get_conversation_summary(conversation_id=conv_id))
        assert summary_payload["turn_count"] == 5
        assert [t["task_id"] for t in summary_payload["turns"]] == [f"user_turn_{i}" for i in range(1, 6)]

        turns_payload = json.loads(get_conversation_turns(conversation_id=conv_id, start_turn=1, limit=3))
        assert turns_payload["returned"] == 3
        assert [t["task_id"] for t in turns_payload["turns"]] == ["user_turn_1", "user_turn_2", "user_turn_3"]

        # Context slice paginates cleanly across interleaved review turns in both summary and full modes.
        page_1 = json.loads(
            get_conversation_context_slice(conversation_id=conv_id, start_turn=1, limit=2, mode="summary")
        )
        assert [t["task_id"] for t in page_1["turns"]] == ["user_turn_1", "user_turn_2"]
        assert page_1["has_more"] is True
        assert page_1["next_start_turn"] is not None
        page_2 = json.loads(
            get_conversation_context_slice(
                conversation_id=conv_id,
                start_turn=page_1["next_start_turn"],
                limit=2,
                mode="full",
            )
        )
        assert [t["task_id"] for t in page_2["turns"]] == ["user_turn_3", "user_turn_4"]
        assert page_2["has_more"] is True
        page_3 = json.loads(
            get_conversation_context_slice(
                conversation_id=conv_id,
                start_turn=page_2["next_start_turn"],
                limit=2,
                mode="summary",
            )
        )
        assert [t["task_id"] for t in page_3["turns"]] == ["user_turn_5"]
        assert page_3["has_more"] is False

        # Focused conversation excludes review turns even if their turn_index is requested.
        focused = json.loads(
            create_focused_conversation(
                title="Rollout focus",
                summary="Focused rollout thread",
                source_conversation_id=conv_id,
                source_turn_indices_json="[1, 2, 3]",
            )
        )
        assert focused["status"] == "success"
        # Turn 2 is review_turn_1 and must be omitted; turns 1 and 3 are user_turn_1 and user_turn_2.
        assert focused["source_turn_indices"] == [1, 3]
        focused_epoch = store.get_context_epoch(focused["context_epoch_id"])
        assert focused_epoch is not None
        assert "Secret review payload" not in json.dumps(focused_epoch)

        # Manual compaction creates an epoch bounded by the last real user turn (turn_index 9), not review_turn_5 (10).
        manual = json.loads(compact_conversation_context(conversation_id=conv_id, reason="manual"))
        assert manual["manual_epoch"]["preserved_suffix_start_turn"] == 10
        assert manual["manual_epoch"]["rehydration_manifest"]["source_turn_range"] == [1, 9]
    finally:
        set_agent_ref(None)


def test_unresolved_fact_summary_and_conversation_window_jobs_fail_at_pickup_cap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1: Unresolved queued review jobs (both fact_summary and conversation_window) fail after 3 pickups."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    conv_store = ConversationStore(db_path=db_path, artifacts_dir=tmp_path / "conv_f1")

    fact = _add_user(pinned_repo, PERSON_A, _long_fact("pickup-loop"))
    fs_job = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t_fs_1"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert fs_job is not None

    conv_store.ensure_thread(
        conversation_id="conv_f1_win",
        team_id=TEAM,
        owner_canonical_user_id=PERSON_A,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alpha",
        requester_id="req_a",
        root_task_id="u_t1",
        subject_preview="F1 test",
    )
    conv_store.append_turn(
        conversation_id="conv_f1_win",
        task_id="u_t1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alpha",
        requester_id="req_a",
        correlation_id="c1",
        problem_text="Please remember that I prefer trains over planes.",
        requester_type=RequesterType.USER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id=PERSON_A,
    )
    cw_job = enqueue_conversation_window_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        task=_turn_task(task_id="u_t1", problem_statement="Please remember that I prefer trains over planes."),
        msg_meta=_turn_meta(conversation_id="conv_f1_win"),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        trigger="explicit_cue",
        allow_partial=True,
    )
    assert cw_job is not None

    sched = ScheduledMessage(
        schedule_id="sched_stale_f1",
        schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}{PERSON_A}",
        management_class=ScheduleManagementClass.SYSTEM,
        payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="Review"),
        payload_header=MessageHeader(from_agent_id="mem_1", to_routing_path="mem_1"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=PERSON_A)),
        interval_ms=3_600_000,
    )
    fake_mem = SimpleNamespace(
        id="mem_1",
        team_id=TEAM,
        named_agent_type="MemReviewAgent",
        memory_config={},
        _memory_review_store=review_store,
        _conversation_store=conv_store,
        _pinned_memory_repository=pinned_repo,
        _logger=logging.getLogger("test_f1_pickup"),
    )

    fs_picked: list[bool] = []
    cw_picked: list[bool] = []
    with caplog.at_level(logging.WARNING, logger="test_f1_pickup"):
        for _tick in range(1, MAX_MEMORY_REVIEW_JOB_PICKUPS + 3):
            prepared = prepare_memory_review_schedule(fake_mem, sched.schedule_id, sched)
            fs_picked.append(fs_job.job_id in prepared.payload.problem_statement)
            cw_picked.append(cw_job.job_id in prepared.payload.problem_statement)

    assert fs_picked == [True, True, True, False, False]
    assert cw_picked == [True, True, True, False, False]
    assert review_store.get_review_job(fs_job.job_id).status == "failed"
    assert review_store.get_review_job(cw_job.job_id).status == "failed"
    assert _user_row(pinned_repo, PERSON_A, fact.memory_id).summary_attempt_count == 1
    assert _user_row(pinned_repo, PERSON_A, fact.memory_id).summary_attempt_job_id is None
    assert conv_store.get_turn_by_task_id("u_t1")["memory_review_status"] == TURN_MEMORY_REVIEW_FAILED
    assert "event=memory_review_job_pickup_cap_reached" in caplog.text


def test_same_person_stale_queued_expired_claim_and_no_premature_cap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F4: Same-person usermem supersedes stale-queued and expired-claimed jobs without premature cap."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    f1 = _add_user(pinned_repo, PERSON_A, _long_fact("same-person-u1"))

    j1 = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t1"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert j1 is not None
    assert _user_row(pinned_repo, PERSON_A, f1.memory_id).summary_attempt_count == 0

    # 1a. Stale queued (> 2h) on same person with a new fact f2 supersedes j1 cleanly with 0 failures counted.
    stale_now = BASE_NOW + timedelta(seconds=FACT_SUMMARY_QUEUED_STALE_SECONDS + 600)
    f2 = _add_user(pinned_repo, PERSON_A, _long_fact("same-person-u2"))
    with caplog.at_level(logging.WARNING):
        j2 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="t2"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=stale_now.isoformat(),
        )
    assert j2 is not None
    assert review_store.get_review_job(j1.job_id).status == "failed"
    assert [f["memory_id"] for f in j2.payload["facts"]] == [f1.memory_id, f2.memory_id]
    assert _user_row(pinned_repo, PERSON_A, f1.memory_id).summary_attempt_count == 0
    assert _user_row(pinned_repo, PERSON_A, f2.memory_id).summary_attempt_count == 0
    assert "event=memory_review_job_superseded" in caplog.text

    # 1b. Claim j2 and let the claim expire -> same person supersedes j2 and counts 1 ended failure.
    review_store.claim_review_job(
        j2.job_id,
        owner_team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="mem_1",
    )
    expired_at = (stale_now - timedelta(minutes=5)).isoformat()
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at = ? WHERE review_job_id = ?",
            (expired_at, j2.job_id),
        )
        conn.commit()
    j3 = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t3"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=stale_now.isoformat(),
    )
    assert j3 is not None
    assert review_store.get_review_job(j2.job_id).status == "failed"
    assert review_store.get_review_job(j2.job_id).error_text == "superseded_expired_claim"
    assert _user_row(pinned_repo, PERSON_A, f1.memory_id).summary_attempt_count == 1

    # 2. Fail j3 (count becomes 2), then enqueue j4 and let j4 sit stale-queued (> 2h):
    # j4 was never run (0 pickups), so superseding j4 MUST NOT prematurely hit cap=3!
    review_store.claim_review_job(
        j3.job_id,
        owner_team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="mem_1",
    )
    review_store.mark_review_job_failed(j3.job_id, claimer_agent_id="mem_1", error_text="transient")
    j4 = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t4"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=stale_now.isoformat(),
    )
    assert j4 is not None
    assert _user_row(pinned_repo, PERSON_A, f1.memory_id).summary_attempt_count == 2

    later_now = stale_now + timedelta(seconds=FACT_SUMMARY_QUEUED_STALE_SECONDS + 120)
    j5 = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t5"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=later_now.isoformat(),
    )
    assert j5 is not None
    assert review_store.get_review_job(j4.job_id).status == "failed"
    assert _user_row(pinned_repo, PERSON_A, f1.memory_id).summary_attempt_count == 2


def test_protocol1_bridge_dispatch_for_fact_summary_and_conversation_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2/F3: Protocol 1 bridge dispatches review jobs as fire-and-forget prunable background work."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    conv_store = ConversationStore(db_path=db_path, artifacts_dir=tmp_path / "p1_art")
    _add_user(pinned_repo, PERSON_A, _long_fact("p1-bridge"))

    lead_task = _turn_task(task_id="task_user_p1", problem_statement="Please remember that I prefer trains.")
    lead_meta = ensure_task_conversation_context(
        conversation_store=conv_store,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        task_request=lead_task,
        msg_header=MessageHeader(from_agent_id="gw_1", to_routing_path="lead_1"),
        msg_meta=_turn_meta(conversation_id="conv_p1_real"),
        owner_person_id=PERSON_A,
    )
    conv_store.update_turn_completion(
        task_id="task_user_p1",
        task_status="completed",
        final_answer_text="Noted.",
        turn_summary_text="Noted.",
    )

    fs_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=lead_task,
        msg_meta=lead_meta,
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    cw_ref = enqueue_conversation_window_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        task=lead_task,
        msg_meta=lead_meta,
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        trigger="explicit_cue",
        allow_partial=True,
    )
    assert fs_ref is not None and cw_ref is not None

    async def _fake_sign_p1(_agent, meta, *, person_id, review_job_id, root_task_id):
        signed = meta.model_copy(deep=True)
        token = AuthorityTokenRecord(
            token_id="01928f3a-7b2c-7000-8000-000000000010",
            issuer=AuthorityTokenIssuerRecord(
                installation="inst_1",
                runtime="sched_host",
                membership_epoch=1,
                key_id="key_1",
            ),
            audience=AuthorityTokenAudienceRecord(installation="inst_1", team=TEAM),
            bound_to=AuthorityTokenBoundToRootTaskRecord(
                type="root_task",
                id=root_task_id,
                request_id="schedule_run_p1",
            ),
            person="pref_a",
            schedule_id="sched_stale_a",
            issued_at="2026-12-03T12:00:00.000Z",
            expires_at="2026-12-03T16:00:00.000Z",
            algorithm="ed25519",
            signature="A" * 86,
        )
        signed.gateway_context.canonical_user_id = person_id
        signed.gateway_context.scheduled_job_id = "sched_stale_a"
        signed.gateway_context.task_context = token
        return signed

    monkeypatch.setattr("custom_agents.scheduled_run_contexts.sign_memory_review_for_protocol1", _fake_sign_p1)

    captured_bridge_calls: list[dict[str, object]] = []

    async def _fake_send_delegated(**kwargs):
        captured_bridge_calls.append(kwargs)
        body = build_delegated_task_request_body(
            task_id=kwargs["task"].task_id,
            target_kind=kwargs["target_kind"],
            target_id=kwargs["target_id"],
            instructions=kwargs["task"].problem_statement,
            root_task_id=kwargs["root_task_id"],
            origin=kwargs["origin"],
            reply_target=kwargs["reply_target"],
            reply_id=kwargs["reply_id"],
            parent_task_id=kwargs["parent_task_id"],
            conversation_id=kwargs["conversation_id"],
            follows_task_id=kwargs.get("follows_task_id"),
            objective_id=kwargs["objective_id"],
            delivery_ref=kwargs["delivery_ref"],
            delivery_mode=kwargs["delivery_mode"],
            time_zone=kwargs["time_zone"],
            reassignment=kwargs["reassignment_notice"],
        )
        TaskRequestBodyAdapter.validate_python(body)
        return body

    lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={"MemReviewAgent": f"{TEAM}_MemReviewAgent"},
        user_name_postfix="user",
        memory_config={},
        _logger=logging.getLogger("test_p1_bridge"),
        _protocol1_work_bridge=SimpleNamespace(send_delegated_task_request=_fake_send_delegated),
        _protocol1_host=None,
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=AssertionError("legacy send used"))),
        task_manager=None,
    )
    lead._memory_review_task_ttl_seconds = lambda: UniversalAgent._memory_review_task_ttl_seconds(lead)

    async def _run_both() -> None:
        await UniversalAgent._publish_memory_review_task(lead, fs_ref, dict(fs_ref.payload), f"{TEAM}_MemReviewAgent")
        await UniversalAgent._publish_memory_review_task(lead, cw_ref, dict(cw_ref.payload), f"{TEAM}_MemReviewAgent")

    asyncio.run(_run_both())
    assert len(captured_bridge_calls) == 2
    fs_call, cw_call = captured_bridge_calls

    # 1. Fact-summary runs outside person's conversation; conversation_window keeps conversation_id and follows_task_id.
    assert fs_call["conversation_id"] is None
    assert fs_call["follows_task_id"] is None
    assert fs_call["delivery_mode"] == MEMORY_REVIEW_DELIVERY_MODE
    assert cw_call["conversation_id"] == "conv_p1_real"
    assert cw_call["follows_task_id"] == "task_user_p1"
    assert cw_call["delivery_mode"] == MEMORY_REVIEW_DELIVERY_MODE

    # 2. Decode both on MemReviewAgent side and verify admission, no-reply suppression, and thread preservation.
    for idx, call_kw in enumerate((fs_call, cw_call), start=1):
        body = build_delegated_task_request_body(
            task_id=call_kw["task"].task_id,
            target_kind=call_kw["target_kind"],
            target_id=call_kw["target_id"],
            instructions=call_kw["task"].problem_statement,
            root_task_id=call_kw["root_task_id"],
            origin=call_kw["origin"],
            reply_target=call_kw["reply_target"],
            reply_id=call_kw["reply_id"],
            parent_task_id=call_kw["parent_task_id"],
            conversation_id=call_kw["conversation_id"],
            follows_task_id=call_kw.get("follows_task_id"),
            delivery_mode=call_kw["delivery_mode"],
        )
        from custom_messages.wire.frame import body_model as _wire_body_model

        verified = VerifiedFrame(
            frame=SimpleNamespace(
                kind="task.request",
                message_id=f"01928f3a-7b2c-7000-8000-00000000000{idx}",
                idempotency_key=f"task.request:p1_{idx}",
                issuer=SimpleNamespace(
                    installation="inst_1",
                    team=TEAM,
                    runtime="lead-host",
                    membership_epoch=1,
                    revocation_epoch=1,
                    key_id="k1",
                    agent="lead_1",
                ),
            ),
            raw={"body": body},
            body=_wire_body_model("task.request")[0].validate_python(body),
            replay_key=f"rk_{idx}",
            frame_digest=f"fd_{idx}",
            certificate=None,
            session=None,
            authority=None,
        )
        decoded = decode_task_request_envelope(verified, receiver_agent_id="memreview_1", from_pool=True)
        dec_meta = decoded.envelope.msg_meta
        assert dec_meta.requester_type == RequesterType.TIMER_REQUESTER
        assert dec_meta.is_response_requested is False
        assert dec_meta.gateway_context.delivery_mode == MEMORY_REVIEW_DELIVERY_MODE
        if idx == 1:
            assert dec_meta.conversation_id is None
            assert dec_meta.followup_to_task_id is None
        else:
            assert dec_meta.conversation_id == "conv_p1_real"
            assert dec_meta.followup_to_task_id == "task_user_p1"

        admitted_meta = ensure_task_conversation_context(
            conversation_store=conv_store,
            team_id=TEAM,
            owner_agent_id="memreview_1",
            owner_agent_name="MemReviewAgent",
            owner_named_agent_type="MemReviewAgent",
            task_request=decoded.envelope.msg_content,
            msg_header=decoded.envelope.msg_header,
            msg_meta=dec_meta,
            owner_person_id=PERSON_A,
        )
        turn = conv_store.get_turn_by_task_id(call_kw["task"].task_id)
        assert turn is not None
        assert turn["delivery_state"] == DELIVERY_STATE_NOT_APPLICABLE
        assert turn["delivery_mode"] == MEMORY_REVIEW_DELIVERY_MODE

        # Terminal response is suppressed so no parentless task.result goes back to TeamArchitect (F3).
        outgoing_response = Task(
            task_id=decoded.envelope.msg_content.task_id,
            task_type=MessageMetaType.RESPONSE,
            answer="Reviewed.",
        )
        assert _should_suppress_unrequested_agent_response(
            incoming_content=decoded.envelope.msg_content,
            incoming_meta=admitted_meta,
            outgoing_content=outgoing_response,
        ) is True

        # Completing the MemReviewAgent turn never compacts the person's conversation (F2).
        compactor_called: list[str] = []
        fake_compactor = SimpleNamespace(
            compact_if_needed=lambda **kw: compactor_called.append(kw["conversation_id"])
        )
        fake_tm = SimpleNamespace(summarize_task_history_markdown=lambda **_kw: "")
        _finalize_conversation_turn(
            conversation_store=conv_store,
            conversation_compactor=fake_compactor,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=fake_tm,
            task_info=SimpleNamespace(task=decoded.envelope.msg_content, meta=admitted_meta),
            task_status="completed",
            logger=logging.getLogger("test_p1_finalize"),
            agent_id="memreview_1",
            team_id=TEAM,
            named_agent_type="MemReviewAgent",
        )
        assert compactor_called == []

    # Person's thread record is completely unchanged by both review turns (F6).
    person_thread = conv_store.get_thread("conv_p1_real")
    assert person_thread is not None and person_thread["latest_task_id"] == "task_user_p1"
    assert conv_store.get_latest_task_link("conv_p1_real")["task_id"] == "task_user_p1"

    # Quiet-run retention prunes BOTH review turns and deletes the ephemeral fact_summary thread (F2/F3).
    old_ts = (BASE_NOW - timedelta(days=30)).isoformat()
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE conversation_task_links SET updated_at = ?, created_at = ? WHERE task_id IN (?, ?)",
            (old_ts, old_ts, fs_call["task"].task_id, cw_call["task"].task_id),
        )
        conn.commit()
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    quiet_rule = next(r for r in RETENTION_RULES if r.rule_id == "quiet_scheduled_runs")
    outcome = _prune_quiet_scheduled_runs(
        settings,
        RetentionRuleContext(
            rule=quiet_rule,
            retention_days=7,
            cutoff=BASE_NOW - timedelta(days=7),
            now=BASE_NOW,
            dry_run=False,
            batch_size=100,
            deadline_monotonic=1e18,
        ),
    )
    assert outcome.rows == 2
    with connect_sqlite(db_path) as conn:
        remaining_threads = [r[0] for r in conn.execute("SELECT conversation_id FROM conversation_threads").fetchall()]
    assert remaining_threads == ["conv_p1_real"]


def _postgres_dsn_or_skip() -> str:
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to run PostgreSQL review-turn hiding tests.")
    return dsn


@pytest.mark.parametrize(
    "backend",
    [
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
    ],
)
def test_review_turns_preserve_thread_record_overlap_window_and_user_prefix_on_both_backends(
    backend: str, tmp_path: Path
) -> None:
    """F6/F10/F13: Hidden review turns on SQLite and PostgreSQL never change thread metadata, overlap, or user text."""
    schema: str | None = None
    dsn: str | None = None
    if backend == "sqlite":
        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "conv_f6.db")}})
    else:
        from psycopg.conninfo import make_conninfo

        dsn = _postgres_dsn_or_skip()
        schema = "conv_hide_" + uuid4().hex
        with postgres_connection.connect_postgres(dsn) as conn:
            conn.execute(f"CREATE SCHEMA {schema}")
        settings = resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    try:
        store = ConversationStore(
            db_path=str(tmp_path / "conv_f6.db") if backend == "sqlite" else "",
            artifacts_dir=tmp_path / "art_f6",
            storage_settings=settings,
            logger=logging.getLogger("test_f6_backends"),
        )
        conv_id = "conv_f6_window"
        store.ensure_thread(
            conversation_id=conv_id,
            team_id=TEAM,
            owner_canonical_user_id=PERSON_A,
            owner_agent_id="lead_1",
            owner_agent_name="TeamArchitect",
            requester_name="Alpha",
            requester_id="u1",
            root_task_id="u_t1",
            subject_preview="F6 test",
        )
        for idx in range(1, 6):
            store.append_turn(
                conversation_id=conv_id,
                task_id=f"u_t{idx}",
                followup_to_task_id=None if idx == 1 else f"u_t{idx - 1}",
                owner_agent_id="lead_1",
                owner_named_agent_type="TeamArchitect",
                requester_name="Alpha",
                requester_id="u1",
                correlation_id=f"cu_{idx}",
                problem_text=(
                    f"{MEMORY_REVIEW_PROMPT_PREFIX} User literal phrase {idx}"
                    if idx == 3
                    else f"User turn {idx}"
                ),
                requester_type=RequesterType.USER_REQUESTER,
                delivery_mode="interactive",
                task_status="completed",
                owner_canonical_user_id=PERSON_A,
            )
            store.update_turn_completion(
                task_id=f"u_t{idx}",
                task_status="completed",
                final_answer_text=f"Answer {idx}",
                turn_summary_text=f"Summary {idx}",
            )
        store.mark_turns_memory_reviewed(
            conversation_id=conv_id,
            start_turn=1,
            end_turn=5,
            review_job_id="job_prev",
            reviewed_by_agent_id="mem_1",
        )
        thread_before = store.get_thread(conv_id)
        assert thread_before is not None and thread_before["latest_task_id"] == "u_t5"

        # Insert 5 hidden review turns (mixing MemReviewAgent owner and delivery_mode="memory_review").
        for j in range(1, 6):
            store.append_turn(
                conversation_id=conv_id,
                task_id=f"mr_t{j}",
                followup_to_task_id="u_t5",
                owner_agent_id="mem_1",
                owner_named_agent_type=MEMORY_REVIEW_AGENT_TYPE if j % 2 == 1 else None,
                requester_name="TeamArchitect",
                requester_id="lead_1",
                correlation_id=f"cmr_{j}",
                problem_text=f"{MEMORY_REVIEW_PROMPT_PREFIX} job {j}",
                requester_type=RequesterType.AGENT_REQUESTER,
                delivery_mode=None if j % 2 == 1 else MEMORY_REVIEW_DELIVERY_MODE,
                task_status="running",
                owner_canonical_user_id=PERSON_A,
            )
            store.update_turn_completion(
                task_id=f"mr_t{j}",
                task_status="failed",
                final_answer_text="review failed",
                turn_summary_text="review failed",
            )

        # F6: Review turns never change thread latest_task_id, updated_at, or status; get_latest_task_link skips them.
        thread_after = store.get_thread(conv_id)
        assert thread_after["latest_task_id"] == "u_t5"
        assert thread_after["updated_at"] == thread_before["updated_at"]
        assert thread_after["status"] == thread_before["status"]
        assert store.get_latest_task_link(conv_id)["task_id"] == "u_t5"

        # Add unreviewed user turn 6 (turn_index 11) and verify overlap_turns=5 returns all 5 visible turns!
        store.append_turn(
            conversation_id=conv_id,
            task_id="u_t6",
            followup_to_task_id="u_t5",
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name="Alpha",
            requester_id="u1",
            correlation_id="cu_6",
            problem_text="User turn 6",
            requester_type=RequesterType.USER_REQUESTER,
            delivery_mode="interactive",
            task_status="completed",
            owner_canonical_user_id=PERSON_A,
        )
        win = store.get_memory_review_window(
            conversation_id=conv_id,
            max_unreviewed_turns=15,
            overlap_turns=5,
            allow_partial=True,
        )
        assert win is not None
        assert win["overlap_turns"] == 5
        assert [t["task_id"] for t in win["turns"]] == ["u_t1", "u_t2", "u_t3", "u_t4", "u_t5", "u_t6"]
        assert win["window_start_turn"] == 1
        assert win["first_unreviewed_turn"] == 11

        # F10 + F13: Both backends hide all 5 review turns while keeping user turn u_t3 (which starts with the prefix!).
        recent = store.get_recent_turns(conv_id, limit=10)
        assert [t["task_id"] for t in recent] == ["u_t1", "u_t2", "u_t3", "u_t4", "u_t5", "u_t6"]
        turns_no_review = store.get_conversation_turns(
            conversation_id=conv_id, start_turn=1, limit=10, include_memory_review_turns=False
        )
        assert [t["task_id"] for t in turns_no_review] == ["u_t1", "u_t2", "u_t3", "u_t4", "u_t5", "u_t6"]
        assert store.get_conversation_summary(conv_id)["turn_count"] == 6
    finally:
        if schema and dsn:
            with postgres_connection.connect_postgres(dsn) as conn:
                conn.execute(f"DROP SCHEMA {schema} CASCADE")


def test_quiet_timer_turn_with_post_turn_fact_summary_prunes_both_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 (GR-1): Post-turn fact_summary on a quiet timer run never blocks quiet-run retention."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    conv_store = ConversationStore(db_path=db_path, artifacts_dir=tmp_path / "gr1_art")
    _add_user(pinned_repo, PERSON_A, _long_fact("gr1-timer"))

    # 1. A quiet scheduled timer turn runs on TeamArchitect in its own timer thread.
    timer_task = _turn_task(task_id="task_timer_gr1", problem_statement="Periodic check.")
    timer_meta = ensure_task_conversation_context(
        conversation_store=conv_store,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        task_request=timer_task,
        msg_header=MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
        msg_meta=_turn_meta(requester_type=RequesterType.TIMER_REQUESTER, conversation_id=None),
        owner_person_id=PERSON_A,
    )
    timer_conv_id = timer_meta.conversation_id
    assert timer_conv_id is not None
    conv_store.update_turn_completion(
        task_id="task_timer_gr1",
        task_status="completed",
        final_answer_text="",
        turn_summary_text="",
    )
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE conversation_task_links SET delivery_state = ? WHERE task_id = ?",
            (DELIVERY_STATE_NOT_APPLICABLE, "task_timer_gr1"),
        )
        conn.commit()

    # 2. Post-turn fact_summary enqueues and dispatches outside timer_conv_id.
    job_ref = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=timer_task,
        msg_meta=timer_meta,
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert job_ref is not None
    assert job_ref.dispatch_conversation_id is None

    sent: list[dict[str, object]] = []
    monkeypatch.setattr(
        "custom_agents.strands_agent.sign_memory_review",
        lambda _agent, meta, *, person_id, review_job_id: meta,
    )
    monkeypatch.setattr(
        "custom_agents.delegation_runtime._verify_delegation_target",
        AsyncMock(return_value=True),
    )
    dummy_lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={},
        memory_config={},
        _logger=logging.getLogger("test_gr1"),
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=lambda **kw: sent.append(kw))),
    )
    dummy_lead._memory_review_task_ttl_seconds = lambda: UniversalAgent._memory_review_task_ttl_seconds(dummy_lead)
    asyncio.run(
        UniversalAgent._publish_memory_review_task(dummy_lead, job_ref, dict(job_ref.payload), f"{TEAM}_MemReviewAgent")
    )
    env = sent[0]["message"]
    review_meta = ensure_task_conversation_context(
        conversation_store=conv_store,
        team_id=TEAM,
        owner_agent_id="memreview_1",
        owner_agent_name="MemReviewAgent",
        owner_named_agent_type="MemReviewAgent",
        task_request=env.msg_content,
        msg_header=env.msg_header,
        msg_meta=env.msg_meta,
        owner_person_id=PERSON_A,
    )
    assert review_meta.conversation_id != timer_conv_id
    conv_store.update_turn_completion(
        task_id=env.msg_content.task_id,
        task_status="completed",
        final_answer_text="Done.",
        turn_summary_text="Done.",
    )

    # 3. Age both turns past cutoff and run quiet_scheduled_runs: BOTH threads are pruned cleanly!
    old_ts = (BASE_NOW - timedelta(days=30)).isoformat()
    with connect_sqlite(db_path) as conn:
        conn.execute("UPDATE conversation_task_links SET updated_at = ?, created_at = ?", (old_ts, old_ts))
        conn.commit()
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
    quiet_rule = next(r for r in RETENTION_RULES if r.rule_id == "quiet_scheduled_runs")
    outcome = _prune_quiet_scheduled_runs(
        settings,
        RetentionRuleContext(
            rule=quiet_rule,
            retention_days=7,
            cutoff=BASE_NOW - timedelta(days=7),
            now=BASE_NOW,
            dry_run=False,
            batch_size=100,
            deadline_monotonic=1e18,
        ),
    )
    assert outcome.rows == 2
    with connect_sqlite(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversation_task_links").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM conversation_threads").fetchone()[0] == 0


def test_protocol1_memory_review_closes_custody_and_team_lead_accepts_quietly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C23: Finishing a suppressed Protocol 1 memory review task closes team custody, team view, and lead inbox quietly."""
    from custom_agents.deferred_message_runtime import DeferredInboxOwner, DeferredMessageInbox
    from custom_agents.protocol1_work import (
        build_agent_protocol1_work_bridge,
        build_task_result_body,
        close_suppressed_protocol1_task_if_needed,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType, RoutingType
    from custom_messages.wire.frame import Receiver
    from protocol1_durable.durable_outbox import sign_durable_frame
    from storage.protocol1_replay_ledger import ReplayStatus
    from storage.team_custody_repository import (
        NewTaskCustodyRequest,
        STATE_CLAIMED,
        STATE_COMPLETED,
        TeamCustodyRepository,
    )
    from tests.test_step7a_custody_runtime_and_bridge import (
        INSTALLATION,
        NOW as P1_NOW,
        TEAM as P1_TEAM,
        _FakeClock,
        _build_identities,
        _make_delivery,
    )

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "p1_custody.db")}})
    custody_repo = TeamCustodyRepository(storage)
    clock = _FakeClock(P1_NOW)
    ids = _build_identities(tmp_path, clock)
    trust = ids["trust"]
    lead_identity = ids["lead"]
    worker_identity = ids["worker"]
    lead_id = ids["lead_agent"]
    worker_id = "worker_1"
    task_id = "task_memreview_c23"
    now = clock.now

    # 1. Protocol 1 task.request copy opens custody row, and worker claim moves it to 'claimed'.
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=P1_TEAM,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id="req_c23_1",
            task_number=1,
            origin="schedule_run",
            requester_id=lead_id,
            requester_target="agent",
            target_kind="pool",
            target_id=MEM_REVIEW_AGENT_TYPE,
            dispatch_message_id="msg_req_c23",
            authority_token={"bound_to": {"kind": "root_task", "id": task_id}, "person": "p-alice"},
            person_ref="p-alice",
            schedule_id="sched_memreview_alice",
            objective_id=None,
            copy_expires_at=now + timedelta(hours=4),
            now=now,
        )
    )
    claim_outcome = custody_repo.process_claim(
        team_id=P1_TEAM,
        task_id=task_id,
        claimant_agent_id=worker_id,
        claimant_runtime_id=worker_identity.runtime,
        claimant_agent_type=MEM_REVIEW_AGENT_TYPE,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({MEM_REVIEW_AGENT_TYPE}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    assert claim_outcome.decision == "confirmed"
    claimed_row = custody_repo.get(P1_TEAM, task_id)
    assert claimed_row is not None and claimed_row.state == STATE_CLAIMED
    assert [r.task_id for r in custody_repo.list_active_team_view_rows(P1_TEAM, now=now)] == [task_id]
    assert custody_repo.holds_root_task(P1_TEAM, worker_id, task_id) is True

    # 2. Worker finishes with suppressed outbound dispatch -> close_suppressed_protocol1_task_if_needed
    # emits task.result via bridge.send_delegated_task_result and closes local custody coordinator.
    sent_results: list[dict[str, object]] = []
    closed_tasks: list[str] = []

    async def _fake_send_result(**kwargs: object) -> None:
        sent_results.append(kwargs)

    incoming_task = Task(
        task_id=task_id,
        parent_task_id=None,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Review fact summaries.",
    )
    response_task = Task(
        task_id=task_id,
        parent_task_id=None,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Review fact summaries.",
        answer="Completed review.",
        task_state=[(ProgressState.COMPLETED, now.isoformat())],
    )
    incoming_meta = MessageMeta(
        requester_type=RequesterType.TIMER_REQUESTER,
        is_response_requested=False,
        gateway_context=GatewayContext(delivery_mode=MEMORY_REVIEW_DELIVERY_MODE),
    )
    response_header = MessageHeader(
        from_agent_id=worker_id,
        to_routing_path=lead_id,
        response_routing_key=worker_id,
    )
    worker_agent = SimpleNamespace(
        id=worker_id,
        team_id=P1_TEAM,
        named_agent_type=MEM_REVIEW_AGENT_TYPE,
        _protocol1_work_bridge=SimpleNamespace(send_delegated_task_result=_fake_send_result),
        _protocol1_custody_coordinator=SimpleNamespace(record_task_closed=lambda tid: closed_tasks.append(tid)),
        task_manager=SimpleNamespace(get_task_info=lambda _tid: SimpleNamespace(custody_token=1)),
    )
    closed = asyncio.run(
        close_suppressed_protocol1_task_if_needed(
            worker_agent,
            incoming_content=incoming_task,
            incoming_meta=incoming_meta,
            response_task=response_task,
            response_header=response_header,
            response_meta=incoming_meta,
            routing_key=lead_id,
        )
    )
    assert closed is True
    assert closed_tasks == [task_id]
    assert len(sent_results) == 1
    assert sent_results[0]["requester_agent_id"] == lead_id
    assert sent_results[0]["custody_version"] == 1

    # Guards: legacy transport (no bridge) and local self-scheduled runs send nothing.
    legacy_worker = SimpleNamespace(id=worker_id, team_id=P1_TEAM, _protocol1_work_bridge=None)
    assert (
        asyncio.run(
            close_suppressed_protocol1_task_if_needed(
                legacy_worker,
                incoming_content=incoming_task,
                incoming_meta=incoming_meta,
                response_task=response_task,
                response_header=response_header,
                response_meta=incoming_meta,
                routing_key=lead_id,
            )
        )
        is False
    )
    assert (
        asyncio.run(
            close_suppressed_protocol1_task_if_needed(
                worker_agent,
                incoming_content=incoming_task,
                incoming_meta=incoming_meta,
                response_task=response_task,
                response_header=MessageHeader(from_agent_id=worker_id, to_routing_path=RoutingType.SELF_ROUTE.value),
                response_meta=incoming_meta,
                routing_key=RoutingType.SELF_ROUTE.value,
            )
        )
        is False
    )

    # 3. work.team receives the task.result copy -> custody row becomes terminal, scrubbed, absent from team view.
    result_body = build_task_result_body(
        task=sent_results[0]["task"],
        delivery_ref=None,
        custody_version=sent_results[0]["custody_version"],
        require_delivery_ref=False,
    )
    copy_result = custody_repo.record_task_result_copy(
        team_id=P1_TEAM,
        task_id=task_id,
        sender_agent_id=worker_id,
        sender_is_team_services=False,
        outcome_state=str(result_body["outcome"]["state"]),
        outcome_custody_token=int(result_body["outcome"]["custody_token"]),
        now=now + timedelta(seconds=5),
    )
    assert copy_result.refusal_code is None
    assert copy_result.applied is True
    terminal_row = custody_repo.get(P1_TEAM, task_id)
    assert terminal_row is not None
    assert terminal_row.state == STATE_COMPLETED
    assert terminal_row.authority_token_json is None
    assert custody_repo.list_active_team_view_rows(P1_TEAM, now=now + timedelta(seconds=5)) == []
    assert custody_repo.list_active_team_view_rows(P1_TEAM, now=now + timedelta(days=1)) == []
    assert custody_repo.list_active_team_view_rows(P1_TEAM, now=now + timedelta(days=30)) == []
    assert custody_repo.holds_root_task(P1_TEAM, worker_id, task_id) is False

    # 4. TeamLead's real protocol 1 work bridge receives the signed task.result -> closes quietly at DEBUG, no error.
    lead_tm = TaskManager(storage_settings=storage)
    lead_tm.set_owner_identity(lead_id, "TeamArchitect", P1_TEAM, "TeamArchitect")
    lead_inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(
            agent_id=lead_id,
            agent_name="TeamArchitect",
            team_id=P1_TEAM,
            named_agent_type="TeamArchitect",
        ),
        repository=lead_tm.runtime_state_store._repository,
        is_execution_cancelled=AsyncMock(return_value=False),
        logger=logging.getLogger("test.c23.lead_inbox"),
    )
    lead_logger = logging.getLogger("test.c23.lead")
    lead_agent = SimpleNamespace(
        id=lead_id,
        name="TeamArchitect",
        team_id=P1_TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=lead_tm,
        deferred_inbox=lead_inbox,
        _logger=lead_logger,
    )
    lead_host = SimpleNamespace(
        team=P1_TEAM,
        profile=SimpleNamespace(runtime=lead_identity.runtime),
        host=SimpleNamespace(identity=lead_identity, nc=None),
        loop=None,
    )
    lead_admitted: list[int] = []
    lead_bridge = build_agent_protocol1_work_bridge(
        lead_agent,
        lead_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: lead_admitted.append(1),
    )
    signed_result = sign_durable_frame(
        identity=worker_identity,
        kind="task.result",
        team=P1_TEAM,
        body=result_body,
        audience={"installation": INSTALLATION, "team": P1_TEAM, "target": "agent", "id": lead_id},
        agent=worker_id,
        issued_at=now + timedelta(seconds=5),
    )
    delivery = _make_delivery(
        trust,
        signed_result,
        receiver=Receiver(INSTALLATION, P1_TEAM, "agent", lead_id, lead_identity.runtime, agent_role="lead"),
        receiver_scope=f"lead:{P1_TEAM}",
        now=now + timedelta(seconds=5),
    )
    with caplog.at_level(logging.DEBUG, logger="test.c23.lead"):
        first_status = asyncio.run(lead_bridge.handle_inbox_delivery(delivery))
        replay_status = asyncio.run(lead_bridge.handle_inbox_delivery(delivery))
    assert first_status is ReplayStatus.NEW
    assert replay_status is ReplayStatus.DUPLICATE
    assert lead_admitted == []
    assert list(lead_inbox.messages) == []
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert any("event=protocol1_memory_review_result_closed" in r.getMessage() for r in caplog.records)


def test_repeated_stale_queued_replacements_emit_pickup_stalled_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C28(1): Repeated stale-queued replacements without pickup warn with bank, person, and streak."""
    review_store, _pinned_repo, _db_path = _stores(tmp_path)
    queue_key = fact_summary_conversation_id(team_id=TEAM, bank=USERMEM_BANK, canonical_user_id=PERSON_A)
    base_payload = {
        "review_kind": FACT_SUMMARY_REVIEW_KIND,
        "bank": USERMEM_BANK,
        "canonical_user_id": PERSON_A,
    }
    t0 = BASE_NOW
    first = review_store.enqueue_review_job_if_no_pending(
        owner_team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        task_id="task_0",
        conversation_id=queue_key,
        turn_index=0,
        source_payload=base_payload,
        stale_queued_before_utc=(t0 - timedelta(seconds=FACT_SUMMARY_QUEUED_STALE_SECONDS)).isoformat(),
        now_utc=t0.isoformat(),
    )
    assert first is not None

    with caplog.at_level(logging.WARNING):
        for step in range(1, 4):
            now_dt = t0 + timedelta(hours=3 * step)
            replaced = review_store.enqueue_review_job_if_no_pending(
                owner_team_id=TEAM,
                owner_named_agent_type="MemReviewAgent",
                task_id=f"task_{step}",
                conversation_id=queue_key,
                turn_index=0,
                source_payload=base_payload,
                stale_queued_before_utc=(now_dt - timedelta(seconds=FACT_SUMMARY_QUEUED_STALE_SECONDS)).isoformat(),
                now_utc=now_dt.isoformat(),
            )
            assert replaced is not None
            assert replaced.source_payload.get("stale_queued_replacement_streak") == step

    stalled_logs = [
        r.getMessage() for r in caplog.records if "event=memory_review_pickup_stalled" in r.getMessage()
    ]
    assert len(stalled_logs) == 1
    assert f"bank={USERMEM_BANK}" in stalled_logs[0]
    assert f"person_id={PERSON_A}" in stalled_logs[0]
    assert f"conversation_id={queue_key}" in stalled_logs[0]
    assert "consecutive_unpicked_replacements=3" in stalled_logs[0]


def test_expired_claimed_review_jobs_fail_at_pickup_cap_over_ticks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1: Expired claimed jobs count toward the pickup cap and fail at cap; active claims stay intact."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    conv_store = ConversationStore(db_path=db_path, artifacts_dir=tmp_path / "conv_f1_claimed")

    fact = _add_user(pinned_repo, PERSON_A, _long_fact("expired-claim-loop"))
    fs_job = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t_fs_exp"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=BASE_NOW.isoformat(),
    )
    assert fs_job is not None

    conv_store.ensure_thread(
        conversation_id="conv_f1_exp_win",
        team_id=TEAM,
        owner_canonical_user_id=PERSON_A,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name="Alpha",
        requester_id="req_a",
        root_task_id="u_exp_1",
        subject_preview="F1 expired claim test",
    )
    conv_store.append_turn(
        conversation_id="conv_f1_exp_win",
        task_id="u_exp_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alpha",
        requester_id="req_a",
        correlation_id="c_exp_1",
        problem_text="Please remember that I prefer trains over planes.",
        requester_type=RequesterType.USER_REQUESTER,
        task_status="completed",
        owner_canonical_user_id=PERSON_A,
    )
    cw_job = enqueue_conversation_window_review_job(
        memory_review_store=review_store,
        conversation_store=conv_store,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        task=_turn_task(task_id="u_exp_1", problem_statement="Please remember that I prefer trains over planes."),
        msg_meta=_turn_meta(conversation_id="conv_f1_exp_win"),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        trigger="explicit_cue",
        allow_partial=True,
    )
    assert cw_job is not None

    # Active (non-expired) claimed job for the same person must NOT be counted or failed.
    live_job = review_store.enqueue_review_job(
        owner_team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        task_id="t_live_claim",
        conversation_id="conv_live_claim",
        turn_index=0,
        source_payload={"review_kind": FACT_SUMMARY_REVIEW_KIND, "canonical_user_id": PERSON_A, "bank": USERMEM_BANK},
    )

    for job_id, ttl in ((fs_job.job_id, 60), (cw_job.job_id, 60), (live_job.review_job_id, 3600)):
        claimed = review_store.claim_review_job(
            job_id,
            owner_team_id=TEAM,
            owner_named_agent_type="MemReviewAgent",
            claimer_agent_id="mem_crashed",
            claim_ttl_seconds=ttl,
        )
        assert claimed is not None

    expired_at = "2000-01-01T00:00:00+00:00"
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at = ? WHERE review_job_id IN (?, ?)",
            (expired_at, fs_job.job_id, cw_job.job_id),
        )
        conn.commit()

    sched = ScheduledMessage(
        schedule_id="sched_stale_f1_exp",
        schedule_name=f"{STALE_CONVERSATION_SCHEDULE_NAME_PREFIX}{PERSON_A}",
        management_class=ScheduleManagementClass.SYSTEM,
        payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="Review"),
        payload_header=MessageHeader(from_agent_id="mem_1", to_routing_path="mem_1"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=PERSON_A)),
        interval_ms=3_600_000,
    )
    fake_mem = SimpleNamespace(
        id="mem_1",
        team_id=TEAM,
        named_agent_type="MemReviewAgent",
        memory_config={},
        _memory_review_store=review_store,
        _conversation_store=conv_store,
        _pinned_memory_repository=pinned_repo,
        _logger=logging.getLogger("test_f1_expired_claim"),
    )

    fs_picked: list[bool] = []
    cw_picked: list[bool] = []
    live_picked: list[bool] = []
    with caplog.at_level(logging.WARNING, logger="test_f1_expired_claim"):
        for _tick in range(1, MAX_MEMORY_REVIEW_JOB_PICKUPS + 3):
            prepared = prepare_memory_review_schedule(fake_mem, sched.schedule_id, sched)
            fs_picked.append(fs_job.job_id in prepared.payload.problem_statement)
            cw_picked.append(cw_job.job_id in prepared.payload.problem_statement)
            live_picked.append(live_job.review_job_id in prepared.payload.problem_statement)

    assert fs_picked == [True, True, True, False, False]
    assert cw_picked == [True, True, True, False, False]
    assert live_picked == [True, True, True, True, True]

    fs_after = review_store.get_review_job(fs_job.job_id)
    cw_after = review_store.get_review_job(cw_job.job_id)
    live_after = review_store.get_review_job(live_job.review_job_id)
    assert fs_after is not None and fs_after.status == "failed" and fs_after.claim_expires_at is None
    assert fs_after.error_text == "exceeded_max_pickup_attempts"
    assert cw_after is not None and cw_after.status == "failed" and cw_after.claim_expires_at is None
    assert cw_after.error_text == "exceeded_max_pickup_attempts"
    assert live_after is not None and live_after.status == "claimed" and live_after.pickup_count == 0
    assert _user_row(pinned_repo, PERSON_A, fact.memory_id).summary_attempt_count == 1
    assert _user_row(pinned_repo, PERSON_A, fact.memory_id).summary_attempt_job_id is None
    assert conv_store.get_turn_by_task_id("u_exp_1")["memory_review_status"] == TURN_MEMORY_REVIEW_FAILED
    assert "event=memory_review_job_pickup_cap_reached" in caplog.text


def test_enqueue_fact_summary_retry_cap_fails_expired_claimed_job(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1: Reaching MAX_FACT_SUMMARY_ATTEMPTS on an expired claimed job fails that job instead of leaving it claimed."""
    review_store, pinned_repo, db_path = _stores(tmp_path)
    fact = _add_user(pinned_repo, PERSON_A, _long_fact("retry-cap-expired-claim"))

    # Exhaust attempts 1 and 2 via ordinary failed jobs, then enqueue attempt 3.
    t = BASE_NOW
    for idx in (1, 2):
        ref = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id=f"t_cap_{idx}"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=t.isoformat(),
        )
        assert ref is not None
        review_store.claim_review_job(
            ref.job_id,
            owner_team_id=TEAM,
            owner_named_agent_type="MemReviewAgent",
            claimer_agent_id="mem_1",
        )
        review_store.mark_review_job_failed(ref.job_id, claimer_agent_id="mem_1", error_text="transient")
        t = t + timedelta(minutes=10)

    j3 = enqueue_fact_summary_review_job(
        memory_review_store=review_store,
        pinned_memory_repository=pinned_repo,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        is_team_lead=True,
        task=_turn_task(task_id="t_cap_3"),
        msg_meta=_turn_meta(),
        canonical_user_id=PERSON_A,
        task_status="completed",
        memory_config={},
        bank=USERMEM_BANK,
        now_utc=t.isoformat(),
    )
    assert j3 is not None
    assert _user_row(pinned_repo, PERSON_A, fact.memory_id).summary_attempt_count == 2

    # Claim attempt 3 and let the claim expire without completing.
    review_store.claim_review_job(
        j3.job_id,
        owner_team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="mem_crashed",
    )
    expired_at = (t - timedelta(minutes=5)).isoformat()
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at = ? WHERE review_job_id = ?",
            (expired_at, j3.job_id),
        )
        conn.commit()

    # Next enqueue hits the retry cap (2 + 1 == 3) with nothing new to select: j3 MUST transition to failed.
    with caplog.at_level(logging.WARNING):
        j4 = enqueue_fact_summary_review_job(
            memory_review_store=review_store,
            pinned_memory_repository=pinned_repo,
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            agent_id="lead_1",
            is_team_lead=True,
            task=_turn_task(task_id="t_cap_4"),
            msg_meta=_turn_meta(),
            canonical_user_id=PERSON_A,
            task_status="completed",
            memory_config={},
            bank=USERMEM_BANK,
            now_utc=(t + timedelta(minutes=10)).isoformat(),
        )
    assert j4 is None
    j3_after = review_store.get_review_job(j3.job_id)
    assert j3_after is not None and j3_after.status == "failed"
    assert j3_after.claim_expires_at is None
    assert j3_after.error_text == "superseded_expired_claim"
    fact_after = _user_row(pinned_repo, PERSON_A, fact.memory_id)
    assert fact_after.summary_attempt_count == 3
    assert fact_after.summary_attempt_job_id is None
    assert "event=memory_review_job_failed_at_retry_cap" in caplog.text
    assert "event=fact_summary_retry_cap_reached" in caplog.text
    assert review_store.list_review_jobs(
        owner_team_id=TEAM, owner_named_agent_type="MemReviewAgent", pending_only=True
    ) == []
