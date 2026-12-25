from __future__ import annotations

from tests.memory_support import SYSTEM_MEMORY_WRITER
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.conversation_store import ConversationStore
from custom_agents.memory_review_runtime import (
    enqueue_pinned_memory_audit_job,
    enqueue_conversation_window_review_job,
    enqueue_stale_conversation_review_jobs,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
)
from custom_tools.providers.memory import resolve_memory_review_job
from tests.task_work_support import set_agent_ref
from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    MEMORY_REVIEW_AGENT_TYPE,
    TURN_MEMORY_REVIEW_QUEUED,
    TURN_MEMORY_REVIEW_UNREVIEWED,
    SqliteConversationRepository,
)
from custom_messages.system_schedules import MEMORY_REVIEW_DELIVERY_MODE
from storage.pinned_memory_repository import SqlitePinnedMemoryRepository
from tests.change_approval_support import SignedTaskManager, use_signed_contexts
from custom_agents.agent_runtime_state import AgentStoreRegistry

TEST_REQUESTER_NAME = "Test User"


REVIEW_PERSON = "user_review"


@pytest.fixture
def signed_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    use_signed_contexts(monkeypatch)


def _reviewer(memory_store: MemoryReviewStore, tmp_path: Path) -> SimpleNamespace:
    """MemReviewAgent on a task for REVIEW_PERSON (resolving is limited to that person's jobs)."""

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    return SimpleNamespace(
        id="memreview_current",
        team_id="team_test",
        named_agent_type="MemReviewAgent",
        task_manager=SignedTaskManager(team_id="team_test", person_id=REVIEW_PERSON, storage_settings=storage),
        authorization_config={"enabled": False},
        stores=AgentStoreRegistry(
            memory_review_store=memory_store,
            conversation_store=None,
        ),
    )


def test_memory_review_eligibility_filters_by_trusted_fields_only() -> None:
    captured: dict[str, object] = {}

    class _Cursor:
        def fetchall(self):
            return []

    class _Connection:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def execute(self, query, params):
            captured["query"] = query
            captured["params"] = tuple(params)
            return _Cursor()

    repository = object.__new__(SqliteConversationRepository)
    repository._connect = _Connection

    assert repository.list_conversation_memory_review_candidates(team_id="team_test") == []
    query = str(captured["query"])
    assert MEMORY_REVIEW_AGENT_TYPE in query
    assert MEMORY_REVIEW_DELIVERY_MODE in query
    assert "problem_text" not in query
    assert "NOT LIKE" not in query
    assert captured["params"] == (
        TURN_MEMORY_REVIEW_UNREVIEWED,
        "team_test",
        50,
    )


def _stores(tmp_path: Path) -> tuple[ConversationStore, MemoryReviewStore, SqlitePinnedMemoryRepository]:
    db_path = str(tmp_path / "memory_review.db")
    logger = logging.getLogger("memory_review_test")
    return (
        ConversationStore(db_path=db_path, logger=logger, artifacts_dir=Path(db_path).parent / "conversation_artifacts"),
        MemoryReviewStore(db_path=db_path, logger=logger),
        SqlitePinnedMemoryRepository(db_path, logger=logger),
    )


def _seed_turns(
    store: ConversationStore,
    *,
    conversation_id: str = "conversation_review",
    count: int = 15,
    owner_canonical_user_id: str | None = "canonical_user_1",
) -> None:
    store.ensure_thread(
        conversation_id=conversation_id,
        team_id="team_test",
        owner_agent_id="agent_team",
        owner_agent_name="TeamArchitect",
        requester_name=TEST_REQUESTER_NAME,
        requester_id="user_1",
        root_task_id="task_1",
        subject_preview="Memory review test",
        owner_canonical_user_id=owner_canonical_user_id,
    )
    for index in range(1, count + 1):
        task_id = f"task_{index}"
        store.append_turn(
            conversation_id=conversation_id,
            task_id=task_id,
            followup_to_task_id=f"task_{index - 1}" if index > 1 else None,
            owner_agent_id="agent_team",
            requester_name=TEST_REQUESTER_NAME,
            requester_id="user_1",
            requester_type=RequesterType.USER_REQUESTER.value,
            correlation_id=f"corr_{index}",
            problem_text=f"Question {index} about car repair.",
            gateway_context=GatewayContext(
                gateway_instance_name="test_gateway",
                session_key="session_1",
                channel_name="cli",
                user_id="user_1",
                canonical_user_id=owner_canonical_user_id,
                chat_id="chat_1",
                delivery_mode="interactive",
            ).model_dump(mode="json"),
            task_status="accepted",
        )
        store.update_turn_completion(
            task_id=task_id,
            task_status="completed",
            final_answer_text=f"Answer {index}",
            turn_summary_text=f"Turn {index} summary",
            user_request_summary=f"User asked question {index}",
            assistant_response_summary=f"Assistant answered question {index}",
        )


def _append_completed_turn(
    store: ConversationStore,
    *,
    conversation_id: str,
    task_id: str,
    followup_to_task_id: str | None,
    requester_type: str,
    problem_text: str,
    owner_agent_id: str = "agent_team",
    owner_named_agent_type: str = "TeamArchitect",
    correlation_id: str = "corr_extra",
) -> None:
    store.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=followup_to_task_id,
        owner_agent_id=owner_agent_id,
        owner_named_agent_type=owner_named_agent_type,
        requester_name=TEST_REQUESTER_NAME if requester_type == RequesterType.USER_REQUESTER.value else owner_named_agent_type,
        requester_id="user_1" if requester_type == RequesterType.USER_REQUESTER.value else owner_agent_id,
        requester_type=requester_type,
        correlation_id=correlation_id,
        problem_text=problem_text,
        gateway_context=(
            GatewayContext(
                gateway_instance_name="test_gateway",
                session_key="session_1",
                channel_name="cli",
                user_id="user_1",
                canonical_user_id="canonical_user_1",
                chat_id="chat_1",
                delivery_mode="interactive",
            ).model_dump(mode="json")
            if requester_type == RequesterType.USER_REQUESTER.value
            else None
        ),
        task_status="accepted",
    )
    store.update_turn_completion(
        task_id=task_id,
        task_status="completed",
        final_answer_text=f"Answer for {task_id}",
        turn_summary_text=f"Summary for {task_id}",
        user_request_summary=problem_text,
        assistant_response_summary=f"Answer for {task_id}",
    )


def test_conversation_window_review_enqueues_at_configured_unreviewed_turn_count(tmp_path: Path) -> None:
    conversation_store, memory_store, _ = _stores(tmp_path)
    _seed_turns(conversation_store, count=15)
    task = Task(
        task_id="task_15",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Question 15 about car repair.",
    )
    meta = MessageMeta(
        conversation_id="conversation_review",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id="canonical_user_1"),
    )

    job_ref = enqueue_conversation_window_review_job(
        memory_review_store=memory_store,
        conversation_store=conversation_store,
        team_id="team_test",
        named_agent_type="TeamArchitect",
        agent_id="agent_team",
        task=task,
        msg_meta=meta,
        canonical_user_id="canonical_user_1",
        task_status="completed",
        memory_config={"review": {"periodic_turn_interval": 15, "sliding_window_overlap_turns": 5}},
        trigger="turn_cadence",
        is_team_lead=True,
    )

    assert job_ref is not None
    job = memory_store.get_review_job(job_ref.job_id)
    assert job is not None
    assert job.owner_named_agent_type == "MemReviewAgent"
    assert job.source_payload["review_kind"] == "conversation_window"
    assert job.source_payload["reviewed_turn_range"]["start"] == 1
    assert job.source_payload["reviewed_turn_range"]["end"] == 15
    assert len(job.source_payload["turns"]) == 15
    assert conversation_store.get_conversation_turns(
        conversation_id="conversation_review",
        start_turn=1,
        limit=1,
    )[0]["memory_review_status"] == TURN_MEMORY_REVIEW_QUEUED

    duplicate = enqueue_conversation_window_review_job(
        memory_review_store=memory_store,
        conversation_store=conversation_store,
        team_id="team_test",
        named_agent_type="TeamArchitect",
        agent_id="agent_team",
        task=task,
        msg_meta=meta,
        canonical_user_id="canonical_user_1",
        task_status="completed",
        memory_config={"review": {"periodic_turn_interval": 15, "sliding_window_overlap_turns": 5}},
        trigger="turn_cadence",
        is_team_lead=True,
    )
    assert duplicate is None


def test_stale_conversation_review_enqueues_partial_final_window(tmp_path: Path) -> None:
    conversation_store, memory_store, _ = _stores(tmp_path)
    _seed_turns(conversation_store, count=3)
    conversation_store.update_thread_compaction(
        "conversation_review",
        latest_task_id="task_3",
        status="completed",
    )
    with conversation_store._repository._connect() as conn:
        conn.execute(
            "UPDATE conversation_threads SET updated_at = ? WHERE conversation_id = ?",
            ("2026-01-01T00:00:00+00:00", "conversation_review"),
        )
        conn.commit()

    jobs = enqueue_stale_conversation_review_jobs(
        memory_review_store=memory_store,
        conversation_store=conversation_store,
        team_id="team_test",
        named_agent_type="TeamArchitect",
        agent_id="agent_team",
        memory_config={"review": {"periodic_turn_interval": 15, "stale_conversation_after_seconds": 86400}},
        canonical_user_id="canonical_user_1",
        now_utc="2026-01-03T00:00:00+00:00",
    )

    assert len(jobs) == 1
    job = memory_store.get_review_job(jobs[0].job_id)
    assert job is not None
    assert job.source_payload["trigger"] == "stale_conversation"
    assert job.source_payload["canonical_user_id"] == "canonical_user_1"
    assert job.source_payload["gateway_context"]["canonical_user_id"] == "canonical_user_1"
    assert job.source_payload["reviewed_turn_range"]["unreviewed_turn_indexes"] == [1, 2, 3]


def test_resolve_memory_review_job_reports_claimed_by_other_agent(tmp_path: Path, signed_contexts: None) -> None:
    _, memory_store, _ = _stores(tmp_path)
    job = memory_store.enqueue_review_job(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        task_id="task_1",
        conversation_id="conversation_review",
        turn_index=1,
        source_payload={"review_kind": "conversation_window", "canonical_user_id": REVIEW_PERSON},
    )
    memory_store.claim_review_jobs_for_role(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="memreview_other",
        limit=1,
    )
    set_agent_ref(_reviewer(memory_store, tmp_path))

    try:
        result = json.loads(resolve_memory_review_job(job.review_job_id))
    finally:
        set_agent_ref(None)

    assert result["error_code"] == "claimed_by_other_agent"
    assert result["status"] == "claimed"
    assert result["claim_owner_agent_id"] == "memreview_other"
    assert result["claim_expires_at"]


def _personal_facts_audit(memory_store, pinned_repo, person: str):
    return enqueue_pinned_memory_audit_job(
        memory_review_store=memory_store,
        pinned_memory_repository=pinned_repo,
        team_id="team_test",
        named_agent_type="MemReviewAgent",
        agent_id="agent_team",
        memory_config={"review": {"enabled": True}},
        bank="usermem",
        canonical_user_id=person,
    )


def test_a_personal_facts_audit_holds_only_its_persons_facts(tmp_path: Path) -> None:
    """The job is made for the review schedule's owner; there is no audit of everyone's facts."""

    _conversations, memory_store, pinned_repo = _stores(tmp_path)
    pinned_repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="user_1", fact_text="User prefers concise replies.", capacity=10)
    pinned_repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="other_user", fact_text="Private fact for another user.", capacity=10)

    job = _personal_facts_audit(memory_store, pinned_repo, "user_1")

    assert job is not None
    stored = memory_store.get_review_job(job.job_id)
    assert stored is not None and stored.source_payload["canonical_user_id"] == "user_1"
    assert [group["canonical_user_id"] for group in stored.source_payload["facts"]] == ["user_1"]
    assert "Private fact for another user" not in json.dumps(stored.source_payload)


def test_stale_review_candidates_apply_owner_filter_before_limit(tmp_path: Path) -> None:
    conversations, _, _ = _stores(tmp_path)
    _seed_turns(conversations, count=2)
    assert not conversations.list_conversation_memory_review_candidates(team_id="team_test", canonical_user_id="other_user", limit=1)
    own = conversations.list_conversation_memory_review_candidates(team_id="team_test", canonical_user_id="canonical_user_1", limit=1)
    assert [row["conversation_id"] for row in own] == ["conversation_review"]


def test_stale_review_skips_worker_conv_and_scheduled_and_specialist_threads(tmp_path: Path) -> None:
    """Stale-conversation review excludes >fetch_limit specialist, worker_conv_, and scheduled threads in SQL."""
    from custom_agents.context_engine.context_profile import make_worker_conversation_id
    from custom_agents.memory_review_runtime import enqueue_pre_compaction_review_job

    conversation_store, memory_store, _ = _stores(tmp_path)

    # Seed 90 older ineligible threads (exceeding default SQL fetch_limit=80) ahead of the person's chat.
    ineligible_specs = []
    for idx in range(30):
        ineligible_specs.append(
            (make_worker_conversation_id(f"sub_worker_{idx}"), "TeamArchitect", RequesterType.USER_REQUESTER.value, {"canonical_user_id": "user_a"})
        )
        ineligible_specs.append(
            (f"conv_researcher_{idx}", "WebResearchAgent", RequesterType.USER_REQUESTER.value, {"canonical_user_id": "user_a"})
        )
        ineligible_specs.append(
            (
                f"conv_scheduled_{idx}",
                "TeamArchitect",
                RequesterType.TIMER_REQUESTER.value,
                {"canonical_user_id": "user_a", "delivery_mode": "cron", "scheduled_job_id": f"sched_{idx}"},
            )
        )
    all_specs = [
        *ineligible_specs,
        ("conv_human_lead", "TeamArchitect", RequesterType.USER_REQUESTER.value, {"canonical_user_id": "user_a"}),
    ]
    for conv_id, owner_type, req_type, gw_ctx in all_specs:
        task_id = f"task_{conv_id}"
        conversation_store.ensure_thread(
            conversation_id=conv_id,
            team_id="team_test",
            owner_canonical_user_id="user_a",
            owner_agent_id="agent_1",
            owner_agent_name=owner_type,
            owner_named_agent_type=owner_type,
            requester_name="User A",
            requester_id="user_a",
            root_task_id=task_id,
        )
        conversation_store.append_turn(
            conversation_id=conv_id,
            task_id=task_id,
            followup_to_task_id=None,
            owner_agent_id="agent_1",
            owner_named_agent_type=owner_type,
            requester_name="User A",
            requester_id="user_a",
            requester_type=req_type,
            delivery_mode=gw_ctx.get("delivery_mode"),
            correlation_id=f"corr_{conv_id}",
            problem_text="Remember this preference.",
            gateway_context=gw_ctx,
            task_status="completed",
            owner_canonical_user_id="user_a",
        )
        conversation_store.update_turn_completion(
            task_id=task_id,
            task_status="completed",
            final_answer_text="Noted.",
            turn_summary_text="Summary.",
        )

    with conversation_store._repository._connect() as conn:
        conn.execute("UPDATE conversation_threads SET updated_at = ?", ("2026-01-01T00:00:00+00:00",))
        conn.execute(
            "UPDATE conversation_threads SET updated_at = ? WHERE conversation_id = ?",
            ("2026-01-01T12:00:00+00:00", "conv_human_lead"),
        )
        conn.commit()

    jobs = enqueue_stale_conversation_review_jobs(
        memory_review_store=memory_store,
        conversation_store=conversation_store,
        team_id="team_test",
        named_agent_type="MemReviewAgent",
        agent_id="memrev_1",
        memory_config={
            "review": {
                "periodic_turn_interval": 15,
                "stale_conversation_after_seconds": 60,
                "max_stale_conversations_per_run": 1,
            }
        },
        canonical_user_id="user_a",
        now_utc="2026-01-03T00:00:00+00:00",
    )
    assert len(jobs) == 1
    queued_job = memory_store.get_review_job(jobs[0].job_id)
    assert queued_job is not None
    assert queued_job.source_payload["conversation_id"] == "conv_human_lead"

    # Mixed pre-compaction batch ending in a one-time cron reminder still enqueues review for person turns.
    conversation_store.ensure_thread(
        conversation_id="conv_mixed_batch",
        team_id="team_test",
        owner_canonical_user_id="user_a",
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        owner_named_agent_type="TeamArchitect",
        requester_name="User A",
        requester_id="user_a",
        root_task_id="mix_t1",
    )
    for idx in range(1, 5):
        conversation_store.append_turn(
            conversation_id="conv_mixed_batch",
            task_id=f"mix_t{idx}",
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            owner_named_agent_type="TeamArchitect",
            requester_name="User A",
            requester_id="user_a",
            requester_type=RequesterType.USER_REQUESTER.value,
            correlation_id=f"corr_mix_{idx}",
            problem_text=f"Please remember metric units ({idx}).",
            gateway_context={"canonical_user_id": "user_a"},
            task_status="completed",
            owner_canonical_user_id="user_a",
        )
    conversation_store.append_turn(
        conversation_id="conv_mixed_batch",
        task_id="mix_cron_5",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        owner_named_agent_type="TeamArchitect",
        requester_name="Scheduler",
        requester_id="scheduler",
        requester_type=RequesterType.TIMER_REQUESTER.value,
        delivery_mode="cron",
        correlation_id="corr_mix_5",
        problem_text="One-time reminder fired.",
        gateway_context={"canonical_user_id": "user_a", "delivery_mode": "cron"},
        task_status="completed",
        owner_canonical_user_id="user_a",
    )
    mixed_thread = conversation_store.get_thread("conv_mixed_batch")
    mixed_turns = conversation_store.get_conversation_turns(conversation_id="conv_mixed_batch", limit=10)
    assert mixed_thread is not None and len(mixed_turns) == 5
    mixed_ref = enqueue_pre_compaction_review_job(
        memory_review_store=memory_store,
        conversation_store=conversation_store,
        team_id="team_test",
        named_agent_type="TeamArchitect",
        agent_id="lead_1",
        thread=mixed_thread,
        turns_to_compact=mixed_turns,
        memory_config={
            "review": {"enabled": True},
            "coremem": {"enabled": True, "automatic_creation_enabled": True},
            "usermem": {"enabled": True, "automatic_creation_enabled": True},
        },
        is_team_lead=True,
    )
    assert mixed_ref is not None


