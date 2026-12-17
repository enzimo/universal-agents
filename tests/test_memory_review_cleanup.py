"""Real-database retirement, archive, retention and stale-worker protection."""

# ruff: noqa: F811 -- imported pytest fixture

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from custom_agents.memory_review_store import MemoryReviewStore
from custom_messages.contracts.common_v1 import contract_sha256
from storage.memory_review_cleanup_repository import (
    MemoryReviewCleanupRepository,
    EVENT_TABLE,
)
from storage.runtime_snapshot_maintenance import _connection
from tests.test_schedule_worker_service import lead  # noqa: F401


NOW = datetime(2026, 9, 19, tzinfo=timezone.utc)


def seed(lead, *, owner="old-worker", team="team", expiry="2026-06-21T03:40:19+00:00"):
    store = MemoryReviewStore(storage_settings=lead.task_manager.storage_settings)
    job = store.enqueue_review_job(
        owner_team_id=team,
        owner_named_agent_type="MemReviewAgent",
        task_id="old-source",
        conversation_id="old-thread",
        turn_index=1,
        source_payload={"review_kind": "coremem_audit", "facts": ["PRIVATE_FACT"]},
    )
    store.claim_review_job(
        job.review_job_id,
        owner_team_id=team,
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id=owner,
    )
    with _connection(lead.task_manager.storage_settings) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at=? WHERE review_job_id=?",
            (expiry, job.review_job_id),
        )
    return (
        store,
        job.review_job_id,
        MemoryReviewCleanupRepository(lead.task_manager.storage_settings),
    )


def retire(repository):
    return repository.retire_expired(
        "team", before=NOW, now=NOW, actor_id="runtime", limit=100
    )


def test_retirement_preserves_content_and_does_not_replay_or_complete(lead):
    store, job_id, repo = seed(lead)
    before = store.get_review_job(job_id)
    assert retire(repo) == [job_id]
    after = store.get_review_job(job_id)
    assert after.status == "expired"
    assert after.source_payload_json == before.source_payload_json
    assert after.claim_owner_agent_id == before.claim_owner_agent_id
    assert after.claim_expires_at == before.claim_expires_at
    assert store.list_review_jobs(pending_only=True) == []
    assert (
        store.claim_review_job(
            job_id,
            owner_team_id="team",
            owner_named_agent_type="MemReviewAgent",
            claimer_agent_id="new-worker",
        )
        is None
    )
    with pytest.raises(ValueError, match="not claimed"):
        store.mark_review_job_completed(job_id, claimer_agent_id="old-worker")
    assert retire(repo) == []
    with _connection(lead.task_manager.storage_settings) as conn:
        assert conn.execute(f"SELECT COUNT(*) FROM {EVENT_TABLE}").fetchone()[0] == 1
    assert "PRIVATE_FACT" not in json.dumps(repo.inspect("team"))


def test_archival_and_later_purge_retain_audit_and_enforce_retention(lead):
    store, job_id, repo = seed(lead)
    retire(repo)

    def maintain(operation, when):
        return repo.maintain(
            "team",
            [job_id],
            operation=operation,
            expected_digest=contract_sha256({"jobs": repo.selected("team", [job_id])}),
            actor_id="maintenance",
            reason="Old review; outcome unknown",
            now=when,
            retention_days=90,
        )

    assert maintain("archive", NOW) == [job_id]
    assert store.get_review_job(job_id).status == "archived"
    assert store.get_review_job(job_id).source_payload["facts"] == ["PRIVATE_FACT"]
    with pytest.raises(ValueError, match="retention"):
        maintain("purge", NOW + timedelta(days=89))
    assert maintain("purge", NOW + timedelta(days=90)) == [job_id]
    assert store.get_review_job(job_id) is None
    with _connection(lead.task_manager.storage_settings) as conn:
        assert [
            row[0]
            for row in conn.execute(
                f"SELECT to_status FROM {EVENT_TABLE} ORDER BY created_at, CASE to_status WHEN 'expired' THEN 0 WHEN 'archived' THEN 1 ELSE 2 END"
            ).fetchall()
        ] == ["expired", "archived", "purged"]


def test_archive_checks_exact_state_and_preserves_entire_batch_on_error(lead):
    store, job_id, repo = seed(lead)
    _, active, _ = seed(lead, expiry=(NOW + timedelta(days=1)).isoformat())
    retire(repo)
    ids = [job_id, active]
    with pytest.raises(ValueError, match="Only expired"):
        repo.maintain(
            "team",
            ids,
            operation="archive",
            expected_digest=contract_sha256({"jobs": repo.selected("team", ids)}),
            actor_id="agent",
            reason="Review",
            now=NOW,
            retention_days=90,
        )
    assert store.get_review_job(job_id).status == "expired"
    with pytest.raises(ValueError, match="state changed"):
        repo.maintain(
            "team",
            [job_id],
            operation="archive",
            expected_digest="stale",
            actor_id="agent",
            reason="Review",
            now=NOW,
            retention_days=90,
        )
    with pytest.raises(ValueError, match="this team"):
        repo.selected("other", [job_id])


def test_cleanup_tools_are_system_duties_that_other_agents_need_a_grant_for():
    """Only system agents (MemReviewAgent, InternalImprovementAgent) hold them by default; purging needs full access.

    The review queue is also the team lead's and members' (like team and
    personal memory), because it shows only the task person's own jobs.
    """

    from access_catalog.catalog import load_catalog
    from custom_messages.contracts.access_v2 import AccessLevel

    catalog = load_catalog(None)
    maintenance = catalog.tools["fn:memory_review_maintenance"]

    assert tuple(maintenance.tool_sets) == ("system_duties",)
    assert tuple(catalog.tools["fn:memory_review_inspection"].tool_sets) == ("team_lead_runtime", "system_duties")
    purge = catalog.resolve_function("maintain_memory_review_jobs", {"operation": "purge"})
    archive = catalog.resolve_function("maintain_memory_review_jobs", {"operation": "archive"})
    assert (purge.level, archive.level) == (AccessLevel.FULL, AccessLevel.WRITE)


@pytest.mark.asyncio
async def test_maintenance_waits_for_no_worker_when_one_is_live_and_stops_when_none_can_start(lead, monkeypatch):
    from custom_agents import agent_instantiation_service
    from custom_agents.internal_improvement_runtime import (
        build_internal_improvement_schedule,
        prepare_internal_improvement_schedule_for_manager,
        ensure_maintenance_worker,
    )

    lead.bootstrap_config = {"canonical_user_id": "schedule-owner"}
    schedule = prepare_internal_improvement_schedule_for_manager(lead, build_internal_improvement_schedule(lead))
    from unittest.mock import AsyncMock

    probe = AsyncMock(side_effect=[SimpleNamespace(self_id="running-worker")])
    monkeypatch.setattr("custom_agents.delegation_runtime._probe_live_named_agent_type", probe)
    assert await ensure_maintenance_worker(lead, schedule, "due-now")
    assert lead.starts == []

    class _Refused:
        def __init__(self, agent):
            pass

        def default_idle_ttl(self, agent_type):
            return 600

        def launch(self, **kwargs):
            return SimpleNamespace(status="refused", reason="the team's worker limit is reached")

    monkeypatch.setattr(agent_instantiation_service, "AgentInstantiationService", _Refused)
    probe.side_effect = [None]
    assert not await ensure_maintenance_worker(lead, schedule, "due-now")
