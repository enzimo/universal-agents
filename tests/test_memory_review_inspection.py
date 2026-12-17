import json
import logging
from types import SimpleNamespace

import pytest

from custom_agents.memory_review_store import MemoryReviewStore
from custom_tools.providers.memory_review_inspection import (
    get_memory_review_job,
    list_pending_memory_review_jobs,
)
from tests.task_work_support import set_agent_ref
from storage.config import resolve_storage_settings
from tests.change_approval_support import SignedTaskManager, use_signed_contexts
from custom_agents.agent_runtime_state import AgentStoreRegistry

PERSON = "alice"
OTHER_PERSON = "bob"


@pytest.fixture
def reviews(tmp_path, monkeypatch):
    use_signed_contexts(monkeypatch)
    path = tmp_path / "reviews.db"
    store = MemoryReviewStore(str(path), logger=logging.getLogger("test"))
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    set_agent_ref(
        SimpleNamespace(
            id="worker",
            team_id="team",
            named_agent_type="MemReviewAgent",
            # The task works for alice (a member), from its signed context.
            task_manager=SignedTaskManager(team_id="team", person_id=PERSON, storage_settings=storage, roles=("member",)),
            authorization_config={"enabled": False},
            stores=AgentStoreRegistry(memory_review_store=store),
        )
    )
    yield store, path
    set_agent_ref(None)


def enqueue(store, index, team="team", role="MemReviewAgent", person=PERSON):
    return store.enqueue_review_job(
        owner_team_id=team,
        owner_named_agent_type=role,
        task_id=f"task_{index}",
        conversation_id="conversation",
        turn_index=index,
        source_payload={"canonical_user_id": person, "text": "private source " * 10000},
    )


def test_exact_inspection_is_bounded_private_and_does_not_claim(reviews):
    store, _ = reviews
    job = enqueue(store, 1)
    other = enqueue(store, 2, team="other")
    wrong_role = enqueue(store, 3, role="OtherAgent")
    someone_elses = enqueue(store, 4, person=OTHER_PERSON)
    denied = json.loads(get_memory_review_job("missing"))
    assert json.loads(get_memory_review_job(other.review_job_id)) == denied
    assert json.loads(get_memory_review_job(wrong_role.review_job_id)) == denied
    assert json.loads(get_memory_review_job(someone_elses.review_job_id)) == denied
    first = json.loads(get_memory_review_job(job.review_job_id, max_chars=999999))
    assert len(first["detail"]["text"]) == 4000
    second = json.loads(
        get_memory_review_job(job.review_job_id, offset=first["detail"]["next_offset"])
    )
    assert first["detail"]["sha256"] == second["detail"]["sha256"]
    assert store.get_review_job(job.review_job_id).status == "queued"
    assert "error" in json.loads(get_memory_review_job(job.review_job_id, offset=-1))
    assert "error" in json.loads(list_pending_memory_review_jobs(limit=0))


def test_work_for_no_person_sees_no_review_jobs(reviews, tmp_path):
    store, _ = reviews
    job = enqueue(store, 1)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    set_agent_ref(
        SimpleNamespace(
            id="worker",
            team_id="team",
            named_agent_type="MemReviewAgent",
            task_manager=SignedTaskManager(team_id="team", person_id=None, storage_settings=storage, roles=()),
            authorization_config={"enabled": False},
            stores=AgentStoreRegistry(memory_review_store=store),
        )
    )

    assert json.loads(list_pending_memory_review_jobs())["jobs"] == []
    assert "error" in json.loads(get_memory_review_job(job.review_job_id))
