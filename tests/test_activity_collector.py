"""End-to-end tests for the Rust activity collector (`ua-telemetry`) HTTP/SSE/progress parity."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import aiohttp
import pytest

from assistant_gateway.config import GatewayInstanceConfig
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.enums import TaskActivityStage, TaskActivityType
from storage.sqlite_connection import connect_sqlite
from tests.telemetry_support import (
    ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES,
    RunningTelemetryCollector,
    build_collector_env,
    run_telemetry_command,
    write_collector_manifest,
)


@pytest.fixture
def collector_config(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "user-token")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "admin-token")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "ingest-token")
    config = GatewayInstanceConfig.create(
        instance_name="collector-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Los_Angeles",
    )
    config.activity_collector.storage.sqlite.path = str(
        tmp_path / "instance" / "activity_collector.db"
    )
    config.state.storage.sqlite.path = str(tmp_path / "instance" / "manager_state.db")
    config.activity_collector.otel_trace_base_url = (
        "https://otel.example/traces/{trace_id}"
    )
    return config


def _event(
    *,
    event_id: str,
    activity_type: TaskActivityType,
    stage: TaskActivityStage,
    summary: str,
    created_at: str,
    sequence: int = 1,
    user_visible: bool = True,
    detail: str | None = None,
    objective_id: str | None = None,
    objective_title: str | None = None,
    details: dict | None = None,
) -> TaskActivityEvent:
    return TaskActivityEvent(
        activity_event_id=event_id,
        created_at=created_at,
        sequence=sequence,
        team_id="team_test",
        manager_agent_id="manager-1",
        manager_name="Manager One",
        top_level_task_id="task-top-1",
        task_id="task-top-1",
        objective_id=objective_id,
        objective_title=objective_title,
        agent_id="worker-1",
        agent_name="Worker One",
        named_agent_type="WebResearchAgent",
        activity_type=activity_type,
        stage=stage,
        summary=summary,
        detail=detail,
        user_visible=user_visible,
        trace_id="trace-1234",
        details=details or {},
    )


def test_activity_collector_requires_env_tokens(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ACTIVITY_COLLECTOR_USER_TOKEN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_USER_TOKEN_FILE", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN_FILE", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE", raising=False)
    config = GatewayInstanceConfig.create(
        instance_name="collector-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Los_Angeles",
    )
    manifest_path = write_collector_manifest(config)
    env = build_collector_env(config, manifest_path=manifest_path)

    result = run_telemetry_command(["serve"], env=env)
    assert result.returncode != 0
    assert "ACTIVITY_COLLECTOR_USER_TOKEN" in result.stderr


@pytest.mark.asyncio
async def test_activity_collector_user_and_admin_views(
    collector_config: GatewayInstanceConfig,
) -> None:
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        events = [
            _event(
                event_id="evt-1",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Subtask created and sent to WebResearchAgent.",
                detail="Search the web for current docs.",
                created_at="2026-04-22T12:00:00+00:00",
                sequence=1,
                objective_id="objective_id_docs",
                objective_title="Research docs",
            ),
            _event(
                event_id="evt-2",
                activity_type=TaskActivityType.WAITING_ON_USER,
                stage=TaskActivityStage.WAITING,
                summary="Waiting on clarification from the user.",
                detail="Need a target API version.",
                created_at="2026-04-22T12:01:00+00:00",
                sequence=2,
                objective_id="objective_id_docs",
                objective_title="Research docs",
            ),
            _event(
                event_id="evt-3",
                activity_type=TaskActivityType.RESUMED,
                stage=TaskActivityStage.RUNNING,
                summary="Clarification received; work resumed.",
                detail="The target API version is v2.",
                created_at="2026-04-22T12:02:00+00:00",
                sequence=3,
                objective_id="objective_id_docs",
                objective_title="Research docs",
            ),
            _event(
                event_id="evt-4",
                activity_type=TaskActivityType.WORKER_RECLAIMED,
                stage=TaskActivityStage.RUNNING,
                summary="Recovered work from stale worker runtime state.",
                detail="Worker reclaimed task state after a restart.",
                created_at="2026-04-22T12:03:00+00:00",
                sequence=4,
                user_visible=False,
            ),
        ]
        missing_token_response = await client.post(
            "/api/activity/batch",
            json={"events": [events[0].model_dump(mode="json")]},
        )
        bad_token_response = await client.post(
            "/api/activity/batch",
            headers={"X-Activity-Collector-Token": "wrong-token"},
            json={"events": [events[0].model_dump(mode="json")]},
        )
        shared_header_response = await client.post(
            "/api/activity/batch",
            headers={"X-Shared-Token": "ingest-token"},
            json={"events": [events[0].model_dump(mode="json")]},
        )
        dedicated_header_response = await client.post(
            "/api/activity/batch",
            headers={"X-Activity-Collector-Token": "ingest-token"},
            json={"events": []},
        )
        response = await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer ingest-token"},
            json={"events": [event.model_dump(mode="json") for event in events]},
        )
        dedicated_header_payload = await dedicated_header_response.json()
        payload = await response.json()
        assert missing_token_response.status == 401
        assert bad_token_response.status == 401
        assert shared_header_response.status == 401
        assert dedicated_header_response.status == 202
        assert dedicated_header_payload["inserted"] == 0
        assert response.status == 202
        assert payload["inserted"] == 4

        user_summary = await client.get(
            "/api/user/team-summary", headers={"Authorization": "Bearer user-token"}
        )
        user_payload = await user_summary.json()
        assert user_summary.status == 200
        assert user_payload["team"]["manager_name"] == "Manager One"
        assert user_payload["team"]["team_composition"]["TeamArchitect"] == 1
        assert user_payload["team"]["team_composition"]["WebResearchAgent"] == 1
        assert user_payload["objectives"][0]["objective_id"] == "objective_id_docs"
        assert user_payload["objectives"][0]["objective_title"] == "Research docs"
        assert (
            user_payload["tasks_in_progress"][0]["current_summary"]
            == "Clarification received; work resumed."
        )
        assert user_payload["tasks_in_progress"][0]["objective_id"] == "objective_id_docs"
        assert any(
            item["summary"] == "Subtask created and sent to WebResearchAgent."
            for item in user_payload["recent_activity"]
        )
        user_notice = next(
            item
            for item in user_payload["recent_activity"]
            if item["summary"] == "Subtask created and sent to WebResearchAgent."
        )
        assert user_notice["activity_event_id"] == "evt-1"
        assert user_notice["objective_title"] == "Research docs"
        assert "details" in user_notice
        assert user_notice["user_visible"] is True

        admin_agents = await client.get(
            "/api/admin/agents", headers={"Authorization": "Bearer admin-token"}
        )
        admin_agents_payload = await admin_agents.json()
        assert admin_agents.status == 200
        assert {agent["agent_id"] for agent in admin_agents_payload["agents"]} == {
            "manager-1",
            "worker-1",
        }

        admin_tasks = await client.get(
            "/api/admin/tasks", headers={"Authorization": "Bearer admin-token"}
        )
        admin_tasks_payload = await admin_tasks.json()
        assert (
            admin_tasks_payload["tasks"][0]["events"][-1]["trace_url"]
            == "https://otel.example/traces/trace-1234"
        )

        admin_objectives = await client.get(
            "/api/admin/objectives", headers={"Authorization": "Bearer admin-token"}
        )
        admin_objectives_payload = await admin_objectives.json()
        assert admin_objectives_payload["objectives"][0]["objective_id"] == "objective_id_docs"

        admin_health = await client.get(
            "/api/admin/health", headers={"Authorization": "Bearer admin-token"}
        )
        admin_health_payload = await admin_health.json()
        assert admin_health_payload["repository"]["total_events"] == 4
        assert admin_health_payload["collector"]["ingested_events"] == 4


@pytest.mark.asyncio
async def test_activity_collector_rejects_oversized_ingest_batch(
    collector_config: GatewayInstanceConfig,
) -> None:
    collector_config.activity_collector.batch_max_events = 1
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        events = [
            _event(
                event_id="evt-cap-1",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="One.",
                created_at="2026-04-22T12:00:00+00:00",
            ),
            _event(
                event_id="evt-cap-2",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Two.",
                created_at="2026-04-22T12:00:01+00:00",
            ),
        ]
        response = await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer ingest-token"},
            json={"events": [event.model_dump(mode="json") for event in events]},
        )

        assert response.status == 413
        assert "batch exceeds limit of 1" in await response.text()
        db_path = collector_config.activity_collector.storage.sqlite.path
        assert db_path is not None
        with connect_sqlite(db_path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM activity_events").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_activity_collector_rejects_oversized_http_body(
    collector_config: GatewayInstanceConfig,
) -> None:
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        response = await client.post(
            "/api/activity/batch",
            headers={
                "Authorization": "Bearer ingest-token",
                "Content-Type": "application/json",
            },
            data='{"events":[],"padding":"'
            + ("x" * ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES)
            + '"}',
        )

        assert response.status == 413
        db_path = collector_config.activity_collector.storage.sqlite.path
        assert db_path is not None
        with connect_sqlite(db_path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM activity_events").fetchone()[0] == 0


def _progress_event(
    *,
    event_id: str,
    activity_type: TaskActivityType,
    stage: TaskActivityStage,
    summary: str,
    created_at: str,
    sequence: int,
    top_level_task_id: str = "root-1",
    task_id: str = "root-1",
    parent_task_id: str | None = None,
    conversation_id: str | None = "conv-alice",
    agent_id: str = "manager-1",
    agent_name: str = "Lisa",
    named_agent_type: str = "TeamArchitect",
    manager_agent_id: str = "manager-1",
    user_visible: bool = True,
    details: dict | None = None,
) -> TaskActivityEvent:
    return TaskActivityEvent(
        activity_event_id=event_id,
        created_at=created_at,
        sequence=sequence,
        team_id="team_test",
        manager_agent_id=manager_agent_id,
        manager_name="Lisa",
        top_level_task_id=top_level_task_id,
        task_id=task_id,
        parent_task_id=parent_task_id,
        conversation_id=conversation_id,
        agent_id=agent_id,
        agent_name=agent_name,
        named_agent_type=named_agent_type,
        activity_type=activity_type,
        stage=stage,
        summary=summary,
        user_visible=user_visible,
        details=details or {},
    )


@pytest.mark.asyncio
async def test_thinking_events_excluded_from_team_wide_views_and_preserve_plan_progress_notices(
    collector_config: GatewayInstanceConfig,
) -> None:
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        base = datetime.now(timezone.utc) - timedelta(minutes=2)
        events = [
            _progress_event(
                event_id="evt-plan-notice",
                activity_type=TaskActivityType.PLAN_UPDATED,
                stage=TaskActivityStage.RUNNING,
                summary="Step 1 finished cleanly.",
                created_at=base.isoformat(),
                sequence=1,
                details={"notice_type": "plan_progress"},
            )
        ]
        for idx in range(40):
            events.append(
                _progress_event(
                    event_id=f"evt-think-{idx}",
                    activity_type=TaskActivityType.THINKING,
                    stage=TaskActivityStage.RUNNING,
                    summary=f"Private medical bill thought {idx}.",
                    created_at=(base + timedelta(seconds=idx + 1)).isoformat(),
                    sequence=idx + 2,
                    user_visible=(idx == 39),
                )
            )
        for offset in range(0, len(events), 20):
            ingest = await client.post(
                "/api/activity/batch",
                headers={"Authorization": "Bearer ingest-token"},
                json={
                    "events": [
                        event.model_dump(mode="json")
                        for event in events[offset : offset + 20]
                    ]
                },
            )
            assert ingest.status == 202

        team_summary = await (
            await client.get(
                "/api/user/team-summary", headers={"Authorization": "Bearer user-token"}
            )
        ).json()
        recent = await (
            await client.get(
                "/api/user/recent-activity",
                headers={"Authorization": "Bearer user-token"},
            )
        ).json()
        admin_activity = await (
            await client.get(
                "/api/admin/activity", headers={"Authorization": "Bearer admin-token"}
            )
        ).json()
        admin_agents = await (
            await client.get(
                "/api/admin/agents", headers={"Authorization": "Bearer admin-token"}
            )
        ).json()

        for item in recent["recent_activity"]:
            assert item["activity_type"] != TaskActivityType.THINKING.value
            assert "medical bill" not in item["summary"]
        assert any(
            item["activity_event_id"] == "evt-plan-notice"
            for item in recent["recent_activity"]
        )
        assert (
            team_summary["tasks_in_progress"][0]["current_summary"]
            == "Step 1 finished cleanly."
        )
        for item in admin_activity["activity"]:
            assert item["activity_type"] != TaskActivityType.THINKING.value
        for agent in admin_agents["agents"]:
            for item in agent["recent_activity"]:
                assert item["activity_type"] != TaskActivityType.THINKING.value


@pytest.mark.asyncio
async def test_conversation_progress_auth_validation_lead_filter_and_delegation_progression(
    collector_config: GatewayInstanceConfig,
) -> None:
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        unauth = await client.get(
            "/api/user/conversation-progress?top_level_task_id=root-1"
        )
        assert unauth.status == 401
        missing = await client.get(
            "/api/user/conversation-progress",
            headers={"Authorization": "Bearer user-token"},
        )
        assert missing.status == 400
        bad_limit = await client.get(
            "/api/user/conversation-progress?top_level_task_id=root-1&limit=abc",
            headers={"Authorization": "Bearer user-token"},
        )
        assert bad_limit.status == 400

        now = datetime.now(timezone.utc)
        older_root_events = [
            _progress_event(
                event_id="evt-old-root",
                activity_type=TaskActivityType.THINKING,
                stage=TaskActivityStage.RUNNING,
                summary="Old request thought that must not mix with new request.",
                created_at=(now - timedelta(minutes=10)).isoformat(),
                sequence=1,
                top_level_task_id="root-old",
                task_id="root-old",
                conversation_id="conv-alice",
                user_visible=False,
            ),
        ]
        batch_1 = [
            *older_root_events,
            _progress_event(
                event_id="evt-lead-think-1",
                activity_type=TaskActivityType.THINKING,
                stage=TaskActivityStage.RUNNING,
                summary="Breaking the task into three specialist checks.",
                created_at=(now - timedelta(seconds=30)).isoformat(),
                sequence=2,
                top_level_task_id="root-1",
                task_id="root-1",
                user_visible=False,
            ),
            _progress_event(
                event_id="evt-lead-tool-1",
                activity_type=TaskActivityType.TOOL_PHASE,
                stage=TaskActivityStage.RUNNING,
                summary="Inspecting codebase.",
                created_at=(now - timedelta(seconds=28)).isoformat(),
                sequence=3,
                top_level_task_id="root-1",
                task_id="root-1",
                details={"tool_name": "read_file"},
            ),
            _progress_event(
                event_id="evt-del-1",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Subtask created and sent to WebResearchAgent.",
                created_at=(now - timedelta(seconds=25)).isoformat(),
                sequence=4,
                top_level_task_id="root-1",
                task_id="child-1",
                parent_task_id="root-1",
                details={"subtask_id": "child-1", "to_named_agent_type": "WebResearchAgent"},
            ),
            _progress_event(
                event_id="evt-del-2",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Subtask created and sent to CodeAgent.",
                created_at=(now - timedelta(seconds=24)).isoformat(),
                sequence=5,
                top_level_task_id="root-1",
                task_id="child-2",
                parent_task_id="root-1",
                details={"subtask_id": "child-2", "to_named_agent_type": "CodeAgent"},
            ),
            _progress_event(
                event_id="evt-del-3",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Subtask created and sent to AnalystAgent.",
                created_at=(now - timedelta(seconds=23)).isoformat(),
                sequence=6,
                top_level_task_id="root-1",
                task_id="child-3",
                parent_task_id="root-1",
                details={"subtask_id": "child-3", "to_named_agent_type": "AnalystAgent"},
            ),
            _progress_event(
                event_id="evt-worker-tool",
                activity_type=TaskActivityType.TOOL_PHASE,
                stage=TaskActivityStage.RUNNING,
                summary="Worker internal secret step.",
                created_at=(now - timedelta(seconds=22)).isoformat(),
                sequence=7,
                top_level_task_id="root-1",
                task_id="child-1",
                parent_task_id="root-1",
                agent_id="worker-1",
                agent_name="Worker One",
                named_agent_type="WebResearchAgent",
            ),
            _progress_event(
                event_id="evt-worker-subdel",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Worker sub-delegated to helper.",
                created_at=(now - timedelta(seconds=21)).isoformat(),
                sequence=8,
                top_level_task_id="root-1",
                task_id="grandchild-1",
                parent_task_id="child-1",
                agent_id="worker-1",
                agent_name="Worker One",
                named_agent_type="WebResearchAgent",
                details={"subtask_id": "grandchild-1"},
            ),
            _progress_event(
                event_id="evt-lead-takeover",
                activity_type=TaskActivityType.WAITING_ON_AGENT,
                stage=TaskActivityStage.WAITING,
                summary="Waiting for specialist responses.",
                created_at=(now - timedelta(seconds=20)).isoformat(),
                sequence=9,
                top_level_task_id="root-1",
                task_id="root-1",
                agent_id="manager-replacement-2",
                manager_agent_id="manager-1",
            ),
        ]
        await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer ingest-token"},
            json={"events": [event.model_dump(mode="json") for event in batch_1]},
        )

        resp0 = await client.get(
            "/api/user/conversation-progress?top_level_task_id=root-1",
            headers={"Authorization": "Bearer user-token"},
        )
        assert resp0.status == 200
        assert resp0.headers.get("Cache-Control") == "no-store"
        data0 = await resp0.json()
        assert data0["top_level_task_id"] == "root-1"
        assert data0["delegated_total"] == 3
        assert data0["delegated_responded"] == 0
        step_ids = [step["id"] for step in data0["steps"]]
        assert "evt-lead-think-1" in step_ids
        assert "evt-lead-tool-1" in step_ids
        assert "evt-del-1" in step_ids
        assert "evt-lead-takeover" in step_ids
        assert "evt-worker-tool" not in step_ids
        assert "evt-worker-subdel" not in step_ids
        assert "evt-old-root" not in step_ids

        batch_2 = [
            _progress_event(
                event_id="evt-child-1-done-worker",
                activity_type=TaskActivityType.COMPLETED,
                stage=TaskActivityStage.COMPLETED,
                summary="Task completed.",
                created_at=(now - timedelta(seconds=15)).isoformat(),
                sequence=10,
                top_level_task_id="root-1",
                task_id="child-1",
                parent_task_id="root-1",
                agent_id="worker-1",
                named_agent_type="WebResearchAgent",
            ),
            _progress_event(
                event_id="evt-child-1-done-lead",
                activity_type=TaskActivityType.COMPLETED,
                stage=TaskActivityStage.COMPLETED,
                summary="Task completed.",
                created_at=(now - timedelta(seconds=14)).isoformat(),
                sequence=11,
                top_level_task_id="root-1",
                task_id="child-1",
                parent_task_id="root-1",
            ),
        ]
        await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer ingest-token"},
            json={"events": [event.model_dump(mode="json") for event in batch_2]},
        )
        data1 = await (
            await client.get(
                "/api/user/conversation-progress?top_level_task_id=root-1",
                headers={"Authorization": "Bearer user-token"},
            )
        ).json()
        assert data1["delegated_total"] == 3
        assert data1["delegated_responded"] == 1

        batch_3 = [
            _progress_event(
                event_id="evt-grandchild-done",
                activity_type=TaskActivityType.COMPLETED,
                stage=TaskActivityStage.COMPLETED,
                summary="Task completed.",
                created_at=(now - timedelta(seconds=10)).isoformat(),
                sequence=12,
                top_level_task_id="root-1",
                task_id="grandchild-1",
                parent_task_id="child-1",
                agent_id="worker-2",
                named_agent_type="HelperAgent",
            ),
            _progress_event(
                event_id="evt-child-2-failed",
                activity_type=TaskActivityType.FAILED,
                stage=TaskActivityStage.FAILED,
                summary="Task failed.",
                created_at=(now - timedelta(seconds=9)).isoformat(),
                sequence=13,
                top_level_task_id="root-1",
                task_id="child-2",
                parent_task_id="root-1",
            ),
            _progress_event(
                event_id="evt-child-3-cancelled",
                activity_type=TaskActivityType.CANCELLED,
                stage=TaskActivityStage.CANCELLED,
                summary="Task cancelled.",
                created_at=(now - timedelta(seconds=8)).isoformat(),
                sequence=14,
                top_level_task_id="root-1",
                task_id="child-3",
                parent_task_id="root-1",
            ),
        ]
        await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer ingest-token"},
            json={"events": [event.model_dump(mode="json") for event in batch_3]},
        )
        data3 = await (
            await client.get(
                "/api/user/conversation-progress?top_level_task_id=root-1",
                headers={"Authorization": "Bearer user-token"},
            )
        ).json()
        assert data3["delegated_total"] == 3
        assert data3["delegated_responded"] == 3

        by_conv = await (
            await client.get(
                "/api/user/conversation-progress?conversation_id=conv-alice",
                headers={"Authorization": "Bearer user-token"},
            )
        ).json()
        assert by_conv["top_level_task_id"] == "root-1"
        assert by_conv["delegated_total"] == 3
        assert by_conv["delegated_responded"] == 3
        assert all(step["id"] != "evt-old-root" for step in by_conv["steps"])

        other_conv = await (
            await client.get(
                "/api/user/conversation-progress?conversation_id=conv-bob",
                headers={"Authorization": "Bearer user-token"},
            )
        ).json()
        assert other_conv["top_level_task_id"] is None
        assert other_conv["steps"] == []
        assert other_conv["delegated_total"] == 0


async def _read_next_sse_data_line(
    resp: aiohttp.ClientResponse, *, timeout: float
) -> str | None:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return None
        try:
            raw = await asyncio.wait_for(resp.content.readline(), timeout=remaining)
        except TimeoutError:
            return None
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith("data:"):
            return line[5:].strip()


@pytest.mark.asyncio
async def test_conversation_progress_survives_hundreds_of_worker_events_and_skips_thinking_sse_refresh(
    collector_config: GatewayInstanceConfig,
) -> None:
    collector_config.activity_collector.batch_max_events = 500
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        async with (
            client.get(
                "/api/stream/user", headers={"Authorization": "Bearer user-token"}
            ) as user_sse,
            client.get(
                "/api/stream/admin", headers={"Authorization": "Bearer admin-token"}
            ) as admin_sse,
        ):
            assert user_sse.status == 200
            assert admin_sse.status == 200
            assert await _read_next_sse_data_line(user_sse, timeout=2.0) == '{"type":"ready"}'
            assert await _read_next_sse_data_line(admin_sse, timeout=2.0) == '{"type":"ready"}'

            base = datetime.now(timezone.utc) - timedelta(minutes=5)
            think_only = _progress_event(
                event_id="evt-flood-think",
                activity_type=TaskActivityType.THINKING,
                stage=TaskActivityStage.RUNNING,
                summary="Planning parallel work for three specialists.",
                created_at=base.isoformat(),
                sequence=1,
                top_level_task_id="root-flood",
                task_id="root-flood",
                conversation_id="conv-flood",
                user_visible=False,
            )
            r_think = await client.post(
                "/api/activity/events",
                headers={"Authorization": "Bearer ingest-token"},
                json=think_only.model_dump(mode="json"),
            )
            assert r_think.status == 202
            assert await _read_next_sse_data_line(user_sse, timeout=0.15) is None
            assert await _read_next_sse_data_line(admin_sse, timeout=0.15) is None

            think_batch_item = _progress_event(
                event_id="evt-flood-think-batch",
                activity_type=TaskActivityType.THINKING,
                stage=TaskActivityStage.RUNNING,
                summary="Confirming worker assignments before delegating.",
                created_at=(base + timedelta(milliseconds=500)).isoformat(),
                sequence=2,
                top_level_task_id="root-flood",
                task_id="root-flood",
                conversation_id="conv-flood",
                user_visible=False,
            )
            r_think_batch = await client.post(
                "/api/activity/batch",
                headers={"Authorization": "Bearer ingest-token"},
                json={"events": [think_batch_item.model_dump(mode="json")]},
            )
            assert r_think_batch.status == 202
            assert await _read_next_sse_data_line(user_sse, timeout=0.15) is None
            assert await _read_next_sse_data_line(admin_sse, timeout=0.15) is None

            lead_and_children = [
                _progress_event(
                    event_id=f"evt-flood-del-{idx}",
                    activity_type=TaskActivityType.DELEGATED,
                    stage=TaskActivityStage.DELEGATING,
                    summary=f"Subtask created and sent to Worker{idx}.",
                    created_at=(base + timedelta(seconds=idx + 1)).isoformat(),
                    sequence=idx + 2,
                    top_level_task_id="root-flood",
                    task_id=f"child-flood-{idx}",
                    parent_task_id="root-flood",
                    conversation_id="conv-flood",
                    details={"subtask_id": f"child-flood-{idx}"},
                )
                for idx in range(3)
            ] + [
                _progress_event(
                    event_id="evt-flood-wait",
                    activity_type=TaskActivityType.WAITING_ON_AGENT,
                    stage=TaskActivityStage.WAITING,
                    summary="Waiting for 3 specialists.",
                    created_at=(base + timedelta(seconds=5)).isoformat(),
                    sequence=5,
                    top_level_task_id="root-flood",
                    task_id="root-flood",
                    conversation_id="conv-flood",
                ),
                _progress_event(
                    event_id="evt-flood-child0-done",
                    activity_type=TaskActivityType.COMPLETED,
                    stage=TaskActivityStage.COMPLETED,
                    summary="Task completed.",
                    created_at=(base + timedelta(seconds=6)).isoformat(),
                    sequence=6,
                    top_level_task_id="root-flood",
                    task_id="child-flood-0",
                    parent_task_id="root-flood",
                    conversation_id="conv-flood",
                    agent_id="worker-0",
                    named_agent_type="WebResearchAgent",
                ),
            ]
            r_lead = await client.post(
                "/api/activity/batch",
                headers={"Authorization": "Bearer ingest-token"},
                json={"events": [event.model_dump(mode="json") for event in lead_and_children]},
            )
            assert r_lead.status == 202
            user_refresh = await _read_next_sse_data_line(user_sse, timeout=2.0)
            admin_refresh = await _read_next_sse_data_line(admin_sse, timeout=2.0)
            assert user_refresh is not None and '"type":"refresh"' in user_refresh
            assert admin_refresh is not None and '"type":"refresh"' in admin_refresh

            worker_flood = [
                _progress_event(
                    event_id=f"evt-worker-flood-{idx}",
                    activity_type=TaskActivityType.TOOL_PHASE,
                    stage=TaskActivityStage.RUNNING,
                    summary=f"Worker tool phase {idx}.",
                    created_at=(base + timedelta(seconds=10 + idx * 0.1)).isoformat(),
                    sequence=10 + idx,
                    top_level_task_id="root-flood",
                    task_id="child-flood-1",
                    parent_task_id="root-flood",
                    conversation_id="conv-flood",
                    agent_id="worker-1",
                    named_agent_type="WebResearchAgent",
                )
                for idx in range(420)
            ]
            r_flood = await client.post(
                "/api/activity/batch",
                headers={"Authorization": "Bearer ingest-token"},
                json={"events": [event.model_dump(mode="json") for event in worker_flood]},
            )
            assert r_flood.status == 202

            resp = await client.get(
                "/api/user/conversation-progress?top_level_task_id=root-flood",
                headers={"Authorization": "Bearer user-token"},
            )
            assert resp.status == 200
            payload = await resp.json()
            assert payload["delegated_total"] == 3
            assert payload["delegated_responded"] == 1
            step_ids = [step["id"] for step in payload["steps"]]
            assert "evt-flood-think" in step_ids
            assert "evt-flood-del-0" in step_ids
            assert "evt-flood-del-1" in step_ids
            assert "evt-flood-del-2" in step_ids
            assert "evt-flood-wait" in step_ids
            assert all(not sid.startswith("evt-worker-flood-") for sid in step_ids)


@pytest.mark.asyncio
async def test_conversation_progress_collapses_consecutive_waiting_on_agent_preserving_earliest_timestamp(
    collector_config: GatewayInstanceConfig,
) -> None:
    """Consecutive waiting_on_agent duplicates collapse to the earliest step & timestamp."""

    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        base = datetime(2026, 12, 13, 4, 0, 0, tzinfo=timezone.utc)
        events = [
            _progress_event(
                event_id="evt-dedup-del",
                activity_type=TaskActivityType.DELEGATED,
                stage=TaskActivityStage.DELEGATING,
                summary="Delegated task to specialist.",
                created_at=base.isoformat(),
                sequence=1,
                top_level_task_id="root-dedup",
                task_id="child-dedup-1",
                parent_task_id="root-dedup",
                conversation_id="conv-dedup",
            ),
            _progress_event(
                event_id="evt-dedup-wait-1",
                activity_type=TaskActivityType.WAITING_ON_AGENT,
                stage=TaskActivityStage.WAITING,
                summary="Waiting on delegated work to complete.",
                created_at=(base + timedelta(seconds=2)).isoformat(),
                sequence=2,
                top_level_task_id="root-dedup",
                task_id="root-dedup",
                conversation_id="conv-dedup",
            ),
            _progress_event(
                event_id="evt-dedup-wait-2",
                activity_type=TaskActivityType.WAITING_ON_AGENT,
                stage=TaskActivityStage.WAITING,
                summary="Waiting on delegated work to complete.",
                created_at=(base + timedelta(seconds=9)).isoformat(),
                sequence=3,
                top_level_task_id="root-dedup",
                task_id="root-dedup",
                conversation_id="conv-dedup",
            ),
            _progress_event(
                event_id="evt-dedup-resumed",
                activity_type=TaskActivityType.RESUMED,
                stage=TaskActivityStage.RUNNING,
                summary="Task resumed after a blocking wait.",
                created_at=(base + timedelta(seconds=30)).isoformat(),
                sequence=4,
                top_level_task_id="root-dedup",
                task_id="root-dedup",
                conversation_id="conv-dedup",
            ),
            _progress_event(
                event_id="evt-dedup-wait-3",
                activity_type=TaskActivityType.WAITING_ON_AGENT,
                stage=TaskActivityStage.WAITING,
                summary="Waiting on delegated work to complete.",
                created_at=(base + timedelta(seconds=45)).isoformat(),
                sequence=5,
                top_level_task_id="root-dedup",
                task_id="root-dedup",
                conversation_id="conv-dedup",
            ),
        ]
        r = await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer ingest-token"},
            json={"events": [event.model_dump(mode="json") for event in events]},
        )
        assert r.status == 202

        progress = await (
            await client.get(
                "/api/user/conversation-progress?conversation_id=conv-dedup&top_level_task_id=root-dedup&limit=30",
                headers={"Authorization": "Bearer user-token"},
            )
        ).json()
        assert [step["id"] for step in progress["steps"]] == [
            "evt-dedup-del",
            "evt-dedup-wait-1",
            "evt-dedup-resumed",
            "evt-dedup-wait-3",
        ]
        assert progress["steps"][1]["created_at"] == (base + timedelta(seconds=2)).isoformat()
        assert progress["steps"][3]["created_at"] == (base + timedelta(seconds=45)).isoformat()
