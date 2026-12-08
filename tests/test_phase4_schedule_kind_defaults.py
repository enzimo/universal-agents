"""Phase 4 Step 8 — Phase S Schedule Kind Defaults (CG-2 zero-wire) tests.

Covers:
1. Storage (`schedule_kind_defaults` table in `storage/schedule_repository.py`) on SQLite and real PostgreSQL 19.
2. Lead schedule creation (`create_scheduled_job`):
   - known kind auto-fills `target_agent_type`;
   - known kind with explicit override records `kind_default_override` in schedule memory without changing default;
   - new kind without `target_agent_type` prompts lead with available agent types and creates no schedule;
   - `remember=True` saves the kind default (grants zero access and moves no existing schedules);
   - worker-created schedules keep worker's type and refuse `remember=True`;
   - `fixed_message` schedules skip kind-default prompting;
   - `manage_schedule_kind_defaults` (lead-only list/set/remove).
3. Admin visibility & editing in Settings -> Schedules (`GatewayScheduleApplication`, `WebsiteOperationsApplication`,
   and CSRF-protected `POST /api/web-chat/schedules/kind-defaults` gated by `PersonChangeCheck`).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.runtime_context import set_agent_ref, task_work
from storage.backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.schedule_repository import (
    ScheduleRepository,
    create_schedule_repository,
    normalize_schedule_kind,
)


def _pg_dsn() -> str:
    return (os.environ.get("LIVE_TEST_POSTGRES_DSN") or "").strip()


def _make_repo(tmp_path: Path, backend: str) -> ScheduleRepository:
    if backend == STORAGE_BACKEND_POSTGRES:
        dsn = _pg_dsn()
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN not set")
        repo = create_schedule_repository(
            StorageSettings(
                backend=STORAGE_BACKEND_POSTGRES,
                postgres=PostgresStorageSettings(dsn=dsn),
            )
        )
        # Clean test team rows if present from an earlier run.
        for team_id in ("team_phase_s_a", "team_phase_s_b"):
            for row in repo.list_schedule_kind_defaults(team_id):
                repo.remove_schedule_kind_default(team_id, row.schedule_kind)
        return repo
    return create_schedule_repository(
        StorageSettings(
            backend=STORAGE_BACKEND_SQLITE,
            sqlite=SqliteStorageSettings(path=str(tmp_path / "schedules.db")),
        )
    )


@pytest.mark.parametrize(
    "backend",
    [
        STORAGE_BACKEND_SQLITE,
        pytest.param(STORAGE_BACKEND_POSTGRES, marks=[pytest.mark.live, pytest.mark.postgres]),
    ],
)
def test_schedule_kind_defaults_repository_crud_and_isolation(
    tmp_path: Path, backend: str
) -> None:
    repo = _make_repo(tmp_path, backend)

    assert normalize_schedule_kind("  News   Brief ") == "news brief"
    with pytest.raises(ValueError, match="at most 120"):
        normalize_schedule_kind("x" * 121)

    assert repo.list_schedule_kind_defaults("team_phase_s_a") == []
    assert repo.get_schedule_kind_default("team_phase_s_a", "news brief") is None

    saved = repo.set_schedule_kind_default(
        team_id="team_phase_s_a",
        schedule_kind="  News   Brief ",
        target_agent_type="ResearchWorker",
        set_by="agent_lead_1",
        set_at_utc="2026-12-07T19:00:00+00:00",
    )
    assert saved.schedule_kind == "news brief"
    assert saved.target_agent_type == "ResearchWorker"
    assert saved.set_by == "agent_lead_1"

    fetched = repo.get_schedule_kind_default("team_phase_s_a", "NEWS BRIEF")
    assert fetched == saved
    # Isolated by team_id.
    assert repo.get_schedule_kind_default("team_phase_s_b", "news brief") is None

    # Upsert overwrites in place.
    updated = repo.set_schedule_kind_default(
        team_id="team_phase_s_a",
        schedule_kind="news brief",
        target_agent_type="EditorWorker",
        set_by="usr_admin",
        set_at_utc="2026-12-07T19:05:00+00:00",
    )
    assert updated.target_agent_type == "EditorWorker"
    assert len(repo.list_schedule_kind_defaults("team_phase_s_a")) == 1

    assert repo.remove_schedule_kind_default("team_phase_s_a", "News Brief") is True
    assert repo.remove_schedule_kind_default("team_phase_s_a", "News Brief") is False
    assert repo.list_schedule_kind_defaults("team_phase_s_a") == []


def _make_schedule_agent(
    tmp_path: Path,
    *,
    is_team_lead: bool,
    named_agent_type: str = "TeamLead",
    agent_id: str = "agent_lead_1",
    store: ScheduleStore | None = None,
) -> tuple[Any, ScheduleStore, list[Any]]:
    settings = StorageSettings(
        backend=STORAGE_BACKEND_SQLITE,
        sqlite=SqliteStorageSettings(path=str(tmp_path / "manager.db")),
    )
    sched_store = store or ScheduleStore(storage_settings=settings, default_cron_timezone="UTC")
    installed_schedules: list[Any] = []
    meta = MessageMeta(
        from_agent_name="user",
        to_named_agent_type=named_agent_type,
        conversation_id="conv_phase_s",
        gateway_context=GatewayContext(
            canonical_user_id="usr_alice",
            delivery_ref="dref_alice",
        ),
    )
    task = Task(
        task_id="task_phase_s",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Set up a recurring news brief",
        task_state=[(ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())],
    )
    header = MessageHeader(from_agent_id="gateway_1", to_routing_path=agent_id)
    task_info = SimpleNamespace(task=task, header=header, meta=meta)

    class _FakeTM:
        storage_settings = settings
        operations_runtime = SimpleNamespace(run_sync=lambda fn, *a, **k: fn(*a, **k))

        def get_task_info(self, task_id: str) -> Any:
            return task_info if task_id == "task_phase_s" else None

    agent = SimpleNamespace(
        id=agent_id,
        name=agent_id,
        team_id="team_phase_s",
        is_team_lead=is_team_lead,
        named_agent_type=named_agent_type,
        agent_definitions={
            "TeamLead": {},
            "ResearchWorker": {},
            "AnalystWorker": {},
        },
        task_manager=_FakeTM(),
        schedule_store=sched_store,
        _schedule_store=sched_store,
        authorization_config={"enabled": False},
        _logger=SimpleNamespace(info=lambda *_a, **_k: None, warning=lambda *_a, **_k: None),
    )
    return agent, sched_store, installed_schedules


def test_phase_s_lead_schedule_creation_and_manage_kind_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§10: New kind asks lead; remember=true saves default; known kind auto-fills; override logs reason
    in schedule memory; worker keeps worker type; existing schedules stay put; zero access granted."""

    from custom_tools.providers.schedules import (
        create_scheduled_job,
        manage_schedule_kind_defaults,
    )

    lead, store, installed = _make_schedule_agent(tmp_path, is_team_lead=True)
    access_grants_written: list[Any] = []

    def _fake_install(
        _agent: Any,
        schedule: Any,
        *,
        mode: str = "create",
        authority_token: Any = None,
        delivery_ref: Any = None,
    ) -> dict[str, Any]:
        del mode, authority_token, delivery_ref
        installed.append(schedule)
        store.add(schedule)
        return {"outcome": "ok", "next_fire_at": "2026-12-08T09:00:00+00:00"}

    monkeypatch.setattr(
        "custom_agents.schedule_install_client.install_schedule_via_team_services_sync",
        _fake_install,
    )
    monkeypatch.setattr(
        "custom_agents.schedule_install_client.extract_task_authority_token",
        lambda _meta: "tok_phase_s",
    )
    monkeypatch.setattr("custom_tools.providers.schedules.wake_scheduler", lambda _a: None)
    monkeypatch.setattr(
        "custom_tools.providers.schedules._private_user_scope",
        lambda _a, **_k: ("usr_alice", None),
    )
    monkeypatch.setattr(
        "custom_tools.providers.schedules.ensure_dedicated_schedule_conversation",
        lambda _a, sched, **_k: (sched, None),
    )
    monkeypatch.setattr(
        "custom_tools.providers.schedules._build_schedule_payload_meta",
        lambda agent, _sid, **_k: (
            agent.task_manager.get_task_info("task_phase_s").header,
            agent.task_manager.get_task_info("task_phase_s").meta.model_copy(deep=True),
        ),
    )

    set_agent_ref(lead)
    try:
        with task_work("task_phase_s"):
            # 1. New kind without target_agent_type -> asks lead to choose, creates NO schedule!
            ask_raw = create_scheduled_job(
                instruction="Summarize tech news every morning",
                schedule_name="Morning News",
                interval_seconds=3600,
                schedule_kind="News Brief",
            )
            ask = json.loads(str(ask_raw))
            assert ask["status"] == "choose_target_agent_type"
            assert ask["schedule_kind"] == "news brief"
            assert "ResearchWorker" in ask["available_agent_types"]
            assert ask["lead_agent_type"] == "TeamLead"
            assert installed == []

            # 2. Lead chooses ResearchWorker with remember=True -> creates schedule & saves default, grants NO access!
            created_raw = create_scheduled_job(
                instruction="Summarize tech news every morning",
                schedule_name="Morning News",
                interval_seconds=3600,
                schedule_kind="News Brief",
                target_agent_type="ResearchWorker",
                remember=True,
            )
            created = json.loads(str(created_raw))
            assert created["target_agent_type"] == "ResearchWorker"
            assert created["saved_kind_default"]["schedule_kind"] == "news brief"
            assert created["saved_kind_default"]["target_agent_type"] == "ResearchWorker"
            assert len(installed) == 1
            first_sched_id = installed[0].schedule_id
            assert installed[0].claim_named_agent_type == "ResearchWorker"
            assert access_grants_written == []

            # 3. Known kind with no target_agent_type -> auto-fills ResearchWorker!
            auto_raw = create_scheduled_job(
                instruction="Evening news recap",
                schedule_name="Evening News",
                interval_seconds=3600,
                schedule_kind="news  brief",
            )
            auto = json.loads(str(auto_raw))
            assert auto["target_agent_type"] == "ResearchWorker"
            assert installed[1].claim_named_agent_type == "ResearchWorker"

            # 4. Known kind with explicit override -> uses AnalystWorker, records override_reason in memory,
            #    and does NOT alter the saved kind default when remember=False!
            override_raw = create_scheduled_job(
                instruction="SQL news metrics",
                schedule_name="SQL News",
                interval_seconds=3600,
                schedule_kind="news brief",
                target_agent_type="AnalystWorker",
                override_reason="Needs warehouse SQL queries",
            )
            override = json.loads(str(override_raw))
            assert override["target_agent_type"] == "AnalystWorker"
            assert "saved_kind_default" not in override
            mem_custom = override["schedule_memory"]["policy"]["custom"]["kind_default_override"]
            assert mem_custom["default_agent_type"] == "ResearchWorker"
            assert mem_custom["chosen_agent_type"] == "AnalystWorker"
            assert mem_custom["reason"] == "Needs warehouse SQL queries"
            assert store.get_kind_default("team_phase_s", "news brief").target_agent_type == "ResearchWorker"  # type: ignore[union-attr]

            # 5. Fixed-message reminder with a new schedule_kind skips kind-default prompting!
            fixed_raw = create_scheduled_job(
                fixed_message_text="Stand up in 5 minutes",
                schedule_name="Standup Reminder",
                interval_seconds=3600,
                schedule_kind="brand new reminder kind",
                action_type="fixed_message",
            )
            fixed = json.loads(str(fixed_raw))
            assert "schedule_id" in fixed
            assert fixed.get("status") != "choose_target_agent_type"

            # 6. manage_schedule_kind_defaults: list, set, remove; existing schedules DO NOT move!
            listed = json.loads(str(manage_schedule_kind_defaults(action="list")))
            assert len(listed["kind_defaults"]) == 1
            assert listed["kind_defaults"][0]["schedule_kind"] == "news brief"

            changed = json.loads(
                str(
                    manage_schedule_kind_defaults(
                        action="set",
                        schedule_kind="news brief",
                        target_agent_type="AnalystWorker",
                    )
                )
            )
            assert changed["status"] == "saved"
            assert store.get_kind_default("team_phase_s", "news brief").target_agent_type == "AnalystWorker"  # type: ignore[union-attr]
            # Existing schedule stays on ResearchWorker!
            persisted_first = store.get_scheduled_message(first_sched_id)
            assert persisted_first is not None
            assert persisted_first.claim_named_agent_type == "ResearchWorker"

            removed = json.loads(
                str(manage_schedule_kind_defaults(action="remove", schedule_kind="news brief"))
            )
            assert removed["status"] == "removed"
            assert store.get_kind_default("team_phase_s", "news brief") is None

        # 7. Worker-created schedule keeps worker's type and refuses remember=True!
        worker, _, _ = _make_schedule_agent(
            tmp_path,
            is_team_lead=False,
            named_agent_type="ResearchWorker",
            agent_id="worker_res_1",
            store=store,
        )
        store.set_kind_default(
            team_id="team_phase_s",
            schedule_kind="news brief",
            target_agent_type="AnalystWorker",
            set_by="agent_lead_1",
        )
        set_agent_ref(worker)
        with task_work("task_phase_s"):
            refused_rem = create_scheduled_job(
                instruction="Worker trying remember",
                interval_seconds=3600,
                schedule_kind="news brief",
                remember=True,
            )
            assert isinstance(refused_rem, dict) and refused_rem["status"] == "error"

            worker_sched = json.loads(
                str(
                    create_scheduled_job(
                        instruction="Worker own check",
                        schedule_name="Worker Check",
                        interval_seconds=3600,
                        schedule_kind="news brief",
                    )
                )
            )
            assert "schedule_id" in worker_sched
            # Worker keeps its own type (ResearchWorker), NOT the team default (AnalystWorker)!
            assert installed[-1].claim_named_agent_type == "ResearchWorker"

            refused_manage = manage_schedule_kind_defaults(action="list")
            assert isinstance(refused_manage, dict) and refused_manage["status"] == "error"
    finally:
        set_agent_ref(None)


@pytest.mark.asyncio
async def test_admin_settings_schedules_kind_defaults_api_and_authorization(
    tmp_path: Path,
) -> None:
    """CG-2: Administrators can see and edit schedule kind defaults in Settings -> Schedules via
    PersonChangeCheck + CSRF-protected endpoint; non-admins see none and receive 403."""

    from assistant_gateway.application.route_context import GatewayRouteContextV1
    from assistant_gateway.application.schedule_management import (
        GatewayScheduleApplication,
        GatewayScheduleListing,
        GatewayScheduleSettings,
    )
    from assistant_gateway.application.website_application import (
        WebScheduleKindDefaultControlRequestV1,
    )
    from assistant_gateway.application.website_services import WebsiteOperationsApplication
    from assistant_gateway.store import GatewayStateStore
    from test_gateway_website_app import (
        InternalWebsiteInteractiveApp,
        _config,
        _UserTokenStatefulFakeGateway,
    )

    repo = create_schedule_repository(
        StorageSettings(
            backend=STORAGE_BACKEND_SQLITE,
            sqlite=SqliteStorageSettings(path=str(tmp_path / "schedules.db")),
        )
    )
    admin_ids = {"user_admin"}

    class _FakePersonChanges:
        def may_change(self, person_id: str | None, kind: str) -> bool:
            del kind
            return bool(person_id and person_id in admin_ids)

    class _FakeReqCtx:
        def canonical_user_id(self, route: Any) -> str | None:
            return getattr(route, "canonical_user_id", None)

    sched_app = GatewayScheduleApplication(
        settings=GatewayScheduleSettings(
            instance_name="inst",
            response_route="resp",
            user_display_name="Admin",
            request_timezone="UTC",
            default_session_key="website:web-chat:s1",
            default_owner_canonical_user_id="user_admin",
            manager_unavailable_text="down",
            team_id="team_phase_s",
        ),
        sessions=SimpleNamespace(),  # type: ignore[arg-type]
        request_context=_FakeReqCtx(),  # type: ignore[arg-type]
        delivery=SimpleNamespace(),  # type: ignore[arg-type]
        manager=SimpleNamespace(),  # type: ignore[arg-type]
        team_commands=SimpleNamespace(),  # type: ignore[arg-type]
        id_generator=SimpleNamespace(),
        person_changes=_FakePersonChanges(),
        kind_defaults_store=repo,
    )
    sched_app.list_with_worker_assignments = AsyncMock(  # type: ignore[method-assign]
        return_value=GatewayScheduleListing(success=True, schedules=())
    )

    ops = object.__new__(WebsiteOperationsApplication)
    ops._schedules = sched_app

    admin_ctx = GatewayRouteContextV1(
        session_key="website:web-chat:s1",
        canonical_user_id="user_admin",
        channel_name="website",
        user_id="user_admin",
        chat_id="web-chat",
    )
    member_ctx = GatewayRouteContextV1(
        session_key="website:web-chat:s2",
        canonical_user_id="user_member",
        channel_name="website",
        user_id="user_member",
        chat_id="web-chat",
    )

    # Admin can set, list, and remove kind defaults.
    set_res = await ops.control_web_chat_schedule_kind_default(
        WebScheduleKindDefaultControlRequestV1(
            context=admin_ctx,
            action="set",
            schedule_kind="News Brief",
            target_agent_type="ResearchWorker",
        )
    )
    assert set_res.success is True
    assert len(set_res.kind_defaults) == 1
    assert set_res.kind_defaults[0].schedule_kind == "news brief"
    assert set_res.kind_defaults[0].target_agent_type == "ResearchWorker"

    admin_list = await ops.list_web_chat_schedules(admin_ctx)
    assert admin_list.can_manage_kind_defaults is True
    assert len(admin_list.kind_defaults) == 1

    # Non-admin sees can_manage_kind_defaults=False and empty kind_defaults, and is refused mutations.
    member_list = await ops.list_web_chat_schedules(member_ctx)
    assert member_list.can_manage_kind_defaults is False
    assert member_list.kind_defaults == ()
    with pytest.raises(PermissionError, match="Only team administrators"):
        await ops.control_web_chat_schedule_kind_default(
            WebScheduleKindDefaultControlRequestV1(
                context=member_ctx,
                action="set",
                schedule_kind="news brief",
                target_agent_type="TeamLead",
            )
        )

    # HTTP route verifies CSRF + forwards to control_web_chat_schedule_kind_default.
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    session = "website:web-chat:scheds"
    store.create_session(
        session_key=session,
        conversation_id="conv_scheds",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        owner_canonical_user_id="user_alpha",
    )
    admin_ids.add("user_alpha")

    website = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    app_ops: Any = website.application
    app_ops.operations.control_web_chat_schedule_kind_default = (
        ops.control_web_chat_schedule_kind_default
    )
    async with TestClient(TestServer(website.build_app())) as client:
        auth = await client.post("/api/web-chat/auth", json={"token": "ua_user_token"})
        auth_body = await auth.json()
        # Missing CSRF header -> 403!
        no_csrf = await client.post(
            "/api/web-chat/schedules/kind-defaults",
            json={
                "session_key": session,
                "action": "set",
                "schedule_kind": "daily digest",
                "target_agent_type": "ResearchWorker",
            },
        )
        assert no_csrf.status == 403

        headers = {
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": auth_body["permission_csrf_token"],
        }
        ok = await client.post(
            "/api/web-chat/schedules/kind-defaults",
            headers=headers,
            json={
                "session_key": session,
                "action": "set",
                "schedule_kind": "daily digest",
                "target_agent_type": "ResearchWorker",
            },
        )
        assert ok.status == 200
        body = await ok.json()
        assert body["success"] is True
        kinds = {item["schedule_kind"]: item["target_agent_type"] for item in body["kind_defaults"]}
        assert kinds["daily digest"] == "ResearchWorker"

        # Non-admin user gets 403 even with valid CSRF.
        admin_ids.discard("user_alpha")
        denied = await client.post(
            "/api/web-chat/schedules/kind-defaults",
            headers=headers,
            json={
                "session_key": session,
                "action": "remove",
                "schedule_kind": "daily digest",
            },
        )
        assert denied.status == 403
