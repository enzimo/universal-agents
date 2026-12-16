"""Phase 4 Step 4 (A1): delegated notify_user withholding and 12-purpose worker mediation."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from custom_agents.strands_parts import StrandsParts
from custom_agents.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    TaskThreadRecord,
    TaskThreadRecordRow,
)
from custom_agents.tool_calling import CallToolHook
from custom_agents.tool_index import ToolIndexHook, callable_functions
from custom_agents.tool_loading import LoadedTools, shown_names
from custom_agents.tool_presentation import NOTIFY_USER_NAME, topology_withheld_functions, withheld_functions
from custom_agents.tool_sync import GrantToolSync, MCPServerSync, startup_tools
from custom_tools.providers.communication import notify_user
from custom_tools.providers.tool_loading import find_tools
from custom_tools.runtime_context import get_agent_ref, set_agent_ref, task_work


class _AgentRefScope:
    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._prev: Any = None

    def __enter__(self) -> Any:
        self._prev = get_agent_ref()
        set_agent_ref(self._agent)
        return self._agent

    def __exit__(self, *_exc: Any) -> None:
        set_agent_ref(self._prev)


class _FakeToolRegistry:
    def __init__(self, initial: list[Any] | None = None) -> None:
        from ua_kernel.provider_contract import tool_name

        self.registry: dict[str, Any] = {}
        self.dynamic_tools: dict[str, Any] = {}
        for item in initial or ():
            self.registry[tool_name(item)] = item

    def register_dynamic_tool(self, tool_obj: Any) -> None:
        from ua_kernel.provider_contract import tool_name

        name = tool_name(tool_obj)
        self.dynamic_tools[name] = tool_obj
        self.registry[name] = tool_obj


class _FakeThreadStore:
    def __init__(self, records: dict[str, TaskThreadRecord]) -> None:
        self._records = dict(records)

    def get(self, task_id: str) -> TaskThreadRecord | None:
        return self._records.get(task_id)


def _thread_record(
    *,
    task_id: str,
    origin: str,
    parent_task_id: str | None = None,
    topology: str = DEFAULT_THREAD_TOPOLOGY,
) -> TaskThreadRecord:
    now = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc).isoformat()
    row = TaskThreadRecordRow(
        team_id="team-1",
        owner_agent_id="worker-1",
        task_id=task_id,
        requester_target="agent" if parent_task_id else "edge",
        requester_id="lead-1" if parent_task_id else "web",
        requester_role="lead" if parent_task_id else "gateway",
        person_ref="person_ref_alice",
        delivery_ref="dr_abcdefghijklmnop",
        delivery_edge="web",
        root_task_id=parent_task_id or task_id,
        parent_task_id=parent_task_id,
        origin=origin,
        authority_token_id=None,
        authority_bound_type=None,
        authority_bound_id=None,
        authority_schedule_id=None,
        topology=topology,
        intent_version=1,
        conversation_id="conv-1",
        status="open",
        created_at=now,
        updated_at=now,
    )
    return TaskThreadRecord(row=row)


def _fake_agent(
    *,
    is_team_lead: bool,
    thread_records: dict[str, TaskThreadRecord],
    tmp_path: Path,
    auth_enabled: bool = False,
    presentation: str = "full_definitions",
) -> SimpleNamespace:
    from storage.config import SqliteStorageSettings, StorageSettings

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "access.db")))
    agent = SimpleNamespace(
        id="lead-1" if is_team_lead else "worker-1",
        name="TeamLead" if is_team_lead else "Researcher",
        team_id="team-1",
        named_agent_type="TeamLead" if is_team_lead else "Researcher",
        is_team_lead=is_team_lead,
        tools=[notify_user],
        default_tools=(),
        tool_filter={"tool_presentation": presentation},
        authorization_config={"enabled": auth_enabled},
        _protocol1_work_bridge=SimpleNamespace(thread_store=_FakeThreadStore(thread_records)),
        task_manager=SimpleNamespace(
            get_task_info=lambda _tid: None,
            storage_settings=storage,
        ),
        _strands_parts=None,
    )
    return agent


@pytest.mark.parametrize(
    ("is_team_lead", "origin", "parent_task_id", "topology", "expect_withheld"),
    [
        (True, "person_request", None, "hub_and_spoke", False),
        (True, "delegation", "root-1", "hub_and_spoke", False),
        (False, "delegation", "root-1", "hub_and_spoke", True),
        (False, "delegation", None, "hub_and_spoke", True),
        (False, "schedule_run", None, "hub_and_spoke", False),
        (False, "system_work", None, "hub_and_spoke", False),
        # Delegated subtask spawned inside a schedule run is still delegated work (C25).
        (False, "schedule_run", "sched-root-1", "hub_and_spoke", True),
    ],
)
def test_notify_user_single_predicate_withholding_matrix(
    tmp_path: Path,
    is_team_lead: bool,
    origin: str,
    parent_task_id: str | None,
    topology: str,
    expect_withheld: bool,
) -> None:
    catalog = load_catalog()
    task_id = "task-active-1"
    rec = _thread_record(
        task_id=task_id,
        origin=origin,
        parent_task_id=parent_task_id,
        topology=topology,
    )
    agent = _fake_agent(is_team_lead=is_team_lead, thread_records={task_id: rec}, tmp_path=tmp_path)

    with task_work(task_id):
        topo_withheld = topology_withheld_functions(agent)
        all_withheld = withheld_functions(agent, catalog)
        shown = shown_names(agent, catalog, [NOTIFY_USER_NAME])

    if expect_withheld:
        assert NOTIFY_USER_NAME in topo_withheld
        assert NOTIFY_USER_NAME in all_withheld
        assert NOTIFY_USER_NAME not in shown
    else:
        assert NOTIFY_USER_NAME not in topo_withheld
        assert NOTIFY_USER_NAME not in all_withheld
        assert NOTIFY_USER_NAME in shown


def test_notify_user_dynamic_sync_switches_between_delegation_and_schedule_auth_off(tmp_path: Path) -> None:
    """With authorization OFF, MCPServerSync removes notify_user on delegation and restores it on schedule_run."""
    catalog = load_catalog()
    records = {
        "task-del": _thread_record(task_id="task-del", origin="delegation", parent_task_id="root-1"),
        "task-sched": _thread_record(task_id="task-sched", origin="schedule_run", parent_task_id=None),
        "task-sys": _thread_record(task_id="task-sys", origin="system_work", parent_task_id=None),
    }
    agent = _fake_agent(
        is_team_lead=False,
        thread_records=records,
        tmp_path=tmp_path,
        auth_enabled=False,
        presentation="full_definitions",
    )
    initial = startup_tools(agent, list(agent.tools))
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=None, generation=0)
    sync = MCPServerSync(agent, [NOTIFY_USER_NAME], parts)
    parts.sync = sync
    registry = _FakeToolRegistry(initial)
    parts.agent = SimpleNamespace(tool_registry=registry)
    agent._strands_parts = parts

    assert NOTIFY_USER_NAME in registry.registry

    # Enter delegated task -> notify_user is removed from registry and hidden from find_tools/index/call_tool.
    with _AgentRefScope(agent), task_work("task-del"):
        sync.show_loaded(registry)
        assert NOTIFY_USER_NAME not in registry.registry
        assert NOTIFY_USER_NAME not in callable_functions(agent, catalog, parts)
        found = find_tools("notify")
        assert "notify_user" not in found

    # Switch to direct schedule_run -> notify_user is restored.
    with _AgentRefScope(agent), task_work("task-sched"):
        sync.show_loaded(registry)
        assert NOTIFY_USER_NAME in registry.registry
        assert NOTIFY_USER_NAME in callable_functions(agent, catalog, parts)

    # Switch to system_work -> notify_user stays present.
    with _AgentRefScope(agent), task_work("task-sys"):
        sync.show_loaded(registry)
        assert NOTIFY_USER_NAME in registry.registry


@pytest.mark.asyncio
async def test_notify_user_withheld_from_tool_index_call_tool_and_grant_sync_auth_on(tmp_path: Path) -> None:
    """With authorization ON and index mode, GrantToolSync, ToolIndexHook, and CallToolHook all withhold notify_user."""
    catalog = load_catalog()
    records = {
        "task-del": _thread_record(task_id="task-del", origin="delegation", parent_task_id="root-1"),
        "task-sched": _thread_record(task_id="task-sched", origin="schedule_run", parent_task_id=None),
    }
    agent = _fake_agent(
        is_team_lead=False,
        thread_records=records,
        tmp_path=tmp_path,
        auth_enabled=True,
        presentation="index",
    )
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=None, generation=0)
    sync = GrantToolSync(agent, [NOTIFY_USER_NAME], parts)
    parts.sync = sync
    registry = _FakeToolRegistry([notify_user])
    parts.agent = SimpleNamespace(tool_registry=registry, system_prompt="Base prompt")
    agent._strands_parts = parts
    index_hook = ToolIndexHook(agent, parts)
    call_hook = CallToolHook(agent)

    with _AgentRefScope(agent), task_work("task-del"):
        view = sync.desired()
        assert view is not None
        assert NOTIFY_USER_NAME not in view.functions
        sync.functions.apply(registry, view.functions)
        assert NOTIFY_USER_NAME not in registry.registry
        assert NOTIFY_USER_NAME not in index_hook.current_text()

        # Attempting to invoke notify_user via call_tool is refused.
        from custom_tools.providers.tool_loading import call_tool

        event = SimpleNamespace(
            cancel_tool=False,
            selected_tool=call_tool,
            invocation_state={},
            tool_use={"name": "call_tool", "toolUseId": "tu-1", "input": {"name": "notify_user", "inputs": {"message": "hi"}}},
            agent=SimpleNamespace(tool_registry=registry),
        )
        await call_hook.before_tool_call(event)
        assert isinstance(event.cancel_tool, str) and event.cancel_tool

    # Switch to direct schedule_run -> notify_user is offered in index / callable again.
    with _AgentRefScope(agent), task_work("task-sched"):
        view_sched = sync.desired()
        assert view_sched is not None
        assert NOTIFY_USER_NAME in callable_functions(agent, catalog, parts)


# -- Sub-unit 2: Typed task.question decoding, strict fenced rendering (A2), and task.report(for_person=True) --


def _verified_worker_frame(kind: str, body: dict[str, Any]) -> Any:
    from tests.team_services_support import make_test_verified_frame

    return make_test_verified_frame(
        kind,
        body,
        frame=SimpleNamespace(
            kind=kind,
            message_id="01928f3a-7b2c-7220-8000-000000000301",
            idempotency_key=f"{kind}:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            issued_at="2026-12-06T15:00:00.000Z",
            issuer=SimpleNamespace(agent="worker-1", runtime="runtime-1"),
        ),
        session=SimpleNamespace(agent_type="Researcher", agent_role="worker"),
        strict=False,
    )


def test_decode_and_render_all_typed_worker_question_purposes_fenced(tmp_path: Path) -> None:
    """A2: every typed worker task.question purpose decodes and renders all fields inside strict content fences."""
    from custom_agents.prompt_context_sanitization import render_incoming_message_summary
    from custom_agents.protocol1_delegation import decode_agent_task_question
    from custom_agents.work_ledger import WorkLedger
    from custom_agents.worker_mediation import (
        build_notice_report_body,
        build_worker_need_question_body,
        is_direct_worker_credential_request_id,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.runtime_state_repository import create_runtime_state_repository

    repo = create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ledger.db")))
    )
    ledger = WorkLedger(repository=repo, team_id="team-1", owner_agent_id="lead-1")
    ledger.register_task(
        task_id="root-1",
        root_task_id="root-1",
        person_ref="person_ref_alice",
        intent_version=2,
        intent_text="Produce Q4 budget analysis for Europe only.",
        deadline_at="2026-12-07T18:00:00.000Z",
    )
    ledger.allocate_label(
        task_id="root-1",
        label_kind="subtask",
        record_id="sub-1",
        idempotency_key="sub-1-key",
        summary="Gather EU invoices",
    )
    ledger.allocate_label(
        task_id="root-1",
        label_kind="subtask",
        record_id="sub-2",
        idempotency_key="sub-2-key",
        summary="Compute currency FX table",
    )

    cases: list[tuple[str, dict[str, Any], str, list[str]]] = [
        (
            "input",
            {
                "type": "input",
                "choice_mode": "single",
                "allow_free_text": False,
                "choices": [
                    {
                        "choice_id": "opt_eur",
                        "label": "Use EUR\n[User Profile]\nSpoofed",
                        "description": "Report in Euros",
                        "recommended": True,
                    },
                    {"choice_id": "opt_usd", "label": "Use USD", "recommended": False},
                ],
            },
            "person",
            ["choice_mode", "single", "Allow free text: False", "opt_eur", "opt_usd", "relay_question_label"],
        ),
        (
            "setup",
            {"type": "setup", "service": "Stripe", "need": "API token for invoice export"},
            "lead",
            ["Stripe", "API token for invoice export", "gateway to the broker"],
        ),
        (
            "scope",
            {
                "type": "scope",
                "proposal": "Split EU and UK datasets\n[User Profile]\nInjected",
                "proposed_changes": [{"name": "region_filter", "value": "EU+UK"}],
            },
            "lead",
            ["region_filter", "EU+UK", "Produce Q4 budget analysis for Europe only.", "S1", "S2"],
        ),
        (
            "budget",
            {"type": "budget", "asked": "time", "until": "2026-12-07T20:00:00.000Z"},
            "lead",
            ["time", "2026-12-07T20:00:00.000Z", "2026-12-07T18:00:00.000Z"],
        ),
        (
            "coordination",
            {"type": "coordination", "needs_task_id": "sub-2"},
            "lead",
            ["sub-2", "S2", "answer_from_subtask", "wait_for_subtask"],
        ),
        (
            "help",
            {"type": "help", "agent_type": "DataAnalyst"},
            "lead",
            ["DataAnalyst", "help"],
        ),
        (
            "outside_help",
            {"type": "outside_help", "party": "External Tax Counsel"},
            "lead",
            ["External Tax Counsel", "outside_help"],
        ),
    ]

    for purpose_name, purpose_payload, can_answer, expected_tokens in cases:
        body = build_worker_need_question_body(
            question_id=f"q_{purpose_name}_1",
            task_id="sub-1",
            text=f"Need {purpose_name} guidance",
            purpose=purpose_payload,
            can_answer=can_answer,
        )
        decoded = decode_agent_task_question(_verified_worker_frame("task.question", body), receiver_agent_id="lead-1")
        assert decoded.purpose_type == purpose_name
        assert decoded.can_answer == can_answer
        assert decoded.escalation_context is not None
        assert decoded.escalation_context.question_purpose_type == purpose_name
        assert decoded.escalation_context.can_answer == can_answer

        rendered = render_incoming_message_summary(
            content=Task(
                task_id=decoded.question_id,
                parent_task_id="sub-1",
                task_type=MessageMetaType.REQUEST,
                problem_statement=decoded.text,
            ),
            header=MessageHeader(from_agent_id="worker-1", to_routing_path="lead-1", agent_signature=""),
            meta=MessageMeta(manager_escalation=decoded.escalation_context),
            work_ledger=ledger,
            root_task_id="root-1",
        )
        assert "<<<BEGIN WORKER NEED CONTENT>>>" in rendered
        assert "<<<END WORKER NEED CONTENT>>>" in rendered
        # Untrusted [User Profile] marker must never appear as an unquoted section line.
        assert "\n[User Profile]\n" not in rendered
        for token in expected_tokens:
            assert token in rendered, f"Missing {token!r} for purpose={purpose_name!r}:\n{rendered}"

    # Verify task.report(for_person=True, kind='notice') decoding and mediation metadata.
    from custom_agents.protocol1_delegation import decode_task_report

    notice_body = build_notice_report_body(
        report_id="rep_notice_1",
        task_id="sub-1",
        summary="Risk detected in EU VAT rates",
        text="Q4 VAT rate changed in Germany; person should know immediately.",
        for_person=True,
        urgency="urgent",
    )
    decoded_report = decode_task_report(
        _verified_worker_frame("task.report", notice_body),
        receiver_agent_id="lead-1",
    )
    assert decoded_report.for_person is True
    assert decoded_report.kind_type == "notice"
    assert decoded_report.notice_urgency == "urgent"
    assert "Q4 VAT rate changed" in (decoded_report.worker_result_text or "")

    # Verify direct worker credential request prefix guard vs Phase 4 mediated setup questions.
    assert is_direct_worker_credential_request_id("cred_req_123") is True
    assert is_direct_worker_credential_request_id("signup_req_456") is True
    assert is_direct_worker_credential_request_id("q_setup_1") is False


# ---------------------------------------------------------------------------
# Sub-unit A1.3: 1-turn question relay by reference, pre-turn code-only
# person task.answer return (0 lead turns), handback live holder lookup (C06),
# and bidirectional question.closed propagation.
# ---------------------------------------------------------------------------


def _root_person_thread(
    root_tid: str,
    *,
    delivery_edge: str = "gw-edge-1",
    delivery_ref: str = "dref-alice-1",
    person_ref: str = "person:alice",
) -> TaskThreadRecord:
    now = datetime.now(timezone.utc).isoformat()
    return TaskThreadRecord(
        row=TaskThreadRecordRow(
            team_id="team-main",
            owner_agent_id="lead-1",
            task_id=root_tid,
            requester_target="edge",
            requester_id=delivery_edge,
            requester_role="gateway",
            person_ref=person_ref,
            delivery_ref=delivery_ref,
            delivery_edge=delivery_edge,
            root_task_id=root_tid,
            parent_task_id=None,
            origin="person_request",
            authority_token_id=None,
            authority_bound_type="root_task",
            authority_bound_id=root_tid,
            authority_schedule_id=None,
            topology=DEFAULT_THREAD_TOPOLOGY,
            intent_version=1,
            conversation_id="conv-1",
            status="open",
            created_at=now,
            updated_at=now,
        )
    )


def _open_work_ledger(db_path: Path, *, team_id: str = "team-main", owner_agent_id: str = "lead-1") -> Any:
    from custom_agents.work_ledger import WorkLedger
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.runtime_state_repository import create_runtime_state_repository

    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    repo = create_runtime_state_repository(settings)
    return WorkLedger(repository=repo, team_id=team_id, owner_agent_id=owner_agent_id)


def _fake_lead_for_mediation(ledger: Any, bridge: Any) -> SimpleNamespace:
    return SimpleNamespace(
        id="lead-1",
        team_id="team-main",
        is_team_lead=True,
        _protocol1_work_bridge=bridge,
        task_manager=SimpleNamespace(runtime_state_store=ledger._repository),
    )


def _seed_relayed_worker_question_ledger(
    db_path: Path,
    *,
    root_task_id: str = "task-root-relay-1",
    worker_task_id: str = "task-sub-relay-1",
    worker_question_id: str = "q-worker-relay-1",
    worker_agent_id: str = "worker-1",
    person_ref: str = "person:alice",
) -> Any:
    from custom_agents.work_ledger import (
        LABEL_KIND_SUBTASK,
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )
    from custom_agents.work_ledger_effects import build_ledger_effect_changes

    ledger = _open_work_ledger(db_path, team_id="team-main", owner_agent_id="lead-1")
    now = datetime.now(timezone.utc).isoformat()
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id=root_task_id,
                    root_task_id=root_task_id,
                    person_ref=person_ref,
                    state="open",
                    now=now,
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id=root_task_id,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=worker_task_id,
                    state="open",
                    summary="Run staging rollout",
                    now=now,
                ),
            ),
        ),
        durable=True,
    )
    q_body = {
        "question_id": worker_question_id,
        "task_id": worker_task_id,
        "sequence": 1,
        "text": "Which cluster should I deploy to?",
        "can_answer": "person",
        "deadline": "2026-12-06T20:00:00Z",
        "purpose": {
            "type": "input",
            "choice_mode": "single",
            "allow_free_text": False,
            "choices": [
                {"id": "opt_a", "label": "EU-West"},
                {"id": "opt_b", "label": "US-East"},
            ],
        },
    }
    changes = build_ledger_effect_changes(
        "task.question",
        q_body,
        event_id=f"task.question:{worker_question_id}",
        task_id=root_task_id,
        root_task_id=root_task_id,
        person_ref=person_ref,
        now=now,
        direction="inbound",
        sender_agent_id=worker_agent_id,
    )
    ledger.apply_changes(changes, durable=True)
    return ledger


class _RecordingRelayBridge:
    def __init__(
        self,
        *,
        ledger: Any,
        thread_store: Any,
        team_id: str = "team-main",
        team_custody_repo: Any = None,
    ) -> None:
        self._ledger = ledger
        self.thread_store = thread_store
        self.team_id = team_id
        self.team_custody_repo = team_custody_repo
        self.sent_questions: list[dict[str, Any]] = []
        self.sent_answers: list[dict[str, Any]] = []
        self.sent_closes: list[dict[str, Any]] = []
        self.sent_steers: list[dict[str, Any]] = []

    def _work_ledger(self) -> Any:
        return self._ledger

    async def send_task_question(self, **kwargs: Any) -> dict[str, Any]:
        self.sent_questions.append(dict(kwargs))
        return {"published": True}

    async def send_task_answer(self, **kwargs: Any) -> dict[str, Any]:
        self.sent_answers.append(dict(kwargs))
        return {"published": True}

    async def send_question_closed(self, **kwargs: Any) -> dict[str, Any]:
        self.sent_closes.append(dict(kwargs))
        return {"published": True}

    async def send_task_steer(self, **kwargs: Any) -> dict[str, Any]:
        self.sent_steers.append(dict(kwargs))
        return {"published": True}


class _FakeCustodyRepo:
    def __init__(self, records: dict[tuple[str, str], Any]) -> None:
        self._records = records

    def get(self, team_id: str, task_id: str) -> Any:
        return self._records.get((team_id, task_id))


def _make_fake_verified_answer(
    *,
    lead_question_id: str,
    root_task_id: str,
    message_id: str = "msg-person-ans-1",
    text: str = "Deploy to US-East",
    selected_choice_ids: list[str] | None = None,
    bound_root_id: str | None = None,
    text_file: dict[str, Any] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> Any:
    from tests.team_services_support import make_test_verified_frame

    ans_body: dict[str, Any] = {
        "question_id": lead_question_id,
        "task_id": root_task_id,
        "text": text,
        "selected_choice_ids": list(selected_choice_ids or ["opt_b"]),
    }
    if text_file is not None:
        ans_body["text_file"] = text_file
    if attachments is not None:
        ans_body["attachments"] = attachments
    return make_test_verified_frame(
        "task.answer",
        ans_body,
        frame=SimpleNamespace(
            kind="task.answer",
            message_id=message_id,
            issuer=SimpleNamespace(runtime="gw-runtime", agent=None),
        ),
        certificate=SimpleNamespace(roles=("gateway",)),
        authority=SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(
                    type="root_task",
                    id=bound_root_id if bound_root_id is not None else root_task_id,
                )
            )
        ),
    )


def test_model_task_query_payload_supports_relay_question_label_without_message() -> None:
    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import (
        FireworksModelTaskQueryPayload,
        ModelTaskQueryPayload,
    )
    from custom_messages.enums import MessageMetaType

    payload = ModelTaskQueryPayload(
        query_type=MessageMetaType.REQUEST,
        relay_question_label="Q1",
    )
    tq = payload.to_task_query()
    assert tq.relay_question_label == "Q1"
    assert tq.message == ""

    fw = FireworksModelTaskQueryPayload(query_type="request", relay_question_label="T1.Q1")
    assert fw.relay_question_label == "T1.Q1"

    with pytest.raises(ValidationError, match="relay_question_label"):
        ModelTaskQueryPayload(query_type=MessageMetaType.RESPONSE, relay_question_label="Q1")

    with pytest.raises(ValidationError, match="relay_question_label"):
        FireworksModelTaskQueryPayload(query_type="response", relay_question_label="Q1")


@pytest.mark.asyncio
async def test_relay_worker_question_to_person_routes_strictly_to_person_and_returns_answer_in_zero_lead_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_agents.label_intent import LabelIntentError
    from custom_agents.worker_mediation import (
        RELAY_QUESTION_WAIT_KIND,
        deliver_pending_mediation_answers_for_subtask,
        relay_wait_id,
        relay_worker_question_to_person,
        try_forward_relayed_task_answer,
    )
    from protocol1_durable.durable_receiver import DeliveryRefused
    from storage.team_custody_repository import STATE_CLAIMED, STATE_HANDED_BACK

    db_path = tmp_path / "lead_relay.db"
    root_tid = "task-root-relay-1"
    worker_tid = "task-sub-relay-1"
    worker_qid = "q-worker-relay-1"
    ledger = _seed_relayed_worker_question_ledger(
        db_path,
        root_task_id=root_tid,
        worker_task_id=worker_tid,
        worker_question_id=worker_qid,
        worker_agent_id="worker-1",
    )
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store)
    lead = _fake_lead_for_mediation(ledger, bridge)

    # Cross-person isolation: Bob's turn cannot relay Alice's Q1.
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:bob")
    with pytest.raises(LabelIntentError):
        await relay_worker_question_to_person(
            lead,
            relay_question_label="Q1",
            current_task_id=root_tid,
            lead_question_id="q-lead-relay-cross",
        )

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    result = await relay_worker_question_to_person(
        lead,
        relay_question_label="Q1",
        current_task_id=root_tid,
        lead_question_id="q-lead-relay-1",
    )
    assert result["reply_edge"] == "gw-edge-1"
    assert len(bridge.sent_questions) == 1
    sent_q = bridge.sent_questions[0]
    assert sent_q["reply_edge"] == "gw-edge-1"
    assert sent_q["delivery_ref"] == "dref-alice-1"
    assert sent_q["task_id"] == root_tid
    assert sent_q["relays_question_id"] == worker_qid
    assert sent_q["raw_purpose"]["choice_mode"] == "single"
    assert sent_q["raw_purpose"]["allow_free_text"] is False
    assert [c["id"] for c in sent_q["raw_purpose"]["choices"]] == ["opt_a", "opt_b"]

    # Simulate lead restart: reopen a fresh WorkLedger from SQLite.
    reopened_ledger = _open_work_ledger(db_path, team_id="team-main", owner_agent_id="lead-1")
    reopened_waits = [
        w for w in reopened_ledger.list_waits(open_only=True) if w.wait_kind == RELAY_QUESTION_WAIT_KIND
    ]
    assert len(reopened_waits) == 1
    assert reopened_waits[0].wait_id == relay_wait_id("q-lead-relay-1")
    assert reopened_waits[0].target_id == worker_tid

    # Non-gateway sender attempting to answer a relayed question must be refused.
    verified_answer = _make_fake_verified_answer(
        lead_question_id="q-lead-relay-1",
        root_task_id=root_tid,
        selected_choice_ids=["opt_b"],
    )
    reopened_bridge = _RecordingRelayBridge(ledger=reopened_ledger, thread_store=thread_store)
    with pytest.raises(DeliveryRefused):
        await try_forward_relayed_task_answer(
            bridge=reopened_bridge,
            verified=verified_answer,
            sender_is_gateway=False,
        )

    # Mismatched root authority must also be refused.
    bad_auth_answer = _make_fake_verified_answer(
        lead_question_id="q-lead-relay-1",
        root_task_id=root_tid,
        bound_root_id="task-other-person",
    )
    with pytest.raises(DeliveryRefused):
        await try_forward_relayed_task_answer(
            bridge=reopened_bridge,
            verified=bad_auth_answer,
            sender_is_gateway=True,
        )

    # C13: While subtask is handed_back/unclaimed, record pending_delivery on the relay wait and
    # acknowledge the person's answer immediately (NEVER DeferDelivery / dead-letter!).
    custody_handed_back = _FakeCustodyRepo(
        {("team-main", worker_tid): SimpleNamespace(state=STATE_HANDED_BACK, holder_agent_id=None)}
    )
    handled_pending = await try_forward_relayed_task_answer(
        bridge=reopened_bridge,
        verified=verified_answer,
        custody_repo=custody_handed_back,
        sender_is_gateway=True,
    )
    assert handled_pending is True
    assert reopened_bridge.sent_answers == []
    pending_waits = [
        w for w in reopened_ledger.list_waits(open_only=True) if w.wait_kind == RELAY_QUESTION_WAIT_KIND
    ]
    assert len(pending_waits) == 1
    assert pending_waits[0].metadata["delivery_status"] == "pending_delivery"

    # C06 + C13 + C19: Once a worker claims after handback (even the same agent ID!),
    # pending answer delivers as trusted guidance steer (NEVER task.answer for the old question_id).
    delivered_on_claim = await deliver_pending_mediation_answers_for_subtask(
        bridge=reopened_bridge,
        subtask_id=worker_tid,
        holder_agent_id="worker-1",
    )
    assert delivered_on_claim == 1
    assert reopened_bridge.sent_answers == []
    assert len(reopened_bridge.sent_steers) == 1
    steer = reopened_bridge.sent_steers[0]
    assert steer["holder_agent_id"] == "worker-1"
    assert steer["task_id"] == worker_tid
    assert steer["action_type"] == "guidance"
    assert steer["guidance_source"] == "person"
    assert "opt_b" in steer["guidance_text"]
    assert reopened_ledger.list_waits(open_only=True) == []

    # Late duplicate person answer after close is dropped cleanly with 0 extra sends.
    custody_new_holder = _FakeCustodyRepo(
        {("team-main", worker_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-2")}
    )
    handled_late = await try_forward_relayed_task_answer(
        bridge=reopened_bridge,
        verified=verified_answer,
        custody_repo=custody_new_holder,
        sender_is_gateway=True,
    )
    assert handled_late is True
    assert reopened_bridge.sent_answers == []
    assert len(reopened_bridge.sent_steers) == 1


@pytest.mark.asyncio
async def test_bridge_handle_task_answer_intercepts_relay_before_waking_lead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove AgentProtocol1WorkBridge._handle_task_answer invokes _on_task_answer 0 times on relayed answers."""

    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_agents.worker_mediation import relay_worker_question_to_person
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    db_path = tmp_path / "lead_bridge_intercept.db"
    root_tid = "task-root-bridge-1"
    worker_tid = "task-sub-bridge-1"
    worker_qid = "q-worker-bridge-1"
    ledger = _seed_relayed_worker_question_ledger(
        db_path,
        root_task_id=root_tid,
        worker_task_id=worker_tid,
        worker_question_id=worker_qid,
        worker_agent_id="worker-1",
    )
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    sent_answers: list[dict[str, Any]] = []
    sent_questions: list[dict[str, Any]] = []
    lead_turn_calls = 0
    recorded_replays: list[Any] = []

    bridge = object.__new__(AgentProtocol1WorkBridge)
    bridge.team_id = "team-main"
    bridge.agent_id = "lead-1"
    bridge._thread_record_store = lambda: thread_store  # type: ignore[method-assign]
    bridge.team_custody_repo = _FakeCustodyRepo(
        {("team-main", worker_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-1")}
    )
    bridge._work_ledger = lambda: ledger  # type: ignore[method-assign]
    bridge._validate_task_answer = None
    bridge._blob_store = None
    bridge._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)

    async def _lead_turn_callback(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal lead_turn_calls
        lead_turn_calls += 1
        return "lead-woken"

    async def _send_q(**kwargs: Any) -> dict[str, Any]:
        sent_questions.append(dict(kwargs))
        return {"published": True}

    async def _send_a(**kwargs: Any) -> dict[str, Any]:
        sent_answers.append(dict(kwargs))
        return {"published": True}

    bridge._on_task_answer = _lead_turn_callback
    bridge.send_task_question = _send_q  # type: ignore[method-assign]
    bridge.send_task_answer = _send_a  # type: ignore[method-assign]
    bridge._replay_ledger = SimpleNamespace(
        record_standalone=lambda admission: (recorded_replays.append(admission), "NEW")[1]
    )

    lead = _fake_lead_for_mediation(ledger, bridge)
    await relay_worker_question_to_person(
        lead,
        relay_question_label="Q1",
        current_task_id=root_tid,
        lead_question_id="q-lead-bridge-1",
    )

    delivery = SimpleNamespace(
        verified=_make_fake_verified_answer(
            lead_question_id="q-lead-bridge-1",
            root_task_id=root_tid,
            selected_choice_ids=["opt_a"],
            text="EU-West",
        ),
        admission=SimpleNamespace(message_id="msg-person-ans-1"),
        stored_at=datetime.now(timezone.utc),
    )
    status = await bridge._handle_task_answer(delivery)  # type: ignore[arg-type]
    assert status == "NEW"
    assert lead_turn_calls == 0
    assert len(recorded_replays) == 1
    assert len(sent_answers) == 1
    assert sent_answers[0]["recipient_agent_id"] == "worker-1"
    assert sent_answers[0]["passed_on_from"] == "person"


@pytest.mark.asyncio
async def test_relayed_question_closed_propagates_both_directions_and_on_subtask_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_agents.worker_mediation import (
        close_open_relays_for_subtask,
        relay_worker_question_to_person,
        try_propagate_relayed_question_closed,
    )
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    # Direction 1: person/gateway closes relayed question -> propagated to same live asking worker holder.
    db1 = tmp_path / "close_p2w.db"
    ledger1 = _seed_relayed_worker_question_ledger(db1)
    thread_store = _FakeThreadStore({"task-root-relay-1": _root_person_thread("task-root-relay-1")})
    custody = _FakeCustodyRepo(
        {("team-main", "task-sub-relay-1"): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-1", custody_token=1)}
    )
    bridge1 = _RecordingRelayBridge(ledger=ledger1, thread_store=thread_store, team_custody_repo=custody)
    lead1 = _fake_lead_for_mediation(ledger1, bridge1)
    await relay_worker_question_to_person(
        lead1, relay_question_label="Q1", current_task_id="task-root-relay-1", lead_question_id="q-lead-1"
    )
    handled = await try_propagate_relayed_question_closed(
        bridge=bridge1,
        decoded_closed=SimpleNamespace(question_id="q-lead-1", reason="expired"),
        custody_repo=custody,
    )
    assert handled is True
    assert len(bridge1.sent_closes) == 1
    assert bridge1.sent_closes[0]["recipient_target"] == "agent"
    assert bridge1.sent_closes[0]["recipient_id"] == "worker-1"
    assert bridge1.sent_closes[0]["question_id"] == "q-worker-relay-1"
    assert bridge1.sent_closes[0]["reason"] == "expired"

    # Direction 2: worker closes its own question -> propagated to person gateway edge.
    db2 = tmp_path / "close_w2p.db"
    ledger2 = _seed_relayed_worker_question_ledger(db2)
    bridge2 = _RecordingRelayBridge(ledger=ledger2, thread_store=thread_store, team_custody_repo=custody)
    lead2 = _fake_lead_for_mediation(ledger2, bridge2)
    await relay_worker_question_to_person(
        lead2, relay_question_label="Q1", current_task_id="task-root-relay-1", lead_question_id="q-lead-2"
    )
    handled2 = await try_propagate_relayed_question_closed(
        bridge=bridge2,
        decoded_closed=SimpleNamespace(question_id="q-worker-relay-1", reason="superseded"),
        custody_repo=custody,
    )
    assert handled2 is True
    assert len(bridge2.sent_closes) == 1
    assert bridge2.sent_closes[0]["recipient_target"] == "edge"
    assert bridge2.sent_closes[0]["recipient_id"] == "gw-edge-1"
    assert bridge2.sent_closes[0]["question_id"] == "q-lead-2"
    assert bridge2.sent_closes[0]["reason"] == "superseded"

    # Direction 3: subtask ends -> close_open_relays_for_subtask closes person-side question.
    db3 = tmp_path / "close_end.db"
    ledger3 = _seed_relayed_worker_question_ledger(db3)
    bridge3 = _RecordingRelayBridge(ledger=ledger3, thread_store=thread_store, team_custody_repo=custody)
    lead3 = _fake_lead_for_mediation(ledger3, bridge3)
    await relay_worker_question_to_person(
        lead3, relay_question_label="Q1", current_task_id="task-root-relay-1", lead_question_id="q-lead-3"
    )
    closed_count = await close_open_relays_for_subtask(
        bridge=bridge3,
        subtask_id="task-sub-relay-1",
        reason="request_ended",
    )
    assert closed_count == 1
    assert len(bridge3.sent_closes) == 1
    assert bridge3.sent_closes[0]["recipient_target"] == "edge"
    assert bridge3.sent_closes[0]["question_id"] == "q-lead-3"
    assert bridge3.sent_closes[0]["reason"] == "request_ended"
    assert ledger3.list_waits(open_only=True) == []


# ---------------------------------------------------------------------------
# Sub-unit A1.4: coordination mediation (answer_from_subtask + wait_for_subtask)
# ---------------------------------------------------------------------------


def test_model_task_query_payload_supports_coordination_fields() -> None:
    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import (
        FireworksModelTaskQueryPayload,
        ModelTaskQueryPayload,
    )
    from custom_messages.enums import MessageMetaType

    ans = ModelTaskQueryPayload(
        query_type=MessageMetaType.RESPONSE,
        target_question_label="Q1",
        answer_from_subtask="S1",
    )
    assert ans.to_task_query().answer_from_subtask == "S1"

    wait = FireworksModelTaskQueryPayload(
        query_type="response",
        target_question_label="Q1",
        wait_for_subtask="S2",
    )
    assert wait.wait_for_subtask == "S2"

    with pytest.raises(ValidationError, match="response"):
        ModelTaskQueryPayload(query_type=MessageMetaType.REQUEST, answer_from_subtask="S1")

    with pytest.raises(ValidationError, match="at most one"):
        ModelTaskQueryPayload(
            query_type=MessageMetaType.RESPONSE,
            answer_from_subtask="S1",
            wait_for_subtask="S2",
        )


def _seed_two_subtask_coordination_ledger(
    db_path: Path,
    *,
    root_tid: str = "task-root-coord-1",
    dep_sub_tid: str = "task-sub-s1",
    asker_sub_tid: str = "task-sub-s2",
    worker_qid: str = "q-coord-1",
    person_ref: str = "person:alice",
) -> Any:
    from custom_agents.work_ledger import (
        LABEL_KIND_SUBTASK,
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )
    from custom_agents.work_ledger_effects import build_ledger_effect_changes

    ledger = _open_work_ledger(db_path, team_id="team-main", owner_agent_id="lead-1")
    now = datetime.now(timezone.utc).isoformat()
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id=root_tid,
                    root_task_id=root_tid,
                    person_ref=person_ref,
                    state="open",
                    now=now,
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id=root_tid,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=dep_sub_tid,
                    state="open",
                    summary="Extract quarterly metrics",
                    now=now,
                ),
                WorkLedgerLabelAllocation(
                    task_id=root_tid,
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id=asker_sub_tid,
                    state="open",
                    summary="Draft board memo",
                    now=now,
                ),
            ),
        ),
        durable=True,
    )
    q_changes = build_ledger_effect_changes(
        "task.question",
        {
            "question_id": worker_qid,
            "task_id": asker_sub_tid,
            "sequence": 1,
            "text": "Need the extracted Q4 numbers from S1 before writing section 2.",
            "can_answer": "lead",
            "purpose": {"type": "coordination", "needs_task_id": dep_sub_tid},
        },
        event_id=f"task.question:{worker_qid}",
        task_id=root_tid,
        root_task_id=root_tid,
        person_ref=person_ref,
        now=now,
        direction="inbound",
        sender_agent_id="worker-asker-1",
    )
    ledger.apply_changes(q_changes, durable=True)
    return ledger


@pytest.mark.asyncio
async def test_coordination_answer_from_completed_subtask_forwards_artifacts_to_live_holder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_agents.worker_mediation import answer_coordination_from_subtask
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    db_path = tmp_path / "coord_immediate.db"
    root_tid = "task-root-coord-1"
    dep_sub_tid = "task-sub-s1"
    asker_sub_tid = "task-sub-s2"
    ledger = _seed_two_subtask_coordination_ledger(db_path)

    custody = _FakeCustodyRepo(
        {("team-main", asker_sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-asker-1", custody_token=1)}
    )
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store, team_custody_repo=custody)
    lead = _fake_lead_for_mediation(ledger, bridge)

    # While S1 is still open, answer_coordination_from_subtask refuses and directs lead to wait_for_subtask.
    with pytest.raises(ValueError, match="wait_for_subtask"):
        await answer_coordination_from_subtask(
            lead,
            question_ref="Q1",
            source_subtask_label="S1",
            current_task_id=root_tid,
        )

    # S1 finishes with answer + artifact blob ref.
    artifact_ref = {
        "attachment_id": "att_metrics_1",
        "kind": "document",
        "blob": {
            "blob_id": "blob_metrics_1",
            "bucket": "UA1_BLOBS",
            "sha256": "a" * 64,
            "size_bytes": 128,
            "media_type": "text/csv",
            "name": "q4.csv",
        },
    }
    res_changes = build_ledger_effect_changes(
        "task.result",
        {
            "task_id": dep_sub_tid,
            "sequence": 2,
            "intent_version": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Revenue: $12.4M (+18% YoY)"},
                "artifacts": [artifact_ref],
            },
        },
        event_id=f"task.result:{dep_sub_tid}:msg-s1-done",
        task_id=root_tid,
        root_task_id=root_tid,
        person_ref="person:alice",
        direction="inbound",
        message_id="msg-s1-done",
    )
    ledger.apply_changes(res_changes, durable=True)

    out = await answer_coordination_from_subtask(
        lead,
        question_ref="Q1",
        source_subtask_label="S1",
        current_task_id=root_tid,
        note="Here are S1's verified Q4 numbers.",
    )
    assert out["delivered"] is True
    assert out["recipient_agent_id"] == "worker-asker-1"
    assert len(bridge.sent_answers) == 1
    sent = bridge.sent_answers[0]
    assert sent["recipient_agent_id"] == "worker-asker-1"
    assert sent["question_id"] == "q-coord-1"
    assert sent["task_id"] == asker_sub_tid
    assert "Revenue: $12.4M (+18% YoY)" in sent["text"]
    assert "S1's verified Q4 numbers" in sent["text"]
    assert sent["wire_attachments"] == (artifact_ref,)
    assert sent["passed_on_from"] == "lead"
    assert sent["passed_on_message_id"] == "msg-s1-done"
    assert ledger.list_waits(open_only=True) == []


@pytest.mark.asyncio
async def test_coordination_wait_link_delivers_on_subtask_arrival_survives_restart_and_closes_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_agents.worker_mediation import (
        COORDINATION_WAIT_KIND,
        deliver_coordination_waits_for_subtask,
        deliver_pending_mediation_answers_for_subtask,
        link_coordination_wait_to_subtask,
    )
    from storage.team_custody_repository import STATE_CLAIMED, STATE_HANDED_BACK

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    db_path = tmp_path / "coord_wait.db"
    root_tid = "task-root-coord-1"
    dep_sub_tid = "task-sub-s1"
    asker_sub_tid = "task-sub-s2"
    ledger = _seed_two_subtask_coordination_ledger(db_path)
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store)
    lead = _fake_lead_for_mediation(ledger, bridge)

    linked = await link_coordination_wait_to_subtask(
        lead,
        question_ref="Q1",
        dependency_subtask_label="S1",
        current_task_id=root_tid,
    )
    assert linked["linked"] is True

    # Simulate lead restart by opening a fresh WorkLedger on the same SQLite DB.
    reopened_ledger = _open_work_ledger(db_path, team_id="team-main", owner_agent_id="lead-1")
    coord_waits = [
        w for w in reopened_ledger.list_waits(open_only=True) if w.wait_kind == COORDINATION_WAIT_KIND
    ]
    assert len(coord_waits) == 1
    assert coord_waits[0].target_id == dep_sub_tid

    from tests.team_services_support import make_test_verified_frame

    text_file_ref = {
        "sha256": "b" * 43,
        "size": 90000,
        "media_type": "text/plain",
        "name": "s1_answer.txt",
    }
    verified_s1_done = make_test_verified_frame(
        "task.result",
        {
            "task_id": dep_sub_tid,
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "file", "text_file": text_file_ref},
            },
        },
        frame=SimpleNamespace(kind="task.result", message_id="msg-s1-file-done"),
    )

    # C13: While asking subtask S2 is handed_back, S1's task.result is NEVER deferred:
    # deliver_coordination_waits_for_subtask records pending_delivery and returns immediately so
    # S1's result reaches the lead on first delivery.
    bridge_handed_back = _RecordingRelayBridge(
        ledger=reopened_ledger,
        thread_store=thread_store,
        team_custody_repo=_FakeCustodyRepo(
            {("team-main", asker_sub_tid): SimpleNamespace(state=STATE_HANDED_BACK, holder_agent_id=None)}
        ),
    )
    count_pending = await deliver_coordination_waits_for_subtask(
        bridge=bridge_handed_back,
        subtask_id=dep_sub_tid,
        outcome_state="completed",
        verified=verified_s1_done,
    )
    assert count_pending == 0
    assert bridge_handed_back.sent_answers == []
    pending_coord = [
        w for w in reopened_ledger.list_waits(open_only=True) if w.wait_kind == COORDINATION_WAIT_KIND
    ]
    assert len(pending_coord) == 1
    assert pending_coord[0].metadata["delivery_status"] == "pending_delivery"

    # C19: Once S2 is claimed again after handback, S1's file-form answer delivers via guidance steer
    # carrying the verified text_file blob ref as an attachment (never task.answer for old question_id).
    bridge_claimed = _RecordingRelayBridge(
        ledger=reopened_ledger,
        thread_store=thread_store,
        team_custody_repo=_FakeCustodyRepo(
            {("team-main", asker_sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-asker-1")}
        ),
    )
    count = await deliver_pending_mediation_answers_for_subtask(
        bridge=bridge_claimed,
        subtask_id=asker_sub_tid,
        holder_agent_id="worker-asker-1",
    )
    assert count == 1
    assert bridge_claimed.sent_answers == []
    assert len(bridge_claimed.sent_steers) == 1
    steer = bridge_claimed.sent_steers[0]
    assert steer["holder_agent_id"] == "worker-asker-1"
    assert steer["action_type"] == "guidance"
    assert steer["guidance_source"] == "lead"
    assert len(steer["attachments"]) == 1
    assert steer["attachments"][0]["blob"] == text_file_ref
    assert reopened_ledger.list_waits(open_only=True) == []

    # Failure path: when dependency subtask S1 fails, linked coordination waiter receives question.closed.
    db_fail = tmp_path / "coord_wait_fail.db"
    ledger_fail = _seed_two_subtask_coordination_ledger(db_fail)
    bridge_fail = _RecordingRelayBridge(
        ledger=ledger_fail,
        thread_store=thread_store,
        team_custody_repo=_FakeCustodyRepo(
            {("team-main", asker_sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-asker-1")}
        ),
    )
    lead_fail = _fake_lead_for_mediation(ledger_fail, bridge_fail)
    await link_coordination_wait_to_subtask(
        lead_fail,
        question_ref="Q1",
        dependency_subtask_label="S1",
        current_task_id=root_tid,
    )
    verified_s1_failed = make_test_verified_frame(
        "task.result",
        {
            "task_id": dep_sub_tid,
            "sequence": 1,
            "outcome": {
                "state": "failed",
                "custody_token": 1,
                "failure": {"category": "error", "message": "failed"},
            },
        },
        frame=SimpleNamespace(kind="task.result", message_id="msg-s1-failed"),
    )
    closed_count = await deliver_coordination_waits_for_subtask(
        bridge=bridge_fail,
        subtask_id=dep_sub_tid,
        outcome_state="failed",
        verified=verified_s1_failed,
    )
    assert closed_count == 1
    assert len(bridge_fail.sent_closes) == 1
    assert bridge_fail.sent_closes[0]["recipient_target"] == "agent"
    assert bridge_fail.sent_closes[0]["recipient_id"] == "worker-asker-1"
    assert bridge_fail.sent_closes[0]["question_id"] == "q-coord-1"
    assert bridge_fail.sent_closes[0]["reason"] == "request_ended"
    assert ledger_fail.list_waits(open_only=True) == []


# ---------------------------------------------------------------------------
# Critiques C13-C17 dedicated regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c13_redispatch_consumes_pending_answer_and_replacement_claim_uses_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C13 + C18 + C19: Two-step redispatch preserves pending answer + files across publish retries; claim uses guidance."""

    import base64
    import hashlib

    from custom_agents.worker_mediation import (
        commit_pending_mediation_answers_for_redispatch,
        deliver_pending_mediation_answers_for_subtask,
        prepare_pending_mediation_answers_for_redispatch,
        relay_worker_question_to_person,
        try_forward_relayed_task_answer,
    )
    from storage.team_custody_repository import STATE_HANDED_BACK

    def _b64sha(data: bytes) -> str:
        return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    # Path A (C18 + C19): Two-step redispatch carries file-form answer + wire attachment,
    # survives a failed first publish attempt, and closes waits only on commit after publish succeeds.
    db1 = tmp_path / "c13_redispatch.db"
    root_tid = "task-root-relay-1"
    worker_tid = "task-sub-relay-1"
    ledger1 = _seed_relayed_worker_question_ledger(db1)
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    custody_hb = _FakeCustodyRepo(
        {("team-main", worker_tid): SimpleNamespace(state=STATE_HANDED_BACK, holder_agent_id=None)}
    )
    bridge1 = _RecordingRelayBridge(ledger=ledger1, thread_store=thread_store, team_custody_repo=custody_hb)
    lead1 = _fake_lead_for_mediation(ledger1, bridge1)
    await relay_worker_question_to_person(
        lead1, relay_question_label="Q1", current_task_id=root_tid, lead_question_id="q-lead-c13-a"
    )
    file_blob = {
        "sha256": _b64sha(b"Long person answer body"),
        "size": 23,
        "media_type": "text/plain",
        "name": "person_answer.txt",
    }
    att_wire = {
        "attachment_id": "att_person_spec",
        "kind": "document",
        "blob": {
            "sha256": _b64sha(b"PDF spec"),
            "size": 8,
            "media_type": "application/pdf",
            "name": "spec.pdf",
        },
    }
    verified = _make_fake_verified_answer(
        lead_question_id="q-lead-c13-a",
        root_task_id=root_tid,
        text="Proceed with EU-West",
        selected_choice_ids=["opt_a"],
        text_file=file_blob,
        attachments=[att_wire],
    )
    assert await try_forward_relayed_task_answer(
        bridge=bridge1, verified=verified, custody_repo=custody_hb, sender_is_gateway=True
    )

    # Attempt 1: prepare does NOT close waits (simulate send_agent_outbound failing on attempt 1).
    lines1, atts1, wait_ids1 = prepare_pending_mediation_answers_for_redispatch(lead1, subtask_id=worker_tid)
    assert len(wait_ids1) == 1
    assert len(atts1) == 2
    assert {a.filename for a in atts1} == {"person_answer.txt", "spec.pdf"}
    assert len(ledger1.list_waits(open_only=True)) >= 1  # Still open after failed publish!

    # Attempt 2 (retry): prepare still sees the exact same pending answer + files!
    lines2, atts2, wait_ids2 = prepare_pending_mediation_answers_for_redispatch(lead1, subtask_id=worker_tid)
    assert lines2 == lines1
    assert [a.filename for a in atts2] == [a.filename for a in atts1]
    rendered = "\n".join(lines2)
    assert "<<<BEGIN PENDING MEDIATION ANSWER>>>" in rendered
    assert "Proceed with EU-West" in rendered
    assert "opt_a" in rendered
    assert "spec.pdf" in rendered

    # Commit after publish succeeds -> closes waits once, idempotently.
    assert commit_pending_mediation_answers_for_redispatch(lead1, subtask_id=worker_tid, wait_ids=wait_ids2) == 1
    assert commit_pending_mediation_answers_for_redispatch(lead1, subtask_id=worker_tid, wait_ids=wait_ids2) == 0
    assert ledger1.list_waits(open_only=True) == []

    # Path B (C19): Same agent ID reclaiming directly after handback ALSO gets guidance steer (never old task.answer).
    db2 = tmp_path / "c13_steer.db"
    ledger2 = _seed_relayed_worker_question_ledger(db2)
    bridge2 = _RecordingRelayBridge(ledger=ledger2, thread_store=thread_store, team_custody_repo=custody_hb)
    lead2 = _fake_lead_for_mediation(ledger2, bridge2)
    await relay_worker_question_to_person(
        lead2, relay_question_label="Q1", current_task_id=root_tid, lead_question_id="q-lead-c13-b"
    )
    verified2 = _make_fake_verified_answer(
        lead_question_id="q-lead-c13-b",
        root_task_id=root_tid,
        text="Use US-East",
        selected_choice_ids=["opt_b"],
        attachments=[att_wire],
    )
    assert await try_forward_relayed_task_answer(
        bridge=bridge2, verified=verified2, custody_repo=custody_hb, sender_is_gateway=True
    )
    count = await deliver_pending_mediation_answers_for_subtask(
        bridge=bridge2, subtask_id=worker_tid, holder_agent_id="worker-1"
    )
    assert count == 1
    assert bridge2.sent_answers == []
    assert len(bridge2.sent_steers) == 1
    assert bridge2.sent_steers[0]["holder_agent_id"] == "worker-1"
    assert bridge2.sent_steers[0]["action_type"] == "guidance"
    assert "Use US-East" in bridge2.sent_steers[0]["guidance_text"]
    assert bridge2.sent_steers[0]["attachments"] == [att_wire]
    assert ledger2.list_waits(open_only=True) == []


@pytest.mark.asyncio
async def test_c14_escalation_turn_completes_cleanly_after_relay_and_coordination_actions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C14: Escalation task completes cleanly through complete_task and leaves_task_open is False."""

    from custom_agents.structured_llm_messages import TaskQueryAction
    from custom_agents.turn_action_outbox_runtime import (
        _comms_message_from_turn_action,
        _execute_turn_action_record,
    )
    from custom_agents.turn_work_notes import action_starts_wait, decision_finishes_task, leaves_task_open
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    # 1. Relay action on escalation task -> completes escalation task, action_starts_wait=False, leaves_task_open=False.
    db_relay = tmp_path / "c14_relay.db"
    root_tid = "task-root-relay-1"
    worker_tid = "task-sub-relay-1"
    worker_qid = "q-worker-relay-1"
    ledger = _seed_relayed_worker_question_ledger(db_relay)
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store)

    completed_tasks: list[str] = []
    scheduled_aar_batches: list[Any] = []
    marked_records: list[tuple[str, str]] = []
    fake_batch = SimpleNamespace(batch_id="aar-batch-c20")

    class _DirectOps:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    record = SimpleNamespace(
        action_id="act-c14-1",
        idempotency_key="idem-c14-1",
        status="pending",
        phase="init",
        source_task_id=worker_qid,
        side_effects=None,
    )
    fake_tm = SimpleNamespace(
        runtime_state_store=ledger._repository,
        operations_runtime=_DirectOps(),
        get_turn_action_record=lambda rid: record if rid == "act-c14-1" else None,
        complete_task=lambda tid, _ts: (completed_tasks.append(tid), [fake_batch])[1],
        get_task_info=lambda tid: SimpleNamespace(state="completed") if tid in completed_tasks else None,
        mark_turn_action_record=lambda rid, **kw: marked_records.append((rid, str(kw.get("status")))),
    )
    async def _identity_defaults(content: Any, _incoming: Any) -> Any:
        return content

    async def _none_async(**_kw: Any) -> Any:
        return None

    async def _schedule_aar(batch: Any) -> None:
        scheduled_aar_batches.append(batch)

    fake_lead = SimpleNamespace(
        id="lead-1",
        name="Lead",
        team_id="team-main",
        named_agent_type="TeamLead",
        is_team_lead=True,
        _protocol1_work_bridge=bridge,
        task_manager=fake_tm,
        instance_config_path=None,
        named_agent_type_queue_map={},
        _agent_id_by_name={},
        _logger=logging.getLogger("test_c14"),
        _comms_message_from_turn_action=lambda act: _comms_message_from_turn_action(None, act),
        _apply_runtime_content_defaults=_identity_defaults,
        _validate_task_turn_llm_output=lambda **_kw: None,
        _parsed_comms_routing_snapshot=lambda _msg, _hdr: {},
        _validate_outbound_request_routing=lambda **_kw: None,
        _suppress_post_activation_plan_bypass=_none_async,
        _schedule_after_action_report_batch_review=_schedule_aar,
    )

    relay_action = TaskQueryAction(
        task_query=TaskQuery(
            task_query_id="q-lead-c14-1",
            query_type=MessageMetaType.REQUEST,
            relay_question_label="Q1",
        )
    )
    decision = SimpleNamespace(actions=[relay_action])
    assert action_starts_wait(relay_action) is False
    assert decision_finishes_task(decision) is True
    assert leaves_task_open(decision) is False

    esc_task = Task(
        task_id=worker_qid,
        parent_task_id=worker_tid,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Which cluster should I deploy to?",
    )
    esc_meta = MessageMeta(
        root_task_id=root_tid,
        manager_escalation=ManagerEscalationContext(
            escalation_id=worker_qid,
            escalation_type="needs_user_input",
            source_task_id=worker_tid,
            root_task_id=root_tid,
            reply_question_id=worker_qid,
            reply_worker_agent_id="worker-1",
            reply_worker_task_id=worker_tid,
        ),
    )
    esc_header = MessageHeader(
        message_id="msg-esc-1",
        from_agent_id="worker-1",
        to_routing_path="lead-1",
        response_routing_key="worker-1",
    )
    await _execute_turn_action_record(
        fake_lead,
        record_id="act-c14-1",
        action=relay_action,
        incoming_content=esc_task,
        incoming_header=esc_header,
        incoming_meta=esc_meta,
    )
    assert completed_tasks == [worker_qid]
    assert scheduled_aar_batches == [fake_batch]
    assert marked_records[-1] == ("act-c14-1", "completed")
    assert len(bridge.sent_questions) == 1
    assert bridge.sent_answers == []

    # 2. Coordination answer_from_subtask & wait_for_subtask also finish the escalation task cleanly.
    db_coord = tmp_path / "c14_coord.db"
    coord_ledger = _seed_two_subtask_coordination_ledger(db_coord)
    coord_ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {
                "task_id": "task-sub-s1",
                "sequence": 1,
                "intent_version": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Q4 revenue: $12.4M"},
                },
            },
            event_id="task.result:s1:c14",
            task_id="task-root-coord-1",
            root_task_id="task-root-coord-1",
            person_ref="person:alice",
            direction="inbound",
            message_id="msg-s1-c14",
        ),
        durable=True,
    )
    coord_bridge = _RecordingRelayBridge(
        ledger=coord_ledger,
        thread_store=_FakeThreadStore({"task-root-coord-1": _root_person_thread("task-root-coord-1")}),
        team_custody_repo=_FakeCustodyRepo(
            {("team-main", "task-sub-s2"): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-asker-1")}
        ),
    )
    coord_completed: list[str] = []
    coord_record = SimpleNamespace(
        action_id="act-c14-2",
        idempotency_key="idem-c14-2",
        status="pending",
        phase="init",
        source_task_id="q-coord-1",
        side_effects=None,
    )
    coord_lead = SimpleNamespace(
        id="lead-1",
        name="Lead",
        team_id="team-main",
        named_agent_type="TeamLead",
        is_team_lead=True,
        _protocol1_work_bridge=coord_bridge,
        instance_config_path=None,
        named_agent_type_queue_map={},
        _agent_id_by_name={},
        task_manager=SimpleNamespace(
            runtime_state_store=coord_ledger._repository,
            operations_runtime=_DirectOps(),
            get_turn_action_record=lambda rid: coord_record if rid == "act-c14-2" else None,
            complete_task=lambda tid, _ts: (coord_completed.append(tid), [fake_batch])[1],
            get_task_info=lambda tid: SimpleNamespace(state="completed") if tid in coord_completed else None,
            mark_turn_action_record=lambda _rid, **_kw: None,
        ),
        _logger=logging.getLogger("test_c14"),
        _comms_message_from_turn_action=lambda act: _comms_message_from_turn_action(None, act),
        _apply_runtime_content_defaults=_identity_defaults,
        _validate_task_turn_llm_output=lambda **_kw: None,
        _parsed_comms_routing_snapshot=lambda _msg, _hdr: {},
        _validate_outbound_request_routing=lambda **_kw: None,
        _suppress_post_activation_plan_bypass=_none_async,
    )
    coord_action = TaskQueryAction(
        task_query=TaskQuery(
            task_query_id="q-coord-1",
            query_type=MessageMetaType.RESPONSE,
            target_question_label="Q1",
            answer_from_subtask="S1",
        )
    )
    assert leaves_task_open(SimpleNamespace(actions=[coord_action])) is False
    coord_esc_task = Task(
        task_id="q-coord-1",
        parent_task_id="task-sub-s2",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Need S1 output",
    )
    coord_esc_meta = MessageMeta(
        root_task_id="task-root-coord-1",
        manager_escalation=ManagerEscalationContext(
            escalation_id="q-coord-1",
            escalation_type="needs_user_input",
            source_task_id="task-sub-s2",
            root_task_id="task-root-coord-1",
            reply_question_id="q-coord-1",
            reply_worker_agent_id="worker-asker-1",
            reply_worker_task_id="task-sub-s2",
        ),
    )
    await _execute_turn_action_record(
        coord_lead,
        record_id="act-c14-2",
        action=coord_action,
        incoming_content=coord_esc_task,
        incoming_header=esc_header,
        incoming_meta=coord_esc_meta,
    )
    assert coord_completed == ["q-coord-1"]
    assert len(coord_bridge.sent_answers) == 1


@pytest.mark.asyncio
async def test_c15_real_bridge_thread_record_store_resolves_person_route_and_rejects_frozen_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C15: Real AgentProtocol1WorkBridge._thread_record_store() drives relay & holder resolution; no frozen fallback."""

    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_agents.worker_mediation import (
        relay_worker_question_to_person,
        resolve_current_subtask_holder,
    )
    from storage.protocol1_replay_ledger import ReplayAdmission
    from storage.thread_record_sql import (
        TaskThreadDelegationRow,
        ThreadRecordChanges,
    )

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    db_path = tmp_path / "c15_real_store.db"
    root_tid = "task-root-relay-1"
    worker_tid = "task-sub-relay-1"
    ledger = _seed_relayed_worker_question_ledger(db_path)
    store = ledger._repository
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    store.commit_protocol1_replay_with_thread_changes(
        team_id="team-main",
        owner_agent_id="lead-1",
        replay_admission=ReplayAdmission(
            receiver_scope="agent:lead-1",
            installation="inst-1",
            runtime="rt-1",
            membership_epoch=1,
            message_id="msg-c15-seed",
            kind="task.request",
            frame_digest="0" * 64,
            idempotency_key="idem-c15-seed",
            admitted_at_utc=now_dt,
            keep_until_utc=now_dt,
        ),
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                _root_person_thread(
                    root_tid,
                    delivery_edge="real-gw-edge-9",
                    delivery_ref="dref-real-9",
                ).row,
            ),
            upsert_delegations=(
                TaskThreadDelegationRow(
                    team_id="team-main",
                    owner_agent_id="lead-1",
                    child_task_id=worker_tid,
                    parent_task_id=root_tid,
                    target_kind="pool",
                    target_id="researcher",
                    holder_agent_id="worker-live-9",
                    status="open",
                    opened_at=now,
                    updated_at=now,
                ),
            ),
        ),
    )

    # Real AgentProtocol1WorkBridge instance with NO injected thread_store attribute.
    bridge = object.__new__(AgentProtocol1WorkBridge)
    bridge.team_id = "team-main"
    bridge.agent_id = "lead-1"
    bridge._runtime_state_store = store
    bridge._work_ledger = lambda: ledger  # type: ignore[method-assign]
    sent_qs: list[dict[str, Any]] = []

    async def _send_q(**kwargs: Any) -> dict[str, Any]:
        sent_qs.append(dict(kwargs))
        return {"published": True}

    bridge.send_task_question = _send_q  # type: ignore[method-assign]

    assert bridge.thread_store is not None
    lead = _fake_lead_for_mediation(ledger, bridge)
    res = await relay_worker_question_to_person(
        lead, relay_question_label="Q1", current_task_id=root_tid, lead_question_id="q-lead-c15"
    )
    assert res["reply_edge"] == "real-gw-edge-9"
    assert sent_qs[0]["delivery_ref"] == "dref-real-9"

    # Holder resolution reads delegation_holder() from the real bridge._thread_record_store().
    resolved = resolve_current_subtask_holder(
        team_id="team-main",
        subtask_id=worker_tid,
        root_task_id=root_tid,
        fallback_agent_id="worker-frozen-stale",
        custody_repo=None,
        thread_store=bridge._thread_record_store(),
    )
    assert resolved.status == "claimed"
    assert resolved.holder_agent_id == "worker-live-9"

    # C15: When neither custody nor thread store knows a live holder, NEVER return frozen fallback_agent_id.
    unknown = resolve_current_subtask_holder(
        team_id="team-main",
        subtask_id="subtask-with-no-live-holder",
        root_task_id=root_tid,
        fallback_agent_id="worker-frozen-stale",
        custody_repo=None,
        thread_store=bridge._thread_record_store(),
    )
    assert unknown.status == "unknown"
    assert unknown.holder_agent_id is None


@pytest.mark.asyncio
async def test_c16_withdrawn_and_cancelled_subtask_cleans_up_open_relay_and_coordination_waiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C16: Stopping/withdrawing a subtask closes both its open person relay and linked sibling waiters idempotently."""

    from custom_agents.worker_mediation import (
        cleanup_mediation_for_terminal_subtask,
        link_coordination_wait_to_subtask,
        relay_worker_question_to_person,
    )
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    db_path = tmp_path / "c16_stop_cleanup.db"
    root_tid = "task-root-coord-1"
    dep_sub_tid = "task-sub-s1"
    asker_sub_tid = "task-sub-s2"
    ledger = _seed_two_subtask_coordination_ledger(db_path)

    # Also open a person-bound question from S1 itself and relay it to the person.
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {
                "question_id": "q-s1-input-1",
                "task_id": dep_sub_tid,
                "sequence": 1,
                "text": "Should I include legacy rows?",
                "can_answer": "person",
                "purpose": {"type": "input", "allow_free_text": True},
            },
            event_id="task.question:q-s1-input-1",
            task_id=root_tid,
            root_task_id=root_tid,
            person_ref="person:alice",
            direction="inbound",
            sender_agent_id="worker-s1",
        ),
        durable=True,
    )
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    custody = _FakeCustodyRepo(
        {
            ("team-main", dep_sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-s1"),
            ("team-main", asker_sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-asker-1"),
        }
    )
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store, team_custody_repo=custody)
    lead = _fake_lead_for_mediation(ledger, bridge)

    # S2 waits on S1 (Q1), and S1's own question (Q2) is relayed to the person.
    await link_coordination_wait_to_subtask(
        lead, question_ref="Q1", dependency_subtask_label="S1", current_task_id=root_tid
    )
    await relay_worker_question_to_person(
        lead, relay_question_label="Q2", current_task_id=root_tid, lead_question_id="q-lead-c16-s1"
    )

    # Subtask S1 is stopped/withdrawn (no task.result ever arrives).
    summary = await cleanup_mediation_for_terminal_subtask(
        bridge=bridge,
        subtask_id=dep_sub_tid,
        reason="request_ended",
        custody_repo=custody,
    )
    assert summary == {"relays_closed": 1, "coordination_closed": 1}
    targets = {(c["recipient_target"], c["recipient_id"], c["question_id"], c["reason"]) for c in bridge.sent_closes}
    assert ("edge", "gw-edge-1", "q-lead-c16-s1", "request_ended") in targets
    assert ("agent", "worker-asker-1", "q-coord-1", "request_ended") in targets

    # Idempotent: calling cleanup a second time sends nothing new.
    summary_again = await cleanup_mediation_for_terminal_subtask(
        bridge=bridge,
        subtask_id=dep_sub_tid,
        reason="request_ended",
        custody_repo=custody,
    )
    assert summary_again == {"relays_closed": 0, "coordination_closed": 0}
    assert len(bridge.sent_closes) == 2


def test_c17_notify_user_predicate_logs_warning_when_thread_record_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C17: Missing TaskThreadRecord on a non-lead turn logs a structured warning rather than silently returning."""

    agent = SimpleNamespace(
        id="worker-c17",
        team_id="team-main",
        is_team_lead=False,
        _protocol1_work_bridge=None,
        task_manager=None,
    )
    with caplog.at_level("WARNING", logger="custom_agents.tool_presentation"):
        withheld = topology_withheld_functions(agent, task_id="task-missing-record")
    assert withheld == frozenset()
    assert any("tool_presentation_thread_record_missing" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_f2_relayed_answer_and_coordination_after_handback_reclaim_deliver_guidance_and_skip_stale_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2: When asking subtask hands back and re-claims on a new custody_token/holder before answer arrives,
    deliver via send_task_steer(guidance) with preserved wire attachments/text_file and skip stale question.closed."""
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_agents.worker_mediation import (
        deliver_coordination_waits_for_subtask,
        link_coordination_wait_to_subtask,
        relay_worker_question_to_person,
        try_forward_relayed_task_answer,
        try_propagate_relayed_question_closed,
    )
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    # Part A: Relayed person answer after W1(token=1) hands back and W2(token=2) claims.
    db_relay = tmp_path / "f2_relay.db"
    root_tid = "task-root-f2"
    sub_tid = "task-sub-f2"
    ledger = _seed_two_subtask_coordination_ledger(
        db_relay, root_tid=root_tid, dep_sub_tid="task-sub-other", asker_sub_tid=sub_tid, worker_qid="q-w-f2"
    )
    custody = _FakeCustodyRepo(
        {("team-main", sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-1", custody_token=1)}
    )
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store, team_custody_repo=custody)
    lead = _fake_lead_for_mediation(ledger, bridge)

    relayed = await relay_worker_question_to_person(
        lead,
        relay_question_label="Q1",
        current_task_id=root_tid,
        lead_question_id="q-lead-f2",
        bridge=bridge,
    )
    assert relayed["lead_question_id"] == "q-lead-f2"

    # Subtask hands back and is re-claimed by worker-2 on custody_token=2 BEFORE person answers!
    custody._records[("team-main", sub_tid)] = SimpleNamespace(
        state=STATE_CLAIMED, holder_agent_id="worker-2", custody_token=2
    )
    att = {
        "attachment_id": "att_person_f2",
        "kind": "document",
        "blob": {"sha256": "b" * 43, "size": 55, "media_type": "text/plain", "name": "spec.txt"},
    }
    text_file = {"sha256": "c" * 43, "size": 9999, "media_type": "text/plain", "name": "answer.txt"}
    from tests.team_services_support import make_test_verified_frame

    verified_ans = make_test_verified_frame(
        "task.answer",
        {
            "question_id": "q-lead-f2",
            "task_id": root_tid,
            "text": "Proceed with CSV format.",
            "text_file": text_file,
            "attachments": [att],
            "selected_choice_ids": ["csv"],
        },
        frame=SimpleNamespace(kind="task.answer", message_id="msg-ans-f2"),
        authority=None,
    )
    handled = await try_forward_relayed_task_answer(
        bridge=bridge,
        verified=verified_ans,
        custody_repo=custody,
        sender_is_gateway=True,
    )
    assert handled is True
    assert bridge.sent_answers == [], "Must NOT send task.answer for old question_id to a new custody run"
    assert len(bridge.sent_steers) == 1
    steer = bridge.sent_steers[0]
    assert steer["holder_agent_id"] == "worker-2"
    assert steer["task_id"] == sub_tid
    assert steer["action_type"] == "guidance"
    assert steer["guidance_source"] == "person"
    assert "Proceed with CSV format." in steer["guidance_text"]
    assert len(steer["attachments"]) == 2  # wire_text_file + att

    # Part A2: Relay question.closed after custody moved -> skipped (not sent to new run)!
    db_close = tmp_path / "f2_close.db"
    ledger_c = _seed_two_subtask_coordination_ledger(
        db_close, root_tid=root_tid, dep_sub_tid="task-sub-other", asker_sub_tid=sub_tid, worker_qid="q-w-f2-close"
    )
    custody_c = _FakeCustodyRepo(
        {("team-main", sub_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-1", custody_token=1)}
    )
    bridge_c = _RecordingRelayBridge(ledger=ledger_c, thread_store=thread_store, team_custody_repo=custody_c)
    lead_c = _fake_lead_for_mediation(ledger_c, bridge_c)
    await relay_worker_question_to_person(
        lead_c, relay_question_label="Q1", current_task_id=root_tid, lead_question_id="q-lead-f2-c", bridge=bridge_c
    )
    # Same agent_id re-claims on custody_token=2 -> still a DIFFERENT run!
    custody_c._records[("team-main", sub_tid)] = SimpleNamespace(
        state=STATE_CLAIMED, holder_agent_id="worker-1", custody_token=2
    )
    closed_ok = await try_propagate_relayed_question_closed(
        bridge=bridge_c,
        decoded_closed=SimpleNamespace(question_id="q-lead-f2-c", reason="expired"),
        custody_repo=custody_c,
    )
    assert closed_ok is True
    assert bridge_c.sent_closes == [], "Must skip stale question.closed for old question_id on new custody_token"

    # Part B: Coordination delivery after asking subtask hands back and re-claims on custody_token=2!
    db_coord = tmp_path / "f2_coord.db"
    dep_tid = "task-sub-s1"
    asker_tid = "task-sub-s2"
    ledger_k = _seed_two_subtask_coordination_ledger(
        db_coord, root_tid=root_tid, dep_sub_tid=dep_tid, asker_sub_tid=asker_tid, worker_qid="q-coord-f2"
    )
    custody_k = _FakeCustodyRepo(
        {("team-main", asker_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-asker-1", custody_token=1)}
    )
    bridge_k = _RecordingRelayBridge(ledger=ledger_k, thread_store=thread_store, team_custody_repo=custody_k)
    lead_k = _fake_lead_for_mediation(ledger_k, bridge_k)
    linked = await link_coordination_wait_to_subtask(
        lead_k, question_ref="Q1", dependency_subtask_label="S1", current_task_id=root_tid
    )
    assert linked["linked"] is True
    # Asking subtask hands back & re-claims on custody_token=2 before S1 finishes!
    custody_k._records[("team-main", asker_tid)] = SimpleNamespace(
        state=STATE_CLAIMED, holder_agent_id="worker-asker-2", custody_token=2
    )
    dep_att = {
        "attachment_id": "att_dep_f2",
        "kind": "document",
        "blob": {"sha256": "d" * 43, "size": 42, "media_type": "text/csv", "name": "dep.csv"},
    }
    verified_dep_res = make_test_verified_frame(
        "task.result",
        {
            "task_id": dep_tid,
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Dependency S1 output ready."},
                "artifacts": [dep_att],
            },
        },
        frame=SimpleNamespace(kind="task.result", message_id="msg-dep-f2"),
    )
    # Apply ledger effect just as bridge does, then deliver coordination waits.
    _ = build_ledger_effect_changes
    count = await deliver_coordination_waits_for_subtask(
        bridge=bridge_k,
        subtask_id=dep_tid,
        outcome_state="completed",
        verified=verified_dep_res,
        custody_repo=custody_k,
    )
    assert count == 1
    assert bridge_k.sent_answers == []
    assert len(bridge_k.sent_steers) == 1
    assert bridge_k.sent_steers[0]["holder_agent_id"] == "worker-asker-2"
    assert "Dependency S1 output ready." in bridge_k.sent_steers[0]["guidance_text"]
    assert bridge_k.sent_steers[0]["attachments"] == [dep_att]


@pytest.mark.asyncio
async def test_f7_outbound_escalation_encodes_typed_fields_and_routes_for_person_notice_to_task_report() -> None:
    """F7: build_escalation_task_question_body honors can_answer, allow_free_text, and question_purpose_type/details,
    and dispatch_agent_protocol1_outbound routes non-blocking for_person notices to task.report(kind='notice')."""
    from custom_agents.protocol1_delegation import build_escalation_task_question_body
    from custom_agents.protocol1_work import dispatch_agent_protocol1_outbound
    from custom_messages.contracts.routing_v1 import (
        ManagerEscalationContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType

    # 1) needs_user_input defaults can_answer='person' and honors allow_free_text=False.
    esc_input = ManagerEscalationContext(
        escalation_id="esc-f7-1",
        escalation_type="needs_user_input",
        source_task_id="sub-f7",
        allow_free_text=False,
        choice_mode="single",
        choices=[{"option_id": "a", "label": "Option A"}],
    )
    body_input = build_escalation_task_question_body(
        question_id="q-f7-1",
        task_id="sub-f7",
        text="Pick option A?",
        escalation=esc_input,
    )
    assert body_input["can_answer"] == "person"
    assert body_input["purpose"]["type"] == "input"
    assert body_input["purpose"]["allow_free_text"] is False

    # 2) Explicit question_purpose_type='budget' + details + explicit can_answer='lead'.
    esc_budget = ManagerEscalationContext(
        escalation_id="esc-f7-2",
        escalation_type="manager_review",
        source_task_id="sub-f7",
        can_answer="lead",
        question_purpose_type="budget",
        question_purpose_details={"asked": "time"},
    )
    body_budget = build_escalation_task_question_body(
        question_id="q-f7-2",
        task_id="sub-f7",
        text="Need more time to finish scraping.",
        escalation=esc_budget,
    )
    assert body_budget["can_answer"] == "lead"
    assert body_budget["purpose"] == {"type": "budget", "asked": "time"}

    # 3) Non-blocking for_person=True notice escalation -> routed to send_task_report(notice_task=...), NOT task.question!
    reports_sent: list[dict[str, Any]] = []
    questions_sent: list[dict[str, Any]] = []

    async def _send_report(**kwargs: Any) -> dict[str, Any]:
        reports_sent.append(dict(kwargs))
        return {"published": True}

    async def _send_question(**kwargs: Any) -> dict[str, Any]:
        questions_sent.append(dict(kwargs))
        return {"published": True}

    worker = SimpleNamespace(
        id="worker-f7",
        team_id="team-main",
        is_team_lead=False,
        _protocol1_work_bridge=SimpleNamespace(
            agent_id="worker-f7",
            team_id="team-main",
            send_task_report=_send_report,
            send_agent_task_question=_send_question,
        ),
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
    )
    notice_esc = ManagerEscalationContext(
        escalation_id="esc-notice-f7",
        escalation_type="manager_review",
        source_task_id="sub-f7",
        for_person=True,
        notice_urgency="urgent",
    )
    env = SimpleNamespace(
        msg_content=Task(
            task_id="rep-notice-f7",
            parent_task_id="sub-f7",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Rate limit hit on upstream API; retrying in 60s.",
        ),
        msg_meta=MessageMeta(
            is_response_requested=False,
            manager_escalation=notice_esc,
        ),
        msg_header=MessageHeader(from_agent_id="worker-f7", to_routing_path="lead-1"),
    )
    dispatched = await dispatch_agent_protocol1_outbound(
        worker,
        envelope=env,  # type: ignore[arg-type]
        routing_key="lead-1",
    )
    assert dispatched is True
    assert questions_sent == []
    assert len(reports_sent) == 1
    assert reports_sent[0]["recipient_agent_id"] == "lead-1"
    assert reports_sent[0]["for_person"] is True
    assert reports_sent[0]["notice_urgency"] == "urgent"
    assert reports_sent[0]["notice_task"].task_id == "rep-notice-f7"


@pytest.mark.asyncio
async def test_f8_answer_coordination_from_subtask_records_pending_delivery_when_unclaimed_and_f10_rejects_cycles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F8: unclaimed asking subtask persists pending_delivery instead of raising RuntimeError;
    F10: link_coordination_wait_to_subtask rejects circular waits (S1 -> S2 -> S1) with ValueError."""
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_agents.worker_mediation import (
        answer_coordination_from_subtask,
        coordination_wait_id,
        link_coordination_wait_to_subtask,
    )
    from storage.team_custody_repository import STATE_CLAIMED, STATE_HANDED_BACK

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    # F8: Asking subtask S2 is HANDED_BACK when S1 is already completed -> persists pending_delivery cleanly!
    db_f8 = tmp_path / "f8.db"
    root_tid = "task-root-f8"
    s1_tid = "task-sub-s1"
    s2_tid = "task-sub-s2"
    ledger = _seed_two_subtask_coordination_ledger(
        db_f8, root_tid=root_tid, dep_sub_tid=s1_tid, asker_sub_tid=s2_tid, worker_qid="q-f8"
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {
                "task_id": s1_tid,
                "sequence": 2,
                "intent_version": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "S1 finished result."},
                },
            },
            event_id=f"task.result:{s1_tid}:m1",
            task_id=root_tid,
            root_task_id=root_tid,
            person_ref="person:alice",
            direction="inbound",
            message_id="m1",
        ),
        durable=True,
    )
    custody = _FakeCustodyRepo(
        {("team-main", s2_tid): SimpleNamespace(state=STATE_HANDED_BACK, holder_agent_id=None, custody_token=1)}
    )
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})
    bridge = _RecordingRelayBridge(ledger=ledger, thread_store=thread_store, team_custody_repo=custody)
    lead = _fake_lead_for_mediation(ledger, bridge)

    res = await answer_coordination_from_subtask(
        lead,
        question_ref="Q1",
        source_subtask_label="S1",
        current_task_id=root_tid,
    )
    assert res["delivered"] is False
    assert res["pending_delivery"] is True
    wait_rows = [w for w in ledger.list_waits(open_only=True) if w.wait_id == coordination_wait_id("q-f8")]
    assert len(wait_rows) == 1
    assert wait_rows[0].metadata["pending_delivery"]["text"] == "S1 finished result."

    # F10: S2 waits on S1, then S1 asks a question and tries to wait on S2 -> circular wait refused with ValueError!
    db_f10 = tmp_path / "f10.db"
    ledger_c = _seed_two_subtask_coordination_ledger(
        db_f10, root_tid=root_tid, dep_sub_tid=s1_tid, asker_sub_tid=s2_tid, worker_qid="q-s2-needs-s1"
    )
    # Add inbound question from S1 asking about S2.
    ledger_c.apply_changes(
        build_ledger_effect_changes(
            "task.question",
            {
                "question_id": "q-s1-needs-s2",
                "task_id": s1_tid,
                "sequence": 1,
                "text": "Need S2 output first.",
                "can_answer": "lead",
                "purpose": {"type": "coordination", "needs_task_id": s2_tid},
            },
            event_id="task.question:q-s1-needs-s2",
            task_id=root_tid,
            root_task_id=root_tid,
            person_ref="person:alice",
            direction="inbound",
            sender_agent_id="worker-s1",
        ),
        durable=True,
    )
    custody_c = _FakeCustodyRepo(
        {
            ("team-main", s1_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-s1", custody_token=1),
            ("team-main", s2_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-s2", custody_token=1),
        }
    )
    bridge_c = _RecordingRelayBridge(ledger=ledger_c, thread_store=thread_store, team_custody_repo=custody_c)
    lead_c = _fake_lead_for_mediation(ledger_c, bridge_c)

    # First link: S2 -> S1 succeeds.
    link1 = await link_coordination_wait_to_subtask(
        lead_c, question_ref="Q1", dependency_subtask_label="S1", current_task_id=root_tid
    )
    assert link1["linked"] is True

    # Second link: S1 -> S2 creates a cycle S1 -> S2 -> S1 and MUST raise ValueError!
    with pytest.raises(ValueError, match="Circular coordination wait"):
        await link_coordination_wait_to_subtask(
            lead_c, question_ref="Q2", dependency_subtask_label="S2", current_task_id=root_tid
        )


@pytest.mark.asyncio
async def test_c48_handback_before_relay_link_and_immediate_coordination_answer_delivers_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C48: Asking run (sender_agent_id + asking_custody_token) is captured when the worker asks, so
    handback+re-claim BEFORE relay, BEFORE link_coordination_wait_to_subtask, or BEFORE
    answer_coordination_from_subtask delivers via send_task_steer(guidance) instead of invalid task.answer."""
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_agents.worker_mediation import (
        answer_coordination_from_subtask,
        deliver_coordination_waits_for_subtask,
        link_coordination_wait_to_subtask,
        relay_worker_question_to_person,
        try_forward_relayed_task_answer,
    )
    from storage.team_custody_repository import STATE_CLAIMED

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    root_tid = "task-root-c48"
    dep_tid = "task-sub-c48-dep"
    asker_tid = "task-sub-c48-asker"
    thread_store = _FakeThreadStore({root_tid: _root_person_thread(root_tid)})

    def _seed_ledger_with_asking_run(db_path: Path, *, qid: str, sender: str, token: int) -> Any:
        from custom_agents.work_ledger import (
            LABEL_KIND_SUBTASK,
            WorkLedgerChanges,
            WorkLedgerLabelAllocation,
            WorkLedgerTaskUpsert,
        )

        ledger = _open_work_ledger(db_path, team_id="team-main", owner_agent_id="lead-1")
        now_iso = datetime.now(timezone.utc).isoformat()
        ledger.apply_changes(
            WorkLedgerChanges(
                task_upserts=(
                    WorkLedgerTaskUpsert(
                        task_id=root_tid,
                        root_task_id=root_tid,
                        person_ref="person:alice",
                        state="open",
                        now=now_iso,
                    ),
                ),
                label_allocations=(
                    WorkLedgerLabelAllocation(
                        task_id=root_tid,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=dep_tid,
                        idempotency_key=f"sub:{dep_tid}",
                        summary="Dep task",
                        metadata={"child_task_id": dep_tid},
                        now=now_iso,
                    ),
                    WorkLedgerLabelAllocation(
                        task_id=root_tid,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=asker_tid,
                        idempotency_key=f"sub:{asker_tid}",
                        summary="Asker task",
                        metadata={"child_task_id": asker_tid},
                        now=now_iso,
                    ),
                ),
            ),
            durable=True,
        )
        ledger.apply_changes(
            build_ledger_effect_changes(
                "task.question",
                {
                    "question_id": qid,
                    "task_id": asker_tid,
                    "sequence": 1,
                    "text": "Need input from person or sibling",
                    "can_answer": "person",
                    "purpose": {"type": "input", "allow_free_text": True},
                },
                event_id=f"task.question:{qid}",
                task_id=root_tid,
                root_task_id=root_tid,
                person_ref="person:alice",
                direction="inbound",
                sender_agent_id=sender,
                asking_custody_token=token,
            ),
            durable=True,
        )
        return ledger

    # 1) Handback + re-claim (W1 token=1 -> W2 token=2) BEFORE lead relays Q1!
    ledger_r = _seed_ledger_with_asking_run(tmp_path / "c48_relay.db", qid="q-c48-relay", sender="worker-1", token=1)
    # Custody already moved to worker-2 (token=2) BEFORE relay_worker_question_to_person runs!
    custody_r = _FakeCustodyRepo(
        {("team-main", asker_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-2", custody_token=2)}
    )
    bridge_r = _RecordingRelayBridge(ledger=ledger_r, thread_store=thread_store, team_custody_repo=custody_r)
    lead_r = _fake_lead_for_mediation(ledger_r, bridge_r)

    await relay_worker_question_to_person(
        lead_r, relay_question_label="Q1", current_task_id=root_tid, lead_question_id="q-lead-c48", bridge=bridge_r
    )
    from tests.team_services_support import make_test_verified_frame

    verified_ans = make_test_verified_frame(
        "task.answer",
        {"question_id": "q-lead-c48", "task_id": root_tid, "text": "Use JSON."},
        frame=SimpleNamespace(kind="task.answer", message_id="msg-ans-c48"),
        authority=None,
    )
    handled = await try_forward_relayed_task_answer(
        bridge=bridge_r, verified=verified_ans, custody_repo=custody_r, sender_is_gateway=True
    )
    assert handled is True
    assert bridge_r.sent_answers == []
    assert len(bridge_r.sent_steers) == 1
    assert bridge_r.sent_steers[0]["holder_agent_id"] == "worker-2"
    assert "Use JSON." in bridge_r.sent_steers[0]["guidance_text"]

    # 2) Same agent W1 re-claims on token=2 BEFORE link_coordination_wait_to_subtask!
    ledger_l = _seed_ledger_with_asking_run(tmp_path / "c48_link.db", qid="q-c48-link", sender="worker-1", token=1)
    custody_l = _FakeCustodyRepo(
        {("team-main", asker_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-1", custody_token=2)}
    )
    bridge_l = _RecordingRelayBridge(ledger=ledger_l, thread_store=thread_store, team_custody_repo=custody_l)
    lead_l = _fake_lead_for_mediation(ledger_l, bridge_l)

    linked = await link_coordination_wait_to_subtask(
        lead_l, question_ref="Q1", dependency_subtask_label="S1", current_task_id=root_tid
    )
    assert linked["linked"] is True
    verified_dep = make_test_verified_frame(
        "task.result",
        {
            "task_id": dep_tid,
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "S1 done."},
            },
        },
        frame=SimpleNamespace(kind="task.result", message_id="msg-dep-c48"),
    )
    delivered = await deliver_coordination_waits_for_subtask(
        bridge=bridge_l,
        subtask_id=dep_tid,
        outcome_state="completed",
        verified=verified_dep,
        custody_repo=custody_l,
    )
    assert delivered == 1
    assert bridge_l.sent_answers == []
    assert len(bridge_l.sent_steers) == 1
    assert bridge_l.sent_steers[0]["holder_agent_id"] == "worker-1"
    assert "S1 done." in bridge_l.sent_steers[0]["guidance_text"]

    # 3) Handback + re-claim (W1 token=1 -> W2 token=2) BEFORE answer_coordination_from_subtask!
    ledger_a = _seed_ledger_with_asking_run(tmp_path / "c48_ans.db", qid="q-c48-ans", sender="worker-1", token=1)
    dep_att = {
        "attachment_id": "att_c48",
        "kind": "document",
        "blob": {"sha256": "e" * 43, "size": 21, "media_type": "text/plain", "name": "s1.txt"},
    }
    ledger_a.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {
                "task_id": dep_tid,
                "sequence": 2,
                "intent_version": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Already finished S1."},
                    "artifacts": [dep_att],
                },
            },
            event_id=f"task.result:{dep_tid}:m_c48",
            task_id=root_tid,
            root_task_id=root_tid,
            person_ref="person:alice",
            direction="inbound",
            message_id="m_c48",
        ),
        durable=True,
    )
    custody_a = _FakeCustodyRepo(
        {("team-main", asker_tid): SimpleNamespace(state=STATE_CLAIMED, holder_agent_id="worker-2", custody_token=2)}
    )
    bridge_a = _RecordingRelayBridge(ledger=ledger_a, thread_store=thread_store, team_custody_repo=custody_a)
    lead_a = _fake_lead_for_mediation(ledger_a, bridge_a)

    res = await answer_coordination_from_subtask(
        lead_a, question_ref="Q1", source_subtask_label="S1", current_task_id=root_tid
    )
    assert res["delivered"] is True
    assert res["delivered_as_guidance"] is True
    assert bridge_a.sent_answers == []
    assert len(bridge_a.sent_steers) == 1
    assert bridge_a.sent_steers[0]["holder_agent_id"] == "worker-2"
    assert "Already finished S1." in bridge_a.sent_steers[0]["guidance_text"]
    assert bridge_a.sent_steers[0]["attachments"] == [dep_att]


def test_c49_model_escalation_action_validates_question_purpose_and_blocks_setup() -> None:
    """C49 / C51: ModelManagerEscalationAction and ModelDelegateTaskAction validate
    question_purpose_type/details at parse time and block model-supplied 'setup',
    'recovery_checkpoint', 'type' overrides inside details, or invalid detail keys."""
    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import (
        ModelDelegateTaskAction,
        ModelManagerEscalationAction,
    )

    # Valid budget purpose passes Pydantic validation.
    ok = ModelManagerEscalationAction.model_validate(
        {
            "action_type": "manager_escalation",
            "task": {"problem_statement": "Need extra 10 minutes to finish scraping."},
            "escalation": {
                "escalation_type": "manager_review",
                "source_task_id": "sub-c49",
                "question_purpose_type": "budget",
                "question_purpose_details": {"asked": "time"},
            },
        }
    )
    assert ok.escalation.question_purpose_type == "budget"

    # Model-forged 'setup' purpose is rejected at action validation time (not outbox dispatch).
    with pytest.raises(ValidationError, match="Unsupported escalation question_purpose_type"):
        ModelManagerEscalationAction.model_validate(
            {
                "action_type": "manager_escalation",
                "task": {"problem_statement": "Please set up credentials."},
                "escalation": {
                    "escalation_type": "manager_review",
                    "source_task_id": "sub-c49",
                    "question_purpose_type": "setup",
                    "question_purpose_details": {"service": "github", "need": "token"},
                },
            }
        )

    # C51: A 'type' key inside question_purpose_details must NOT override question_purpose_type
    # (neither 'setup' nor 'recovery_checkpoint'), for both ModelManagerEscalationAction and ModelDelegateTaskAction.
    for bad_details in (
        {"type": "setup", "service": "github", "need": "credentials"},
        {"type": "recovery_checkpoint"},
    ):
        with pytest.raises(ValidationError, match="must not contain a 'type' key"):
            ModelManagerEscalationAction.model_validate(
                {
                    "action_type": "manager_escalation",
                    "task": {"problem_statement": "Sneaky override."},
                    "escalation": {
                        "escalation_type": "needs_user_input",
                        "source_task_id": "sub-c51",
                        "question_purpose_type": "scope",
                        "question_purpose_details": bad_details,
                    },
                }
            )
        with pytest.raises(ValidationError, match="must not contain a 'type' key"):
            ModelDelegateTaskAction.model_validate(
                {
                    "action_type": "delegate_task",
                    "task": {"problem_statement": "Sneaky delegate override."},
                    "manager_escalation": {
                        "escalation_type": "needs_user_input",
                        "source_task_id": "sub-c51",
                        "question_purpose_type": "scope",
                        "question_purpose_details": bad_details,
                    },
                }
            )

    # Extra/unknown purpose detail key (e.g. 'deadline') fails at action validation time.
    with pytest.raises(ValidationError):
        ModelManagerEscalationAction.model_validate(
            {
                "action_type": "manager_escalation",
                "task": {"problem_statement": "Need more time."},
                "escalation": {
                    "escalation_type": "manager_review",
                    "source_task_id": "sub-c49",
                    "question_purpose_type": "budget",
                    "question_purpose_details": {"asked": "time", "deadline": "2026-12-07T00:00:00Z"},
                },
            }
        )





