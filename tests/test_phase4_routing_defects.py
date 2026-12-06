"""Phase 4 Step 2 tests: complete send_message + msg_meta deletion (A4, C07) and zero repair anomalies (A7, C06)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
import yaml

from access_catalog.catalog import load_catalog
from custom_agents.message_routing import (
    OutgoingRoutingError,
    build_outgoing_meta,
    construct_header,
    resolve_outgoing_routing,
    resolve_requester_routing_key,
)
import custom_agents.structured_llm_messages as slm
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    DelegateTaskAction,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelDelegateTaskAction,
    ModelTaskQueryAction,
    ModelTaskQueryPayload,
    ModelTaskRequestPayload,
    ModelTaskResponseAction,
    ModelTaskResponsePayload,
    ModelWorkerTurnDecision,
    NoOpAction,
    ScheduleMessageAction,
    SecureCredentialCollectionAction,
    SignupAutomationAction,
    StructuredAgentTurnDecision,
    TaskQueryAction,
    TaskResponseAction,
)
from custom_agents.strands_agent import UniversalAgent
from custom_agents.turn_action_outbox_runtime import (
    _comms_message_from_turn_action,
    _supply_reply_linkage,
    _turn_decision_from_comms_message,
    _turn_decision_from_structured_output,
)
from custom_messages.contracts.control_v1 import (
    AgentStatus,
    ControlInstruction,
    NoOpMessage,
    SystemStatusMessage,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
    SignupAutomationResult,
)
from custom_messages.contracts.envelope_v1 import CommsMessage
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import ControlType, MessageMetaType, RequesterType, RoutingType
from custom_tools.providers import communication as communication_provider
from custom_tools.registry import ALL_PROVIDER_TOOLS

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Defect A4: Complete send_message & model-facing msg_meta deletion
# ---------------------------------------------------------------------------


def test_a4_send_message_and_msg_meta_deleted_across_tools_catalog_and_schemas() -> None:
    """send_message (tool + SendMessageAction) and StructuredLLMResponse.msg_meta are completely deleted."""

    # 1a. Communication provider & tool registry expose no send_message tool.
    assert not hasattr(communication_provider, "send_message")
    provider_tool_names = [getattr(tool_fn, "__name__", "") for tool_fn in communication_provider.PROVIDER.tools]
    assert "send_message" not in provider_tool_names
    assert "notify_user" in provider_tool_names

    all_registry_tool_names = {getattr(tool_fn, "__name__", "") for tool_fn in ALL_PROVIDER_TOOLS}
    assert "send_message" not in all_registry_tool_names
    assert "notify_user" in all_registry_tool_names

    # 1b. functions.yaml & AccessCatalog have no send_message entry.
    functions_yaml = yaml.safe_load((REPO_ROOT / "ua_definitions/access/tools/functions.yaml").read_text())
    for tool_def in functions_yaml.get("tools", []):
        funcs = tool_def.get("functions") or {}
        assert "send_message" not in funcs, f"Found stale send_message in tool {tool_def.get('tool_id')}"
    assert "send_message" not in (functions_yaml.get("not_offered") or [])

    catalog = load_catalog()
    resolved = catalog.resolve_function("send_message")
    assert resolved.tool_id != "fn:communication"
    assert catalog.resolve_function("notify_user").tool_id == "fn:communication"

    # 1c. structured_llm_messages deleted SendMessageAction and StructuredLLMResponse (with msg_meta).
    assert not hasattr(slm, "SendMessageAction")
    assert not hasattr(slm, "StructuredLLMResponse")
    with pytest.raises(ValidationError):
        StructuredAgentTurnDecision.model_validate(
            {"actions": [{"action_type": "send_message", "message": {}}]}
        )

    # 1d. Zero model-facing turn decision schemas contain send_message or msg_meta.
    for schema_cls in (
        ModelAgentTurnDecision,
        ModelWorkerTurnDecision,
        CompatibleModelAgentTurnDecision,
        CompatibleWorkerTurnDecision,
        FireworksModelAgentTurnDecision,
        StructuredAgentTurnDecision,
    ):
        schema_json = json.dumps(schema_cls.model_json_schema())
        assert '"send_message"' not in schema_json, f"Found send_message in {schema_cls.__name__}"
        assert '"msg_meta"' not in schema_json, f"Found msg_meta in {schema_cls.__name__}"


# ---------------------------------------------------------------------------
# 2. C07: Typed turn action conversion without SendMessageAction
# ---------------------------------------------------------------------------


def test_c07_turn_decision_from_comms_message_converts_all_payloads_without_send_message_action() -> None:
    """Every active payload converts to its typed TurnAction; obsolete 0.9 non-task payloads convert to NoOpAction."""

    dummy_self = SimpleNamespace(id="lead_1")

    # 2a. Active typed payloads.
    del_dec = _turn_decision_from_comms_message(
        dummy_self,
        CommsMessage(
            msg_content=Task(task_type=MessageMetaType.REQUEST, problem_statement="Investigate"),
            msg_meta=MessageMeta(to_named_agent_type="Researcher"),
        ),
    )
    assert len(del_dec.actions) == 1 and isinstance(del_dec.actions[0], DelegateTaskAction)
    assert del_dec.actions[0].target_named_agent_type == "Researcher"

    resp_dec = _turn_decision_from_comms_message(
        dummy_self,
        CommsMessage(
            msg_content=Task(task_type=MessageMetaType.RESPONSE, answer=TaskAnswer(answer="Done")),
        ),
    )
    assert len(resp_dec.actions) == 1 and isinstance(resp_dec.actions[0], TaskResponseAction)

    query_dec = _turn_decision_from_comms_message(
        dummy_self,
        CommsMessage(
            msg_content=TaskQuery(query_type=MessageMetaType.REQUEST, message="Clarify?"),
        ),
    )
    assert len(query_dec.actions) == 1 and isinstance(query_dec.actions[0], TaskQueryAction)

    # Standalone ScheduledMessage without a continuation reply is intentionally refused by SCHEDULE_REQUIRES_CONTINUATION;
    # paired with TaskResponseAction, ScheduleMessageAction validates cleanly as a typed TurnAction.
    sched_msg = ScheduledMessage(
        schedule_id="sched_c07_1",
        schedule_name="Daily check",
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check status"),
        interval_ms=3_600_000,
    )
    with pytest.raises(ValidationError, match="schedule_message must be followed"):
        _turn_decision_from_comms_message(dummy_self, CommsMessage(msg_content=sched_msg))
    sched_decision = StructuredAgentTurnDecision(
        actions=[
            ScheduleMessageAction(
                scheduled_message=slm.StructuredScheduledMessagePayload.model_validate(
                    {
                        **sched_msg.model_dump(mode="json"),
                        "payload": slm.StructuredTaskPayload.model_validate(
                            sched_msg.payload.model_dump(mode="json")
                        ),
                    }
                )
            ),
            TaskResponseAction(
                task=slm.StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer=TaskAnswer(answer="Scheduled."),
                )
            ),
        ]
    )
    assert isinstance(sched_decision.actions[0], ScheduleMessageAction)
    sched_comms = _comms_message_from_turn_action(dummy_self, sched_decision.actions[0])
    assert sched_comms is not None and isinstance(sched_comms.msg_content, ScheduledMessage)

    cred_req = SecureCredentialCollectionRequest(
        parent_task_id="t_cred_1",
        service_name="Example",
        credential_key="example_key",
        display_name="Example Login",
        purpose="Access Example API",
        fields=[
            SecureCredentialFieldSpec(
                name="api_key",
                kind="api_key",
                visibility="secret",
                value_source="user_input",
            )
        ],
    )
    cred_dec = _turn_decision_from_comms_message(dummy_self, CommsMessage(msg_content=cred_req))
    assert len(cred_dec.actions) == 1 and isinstance(cred_dec.actions[0], SecureCredentialCollectionAction)
    assert cred_dec.actions[0].secure_credential_collection_request.credential_key == "example_key"

    signup_req = SignupAutomationRequest(
        parent_task_id="t_sign_1",
        service_name="Example",
        signup_url="https://example.com/signup",
        credential_key="example_signup",
        purpose="Create account",
    )
    signup_dec = _turn_decision_from_comms_message(dummy_self, CommsMessage(msg_content=signup_req))
    assert len(signup_dec.actions) == 1 and isinstance(signup_dec.actions[0], SignupAutomationAction)
    assert signup_dec.actions[0].signup_automation_request.credential_key == "example_signup"

    noop_dec = _turn_decision_from_comms_message(
        dummy_self,
        CommsMessage(msg_content=NoOpMessage(info_message="Already handled")),
    )
    assert len(noop_dec.actions) == 1 and isinstance(noop_dec.actions[0], NoOpAction)
    assert noop_dec.actions[0].reason == "Already handled"

    # 2b. Obsolete / runtime-only payloads degrade cleanly to NoOpAction (never SendMessageAction).
    runtime_only_payloads = [
        AgentStatus(
            self_id="worker_1",
            is_paused=False,
            name="Worker",
            named_agent_type="Researcher",
            agent_role="Researcher",
            status_type=MessageMetaType.RESPONSE,
        ),
        ControlInstruction(type=ControlType.CONTROL_MSG, instruction={"instruction": "stop"}),
        SecureCredentialCollectionResult(
            credential_request_id="req_1",
            parent_task_id="t_1",
            status="credential_stored",
            credential_key="k1",
            service_name="Example",
            message="ok",
        ),
        SignupAutomationResult(
            signup_request_id="s_1",
            parent_task_id="t_1",
            status="signup_completed",
            credential_key="s_key",
            service_name="Example",
            message="ok",
        ),
        SystemStatusMessage(system_status="healthy"),
    ]
    for payload in runtime_only_payloads:
        dec = _turn_decision_from_comms_message(dummy_self, CommsMessage(msg_content=payload))
        assert len(dec.actions) == 1 and isinstance(dec.actions[0], NoOpAction)
        assert payload.__class__.__name__ in dec.actions[0].reason

    # 2c. AgentCreationRequest continues to raise RuntimeError.
    fake_acr = type("AgentCreationRequest", (), {})()
    with pytest.raises(RuntimeError, match="Unsupported final LLM message type AgentCreationRequest"):
        _turn_decision_from_comms_message(dummy_self, SimpleNamespace(msg_content=fake_acr, msg_meta=None))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Defect A7 & C06: Zero repair anomalies on full lifecycle + dead fallback deletion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a7_full_lifecycle_records_zero_repair_anomalies() -> None:
    """Normal person request -> delegation -> question -> answer -> result lifecycle records ZERO repair anomalies."""

    logger = logging.getLogger("test.phase4.a7")
    recorded_repairs: list[tuple[str, str, Any, Any]] = []

    async def capture_repair(
        event: str,
        summary: str,
        *,
        severity: str = "warning",
        related_task_id: Any = None,
        details: Any = None,
    ) -> None:
        _ = severity
        recorded_repairs.append((event, summary, related_task_id, details))

    fake_self = SimpleNamespace(
        id="lead_1",
        name="TeamLead",
        _logger=logger,
        _record_runtime_repair_anomaly=capture_repair,
    )
    gw_ctx = GatewayContext(
        delivery_ref="dr_1234567890abcdef",
        delivery_mode="interactive",
        canonical_user_id="alice",
    )
    person_header = MessageHeader(
        from_agent_id="gw-prod-1",
        to_routing_path="lead_1",
        response_routing_key="edge:gw-prod-1",
        verified_issuer_kind="gateway",
    )
    person_meta = MessageMeta(
        from_agent_name="gw-prod-1",
        msg_correlation_id="corr_a7",
        conversation_id="conv_a7",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=gw_ctx,
    )
    root_task = Task(
        task_id="root_a7",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect module X and summarize.",
    )

    async def run_step(
        action: Any,
        incoming_content: Any,
        incoming_header: MessageHeader,
        incoming_meta: MessageMeta,
        *,
        agent_id: str,
        agent_name: str,
        route_self: bool,
        qmap: dict[str, str],
    ) -> tuple[CommsMessage, str]:
        await _supply_reply_linkage(
            action,
            incoming_content,
            repair_recorder=capture_repair,
            logger=logger,
            agent_id=agent_id,
        )
        comms = _comms_message_from_turn_action(fake_self, action)
        assert comms is not None
        await UniversalAgent._apply_runtime_content_defaults(fake_self, comms.msg_content, incoming_content)  # type: ignore[arg-type]
        out_meta = await build_outgoing_meta(
            llm_meta=comms.msg_meta,
            incoming_meta=incoming_meta,
            from_agent_name=agent_name,
            content=comms.msg_content,
            repair_recorder=capture_repair,
        )
        assert out_meta.gateway_context is not None
        assert out_meta.gateway_context.delivery_ref == "dr_1234567890abcdef"
        hdr = await construct_header(
            comms_message=comms,
            explicit_to_path=None,
            route_response_to_self=route_self,
            agent_id=agent_id,
            agent_name=agent_name,
            team_id="team_1",
            named_agent_type_queue_map=qmap,
            agent_id_by_name={},
            logger=logger,
            repair_recorder=capture_repair,
        )
        route = await resolve_outgoing_routing(
            content=comms.msg_content,
            header=hdr,
            incoming_header=incoming_header,
            incoming_meta=incoming_meta,
            agent_id_by_name={},
            named_agent_type_queue_map=qmap,
            team_id="team_1",
            logger=logger,
            agent_id=agent_id,
            repair_recorder=capture_repair,
        )
        return comms, route

    # 1. Lead delegates to Researcher.
    del_action = _turn_decision_from_structured_output(
        fake_self,
        ModelAgentTurnDecision(
            actions=[
                ModelDelegateTaskAction(
                    task=ModelTaskRequestPayload(problem_statement="Inspect module X"),
                    target_named_agent_type="Researcher",
                )
            ]
        ),
    ).actions[0]
    _del_comms, del_route = await run_step(
        del_action,
        root_task,
        person_header,
        person_meta,
        agent_id="lead_1",
        agent_name="TeamLead",
        route_self=True,
        qmap={"Researcher": "team_1_Researcher"},
    )
    assert del_route == "team_1_Researcher"

    # 2. Worker asks Lead a question (TaskQuery REQUEST).
    worker_in_header = MessageHeader(
        from_agent_id="lead_1",
        to_routing_path="worker_1",
        response_routing_key="lead_1",
        verified_issuer_kind="agent",
    )
    worker_in_meta = MessageMeta(
        from_agent_name="lead_1",
        msg_correlation_id="corr_a7",
        conversation_id="conv_a7",
        requester_type=RequesterType.AGENT_REQUESTER,
        gateway_context=gw_ctx,
    )
    sub_task = Task(
        task_id="sub_a7",
        parent_task_id="root_a7",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect module X",
    )
    q_action = _turn_decision_from_structured_output(
        fake_self,
        ModelAgentTurnDecision(
            actions=[
                ModelTaskQueryAction(
                    task_query=ModelTaskQueryPayload(
                        query_type=MessageMetaType.REQUEST,
                        message="Which branch should I inspect?",
                    )
                )
            ]
        ),
    ).actions[0]
    q_comms, q_route = await run_step(
        q_action,
        sub_task,
        worker_in_header,
        worker_in_meta,
        agent_id="worker_1",
        agent_name="Researcher",
        route_self=True,
        qmap={},
    )
    assert q_route == "lead_1"

    # 3. Lead answers Worker's question (TaskQuery RESPONSE).
    lead_q_in_header = MessageHeader(
        from_agent_id="worker_1",
        to_routing_path="lead_1",
        response_routing_key="worker_1",
        verified_issuer_kind="agent",
    )
    lead_q_in_meta = MessageMeta(
        from_agent_name="worker_1",
        msg_correlation_id="corr_a7",
        conversation_id="conv_a7",
        requester_type=RequesterType.AGENT_REQUESTER,
        gateway_context=gw_ctx,
    )
    ans_action = _turn_decision_from_structured_output(
        fake_self,
        ModelAgentTurnDecision(
            actions=[
                ModelTaskQueryAction(
                    task_query=ModelTaskQueryPayload(
                        query_type=MessageMetaType.RESPONSE,
                        message="Use release/0.10.",
                    )
                )
            ]
        ),
    ).actions[0]
    _ans_comms, ans_route = await run_step(
        ans_action,
        q_comms.msg_content,
        lead_q_in_header,
        lead_q_in_meta,
        agent_id="lead_1",
        agent_name="TeamLead",
        route_self=False,
        qmap={},
    )
    assert ans_route == "worker_1"

    # 4. Worker sends final result to Lead (Task RESPONSE).
    w_res_action = _turn_decision_from_structured_output(
        fake_self,
        ModelAgentTurnDecision(
            actions=[
                ModelTaskResponseAction(
                    task=ModelTaskResponsePayload(answer=TaskAnswer(answer="Module X verified clean."))
                )
            ]
        ),
    ).actions[0]
    _w_res_comms, w_res_route = await run_step(
        w_res_action,
        sub_task,
        worker_in_header,
        worker_in_meta,
        agent_id="worker_1",
        agent_name="Researcher",
        route_self=False,
        qmap={},
    )
    assert w_res_route == "lead_1"

    # 5. Lead asks person a clarifying question (TaskQuery REQUEST) and then sends final result (Task RESPONSE).
    lead_person_q_action = _turn_decision_from_structured_output(
        fake_self,
        ModelAgentTurnDecision(
            actions=[
                ModelTaskQueryAction(
                    task_query=ModelTaskQueryPayload(
                        query_type=MessageMetaType.REQUEST,
                        message="Include raw logs in the summary?",
                    )
                )
            ]
        ),
    ).actions[0]
    _lpq_comms, lpq_route = await run_step(
        lead_person_q_action,
        root_task,
        person_header,
        person_meta,
        agent_id="lead_1",
        agent_name="TeamLead",
        route_self=True,
        qmap={},
    )
    assert lpq_route == "edge:gw-prod-1"

    l_res_action = _turn_decision_from_structured_output(
        fake_self,
        ModelAgentTurnDecision(
            actions=[
                ModelTaskResponseAction(
                    task=ModelTaskResponsePayload(answer=TaskAnswer(answer="Summary complete."))
                )
            ]
        ),
    ).actions[0]
    _l_res_comms, l_res_route = await run_step(
        l_res_action,
        root_task,
        person_header,
        person_meta,
        agent_id="lead_1",
        agent_name="TeamLead",
        route_self=False,
        qmap={},
    )
    assert l_res_route == "edge:gw-prod-1"

    # Full lifecycle assertion: ZERO repair anomalies!
    assert recorded_repairs == [], f"Unexpected repair anomalies recorded: {recorded_repairs}"


@pytest.mark.asyncio
async def test_c06_dead_legacy_routing_fallbacks_deleted_and_fail_explicitly() -> None:
    """C06: Unverified name/queue-map/team-scoped fallbacks are deleted; missing routes and unknown targets raise OutgoingRoutingError."""

    logger = logging.getLogger("test.phase4.c06")
    empty_header = MessageHeader(from_agent_id=None, response_routing_key=None, to_routing_path=RoutingType.NULL_ROUTE.value)
    spoofed_meta = MessageMeta(from_agent_name="TeamLead")

    # 1. resolve_requester_routing_key never guesses from from_agent_name / agent_id_by_name / queue maps.
    resolved = await resolve_requester_routing_key(
        incoming_header=empty_header,
        incoming_meta=spoofed_meta,
        agent_id_by_name={"TeamLead": "lead_1"},
        named_agent_type_queue_map={"TeamLead": "q_lead", "team_1_TeamLead": "q_team_lead"},
        team_id="team_1",
        logger=logger,
        agent_id="worker_1",
    )
    assert resolved is None

    # 2. Both Task(RESPONSE) and requester-bound TaskQuery(REQUEST) raise OutgoingRoutingError when header has no route.
    for content in (
        Task(task_id="t_err_1", task_type=MessageMetaType.RESPONSE, answer=TaskAnswer(answer="Done")),
        TaskQuery(parent_task_id="t_err_1", query_type=MessageMetaType.REQUEST, message="Question?"),
    ):
        with pytest.raises(OutgoingRoutingError, match="no resolvable requester route"):
            await resolve_outgoing_routing(
                content=content,
                header=MessageHeader(from_agent_id="worker_1", to_routing_path=RoutingType.NULL_ROUTE.value),
                incoming_header=empty_header,
                incoming_meta=spoofed_meta,
                agent_id_by_name={"TeamLead": "lead_1"},
                named_agent_type_queue_map={"TeamLead": "q_lead", "team_1_TeamLead": "q_team_lead"},
                team_id="team_1",
                logger=logger,
                agent_id="worker_1",
            )

    # 3. Unresolved to_agent_name in construct_header raises OutgoingRoutingError instead of leaving NULL_ROUTE.
    with pytest.raises(OutgoingRoutingError, match="could not be resolved"):
        await construct_header(
            comms_message=CommsMessage(
                msg_content=Task(task_type=MessageMetaType.REQUEST, problem_statement="Delegate"),
                msg_meta=MessageMeta(to_agent_name="NonExistentAgent"),
            ),
            explicit_to_path=None,
            route_response_to_self=True,
            agent_id="lead_1",
            agent_name="TeamLead",
            team_id="team_1",
            named_agent_type_queue_map={},
            agent_id_by_name={},
            logger=logger,
        )

    # 4. Response with stray to_named_agent_type defers cleanly to requester routing rather than routing to a type queue.
    resp_header = await construct_header(
        comms_message=CommsMessage(
            msg_content=Task(task_id="t_resp_1", task_type=MessageMetaType.RESPONSE, answer=TaskAnswer(answer="Ok")),
            msg_meta=MessageMeta(to_named_agent_type="Researcher"),
        ),
        explicit_to_path=None,
        route_response_to_self=False,
        agent_id="worker_1",
        agent_name="Researcher",
        team_id="team_1",
        named_agent_type_queue_map={"Researcher": "team_1_Researcher"},
        agent_id_by_name={},
        logger=logger,
    )
    assert resp_header.to_routing_path == RoutingType.NULL_ROUTE.value
