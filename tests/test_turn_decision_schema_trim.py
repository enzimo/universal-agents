"""Golden behavioral and schema-size tests for turn-decision schema trimming.

The golden fixture at ``tests/fixtures/turn_decision_schema_trim_golden.json``
was recorded from unmodified base code before any schema-trimming edits. Every
golden case exercises the full path from model-facing structured output through:

1. ``model_validate`` (and ``to_model_agent_turn_decision`` on compatible wrappers)
2. ``to_runtime_decision``
3. ``turn_action_outbox_runtime._supply_reply_linkage`` + exact outbox action payload
4. ``_comms_message_from_turn_action`` + ``_apply_runtime_content_defaults``
5. Recorded runtime repair anomalies (and ``schedule_install_body`` timing for schedules)

Masking hides only newly generated random IDs and auto-generated default
timestamps when omitted from input; ``parent_task_id``, ``source_*`` fields,
``original_requester``, and explicitly supplied IDs or timestamps are never masked.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.tools.structured_output.structured_output_utils import (
    convert_pydantic_to_tool_spec,
)

from custom_agents.schedule_install_client import schedule_install_body
from custom_agents.strands_agent import UniversalAgent
from custom_agents.structured_llm_messages import (
    COMPATIBLE_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
    COMPATIBLE_WORKER_TURN_DECISION_FORCE_PROMPT,
    FIREWORKS_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
    MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
    MODEL_WORKER_TURN_DECISION_FORCE_PROMPT,
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
    ScheduleMessageAction,
)
from custom_agents import turn_action_outbox_runtime
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType
from scripts.measure_turn_decision_schemas import format_report, measure_all

GOLDEN_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "turn_decision_schema_trim_golden.json"
)

_GENERATED_ID_PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
    "credential_request_id": (re.compile(r"^cred_req_[0-9a-f]{12}$"), "<gen:cred_req>"),
    "signup_request_id": (re.compile(r"^signup_req_[0-9a-f]{12}$"), "<gen:signup_req>"),
    "escalation_id": (re.compile(r"^mgr_escalate_[0-9a-f]{12}$"), "<gen:mgr_escalate>"),
    "report_id": (re.compile(r"^aar_[0-9a-f]{12}$"), "<gen:aar>"),
    "schedule_id": (re.compile(r"^sched_[0-9a-f]{12}$"), "<gen:sched>"),
    "task_query_id": (re.compile(r"^task_query_id_[0-9a-f]{12}$"), "<gen:task_query_id>"),
}
_GENERATED_TASK_ID_RE = re.compile(r"^task_id_[0-9a-f]{12}$")
_ISO_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def _mask_generated(
    value: Any,
    *,
    mask_schedule_created_at: bool,
    parent_key: str | None = None,
) -> Any:
    """Mask only newly generated random IDs and auto-defaulted timestamps."""

    if isinstance(value, dict):
        is_request_task = value.get("task_type") == "request"
        masked: dict[str, Any] = {}
        for key, item in value.items():
            if key in _GENERATED_ID_PATTERNS and isinstance(item, str):
                pattern, token = _GENERATED_ID_PATTERNS[key]
                masked[key] = token if pattern.match(item) else item
            elif key == "task_id" and is_request_task and isinstance(item, str):
                masked[key] = "<gen:task_id>" if _GENERATED_TASK_ID_RE.match(item) else item
            elif (
                key == "created_at"
                and mask_schedule_created_at
                and isinstance(item, str)
                and _ISO_TIMESTAMP_RE.match(item)
            ):
                masked[key] = "<gen:created_at>"
            else:
                masked[key] = _mask_generated(
                    item,
                    mask_schedule_created_at=mask_schedule_created_at,
                    parent_key=key,
                )
        return masked
    if isinstance(value, list):
        return [
            _mask_generated(
                item,
                mask_schedule_created_at=mask_schedule_created_at,
                parent_key=parent_key,
            )
            for item in value
        ]
    return value


def _make_incoming(kind: str) -> Task | TaskQuery:
    if kind == "top_level_task":
        return Task(
            task_id="task_in_top",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Handle the user request.",
        )
    if kind == "delegated_task":
        return Task(
            task_id="task_in_child",
            parent_task_id="task_in_parent",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Handle the delegated task or worker escalation.",
        )
    if kind == "incoming_query":
        return TaskQuery(
            task_query_id="query_in_1",
            parent_task_id="task_in_parent",
            query_type=MessageMetaType.REQUEST,
            message="Please choose an option.",
        )
    raise ValueError(f"Unknown incoming kind: {kind}")


class _RepairCaptureAgent:
    """Minimal agent stub exercising the exact production helper methods."""

    def __init__(self, *, is_team_lead: bool) -> None:
        self.is_team_lead = is_team_lead
        self.named_agent_type = "TeamArchitect" if is_team_lead else "WebResearchAgent"
        self.repairs: list[str] = []

    async def _record_runtime_repair_anomaly(
        self, code: str, *_args: Any, **_kwargs: Any
    ) -> None:
        self.repairs.append(code)


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    model_cls: type[Any]
    is_team_lead: bool
    incoming_kind: str
    payload: dict[str, Any]
    explicit_schedule_created_at: bool = False


GOLDEN_CASES: tuple[GoldenCase, ...] = (
    # --- TeamLead canonical ModelAgentTurnDecision (all 8 action variants) ---
    GoldenCase(
        case_id="lead_delegate_task",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {
                        "problem_statement": "Research recent release notes.",
                        "task_plan": "Search and summarize.",
                    },
                    "target_named_agent_type": "WebResearchAgent",
                    "check_back_after_minutes": 15,
                    "attachment_ids": ["att_1", "att_2"],
                }
            ],
            "summary_for_history": "Delegated research.",
        },
    ),
    GoldenCase(
        case_id="lead_manager_escalation",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "manager_escalation",
                    "task": {"problem_statement": "Escalate for manager review."},
                    "escalation": {
                        "escalation_type": "manager_review",
                        "proposed_config_changes": [{"key": "value"}],
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_task_response_str",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": "All set."},
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_task_response_structured_answer_and_aar",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {
                        "answer": {
                            "answer": "Escalation answered.",
                            "tools_used": ["set_up_tools"],
                        },
                        "task_plan": "Resolved worker escalation.",
                    },
                    "after_action_report": {
                        "summary": "Reusable lesson from escalation.",
                        "durable_context_candidates": ["Use account link first."],
                        "risks_or_followups": ["Verify token expiry."],
                        "evidence_refs": ["task_in_child"],
                        "recommended_importance": "high",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_task_query_request",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_query",
                    "task_query": {
                        "query_type": "request",
                        "message": "Which environment should I use?",
                        "choice_mode": "single",
                        "choices": [
                            {"option_id": "staging", "label": "Staging", "description": "Safe test target"},
                            {"option_id": "prod", "label": "Production"},
                        ],
                        "allow_free_text": True,
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_task_query_response",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="incoming_query",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_query",
                    "task_query": {
                        "query_type": "response",
                        "message": "Use staging.",
                        "selected_choice_ids": ["staging"],
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_schedule_message_once_next_fire_disabled",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Send release reminder."},
                        "next_fire_at": "2026-12-25T09:00:00Z",
                        "enabled": False,
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Scheduled (initially disabled)."},
                },
            ],
        },
    ),
    GoldenCase(
        case_id="lead_schedule_message_interval_with_response",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Check queue health."},
                        "interval_ms": 3600000,
                        "repeat_count": 5,
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Created the hourly check."},
                },
            ],
        },
    ),
    GoldenCase(
        case_id="lead_secure_credential_collection",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "secure_credential_collection_request",
                    "secure_credential_collection_request": {
                        "service_name": "Acme Cloud",
                        "signup_url": "https://acme.example.com",
                        "credential_key": "acme_api_token",
                        "display_name": "Acme API Token",
                        "purpose": "Query Acme Cloud status.",
                        "fields": [
                            {
                                "name": "api_token",
                                "label": "API Token",
                                "field_type": "secret",
                                "required": True,
                            }
                        ],
                        "continue_task": True,
                        "expires_at": "2026-12-31T23:59:00Z",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_signup_automation",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "signup_automation_request",
                    "signup_automation_request": {
                        "service_name": "Acme Cloud",
                        "signup_url": "https://acme.example.com/signup",
                        "desired_username": "acme-bot",
                        "credential_key": "acme_account",
                        "automation_steps": ["Open signup page", "Submit approved form"],
                        "user_approved": True,
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_noop",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [{"action_type": "noop", "reason": "Waiting on external event."}],
        },
    ),
    # --- Worker canonical ModelWorkerTurnDecision (all 6 worker action variants) ---
    GoldenCase(
        case_id="worker_delegate_task_with_escalation_and_attachments",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {"problem_statement": "Need specialist with attached file."},
                    "target_named_agent_type": "TeamArchitect",
                    "attachment_ids": ["att_report"],
                    "manager_escalation": {
                        "escalation_type": "needs_specialist_support",
                        "target_specialist_type": "CodeWritingAgent",
                        "original_requester": "worker_task",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="worker_manager_escalation_scheduled",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "manager_escalation",
                    "task": {"problem_statement": "Scheduled job needs user decision."},
                    "escalation": {
                        "escalation_type": "needs_user_input",
                        "original_requester": "worker_schedule",
                        "source_schedule_id": "sched_daily_1",
                        "source_task_id": "task_in_top",
                        "source_agent_id": "agent_worker_1",
                        "source_agent_name": "WebWorker",
                        "source_named_agent_type": "WebResearchAgent",
                        "choice_mode": "single",
                        "choices": [
                            {"option_id": "retry", "label": "Retry now"},
                            {"option_id": "skip", "label": "Skip today"},
                        ],
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="worker_manager_escalation_worker_result_batch",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "manager_escalation",
                    "task": {"problem_statement": "Daily monitor found 1 change."},
                    "escalation": {
                        "escalation_type": "worker_result",
                        "original_requester": "worker_schedule",
                        "source_schedule_id": "sched_daily_1",
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Reported change to TeamArchitect."},
                    "suppress_outbound_dispatch": True,
                },
            ],
        },
    ),
    GoldenCase(
        case_id="worker_task_response_with_aar",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {
                        "answer": {
                            "answer": "Completed the research.",
                            "tools_used": ["web_search"],
                        }
                    },
                    "after_action_report": {
                        "summary": "API requires pagination cursor.",
                        "durable_context_candidates": ["Use cursor param, not offset."],
                        "risks_or_followups": ["Rate limit is 60/min."],
                        "evidence_refs": ["https://docs.example.com/api"],
                        "recommended_importance": "normal",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="worker_task_query_request",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_query",
                    "task_query": {
                        "query_type": "request",
                        "message": "Confirm target repository branch.",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="worker_schedule_message_cron_with_response",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Build weekday digest."},
                        "cron_expression": "0 9 * * 1-5",
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Digest schedule installed."},
                },
            ],
        },
    ),
    GoldenCase(
        case_id="worker_noop",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [{"action_type": "noop", "reason": "No action needed."}],
        },
    ),
    # --- Compatible & Fireworks wrappers ---
    GoldenCase(
        case_id="compat_lead_delegate_task",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {"problem_statement": "Investigate issue."},
                    "target_named_agent_type": "CodeWritingAgent",
                    "attachment_ids": [],
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_task_response_with_aar",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": "Done via compatible schema."},
                    "after_action_report": {"summary": "Lead AAR via compatible schema."},
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_task_query",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_query",
                    "task_query": {"query_type": "request", "message": "Proceed?"},
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_schedule_message",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Check status."},
                        "interval_ms": 60000,
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Scheduled."},
                },
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_credential_collection",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "secure_credential_collection_request",
                    "secure_credential_collection_request": {
                        "service_name": "Acme",
                        "credential_key": "acme_key",
                        "purpose": "Read Acme data.",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_signup_automation",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "signup_automation_request",
                    "signup_automation_request": {
                        "service_name": "Acme",
                        "signup_url": "https://acme.example.com/signup",
                        "credential_key": "acme_signup",
                        "user_approved": True,
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_noop",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [{"action_type": "noop", "reason": "Nothing to do."}],
        },
    ),
    GoldenCase(
        case_id="compat_worker_delegate_task_escalation_attachments",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {"problem_statement": "Escalate with explicit files."},
                    "target_named_agent_type": "TeamArchitect",
                    "attachment_ids": ["att_1"],
                    "manager_escalation": {
                        "escalation_type": "needs_user_input",
                        "original_requester": "worker_schedule",
                        "source_schedule_id": "sched_42",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_worker_manager_escalation_scheduled",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "manager_escalation",
                    "task": {"problem_statement": "Scheduled worker needs help."},
                    "escalation": {
                        "escalation_type": "needs_user_input",
                        "original_requester": "worker_schedule",
                        "source_schedule_id": "sched_42",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_worker_task_response_with_aar",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": "Worker compatible answer."},
                    "after_action_report": {
                        "summary": "Worker compatible AAR.",
                        "durable_context_candidates": ["Cache key expires hourly."],
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="fireworks_lead_task_response",
        model_cls=FireworksModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": "Fireworks response."},
                }
            ],
        },
    ),
    # --- Inputs explicitly supplying hidden/runtime-owned fields and extra keys ---
    GoldenCase(
        case_id="supplied_task_answer_message_class",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {
                        "answer": {
                            "message_class": "TaskAnswer",
                            "answer": "Explicit message_class accepted.",
                            "tools_used": ["search"],
                        }
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="supplied_schedule_created_at_only",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        explicit_schedule_created_at=True,
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Fire at created_at."},
                        "created_at": "2026-12-25T09:00:00Z",
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Scheduled."},
                },
            ],
        },
    ),
    GoldenCase(
        case_id="supplied_aar_runtime_fields",
        model_cls=ModelWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": "Done."},
                    "after_action_report": {
                        "report_id": "aar_custom_1",
                        "message_class": "AfterActionReport",
                        "source_task_id": "task_in_child",
                        "parent_task_id": "task_in_parent",
                        "source_agent_id": "worker_custom_id",
                        "source_agent_name": "WorkerCustomName",
                        "source_named_agent_type": "WebResearchAgent",
                        "summary": "Supplied AAR metadata.",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="supplied_escalation_id_and_extra_compat",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "manager_escalation",
                    "task": {"problem_statement": "Need clarification."},
                    "escalation": {
                        "escalation_id": "mgr_custom_1",
                        "escalation_type": "needs_user_input",
                        "source_agent_name": "WorkerOne",
                        "reason": "unknown extra key accepted by contract",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="supplied_credential_runtime_fields_and_extra_compat",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "secure_credential_collection_request",
                    "secure_credential_collection_request": {
                        "message_class": "SecureCredentialCollectionRequest",
                        "credential_request_id": "cred_custom_1",
                        "request_type": "request",
                        "parent_task_id": "task_custom_parent",
                        "service_name": "Acme",
                        "credential_key": "acme_key",
                        "purpose": "Read Acme.",
                        "extra_note": "unknown extra key accepted by contract",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="supplied_signup_runtime_fields_and_extra_compat",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "signup_automation_request",
                    "signup_automation_request": {
                        "message_class": "SignupAutomationRequest",
                        "signup_request_id": "signup_custom_1",
                        "request_type": "request",
                        "parent_task_id": "task_custom_parent",
                        "service_name": "Acme",
                        "signup_url": "https://acme.example.com/signup",
                        "credential_key": "acme_signup",
                        "extra_note": "unknown extra key accepted by contract",
                    },
                }
            ],
        },
    ),
)


def _run_golden_case(case: GoldenCase) -> dict[str, Any]:
    parsed = case.model_cls.model_validate(case.payload)
    if isinstance(parsed, FireworksModelAgentTurnDecision):
        canonical = parsed.to_model_agent_turn_decision()
        assert isinstance(canonical, ModelAgentTurnDecision)
    runtime_decision = parsed.to_runtime_decision()
    incoming = _make_incoming(case.incoming_kind)
    agent = _RepairCaptureAgent(is_team_lead=case.is_team_lead)

    outbox_actions: list[dict[str, Any]] = []
    comms_messages: list[dict[str, Any] | None] = []
    schedule_timings: list[dict[str, Any]] = []

    for action in runtime_decision.actions:
        # Mirror turn_action_outbox_runtime._execute_turn_decision_outbox line 2250-2251.
        turn_action_outbox_runtime._supply_reply_linkage(action, incoming)
        outbox_actions.append(action.model_dump(mode="json", exclude_none=True))
        comms = turn_action_outbox_runtime._comms_message_from_turn_action(agent, action)
        if comms is None:
            comms_messages.append(None)
            continue
        content = asyncio.run(
            UniversalAgent._apply_runtime_content_defaults(
                agent, comms.msg_content, incoming
            )
        )
        comms.msg_content = content
        comms_messages.append(comms.model_dump(mode="json"))
        if isinstance(action, ScheduleMessageAction) and isinstance(
            content, ScheduledMessage
        ):
            install_body = schedule_install_body(
                content,
                mode="create",
                request_id="req_golden",
                default_timezone="UTC",
            )
            schedule_timings.append(
                {
                    "timing": install_body["timing"],
                    "enabled": install_body["enabled"],
                }
            )

    mask_created_at = not case.explicit_schedule_created_at
    result: dict[str, Any] = {
        "runtime_decision": _mask_generated(
            runtime_decision.model_dump(mode="json"),
            mask_schedule_created_at=mask_created_at,
        ),
        "outbox_actions": _mask_generated(
            outbox_actions,
            mask_schedule_created_at=mask_created_at,
        ),
        "comms_messages": _mask_generated(
            comms_messages,
            mask_schedule_created_at=mask_created_at,
        ),
        "repairs": list(agent.repairs),
    }
    if schedule_timings:
        result["schedule_timings"] = _mask_generated(
            schedule_timings,
            mask_schedule_created_at=mask_created_at,
        )
    return result


def _load_golden_fixture() -> dict[str, Any]:
    return json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case",
    GOLDEN_CASES,
    ids=[case.case_id for case in GOLDEN_CASES],
)
def test_turn_decision_golden_behavior(case: GoldenCase) -> None:
    expected_all = _load_golden_fixture()
    assert case.case_id in expected_all, f"Missing golden expectation for {case.case_id}"
    assert _run_golden_case(case) == expected_all[case.case_id]


def test_golden_fixture_has_exact_case_set() -> None:
    expected_all = _load_golden_fixture()
    assert set(expected_all.keys()) == {case.case_id for case in GOLDEN_CASES}


def test_dict_branch_accepts_worker_and_lead_turn_decisions() -> None:
    worker_agent = SimpleNamespace(is_team_lead=False, named_agent_type="WebResearchAgent")
    lead_agent = SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")

    worker_delegate_dict = {
        "selected_message_type": "AgentTurnDecision",
        "actions": [
            {
                "action_type": "delegate_task",
                "task": {"problem_statement": "Escalate with files."},
                "target_named_agent_type": "TeamArchitect",
                "attachment_ids": ["att_1"],
                "manager_escalation": {
                    "escalation_type": "needs_user_input",
                    "original_requester": "worker_schedule",
                    "source_schedule_id": "sched_dict_1",
                },
            }
        ],
    }
    worker_delegate = turn_action_outbox_runtime._turn_decision_from_structured_output(
        worker_agent, worker_delegate_dict
    )
    assert worker_delegate is not None
    assert worker_delegate.actions[0].attachment_ids == ["att_1"]
    assert worker_delegate.actions[0].manager_escalation is not None
    assert worker_delegate.actions[0].manager_escalation.source_schedule_id == "sched_dict_1"

    worker_aar_dict = {
        "selected_message_type": "AgentTurnDecision",
        "actions": [
            {
                "action_type": "task_response",
                "task": {"answer": "Worker dict answer."},
                "after_action_report": {"summary": "Worker dict AAR."},
            }
        ],
    }
    worker_aar = turn_action_outbox_runtime._turn_decision_from_structured_output(
        worker_agent, worker_aar_dict
    )
    assert worker_aar is not None
    assert worker_aar.actions[0].after_action_report is not None
    assert worker_aar.actions[0].after_action_report.summary == "Worker dict AAR."

    lead_cred_dict = {
        "selected_message_type": "AgentTurnDecision",
        "actions": [
            {
                "action_type": "secure_credential_collection_request",
                "secure_credential_collection_request": {
                    "service_name": "Acme",
                    "credential_key": "acme_dict",
                    "purpose": "Access Acme.",
                },
            }
        ],
    }
    lead_cred = turn_action_outbox_runtime._turn_decision_from_structured_output(
        lead_agent, lead_cred_dict
    )
    assert lead_cred is not None
    assert lead_cred.actions[0].secure_credential_collection_request.credential_key == "acme_dict"


@pytest.mark.parametrize(
    ("model_cls", "prompt", "is_team_lead"),
    [
        (ModelAgentTurnDecision, MODEL_AGENT_TURN_DECISION_FORCE_PROMPT, True),
        (ModelWorkerTurnDecision, MODEL_WORKER_TURN_DECISION_FORCE_PROMPT, False),
        (
            FireworksModelAgentTurnDecision,
            FIREWORKS_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
            True,
        ),
        (
            CompatibleModelAgentTurnDecision,
            COMPATIBLE_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
            True,
        ),
        (
            CompatibleWorkerTurnDecision,
            COMPATIBLE_WORKER_TURN_DECISION_FORCE_PROMPT,
            False,
        ),
    ],
)
def test_force_prompts_align_with_model_schema_fields(
    model_cls: type[Any], prompt: str, is_team_lead: bool
) -> None:
    schema_text = json.dumps(convert_pydantic_to_tool_spec(model_cls)["inputSchema"]["json"])
    assert model_cls.__name__ in prompt
    assert "selected_message_type" in schema_text
    for shared_name in (
        "actions",
        "action_type",
        "task_response",
        "suppress_outbound_dispatch",
        "task_query",
        "query_type",
        "choice_mode",
        "choices",
        "delegate_task",
        "problem_statement",
        "attachment_ids",
        "manager_escalation",
        "escalation",
        "schedule_message",
        "scheduled_message",
        "noop",
    ):
        assert shared_name in prompt
        assert shared_name in schema_text

    if not issubclass(model_cls, FireworksModelAgentTurnDecision):
        assert "escalation_type" in prompt
        assert "escalation_type" in schema_text

    if is_team_lead:
        assert "secure_credential_collection_request" in prompt
        assert "signup_automation_request" in prompt
        assert "secure_credential_collection_request" in schema_text
        assert "signup_automation_request" in schema_text
    else:
        assert "secure_credential_collection_request" not in schema_text
        assert "signup_automation_request" not in schema_text


def test_measurement_script_reports_all_five_models() -> None:
    rows = measure_all()
    names = [row.model_name for row in rows]
    assert names == [
        "ModelAgentTurnDecision",
        "ModelWorkerTurnDecision",
        "CompatibleModelAgentTurnDecision",
        "CompatibleWorkerTurnDecision",
        "FireworksModelAgentTurnDecision",
    ]
    by_name = {row.model_name: row for row in rows}
    assert set(by_name["ModelAgentTurnDecision"].variant_chars.keys()) == {
        "delegate_task",
        "manager_escalation",
        "task_response",
        "task_query",
        "schedule_message",
        "secure_credential_collection_request",
        "signup_automation_request",
        "noop",
    }
    assert set(by_name["ModelWorkerTurnDecision"].variant_chars.keys()) == {
        "delegate_task",
        "manager_escalation",
        "task_response",
        "task_query",
        "schedule_message",
        "noop",
    }
    report = format_report(rows)
    assert "ModelAgentTurnDecision" in report
    assert "ModelWorkerTurnDecision" in report
