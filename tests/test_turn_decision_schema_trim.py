"""Golden behavioral and schema-size tests for turn-decision schema trimming.

The golden fixture at ``tests/fixtures/turn_decision_schema_trim_golden.json``
started from unmodified base code (``release/0.10`` ``959d252b``) before any
schema-trimming edits. Every other original base case remains untouched from
``959d252b``; the intentional exceptions and post-base additions are:

- Four base cases re-recorded on purpose because
  ``turn_action_outbox_runtime._supply_reply_linkage`` now sets omitted
  ``parent_task_id`` before outbox serialization, and the stale
  ``secure_credential_request_parent_task_id_filled`` and
  ``signup_automation_request_parent_task_id_filled`` repair records no longer
  appear: ``lead_secure_credential_collection``, ``lead_signup_automation``,
  ``compat_lead_credential_collection``, and ``compat_lead_signup_automation``.
- Two base cases re-recorded on purpose because credential and signup
  ``parent_task_id`` is now runtime-owned (a mismatched supplied value is still
  accepted by Pydantic validation, then overwritten from the batch's source task
  before outbox save with ``secure_credential_request_parent_task_id_corrected``
  / ``signup_automation_request_parent_task_id_corrected``):
  ``supplied_credential_runtime_fields_and_extra_compat`` and
  ``supplied_signup_runtime_fields_and_extra_compat``.
- Post-base cases added to cover role-scoped ``manager_escalation`` validation,
  compatible/Fireworks variants, and incoming-``TaskQuery`` credential/signup
  parent linkage: ``lead_delegate_task_with_manager_escalation``,
  ``compat_lead_delegate_task_with_manager_escalation``,
  ``compat_lead_manager_escalation``, ``compat_worker_noop``,
  ``compat_worker_schedule_message_with_response``,
  ``compat_worker_task_query``, ``fireworks_lead_delegate_task``,
  ``fireworks_lead_schedule_message``,
  ``lead_secure_credential_collection_from_task_query``, and
  ``lead_signup_automation_from_task_query``.

Every golden case exercises the full path from model-facing structured output
through:

1. ``model_validate`` (and ``to_model_agent_turn_decision`` on compatible wrappers)
2. ``to_runtime_decision``
3. ``turn_action_outbox_runtime._supply_reply_linkage`` + exact outbox action payload
4. ``_comms_message_from_turn_action`` + ``_apply_runtime_content_defaults``
5. Recorded runtime repair anomalies (and ``schedule_install_body`` timing for schedules)

Masking hides only newly generated random IDs and auto-generated default
timestamps when omitted from input; ``parent_task_id``, ``source_*`` fields,
``original_requester``, and explicitly supplied IDs or timestamps are never masked.

Refreshing the golden fixture after intentional contract changes
----------------------------------------------------------------
When a future change intentionally adds an optional field to ``Task``,
``MessageMeta``, ``ScheduledMessage``, or another serialized contract model,
refresh ``tests/fixtures/turn_decision_schema_trim_golden.json`` with::

    PATH="$PWD/.venv/bin:$PATH" python3 tests/test_turn_decision_schema_trim.py --update-golden

Review the resulting fixture diff carefully before committing:
- Only expected additions (for example a new optional field defaulting to
  ``null``/``[]``) or deliberate behavior changes should appear.
- Verify ``action_type``, ``parent_task_id``, ``source_*``,
  ``original_requester``, ``repairs``, ``schedule_timings``, ``msg_meta``,
  and existing ``msg_content`` values have not drifted unexpectedly.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from strands.models._strict_schema import ensure_strict_json_schema
from strands.models.anthropic import AnthropicModel
from strands.models.bedrock import BedrockModel
from strands.models.gemini import GeminiModel
from strands.models.litellm import LiteLLMModel
from strands.models.openai import OpenAIModel
from strands.models.openai_responses import OpenAIResponsesModel
from strands.tools.structured_output._structured_output_context import (
    StructuredOutputContext,
)
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool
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
    StructuredAgentTurnDecision,
    _CONTRACT_SCHEMA_DESCRIPTIONS,
    _HIDDEN_CONTRACT_SCHEMA_FIELDS,
    _prune_unreferenced_defs,
    _strip_schema_titles,
    _validate_contract_schema_descriptions,
    _validate_hidden_contract_schema_fields,
)
from custom_agents import turn_action_outbox_runtime
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
)
from custom_messages.contracts.routing_v1 import ManagerEscalationContext
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.enums import MessageMetaType
from scripts.measure_turn_decision_schemas import (
    count_schema_titles,
    format_report,
    measure_all,
)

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

    _history_task_id_for_content = UniversalAgent._history_task_id_for_content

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
        case_id="lead_delegate_task_with_manager_escalation",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {
                        "problem_statement": "Delegate to specialist with escalation metadata.",
                    },
                    "target_named_agent_type": "WebResearchAgent",
                    "manager_escalation": {
                        "escalation_type": "needs_specialist_support",
                        "target_specialist_type": "WebResearchAgent",
                    },
                }
            ],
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
        case_id="compat_lead_delegate_task_with_manager_escalation",
        model_cls=CompatibleModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {
                        "problem_statement": "Delegate to specialist with escalation metadata.",
                    },
                    "target_named_agent_type": "WebResearchAgent",
                    "manager_escalation": {
                        "escalation_type": "needs_specialist_support",
                        "target_specialist_type": "WebResearchAgent",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_lead_manager_escalation",
        model_cls=CompatibleModelAgentTurnDecision,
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
        case_id="compat_worker_task_query",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_query",
                    "task_query": {
                        "query_type": "request",
                        "message": "Confirm branch for compatible worker.",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="compat_worker_schedule_message_with_response",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Build compatible weekday digest."},
                        "cron_expression": "0 9 * * 1-5",
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Compatible digest schedule installed."},
                },
            ],
        },
    ),
    GoldenCase(
        case_id="compat_worker_noop",
        model_cls=CompatibleWorkerTurnDecision,
        is_team_lead=False,
        incoming_kind="delegated_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "noop",
                    "reason": "No worker action needed.",
                }
            ],
        },
    ),
    # FireworksModelAgentTurnDecision is not selected directly by turn.py (which selects
    # Compatible*), but it is the base class for both Compatible turn-decision models.
    GoldenCase(
        case_id="fireworks_lead_delegate_task",
        model_cls=FireworksModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {"problem_statement": "Fireworks delegated task."},
                    "target_named_agent_type": "WebResearchAgent",
                    "attachment_ids": ["att_1"],
                }
            ],
        },
    ),
    GoldenCase(
        case_id="fireworks_lead_schedule_message",
        model_cls=FireworksModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="top_level_task",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Fireworks scheduled check."},
                        "interval_ms": 60000,
                    },
                },
                {
                    "action_type": "task_response",
                    "task": {"answer": "Fireworks schedule created."},
                },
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
    GoldenCase(
        case_id="lead_secure_credential_collection_from_task_query",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="incoming_query",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "secure_credential_collection_request",
                    "secure_credential_collection_request": {
                        "service_name": "Acme Cloud",
                        "credential_key": "acme_api_token",
                        "purpose": "Query Acme Cloud after worker question.",
                    },
                }
            ],
        },
    ),
    GoldenCase(
        case_id="lead_signup_automation_from_task_query",
        model_cls=ModelAgentTurnDecision,
        is_team_lead=True,
        incoming_kind="incoming_query",
        payload={
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "signup_automation_request",
                    "signup_automation_request": {
                        "service_name": "Acme Cloud",
                        "signup_url": "https://acme.example.com/signup",
                        "credential_key": "acme_signup",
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
        expected_canonical_cls = (
            ModelWorkerTurnDecision
            if isinstance(parsed, CompatibleWorkerTurnDecision)
            else ModelAgentTurnDecision
        )
        assert type(canonical) is expected_canonical_cls
    runtime_decision = parsed.to_runtime_decision()
    incoming = _make_incoming(case.incoming_kind)
    agent = _RepairCaptureAgent(is_team_lead=case.is_team_lead)
    source_task_id = agent._history_task_id_for_content(incoming)

    outbox_actions: list[dict[str, Any]] = []
    comms_messages: list[dict[str, Any] | None] = []
    schedule_timings: list[dict[str, Any]] = []

    for action in runtime_decision.actions:
        # Mirror turn_action_outbox_runtime._execute_turn_decision_outbox.
        asyncio.run(
            turn_action_outbox_runtime._supply_reply_linkage(
                action,
                incoming,
                source_task_id=source_task_id,
                repair_recorder=agent._record_runtime_repair_anomaly,
            )
        )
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

    # Model-shaped batches fall back to the single canonical ModelAgentTurnDecision
    # validator for both roles, matching base behavior without narrowing accepted inputs.
    mixed_cred_batch = {
        "selected_message_type": "AgentTurnDecision",
        "actions": [
            {
                "action_type": "delegate_task",
                "task": {"problem_statement": "Check status."},
                "target_named_agent_type": "WebResearchAgent",
            },
            lead_cred_dict["actions"][0],
        ],
    }
    lead_mixed = turn_action_outbox_runtime._turn_decision_from_structured_output(
        lead_agent, mixed_cred_batch
    )
    assert lead_mixed is not None
    assert len(lead_mixed.actions) == 2
    worker_mixed = turn_action_outbox_runtime._turn_decision_from_structured_output(
        worker_agent, mixed_cred_batch
    )
    assert worker_mixed is not None
    assert _mask_generated(
        worker_mixed.model_dump(mode="json"), mask_schedule_created_at=True
    ) == _mask_generated(
        lead_mixed.model_dump(mode="json"), mask_schedule_created_at=True
    )


def _action_properties_by_type(schema_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map each ``action_type`` value to that action's schema ``properties`` dict."""

    items_schema = schema_json["properties"]["actions"]["items"]
    variants = items_schema.get("oneOf")
    if isinstance(variants, list):
        by_type: dict[str, dict[str, Any]] = {}
        for variant in variants:
            props = variant["properties"]
            action_type = props["action_type"]["const"]
            by_type[action_type] = props
        return by_type
    props = items_schema["properties"]
    return {action_type: props for action_type in props["action_type"]["enum"]}


def _schema_has_property_path(
    action_props: dict[str, Any], path: tuple[str, ...]
) -> bool:
    """Return True if every dotted segment exists in nested ``properties`` dicts."""

    current_props: dict[str, Any] = action_props
    for index, segment in enumerate(path):
        if segment not in current_props:
            return False
        if index == len(path) - 1:
            return True
        node = current_props[segment]
        if not isinstance(node, dict):
            return False
        nested = node.get("properties")
        if not isinstance(nested, dict):
            return False
        current_props = nested
    return False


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
    schema_json = convert_pydantic_to_tool_spec(model_cls)["inputSchema"]["json"]
    root_props = schema_json["properties"]
    by_action = _action_properties_by_type(schema_json)
    is_compatible = issubclass(model_cls, FireworksModelAgentTurnDecision)

    assert model_cls.__name__ in prompt
    assert "selected_message_type" in root_props
    assert "actions" in root_props

    # Check every action type and nested field path named in the force prompt against
    # the matching action's schema properties (not substring matches across the schema).
    required_prompt_and_schema_paths: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("task_response", ("task", "answer"), "`actions[].task.answer`"),
        ("task_response", ("suppress_outbound_dispatch",), "`suppress_outbound_dispatch=true`"),
        ("task_query", ("task_query", "query_type"), '`query_type="request"`'),
        ("task_query", ("task_query", "query_type"), '`query_type="response"`'),
        ("task_query", ("task_query", "message"), "`actions[].task_query.message`"),
        ("task_query", ("task_query", "choice_mode"), "`choice_mode`"),
        ("task_query", ("task_query", "choices"), "`choices`"),
        ("delegate_task", ("task", "problem_statement"), "`actions[].task.problem_statement`"),
        ("delegate_task", ("attachment_ids",), "`actions[].attachment_ids`"),
        ("manager_escalation", ("task", "problem_statement"), 'action_type="manager_escalation"'),
        ("manager_escalation", ("escalation",), "`escalation`"),
        ("schedule_message", ("scheduled_message",), "`actions[].scheduled_message`"),
        ("noop", ("reason",), 'action_type="noop"'),
    )
    for action_type, field_path, prompt_phrase in required_prompt_and_schema_paths:
        assert prompt_phrase in prompt
        assert action_type in by_action, f"{action_type} missing from {model_cls.__name__}"
        assert _schema_has_property_path(by_action[action_type], field_path), (
            f"Path {'.'.join(field_path)} missing on {model_cls.__name__}.{action_type}"
        )

    assert 'escalation.escalation_type="worker_result"' in prompt
    if not is_compatible:
        assert _schema_has_property_path(
            by_action["manager_escalation"], ("escalation", "escalation_type")
        )
        assert _schema_has_property_path(
            by_action["schedule_message"],
            ("scheduled_message", "payload", "problem_statement"),
        )
    else:
        assert "never use `actions[].task.response`" in prompt
        assert "response" not in by_action["task_response"]["task"]["properties"]
        expected_canonical_name = (
            "ModelAgentTurnDecision" if is_team_lead else "ModelWorkerTurnDecision"
        )
        assert f"canonical {expected_canonical_name} contract" in prompt

    if is_team_lead:
        assert "`actions[].secure_credential_collection_request`" in prompt
        assert "`actions[].signup_automation_request`" in prompt
        assert _schema_has_property_path(
            by_action["secure_credential_collection_request"],
            ("secure_credential_collection_request",),
        )
        assert _schema_has_property_path(
            by_action["signup_automation_request"],
            ("signup_automation_request",),
        )
    else:
        assert '`actions[].escalation.escalation_type="needs_user_input"`' in prompt
        assert "secure_credential_collection_request" not in by_action
        assert "signup_automation_request" not in by_action
        for props in by_action.values():
            assert "secure_credential_collection_request" not in props
            assert "signup_automation_request" not in props


ALL_MODEL_DECISION_CLASSES: tuple[type[Any], ...] = (
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
)


@pytest.mark.parametrize("model_cls", ALL_MODEL_DECISION_CLASSES)
def test_turn_decision_schemas_strip_automatic_titles_only(model_cls: type[Any]) -> None:
    raw_schema = model_cls.model_json_schema()
    tool_schema = convert_pydantic_to_tool_spec(model_cls)["inputSchema"]["json"]

    assert count_schema_titles(raw_schema) == 0
    assert count_schema_titles(tool_schema) == 0


def test_strip_schema_titles_preserves_property_named_title_and_leaves_runtime_schema_untouched() -> None:
    sample = {
        "title": "RootTitle",
        "type": "object",
        "properties": {
            "title": {
                "title": "FieldTitle",
                "type": "string",
                "description": "Keep field.",
                "default": {"title": "default_data_title"},
                "const": {"title": "const_data_title"},
                "enum": [{"title": "enum_data_title"}],
                "examples": [{"title": "example_data_title"}],
            },
            "default": {
                "title": "PropertyNamedDefault",
                "type": "string",
            },
            "nested": {
                "title": "NestedTitle",
                "type": "object",
                "properties": {"name": {"title": "Name", "type": "string"}},
                "patternProperties": {
                    "title": {"title": "PatternTitle", "type": "string"}
                },
            },
        },
        "discriminator": {
            "propertyName": "action_type",
            "mapping": {
                "title": "#/$defs/title",
                "noop": "#/$defs/ModelNoOpAction",
            },
        },
        "$defs": {
            "title": {"title": "DefTitle", "type": "object"},
        },
        "definitions": {
            "title": {"title": "LegacyDefTitle", "type": "object"},
        },
    }
    stripped = _strip_schema_titles(sample)
    assert "title" not in stripped
    assert "title" in stripped["properties"]
    assert stripped["properties"]["title"] == {
        "type": "string",
        "description": "Keep field.",
        "default": {"title": "default_data_title"},
        "const": {"title": "const_data_title"},
        "enum": [{"title": "enum_data_title"}],
        "examples": [{"title": "example_data_title"}],
    }
    assert stripped["properties"]["default"] == {"type": "string"}
    assert stripped["properties"]["nested"]["properties"]["name"] == {"type": "string"}
    assert stripped["properties"]["nested"]["patternProperties"]["title"] == {
        "type": "string"
    }
    assert stripped["discriminator"]["mapping"] == {
        "title": "#/$defs/title",
        "noop": "#/$defs/ModelNoOpAction",
    }
    assert stripped["$defs"]["title"] == {"type": "object"}
    assert stripped["definitions"]["title"] == {"type": "object"}
    # Internal runtime decision models must not be modified by model-facing schema trimming.
    assert count_schema_titles(StructuredAgentTurnDecision.model_json_schema()) > 0


def test_hidden_fields_absent_from_model_schemas_and_visible_on_internal_contracts() -> None:
    lead_raw = ModelAgentTurnDecision.model_json_schema()
    worker_raw = ModelWorkerTurnDecision.model_json_schema()
    compat_lead_raw = CompatibleModelAgentTurnDecision.model_json_schema()
    compat_worker_raw = CompatibleWorkerTurnDecision.model_json_schema()
    fireworks_raw = FireworksModelAgentTurnDecision.model_json_schema()

    lead_defs = lead_raw["$defs"]
    worker_defs = worker_raw["$defs"]

    # SkipJsonSchema fields on Model* classes: hidden in schema, kept in validation.
    assert "message_class" not in lead_defs["ModelTaskAnswer"]["properties"]
    assert "message_class" not in worker_defs["ModelTaskAnswer"]["properties"]
    assert "created_at" not in lead_defs["ModelScheduledMessagePayload"]["properties"]
    assert "created_at" not in worker_defs["ModelWorkerScheduledMessagePayload"]["properties"]
    assert "decisions_ahead" not in worker_defs["ModelWorkerScheduledMessagePayload"]["properties"]
    assert "next_fire_at" in lead_defs["ModelScheduledMessagePayload"]["properties"]
    assert "enabled" in lead_defs["ModelScheduledMessagePayload"]["properties"]
    assert (
        "one-time"
        in lead_defs["ModelScheduledMessagePayload"]["properties"]["next_fire_at"][
            "description"
        ]
    )

    # Role-scoped delegate_task.manager_escalation: hidden on TeamLead, visible on Workers.
    assert "manager_escalation" not in lead_defs["ModelDelegateTaskAction"]["properties"]
    assert "manager_escalation" in worker_defs["ModelWorkerDelegateTaskAction"]["properties"]
    assert (
        "manager_escalation"
        not in compat_lead_raw["$defs"]["CompatibleModelTurnAction"]["properties"]
    )
    assert (
        "manager_escalation"
        not in fireworks_raw["$defs"]["FireworksModelTurnAction"]["properties"]
    )
    assert (
        "manager_escalation"
        in compat_worker_raw["$defs"]["CompatibleWorkerTurnAction"]["properties"]
    )

    # after_action_report stays on both roles (TeamLead answers worker escalations).
    assert "after_action_report" in lead_defs["ModelTaskResponseAction"]["properties"]
    assert "after_action_report" in worker_defs["ModelWorkerTaskResponseAction"]["properties"]
    assert "forward_subtask" not in worker_defs["ModelWorkerTaskResponseAction"]["properties"]
    assert "note" not in worker_defs["ModelWorkerTaskResponseAction"]["properties"]
    for lead_only_q in (
        "relay_question_label",
        "target_question_label",
        "answer_from_subtask",
        "wait_for_subtask",
    ):
        assert lead_only_q not in worker_defs["ModelWorkerTaskQueryPayload"]["properties"]

    # Embedded contract models: hidden fields omitted from model-facing schemas,
    # kept on the contract classes' own schemas, and reader-used fields stay visible.
    assert set(_HIDDEN_CONTRACT_SCHEMA_FIELDS.keys()) == {
        AfterActionReport,
        ManagerEscalationContext,
        SecureCredentialCollectionRequest,
        SignupAutomationRequest,
    }
    for contract_cls, hidden_fields in _HIDDEN_CONTRACT_SCHEMA_FIELDS.items():
        contract_schema_props = contract_cls.model_json_schema()["properties"]
        assert hidden_fields <= set(contract_schema_props.keys())
        lead_def_props = lead_defs[contract_cls.__name__]["properties"]
        assert hidden_fields.isdisjoint(lead_def_props.keys())

    # ManagerEscalationContext keeps all 6 reader-used origin/source fields visible (C01).
    escalation_props = worker_defs["ManagerEscalationContext"]["properties"]
    for kept in (
        "escalation_type",
        "original_requester",
        "source_schedule_id",
        "source_task_id",
        "source_agent_id",
        "source_agent_name",
        "source_named_agent_type",
        "target_specialist_type",
        "choice_mode",
        "choices",
        "proposed_config_changes",
    ):
        assert kept in escalation_props
    assert "escalation_id" not in escalation_props

    # Hiding request_type on SecureCredentialCollectionRequest prunes orphaned MessageMetaType
    # from Compatible/Fireworks $defs.
    assert "MessageMetaType" not in compat_lead_raw.get("$defs", {})
    assert "MessageMetaType" not in fireworks_raw.get("$defs", {})
    # Runtime contract schema keeps every field untouched.
    runtime_defs = StructuredAgentTurnDecision.model_json_schema()["$defs"]
    assert "created_at" in runtime_defs["StructuredScheduledMessagePayload"]["properties"]
    assert "report_id" in runtime_defs["AfterActionReport"]["properties"]
    assert "parent_task_id" in runtime_defs["SecureCredentialCollectionRequest"]["properties"]


def test_hidden_contract_field_validation_rejects_stale_or_required_names() -> None:
    with pytest.raises(ValueError, match="does not exist"):
        _validate_hidden_contract_schema_fields(
            {AfterActionReport: frozenset({"nonexistent_field"})}
        )
    with pytest.raises(ValueError, match="required and cannot be hidden"):
        _validate_hidden_contract_schema_fields(
            {AfterActionReport: frozenset({"summary"})}
        )


def test_contract_schema_description_overrides_validate_and_leave_contracts_untouched() -> None:
    with pytest.raises(ValueError, match="does not exist"):
        _validate_contract_schema_descriptions(
            {AfterActionReport: (None, {"nonexistent_field": "desc"})},
            _HIDDEN_CONTRACT_SCHEMA_FIELDS,
        )
    with pytest.raises(ValueError, match="targets a hidden field"):
        _validate_contract_schema_descriptions(
            {AfterActionReport: (None, {"report_id": "desc"})},
            _HIDDEN_CONTRACT_SCHEMA_FIELDS,
        )

    # Every configured override targets a real, visible field, and leaves internal contracts untouched.
    _validate_contract_schema_descriptions(
        _CONTRACT_SCHEMA_DESCRIPTIONS, _HIDDEN_CONTRACT_SCHEMA_FIELDS
    )
    assert "intentionally advisory and non-blocking" in AfterActionReport.model_json_schema()[
        "description"
    ]
    assert (
        "When the person asks for a temporary credential"
        in SecureCredentialCollectionRequest.model_json_schema()["properties"][
            "expires_at"
        ]["description"]
    )
    assert (
        "Before 2026-10-20"
        not in json.dumps(convert_pydantic_to_tool_spec(ModelAgentTurnDecision))
    )
    assert (
        "Before 2026-10-20"
        not in json.dumps(convert_pydantic_to_tool_spec(ModelWorkerTurnDecision))
    )


# Exact contract class docstrings (keyed by None) and Field descriptions (keyed by field name)
# replaced by _CONTRACT_SCHEMA_DESCRIPTIONS. When a contract edit changes any of these,
# test_overridden_contract_descriptions_match_pinned_originals fails so the short model-facing
# override in custom_agents/structured_llm_messages.py is re-checked against the new wording.
_PINNED_CONTRACT_DESCRIPTIONS: dict[type[Any], dict[str | None, str]] = {
    AfterActionReport: {
        None: (
            "Specialist-originated follow-up context proposal sent after a terminal Task response.\n\n"
            "The report is intentionally advisory and non-blocking. Managers may record,\n"
            "ignore, summarize, or promote its contents, but parent task completion must\n"
            "not depend on receiving or processing this message."
        ),
        "summary": "Concise summary of the durable context being proposed.",
        "durable_context_candidates": (
            "Durable lessons, constraints, or context candidates the manager may choose to preserve."
        ),
        "risks_or_followups": "Important risks, unresolved follow-ups, or future work recommendations.",
        "evidence_refs": (
            "Task-history references, files, URLs, or other evidence identifiers supporting the report."
        ),
        "recommended_importance": "Reporter's suggested importance for manager review.",
    },
    ManagerEscalationContext: {
        None: "Worker-origin metadata for manager-mediated escalation tasks.",
        "escalation_type": "Why the worker is escalating to TeamArchitect.",
        "source_task_id": "Worker-local task id that created the escalation.",
        "source_schedule_id": "Schedule id when the escalation came from scheduled work.",
        "source_agent_name": "Worker display/name.",
        "source_named_agent_type": "Worker named agent type.",
        "original_requester": "Origin class for work that did not necessarily start as a manager delegation.",
        "target_specialist_type": "Requested specialist type when escalation_type is needs_specialist_support.",
        "choice_mode": "Suggested user-choice mode when escalation_type is needs_user_input.",
        "choices": "Stable user-choice options TeamArchitect may present in a TaskQuery.",
        "proposed_config_changes": (
            "Optional non-secret config/runtime changes requiring manager or user approval."
        ),
        "can_answer": "Who the worker believes can answer a protocol 1 task.question ('lead' or 'person').",
        "allow_free_text": "Whether free-text replies are allowed alongside choices on a task.question.",
        "question_purpose_type": (
            "Protocol 1 task.question purpose.type (input, setup, scope, budget, coordination, help, outside_help)."
        ),
        "question_purpose_details": (
            "Typed fields carried by the protocol 1 task.question purpose/deadline/assumption."
        ),
        "for_person": "Whether a worker task.report requests telling the person something now.",
        "notice_urgency": "Urgency of a worker task.report(kind='notice').",
    },
    TaskQueryChoiceOption: {
        None: "First-class choice option for user-facing TaskQuery prompts.",
        "option_id": "Stable machine-readable option id.",
        "label": "Short user-facing option label.",
        "description": "Optional user-facing explanation.",
        "recommended": "Whether this option is recommended by the agent.",
        "selected_by_default": "Whether this option should start selected.",
    },
    SecureCredentialFieldSpec: {
        None: "A non-secret field contract for broker-owned credential collection.",
        "name": "Catalog field name, such as username or service_password.",
        "kind": "Field kind: username, email, password, token, api_key, or custom.",
        "required": "Whether this field is required.",
        "value": "Metadata-visible value only. Do not put secrets in this field.",
        "generation_policy": "Generation policy for generated secret fields.",
        "label": "Optional user-facing field label for broker forms.",
        "description": "Optional non-secret field description.",
        "placeholder": "Optional non-secret placeholder text.",
        "form": "Optional broker form rendering hints.",
    },
    SecureCredentialCollectionRequest: {
        "service_name": "Service or site this credential is for.",
        "signup_url": "Signup or account URL/domain.",
        "credential_key": "Stable catalog key chosen by the agent.",
        "display_name": "Human-readable catalog display name.",
        "purpose": "Why the credential is needed in future workflows.",
        "store_target": "Configured credential store target, or an explicit source name.",
        "source": (
            "Credential source for credential_deletion requests when deleting a live source item directly."
        ),
        "source_item_id": (
            "Source item id for credential_deletion requests, such as a Sealbox credential key."
        ),
        "source_item_name": (
            "Source item name for credential_deletion requests when no source item id is available."
        ),
        "template_reference": "Non-secret template reference used to render this request.",
        "template_variant": "Non-secret approved-template candidate to persist after user approval.",
        "save_template_variant_on_approval": (
            "Whether the broker should save the non-secret template variant after user approval."
        ),
        "automation_steps": "Approved signup automation steps. These must not contain secrets.",
        "user_approved": "Whether the user approved this collection/signup attempt.",
        "continue_task": (
            "Set true when the task has more to do after the form is used, for example link the stored "
            "credential to a tool and then use it; the task then resumes from the result. Leave false "
            "when storing or deleting the credential is the whole request; the runtime then answers the "
            "person itself."
        ),
        "expires_at": (
            "Optional proposed deletion time in UTC (timezone-aware ISO-8601 datetime). When the person "
            "asks for a temporary credential (for example 'in 2 hours' or 'Friday 5 PM' in their time "
            "zone), convert their words to UTC and set this field so the secure form starts pre-filled; "
            "the person decides the final expiry on the form. Omit for lasting credentials and never set "
            "on credential deletion requests."
        ),
    },
    SignupAutomationRequest: {
        None: "Request to attempt an approved signup without exposing secrets to agents.",
    },
}


def test_overridden_contract_descriptions_match_pinned_originals() -> None:
    """Fail if any overridden contract docstring or field description changes silently."""

    expected_keys: set[tuple[type[Any], str | None]] = set()
    for model_cls, (class_desc, field_descs) in _CONTRACT_SCHEMA_DESCRIPTIONS.items():
        if class_desc is not None:
            expected_keys.add((model_cls, None))
        for field_name in field_descs:
            expected_keys.add((model_cls, field_name))

    pinned_keys: set[tuple[type[Any], str | None]] = {
        (model_cls, field_name)
        for model_cls, entries in _PINNED_CONTRACT_DESCRIPTIONS.items()
        for field_name in entries
    }
    assert pinned_keys == expected_keys, (
        "Every entry in _CONTRACT_SCHEMA_DESCRIPTIONS must be pinned in "
        "_PINNED_CONTRACT_DESCRIPTIONS (and vice versa). "
        f"Missing pins: {sorted((m.__name__, f) for m, f in expected_keys - pinned_keys)}; "
        f"stale pins: {sorted((m.__name__, f) for m, f in pinned_keys - expected_keys)}."
    )

    for model_cls, entries in _PINNED_CONTRACT_DESCRIPTIONS.items():
        contract_schema = model_cls.model_json_schema()
        for field_name, pinned_text in entries.items():
            actual_text: str | None
            if field_name is None:
                actual_text = inspect.cleandoc(model_cls.__doc__ or "")
                schema_text = contract_schema.get("description")
                target_label = f"{model_cls.__name__} class docstring"
            else:
                actual_text = model_cls.model_fields[field_name].description
                schema_text = contract_schema["properties"][field_name].get("description")
                target_label = f"{model_cls.__name__}.{field_name}"

            assert actual_text == pinned_text and schema_text == pinned_text, (
                f"Contract description changed for {target_label}. "
                "Re-read the model-facing override in "
                "custom_agents/structured_llm_messages.py::_CONTRACT_SCHEMA_DESCRIPTIONS "
                "against the new contract wording, update the override if any rule changed, "
                "and then update _PINNED_CONTRACT_DESCRIPTIONS."
            )


def test_model_schemas_preserve_required_behavioral_description_phrases() -> None:
    """Pin behavioral clauses that must remain in the trimmed model-facing tool specs."""

    specs = {
        model_cls: convert_pydantic_to_tool_spec(model_cls)
        for model_cls in ALL_MODEL_DECISION_CLASSES
    }

    # summary_for_history must explain why actions were chosen (stored as decision reason in history).
    for model_cls, spec in specs.items():
        summary_desc = spec["inputSchema"]["json"]["properties"]["summary_for_history"][
            "description"
        ]
        assert "reason" in summary_desc.lower(), (model_cls.__name__, summary_desc)

    # Compatible/Fireworks flat schemas must keep explicit non-empty-object and Required cues.
    for compat_cls in (
        CompatibleModelAgentTurnDecision,
        CompatibleWorkerTurnDecision,
        FireworksModelAgentTurnDecision,
    ):
        action_props = specs[compat_cls]["inputSchema"]["json"]["properties"]["actions"][
            "items"
        ]["properties"]
        task_query_desc = action_props["task_query"]["description"]
        assert "never an empty object" in task_query_desc.lower(), (
            compat_cls.__name__,
            task_query_desc,
        )
        assert "non-empty message" in task_query_desc.lower(), (
            compat_cls.__name__,
            task_query_desc,
        )

        task_props = action_props["task"]["properties"]
        problem_desc = task_props["problem_statement"]["description"]
        assert "Required" in problem_desc and "delegate_task" in problem_desc
        assert "manager_escalation" in problem_desc
        answer_desc = task_props["answer"]["description"]
        assert "Required" in answer_desc and "task_response" in answer_desc
        assert "user-visible answer" in answer_desc.lower()

    # expires_at, continue_task, and secure_credential_collection_request must keep
    # their behavioral rules across all lead models.
    for lead_cls in (
        ModelAgentTurnDecision,
        CompatibleModelAgentTurnDecision,
        FireworksModelAgentTurnDecision,
    ):
        by_action = _action_properties_by_type(specs[lead_cls]["inputSchema"]["json"])
        cred_field = by_action["secure_credential_collection_request"][
            "secure_credential_collection_request"
        ]
        assert "user-confirmed" in cred_field["description"].lower()
        assert "credential_deletion" in cred_field["description"]

        cred_props = cred_field["properties"]
        expires_desc = cred_props["expires_at"]["description"]
        assert "timezone-aware" in expires_desc.lower()
        assert "UTC" in expires_desc
        assert "offset" in expires_desc.lower() and "Z" in expires_desc
        assert "never offer a reminder instead" in expires_desc.lower()

        continue_desc = cred_props["continue_task"]["description"]
        assert "runtime answers the person itself" in continue_desc.lower()

    # attachment_ids must keep the failure rule on disallowed ids across all five models.
    for model_cls, spec in specs.items():
        by_action = _action_properties_by_type(spec["inputSchema"]["json"])
        att_desc = by_action["delegate_task"]["attachment_ids"]["description"]
        assert "fails the delegation" in att_desc.lower(), (model_cls.__name__, att_desc)

    # manager_escalation keeps the specialist-only cue in canonical schemas.
    for canonical_cls in (ModelAgentTurnDecision, ModelWorkerTurnDecision):
        variants = specs[canonical_cls]["inputSchema"]["json"]["properties"]["actions"][
            "items"
        ]["oneOf"]
        escalation_variants = [
            variant
            for variant in variants
            if variant["properties"]["action_type"]["const"] == "manager_escalation"
        ]
        assert len(escalation_variants) == 1
        assert "For specialists" in escalation_variants[0]["description"]

    # Worker canonical tool description keeps the no-credential-form/signup cue.
    worker_desc = specs[ModelWorkerTurnDecision]["description"]
    assert "no credential-form or signup actions" in worker_desc.lower()


def test_discriminated_union_and_compatible_action_types_intact() -> None:
    for model_cls, expected_types in (
        (
            ModelAgentTurnDecision,
            {
                "delegate_task",
                "manager_escalation",
                "task_response",
                "task_query",
                "schedule_message",
                "secure_credential_collection_request",
                "signup_automation_request",
                "noop",
            },
        ),
        (
            ModelWorkerTurnDecision,
            {
                "delegate_task",
                "manager_escalation",
                "task_response",
                "task_query",
                "schedule_message",
                "noop",
            },
        ),
    ):
        raw_items = model_cls.model_json_schema()["properties"]["actions"]["items"]
        spec_items = convert_pydantic_to_tool_spec(model_cls)["inputSchema"]["json"][
            "properties"
        ]["actions"]["items"]
        assert "discriminator" not in raw_items
        assert "discriminator" not in spec_items

        variants = spec_items["oneOf"]
        assert isinstance(variants, list)
        consts: list[str] = []
        for variant in variants:
            tag_prop = variant["properties"]["action_type"]
            assert "const" in tag_prop and isinstance(tag_prop["const"], str)
            assert "default" not in tag_prop
            assert "action_type" in variant.get("required", [])
            consts.append(tag_prop["const"])
        assert len(consts) == len(variants) == len(set(consts))
        assert set(consts) == expected_types

    # Runtime decision schema still keeps its own untouched Pydantic discriminator.
    runtime_items = StructuredAgentTurnDecision.model_json_schema()["properties"][
        "actions"
    ]["items"]
    assert "discriminator" in runtime_items

    for compat_cls, expected_types in (
        (
            CompatibleModelAgentTurnDecision,
            {
                "delegate_task",
                "manager_escalation",
                "task_response",
                "task_query",
                "schedule_message",
                "secure_credential_collection_request",
                "signup_automation_request",
                "noop",
            },
        ),
        (
            FireworksModelAgentTurnDecision,
            {
                "delegate_task",
                "manager_escalation",
                "task_response",
                "task_query",
                "schedule_message",
                "secure_credential_collection_request",
                "signup_automation_request",
                "noop",
            },
        ),
        (
            CompatibleWorkerTurnDecision,
            {
                "delegate_task",
                "manager_escalation",
                "task_response",
                "task_query",
                "schedule_message",
                "noop",
            },
        ),
    ):
        items = convert_pydantic_to_tool_spec(compat_cls)["inputSchema"]["json"]["properties"][
            "actions"
        ]["items"]
        assert "oneOf" not in items
        assert "action_type" in items.get("required", [])
        assert set(items["properties"]["action_type"]["enum"]) == expected_types


@pytest.mark.parametrize(
    "case",
    GOLDEN_CASES,
    ids=[case.case_id for case in GOLDEN_CASES],
)
def test_strands_structured_output_tool_validates_all_golden_cases(
    case: GoldenCase,
) -> None:
    """Every golden payload validates end-to-end through Strands StructuredOutputTool."""

    async def _run() -> tuple[dict[str, Any], Any]:
        tool = StructuredOutputTool(case.model_cls)
        context = StructuredOutputContext(case.model_cls)
        events = [
            event
            async for event in tool.stream(
                {
                    "toolUseId": f"tu_{case.case_id}",
                    "name": tool.tool_name,
                    "input": case.payload,
                },
                {},
                structured_output_context=context,
            )
        ]
        return events[-1].tool_result, context.get_result(f"tu_{case.case_id}")

    tool_result, stored = asyncio.run(_run())
    assert tool_result["status"] == "success", tool_result
    assert isinstance(stored, case.model_cls)


_GOLDEN_CASES_WITH_HIDDEN_FORBIDDEN_SCHEMA_FIELDS = frozenset(
    {
        "lead_delegate_task_with_manager_escalation",
        "compat_lead_delegate_task_with_manager_escalation",
        "supplied_schedule_created_at_only",
        "supplied_task_answer_message_class",
    }
)


def test_sent_json_schema_validates_all_non_hidden_golden_payloads() -> None:
    """Validate every golden payload against the exact Strands-sent JSON Schema (F7).

    Only the golden cases that intentionally pass a hidden field on a closed
    (additionalProperties=false) model may fail JSON Schema validation; every
    other golden payload must validate cleanly against the sent schema.
    """

    validators = {
        model_cls: Draft202012Validator(
            convert_pydantic_to_tool_spec(model_cls)["inputSchema"]["json"]
        )
        for model_cls in ALL_MODEL_DECISION_CLASSES
    }
    refused: set[str] = set()
    for case in GOLDEN_CASES:
        errors = list(validators[case.model_cls].iter_errors(case.payload))
        if errors:
            refused.add(case.case_id)
        else:
            assert case.case_id not in _GOLDEN_CASES_WITH_HIDDEN_FORBIDDEN_SCHEMA_FIELDS, (
                f"{case.case_id} was expected to be refused by the sent schema because it supplies a hidden field."
            )

    assert refused == _GOLDEN_CASES_WITH_HIDDEN_FORBIDDEN_SCHEMA_FIELDS

    # Confirm the validator rejects a broken payload (missing required field).
    broken_payload = {
        "selected_message_type": "AgentTurnDecision",
        "actions": [{"action_type": "delegate_task", "task": {}}],
    }
    assert list(validators[ModelAgentTurnDecision].iter_errors(broken_payload))


def test_missing_action_type_rejected_by_sent_and_bedrock_strict_schemas() -> None:
    """Omitting action_type fails sent JSON Schema, Bedrock strict schema, and Pydantic (F2)."""

    sample_actions_without_tag: dict[type[Any], list[dict[str, Any]]] = {
        ModelAgentTurnDecision: [
            {"task": {"problem_statement": "Do work."}},
            {
                "task": {"problem_statement": "Escalate."},
                "escalation": {"escalation_type": "needs_user_input"},
            },
            {"task": {"answer": "Done."}},
            {"task_query": {"query_type": "request", "message": "Which one?"}},
            {"scheduled_message": {"payload": {"problem_statement": "Run later."}}},
            {
                "secure_credential_collection_request": {
                    "service_name": "Acme",
                    "credential_key": "acme_key",
                    "purpose": "Call Acme.",
                }
            },
            {
                "signup_automation_request": {
                    "service_name": "Acme",
                    "signup_url": "https://acme.example.com/signup",
                    "credential_key": "acme_signup",
                }
            },
            {"reason": "Nothing to do."},
            {},
        ],
        ModelWorkerTurnDecision: [
            {"task": {"problem_statement": "Do work."}},
            {
                "task": {"problem_statement": "Escalate."},
                "escalation": {"escalation_type": "needs_user_input"},
            },
            {"task": {"answer": "Done."}},
            {"task_query": {"query_type": "request", "message": "Which one?"}},
            {"scheduled_message": {"payload": {"problem_statement": "Run later."}}},
            {"reason": "Nothing to do."},
            {},
        ],
        CompatibleModelAgentTurnDecision: [{"task": {"answer": "Done."}}, {}],
        CompatibleWorkerTurnDecision: [{"task": {"answer": "Done."}}, {}],
        FireworksModelAgentTurnDecision: [{"task": {"answer": "Done."}}, {}],
    }

    for model_cls, action_payloads in sample_actions_without_tag.items():
        sent_schema = convert_pydantic_to_tool_spec(model_cls)["inputSchema"]["json"]
        strict_bedrock = ensure_strict_json_schema(
            sent_schema, require_all_properties=False
        )
        sent_validator = Draft202012Validator(sent_schema)
        strict_validator = Draft202012Validator(strict_bedrock)

        for action in action_payloads:
            payload = {
                "selected_message_type": "AgentTurnDecision",
                "actions": [action],
            }
            assert list(sent_validator.iter_errors(payload)), (
                f"{model_cls.__name__} sent schema unexpectedly accepted action without action_type: {action}"
            )
            assert list(strict_validator.iter_errors(payload)), (
                f"{model_cls.__name__} Bedrock strict schema unexpectedly accepted action without action_type: {action}"
            )
            with pytest.raises(ValidationError):
                model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        # Empty actions list
        (ModelAgentTurnDecision, {"selected_message_type": "AgentTurnDecision", "actions": []}),
        (ModelWorkerTurnDecision, {"selected_message_type": "AgentTurnDecision", "actions": []}),
        (CompatibleModelAgentTurnDecision, {"selected_message_type": "AgentTurnDecision", "actions": []}),
        (CompatibleWorkerTurnDecision, {"selected_message_type": "AgentTurnDecision", "actions": []}),
        (FireworksModelAgentTurnDecision, {"selected_message_type": "AgentTurnDecision", "actions": []}),
        # Wrong selected_message_type
        (
            ModelAgentTurnDecision,
            {"selected_message_type": "WrongType", "actions": [{"action_type": "noop"}]},
        ),
        (
            CompatibleModelAgentTurnDecision,
            {"selected_message_type": "WrongType", "actions": [{"action_type": "noop"}]},
        ),
        # Unknown action_type
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "not_a_real_action"}],
            },
        ),
        (
            CompatibleWorkerTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "not_a_real_action"}],
            },
        ),
        # Worker forbidden actions (credential form and signup automation)
        (
            ModelWorkerTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "secure_credential_collection_request",
                        "secure_credential_collection_request": {
                            "service_name": "Acme",
                            "credential_key": "acme_key",
                            "purpose": "Forbidden for worker.",
                        },
                    }
                ],
            },
        ),
        (
            ModelWorkerTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "signup_automation_request",
                        "signup_automation_request": {
                            "service_name": "Acme",
                            "signup_url": "https://acme.example.com/signup",
                            "credential_key": "acme_signup",
                        },
                    }
                ],
            },
        ),
        (
            CompatibleWorkerTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "secure_credential_collection_request",
                        "secure_credential_collection_request": {
                            "service_name": "Acme",
                            "credential_key": "acme_key",
                            "purpose": "Forbidden for worker.",
                        },
                    }
                ],
            },
        ),
        (
            CompatibleWorkerTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "signup_automation_request",
                        "signup_automation_request": {
                            "service_name": "Acme",
                            "signup_url": "https://acme.example.com/signup",
                            "credential_key": "acme_signup",
                        },
                    }
                ],
            },
        ),
        # Unknown extra fields on closed (extra="forbid") models
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "noop"}],
                "unexpected_top_level": True,
            },
        ),
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "delegate_task",
                        "task": {"problem_statement": "Run.", "unknown_field": 1},
                    }
                ],
            },
        ),
        # Schedule cannot specify schedule_id (create-only model payload)
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "schedule_message",
                        "scheduled_message": {
                            "schedule_id": "sched_existing_1",
                            "payload": {"problem_statement": "Overwrite attempt."},
                        },
                    }
                ],
            },
        ),
        # Empty task_query rejected on canonical and compatible wrappers
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "task_query", "task_query": {}}],
            },
        ),
        (
            CompatibleModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "task_query", "task_query": {}}],
            },
        ),
        (
            CompatibleWorkerTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "task_query", "task_query": {}}],
            },
        ),
        # attachment_ids constraints: forbidden on non-delegate, blank id, >20 ids
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "delegate_task",
                        "task": {"problem_statement": "Inspect."},
                        "attachment_ids": ["   "],
                    }
                ],
            },
        ),
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "delegate_task",
                        "task": {"problem_statement": "Inspect."},
                        "attachment_ids": [f"att_{i}" for i in range(21)],
                    }
                ],
            },
        ),
        (
            CompatibleModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "task_response",
                        "task": {"answer": "Done."},
                        "attachment_ids": ["att_1"],
                    }
                ],
            },
        ),
        # Naive expires_at without timezone offset rejected
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "secure_credential_collection_request",
                        "secure_credential_collection_request": {
                            "service_name": "Acme",
                            "credential_key": "acme_key",
                            "purpose": "Temporary access.",
                            "expires_at": "2026-12-31T23:59:00",
                        },
                    }
                ],
            },
        ),
        # check_back_after_minutes out of range
        (
            ModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "delegate_task",
                        "task": {"problem_statement": "Run."},
                        "check_back_after_minutes": 0,
                    }
                ],
            },
        ),
        # reason on non-noop action in compatible wrapper
        (
            CompatibleModelAgentTurnDecision,
            {
                "selected_message_type": "AgentTurnDecision",
                "actions": [
                    {
                        "action_type": "task_response",
                        "task": {"answer": "Done."},
                        "reason": "Not a noop.",
                    }
                ],
            },
        ),
    ],
)
def test_model_turn_decisions_refuse_base_invalid_payloads(
    model_cls: type[Any],
    payload: dict[str, Any],
) -> None:
    """Inputs refused by base validation remain refused after schema trimming (F8)."""

    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


def test_prune_unreferenced_defs_respects_identifier_maps_and_skips_literal_data() -> None:
    """_prune_unreferenced_defs walks property names default/const/enum/examples while ignoring literal data (F9)."""

    schema = {
        "type": "object",
        "properties": {
            "default": {"$ref": "#/$defs/DefaultModel"},
            "const": {"$ref": "#/$defs/ConstModel"},
            "enum": {"$ref": "#/$defs/EnumModel"},
            "examples": {"$ref": "#/$defs/ExamplesModel"},
            "note": {
                "type": "string",
                "examples": [{"$ref": "#/$defs/UnusedLiteralExampleRef"}],
                "default": {"$ref": "#/$defs/UnusedLiteralDefaultRef"},
            },
        },
        "$defs": {
            "DefaultModel": {"type": "object"},
            "ConstModel": {"type": "object"},
            "EnumModel": {"type": "object"},
            "ExamplesModel": {"type": "object"},
            "UnusedLiteralExampleRef": {"type": "object"},
            "UnusedLiteralDefaultRef": {"type": "object"},
            "UnreferencedModel": {"type": "object"},
        },
    }

    pruned = _prune_unreferenced_defs(schema, ref_prefix="#/$defs/")
    assert set(pruned["$defs"].keys()) == {
        "DefaultModel",
        "ConstModel",
        "EnumModel",
        "ExamplesModel",
    }


@pytest.mark.parametrize("model_cls", ALL_MODEL_DECISION_CLASSES)
def test_provider_tool_spec_formatting_accepts_trimmed_schemas(
    model_cls: type[Any],
) -> None:
    """Anthropic, Bedrock, OpenAI, OpenAI Responses, LiteLLM, Gemini, and strict helpers accept the trimmed tool spec."""

    spec = convert_pydantic_to_tool_spec(model_cls)
    messages = [{"role": "user", "content": [{"text": "Finish the turn."}]}]
    tool_choice = {"tool": {"name": spec["name"]}}

    anthropic_model = AnthropicModel(
        client_args={"api_key": "test-key"},
        model_id="claude-sonnet-4-5",
        max_tokens=1024,
    )
    anthropic_req = anthropic_model.format_request(
        messages, [spec], tool_choice=tool_choice
    )
    assert anthropic_req["tools"][0]["name"] == model_cls.__name__
    assert count_schema_titles(anthropic_req["tools"][0]["input_schema"]) == 0

    bedrock_model = BedrockModel(
        model_id="us.anthropic.claude-sonnet-4-5-v1:0",
        region_name="us-east-1",
    )
    bedrock_req = bedrock_model.format_request(
        messages, [spec], tool_choice=tool_choice
    )
    bedrock_spec = bedrock_req["toolConfig"]["tools"][0]["toolSpec"]
    assert bedrock_spec["name"] == model_cls.__name__
    assert count_schema_titles(bedrock_spec["inputSchema"]["json"]) == 0

    openai_model = OpenAIModel(
        client_args={"api_key": "test-key"},
        model_id="gpt-4o",
    )
    openai_req = openai_model.format_request(
        messages, [spec], tool_choice=tool_choice
    )
    assert openai_req["tools"][0]["function"]["name"] == model_cls.__name__
    assert count_schema_titles(openai_req["tools"][0]["function"]["parameters"]) == 0

    openai_responses_model = OpenAIResponsesModel(
        client_args={"api_key": "test-key"},
        model_id="gpt-5",
    )
    openai_responses_req = openai_responses_model._format_request(
        messages, [spec], tool_choice=tool_choice
    )
    assert openai_responses_req["tools"][0]["name"] == model_cls.__name__
    assert count_schema_titles(openai_responses_req["tools"][0]["parameters"]) == 0

    litellm_model = LiteLLMModel(model_id="openai/gpt-4o")
    litellm_req = litellm_model.format_request(
        messages, [spec], tool_choice=tool_choice
    )
    assert litellm_req["tools"][0]["function"]["name"] == model_cls.__name__
    assert count_schema_titles(litellm_req["tools"][0]["function"]["parameters"]) == 0

    gemini_model = GeminiModel(
        client_args={"api_key": "test-key"},
        model_id="gemini-2.5-flash",
    )
    gemini_tools = gemini_model._format_request_tools([spec])
    assert gemini_tools and len(gemini_tools) == 1

    strict_bedrock = ensure_strict_json_schema(
        spec["inputSchema"]["json"], require_all_properties=False
    )
    strict_openai = ensure_strict_json_schema(
        spec["inputSchema"]["json"], require_all_properties=True
    )
    assert strict_bedrock["additionalProperties"] is False
    assert strict_openai["additionalProperties"] is False
    assert set(strict_openai["required"]) == set(strict_openai["properties"].keys())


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
    for row in rows:
        assert row.title_count == 0
    report = format_report(rows)
    assert "ModelAgentTurnDecision" in report
    assert "ModelWorkerTurnDecision" in report


def test_turn_decision_schema_sizes_meet_targets() -> None:
    by_name = {row.model_name: row for row in measure_all()}
    assert by_name["ModelAgentTurnDecision"].schema_chars <= 20_000
    assert by_name["ModelWorkerTurnDecision"].schema_chars <= 14_000


def test_worker_turn_decision_forbids_lead_only_fields_and_converts_identically() -> None:
    """C08: Worker action/payload variants reject all 7 lead-only fields and convert into
    the exact same runtime actions as their lead counterparts for valid worker payloads."""
    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import (
        ModelTaskResponseAction,
        ModelTaskResponsePayload,
        ScheduleMessageAction,
        TaskQueryAction,
        TaskResponseAction,
    )

    lead_only_cases: list[tuple[str, list[dict[str, Any]]]] = [
        ("relay_question_label", [{"action_type": "task_query", "task_query": {"query_type": "request", "message": "Hi", "relay_question_label": "Q1"}}]),
        ("target_question_label", [{"action_type": "task_query", "task_query": {"query_type": "response", "message": "Hi", "target_question_label": "Q1"}}]),
        ("answer_from_subtask", [{"action_type": "task_query", "task_query": {"query_type": "response", "message": "Hi", "answer_from_subtask": "S1"}}]),
        ("wait_for_subtask", [{"action_type": "task_query", "task_query": {"query_type": "response", "message": "Hi", "wait_for_subtask": "S2"}}]),
        ("forward_subtask", [{"action_type": "task_response", "task": {"answer": "Done"}, "forward_subtask": "S1"}]),
        ("note", [{"action_type": "task_response", "task": {"answer": "Done"}, "note": "Short note"}]),
        (
            "decisions_ahead",
            [
                {
                    "action_type": "schedule_message",
                    "scheduled_message": {
                        "payload": {"problem_statement": "Check status"},
                        "interval_ms": 60000,
                        "decisions_ahead": ["forward_result_to_person"],
                    },
                },
                {"action_type": "task_response", "task": {"answer": "Scheduled"}},
            ],
        ),
    ]
    for field_name, bad_actions in lead_only_cases:
        with pytest.raises(ValidationError) as exc_info:
            ModelWorkerTurnDecision.model_validate({"actions": bad_actions})
        assert any(
            err.get("type") == "none_required" and field_name in err.get("loc", ())
            for err in exc_info.value.errors()
        ), (field_name, exc_info.value.errors())

    # C20: Explicit nulls serialized by a lead ModelAgentTurnDecision (e.g. test fake models
    # dumping model_dump_json() for a worker turn) MUST parse cleanly under ModelWorkerTurnDecision.
    lead_dump_json = ModelAgentTurnDecision(
        actions=[ModelTaskResponseAction(task=ModelTaskResponsePayload(answer="hi"))]
    ).model_dump_json()
    parsed_worker = ModelWorkerTurnDecision.model_validate_json(lead_dump_json)
    assert isinstance(parsed_worker.actions[0], ModelTaskResponseAction)
    assert parsed_worker.actions[0].task is not None
    assert parsed_worker.actions[0].task.answer == "hi"

    # Valid worker actions convert to the exact same runtime actions as ModelAgentTurnDecision.
    valid_query = {
        "actions": [
            {
                "action_type": "task_query",
                "task_query": {"query_type": "request", "message": "Need clarification"},
            }
        ]
    }
    w_q = ModelWorkerTurnDecision.model_validate(valid_query).to_runtime_decision()
    l_q = ModelAgentTurnDecision.model_validate(valid_query).to_runtime_decision()
    assert isinstance(w_q.actions[0], TaskQueryAction)
    assert isinstance(l_q.actions[0], TaskQueryAction)
    assert w_q.actions[0].task_query.model_dump(exclude={"task_query_id"}) == (
        l_q.actions[0].task_query.model_dump(exclude={"task_query_id"})
    )

    valid_resp = {
        "actions": [
            {"action_type": "task_response", "task": {"answer": "All done"}}
        ]
    }
    w_r = ModelWorkerTurnDecision.model_validate(valid_resp).to_runtime_decision()
    l_r = ModelAgentTurnDecision.model_validate(valid_resp).to_runtime_decision()
    assert isinstance(w_r.actions[0], TaskResponseAction)
    assert w_r == l_r

    valid_sched = {
        "actions": [
            {
                "action_type": "schedule_message",
                "scheduled_message": {
                    "fixed_message_text": "Drink water",
                    "interval_ms": 3600000,
                },
            },
            {"action_type": "task_response", "task": {"answer": "Reminder scheduled"}},
        ]
    }
    w_s = ModelWorkerTurnDecision.model_validate(valid_sched).to_runtime_decision()
    l_s = ModelAgentTurnDecision.model_validate(valid_sched).to_runtime_decision()
    assert isinstance(w_s.actions[0], ScheduleMessageAction)
    assert isinstance(l_s.actions[0], ScheduleMessageAction)
    assert w_s.actions[0].scheduled_message.model_dump(exclude={"schedule_id"}) == (
        l_s.actions[0].scheduled_message.model_dump(exclude={"schedule_id"})
    )

    # F5: CompatibleWorkerTurnDecision hides all four lead-only task_query fields in its JSON schema
    # and rejects non-null values for all four at validation time (schema/validation symmetry).
    compat_worker_schema = CompatibleWorkerTurnDecision.model_json_schema()
    compat_tq_defs = [
        defn.get("properties", {})
        for name, defn in compat_worker_schema.get("$defs", {}).items()
        if "TaskQueryPayload" in name
    ]
    assert compat_tq_defs, "Expected TaskQueryPayload definition in CompatibleWorkerTurnDecision schema"
    lead_only_tq_fields = {
        "relay_question_label",
        "target_question_label",
        "answer_from_subtask",
        "wait_for_subtask",
    }
    for props in compat_tq_defs:
        assert not (lead_only_tq_fields & set(props)), (
            f"Lead-only task_query fields leaked into CompatibleWorkerTurnDecision schema: "
            f"{sorted(lead_only_tq_fields & set(props))}"
        )
    for bad_field, qtype, val in (
        ("relay_question_label", "request", "Q1"),
        ("target_question_label", "response", "Q1"),
        ("answer_from_subtask", "response", "S1"),
        ("wait_for_subtask", "response", "S2"),
    ):
        with pytest.raises(ValidationError):
            CompatibleWorkerTurnDecision.model_validate(
                {
                    "actions": [
                        {
                            "action_type": "task_query",
                            "task_query": {
                                "query_type": qtype,
                                "message": "x",
                                bad_field: val,
                            },
                        }
                    ]
                }
            )

    # F6: ModelWorkerDelegateTaskAction preserves exact field and extra='forbid' symmetry with
    # ModelDelegateTaskAction (no stray forward_subtask or note fields).
    from custom_agents.structured_llm_messages import (
        ModelDelegateTaskAction,
        ModelWorkerDelegateTaskAction,
    )

    delegate_payload = {
        "action_type": "delegate_task",
        "task": {"problem_statement": "Investigate issue"},
    }
    lead_del = ModelDelegateTaskAction.model_validate(delegate_payload)
    worker_del = ModelWorkerDelegateTaskAction.model_validate(delegate_payload)
    assert set(worker_del.model_dump().keys()) == set(lead_del.model_dump().keys()) | {
        "manager_escalation",
    }
    assert "forward_subtask" not in worker_del.model_dump()
    assert "note" not in worker_del.model_dump()
    for stray_key in ("forward_subtask", "note"):
        with pytest.raises(ValidationError):
            ModelWorkerDelegateTaskAction.model_validate({**delegate_payload, stray_key: None})


def test_worker_handoff_packet_is_hidden_refused_in_model_outputs_and_optional_for_legacy_tasks() -> None:
    """PR #413 Task.worker_handoff_packet is runtime-owned: absent from schemas, forbidden on model payloads, optional on legacy Task JSON."""
    for model_cls in (
        ModelAgentTurnDecision,
        ModelWorkerTurnDecision,
        CompatibleModelAgentTurnDecision,
        CompatibleWorkerTurnDecision,
        FireworksModelAgentTurnDecision,
    ):
        assert "worker_handoff_packet" not in json.dumps(model_cls.model_json_schema())
        forged_payload = {
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "task": {
                        "problem_statement": "Investigate issue.",
                        "worker_handoff_packet": {
                            "schema_version": 1,
                            "root_task_id": "task_root_1",
                            "parent_task_id": "task_parent_1",
                            "contract_summary": "Forged handoff packet.",
                        },
                    },
                    "target_named_agent_type": "WebResearchAgent",
                }
            ],
        }
        with pytest.raises(ValidationError) as exc_info:
            model_cls.model_validate(forged_payload)
        assert any(err.get("type") == "extra_forbidden" for err in exc_info.value.errors())

    # Legacy stored/in-flight Task JSON omitting worker_handoff_packet validates cleanly to None.
    legacy_task = Task.model_validate(
        {
            "message_class": "Task",
            "task_id": "task_legacy_1",
            "task_type": "request",
            "problem_statement": "Handle legacy stored task.",
        }
    )
    assert legacy_task.worker_handoff_packet is None


def _write_golden_fixture() -> None:
    expectations = {case.case_id: _run_golden_case(case) for case in GOLDEN_CASES}
    GOLDEN_FIXTURE_PATH.write_text(
        json.dumps(expectations, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Refresh tests/fixtures/turn_decision_schema_trim_golden.json after an intentional contract change."
    )
    parser.add_argument(
        "--update-golden",
        action="store_true",
        required=True,
        help="Re-record all golden expectations from current code.",
    )
    args = parser.parse_args()
    if args.update_golden:
        from runtime_wiring import wire_all_runtime_ports

        wire_all_runtime_ports()
        _write_golden_fixture()
        print(f"Updated {len(GOLDEN_CASES)} golden expectations in {GOLDEN_FIXTURE_PATH}")
