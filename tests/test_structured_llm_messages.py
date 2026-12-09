from __future__ import annotations


import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelTaskResponseAction,
    StructuredAgentTurnDecision,
)


@pytest.mark.parametrize("decision_type", [ModelAgentTurnDecision, StructuredAgentTurnDecision])
@pytest.mark.parametrize("ending", ["schedule", "noop"])
def test_schedule_batch_needs_a_final_response_or_wait(decision_type, ending):
    payload = {"problem_statement": "Check the service later."}
    if decision_type is StructuredAgentTurnDecision:
        payload["task_type"] = "request"
    actions = [{
        "action_type": "schedule_message",
        "scheduled_message": {"payload": payload, "interval_ms": 60_000},
    }]
    if ending == "noop":
        actions.append({"action_type": "noop", "reason": "The schedule was saved."})
    with pytest.raises(ValidationError, match="schedule_message.*followed"):
        decision_type.model_validate({"actions": actions})

    actions.append({
        "action_type": "task_response",
        "task": {"answer": "I scheduled the check.", **({"task_type": "response"} if decision_type is StructuredAgentTurnDecision else {})},
    })
    decision = decision_type.model_validate({"actions": actions})
    assert decision.actions[-1].task.answer == "I scheduled the check."


_SECURE_CREDENTIAL_SKILL = (
    Path(__file__).resolve().parent.parent
    / "custom_agents"
    / "skill_templates"
    / "secure-credential-workflows"
    / "SKILL.md"
)
_SHELL_EXECUTION_SKILL = (
    Path(__file__).resolve().parents[1]
    / "custom_agents"
    / "skill_templates"
    / "shell-execution-workflows"
    / "SKILL.md"
)


def test_model_task_response_action_normalizes_flat_answer_payload() -> None:
    action = ModelTaskResponseAction.model_validate(
        {
            "action_type": "task_response",
            "answer": "Done from a flat compact response.",
            "task_plan": "Reported current credential state.",
            "thoughts_info": ["Checked the current store state."],
        }
    )

    assert action.task.answer == "Done from a flat compact response."
    assert action.task.task_plan == "Reported current credential state."
    assert action.task.thoughts_info == ["Checked the current store state."]


def test_model_task_response_action_rejects_runtime_owned_ids_after_normalization() -> None:
    with pytest.raises(ValidationError):
        ModelTaskResponseAction.model_validate(
            {
                "action_type": "task_response",
                "answer": "This should still fail.",
                "task_id": "model_authored_task_id",
            }
        )


@pytest.mark.parametrize(
    "decision_type", [ModelAgentTurnDecision, FireworksModelAgentTurnDecision, CompatibleModelAgentTurnDecision]
)
def test_a_model_cannot_put_files_on_a_question_or_answer(decision_type) -> None:
    """Files on an answer come only from the gateway (``TaskQuery.attachments``); no model schema offers them."""

    stored_file = {
        "attachment_id": "att_other", "filename": "passport.jpg", "content_type": "image/jpeg", "kind": "image",
        "size_bytes": 4, "sha256": "0" * 64, "storage_refs": [{"storage_type": "local", "path": "/tmp/passport.jpg"}],
    }
    action = {
        "action_type": "task_query",
        "task_query": {"query_type": "response", "message": "Here it is.", "attachments": [stored_file]},
    }

    with pytest.raises(ValidationError, match="attachments"):
        decision_type.model_validate({"actions": [action], "summary_for_history": "Answered."})
    assert "attachments" not in json.dumps(decision_type.model_json_schema())


def _schema_paths_with_key(schema: object, key: str, path: str = "") -> list[str]:
    paths: list[str] = []
    if isinstance(schema, dict):
        if key in schema:
            paths.append(path or "<root>")
        for child_key, child_value in schema.items():
            paths.extend(_schema_paths_with_key(child_value, key, f"{path}.{child_key}" if path else str(child_key)))
    elif isinstance(schema, list):
        for index, child_value in enumerate(schema):
            paths.extend(_schema_paths_with_key(child_value, key, f"{path}[{index}]"))
    return paths


def _schema_paths_missing_type(schema: object, path: str = "") -> list[str]:
    paths: list[str] = []
    if isinstance(schema, dict):
        looks_like_property = (
            ("description" in schema or "title" in schema)
            and not any(key in schema for key in ("type", "anyOf", "allOf", "oneOf", "$ref", "enum", "const"))
        )
        if looks_like_property and path and not path.endswith(".properties"):
            paths.append(path)
        for child_key, child_value in schema.items():
            if child_key in {"description", "title", "default"}:
                continue
            paths.extend(_schema_paths_missing_type(child_value, f"{path}.{child_key}" if path else str(child_key)))
    elif isinstance(schema, list):
        for index, child_value in enumerate(schema):
            paths.extend(_schema_paths_missing_type(child_value, f"{path}[{index}]"))
    return paths


def test_compatible_turn_decision_rejects_model_authored_requester_type() -> None:
    with pytest.raises(ValidationError, match="requester_type"):
        CompatibleModelAgentTurnDecision.model_validate(
            {
                "actions": [
                    {
                        "action_type": "delegate_task",
                        "task": {"problem_statement": "Compare the Volvo XC90 with competitors."},
                        "target_named_agent_type": "ResearchComparisonAgent",
                        "requester_type": "user_request",
                    }
                ]
            }
        )


@pytest.mark.parametrize(
    "model",
    [ModelAgentTurnDecision, CompatibleModelAgentTurnDecision, FireworksModelAgentTurnDecision],
)
def test_the_model_cannot_open_setup_pages_itself(model) -> None:
    """Setup pages open only from set_up_tools, in trusted code (owner's decision 2026-09-28)."""

    action = {
        "action_type": "tool_setup_request",
        "tool_setup_request": {"tool_id": "cli:github", "kind": "sign_in", "reason": "Sign in once."},
    }

    with pytest.raises(ValidationError):
        model.model_validate({"actions": [action]})
