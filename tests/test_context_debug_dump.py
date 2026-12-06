from __future__ import annotations

import json
from pathlib import Path

import pytest

from custom_agents.context_debug_dump import (
    ContextDebugDumpWriter,
)
from custom_agents.context_engine import AssembledContext, ContextAssemblyRequest, ContextSection
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from runtime_settings.instance_layout import InstanceLayout


def _dump_dir(tmp_path: Path) -> Path:
    """Context dumps are diagnostics in the instance's state/diagnostics."""
    return InstanceLayout.at(tmp_path).diagnostics_dir / "context_dumps"


def _request() -> ContextAssemblyRequest:
    task = Task(
        task_id="task_debug_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect this prompt.",
    )
    return ContextAssemblyRequest(
        incoming_content=task,
        execution_task_id=task.task_id,
        incoming_header=MessageHeader(from_agent_id="agent_user", agent_signature=""),
        incoming_meta=MessageMeta(
            from_agent_name="Taylor",
            msg_correlation_id="corr_debug_1",
            conversation_id="conversation_debug_1",
            request_timezone="America/Chicago",
        ),
        identity_meta=MessageMeta(
            from_agent_name="Taylor",
            msg_correlation_id="corr_debug_1",
            conversation_id="conversation_debug_1",
            request_timezone="America/Chicago",
        ),
        incoming_message_json='{"message_class":"CommsMessage","api_key":"value"}',
    )


def _assembly() -> AssembledContext:
    return AssembledContext(
        sections=[
            ContextSection(
                name="current_request",
                text="Current Request:\nInspect this prompt.",
                priority=100,
                pinned=True,
                source="test",
                char_count=37,
                estimated_tokens=10,
                plugin_id="coremem",
                scope_kind="team_id",
                degradable=False,
            )
        ],
        prompt="System context\n\nCurrent Request:\nInspect this prompt.\napi_key: should-not-survive",
        char_count=78,
        estimated_tokens=20,
        source_lengths=[
            {
                "name": "current_request",
                "tokens": 10,
                "chars": 37,
                "plugin_id": "coremem",
                "scope_kind": "team_id",
                "degradable": False,
            }
        ],
        warnings=[{"message": "near budget"}],
        max_context_tokens=100,
        soft_limit_tokens=75,
        hard_limit_tokens=90,
        reserved_output_tokens=10,
        context_fill_ratio=0.8,
    )


def test_context_debug_dump_post_turn_redacts_secrets_and_can_omit_tool_results(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("TEST_API_KEY", "super-secret-value")
    writer = ContextDebugDumpWriter(
        config={
            "enabled": True,
            "mode": "on_error",
            "include_tool_results": False,
        },
        output_dir=_dump_dir(tmp_path),
    )

    dump_dir = writer.dump_post_turn(
        request=_request(),
        assembly=_assembly(),
        agent_metadata={"agent_id": "agent_debug", "system_prompt": "System prompt"},
        result={"api_key": "abc123", "note": "token: super-secret-value"},
        parsed_content=Task(
            task_id="task_debug_1",
            task_type=MessageMetaType.RESPONSE,
            answer="Done",
        ),
        reasoning_artifacts={
            "note": "observable only; not hidden chain-of-thought",
            "context_warnings": [{"message": "near budget"}],
            "tool_trace": [{"event": "tool_use", "tool_name": "search", "input_preview": "token: super-secret-value"}],
        },
        strands_messages=[
            {
                "role": "user",
                "content": [{"toolResult": {"content": [{"text": "large secret payload"}]}}],
            }
        ],
        error=RuntimeError("boom"),
    )

    assert dump_dir is not None
    result_payload = json.loads((dump_dir / "result.json").read_text(encoding="utf-8"))
    assert result_payload["api_key"] == "[REDACTED]"
    assert "super-secret-value" not in result_payload["note"]

    strands_messages = json.loads((dump_dir / "strands_messages.json").read_text(encoding="utf-8"))
    assert strands_messages[0]["content"][0]["toolResult"] == {
        "omitted": "tool results excluded by debug.context_dump.include_tool_results=false"
    }
    reasoning_artifacts = json.loads((dump_dir / "reasoning_artifacts.json").read_text(encoding="utf-8"))
    assert reasoning_artifacts["tool_trace"][0]["tool_name"] == "search"
    assert "super-secret-value" not in reasoning_artifacts["tool_trace"][0]["input_preview"]
    assert json.loads((dump_dir / "error.json").read_text(encoding="utf-8"))["type"] == "RuntimeError"


def test_context_debug_redaction_preserves_token_accounting_and_redacts_secret_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_CONTEXT_WINDOW_TOKENS", "220000")
    monkeypatch.setenv("TEST_ACCESS_TOKEN", "access-token-secret")
    writer = ContextDebugDumpWriter(
        config={"enabled": True, "mode": "always"},
        output_dir=_dump_dir(tmp_path),
    )

    redacted = writer._redact(
        {
            "estimated_tokens": 1200,
            "inputTokens": 900,
            "max_context_tokens": 220000,
            "token_count": 42,
            "access_token": "access-token-secret",
            "access_token_file": "/run/secrets/access-token",
            "api_key": "secret-key",
            "credentials_dir": "/safe/diagnostic/path",
        }
    )
    rendered = writer._redact_string(
        "estimated_tokens: 1200 inputTokens: 900 access_token: access-token-secret context=220000"
    )

    assert redacted["estimated_tokens"] == 1200
    assert redacted["inputTokens"] == 900
    assert redacted["max_context_tokens"] == 220000
    assert redacted["token_count"] == 42
    assert redacted["access_token"] == "[REDACTED]"
    assert redacted["access_token_file"] == "/run/secrets/access-token"
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["credentials_dir"] == "/safe/diagnostic/path"
    assert "estimated_tokens: 1200" in rendered
    assert "inputTokens: 900" in rendered
    assert "access-token-secret" not in rendered
    assert "context=220000" in rendered
