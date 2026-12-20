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
from ua_kernel.instance_layout import InstanceLayout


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


def test_prune_context_dumps_removes_old_preserves_recent_handles_disabled_and_refuses_symlinks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import os
    from datetime import datetime, timedelta, timezone

    from custom_agents.context_debug_dump import (
        DEFAULT_CONTEXT_DUMP_RETENTION_DAYS,
        prune_context_dumps,
    )

    assert DEFAULT_CONTEXT_DUMP_RETENTION_DAYS == 14
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=15)).timestamp()
    recent_ts = (now - timedelta(days=3)).timestamp()

    dumps_root = _dump_dir(tmp_path)
    old_dump = dumps_root / "task_old" / "20261110T000000Z_post_corr1"
    old_dump.mkdir(parents=True)
    (old_dump / "post_metadata.json").write_text("{}", encoding="utf-8")
    os.utime(old_dump / "post_metadata.json", (old_ts, old_ts))
    os.utime(old_dump, (old_ts, old_ts))

    recent_dump = dumps_root / "task_recent" / "20261128T000000Z_post_corr2"
    recent_dump.mkdir(parents=True)
    (recent_dump / "post_metadata.json").write_text("{}", encoding="utf-8")
    os.utime(recent_dump, (recent_ts, recent_ts))

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "keep.txt"
    outside_file.write_text("keep", encoding="utf-8")
    os.utime(outside_file, (old_ts, old_ts))
    symlink_dump = dumps_root / "task_recent" / "20261101T000000Z_link"
    symlink_dump.symlink_to(outside_dir)
    os.utime(symlink_dump, (old_ts, old_ts), follow_symlinks=False)

    # retention_days <= 0 keeps everything.
    disabled = prune_context_dumps(dumps_root, retention_days=0, now=now.timestamp())
    assert disabled.enabled is False
    assert disabled.dumps_removed == 0
    assert old_dump.exists()

    with caplog.at_level(logging.INFO):
        result = prune_context_dumps(dumps_root, retention_days=14, now=now.timestamp())

    assert result.dumps_removed == 1
    assert result.files_removed == 1
    assert result.skipped == 1
    assert not old_dump.exists()
    assert not (dumps_root / "task_old").exists()
    assert recent_dump.exists()
    assert symlink_dump.is_symlink()
    assert outside_file.read_text(encoding="utf-8") == "keep"
    assert "event=context_dumps_pruned" in caplog.text

    # A symlinked context_dumps directory itself must be refused.
    linked_diag = tmp_path / "linked_diag"
    linked_diag.mkdir()
    linked_dumps = linked_diag / "context_dumps"
    linked_dumps.symlink_to(outside_dir)
    linked_result = prune_context_dumps(linked_dumps, retention_days=14, now=now.timestamp())
    assert linked_result.dumps_removed == 0
    assert linked_result.skipped == 1
    assert outside_file.exists()


def test_prune_context_dumps_preserves_fresh_empty_task_dir_and_continues_past_unreadable_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno
    import os
    from datetime import datetime, timedelta, timezone

    from custom_agents.context_debug_dump import prune_context_dumps

    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=20)).timestamp()
    recent_ts = (now - timedelta(minutes=5)).timestamp()

    dumps_root = _dump_dir(tmp_path)
    fresh_empty = dumps_root / "task_fresh_empty"
    fresh_empty.mkdir(parents=True)
    os.utime(fresh_empty, (recent_ts, recent_ts))

    old_empty = dumps_root / "task_old_empty"
    old_empty.mkdir(parents=True)
    os.utime(old_empty, (old_ts, old_ts))

    valid_old_dump = dumps_root / "task_valid" / "20261101T000000Z_post"
    valid_old_dump.mkdir(parents=True)
    (valid_old_dump / "post_metadata.json").write_text("{}", encoding="utf-8")
    os.utime(valid_old_dump / "post_metadata.json", (old_ts, old_ts))
    os.utime(valid_old_dump, (old_ts, old_ts))

    unreadable_task = dumps_root / "task_unreadable"
    unreadable_task.mkdir(parents=True)

    real_stat = os.stat

    def failing_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if path == "task_unreadable":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", failing_stat)
    result = prune_context_dumps(dumps_root, retention_days=14, now=now.timestamp())

    assert fresh_empty.exists(), "fresh empty task dir must be preserved against cross-process creation race"
    assert not old_empty.exists(), "old empty task dir past retention should be removed"
    assert not valid_old_dump.exists(), "sweep must continue past unreadable entry"
    assert not (dumps_root / "task_valid").exists()
    assert result.dumps_removed == 1
    assert result.failures >= 1


def test_context_debug_dump_plugin_post_invocation_through_default_context_engine_accepts_invocation_state(
    tmp_path: Path,
) -> None:
    """DefaultContextEngine.post_invocation forwards invocation_state to ContextDebugDumpPlugin without TypeError."""
    import logging

    from custom_agents.context_debug_dump import ContextDebugDumpPlugin
    from custom_agents.context_engine import DefaultContextEngine
    from custom_agents.context_engine.default import ContextEngineAdapters

    plugin = ContextDebugDumpPlugin(
        config={"enabled": True, "mode": "always"},
        output_dir=_dump_dir(tmp_path),
        agent_metadata_provider=lambda: {
            "agent_id": "agent_debug",
            "system_prompt": "System prompt",
        },
        strands_messages_provider=lambda: [],
    )
    engine = DefaultContextEngine(
        agent_id="agent_debug",
        logger=logging.getLogger("test_context_debug_dump_plugin"),
        task_manager=None,
        conversation_store=None,
        conversation_compactor=None,
        system_prompt="System prompt",
        context_window_tokens=4000,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "",
            verified_person_of=lambda _m: None,
        ),
        plugins=[plugin],
    )
    request = _request()
    assembly = _assembly()

    # Pre-invocation records dump dir; post_invocation via DefaultContextEngine forwards invocation_state.
    plugin.assemble(request, assembly)
    engine.post_invocation(
        request,
        assembly,
        result={"answer": "ok"},
        parsed_content=Task(
            task_id="task_debug_1",
            task_type=MessageMetaType.RESPONSE,
            answer="ok",
        ),
        invocation_state={"request_state": {"tool_result_budget_events": []}},
    )

    dumps_root = _dump_dir(tmp_path)
    post_metadata_files = list(dumps_root.rglob("post_metadata.json"))
    assert len(post_metadata_files) == 1
    result_files = list(dumps_root.rglob("result.json"))
    assert len(result_files) == 1
    assert json.loads(result_files[0].read_text(encoding="utf-8")) == {"answer": "ok"}
