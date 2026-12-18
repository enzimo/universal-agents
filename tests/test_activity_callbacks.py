"""Unit tests for TeamLead-only condensed thinking and tool-phase callbacks (A1)."""

from __future__ import annotations

from dataclasses import replace
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from strands.types._events import ModelStreamChunkEvent, ReasoningTextStreamEvent

from custom_agents.activity_callbacks import (
    ActivityPhaseCallbackHandler,
    THINKING_DEFAULT_MAX_CHARS,
    sanitize_thinking_snippet,
)
from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
from custom_agents.sdk.strands.turn import _TurnState
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, TaskActivityStage, TaskActivityType
from tests.llm_turn_fixtures import turn_executor_for


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_sanitize_thinking_snippet_strips_code_fences_ansi_and_control_chars() -> None:
    raw = (
        "## Plan\n"
        "- \x1b[32mChecking\x1b[0m `config.yaml`\x00\x07 before delegating.\n"
        "```python\nsecret_code = 123\nprint('ignore me')\n```\n"
        "Next step: compare outputs."
    )
    cleaned = sanitize_thinking_snippet(raw)
    assert "```" not in cleaned
    assert "secret_code" not in cleaned
    assert "\x1b" not in cleaned
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "`" not in cleaned
    assert "Checking config.yaml" in cleaned
    assert "Next step: compare outputs." in cleaned


def test_sanitize_thinking_snippet_caps_length_on_word_boundary() -> None:
    long_text = " ".join(f"segment{i}" for i in range(60))
    cleaned = sanitize_thinking_snippet(long_text, max_chars=THINKING_DEFAULT_MAX_CHARS)
    assert len(cleaned) <= THINKING_DEFAULT_MAX_CHARS
    assert cleaned.endswith("…")
    assert "segment0" in cleaned


def test_sanitize_thinking_snippet_drops_unclosed_code_fence_and_empty_noise() -> None:
    assert sanitize_thinking_snippet("   \x00\x07...   ") == ""
    assert sanitize_thinking_snippet("Inspecting logs ```python\nfor x in y:\n") == "Inspecting logs"


def test_sanitize_thinking_snippet_drops_sensitive_content_via_shared_scanner() -> None:
    # API key token (GitHub PAT shape detected by SECRET_VALUE_RE / SensitiveContentRules)
    assert sanitize_thinking_snippet("Using token ghp_" + "A" * 36 + " to check repo.") == ""
    # Luhn-valid test Visa card number
    assert sanitize_thinking_snippet("Found card 4111 1111 1111 1111 on the invoice.") == ""
    # Valid IBAN (standard DE89 test IBAN)
    assert sanitize_thinking_snippet("Checking transfer to DE89 3704 0044 0532 0130 00 now.") == ""
    # Secret past the 180-char cutoff must still be caught before truncation
    prefix = "Reviewing ordinary status details. " * 6
    assert len(prefix) > THINKING_DEFAULT_MAX_CHARS
    assert sanitize_thinking_snippet(prefix + "DE89 3704 0044 0532 0130 00") == ""
    # Ordinary technical prose passes cleanly
    safe = sanitize_thinking_snippet("Comparing 3 worker drafts for commit 9a1b2c3d before replying.")
    assert safe == "Comparing 3 worker drafts for commit 9a1b2c3d before replying."


def test_worker_never_emits_thinking_events_but_still_emits_tool_phase() -> None:
    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    # Default is_team_lead=False (worker)
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="subtask-1",
        monotonic=clock,
    )

    handler(reasoningText="Worker internal chain of thought that must stay private.\n\n")
    clock.advance(5.0)
    handler(
        event={
            "contentBlockDelta": {
                "delta": {"reasoningContent": {"text": "More worker private reasoning."}}
            }
        }
    )
    handler(
        current_tool_use={"toolUseId": "tu-1", "name": "read_file", "input": {"path": "a.txt"}}
    )
    handler(complete=True)

    assert [event["activity_type"] for event in emitted] == [TaskActivityType.TOOL_PHASE]
    assert emitted[0]["details"] == {"tool_name": "read_file"}


def test_team_lead_emits_debounced_sanitized_thinking_and_tool_phase() -> None:
    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="root-task-1",
        is_team_lead=True,
        thinking_debounce_seconds=1.5,
        thinking_max_chars=180,
        monotonic=clock,
    )

    # First sentence boundary emits promptly on the initial segment.
    handler(reasoningText="Reviewing the request scope and checking open threads. ")
    assert len(emitted) == 1
    assert emitted[0]["activity_type"] == TaskActivityType.THINKING
    assert emitted[0]["stage"] == TaskActivityStage.RUNNING
    assert emitted[0]["task_id"] == "root-task-1"
    assert emitted[0]["user_visible"] is False
    assert emitted[0]["detail"] is None
    assert emitted[0]["summary"] == "Reviewing the request scope and checking open threads."
    assert len(emitted[0]["summary"]) <= 180

    # Subsequent rapid deltas inside 1.5s debounce window are buffered, not flooded.
    clock.advance(0.4)
    handler(reasoningText="Splitting research across two specialists. ")
    clock.advance(0.5)
    handler(reasoningText="Waiting until debounce passes before emitting.")
    assert len(emitted) == 1

    # Once >= 1.5s has elapsed since the previous emission, the buffered thought flushes.
    clock.advance(0.7)
    handler(reasoningText=" Ready to delegate now. Trailing partial")
    assert len(emitted) == 2
    assert emitted[1]["activity_type"] == TaskActivityType.THINKING
    assert "Splitting research across two specialists." in emitted[1]["summary"]
    assert "Trailing partial" not in emitted[1]["summary"]

    # Tool call flushes any remaining buffered thought first, then emits TOOL_PHASE.
    handler(
        current_tool_use={"toolUseId": "tu-1", "name": "web_search", "input": {"q": "docs"}}
    )
    assert [event["activity_type"] for event in emitted] == [
        TaskActivityType.THINKING,
        TaskActivityType.THINKING,
        TaskActivityType.THINKING,
        TaskActivityType.TOOL_PHASE,
    ]
    assert emitted[2]["summary"] == "Trailing partial"
    assert emitted[3]["summary"] == "Researching references."
    assert emitted[3]["details"] == {"tool_name": "web_search"}


def test_team_lead_real_strands_stream_sequence_never_doubles_text() -> None:
    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="root-task-2",
        is_team_lead=True,
        monotonic=clock,
    )

    pieces = [
        ("I need to check ", 0.0),
        ("the schedule list first. ", 0.3),
        ("Then I will reply.", 0.3),
    ]
    for piece, step_seconds in pieces:
        clock.advance(step_seconds)
        raw_chunk = ModelStreamChunkEvent(
            chunk={"contentBlockDelta": {"delta": {"reasoningContent": {"text": piece}}}}
        )
        raw_chunk.prepare(invocation_state={})
        handler(**raw_chunk.as_dict())

        normalized = ReasoningTextStreamEvent(
            delta={"reasoningContent": {"text": piece}},
            reasoning_text=piece,
        )
        normalized.prepare(invocation_state={})
        handler(**normalized.as_dict())
    handler(complete=True)

    summaries = [event["summary"] for event in emitted]
    assert summaries == [
        "I need to check the schedule list first.",
        "Then I will reply.",
    ]
    combined = " ".join(summaries)
    assert combined.count("I need to check") == 1
    assert combined.count("the schedule list first.") == 1
    assert combined.count("Then I will reply.") == 1


def test_team_lead_deduplicates_consecutive_thinking_and_ignores_raw_only_event() -> None:
    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="root-task-2b",
        is_team_lead=True,
        monotonic=clock,
    )

    handler(reasoningText="Comparing findings from two workers before replying. ")
    assert len(emitted) == 1

    # Identical consecutive summary is deduplicated.
    clock.advance(2.0)
    handler(reasoningText="Comparing findings from two workers before replying. ")
    assert len(emitted) == 1

    # Raw chunk without reasoningText is ignored so Strands streams never double-count.
    clock.advance(2.0)
    handler(
        event={
            "contentBlockDelta": {
                "delta": {"reasoningContent": {"text": "Raw chunk ignored."}}
            }
        }
    )
    handler(complete=True)
    assert len(emitted) == 1


def test_team_lead_split_secret_across_timed_deltas_never_leaks_tail(caplog: pytest.LogCaptureFixture) -> None:
    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="root-task-secret",
        is_team_lead=True,
        thinking_debounce_seconds=1.5,
        monotonic=clock,
    )

    secret_key = (
        "sk-proj-"
        "1aBc2dEf3gHi4jKl5mNo6pQr7sTu8vWx9yZa0bCd"
        "8tUv1wXy4zAb3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z"
    )
    part1 = "The user pasted their key " + secret_key[:28]
    part2 = secret_key[28:54]
    part3 = secret_key[54:] + " and wants me to test it."

    with caplog.at_level(logging.INFO, logger="custom_agents.activity_callbacks"):
        handler(reasoningText=part1)
        clock.advance(2.0)
        handler(reasoningText=part2)
        clock.advance(2.0)
        handler(reasoningText=part3)
        clock.advance(2.0)
        # Even later benign text in the same message stays suppressed after a blocked scan.
        handler(reasoningText="After testing I will summarize the result.")
        handler(message={"role": "assistant", "content": []})

    for event in emitted:
        summary = event["summary"]
        for offset in range(0, len(secret_key) - 15):
            assert secret_key[offset : offset + 16] not in summary
        assert "After testing I will summarize" not in summary

    # Structured drop log records task_id and reason without leaking the secret.
    drop_logs = [rec.getMessage() for rec in caplog.records if "thinking_snippet_dropped" in rec.getMessage()]
    assert len(drop_logs) == 1
    assert "task_id=root-task-secret" in drop_logs[0]
    assert secret_key[:16] not in drop_logs[0]

    # A fresh model message after message_ended resumes normal thinking emission.
    clock.advance(2.0)
    handler(reasoningText="Preparing the clean summary for the next step. ")
    assert any(
        event["summary"] == "Preparing the clean summary for the next step."
        for event in emitted
    )


def test_team_lead_split_jwt_and_punctuated_password_never_leak() -> None:
    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="root-task-jwt",
        is_team_lead=True,
        thinking_debounce_seconds=1.5,
        monotonic=clock,
    )

    jwt_header = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    jwt_payload = "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkFsaWNlIn0"
    jwt_sig = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    full_jwt = f"{jwt_header}.{jwt_payload}.{jwt_sig}"

    # Split right after the first period of a JWT across timed deltas (C11).
    handler(reasoningText=f"The person pasted a session token {jwt_header}.")
    clock.advance(2.0)
    handler(reasoningText=f"{jwt_payload}.{jwt_sig} and asked me to decode it.")
    handler(message={"role": "assistant", "content": []})

    for event in emitted:
        summary = event["summary"]
        assert not (jwt_header in summary and jwt_sig in summary)
        for offset in range(0, len(full_jwt) - 15):
            assert full_jwt[offset : offset + 16] not in summary

    # Split a punctuated password value across timed deltas (C11).
    emitted.clear()
    clock.advance(2.0)
    handler(reasoningText="The note says password: abc.def!")
    clock.advance(2.0)
    handler(reasoningText="ghi999 and asks to log in.")
    handler(complete=True)

    for event in emitted:
        summary = event["summary"]
        assert "abc.def" not in summary
        assert "ghi999" not in summary


def test_team_lead_no_reasoning_model_emits_only_tool_phase() -> None:
    emitted: list[dict[str, Any]] = []
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="root-task-3",
        is_team_lead=True,
    )

    handler(data="Ordinary streamed assistant text is not emitted as thinking.")
    handler(
        current_tool_use={"toolUseId": "tu-1", "name": "run_pytest", "input": {"k": "a"}}
    )
    handler(message={"role": "assistant", "content": []})
    handler(complete=True)

    assert [event["activity_type"] for event in emitted] == [TaskActivityType.TOOL_PHASE]
    assert emitted[0]["summary"] == "Running verification."


async def _prepare_turn_callback(*, is_team_lead: bool) -> tuple[Any, list[dict[str, Any]]]:
    emitted: list[dict[str, Any]] = []
    task_manager = SimpleNamespace(
        read_runtime_resume_directive=lambda _task_id: None,
        read_partial_tool_call_limit=lambda _task_id: None,
    )
    subject = SimpleNamespace(
        id="agent-1",
        name="Team Lead" if is_team_lead else "Worker",
        named_agent_type="TeamArchitect" if is_team_lead else "WebResearchAgent",
        team_id="team-1",
        is_team_lead=is_team_lead,
        debug={},
        context_engine={},
        inner_loop_context={},
        model_id="test-model",
        model_provider="openai",
        litellm_api_mode="responses",
        otel_enabled=False,
        otel_enable_traces=False,
        system_prompt="",
        task_manager=task_manager,
        logger=logging.getLogger("test.activity.callbacks"),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=SimpleNamespace(callback_handler=None, model=None)),
        emit_activity_event=lambda **kw: emitted.append(kw),
        resolved_max_tool_calls_per_task=lambda: None,
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda force=False: None,
        ensure_fresh_strands_agent_for_new_turn=lambda *, task_id=None: False,
        consume_pending_proactive_guidance_message=lambda _task_id: "",
        _take_optional_strands_snapshot=lambda: None,
        _ensure_fresh_strands_agent_for_new_turn=lambda *, task_id=None: False,
    )
    executor = turn_executor_for(subject)

    async def _no_guidance(_task_id: str | None) -> str:
        return ""

    async def _no_context(_task_id: str | None) -> str | None:
        return None

    executor.effects = replace(
        executor.effects,
        ensure_fresh_strands_agent_for_new_turn=lambda *, task_id=None: False,
        consume_pending_proactive_guidance_message=_no_guidance,
        is_steering_hold_timed_out_locally=lambda _task_id=None: False,
        build_lead_steering_context=_no_context,
        build_worker_intent_context=_no_context,
    )
    task = Task(
        task_id="task-root-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize status",
    )
    header = MessageHeader(from_routing_path="gateway", to_routing_path="team.lead")
    meta = MessageMeta(conversation_id="conv-1")
    turn = _TurnState(msg_content=task, msg_header=header, msg_meta=meta)
    turn.active_task_id = "task-root-1"
    turn.work_session = None
    turn.turn_decision_model = Task
    turn.turn_decision_tool_name = "record_turn_decision"
    turn.context_request = SimpleNamespace(incoming_content=task)
    await executor._prepare_invocation(turn)
    return turn.callback_handler, emitted


@pytest.mark.asyncio
async def test_strands_turn_wires_is_team_lead_into_activity_callback() -> None:
    lead_cb, lead_emitted = await _prepare_turn_callback(is_team_lead=True)
    worker_cb, worker_emitted = await _prepare_turn_callback(is_team_lead=False)

    lead_cb(reasoningText="Reviewing open tasks before choosing specialists. ")
    worker_cb(reasoningText="Worker internal thoughts must never emit. ")
    lead_cb(complete=True)
    worker_cb(complete=True)

    assert [e["activity_type"] for e in lead_emitted] == [TaskActivityType.THINKING]
    assert lead_emitted[0]["user_visible"] is False
    assert worker_emitted == []


def test_overflow_trimming_blocks_secret_at_2048_char_seam_and_preserves_code_fence_parity() -> None:
    """F1 & C23: 2048-char buffer overflow preserves seam lookback and >2KB code fence parity."""

    # Case 1a (C23): space-separated Luhn-valid card straddling the exact 2048-char trim seam.
    # Sizing puts len(buffer) - 2048 inside the second group ("0151") so the overflow drops
    # "4532 0151 " and keeps "1283 0366 is the card..." — pre-fix code leaked "1283 0366 ...".
    clock_a = _FakeClock()
    emitted_a: list[dict] = []
    cb_a = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted_a.append(kw),
        task_id="task-f1-seam",
        is_team_lead=True,
        monotonic=clock_a,
    )
    prefix = "word " * 100  # 500 chars
    card_head = "4532 0151"  # 9 chars -> indices 500..509
    card_tail = " 1283 0366 is the card on file then summarize "
    filler_needed = (2048 + 506) - len(prefix + card_head + card_tail)
    assert filler_needed > 0
    filler = ("note " * ((filler_needed // 5) + 1))[:filler_needed]
    payload = prefix + card_head + card_tail + filler
    assert len(payload) - 2048 == 506  # lands right inside "0151"
    cb_a(reasoningText=payload)
    clock_a.advance(2.0)
    cb_a(reasoningText=" safe follow-up prose after overflow.")
    cb_a(complete=True)
    combined_a = " ".join(e["summary"] for e in emitted_a)
    assert "4532" not in combined_a
    assert "1283" not in combined_a
    assert "0366" not in combined_a
    assert emitted_a == []

    # Case 1b (C23): within the debounce window, overflow updates _thinking_lookback with the
    # exact dropped tail (including trailing space) so the C11 lookback bridge survives trimming.
    clock_bridge = _FakeClock()
    emitted_bridge: list[dict] = []
    cb_bridge = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted_bridge.append(kw),
        task_id="task-f1-lookback",
        is_team_lead=True,
        monotonic=clock_bridge,
    )
    cb_bridge(reasoningText="Preparing summary of records before review. ")
    # Stay inside the 1.5s debounce window so overflow trims without flushing yet.
    bridge_head_prefix = "word " * 100
    delta1_tail = " 1283 " + ("alpha " * 350)
    delta1 = bridge_head_prefix + "4532 0151" + delta1_tail[: 2048 + 506 - len(bridge_head_prefix + "4532 0151")]
    cb_bridge(reasoningText=delta1)
    assert cb_bridge._thinking_lookback.endswith("4532 0151 ")
    assert cb_bridge._thinking_buffer.startswith("1283 ")

    # Case 2: >2048-char fenced code block never emits code interior and preserves fence parity.
    clock_b = _FakeClock()
    emitted_b: list[dict] = []
    cb_b = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted_b.append(kw),
        task_id="task-f1-fence",
        is_team_lead=True,
        monotonic=clock_b,
    )
    cb_b(reasoningText="Inspecting template before editing.\n```python\n")
    for idx in range(180):
        cb_b(reasoningText=f"secret_code_line_{idx} = 'internal_code_payload_{idx}'\n")
        if idx % 40 == 0:
            clock_b.advance(2.0)
    # Close the >2KB code block, emit normal prose, then open a second code block.
    clock_b.advance(2.0)
    cb_b(reasoningText="```\nReady to summarize findings for the user.\n```bash\necho second_hidden_block\n```")
    cb_b(complete=True)

    summaries = [e["summary"] for e in emitted_b]
    joined = " ".join(summaries)
    assert "secret_code_line_" not in joined
    assert "internal_code_payload_" not in joined
    assert "second_hidden_block" not in joined
    assert any("Ready to summarize findings for the user." in s for s in summaries)


def test_timed_mid_sentence_flush_holds_back_split_card_number_and_iban() -> None:
    """F2: space-separated payment card numbers and IBANs split across timed deltas never leak."""

    # Payment card (valid Luhn Visa: 4532 0151 1283 0366) split across mid-sentence timed deltas.
    clock_card = _FakeClock()
    emitted_card: list[dict] = []
    cb_card = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted_card.append(kw),
        task_id="task-f2-card",
        is_team_lead=True,
        monotonic=clock_card,
    )
    cb_card(reasoningText="Reviewing recent billing invoices for this account. ")
    clock_card.advance(2.0)
    cb_card(reasoningText="Checking card 4532 0151 1283 ")
    clock_card.advance(2.0)
    cb_card(reasoningText="0366 before replying.")
    cb_card(complete=True)
    card_joined = " ".join(e["summary"] for e in emitted_card)
    assert "4532" not in card_joined
    assert "0151" not in card_joined
    assert "1283" not in card_joined
    assert "0366" not in card_joined

    # Space-separated IBAN (valid mod-97 DE89 3704 0044 0532 0130 00) split across timed deltas.
    clock_iban = _FakeClock()
    emitted_iban: list[dict] = []
    cb_iban = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted_iban.append(kw),
        task_id="task-f2-iban",
        is_team_lead=True,
        monotonic=clock_iban,
    )
    cb_iban(reasoningText="Reviewing payout configuration for this vendor. ")
    clock_iban.advance(2.0)
    cb_iban(reasoningText="Verifying IBAN DE89 3704 0044 0532 ")
    clock_iban.advance(2.0)
    cb_iban(reasoningText="0130 00 for settlement.")
    cb_iban(complete=True)
    iban_joined = " ".join(e["summary"] for e in emitted_iban)
    assert "DE89" not in iban_joined
    assert "3704" not in iban_joined
    assert "0532" not in iban_joined
    assert "0130" not in iban_joined


def test_timed_flush_hyphenated_number_run_stays_linear_time() -> None:
    """C22: long hyphenated number runs must not trigger exponential regex backtracking."""

    import time as _real_time

    clock = _FakeClock()
    emitted: list[dict] = []
    cb = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="task-c22-redos",
        is_team_lead=True,
        monotonic=clock,
    )
    cb(reasoningText="Scoring the board positions as planned. ")
    clock.advance(2.0)
    start = _real_time.monotonic()
    cb(reasoningText=("0-" * 200) + "0, then summarizing")
    elapsed = _real_time.monotonic() - start
    assert elapsed < 0.1, f"C22 timed flush took {elapsed:.3f}s (expected < 0.1s)"


def test_sanitize_thinking_snippet_prevents_double_ellipsis_and_preserves_paths() -> None:
    """Feature 4(c): prevent 'trip....' / 'trip.…' while leaving '../path' and '...' intact."""

    assert sanitize_thinking_snippet("Planning the upcoming trip....") == "Planning the upcoming trip…"
    assert sanitize_thinking_snippet("Planning the upcoming trip.…") == "Planning the upcoming trip…"
    assert sanitize_thinking_snippet("Planning the upcoming trip……") == "Planning the upcoming trip…"
    # F7: mixed runs of 4+ periods and Unicode ellipses collapse to a single ellipsis.
    assert sanitize_thinking_snippet("Planning the trip....…") == "Planning the trip…"
    assert sanitize_thinking_snippet("Planning the trip...…") == "Planning the trip…"
    assert sanitize_thinking_snippet("Planning the trip…...") == "Planning the trip…"
    assert sanitize_thinking_snippet("Planning the trip.….….") == "Planning the trip…"
    # Truncation landing immediately after a period or triple-dot strips trailing dots before '…'.
    text_after_dot = "Reviewing itinerary notes for the trip. Then booking hotels and flights right away."
    truncated = sanitize_thinking_snippet(text_after_dot, max_chars=42)
    assert truncated.endswith("trip…")
    assert "...." not in truncated
    assert ".…" not in truncated
    text_after_dots = "Reviewing itinerary notes for trip... Then booking hotels and flights right away."
    truncated_dots = sanitize_thinking_snippet(text_after_dots, max_chars=40)
    assert truncated_dots.endswith("trip…")
    assert "...." not in truncated_dots
    # Relative paths and standard 3-dot ellipses remain intact.
    assert sanitize_thinking_snippet("Checking ../config/team.yaml next...") == "Checking ../config/team.yaml next..."


def test_forced_flush_suppresses_tiny_orphan_fragments_without_weakening_secret_scan() -> None:
    """Feature 4(c): drop tiny mid-sentence tails like 'The user' on forced flushes, keep short sentences and secret scans."""

    emitted: list[dict[str, Any]] = []
    clock = _FakeClock()
    cb = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: emitted.append(kw),
        task_id="task-orphan",
        is_team_lead=True,
        monotonic=clock,
    )
    # Sentence 1 flushes cleanly; 'The user' stays buffered until tool start.
    cb(reasoningText="Checking the calendar for conflicts first. The user")
    assert [e["summary"] for e in emitted] == ["Checking the calendar for conflicts first."]
    cb(current_tool_use={"toolUseId": "tu-orphan", "name": "read_file", "input": {"path": "cal.ics"}})
    assert [e["activity_type"] for e in emitted] == [
        TaskActivityType.THINKING,
        TaskActivityType.TOOL_PHASE,
    ]
    assert all(e["summary"] != "The user" for e in emitted)

    # Complete short sentences ending in . ! ? still flush at tool start.
    emitted.clear()
    clock.advance(2.0)
    cb(message={"role": "assistant", "content": []})
    for idx, short_sentence in enumerate(("Done.", "Ready!", "Why?")):
        cb(reasoningText=short_sentence)
        cb(current_tool_use={"toolUseId": f"tu-short-{idx}", "name": "read_file", "input": {"i": idx}})
    assert [e["summary"] for e in emitted if e["activity_type"] == TaskActivityType.THINKING] == [
        "Done.",
        "Ready!",
        "Why?",
    ]

    # 3+ word phrases still flush at tool start even when under 15 chars; short final
    # thoughts at message end (not tool start) are preserved (C10).
    emitted.clear()
    cb(reasoningText="Check logs now")
    cb(current_tool_use={"toolUseId": "tu-3w", "name": "read_file", "input": {"i": 9}})
    cb(reasoningText="Looks good")
    cb(complete=True)
    assert [e["summary"] for e in emitted if e["activity_type"] == TaskActivityType.THINKING] == [
        "Check logs now",
        "Looks good",
    ]

    # Secret-scanning invariant: a tiny trailing fragment completing a split secret
    # MUST still trigger message suppression even though its length is < 15 chars.
    emitted.clear()
    clock.advance(2.0)
    cb(reasoningText="Checking card 4532 0151 1283 ")
    clock.advance(2.0)
    cb(reasoningText="0366")
    cb(current_tool_use={"toolUseId": "tu-sec", "name": "read_file", "input": {"path": "x"}})
    clock.advance(2.0)
    cb(reasoningText="Subsequent benign sentence in the same message must stay suppressed. ")
    cb(complete=True)
    thinking_emitted = [e["summary"] for e in emitted if e["activity_type"] == TaskActivityType.THINKING]
    assert all(part not in " ".join(thinking_emitted) for part in ("4532", "0151", "1283", "0366", "Subsequent benign"))


def test_streaming_flush_preserves_overflow_beyond_max_chars_for_next_chunk() -> None:
    """Long streaming thoughts split across chunks at whitespace instead of dropping tail text."""

    emitted: list[dict[str, Any]] = []
    clock = [0.0]
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kwargs: emitted.append(kwargs),
        task_id="task-overflow-chain",
        is_team_lead=True,
        thinking_debounce_seconds=1.5,
        thinking_max_chars=60,
        monotonic=lambda: clock[0],
    )

    long_thought = (
        "I am going to save the PNG locally in the task workspace artifacts "
        "and then check whether the tool script can reach it cleanly."
    )
    handler(reasoningText=long_thought)
    # First flush emits up to ~60 chars without a trailing ellipsis drop; remainder stays buffered.
    assert len(emitted) == 1
    first = emitted[0]["summary"]
    assert not first.endswith("…")
    assert first.startswith("I am going to save")

    # Advancing past debounce or finishing the message flushes the preserved remainder cleanly.
    clock[0] = 2.0
    handler(reasoningText=" Next step.")
    handler(message={"role": "assistant", "content": []})

    combined = " ".join(item["summary"] for item in emitted)
    assert "PNG locally in the task workspace artifacts" in combined
    assert "tool script can reach it cleanly." in combined
    assert "Next step." in combined


def test_task_manager_deduplicates_waiting_events_and_shares_rule_with_add_task_query(tmp_path) -> None:

    """Feature 4(d) & C06: WAITING->WAITING does not duplicate; kind switches emit once; add_task_query shares rule."""

    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import ProgressState

    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    emitted: list[dict[str, Any]] = []
    manager._emit_activity = lambda **kw: emitted.append(kw)  # type: ignore[method-assign]

    assert manager.add_task(
        Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Investigate"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(gateway_context=GatewayContext(canonical_user_id="person")),
        owner_person_id="person",
    )
    emitted.clear()

    # Transition into WAITING emits exactly one WAITING_ON_AGENT.
    assert manager.update_main_task_state("root-1", ProgressState.IN_PROGRESS, "2026-12-13T04:00:00+00:00")
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:01+00:00")
    # Second WAITING -> WAITING call (same wait kind) emits nothing.
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:02+00:00")
    wait_events = [e for e in emitted if e["activity_type"] in {TaskActivityType.WAITING_ON_AGENT, TaskActivityType.WAITING_ON_USER}]
    assert [e["activity_type"] for e in wait_events] == [TaskActivityType.WAITING_ON_AGENT]

    # Resuming clears wait kind; a second delegation round emits WAITING_ON_AGENT again.
    assert manager.update_main_task_state("root-1", ProgressState.IN_PROGRESS, "2026-12-13T04:00:03+00:00")
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:04+00:00")
    wait_events = [e for e in emitted if e["activity_type"] in {TaskActivityType.WAITING_ON_AGENT, TaskActivityType.WAITING_ON_USER}]
    assert [e["activity_type"] for e in wait_events] == [
        TaskActivityType.WAITING_ON_AGENT,
        TaskActivityType.WAITING_ON_AGENT,
    ]

    # C06: add_task_query(REQUEST) emits WAITING_ON_USER; moving RUNNING -> WAITING
    # right afterward does not emit a duplicate WAITING_ON_USER.
    assert manager.update_main_task_state("root-1", ProgressState.IN_PROGRESS, "2026-12-13T04:00:05+00:00")
    emitted.clear()
    query = TaskQuery(
        task_query_id="tq-1",
        task_id="root-1",
        query_type=MessageMetaType.REQUEST,
        message="Which environment?",
    )
    manager.add_task_query("root-1", query, timestamp="2026-12-13T04:00:06+00:00")
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:07+00:00")
    user_waits = [e for e in emitted if e["activity_type"] == TaskActivityType.WAITING_ON_USER]
    assert len(user_waits) == 1

    # Switching from waiting_on_user to waiting_on_agent while remaining in WAITING emits WAITING_ON_AGENT.
    emitted.clear()
    manager.task_state.task_to_taskquery_list.pop("root-1", None)
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:07.500000+00:00")
    assert [e["activity_type"] for e in emitted if e["activity_type"] in {TaskActivityType.WAITING_ON_AGENT, TaskActivityType.WAITING_ON_USER}] == [
        TaskActivityType.WAITING_ON_AGENT
    ]

    # C08: WAITING (agent) -> add_task_query(REQUEST) -> add_task_query(RESPONSE)
    # -> WAITING (still waiting on delegated work) must re-emit WAITING_ON_AGENT.
    assert manager.update_main_task_state("root-1", ProgressState.IN_PROGRESS, "2026-12-13T04:00:08+00:00")
    emitted.clear()
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:09+00:00")
    query2 = TaskQuery(
        task_query_id="tq-2",
        task_id="root-1",
        query_type=MessageMetaType.REQUEST,
        message="Confirm rollout?",
    )
    manager.add_task_query("root-1", query2, timestamp="2026-12-13T04:00:10+00:00")
    reply2 = TaskQuery(
        task_query_id="tq-2",
        task_id="root-1",
        query_type=MessageMetaType.RESPONSE,
        message="Yes, proceed.",
    )
    manager.add_task_query("root-1", reply2, timestamp="2026-12-13T04:00:11+00:00")
    assert manager.update_main_task_state("root-1", ProgressState.WAITING, "2026-12-13T04:00:12+00:00")
    assert [e["activity_type"] for e in emitted] == [
        TaskActivityType.WAITING_ON_AGENT,
        TaskActivityType.WAITING_ON_USER,
        TaskActivityType.RESUMED,
        TaskActivityType.WAITING_ON_AGENT,
    ]

    # C09: forgetting a task while WAITING clears its cached waiting kind.
    assert "root-1" in manager._last_waiting_activity_type
    assert manager._forget_task("root-1") is True
    assert "root-1" not in manager._last_waiting_activity_type

    # Restart simulation on a fresh task: already WAITING with empty in-memory cache skips duplicate emit.
    assert manager.add_task(
        Task(task_id="root-2", task_type=MessageMetaType.REQUEST, problem_statement="Restart check"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(gateway_context=GatewayContext(canonical_user_id="person")),
        owner_person_id="person",
    )
    assert manager.update_main_task_state("root-2", ProgressState.IN_PROGRESS, "2026-12-13T04:00:13+00:00")
    assert manager.update_main_task_state("root-2", ProgressState.WAITING, "2026-12-13T04:00:14+00:00")
    emitted.clear()
    manager._last_waiting_activity_type.clear()
    assert manager.update_main_task_state("root-2", ProgressState.WAITING, "2026-12-13T04:00:15+00:00")
    assert [e for e in emitted if e["activity_type"] in {TaskActivityType.WAITING_ON_AGENT, TaskActivityType.WAITING_ON_USER}] == []

    # F6: RuntimeCustodyLost (partial and full) clears _last_waiting_activity_type.
    from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

    assert manager.add_task(
        Task(task_id="root-3", task_type=MessageMetaType.REQUEST, problem_statement="Custody check"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(gateway_context=GatewayContext(canonical_user_id="person")),
        owner_person_id="person",
    )
    assert manager.update_main_task_state("root-2", ProgressState.IN_PROGRESS, "2026-12-13T04:00:16+00:00")
    assert manager.update_main_task_state("root-2", ProgressState.WAITING, "2026-12-13T04:00:17+00:00")
    assert manager.update_main_task_state("root-3", ProgressState.IN_PROGRESS, "2026-12-13T04:00:18+00:00")
    assert manager.update_main_task_state("root-3", ProgressState.WAITING, "2026-12-13T04:00:19+00:00")
    assert "root-2" in manager._last_waiting_activity_type
    assert "root-3" in manager._last_waiting_activity_type
    manager.runtime_snapshot_coordinator._release_lost_custody(
        RuntimeCustodyLost(
            owner_agent_id="other-agent",
            store=CustodyStore.TASK_RUNTIME,
            lost_task_ids=("root-2",),
        )
    )
    assert "root-2" not in manager._last_waiting_activity_type
    assert "root-3" in manager._last_waiting_activity_type
    manager.runtime_snapshot_coordinator._release_lost_custody(
        RuntimeCustodyLost(
            owner_agent_id="other-agent",
            store=CustodyStore.TASK_RUNTIME,
        )
    )
    assert manager._last_waiting_activity_type == {}
