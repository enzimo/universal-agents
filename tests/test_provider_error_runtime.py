from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError

import anthropic
import httpx
import openai
import pytest
from strands.types.exceptions import EventLoopException, ModelThrottledException

from custom_agents import model_failover_runtime
from custom_agents.model_keys import HttpModelKeyBroker, ModelKeys, ModelKeyUnavailableError
from custom_agents.openai_reasoning_responses_model import OpenAIReasoningResponsesModel
from custom_agents.sdk.strands.turn import _TurnState
from custom_agents.turn_failure_runtime import task_runtime_error_message
from model_providers.endpoints import openai_compatible_endpoint
from tests.llm_turn_fixtures import turn_executor_for
from ua_kernel.provider_errors import (
    MODEL_STREAM_IDLE_LIMIT,
    PROVIDER_BILLING_EXHAUSTED_USER_MESSAGE,
    ModelKeyError,
    ModelStreamTimeoutError,
    ProviderErrorClassification,
    ProviderTimeoutError,
    classify_provider_error,
)
from ua_kernel.turn_errors import ModelReplyUnfinished


def _litellm_refused_connection() -> BaseException:
    refused = ConnectionRefusedError(111, "Connect call failed ('127.0.0.1', 4000)")
    api_connection = RuntimeError("openai.APIConnectionError: Connection error.")
    api_connection.__cause__ = refused
    proxy_error = RuntimeError(
        "litellm.InternalServerError: InternalServerError: "
        "Litellm_proxyException - Connection error."
    )
    proxy_error.__cause__ = api_connection
    return proxy_error


def test_litellm_refused_connection_is_connectivity_not_overload() -> None:
    error = _litellm_refused_connection()
    classified = classify_provider_error(error)

    assert classified.connectivity is True
    assert classified.overload is False
    assert classified.failover_eligible is True


@pytest.mark.parametrize("status", [500, 503, 504])
@pytest.mark.parametrize("wrapper", ["direct", "strands", "openai", "throttled"])
def test_broker_credential_errors_never_enter_provider_handling(status, wrapper, monkeypatch):
    endpoint = openai_compatible_endpoint("https://model.example/v1")
    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", "http://broker.example")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-caller-token")

    def fail_lookup(request, *, timeout):
        detail = b"The broker could not read the model keys from its credential store. connection refused; request timed out"
        raise HTTPError(request.full_url, status, "Service Unavailable", {}, BytesIO(detail))

    monkeypatch.setattr("custom_agents.model_keys.urlopen", fail_lookup)
    keys = ModelKeys(HttpModelKeyBroker(), env_lookup={}.get, sleep=lambda _delay: None)
    with pytest.raises(ModelKeyUnavailableError) as raised:
        keys.resolve(endpoint)
    local_error = raised.value
    if wrapper == "strands":
        error = EventLoopException(local_error)
    elif wrapper == "throttled":
        error = ModelThrottledException(f"Error code: {status}: service unavailable")
        error.__context__ = local_error
    elif wrapper == "openai":
        response = httpx.Response(status, request=httpx.Request("POST", endpoint.address))
        error = openai.InternalServerError(f"Error code: {status}: service unavailable", response=response, body=None)
        error.__cause__ = local_error
    else:
        error = local_error

    classified = classify_provider_error(error)
    assert classified == ProviderErrorClassification(
        model_key=True,
        connectivity=False,
        overload=False,
        timeout=False,
        key_rejected=False,
        failover_eligible=False,
        status_code=None,
    )
    assert not model_failover_runtime.is_failover_eligible_error(object(), error)
    assert task_runtime_error_message(error) == str(local_error)
    assert "credential store" in str(local_error)
    assert "administrator" in str(local_error)
    assert "broker did not answer" not in str(local_error)


def test_classify_provider_error_frozen_golden_parity_table() -> None:
    """Frozen golden table matching pre-collapse provider_error_runtime predicates across single and multi-flag cases (C02, C24)."""

    class AuthenticationError(RuntimeError):
        pass

    class APITimeoutError(RuntimeError):
        pass

    class APIConnectionError(RuntimeError):
        pass

    class StatusError(RuntimeError):
        def __init__(self, message: str, status_code: int) -> None:
            super().__init__(message)
            self.status_code = status_code

    class WrappedWithOriginal(RuntimeError):
        def __init__(self, message: str, original: BaseException) -> None:
            super().__init__(message)
            self.original_exception = original

    class BadStrError(RuntimeError):
        def __str__(self) -> str:
            raise AssertionError("__str__ must not be called when ModelKeyError is in the chain")

    conn_and_timeout = APIConnectionError("connection refused; request timed out")
    overload_and_timeout = StatusError("rate limit exceeded; gateway timeout", status_code=504)
    auth_and_timeout = AuthenticationError("invalid api key; request timed out")
    auth_only = StatusError("unauthorized", status_code=401)
    forbidden = StatusError("model forbidden", status_code=403)
    midstream = RuntimeError("MidstreamFallbackError: an error occurred during streaming")
    stream_timeout = WrappedWithOriginal(
        "wrapper",
        ModelStreamTimeoutError(
            limit=MODEL_STREAM_IDLE_LIMIT,
            limit_seconds=30.0,
            elapsed_seconds=31.0,
            events_received=0,
            model_id="test-model",
        ),
    )
    masked = StatusError("invalid api key; connection refused; request timed out", status_code=401)
    masked.__cause__ = ModelKeyError("missing team model key")
    bad_str_model_key = BadStrError()
    bad_str_model_key.__cause__ = ModelKeyError("local key error")
    resp_err = APITimeoutError("slow")
    resp_err.response = SimpleNamespace(status_code=504)  # type: ignore[attr-defined]
    cyc_a = RuntimeError("status code: 429")
    cyc_b = RuntimeError("inner")
    cyc_a.__cause__ = cyc_b
    cyc_b.__cause__ = cyc_a
    ordinary = RuntimeError("ordinary failure")

    # Frozen expected (model_key, connectivity, overload, timeout, key_rejected, failover_eligible, status_code)
    # captured verbatim from custom_agents/provider_error_runtime.py at 0a89f8a81.
    golden_cases: tuple[tuple[str, BaseException, ProviderErrorClassification], ...] = (
        (
            "conn_and_timeout",
            conn_and_timeout,
            ProviderErrorClassification(False, True, False, True, False, True, None),
        ),
        (
            "overload_and_timeout",
            overload_and_timeout,
            ProviderErrorClassification(False, False, True, True, False, True, 504),
        ),
        (
            "auth_and_timeout",
            auth_and_timeout,
            ProviderErrorClassification(False, False, False, True, True, True, None),
        ),
        (
            "auth_401_only",
            auth_only,
            ProviderErrorClassification(False, False, False, False, True, False, 401),
        ),
        (
            "forbidden_403",
            forbidden,
            ProviderErrorClassification(False, False, False, False, False, False, 403),
        ),
        (
            "midstream_failover_only",
            midstream,
            ProviderErrorClassification(False, False, False, False, False, True, None),
        ),
        (
            "stream_timeout_via_original_exception",
            stream_timeout,
            ProviderErrorClassification(False, False, False, True, False, True, None),
        ),
        (
            "model_key_masks_all_provider_flags",
            masked,
            ProviderErrorClassification(True, False, False, False, False, False, None),
        ),
        (
            "model_key_short_circuits_before_str",
            bad_str_model_key,
            ProviderErrorClassification(True, False, False, False, False, False, None),
        ),
        (
            "response_status_504_and_api_timeout_type",
            resp_err,
            ProviderErrorClassification(False, False, False, True, False, True, 504),
        ),
        (
            "cyclic_chain_429_overload_without_hang",
            cyc_a,
            ProviderErrorClassification(False, False, True, False, False, True, None),
        ),
        (
            "ordinary_unclassified",
            ordinary,
            ProviderErrorClassification(False, False, False, False, False, False, None),
        ),
    )

    for case_name, err, expected in golden_cases:
        assert classify_provider_error(err) == expected, case_name


def _fake_httpx_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code, request=httpx.Request("POST", "https://api.example/v1"))


def test_classify_provider_error_recognizes_common_provider_failures() -> None:
    anthropic_529 = anthropic._exceptions.OverloadedError(
        'Error code: 529 - {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
        response=_fake_httpx_response(529),
        body=None,
    )
    c_529 = classify_provider_error(anthropic_529)
    assert c_529.overload is True
    assert c_529.failover_eligible is True
    assert c_529.billing_exhausted is False
    assert c_529.status_code == 529

    midstream_overloaded = anthropic.APIStatusError(
        '{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
        response=_fake_httpx_response(200),
        body=None,
    )
    c_mid = classify_provider_error(midstream_overloaded)
    assert c_mid.overload is True
    assert c_mid.failover_eligible is True

    openai_502 = openai.InternalServerError(
        'Error code: 502 - {"error":"bad gateway"}',
        response=_fake_httpx_response(502),
        body=None,
    )
    c_502 = classify_provider_error(openai_502)
    assert c_502.overload is True
    assert c_502.failover_eligible is True
    assert c_502.status_code == 502

    remote_drop = httpx.RemoteProtocolError(
        "peer closed connection without sending complete message body (incomplete chunked read)"
    )
    c_drop = classify_provider_error(remote_drop)
    assert c_drop.connection_dropped is True
    assert c_drop.failover_eligible is True
    assert c_drop.connectivity is False
    assert c_drop.overload is False

    read_err = httpx.ReadError("")
    c_read = classify_provider_error(read_err)
    assert c_read.connection_dropped is True
    assert c_read.failover_eligible is True
    assert c_read.connectivity is False

    anthropic_credit = anthropic.BadRequestError(
        'Error code: 400 - {"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API."}}',
        response=_fake_httpx_response(400),
        body=None,
    )
    c_credit = classify_provider_error(anthropic_credit)
    assert c_credit.billing_exhausted is True
    assert c_credit.overload is False
    assert c_credit.failover_eligible is True
    assert task_runtime_error_message(anthropic_credit) == PROVIDER_BILLING_EXHAUSTED_USER_MESSAGE

    openai_quota = openai.RateLimitError(
        'Error code: 429 - {"error":{"message":"You exceeded your current quota, please check your plan and billing details.","code":"insufficient_quota"}}',
        response=_fake_httpx_response(429),
        body=None,
    )
    c_quota = classify_provider_error(openai_quota)
    assert c_quota.billing_exhausted is True
    assert c_quota.overload is False
    assert c_quota.failover_eligible is True
    assert task_runtime_error_message(openai_quota) == PROVIDER_BILLING_EXHAUSTED_USER_MESSAGE

    filtered = ModelReplyUnfinished("content_filtered")
    c_filtered = classify_provider_error(filtered)
    assert c_filtered.content_filtered is True
    assert c_filtered.failover_eligible is True
    assert c_filtered.overload is False
    assert "safety filter stopped the reply" in task_runtime_error_message(filtered)

    output_limit = ModelReplyUnfinished("max_tokens")
    c_limit = classify_provider_error(output_limit)
    assert c_limit.content_filtered is False
    assert c_limit.failover_eligible is False


@pytest.mark.asyncio
async def test_openai_reasoning_responses_model_reports_content_filter_and_refusal(monkeypatch) -> None:
    async def _collect_events(events: list[SimpleNamespace]) -> list[dict]:
        class _FakeStream:
            def __aiter__(self):
                self._iter = iter(events)
                return self

            async def __anext__(self):
                try:
                    return next(self._iter)
                except StopIteration as exc:
                    raise StopAsyncIteration from exc

        class _FakeClient:
            def __init__(self, **_kwargs):
                self.responses = SimpleNamespace(create=self._create)

            async def _create(self, **_kwargs):
                return _FakeStream()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return False

        monkeypatch.setattr(openai, "AsyncOpenAI", _FakeClient)
        model = OpenAIReasoningResponsesModel(client_args={"api_key": "test"}, model_id="gpt-5")
        return [chunk async for chunk in model.stream([{"role": "user", "content": [{"text": "hi"}]}])]

    incomplete_chunks = await _collect_events(
        [
            SimpleNamespace(type="response.output_text.delta", delta="Partial answer"),
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    usage=None,
                    incomplete_details=SimpleNamespace(reason="content_filter"),
                ),
            ),
        ]
    )
    stop_events = [c["messageStop"] for c in incomplete_chunks if "messageStop" in c]
    assert stop_events == [{"stopReason": "content_filtered"}]

    refusal_chunks = await _collect_events(
        [
            SimpleNamespace(type="response.refusal.delta", delta="I cannot assist with that."),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(usage=None),
            ),
        ]
    )
    refusal_stops = [c["messageStop"] for c in refusal_chunks if "messageStop" in c]
    assert refusal_stops == [{"stopReason": "content_filtered"}]


@pytest.mark.asyncio
async def test_turn_executor_retries_stalled_model_call_once_and_respects_guards() -> None:
    reset_calls = 0

    def _reset():
        nonlocal reset_calls
        reset_calls += 1

    agent = SimpleNamespace(
        id="agent_retry",
        model_provider="openai",
        model_id="gpt-5",
        litellm_api_mode="responses",
        reasoning_summary=None,
        instance_root=None,
        llm_override_path=None,
        inner_loop_context={},
        logger=SimpleNamespace(
            info=lambda *_, **__: None,
            warning=lambda *_, **__: None,
            error=lambda *_, **__: None,
            debug=lambda *_, **__: None,
        ),
        strands_runtime=SimpleNamespace(strands_agent=SimpleNamespace(cancel=None)),
        reset_llm_conversation=_reset,
        refresh_skills_plugins=lambda: None,
    )
    executor = turn_executor_for(agent)

    async def _no_failover(**_kwargs):
        return False

    executor._recover_after_provider_failure = _no_failover  # type: ignore[method-assign]
    executor._take_optional_strands_snapshot = lambda: None  # type: ignore[method-assign]

    def _make_turn(*, tool_calls_started: bool = False) -> _TurnState:
        turn = _TurnState(
            msg_content=SimpleNamespace(task_id="task_1"),
            msg_header=SimpleNamespace(),
            msg_meta=SimpleNamespace(),
        )
        turn.active_task_id = "task_1"
        turn.provider_retry_attempt = 0
        turn.strands_invocation_attempt = 0
        turn.reasoning_summary_repair_attempted = False
        turn.stall_retry_attempted = False
        turn.tool_stop = SimpleNamespace(is_requested=lambda: False)  # type: ignore[assignment]
        turn.tool_call_limit_handler = SimpleNamespace(
            tool_sequence=["tool_1"] if tool_calls_started else [],
            cancel_callback=None,
        )  # type: ignore[assignment]
        return turn

    stall_error = ModelStreamTimeoutError(
        limit=MODEL_STREAM_IDLE_LIMIT,
        limit_seconds=30.0,
        elapsed_seconds=30.1,
        events_received=0,
        model_id="gpt-5",
    )

    # First stall with no tools started retries once inline.
    turn = _make_turn(tool_calls_started=False)
    await executor._recover_invocation(turn, stall_error)
    assert turn.stall_retry_attempted is True
    assert turn.strands_invocation_attempt == 1
    assert reset_calls == 1

    # Second stall on the same turn raises ProviderTimeoutError instead of looping.
    with pytest.raises(ProviderTimeoutError):
        await executor._recover_invocation(turn, stall_error)

    # Dropped mid-stream connection also retries once when no tools started.
    drop_turn = _make_turn(tool_calls_started=False)
    await executor._recover_invocation(
        drop_turn, httpx.RemoteProtocolError("incomplete chunked read")
    )
    assert drop_turn.stall_retry_attempted is True
    assert drop_turn.strands_invocation_attempt == 1

    # A stall after tools started never retries inline.
    tool_turn = _make_turn(tool_calls_started=True)
    with pytest.raises(ProviderTimeoutError):
        await executor._recover_invocation(tool_turn, stall_error)
    assert tool_turn.stall_retry_attempted is False

    # Content-filtered responses do not stall-retry the same model; they propagate cleanly.
    filtered_turn = _make_turn(tool_calls_started=False)
    filtered_error = ModelReplyUnfinished("content_filtered")
    with pytest.raises(ModelReplyUnfinished):
        await executor._recover_invocation(filtered_turn, filtered_error)
    assert filtered_turn.stall_retry_attempted is False


@pytest.mark.asyncio
async def test_invoke_model_treats_content_filtered_stop_reason_as_failover_eligible(monkeypatch) -> None:
    calls = 0

    async def _fake_invoke_with_tool_stop(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(stop_reason="content_filtered", message={"content": [{"text": "partial"}]})
        return SimpleNamespace(stop_reason="end_turn", message={"content": [{"text": "done"}]})

    monkeypatch.setattr("custom_agents.sdk.strands.turn.invoke_with_tool_stop", _fake_invoke_with_tool_stop)

    failover_errors: list[BaseException] = []

    agent = SimpleNamespace(
        id="agent_filter",
        name="AgentFilter",
        team_id="team_1",
        named_agent_type="ResearchAgent",
        is_team_lead=False,
        model_provider="openai",
        model_id="gpt-5",
        litellm_api_mode="responses",
        reasoning_effort=None,
        reasoning_summary=None,
        instance_root=None,
        llm_override_path=None,
        inner_loop_context={},
        otel_enabled=False,
        otel_enable_traces=False,
        logger=SimpleNamespace(
            info=lambda *_, **__: None,
            warning=lambda *_, **__: None,
            error=lambda *_, **__: None,
            debug=lambda *_, **__: None,
        ),
        strands_runtime=SimpleNamespace(strands_agent=SimpleNamespace(cancel=None)),
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
    )
    executor = turn_executor_for(agent)

    async def _failover_once(*, error: BaseException, **_kwargs) -> bool:
        failover_errors.append(error)
        return len(failover_errors) == 1

    executor._recover_after_provider_failure = _failover_once  # type: ignore[method-assign]
    executor._take_optional_strands_snapshot = lambda: None  # type: ignore[method-assign]
    executor._direct_images_for_attempt = lambda _turn: _async_pair()  # type: ignore[method-assign]
    executor._write_strands_prompt_input_debug_dump = lambda **_kwargs: None  # type: ignore[method-assign]
    executor._emit_turn_telemetry = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    executor._reinvoke_for_late_guidance = lambda _turn: _async_false()  # type: ignore[method-assign]
    executor.effects = SimpleNamespace(
        wait_for_steering_hold_before_commit=lambda *_args, **_kwargs: _async_none(),
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
    )  # type: ignore[assignment]

    turn = _TurnState(
        msg_content=SimpleNamespace(task_id="task_filter"),
        msg_header=SimpleNamespace(),
        msg_meta=SimpleNamespace(conversation_id="conv_1"),
    )
    turn.active_task_id = "task_filter"
    turn.prompt_content = turn.msg_content
    turn.full_prompt = "hello"
    turn.assembly = SimpleNamespace(prompt="hello", stable_prompt="", dynamic_prompt="", current_user_block="")  # type: ignore[assignment]
    turn.context_request = SimpleNamespace()  # type: ignore[assignment]
    turn.span_attributes = {}
    turn.invoke_kwargs = {"invocation_state": {}}
    turn.callback_handler = lambda *_, **__: None
    turn.tool_stop = SimpleNamespace(
        agent_id="agent_filter",
        task_id="task_filter",
        is_requested=lambda: False,
    )  # type: ignore[assignment]
    turn.tool_call_limit_handler = SimpleNamespace(tool_sequence=[], cancel_callback=None)  # type: ignore[assignment]

    await executor._invoke_model(turn)
    assert calls == 2
    assert len(failover_errors) == 1
    assert isinstance(failover_errors[0], ModelReplyUnfinished)
    assert failover_errors[0].stop_reason == "content_filtered"
    assert turn.result.stop_reason == "end_turn"


async def _async_pair():
    return ([], [])


async def _async_false():
    return False


async def _async_none():
    return None
