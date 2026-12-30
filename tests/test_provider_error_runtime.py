import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import anthropic
import httpx
import httpx2
import nats.js.errors
import openai
import pytest
from botocore.exceptions import ConnectionClosedError
from google.genai.errors import ServerError
from litellm.exceptions import ContextWindowExceededError
from strands.types.exceptions import (
    ContextWindowOverflowException,
    EventLoopException,
    ModelNetworkException,
    ModelThrottledException,
)

from custom_agents import model_failover_runtime
from custom_agents.model_keys import HttpModelKeyBroker, ModelKeys, ModelKeyUnavailableError
from custom_agents.turn_failure_runtime import task_runtime_error_message
from model_providers.endpoints import openai_compatible_endpoint
from ua_kernel.provider_errors import (
    MODEL_STREAM_IDLE_LIMIT,
    ModelKeyError,
    ModelStreamTimeoutError,
    ProviderErrorClassification,
    classify_provider_error,
)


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


# Provider errors as plain data (type name, message, status, code, cause) with the flags each must
# get, so a check in any language can read the same table.
_PROVIDER_CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "provider_error_cases.json").read_text(encoding="utf-8")
)["cases"]


def _error_from_case(spec: dict[str, Any]) -> BaseException:
    error: Any = type(spec["type"], (Exception,), {})(spec["message"])
    for field in ("status_code", "code"):
        if field in spec:
            setattr(error, field, spec[field])
    if "error_type" in spec:
        error.type = spec["error_type"]
    if "http_code" in spec:  # provider SDK errors that keep the status only here also keep a body
        error.code, error.body = spec["http_code"], None
    if "response_http_status" in spec:  # botocore keeps its response as a dictionary
        error.response = {"ResponseMetadata": {"HTTPStatusCode": spec["response_http_status"]}}
    if "cause" in spec:
        error.__cause__ = _error_from_case(spec["cause"])
    if "context" in spec:
        error.__context__ = _error_from_case(spec["context"])
    return error


def _flags(error: BaseException) -> list[str]:
    classified = vars(classify_provider_error(error))
    return sorted(name for name, value in classified.items() if value is True)


@pytest.mark.parametrize("case", _PROVIDER_CASES, ids=lambda case: f"{case['provider']}: {case['case']}")
def test_provider_error_cases(case) -> None:
    assert _flags(_error_from_case(case["error"])) == case["flags"]


def _caused(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


def test_the_libraries_own_exceptions_are_recognised() -> None:
    """The table names types as text; this fails when a library renames one the classifier relies on."""

    request = httpx2.Request("POST", "https://model.example/v1")
    wait, overflow = ["failover_eligible", "overload"], ["context_overflow"]
    cases = (
        (ModelThrottledException("slow down"), wait),
        (ModelNetworkException("no answer"), ["connectivity", "failover_eligible"]),
        (ContextWindowOverflowException("limit reached"), overflow),
        (EventLoopException(ContextWindowOverflowException("limit reached")), overflow),
        (ContextWindowExceededError("limit reached", model="m", llm_provider="p"), overflow),
        (httpx.RemoteProtocolError("ended"), wait),
        (httpx2.RemoteProtocolError("ended"), wait),
        (httpx2.ReadError(""), wait),
        (_caused(openai.APIConnectionError(request=request), httpx2.ReadError("")), wait),
        (_caused(anthropic.APIConnectionError(request=request), httpx2.ConnectError("")), ["connectivity", "failover_eligible"]),
        (_caused(ModelNetworkException("WriteError"), httpx2.WriteError("")), wait),
        (ConnectionClosedError(endpoint_url="https://model.example"), wait),
        (ServerError(502, {"message": "<html></html>", "status": "X"}), wait),
        (openai.APIError("slow down", request=request, body={"code": "429"}), wait),
        (openai.APIError("x", request=request, body={"type": "insufficient_quota"}), ["failover_eligible", "out_of_credit"]),
        (nats.js.errors.ServiceUnavailableError(code=503, err_code=10008), []),
        (anthropic.APIStatusError("x", response=httpx2.Response(529, request=request), body=None), wait),
    )
    for error, flags in cases:
        assert _flags(error) == flags, repr(error)
