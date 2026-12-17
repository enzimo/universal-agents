from tests.llm_turn_fixtures import turn_executor_for
from io import BytesIO
from urllib.error import HTTPError

import httpx
import openai
import pytest
from strands.types.exceptions import EventLoopException, ModelThrottledException

from custom_agents.model_keys import HttpModelKeyBroker, ModelKeys, ModelKeyUnavailableError
from ua_kernel.provider_errors import is_provider_timeout_error
from custom_agents.turn_failure_runtime import task_runtime_error_message
from model_providers.endpoints import openai_compatible_endpoint


from custom_agents import model_failover_runtime
from ua_kernel.provider_errors import (
    is_provider_connectivity_error,
    is_provider_failover_eligible_error,
    is_provider_overload_error,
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

    assert is_provider_connectivity_error(error) is True
    assert is_provider_overload_error(error) is False
    assert turn_executor_for(None)._is_provider_connectivity_error(error) is True
    assert turn_executor_for(None)._is_provider_overload_error(error) is False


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

    assert not is_provider_overload_error(error)
    assert not is_provider_connectivity_error(error)
    assert not is_provider_timeout_error(error)
    assert not is_provider_failover_eligible_error(error)
    assert not model_failover_runtime.is_failover_eligible_error(object(), error)
    assert task_runtime_error_message(error) == str(local_error)
    assert "credential store" in str(local_error)
    assert "administrator" in str(local_error)
    assert "broker did not answer" not in str(local_error)


def test_classify_provider_error_multi_flag_parity_matrix() -> None:
    """Every independent flag on ProviderErrorClassification matches the single-flag predicates (C02)."""
    from types import SimpleNamespace

    from ua_kernel.provider_errors import (
        MODEL_STREAM_IDLE_LIMIT,
        ModelKeyError,
        ModelStreamTimeoutError,
        ProviderErrorKind,
        classify_provider_error,
        is_model_key_error,
        is_provider_key_rejected_error,
        provider_error_status_code,
    )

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

    # Non-exclusive combinations that MUST keep multiple independent flags True:
    conn_and_timeout = APIConnectionError("connection refused; request timed out")
    c_ct = classify_provider_error(conn_and_timeout)
    assert c_ct.connectivity is True
    assert c_ct.timeout is True
    assert c_ct.overload is False  # connectivity suppresses overload
    assert c_ct.failover_eligible is True
    assert c_ct.kind is ProviderErrorKind.CONNECTIVITY

    overload_and_timeout = StatusError("rate limit exceeded; gateway timeout", status_code=504)
    c_ot = classify_provider_error(overload_and_timeout)
    assert c_ot.overload is True
    assert c_ot.timeout is True
    assert c_ot.connectivity is False
    assert c_ot.status_code == 504
    assert c_ot.failover_eligible is True
    assert c_ot.kind is ProviderErrorKind.OVERLOAD

    auth_and_timeout = AuthenticationError("invalid api key; request timed out")
    c_at = classify_provider_error(auth_and_timeout)
    assert c_at.key_rejected is True
    assert c_at.timeout is True
    assert c_at.failover_eligible is True
    assert c_at.kind is ProviderErrorKind.TIMEOUT

    auth_only = StatusError("unauthorized", status_code=401)
    c_401 = classify_provider_error(auth_only)
    assert c_401.key_rejected is True
    assert c_401.status_code == 401
    assert c_401.failover_eligible is False
    assert c_401.kind is ProviderErrorKind.KEY_REJECTED

    # 403 alone is never key_rejected.
    forbidden = StatusError("model forbidden", status_code=403)
    c_403 = classify_provider_error(forbidden)
    assert c_403.key_rejected is False
    assert c_403.status_code == 403
    assert c_403.failover_eligible is False
    assert c_403.kind is ProviderErrorKind.OTHER

    # Failover-only marker (500 / midstream fallback).
    midstream = RuntimeError("MidstreamFallbackError: an error occurred during streaming")
    c_ms = classify_provider_error(midstream)
    assert c_ms.connectivity is False
    assert c_ms.overload is False
    assert c_ms.timeout is False
    assert c_ms.failover_eligible is True
    assert c_ms.kind is ProviderErrorKind.FAILOVER_OTHER

    # ModelStreamTimeoutError via original_exception wrapper.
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
    c_st = classify_provider_error(stream_timeout)
    assert c_st.timeout is True
    assert c_st.failover_eligible is True
    assert c_st.kind is ProviderErrorKind.TIMEOUT

    # ModelKeyError masks every provider flag and status code, even when wrapped in 401+timeout.
    masked = StatusError("invalid api key; connection refused; request timed out", status_code=401)
    masked.__cause__ = ModelKeyError("missing team model key")
    c_mk = classify_provider_error(masked)
    assert c_mk.model_key is True
    assert c_mk.connectivity is False
    assert c_mk.overload is False
    assert c_mk.timeout is False
    assert c_mk.key_rejected is False
    assert c_mk.failover_eligible is False
    assert c_mk.status_code is None
    assert c_mk.kind is ProviderErrorKind.MODEL_KEY

    # Response.status_code extraction and APITimeoutError type marker.
    resp_err = APITimeoutError("slow")
    resp_err.response = SimpleNamespace(status_code=504)  # type: ignore[attr-defined]

    # Cyclic exception chain never loops.
    cyc_a = RuntimeError("status code: 429")
    cyc_b = RuntimeError("inner")
    cyc_a.__cause__ = cyc_b
    cyc_b.__cause__ = cyc_a

    all_cases = (
        conn_and_timeout,
        overload_and_timeout,
        auth_and_timeout,
        auth_only,
        forbidden,
        midstream,
        stream_timeout,
        masked,
        resp_err,
        cyc_a,
        RuntimeError("ordinary failure"),
    )
    for err in all_cases:
        c = classify_provider_error(err)
        assert c.model_key is is_model_key_error(err)
        assert c.connectivity is is_provider_connectivity_error(err)
        assert c.overload is is_provider_overload_error(err)
        assert c.timeout is is_provider_timeout_error(err)
        assert c.key_rejected is is_provider_key_rejected_error(err)
        assert c.failover_eligible is is_provider_failover_eligible_error(err)
        assert c.status_code == provider_error_status_code(err)
