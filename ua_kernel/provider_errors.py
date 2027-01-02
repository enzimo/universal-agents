"""Pure provider-error exception types and single-pass multi-flag classifier (P34, C02, C23).

Every boolean flag on ``ProviderErrorClassification`` is evaluated independently
in one pass over ``iter_exception_chain(error)`` with exact non-exclusive parity
(C02) so failures matching multiple markers (e.g., connectivity + timeout or
overload + timeout) preserve every applicable flag and callers read flags in
their own precedence order.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Optional

from ua_kernel.turn_errors import ModelReplyUnfinished


class ModelKeyError(RuntimeError):
    """A model call could not get or use a key; ``str(error)`` is written for the person."""


class ProviderConnectivityError(RuntimeError):
    """A provider request could not reach its configured endpoint.

    Built by trusted code from configured provider settings without underlying
    exception text, so ``turn_failure_runtime.task_runtime_error_message``
    surfaces it directly to requesters.
    """


PROVIDER_TIMEOUT_USER_MESSAGE = (
    "The model service timed out before completing this request, and no fallback "
    "model was available. Please try again."
)

PROVIDER_BILLING_EXHAUSTED_USER_MESSAGE = (
    "The model provider refused this request because the account's credit or "
    "quota is exhausted. Contact your administrator or switch models."
)


class ProviderTimeoutError(RuntimeError):
    """A provider timeout remained after configured failover was unavailable."""

    def __init__(self) -> None:
        super().__init__(PROVIDER_TIMEOUT_USER_MESSAGE)


MODEL_STREAM_IDLE_LIMIT = "idle"
MODEL_STREAM_CALL_LIMIT = "call"
MODEL_STREAM_READ_LIMIT = "read"
_MODEL_STREAM_TIMEOUT_MESSAGES = {
    MODEL_STREAM_IDLE_LIMIT: (
        "Model stream timed out: the model sent no output within the idle limit."
    ),
    MODEL_STREAM_CALL_LIMIT: (
        "Model stream timed out: the model call ran past its total time limit."
    ),
    MODEL_STREAM_READ_LIMIT: (
        "Model stream timed out: the connection stopped delivering data."
    ),
}


class ModelStreamTimeoutError(TimeoutError):
    """A model call stopped making progress, as decided by the stream watchdog.

    ``custom_agents.model_stream_watchdog`` raises this in three cases, named by
    ``limit``: no model output within the idle limit (``idle``), the whole call
    ran past its limit (``call``), or the provider's HTTP client gave up while
    reading the open stream (``read``). The message carries no numbers on
    purpose: other classifiers match text such as "413", and the limits are
    kept as attributes and in the watchdog's log line instead.
    """

    def __init__(
        self,
        *,
        limit: str,
        limit_seconds: float,
        elapsed_seconds: float,
        events_received: int,
        model_id: str,
    ) -> None:
        self.limit = limit
        self.limit_seconds = limit_seconds
        self.elapsed_seconds = elapsed_seconds
        self.events_received = events_received
        self.model_id = model_id
        super().__init__(_MODEL_STREAM_TIMEOUT_MESSAGES[limit])


@dataclass(frozen=True)
class ProviderErrorClassification:
    """Independent non-exclusive provider-error classification flags (C02, C23)."""

    model_key: bool
    connectivity: bool
    overload: bool
    timeout: bool
    key_rejected: bool
    failover_eligible: bool
    status_code: int | None
    billing_exhausted: bool = False
    connection_dropped: bool = False
    content_filtered: bool = False


_OVERLOAD_TYPE_MARKERS = ("overloadederror",)

_OVERLOAD_MARKERS = (
    "engine is currently overloaded",
    "currently overloaded",
    "overloaded. please try again later",
    "provider overloaded",
    "overloaded_error",
    "throttling_error",
    "throttl",
    "ratelimiterror",
    "rate limit",
    "too many requests",
    "server is busy",
    "provider is busy",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "error code: 429",
    "status code: 429",
    "code': '429",
    '"code": "429',
    "error code: 502",
    "status code: 502",
    "code': '502",
    '"code": "502',
    "error code: 503",
    "status code: 503",
    "error code: 529",
    "status code: 529",
    "code': '529",
    '"code": "529',
)

_OVERLOAD_STATUS_CODES = frozenset({429, 502, 503, 529})

_BILLING_EXHAUSTED_TEXT_MARKERS = (
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance is too low",
    "billing hard limit",
    "billing_not_active",
    "account is out of credits",
    "out of credits",
    "payment required",
    "error code: 402",
    "status code: 402",
    "code': '402",
    '"code": "402',
)

_CONNECTION_DROP_TYPE_MARKERS = (
    "remoteprotocolerror",
    "readerror",
    "incompleteread",
    "connectionreseterror",
)

_CONNECTION_DROP_TEXT_MARKERS = (
    "incomplete chunked read",
    "peer closed connection",
    "connection reset by peer",
    "server disconnected",
)

_CONNECTIVITY_TYPE_MARKERS = (
    "apiconnectionerror",
    "clientconnectorerror",
    "connectionrefusederror",
    "connecterror",
    "gaierror",
)

_CONNECTIVITY_TEXT_MARKERS = (
    "connection refused",
    "connect call failed",
    "cannot connect to host",
    "failed to establish a new connection",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname",
    "getaddrinfo failed",
    "network is unreachable",
    "no route to host",
    "certificate verify failed",
    "litellm_proxyexception - connection error",
)

_TIMEOUT_TYPE_MARKERS = ("apitimeouterror",)

_TIMEOUT_TEXT_MARKERS = (
    "gateway timeout",
    "request timed out",
    "timed out",
    "request timeout",
    "timeout error",
    "error code: 504",
    "status code: 504",
    "code': '504",
    '"code": "504',
)

_FAILOVER_ONLY_MARKERS = (
    "midstreamfallbackerror",
    "an error occurred during streaming",
    "error code: 500",
    "status code: 500",
    "code': '500",
    '"code": "500',
)

_KEY_REJECTED_TYPE_MARKERS = ("authenticationerror",)
_KEY_REJECTED_TEXT_MARKERS = (
    "invalid api key",
    "incorrect api key",
    "invalid_api_key",
    "api key not valid",
    "api_key_invalid",
    "invalid x-api-key",
)


def iter_exception_chain(error: BaseException) -> Iterator[BaseException]:
    """Yield an exception and its explicit/implicit causes without looping."""

    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        # Strands also retains the original error on wrappers constructed
        # outside an except block, where Python sets neither cause nor context.
        wrapped = current.__cause__ or current.__context__ or getattr(current, "original_exception", None)
        current = wrapped if isinstance(wrapped, BaseException) else None


def _matches_chain(
    entries: tuple[tuple[str, str], ...],
    *,
    text_markers: tuple[str, ...],
    type_markers: tuple[str, ...] = (),
) -> bool:
    for error_type, text in entries:
        if error_type in type_markers:
            return True
        if any(marker in text for marker in text_markers):
            return True
    return False


def _status_code_from_chain(chain: tuple[BaseException, ...]) -> int | None:
    for current in chain:
        for candidate in (
            getattr(current, "status_code", None),
            getattr(getattr(current, "response", None), "status_code", None),
        ):
            if isinstance(candidate, int):
                return candidate
    return None


def _timeout_from_chain(
    chain: tuple[BaseException, ...],
    entries: tuple[tuple[str, str], ...],
) -> bool:
    for current in chain:
        if isinstance(current, ModelStreamTimeoutError):
            return True
        status_code = getattr(current, "status_code", None)
        response = getattr(current, "response", None)
        response_status_code = getattr(response, "status_code", None)
        if status_code == 504 or response_status_code == 504:
            return True
    return _matches_chain(
        entries,
        text_markers=_TIMEOUT_TEXT_MARKERS,
        type_markers=_TIMEOUT_TYPE_MARKERS,
    )


_CONTENT_FILTERED_STOP_REASONS = frozenset(
    {"content_filtered", "guardrail_intervened", "refusal"}
)


def classify_provider_error(error: BaseException) -> ProviderErrorClassification:
    """Classify a provider error chain into independent boolean flags in a single pass (C02, C23)."""

    chain = tuple(iter_exception_chain(error))
    if any(isinstance(current, ModelKeyError) for current in chain):
        return ProviderErrorClassification(
            model_key=True,
            connectivity=False,
            overload=False,
            timeout=False,
            key_rejected=False,
            failover_eligible=False,
            status_code=None,
        )

    unfinished = next(
        (current for current in chain if isinstance(current, ModelReplyUnfinished)),
        None,
    )
    if unfinished is not None:
        # Never scan ModelReplyUnfinished's text for provider-error substrings:
        # cut-off tool names in the message must not match overload/timeout markers.
        is_filtered = unfinished.stop_reason in _CONTENT_FILTERED_STOP_REASONS
        return ProviderErrorClassification(
            model_key=False,
            connectivity=False,
            overload=False,
            timeout=False,
            key_rejected=False,
            failover_eligible=is_filtered,
            status_code=None,
            content_filtered=is_filtered,
        )

    entries = tuple((type(current).__name__.lower(), str(current).lower()) for current in chain)
    status_code = _status_code_from_chain(chain)
    content_filtered = False
    connectivity = _matches_chain(
        entries,
        text_markers=_CONNECTIVITY_TEXT_MARKERS,
        type_markers=_CONNECTIVITY_TYPE_MARKERS,
    )
    billing_exhausted = (not connectivity) and (
        status_code == 402
        or _matches_chain(entries, text_markers=_BILLING_EXHAUSTED_TEXT_MARKERS)
    )
    connection_dropped = (not connectivity) and _matches_chain(
        entries,
        text_markers=_CONNECTION_DROP_TEXT_MARKERS,
        type_markers=_CONNECTION_DROP_TYPE_MARKERS,
    )
    overload = (
        (not connectivity)
        and (not billing_exhausted)
        and (
            status_code in _OVERLOAD_STATUS_CODES
            or _matches_chain(
                entries,
                text_markers=_OVERLOAD_MARKERS,
                type_markers=_OVERLOAD_TYPE_MARKERS,
            )
        )
    )
    timeout = _timeout_from_chain(chain, entries)
    key_rejected = status_code == 401 or _matches_chain(
        entries,
        text_markers=_KEY_REJECTED_TEXT_MARKERS,
        type_markers=_KEY_REJECTED_TYPE_MARKERS,
    )
    failover_eligible = (
        overload
        or connectivity
        or timeout
        or billing_exhausted
        or connection_dropped
        or content_filtered
        or status_code == 500
        or _matches_chain(entries, text_markers=_FAILOVER_ONLY_MARKERS)
    )
    return ProviderErrorClassification(
        model_key=False,
        connectivity=connectivity,
        overload=overload,
        timeout=timeout,
        key_rejected=key_rejected,
        failover_eligible=failover_eligible,
        status_code=status_code,
        billing_exhausted=billing_exhausted,
        connection_dropped=connection_dropped,
        content_filtered=content_filtered,
    )


__all__ = [
    "MODEL_STREAM_CALL_LIMIT",
    "MODEL_STREAM_IDLE_LIMIT",
    "MODEL_STREAM_READ_LIMIT",
    "PROVIDER_BILLING_EXHAUSTED_USER_MESSAGE",
    "PROVIDER_TIMEOUT_USER_MESSAGE",
    "ModelKeyError",
    "ModelStreamTimeoutError",
    "ProviderConnectivityError",
    "ProviderErrorClassification",
    "ProviderTimeoutError",
    "classify_provider_error",
    "iter_exception_chain",
]
