"""Pure provider-error exception types and multi-flag classifier shared across layers (P34).

Every boolean classification flag on ``ProviderErrorClassification`` is evaluated
independently with exact non-exclusive parity (C02) so a failure carrying both
connectivity and timeout markers (or both overload and timeout markers) keeps
both flags set rather than losing information through mutually-exclusive buckets.
``kind`` provides a deterministic summary classification when callers only need
one label.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Optional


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


class ProviderErrorKind(StrEnum):
    """Primary summary bucket derived from ``ProviderErrorClassification`` flags."""

    MODEL_KEY = "model_key"
    CONNECTIVITY = "connectivity"
    OVERLOAD = "overload"
    TIMEOUT = "timeout"
    KEY_REJECTED = "key_rejected"
    FAILOVER_OTHER = "failover_other"
    OTHER = "other"


@dataclass(frozen=True)
class ProviderErrorClassification:
    """Independent non-exclusive provider-error classification flags plus summary ``kind`` (C02)."""

    model_key: bool
    connectivity: bool
    overload: bool
    timeout: bool
    key_rejected: bool
    failover_eligible: bool
    status_code: int | None
    kind: ProviderErrorKind


_OVERLOAD_MARKERS = (
    "engine is currently overloaded",
    "currently overloaded",
    "overloaded. please try again later",
    "provider overloaded",
    "throttling_error",
    "throttl",
    "ratelimiterror",
    "rate limit",
    "too many requests",
    "server is busy",
    "provider is busy",
    "temporarily unavailable",
    "service unavailable",
    "error code: 429",
    "status code: 429",
    "code': '429",
    '"code": "429',
    "error code: 503",
    "status code: 503",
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
    chain: tuple[BaseException, ...],
    *,
    text_markers: tuple[str, ...],
    type_markers: tuple[str, ...] = (),
) -> bool:
    for current in chain:
        error_type = type(current).__name__.lower()
        if error_type in type_markers:
            return True
        text = str(current).lower()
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


def _timeout_from_chain(chain: tuple[BaseException, ...]) -> bool:
    for current in chain:
        if isinstance(current, ModelStreamTimeoutError):
            return True
        status_code = getattr(current, "status_code", None)
        response = getattr(current, "response", None)
        response_status_code = getattr(response, "status_code", None)
        if status_code == 504 or response_status_code == 504:
            return True
    return _matches_chain(
        chain,
        text_markers=_TIMEOUT_TEXT_MARKERS,
        type_markers=_TIMEOUT_TYPE_MARKERS,
    )


def _derive_kind(
    *,
    model_key: bool,
    connectivity: bool,
    overload: bool,
    timeout: bool,
    key_rejected: bool,
    failover_eligible: bool,
) -> ProviderErrorKind:
    if model_key:
        return ProviderErrorKind.MODEL_KEY
    if connectivity:
        return ProviderErrorKind.CONNECTIVITY
    if overload:
        return ProviderErrorKind.OVERLOAD
    if timeout:
        return ProviderErrorKind.TIMEOUT
    if key_rejected:
        return ProviderErrorKind.KEY_REJECTED
    if failover_eligible:
        return ProviderErrorKind.FAILOVER_OTHER
    return ProviderErrorKind.OTHER


def classify_provider_error(error: BaseException) -> ProviderErrorClassification:
    """Classify a provider error chain into independent boolean flags and a summary ``kind`` (C02)."""

    chain = tuple(iter_exception_chain(error))
    model_key = any(isinstance(current, ModelKeyError) for current in chain)
    if model_key:
        return ProviderErrorClassification(
            model_key=True,
            connectivity=False,
            overload=False,
            timeout=False,
            key_rejected=False,
            failover_eligible=False,
            status_code=None,
            kind=ProviderErrorKind.MODEL_KEY,
        )

    status_code = _status_code_from_chain(chain)
    connectivity = _matches_chain(
        chain,
        text_markers=_CONNECTIVITY_TEXT_MARKERS,
        type_markers=_CONNECTIVITY_TYPE_MARKERS,
    )
    overload = (not connectivity) and _matches_chain(chain, text_markers=_OVERLOAD_MARKERS)
    timeout = _timeout_from_chain(chain)
    key_rejected = status_code == 401 or _matches_chain(
        chain,
        text_markers=_KEY_REJECTED_TEXT_MARKERS,
        type_markers=_KEY_REJECTED_TYPE_MARKERS,
    )
    failover_eligible = (
        overload
        or connectivity
        or timeout
        or _matches_chain(chain, text_markers=_FAILOVER_ONLY_MARKERS)
    )
    return ProviderErrorClassification(
        model_key=False,
        connectivity=connectivity,
        overload=overload,
        timeout=timeout,
        key_rejected=key_rejected,
        failover_eligible=failover_eligible,
        status_code=status_code,
        kind=_derive_kind(
            model_key=False,
            connectivity=connectivity,
            overload=overload,
            timeout=timeout,
            key_rejected=key_rejected,
            failover_eligible=failover_eligible,
        ),
    )


def is_model_key_error(error: BaseException) -> bool:
    """Whether this chain contains a local model-key failure, even under an SDK wrapper."""

    return classify_provider_error(error).model_key


def is_provider_connectivity_error(error: BaseException) -> bool:
    """Return whether the failure represents endpoint connection establishment."""

    return classify_provider_error(error).connectivity


def is_provider_overload_error(error: BaseException) -> bool:
    """Return whether the provider explicitly reported overload or throttling."""

    return classify_provider_error(error).overload


def is_provider_timeout_error(error: BaseException) -> bool:
    """Return whether the provider request ended in an explicit timeout."""

    return classify_provider_error(error).timeout


def provider_error_status_code(error: BaseException) -> int | None:
    """The HTTP status a provider answered with, from the first error in the chain that has one."""

    return classify_provider_error(error).status_code


def is_provider_key_rejected_error(error: BaseException) -> bool:
    """Whether the provider refused the key itself (HTTP 401, an authentication error, or its wording)."""

    return classify_provider_error(error).key_rejected


def is_provider_failover_eligible_error(error: BaseException) -> bool:
    """Return whether retrying through another configured model may succeed."""

    return classify_provider_error(error).failover_eligible


__all__ = [
    "MODEL_STREAM_CALL_LIMIT",
    "MODEL_STREAM_IDLE_LIMIT",
    "MODEL_STREAM_READ_LIMIT",
    "PROVIDER_TIMEOUT_USER_MESSAGE",
    "ModelKeyError",
    "ModelStreamTimeoutError",
    "ProviderConnectivityError",
    "ProviderErrorClassification",
    "ProviderErrorKind",
    "ProviderTimeoutError",
    "classify_provider_error",
    "is_model_key_error",
    "is_provider_connectivity_error",
    "is_provider_failover_eligible_error",
    "is_provider_key_rejected_error",
    "is_provider_overload_error",
    "is_provider_timeout_error",
    "iter_exception_chain",
    "provider_error_status_code",
]
