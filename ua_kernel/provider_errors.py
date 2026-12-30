"""Pure provider-error exception types and single-pass multi-flag classifier (P34, C02, C23).

Every boolean flag on ``ProviderErrorClassification`` is evaluated independently
in one pass over ``iter_exception_chain(error)`` with exact non-exclusive parity
(C02) so failures matching multiple markers (e.g., connectivity + timeout or
overload + timeout) preserve every applicable flag and callers read flags in
their own precedence order. Four rules decide between flags:

- A ``ModelKeyError`` in the chain is a local key problem, never the provider's.
- A refused connection is ``connectivity``, not ``overload``: waiting does not fix
  an address. A connection that broke after it was made is ``overload``.
- A used-up account is ``out_of_credit``, not ``overload``: waiting adds no credit.
  Only HTTP 402, the provider's code or billing words count, because Gemini words
  its per-minute limit like OpenAI's used-up quota.
- Throttling is decided before ``context_overflow``: Bedrock's rate limit says "too
  many tokens" and some adapters report it as an overflow. The exception is one
  request larger than the limit itself, which only shrinking helps.

``tests/fixtures/provider_error_cases.json`` lists the expected flags per provider.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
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
    purpose: other code matches numbers in error text, and the limits are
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
    """Independent non-exclusive provider-error classification flags (C02, C23).

    ``overload`` means the provider cannot answer now and waiting helps: a rate
    limit, an overload, a gateway error or a dropped connection.
    """

    model_key: bool
    connectivity: bool
    overload: bool
    timeout: bool
    key_rejected: bool
    failover_eligible: bool
    status_code: int | None
    context_overflow: bool = False
    out_of_credit: bool = False


# An HTTP status written out in an error's text, such as "Error code: 429" or "'code': 502".
_STATED_STATUS = re.compile(r"""(?:(?:error|status)[ _]code|code['"])\s*[:=]\s*['"]?(\d{3})\b""")

_OVERLOAD_STATUSES = frozenset({429, 502, 503, 529})
_OVERLOAD_TYPE_MARKERS = ("modelthrottledexception",)
_OVERLOAD_MARKERS = (
    "overloaded",
    "throttl",
    "ratelimiterror",
    "rate limit",
    "rate_limit_e",  # the codes rate_limit_error and rate_limit_exceeded
    "too many requests",
    "please wait before trying again",
    "server is busy",
    "provider is busy",
    "temporarily unavailable",
    "service unavailable",
    "serviceunavailableexception",
)

_DROPPED_TYPE_MARKERS = (
    "clientconnectionreseterror",
    "clientpayloaderror",
    "connectionreseterror",
    "readerror",
    "remoteprotocolerror",
    "serverdisconnectederror",
    "writeerror",
)
_DROPPED_TEXT_MARKERS = (
    "broken pipe",
    "connection broken",
    "connection reset by peer",
    "connection was closed before",
    "incomplete chunked read",
    "peer closed connection",
    "server disconnected",
)

_OUT_OF_CREDIT_STATUS = 402
_OUT_OF_CREDIT_MARKERS = (
    "insufficient_quota",
    "billing_not_active",
    "billing hard limit",
    "credit balance is too low",
    "credit_balance_exhausted",
    "spend_limit_exceeded",
    "specified api usage limits",
    "used all available credits",
    "insufficient credits",
    "insufficient balance",
)

_OVERSIZED_REQUEST_STATUS = 413
_OVERSIZED_REQUEST_MARKERS = ("request too large",)
_OVERFLOW_TYPE_MARKERS = ("contextwindowexceedederror", "contextwindowoverflowexception")
_OVERFLOW_TEXT_MARKERS = (
    "input length",
    "input is too long",
    "context length",
    "context_length_exceeded",
    "context window exceeded",
    "exceeds the context window",
    "maximum context",
    "maximum allowed length",
    "prompt is too long",
    "too many tokens",
)

# SDK wrappers used for refused and dropped connections alike; their cause tells which.
_CONNECTION_TYPE_MARKERS = ("apiconnectionerror", "modelnetworkexception")
_CONNECTION_TEXT_MARKERS = ("litellm_proxyexception - connection error",)

_CONNECTIVITY_TYPE_MARKERS = (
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
)

_TIMEOUT_TYPE_MARKERS = ("apitimeouterror",)

_TIMEOUT_TEXT_MARKERS = (
    "gateway timeout",
    "request timed out",
    "timed out",
    "request timeout",
    "timeout error",
)

_FAILOVER_ONLY_MARKERS = (
    "midstreamfallbackerror",
    "an error occurred during streaming",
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


def iter_exception_chain(error: BaseException, *, explicit_only: bool = False) -> Iterator[BaseException]:
    """Yield an exception and its explicit (and, by default, implicit) causes without looping."""

    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        # Strands also retains the original error on wrappers constructed
        # outside an except block, where Python sets neither cause nor context.
        implicit = None if explicit_only else current.__context__
        wrapped = current.__cause__ or implicit or getattr(current, "original_exception", None)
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


def _carried_statuses(chain: tuple[BaseException, ...]) -> Iterator[int]:
    """HTTP statuses the exceptions carry themselves or on their response (a dictionary in botocore).

    Some provider errors have only a numeric ``code``. NATS errors have one too,
    without the response or body that provider errors keep.
    """

    for current in chain:
        response = getattr(current, "response", None)
        on_response = getattr(response, "status_code", None)
        if isinstance(response, Mapping):
            on_response = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        code = getattr(current, "code", None) if hasattr(current, "response") or hasattr(current, "body") else None
        for candidate in (getattr(current, "status_code", None), on_response, code):
            if isinstance(candidate, int) or (isinstance(candidate, str) and candidate.isdecimal()):
                yield int(candidate)


def _entries_and_statuses(chain: tuple[BaseException, ...]) -> tuple[tuple[tuple[str, str], ...], set[int]]:
    """Each exception's lower-case type name and text, and every HTTP status carried or written out."""

    entries = []
    for current in chain:
        # An SDK may keep the provider's code or type ("insufficient_quota") only as an attribute.
        named = [value for name in ("code", "type") if isinstance(value := getattr(current, name, None), str)]
        entries.append((type(current).__name__.lower(), " ".join([str(current), *named]).lower()))
    stated = {int(status) for _type, text in entries for status in _STATED_STATUS.findall(text)}
    return tuple(entries), stated | set(_carried_statuses(chain))


def _context_overflow(error: BaseException, *, throttled: bool) -> bool:
    """Whether the model refused the input as too large.

    Reads only explicit causes: Strands calls the model again while it handles an
    overflow, so a later, unrelated failure has that overflow as implicit context.
    """

    entries, statuses = _entries_and_statuses(tuple(iter_exception_chain(error, explicit_only=True)))
    if _OVERSIZED_REQUEST_STATUS in statuses or _matches_chain(entries, text_markers=_OVERSIZED_REQUEST_MARKERS):
        return True
    return not throttled and _matches_chain(
        entries, text_markers=_OVERFLOW_TEXT_MARKERS, type_markers=_OVERFLOW_TYPE_MARKERS
    )


def _timeout_from_chain(
    chain: tuple[BaseException, ...],
    entries: tuple[tuple[str, str], ...],
    statuses: set[int],
) -> bool:
    if 504 in statuses or any(isinstance(current, ModelStreamTimeoutError) for current in chain):
        return True
    return _matches_chain(
        entries,
        text_markers=_TIMEOUT_TEXT_MARKERS,
        type_markers=_TIMEOUT_TYPE_MARKERS,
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

    entries, statuses = _entries_and_statuses(chain)
    status_code = next(_carried_statuses(chain), None)
    dropped = _matches_chain(entries, text_markers=_DROPPED_TEXT_MARKERS, type_markers=_DROPPED_TYPE_MARKERS)
    connectivity = _matches_chain(
        entries,
        text_markers=_CONNECTIVITY_TEXT_MARKERS,
        type_markers=_CONNECTIVITY_TYPE_MARKERS,
    ) or (
        not dropped
        and _matches_chain(entries, text_markers=_CONNECTION_TEXT_MARKERS, type_markers=_CONNECTION_TYPE_MARKERS)
    )
    out_of_credit = _OUT_OF_CREDIT_STATUS in statuses or _matches_chain(entries, text_markers=_OUT_OF_CREDIT_MARKERS)
    throttled = (
        dropped
        or not statuses.isdisjoint(_OVERLOAD_STATUSES)
        or _matches_chain(entries, text_markers=_OVERLOAD_MARKERS, type_markers=_OVERLOAD_TYPE_MARKERS)
    )
    overload = throttled and not connectivity and not out_of_credit
    timeout = _timeout_from_chain(chain, entries, statuses)
    key_rejected = status_code == 401 or _matches_chain(
        entries,
        text_markers=_KEY_REJECTED_TEXT_MARKERS,
        type_markers=_KEY_REJECTED_TYPE_MARKERS,
    )
    failover_eligible = (
        throttled
        or connectivity
        or out_of_credit
        or timeout
        or 500 in statuses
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
        context_overflow=_context_overflow(error, throttled=throttled),
        out_of_credit=out_of_credit,
    )


__all__ = [
    "MODEL_STREAM_CALL_LIMIT",
    "MODEL_STREAM_IDLE_LIMIT",
    "MODEL_STREAM_READ_LIMIT",
    "PROVIDER_TIMEOUT_USER_MESSAGE",
    "ModelKeyError",
    "ModelStreamTimeoutError",
    "ProviderConnectivityError",
    "ProviderErrorClassification",
    "ProviderTimeoutError",
    "classify_provider_error",
    "iter_exception_chain",
]
