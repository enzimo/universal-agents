"""Universal Agents Strands model retry strategy.

Extends Strands' ``ModelRetryStrategy`` with three operational safeguards:

1. **Random jitter on exponential backoff**: spreads retries across concurrent
   workers so a shared rate-limit window does not trigger lockstep retry waves.
2. **``Retry-After`` / ``retry-after-ms`` header honoring**: respects server
   guidance (millisecond header, numeric seconds, or IMF-fixdate HTTP-date).
   When a valid ``Retry-After`` exceeds ``max_delay``, retries stop immediately
   so cross-provider failover or worker cooldown takes over instead of clamping
   to a short wait and hammering the rate-limited provider.
3. **Immediate abort on exhausted quota**: billing/quota exhaustion errors
   (such as ``insufficient_quota``, ``credit balance is too low``, or
   ``billing_hard_limit_reached``) are never retried even when wrapped in
   ``ModelThrottledException``.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from strands.hooks.events import AfterModelCallEvent
from strands.retry import BackoffContext, BackoffStrategy, ModelRetryStrategy, RetryDecision

from ua_kernel.provider_errors import classify_provider_error, iter_exception_chain

logger = logging.getLogger(__name__)

DEFAULT_JITTER_RATIO = 0.15
_MAX_RETRY_AFTER_JITTER_SECONDS = 0.5
_RETRY_AFTER_JITTER_RATIO = 0.10

_QUOTA_EXHAUSTED_CODES: frozenset[str] = frozenset(
    {
        "insufficient_quota",
        "billing_hard_limit_reached",
        "billing_not_active",
    }
)

# High-signal phrases indicating account credit/billing exhaustion rather than
# a transient per-minute/per-second throttle window.
_QUOTA_EXHAUSTED_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "exceeded your current quota",
    "check your plan and billing",
    "credit balance is too low",
    "insufficient credits",
    "out of credits",
    "billing_hard_limit_reached",
    "billing hard limit",
    "billing_not_active",
    "spending limit reached",
    "monthly spending limit",
    "payment required",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _error_code_from_exception(exc: BaseException) -> str | None:
    raw_code = getattr(exc, "code", None)
    if isinstance(raw_code, str) and raw_code.strip():
        return raw_code.strip().lower()
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        nested = body.get("error")
        if isinstance(nested, Mapping):
            nested_code = nested.get("code")
            if isinstance(nested_code, str) and nested_code.strip():
                return nested_code.strip().lower()
        top_code = body.get("code")
        if isinstance(top_code, str) and top_code.strip():
            return top_code.strip().lower()
    return None


def _status_code_from_exception(exc: BaseException) -> int | None:
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int):
            return candidate
    return None


def is_quota_exhausted_error(exception: BaseException) -> bool:
    """Return whether ``exception`` (or any cause in its chain) indicates exhausted billing/quota."""

    if classify_provider_error(exception).billing_exhausted:
        return True
    for current in iter_exception_chain(exception):
        if _status_code_from_exception(current) == 402:
            return True
        code = _error_code_from_exception(current)
        if code is not None and code in _QUOTA_EXHAUSTED_CODES:
            return True
        text = str(current).lower()
        if any(marker in text for marker in _QUOTA_EXHAUSTED_MARKERS):
            return True
    return False


def _normalize_headers(source: Any) -> dict[str, str]:
    items_fn = getattr(source, "items", None)
    if not callable(items_fn):
        return {}
    normalized: dict[str, str] = {}
    try:
        for key, value in items_fn():
            if key is not None and value is not None:
                normalized[str(key).strip().lower()] = str(value).strip()
    except Exception as header_error:  # pragma: no cover - defensive against unusual header mappings
        logger.debug(
            "Skipping unreadable exception headers of type %s: %s",
            type(source).__name__,
            header_error,
        )
        return {}
    return normalized


def _raw_header_sources(exc: BaseException) -> list[Any]:
    sources: list[Any] = []
    response = getattr(exc, "response", None)
    if response is not None:
        sources.append(getattr(response, "headers", None))
        if isinstance(response, Mapping):
            meta = response.get("ResponseMetadata")
            if isinstance(meta, Mapping):
                sources.append(meta.get("HTTPHeaders"))
    sources.append(getattr(exc, "headers", None))
    sources.append(getattr(exc, "response_headers", None))
    return sources


def _headers_from_exception(exc: BaseException) -> list[dict[str, str]]:
    """Collect normalized lower-case header dicts attached to ``exc``."""

    collected: list[dict[str, str]] = []
    for source in _raw_header_sources(exc):
        normalized = _normalize_headers(source)
        if normalized:
            collected.append(normalized)
    return collected


def _parse_non_negative_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def _parse_retry_after_header(raw: str, *, now_utc: datetime) -> float | None:
    numeric = _parse_non_negative_float(raw)
    if numeric is not None:
        return numeric
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        parsed_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed_dt is None:
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    delta = (parsed_dt.astimezone(timezone.utc) - now_utc.astimezone(timezone.utc)).total_seconds()
    return max(0.0, delta)


def _retry_after_from_headers(
    headers: Mapping[str, str],
    *,
    now_fn: Callable[[], datetime],
) -> float | None:
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        parsed_ms = _parse_non_negative_float(raw_ms)
        if parsed_ms is not None:
            return parsed_ms / 1000.0
    raw_after = headers.get("retry-after")
    if raw_after is not None:
        return _parse_retry_after_header(raw_after, now_utc=now_fn())
    return None


def extract_retry_after_seconds(
    exception: BaseException,
    *,
    now_fn: Callable[[], datetime] = _utc_now,
) -> float | None:
    """Extract a validated ``Retry-After`` wait in seconds from ``exception``'s chain.

    Checks ``retry-after-ms`` before ``retry-after`` (supporting numeric seconds
    and IMF-fixdate HTTP-date values). Returns ``None`` when no valid header is
    present.
    """

    for current in iter_exception_chain(exception):
        for headers in _headers_from_exception(current):
            parsed = _retry_after_from_headers(headers, now_fn=now_fn)
            if parsed is not None:
                return parsed
    return None


class UAModelRetryStrategy(ModelRetryStrategy):
    """Jittered, ``Retry-After``-aware, quota-aborting model retry strategy."""

    def __init__(
        self,
        *,
        max_attempts: int = 6,
        initial_delay: float | None = None,
        max_delay: float | None = None,
        backoff: BackoffStrategy | None = None,
        jitter_ratio: float = DEFAULT_JITTER_RATIO,
        uniform_fn: Callable[[float, float], float] = random.uniform,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not math.isfinite(jitter_ratio) or jitter_ratio < 0.0 or jitter_ratio >= 1.0:
            raise ValueError(f"jitter_ratio must be in [0, 1) (got {jitter_ratio!r})")
        super().__init__(
            max_attempts=max_attempts,
            initial_delay=initial_delay,
            max_delay=max_delay,
            backoff=backoff,
        )
        self._jitter_ratio = float(jitter_ratio)
        self._uniform = uniform_fn
        self._now_fn = now_fn

    def is_retryable(self, exception: Exception) -> bool:
        if is_quota_exhausted_error(exception):
            return False
        return super().is_retryable(exception)

    def _apply_backoff_jitter(self, raw_delay: float) -> float:
        if raw_delay <= 0.0:
            return 0.0
        if self._jitter_ratio <= 0.0:
            return min(self._max_delay, raw_delay)
        low = 1.0 - self._jitter_ratio
        high = 1.0 + self._jitter_ratio
        jittered = raw_delay * self._uniform(low, high)
        return max(0.0, min(self._max_delay, jittered))

    def _apply_retry_after_jitter(self, retry_after: float) -> float:
        if retry_after <= 0.0:
            return 0.0
        extra_cap = min(_MAX_RETRY_AFTER_JITTER_SECONDS, retry_after * _RETRY_AFTER_JITTER_RATIO)
        extra = self._uniform(0.0, extra_cap) if extra_cap > 0.0 else 0.0
        return max(retry_after, min(self._max_delay, retry_after + extra))

    async def compute_retry_decision(self, event: AfterModelCallEvent) -> RetryDecision:
        if event.exception is None:
            return RetryDecision(retry=False)

        if is_quota_exhausted_error(event.exception):
            logger.warning(
                "Aborting same-provider retry because the provider reported exhausted quota or credits. "
                "event=model_retry_aborted_quota_exhausted error_type=%s",
                type(event.exception).__name__,
            )
            return RetryDecision(retry=False)

        if not self.is_retryable(event.exception):
            return RetryDecision(retry=False)

        retry_after = extract_retry_after_seconds(event.exception, now_fn=self._now_fn)
        if retry_after is not None and retry_after > self._max_delay:
            logger.warning(
                "Aborting same-provider retry because Retry-After exceeds max_delay; delegating to "
                "failover or cooldown handling. event=model_retry_aborted_retry_after_exceeds_max_delay "
                "retry_after_seconds=%.3f max_delay_seconds=%.3f error_type=%s",
                retry_after,
                self._max_delay,
                type(event.exception).__name__,
            )
            return RetryDecision(retry=False)

        self._current_attempt += 1
        if self._current_attempt >= self._max_attempts:
            logger.debug(
                "current_attempt=<%d>, max_attempts=<%d> | max retry attempts reached, not retrying",
                self._current_attempt,
                self._max_attempts,
            )
            return RetryDecision(retry=False)

        now = time.monotonic()
        if self._first_failure_at is None:
            self._first_failure_at = now

        if retry_after is not None:
            delay = self._apply_retry_after_jitter(retry_after)
        else:
            raw_delay = self._backoff.next_delay(
                BackoffContext(
                    attempt=self._current_attempt,
                    elapsed=now - self._first_failure_at,
                    last_delay=self._last_delay,
                )
            )
            delay = self._apply_backoff_jitter(raw_delay)

        self._last_delay = delay
        logger.debug(
            "retry_delay_seconds=<%.3f>, retry_after_seconds=<%s>, max_attempts=<%s>, "
            "current_attempt=<%s> | %s encountered | delaying before next retry",
            delay,
            f"{retry_after:.3f}" if retry_after is not None else "none",
            self._max_attempts,
            self._current_attempt,
            type(event.exception).__name__,
        )
        return RetryDecision(retry=True, wait=delay)


__all__ = [
    "DEFAULT_JITTER_RATIO",
    "UAModelRetryStrategy",
    "extract_retry_after_seconds",
    "is_quota_exhausted_error",
]
