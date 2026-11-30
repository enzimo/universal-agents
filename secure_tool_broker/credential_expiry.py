"""Shared temporary-credential expiry parsing, validation, and form helpers.

This module is pure and has no storage or HTTP dependencies so both the secure
credential collection form, broker storage/read paths, team transfer, and
future agent-captured temporary credentials share one exact rule set.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from secure_tool_broker.credential_diagnostics import (
    ACCOUNT_LINK_CREDENTIAL_EXPIRED,
    CREDENTIAL_EXPIRED,
)

# Both the secure form and agent file capture require a chosen deletion time to
# be at least 5 minutes in the future. Lower-level storage paths (transfer
# import, live tests) only require a timestamp strictly in the future so short
# TTLs remain possible.
MIN_EXPIRY_LEAD_SECONDS = 300

CUSTOM_EXPIRY_OPTION = "custom"

# Presets shown on the secure credential form. Month/quarter use fixed 30/90-day
# durations so preset behaviour is deterministic across calendar boundaries.
EXPIRY_PRESET_SECONDS: dict[str, int] = {
    "15m": 15 * 60,
    "1h": 60 * 60,
    "1d": 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
    "30d": 30 * 24 * 60 * 60,
    "90d": 90 * 24 * 60 * 60,
}

# Owner decision (2026-11-26): agent-captured temporary credentials always
# expire, at least 5 minutes and at most 90 days (3 months) ahead. Kept
# independent of the form's preset table so changing form presets never alters
# the capture limit.
MAX_CAPTURE_EXPIRY_SECONDS = 90 * 24 * 60 * 60

EXPIRY_PRESET_OPTIONS: tuple[tuple[str, str], ...] = (
    ("15m", "In 15 minutes"),
    ("1h", "In 1 hour"),
    ("1d", "In 1 day"),
    ("7d", "In 7 days"),
    ("30d", "In 1 month"),
    ("90d", "In 3 months"),
    (CUSTOM_EXPIRY_OPTION, "Choose a date and time"),
)

CREDENTIAL_EXPIRY_UNSUPPORTED_SOURCE = "credential_expiry_unsupported_source"
CREDENTIAL_EXPIRY_FORM_ONLY = "credential_expiry_form_only"
CREDENTIAL_REPLACEMENT_FORM_ONLY = "credential_replacement_form_only"
# Agent saves never name a stored record themselves: no Sealbox record name
# (item_id / sealbox_key), no Sealbox source in register_existing_source (the
# broker writes every Sealbox record itself), no Bitwarden item_name in
# credential.collect, and no password-manager item another key references.
CREDENTIAL_RECORD_NAME_NOT_ALLOWED = "credential_record_name_not_allowed"
# Agent credential.collect over an agent file capture: only credential.capture_file
# (or the person's form) replaces a captured value, so the row stays a capture.
CREDENTIAL_CAPTURED_KEY_CAPTURE_ONLY = "credential_captured_key_capture_only"
# Rotating a username-and-password Sealbox record needs the username in the request.
CREDENTIAL_ROTATION_USERNAME_REQUIRED = "credential_rotation_username_required"
# Agent credential.collect / register_existing_source refused because an active AccountLinkV1 uses the key.
CREDENTIAL_LINKED_KEY_FORM_ONLY = "credential_linked_key_form_only"
# Broker access store unavailable when verifying active account links for an agent credential save.
CREDENTIAL_LINKS_CHECK_UNAVAILABLE = "credential_links_check_unavailable"
CREDENTIAL_EXPIRY_SHARED_RECORD = "credential_expiry_shared_record"
CREDENTIAL_EXPIRY_REQUIRED = "credential_expiry_required"
CREDENTIAL_DROPPED_CLEANUP_PENDING = "credential_dropped_cleanup_pending"
CREDENTIAL_EXPIRY_TOO_SOON = "credential_expiry_too_soon"
CREDENTIAL_EXPIRY_TOO_FAR = "credential_expiry_too_far"
CREDENTIAL_EXPIRY_INVALID = "credential_expiry_invalid"

# IANA offsets span UTC-12 to UTC+14; allow +-14h (840 minutes).
_MAX_UTC_OFFSET_MINUTES = 14 * 60


class CredentialExpiryError(ValueError):
    """Raised when a temporary credential expiry timestamp or form input is invalid."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _utc_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Reference clock 'now' must be timezone-aware.")
    return now.astimezone(timezone.utc)


def parse_utc_timestamp(value: datetime | str) -> datetime:
    """Parse a timezone-aware datetime or ISO-8601 string and normalize it to UTC."""

    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise CredentialExpiryError(
                CREDENTIAL_EXPIRY_INVALID,
                "Expiry timestamp must include a time zone.",
            )
        try:
            return value.astimezone(timezone.utc)
        except OverflowError as exc:
            raise CredentialExpiryError(
                CREDENTIAL_EXPIRY_INVALID,
                "Enter a valid deletion date and time.",
            ) from exc
    if not isinstance(value, str):
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Expiry timestamp must be an ISO-8601 UTC string or timezone-aware datetime.",
        )
    text = value.strip()
    if not text:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Expiry timestamp cannot be empty.",
        )
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Expiry timestamp is not a valid ISO-8601 date and time.",
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Expiry timestamp must include a time zone offset or 'Z'.",
        )
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError as exc:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Enter a valid deletion date and time.",
        ) from exc


def format_utc_timestamp(value: datetime | str) -> str:
    """Format a timezone-aware timestamp as whole-second UTC ISO-8601 ending in Z.

    Cutting sub-second microseconds down to the whole second keeps stored
    timestamps aligned with Sealbox's whole-second TTLs so the catalog expiry
    never lies after the Sealbox expiry.
    """

    parsed = parse_utc_timestamp(value).replace(microsecond=0)
    return parsed.isoformat().replace("+00:00", "Z")


def is_expired(expires_at: datetime | str | None, *, now: datetime | None = None) -> bool:
    """Return True once ``now`` has reached or passed ``expires_at``."""

    if expires_at is None:
        return False
    parsed = parse_utc_timestamp(expires_at)
    return _utc_now(now) >= parsed


def remaining_ttl_seconds(
    expires_at: datetime | str,
    *,
    now: datetime | None = None,
) -> int:
    """Whole seconds remaining until ``expires_at`` (0 when expired, else ceil >= 1).

    Rounding up guarantees Sealbox never expires a secret before the catalog's
    authoritative ``expires_at`` timestamp.
    """

    parsed = parse_utc_timestamp(expires_at)
    delta = (parsed - _utc_now(now)).total_seconds()
    if delta <= 0:
        return 0
    return max(1, math.ceil(delta))


def validate_storage_expiry(
    expires_at: datetime | str,
    *,
    now: datetime | None = None,
) -> datetime:
    """Validate an expiry timestamp for broker storage (strictly in the future, whole seconds)."""

    parsed = parse_utc_timestamp(expires_at).replace(microsecond=0)
    current = _utc_now(now)
    if parsed <= current:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_TOO_SOON,
            "Expiry time must be in the future.",
        )
    return parsed


def validate_form_expiry(
    expires_at: datetime | str,
    *,
    now: datetime | None = None,
    min_lead_seconds: int = MIN_EXPIRY_LEAD_SECONDS,
) -> datetime:
    """Validate an expiry timestamp chosen on the secure form (>= 5 minutes from now, whole seconds)."""

    parsed = parse_utc_timestamp(expires_at).replace(microsecond=0)
    current = _utc_now(now)
    remaining = (parsed - current).total_seconds()
    if remaining <= 0:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_TOO_SOON,
            "Choose an expiry time in the future (at least 5 minutes from now).",
        )
    if remaining < min_lead_seconds:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_TOO_SOON,
            "Expiry time must be at least 5 minutes from now.",
        )
    return parsed


def capture_expiry_window(*, now: datetime | None = None) -> tuple[str, str, str]:
    """Return ``(broker_now_utc, earliest_expires_at, latest_expires_at)`` as whole-second UTC strings.

    ``earliest_expires_at`` rounds up across any sub-second fraction on ``now``
    so passing ``earliest_expires_at`` back into ``validate_capture_expiry`` at
    that exact instant is always accepted; ``latest_expires_at`` rounds down so
    it is likewise always accepted.
    """

    current = _utc_now(now)
    floor_now = current.replace(microsecond=0)
    ceil_now = floor_now + timedelta(seconds=1) if current.microsecond else floor_now
    broker_now = format_utc_timestamp(floor_now)
    earliest = format_utc_timestamp(ceil_now + timedelta(seconds=MIN_EXPIRY_LEAD_SECONDS))
    latest = format_utc_timestamp(floor_now + timedelta(seconds=MAX_CAPTURE_EXPIRY_SECONDS))
    return broker_now, earliest, latest


def validate_capture_expiry(
    expires_at: datetime | str | None,
    *,
    now: datetime | None = None,
) -> datetime:
    """Validate a required expiry timestamp for agent file capture (5 minutes to 90 days, whole-second UTC)."""

    current = _utc_now(now)
    broker_now, earliest, latest = capture_expiry_window(now=current)
    window_note = (
        f"Broker UTC time is {broker_now}; accepted expires_at range at this instant is "
        f"{earliest} to {latest} (the earliest time moves with the clock, so pick a time "
        "several minutes ahead)."
    )
    if expires_at is None or (isinstance(expires_at, str) and not expires_at.strip()):
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_REQUIRED,
            "An expiry timestamp (expires_at) is required for captured credentials "
            f"(5 minutes to 90 days from now). {window_note}",
        )
    try:
        parsed = validate_form_expiry(expires_at, now=current, min_lead_seconds=MIN_EXPIRY_LEAD_SECONDS)
    except CredentialExpiryError as exc:
        if exc.code == CREDENTIAL_EXPIRY_TOO_SOON:
            raise CredentialExpiryError(CREDENTIAL_EXPIRY_TOO_SOON, f"{exc.message} {window_note}") from exc
        raise
    remaining = (parsed - current).total_seconds()
    if remaining > MAX_CAPTURE_EXPIRY_SECONDS:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_TOO_FAR,
            f"Captured credentials can expire at most 90 days (3 months) from now. {window_note}",
        )
    return parsed


def _parse_local_datetime(value: str | None) -> datetime:
    text = str(value or "").strip()
    if not text:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Choose a deletion date and time.",
        )
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Enter a valid deletion date and time.",
        ) from exc
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc)
    return parsed


def _parse_js_offset_minutes_behind_utc(raw: str | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Browser time zone offset is invalid.",
        )
    if isinstance(raw, int):
        minutes = raw
    else:
        text = str(raw).strip()
        if not text:
            return None
        try:
            minutes = int(text)
        except ValueError as exc:
            raise CredentialExpiryError(
                CREDENTIAL_EXPIRY_INVALID,
                "Browser time zone offset is invalid.",
            ) from exc
    if abs(minutes) > _MAX_UTC_OFFSET_MINUTES:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Browser time zone offset is out of range.",
        )
    return minutes


def resolve_form_expiry(
    *,
    enabled: bool,
    when: str | None,
    custom_local: str | None = None,
    tz_offset_minutes_behind_utc: str | int | None = None,
    timezone_name: str | None = None,
    now: datetime | None = None,
) -> datetime | None:
    """Resolve the secure form's expiry controls into a validated UTC datetime (or None).

    Presets are computed server-side at submission. Custom local date-time
    values are converted using ``tz_offset_minutes_behind_utc`` (JavaScript's
    ``Date.prototype.getTimezoneOffset()`` computed for the *selected* local
    date-time, where positive values are west of UTC so ``UTC = local + offset``)
    when provided; otherwise ``timezone_name`` via ``ZoneInfo`` is used. If
    neither a usable offset nor a usable IANA time zone arrives, the submission
    is refused rather than silently assuming UTC.
    """

    if not enabled:
        return None
    current = _utc_now(now)
    choice = str(when or "").strip()
    if choice in EXPIRY_PRESET_SECONDS:
        candidate = current + timedelta(seconds=EXPIRY_PRESET_SECONDS[choice])
        return validate_form_expiry(candidate, now=current)
    if choice != CUSTOM_EXPIRY_OPTION:
        raise CredentialExpiryError(
            CREDENTIAL_EXPIRY_INVALID,
            "Choose when this credential should be deleted.",
        )

    local_dt = _parse_local_datetime(custom_local)
    if local_dt.tzinfo is not None:
        return validate_form_expiry(local_dt, now=current)

    offset_minutes = _parse_js_offset_minutes_behind_utc(tz_offset_minutes_behind_utc)
    if offset_minutes is not None:
        # JS getTimezoneOffset() is (UTC - local) in minutes: e.g. UTC-5 -> +300,
        # UTC+2 -> -120. Adding offset_minutes to wall-clock local time yields UTC.
        try:
            utc_dt = (local_dt + timedelta(minutes=offset_minutes)).replace(tzinfo=timezone.utc)
        except OverflowError as exc:
            raise CredentialExpiryError(
                CREDENTIAL_EXPIRY_INVALID,
                "Enter a valid deletion date and time.",
            ) from exc
        return validate_form_expiry(utc_dt, now=current)

    zone_name = str(timezone_name or "").strip()
    if zone_name:
        try:
            tz = ZoneInfo(zone_name)
        except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
            raise CredentialExpiryError(
                CREDENTIAL_EXPIRY_INVALID,
                "Could not recognize your browser's time zone. Choose a preset duration or try again.",
            ) from exc
        try:
            utc_dt = local_dt.replace(tzinfo=tz).astimezone(timezone.utc)
        except OverflowError as exc:
            raise CredentialExpiryError(
                CREDENTIAL_EXPIRY_INVALID,
                "Enter a valid deletion date and time.",
            ) from exc
        return validate_form_expiry(utc_dt, now=current)

    raise CredentialExpiryError(
        CREDENTIAL_EXPIRY_INVALID,
        "Could not determine your browser's time zone to convert the chosen date and time. "
        "Choose a preset duration instead.",
    )


def format_expiry_label(expires_at: datetime | str) -> str:
    """Short human-readable UTC timestamp for account-link pickers and labels."""

    parsed = parse_utc_timestamp(expires_at)
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


__all__ = [
    "ACCOUNT_LINK_CREDENTIAL_EXPIRED",
    "CREDENTIAL_CAPTURED_KEY_CAPTURE_ONLY",
    "CREDENTIAL_DROPPED_CLEANUP_PENDING",
    "CREDENTIAL_EXPIRED",
    "CREDENTIAL_EXPIRY_FORM_ONLY",
    "CREDENTIAL_EXPIRY_INVALID",
    "CREDENTIAL_EXPIRY_REQUIRED",
    "CREDENTIAL_EXPIRY_SHARED_RECORD",
    "CREDENTIAL_EXPIRY_TOO_FAR",
    "CREDENTIAL_EXPIRY_TOO_SOON",
    "CREDENTIAL_EXPIRY_UNSUPPORTED_SOURCE",
    "CREDENTIAL_LINKED_KEY_FORM_ONLY",
    "CREDENTIAL_LINKS_CHECK_UNAVAILABLE",
    "CREDENTIAL_RECORD_NAME_NOT_ALLOWED",
    "CREDENTIAL_REPLACEMENT_FORM_ONLY",
    "CREDENTIAL_ROTATION_USERNAME_REQUIRED",
    "CUSTOM_EXPIRY_OPTION",
    "CredentialExpiryError",
    "EXPIRY_PRESET_OPTIONS",
    "EXPIRY_PRESET_SECONDS",
    "MAX_CAPTURE_EXPIRY_SECONDS",
    "MIN_EXPIRY_LEAD_SECONDS",
    "capture_expiry_window",
    "format_expiry_label",
    "format_utc_timestamp",
    "is_expired",
    "parse_utc_timestamp",
    "remaining_ttl_seconds",
    "resolve_form_expiry",
    "validate_capture_expiry",
    "validate_form_expiry",
    "validate_storage_expiry",
]
