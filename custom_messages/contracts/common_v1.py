"""Shared version 1 contract pieces: the frozen model base, digests, risk and principals.

These are what the capability, MCP, installed-procedure, generated-agent and
execution contracts share. They lived in ``authorization_v1`` until the old
permission system that module described was removed (access Phase 4d); access
itself is now described by ``access_v2``.

- ``ContractModel`` is the base for immutable, strictly validated records.
- ``canonical_contract_json`` and ``contract_sha256`` give the one canonical
  JSON form (sorted keys, no whitespace, ``None`` fields left out) and its
  SHA-256, used for plan, record and descriptor digests.
- ``PermissionRisk`` is the risk a capability or procedure declares.
- ``PrincipalDescriptorV1`` names who a broker request acts for (MCP calls).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, datetime, timezone
from decimal import Decimal, DecimalException
from enum import StrEnum
from typing import Any, Mapping, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing_extensions import TypeAliasType

CALENDAR_DATE_PATTERN = re.compile(
    r"^(19[7-9][0-9]|[2-9][0-9]{3})-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"
)
DECIMAL_STRING_PATTERN = re.compile(
    r"^-?(?:0|[1-9][0-9]{0,15})(?:\.[0-9]{1,8})?$"
)
RECORD_ID_MAX_LENGTH = 128
RECORD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}\Z")
MAX_FINITE_NUMBER = 1e15
MAX_FINITE_NUMBER_DECIMAL = Decimal("1000000000000000")
MAX_DECIMAL_PLACES = 8
_MAX_NUMERIC_TEXT_LENGTH = 64

# JSON a contract attribute may hold. Floats are left out on purpose: their
# text form differs between languages, which would change digests.
ContractJsonValue = TypeAliasType(
    "ContractJsonValue",
    Union[
        None,
        bool,
        int,
        str,
        list["ContractJsonValue"],
        dict[str, "ContractJsonValue"],
    ],
)
_MAX_ATTRIBUTE_DEPTH = 12


class ContractModel(BaseModel):
    """Immutable record that refuses unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class PrincipalType(StrEnum):
    USER = "User"
    AGENT = "Agent"
    SERVICE = "Service"
    SYSTEM = "System"


class PermissionRisk(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def canonical_contract_json(value: BaseModel | Mapping[str, Any]) -> str:
    """The canonical JSON text of a record, as hashed by ``contract_sha256``."""

    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json", exclude_none=True)
    else:
        payload = dict(value)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def contract_sha256(value: BaseModel | Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_contract_json(value).encode("utf-8")).hexdigest()


def validate_calendar_date(
    value: Optional[str], *, field_name: str = "date"
) -> Optional[str]:
    """Validate an optional ISO calendar date (``YYYY-MM-DD``, years 1970-9999)."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO calendar date string (YYYY-MM-DD)")
    text = value.strip()
    if not text:
        return None
    if not CALENDAR_DATE_PATTERN.match(text):
        raise ValueError(
            f"{field_name} must be a valid ISO calendar date (YYYY-MM-DD, years 1970-9999), got {text!r}"
        )
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} is not a real calendar date: {text!r}"
        ) from exc
    if parsed.year < 1970 or parsed.year > 9999:
        raise ValueError(
            f"{field_name} year must be between 1970 and 9999, got {parsed.year}"
        )
    return text


def require_calendar_date(value: Any, *, field_name: str = "date") -> str:
    """Validate a required ISO calendar date (``YYYY-MM-DD``, years 1970-9999)."""

    validated = validate_calendar_date(value, field_name=field_name)
    if validated is None:
        raise ValueError(f"{field_name} is required and must be an ISO calendar date (YYYY-MM-DD)")
    return validated


def validate_date_range(
    start: Optional[str],
    end: Optional[str],
    *,
    start_name: str = "expected_start",
    end_name: str = "expected_end",
) -> None:
    """Require ``start <= end`` when both ISO calendar dates are set."""

    if start is not None and end is not None and start > end:
        raise ValueError(f"{start_name} ({start}) cannot be after {end_name} ({end})")


def validate_record_id(
    value: Any, *, field_name: str = "id"
) -> Optional[str]:
    """Validate an optional Protocol 1 ``record_id`` (1-128 chars, ``[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}``)."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if not text:
        return None
    if not RECORD_ID_PATTERN.match(text):
        raise ValueError(
            f"{field_name} must be a valid record id (1-{RECORD_ID_MAX_LENGTH} characters matching "
            f"[A-Za-z0-9][A-Za-z0-9._:@-]*, no spaces), got {text!r}"
        )
    return text


def require_record_id(value: Any, *, field_name: str = "id") -> str:
    """Validate a required Protocol 1 ``record_id``."""

    validated = validate_record_id(value, field_name=field_name)
    if validated is None:
        raise ValueError(f"{field_name} must not be empty")
    return validated


def _decimal_places(dec: Decimal) -> int:
    """Count exact significant fractional digits without depending on Decimal context limits."""

    tup = dec.as_tuple()
    if not isinstance(tup.exponent, int):
        raise ValueError("non-finite decimal")
    if tup.exponent >= 0 or all(digit == 0 for digit in tup.digits):
        return 0
    trailing_zeros = 0
    for digit in reversed(tup.digits):
        if digit == 0:
            trailing_zeros += 1
        else:
            break
    return max(0, -tup.exponent - trailing_zeros)


def validate_finite_number(
    value: Any, *, field_name: str = "value", allow_none: bool = False
) -> Optional[float]:
    """Validate a finite numeric value representable exactly as a Protocol 1.9 ``decimal_string``.

    Refuses booleans, NaN, infinities, underscores, magnitudes above ``1e15``, and values with
    more than 8 significant decimal places (so stored values match wire ``decimal_string``
    values without silently collapsing tiny numbers like ``3e-9`` to ``0``).
    """

    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a finite number")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, not a boolean")
    if isinstance(value, int):
        dec = Decimal(value)
        if dec.copy_abs() > MAX_FINITE_NUMBER_DECIMAL:
            raise ValueError(
                f"{field_name} must be finite and within +/-{MAX_FINITE_NUMBER:g}, got {value!r}"
            )
        num = float(value)
    elif isinstance(value, float):
        if not math.isfinite(value) or abs(value) > MAX_FINITE_NUMBER:
            raise ValueError(
                f"{field_name} must be finite and within +/-{MAX_FINITE_NUMBER:g}, got {value!r}"
            )
        dec = Decimal(str(value))
        num = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            if allow_none:
                return None
            raise ValueError(f"{field_name} must be a finite number")
        if "_" in text:
            raise ValueError(f"{field_name} must be a finite number without underscores, got {value!r}")
        if len(text) > _MAX_NUMERIC_TEXT_LENGTH:
            raise ValueError(f"{field_name} text is too long to be a valid finite number")
        try:
            dec = Decimal(text)
            is_finite = dec.is_finite()
            too_large = is_finite and dec.copy_abs() > MAX_FINITE_NUMBER_DECIMAL
        except (DecimalException, ArithmeticError) as exc:
            raise ValueError(f"{field_name} must be a finite number, got {value!r}") from exc
        if not is_finite or too_large:
            raise ValueError(
                f"{field_name} must be finite and within +/-{MAX_FINITE_NUMBER:g}, got {value!r}"
            )
        if _decimal_places(dec) > MAX_DECIMAL_PLACES:
            raise ValueError(
                f"{field_name} can have at most {MAX_DECIMAL_PLACES} decimal places, got {value!r}; "
                "round the value or choose a smaller unit"
            )
        try:
            num = float(text)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{field_name} must be a finite number, got {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be a finite number, got {type(value).__name__}")
    if not math.isfinite(num) or abs(num) > MAX_FINITE_NUMBER:
        raise ValueError(
            f"{field_name} must be finite and within +/-{MAX_FINITE_NUMBER:g}, got {value!r}"
        )
    if _decimal_places(dec) > MAX_DECIMAL_PLACES:
        raise ValueError(
            f"{field_name} can have at most {MAX_DECIMAL_PLACES} decimal places, got {value!r}; "
            "round the value or choose a smaller unit"
        )
    # Also ensure the float representation itself does not exceed 8 decimals.
    num_dec = Decimal(str(num))
    if _decimal_places(num_dec) > MAX_DECIMAL_PLACES:
        raise ValueError(
            f"{field_name} can have at most {MAX_DECIMAL_PLACES} decimal places, got {value!r}; "
            "round the value or choose a smaller unit"
        )
    return 0.0 if num == 0.0 else num


def format_decimal_string(value: Any, *, field_name: str = "value") -> str:
    """Format a finite numeric value as a canonical Protocol 1.9 ``decimal_string`` (up to 8 decimals)."""

    num = validate_finite_number(value, field_name=field_name, allow_none=False)
    assert num is not None
    dec = Decimal(str(num))
    text = format(dec, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in {"-0", ""}:
        text = "0"
    if not DECIMAL_STRING_PATTERN.match(text):
        raise ValueError(f"{field_name} formatted value {text!r} does not match decimal_string")
    return text


def _normalize_json_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return deterministic JSON data; floats are refused (see ``ContractJsonValue``)."""

    def normalize(item: Any, *, depth: int) -> Any:
        if depth > _MAX_ATTRIBUTE_DEPTH:
            raise ValueError(f"contract attributes cannot exceed {_MAX_ATTRIBUTE_DEPTH} levels of nesting")
        if item is None or isinstance(item, (str, bool)):
            return item
        if isinstance(item, int):
            if item < -(2**63) or item > 2**63 - 1:
                raise ValueError("contract attribute integers must fit the signed 64-bit range")
            return item
        if isinstance(item, float):
            raise ValueError("contract attributes do not support floating-point values")
        if isinstance(item, Mapping):
            normalized: dict[str, Any] = {}
            for key, nested in item.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("contract attribute object keys must be non-empty strings")
                normalized[key] = normalize(nested, depth=depth + 1)
            return normalized
        if isinstance(item, (list, tuple)):
            return [normalize(nested, depth=depth + 1) for nested in item]
        raise ValueError(f"contract attributes contain unsupported type {type(item).__name__}")

    return normalize(dict(value), depth=0)


class PrincipalDescriptorV1(ContractModel):
    """Who a request acts as, and for which person (``on_behalf_of_user_id``)."""

    principal_type: PrincipalType
    principal_id: str = Field(min_length=1, max_length=240)
    team_id: Optional[str] = Field(default=None, max_length=240)
    named_agent_type: Optional[str] = Field(default=None, max_length=240)
    on_behalf_of_user_id: Optional[str] = Field(default=None, max_length=240)
    roles: tuple[str, ...] = ()
    attributes: dict[str, ContractJsonValue] = Field(default_factory=dict)

    @field_validator("roles")
    @classmethod
    def _normalize_roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted({str(item).strip() for item in value if str(item).strip()}))

    @field_validator("attributes", mode="before")
    @classmethod
    def _normalize_attributes(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _normalize_json_mapping(value)


__all__ = [
    "CALENDAR_DATE_PATTERN",
    "ContractJsonValue",
    "ContractModel",
    "DECIMAL_STRING_PATTERN",
    "MAX_DECIMAL_PLACES",
    "MAX_FINITE_NUMBER",
    "PermissionRisk",
    "PrincipalDescriptorV1",
    "PrincipalType",
    "RECORD_ID_MAX_LENGTH",
    "RECORD_ID_PATTERN",
    "canonical_contract_json",
    "contract_sha256",
    "format_decimal_string",
    "require_calendar_date",
    "require_record_id",
    "utc_now",
    "validate_calendar_date",
    "validate_date_range",
    "validate_finite_number",
    "validate_record_id",
]
