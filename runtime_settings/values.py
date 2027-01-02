"""Values configuration and contracts."""

from __future__ import annotations
import copy
import math
import re
from typing import Any, Optional, Dict
from default_values import AUTHORIZATION_DEFAULTS

_STRICT_INT_RE = re.compile(r"^[+-]?[0-9]+$")


def _normalize_finite_float(
    value: Any,
    *,
    field_name: str,
    gt: Optional[float] = None,
    ge: Optional[float] = None,
    le: Optional[float] = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be a finite number.")
    if gt is not None and parsed <= gt:
        raise ValueError(f"{field_name} must be a finite number greater than {gt:g}.")
    if ge is not None and parsed < ge:
        raise ValueError(f"{field_name} must be a finite number at least {ge:g}.")
    if le is not None and parsed > le:
        raise ValueError(f"{field_name} must be a finite number at most {le:g}.")
    return parsed


def _normalize_positive_float(value: Any, *, field_name: str) -> float:
    return _normalize_finite_float(value, field_name=field_name, gt=0)


def _parse_strict_int(value: Any, *, field_name: str) -> int:
    """Parse an exact integer (int or ASCII integer string), rejecting bools and floats."""

    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer.")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if _STRICT_INT_RE.fullmatch(stripped):
            return int(stripped)
    raise ValueError(f"{field_name} must be an integer.")


# The largest value NATS takes for a stream's byte limit or message counts (signed 64-bit).
MAX_INT64 = 2**63 - 1


def whole_number(value: Any, *, name: str, least: Optional[int] = None, most: Optional[int] = None) -> int:
    """A setting's whole number, optionally from ``least`` to ``most``; every refusal names the setting.

    Accepts an int or a string of ASCII digits (environment-style YAML values). Refuses
    true/false and fractions, which pydantic's int coercion would accept or round, and
    other digit characters such as ``²``, which ``str.isdigit`` passes but ``int`` cannot read.
    """

    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        value = int(value.strip())
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number.")
    if (least is not None and value < least) or (most is not None and value > most):
        if least is not None and most is not None:
            bound = f"from {least} to {most}"
        else:
            bound = f"at least {least}" if least is not None else f"at most {most}"
        raise ValueError(f"{name} must be {bound}, not {value}.")
    return value


def _normalize_positive_int(
    value: Any,
    *,
    field_name: str,
    min_value: int = 1,
    max_value: Optional[int] = None,
) -> int:
    parsed = _parse_strict_int(value, field_name=field_name)
    if parsed < min_value:
        if min_value == 1:
            raise ValueError(f"{field_name} must be greater than 0.")
        raise ValueError(f"{field_name} must be at least {min_value}.")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{field_name} must be at most {max_value}.")
    return parsed


DEFAULT_AUTHORIZATION_CONFIG = {
    "enabled": AUTHORIZATION_DEFAULTS.enabled.value,
    "cedar_binary_path": AUTHORIZATION_DEFAULTS.cedar_binary_path.value,
    "starter_profile": AUTHORIZATION_DEFAULTS.starter_profile.value,
    "presentation": copy.deepcopy(AUTHORIZATION_DEFAULTS.presentation.value),
}


def parse_bool_env_value(name: str, value: str) -> bool:
    """Parse a boolean environment value using the gateway's accepted spelling set."""
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment value for {name}: {value!r}")


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge dictionaries without mutating the inputs."""
    merged = dict(base)
    for key, value in (override or {}).items():
        if value is None and isinstance(merged.get(key), dict):
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _mapping_or_empty(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
