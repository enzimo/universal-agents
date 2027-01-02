"""Network configuration and contracts."""

from __future__ import annotations
import os
from typing import Any, Mapping, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, field_validator
from default_values import INTERACTIVE_APP_DEFAULTS, NETWORK_DEFAULTS
from runtime_settings.common import REMOVED_PUBLIC_URL_ENV_VARS, _render_url_host
from runtime_settings.values import _parse_strict_int


def compose_public_base_url(public_origin: str, public_port: Optional[int]) -> str:
    """Compose a browser-facing base URL from the shared origin and a service port."""
    origin = str(public_origin or "").strip().rstrip("/")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in origin):
        raise ValueError("network.public_origin must not contain whitespace or control characters.")
    parsed = urlparse(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("network.public_origin must be an absolute http(s) origin.")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise ValueError("network.public_origin must not include credentials.")
    try:
        origin_port = parsed.port
    except ValueError as exc:
        raise ValueError("network.public_origin has an invalid port.") from exc
    if origin_port is not None and (origin_port < 1 or origin_port > 65_535):
        raise ValueError("network.public_origin port must be between 1 and 65535.")
    if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            "network.public_origin must not include path, params, query, or fragment."
        )
    if public_port is None:
        return f"{parsed.scheme}://{parsed.netloc.rstrip('/')}"
    parsed_port = _parse_strict_int(public_port, field_name="public_port")
    if parsed_port < 1 or parsed_port > 65_535:
        raise ValueError("public ports must be between 1 and 65535.")
    return f"{parsed.scheme}://{_render_url_host(parsed.hostname)}:{parsed_port}"


def compose_secure_tool_broker_public_base_url(config: Any) -> str:
    """Return the configured browser-facing secure broker base URL."""
    return compose_public_base_url(
        getattr(
            getattr(config, "network", None),
            "public_origin",
            NETWORK_DEFAULTS.public_origin.value,
        ),
        getattr(getattr(config, "security_layer", None), "broker_public_port", None),
    ).rstrip("/")


def rewrite_url_to_public_base(url: str, *, public_base_url: str) -> str:
    """Replace an internal service URL origin with the configured public base."""
    if not url or not public_base_url:
        return url
    parsed = urlparse(url)
    path = parsed.path or ""
    if path and not path.startswith("/"):
        path = f"/{path}"
    suffix = path
    if parsed.query:
        suffix = f"{suffix}?{parsed.query}"
    if parsed.fragment:
        suffix = f"{suffix}#{parsed.fragment}"
    return f"{public_base_url.rstrip('/')}{suffix}"


def reject_removed_public_url_env_vars(env: Optional[Mapping[str, str]] = None) -> None:
    env_mapping = os.environ if env is None else env
    present = sorted(key for key in REMOVED_PUBLIC_URL_ENV_VARS if key in env_mapping)
    if present:
        rendered = ", ".join(present)
        raise ValueError(
            f"Removed environment variable(s) are set: {rendered}. Use NETWORK_PUBLIC_ORIGIN, "
            "INTERNAL_WEBSITE_*, and SECURE_TOOL_BROKER_PUBLIC_PORT instead."
        )


class NetworkSettings(BaseModel):
    public_origin: str = NETWORK_DEFAULTS.public_origin.value

    @field_validator("public_origin", mode="before")
    @classmethod
    def _normalize_public_origin(cls, value: Any) -> str:
        normalized = (
            str(value or NETWORK_DEFAULTS.public_origin.value).strip().rstrip("/")
        )
        compose_public_base_url(normalized, None)
        return normalized


def website_base_url() -> str:
    """The internal website's address people open (workflow pages, generated sites)."""

    raw_port = str(os.getenv("INTERNAL_WEBSITE_PUBLIC_PORT") or "").strip()
    port = (
        _parse_strict_int(raw_port, field_name="INTERNAL_WEBSITE_PUBLIC_PORT")
        if raw_port
        else (
            INTERACTIVE_APP_DEFAULTS.internal_website_public_port.value
            or INTERACTIVE_APP_DEFAULTS.internal_website_bind_port.value
        )
    )
    return (
        os.getenv("INTERNAL_WEBSITE_BASE_URL")
        or compose_public_base_url(
            os.getenv("NETWORK_PUBLIC_ORIGIN") or NETWORK_DEFAULTS.public_origin.value,
            port,
        )
    ).rstrip("/")
