"""Read-only Web Chat login splash screen for blocked pre-0.10 in-place upgrades.

When Universal Agents 0.11.x is started against a data folder saved by 0.9.x or
earlier (``instance_config.yaml`` schema_version < 17), the launchers refuse to
migrate configuration or open any database. Instead, this minimal read-only HTTP
server listens on the configured Web Chat port and serves the normal login
splash screen with a prominent warning explaining how to run upgrades in order
(``0.9.x -> v0.10.0 -> 0.11.x``). Nothing on disk is modified.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import signal
from typing import Any, Mapping

from aiohttp import web
import yaml

from assistant_gateway.interactive_apps.website_support import (
    ONBOARDING_ASSET_ROOT,
    WEB_CHAT_MODULE_ASSETS,
    _render_operator_ui_shell,
    web_chat_csp,
)
from runtime_hosting.aiohttp import start_aiohttp_site
from runtime_settings.instance_config import InstanceConfigVersionStatus
from runtime_settings.upgrade_policy import (
    MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    build_upgrade_required_warning,
)
from ua_kernel.yaml_loading import load_yaml

LOGGER = logging.getLogger(__name__)

_SPLASH_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/styles.css": ("styles.css", "text/css"),
    "/workflow.css": ("workflow.css", "text/css"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/agent-mark.png": ("agent-mark.png", "image/png"),
    "/appearance.js": ("appearance.js", "application/javascript"),
    "/appearance_customizer.js": ("appearance_customizer.js", "application/javascript"),
    "/metallic_mesh.js": ("metallic_mesh.js", "application/javascript"),
    "/mesh_motion.js": ("mesh_motion.js", "application/javascript"),
    "/glass_mesh.js": ("glass_mesh.js", "application/javascript"),
    "/ui_motion.js": ("ui_motion.js", "application/javascript"),
    "/intro_word.js": ("intro_word.js", "application/javascript"),
    "/panel_motion.js": ("panel_motion.js", "application/javascript"),
    "/chat.js": ("chat.js", "application/javascript"),
    "/chat_delivery.js": ("chat_delivery.js", "application/javascript"),
    "/workspace_browser.js": ("workspace_browser.js", "application/javascript"),
    "/chat_markdown.js": ("chat_markdown.js", "application/javascript"),
    "/operational_ids.js": ("operational_ids.js", "application/javascript"),
    "/credential_controls.js": ("credential_controls.js", "application/javascript"),
    "/action_feedback.js": ("action_feedback.js", "application/javascript"),
    "/task_controls.js": ("task_controls.js", "application/javascript"),
    "/pagination.js": ("pagination.js", "application/javascript"),
    "/config-editor.js": ("config-editor.js", "application/javascript"),
}


def _parse_port(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        port = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def resolve_splash_bind_target(
    config_path: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, int]:
    """Read bind host/port from raw YAML/env without migrating or validating the older config."""

    source_env = os.environ if env is None else env
    default_host = "0.0.0.0"
    default_port = 18090

    raw_data: dict[str, Any] = {}
    try:
        loaded = load_yaml(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded
    except (OSError, yaml.YAMLError):
        raw_data = {}

    network = raw_data.get("network") if isinstance(raw_data.get("network"), dict) else {}
    interactive = (
        raw_data.get("interactive_apps")
        if isinstance(raw_data.get("interactive_apps"), dict)
        else {}
    )
    plugins = interactive.get("plugins") if isinstance(interactive.get("plugins"), dict) else {}
    website_entry = (
        plugins.get("website")
        if isinstance(plugins.get("website"), dict)
        else interactive.get("website")
        if isinstance(interactive.get("website"), dict)
        else {}
    )
    website_settings = (
        website_entry.get("settings")
        if isinstance(website_entry.get("settings"), dict)
        else website_entry
    )

    host = (
        str(source_env.get("TEAM_WEB_HOST") or "").strip()
        or str(network.get("bind_host") or "").strip()
        or str(website_settings.get("bind_host") or "").strip()
        or default_host
    )
    port = (
        _parse_port(source_env.get("TEAM_WEB_PORT"))
        or _parse_port(network.get("web_port"))
        or _parse_port(website_settings.get("bind_port"))
        or _parse_port(website_settings.get("port"))
        or default_port
    )
    return host, port


def create_upgrade_guard_app(warning_payload: Mapping[str, Any]) -> web.Application:
    """Build a read-only aiohttp app serving the login splash screen with the upgrade warning."""

    csp = web_chat_csp(None)
    session_body = {
        "authenticated": False,
        "upgrade_required": True,
        "upgrade_warning": dict(warning_payload),
    }
    blocked_body = {
        "error": str(warning_payload.get("title") or "Upgrade required before starting."),
        "detail": str(warning_payload.get("summary") or ""),
        "upgrade_required": True,
        "upgrade_warning": dict(warning_payload),
    }

    async def handle_shell(_request: web.Request) -> web.Response:
        return web.Response(
            text=_render_operator_ui_shell("chat.html"),
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": csp,
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            },
        )

    async def handle_session(_request: web.Request) -> web.Response:
        return web.json_response(session_body, headers={"Cache-Control": "no-store"})

    async def handle_blocked_api(_request: web.Request) -> web.Response:
        return web.json_response(
            blocked_body,
            status=503,
            headers={"Cache-Control": "no-store"},
        )

    async def handle_static_asset(request: web.Request) -> web.Response:
        entry = _SPLASH_STATIC_ASSETS.get(request.path)
        if entry is None:
            filename = request.path.lstrip("/")
            if filename in WEB_CHAT_MODULE_ASSETS:
                content_type = "text/css" if filename.endswith(".css") else "application/javascript"
                entry = (filename, content_type)
        if entry is None:
            raise web.HTTPNotFound(text="Asset not found.")
        asset_name, content_type = entry
        asset_path = ONBOARDING_ASSET_ROOT / asset_name
        if not asset_path.is_file():
            raise web.HTTPNotFound(text="Asset not found.")
        return web.Response(
            body=asset_path.read_bytes(),
            content_type=content_type,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    app = web.Application()
    for route in ("/", "/webchat", "/login", "/status", "/objectives", "/workspace", "/knowledge", "/config-editor"):
        app.router.add_get(route, handle_shell)
    app.router.add_get("/api/web-chat/session", handle_session)
    app.router.add_route("*", "/api/{tail:.*}", handle_blocked_api)

    for route in _SPLASH_STATIC_ASSETS:
        app.router.add_get(route, handle_static_asset)
    for asset_name in WEB_CHAT_MODULE_ASSETS:
        route = f"/{asset_name}"
        if route not in _SPLASH_STATIC_ASSETS:
            app.router.add_get(route, handle_static_asset)
    return app


async def run_upgrade_guard_web(
    *,
    host: str,
    port: int,
    warning_payload: Mapping[str, Any],
    stop_event: asyncio.Event | None = None,
    logger: logging.Logger | None = None,
) -> None:
    """Serve the read-only upgrade-required login splash screen until signaled to stop."""

    active_logger = logger or LOGGER
    app = create_upgrade_guard_app(warning_payload)
    site = await start_aiohttp_site(
        app,
        host=host,
        port=port,
        access_log=None,
        web_module=web,
    )
    active_logger.error(
        "Upgrade-required login splash screen is listening on http://%s:%s — "
        "run upgrades in order (%s first) before starting this release. "
        "event=upgrade_guard_splash_listening host=%s port=%s detected_schema_version=%s",
        host,
        port,
        warning_payload.get("required_release", "v0.10.0"),
        host,
        port,
        warning_payload.get("detected_schema_version"),
    )

    wait_event = stop_event or asyncio.Event()
    loop = asyncio.get_running_loop()
    installed_signals: list[signal.Signals] = []
    if stop_event is None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, wait_event.set)
                installed_signals.append(sig)
            except (NotImplementedError, RuntimeError):
                pass
    try:
        await wait_event.wait()
    finally:
        for sig in installed_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError):
                pass
        await site.stop()


def serve_upgrade_required_splash(
    status: InstanceConfigVersionStatus,
    *,
    env: Mapping[str, str] | None = None,
    logger: logging.Logger | None = None,
) -> int:
    """Block startup with the read-only login splash warning for pre-0.10 instances."""

    active_logger = logger or LOGGER
    warning_payload = build_upgrade_required_warning(
        detected_version=status.detected_version,
        min_supported_version=MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    )
    active_logger.error(
        "%s %s event=upgrade_order_required config_path=%s detected_schema_version=%s min_supported_schema_version=%s",
        warning_payload["title"],
        warning_payload["summary"],
        status.path,
        status.detected_version,
        MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    )
    source_env = os.environ if env is None else env
    if str(source_env.get("TEAM_FAIL_FAST_ON_UNSUPPORTED_UPGRADE") or "").strip().lower() in {"1", "true", "yes"}:
        return 2
    host, port = resolve_splash_bind_target(status.path, env=source_env)
    try:
        asyncio.run(
            run_upgrade_guard_web(
                host=host,
                port=port,
                warning_payload=warning_payload,
                logger=active_logger,
            )
        )
    except OSError as exc:
        active_logger.error(
            "Could not bind upgrade-required login splash screen on %s:%s (%s). "
            "event=upgrade_guard_splash_bind_failed",
            host,
            port,
            exc,
        )
    return 2


__all__ = [
    "create_upgrade_guard_app",
    "resolve_splash_bind_target",
    "run_upgrade_guard_web",
    "serve_upgrade_required_splash",
]
