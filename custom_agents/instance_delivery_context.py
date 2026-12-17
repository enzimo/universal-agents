"""Prompt rendering for delivery settings owned by instance_config.yaml."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from runtime_settings.instance_config import DeliverySettings, GatewayInstanceConfig
from custom_messages.contracts.routing_v1 import GatewayContext


def default_notification_gateway_context(config: GatewayInstanceConfig) -> GatewayContext:
    """Build the configured owner's proactive route for tools and runtime notices.

    Carries only the opaque default ``delivery_ref`` published by the launcher or
    gateway in ``runtime/default-delivery-ref.json`` (never reading ``default_session_key``
    or any chat fields); the gateway resolves the person's target strictly from its own
    records (plan 13C.6).
    """
    from custom_transport.protocol1.delivery_refs import read_owner_default_delivery_ref

    layout = getattr(config, "layout", None)
    team_id = str(getattr(getattr(config, "manager", None), "team_id", "") or "").strip()
    owner_id = str(getattr(getattr(config, "user", None), "canonical_user_id", "") or "").strip()
    delivery_ref = (
        read_owner_default_delivery_ref(
            layout,
            team_id=team_id,
            owner_canonical_user_id=owner_id,
        )
        if layout is not None and team_id and owner_id
        else None
    )
    return GatewayContext(
        gateway_instance_name=config.instance_name,
        delivery_ref=delivery_ref,
        canonical_user_id=config.user.canonical_user_id,
        delivery_mode="agent_notification",
        schedule_owner_agent_id=config.manager.manager_agent_id,
        heartbeat_source_id=config.heartbeat.source_id,
    )


def has_delivery_ref(context: GatewayContext | None) -> bool:
    """Whether ``context`` carries a non-empty opaque ``delivery_ref`` for protocol 1."""

    return bool(str(getattr(context, "delivery_ref", None) or "").strip())


def owner_route_from_config(
    config: GatewayInstanceConfig, owner: str
) -> tuple[str, GatewayContext] | None:
    """The gateway route and context of ``config``'s configured user, for ``owner`` only.

    Returns ``None`` when ``runtime/default-delivery-ref.json`` has not been written (so
    the default context carries no ``delivery_ref`` and cannot be routed on protocol 1).
    """

    if config.user.canonical_user_id != owner:
        return None
    context = default_notification_gateway_context(config)
    if not has_delivery_ref(context):
        return None
    route = str(config.manager.response_queue_name or "").strip()
    if not route:
        return None
    return route, context


def configured_owner_route(
    path: str | Path | None, owner: str
) -> tuple[str, GatewayContext] | None:
    """The gateway route and context of the instance's configured user, for ``owner`` only.

    Runtime notices about a person's work use it when the work carries no chat
    route of its own. It never routes another person's work to the instance's
    default user, and returns None when no gateway route is configured.
    """
    if not path:
        return None
    config = GatewayInstanceConfig.load_for_process(path)
    return owner_route_from_config(config, owner)


def render_delivery_settings_context(
    delivery: DeliverySettings,
    *,
    source_path: Optional[Path] = None,
) -> str:
    quiet_hours = delivery.quiet_hours
    notification_routing = getattr(delivery, "notification_routing", None)
    notification_routing_mode = getattr(notification_routing, "mode", "source_thread_or_default")
    lines = ["Instance Delivery Context:"]
    if source_path is not None:
        lines.append(f"- Source: {source_path}")
    lines.extend(
        [
            f"- Quiet hours enabled: {str(quiet_hours.enabled).lower()}",
            f"- Quiet hours: {quiet_hours.start_hour_local}:00-{quiet_hours.end_hour_local}:00 local time",
            f"- Urgent delivery allowed during quiet hours: {str(quiet_hours.allow_urgent_delivery).lower()}",
            f"- Digest release hour: {delivery.digest_delivery_hour_local}:00 local time",
            f"- Notification routing mode: {notification_routing_mode}",
            "- User communication profile: notify_user target='auto' follows notification routing mode. source_thread_or_default returns notifications to the active interactive chat/thread when available; default_target uses the default delivery target.",
            "- Preferred user communication tool: notify_user(message, urgency='normal'|'urgent', reason='short_audit_reason', target='auto'|'default'|'current_thread').",
            "- For workspace files to share as download links or large binary files (such as audio, video, archives, or multi-megabyte documents), save the file in the workspace and use workspace_file_link(path) to share its download_url. Reserve notify_user attachments (with local file paths) for small inline binary items like screenshots; never inline bytes or base64.",
            "- User-provided files are structured references named by attachment_id (Task.attachments, and the Conversation Attachments list for earlier files of the same conversation); use inspect_user_attachment with the attachment_id for bounded inspection. When it reports remote_copy_required, the file is not stored where this agent runs and no agent tool can copy it here: a specialist says in its result that it could not open the file, and the team lead opens it itself and does that part of the work; if the team lead gets this result, it tells the person the file cannot be opened here.",
            "- To directly analyze an uploaded image or supported document (by attachment_id) or a workspace-local one (by path) with the model, use load_local_media_for_model_context; it inserts native content blocks into the next inner-loop LLM input and should be used only when direct model inspection is needed.",
            "- Source-specific tools such as GitHub update source artifacts; user-visible proactive communication goes through the gateway.",
            f"- Summarize deferred deliveries: {str(delivery.summarize_deferred).lower()}",
            "- Delivery timing and channel mechanics are handled by runtime delivery components, not by the model.",
        ]
    )
    return "\n".join(lines)


def build_instance_delivery_context(
    *,
    instance_config_path: str | Path | None,
    logger: Optional[logging.Logger] = None,
) -> str:
    if not instance_config_path:
        return ""
    config_path = Path(instance_config_path).expanduser().resolve()
    if not config_path.exists():
        if logger is not None:
            logger.warning("Instance config path for delivery context does not exist: %s", config_path)
        return ""
    try:
        config = GatewayInstanceConfig.load_for_process(config_path)
    except Exception as exc:
        if logger is not None:
            logger.warning("Failed to load instance delivery context from %s: %s", config_path, exc)
        return ""
    return render_delivery_settings_context(config.delivery, source_path=config_path)
