"""Interactive app adapters built on top of the gateway bridge."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant_gateway.interactive_apps.base import BaseInteractiveApp
    from assistant_gateway.interactive_apps.contracts import (
        INTERACTIVE_APP_PLUGIN_API_VERSION,
        InteractiveAppCapability,
        InteractiveAppDependencyReport,
        InteractiveAppDescriptor,
        InteractiveAppDiscoveryDiagnostic,
        InteractiveAppDiscoveryStatus,
        InteractiveAppHealth,
        InteractiveAppLifecycleState,
        InteractiveAppOnboardingMetadata,
        InteractiveAppPackageProvenance,
        InteractiveAppPluginOrigin,
    )
    from assistant_gateway.interactive_apps.discord import DiscordInteractiveApp
    from assistant_gateway.interactive_apps.manager import InteractiveAppManager
    from assistant_gateway.interactive_apps.photon import PhotonInteractiveApp
    from assistant_gateway.interactive_apps.registry import (
        InteractiveAppRegistrationError,
        InteractiveAppRegistry,
    )
    from assistant_gateway.interactive_apps.signal import SignalInteractiveApp
    from assistant_gateway.interactive_apps.telegram import TelegramInteractiveApp
    from assistant_gateway.interactive_apps.website import InternalWebsiteInteractiveApp
    from assistant_gateway.interactive_apps.whatsapp import WhatsAppInteractiveApp


_LAZY_EXPORTS = {
    "BaseInteractiveApp": (
        "assistant_gateway.interactive_apps.base",
        "BaseInteractiveApp",
    ),
    "INTERACTIVE_APP_PLUGIN_API_VERSION": (
        "assistant_gateway.interactive_apps.contracts",
        "INTERACTIVE_APP_PLUGIN_API_VERSION",
    ),
    "InteractiveAppCapability": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppCapability",
    ),
    "InteractiveAppDependencyReport": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppDependencyReport",
    ),
    "InteractiveAppDescriptor": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppDescriptor",
    ),
    "InteractiveAppDiscoveryDiagnostic": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppDiscoveryDiagnostic",
    ),
    "InteractiveAppDiscoveryStatus": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppDiscoveryStatus",
    ),
    "InteractiveAppHealth": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppHealth",
    ),
    "InteractiveAppLifecycleState": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppLifecycleState",
    ),
    "InteractiveAppOnboardingMetadata": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppOnboardingMetadata",
    ),
    "InteractiveAppPackageProvenance": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppPackageProvenance",
    ),
    "InteractiveAppPluginOrigin": (
        "assistant_gateway.interactive_apps.contracts",
        "InteractiveAppPluginOrigin",
    ),
    "InteractiveAppRegistrationError": (
        "assistant_gateway.interactive_apps.registry",
        "InteractiveAppRegistrationError",
    ),
    "InteractiveAppRegistry": (
        "assistant_gateway.interactive_apps.registry",
        "InteractiveAppRegistry",
    ),
    "DiscordInteractiveApp": (
        "assistant_gateway.interactive_apps.discord",
        "DiscordInteractiveApp",
    ),
    "InteractiveAppManager": (
        "assistant_gateway.interactive_apps.manager",
        "InteractiveAppManager",
    ),
    "PhotonInteractiveApp": (
        "assistant_gateway.interactive_apps.photon",
        "PhotonInteractiveApp",
    ),
    "SignalInteractiveApp": (
        "assistant_gateway.interactive_apps.signal",
        "SignalInteractiveApp",
    ),
    "TelegramInteractiveApp": (
        "assistant_gateway.interactive_apps.telegram",
        "TelegramInteractiveApp",
    ),
    "InternalWebsiteInteractiveApp": (
        "assistant_gateway.interactive_apps.website",
        "InternalWebsiteInteractiveApp",
    ),
    "WhatsAppInteractiveApp": (
        "assistant_gateway.interactive_apps.whatsapp",
        "WhatsAppInteractiveApp",
    ),
}

__all__ = [
    "BaseInteractiveApp",
    "DiscordInteractiveApp",
    "INTERACTIVE_APP_PLUGIN_API_VERSION",
    "InteractiveAppCapability",
    "InteractiveAppDependencyReport",
    "InteractiveAppDescriptor",
    "InteractiveAppDiscoveryDiagnostic",
    "InteractiveAppDiscoveryStatus",
    "InteractiveAppHealth",
    "InteractiveAppLifecycleState",
    "InteractiveAppManager",
    "InteractiveAppOnboardingMetadata",
    "InteractiveAppPackageProvenance",
    "InteractiveAppPluginOrigin",
    "InteractiveAppRegistrationError",
    "InteractiveAppRegistry",
    "PhotonInteractiveApp",
    "SignalInteractiveApp",
    "TelegramInteractiveApp",
    "InternalWebsiteInteractiveApp",
    "WhatsAppInteractiveApp",
]


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attribute_name = target
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
