"""Narrow extension port for mounting optional route packs into onboarding web.

Keeping this contract in its own tiny module lets extensions such as
``team_transfer.onboarding_import`` import only the port types rather than
``assistant_gateway.onboarding_web.server``, while ``assistant_gateway.onboarding_web``
never imports ``team_transfer``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Callable, Protocol

from aiohttp import web

from runtime_settings.instance_layout import InstanceLayout


class OnboardingWebExtension(Protocol):
    """One route extension mounted onto the onboarding aiohttp application."""

    def add_routes(self, app: web.Application) -> None: ...

    async def close(self, app: web.Application | None = None) -> None: ...


@dataclass(frozen=True)
class OnboardingExtensionContext:
    """Host capabilities handed to an onboarding extension factory."""

    layout: Callable[[], InstanceLayout]
    on_imported: Callable[[dict[str, Any]], bool]
    logger: logging.Logger
    asset_root: Path


OnboardingExtensionFactory = Callable[[OnboardingExtensionContext], OnboardingWebExtension]


__all__ = [
    "OnboardingExtensionContext",
    "OnboardingExtensionFactory",
    "OnboardingWebExtension",
]
