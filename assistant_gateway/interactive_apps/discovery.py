"""Allowlisted Python entry-point discovery for interactive app plugins."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib import metadata
from typing import Protocol, cast

from assistant_gateway.interactive_apps.contracts import (
    InteractiveAppDescriptor,
    InteractiveAppDiscoveryDiagnostic,
    InteractiveAppDiscoveryStatus,
    InteractiveAppPackageProvenance,
    InteractiveAppPluginOrigin,
)
from runtime_settings.interactive_app_identifiers import (
    INTERACTIVE_APP_ENTRY_POINT_GROUP,
    normalize_distribution_name,
    normalize_interactive_app_plugin_id,
)
from assistant_gateway.interactive_apps.registry import InteractiveAppRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InteractiveAppPackageSelection:
    """Secret-free operator selection passed into package discovery."""

    plugin_id: str
    distribution_name: str
    enabled: bool


class _Distribution(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...


class _EntryPoint(Protocol):
    name: str
    value: str
    group: str
    dist: _Distribution | None

    def load(self) -> object: ...


EntryPointProvider = Callable[..., Iterable[_EntryPoint]]


def _installed_entry_points(*, group: str) -> Iterable[_EntryPoint]:
    return cast(Iterable[_EntryPoint], metadata.entry_points(group=group))


def _validate_selection_identity(
    registry: InteractiveAppRegistry,
    selection: InteractiveAppPackageSelection,
    allowed_optional: dict[str, str],
) -> tuple[str, str] | None:
    try:
        normalized_plugin_id = normalize_interactive_app_plugin_id(selection.plugin_id)
    except ValueError as exc:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR,
            f"Invalid configured plugin id: {exc}",
        )
        return None
    try:
        normalized_distribution = normalize_distribution_name(
            selection.distribution_name
        )
    except ValueError as exc:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.PROVENANCE_MISMATCH,
            f"Invalid configured distribution name: {exc}",
        )
        return None

    # Enforce allowlist and duplicate checks BEFORE calling entry_point.load()
    # so unallowlisted or shadowing packages never execute import-time code.
    allowed_distribution = allowed_optional.get(normalized_plugin_id)
    if allowed_distribution is None:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.PROVENANCE_MISMATCH,
            f"Plugin {normalized_plugin_id!r} is not allowlisted in this registry; "
            "its entry point was not loaded.",
        )
        return None
    if allowed_distribution != normalized_distribution:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.PROVENANCE_MISMATCH,
            "Configured distribution does not match registry allowlist: "
            f"configured {normalized_distribution!r}, allowlisted "
            f"{allowed_distribution!r}. The entry point was not loaded.",
        )
        return None
    if registry.descriptor_for_plugin(normalized_plugin_id) is not None:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR,
            f"Plugin {normalized_plugin_id!r} is already registered; "
            "the optional entry point was not loaded.",
        )
        return None
    return normalized_plugin_id, normalized_distribution


def _select_verified_entry_point(
    registry: InteractiveAppRegistry,
    selection: InteractiveAppPackageSelection,
    *,
    normalized_plugin_id: str,
    normalized_distribution: str,
    by_name: dict[str, list[_EntryPoint]],
) -> tuple[_EntryPoint, InteractiveAppPackageProvenance] | None:
    candidates = by_name.get(normalized_plugin_id, [])
    if not candidates:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.MISSING,
            "No installed entry point matched this plugin id in group "
            f"{INTERACTIVE_APP_ENTRY_POINT_GROUP!r}. Install the explicitly "
            f"approved distribution {normalized_distribution!r} and restart.",
        )
        return None
    if len(candidates) != 1:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR,
            f"Found {len(candidates)} matching entry points; exactly one is required.",
        )
        return None

    entry_point = candidates[0]
    installed_distribution = _entry_point_distribution_name(entry_point)
    if installed_distribution != normalized_distribution:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.PROVENANCE_MISMATCH,
            "Entry-point distribution mismatch: configured "
            f"{normalized_distribution!r}, installed "
            f"{installed_distribution or '(unknown)'!r}. The entry point was not loaded.",
        )
        return None
    entry_point_value = str(getattr(entry_point, "value", "") or "").strip()
    if not entry_point_value:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR,
            "Entry point has an empty target value; it was not loaded.",
        )
        return None

    provenance = InteractiveAppPackageProvenance(
        origin=InteractiveAppPluginOrigin.PYTHON_ENTRY_POINT,
        distribution_name=installed_distribution,
        distribution_version=_entry_point_distribution_version(entry_point),
        entry_point_group=INTERACTIVE_APP_ENTRY_POINT_GROUP,
        entry_point_name=str(entry_point.name),
        entry_point_value=entry_point_value,
    )
    return entry_point, provenance


def _load_and_register_entry_point(
    registry: InteractiveAppRegistry,
    selection: InteractiveAppPackageSelection,
    *,
    normalized_plugin_id: str,
    entry_point: _EntryPoint,
    provenance: InteractiveAppPackageProvenance,
) -> None:
    try:
        provider = entry_point.load()
    except Exception as exc:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.LOAD_FAILED,
            f"Entry-point import failed: {type(exc).__name__}: {exc}",
        )
        return
    if not callable(provider):
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR,
            "Entry point must load a zero-argument descriptor provider callable.",
        )
        return
    try:
        descriptor = provider()
        if not isinstance(descriptor, InteractiveAppDescriptor):
            raise TypeError(
                "descriptor provider did not return InteractiveAppDescriptor"
            )
        if descriptor.plugin_id != normalized_plugin_id:
            raise ValueError(
                f"descriptor id {descriptor.plugin_id!r} does not match entry-point "
                f"name {normalized_plugin_id!r}"
            )
        registry.register_optional(descriptor, provenance=provenance)
    except Exception as exc:
        _record(
            registry,
            selection,
            InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR,
            f"Descriptor registration failed: {type(exc).__name__}: {exc}",
        )
        return
    _record(
        registry,
        selection,
        InteractiveAppDiscoveryStatus.REGISTERED,
        "Allowlisted entry point registered successfully.",
    )


def discover_optional_interactive_apps(
    registry: InteractiveAppRegistry,
    selections: Iterable[InteractiveAppPackageSelection],
    *,
    entry_point_provider: EntryPointProvider = _installed_entry_points,
) -> None:
    """Discover configured packages without importing unallowlisted plugins."""
    discovered = tuple(entry_point_provider(group=INTERACTIVE_APP_ENTRY_POINT_GROUP))
    by_name: dict[str, list[_EntryPoint]] = {}
    for entry_point in discovered:
        if getattr(entry_point, "group", None) != INTERACTIVE_APP_ENTRY_POINT_GROUP:
            continue
        by_name.setdefault(str(entry_point.name), []).append(entry_point)

    allowed_optional = registry.allowed_optional_plugins

    for selection in selections:
        if not selection.enabled:
            _record(
                registry,
                selection,
                InteractiveAppDiscoveryStatus.DISABLED,
                "Configured package is disabled; its entry point was not loaded.",
            )
            continue
        identity = _validate_selection_identity(registry, selection, allowed_optional)
        if identity is None:
            continue
        normalized_plugin_id, normalized_distribution = identity
        verified = _select_verified_entry_point(
            registry,
            selection,
            normalized_plugin_id=normalized_plugin_id,
            normalized_distribution=normalized_distribution,
            by_name=by_name,
        )
        if verified is None:
            continue
        entry_point, provenance = verified
        _load_and_register_entry_point(
            registry,
            selection,
            normalized_plugin_id=normalized_plugin_id,
            entry_point=entry_point,
            provenance=provenance,
        )


def _entry_point_distribution_name(entry_point: _EntryPoint) -> str | None:
    distribution = getattr(entry_point, "dist", None)
    raw_name = getattr(distribution, "name", None)
    if not raw_name:
        return None
    try:
        return normalize_distribution_name(raw_name)
    except ValueError:
        return None


def _entry_point_distribution_version(entry_point: _EntryPoint) -> str | None:
    distribution = getattr(entry_point, "dist", None)
    version = str(getattr(distribution, "version", "") or "").strip()
    return version or None


def _record(
    registry: InteractiveAppRegistry,
    selection: InteractiveAppPackageSelection,
    status: InteractiveAppDiscoveryStatus,
    detail: str,
) -> None:
    diagnostic = InteractiveAppDiscoveryDiagnostic(
        plugin_id=selection.plugin_id,
        distribution_name=selection.distribution_name,
        enabled=selection.enabled,
        status=status,
        detail=detail,
    )
    registry.record_discovery_diagnostic(diagnostic)
    log = (
        logger.info
        if status
        in {
            InteractiveAppDiscoveryStatus.REGISTERED,
            InteractiveAppDiscoveryStatus.DISABLED,
        }
        else logger.warning
    )
    log(
        "Interactive app package discovery completed. "
        "event=interactive_app_package_discovery plugin_id=%s distribution=%s "
        "enabled=%s status=%s detail=%s",
        selection.plugin_id,
        selection.distribution_name,
        selection.enabled,
        status.value,
        detail,
    )
