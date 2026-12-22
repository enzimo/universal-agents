"""Upgrade-order guardrails for in-place upgrades across minor releases.

Universal Agents upgrades an instance in place across releases of the current
minor version and the previous minor version only (0.11.x opens what 0.10.x
wrote). Attempting to start 0.11.x directly on top of a 0.9.x or earlier
instance is refused before any configuration migration or database write runs,
so older data is never partially converted without the retired 0.9-to-0.10
upgrade steps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# v0.10.0 shipped with instance_config schema_version 17 and config.yaml schema_version 15.
# v0.9.15 shipped with instance_config schema_version 12 and config.yaml schema_version 10.
MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION = 17
MIN_UPGRADEABLE_CONFIG_SCHEMA_VERSION = 15
REQUIRED_INTERMEDIATE_RELEASE = "v0.10.0"
MIN_SUPPORTED_SERIES_LABEL = "0.10.x"
OLDER_SERIES_LABEL = "0.9.x or earlier"


def current_public_version() -> str:
    """Return the canonical public version from ``VERSION`` (for example ``0.11.0``)."""

    version_path = REPO_ROOT / "VERSION"
    try:
        text = version_path.read_text(encoding="utf-8").strip()
    except OSError:
        return "0.11.x"
    if not text or text == REQUIRED_INTERMEDIATE_RELEASE.removeprefix("v"):
        return "0.11.x"
    return text


class UnsupportedUpgradeVersionError(ValueError):
    """Raised when a saved configuration comes from an older minor series that cannot upgrade directly."""

    def __init__(
        self,
        *,
        config_kind: str,
        detected_version: int,
        min_supported_version: int,
        latest_version: int,
        path: Path | None = None,
        current_version: str | None = None,
        required_intermediate_release: str = REQUIRED_INTERMEDIATE_RELEASE,
    ) -> None:
        self.config_kind = config_kind
        self.detected_version = detected_version
        self.min_supported_version = min_supported_version
        self.latest_version = latest_version
        self.path = path
        self.current_version = current_version or current_public_version()
        self.required_intermediate_release = required_intermediate_release
        location = f" ({path})" if path is not None else ""
        message = (
            f"Cannot start Universal Agents {self.current_version} on an instance saved by "
            f"{OLDER_SERIES_LABEL}: {config_kind}{location} has schema_version {detected_version}, "
            f"but this release only upgrades in place from {MIN_SUPPORTED_SERIES_LABEL} "
            f"(schema_version {min_supported_version} or newer). "
            f"No files or databases were changed. Run upgrades in order: stop this release, "
            f"start Universal Agents {required_intermediate_release} against this data folder "
            f"so its one-time 0.9-to-0.10 upgrades finish cleanly, then upgrade from "
            f"{required_intermediate_release} to {self.current_version} "
            "(or move your team to a fresh instance with Team Transfer)."
        )
        super().__init__(message)


def build_upgrade_required_warning(
    *,
    detected_version: int,
    min_supported_version: int = MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    current_version: str | None = None,
    required_intermediate_release: str = REQUIRED_INTERMEDIATE_RELEASE,
) -> dict[str, Any]:
    """Structured plain-language warning shown on the Web Chat login splash screen."""

    release_label = current_version or current_public_version()
    return {
        "title": f"Run upgrades in order before starting Universal Agents {release_label}",
        "summary": (
            f"This data folder was saved by Universal Agents {OLDER_SERIES_LABEL} "
            f"(instance_config.yaml schema version {detected_version}). "
            f"Universal Agents {release_label} only upgrades in place from {MIN_SUPPORTED_SERIES_LABEL} "
            f"(schema version {min_supported_version} or newer), so startup stopped to protect your data. "
            "No settings, files, or databases were modified."
        ),
        "steps": [
            f"Stop this Universal Agents {release_label} instance.",
            (
                f"Start Universal Agents {required_intermediate_release} against the same data folder "
                "(and PostgreSQL database, if used) and wait for it to finish upgrading from 0.9.x cleanly."
            ),
            (
                f"Confirm {required_intermediate_release} starts normally, back up your data folder, "
                f"and then upgrade to Universal Agents {release_label}."
            ),
            (
                f"Alternatively, export your team from the older release and import it into a fresh "
                f"Universal Agents {release_label} instance using Team Transfer."
            ),
        ],
        "detected_schema_version": detected_version,
        "min_supported_schema_version": min_supported_version,
        "required_release": required_intermediate_release,
        "current_version": release_label,
    }


__all__ = [
    "MIN_SUPPORTED_SERIES_LABEL",
    "MIN_UPGRADEABLE_CONFIG_SCHEMA_VERSION",
    "MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION",
    "OLDER_SERIES_LABEL",
    "REQUIRED_INTERMEDIATE_RELEASE",
    "UnsupportedUpgradeVersionError",
    "build_upgrade_required_warning",
    "current_public_version",
]
