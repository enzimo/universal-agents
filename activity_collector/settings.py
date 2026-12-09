"""Resolved settings consumed by the standalone collector."""

from dataclasses import dataclass
from pathlib import Path

from default_values import RETENTION_DEFAULTS
from runtime_settings.telemetry import ActivityCollectorSettings
from storage.config import StorageSettings


@dataclass(frozen=True)
class CollectorRuntimeSettings:
    activity_collector: ActivityCollectorSettings
    storage: StorageSettings
    team_id: str
    state_dir: Path | None = None
    activity_events_days: int = RETENTION_DEFAULTS.activity_events_days.value
    retention_record_path: Path | None = None
    retention_grace_state_path: Path | None = None
