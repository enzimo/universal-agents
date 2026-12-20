from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from custom_agents.context_engine.base import (
    AssembledContext,
    ContextAssemblyRequest,
    ContextCompactionReason,
    TurnFinalizationRequest,
)
from ua_kernel.ports.conversation import CompactionResult
from rotating_log import append_rotating_log

DEFAULT_LIFECYCLE_LOG_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_LIFECYCLE_LOG_BACKUP_COUNT = 3


def _resolve_lifecycle_log_target(
    output_path: str, diagnostics_dir: str | Path
) -> tuple[Path, Path, tuple[str, ...]]:
    """Resolve display path and symlink-safe ``(root, parts)`` for ``rotating_log``."""

    raw_path = Path(output_path).expanduser()
    if raw_path.is_absolute():
        parent = raw_path.parent
        if parent != parent.parent:
            return raw_path, parent.parent.resolve(), (parent.name, raw_path.name)
        return raw_path, parent.resolve(), (raw_path.name,)
    diag_abs = Path(diagnostics_dir).expanduser().absolute()
    display = diag_abs.parent.resolve() / diag_abs.name / raw_path if diag_abs != diag_abs.parent else diag_abs / raw_path
    if diag_abs != diag_abs.parent:
        return display, diag_abs.parent.resolve(), (diag_abs.name, *raw_path.parts)
    return display, diag_abs.resolve(), raw_path.parts


class ContextLifecycleRecorderPlugin:
    """Record context lifecycle hook calls to rotating JSONL for diagnostics and live tests."""

    def __init__(
        self,
        *,
        output_path: str,
        diagnostics_dir: str | Path,
        logger: logging.Logger | None = None,
        max_bytes: int = DEFAULT_LIFECYCLE_LOG_MAX_BYTES,
        backup_count: int = DEFAULT_LIFECYCLE_LOG_BACKUP_COUNT,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}.")
        if backup_count < 0:
            raise ValueError(f"backup_count must be zero or greater, got {backup_count}.")
        # Diagnostics are runtime records (state/diagnostics); agents cannot
        # open them. A configured absolute path stays as given.
        self.output_path, self._log_root, self._log_parts = _resolve_lifecycle_log_target(
            output_path, diagnostics_dir
        )
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self.logger = logger or logging.getLogger(__name__)
        self._log_root.mkdir(parents=True, exist_ok=True)

    def ingest(self, request: ContextAssemblyRequest) -> None:
        self._append(
            "ingest",
            {
                "task_id": getattr(request.incoming_content, "task_id", None),
                "conversation_id": getattr(request.incoming_meta, "conversation_id", None),
                "message_chars": len(request.incoming_message_json or ""),
            },
        )

    def assemble(self, request: ContextAssemblyRequest, assembly: AssembledContext) -> None:
        manifest = getattr(assembly, "manifest", None)
        payload: dict[str, Any] = {
            "task_id": getattr(request.incoming_content, "task_id", None),
            "conversation_id": getattr(request.incoming_meta, "conversation_id", None),
            "estimated_tokens": assembly.estimated_tokens,
            "soft_limit_tokens": assembly.soft_limit_tokens,
            "hard_limit_tokens": assembly.hard_limit_tokens,
            "warning_count": len(assembly.warnings),
            "section_names": [section.name for section in assembly.sections],
        }
        if manifest is not None:
            payload["manifest"] = {
                "included_count": manifest.included_count,
                "omitted_count": manifest.omitted_count,
                "degraded_count": manifest.degraded_count,
                "offloaded_count": manifest.offloaded_count,
                "layer_tokens": dict(manifest.layer_tokens),
            }
        self._append("assemble", payload)

    def compact(
        self,
        reason: ContextCompactionReason,
        request: ContextAssemblyRequest | None = None,
    ) -> CompactionResult | None:
        self._append(
            "compact",
            {
                "reason": reason.value,
                "task_id": getattr(getattr(request, "incoming_content", None), "task_id", None),
                "conversation_id": getattr(getattr(request, "incoming_meta", None), "conversation_id", None),
            },
        )
        return None

    def after_turn(self, request: TurnFinalizationRequest) -> None:
        self._append(
            "after_turn",
            {
                "task_id": getattr(getattr(request, "task_info", None).task, "task_id", None)
                if getattr(request, "task_info", None) is not None
                else None,
                "task_status": request.task_status,
                "strands_message_count": len(request.strands_messages or []),
            },
        )

    def _append(self, event: str, payload: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        line = (json.dumps(record, sort_keys=True, default=str) + "\n").encode("utf-8")
        try:
            append_rotating_log(
                self._log_root,
                self._log_parts,
                line,
                max_bytes=self.max_bytes,
                backup_count=self.backup_count,
                mode=0o600,
            )
        except Exception as exc:
            self.logger.warning("Failed to record context lifecycle event %s to %s: %s", event, self.output_path, exc)


def build_context_engine_plugins(
    plugin_configs: list[dict[str, Any]] | None,
    *,
    diagnostics_dir: str | Path,
    logger: logging.Logger | None = None,
) -> list[Any]:
    plugins: list[Any] = []
    for plugin_config in plugin_configs or []:
        if not isinstance(plugin_config, dict):
            continue
        plugin_type = str(plugin_config.get("type") or "").strip().lower()
        if plugin_type in {"lifecycle_recorder", "context_lifecycle_recorder"}:
            output_path = str(plugin_config.get("output_path") or "context_lifecycle.jsonl")
            plugins.append(
                ContextLifecycleRecorderPlugin(
                    output_path=output_path,
                    diagnostics_dir=diagnostics_dir,
                    logger=logger,
                )
            )
            continue
        raise ValueError(f"Unsupported context engine plugin type: {plugin_type!r}")
    return plugins
